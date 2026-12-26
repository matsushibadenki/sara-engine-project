"""Exercise separate synthetic source and receiver exports."""

import json
import subprocess
import sys

import pytest

from sara_engine.evaluation.calendar_slot_ceiling import ObservationGrid
from sara_engine.evaluation.history_credit_timing import screen_history_credit
from sara_engine.evaluation.paired_ledger_preflight import (
    ReceiverLedger,
    SourceEpoch,
    screen_paired_ledgers,
    screen_regular_ledger_window,
)
from sara_engine.evaluation.receipt_deadline import (
    MultiReceiverRecordEvidence,
    NativeObservationEvidence,
    ReceiptCopyEvidence,
    ReceiverReceiptEvidence,
)


SERIES = "synthetic-receiver/generation-1"
HISTORY = tuple(f"epoch-{i}" for i in range(8))
OUTCOME = "epoch-outcome"
CUTOFF = 600_000
EXPIRY = CUTOFF + 600_000
OPTIONS = dict(cutoff=CUTOFF, split_start=0, split_stop=EXPIRY + 1, ticks_per_second=1000)


def point(tick):
    return tick, tick


def copy(record_id, attempt, value, validity=None):
    return ReceiptCopyEvidence(record_id, attempt, point(value), point(value if validity is None else validity))


def ledger(path, copies=(), *, coverage=((0, EXPIRY + 1),), offset=None):
    return ReceiverLedger(SERIES, ReceiverReceiptEvidence(path, copies, coverage, offset, offset))


@pytest.fixture
def evidence():
    source = tuple(
        SourceEpoch(SERIES, key, point(CUTOFF - (7 - i) * 30_000), True, True)
        for i, key in enumerate(HISTORY)
    ) + (SourceEpoch(SERIES, OUTCOME, point(CUTOFF + 300_000), True, True),)
    observations = tuple(copy(row.record_id, "first", row.utc_bounds[0]) for row in source[:-1])
    return source, observations + (copy(OUTCOME, "first", EXPIRY),)


def check(source, receivers, **overrides):
    options = dict(receiver_roster_complete=True, **OPTIONS) | overrides
    return screen_paired_ledgers(SERIES, HISTORY, OUTCOME, source=source, receivers=receivers, **options)


def test_joins_reordered_interleaved_copies_with_explicit_clock_offsets(evidence):
    source, copies = evidence
    history = [
        NativeObservationEvidence(
            SERIES,
            MultiReceiverRecordEvidence(row.record_id, row.utc_bounds[0], True, (
                ReceiverReceiptEvidence("local", (attempt,), ((0, EXPIRY + 1),)),
                ReceiverReceiptEvidence("remote", (), ((0, EXPIRY + 1),)),
            ), True),
            True,
        )
        for row, attempt in zip(source, copies)
    ]
    expected = screen_history_credit(tuple(history[:-1]), history[-1], **OPTIONS)
    # The server clock reads seven ticks behind UTC.
    raw = tuple(copy(attempt.record_id, attempt.copy_id, attempt.value_bounds[0] - 7) for attempt in copies)
    unrelated = copy("different-epoch", "first", CUTOFF)
    result = check(reversed(source), (
        ledger("remote"),
        ledger("local", iter((*reversed(raw), unrelated)), coverage=iter(((-7, EXPIRY - 6),)), offset=(7, 7)),
    ))
    assert result.window == expected
    assert result.status == "compatible"
    assert result.window.credit_ids_by_age == HISTORY
    assert result.window.receipts[OUTCOME].first_copy == ("local", "first")
    assert result.missing_source_ids == result.receipt_only_ids == result.unresolved_utc_ids == ()


def test_distinguishes_missing_source_from_capture_gap_and_transfer_gap(evidence):
    source, copies = evidence
    first = HISTORY[0]
    missing = check(source[1:], (ledger("local", copies),))
    assert missing.status == "unknown"
    assert missing.missing_source_ids == missing.receipt_only_ids == (first,)

    gap = source[0]._replace(captured=False, valid=None)
    absent = check((gap, *source[1:]), (ledger("local", copies[1:]),))
    assert absent.status == "incompatible"
    assert absent.invalid_source_ids == (first,)
    with pytest.raises(ValueError, match="capture gap|observation gap"):
        check((gap._replace(utc_bounds=(None, None)), *source[1:]), (ledger("local", copies),))

    transfer = check(source, (ledger("local", copies[1:]),))
    assert transfer.window.receipts[first].deadline_timing == (True, "missing")
    assert transfer.status == "incompatible"
    incomplete = check(source, (ledger("local", copies[1:], coverage=()),))
    assert incomplete.window.receipts[first].deadline_timing == (True, "unknown")
    assert incomplete.status == "unknown"


@pytest.mark.parametrize("bounds", [(None, None), (CUTOFF, CUTOFF + 1), (None, CUTOFF)])
def test_unresolved_source_clock_never_uses_the_receipt_clock_in_its_place(evidence, bounds):
    source, copies = evidence
    uncertain = (*source[:-2], source[-2]._replace(utc_bounds=bounds), source[-1])
    result = check(uncertain, (ledger("local", copies),))
    assert result.status == "unknown"
    assert result.unresolved_utc_ids == (HISTORY[-1],)
    assert HISTORY[-1] not in result.window.receipts


def test_proven_invalidity_even_with_unresolved_utc(evidence):
    source, copies = evidence
    invalid = source[0]._replace(utc_bounds=(None, None), valid=False)
    result = check((invalid, *source[1:]), (ledger("local", copies),))
    assert result.window.status == "unknown"
    assert result.status == "incompatible"
    assert result.invalid_source_ids == (HISTORY[0],)


def test_partial_copies_do_not_combine_and_incomplete_coverage_cannot_prove_first(evidence):
    source, copies = evidence
    a = copies[-1]._replace(validity_bounds=(None, None))
    b = copies[-1]._replace(value_bounds=(None, None))
    result = check(source, (ledger("local", (*copies[:-1], a)), ledger("remote", (b,))))
    assert result.status == "unknown"
    assert result.window.receipts[OUTCOME].first_copy is None
    result = check(source, (ledger("local", copies), ledger("remote", coverage=())))
    assert result.status == "compatible"
    assert result.window.receipts[OUTCOME].first_copy is None


def test_backfill_stays_later_than_the_complete_live_copy(evidence):
    source, copies = evidence
    live = copy(OUTCOME, "live", EXPIRY - 100, EXPIRY - 20)
    backfill = copy(OUTCOME, "backfill", EXPIRY + 10)
    result = check(source, (
        ledger("centre", (backfill,)),
        ledger("local", (backfill, *copies[:-1], live)),
    ))
    receipt = result.window.receipts[OUTCOME]
    assert receipt.first_copy == ("local", "live")
    assert receipt.first_bounds == point(EXPIRY - 20)
    assert result.status == "compatible"


def test_receiver_clock_bounds_straddle_expiry(evidence):
    source, copies = evidence
    result = check(source, (
        ledger("local", copies[:-1]),
        ledger("centre", (copies[-1],), offset=(-1, 1)),
    ))
    assert result.window.receipts[OUTCOME].first_bounds == (EXPIRY - 1, EXPIRY + 1)
    assert result.status == "unknown"


@pytest.mark.parametrize("offset,expected", [(0, "compatible"), (1, "incompatible")])
def test_validity_arrival_at_expiry_and_one_tick_late(evidence, offset, expected):
    source, copies = evidence
    attempt = copy(OUTCOME, "later", EXPIRY - 1, EXPIRY + offset)
    result = check(source, (ledger("local", (*copies[:-1], attempt), coverage=((0, EXPIRY + 2),)),))
    assert result.status == expected
    assert result.window.exact_outcome == "compatible"


def test_exact_outcome_spacing_and_split_conditions_are_preserved(evidence):
    source, copies = evidence
    shifted = (*source[:-1], source[-1]._replace(utc_bounds=point(CUTOFF + 300_001)))
    assert check(shifted, (ledger("local", copies),)).window.exact_outcome == "incompatible"
    assert check(source, (ledger("local", copies),), previous_cutoff=CUTOFF - 59_999).status == "incompatible"
    assert check(source, (ledger("local", copies),), split_stop=EXPIRY).status == "incompatible"


def test_rejects_ambiguous_identity_and_malformed_path_metadata(evidence):
    source, copies = evidence
    local = ledger("local", copies)
    for bad_source in (
        (*source, source[0]),
        (source[0]._replace(series_id="other-generation"), *source[1:]),
        (source[0]._replace(utc_bounds=(False, 5)), *source[1:]),
        (source[0]._replace(valid=1), *source[1:]),
    ):
        with pytest.raises(ValueError):
            check(bad_source, (local,))
    for bad_receivers in (
        (),
        (local, local),
        (local._replace(series_id="other-generation"),),
        (ledger("local", (*copies, copies[0])),),
        (ledger("local", copies, coverage=((1, 0),)),),
        (ledger("local", copies, offset=(1, -1)),),
        (ledger("local", (*copies, copy("foreign-epoch", "malformed", 2, True))),),
    ):
        with pytest.raises(ValueError):
            check(source, bad_receivers)
    with pytest.raises(ValueError, match="distinct"):
        screen_paired_ledgers(
            SERIES, HISTORY, HISTORY[-1], source=source, receivers=(local,), receiver_roster_complete=True, **OPTIONS,
        )


GRID = ObservationGrid(0, EXPIRY + 1, 0, 30_000)


def check_grid(source, receivers, *, grid=GRID, **overrides):
    settings = dict(receiver_roster_complete=True, **OPTIONS) | overrides
    return screen_regular_ledger_window(SERIES, grid, source=source, receivers=receivers, **settings)


def test_first_receipt_requires_precedence_and_continuous_coverage(evidence):
    source, copies = evidence
    local = ledger("local", copies)
    gap = ledger("second", coverage=((0, EXPIRY),))
    tied = ledger("second", (copy(OUTCOME, "tied", EXPIRY),))
    for other in (gap, tied):
        result = check_grid(source, (local, other))
        assert result.status == "compatible"
        assert result.first_receipt_status == "unknown"
        assert result.paired.unattributed_receipt_ids == (OUTCOME,)
        assert result.paired.window.receipts[OUTCOME].first_bounds == point(EXPIRY)

    bounded = copies[-1]._replace(value_bounds=(EXPIRY - 2, EXPIRY), validity_bounds=(EXPIRY - 1, EXPIRY))
    resolved = check_grid(source, (ledger("local", (*copies[:-1], bounded)), ledger("second")))
    assert resolved.status == resolved.first_receipt_status == "compatible"
    assert resolved.paired.unattributed_receipt_ids == ()
    assert resolved.paired.window.receipts[OUTCOME].first_bounds == (EXPIRY - 1, EXPIRY)


def test_first_receipt_status_preserves_invalid_missing_and_unresolved_slots(evidence):
    source, copies = evidence
    local = ledger("local", copies)
    roster_incomplete = check_grid(source, (local,), receiver_roster_complete=False)
    assert roster_incomplete.status == "compatible"
    assert roster_incomplete.first_receipt_status == "unknown"
    assert roster_incomplete.paired.unattributed_receipt_ids == (*HISTORY, OUTCOME)

    unknown = check_grid(source[1:], (local,))
    first_tick = source[0].utc_bounds[0]
    missing = check_grid(source[1:], (local,), source_journal_coverage=((first_tick, first_tick + 1),))
    invalid = check_grid((source[0]._replace(valid=False), *source[1:]), (local,))
    off_grid = check_grid(source, (local,), cutoff=CUTOFF + 1)
    assert unknown.first_receipt_status == "unknown"
    assert missing.first_receipt_status == invalid.first_receipt_status == off_grid.first_receipt_status == "incompatible"


def _run_cli(document, *args):
    return subprocess.run(
        [sys.executable, "-B", "-m", "scripts.eval.paired_ledger_screen", *args],
        input=document, text=True, capture_output=True, check=False,
    )


@pytest.fixture
def witness(evidence):
    source, copies = evidence
    return {
        "series_id": SERIES, "grid": GRID._asdict(), "cutoff": CUTOFF,
        "split_span": [0, EXPIRY + 1], "ticks_per_second": OPTIONS["ticks_per_second"],
        "receiver_roster_complete": True, "source": [row._asdict() for row in source],
        "receivers": [{
            "series_id": SERIES, "receiver_id": "local", "ledger_coverage_spans": [[0, EXPIRY + 2]],
            "copies": [attempt._asdict() for attempt in copies],
        }],
    }


@pytest.mark.parametrize("case, timing, first", [
    ("complete", "compatible", "compatible"),
    ("unknown_receiver_clock", "compatible", "unknown"),
    ("late_validity", "incompatible", "incompatible"),
    ("unknown_source_tag", "unknown", "unknown"),
    ("unknown_history_and_late_outcome", "incompatible", "incompatible"),
])
def test_cli_reports_source_review_separately_from_deadline(witness, case, timing, first):
    if case == "unknown_receiver_clock":
        witness["receivers"].append({
            "series_id": SERIES, "receiver_id": "remote", "copies": [],
            "ledger_coverage_spans": [[0, EXPIRY + 2]], "ledger_clock_offset": [None, None],
        })
    elif case in ("late_validity", "unknown_history_and_late_outcome"):
        witness["receivers"][0]["copies"][-1]["validity_bounds"] = point(EXPIRY + 1)
        if case == "unknown_history_and_late_outcome":
            witness["source"].pop(0)
    elif case == "unknown_source_tag":
        witness["source"].pop()
        witness["receivers"][0]["copies"][-1]["validity_bounds"] = point(EXPIRY + 1)
    run = _run_cli(json.dumps(witness))
    assert run.returncode == 0, run.stderr
    report = json.loads(run.stdout)
    assert report["timing_status"] == timing
    assert report["first_receipt_status"] == first
    if case == "unknown_source_tag":
        assert report["slots"][-1] == {"tick": CUTOFF + 300_000, "status": "unknown", "record_id": None}
        assert list(report["receipts"]) == list(HISTORY)
    elif case == "unknown_history_and_late_outcome":
        assert report["slots"][0] == {"tick": 390_000, "status": "unknown", "record_id": None}
        assert HISTORY[0] not in report["receipts"]
        assert report["receipts"][OUTCOME]["deadline_status"] == "late"
    elif case == "unknown_receiver_clock":
        assert report["unattributed_receipt_ids"] == [*HISTORY, OUTCOME]
        assert report["receipts"][OUTCOME]["deadline_status"] == "on_time"
        assert report["receipts"][OUTCOME]["first_copy"] is None
    else:
        assert report["unattributed_receipt_ids"] == []
        assert report["receipts"][OUTCOME]["first_copy"] == ["local", "first"]


def test_cli_refuses_duplicate_metadata_keys_and_non_metadata_fields(witness):
    bad_field = witness | {"observations": [42]}
    for document in ('{"cutoff": 0, "cutoff": 600}', json.dumps(bad_field)):
        run = _run_cli(document)
        assert run.returncode == 2
        assert run.stdout == ""


@pytest.mark.parametrize("field,unknown_timing", [
    ("ledger_clock_offset", "compatible"),
    ("receipt_clock_offset", "unknown"),
])
def test_cli_distinguishes_omitted_unknown_and_malformed_clock_offsets(witness, field, unknown_timing):
    receiver = witness["receivers"][0]
    omitted = _run_cli(json.dumps(witness))
    assert omitted.returncode == 0, omitted.stderr
    baseline = json.loads(omitted.stdout)
    assert baseline["timing_status"] == baseline["first_receipt_status"] == "compatible"

    receiver[field] = [0, 0]
    utc = _run_cli(json.dumps(witness))
    assert utc.returncode == 0, utc.stderr
    assert json.loads(utc.stdout) == baseline

    receiver[field] = [None, None]
    unknown = _run_cli(json.dumps(witness))
    assert unknown.returncode == 0, unknown.stderr
    unknown_report = json.loads(unknown.stdout)
    assert unknown_report["timing_status"] == unknown_timing
    assert unknown_report["first_receipt_status"] == "unknown"

    receiver[field] = None
    malformed = _run_cli(json.dumps(witness))
    assert (malformed.returncode, malformed.stdout) == (2, "")
    assert f"{field} must be an array of two bounds" in malformed.stderr


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_cli_rejects_non_json_clock_constants_before_geometry_screen(witness, constant):
    witness["cutoff"] += 1  # This window would skip timing checks for the supplied copy.
    witness["receivers"][0]["copies"][0]["value_bounds"] = ["invalid-constant", None]
    run = _run_cli(json.dumps(witness).replace('"invalid-constant"', constant))
    assert (run.returncode, run.stdout) == (2, "")
    assert f"Invalid JSON constant: {constant}" in run.stderr


def test_cli_explains_each_receiver_without_changing_window_verdicts(witness):
    covered = {"series_id": SERIES, "ledger_coverage_spans": [[0, EXPIRY + 2]], "copies": []}
    witness["receivers"].extend((
        covered | {"receiver_id": "missing"},
        covered | {"receiver_id": "uncovered", "ledger_clock_offset": [None, None]},
        covered | {"receiver_id": "relay", "receipt_clock_offset": [1, 1], "copies": [
            copy(HISTORY[-1], "forwarded", CUTOFF)._asdict(),
            copy(OUTCOME, "forwarded", EXPIRY)._asdict(),
        ]},
    ))
    document = json.dumps(witness)
    ordinary = _run_cli(document)
    explained = _run_cli(document, "--explain-receivers")
    assert ordinary.returncode == explained.returncode == 0, (ordinary.stderr, explained.stderr)
    report = json.loads(explained.stdout)
    details = report.pop("receiver_evidence")
    assert report == json.loads(ordinary.stdout)
    assert report["timing_status"] == "compatible"
    assert report["first_receipt_status"] == "unknown"
    assert details["roster_complete"] is True
    assert tuple(details["by_original"]) == (*HISTORY, OUTCOME)

    for original, deadline, observation in ((HISTORY[-1], CUTOFF, CUTOFF), (OUTCOME, EXPIRY, CUTOFF + 300_000)):
        assert details["by_original"][original] == {
            "local": {"deadline_status": "on_time", "first_bounds": [deadline, deadline], "first_copy_id": "first"},
            "missing": {"deadline_status": "missing", "first_bounds": [EXPIRY + 2, None], "first_copy_id": None},
            "uncovered": {"deadline_status": "unknown", "first_bounds": [observation, None], "first_copy_id": None},
            "relay": {"deadline_status": "late", "first_bounds": [deadline + 1, deadline + 1],
                      "first_copy_id": "forwarded"},
        }


@pytest.mark.parametrize("resolved", [False, True])
def test_cli_explains_only_joined_originals_with_incomplete_roster(witness, resolved):
    witness["receiver_roster_complete"] = False
    witness["source"] = witness["source"][-1:] if resolved else []
    run = _run_cli(json.dumps(witness), "--explain-receivers")
    assert run.returncode == 0, run.stderr
    report = json.loads(run.stdout)
    expected = {OUTCOME: {"local": {
        "deadline_status": "on_time", "first_bounds": [EXPIRY, EXPIRY], "first_copy_id": "first",
    }}} if resolved else {}
    assert report["first_receipt_status"] == "unknown"
    assert report["receiver_evidence"] == {"roster_complete": False, "by_original": expected}
    if resolved:
        assert report["receipts"][OUTCOME]["first_copy"] is None


def test_grid_derives_ids_from_tags_and_preserves_receipt_timing(evidence):
    source, copies = evidence
    shifted = tuple(row._replace(utc_bounds=point(row.utc_bounds[0] + 17)) for row in source)
    shifted_copies = tuple(copy(a.record_id, a.copy_id, a.value_bounds[0] + 17) for a in copies)
    readers = (ledger("live", shifted_copies, coverage=((0, EXPIRY + 18),)),)
    settings = dict(cutoff=CUTOFF + 17, split_stop=EXPIRY + 18)
    result = check_grid(reversed(shifted), readers, grid=GRID._replace(anchor=17), **settings)
    assert result.status == "compatible"
    assert result.paired == check(shifted, readers, **settings)
    assert tuple(slot.record_id for slot in result.slots) == (*HISTORY, OUTCOME)
    assert tuple(slot.tick for slot in result.slots) == tuple(row.utc_bounds[0] for row in shifted)


@pytest.mark.parametrize("slot_index", range(9))
def test_absent_required_tag_is_unknown_or_missing_by_source_coverage(evidence, slot_index):
    source, copies = evidence
    target = source[slot_index].utc_bounds[0]
    remaining = (*source[:slot_index], *source[slot_index + 1:])
    # A receipt with the expected timestamp does not establish source identity.
    readers = (ledger("live", copies),)
    uncovered = check_grid(remaining, readers, source_journal_coverage=((0, target), (target + 1, EXPIRY)))
    assert uncovered.status == "unknown"
    assert uncovered.slots[slot_index] == (target, "unknown", None)
    covered = check_grid(remaining, readers, source_journal_coverage=((target, target + 1),))
    assert covered.status == "incompatible"
    assert covered.slots[slot_index] == (target, "missing", None)
    remaining_ids = [row.record_id for row in remaining]
    assert list(uncovered.paired.window.receipts) == list(covered.paired.window.receipts) == remaining_ids
    assert covered.first_receipt_status == "incompatible"


def test_partial_coverage_preserves_missing_transfer_and_unknown_first_copy(evidence):
    source, copies = evidence
    unknown = HISTORY[0]
    transfer = HISTORY[1]
    readers = (ledger("live", copies[2:]),)
    result = check_grid(source[1:], readers)
    assert result.first_receipt_status == "incompatible"
    assert result.slots[0].status == "unknown"
    assert unknown not in result.paired.window.receipts
    assert result.paired.window.receipts[transfer].deadline_timing.receipt == "missing"
    assert result.paired.unattributed_receipt_ids == (transfer,)

    no_receiver_rows = check_grid(source[1:], (), receiver_roster_complete=False)
    assert no_receiver_rows.first_receipt_status == "unknown"
    assert no_receiver_rows.slots == result.slots
    assert no_receiver_rows.paired is None


def test_grid_cannot_replace_an_invalid_history_epoch_with_an_older_one(evidence):
    source, copies = evidence
    older = source[0]._replace(record_id="older", utc_bounds=point(360_000))
    index = 3
    invalid = source[index]._replace(valid=False)
    selected = (older, *source[:index], *source[index + 1:])
    rows = (*selected, invalid)
    readers = (ledger("live", (copy("older", "first", 360_000), *copies)),)
    explicit = screen_paired_ledgers(
        SERIES, tuple(row.record_id for row in selected[:-1]), OUTCOME,
        source=selected, receivers=readers, receiver_roster_complete=True, **OPTIONS,
    )
    assert explicit.status == "compatible"
    result = check_grid(rows, readers)
    assert result.status == "incompatible"
    assert result.slots[index].record_id == invalid.record_id
    assert result.slots[index].status == "invalid"
    assert "older" not in result.paired.window.credit_ids_by_age


@pytest.mark.parametrize("bounds", [(None, None), (390_000, 390_001), (390_001, 390_002)])
@pytest.mark.parametrize("partial", [True, False])
def test_grid_rejects_copy_of_certified_capture_gap_before_resolving_slots(evidence, bounds, partial):
    source, copies = evidence
    gap = source[0]._replace(utc_bounds=bounds, captured=False, valid=None)
    rows = (gap, *source[1:]) if partial else (gap,)
    with pytest.raises(ValueError, match="certified observation gap"):
        check_grid(rows, (ledger("live", copies),))

    # An unknown capture verdict leaves the slot unresolved when receipt timing is possible.
    result = check_grid(
        (gap._replace(captured=None), *rows[1:]), (ledger("live", copies, offset=(0, 1)),),
    )
    assert result.status == result.first_receipt_status == "unknown"
    assert result.slots[0] == (390_000, "unknown", None)


@pytest.mark.parametrize("component", ["value_bounds", "validity_bounds"])
@pytest.mark.parametrize("original_id,bounds", [
    (HISTORY[0], (390_000, 390_001)),
    ("earlier-unselected-original", (360_000, 360_000)),
    ("later-unselected-original", (930_000, None)),
])
def test_rejects_proven_early_copy_even_when_original_has_no_required_slot(component, original_id, bounds):
    earliest, _ = bounds
    source = SourceEpoch(SERIES, original_id, bounds, True, True)
    attempt = copy(original_id, "first", earliest)._replace(**{component: point(earliest - 3)})

    with pytest.raises(ValueError, match=rf"{component}.*live.*{original_id}.*earliest observation"):
        check_grid((source,), (ledger("live", (attempt,), offset=(0, 2)),))


@pytest.mark.parametrize("observation_bounds,offset", [
    ((390_000, 390_001), (0, 3)),
    ((390_000, 390_001), (0, None)),
    ((None, 390_001), (0, 0)),
])
def test_unproven_early_copy_keeps_required_tag_unknown(observation_bounds, offset):
    source = SourceEpoch(SERIES, HISTORY[0], observation_bounds, True, True)
    attempt = copy(HISTORY[0], "first", 389_997)
    result = check_grid((source,), (ledger("live", (attempt,), offset=offset),))
    assert result.first_receipt_status == "unknown"
    assert result.slots[0] == (390_000, "unknown", None)


def test_cli_checks_early_receipt_using_copy_clock_and_reports_the_join(witness):
    source = witness["source"][0]
    source["utc_bounds"] = [390_000, 390_001]
    witness["source"] = [source]
    receiver = witness["receivers"][0]
    first = receiver["copies"][0]
    first["validity_bounds"] = [389_997, 389_997]
    receiver["copies"] = [first]
    receiver["ledger_clock_offset"] = [0, 3]
    receiver["receipt_clock_offset"] = [0, 2]

    rejected = _run_cli(json.dumps(witness), "--explain-receivers")
    assert (rejected.returncode, rejected.stdout) == (2, "")
    assert "validity_bounds on receiver 'local' for original 'epoch-0', copy 'first'" in rejected.stderr

    receiver["receipt_clock_offset"] = [0, 3]
    admitted = _run_cli(json.dumps(witness), "--explain-receivers")
    assert admitted.returncode == 0, admitted.stderr
    report = json.loads(admitted.stdout)
    assert report["first_receipt_status"] == "unknown"
    assert report["receiver_evidence"]["by_original"] == {}


def test_cli_validates_receivers_when_no_original_ids_are_resolved(witness):
    receiver = witness["receivers"][0]
    for receivers, expected_error in (
        ([receiver, receiver], "Expected unique nonempty receiver IDs"),
        ([receiver | {"ledger_coverage_spans": [[10, 10]]}], "ledger coverage span"),
        ([receiver | {"receipt_clock_offset": [1, 0]}], "clock offset"),
        ([receiver | {"copies": [receiver["copies"][0], receiver["copies"][0]]}], "Duplicate receipt copy"),
    ):
        run = _run_cli(json.dumps(witness | {"source": [], "receivers": receivers}))
        assert run.returncode == 2
        assert run.stdout == ""
        assert expected_error in run.stderr


def test_clock_bounds_can_neither_supply_a_tag_nor_hide_ambiguity(evidence):
    source, copies = evidence
    current = source[-2]
    bounded = current._replace(utc_bounds=(CUTOFF - 1, CUTOFF))
    remaining = (*source[:-2], bounded, source[-1])
    readers = (ledger("live", copies),)
    diagnostic = check_grid(remaining, readers, source_journal_coverage=((0, EXPIRY),))
    assert diagnostic.status == "unknown"
    assert diagnostic.slots[-2] == (CUTOFF, "unknown", None)
    conflict = check_grid((*source, bounded._replace(record_id="unresolved")), readers)
    assert conflict.status == "unknown"
    assert conflict.slots[-2] == (CUTOFF, "ambiguous", None)


@pytest.mark.parametrize("grid,options", [
    (GRID, {"cutoff": CUTOFF + 1}),
    (GRID, {"split_start": 390_001}),
    (GRID, {"split_stop": EXPIRY}),
    (GRID, {"previous_cutoff": CUTOFF - 59_999}),
    (GRID._replace(stop=CUTOFF + 300_000), {}),
    (GRID._replace(period=40_000), {}),
    (GRID._replace(period=60_000), {}),
])
def test_impossible_grid_exits_before_reading_any_ledger(grid, options):
    def unread():
        pytest.fail("Ledger consumed for an impossible window")
        yield

    result = check_grid(unread(), unread(), grid=grid, **options)
    assert result.status == "incompatible"
    assert result.paired is None and result.slots == ()


def test_grid_rejects_duplicate_and_off_grid_source_tags(evidence):
    source, copies = evidence
    extra = source[0]._replace(record_id="extra")
    with pytest.raises(ValueError, match="two source originals"):
        check_grid((*source, extra), (ledger("live", copies),))
    with pytest.raises(ValueError, match="declared grid and split"):
        check_grid((*source, extra._replace(utc_bounds=point(390_001))), (ledger("live", copies),))


def test_outcome_cannot_be_replaced_by_the_next_epoch(evidence):
    source, copies = evidence
    following = SourceEpoch(SERIES, "next", point(930_000), True, True)
    assert check_grid(
        (*source[:-1], following), (ledger("live", copies),), source_journal_coverage=((900_000, 930_000),),
    ).slots[-1] == (900_000, "missing", None)
