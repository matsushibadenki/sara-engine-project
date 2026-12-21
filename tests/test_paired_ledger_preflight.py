"""Exercise separate synthetic source and receiver exports."""

import pytest

from sara_engine.evaluation.history_credit_timing import screen_history_credit
from sara_engine.evaluation.paired_ledger_preflight import ReceiverLedger, SourceEpoch, screen_paired_ledgers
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
