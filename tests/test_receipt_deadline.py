from itertools import combinations, combinations_with_replacement, product

import pytest

from sara_engine.evaluation.calendar_slot_ceiling import ReceiptDelayEnvelope, catalogued_arrival_capacity
from sara_engine.evaluation.receipt_deadline import (
    MultiReceiverRecordEvidence,
    NativeObservationEvidence,
    ReceiptCopyEvidence,
    ReceiptRecordEvidence,
    ReceiverReceiptEvidence,
    bounded_exact_pair_receipt_timing,
    bounded_receipt_deadline_status,
    delayed_pair_timing,
    exact_pair_receipt_timing,
    first_complete_receipt_across_receivers,
    first_complete_receipt_timing,
    integration_receipt_timing,
    multi_receiver_arrival_envelopes,
    receipt_arrival_envelopes,
    receipt_deadline_status,
    record_receipt_timing,
)


@pytest.mark.parametrize("record_window,valid,value_bounds,validity_bounds,expected", [
    ((120_000, 180_000), True, (None, 180_000), (None, 180_000),
     (True, "on_time", "on_time", True)),
    ((120_000, 180_000), True, (None, 180_000), (180_001, 180_001),
     (True, "on_time", "late", False)),
    ((120_000, 180_000), True, (180_001, 180_001), (None, 180_000),
     (True, "late", "on_time", False)),
    ((120_000, 180_000), True, (None, 180_000), (None, 180_001),
     (True, "on_time", "unknown", False)),
    ((120_000, 180_000), None, (None, 180_000), (None, None),
     (True, "on_time", "unknown", False)),
    ((120_000, 180_000), False, (None, 180_000), (None, 180_000),
     (True, "on_time", "on_time", False)),
    ((120_001, 180_000), True, (None, 180_000), (None, 180_000),
     (False, "on_time", "on_time", False)),
    ((0, 180_000), True, (None, 180_000), (None, 180_000),
     (False, "on_time", "on_time", False)),
    ((0, 240_000), True, (None, None), (None, None),
     (False, "late", "late", False)),
])
def test_end_tag_requires_exact_window_and_independent_timely_validity(
    record_window, valid, value_bounds, validity_bounds, expected,
):
    result = integration_receipt_timing(
        120_000, 180_000, record_window=record_window, valid=valid,
        value_bounds=value_bounds, validity_bounds=validity_bounds,
    )
    assert (result.exact_window, result.value_receipt, result.validity_receipt, result.verified) == expected
    assert result.valid is valid


@pytest.mark.parametrize("start,cutoff,record_window,valid,value_bounds,validity_bounds", [
    (False, 180, (120, 180), True, (None, 180), (None, 180)),
    (180, 180, (120, 180), True, (None, 180), (None, 180)),
    (120, 180, (True, 180), True, (None, 180), (None, 180)),
    (120, 180, (180, 180), True, (None, 180), (None, 180)),
    (120, 180, (120, 180), 1, (None, 180), (None, 180)),
    (120, 180, (120, 180), True, (None, 179), (None, 180)),
    (120, 180, (120, 180), True, (None, 180), (None, 179)),
])
def test_integration_rejects_malformed_windows_and_backdated_availability(
    start, cutoff, record_window, valid, value_bounds, validity_bounds,
):
    with pytest.raises(ValueError):
        integration_receipt_timing(
            start, cutoff, record_window=record_window, valid=valid,
            value_bounds=value_bounds, validity_bounds=validity_bounds,
        )


@pytest.mark.parametrize("input_earliest,validity_bounds,expected", [
    (179_999, (None, 180_000), "on_time"),
    (180_000, (None, 180_000), "on_time"),
    (180_000, (None, None), "unknown"),
    (180_001, (None, None), "late"),
    (240_000, (None, 240_000), "late"),
])
def test_validity_input_bound_keeps_count_availability_separate(
    input_earliest, validity_bounds, expected,
):
    result = integration_receipt_timing(
        120_000, 180_000, record_window=(120_000, 180_000), valid=True,
        value_bounds=(None, 180_000), validity_bounds=validity_bounds,
        validity_input_not_before=input_earliest,
    )
    assert result.exact_window
    assert result.value_receipt == "on_time"
    assert result.validity_receipt == expected
    assert result.verified is (expected == "on_time")


def test_validity_rejects_receipt_before_a_required_future_input():
    with pytest.raises(ValueError, match="availability cannot precede"):
        integration_receipt_timing(
            120, 180, record_window=(120, 180), valid=True,
            value_bounds=(None, 180), validity_bounds=(None, 239),
            validity_input_not_before=240,
        )


@pytest.mark.parametrize("bound", [True, 180.0, "180"])
def test_validity_input_bound_requires_integer_ticks(bound):
    with pytest.raises(ValueError, match="validity input bound"):
        integration_receipt_timing(
            120, 180, record_window=(120, 180), valid=None, validity_input_not_before=bound,
        )


@pytest.mark.parametrize("captured,ledger_complete,expected", [
    (False, True, (False, "missing")),
    (True, True, (True, "missing")),
    (None, True, (None, "missing")),
    (True, False, (True, "unknown")),
])
def test_empty_receipt_ledger_leaves_independent_capture_verdict_intact(
    captured, ledger_complete, expected,
):
    assert record_receipt_timing(
        "record", 900, 1000, captured=captured, copies=(), ledger_complete=ledger_complete,
    ) == expected


def test_receipt_copy_matching_keeps_late_replay_separate_from_timely_delivery():
    original = ReceiptCopyEvidence("record", "first", (None, 1000), (None, 1000))
    replay = ReceiptCopyEvidence("record", "replay", (1001, 1001), (1001, 1001))
    for copies in ((original, replay), (replay, original)):
        assert record_receipt_timing(
            "record", 1000, 1000, captured=True, copies=copies,
        ) == (True, "on_time")
    assert record_receipt_timing(
        "record", 1000, 1000, captured=True, copies=(replay,),
    ) == (True, "unknown")
    assert record_receipt_timing(
        "record", 1000, 1000, captured=True, copies=(replay,), ledger_complete=True,
    ) == (True, "late")


def test_receipt_copy_matching_never_combines_components_from_different_copies():
    timely = (None, 1000)
    late = (1001, 1001)
    copies = (
        ReceiptCopyEvidence("record", "value-first", timely, late),
        ReceiptCopyEvidence("record", "validity-first", late, timely),
    )
    assert record_receipt_timing(
        "record", 1000, 1000, captured=True, copies=copies, ledger_complete=True,
    ) == (True, "late")


@pytest.mark.parametrize("captured,copies,error", [
    (True, (ReceiptCopyEvidence("other", "second", (0, 10), (0, 10)),), "same source record"),
    (True, (ReceiptCopyEvidence("record", "first", (0, 10), (0, 10)),), "unique"),
    (False, (), "observation gap"),
    (True, (ReceiptCopyEvidence("record", "second", (None, 8), (None, 10)),), "cannot precede"),
    (True, (ReceiptCopyEvidence("record", "second", (None, 10), (None, 8)),), "cannot precede"),
])
def test_receipt_copy_matching_rejects_conflicting_or_backdated_evidence(captured, copies, error):
    timely = ReceiptCopyEvidence("record", "first", (9, 10), (9, 10))
    with pytest.raises(ValueError, match=error):
        record_receipt_timing("record", 9, 10, captured=captured, copies=(timely, *copies))


@pytest.mark.parametrize("offset,expected", [
    ((0, 0), "on_time"),
    ((-5, 0), "on_time"),
    ((-5, 1), "unknown"),
    ((1, 1), "late"),
    ((None, 0), "on_time"),
    ((1, None), "late"),
    ((None, None), "unknown"),
])
def test_first_complete_receipt_preserves_cutoff_with_receiver_clock_offset(offset, expected):
    copy = ReceiptCopyEvidence("record", "copy", (995, 995), (1000, 1000))
    assert record_receipt_timing(
        "record", 990, 1000, captured=True, copies=(copy,), ledger_complete=True,
        receipt_clock_offset=offset,
    ) == (True, expected)


def test_first_complete_receipt_checks_event_order_after_clock_conversion():
    copy = ReceiptCopyEvidence("record", "copy", (950, 950), (955, 955))
    assert record_receipt_timing(
        "record", 990, 1000, captured=True, copies=(copy,), receipt_clock_offset=(40, 45),
    ) == (True, "on_time")
    with pytest.raises(ValueError, match="cannot precede"):
        record_receipt_timing(
            "record", 990, 1000, captured=True, copies=(copy,), receipt_clock_offset=(30, 39),
        )


@pytest.mark.parametrize("offset", [(1, 0), (True, 0), [0, 1], (0,)])
def test_first_complete_receipt_validates_clock_offset_even_for_empty_ledger(offset):
    with pytest.raises(ValueError, match="clock offset"):
        record_receipt_timing(
            "record", 990, 1000, captured=True, copies=(), ledger_complete=True,
            receipt_clock_offset=offset,
        )


def test_unknown_clock_offset_cannot_hide_inverted_receipt_bounds():
    copy = ReceiptCopyEvidence("record", "copy", (991, 990), (1000, 1000))
    with pytest.raises(ValueError, match="availability"):
        record_receipt_timing(
            "record", 990, 1000, captured=True, copies=(copy,),
            receipt_clock_offset=(None, None),
        )


@pytest.mark.parametrize("horizon,expected", [
    (None, ((True, "on_time"), (995, 1000), None)),
    (998, ((True, "on_time"), (999, 1000), None)),
    (999, ((True, "on_time"), (1000, 1000), None)),
    (1000, ((True, "on_time"), (1000, 1000), "original")),
])
def test_first_copy_requires_exhaustive_coverage_through_its_completion(horizon, expected):
    original = ReceiptCopyEvidence("record", "original", (992, 992), (997, 997))
    replay = ReceiptCopyEvidence("record", "replay", (1000, 1010), (1000, 1010))
    for copies in ((original, replay), (replay, original)):
        assert first_complete_receipt_timing(
            "record", 995, 1000, captured=True, copies=iter(copies),
            ledger_complete_through=horizon, receipt_clock_offset=(3, 3),
        ) == expected


@pytest.mark.parametrize("offset,expected", [
    ((0, 0), ((True, "on_time"), (1000, 1000), None)),
    ((-1, 1), ((True, "unknown"), (999, 1001), None)),
    ((None, 0), ((True, "on_time"), (990, 1000), None)),
    ((0, None), ((True, "unknown"), (1000, None), None)),
])
def test_first_copy_keeps_equal_batch_receipts_and_uncertain_clock_separate(offset, expected):
    copies = (
        ReceiptCopyEvidence("record", "first", (995, 995), (1000, 1000)),
        ReceiptCopyEvidence("record", "second", (1000, 1000), (995, 995)),
    )
    assert first_complete_receipt_timing(
        "record", 990, 1000, captured=True, copies=copies,
        ledger_complete_through=1002, receipt_clock_offset=offset,
    ) == expected


@pytest.mark.parametrize("captured,horizon,expected", [
    (False, 1000, ((False, "missing"), (None, None), None)),
    (True, 1000, ((True, "missing"), (1001, None), None)),
    (None, 999, ((None, "unknown"), (1000, None), None)),
    (None, 800, ((None, "unknown"), (990, None), None)),
])
def test_first_copy_leaves_capture_gaps_independent_of_empty_receipt_ledgers(captured, horizon, expected):
    assert first_complete_receipt_timing(
        "record", 990, 1000, captured=captured, copies=(), ledger_complete_through=horizon,
    ) == expected


def test_first_copy_does_not_merge_separate_value_and_validity_deliveries():
    copies = (
        ReceiptCopyEvidence("record", "value-first", (1000, 1000), (1001, 1001)),
        ReceiptCopyEvidence("record", "validity-first", (1002, 1002), (1000, 1000)),
    )
    assert first_complete_receipt_timing(
        "record", 1000, 1000, captured=True, copies=copies, ledger_complete_through=1001,
    ) == ((True, "late"), (1001, 1001), "value-first")


@pytest.mark.parametrize("second_clock,expected", [
    ((-2, -2), ((True, "on_time"), (998, 998), ("west", "original"))),
    ((0, 0), ((True, "on_time"), (1000, 1000), None)),
    ((0, 2), ((True, "on_time"), (1000, 1000), None)),
    ((1, 2), ((True, "on_time"), (1000, 1000), ("east", "original"))),
])
def test_first_copy_across_receivers_accounts_for_each_clock(second_clock, expected):
    paths = (
        ReceiverReceiptEvidence(
            "east", (ReceiptCopyEvidence("record", "original", (995, 995), (997, 997)),),
            ((980, 998),), (3, 3), (3, 3),
        ),
        ReceiverReceiptEvidence(
            "west", (ReceiptCopyEvidence("record", "original", (997, 997), (1000, 1000)),),
            ((980, 1004),), receipt_clock_offset=second_clock,
        ),
    )
    for receivers in (paths, paths[::-1]):
        assert first_complete_receipt_across_receivers(
            "record", 990, 1000, captured=True, receivers=iter(receivers), receiver_roster_complete=True,
        ) == expected


@pytest.mark.parametrize("covered,roster,late,expected", [
    (True, True, True, ((True, "late"), (601, 601), ("east", "replay"))),
    (False, True, True, ((True, "unknown"), (600, 601), None)),
    (True, False, True, ((True, "unknown"), (600, 601), None)),
    (True, True, False, ((True, "on_time"), (600, 600), ("east", "replay"))),
    (False, True, False, ((True, "on_time"), (600, 600), None)),
    (True, False, False, ((True, "on_time"), (600, 600), None)),
])
def test_receiver_gap_or_unlisted_receiver_preserves_capacity(covered, roster, late, expected):
    receipt_tick = 601 if late else 600
    copy = ReceiptCopyEvidence("outcome", "replay", (receipt_tick, receipt_tick), (receipt_tick, receipt_tick))
    # Clock uncertainty removes the first UTC tick from one receiver's coverage.
    ledger_offset = (0, 0 if covered else 1)
    paths = (
        ReceiverReceiptEvidence("east", (copy,), ((600, 602),)),
        ReceiverReceiptEvidence("west", (), ((600, 602),), ledger_clock_offset=ledger_offset),
    )
    assert first_complete_receipt_timing(
        "outcome", 600, 600, captured=True, copies=(copy,), ledger_coverage_spans=((600, 602),),
    ).deadline_timing.receipt == ("late" if late else "on_time")

    receipt = first_complete_receipt_across_receivers(
        "outcome", 600, 600, captured=True, receivers=paths, receiver_roster_complete=roster,
    )
    assert receipt == expected
    envelopes = (ReceiptDelayEnvelope(0, 1, 0), ReceiptDelayEnvelope(600, 601, receipt.first_bounds[0]))
    expected_capacity = (0, 0) if covered and roster and late else (1, 1)
    assert catalogued_arrival_capacity(envelopes, 0, 601, catalogue_scope=((0, 601),)) == expected_capacity


def test_receivers_cannot_supply_half_a_copy_and_capture_stays_separate():
    paths = (
        ReceiverReceiptEvidence(
            "east", (ReceiptCopyEvidence("record", "copy", (0, 0), (1, 1)),), ((0, 3),),
        ),
        ReceiverReceiptEvidence(
            "west", (ReceiptCopyEvidence("record", "copy", (1, 1), (0, 0)),), ((0, 3),),
        ),
    )
    assert first_complete_receipt_across_receivers(
        "record", 0, 0, captured=True, receivers=paths, receiver_roster_complete=True,
    ) == ((True, "late"), (1, 1), None)
    empty_paths = tuple(path._replace(copies=()) for path in paths)
    assert first_complete_receipt_across_receivers(
        "record", 0, 0, captured=None, receivers=empty_paths, receiver_roster_complete=True,
    ) == ((None, "missing"), (3, None), None)
    assert first_complete_receipt_across_receivers(
        "record", 0, 0, captured=False, receivers=empty_paths, receiver_roster_complete=True,
    ) == ((False, "missing"), (None, None), None)


@pytest.mark.parametrize("receivers,roster,error", [
    ((), True, "at least one"),
    ((("east", ()),), True, "receiver receipt evidence"),
    ((ReceiverReceiptEvidence("", ()),), True, "receiver ID"),
    ((ReceiverReceiptEvidence("east", ()), ReceiverReceiptEvidence("east", ())), True, "receiver ID"),
    ((ReceiverReceiptEvidence("east", ()),), 1, "boolean receiver roster"),
    ((ReceiverReceiptEvidence("east", (
        ReceiptCopyEvidence("another-record", "copy", (0, 0), (0, 0)),
    )),), True, "same source record"),
])
def test_multi_receiver_receipt_rejects_invalid_evidence(receivers, roster, error):
    with pytest.raises(ValueError, match=error):
        first_complete_receipt_across_receivers(
            "record", 0, 0, captured=True, receivers=receivers, receiver_roster_complete=roster,
        )


def test_multi_receiver_first_receipt_matches_enumerated_deliveries():
    ticks = (0, 1, 2)
    coverage_sets = [set(covered) for count in range(4) for covered in combinations(ticks, count)]
    for east_coverage, west_coverage in product(coverage_sets, repeat=2):
        for east_copy, west_copy in product((None, *ticks), repeat=2):
            paths = []
            variants = []
            observed = []
            for receiver_id, covered, known in (
                ("east", east_coverage, east_copy), ("west", west_coverage, west_copy),
            ):
                copies = ()
                if known is not None:
                    copies = (ReceiptCopyEvidence("record", "logged", (known, known), (known, known)),)
                    observed.append((known, receiver_id, "logged"))
                paths.append(ReceiverReceiptEvidence(receiver_id, copies, tuple((t, t + 1) for t in covered)))
                variants.append([None, *((t, receiver_id, "unseen") for t in (*ticks, 3) if t not in covered)])

            first_times = []
            first_ids = set()
            for unseen in product(*variants):
                arrivals = [*observed, *(item for item in unseen if item is not None)]
                first_time = min((arrival[0] for arrival in arrivals), default=None)
                first_times.append(first_time)
                winners = [arrival[1:] for arrival in arrivals if arrival[0] == first_time]
                first_ids.add(winners[0] if len(winners) == 1 else None)
            earliest = min(t for t in first_times if t is not None)
            latest = None if None in first_times else max(first_times)
            first_id = next(iter(first_ids)) if len(first_ids) == 1 else None
            if earliest > 1:
                status = "late" if observed else "missing"
            else:
                status = "on_time" if latest is not None and latest <= 1 else "unknown"
            assert first_complete_receipt_across_receivers(
                "record", 0, 1, captured=True, receivers=paths, receiver_roster_complete=True,
            ) == ((True, status), (earliest, latest), first_id)
            assert list(multi_receiver_arrival_envelopes(
                [MultiReceiverRecordEvidence("record", 0, True, iter(paths), True)],
            )) == [ReceiptDelayEnvelope(0, 1, earliest)]


@pytest.mark.parametrize("scale", (1, 1000))
@pytest.mark.parametrize(
    "obs_delta,receipt_delta,second_path,roster,verified,possible",
    [
        (0, 0, "covered", True, True, True),
        (0, 1, "covered", True, False, False),
        (0, 1, "gap_at_expiry", True, False, True),
        (0, 1, "covered", False, False, True),
        (1, 0, "covered", True, False, False),
    ],
)
def test_exact_pair_and_ceiling_with_multiple_receiving_paths(
    scale, obs_delta, receipt_delta, second_path, roster, verified, possible,
):
    expiry = 600 * scale
    observation = 300 * scale + obs_delta
    completion = expiry + receipt_delta
    east = ReceiverReceiptEvidence(
        "east", (ReceiptCopyEvidence("outcome", "copy", (observation, observation), (completion, completion)),),
        ((observation, expiry + 1),),
    )
    # The west ledger runs two ticks ahead of UTC.
    west_stop = expiry + 1 if second_path == "covered" else expiry
    west = ReceiverReceiptEvidence(
        "west", (), ((observation + 2, west_stop + 2),), ledger_clock_offset=(-2, -2),
    )
    current_copy = ReceiptCopyEvidence("current", "copy", (0, 0), (0, 0))
    records = (
        MultiReceiverRecordEvidence("current", 0, True, (ReceiverReceiptEvidence("east", (current_copy,)),), False),
        MultiReceiverRecordEvidence("outcome", observation, True, (east, west), roster),
    )
    outcome = first_complete_receipt_across_receivers(
        "outcome", observation, expiry, captured=True, receivers=(east, west), receiver_roster_complete=roster,
    )
    timing = delayed_pair_timing(
        0, observation, 0, expiry + 1, current_bounds=(0, 0), outcome_bounds=outcome.first_bounds,
        ticks_per_second=scale, exact_outcome=True,
    )
    assert timing.verified is verified
    current_evidence, outcome_evidence = (
        NativeObservationEvidence("site:sensor:epoch", record, True) for record in records
    )
    joined = exact_pair_receipt_timing(
        current_evidence, outcome_evidence, 0, expiry + 1, ticks_per_second=scale,
    )
    assert joined.timely_valid_pair is verified
    assert joined.exact_outcome_tick is timing.in_outcome_range
    assert joined.current.deadline_timing == (True, "on_time")
    assert joined.current.first_copy is None  # Known timely copy, incomplete roster.
    assert joined.outcome == outcome
    assert joined.outcome.first_copy == (
        ("east", "copy") if second_path == "covered" and roster and not receipt_delta else None
    )
    if obs_delta:
        assert not timing.in_outcome_range and timing.outcome_receipt == "on_time"
        assert delayed_pair_timing(
            0, observation, 0, expiry + 1, current_bounds=(0, 0), outcome_bounds=outcome.first_bounds,
            ticks_per_second=scale,
        ).verified
    if possible and not verified:
        assert timing.in_outcome_range and timing.outcome_receipt == "unknown"
    assert catalogued_arrival_capacity(
        multi_receiver_arrival_envelopes(records), 0, expiry + 1,
        catalogue_scope=((0, expiry + 1),), ticks_per_second=scale, exact_outcome=True,
    ) == (int(possible), int(possible))


def test_multi_receiver_envelopes_preserve_capture_and_catalogue_scope():
    receivers = (ReceiverReceiptEvidence("east", (), ((0, 301),)),)
    unknown_capture = MultiReceiverRecordEvidence("current", 0, None, receivers, False)
    confirmed_gap = MultiReceiverRecordEvidence("outcome", 300, False, receivers, True)
    records = (unknown_capture, confirmed_gap)
    assert list(multi_receiver_arrival_envelopes(records)) == [ReceiptDelayEnvelope(0, 1, 0)]
    for scope, expected in [(((0, 300),), (1, 1)), (((0, 601),), (0, 0))]:
        assert catalogued_arrival_capacity(
            multi_receiver_arrival_envelopes(records), 0, 601, catalogue_scope=scope, exact_outcome=True,
        ) == expected


def test_exact_outcome_can_arrive_on_time_while_current_validity_is_late():
    records = (
        MultiReceiverRecordEvidence("current", 0, True, (ReceiverReceiptEvidence(
            "east", (ReceiptCopyEvidence("current", "copy", (0, 0), (23, 23)),), ((0, 24),),
        ),), True),
        MultiReceiverRecordEvidence("outcome", 300, True, (ReceiverReceiptEvidence(
            "west", (ReceiptCopyEvidence("outcome", "copy", (323, 323), (323, 323)),), ((300, 324),),
        ),), True),
    )
    envelopes = tuple(multi_receiver_arrival_envelopes(records))
    assert envelopes == (ReceiptDelayEnvelope(0, 1, 23), ReceiptDelayEnvelope(300, 301, 323))
    assert delayed_pair_timing(
        0, 300, 0, 601, current_bounds=(23, 23), outcome_bounds=(323, 323), exact_outcome=True,
    ) == (True, "late", "on_time")
    current, outcome = (NativeObservationEvidence("site:sensor:epoch", record, True) for record in records)
    joined = exact_pair_receipt_timing(current, outcome, 0, 601)
    assert joined.current.deadline_timing == (True, "late")
    assert joined.outcome.deadline_timing == (True, "on_time")
    assert not joined.timely_valid_pair
    assert catalogued_arrival_capacity(
        envelopes, 0, 601, catalogue_scope=((0, 601),), exact_outcome=True,
    ) == (0, 0)


def test_multi_receiver_envelopes_reject_duplicate_original_ids_and_wrong_copies():
    empty = (ReceiverReceiptEvidence("east", ()),)
    gap = MultiReceiverRecordEvidence("id", 0, False, empty, True)
    record = MultiReceiverRecordEvidence("id", 1, True, empty, True)
    with pytest.raises(ValueError, match="unique source record ID"):
        list(multi_receiver_arrival_envelopes((gap, record)))

    with pytest.raises(ValueError, match="same source record"):
        list(multi_receiver_arrival_envelopes((record._replace(receivers=(
            ReceiverReceiptEvidence("east", (ReceiptCopyEvidence("other", "copy", (1, 1), (1, 1)),)),
        )),)))


@pytest.fixture
def native_pair():
    def observation(record_id, tick, completion):
        paths = (ReceiverReceiptEvidence(
            "receiver", (ReceiptCopyEvidence(record_id, "copy", (tick, tick), (completion, completion)),),
            ((tick, completion + 1),),
        ),)
        return NativeObservationEvidence(
            "site:sensor:epoch", MultiReceiverRecordEvidence(record_id, tick, True, paths, True), True,
        )

    return observation("current", 0, 0), observation("outcome", 300, 600)


@pytest.mark.parametrize("valid,captured", [(False, True), (None, True), (True, None)])
@pytest.mark.parametrize("side", ["current", "outcome"])
def test_exact_pair_requires_confirmed_capture_and_positive_native_validity(native_pair, valid, captured, side):
    current, outcome = native_pair
    original = current if side == "current" else outcome
    changed = original._replace(valid=valid, receipt=original.receipt._replace(captured=captured))
    pair = (changed, outcome) if side == "current" else (current, changed)
    timing = exact_pair_receipt_timing(*pair, 0, 601)
    assert timing.exact_outcome_tick
    assert getattr(timing, side).deadline_timing == (captured, "on_time")
    assert getattr(timing, side + "_valid") is valid
    assert not timing.timely_valid_pair
    bounded = bounded_exact_pair_receipt_timing(*pair, 0, 601, current_utc=(0, 0), outcome_utc=(300, 300))
    assert bounded.receipt_timing == timing
    assert not bounded.timely_valid_pair


@pytest.mark.parametrize("captured", [True, False, None])
def test_exact_pair_separates_missing_receipt_from_observation_gap(native_pair, captured):
    current, outcome = native_pair
    empty_receiver = outcome.receipt.receivers[0]._replace(copies=())
    outcome = outcome._replace(
        valid=None, receipt=outcome.receipt._replace(captured=captured, receivers=(empty_receiver,)),
    )
    timing = exact_pair_receipt_timing(current, outcome, 0, 601)
    assert timing.outcome.deadline_timing == (captured, "missing")
    assert timing.outcome.first_copy is None
    assert not timing.timely_valid_pair


def test_exact_pair_cannot_complete_value_and_verdict_using_different_copies(native_pair):
    current, outcome = native_pair
    split_copies = (
        ReceiverReceiptEvidence("east", (ReceiptCopyEvidence("outcome", "value", (300, 300), (601, 601)),),
                                ((300, 602),)),
        ReceiverReceiptEvidence("west", (ReceiptCopyEvidence("outcome", "validity", (601, 601), (300, 300)),),
                                ((300, 602),)),
    )
    outcome = outcome._replace(receipt=outcome.receipt._replace(receivers=split_copies))
    assert exact_pair_receipt_timing(current, outcome, 0, 601).outcome.deadline_timing == (True, "late")


def test_exact_pair_rejects_mismatched_source_series_and_record_ids(native_pair):
    current, outcome = native_pair
    with pytest.raises(ValueError, match="same source series"):
        exact_pair_receipt_timing(current, outcome._replace(series_id="site:sensor:replacement"), 0, 601)
    with pytest.raises(ValueError, match="distinct source records"):
        exact_pair_receipt_timing(
            current, outcome._replace(receipt=outcome.receipt._replace(record_id="current")), 0, 601,
        )
    wrong_copy = ReceiptCopyEvidence("current", "copy", (300, 300), (600, 600))
    receiver = outcome.receipt.receivers[0]._replace(copies=(wrong_copy,))
    with pytest.raises(ValueError, match="same source record"):
        exact_pair_receipt_timing(
            current, outcome._replace(receipt=outcome.receipt._replace(receivers=(receiver,))), 0, 601,
        )


def test_exact_pair_rejects_invalid_native_evidence_and_split_end(native_pair):
    current, outcome = native_pair
    with pytest.raises(ValueError, match="boolean native validity"):
        exact_pair_receipt_timing(current._replace(valid=1), outcome, 0, 601)
    with pytest.raises(ValueError, match="certified observation gap"):
        exact_pair_receipt_timing(
            current._replace(receipt=current.receipt._replace(captured=False)), outcome, 0, 601,
        )
    with pytest.raises(ValueError, match="inside one split"):
        exact_pair_receipt_timing(current, outcome, 0, 600)


def test_bounded_pair_clock_status_matches_integer_enumeration(native_pair):
    current, outcome = native_pair
    empty_ledger = (ReceiverReceiptEvidence("receiver", ()),)
    intervals = list(combinations_with_replacement(range(-2, 3), 2))
    for (current_start, current_end), (offset_start, offset_end) in product(intervals, repeat=2):
        outcome_start, outcome_end = 300 + offset_start, 300 + offset_end
        gaps = {
            right - left
            for left, right in product(
                range(current_start, current_end + 1), range(outcome_start, outcome_end + 1),
            )
        }
        expected = "unknown" if 300 in gaps else "incompatible"
        if gaps == {300}:
            expected = "exact"
        current_record = current._replace(
            receipt=current.receipt._replace(observation=current_start, receivers=empty_ledger),
        )
        outcome_record = outcome._replace(
            receipt=outcome.receipt._replace(observation=outcome_start, receivers=empty_ledger),
        )
        timing = bounded_exact_pair_receipt_timing(
            current_record, outcome_record, -2, 603,
            current_utc=(current_start, current_end), outcome_utc=(outcome_start, outcome_end),
        )
        assert timing.clock_status == expected
        assert (timing.receipt_timing is not None) == (expected == "exact")
        assert not timing.timely_valid_pair


@pytest.mark.parametrize("current_utc,outcome_utc,expected", [
    ((-30, 30), (270, 330), "unknown"),
    ((None, None), (300, 300), "unknown"),
    ((0, None), (None, 300), "unknown"),
    ((0, None), (None, 299), "incompatible"),
    ((None, 0), (301, None), "incompatible"),
])
def test_bounded_pair_skips_receipt_evaluation_without_proven_ticks(native_pair, current_utc, outcome_utc, expected):
    current, outcome = native_pair

    def unneeded_receivers():
        pytest.fail("Clock decision must precede reading receipt evidence")
        yield

    outcome = outcome._replace(receipt=outcome.receipt._replace(receivers=unneeded_receivers()))
    timing = bounded_exact_pair_receipt_timing(
        current, outcome, 0, 601, current_utc=current_utc, outcome_utc=outcome_utc,
    )
    assert timing == (expected, None)
    assert not timing.timely_valid_pair


@pytest.mark.parametrize("rate", [1, 1000])
def test_bounded_pair_with_exact_ticks_preserves_receipt_and_split_rules(native_pair, rate):
    current, outcome = native_pair
    outcome_tick, expiry = 300 * rate, 600 * rate
    outcome_receipt = outcome.receipt._replace(observation=outcome_tick)
    bounds = {"current_utc": (0, 0), "outcome_utc": (outcome_tick, outcome_tick), "ticks_per_second": rate}
    for completion in (expiry, expiry + 1):
        copy = ReceiptCopyEvidence("outcome", "copy", (outcome_tick, outcome_tick), (completion, completion))
        receiver = ReceiverReceiptEvidence("receiver", (copy,), ((outcome_tick, completion + 1),))
        outcome = outcome._replace(receipt=outcome_receipt._replace(receivers=(receiver,)))
        timing = bounded_exact_pair_receipt_timing(current, outcome, 0, expiry + 1, **bounds)
        assert timing.clock_status == "exact"
        assert timing.receipt_timing == exact_pair_receipt_timing(
            current, outcome, 0, expiry + 1, ticks_per_second=rate,
        )
        assert timing.timely_valid_pair == (completion == expiry)
    with pytest.raises(ValueError, match="inside one split"):
        bounded_exact_pair_receipt_timing(current, outcome, 0, expiry, **bounds)


@pytest.mark.parametrize("outcome_utc,error", [
    ((301, 301), "must match"),
    ((1, 0), "exceeds"),
    ((False, None), "Expected an integer"),
    ((299.5, 301), "Expected an integer"),
    ((300,), "bounds pair"),
    ([299, 301], "bounds pair"),
])
def test_bounded_pair_rejects_bad_evidence_even_if_other_clock_is_unknown(native_pair, outcome_utc, error):
    with pytest.raises(ValueError, match=error):
        bounded_exact_pair_receipt_timing(*native_pair, 0, 601, current_utc=(None, None), outcome_utc=outcome_utc)


@pytest.mark.parametrize("exact_outcome", (1, None, "true"))
def test_delayed_pair_requires_a_boolean_exact_outcome_option(exact_outcome):
    with pytest.raises(ValueError, match="boolean exact outcome requirement"):
        delayed_pair_timing(0, 300, 0, 601, exact_outcome=exact_outcome)


@pytest.mark.parametrize("horizon", [True, "1000", 1000.0])
def test_first_copy_requires_an_integer_utc_ledger_horizon(horizon):
    with pytest.raises(ValueError, match="ledger horizon"):
        first_complete_receipt_timing(
            "record", 990, 1000, captured=None, copies=(), ledger_complete_through=horizon,
        )


@pytest.mark.parametrize("spans,expected", [
    (((1001, 1100),), ((True, "on_time"), (990, 1000), None)),
    (((990, 995), (996, 1100)), ((True, "on_time"), (995, 1000), None)),
    (((990, 1000),), ((True, "on_time"), (1000, 1000), None)),
    (((994, 1000), (990, 995), (1000, 1001), (980, 990)),
     ((True, "on_time"), (1000, 1000), "original")),
])
def test_first_copy_with_ledger_spans_and_separately_aligned_receipts(spans, expected):
    copies = (
        ReceiptCopyEvidence("record", "original", (993, 993), (997, 997)),
        ReceiptCopyEvidence("record", "replay", (1000, 1010), (1000, 1010)),
    )
    assert first_complete_receipt_timing(
        "record", 990, 1000, captured=True, copies=copies,
        ledger_coverage_spans=iter(spans), receipt_clock_offset=(3, 3),
    ) == expected


@pytest.mark.parametrize("captured,spans,expected", [
    (True, (), ((True, "unknown"), (990, None), None)),
    (True, ((990, 1000), (1001, 1010)), ((True, "unknown"), (1000, None), None)),
    (True, ((990, 1001), (1001, 1010)), ((True, "missing"), (1010, None), None)),
    (False, ((990, 1001),), ((False, "missing"), (None, None), None)),
    (None, ((990, 1001),), ((None, "missing"), (1001, None), None)),
])
def test_ledger_spans_keep_missing_receipts_and_capture_separate(captured, spans, expected):
    assert first_complete_receipt_timing(
        "record", 990, 1000, captured=captured, copies=(), ledger_coverage_spans=spans,
    ) == expected


@pytest.mark.parametrize("span", [(1004, 1004), (1004, 900), (False, 1), (None, 5000), (1004,), [1, 2]])
def test_ledger_spans_reject_malformed_evidence_even_after_a_gap(span):
    with pytest.raises(ValueError, match="ledger coverage span"):
        first_complete_receipt_timing(
            "record", 990, 1000, captured=True, copies=(),
            ledger_coverage_spans=((999, 1001), span),
        )


def test_ledger_spans_cannot_be_combined_with_the_prefix_horizon():
    with pytest.raises(ValueError, match="either the ledger horizon or coverage spans"):
        first_complete_receipt_timing(
            "record", 990, 1000, captured=True, copies=(),
            ledger_complete_through=1000, ledger_coverage_spans=(),
        )


@pytest.mark.parametrize("spans,offset,first_uncovered,status", [
    (((990, 1001),), (0, 1), 990, "unknown"),
    (((989, 1000), (1001, 1010)), (0, 1), 1000, "unknown"),
    (((989, 1001),), (0, 1), 1001, "missing"),
    (((994, 997), (988, 994), (997, 1001), (989, 995)), (0, 2), 1001, "missing"),
    (((990, 991),), (-1, 1), 990, "unknown"),
    (((989, 1010),), (None, 0), 990, "unknown"),
    (((989, 1010),), (0, None), 990, "unknown"),
    (((989, 1010),), (None, None), 990, "unknown"),
])
def test_receiver_clock_offset_certifies_only_guaranteed_utc_ticks(spans, offset, first_uncovered, status):
    assert first_complete_receipt_timing(
        "record", 990, 1000, captured=True, copies=(),
        ledger_coverage_spans=iter(spans), ledger_clock_offset=offset,
    ) == ((True, status), (first_uncovered, None), None)


@pytest.mark.parametrize("raw_stop,expected", [
    (1002, ((True, "on_time"), (1000, 1000), None)),
    (1003, ((True, "on_time"), (1000, 1000), "original")),
])
def test_receiver_ledger_and_copy_clocks_are_aligned_independently(raw_stop, expected):
    copy = ReceiptCopyEvidence("record", "original", (997, 997), (997, 997))
    assert first_complete_receipt_timing(
        "record", 990, 1000, captured=True, copies=(copy,),
        ledger_coverage_spans=((990, raw_stop),), ledger_clock_offset=(-2, 0),
        receipt_clock_offset=(3, 3),
    ) == expected


@pytest.mark.parametrize("raw_stop,status,first_uncovered", [
    (1000, "unknown", 1000),
    (1001, "late", 1001),
])
def test_late_copy_requires_corrected_coverage_through_deadline(raw_stop, status, first_uncovered):
    copy = ReceiptCopyEvidence("record", "late", (1005, 1005), (1005, 1005))
    assert first_complete_receipt_timing(
        "record", 990, 1000, captured=True, copies=(copy,),
        ledger_coverage_spans=((989, raw_stop),), ledger_clock_offset=(0, 1),
    ) == ((True, status), (first_uncovered, 1005), None)


@pytest.mark.parametrize("offset", [(1, 0), (True, 0), [0, 1], (0,)])
def test_invalid_ledger_clock_offset_is_rejected_even_for_empty_spans(offset):
    with pytest.raises(ValueError, match="clock offset"):
        first_complete_receipt_timing(
            "record", 990, 1000, captured=True, copies=(), ledger_coverage_spans=(), ledger_clock_offset=offset,
        )


@pytest.mark.parametrize("horizon", [None, 1000])
def test_ledger_clock_offset_requires_explicit_spans(horizon):
    with pytest.raises(ValueError, match="requires explicit coverage spans"):
        first_complete_receipt_timing(
            "record", 990, 1000, captured=True, copies=(),
            ledger_complete_through=horizon, ledger_clock_offset=(0, 0),
        )


def test_unknown_ledger_clock_offset_cannot_hide_invalid_spans():
    with pytest.raises(ValueError, match="ledger coverage span"):
        first_complete_receipt_timing(
            "record", 990, 1000, captured=True, copies=(),
            ledger_coverage_spans=((990, 1001), (1005, 1005)), ledger_clock_offset=(None, None),
        )


@pytest.mark.parametrize("offset", list(combinations_with_replacement(range(-2, 3), 2)))
def test_corrected_ledger_coverage_matches_all_admissible_offsets(offset):
    minimum, maximum = offset
    for count in range(5):
        for ticks in combinations(range(4), count):
            raw_coverage = set(ticks)
            spans = tuple((tick, tick + 1) for tick in ticks)
            covered_utc = {
                tick for tick in range(-2, 6)
                if all(tick - correction in raw_coverage for correction in range(minimum, maximum + 1))
            }
            for observation, deadline in combinations_with_replacement(range(-2, 7), 2):
                first_uncovered = next(tick for tick in range(observation, 7) if tick not in covered_utc)
                status = "missing" if first_uncovered > deadline else "unknown"
                assert first_complete_receipt_timing(
                    "record", observation, deadline, captured=True, copies=(),
                    ledger_coverage_spans=spans, ledger_clock_offset=offset,
                ) == ((True, status), (first_uncovered, None), None)


@pytest.mark.parametrize("coverage,offset,expiry_copy,expected", [
    (((0, 601),), None, (600, 600), (1, 1)),
    (((0, 601),), None, (601, 601), (0, 0)),
    (((0, 601),), None, None, (0, 0)),
    (((0, 600), (601, 800)), None, (601, 601), (1, 1)),
    (((0, 601),), (0, None), (601, 601), (1, 1)),
    (((-1, 601),), (0, 1), (601, 601), (0, 0)),
])
def test_same_record_receipt_evidence_constrains_calendar_capacity(coverage, offset, expiry_copy, expected):
    current = ReceiptRecordEvidence("current", 0, True, (
        ReceiptCopyEvidence("current", "original", (0, 0), (0, 0)),
    ))
    copies = () if expiry_copy is None else (
        ReceiptCopyEvidence("outcome", "original", expiry_copy, expiry_copy),
    )
    outcome = ReceiptRecordEvidence("outcome", 600, True, copies)
    envelopes = receipt_arrival_envelopes(
        (current, outcome), ledger_coverage_spans=coverage, ledger_clock_offset=offset,
    )
    assert catalogued_arrival_capacity(envelopes, 0, 601, catalogue_scope=((0, 601),)) == expected


def test_catalogue_scope_stays_independent_of_receiving_ledger_coverage():
    current = ReceiptRecordEvidence("current", 0, None, ())
    gap = ReceiptRecordEvidence("gap", 599, False, ())
    captured = ReceiptRecordEvidence("another-record", 599, True, (
        ReceiptCopyEvidence("another-record", "original", (599, 599), (600, 600)),
    ))
    assert tuple(receipt_arrival_envelopes((current, gap, captured))) == ((0, 1, 0, 0), (599, 600, 599, 0))
    assert catalogued_arrival_capacity(
        receipt_arrival_envelopes((current, gap), ledger_coverage_spans=((1, 601),)),
        0, 601, catalogue_scope=((0, 600),),
    ) == (1, 1)
    assert catalogued_arrival_capacity(
        receipt_arrival_envelopes((current, gap), ledger_coverage_spans=((1, 601),)),
        0, 601, catalogue_scope=((0, 601),),
    ) == (0, 0)
    assert catalogued_arrival_capacity(
        receipt_arrival_envelopes((current, gap, captured)), 0, 601, catalogue_scope=((0, 601),),
    ) == (1, 1)
    assert catalogued_arrival_capacity(
        receipt_arrival_envelopes((current, gap, captured)), 0, 600, catalogue_scope=((0, 600),),
    ) == (0, 0)


def test_receipt_arrival_envelopes_reject_duplicate_ids_and_conflicting_gaps():
    first = ReceiptRecordEvidence("id", 0, None, ())
    second = ReceiptRecordEvidence("id", 1, True, ())
    with pytest.raises(ValueError, match="unique source record ID"):
        list(receipt_arrival_envelopes((first, second)))

    gap = ReceiptRecordEvidence("gap", 1, False, (
        ReceiptCopyEvidence("gap", "copy", (1, 1), (1, 1)),
    ))
    with pytest.raises(ValueError, match="certified observation gap"):
        list(receipt_arrival_envelopes((gap,)))

    mismatched_copy = ReceiptRecordEvidence("id", 0, True, (
        ReceiptCopyEvidence("other", "copy", (0, 0), (0, 0)),
    ))
    with pytest.raises(ValueError, match="same source record"):
        list(receipt_arrival_envelopes((mismatched_copy,)))


@pytest.mark.parametrize("coverage", [(), ((0, 3),), ((0, 1), (2, 4)), ((1, 3), (0, 1)), ((-2, 4),)])
@pytest.mark.parametrize("ledger_offset", [None, (-1, 0), (0, 1), (1, 1), (None, 0)])
@pytest.mark.parametrize("copy_offset", [None, (0, 1), (None, None)])
def test_bulk_receipt_lower_bounds_match_individual_checks(coverage, ledger_offset, copy_offset):
    records = []
    cases = product(range(4), (True, None), ((), (0,), (1,), (0, 2)))
    for index, (observation, captured, delays) in enumerate(cases):
        record_id = str(index)
        copies = []
        for delay in delays:
            value_tick, validity_tick = observation, observation + delay
            copies.append(ReceiptCopyEvidence(
                record_id, str(delay), (value_tick, value_tick), (validity_tick, validity_tick),
            ))
        records.append(ReceiptRecordEvidence(record_id, observation, captured, copies))
    expected = []
    for record_id, observation, captured, copies in records:
        timing = first_complete_receipt_timing(
            record_id, observation, observation, captured=captured, copies=copies, ledger_coverage_spans=coverage,
            ledger_clock_offset=ledger_offset, receipt_clock_offset=copy_offset,
        )
        expected.append((observation, observation + 1, timing.first_bounds[0], 0))
    assert list(receipt_arrival_envelopes(
        records, ledger_coverage_spans=iter(coverage), ledger_clock_offset=ledger_offset, receipt_clock_offset=copy_offset,
    )) == expected


@pytest.mark.parametrize("ledger,covered", [
    ({"ledger_complete_through": None}, set()),
    *(({"ledger_complete_through": horizon}, set(range(horizon + 1))) for horizon in range(3)),
] + [
    ({"ledger_coverage_spans": tuple((tick, tick + 1) for tick in covered)}, set(covered))
    for count in range(4) for covered in combinations(range(3), count)
])
def test_first_copy_bounds_and_identity_match_enumerated_deliveries(ledger, covered):
    intervals = list(combinations_with_replacement(range(3), 2))
    # Include no unseen delivery and all unobserved times through one tick
    # after the latest known time. Later copies cannot change the first.
    unseen = [3, *(tick for tick in range(3) if tick not in covered)]
    for bounds in product(intervals, repeat=4):
        copies = [
            ReceiptCopyEvidence("record", "a", bounds[0], bounds[1]),
            ReceiptCopyEvidence("record", "b", bounds[2], bounds[3]),
        ]
        worlds = (
            (max(value_a, validity_a), max(value_b, validity_b), hidden)
            for value_a, validity_a, value_b, validity_b, hidden in product(
                *(range(lo, hi + 1) for lo, hi in bounds), unseen,
            )
        )
        first_ticks = []
        winners = set()
        for world in worlds:
            first_tick = min(world)
            first_ticks.append(first_tick)
            winners.add(tuple(copy_id for copy_id, tick in zip(("a", "b", "unseen"), world) if tick == first_tick))
        first_id = next(iter(winners))[0] if winners in ({("a",)}, {("b",)}) else None
        result = first_complete_receipt_timing(
            "record", 0, 1, captured=True, copies=copies, **ledger,
        )
        lower, upper = min(first_ticks), max(first_ticks)
        assert result.first_bounds == (lower, upper)
        assert result.first_copy_id == first_id
        expected = "unknown"
        if upper <= 1:
            expected = "on_time"
        elif lower > 1:
            expected = "late"
        assert result.deadline_timing == (True, expected)


@pytest.mark.parametrize("offset", [None, *combinations_with_replacement(range(-1, 2), 2)])
def test_first_complete_receipt_matches_all_possible_component_times(offset):
    intervals = list(combinations_with_replacement(range(3), 2))
    clock_min, clock_max = (0, 0) if offset is None else offset
    for bounds in product(intervals, repeat=4):
        copies = (
            ReceiptCopyEvidence("record", "first", bounds[0], bounds[1]),
            ReceiptCopyEvidence("record", "second", bounds[2], bounds[3]),
        )
        possible = {
            min(max(value1, validity1), max(value2, validity2)) + correction <= 1
            for value1, validity1, value2, validity2 in product(
                *(range(first, last + 1) for first, last in bounds)
            )
            for correction in range(clock_min, clock_max + 1)
        }
        expected = "unknown"
        if possible == {True}:
            expected = "on_time"
        elif possible == {False}:
            expected = "late"
        assert record_receipt_timing(
            "record", -1, 1, captured=None, copies=copies, ledger_complete=True,
            receipt_clock_offset=offset,
        ) == (None, expected)


@pytest.mark.parametrize("earliest,latest,expected", [
    (None, None, "unknown"),
    (599_000, None, "unknown"),
    (600_000, None, "unknown"),
    (599_000, 600_001, "unknown"),
    (599_000, 600_000, "on_time"),
    (None, 599_999, "on_time"),
    (None, 600_001, "unknown"),
    (600_000, 600_000, "on_time"),
    (600_001, None, "late"),
    (600_001, 601_000, "late"),
])
def test_receipt_deadline_preserves_the_directions_of_availability_bounds(earliest, latest, expected):
    assert receipt_deadline_status(
        600_000, available_not_before=earliest, available_by=latest
    ) == expected


@pytest.mark.parametrize("deadline,earliest,latest", [
    (True, None, None), (None, None, None), (600.0, None, None),
    (600, False, None), (600, 599.0, None), (600, None, "600"),
    (600, 600, 599),
])
def test_receipt_deadline_rejects_inconsistent_or_noninteger_clock_inputs(deadline, earliest, latest):
    with pytest.raises(ValueError):
        receipt_deadline_status(deadline, available_not_before=earliest, available_by=latest)


@pytest.mark.parametrize("cutoff,receipt,expected", [
    ((997, 1003), (997, 997), "on_time"),
    ((997, 1003), (998, 998), "unknown"),
    ((997, 1003), (1000, 1000), "unknown"),
    ((997, 1003), (1003, 1003), "unknown"),
    ((997, 1003), (1004, 1004), "late"),
    ((997, 1003), (None, None), "unknown"),
    ((997, None), (None, 997), "on_time"),
    ((None, 1003), (1004, None), "late"),
    ((None, None), (1000, 1000), "unknown"),
    ((1000, 1000), (1000, 1000), "on_time"),
])
def test_bounded_deadline_retains_uncertainty_at_the_original_cutoff(cutoff, receipt, expected):
    assert bounded_receipt_deadline_status(
        *cutoff, available_not_before=receipt[0], available_by=receipt[1],
    ) == expected


@pytest.mark.parametrize("cutoff", [(True, 5), (1, False), (1.0, None), (None, "5"), (3, 2)])
def test_bounded_deadline_rejects_inconsistent_or_noninteger_cutoff_bounds(cutoff):
    with pytest.raises(ValueError):
        bounded_receipt_deadline_status(*cutoff)


def test_bounded_deadline_matches_all_possible_tick_pairs():
    bounds = list(combinations_with_replacement(range(-3, 4), 2))
    for first_deadline, last_deadline in bounds:
        for first_receipt, last_receipt in bounds:
            on_time = {
                receipt <= deadline
                for receipt in range(first_receipt, last_receipt + 1)
                for deadline in range(first_deadline, last_deadline + 1)
            }
            expected = "unknown"
            if on_time == {True}:
                expected = "on_time"
            elif on_time == {False}:
                expected = "late"
            assert bounded_receipt_deadline_status(
                first_deadline, last_deadline,
                available_not_before=first_receipt, available_by=last_receipt,
            ) == expected


@pytest.mark.parametrize("receipt,offset,expected", [
    ((1000, 1000), (-57, -57), "on_time"),
    ((1000, 1000), (57, 57), "late"),
    ((1000, 1000), (-1, 1), "unknown"),
    ((1057, 1057), (-57, -57), "on_time"),
    ((None, 1057), (None, -57), "on_time"),
    ((944, None), (57, None), "late"),
    ((1000, 1000), (None, None), "unknown"),
    ((1000, None), (None, 0), "unknown"),
])
def test_receipt_deadline_applies_independently_bounded_clock_offsets(receipt, offset, expected):
    assert receipt_deadline_status(
        1000, available_not_before=receipt[0], available_by=receipt[1],
        receipt_clock_offset=offset,
    ) == expected


@pytest.mark.parametrize("offset", [(2, 1), (False, 1), (None, 1.0), (0,), [0, 1]])
def test_receipt_deadline_rejects_invalid_clock_offset_bounds(offset):
    with pytest.raises(ValueError, match="clock offset"):
        receipt_deadline_status(1000, receipt_clock_offset=offset)


def test_offset_deadline_matches_all_possible_cutoff_receipt_and_offset_ticks():
    bounds = list(combinations_with_replacement(range(-3, 4), 2))
    for cutoff in bounds:
        for receipt in bounds:
            for offset in bounds:
                on_time = {
                    local_receipt + correction <= deadline
                    for deadline in range(cutoff[0], cutoff[1] + 1)
                    for local_receipt in range(receipt[0], receipt[1] + 1)
                    for correction in range(offset[0], offset[1] + 1)
                }
                decisions = {True: "on_time", False: "late"}
                expected = decisions[on_time.pop()] if len(on_time) == 1 else "unknown"
                assert bounded_receipt_deadline_status(
                    *cutoff, available_not_before=receipt[0], available_by=receipt[1],
                    receipt_clock_offset=offset,
                ) == expected


@pytest.mark.parametrize("delay,in_range,receipt", [
    (299, False, "on_time"),
    (300, True, "on_time"),
    (480, True, "on_time"),
    (600, True, "on_time"),
    (601, False, "late"),
])
def test_delayed_pair_uses_inclusive_outcome_boundaries(delay, in_range, receipt):
    result = delayed_pair_timing(
        60, 60 + delay, 60, 1_000,
        current_bounds=(60, 60), outcome_bounds=(None, max(660, 60 + delay)),
    )
    assert result == (in_range, "on_time", receipt)
    assert result.verified is in_range


@pytest.mark.parametrize("current_bounds,outcome_bounds,statuses", [
    ((None, 60), (None, 660), ("on_time", "on_time")),
    ((61, 62), (None, 660), ("late", "on_time")),
    ((None, 60), (661, 662), ("on_time", "late")),
    ((None, None), (None, 660), ("unknown", "on_time")),
    ((None, 60), (None, None), ("on_time", "unknown")),
    ((60, 61), (660, 661), ("unknown", "unknown")),
    ((None, 61), (None, 661), ("unknown", "unknown")),
])
def test_delayed_pair_keeps_the_two_receipt_deadlines_separate(current_bounds, outcome_bounds, statuses):
    result = delayed_pair_timing(
        60, 540, 0, 661, current_bounds=current_bounds, outcome_bounds=outcome_bounds,
    )
    assert result == (True, *statuses)
    assert result.verified is (statuses == ("on_time", "on_time"))


@pytest.mark.parametrize("current,outcome,start,stop", [
    (59, 540, 60, 1_000),
    (60, 59, 60, 1_000),
    (60, 540, 0, 660),
    (60, 661, 0, 661),
    (60, 540, 60, 60),
    (True, 540, 0, 661),
    (60, 540.0, 0, 661),
    (60, 540, False, 661),
    (60, 540, 0, 661.0),
])
def test_delayed_pair_rejects_cross_split_and_noninteger_times(current, outcome, start, stop):
    with pytest.raises(ValueError):
        delayed_pair_timing(current, outcome, start, stop)


@pytest.mark.parametrize("current_bounds,outcome_bounds", [
    ((None, 59), (None, 660)),
    ((None, 60), (None, 539)),
    ((61, 60), (None, 660)),
    ((None, 60), (661, 660)),
    ((False, 60), (None, 660)),
    ((None, 60), (None, 660.0)),
    ((None, 60), (None,)),
    (None, (None, 660)),
])
def test_delayed_pair_rejects_backdated_and_invalid_receipt_bounds(current_bounds, outcome_bounds):
    with pytest.raises(ValueError):
        delayed_pair_timing(
            60, 540, 0, 661, current_bounds=current_bounds, outcome_bounds=outcome_bounds,
        )


@pytest.mark.parametrize("outcome_delay,current_delay,outcome_receipt_delay,expected", [
    (299_999, 0, 0, (False, "on_time", "on_time")),
    (300_000, 0, 300_000, (True, "on_time", "on_time")),
    (300_000, 1, 300_000, (True, "late", "on_time")),
    (300_000, 0, 300_001, (True, "on_time", "late")),
    (600_000, 0, 0, (True, "on_time", "on_time")),
    (600_001, 0, 0, (False, "on_time", "late")),
])
def test_delayed_pair_preserves_millisecond_boundaries(outcome_delay, current_delay, outcome_receipt_delay, expected):
    cutoff = 125
    outcome = cutoff + outcome_delay
    assert delayed_pair_timing(
        cutoff, outcome, 0, 601_000,
        current_bounds=(cutoff + current_delay,) * 2,
        outcome_bounds=(outcome + outcome_receipt_delay,) * 2,
        ticks_per_second=1000,
    ) == expected


def test_delayed_pair_rejects_an_expiry_at_the_exact_subsecond_split_stop():
    with pytest.raises(ValueError, match="inside one split"):
        delayed_pair_timing(125, 300_125, 0, 600_125, ticks_per_second=1000)
    with pytest.raises(ValueError, match="Positive integer"):
        delayed_pair_timing(125, 300_125, 0, 600_126, ticks_per_second=True)
