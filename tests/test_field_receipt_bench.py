"""Fixed hand-written field receipt records and controlled faults."""

import pytest

from sara_engine.evaluation.field_receipt_bench import (
    FieldObservation,
    FieldReceiptAttempt,
    FieldReceiver,
    FieldSeries,
    FieldSnapshot,
    verify_field_receipt_pair,
)


SERIES = FieldSeries("bench", "sensor", "logger", "pulse", "epoch-1")
CURRENT = FieldSnapshot(SERIES, 29, 60_000, 120_000, 0, True)
OUTCOME = FieldSnapshot(SERIES, 34, 360_000, 420_000, 11, True)
CUTOFF = 120_000
EXPIRY = 720_000
SPLIT_STOP = 900_000


def receipt(snapshot, bound, attempt_id="first"):
    timing = (bound, bound) if type(bound) is int else bound
    return FieldReceiptAttempt(attempt_id, snapshot, timing)


def observation(snapshot, *, source=None, attempts=None, coverage=None):
    deadline = CUTOFF if snapshot.record_number == CURRENT.record_number else EXPIRY
    return FieldObservation(
        snapshot, True, (snapshot.tag_ms, snapshot.tag_ms) if source is None else source,
        (FieldReceiver(
            "local", (receipt(snapshot, deadline),) if attempts is None else attempts,
            ((snapshot.tag_ms, SPLIT_STOP),) if coverage is None else coverage,
        ),), True,
    )


def check(current=None, outcome=None, stop=SPLIT_STOP):
    return verify_field_receipt_pair(
        observation(CURRENT) if current is None else current,
        observation(OUTCOME) if outcome is None else outcome,
        0, stop,
    )


def test_exact_deadlines_and_valid_zero():
    result = check()
    assert result.verified
    assert result.current_source == result.outcome_source == "on_time"
    assert result.pair.current.first_copy == result.pair.outcome.first_copy == ("local", "first")
    assert result.pair.current.first_bounds == (CUTOFF, CUTOFF)
    assert result.pair.outcome.first_bounds == (EXPIRY, EXPIRY)


@pytest.mark.parametrize("role,snapshot,deadline", [
    ("current", CURRENT, CUTOFF), ("outcome", OUTCOME, EXPIRY),
])
def test_one_ms_late_for_source_and_consumer(role, snapshot, deadline):
    late = deadline + 1
    result = check(**{role: observation(snapshot, source=(late, late), attempts=(receipt(snapshot, late),))})
    assert not result.verified
    assert getattr(result, f"{role}_source") == "late"
    assert getattr(result.pair, role).deadline_timing == (True, "late")


@pytest.mark.parametrize("role,snapshot,deadline", [
    ("current", CURRENT, CUTOFF), ("outcome", OUTCOME, EXPIRY),
])
def test_source_ready_does_not_rescue_consumer_lateness(role, snapshot, deadline):
    result = check(**{role: observation(snapshot, attempts=(receipt(snapshot, deadline + 1),))})
    assert getattr(result, f"{role}_source") == "on_time"
    assert getattr(result.pair, role).deadline_timing == (True, "late")
    assert not result.verified


def test_source_bound_is_separate_from_receipt_and_prevents_backdating():
    with pytest.raises(ValueError, match="source readiness"):
        check(current=observation(CURRENT, source=(CUTOFF + 1, None)))
    result = check(current=observation(CURRENT, source=(CUTOFF, None)))
    assert result.current_source == "unknown"
    assert result.pair.current.deadline_timing.receipt == "on_time"
    assert not result.verified
    tight = check(outcome=observation(
        OUTCOME, source=(EXPIRY - 1, EXPIRY),
        attempts=(receipt(OUTCOME, (OUTCOME.tag_ms, EXPIRY)),),
    ))
    assert tight.pair.outcome.first_bounds == (EXPIRY - 1, EXPIRY)


def test_clock_bounds_straddling_cutoff_remain_unknown():
    result = check(current=observation(
        CURRENT, source=(CUTOFF - 1, CUTOFF + 1),
        attempts=(receipt(CURRENT, (CUTOFF, CUTOFF + 1)),),
    ))
    assert result.current_source == "unknown"
    assert result.pair.current.deadline_timing == (True, "unknown")
    assert not result.verified


def test_unknown_validity_or_unknown_capture_cannot_promote():
    unknown = CURRENT._replace(valid=None)
    assert not check(current=observation(unknown)).verified
    assert not check(current=observation(CURRENT)._replace(captured=None)).verified


def test_capture_loss_missing_receipt_and_gap_stay_distinct():
    missing_capture = CURRENT._replace(count=None, valid=None)
    capture_gap = observation(missing_capture, source=(None, None), attempts=())._replace(captured=False)
    assert check(current=capture_gap).pair.current.deadline_timing == (False, "missing")
    assert check(current=observation(CURRENT, attempts=())).pair.current.deadline_timing == (True, "missing")
    unknown = observation(CURRENT, attempts=(), coverage=((CUTOFF + 1, SPLIT_STOP),))
    assert check(current=unknown).pair.current.deadline_timing == (True, "unknown")


def test_certified_capture_loss_cannot_have_a_complete_receipt():
    missing = CURRENT._replace(count=None, valid=None)
    contradictory = observation(missing, source=(None, None))._replace(captured=False)
    with pytest.raises(ValueError, match="certified capture loss"):
        check(current=contradictory)


def test_incomplete_and_reordered_attempts_do_not_supplant_first_complete_copy():
    first = EXPIRY - 10
    result = check(outcome=observation(OUTCOME, attempts=(
        receipt(OUTCOME, EXPIRY, "retry"), FieldReceiptAttempt("partial", None),
        receipt(OUTCOME, first),
    )))
    assert result.verified
    assert result.pair.outcome.first_copy == ("local", "first")
    assert result.outcome_receivers[0][1].first_bounds == (first, first)
    assert result.outcome_receivers[0][1].first_copy_id == "first"


def test_two_partial_copies_cannot_supply_one_complete_record():
    current = observation(CURRENT, attempts=(FieldReceiptAttempt("p1", None),))
    second = current.receivers[0]._replace(receiver_id="archive", attempts=(FieldReceiptAttempt("p2", None),))
    result = check(current=current._replace(receivers=(*current.receivers, second)))
    assert result.pair.current.deadline_timing == (True, "missing")
    assert result.pair.current.first_copy is None
    assert not result.verified


@pytest.mark.parametrize("other_copies,other_coverage", [
    ((), ()),
    ((receipt(CURRENT, CUTOFF, "simultaneous"),), ((CUTOFF, SPLIT_STOP),)),
])
def test_other_path_can_leave_global_first_unknown_but_preserve_timeliness(other_copies, other_coverage):
    current = observation(CURRENT)
    other = FieldReceiver("remote", other_copies, other_coverage)
    result = check(current=current._replace(receivers=(*current.receivers, other)))
    assert result.verified
    assert result.pair.current.first_copy is None
    assert result.current_receivers[0][1].first_copy_id == "first"


@pytest.mark.parametrize("changes", [
    {"count": 1},
    {"valid": False},
    {"window_start_ms": 60_001, "tag_ms": 120_001},
    {"record_number": 30},
    {"series": SERIES._replace(generation="epoch-2")},
])
def test_conflicting_full_snapshot_is_rejected(changes):
    conflict = CURRENT._replace(**changes)
    with pytest.raises(ValueError, match="conflicts with the original"):
        check(current=observation(CURRENT, attempts=(receipt(conflict, CUTOFF),)))


def test_duplicate_attempt_id_and_partial_completion_are_rejected():
    with pytest.raises(ValueError, match="unique"):
        check(current=observation(CURRENT, attempts=(
            FieldReceiptAttempt("first", None), receipt(CURRENT, CUTOFF),
        )))
    with pytest.raises(ValueError, match="partial attempt"):
        check(current=observation(CURRENT, attempts=(FieldReceiptAttempt("partial", None, (CUTOFF, CUTOFF)),)))


def test_generation_changes_cannot_form_a_pair():
    outcome = OUTCOME._replace(series=SERIES._replace(generation="epoch-2"))
    with pytest.raises(ValueError, match="same source series"):
        check(outcome=observation(outcome))


def test_outcome_tick_and_strict_split_expiry():
    off_tick = OUTCOME._replace(window_start_ms=360_001, tag_ms=420_001)
    assert not check(outcome=observation(off_tick)).verified
    with pytest.raises(ValueError, match="inside one split"):
        check(stop=EXPIRY)
    assert check(stop=EXPIRY + 1).verified


@pytest.mark.parametrize("changes", [
    {"count": False}, {"count": 0.0}, {"record_number": True}, {"valid": 1},
    {"window_start_ms": 60_000.0}, {"count": None},
])
def test_malformed_snapshot_fields_are_rejected_in_a_receipt(changes):
    invalid = CURRENT._replace(**changes)
    with pytest.raises(ValueError):
        check(current=observation(CURRENT, attempts=(receipt(invalid, CUTOFF),)))
