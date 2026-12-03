import pytest

from sara_engine.evaluation.receipt_deadline import delayed_pair_timing, receipt_deadline_status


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
