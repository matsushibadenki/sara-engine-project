import pytest

from sara_engine.evaluation.receipt_deadline import receipt_deadline_status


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
