import pytest

from sara_engine.evaluation.calendar_slot_ceiling import complete_interval_ceiling


def test_calendar_slot_ceiling_includes_both_dates_and_leap_day():
    from sara_engine.evaluation.calendar_slot_ceiling import calendar_slot_ceiling

    assert calendar_slot_ceiling("2024-02-28", "2024-03-01", 600) == 432
    assert calendar_slot_ceiling("2024-01-01", "2025-05-02", 600) == 70272
    assert calendar_slot_ceiling("2024-01-01", "2025-05-01", 600) == 70128


def test_complete_integrations_merge_overlapping_replayed_and_adjacent_spans():
    spans = [(300, 600), (80, 150), (-100, 200), (180, 300), (300, 600)]
    assert complete_interval_ceiling(spans, 0, 600, 300) == 2


def test_short_spans_cannot_bridge_a_gap_or_a_split():
    assert complete_interval_ceiling([(0, 299), (300, 599)], 0, 600, 300) == 0
    spans = [(0, 600)]
    assert complete_interval_ceiling(spans, 0, 250, 300) == 0
    assert complete_interval_ceiling(spans, 250, 600, 300) == 1
    assert complete_interval_ceiling(spans, 600, 900, 300) == 0
    assert complete_interval_ceiling([], 0, 300, 300) == 0


@pytest.mark.parametrize("spans,start,stop,width", [
    ([(0, 0)], 0, 1, 1), ([(4, 3)], 0, 1, 1), ([(0, 1.5)], 0, 2, 1),
    ([(False, 1)], 0, 2, 1), ([], 1, 1, 1), ([], True, 2, 1), ([], 0, 1, 0),
])
def test_complete_integrations_reject_invalid_clock_inputs(spans, start, stop, width):
    with pytest.raises(ValueError):
        complete_interval_ceiling(spans, start, stop, width)
