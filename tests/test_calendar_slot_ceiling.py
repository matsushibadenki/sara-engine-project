from bisect import bisect_left
from random import Random

import pytest

from sara_engine.evaluation.calendar_slot_ceiling import (
    catalogued_arrival_ceiling,
    complete_interval_ceiling,
    delayed_arrival_ceiling,
)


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


def test_delayed_ceiling_requires_timely_current_and_delayed_result():
    assert delayed_arrival_ceiling([(120, 121, 120), (420, 421, 720)], 0, 1000) == 1
    assert delayed_arrival_ceiling([(120, 121, 120), (420, 421, 721)], 0, 1000) == 0
    assert delayed_arrival_ceiling([(120, 121, 121), (420, 421, 720)], 0, 1000) == 0
    assert delayed_arrival_ceiling([(120, 121, 120), (419, 420, None)], 0, 1000) == 0
    assert delayed_arrival_ceiling([(120, 121, None), (720, 721, None)], 0, 1000) == 1
    assert delayed_arrival_ceiling([(120, 121, None), (721, 722, None)], 0, 1000) == 0


def test_delayed_ceiling_keeps_unknown_and_timely_copies_and_spaces_across_gaps():
    spans = [(0, 1, 700), (40, 41, None), (300, 341, 640)]
    assert delayed_arrival_ceiling(spans, 0, 700) == 1
    spans += [(0, 1, None), (300, 301, 600), (0, 1, 0)]
    assert delayed_arrival_ceiling(spans, 0, 700) == 1
    assert delayed_arrival_ceiling([(0, 1, 700), (300, 301, 600)], 0, 700) == 0


@pytest.mark.parametrize("spans,start,stop", [
    ([(0, 1, True)], 0, 2), ([(0, 1, 1.5)], 0, 2), ([(False, 1, None)], 0, 2),
    ([(-1, 1, None)], 0, 2), ([(1, 3, None)], 0, 2), ([(1, 1, None)], 0, 2),
    ([], False, 2), ([], 2, 2),
])
def test_delayed_ceiling_rejects_invalid_clock_inputs_and_split_crossings(spans, start, stop):
    with pytest.raises(ValueError):
        delayed_arrival_ceiling(spans, start, stop)


def test_delayed_ceiling_matches_direct_tick_reference():
    rng = Random(43)
    for _ in range(200):
        spans = []
        for _ in range(12):
            start = rng.randrange(-20, 1000)
            end = start + rng.randrange(1, 20)
            ready = rng.choice((None, start, start + rng.randrange(1, 400)))
            spans.append((start, end, ready))

        possible = [(tick, tick if ready is None else max(tick, ready))
                    for start, end, ready in spans for tick in range(start, end)]
        cutoffs = sorted({
            cutoff for cutoff, ready in possible if cutoff == ready
            and any(300 <= event - cutoff <= 600 and receipt <= cutoff + 600
                    for event, receipt in possible)
        })
        best = [0] * (len(cutoffs) + 1)
        for index in range(len(cutoffs) - 1, -1, -1):
            next_index = bisect_left(cutoffs, cutoffs[index] + 60)
            best[index] = max(best[index + 1], 1 + best[next_index])

        assert delayed_arrival_ceiling(spans, -20, 1020) == best[0]


def test_partial_catalogue_with_no_scope_keeps_all_possible_seconds():
    assert catalogued_arrival_ceiling([], 0, 1200, catalogue_scope=[]) == 15
    assert catalogued_arrival_ceiling([(0, 1, 900)], 0, 1200, catalogue_scope=[]) == 15


def test_partial_catalogue_full_scope_preserves_existing_ceiling():
    envelopes = [(0, 1, None), (400, 401, 600)]
    scope = [(300, 1000), (300, 1000), (0, 301), (1000, 1200)]
    assert catalogued_arrival_ceiling(envelopes, 0, 1200, catalogue_scope=scope) == 1
    assert catalogued_arrival_ceiling([], 0, 1200, catalogue_scope=scope) == 0


def test_partial_catalogue_allows_pairs_on_opposite_sides_of_scope():
    assert catalogued_arrival_ceiling(
        [(0, 1, 0)], 0, 1200, catalogue_scope=[(0, 300), (301, 1200)]
    ) == 1
    assert catalogued_arrival_ceiling(
        [(300, 301, 300)], 0, 1200, catalogue_scope=[(1, 1200)]
    ) == 1


def test_partial_catalogue_spaces_cutoffs_across_separate_gaps():
    scope = [(1, 40), (41, 300), (301, 340), (341, 1200)]
    assert catalogued_arrival_ceiling([], 0, 1200, catalogue_scope=scope) == 1


@pytest.mark.parametrize("scope", [[(-1, 1)], [(3, 1201)], [(1, 1)], [(False, 3)], [(0, 1.0)]])
def test_partial_catalogue_refuses_invalid_scope(scope):
    with pytest.raises(ValueError, match="integer catalogue interval"):
        catalogued_arrival_ceiling([], 0, 1200, catalogue_scope=scope)
