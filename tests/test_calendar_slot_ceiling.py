from bisect import bisect_left
from random import Random

import pytest

from sara_engine.evaluation.calendar_slot_ceiling import (
    ReceiptDelayEnvelope,
    catalogued_arrival_capacity,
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


def test_relative_delay_uses_both_bounds_at_the_inclusive_expiry():
    current = (0, 1, None)
    assert delayed_arrival_ceiling([current, ReceiptDelayEnvelope(300, 301, 600, 300)], 0, 601) == 1
    assert delayed_arrival_ceiling([current, ReceiptDelayEnvelope(300, 301, 601, 300)], 0, 602) == 0
    assert delayed_arrival_ceiling([current, ReceiptDelayEnvelope(300, 301, 599, 301)], 0, 602) == 0
    assert delayed_arrival_ceiling([current, ReceiptDelayEnvelope(400, 401, None, 200)], 0, 601) == 1
    assert delayed_arrival_ceiling([current, ReceiptDelayEnvelope(400, 401, None, 201)], 0, 602) == 0


def test_relative_delay_eliminates_only_copies_with_evidence():
    late = ReceiptDelayEnvelope(0, 1200, minimum_delay=1)
    assert catalogued_arrival_capacity([late], 0, 1200, catalogue_scope=[(0, 1200)]) == (0, 0)
    assert catalogued_arrival_capacity([late], 0, 1200, catalogue_scope=[(1, 1200)]) == (1, 1)
    assert catalogued_arrival_capacity(
        [late, (0, 1, None)], 0, 1200, catalogue_scope=[(0, 1200)],
    ) == (1, 1)
    # The second zero-delay copy is too close to the split end to be a cutoff.
    assert catalogued_arrival_capacity(
        [late, (600, 601, None), (0, 1, None)], 0, 1200, catalogue_scope=[(0, 1200)],
    ) == (1, 1)


@pytest.mark.parametrize("minimum_delay", [True, -1, 0.5, None])
def test_relative_delay_rejects_invalid_lower_bounds(minimum_delay):
    with pytest.raises(ValueError, match="nonnegative integer minimum receipt delay"):
        delayed_arrival_ceiling([ReceiptDelayEnvelope(0, 1, minimum_delay=minimum_delay)], 0, 601)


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


def test_capacity_keeps_expiry_inside_split_and_preserves_unknown_scope():
    assert catalogued_arrival_capacity([], 0, 1200, catalogue_scope=[]) == (10, 1)
    assert catalogued_arrival_capacity([], 0, 1200, catalogue_scope=[(0, 1200)]) == (0, 0)
    assert catalogued_arrival_capacity([], 0, 600, catalogue_scope=[]) == (0, 0)
    assert catalogued_arrival_capacity([], 0, 601, catalogue_scope=[]) == (1, 1)


def test_capacity_counts_utc_days_independently_of_a_greedy_schedule():
    midnight = 86400
    start, stop = midnight - 200, midnight + 1200
    times = [midnight - 100, midnight - 40, midnight + 10]
    # Earliest-fit scheduling picks both pre-midnight cutoffs. Choosing the
    # first and third instead can cover two dates with the same arrival count.
    envelopes = [(tick, tick + 1, None) for tick in times]
    envelopes += [(tick + 300, tick + 301, tick + 301) for tick in times]
    assert catalogued_arrival_capacity(
        envelopes, start, stop, catalogue_scope=[(start, stop)],
    ) == (2, 2)
    # The two cutoffs on different dates compete when these are the only ones.
    assert catalogued_arrival_capacity(
        envelopes[1:] + [envelopes[1]], start, stop, catalogue_scope=[(start, stop)],
    ) == (1, 1)


def test_capacity_counts_partial_utc_dates_and_deduplicates_split_intervals():
    assert catalogued_arrival_capacity(
        [(-42, -41, None), (-2, -1, None), (60, 61, None), (450, 451, 550)],
        -120, 720, catalogue_scope=[(-120, 300), (280, 720)],
    ) == (2, 2)


def test_capacity_can_rule_out_fit_day_gate_even_when_arrival_ceiling_is_high():
    split_stop = 270 * 86400
    coverage_stop = 179 * 86400
    envelope = [(0, coverage_stop, None)]
    exhaustive = catalogued_arrival_capacity(envelope, 0, split_stop, catalogue_scope=[(0, split_stop)])
    uninspected = catalogued_arrival_capacity(envelope, 0, split_stop, catalogue_scope=[(0, coverage_stop)])
    assert exhaustive.cutoffs >= 70_212
    assert exhaustive.utc_days == 179
    assert uninspected.utc_days == 270


def test_capacity_matches_direct_tick_reference_on_fragmented_catalogues():
    rng = Random(62)
    for _ in range(120):
        midnight = rng.choice((0, 86400))
        start, stop = midnight - 160, midnight + 701
        gaps = sorted({rng.randrange(start, stop) for _ in range(16)})
        edges = [start, *(bound for tick in gaps for bound in (tick, tick + 1)), stop]
        scope = [(lo, hi) for lo, hi in zip(edges[::2], edges[1::2]) if lo < hi]
        envelopes = []
        available = {tick: tick for tick in gaps}
        for _ in range(9):
            first = rng.randrange(start, stop)
            end = min(stop, first + rng.randrange(1, 8))
            release = rng.choice((None, first, first + rng.randrange(1, 450)))
            delay = rng.choice((0, 0, 1, 50, 300, 301, 600))
            if delay:
                envelopes.append(ReceiptDelayEnvelope(first, end, release, delay))
            else:
                envelopes.append((first, end, release))
            for tick in range(first, end):
                receipt = tick + delay if release is None else max(tick + delay, release)
                available[tick] = min(available.get(tick, receipt), receipt)
        cutoffs = sorted(
            tick for tick, receipt in available.items()
            if receipt == tick and tick + 600 < stop
            and any(300 <= event - tick <= 600 and ready <= tick + 600
                    for event, ready in available.items())
        )
        best = [0] * (len(cutoffs) + 1)
        for index in range(len(cutoffs) - 1, -1, -1):
            next_index = bisect_left(cutoffs, cutoffs[index] + 60)
            best[index] = max(best[index + 1], 1 + best[next_index])
        assert catalogued_arrival_capacity(
            envelopes, start, stop, catalogue_scope=scope,
        ) == (best[0], min(best[0], len({tick // 86400 for tick in cutoffs})))
