from bisect import bisect_left
from itertools import combinations, product
from random import Random

import pytest

from sara_engine.evaluation.calendar_slot_ceiling import (
    ReceiptDelayEnvelope,
    catalogued_arrival_capacity,
    catalogued_arrival_ceiling,
    complete_interval_ceiling,
    delayed_arrival_ceiling,
    integration_receipt_envelope,
)
from sara_engine.evaluation.capture_coverage import delayed_outcome_coverage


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


@pytest.mark.parametrize("outcomes,scope_end,split_stop,expected", [
    ([(301, 302, 301)], 601, 601, (0, 0)),
    ([(300, 301, 600)], 601, 601, (1, 1)),
    ([(300, 301, 601), (301, 302, 301)], 601, 601, (0, 0)),
    ([ReceiptDelayEnvelope(300, 301, minimum_delay=300)], 601, 601, (1, 1)),
    ([ReceiptDelayEnvelope(300, 301, minimum_delay=301)], 601, 601, (0, 0)),
    ([], 300, 601, (1, 1)),
    ([(300, 301, 300)], 600, 600, (0, 0)),
])
def test_exact_outcome_requires_receipt_at_the_registered_offset(outcomes, scope_end, split_stop, expected):
    assert catalogued_arrival_capacity(
        [(0, 1, 0)], 0, split_stop, catalogue_scope=((0, split_stop),),
        outcome_envelopes=outcomes, outcome_catalogue_scope=((0, scope_end),), exact_outcome=True,
    ) == expected


@pytest.mark.parametrize("scale", [1, 1000])
@pytest.mark.parametrize("period,shared", [(None, False), (60, True), (70, True), (70, False)])
def test_exact_outcome_capacity_matches_schedules_across_midnight(scale, period, shared):
    day = 86_400 * scale
    start = day - 90 * scale + 1
    stop = day + 650 * scale
    cutoffs = [start + offset * scale for offset in (0, 29, 60, 91, 120)]
    current = [(tick, tick + 1, tick) for tick in cutoffs]
    grid = None if period is None else (start, period * scale)
    scope = ((start, stop),)
    for choices in product(range(3), repeat=len(cutoffs)):
        records = {}
        for cutoff, choice in zip(cutoffs, choices):
            outcome = cutoff + 300 * scale
            if outcome >= stop or choice == 0:
                continue
            records[outcome] = cutoff + 600 * scale + (choice == 2)
            if outcome + 1 < stop:
                records[outcome + 1] = outcome + 1
        eligible = []
        for cutoff in cutoffs:
            outcome = cutoff + 300 * scale
            expiry = cutoff + 600 * scale
            if expiry >= stop or records.get(outcome, expiry + 1) > expiry:
                continue
            if grid is not None and (cutoff - grid[0]) % grid[1]:
                continue
            if shared and (outcome - grid[0]) % grid[1]:
                continue
            eligible.append(cutoff)
        schedules = [
            schedule for size in range(len(eligible) + 1) for schedule in combinations(eligible, size)
            if all(b - a >= 60 * scale for a, b in zip(schedule, schedule[1:]))
        ]
        expected = (max(map(len, schedules)), max(len({tick // day for tick in s}) for s in schedules))
        assert catalogued_arrival_capacity(
            current, start, stop, catalogue_scope=scope,
            outcome_envelopes=[(tick, tick + 1, release) for tick, release in records.items()],
            outcome_catalogue_scope=scope, ticks_per_second=scale, cutoff_grid=grid,
            outcome_on_cutoff_grid=shared, exact_outcome=True,
        ) == expected


@pytest.mark.parametrize("options", [{"exact_outcome": 1}, {"exact_outcome": True, "require_outcome_record": False}])
def test_exact_outcome_rejects_ambiguous_settings(options):
    with pytest.raises(ValueError, match="exact outcome requires"):
        catalogued_arrival_capacity([], 0, 601, catalogue_scope=(), **options)


def test_exact_outcome_retains_documented_full_window_gaps():
    assert catalogued_arrival_capacity(
        [(0, 1, 0), (300, 301, 300)], 0, 601, catalogue_scope=((0, 601),),
        exact_outcome=True, known_observation_gaps=((600, 601),),
    ) == (0, 0)


def test_event_absence_capacity_keeps_quiet_window_only_with_possible_current_receipt():
    scope = ((0, 601),)
    current = (0, 1, 0)
    assert catalogued_arrival_capacity([current], 0, 601, catalogue_scope=scope) == (0, 0)
    assert catalogued_arrival_capacity(
        [current], 0, 601, catalogue_scope=scope, require_outcome_record=False,
    ) == (1, 1)
    assert catalogued_arrival_capacity(
        [(0, 1, 1)], 0, 601, catalogue_scope=scope, require_outcome_record=False,
    ) == (0, 0)
    assert catalogued_arrival_capacity(
        [], 0, 601, catalogue_scope=scope, require_outcome_record=False,
    ) == (0, 0)
    assert catalogued_arrival_capacity(
        [current], 0, 600, catalogue_scope=((0, 600),), require_outcome_record=False,
    ) == (0, 0)


def test_possible_quiet_window_still_requires_expiry_coverage_to_verify_absence():
    assert catalogued_arrival_capacity(
        [(0, 1, 0)], 0, 601, catalogue_scope=((0, 601),), require_outcome_record=False,
    ) == (1, 1)
    coverage = dict(
        observation_spans=((300, 600),), receipt_spans=((300, 600, 600),), expiry_observation_covered=True,
    )
    assert not delayed_outcome_coverage(0, 0, 601, expiry_receipt_available_by=None, **coverage).verified
    assert delayed_outcome_coverage(0, 0, 601, expiry_receipt_available_by=600, **coverage).verified


@pytest.mark.parametrize("gap,expected", [((299, 300), 1), ((300, 301), 0), ((600, 601), 0), ((601, 602), 1)])
def test_event_absence_capacity_preserves_inclusive_observation_gap_exclusions(gap, expected):
    assert catalogued_arrival_capacity(
        [(0, 1, 0)], 0, 602, catalogue_scope=((0, 602),),
        require_outcome_record=False, known_observation_gaps=[gap],
    ) == (expected, expected)


@pytest.mark.parametrize("options,expected", [
    ({"outcome_receipt_not_before_spans": ((600, 601, 600),)}, 1),
    ({"outcome_receipt_not_before_spans": ((600, 601, 601),)}, 0),
    ({"outcome_receipt_minimum_delay_spans": ((600, 601, 1),)}, 0),
    ({"continuity_break_bounds": ((200, 200),)}, 0),
])
def test_event_absence_capacity_preserves_receipt_and_continuity_exclusions(options, expected):
    assert catalogued_arrival_capacity(
        [(0, 1, 0)], 0, 601, catalogue_scope=((0, 601),), require_outcome_record=False, **options,
    ) == (expected, expected)


@pytest.mark.parametrize("value", [0, "False", None])
def test_outcome_record_requirement_must_be_boolean(value):
    with pytest.raises(ValueError, match="outcome record requirement"):
        catalogued_arrival_capacity([], 0, 601, catalogue_scope=[], require_outcome_record=value)


@pytest.mark.parametrize("gap", [None, 0, 299, 300, 600, 660])
@pytest.mark.parametrize("requires_record", [True, False])
def test_event_capacity_matches_direct_enumeration_of_records_and_quiet_windows(gap, requires_record):
    stop = 1001
    ticks = (0, 59, 60, 299, 300, 600, 660)
    gaps = () if gap is None else ((gap, gap + 1),)
    for count in range(len(ticks) + 1):
        for records in combinations(ticks, count):
            eligible = set()
            for cutoff in records:
                start, expiry = cutoff + 300, cutoff + 600
                if expiry >= stop or gap == cutoff or (gap is not None and start <= gap <= expiry):
                    continue
                if not requires_record or any(start <= event <= expiry for event in records):
                    eligible.add(cutoff)
            ceiling = max(
                len(schedule)
                for size in range(len(eligible) + 1)
                for schedule in combinations(sorted(eligible), size)
                if all(later - earlier >= 60 for earlier, later in zip(schedule, schedule[1:]))
            )
            assert catalogued_arrival_capacity(
                [(tick, tick + 1, tick) for tick in records], 0, stop, catalogue_scope=((0, stop),),
                require_outcome_record=requires_record, known_observation_gaps=gaps,
            ) == (ceiling, int(ceiling > 0))


def test_sparse_burst_calendar_does_not_prune_all_event_absence_cutoffs():
    stop = 270 * 86_400
    records = [(tick, tick + 1, tick) for burst in range(0, stop, 900) for tick in range(burst, burst + 300, 60)]
    assert catalogued_arrival_capacity(records, 0, stop, catalogue_scope=((0, stop),)) == (0, 0)
    assert catalogued_arrival_capacity(
        records, 0, stop, catalogue_scope=((0, stop),), require_outcome_record=False,
    ) == (129_600, 270)


def test_typed_catalogues_keep_current_records_and_outcome_records_in_their_roles():
    scope = ((0, 901),)
    current = [(0, 1, 0)]
    outcomes = [(300, 301, 300), (600, 601, 600)]
    assert catalogued_arrival_capacity(current + outcomes, 0, 901, catalogue_scope=scope) == (2, 1)
    assert catalogued_arrival_capacity(
        current, 0, 901, catalogue_scope=scope, outcome_envelopes=outcomes, outcome_catalogue_scope=scope,
    ) == (1, 1)
    current.append((300, 301, 300))
    assert catalogued_arrival_capacity(
        current, 0, 901, catalogue_scope=scope, outcome_envelopes=[], outcome_catalogue_scope=scope,
    ) == (0, 0)
    assert catalogued_arrival_capacity(
        current, 0, 901, catalogue_scope=scope,
        require_outcome_record=False, outcome_envelopes=[], outcome_catalogue_scope=scope,
    ) == (2, 1)


@pytest.mark.parametrize("current_scope,outcome_scope,expected", [
    (((0, 601),), ((0, 601),), 0),
    (((1, 601),), ((0, 601),), 0),
    (((0, 601),), ((0, 600),), 0),
    (((1, 601),), ((0, 600),), 1),
])
def test_typed_catalogues_keep_independent_uninspected_ticks(current_scope, outcome_scope, expected):
    assert catalogued_arrival_capacity(
        [], 0, 601, catalogue_scope=iter(current_scope),
        outcome_envelopes=(), outcome_catalogue_scope=iter(outcome_scope),
    ) == (expected, expected)


@pytest.mark.parametrize("tick,release,split_stop,expected", [
    (299, 299, 602, 0), (300, 600, 602, 1), (600, 600, 602, 1), (601, 601, 602, 0),
    (300, 601, 602, 0), (599, 599, 600, 0),
])
def test_typed_catalogues_keep_outcome_clock_boundaries(tick, release, split_stop, expected):
    scope = ((0, split_stop),)
    assert catalogued_arrival_capacity(
        [(0, 1, 0)], 0, split_stop, catalogue_scope=scope,
        outcome_envelopes=[(tick, tick + 1, release)], outcome_catalogue_scope=scope,
    ) == (expected, expected)


def test_typed_catalogues_preserve_timely_alternatives_and_validate_each_inventory():
    scope = ((0, 601),)
    outcomes = [ReceiptDelayEnvelope(300, 301, minimum_delay=301), (300, 301, 600)]
    assert catalogued_arrival_capacity(
        iter([(0, 1, 0)]), 0, 601, catalogue_scope=scope,
        outcome_envelopes=iter(outcomes), outcome_catalogue_scope=scope,
    ) == (1, 1)
    with pytest.raises(ValueError, match="observation envelope inside the split"):
        catalogued_arrival_capacity(
            [(0, 1, 0)], 0, 601, catalogue_scope=scope,
            outcome_envelopes=[(601, 602, None)], outcome_catalogue_scope=scope,
        )


@pytest.mark.parametrize("arguments", [{"outcome_envelopes": ()}, {"outcome_catalogue_scope": ()}])
def test_explicit_outcome_inventory_requires_explicit_scope(arguments):
    with pytest.raises(ValueError, match="outcome envelopes and an outcome catalogue scope together"):
        catalogued_arrival_capacity([], 0, 601, catalogue_scope=(), **arguments)


@pytest.mark.parametrize("current_hole", [None, 1, 60])
@pytest.mark.parametrize("outcome_hole", [None, 300, 600])
def test_typed_capacity_matches_enumerated_schedules(current_hole, outcome_hole):
    stop = 721
    current_scope = ((0, stop),) if current_hole is None else ((0, current_hole), (current_hole + 1, stop))
    outcome_scope = ((0, stop),) if outcome_hole is None else ((0, outcome_hole), (outcome_hole + 1, stop))
    current_ticks = (0, 60, 120)
    outcome_ticks = (300, 361, 660)
    for current_size in range(4):
        for current in combinations(current_ticks, current_size):
            ready_current = {tick for tick in current if tick != 60}
            if current_hole is not None:
                ready_current.add(current_hole)
            for outcome_size in range(4):
                for outcome in combinations(outcome_ticks, outcome_size):
                    ready_outcomes = [(tick, 661 if tick == 361 else tick) for tick in outcome]
                    if outcome_hole is not None:
                        ready_outcomes.append((outcome_hole, outcome_hole))
                    eligible = sorted(
                        cutoff for cutoff in ready_current
                        if cutoff + 600 < stop and any(
                            cutoff + 300 <= tick <= cutoff + 600 and ready <= cutoff + 600
                            for tick, ready in ready_outcomes
                        )
                    )
                    ceiling = max(
                        len(schedule) for size in range(len(eligible) + 1) for schedule in combinations(eligible, size)
                        if all(right - left >= 60 for left, right in zip(schedule, schedule[1:]))
                    )
                    assert catalogued_arrival_capacity(
                        [(tick, tick + 1, tick + int(tick == 60)) for tick in current],
                        0, stop, catalogue_scope=current_scope,
                        outcome_envelopes=[(tick, tick + 1, 661 if tick == 361 else tick) for tick in outcome],
                        outcome_catalogue_scope=outcome_scope,
                    ) == (ceiling, int(ceiling > 0))


@pytest.mark.parametrize("event,available_by,expected", [
    (299, 299, 1), (300, 300, 0), (300, 600, 0), (600, 600, 0),
    (300, 601, 1), (600, 601, 1), (601, 601, 1),
])
def test_confirmed_receipt_excludes_absence_only_by_inclusive_expiry(event, available_by, expected):
    assert catalogued_arrival_capacity(
        [(0, 1, 0)], 0, 602, catalogue_scope=((0, 602),), require_outcome_record=False,
        confirmed_outcome_receipts=[(event, available_by)],
    ) == (expected, expected)


@pytest.mark.parametrize("certificate", [
    (False, 600), (300, True), (300, None), (300.0, 600), (-1, 600), (601, 601), (300, 299),
])
def test_absence_capacity_rejects_invalid_confirmed_receipts(certificate):
    with pytest.raises(ValueError, match="outcome tick in the split and an upper receipt bound"):
        catalogued_arrival_capacity(
            [], 0, 601, catalogue_scope=(), require_outcome_record=False, confirmed_outcome_receipts=[certificate],
        )


def test_absence_capacity_rejects_required_outcomes_and_conflicting_grid_evidence():
    with pytest.raises(ValueError, match="absence class requires optional outcome records"):
        catalogued_arrival_capacity([], 0, 601, catalogue_scope=(), confirmed_outcome_receipts=[(300, 300)])
    with pytest.raises(ValueError, match="on the shared outcome grid"):
        catalogued_arrival_capacity(
            [], 0, 601, catalogue_scope=(), require_outcome_record=False, confirmed_outcome_receipts=[(301, 301)],
            cutoff_grid=(0, 60), outcome_on_cutoff_grid=True,
        )


def test_possible_outcome_without_a_timely_receipt_certificate_keeps_absence_possible():
    scope = ((0, 601),)
    current = [(0, 1, 0)]
    possible_outcome = [(300, 301, 300)]
    assert catalogued_arrival_capacity(
        current, 0, 601, catalogue_scope=scope, outcome_envelopes=possible_outcome, outcome_catalogue_scope=scope,
    ) == (1, 1)
    assert catalogued_arrival_capacity(
        current, 0, 601, catalogue_scope=scope, require_outcome_record=False,
        outcome_envelopes=possible_outcome, outcome_catalogue_scope=scope,
    ) == (1, 1)


@pytest.mark.parametrize("scale", [1, 1000])
@pytest.mark.parametrize("trim_split", [False, True])
def test_absence_capacity_matches_enumerated_schedules_across_midnight(scale, trim_split):
    midnight = 86_400
    start, stop = midnight - 61, midnight + (600 if trim_split else 661)
    current_ticks = [midnight + offset for offset in (-61, -60, -1, 0, 59, 60)]
    receipts = [(midnight + event, midnight + receipt) for event, receipt in (
        (239, 239), (240, 240), (299, 600), (300, 600), (539, 539), (599, 599),
    )]
    for count in range(len(receipts) + 1):
        for confirmed in combinations(receipts, count):
            eligible = [
                tick for tick in current_ticks
                if tick + 600 < stop and not any(
                    tick + 300 <= event <= tick + 600 and receipt <= tick + 600
                    for event, receipt in confirmed
                )
            ]
            schedules = [
                schedule for size in range(len(eligible) + 1) for schedule in combinations(eligible, size)
                if all(right - left >= 60 for left, right in zip(schedule, schedule[1:]))
            ]
            expected = (
                max(map(len, schedules)),
                max(len({tick // 86_400 for tick in schedule}) for schedule in schedules),
            )
            assert catalogued_arrival_capacity(
                ((tick * scale, tick * scale + 1, tick * scale) for tick in current_ticks),
                start * scale, stop * scale, catalogue_scope=((start * scale, stop * scale),),
                ticks_per_second=scale, require_outcome_record=False,
                confirmed_outcome_receipts=((event * scale, receipt * scale) for event, receipt in confirmed),
            ) == expected


def test_confirmed_outcome_calendar_can_rule_out_negative_support_despite_capacity():
    stop = 270 * 86_400
    assert catalogued_arrival_capacity([], 0, stop, catalogue_scope=[], require_outcome_record=False) == (388_790, 270)
    confirmed = ((tick, tick) for tick in range(300, stop, 300))
    assert catalogued_arrival_capacity(
        [], 0, stop, catalogue_scope=[], require_outcome_record=False, confirmed_outcome_receipts=confirmed,
    ) == (0, 0)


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


@pytest.mark.parametrize("reference,expected", [("start", (0, 0)), ("end", (10, 1))])
def test_measurement_span_keeps_source_cutoffs_and_applies_integration_delay(reference, expected):
    stop = 1_200_000
    envelope = integration_receipt_envelope(
        0, stop, timestamp_reference=reference, minimum_integration_ticks=60_000,
    )
    assert (envelope.start, envelope.stop) == (0, stop)
    assert catalogued_arrival_capacity(
        [envelope], 0, stop, catalogue_scope=[(0, stop)], ticks_per_second=1000,
    ) == expected


@pytest.mark.parametrize("duration,first_release,expected", [
    (300_000, None, (1, 1)),
    (300_001, None, (0, 0)),
    (300_000, 600_000, (1, 1)),
    (300_000, 600_001, (0, 0)),
])
def test_start_tagged_outcome_must_finish_and_release_by_original_expiry(duration, first_release, expected):
    outcome = integration_receipt_envelope(
        300_000, 300_001, timestamp_reference="start", minimum_integration_ticks=duration,
        available_not_before=first_release,
    )
    stop = 600_002
    assert catalogued_arrival_capacity(
        [(0, 1, 0), outcome], 0, stop, catalogue_scope=[(0, stop)], ticks_per_second=1000,
    ) == expected


@pytest.mark.parametrize("start,stop,reference,duration,release", [
    (False, 1, "start", 1, None),
    (1, 1, "start", 1, None),
    (0, 1, "middle", 1, None),
    (0, 1, "start", 0, None),
    (0, 1, "start", True, None),
    (0, 1, "start", 1.0, None),
    (0, 1, "end", 1, True),
])
def test_integration_envelope_requires_supported_reference_and_exact_clock(start, stop, reference, duration, release):
    with pytest.raises(ValueError):
        integration_receipt_envelope(
            start, stop, timestamp_reference=reference, minimum_integration_ticks=duration,
            available_not_before=release,
        )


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


@pytest.mark.parametrize("offset_ms,expected", [(59_998, (256_316, 179)), (59_999, (256_317, 180))])
def test_capacity_checks_cross_midnight_spacing_at_the_fit_day_gate(offset_ms, expected):
    day = 86_400_000
    split_stop = 270 * day
    cutoffs = [day - 1, day + offset_ms]
    envelopes = [(tick, tick + 1, tick) for tick in cutoffs]
    for tick in cutoffs:
        outcome = tick + 300_000
        envelopes.append(ReceiptDelayEnvelope(outcome, outcome + 1, minimum_delay=1))
    envelopes.append((2 * day, 180 * day, None))
    capacity = catalogued_arrival_capacity(
        envelopes, 0, split_stop, catalogue_scope=[(0, split_stop)], ticks_per_second=1000,
    )
    assert capacity == expected


@pytest.mark.parametrize("ticks_per_second", [1, 1000])
@pytest.mark.parametrize("with_observation_gaps", [False, True])
@pytest.mark.parametrize("grid_mode", ["none", "current", "shared"])
def test_capacity_matches_direct_tick_reference_on_fragmented_catalogues(
    ticks_per_second, with_observation_gaps, grid_mode,
):
    rng = Random(62)
    receipt_rng = Random(64)
    day = 86400 * ticks_per_second
    minimum_delay = 300 * ticks_per_second
    expiry = 600 * ticks_per_second
    spacing = 60 * ticks_per_second
    for _ in range(120):
        midnight = rng.choice((0, day))
        start, stop = midnight - 160 * ticks_per_second, midnight + 701 * ticks_per_second
        gaps = sorted({rng.randrange(start, stop) for _ in range(16)})
        edges = [start, *(bound for tick in gaps for bound in (tick, tick + 1)), stop]
        scope = [(lo, hi) for lo, hi in zip(edges[::2], edges[1::2]) if lo < hi]
        outages = []
        if with_observation_gaps:
            for _ in range(4):
                first = rng.randrange(start, stop)
                outages.append((first, min(stop, first + rng.randrange(1, 40 * ticks_per_second))))
        grid = None
        if grid_mode != "none":
            # Anchor at one of the possible observations so the reference
            # includes both eligible and off-grid candidates.
            grid = (gaps[0], rng.choice((1, 3, 40 * ticks_per_second, spacing + 1)))
        envelopes = []
        available = {tick: tick for tick in gaps}
        for _ in range(9):
            first = rng.randrange(start, stop)
            end = min(stop, first + rng.randrange(1, 8))
            release = rng.choice((None, first, first + rng.randrange(1, 450 * ticks_per_second)))
            delay = rng.choice((0, 0, 1, 50 * ticks_per_second, minimum_delay, minimum_delay + 1, expiry))
            if delay:
                envelopes.append(ReceiptDelayEnvelope(first, end, release, delay))
            else:
                envelopes.append((first, end, release))
            for tick in range(first, end):
                receipt = tick + delay if release is None else max(tick + delay, release)
                available[tick] = min(available.get(tick, receipt), receipt)
        cutoffs = sorted(
            tick for tick, receipt in available.items()
            if receipt == tick and tick + expiry < stop
            and (grid is None or (tick - grid[0]) % grid[1] == 0)
            and all(not (a <= tick < b or a <= tick + expiry and tick + minimum_delay < b)
                    for a, b in outages)
            and any(
                minimum_delay <= event - tick <= expiry and ready <= tick + expiry
                and (grid_mode != "shared" or (event - grid[0]) % grid[1] == 0)
                for event, ready in available.items()
            )
        )
        receipt_bounds = []
        relative_bounds = []
        for _ in range(5):
            first = receipt_rng.randrange(start, stop)
            end = min(stop, first + receipt_rng.randrange(1, 200 * ticks_per_second))
            release = end + receipt_rng.randrange(0, 450 * ticks_per_second)
            receipt_bounds.append((first, end, release))
            delay = receipt_rng.choice((0, 1, minimum_delay - 1, minimum_delay, expiry + 1))
            relative_bounds.append((first, end, delay))
        for bounds, delays in (([], []), (receipt_bounds, []), (receipt_bounds, relative_bounds)):
            eligible = [
                tick for tick in cutoffs
                if not any(first <= tick + expiry < release and tick + minimum_delay < end
                           for first, end, release in bounds)
                and not any(
                    max(first, tick + minimum_delay) <= min(end - 1, tick + expiry)
                    and min(end - 1, tick + expiry) + delay > tick + expiry
                    for first, end, delay in delays
                )
            ]
            best = [0] * (len(eligible) + 1)
            best_days = [0] * (len(eligible) + 1)
            for index in range(len(eligible) - 1, -1, -1):
                tick = eligible[index]
                next_index = bisect_left(eligible, tick + spacing)
                best[index] = max(best[index + 1], 1 + best[next_index])
                next_date_start = (tick // day + 1) * day
                next_date_index = bisect_left(eligible, max(tick + spacing, next_date_start))
                best_days[index] = max(best_days[index + 1], 1 + best_days[next_date_index])
            assert catalogued_arrival_capacity(
                envelopes, start, stop, catalogue_scope=scope, ticks_per_second=ticks_per_second,
                known_observation_gaps=outages, cutoff_grid=grid, outcome_on_cutoff_grid=grid_mode == "shared",
                outcome_receipt_not_before_spans=iter(bounds),
                outcome_receipt_minimum_delay_spans=iter(delays),
            ) == (best[0], best_days[0])


@pytest.mark.parametrize("gap,expected", [
    ((125, 126), (0, 0)),
    ((300_124, 300_125), (1, 1)),
    ((300_125, 300_126), (0, 0)),
    ((450_125, 450_126), (0, 0)),
    ((600_125, 600_126), (0, 0)),
    ((600_126, 600_127), (1, 1)),
])
def test_observation_gaps_use_exact_inclusive_outcome_boundaries(gap, expected):
    only_cutoff = (125, 126, None)
    outcome = (390_125, 390_126, 390_126)
    assert catalogued_arrival_capacity(
        [only_cutoff, outcome], 0, 600_130, catalogue_scope=[(0, 600_130)],
        ticks_per_second=1000, known_observation_gaps=[gap],
    ) == expected


def test_short_daily_captures_have_fewer_complete_outcome_windows_than_pairs():
    stop = 2 * 86400
    gaps = [(0, 18000), (18900, 104400), (105300, stop)]
    assert catalogued_arrival_capacity([], 0, stop, catalogue_scope=[]) == (2870, 2)
    assert catalogued_arrival_capacity(
        [], 0, stop, catalogue_scope=[], known_observation_gaps=gaps,
    ) == (10, 2)
    # An incomplete catalogue gives no independent evidence of an outage.
    captures = [(18000, 18900, None), (104400, 105300, None)]
    assert catalogued_arrival_capacity(captures, 0, stop, catalogue_scope=[(0, stop)]) == (20, 2)


@pytest.mark.parametrize("bounds,expected", [
    ([], (1, 1)),
    ([(125, 126, 600_126)], (1, 1)),
    ([(300_124, 300_125, 600_126)], (1, 1)),
    ([(300_125, 300_126, 600_125)], (1, 1)),
    ([(300_125, 300_126, 600_126)], (0, 0)),
    ([(400_125, 400_126, 600_124), (400_125, 400_127, 600_126)], (0, 0)),
    ([(600_125, 600_126, 600_126)], (0, 0)),
    ([(600_126, 600_127, 600_127)], (1, 1)),
])
def test_outcome_receipt_bounds_apply_to_the_full_inclusive_window(bounds, expected):
    stop = 600_130
    # A qualifying pair may exist even when another tick in its window is late.
    envelopes = [(125, 126, 125), ReceiptDelayEnvelope(390_125, 390_126, minimum_delay=1)]
    assert catalogued_arrival_capacity(
        envelopes, 0, stop, catalogue_scope=[(0, stop)], ticks_per_second=1000,
        outcome_receipt_not_before_spans=bounds,
    ) == expected


def test_delayed_receipt_bound_can_rule_out_days_even_with_enough_arrivals():
    stop = 270 * 86400
    deferred_start = 179 * 86400
    assert catalogued_arrival_capacity([], 0, stop, catalogue_scope=[]) == (388_790, 270)
    assert catalogued_arrival_capacity(
        [], 0, stop, catalogue_scope=[],
        outcome_receipt_not_before_spans=[(deferred_start, stop, stop)],
    ) == (257_750, 179)


@pytest.mark.parametrize("tick,delay,expected", [
    (300_124, 300_002, (1, 1)),  # Before the outcome window.
    (300_125, 300_000, (1, 1)),  # Receipt exactly at expiry.
    (300_125, 300_001, (0, 0)),
    (500_125, 100_000, (1, 1)),
    (500_125, 100_001, (0, 0)),
    (600_124, 1, (1, 1)),
    (600_124, 2, (0, 0)),
    (600_125, 0, (1, 1)),
    (600_125, 1, (0, 0)),  # The expiry tick itself needs completeness evidence.
    (600_126, 1, (1, 1)),
])
def test_relative_outcome_receipt_bound_excludes_only_proven_late_ticks(tick, delay, expected):
    stop = 600_127
    envelopes = [(125, 126, 125), ReceiptDelayEnvelope(390_125, 390_126, minimum_delay=1)]
    assert catalogued_arrival_capacity(
        envelopes, 0, stop, catalogue_scope=[(0, stop)], ticks_per_second=1000,
        outcome_receipt_minimum_delay_spans=[(tick, tick + 1, delay)],
    ) == expected


def test_relative_outcome_receipt_bound_covers_quiet_microseconds_off_the_outcome_grid():
    day = 86_400_000_000
    stop = 270 * day
    # The first tick with a pending completeness witness is off-grid.
    bound_start = 179 * day - 1
    capacity = catalogued_arrival_capacity(
        [], 0, stop, catalogue_scope=[], ticks_per_second=1_000_000,
        cutoff_grid=(0, 1_000_000), outcome_on_cutoff_grid=True,
        outcome_receipt_minimum_delay_spans=[(bound_start, stop, 1)],
    )
    assert capacity == (257_750, 179)

    # This span includes a quiet tick just before expiry, with no on-grid tags.
    quiet_tick = 599_999_999
    assert catalogued_arrival_capacity(
        [], 0, 600_000_001, catalogue_scope=[], ticks_per_second=1_000_000,
        cutoff_grid=(0, 1_000_000), outcome_on_cutoff_grid=True,
        outcome_receipt_minimum_delay_spans=[(quiet_tick, quiet_tick + 1, 2)],
    ) == (0, 0)


@pytest.mark.parametrize("start,end,delay,expected", [
    (300_124, 300_125, 300_002, (1, 1)),
    (300_125, 300_126, 300_000, (1, 1)),
    (300_125, 300_126, 300_001, (0, 0)),
    (599_125, 599_126, 990, (1, 1)),
    (599_125, 599_126, 1_000, (1, 1)),
    (599_125, 599_126, 1_001, (0, 0)),
    (600_124, 600_125, 2, (1, 1)),
    (600_124, 600_126, 1, (0, 0)),
    (600_125, 600_126, 0, (1, 1)),
    (600_125, 600_126, 990, (0, 0)),
    (600_126, 600_127, 1, (1, 1)),
])
def test_scheduled_delay_preserves_grid_phase_and_exact_expiry(start, end, delay, expected):
    envelopes = [(125, 126, None), (390_125, 390_126, None)]
    assert catalogued_arrival_capacity(
        envelopes, 0, 600_130, catalogue_scope=[(0, 600_130)], ticks_per_second=1000,
        cutoff_grid=(125, 1000), outcome_on_cutoff_grid=True,
        scheduled_outcome_receipt_delay_spans=[(start, end, delay)],
    ) == expected


def test_scheduled_delay_retains_full_window_evidence_when_expiry_is_off_grid():
    stop = 600_126
    envelopes = [(125, 126, None), (350_125, 350_126, None)]
    options = dict(
        catalogue_scope=[(0, stop)], ticks_per_second=1000,
        cutoff_grid=(125, 70_000), outcome_on_cutoff_grid=True,
    )
    evidence = [(560_125, 560_126, 40_000), (600_125, 600_126, 1)]
    assert catalogued_arrival_capacity(
        envelopes, 0, stop, **options, scheduled_outcome_receipt_delay_spans=evidence,
    ) == (1, 1)
    assert catalogued_arrival_capacity(
        envelopes, 0, stop, **options, scheduled_outcome_receipt_delay_spans=evidence,
        outcome_receipt_minimum_delay_spans=[(600_125, 600_126, 1)],
    ) == (0, 0)
    assert catalogued_arrival_capacity(
        envelopes, 0, stop, **options,
        scheduled_outcome_receipt_delay_spans=[(560_125, 560_126, 40_001)],
    ) == (0, 0)


@pytest.mark.parametrize("ticks_per_second", [1, 1000])
def test_scheduled_delay_matches_enumeration_across_utc_midnight(ticks_per_second):
    random = Random(85)
    midnight = 86_400 * ticks_per_second
    minimum_delay = 300 * ticks_per_second
    expiry = 600 * ticks_per_second
    spacing = 60 * ticks_per_second
    for _ in range(160):
        anchor = midnight - random.randrange(1, 100 * ticks_per_second)
        period = random.choice((30 * ticks_per_second, 70 * ticks_per_second, 101 * ticks_per_second + 1))
        cutoffs = [anchor + i * period for i in range(5)]
        stop = cutoffs[-1] + expiry + 1
        delays = []
        for _ in range(4):
            begin = random.randrange(anchor, stop)
            end = min(stop, begin + random.randrange(1, 5 * period))
            delays.append((begin, end, random.choice((0, 1, period, minimum_delay))))
        eligible = [
            cutoff for cutoff in cutoffs if not any(
                begin <= event < end and event + delay > cutoff + expiry
                for event in range(cutoff, cutoff + expiry + 1, period)
                if event >= cutoff + minimum_delay
                for begin, end, delay in delays
            )
        ]
        schedules = (
            group for size in range(len(eligible) + 1) for group in combinations(eligible, size)
            if all(right - left >= spacing for left, right in zip(group, group[1:]))
        )
        arrivals = days = 0
        for group in schedules:
            arrivals = max(arrivals, len(group))
            days = max(days, len({tick // midnight for tick in group}))
        # The delay on this envelope prevents extra current cutoffs.
        envelopes = [ReceiptDelayEnvelope(anchor, stop, minimum_delay=1)]
        envelopes.extend((cutoff, cutoff + 1, None) for cutoff in cutoffs)
        assert catalogued_arrival_capacity(
            envelopes, anchor, stop, catalogue_scope=[(anchor, stop)],
            ticks_per_second=ticks_per_second, cutoff_grid=(anchor, period), outcome_on_cutoff_grid=True,
            scheduled_outcome_receipt_delay_spans=iter(delays),
        ) == (arrivals, days)


def test_required_seconds_use_the_original_990_millisecond_lower_bound():
    stop = 365 * 86_400_000
    options = dict(
        catalogue_scope=[], ticks_per_second=1000,
        cutoff_grid=(0, 1000), outcome_on_cutoff_grid=True,
    )
    assert catalogued_arrival_capacity([], 0, stop, **options) == (525_590, 365)
    assert catalogued_arrival_capacity(
        [], 0, stop, **options, scheduled_outcome_receipt_delay_spans=[(0, stop, 990)],
    ) == (0, 0)


def test_scheduled_delay_requires_explicit_shared_grid():
    for grid in (None, (0, 1)):
        with pytest.raises(ValueError, match="require a shared outcome grid"):
            catalogued_arrival_capacity(
                [], 0, 601, catalogue_scope=[], cutoff_grid=grid,
                scheduled_outcome_receipt_delay_spans=[(600, 601, 1)],
            )


@pytest.mark.parametrize("bound", [
    (-1, 1, 1), (0, 1201, 1), (5, 5, 1), (False, 4, 1), (0, 4, -1),
    (0, 4, True), (0, 4, 1.0), (0, 4, None),
])
def test_capacity_rejects_invalid_relative_outcome_receipt_bounds(bound):
    with pytest.raises(ValueError, match="integer outcome receipt delay bound"):
        catalogued_arrival_capacity(
            [], 0, 1200, catalogue_scope=[], outcome_receipt_minimum_delay_spans=[bound],
        )
    with pytest.raises(ValueError, match="integer outcome receipt delay bound"):
        catalogued_arrival_capacity(
            [], 0, 1200, catalogue_scope=[], cutoff_grid=(0, 1), outcome_on_cutoff_grid=True,
            scheduled_outcome_receipt_delay_spans=[bound],
        )


@pytest.mark.parametrize("bound", [(-1, 1, 10), (0, 1201, 10), (5, 5, 10), (1.0, 4, 10), (0, 4, False), (0, 4, None)])
def test_capacity_rejects_invalid_outcome_receipt_bounds(bound):
    with pytest.raises(ValueError, match="integer outcome receipt bound"):
        catalogued_arrival_capacity([], 0, 1200, catalogue_scope=[], outcome_receipt_not_before_spans=[bound])


@pytest.mark.parametrize("gap", [(-1, 1), (0, 1.0), (False, 1), (4, 4), (4, 1201)])
def test_capacity_rejects_invalid_observation_gaps(gap):
    with pytest.raises(ValueError, match="integer observation gap"):
        catalogued_arrival_capacity([], 0, 1200, catalogue_scope=[], known_observation_gaps=[gap])


def test_cutoff_grid_preserves_expiry_and_rounds_spacing_to_complete_periods():
    assert catalogued_arrival_capacity([], 0, 601, catalogue_scope=[], cutoff_grid=(0, 10)) == (1, 1)
    assert catalogued_arrival_capacity([], 0, 601, catalogue_scope=[], cutoff_grid=(1, 10)) == (0, 0)
    # A gap-free 40-second grid permits a cutoff only every second slot.
    assert catalogued_arrival_capacity([], 0, 1000, catalogue_scope=[], cutoff_grid=(0, 40)) == (5, 1)


@pytest.mark.parametrize("period,expected", [(299, 1), (300, 1), (600, 1), (601, 0), (900, 0)])
def test_shared_grid_respects_inclusive_outcome_offsets(period, expected):
    assert catalogued_arrival_capacity(
        [], -1, 601, catalogue_scope=[], cutoff_grid=(0, period), outcome_on_cutoff_grid=True,
    ) == (expected, expected)


@pytest.mark.parametrize("start,stop,release,delay,expected", [
    (400, 600, None, 0, 0),
    (400, 601, None, 0, 1),
    (300, 301, 600, 300, 1),
    (300, 301, 601, 300, 0),
    (300, 301, 600, 301, 0),
])
def test_shared_grid_requires_on_grid_and_timely_outcomes(start, stop, release, delay, expected):
    envelopes = [(0, 1, None), ReceiptDelayEnvelope(start, stop, release, delay)]
    assert catalogued_arrival_capacity(
        envelopes, 0, 601, catalogue_scope=[(0, 601)],
        cutoff_grid=(0, 300), outcome_on_cutoff_grid=True,
    ) == (expected, expected)


def test_shared_grid_requires_an_explicit_grid_and_boolean_flag():
    with pytest.raises(ValueError, match="shared outcome grid"):
        catalogued_arrival_capacity([], 0, 601, catalogue_scope=[], outcome_on_cutoff_grid=True)
    with pytest.raises(ValueError, match="shared outcome grid"):
        catalogued_arrival_capacity([], 0, 601, catalogue_scope=[], cutoff_grid=(0, 1), outcome_on_cutoff_grid=1)


def test_cutoff_grid_uses_exact_phase_and_known_gaps_in_an_uninspected_span():
    result = catalogued_arrival_capacity(
        [], -500, 1_600_000, catalogue_scope=[], ticks_per_second=1000,
        cutoff_grid=(1, 60_000), known_observation_gaps=[(1, 2)],
    )
    assert result == (16, 1)


def test_grid_counts_only_sampled_utc_days_for_periods_longer_than_a_day():
    day = 86400
    assert catalogued_arrival_capacity(
        [], -day, 4 * day + 601, catalogue_scope=[], cutoff_grid=(0, 2 * day),
    ) == (3, 3)


@pytest.mark.parametrize("scale", [1, 1000])
def test_capacity_excludes_only_cutoffs_that_cross_every_possible_break(scale):
    cutoff = 120 * scale
    expiry = cutoff + 600 * scale
    possible_bounds = (cutoff - 1, cutoff, cutoff + 1, cutoff + 60 * scale, expiry, expiry + 1)
    for earliest in possible_bounds:
        for latest in possible_bounds:
            if latest < earliest:
                continue
            can_avoid_crossing = any(
                not cutoff < break_tick <= expiry for break_tick in range(earliest, latest + 1)
            )
            assert catalogued_arrival_capacity(
                [], 0, 1500 * scale, catalogue_scope=[], ticks_per_second=scale,
                cutoff_grid=(cutoff, 2000 * scale), continuity_break_bounds=[(earliest, latest)],
            ) == (int(can_avoid_crossing), int(can_avoid_crossing))


def test_continuity_break_filters_waiting_cutoffs_even_with_no_observation_gap():
    capacity = catalogued_arrival_capacity([], 0, 1800, catalogue_scope=[], cutoff_grid=(0, 60))
    assert capacity == (20, 1)
    breaks = [(960, 960), (420, 480)]
    assert catalogued_arrival_capacity(
        [], 0, 1800, catalogue_scope=[], cutoff_grid=(0, 60),
        continuity_break_bounds=breaks,
    ) == (4, 1)
    assert catalogued_arrival_capacity(
        [], 0, 1800, catalogue_scope=[], cutoff_grid=(0, 60),
        continuity_break_bounds=breaks, known_observation_gaps=[(1740, 1741)],
    ) == (3, 1)


@pytest.mark.parametrize("bounds", [(True, 1), (0, False), (20, 19), (-1, 1), (1, 1200)])
def test_capacity_rejects_invalid_continuity_break_bounds(bounds):
    with pytest.raises(ValueError):
        catalogued_arrival_capacity([], 0, 1200, catalogue_scope=[], continuity_break_bounds=[bounds])


@pytest.mark.parametrize("grid", [(True, 1), (0, False), (0, 0), (0, 1.0), (0,), [0, 1]])
def test_capacity_rejects_invalid_periodic_cutoff_grids(grid):
    with pytest.raises(ValueError):
        catalogued_arrival_capacity([], 0, 601, catalogue_scope=[], cutoff_grid=grid)


@pytest.mark.parametrize("scale", [2, 1000, 1_000_000])
def test_native_ticks_preserve_whole_second_calendars(scale):
    stop = 243 * 86400 * scale
    assert catalogued_arrival_capacity(
        [], 0, stop, catalogue_scope=[], ticks_per_second=scale,
    ) == (349_910, 243)


def test_subsecond_late_path_does_not_exclude_uncertified_catalogue_ticks():
    cutoff, stop = 125, 600_126
    late = ReceiptDelayEnvelope(0, stop, minimum_delay=1)
    assert catalogued_arrival_capacity(
        [late], 0, stop, catalogue_scope=[(0, stop)], ticks_per_second=1000,
    ) == (0, 0)
    assert catalogued_arrival_capacity(
        [late], 0, stop, catalogue_scope=[(0, cutoff), (cutoff + 1, stop)], ticks_per_second=1000,
    ) == (1, 1)


def test_subsecond_arrival_limits_keep_the_inclusive_expiry_inside_the_split():
    cutoff, expiry = 125, 600_125
    envelopes = [(cutoff, cutoff + 1, cutoff), (300_125, 300_126, expiry)]
    assert catalogued_arrival_capacity(
        envelopes, 0, expiry + 1, catalogue_scope=[(0, expiry + 1)], ticks_per_second=1000,
    ) == (1, 1)
    assert catalogued_arrival_capacity(
        envelopes, 0, expiry, catalogue_scope=[(0, expiry)], ticks_per_second=1000,
    ) == (0, 0)
    envelopes[1] = (300_125, 300_126, expiry + 1)
    assert catalogued_arrival_ceiling(
        envelopes, 0, expiry + 2, catalogue_scope=[(0, expiry + 2)], ticks_per_second=1000,
    ) == 0


def test_subsecond_midnight_and_spacing_count_real_utc_dates():
    midnight = 86_400_000
    start, stop = midnight - 100, midnight + 700_000
    cutoffs = (midnight - 1, midnight + 59_998)
    for later, expected in [(cutoffs[1], (1, 1)), (cutoffs[1] + 1, (2, 2))]:
        events = (cutoffs[0], later, cutoffs[0] + 300_000, later + 300_000)
        assert catalogued_arrival_capacity(
            [(tick, tick + 1, tick) for tick in events],
            start, stop, catalogue_scope=[(start, stop)], ticks_per_second=1000,
        ) == expected


@pytest.mark.parametrize("scale", [True, 0, -1, 1.0])
def test_arrival_bounds_refuse_invalid_ticks_per_second(scale):
    with pytest.raises(ValueError, match="Positive integer"):
        catalogued_arrival_capacity([], 0, 601, catalogue_scope=[], ticks_per_second=scale)
    with pytest.raises(ValueError, match="Positive integer"):
        catalogued_arrival_ceiling([], 0, 601, catalogue_scope=[], ticks_per_second=scale)
