"""Screen exact delayed-outcome capacity after validating source ancestry."""

from bisect import bisect_right
from collections.abc import Iterable, Iterator, Sequence
from typing import Literal, NamedTuple

from .calendar_slot_ceiling import (
    MIN_CUTOFF_SPACING,
    MIN_OUTCOME_DELAY,
    OUTCOME_EXPIRY,
    SECONDS_PER_UTC_DAY,
    ArrivalCapacity,
    ObservationGrid,
    ReceiptDelayEnvelope,
    _exact_grid_arrival_capacity,
    _intersect_spans,
    _merged_spans,
    _uncovered_spans,
    catalogued_arrival_capacity,
)
from .development_capacity_screen import DevelopmentCapacityScreen, SplitCapacity, screen_development_capacity
from .history_credit_timing import regular_grid_timing
from .source_lineage import NativeSourceExtent, SourceLineageScreen, screen_source_lineage
from .source_metadata_feasibility import positive_integer


class ReceiptBatchSchedule(NamedTuple):
    """Observation-tag span, snapshot timing and delays in UTC ticks."""

    start: int
    stop: int
    phase: int | None
    period: int
    minimum_completion_delay: int
    minimum_source_delay: int = 0

    def eligible_tag_width(self, allowance: int) -> int:
        return allowance - self.minimum_completion_delay - self.minimum_source_delay + 1


# Keep the existing name for callers supplying outcome schedules.
OutcomeBatchSchedule = ReceiptBatchSchedule


class OutcomeSnapshotBudget(NamedTuple):
    """Maximum number of fixed snapshots jointly covering development outcomes."""

    maximum_snapshots: int
    minimum_completion_delay: int


class OutcomeSnapshot(NamedTuple):
    """A fixed payload's latest possible tag and minimum completion delay."""

    snapshot_tick: int
    minimum_completion_delay: int


class ManifestCapacityScreen(NamedTuple):
    lineage: SourceLineageScreen
    fit: ArrivalCapacity | None = None
    confirmation: ArrivalCapacity | None = None
    gates: DevelopmentCapacityScreen | None = None


class PlacementCapacityScreen(NamedTuple):
    lineage: SourceLineageScreen
    before: ManifestCapacityScreen | None = None
    after: ManifestCapacityScreen | None = None

    @property
    def status(self) -> Literal["lineage_hold", "excluded", "not_ruled_out"]:
        if self.before is None or self.after is None:
            return "lineage_hold"
        assert self.before.gates is not None and self.after.gates is not None
        if self.before.gates.status == self.after.gates.status == "excluded":
            return "excluded"
        return "not_ruled_out"


def screen_manifest_capacity(
    *,
    development: Iterable[NativeSourceExtent],
    sealed: Iterable[NativeSourceExtent],
    historical: Iterable[NativeSourceExtent],
    fit_span: tuple[int, int],
    confirmation_span: tuple[int, int],
    catalogue_scope: Iterable[tuple[int, int]],
    ticks_per_second: int = 1,
    cutoff_grid: tuple[int, int] | None = None,
    observation_grids: Iterable[ObservationGrid] = (),
    current_receipt_bounds: Iterable[ReceiptDelayEnvelope] = (),
    history_receipt_bounds: Iterable[ReceiptDelayEnvelope] | None = None,
    outcome_receipt_bounds: Iterable[ReceiptDelayEnvelope] = (),
    outcome_batch_schedules: Iterable[ReceiptBatchSchedule] = (),
    current_batch_schedules: Iterable[ReceiptBatchSchedule] = (),
    shared_receipt_batch_schedules: Iterable[ReceiptBatchSchedule] = (),
    placement_change_bounds: tuple[int, int] | None = None,
    outcome_snapshot_budget: OutcomeSnapshotBudget | None = None,
    outcome_snapshots: Iterable[OutcomeSnapshot] | None = None,
    require_full_history: bool = False,
) -> ManifestCapacityScreen | PlacementCapacityScreen:
    """Bound one native series using catalogue evidence and receipt lower bounds.

    All spans are half-open on the same integer UTC clock. The caller
    certifies where the catalogue exhaustively lists possible native extents.
    Unlisted observations remain possible outside that explicit scope.
    Both split windows must exclude sealed time on this deployment, even
    where the submitted development catalogue has no listed observations.
    A supplied grid applies to both current and required outcome tags.
    Alternatively, observation_grids gives disjoint dated tag grids.
    Untagged spans stay unconstrained. Both tags must obey the grid in
    force at their own times, including across a cadence change.
    With require_full_history, the grid evidence must cover both splits.
    Keep the eight history tags and exact outcome in a single fixed-phase
    epoch and require possible source coverage for every history tag.
    The seven earlier tags have a receipt deadline equal to the cutoff.
    History receipt bounds are optional and apply only to those seven tags.
    The current and exact outcome keep their separate receipt bounds.
    A receipt bound applies to every possible copy of a tag for its role.
    Timing outside its span remains unconstrained. Within each role, spans
    are disjoint and contained in development, like catalogue spans.

    A periodic schedule bounds all eligible copies for its role and span.
    The earliest eligible snapshot lies on the phase and period grid at or
    after the tag plus minimum_source_delay, the earliest possible source
    readiness. No copy can be usable before that snapshot plus the minimum
    completion delay. Current tags have zero
    receipt allowance. Outcome tags have the registered outcome receipt
    allowance. Schedule spans are disjoint within each role and describe
    observation tags. Manual bounds can further restrict the same tags.
    A null phase uses a count ceiling valid for every phase. The period
    then gives a minimum separation between snapshots across all eligible
    delivery paths for the covered tags in that role.

    A shared receipt schedule covers both roles on the same batch stream.
    When both tags are covered by one schedule, the current snapshot must
    occur at the cutoff. An outcome needs a later snapshot. A period
    longer than the expiry rules out such pairs even with unknown phase.

    A snapshot budget covers every eligible outcome path across both splits.
    Each fixed payload at tick s contains tags through s at most and completes
    no earlier than s plus its minimum delay. Delays use the specified UTC
    ticks. Current availability is assessed independently.
    When timings are known, supply individual snapshots covering all eligible
    outcome paths. Overlapping payloads share the same native outcome tags.
    An empty inventory rules out outcomes and None leaves the inventory unknown.

    An optional pair of inclusive earliest and latest relocation ticks
    reports separate ceilings for the placements before and after a known
    change. Before uses tags strictly earlier than the latest tick. After uses
    tags at or after the earliest tick. Both roles must belong to the same
    placement. Uncertain ticks can contribute to either separate ceiling.
    Each placement keeps the registered splits, expiry and numeric gates.

    Hold calculation when lineage needs review. Development entries may span
    adjacent splits, but the exact outcome and expiry must stay within each
    cutoff's split. These bounds neither verify receipt nor authorize data
    access. The numeric screen uses generic total ceilings for the two classes.
    """
    _validate_span(fit_span)
    _validate_span(confirmation_span)
    if fit_span[1] > confirmation_span[0]:
        raise ValueError("Expected chronological disjoint fit and confirmation splits")
    if type(require_full_history) is not bool:
        raise ValueError("Expected a boolean full-history capacity flag")
    if history_receipt_bounds is not None and not require_full_history:
        raise ValueError("History receipt bounds require full-history capacity")
    ticks_per_second = positive_integer(ticks_per_second)
    if placement_change_bounds is not None and (
        type(placement_change_bounds) is not tuple or len(placement_change_bounds) != 2
        or any(type(tick) is not int for tick in placement_change_bounds)
        or not fit_span[0] <= placement_change_bounds[0] <= placement_change_bounds[1] <= confirmation_span[1]
    ):
        raise ValueError("Expected inclusive integer placement change bounds within the development calendar")

    entries = tuple(development)
    seals = tuple(sealed)
    lineage = screen_source_lineage(development=entries, sealed=seals, historical=historical)
    if lineage.status != "clear_in_manifest":
        if placement_change_bounds is None:
            return ManifestCapacityScreen(lineage)
        return PlacementCapacityScreen(lineage)
    if len({(entry.deployment_id, entry.channel_id) for entry in entries}) != 1:
        raise ValueError("Expected a single native deployment and channel")

    splits = (fit_span, confirmation_span)
    # Lineage checks listed records. The calendar can also count unlisted ticks.
    for seal in seals:
        if seal.deployment_id != entries[0].deployment_id or seal.utc_span is None:
            continue
        start, stop = seal.utc_span
        if any(start < end and begin < stop for begin, end in splits):
            raise ValueError(f"Development window intersects sealed interval {seal.entry_id!r}")

    extents = tuple(entry.utc_span for entry in entries if entry.utc_span is not None)
    scope = tuple(catalogue_scope)
    development_ranges = _merged_spans(splits)
    for span in (*extents, *scope):
        _validate_span(span)
        if not any(start <= span[0] < span[1] <= stop for start, stop in development_ranges):
            raise ValueError("Expected catalogue spans inside the registered development windows")

    grids = _validate_observation_grids(observation_grids, development_ranges)
    if grids and cutoff_grid is not None:
        raise ValueError("Specify either cutoff_grid or dated observation_grids")
    if require_full_history:
        grids = _full_history_epochs(grids, cutoff_grid, development_ranges)

    current_bounds = _validate_receipt_bounds(current_receipt_bounds, development_ranges)
    history_bounds = _validate_receipt_bounds(
        () if history_receipt_bounds is None else history_receipt_bounds, development_ranges,
    )
    outcome_bounds = _validate_receipt_bounds(outcome_receipt_bounds, development_ranges)
    shared_batches = _validate_batches(shared_receipt_batch_schedules, development_ranges, "shared")
    current_batches = _validate_batches((*current_batch_schedules, *shared_batches), development_ranges, "current")
    outcome_batches = _validate_batches((*outcome_batch_schedules, *shared_batches), development_ranges, "outcome")
    if outcome_snapshot_budget is not None and (
        type(outcome_snapshot_budget) is not OutcomeSnapshotBudget
        or any(type(value) is not int or value < 0 for value in outcome_snapshot_budget)
    ):
        raise ValueError("Expected a snapshot budget with nonnegative integer count and delay")
    outcome_shift = MIN_OUTCOME_DELAY * ticks_per_second
    expiry = OUTCOME_EXPIRY * ticks_per_second
    outcome_receipt_allowance = expiry - outcome_shift
    # Express blocked pairs as outcome tags so a cutoff near the start of a
    # shared span can still use an independent current receipt outside it.
    blocked_shared_outcomes = [
        (schedule.start + outcome_shift, schedule.stop)
        for schedule in shared_batches
        if schedule.period > expiry and schedule.start + outcome_shift < schedule.stop
    ]
    snapshot_outcomes = None if outcome_snapshots is None else _snapshot_outcome_spans(
        outcome_snapshots, development_ranges, outcome_receipt_allowance,
    )

    day_ticks = SECONDS_PER_UTC_DAY * ticks_per_second
    date_spans = ((start // day_ticks, (stop - 1) // day_ticks + 1) for start, stop in splits)
    outer_utc_days = sum(stop - start for start, stop in _merged_spans(date_spans))

    def capacity(split: tuple[int, int], placement: tuple[int, int]) -> ArrivalCapacity:
        possible = _merged_spans((
            *_intersections(extents, split),
            *_uncovered_spans(_intersections(scope, split), *split),
        ))
        possible = tuple(_intersections(possible, placement))
        scheduled_current = _batch_receipt_spans(possible, current_batches, allowance=0)
        scheduled_outcomes = _batch_receipt_spans(possible, outcome_batches, outcome_receipt_allowance)
        if blocked_shared_outcomes:
            allowed_outcomes = _uncovered_spans(blocked_shared_outcomes, *split)
            scheduled_outcomes = _intersect_spans(scheduled_outcomes, allowed_outcomes)
        if snapshot_outcomes is not None:
            scheduled_outcomes = _intersect_spans(scheduled_outcomes, snapshot_outcomes)
        current = _receipt_envelopes(scheduled_current, current_bounds)
        outcome = _receipt_envelopes(scheduled_outcomes, outcome_bounds)
        if grids:
            cutoff_lattices = None
            if require_full_history:
                cutoff_lattices = _full_history_cutoff_grids(
                    tuple(_receipt_envelopes(possible, history_bounds)), split, grids, ticks_per_second,
                )
            calendar = _exact_grid_arrival_capacity(
                current, outcome, *split, grids, ticks_per_second, cutoff_lattices=cutoff_lattices,
            )
        else:
            calendar = catalogued_arrival_capacity(
                current,
                *split,
                catalogue_scope=(split,),
                ticks_per_second=ticks_per_second,
                cutoff_grid=cutoff_grid,
                outcome_on_cutoff_grid=cutoff_grid is not None,
                exact_outcome=True,
                outcome_envelopes=outcome,
                outcome_catalogue_scope=(split,),
            )
        spacing = _cutoff_spacing(ticks_per_second, cutoff_grid)
        cutoff_span = (
            max(split[0], placement[0]),
            min(split[1] - expiry, placement[1] - outcome_shift),
        )
        ceiling = calendar.cutoffs
        for schedules, shift, allowance in (
            (current_batches, 0, 0),
            (outcome_batches, outcome_shift, outcome_receipt_allowance),
        ):
            phase_free_ceiling = _phase_independent_cutoff_ceiling(
                schedules, cutoff_span, shift=shift, allowance=allowance, spacing=spacing,
            )
            if phase_free_ceiling is not None:
                ceiling = min(ceiling, phase_free_ceiling)
        return ArrivalCapacity(ceiling, min(calendar.utc_days, ceiling))

    def screen(placement: tuple[int, int]) -> ManifestCapacityScreen:
        fit = capacity(fit_span, placement)
        confirmation = capacity(confirmation_span, placement)
        joint_ceiling = None
        if outcome_snapshot_budget is not None:
            count, delay = outcome_snapshot_budget
            spacing = _cutoff_spacing(ticks_per_second, cutoff_grid)
            allowance = outcome_receipt_allowance - delay
            # Eligible cutoffs from different splits are separated by more
            # than the expiry, so the same spacing applies across splits.
            joint_ceiling = count * max(0, allowance // spacing + 1)
            fit = ArrivalCapacity(min(fit.cutoffs, joint_ceiling), min(fit.utc_days, joint_ceiling))
            confirmation = ArrivalCapacity(
                min(confirmation.cutoffs, joint_ceiling), min(confirmation.utc_days, joint_ceiling),
            )
        gates = screen_development_capacity(
            outer_utc_days=outer_utc_days,
            fit=SplitCapacity(fit),
            confirmation=SplitCapacity(confirmation),
            joint_arrival_ceiling=joint_ceiling,
        )
        return ManifestCapacityScreen(lineage, fit, confirmation, gates)

    if placement_change_bounds is None:
        return screen((fit_span[0], confirmation_span[1]))
    earliest, latest = placement_change_bounds
    return PlacementCapacityScreen(
        lineage, before=screen((fit_span[0], latest)), after=screen((earliest, confirmation_span[1])),
    )


def _cutoff_spacing(ticks_per_second: int, cutoff_grid: tuple[int, int] | None) -> int:
    period = 1 if cutoff_grid is None else cutoff_grid[1]
    minimum_spacing = MIN_CUTOFF_SPACING * ticks_per_second
    return ((minimum_spacing + period - 1) // period) * period


def _snapshot_outcome_spans(
    snapshots: Iterable[OutcomeSnapshot], development_ranges: Iterable[tuple[int, int]], allowance: int,
) -> list[tuple[int, int]]:
    spans = []
    for snapshot in snapshots:
        if type(snapshot) is not OutcomeSnapshot:
            raise ValueError("Expected a fixed outcome snapshot")
        tick, delay = snapshot
        if type(tick) is not int or type(delay) is not int or delay < 0:
            raise ValueError("Expected an integer outcome snapshot tick and nonnegative integer delay")
        if not any(start <= tick < stop for start, stop in development_ranges):
            raise ValueError("Expected outcome snapshot ticks inside the registered development windows")
        if delay <= allowance:
            spans.append((tick + delay - allowance, tick + 1))
    return _merged_spans(spans)


def _intersections(spans: Iterable[tuple[int, int]], window: tuple[int, int]) -> Iterable[tuple[int, int]]:
    for start, stop in spans:
        start, stop = max(start, window[0]), min(stop, window[1])
        if start < stop:
            yield start, stop


def _validate_span(span: tuple[int, int]) -> None:
    if (
        type(span) is not tuple or len(span) != 2
        or any(type(tick) is not int for tick in span) or span[0] >= span[1]
    ):
        raise ValueError("Expected an increasing half-open integer UTC span")


def _validate_observation_grids(
    grids: Iterable[ObservationGrid], development_ranges: Iterable[tuple[int, int]],
) -> list[ObservationGrid]:
    validated = []
    for grid in grids:
        if type(grid) is not ObservationGrid:
            raise ValueError("Expected a dated observation grid")
        start, stop, anchor, period = grid
        _validate_span((start, stop))
        if not any(first <= start < stop <= last for first, last in development_ranges):
            raise ValueError("Expected observation grids inside the registered development windows")
        if type(anchor) is not int or type(period) is not int or period <= 0:
            raise ValueError("Expected an integer observation grid anchor and positive integer period")
        validated.append(grid)
    validated.sort(key=lambda grid: grid.start)
    if any(left.stop > right.start for left, right in zip(validated, validated[1:])):
        raise ValueError("Expected disjoint observation grids")
    return validated


def _full_history_epochs(
    grids: list[ObservationGrid],
    cutoff_grid: tuple[int, int] | None,
    development_ranges: Sequence[tuple[int, int]],
) -> list[ObservationGrid]:
    if cutoff_grid is not None:
        if (type(cutoff_grid) is not tuple or len(cutoff_grid) != 2
                or any(type(tick) is not int for tick in cutoff_grid) or cutoff_grid[1] <= 0):
            raise ValueError("Expected an integer grid anchor and positive integer period")
        return [ObservationGrid(*span, *cutoff_grid) for span in development_ranges]

    grid_spans = [(grid.start, grid.stop) for grid in grids]
    if any(next(_uncovered_spans(grid_spans, *span), None) is not None for span in development_ranges):
        raise ValueError("Full-history capacity requires observation grids covering both development splits")

    epochs: list[ObservationGrid] = []
    for grid in grids:
        if epochs:
            last = epochs[-1]
            if (last.stop == grid.start and last.period == grid.period
                    and (grid.anchor - last.anchor) % grid.period == 0):
                epochs[-1] = last._replace(stop=grid.stop)
                continue
        epochs.append(grid)
    return epochs


def _full_history_cutoff_grids(
    history: Sequence[ReceiptDelayEnvelope],
    split: tuple[int, int],
    grids: Sequence[ObservationGrid],
    ticks_per_second: int,
) -> Iterator[ObservationGrid]:
    outcome_shift = MIN_OUTCOME_DELAY * ticks_per_second
    for grid in grids:
        start, stop = max(grid.start, split[0]), min(grid.stop, split[1])
        timing = regular_grid_timing(grid.period, ticks_per_second=ticks_per_second)
        first, end = start + timing.history_span_ticks, stop - outcome_shift
        if not timing.direct_all_eight or first >= end:
            continue

        left = bisect_right(history, start, key=lambda envelope: envelope.stop)
        right = bisect_right(history, stop - 1, key=lambda envelope: envelope.start)
        source_envelopes = history[left:right]
        eligible = [(first, end)]
        # The current tag is checked by the separate current receipt envelopes.
        for age in range(grid.period, timing.history_span_ticks + 1, grid.period):
            eligible = list(_intersect_spans(eligible, _history_cutoff_spans(source_envelopes, age)))
            if not eligible:
                break
        for lo, hi in eligible:
            yield ObservationGrid(lo, hi, grid.anchor, grid.period)


def _history_cutoff_spans(
    envelopes: Iterable[ReceiptDelayEnvelope], age: int,
) -> Iterator[tuple[int, int]]:
    """Shift possible tags to cutoffs where the history record could be ready."""
    for start, stop, not_before, delay in envelopes:
        if delay <= age:
            first, end = start + age, stop + age
            if not_before is not None:
                first = max(first, not_before)
            if first < end:
                yield first, end


def _validate_receipt_bounds(
    bounds: Iterable[ReceiptDelayEnvelope], development_ranges: Iterable[tuple[int, int]],
) -> list[ReceiptDelayEnvelope]:
    validated = []
    for bound in bounds:
        if type(bound) is not ReceiptDelayEnvelope:
            raise ValueError("Expected a receipt delay envelope")
        start, stop, not_before, minimum_delay = bound
        _validate_span((start, stop))
        if not any(first <= start < stop <= last for first, last in development_ranges):
            raise ValueError("Expected receipt bounds inside the registered development windows")
        if not_before is not None and type(not_before) is not int:
            raise ValueError("Expected an integer receipt time bound or null")
        if type(minimum_delay) is not int or minimum_delay < 0:
            raise ValueError("Expected a nonnegative integer minimum receipt delay")
        validated.append(bound)
    validated.sort(key=lambda bound: bound.start)
    if any(left.stop > right.start for left, right in zip(validated, validated[1:])):
        raise ValueError("Expected disjoint receipt bounds within each role")
    return validated


def _validate_batches(
    schedules: Iterable[ReceiptBatchSchedule],
    development_ranges: Iterable[tuple[int, int]],
    role: Literal["current", "outcome", "shared"],
) -> list[ReceiptBatchSchedule]:
    validated = []
    for schedule in schedules:
        if type(schedule) is not ReceiptBatchSchedule:
            raise ValueError(f"Expected a batch schedule for the {role} role")
        start, stop, phase, period, delay, source_delay = schedule
        _validate_span((start, stop))
        if not any(first <= start < stop <= last for first, last in development_ranges):
            raise ValueError(f"Expected {role} batch spans inside the registered development windows")
        if (phase is not None and type(phase) is not int) or type(period) is not int or period <= 0:
            raise ValueError("Expected an integer or null batch phase and positive integer period")
        if type(delay) is not int or delay < 0:
            raise ValueError("Expected a nonnegative integer batch completion delay")
        if type(source_delay) is not int or source_delay < 0:
            raise ValueError("Expected a nonnegative integer batch source delay")
        validated.append(schedule)
    validated.sort(key=lambda schedule: schedule.start)
    if any(left.stop > right.start for left, right in zip(validated, validated[1:])):
        raise ValueError(f"Expected disjoint {role} batch schedule spans")
    return validated


def _batch_receipt_spans(
    spans: Iterable[tuple[int, int]], schedules: Iterable[ReceiptBatchSchedule], allowance: int,
) -> Iterable[tuple[int, int]]:
    """Keep tags outside schedule coverage and tags a covered batch could deliver in time."""
    pending = iter(schedules)
    schedule = next(pending, None)
    for start, stop in spans:
        while start < stop and schedule is not None and schedule.start < stop:
            if schedule.stop <= start:
                schedule = next(pending, None)
                continue
            if start < schedule.start:
                yield start, schedule.start
            end = min(stop, schedule.stop)
            yield from _timely_batch_tags(schedule, max(start, schedule.start), end, allowance)
            start = end
        if start < stop:
            yield start, stop


def _timely_batch_tags(
    schedule: ReceiptBatchSchedule, start: int, stop: int, allowance: int,
) -> Iterable[tuple[int, int]]:
    # A snapshot at s can deliver tags in the inclusive window
    # [s + minimum_completion_delay - allowance, s - minimum_source_delay].
    width = schedule.eligible_tag_width(allowance)
    if width <= 0:
        return
    if schedule.phase is None or width >= schedule.period:
        yield start, stop
        return

    latest_tag_phase = schedule.phase - schedule.minimum_source_delay
    first_latest_tag = start + (latest_tag_phase - start) % schedule.period
    for latest_tag in range(first_latest_tag, stop + width - 1, schedule.period):
        yield max(start, latest_tag - width + 1), min(stop, latest_tag + 1)


def _phase_independent_cutoff_ceiling(
    schedules: Iterable[ReceiptBatchSchedule],
    cutoff_span: tuple[int, int],
    *,
    shift: int,
    allowance: int,
    spacing: int,
) -> int | None:
    """Cap the count using disjoint tag spans without choosing a batch phase."""
    covered = []
    ceiling = 0
    for schedule in schedules:
        if schedule.phase is not None:
            continue
        start = max(cutoff_span[0], schedule.start - shift)
        stop = min(cutoff_span[1], schedule.stop - shift)
        if start >= stop:
            continue
        covered.append((start, stop))
        width = schedule.eligible_tag_width(allowance)
        if width <= 0:
            continue
        # Latest eligible tags of snapshots can fall up to width - 1 ticks
        # after the last covered tag. Source delay translates the snapshot grid.
        snapshot_span = stop - start + width - 1
        snapshots = (snapshot_span + schedule.period - 1) // schedule.period
        per_snapshot = (width + spacing - 1) // spacing
        tag_ceiling = (stop - start + spacing - 1) // spacing
        ceiling += min(tag_ceiling, snapshots * per_snapshot)
    if not covered:
        return None
    for start, stop in _uncovered_spans(covered, *cutoff_span):
        ceiling += (stop - start + spacing - 1) // spacing
    return ceiling


def _receipt_envelopes(
    spans: Iterable[tuple[int, int]], bounds: Iterable[ReceiptDelayEnvelope],
) -> Iterable[ReceiptDelayEnvelope]:
    """Join possible record spans with sorted disjoint timing bounds."""
    bound_iterator = iter(bounds)
    bound = next(bound_iterator, None)
    for start, stop in spans:
        while bound is not None and start < stop and bound.start < stop:
            if bound.stop <= start:
                bound = next(bound_iterator, None)
                continue
            if start < bound.start:
                yield ReceiptDelayEnvelope(start, bound.start)
            yield ReceiptDelayEnvelope(
                max(start, bound.start), min(stop, bound.stop),
                bound.available_not_before, bound.minimum_delay,
            )
            start = bound.stop
        if start < stop:
            yield ReceiptDelayEnvelope(start, stop)
