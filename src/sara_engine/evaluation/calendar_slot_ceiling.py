"""Calendar capacity for metadata-only source screening."""
from itertools import chain
from math import gcd
from typing import NamedTuple

from .source_metadata_feasibility import calendar_envelope, positive_integer

MIN_CUTOFF_SPACING = 60
MIN_OUTCOME_DELAY = 300
OUTCOME_EXPIRY = 600
SECONDS_PER_UTC_DAY = 86_400


class ArrivalCapacity(NamedTuple):
    cutoffs: int
    utc_days: int


class ReceiptDelayEnvelope(NamedTuple):
    """Outer observation-time span and receipt lower bounds in the caller's ticks."""

    start: int
    stop: int
    available_not_before: int | None = None
    minimum_delay: int = 0


class ObservationGrid(NamedTuple):
    """Half-open UTC tag span with one documented anchor and period."""

    start: int
    stop: int
    anchor: int
    period: int


def integration_receipt_envelope(
    start: int,
    stop: int,
    *,
    timestamp_reference: str,
    minimum_integration_ticks: int,
    available_not_before: int | None = None,
) -> ReceiptDelayEnvelope:
    """Bound earliest availability without shifting the source timestamp.

    The half-open span encloses possible record tags. A complete integration
    starting at its tag cannot be ready until at least the stated duration
    has elapsed. An end tag allows completion at that tick. The optional
    absolute availability bound applies to the same copy. Use one exact
    integer clock and supply a supported lower bound on integration duration.
    """
    if type(start) is not int or type(stop) is not int or start >= stop:
        raise ValueError("Expected an increasing integer source timestamp span")
    if type(timestamp_reference) is not str or timestamp_reference not in ("start", "end"):
        raise ValueError("Expected a start or end timestamp reference")
    duration = positive_integer(minimum_integration_ticks)
    if available_not_before is not None and type(available_not_before) is not int:
        raise ValueError("Expected an integer availability bound or None")
    minimum_delay = duration if timestamp_reference == "start" else 0
    return ReceiptDelayEnvelope(start, stop, available_not_before, minimum_delay)


def calendar_slot_ceiling(start, end, cadence_seconds):
    """Maximum fixed-cadence slots in whole calendar days, dates inclusive."""
    duration = calendar_envelope(start, end) * SECONDS_PER_UTC_DAY
    cadence = positive_integer(cadence_seconds)
    return (duration + cadence - 1) // cadence


def complete_interval_ceiling(spans, split_start, split_stop, interval_ticks):
    """Bound nonoverlapping complete integrations within one split.

    Spans and split use half-open intervals on the same integer clock.
    Supply coverage enclosing all possible acquisition times for one series.
    Unknown coverage cannot be used to exclude a time from this upper bound.
    """
    width = positive_integer(interval_ticks)
    if type(split_start) is not int or type(split_stop) is not int or split_start >= split_stop:
        raise ValueError("Expected an increasing integer split")

    clipped = []
    for start, stop in spans:
        if type(start) is not int or type(stop) is not int or start >= stop:
            raise ValueError("Expected an increasing integer coverage interval")
        start, stop = max(start, split_start), min(stop, split_stop)
        if start < stop:
            clipped.append((start, stop))

    return sum((stop - start) // width for start, stop in _merged_spans(clipped))


def _merged_spans(spans):
    merged = []
    for start, stop in sorted(spans):
        if merged and start <= merged[-1][1]:
            first, last = merged[-1]
            merged[-1] = (first, max(last, stop))
        else:
            merged.append((start, stop))
    return merged


def catalogued_arrival_ceiling(
    envelopes, split_start, split_stop, *, catalogue_scope, ticks_per_second: int = 1,
):
    """Bound a path whose observation inventory is exhaustive only in catalogue_scope.

    The scope consists of half-open integer-tick intervals. Outside its union,
    every tick may have an observation available in time. Supply envelopes
    for every possible observation within the scope, with the bounds described
    by delayed_arrival_ceiling. A snapshot or an aggregate availability metric
    is insufficient evidence for specifying a complete scope interval.
    """
    candidates = _catalogued_envelopes(envelopes, split_start, split_stop, catalogue_scope)
    return delayed_arrival_ceiling(candidates, split_start, split_stop, ticks_per_second=ticks_per_second)


def catalogued_arrival_capacity(
    envelopes, split_start, split_stop, *, catalogue_scope, ticks_per_second: int = 1,
    known_observation_gaps=(), cutoff_grid: tuple[int, int] | None = None,
    continuity_break_bounds=(), outcome_on_cutoff_grid: bool = False,
    require_outcome_record: bool = True, exact_outcome: bool = False,
    outcome_envelopes=None, outcome_catalogue_scope=None,
    outcome_receipt_not_before_spans=(), outcome_receipt_minimum_delay_spans=(),
    scheduled_outcome_receipt_delay_spans=(), confirmed_outcome_receipts=(),
) -> ArrivalCapacity:
    """Bound arrivals and distinct UTC days with full expiry inside the split.

    Times are exact integer ticks from the Unix epoch on one UTC-aligned clock.
    The default tick is one second. Coverage outside the exhaustive
    catalogue scope remains possible, as in catalogued_arrival_ceiling. Supply
    known_observation_gaps only for independently established loss on the
    named path, as half-open tick intervals inside the split. A cutoff is
    excluded if it or any tick of its inclusive outcome window hits a gap.
    Unknown coverage and the absence of a catalogue entry do not imply loss.
    Each (start, stop, not_before) triple in outcome_receipt_not_before_spans
    bounds earliest complete receipt for every observation tick in the
    half-open span on the same path, including quiet ticks. Supply a bound
    that applies to all possible copies. An intersecting outcome window is
    excluded when its expiry is strictly earlier than not_before. Use the
    observation envelopes for receipt bounds of individual current records.
    Each (start, stop, delay) triple in outcome_receipt_minimum_delay_spans
    bounds completeness receipt at or after tick + delay for every tick in
    the half-open span, including quiet ticks and all possible copies. A
    per-record delay alone does not establish this full-window bound. Zero
    supplies no exclusion. Both kinds of outcome bounds use the full window
    even when the possible outcome tags lie on a coarser grid.
    An optional cutoff_grid (anchor tick, period in ticks) restricts current
    cutoffs to a verified periodic schedule. The anchor is any tick on its
    lattice. Supply it only when every possible current cutoff obeys it,
    including in uninspected intervals. If independently verified for
    outcomes as well, outcome_on_cutoff_grid restricts possible outcome tags
    to this same lattice. Receipt deadlines stay in the original tick units.
    Set exact_outcome to True when the registered result requires a record
    exactly MIN_OUTCOME_DELAY seconds after cutoff. The inclusive receipt
    deadline and all explicitly supplied full-window exclusions stay in force.
    Set require_outcome_record to False only for a task where a fully covered
    quiet outcome window can supply a result. This keeps possible current
    cutoffs even with no possible future event. The full window is still
    subject to the same expiry and evidence-based exclusions. An event
    catalogue alone supplies no coverage proof or absence label.
    In that mode, pass confirmed_outcome_receipts to bound the absence class
    alone. Each (event, available_by) pair certifies a valid qualifying event
    in the split and an upper bound for its complete receipt on the chosen
    path. Exclude cutoffs whose inclusive outcome window contains the event
    and whose expiry is at or after available_by. Omit uncertain events and
    unknown receipt upper bounds. Remaining cutoffs still require separate
    coverage and outcome checks before they can supply absence labels.
    Supply outcome_envelopes and outcome_catalogue_scope together when the
    outcome rule uses a distinct inventory. Catalogue_scope then describes
    only current records and outcome_catalogue_scope only outcome records.
    The same envelope and clock rules apply to both roles. Each keeps
    uninspected ticks possible independently. With no separate outcome
    inventory, the current inventory also supplies possible outcomes.
    Observation gaps and continuity breaks must still apply wherever used
    across the two roles. An outcome receipt bound applies only to outcomes.
    Each (start, stop, delay) triple in scheduled_outcome_receipt_delay_spans
    gives a nonnegative minimum receipt delay for required records at the
    shared outcome grid ticks in that half-open span. Supply it only when
    qualifying coverage requires a valid record at each such tick and the
    delay bound holds for every admissible copy. It supplies no timing
    evidence between scheduled ticks. Full-window gaps and receipt bounds
    still apply there.
    Each (earliest, latest) pair in continuity_break_bounds encloses a
    documented break in the named path. Both bounds are inclusive. The new
    regime starts at the break tick. When continuous provenance from the
    current cutoff through expiry is required, discard a cutoff only if
    that horizon crosses the break for every possible break tick. Equal
    bounds specify an exact break. A possible break or a transfer outage
    alone gives no such exclusion.
    The day bound maximizes distinct UTC dates under the same cutoff spacing,
    independently of the arrival count. Both are metadata ceilings. They leave
    eligible observations, history and support to a separate check.
    """
    ticks_per_second = positive_integer(ticks_per_second)
    anchor, period = 0, 1
    if cutoff_grid is not None:
        if (type(cutoff_grid) is not tuple or len(cutoff_grid) != 2
                or type(cutoff_grid[0]) is not int):
            raise ValueError("Expected a cutoff grid with an integer anchor and period")
        anchor, period = cutoff_grid
        period = positive_integer(period)
    if type(outcome_on_cutoff_grid) is not bool or (outcome_on_cutoff_grid and cutoff_grid is None):
        raise ValueError("A shared outcome grid requires a boolean flag and an explicit cutoff grid")
    if type(require_outcome_record) is not bool:
        raise ValueError("Expected a boolean outcome record requirement")
    if type(exact_outcome) is not bool or (exact_outcome and not require_outcome_record):
        raise ValueError("An exact outcome requires a boolean flag and a required outcome record")
    if (outcome_envelopes is None) != (outcome_catalogue_scope is None):
        raise ValueError("Specify outcome envelopes and an outcome catalogue scope together")
    outcome_grid = (anchor, period) if outcome_on_cutoff_grid else None

    candidates = _catalogued_envelopes(envelopes, split_start, split_stop, catalogue_scope)
    outcome_candidates = None
    if outcome_envelopes is not None:
        outcome_candidates = _catalogued_envelopes(
            outcome_envelopes, split_start, split_stop, outcome_catalogue_scope,
        )
    spans = _possible_cutoff_spans(
        candidates, split_start, split_stop, ticks_per_second,
        outcome_grid=outcome_grid or (0, 1), require_outcome_record=require_outcome_record,
        outcome_envelopes=outcome_candidates, exact_outcome=exact_outcome,
    )
    expiry = OUTCOME_EXPIRY * ticks_per_second
    minimum_delay = MIN_OUTCOME_DELAY * ticks_per_second
    cutoff_stop = split_stop - expiry
    exclusions = []
    for start, stop in known_observation_gaps:
        if (type(start) is not int or type(stop) is not int
                or not split_start <= start < stop <= split_stop):
            raise ValueError("Expected an integer observation gap inside the split")
        # [cutoff + minimum_delay, cutoff + expiry] includes its final tick.
        exclusions.extend(((start, stop), (start - expiry, stop - minimum_delay)))
    for start, stop, not_before in outcome_receipt_not_before_spans:
        if (any(type(tick) is not int for tick in (start, stop, not_before))
                or not split_start <= start < stop <= split_stop):
            raise ValueError("Expected an integer outcome receipt bound for a span inside the split")
        # The cutoff must have an intersecting window and an expiry before receipt.
        first = start - expiry
        cutoff_limit = min(stop - minimum_delay, not_before - expiry)
        if first < cutoff_limit:
            exclusions.append((first, cutoff_limit))
    exclusions.extend(_relative_outcome_exclusions(
        outcome_receipt_minimum_delay_spans, split_start, split_stop, minimum_delay, expiry, grid=(0, 1),
    ))
    exclusions.extend(_relative_outcome_exclusions(
        scheduled_outcome_receipt_delay_spans, split_start, split_stop, minimum_delay, expiry, grid=outcome_grid,
    ))
    for event, available_by in confirmed_outcome_receipts:
        if require_outcome_record:
            raise ValueError("Bounding the absence class requires optional outcome records")
        if (type(event) is not int or type(available_by) is not int
                or not split_start <= event < split_stop or available_by < event):
            raise ValueError("Expected an integer outcome tick in the split and an upper receipt bound")
        if outcome_grid is not None and (event - anchor) % period:
            raise ValueError("Confirmed outcome must be on the shared outcome grid")
        # Receipt by expiry implies that the event is also at or before expiry.
        first, stop = available_by - expiry, event - minimum_delay + 1
        if first < stop:
            exclusions.append((first, stop))
    for earliest, latest in continuity_break_bounds:
        if (type(earliest) is not int or type(latest) is not int
                or not split_start <= earliest <= latest < split_stop):
            raise ValueError("Expected inclusive integer continuity break bounds inside the split")
        # A cutoff strictly before earliest and expiring at or after latest
        # crosses every possible break tick, including during the wait.
        if latest - expiry < earliest:
            exclusions.append((latest - expiry, earliest))
    allowed = _uncovered_spans(exclusions, split_start, cutoff_stop)
    clipped = _intersect_spans(spans, allowed)

    return _grid_arrival_capacity(
        (ObservationGrid(first, stop, anchor, period) for first, stop in clipped),
        split_start,
        ticks_per_second,
    )


def _grid_arrival_capacity(grids, split_start, ticks_per_second):
    """Count on chronological disjoint lattices while carrying spacing and UTC day."""
    minimum_spacing = MIN_CUTOFF_SPACING * ticks_per_second
    ticks_per_day = SECONDS_PER_UTC_DAY * ticks_per_second
    arrivals = days = 0
    next_arrival = next_day_pick = split_start
    for start, stop, anchor, period in grids:
        first = max(start, next_arrival)
        first += (anchor - first) % period
        spacing = ((minimum_spacing + period - 1) // period) * period
        if first < stop:
            count = (stop - 1 - first) // spacing + 1
            arrivals += count
            next_arrival = first + (count - 1) * spacing + minimum_spacing

        # Taking the first feasible cutoff on each selected date leaves all
        # later dates that a later pick on the same date could reach.
        first = max(start, next_day_pick)
        first += (anchor - first) % period
        if period >= ticks_per_day and first < stop:
            count = (stop - 1 - first) // spacing + 1
            days += count
            last = first + (count - 1) * spacing
            next_day_pick = max(last + minimum_spacing, (last // ticks_per_day + 1) * ticks_per_day)
            continue
        while first < stop:
            days += 1
            next_midnight = (first // ticks_per_day + 1) * ticks_per_day
            next_day_pick = max(first + minimum_spacing, next_midnight)
            first = next_day_pick + (anchor - next_day_pick) % period
    return ArrivalCapacity(arrivals, days)


def _exact_outcome_grids(grids, split_start, split_stop, shift):
    """Intersect the current lattice with the outcome lattice shifted back by shift."""
    epochs = []
    cursor = split_start
    for grid in grids:
        start, stop = max(grid.start, split_start), min(grid.stop, split_stop)
        if start >= stop:
            continue
        if cursor < start:
            epochs.append(ObservationGrid(cursor, start, 0, 1))
        epochs.append(ObservationGrid(start, stop, grid.anchor, grid.period))
        cursor = stop
    if cursor < split_stop:
        epochs.append(ObservationGrid(cursor, split_stop, 0, 1))

    outcomes = iter(epochs)
    outcome = next(outcomes, None)
    for current in epochs:
        while outcome is not None and outcome.start - shift < current.stop:
            start = max(current.start, outcome.start - shift)
            stop = min(current.stop, outcome.stop - shift)
            if start < stop:
                spacing_gcd = gcd(current.period, outcome.period)
                phase_difference = outcome.anchor - shift - current.anchor
                if phase_difference % spacing_gcd == 0:
                    # Solve the two modular conditions without enumerating tags.
                    reduced_period = outcome.period // spacing_gcd
                    offset = phase_difference // spacing_gcd * pow(
                        current.period // spacing_gcd, -1, reduced_period,
                    ) % reduced_period
                    yield ObservationGrid(start, stop, current.anchor + offset * current.period,
                                          current.period * reduced_period)
            if outcome.stop - shift > current.stop:
                break
            outcome = next(outcomes, None)


def _exact_grid_arrival_capacity(
    current, outcome, split_start, split_stop, grids, ticks_per_second, *, cutoff_lattices=None,
):
    """Bound exact pairs on piecewise documented observation grids."""
    shift = MIN_OUTCOME_DELAY * ticks_per_second
    expiry = OUTCOME_EXPIRY * ticks_per_second
    possible = iter(_possible_cutoff_spans(
        current, split_start, split_stop, ticks_per_second,
        outcome_envelopes=outcome, exact_outcome=True,
    ))
    span = next(possible, None)
    if cutoff_lattices is None:
        cutoff_lattices = _exact_outcome_grids(grids, split_start, split_stop, shift)

    def eligible_grids():
        nonlocal span
        for grid in cutoff_lattices:
            while span is not None and span[0] < grid.stop:
                first = max(grid.start, span[0])
                stop = min(grid.stop, span[1], split_stop - expiry)
                if first < stop:
                    yield ObservationGrid(first, stop, grid.anchor, grid.period)
                if span[1] > grid.stop:
                    break
                span = next(possible, None)

    return _grid_arrival_capacity(eligible_grids(), split_start, ticks_per_second)


def _relative_outcome_exclusions(bounds, split_start, split_stop, minimum_delay, expiry, *, grid):
    for start, stop, delay in bounds:
        if grid is None:
            raise ValueError("Scheduled outcome receipt bounds require a shared outcome grid")
        if (any(type(tick) is not int for tick in (start, stop, delay))
                or not split_start <= start < stop <= split_stop or delay < 0):
            raise ValueError("Expected an integer outcome receipt delay bound inside the split")

        anchor, period = grid
        first_event = start + (anchor - start) % period
        last_event = stop - 1 - (stop - 1 - anchor) % period
        # For cutoff c, a tick t is late only when t + delay > c + expiry.
        # Required ticks and cutoffs share a phase, so their offsets are
        # multiples of period. A period of one covers every clock tick.
        first_late_offset = max(minimum_delay, expiry - delay + 1)
        first_late_offset += (-first_late_offset) % period
        last_offset = expiry - expiry % period
        if first_event <= last_event and first_late_offset <= last_offset:
            yield first_event - last_offset, last_event - first_late_offset + 1


def _catalogued_envelopes(envelopes, split_start, split_stop, catalogue_scope):
    if type(split_start) is not int or type(split_stop) is not int or split_start >= split_stop:
        raise ValueError("Expected an increasing integer split")

    scope = []
    for start, stop in catalogue_scope:
        if (type(start) is not int or type(stop) is not int
                or not split_start <= start < stop <= split_stop):
            raise ValueError("Expected an integer catalogue interval inside the split")
        scope.append((start, stop))

    unknown = ((first, last, None) for first, last in _uncovered_spans(scope, split_start, split_stop))
    return chain(envelopes, unknown)


def _uncovered_spans(spans, first, last):
    cursor = first
    for start, stop in _merged_spans(spans):
        start = min(start, last)
        if cursor < start:
            yield cursor, start
        cursor = max(cursor, stop)
        if cursor >= last:
            return
    if cursor < last:
        yield cursor, last


def delayed_arrival_ceiling(envelopes, split_start, split_stop, *, ticks_per_second: int = 1):
    """Bound event-time cutoffs and timely outcomes for one access path.

    Supply exhaustive outer envelopes as (start, stop, available_not_before)
    or ReceiptDelayEnvelope on a half-open integer-tick clock. The optional
    minimum_delay is an evidenced nonnegative lower bound in ticks on full
    receipt relative to each event in that envelope. None for the absolute
    bound and zero for the relative bound allow immediate receipt. Each
    envelope describes one possible copy. The original event timestamp is
    the cutoff. History, continuity and class support are outside this bound.
    """
    ticks_per_second = positive_integer(ticks_per_second)
    spans = _possible_cutoff_spans(envelopes, split_start, split_stop, ticks_per_second)
    return _spaced_cutoff_count(spans, split_start, MIN_CUTOFF_SPACING * ticks_per_second)


def _possible_cutoff_spans(
    envelopes, split_start, split_stop, ticks_per_second, *, outcome_grid=(0, 1), require_outcome_record=True,
    outcome_envelopes=None, exact_outcome=False,
):
    if type(split_start) is not int or type(split_stop) is not int or split_start >= split_stop:
        raise ValueError("Expected an increasing integer split")

    minimum_outcome_delay = MIN_OUTCOME_DELAY * ticks_per_second
    outcome_expiry = OUTCOME_EXPIRY * ticks_per_second
    maximum_outcome_delay = minimum_outcome_delay if exact_outcome else outcome_expiry
    anchor, period = outcome_grid
    earliest_offset = minimum_outcome_delay + (-minimum_outcome_delay) % period
    current_spans = []
    outcome_spans = []
    if outcome_envelopes is None:
        candidates = ((envelope, True, True) for envelope in envelopes)
    else:
        candidates = chain(
            ((envelope, True, False) for envelope in envelopes),
            ((envelope, False, True) for envelope in outcome_envelopes),
        )
    for envelope, is_current, is_outcome in candidates:
        if isinstance(envelope, ReceiptDelayEnvelope):
            start, stop, available_not_before, minimum_delay = envelope
        else:
            start, stop, available_not_before = envelope
            minimum_delay = 0
        if (type(start) is not int or type(stop) is not int
                or not split_start <= start < stop <= split_stop):
            raise ValueError("Expected an integer observation envelope inside the split")
        if available_not_before is not None and type(available_not_before) is not int:
            raise ValueError("Expected an integer availability bound or None")
        if type(minimum_delay) is not int or minimum_delay < 0:
            raise ValueError("Expected a nonnegative integer minimum receipt delay")
        earliest = start if available_not_before is None else max(start, available_not_before)
        if is_current and minimum_delay == 0 and earliest < stop:
            current_spans.append((earliest, stop))
        if not require_outcome_record or not is_outcome:
            continue

        # Both tags share the lattice when period is greater than one, so
        # their difference is a multiple of period. Receipt time is still
        # compared against the exact inclusive expiry.
        latest_offset = min(maximum_outcome_delay, outcome_expiry - minimum_delay)
        latest_offset -= latest_offset % period
        first_event = start + (anchor - start) % period
        last_event = stop - 1 - (stop - 1 - anchor) % period
        if first_event > last_event or earliest_offset > latest_offset:
            continue
        first = max(split_start, first_event - latest_offset, earliest - outcome_expiry)
        cutoff_stop = last_event - earliest_offset + 1
        if first < cutoff_stop:
            outcome_spans.append((first, cutoff_stop))

    current_spans = _merged_spans(current_spans)
    if require_outcome_record:
        yield from _intersect_spans(current_spans, _merged_spans(outcome_spans))
    else:
        yield from current_spans


def _intersect_spans(left, right):
    left = iter(left)
    right = iter(right)
    left_span = next(left, None)
    right_span = next(right, None)
    while left_span is not None and right_span is not None:
        first = max(left_span[0], right_span[0])
        stop = min(left_span[1], right_span[1])
        if first < stop:
            yield first, stop
        if left_span[1] == stop:
            left_span = next(left, None)
        if right_span[1] == stop:
            right_span = next(right, None)


def _spaced_cutoff_count(spans, split_start, spacing):
    total = 0
    next_cutoff = split_start
    for start, stop in spans:
        first = max(start, next_cutoff)
        if first < stop:
            count = (stop - 1 - first) // spacing + 1
            total += count
            next_cutoff = first + count * spacing
    return total
