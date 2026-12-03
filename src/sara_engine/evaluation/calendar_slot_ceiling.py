"""Calendar capacity for metadata-only source screening."""
from itertools import chain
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
) -> ArrivalCapacity:
    """Bound arrivals and distinct UTC days with full expiry inside the split.

    Times are exact integer ticks from the Unix epoch on one UTC-aligned clock.
    The default tick is one second. Coverage outside the exhaustive
    catalogue scope remains possible, as in catalogued_arrival_ceiling.
    The day bound counts all possible cutoff days and caps them by the arrival
    bound. Neither bound establishes eligible observations, history or support.
    """
    ticks_per_second = positive_integer(ticks_per_second)
    candidates = _catalogued_envelopes(envelopes, split_start, split_stop, catalogue_scope)
    spans = _possible_cutoff_spans(candidates, split_start, split_stop, ticks_per_second)
    cutoff_stop = split_stop - OUTCOME_EXPIRY * ticks_per_second
    ticks_per_day = SECONDS_PER_UTC_DAY * ticks_per_second
    clipped = [(first, min(stop, cutoff_stop)) for first, stop in spans if first < cutoff_stop]
    arrivals = _spaced_cutoff_count(clipped, split_start, MIN_CUTOFF_SPACING * ticks_per_second)
    days = 0
    next_day = split_start // ticks_per_day
    for first, stop in clipped:
        first_day = max(next_day, first // ticks_per_day)
        last_day = (stop - 1) // ticks_per_day
        if first_day <= last_day:
            days += last_day - first_day + 1
            next_day = last_day + 1
    return ArrivalCapacity(arrivals, min(days, arrivals))


def _catalogued_envelopes(envelopes, split_start, split_stop, catalogue_scope):
    if type(split_start) is not int or type(split_stop) is not int or split_start >= split_stop:
        raise ValueError("Expected an increasing integer split")

    scope = []
    for start, stop in catalogue_scope:
        if (type(start) is not int or type(stop) is not int
                or not split_start <= start < stop <= split_stop):
            raise ValueError("Expected an integer catalogue interval inside the split")
        scope.append((start, stop))

    unknown = []
    cursor = split_start
    for start, stop in _merged_spans(scope):
        if cursor < start:
            unknown.append((cursor, start, None))
        cursor = stop
    if cursor < split_stop:
        unknown.append((cursor, split_stop, None))

    return chain(envelopes, unknown)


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


def _possible_cutoff_spans(envelopes, split_start, split_stop, ticks_per_second):
    if type(split_start) is not int or type(split_stop) is not int or split_start >= split_stop:
        raise ValueError("Expected an increasing integer split")

    minimum_outcome_delay = MIN_OUTCOME_DELAY * ticks_per_second
    outcome_expiry = OUTCOME_EXPIRY * ticks_per_second
    current_spans = []
    outcome_spans = []
    for envelope in envelopes:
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
        if minimum_delay == 0 and earliest < stop:
            current_spans.append((earliest, stop))

        # At the earliest outcome time, the delay already uses part of the
        # window. For a later cutoff, a later event can still fit in the span.
        if minimum_outcome_delay + minimum_delay > outcome_expiry:
            continue
        earliest_receipt = max(earliest, start + minimum_delay)
        first = max(split_start, earliest_receipt - outcome_expiry)
        last = stop - minimum_outcome_delay
        if first < last:
            outcome_spans.append((first, last))

    currents = _merged_spans(current_spans)
    outcomes = _merged_spans(outcome_spans)
    current_index = outcome_index = 0
    while current_index < len(currents) and outcome_index < len(outcomes):
        current_start, current_stop = currents[current_index]
        outcome_start, outcome_stop = outcomes[outcome_index]
        first = max(current_start, outcome_start)
        stop = min(current_stop, outcome_stop)
        if first < stop:
            yield first, stop
        if current_stop == stop:
            current_index += 1
        if outcome_stop == stop:
            outcome_index += 1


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
