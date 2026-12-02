"""Calendar capacity for metadata-only source screening."""
from itertools import chain

from .source_metadata_feasibility import calendar_envelope, positive_integer

MIN_CUTOFF_SPACING = 60
MIN_OUTCOME_DELAY = 300
OUTCOME_EXPIRY = 600


def calendar_slot_ceiling(start, end, cadence_seconds):
    """Maximum fixed-cadence slots in whole calendar days, dates inclusive."""
    duration = calendar_envelope(start, end) * 86400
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


def catalogued_arrival_ceiling(envelopes, split_start, split_stop, *, catalogue_scope):
    """Bound a path whose observation inventory is exhaustive only in catalogue_scope.

    The scope consists of half-open integer-second intervals. Outside its union,
    every second may have an observation available in time. Supply envelopes
    for every possible observation within the scope, keeping unknown release
    times as None. A snapshot or an aggregate availability metric is insufficient
    evidence for specifying a complete scope interval.
    """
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

    return delayed_arrival_ceiling(chain(envelopes, unknown), split_start, split_stop)


def delayed_arrival_ceiling(envelopes, split_start, split_stop):
    """Bound event-time cutoffs and timely outcomes for one access path.

    Supply exhaustive outer envelopes as (start, stop, available_not_before),
    on a half-open integer-second clock. None leaves availability unknown and
    therefore possible. The event timestamp of the current observation is the
    cutoff. History, continuity and class support are outside this bound.
    """
    if type(split_start) is not int or type(split_stop) is not int or split_start >= split_stop:
        raise ValueError("Expected an increasing integer split")

    current_spans = []
    outcome_spans = []
    for start, stop, available_not_before in envelopes:
        if (type(start) is not int or type(stop) is not int
                or not split_start <= start < stop <= split_stop):
            raise ValueError("Expected an integer observation envelope inside the split")
        if available_not_before is not None and type(available_not_before) is not int:
            raise ValueError("Expected an integer availability bound or None")
        earliest = start if available_not_before is None else max(start, available_not_before)
        if earliest < stop:
            current_spans.append((earliest, stop))

        # A cutoff needs a possible result from start..stop-1 and delivery
        # before expiry. Later cutoffs eventually fall past the minimum delay.
        first = max(split_start, earliest - OUTCOME_EXPIRY)
        last = stop - MIN_OUTCOME_DELAY
        if first < last:
            outcome_spans.append((first, last))

    currents = _merged_spans(current_spans)
    outcomes = _merged_spans(outcome_spans)
    current_index = outcome_index = 0
    total = 0
    next_cutoff = split_start
    while current_index < len(currents) and outcome_index < len(outcomes):
        current_start, current_stop = currents[current_index]
        outcome_start, outcome_stop = outcomes[outcome_index]
        first = max(current_start, outcome_start, next_cutoff)
        stop = min(current_stop, outcome_stop)
        if first < stop:
            count = (stop - 1 - first) // MIN_CUTOFF_SPACING + 1
            total += count
            next_cutoff = first + count * MIN_CUTOFF_SPACING
        if current_stop == stop:
            current_index += 1
        if outcome_stop == stop:
            outcome_index += 1
    return total
