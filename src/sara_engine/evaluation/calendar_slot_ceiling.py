"""Calendar capacity for metadata-only source screening."""
from .source_metadata_feasibility import calendar_envelope, positive_integer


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

    total = 0
    run_start = run_stop = split_start
    for start, stop in sorted(clipped):
        if start > run_stop:
            total += (run_stop - run_start) // width
            run_start = start
        run_stop = max(run_stop, stop)
    return total + (run_stop - run_start) // width
