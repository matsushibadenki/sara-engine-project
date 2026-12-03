"""Verify observation and receipt coverage for a specific deadline."""

from collections.abc import Iterable
from typing import NamedTuple

from .calendar_slot_ceiling import complete_interval_ceiling
from .receipt_deadline import receipt_deadline_status


class CaptureCoverage(NamedTuple):
    observation_covered: bool
    timely_receipt_covered: bool

    @property
    def verified(self) -> bool:
        return self.observation_covered and self.timely_receipt_covered


def capture_coverage_by_deadline(
    start: int,
    stop: int,
    deadline: int,
    *,
    observation_spans: Iterable[tuple[int, int]],
    receipt_spans: Iterable[tuple[int, int, int | None]],
) -> CaptureCoverage:
    """Check a half-open window using separate coverage evidence for one path.

    All times are integer ticks on the same clock. Each receipt span gives
    observation-time boundaries and an upper bound for availability of the
    completeness evidence, including quiet intervals. Use None for unknown
    bounds. The caller must validate the identity, clock and provenance of both
    layers. The result describes evidence coverage and says nothing about labels.
    """
    if type(start) is not int or type(stop) is not int or start >= stop:
        raise ValueError("Expected an increasing integer observation window")
    if type(deadline) is not int:
        raise ValueError("Expected an integer deadline")

    width = stop - start
    observed = complete_interval_ceiling(observation_spans, start, stop, width) == 1
    timely = []
    for begin, end, available_by in receipt_spans:
        if type(begin) is not int or type(end) is not int or begin >= end:
            raise ValueError("Expected an increasing integer receipt span")
        status = receipt_deadline_status(deadline, available_by=available_by)
        if available_by is not None and available_by < end:
            raise ValueError("Receipt completeness cannot precede the end of its span")
        if status == "on_time":
            timely.append((begin, end))

    received = complete_interval_ceiling(timely, start, stop, width) == 1
    return CaptureCoverage(observed, received)
