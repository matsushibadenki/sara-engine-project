"""Verify observation and receipt coverage for a specific deadline."""

from collections.abc import Iterable
from typing import NamedTuple

from .calendar_slot_ceiling import MIN_OUTCOME_DELAY, OUTCOME_EXPIRY, complete_interval_ceiling
from .receipt_deadline import receipt_deadline_status
from .source_metadata_feasibility import positive_integer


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
    known_observation_gaps: Iterable[tuple[int, int]] = (),
    known_timely_receipt_gaps: Iterable[tuple[int, int]] = (),
) -> CaptureCoverage:
    """Check a half-open window using separate coverage evidence for one path.

    All times are integer ticks on the same clock. Each receipt span gives
    observation-time boundaries and an upper bound for availability of the
    completeness evidence, including quiet intervals. Use None for unknown
    bounds. The caller must validate the identity, clock and provenance of both
    layers. The result describes evidence coverage and says nothing about labels.

    Proven gaps are half-open observation-time intervals on the same path.
    The receipt gaps must establish that complete receipt was unavailable by
    this deadline. A transfer outage or a missing archive entry alone cannot
    establish that fact. A gap overrides positive evidence in its own layer.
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
    return _exclude_known_gaps(
        CaptureCoverage(observed, received), start, stop,
        known_observation_gaps, known_timely_receipt_gaps,
    )


def delayed_outcome_coverage(
    cutoff: int,
    split_start: int,
    split_stop: int,
    *,
    observation_spans: Iterable[tuple[int, int]],
    receipt_spans: Iterable[tuple[int, int, int | None]],
    expiry_observation_covered: bool,
    expiry_receipt_available_by: int | None,
    ticks_per_second: int = 1,
    known_observation_gaps: Iterable[tuple[int, int]] = (),
    known_timely_receipt_gaps: Iterable[tuple[int, int]] = (),
) -> CaptureCoverage:
    """Verify the full inclusive delayed-outcome window at its expiry.

    Span evidence covers the half-open prefix. The two expiry witnesses must
    separately certify observation and timely receipt completeness at the
    exact endpoint on the same path. A row timestamp alone cannot certify
    either witness. The caller verifies the clock and evidence provenance.
    All timestamps use the supplied clock rate, defaulting to whole seconds.
    Proven gaps apply through the expiry tick, and timely receipt gaps must
    apply at the expiry deadline as in capture_coverage_by_deadline.
    The result says nothing about the outcome class.
    """
    if any(type(value) is not int for value in (cutoff, split_start, split_stop)):
        raise ValueError("Expected exact integer cutoff and split boundaries")
    ticks_per_second = positive_integer(ticks_per_second)
    expiry = cutoff + OUTCOME_EXPIRY * ticks_per_second
    if not split_start <= cutoff < expiry < split_stop:
        raise ValueError("Cutoff and the full outcome window must stay inside one split")
    if type(expiry_observation_covered) is not bool:
        raise ValueError("Expected a boolean expiry observation witness")
    endpoint_status = receipt_deadline_status(expiry, available_by=expiry_receipt_available_by)
    if expiry_receipt_available_by is not None and expiry_receipt_available_by < expiry:
        raise ValueError("Receipt completeness cannot precede expiry")

    start = cutoff + MIN_OUTCOME_DELAY * ticks_per_second
    prefix = capture_coverage_by_deadline(
        start, expiry, expiry,
        observation_spans=observation_spans,
        receipt_spans=receipt_spans,
    )
    coverage = CaptureCoverage(
        prefix.observation_covered and expiry_observation_covered,
        prefix.timely_receipt_covered and endpoint_status == "on_time",
    )
    return _exclude_known_gaps(
        coverage, start, expiry + 1,
        known_observation_gaps, known_timely_receipt_gaps,
    )


def _exclude_known_gaps(coverage, start, stop, observation_gaps, receipt_gaps):
    observation_loss = _window_has_gap(observation_gaps, start, stop)
    receipt_loss = _window_has_gap(receipt_gaps, start, stop)
    return CaptureCoverage(
        coverage.observation_covered and not observation_loss,
        coverage.timely_receipt_covered and not receipt_loss,
    )


def _window_has_gap(gaps, start, stop):
    overlaps = False
    for begin, end in gaps:
        if type(begin) is not int or type(end) is not int or begin >= end:
            raise ValueError("Expected an increasing integer capture gap")
        if begin < stop and start < end:
            overlaps = True
    return overlaps
