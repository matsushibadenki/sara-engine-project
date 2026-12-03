"""Classify receipt availability from independently supported clock bounds."""

from typing import Literal, NamedTuple

from .calendar_slot_ceiling import MIN_OUTCOME_DELAY, OUTCOME_EXPIRY
from .source_metadata_feasibility import positive_integer

ReceiptStatus = Literal["on_time", "late", "unknown"]
ReceiptBounds = tuple[int | None, int | None]


class DelayedPairTiming(NamedTuple):
    in_outcome_range: bool
    current_receipt: ReceiptStatus
    outcome_receipt: ReceiptStatus

    @property
    def verified(self) -> bool:
        return (
            self.in_outcome_range
            and self.current_receipt == "on_time"
            and self.outcome_receipt == "on_time"
        )


def receipt_deadline_status(
    deadline: int,
    *,
    available_not_before: int | None = None,
    available_by: int | None = None,
) -> ReceiptStatus:
    """Check one copy on one access path against an inclusive deadline.

    All times are integer ticks on the same clock. A fetch start can bound
    availability from below. An independently verified full receipt on the
    selected path can bound it from above. Coarse times must be rounded outward.
    This does not establish completeness or timing for other copies or paths.
    """
    if type(deadline) is not int:
        raise ValueError("Expected an integer deadline")
    for bound in (available_not_before, available_by):
        if bound is not None and type(bound) is not int:
            raise ValueError("Expected an integer availability bound or None")
    if (available_not_before is not None and available_by is not None
            and available_not_before > available_by):
        raise ValueError("Earliest availability exceeds latest availability")

    if available_by is not None and available_by <= deadline:
        return "on_time"
    if available_not_before is not None and available_not_before > deadline:
        return "late"
    return "unknown"


def delayed_pair_timing(
    current: int,
    outcome: int,
    split_start: int,
    split_stop: int,
    *,
    current_bounds: ReceiptBounds = (None, None),
    outcome_bounds: ReceiptBounds = (None, None),
    ticks_per_second: int = 1,
) -> DelayedPairTiming:
    """Check exact event ticks and receipt bounds on one verified access path.

    Each bounds pair is (earliest, latest) on the same clock as the events.
    All timestamps use the supplied clock rate, defaulting to whole seconds.
    The caller verifies the path and source identity and keeps the full history
    in the same split. Use the separate coverage check for window completeness.
    The full inclusive outcome window must stay inside the half-open split.
    """
    if any(type(value) is not int for value in (current, outcome, split_start, split_stop)):
        raise ValueError("Expected exact integer event times and split boundaries")
    ticks_per_second = positive_integer(ticks_per_second)
    expiry = current + OUTCOME_EXPIRY * ticks_per_second
    if not (split_start <= current and expiry < split_stop and split_start <= outcome < split_stop):
        raise ValueError("Events and the inclusive outcome window must stay inside one split")

    current_status = _event_receipt_status(current, current, current_bounds)
    outcome_status = _event_receipt_status(outcome, expiry, outcome_bounds)
    return DelayedPairTiming(
        current + MIN_OUTCOME_DELAY * ticks_per_second <= outcome <= expiry,
        current_status,
        outcome_status,
    )


def _event_receipt_status(event: int, deadline: int, bounds: ReceiptBounds) -> ReceiptStatus:
    if type(bounds) is not tuple or len(bounds) != 2:
        raise ValueError("Expected an (earliest, latest) receipt bounds pair")
    earliest, latest = bounds
    status = receipt_deadline_status(deadline, available_not_before=earliest, available_by=latest)
    if latest is not None and latest < event:
        raise ValueError("Receipt availability cannot precede the event")
    # Receipt cannot precede the event, even when the supplied lower bound is absent.
    return "late" if event > deadline else status
