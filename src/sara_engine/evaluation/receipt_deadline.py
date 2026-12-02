"""Classify receipt availability from independently supported clock bounds."""

from typing import Literal


def receipt_deadline_status(
    deadline: int,
    *,
    available_not_before: int | None = None,
    available_by: int | None = None,
) -> Literal["on_time", "late", "unknown"]:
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
