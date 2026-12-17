"""Apply the existing numeric development gates to source capacity ceilings."""

from typing import Literal, NamedTuple

from .calendar_slot_ceiling import ArrivalCapacity
from .source_metadata_feasibility import TARGET


class SplitCapacity(NamedTuple):
    """Evidence-backed ceilings for one split of a binary prediction task."""

    total: ArrivalCapacity | None = None
    positive: ArrivalCapacity | None = None
    negative: ArrivalCapacity | None = None


class CapacityCheck(NamedTuple):
    condition: str
    ceiling: int | None
    minimum: int


class DevelopmentCapacityScreen(NamedTuple):
    checks: tuple[CapacityCheck, ...]

    @property
    def status(self) -> Literal["excluded", "insufficient_bounds", "not_ruled_out"]:
        if any(check.ceiling is not None and check.ceiling < check.minimum for check in self.checks):
            return "excluded"
        if any(check.ceiling is None for check in self.checks):
            return "insufficient_bounds"
        return "not_ruled_out"


def screen_development_capacity(
    *, outer_utc_days: int | None, fit: SplitCapacity, confirmation: SplitCapacity,
    joint_arrival_ceiling: int | None = None,
) -> DevelopmentCapacityScreen:
    """Rule out impossible numeric support without declaring qualification.

    Supply upper bounds for the same registered task on two disjoint
    development splits with sealed time already excluded. Both labels must
    exhaust the eligible arrivals within each split. The caller checks the
    provenance and scope of each bound. None represents a missing bound.
    A joint arrival ceiling can tighten the sum when the two splits share a
    single budget. It does not assign a share of that budget to either split.
    Bounds for days and arrival counts can be attained by different cutoff
    schedules. A screen that rules nothing out still requires independent
    evidence for coverage, observed support and matched temporal histories.
    """
    if outer_utc_days is not None and (type(outer_utc_days) is not int or outer_utc_days < 0):
        raise ValueError("Expected a nonnegative outer UTC date ceiling or None")
    if joint_arrival_ceiling is not None and (
        type(joint_arrival_ceiling) is not int or joint_arrival_ceiling < 0
    ):
        raise ValueError("Expected a nonnegative integer joint arrival ceiling or None")
    fit = _tighten_split(fit)
    confirmation = _tighten_split(confirmation)
    development = _sum_capacity(fit.total, confirmation.total)
    arrival_ceiling = development.cutoffs if development is not None else None
    if joint_arrival_ceiling is not None:
        arrival_ceiling = joint_arrival_ceiling if arrival_ceiling is None else min(arrival_ceiling, joint_arrival_ceiling)
    return DevelopmentCapacityScreen((
        CapacityCheck("outer_utc_days", outer_utc_days, 270),
        CapacityCheck("fit_utc_days", fit.total.utc_days if fit.total is not None else None, 180),
        CapacityCheck("development_arrivals", arrival_ceiling, TARGET),
        *_split_checks("fit", fit, minimum_arrivals=500, minimum_days=20),
        *_split_checks("confirmation", confirmation, minimum_arrivals=200, minimum_days=10),
    ))


def _tighten_split(split: SplitCapacity) -> SplitCapacity:
    if type(split) is not SplitCapacity:
        raise ValueError("Expected a split capacity")
    for capacity in split:
        if capacity is not None and (
            type(capacity) is not ArrivalCapacity
            or any(type(value) is not int or value < 0 for value in capacity)
            or capacity.utc_days > capacity.cutoffs
        ):
            raise ValueError("Expected nonnegative arrival capacity with UTC days bounded by cutoffs")
    total = _tighter_ceiling(split.total, _sum_capacity(split.positive, split.negative))
    return SplitCapacity(total, _tighter_ceiling(split.positive, total), _tighter_ceiling(split.negative, total))


def _tighter_ceiling(left: ArrivalCapacity | None, right: ArrivalCapacity | None) -> ArrivalCapacity | None:
    if left is None:
        return right
    if right is None:
        return left
    return ArrivalCapacity(min(left.cutoffs, right.cutoffs), min(left.utc_days, right.utc_days))


def _sum_capacity(left: ArrivalCapacity | None, right: ArrivalCapacity | None) -> ArrivalCapacity | None:
    if left is None or right is None:
        return None
    return ArrivalCapacity(left.cutoffs + right.cutoffs, left.utc_days + right.utc_days)


def _split_checks(split_name: str, split: SplitCapacity, *, minimum_arrivals: int, minimum_days: int):
    yield CapacityCheck(
        f"{split_name}_total_arrivals", split.total.cutoffs if split.total is not None else None,
        2 * minimum_arrivals,
    )
    for label, capacity in (("positive", split.positive), ("negative", split.negative)):
        yield CapacityCheck(
            f"{split_name}_{label}_arrivals", capacity.cutoffs if capacity is not None else None, minimum_arrivals,
        )
        yield CapacityCheck(
            f"{split_name}_{label}_utc_days", capacity.utc_days if capacity is not None else None, minimum_days,
        )
