"""Offline timing checks for an eight-record observer and direct local credit."""

from typing import Literal, NamedTuple

from .calendar_slot_ceiling import MIN_CUTOFF_SPACING, MIN_OUTCOME_DELAY, OUTCOME_EXPIRY
from .local_credit_contract import LIMITS
from .receipt_deadline import (
    MultiReceiverReceiptTiming,
    MultiReceiverRecordEvidence,
    NativeObservationEvidence,
    ReceiverTimings,
    first_complete_receipt_across_receivers,
)
from .source_metadata_feasibility import positive_integer

HISTORY_SIZE = LIMITS["history_events"]
MAX_ADJACENT_GAP = 300
MAX_CREDIT_AGE = 300
Status = Literal["compatible", "incompatible", "unknown"]


class GridTiming(NamedTuple):
    period_ticks: int
    history_span_ticks: int
    adjacent_gaps_allowed: bool
    exact_outcome_on_grid: bool
    credit_positions: tuple[int, ...]

    @property
    def direct_all_eight(self) -> bool:
        return self.adjacent_gaps_allowed and self.exact_outcome_on_grid and len(self.credit_positions) == HISTORY_SIZE


def regular_grid_timing(period: int, *, ticks_per_second: int = 1) -> GridTiming:
    """Conditional on a fresh, uninterrupted grid. Position zero is oldest."""
    step = positive_integer(period)
    scale = positive_integer(ticks_per_second)
    span = (HISTORY_SIZE - 1) * step
    return GridTiming(
        step, span, step <= MAX_ADJACENT_GAP * scale,
        (MIN_OUTCOME_DELAY * scale) % step == 0,
        tuple(i for i in range(HISTORY_SIZE) if span - i * step <= MAX_CREDIT_AGE * scale),
    )


class WindowTiming(NamedTuple):
    history: Status
    exact_outcome: Status
    spacing: Status
    expiry_inside_split: bool
    credit_ids_by_age: tuple[str, ...]
    requested_credit: Status
    availability: Status
    receipts: dict[str, MultiReceiverReceiptTiming]

    @property
    def status(self) -> Status:
        """Timing only. First-copy attribution and observed support are separate."""
        checks = (self.history, self.exact_outcome, self.spacing, self.requested_credit, self.availability)
        if not self.expiry_inside_split or "incompatible" in checks:
            return "incompatible"
        return "unknown" if "unknown" in checks else "compatible"


def _status(checks: list[bool | None]) -> Status:
    if False in checks:
        return "incompatible"
    return "unknown" if None in checks else "compatible"


def _receipt_evidence(
    records: tuple[NativeObservationEvidence | None, ...], cutoff: int, expiry: int,
    receiver_details: dict[str, ReceiverTimings] | None,
) -> tuple[Status, dict[str, MultiReceiverReceiptTiming]]:
    series = None
    receipts = {}
    checks = []
    for position, record in enumerate(records):
        if record is None:
            checks.append(None)
            continue
        if type(record) is not NativeObservationEvidence or type(record.receipt) is not MultiReceiverRecordEvidence:
            raise ValueError("Expected native observation evidence")
        if type(record.series_id) is not str or not record.series_id or series not in (None, record.series_id):
            raise ValueError("Expected one native series")
        series = record.series_id
        source = record.receipt
        if type(source.record_id) is not str or source.record_id in receipts:
            raise ValueError("Expected distinct original IDs")
        if record.valid is not None and type(record.valid) is not bool:
            raise ValueError("Expected native validity or unknown")
        if source.captured is False and record.valid is True:
            raise ValueError("Native validity conflicts with a capture gap")

        deadline = expiry if position == HISTORY_SIZE else cutoff
        by_receiver = {} if receiver_details is not None else None
        timing = first_complete_receipt_across_receivers(
            source.record_id, source.observation, deadline, captured=source.captured,
            receivers=source.receivers, receiver_roster_complete=source.receiver_roster_complete,
            by_receiver=by_receiver,
        )
        if receiver_details is not None and by_receiver is not None:
            receiver_details[source.record_id] = by_receiver
        receipts[source.record_id] = timing
        status = timing.deadline_timing.receipt
        checks.extend((record.valid, source.captured, None if status == "unknown" else status == "on_time"))
    return _status(checks), receipts


def screen_history_credit(
    history: tuple[NativeObservationEvidence | None, ...],
    outcome: NativeObservationEvidence | None,
    *,
    cutoff: int,
    split_start: int,
    split_stop: int,
    ticks_per_second: int = 1,
    previous_cutoff: int | None = None,
    credit_ids: tuple[str, ...] | None = None,
    receiver_details: dict[str, ReceiverTimings] | None = None,
) -> WindowTiming:
    """Check a proposed cutoff, in exact UTC ticks, without reading values.

    Supply the last eight native originals in order, including the current
    record. None is an unresolved slot, never a dry zero. Use one series
    identity including its continuity generation. Retries belong to copies.
    Omit previous_cutoff only for the first decision. Credit defaults to all
    eight originals. A proposed subset never changes the observer inputs.
    An optional empty receiver_details map collects path timings by original ID.
    """
    scale = positive_integer(ticks_per_second)
    if type(history) is not tuple or len(history) != HISTORY_SIZE:
        raise ValueError("Expected exactly eight ordered history slots")
    if any(type(tick) is not int for tick in (split_start, split_stop, cutoff)) or split_start >= split_stop:
        raise ValueError("Expected integer UTC ticks and an increasing split")
    if previous_cutoff is not None and type(previous_cutoff) is not int:
        raise ValueError("Expected an integer previous cutoff")

    expiry = cutoff + OUTCOME_EXPIRY * scale
    availability, receipts = _receipt_evidence((*history, outcome), cutoff, expiry, receiver_details)
    exact_outcome = None
    if outcome is not None:
        tag = outcome.receipt.observation
        exact_outcome = tag == cutoff + MIN_OUTCOME_DELAY * scale and split_start <= tag < split_stop

    history_checks = []
    credit_by_id = {}
    # Work backwards from t. Even a missing current slot has a required tag.
    later_position, later_tick = HISTORY_SIZE - 1, cutoff
    for position in reversed(range(HISTORY_SIZE)):
        record = history[position]
        if record is None:
            history_checks.append(None)
            continue
        tick = record.receipt.observation
        history_checks.append(split_start <= tick < split_stop)
        max_gap = (later_position - position) * MAX_ADJACENT_GAP * scale
        history_checks.append(0 <= later_tick - tick <= max_gap)
        later_position, later_tick = position, tick
        credit_by_id[record.receipt.record_id] = 0 <= cutoff - tick <= MAX_CREDIT_AGE * scale

    if credit_ids is None:
        requested = list(credit_by_id.values())
        if len(requested) < HISTORY_SIZE:
            requested.append(None)
    else:
        if (type(credit_ids) is not tuple or not credit_ids
                or any(type(key) is not str or key not in credit_by_id for key in credit_ids)
                or len(set(credit_ids)) != len(credit_ids)):
            raise ValueError("Expected distinct credit IDs from the history")
        requested = [credit_by_id[key] for key in credit_ids]

    spaced = previous_cutoff is None or cutoff - previous_cutoff >= MIN_CUTOFF_SPACING * scale
    return WindowTiming(
        _status(history_checks), _status([exact_outcome]), _status([spaced]),
        split_start <= cutoff and expiry < split_stop,
        tuple(key for key in reversed(credit_by_id) if credit_by_id[key]),
        _status(requested), availability, receipts,
    )
