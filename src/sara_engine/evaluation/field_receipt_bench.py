"""Verify hand-defined field receipt evidence before a hardware bench run."""

import json
from typing import NamedTuple

from .calendar_slot_ceiling import OUTCOME_EXPIRY
from .receipt_deadline import (
    ExactPairReceiptTiming,
    FirstCompleteReceiptTiming,
    MultiReceiverRecordEvidence,
    NativeObservationEvidence,
    ReceiptBounds,
    ReceiptCopyEvidence,
    ReceiptStatus,
    ReceiverReceiptEvidence,
    exact_pair_receipt_timing,
    first_complete_receipt_timing,
    receipt_deadline_status,
)


TICKS_PER_SECOND = 1_000
WINDOW_MS = 60 * TICKS_PER_SECOND


class FieldSeries(NamedTuple):
    deployment: str
    instrument: str
    logger: str
    channel: str
    generation: str


class FieldSnapshot(NamedTuple):
    series: FieldSeries
    record_number: int
    window_start_ms: int
    tag_ms: int
    count: int | None
    valid: bool | None


class FieldReceiptAttempt(NamedTuple):
    attempt_id: str
    snapshot: FieldSnapshot | None
    complete_utc_ms: ReceiptBounds = (None, None)


class FieldReceiver(NamedTuple):
    receiver_id: str
    attempts: tuple[FieldReceiptAttempt, ...]
    coverage_utc_ms: tuple[tuple[int, int], ...] = ()


class FieldObservation(NamedTuple):
    snapshot: FieldSnapshot
    captured: bool | None
    source_ready_utc_ms: ReceiptBounds
    receivers: tuple[FieldReceiver, ...]
    receiver_roster_complete: bool


class FieldBenchTiming(NamedTuple):
    pair: ExactPairReceiptTiming
    current_source: ReceiptStatus
    outcome_source: ReceiptStatus
    current_receivers: tuple[tuple[str, FirstCompleteReceiptTiming], ...]
    outcome_receivers: tuple[tuple[str, FirstCompleteReceiptTiming], ...]

    @property
    def verified(self) -> bool:
        return self.pair.timely_valid_pair and self.current_source == self.outcome_source == "on_time"


def _validate_snapshot(snapshot: FieldSnapshot) -> None:
    if type(snapshot) is not FieldSnapshot or type(snapshot.series) is not FieldSeries:
        raise ValueError("Expected a field snapshot with a scoped series identity")
    if any(type(part) is not str or not part for part in snapshot.series):
        raise ValueError("Expected nonempty series identity fields")
    if type(snapshot.record_number) is not int or snapshot.record_number < 0:
        raise ValueError("Expected a nonnegative integer native record number")
    if (type(snapshot.window_start_ms) is not int or type(snapshot.tag_ms) is not int
            or snapshot.tag_ms - snapshot.window_start_ms != WINDOW_MS):
        raise ValueError("Expected a native one-minute window ending at its tag")
    if snapshot.count is not None and (type(snapshot.count) is not int or snapshot.count < 0):
        raise ValueError("Expected a nonnegative integer count or an absent count")
    if snapshot.valid is not None and type(snapshot.valid) is not bool:
        raise ValueError("Expected a boolean native verdict or an unknown verdict")
    if snapshot.valid is True and snapshot.count is None:
        raise ValueError("A valid snapshot must contain a native count")


def _check_bounds(bounds: ReceiptBounds, earliest: int, deadline: int) -> ReceiptStatus:
    if type(bounds) is not tuple or len(bounds) != 2:
        raise ValueError("Expected a UTC bound pair")
    status = receipt_deadline_status(deadline, available_not_before=bounds[0], available_by=bounds[1])
    if bounds[1] is not None and bounds[1] < earliest:
        raise ValueError("Completion cannot precede the native tag or proven source readiness")
    return status


def _receiver_evidence(
    receiver: FieldReceiver, snapshot: FieldSnapshot, captured: bool | None, earliest: int,
) -> ReceiverReceiptEvidence:
    if type(receiver) is not FieldReceiver:
        raise ValueError("Expected field receiver evidence")
    copies = []
    seen = set()
    for attempt in receiver.attempts:
        if type(attempt) is not FieldReceiptAttempt or type(attempt.attempt_id) is not str:
            raise ValueError("Expected a field receipt attempt with a string identity")
        if not attempt.attempt_id or attempt.attempt_id in seen:
            raise ValueError("Expected a unique nonempty attempt identity on each receiver")
        seen.add(attempt.attempt_id)
        _check_bounds(attempt.complete_utc_ms, earliest, snapshot.tag_ms)
        if attempt.snapshot is None:
            if attempt.complete_utc_ms != (None, None):
                raise ValueError("A partial attempt cannot supply completion bounds")
            continue
        _validate_snapshot(attempt.snapshot)
        if attempt.snapshot != snapshot:
            raise ValueError("Receipt snapshot conflicts with the original source record")
        if captured is False:
            raise ValueError("A complete receipt conflicts with certified capture loss")
        lower, upper = attempt.complete_utc_ms
        bounds = (earliest if lower is None else max(earliest, lower), upper)
        copies.append(ReceiptCopyEvidence(str(snapshot.record_number), attempt.attempt_id, bounds, bounds))
    return ReceiverReceiptEvidence(receiver.receiver_id, tuple(copies), receiver.coverage_utc_ms)


def _record_evidence(
    observation: FieldObservation, deadline: int,
) -> tuple[NativeObservationEvidence, ReceiptStatus]:
    snapshot = observation.snapshot
    if observation.captured is not None and type(observation.captured) is not bool:
        raise ValueError("Expected independent boolean capture evidence or unknown capture")
    ready = observation.source_ready_utc_ms
    source_status = _check_bounds(ready, snapshot.tag_ms, deadline)
    if observation.captured is False and (
        snapshot.count is not None or snapshot.valid is not None or ready != (None, None)
    ):
        raise ValueError("A captured snapshot conflicts with certified capture loss")
    earliest = snapshot.tag_ms if ready[0] is None else max(snapshot.tag_ms, ready[0])
    receivers = tuple(
        _receiver_evidence(receiver, snapshot, observation.captured, earliest)
        for receiver in observation.receivers
    )
    record = MultiReceiverRecordEvidence(
        str(snapshot.record_number), snapshot.tag_ms, observation.captured,
        receivers, observation.receiver_roster_complete,
    )
    return NativeObservationEvidence(json.dumps(snapshot.series), record, snapshot.valid), source_status


def _receiver_timings(
    record: MultiReceiverRecordEvidence, deadline: int,
) -> tuple[tuple[str, FirstCompleteReceiptTiming], ...]:
    return tuple(
        (receiver.receiver_id, first_complete_receipt_timing(
            record.record_id, record.observation, deadline, captured=record.captured,
            copies=receiver.copies, ledger_coverage_spans=receiver.ledger_coverage_spans,
        ))
        for receiver in record.receivers
    )


def verify_field_receipt_pair(
    current: FieldObservation, outcome: FieldObservation, split_start_ms: int, split_stop_ms: int,
) -> FieldBenchTiming:
    """Check two snapshots on already evidenced UTC bounds without interacting with hardware."""
    for observation in (current, outcome):
        if type(observation) is not FieldObservation:
            raise ValueError("Expected a field observation")
        _validate_snapshot(observation.snapshot)
    cutoff = current.snapshot.tag_ms
    expiry = cutoff + OUTCOME_EXPIRY * TICKS_PER_SECOND
    current_evidence, current_source = _record_evidence(current, cutoff)
    outcome_evidence, outcome_source = _record_evidence(outcome, expiry)
    timing = exact_pair_receipt_timing(
        current_evidence, outcome_evidence, split_start_ms, split_stop_ms,
        ticks_per_second=TICKS_PER_SECOND,
    )
    return FieldBenchTiming(
        timing, current_source, outcome_source,
        _receiver_timings(current_evidence.receipt, cutoff),
        _receiver_timings(outcome_evidence.receipt, expiry),
    )
