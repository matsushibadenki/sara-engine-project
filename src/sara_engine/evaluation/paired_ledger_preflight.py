"""Join one declared history window to scoped receiver ledgers by original ID."""

from collections import defaultdict
from collections.abc import Iterable
from typing import NamedTuple

from .history_credit_timing import HISTORY_SIZE, Status, WindowTiming, screen_history_credit
from .receipt_deadline import (
    MultiReceiverRecordEvidence,
    NativeObservationEvidence,
    ObservationBounds,
    ReceiptBounds,
    ReceiptCopyEvidence,
    ReceiverReceiptEvidence,
    _utc_ledger_coverage,
    _validate_time_bounds,
    _validated_clock_offset,
)


class SourceEpoch(NamedTuple):
    series_id: str
    record_id: str
    utc_bounds: ObservationBounds
    captured: bool | None
    valid: bool | None


class ReceiverLedger(NamedTuple):
    series_id: str
    evidence: ReceiverReceiptEvidence


class PairedLedgerTiming(NamedTuple):
    window: WindowTiming
    missing_source_ids: tuple[str, ...]
    receipt_only_ids: tuple[str, ...]
    unresolved_utc_ids: tuple[str, ...]
    invalid_source_ids: tuple[str, ...]

    @property
    def status(self) -> Status:
        if self.invalid_source_ids:
            return "incompatible"
        return self.window.status


def _valid_id(value: object) -> bool:
    return type(value) is str and bool(value)


def _check_bounds(bounds: ReceiptBounds, name: str) -> None:
    if type(bounds) is not tuple or len(bounds) != 2:
        raise ValueError(f"Expected a pair of {name} bounds")
    _validate_time_bounds(*bounds, name)


def _source_by_id(
    rows: Iterable[SourceEpoch], series_id: str, selected: set[str],
) -> dict[str, SourceEpoch]:
    result = {}
    for row in rows:
        if type(row) is not SourceEpoch or not _valid_id(row.series_id) or row.series_id != series_id:
            raise ValueError("Source row must name the selected series and generation")
        key = row.record_id
        if not _valid_id(key) or key not in selected or key in result:
            raise ValueError("Expected a unique source row for a selected original ID")
        _check_bounds(row.utc_bounds, "native UTC")
        for verdict in (row.captured, row.valid):
            if verdict is not None and type(verdict) is not bool:
                raise ValueError("Expected boolean capture and validity evidence or None")
        if row.captured is False and row.valid is True:
            raise ValueError("Native validity conflicts with a capture gap")
        result[key] = row
    return result


def _receiver_rows(
    ledgers: Iterable[ReceiverLedger],
    series_id: str,
    selected: set[str],
) -> dict[str, list[ReceiverReceiptEvidence]]:
    result = {key: [] for key in selected}
    paths = set()
    for ledger in ledgers:
        if (type(ledger) is not ReceiverLedger or not _valid_id(ledger.series_id) or ledger.series_id != series_id
                or type(ledger.evidence) is not ReceiverReceiptEvidence):
            raise ValueError("Receiver ledger must name the selected series and generation")
        receiver = ledger.evidence
        if not _valid_id(receiver.receiver_id) or receiver.receiver_id in paths:
            raise ValueError("Expected unique nonempty receiver IDs")
        paths.add(receiver.receiver_id)

        # Materialize once because each selected record shares these spans.
        coverage = tuple(receiver.ledger_coverage_spans)
        _utc_ledger_coverage(coverage, _validated_clock_offset(receiver.ledger_clock_offset))
        _validated_clock_offset(receiver.receipt_clock_offset)
        by_original = defaultdict(list)
        copy_keys = set()
        for copy in receiver.copies:
            if (type(copy) is not ReceiptCopyEvidence
                    or not _valid_id(copy.record_id) or not _valid_id(copy.copy_id)):
                raise ValueError("Expected nonempty original and receipt copy IDs")
            key = (copy.record_id, copy.copy_id)
            if key in copy_keys:
                raise ValueError("Duplicate receipt copy for the same original and receiver")
            copy_keys.add(key)
            _check_bounds(copy.value_bounds, "value availability")
            _check_bounds(copy.validity_bounds, "validity availability")
            if copy.record_id in selected:
                by_original[copy.record_id].append(copy)

        for key in selected:
            result[key].append(receiver._replace(
                copies=tuple(by_original.get(key, ())), ledger_coverage_spans=coverage,
            ))
    if not paths:
        raise ValueError("Expected at least one eligible receiver ledger")
    return result


def screen_paired_ledgers(
    series_id: str,
    history_ids: tuple[str, ...],
    outcome_id: str,
    *,
    source: Iterable[SourceEpoch],
    receivers: Iterable[ReceiverLedger],
    receiver_roster_complete: bool,
    cutoff: int,
    split_start: int,
    split_stop: int,
    ticks_per_second: int = 1,
    previous_cutoff: int | None = None,
) -> PairedLedgerTiming:
    """Check metadata for one window with all eight originals proposed for credit.

    Supply original IDs that are stable across retries within an independently
    verified series and generation. Use only selected source rows and scoped
    receiver exports. A receiver export may interleave copies of other IDs.
    Source bounds are in UTC ticks. Receiver clock and coverage evidence has
    the same semantics as ReceiverReceiptEvidence. Use an empty covered-span
    list for a known eligible path whose ledger completeness is unresolved.
    The caller evidences the original IDs and the full sequence of originals.
    """
    if not _valid_id(series_id):
        raise ValueError("Expected a nonempty series and generation ID")
    if type(history_ids) is not tuple or len(history_ids) != HISTORY_SIZE:
        raise ValueError("Expected eight ordered history IDs")
    originals = (*history_ids, outcome_id)
    if not all(_valid_id(key) for key in originals) or len(set(originals)) != len(originals):
        raise ValueError("Expected distinct nonempty original IDs")
    if type(receiver_roster_complete) is not bool:
        raise ValueError("Expected boolean receiver roster evidence")

    selected = set(originals)
    sources = _source_by_id(source, series_id, selected)
    receipts = _receiver_rows(receivers, series_id, selected)
    joined = []
    missing, receipt_only, unresolved_utc, invalid = [], [], [], []
    for key in originals:
        row = sources.get(key)
        has_copy = any(path.copies for path in receipts[key])
        if row is None:
            missing.append(key)
            if has_copy:
                receipt_only.append(key)
            joined.append(None)
            continue
        if row.captured is False and has_copy:
            raise ValueError("Receipt evidence conflicts with a certified observation gap")
        if row.captured is False or row.valid is False:
            invalid.append(key)
        start, stop = row.utc_bounds
        if start is None or start != stop:
            unresolved_utc.append(key)
            joined.append(None)
            continue
        record = MultiReceiverRecordEvidence(key, start, row.captured, tuple(receipts[key]), receiver_roster_complete)
        joined.append(NativeObservationEvidence(series_id, record, row.valid))

    window = screen_history_credit(
        tuple(joined[:-1]), joined[-1], cutoff=cutoff, split_start=split_start, split_stop=split_stop,
        ticks_per_second=ticks_per_second, previous_cutoff=previous_cutoff,
    )
    return PairedLedgerTiming(window, tuple(missing), tuple(receipt_only), tuple(unresolved_utc), tuple(invalid))
