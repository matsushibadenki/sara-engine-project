"""Join one declared history window to scoped receiver ledgers by original ID."""

from collections import defaultdict
from collections.abc import Iterable
from typing import Literal, NamedTuple

from .calendar_slot_ceiling import (
    MIN_CUTOFF_SPACING,
    MIN_OUTCOME_DELAY,
    OUTCOME_EXPIRY,
    ObservationGrid,
    complete_interval_ceiling,
)
from .history_credit_timing import HISTORY_SIZE, Status, WindowTiming, regular_grid_timing, screen_history_credit
from .receipt_deadline import (
    MultiReceiverRecordEvidence,
    NativeObservationEvidence,
    ObservationBounds,
    ReceiptBounds,
    ReceiptCopyEvidence,
    ReceiverReceiptEvidence,
    ReceiverTimings,
    _receipt_bounds_on_deadline_clock,
    _utc_ledger_coverage,
    _validate_time_bounds,
    _validated_clock_offset,
)
from .source_metadata_feasibility import positive_integer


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

    @property
    def unattributed_receipt_ids(self) -> tuple[str, ...]:
        """Originals evaluated for receipt whose first complete copy is unresolved."""
        return tuple(key for key, timing in self.window.receipts.items() if timing.first_copy is None)

    @property
    def first_receipt_status(self) -> Status:
        """Require timely valid receipt and first-copy attribution for all originals."""
        status = self.status
        if status == "compatible" and self.unattributed_receipt_ids:
            return "unknown"
        return status


SlotStatus = Literal["identified", "invalid", "missing", "ambiguous", "unknown"]


class RequiredEpoch(NamedTuple):
    tick: int
    status: SlotStatus
    record_id: str | None = None


class RegularLedgerTiming(NamedTuple):
    grid_compatible: bool
    slots: tuple[RequiredEpoch, ...]
    paired: PairedLedgerTiming | None

    @property
    def status(self) -> Status:
        if not self.grid_compatible or any(slot.status in ("invalid", "missing") for slot in self.slots):
            return "incompatible"
        return "unknown" if self.paired is None else self.paired.status

    @property
    def first_receipt_status(self) -> Status:
        status = self.status
        if status != "compatible" or self.paired is None:
            return status
        return self.paired.first_receipt_status


def _valid_id(value: object) -> bool:
    return type(value) is str and bool(value)


def _check_bounds(bounds: ReceiptBounds, name: str) -> None:
    if type(bounds) is not tuple or len(bounds) != 2:
        raise ValueError(f"Expected a pair of {name} bounds")
    _validate_time_bounds(*bounds, name)


def _source_by_id(
    rows: Iterable[SourceEpoch], series_id: str, selected: set[str] | None = None,
) -> dict[str, SourceEpoch]:
    result = {}
    for row in rows:
        if type(row) is not SourceEpoch or not _valid_id(row.series_id) or row.series_id != series_id:
            raise ValueError("Source row must name the selected series and generation")
        key = row.record_id
        if not _valid_id(key) or key in result or (selected is not None and key not in selected):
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
    sources: dict[str, SourceEpoch],
    selected: set[str],
    *,
    allow_empty: bool = False,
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
        receipt_offset = _validated_clock_offset(receiver.receipt_clock_offset)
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
            source = sources.get(copy.record_id)
            if source is not None and source.captured is False:
                raise ValueError(
                    f"Receipt evidence on {receiver.receiver_id!r} conflicts with a certified observation gap "
                    f"for original {copy.record_id!r}"
                )
            earliest = None if source is None else source.utc_bounds[0]
            if earliest is not None:
                for component, bounds in (
                    ("value_bounds", copy.value_bounds), ("validity_bounds", copy.validity_bounds),
                ):
                    _, latest = _receipt_bounds_on_deadline_clock(*bounds, receipt_offset)
                    if latest is not None and latest < earliest:
                        raise ValueError(
                            f"{component} on receiver {receiver.receiver_id!r} for original {copy.record_id!r}, "
                            f"copy {copy.copy_id!r}, precedes the earliest observation"
                        )
            if copy.record_id in selected:
                by_original[copy.record_id].append(copy)

        for key in selected:
            result[key].append(receiver._replace(
                copies=tuple(by_original.get(key, ())), ledger_coverage_spans=coverage,
            ))
    if not paths and not allow_empty:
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
    receipt_rows = _receiver_rows(receivers, series_id, sources, selected)
    return _screen_originals(
        series_id, originals, sources, receipt_rows,
        receiver_roster_complete=receiver_roster_complete, cutoff=cutoff, split_start=split_start,
        split_stop=split_stop, ticks_per_second=ticks_per_second, previous_cutoff=previous_cutoff,
    )


def _screen_originals(
    series_id: str,
    originals: tuple[str | None, ...],
    sources: dict[str, SourceEpoch],
    receipts: dict[str, list[ReceiverReceiptEvidence]],
    *,
    receiver_roster_complete: bool,
    cutoff: int,
    split_start: int,
    split_stop: int,
    ticks_per_second: int,
    previous_cutoff: int | None,
    receiver_details: dict[str, ReceiverTimings] | None = None,
) -> PairedLedgerTiming:
    joined = []
    missing, receipt_only, unresolved_utc, invalid = [], [], [], []
    for key in originals:
        if key is None:
            joined.append(None)
            continue
        row = sources.get(key)
        if row is None:
            missing.append(key)
            if any(path.copies for path in receipts[key]):
                receipt_only.append(key)
            joined.append(None)
            continue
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
        receiver_details=receiver_details,
    )
    return PairedLedgerTiming(window, tuple(missing), tuple(receipt_only), tuple(unresolved_utc), tuple(invalid))


def _regular_slots(
    sources: dict[str, SourceEpoch], required: tuple[int, ...], grid: ObservationGrid,
    coverage: tuple[tuple[int, int], ...], split_start: int, split_stop: int,
) -> tuple[RequiredEpoch, ...]:
    exact = {}
    bounded = []
    for row in sources.values():
        earliest, latest = row.utc_bounds
        if earliest is None or earliest != latest:
            bounded.append(row)
            continue
        tick = earliest
        if (not max(grid.start, split_start) <= tick < min(grid.stop, split_stop)
                or (tick - grid.anchor) % grid.period):
            raise ValueError("Exact source tag must be inside the declared grid and split")
        if tick in exact:
            raise ValueError("A native grid tag cannot identify two source originals")
        exact[tick] = row

    slots = []
    for tick in required:
        row = exact.get(tick)
        possible = 0
        for other in bounded:
            lower, upper = other.utc_bounds
            if (lower is None or lower <= tick) and (upper is None or tick <= upper):
                possible += 1
        if possible > 1 or (possible and row is not None):
            slots.append(RequiredEpoch(tick, "ambiguous"))
        elif possible:
            slots.append(RequiredEpoch(tick, "unknown"))
        elif row is not None:
            status = "invalid" if row.captured is False or row.valid is False else "identified"
            slots.append(RequiredEpoch(tick, status, row.record_id))
        else:
            covered = any(start <= tick < stop for start, stop in coverage)
            slots.append(RequiredEpoch(tick, "missing" if covered else "unknown"))
    return tuple(slots)


def screen_regular_ledger_window(
    series_id: str,
    grid: ObservationGrid,
    *,
    source: Iterable[SourceEpoch],
    receivers: Iterable[ReceiverLedger],
    receiver_roster_complete: bool,
    cutoff: int,
    split_start: int,
    split_stop: int,
    source_journal_coverage: Iterable[tuple[int, int]] = (),
    ticks_per_second: int = 1,
    previous_cutoff: int | None = None,
    receiver_details: dict[str, ReceiverTimings] | None = None,
) -> RegularLedgerTiming:
    """Derive the consecutive history and exact outcome from one native grid.

    Supply an independently evidenced grid with at most one original per tag
    in this series and generation. The half-open coverage spans certify that
    this source export contains all originals with tags in those spans.
    Use empty coverage for an unverified or filtered export. Exact source
    tags must lie inside both the grid and the development split. A receipt
    copy cannot supply a missing original tag. Inspect `paired` for the
    identified originals. Unknown slots retain their position and deadline role.
    For a compatible grid, validate receiver rows and check contradictions
    by original ID even when no original can be assigned to a required tag.
    An optional empty receiver_details map collects path timings for the
    source originals evaluated by the paired check.
    """
    if not _valid_id(series_id):
        raise ValueError("Expected a nonempty series and generation ID")
    if not isinstance(grid, ObservationGrid) or any(type(tick) is not int for tick in grid):
        raise ValueError("Expected an integer native observation grid")
    if grid.start >= grid.stop:
        raise ValueError("Expected an increasing native grid interval")
    if any(type(tick) is not int for tick in (cutoff, split_start, split_stop)) or split_start >= split_stop:
        raise ValueError("Expected integer UTC ticks and an increasing split")
    if previous_cutoff is not None and type(previous_cutoff) is not int:
        raise ValueError("Expected an integer previous cutoff")
    if type(receiver_roster_complete) is not bool:
        raise ValueError("Expected boolean receiver roster evidence")

    scale = positive_integer(ticks_per_second)
    geometry = regular_grid_timing(grid.period, ticks_per_second=scale)
    first = cutoff - geometry.history_span_ticks
    outcome = cutoff + MIN_OUTCOME_DELAY * scale
    expiry = cutoff + OUTCOME_EXPIRY * scale
    grid_compatible = (
        geometry.direct_all_eight
        and (cutoff - grid.anchor) % grid.period == 0
        and max(grid.start, split_start) <= first <= cutoff
        and outcome < grid.stop
        and expiry < split_stop
        and (previous_cutoff is None or cutoff - previous_cutoff >= MIN_CUTOFF_SPACING * scale)
    )
    if not grid_compatible:
        return RegularLedgerTiming(False, (), None)

    sources = _source_by_id(source, series_id)
    coverage = tuple(source_journal_coverage)
    # Validate the coverage intervals using the same half-open UTC convention.
    complete_interval_ceiling(coverage, split_start, split_stop, 1)
    required = (*range(first, cutoff + 1, grid.period), outcome)
    slots = _regular_slots(sources, required, grid, coverage, split_start, split_stop)
    ids = tuple(slot.record_id for slot in slots)
    selected = {key for key in ids if key is not None}
    receipt_rows = _receiver_rows(receivers, series_id, sources, selected, allow_empty=None in ids)
    if not any(receipt_rows.values()):
        return RegularLedgerTiming(True, slots, None)

    paired = _screen_originals(
        series_id, ids, sources, receipt_rows,
        receiver_roster_complete=receiver_roster_complete, cutoff=cutoff, split_start=split_start,
        split_stop=split_stop, ticks_per_second=scale, previous_cutoff=previous_cutoff,
        receiver_details=receiver_details,
    )
    return RegularLedgerTiming(True, slots, paired)
