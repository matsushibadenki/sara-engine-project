"""Classify receipt availability from independently supported clock bounds."""

from bisect import bisect_right
from collections.abc import Iterable, Iterator, Sequence
from typing import Literal, NamedTuple

from .calendar_slot_ceiling import MIN_OUTCOME_DELAY, OUTCOME_EXPIRY, ReceiptDelayEnvelope, _merged_spans
from .source_metadata_feasibility import positive_integer

ReceiptStatus = Literal["on_time", "late", "unknown"]
ReceiptBounds = tuple[int | None, int | None]
RecordReceiptStatus = Literal["on_time", "late", "missing", "unknown"]
ObservationBounds = tuple[int | None, int | None]
ExactPairClockStatus = Literal["exact", "incompatible", "unknown"]


class ReceiptCopyEvidence(NamedTuple):
    """Availability bounds for the value and validity decision on one copy."""

    record_id: str
    copy_id: str
    value_bounds: ReceiptBounds
    validity_bounds: ReceiptBounds


class ReceiptRecordEvidence(NamedTuple):
    """One native record ID with separate observation and receiving evidence."""

    record_id: str
    observation: int
    captured: bool | None
    copies: Iterable[ReceiptCopyEvidence]


class RecordReceiptTiming(NamedTuple):
    captured: bool | None
    receipt: RecordReceiptStatus


class FirstCompleteReceiptTiming(NamedTuple):
    deadline_timing: RecordReceiptTiming
    first_bounds: ReceiptBounds
    first_copy_id: str | None


ReceiverTimings = dict[str, FirstCompleteReceiptTiming]


class ReceiverReceiptEvidence(NamedTuple):
    """Same-record copies and covered receipt ticks on one eligible path."""

    receiver_id: str
    copies: Iterable[ReceiptCopyEvidence]
    ledger_coverage_spans: Iterable[tuple[int, int]] = ()
    ledger_clock_offset: ReceiptBounds | None = None
    receipt_clock_offset: ReceiptBounds | None = None


class MultiReceiverRecordEvidence(NamedTuple):
    """Source capture and the receiving roster for one original record."""

    record_id: str
    observation: int
    captured: bool | None
    receivers: Iterable[ReceiverReceiptEvidence]
    receiver_roster_complete: bool


class MultiReceiverReceiptTiming(NamedTuple):
    deadline_timing: RecordReceiptTiming
    first_bounds: ReceiptBounds
    first_copy: tuple[str, str] | None


class NativeObservationEvidence(NamedTuple):
    """One original revision with a source validity verdict and delivery evidence."""

    series_id: str
    receipt: MultiReceiverRecordEvidence
    valid: bool | None


class ExactPairReceiptTiming(NamedTuple):
    exact_outcome_tick: bool
    current: MultiReceiverReceiptTiming
    outcome: MultiReceiverReceiptTiming
    current_valid: bool | None
    outcome_valid: bool | None

    @property
    def timely_valid_pair(self) -> bool:
        return (
            self.exact_outcome_tick
            and self.current_valid is True
            and self.outcome_valid is True
            and self.current.deadline_timing == (True, "on_time")
            and self.outcome.deadline_timing == (True, "on_time")
        )


class BoundedExactPairReceiptTiming(NamedTuple):
    clock_status: ExactPairClockStatus
    receipt_timing: ExactPairReceiptTiming | None

    @property
    def timely_valid_pair(self) -> bool:
        return self.receipt_timing is not None and self.receipt_timing.timely_valid_pair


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


class IntegrationReceiptTiming(NamedTuple):
    exact_window: bool
    value_receipt: ReceiptStatus
    validity_receipt: ReceiptStatus
    valid: bool | None

    @property
    def verified(self) -> bool:
        return (
            self.exact_window
            and self.value_receipt == "on_time"
            and self.validity_receipt == "on_time"
            and self.valid is True
        )


def receipt_deadline_status(
    deadline: int,
    *,
    available_not_before: int | None = None,
    available_by: int | None = None,
    receipt_clock_offset: ReceiptBounds | None = None,
) -> ReceiptStatus:
    """Check one copy on one access path against an inclusive deadline.

    Use integer ticks on the same clock, or supply the receipt clock offset
    bounds as in bounded_receipt_deadline_status. A fetch start can bound
    availability from below. An independently verified full receipt on the
    selected path can bound it from above. Coarse times must be rounded outward.
    This does not establish completeness or timing for other copies or paths.
    """
    if type(deadline) is not int:
        raise ValueError("Expected an integer deadline")
    return bounded_receipt_deadline_status(
        deadline, deadline, available_not_before=available_not_before, available_by=available_by,
        receipt_clock_offset=receipt_clock_offset,
    )


def bounded_receipt_deadline_status(
    earliest_deadline: int | None,
    latest_deadline: int | None,
    *,
    available_not_before: int | None = None,
    available_by: int | None = None,
    receipt_clock_offset: ReceiptBounds | None = None,
) -> ReceiptStatus:
    """Compare inclusive cutoff and availability bounds in integer ticks.

    Use the same clock for both sets of bounds, or provide independently
    evidenced bounds to add to the receipt clock to obtain deadline-clock
    ticks. Both clocks must use the same tick unit. The offset bounds must
    apply across the record's possible receipt interval, including any drift
    and quantization. None marks an unknown endpoint. Receipt is on time
    only if it meets every possible cutoff, and late only if it misses every
    possible cutoff. Overlap leaves the decision unknown. This comparison
    does not infer clock correlation, record completeness or split membership.
    """
    _validate_time_bounds(earliest_deadline, latest_deadline, "deadline")
    available_not_before, available_by = _receipt_bounds_on_deadline_clock(
        available_not_before, available_by, _validated_clock_offset(receipt_clock_offset),
    )

    if available_by is not None and earliest_deadline is not None and available_by <= earliest_deadline:
        return "on_time"
    if (available_not_before is not None and latest_deadline is not None
            and available_not_before > latest_deadline):
        return "late"
    return "unknown"


def _validate_time_bounds(earliest: int | None, latest: int | None, name: str) -> None:
    if any(bound is not None and type(bound) is not int for bound in (earliest, latest)):
        raise ValueError(f"Expected an integer {name} bound or None")
    if earliest is not None and latest is not None and earliest > latest:
        raise ValueError(f"Earliest {name} exceeds latest {name}")


def _validated_clock_offset(offset: ReceiptBounds | None) -> ReceiptBounds:
    if offset is None:
        return 0, 0
    if type(offset) is not tuple or len(offset) != 2:
        raise ValueError("Expected an (earliest, latest) receipt clock offset pair")
    _validate_time_bounds(*offset, "clock offset")
    return offset


def _receipt_bounds_on_deadline_clock(
    earliest: int | None, latest: int | None, offset: ReceiptBounds,
) -> ReceiptBounds:
    _validate_time_bounds(earliest, latest, "availability")
    minimum, maximum = offset
    return (
        earliest + minimum if earliest is not None and minimum is not None else None,
        latest + maximum if latest is not None and maximum is not None else None,
    )


def integration_receipt_timing(
    start: int,
    cutoff: int,
    *,
    record_window: tuple[int, int],
    valid: bool | None,
    value_bounds: ReceiptBounds = (None, None),
    validity_bounds: ReceiptBounds = (None, None),
    validity_input_not_before: int | None = None,
) -> IntegrationReceiptTiming:
    """Verify a complete integration and its validity at the expected end tick.

    Both windows are half-open and expressed in integer ticks on one clock.
    Supply the actual integration window of the record and separately supported
    availability bounds for its complete value and validity decision. If a
    mandatory input to that decision has its own availability lower bound,
    supply it as validity_input_not_before. It constrains only the decision.
    Supply evidence for the rule actually used on this record. A lower bound
    on an input cannot prove that the decision was ready. None for validity
    means no decision is evidenced. The caller verifies the source,
    revision and path linking all evidence to the same record, and checks split
    membership, interval completeness and outcome coverage independently.
    """
    if type(start) is not int or type(cutoff) is not int or start >= cutoff:
        raise ValueError("Expected an increasing integer target window")
    if (type(record_window) is not tuple or len(record_window) != 2
            or any(type(tick) is not int for tick in record_window)
            or record_window[0] >= record_window[1]):
        raise ValueError("Expected an increasing integer record window")
    if valid is not None and type(valid) is not bool:
        raise ValueError("Expected a boolean validity decision or None")
    if validity_input_not_before is not None and type(validity_input_not_before) is not int:
        raise ValueError("Expected an integer validity input bound or None")

    end = record_window[1]
    validity_floor = end if validity_input_not_before is None else max(end, validity_input_not_before)
    return IntegrationReceiptTiming(
        record_window == (start, cutoff),
        _event_receipt_status(end, cutoff, value_bounds),
        _event_receipt_status(validity_floor, cutoff, validity_bounds),
        valid,
    )


def record_receipt_timing(
    record_id: str,
    observation: int,
    deadline: int,
    *,
    captured: bool | None,
    copies: Iterable[ReceiptCopyEvidence],
    ledger_complete: bool = False,
    receipt_clock_offset: ReceiptBounds | None = None,
) -> RecordReceiptTiming:
    """Check whether a complete copy could be used by the inclusive deadline.

    Use one source record (including its generation) and receiving path.
    Times must use the same tick unit. Supply independently verified bounds
    to add to every receipt-clock timestamp to obtain deadline-clock time.
    The bounds must enclose clock error over every supplied receipt interval.
    None for the pair means times are already on the deadline clock. A None
    endpoint leaves that side of the conversion unknown.
    The caller verifies identities and provenance of the bounds, including that
    both components belong to the same copy. Capture comes from independent
    source evidence. None means the source ledger did not establish capture or
    a gap. A late copy establishes lateness for the record only when the caller
    certifies that every possible timely copy through the original deadline
    on the deadline clock is represented in the ledger.
    An empty exhaustive ledger gives missing receipt. A missing receipt does
    not supply a capture verdict. The result concerns availability, regardless
    of the validity decision's value, and does not certify window coverage.
    """
    if type(ledger_complete) is not bool:
        raise ValueError("Expected boolean ledger evidence")
    bounds_by_copy = _record_complete_bounds(
        record_id, observation, deadline, captured, copies, _validated_clock_offset(receipt_clock_offset),
    )
    return _record_deadline_timing(captured, deadline, ledger_complete, bounds_by_copy)


def first_complete_receipt_timing(
    record_id: str,
    observation: int,
    deadline: int,
    *,
    captured: bool | None,
    copies: Iterable[ReceiptCopyEvidence],
    ledger_complete_through: int | None = None,
    ledger_coverage_spans: Iterable[tuple[int, int]] | None = None,
    ledger_clock_offset: ReceiptBounds | None = None,
    receipt_clock_offset: ReceiptBounds | None = None,
) -> FirstCompleteReceiptTiming:
    """Bound the first full receipt on one path, using original integer UTC ticks.

    Copy evidence uses the same clocks and provenance requirements as
    record_receipt_timing. The optional ledger horizon is already on the
    deadline clock. It certifies inclusion of every copy completed from
    observation through that tick, inclusive. Alternatively, supply half-open
    ledger_coverage_spans. Each span must cover all copies completed inside
    it. Spans are on the deadline clock unless ledger_clock_offset supplies
    independent bounds to add to the ledger clock in the same tick unit.
    The bounds must hold across the supplied spans, including drift and
    timestamp precision. Only ticks covered under every admissible offset
    count. A None endpoint means no coverage can be certified. A ledger may
    list copies outside certified coverage.
    With no coverage at observation, unseen copies may complete at that tick.
    A missing upper bound leaves existence unconfirmed.

    A first copy ID requires a completion upper bound before the first
    uncovered tick and strict precedence over every other possible completion.
    Ties and overlapping bounds leave the identity unknown. Capture evidence
    and the deadline classification stay separate from identity and validity.
    """
    if ledger_complete_through is not None and type(ledger_complete_through) is not int:
        raise ValueError("Expected an integer ledger horizon or None")
    if ledger_complete_through is not None and ledger_coverage_spans is not None:
        raise ValueError("Specify either the ledger horizon or coverage spans")
    if ledger_clock_offset is not None and ledger_coverage_spans is None:
        raise ValueError("A ledger clock offset requires explicit coverage spans")
    bounds_by_copy = _record_complete_bounds(
        record_id, observation, deadline, captured, copies, _validated_clock_offset(receipt_clock_offset),
    )
    unseen_earliest = observation
    if ledger_complete_through is not None:
        unseen_earliest = max(observation, ledger_complete_through + 1)
    elif ledger_coverage_spans is not None:
        coverage = _utc_ledger_coverage(
            ledger_coverage_spans, _validated_clock_offset(ledger_clock_offset),
        )
        unseen_earliest = _first_uncovered_receipt_tick(observation, coverage)
    timing = _record_deadline_timing(captured, deadline, unseen_earliest > deadline, bounds_by_copy)
    if captured is False:
        return FirstCompleteReceiptTiming(timing, (None, None), None)

    known_earliest = min((lower for lower, _ in bounds_by_copy.values()), default=unseen_earliest)
    latest, candidate = min(
        ((upper, copy_id) for copy_id, (_, upper) in bounds_by_copy.items() if upper is not None),
        default=(None, None),
    )
    first_copy_id = None
    if (latest is not None and latest < unseen_earliest
            and all(latest < lower for copy_id, (lower, _) in bounds_by_copy.items() if copy_id != candidate)):
        first_copy_id = candidate
    return FirstCompleteReceiptTiming(timing, (min(known_earliest, unseen_earliest), latest), first_copy_id)


def first_complete_receipt_across_receivers(
    record_id: str,
    observation: int,
    deadline: int,
    *,
    captured: bool | None,
    receivers: Iterable[ReceiverReceiptEvidence],
    receiver_roster_complete: bool,
    by_receiver: ReceiverTimings | None = None,
) -> MultiReceiverReceiptTiming:
    """Check alternative paths for the first complete copy of a native record.

    Use a nonempty roster of independently eligible paths. A receiver with
    no covered spans leaves completions on that path possible. If the roster
    is incomplete, unlisted paths can complete as early as observation.
    Each receiver supplies its own copy and ledger clock bounds as in
    first_complete_receipt_timing. IDs resolve to (receiver ID, copy ID).
    A known complete copy can prove timeliness without an exhaustive roster,
    but establishing the first copy also requires precedence on every path.
    If supplied, by_receiver receives the timing used for each listed path.
    """
    if type(receiver_roster_complete) is not bool:
        raise ValueError("Expected boolean receiver roster evidence")
    timings = {}
    for receiver in receivers:
        if type(receiver) is not ReceiverReceiptEvidence:
            raise ValueError("Expected receiver receipt evidence")
        receiver_id = receiver.receiver_id
        if type(receiver_id) is not str or not receiver_id or receiver_id in timings:
            raise ValueError("Expected a unique nonempty receiver ID")
        timings[receiver_id] = first_complete_receipt_timing(
            record_id, observation, deadline, captured=captured, copies=receiver.copies,
            ledger_coverage_spans=receiver.ledger_coverage_spans,
            ledger_clock_offset=receiver.ledger_clock_offset,
            receipt_clock_offset=receiver.receipt_clock_offset,
        )
    if not timings:
        raise ValueError("Expected at least one eligible receiver")
    if by_receiver is not None:
        by_receiver.update(timings)

    statuses = {timing.deadline_timing.receipt for timing in timings.values()}
    if not receiver_roster_complete:
        statuses.add("unknown")
    # An on-time copy witnesses availability. Otherwise an unknown path
    # takes precedence over proven lateness or absence on other paths.
    status_order: tuple[RecordReceiptStatus, ...] = ("on_time", "unknown", "late", "missing")
    status = next(status for status in status_order if status in statuses)
    deadline_timing = RecordReceiptTiming(captured, status)
    if captured is False:
        return MultiReceiverReceiptTiming(deadline_timing, (None, None), None)

    lower = min(
        (timing.first_bounds[0] for timing in timings.values() if timing.first_bounds[0] is not None),
        default=observation,
    )
    if not receiver_roster_complete:
        lower = observation
    known_upper = {
        receiver_id: timing.first_bounds[1]
        for receiver_id, timing in timings.items()
        if timing.first_bounds[1] is not None
    }
    first_receiver = min(known_upper, key=known_upper.__getitem__, default=None)
    if first_receiver is None:
        return MultiReceiverReceiptTiming(deadline_timing, (lower, None), None)

    upper = known_upper[first_receiver]
    first_local_copy = timings[first_receiver].first_copy_id
    first_copy = None
    if receiver_roster_complete and first_local_copy is not None and all(
        timing.first_bounds[0] is not None and upper < timing.first_bounds[0]
        for receiver_id, timing in timings.items()
        if receiver_id != first_receiver
    ):
        first_copy = first_receiver, first_local_copy
    return MultiReceiverReceiptTiming(deadline_timing, (lower, upper), first_copy)


def receipt_arrival_envelopes(
    records: Iterable[ReceiptRecordEvidence],
    *,
    ledger_coverage_spans: Iterable[tuple[int, int]] = (),
    ledger_clock_offset: ReceiptBounds | None = None,
    receipt_clock_offset: ReceiptBounds | None = None,
) -> Iterator[ReceiptDelayEnvelope]:
    """Supply exact-tag receipt lower bounds for a metadata capacity ceiling.

    Use one series, selected path and exact UTC tick unit. Supply each native
    ID once with all its known copies. The shared half-open ledger coverage
    must be exhaustive for every supplied record over those receipt ticks.
    The clock bounds must apply to the respective evidence for every record.
    Include records of uncertain capture to keep them possible. Omit an
    envelope only for an independently confirmed observation gap. An empty
    but exhaustive ledger can postpone the earliest possible receipt past a
    covered prefix without establishing that any copy eventually arrived.

    When calling catalogued_arrival_capacity, supply the independently
    exhaustive source catalogue scope. Receipt coverage alone cannot prove
    that unlisted observations were absent. An individual observation gap
    also cannot establish the absence of every record at the same tick.
    """
    coverage = _utc_ledger_coverage(
        ledger_coverage_spans, _validated_clock_offset(ledger_clock_offset),
    )
    copy_offset = _validated_clock_offset(receipt_clock_offset)
    seen = set()
    for record in records:
        if type(record) is not ReceiptRecordEvidence:
            raise ValueError("Expected receipt record evidence")
        record_id, observation, captured, copies = record
        bounds_by_copy = _record_complete_bounds(
            record_id, observation, observation, captured, copies, copy_offset,
        )
        if record_id in seen:
            raise ValueError("Expected a unique source record ID in the catalogue")
        seen.add(record_id)
        if captured is False:
            continue
        unseen_earliest = _first_uncovered_receipt_tick(observation, coverage)
        known_earliest = min((lower for lower, _ in bounds_by_copy.values()), default=unseen_earliest)
        yield ReceiptDelayEnvelope(observation, observation + 1, min(known_earliest, unseen_earliest))


def multi_receiver_arrival_envelopes(
    records: Iterable[MultiReceiverRecordEvidence],
) -> Iterator[ReceiptDelayEnvelope]:
    """Translate per-record receiving evidence into a calendar ceiling input.

    Use one source series and exact UTC tick unit. Validate each record and
    its eligible paths using first_complete_receipt_across_receivers. With an
    incomplete roster, an unseen path can receive at the observation tick.
    Only a certified observation gap is omitted. The caller supplies source
    catalogue scope separately from all receipt ledger coverage.
    """
    seen = set()
    for record in records:
        if type(record) is not MultiReceiverRecordEvidence:
            raise ValueError("Expected multi-receiver record evidence")
        record_id, observation = record.record_id, record.observation
        timing = _multi_receiver_record_timing(record, observation)
        if record_id in seen:
            raise ValueError("Expected a unique source record ID in the catalogue")
        seen.add(record_id)
        earliest, _ = timing.first_bounds
        if earliest is not None:
            yield ReceiptDelayEnvelope(observation, observation + 1, earliest)


def _multi_receiver_record_timing(
    record: MultiReceiverRecordEvidence, deadline: int,
) -> MultiReceiverReceiptTiming:
    return first_complete_receipt_across_receivers(
        record.record_id, record.observation, deadline, captured=record.captured,
        receivers=record.receivers, receiver_roster_complete=record.receiver_roster_complete,
    )


def _utc_ledger_coverage(
    coverage_spans: Iterable[tuple[int, int]], clock_offset: ReceiptBounds,
) -> list[tuple[int, int]]:
    spans = []
    for span in coverage_spans:
        if (type(span) is not tuple or len(span) != 2
                or any(type(tick) is not int for tick in span) or span[0] >= span[1]):
            raise ValueError("Expected an increasing integer ledger coverage span")
        spans.append(span)

    minimum, maximum = clock_offset
    if minimum is None or maximum is None:
        return []

    coverage = []
    for start, stop in _merged_spans(spans):
        # Every possible raw timestamp for a UTC tick must be in the union.
        utc_start, utc_stop = start + maximum, stop + minimum
        if utc_start < utc_stop:
            coverage.append((utc_start, utc_stop))
    return coverage


def _first_uncovered_receipt_tick(observation: int, coverage: Sequence[tuple[int, int]]) -> int:
    # UTC spans are sorted, disjoint and nonadjacent after conversion.
    index = bisect_right(coverage, observation, key=lambda span: span[0]) - 1
    if index >= 0:
        return max(observation, coverage[index][1])
    return observation


def _record_complete_bounds(
    record_id: str,
    observation: int,
    deadline: int,
    captured: bool | None,
    copies: Iterable[ReceiptCopyEvidence],
    clock_offset: ReceiptBounds,
) -> dict[str, tuple[int, int | None]]:
    if type(record_id) is not str or not record_id:
        raise ValueError("Expected a nonempty source record ID")
    if type(observation) is not int or type(deadline) is not int or observation > deadline:
        raise ValueError("Expected integer observation and deadline in chronological order")
    if captured is not None and type(captured) is not bool:
        raise ValueError("Expected boolean capture evidence or unknown capture")
    bounds_by_copy = {}
    for copy in copies:
        if (type(copy) is not ReceiptCopyEvidence
                or type(copy.record_id) is not str or copy.record_id != record_id):
            raise ValueError("Receipt copy must name the same source record")
        if type(copy.copy_id) is not str or not copy.copy_id or copy.copy_id in bounds_by_copy:
            raise ValueError("Expected a unique nonempty receipt copy ID")
        if captured is False:
            raise ValueError("Receipt evidence conflicts with a certified observation gap")
        value_start, value_end = _event_receipt_bounds(observation, copy.value_bounds, clock_offset)
        validity_start, validity_end = _event_receipt_bounds(observation, copy.validity_bounds, clock_offset)
        earliest = max(value_start, validity_start)
        latest = None if value_end is None or validity_end is None else max(value_end, validity_end)
        bounds_by_copy[copy.copy_id] = (earliest, latest)
    return bounds_by_copy


def _record_deadline_timing(
    captured: bool | None,
    deadline: int,
    ledger_complete: bool,
    bounds_by_copy: dict[str, tuple[int, int | None]],
) -> RecordReceiptTiming:
    if any(latest is not None and latest <= deadline for _, latest in bounds_by_copy.values()):
        return RecordReceiptTiming(captured, "on_time")
    if not ledger_complete or any(earliest <= deadline for earliest, _ in bounds_by_copy.values()):
        return RecordReceiptTiming(captured, "unknown")
    return RecordReceiptTiming(captured, "late" if bounds_by_copy else "missing")


def exact_pair_receipt_timing(
    current: NativeObservationEvidence,
    outcome: NativeObservationEvidence,
    split_start: int,
    split_stop: int,
    *,
    ticks_per_second: int = 1,
) -> ExactPairReceiptTiming:
    """Check a same-series pair against the original +300 and +600 seconds.

    The caller evidences the series identity, including the continuity epoch,
    and binds the native validity verdict and all copies to the same original
    revision. None means the validity verdict is unknown. A later revision or
    retrospective quality flag cannot supply that verdict. Require independent
    capture evidence in addition to a timely copy. A timely copy can witness
    availability while the first copy's identity remains unknown.

    Supply exact native UTC ticks here. Use bounded_exact_pair_receipt_timing
    when the original clock evidence consists of bounds.

    This check covers the two named observations. Full-window coverage,
    history, labels and support still require independent checks.
    """
    _validate_native_pair(current, outcome)
    return _exact_pair_receipt_timing(current, outcome, split_start, split_stop, ticks_per_second)


def bounded_exact_pair_receipt_timing(
    current: NativeObservationEvidence,
    outcome: NativeObservationEvidence,
    split_start: int,
    split_stop: int,
    *,
    current_utc: ObservationBounds,
    outcome_utc: ObservationBounds,
    ticks_per_second: int = 1,
) -> BoundedExactPairReceiptTiming:
    """Qualify exact pairs with inclusive native UTC observation bounds.

    Use the same tick unit for all times. None marks an unknown endpoint.
    Bounds apply to the named original records. Only point bounds bind the
    receipt records' observation ticks. Never use rounded labels to infer
    clock correlation. An unresolved or incompatible clock decision gives
    no receipt or split membership verdict.
    """
    _validate_native_pair(current, outcome)
    delay = MIN_OUTCOME_DELAY * positive_integer(ticks_per_second)
    if any(type(tick) is not int for tick in (split_start, split_stop)) or split_start >= split_stop:
        raise ValueError("Expected an increasing integer split")

    current_exact = _exact_native_tick(current, current_utc)
    outcome_exact = _exact_native_tick(outcome, outcome_utc)
    current_start, current_end = current_utc
    outcome_start, outcome_end = outcome_utc
    if (
        (outcome_start is not None and current_end is not None and outcome_start - current_end > delay)
        or (outcome_end is not None and current_start is not None and outcome_end - current_start < delay)
    ):
        return BoundedExactPairReceiptTiming("incompatible", None)
    if not (current_exact and outcome_exact):
        return BoundedExactPairReceiptTiming("unknown", None)
    return BoundedExactPairReceiptTiming(
        "exact", _exact_pair_receipt_timing(current, outcome, split_start, split_stop, ticks_per_second),
    )


def _exact_native_tick(record: NativeObservationEvidence, bounds: ObservationBounds) -> bool:
    if type(bounds) is not tuple or len(bounds) != 2:
        raise ValueError("Expected an (earliest, latest) native UTC observation bounds pair")
    earliest, latest = bounds
    _validate_time_bounds(earliest, latest, "native UTC observation")
    if earliest is None or earliest != latest:
        return False
    observation = record.receipt.observation
    if type(observation) is not int or observation != earliest:
        raise ValueError("Native UTC point must match the record's observation tick")
    return True


def _validate_native_pair(current: NativeObservationEvidence, outcome: NativeObservationEvidence) -> None:
    for evidence in (current, outcome):
        if (type(evidence) is not NativeObservationEvidence
                or type(evidence.receipt) is not MultiReceiverRecordEvidence):
            raise ValueError("Expected native observation and receipt evidence")
        if type(evidence.series_id) is not str or not evidence.series_id:
            raise ValueError("Expected a nonempty source series ID")
        if type(evidence.receipt.record_id) is not str or not evidence.receipt.record_id:
            raise ValueError("Expected a nonempty source record ID")
        if evidence.valid is not None and type(evidence.valid) is not bool:
            raise ValueError("Expected boolean native validity or unknown validity")
        if evidence.receipt.captured is False and evidence.valid is True:
            raise ValueError("Valid observation conflicts with a certified observation gap")
    if current.series_id != outcome.series_id:
        raise ValueError("Current and outcome must name the same source series")
    if current.receipt.record_id == outcome.receipt.record_id:
        raise ValueError("Current and outcome must name distinct source records")


def _exact_pair_receipt_timing(
    current: NativeObservationEvidence,
    outcome: NativeObservationEvidence,
    split_start: int,
    split_stop: int,
    ticks_per_second: int,
) -> ExactPairReceiptTiming:
    cutoff = current.receipt.observation
    required_outcome, expiry = _delayed_pair_window(
        cutoff, outcome.receipt.observation, split_start, split_stop, ticks_per_second,
    )
    return ExactPairReceiptTiming(
        outcome.receipt.observation == required_outcome,
        _multi_receiver_record_timing(current.receipt, cutoff),
        _multi_receiver_record_timing(outcome.receipt, expiry),
        current.valid,
        outcome.valid,
    )


def delayed_pair_timing(
    current: int,
    outcome: int,
    split_start: int,
    split_stop: int,
    *,
    current_bounds: ReceiptBounds = (None, None),
    outcome_bounds: ReceiptBounds = (None, None),
    ticks_per_second: int = 1,
    exact_outcome: bool = False,
) -> DelayedPairTiming:
    """Check event ticks and independently verified complete-receipt bounds.

    Each bounds pair is (earliest, latest) on the same clock as the events.
    All timestamps use the supplied clock rate, defaulting to whole seconds.
    The caller verifies path eligibility and source identity and keeps the full history
    in the same split. Use the separate coverage check for window completeness.
    The full inclusive outcome window must stay inside the half-open split.
    With exact_outcome, only the observation at +300 seconds is eligible.
    Both modes keep the inclusive +600-second receipt deadline.
    """
    if type(exact_outcome) is not bool:
        raise ValueError("Expected a boolean exact outcome requirement")
    first_outcome_tick, expiry = _delayed_pair_window(current, outcome, split_start, split_stop, ticks_per_second)
    current_status = _event_receipt_status(current, current, current_bounds)
    outcome_status = _event_receipt_status(outcome, expiry, outcome_bounds)
    last_outcome_tick = first_outcome_tick if exact_outcome else expiry
    return DelayedPairTiming(
        first_outcome_tick <= outcome <= last_outcome_tick,
        current_status,
        outcome_status,
    )


def _delayed_pair_window(
    current: int, outcome: int, split_start: int, split_stop: int, ticks_per_second: int,
) -> tuple[int, int]:
    if any(type(value) is not int for value in (current, outcome, split_start, split_stop)):
        raise ValueError("Expected exact integer event times and split boundaries")
    ticks_per_second = positive_integer(ticks_per_second)
    expiry = current + OUTCOME_EXPIRY * ticks_per_second
    if not (split_start <= current and expiry < split_stop and split_start <= outcome < split_stop):
        raise ValueError("Events and the inclusive outcome window must stay inside one split")
    return current + MIN_OUTCOME_DELAY * ticks_per_second, expiry


def _event_receipt_status(
    event: int, deadline: int, bounds: ReceiptBounds, clock_offset: ReceiptBounds = (0, 0),
) -> ReceiptStatus:
    earliest, latest = _event_receipt_bounds(event, bounds, clock_offset)
    if earliest > deadline:
        return "late"
    return "on_time" if latest is not None and latest <= deadline else "unknown"


def _event_receipt_bounds(
    event: int, bounds: ReceiptBounds, clock_offset: ReceiptBounds,
) -> tuple[int, int | None]:
    if type(bounds) is not tuple or len(bounds) != 2:
        raise ValueError("Expected an (earliest, latest) receipt bounds pair")
    earliest, latest = _receipt_bounds_on_deadline_clock(*bounds, clock_offset)
    if latest is not None and latest < event:
        raise ValueError("Receipt availability cannot precede the event")
    return event if earliest is None else max(event, earliest), latest
