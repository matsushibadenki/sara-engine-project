"""Read LoggerNet cache evidence for one independently identified native record."""

import csv
import re
from collections.abc import Iterable
from datetime import datetime

from .receipt_deadline import ReceiptCopyEvidence

_SERVER_TIMESTAMP = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{3}")
_DECIMAL = re.compile(r"[0-9]+")
_EPOCH = datetime(1970, 1, 1)


def loggernet_cache_receipt_copies(
    lines: Iterable[str],
    *,
    log_id: str,
    device: str,
    table: str,
    record_number: int,
    record_id: str,
    native_validity_in_table: bool = False,
    maximum_event_lag_ms: int | None = None,
) -> tuple[ReceiptCopyEvidence, ...]:
    """Return code 41 receipt bounds in server-clock milliseconds.

    Supply transaction-log lines assigned to one verified receiver and table
    generation. The caller binds the scoped original ID to the record number
    and excludes ambiguous resets or reused record numbers before the join.
    Use a unique log ID for each stream of supplied lines.

    Code 41 logs records already stored in the LoggerNet cache. Its server
    timestamp bounds cache availability from above. An independently
    established maximum event lag can also give a lower bound. The caller
    supplies clock alignment and timestamp uncertainty to the receipt checker.
    A cache event covers the validity decision only if the original record
    is independently shown to carry that decision. Ledger and path coverage
    remain separate inputs, including for an empty log. The bounds apply to
    the cache, so using them for a decision consumer requires separate evidence
    that this cache is the consumer's eligible access path.
    """
    if any(type(value) is not str or not value for value in (log_id, device, table, record_id)):
        raise ValueError("Expected nonempty log, device, table and source record IDs")
    if type(record_number) is not int or record_number < 0:
        raise ValueError("Expected a nonnegative integer native record number")
    if type(native_validity_in_table) is not bool:
        raise ValueError("Expected boolean evidence for validity in the native table")
    if maximum_event_lag_ms is not None and (
        type(maximum_event_lag_ms) is not int or maximum_event_lag_ms < 0
    ):
        raise ValueError("Expected a nonnegative integer maximum cache event lag or None")

    copies = []
    reader = csv.reader(lines, strict=True)
    try:
        for row in reader:
            if not row:
                continue
            if len(row) < 4 or not _DECIMAL.fullmatch(row[2]):
                raise ValueError(f"Invalid LoggerNet transaction at line {reader.line_num}")
            if row[2] != "41":
                continue
            try:
                # The vendor's polling example adds a field after the inclusive range.
                if len(row) not in (7, 8):
                    raise ValueError
                timestamp, event_device, _, _, event_table, first, last = row[:7]
                if (not event_device or not event_table or not _SERVER_TIMESTAMP.fullmatch(timestamp)
                        or not _DECIMAL.fullmatch(first) or not _DECIMAL.fullmatch(last)):
                    raise ValueError
                logged = datetime.strptime(timestamp, "%Y-%m-%d %H:%M:%S.%f") - _EPOCH
                start, end = int(first), int(last)
                if start > end:
                    raise ValueError
            except ValueError:
                raise ValueError(f"Invalid LoggerNet cache receipt at line {reader.line_num}") from None
            if (event_device, event_table) == (device, table) and start <= record_number <= end:
                upper = (logged.days * 86_400 + logged.seconds) * 1_000 + logged.microseconds // 1_000
                lower = None if maximum_event_lag_ms is None else upper - maximum_event_lag_ms
                bounds = (lower, upper)
                copies.append(ReceiptCopyEvidence(
                    record_id, f"{log_id}:{reader.line_num}", bounds,
                    bounds if native_validity_in_table else (None, None),
                ))
    except csv.Error as error:
        raise ValueError(f"Invalid LoggerNet CSV at line {reader.line_num}") from error
    return tuple(copies)
