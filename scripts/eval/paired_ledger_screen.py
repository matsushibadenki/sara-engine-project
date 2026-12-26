"""Screen a fixed-grid source and receiver witness from JSON on standard input."""

import argparse
import json
import sys

from sara_engine.evaluation.calendar_slot_ceiling import ObservationGrid
from sara_engine.evaluation.paired_ledger_preflight import (
    ReceiverLedger,
    SourceEpoch,
    screen_regular_ledger_window,
)
from sara_engine.evaluation.receipt_deadline import ReceiptCopyEvidence, ReceiverReceiptEvidence


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError(f"Invalid JSON constant: {value}")


def _fields(record, name, required, optional=()):
    if type(record) is not dict or not set(required) <= record.keys() <= set(required) | set(optional):
        raise ValueError(f"Unexpected fields in {name}")


def _array(value):
    if type(value) is not list:
        raise ValueError("Expected a JSON array")
    return value


def _pair(value, *, name="Time bounds"):
    if type(value) is not list or len(value) != 2:
        raise ValueError(f"{name} must be an array of two bounds")
    return tuple(value)


def _source(row):
    _fields(row, "source epoch", SourceEpoch._fields)
    return SourceEpoch(**(row | {"utc_bounds": _pair(row["utc_bounds"])}))


def _copy(row):
    _fields(row, "receipt copy", ReceiptCopyEvidence._fields)
    return ReceiptCopyEvidence(**(row | {
        "value_bounds": _pair(row["value_bounds"]),
        "validity_bounds": _pair(row["validity_bounds"]),
    }))


def _receiver(row):
    clocks = ("ledger_clock_offset", "receipt_clock_offset")
    _fields(row, "receiver ledger", ("series_id", "receiver_id", "copies", "ledger_coverage_spans"), clocks)
    offsets = {key: _pair(row[key], name=key) for key in clocks if key in row}
    return ReceiverLedger(row["series_id"], ReceiverReceiptEvidence(
        row["receiver_id"], tuple(map(_copy, _array(row["copies"]))),
        tuple(map(_pair, _array(row["ledger_coverage_spans"]))), **offsets,
    ))


def _screen(document, *, explain_receivers=False):
    required = ("series_id", "grid", "source", "receivers", "receiver_roster_complete", "cutoff", "split_span")
    _fields(document, "ledger witness", required, ("source_journal_coverage", "ticks_per_second", "previous_cutoff"))
    _fields(document["grid"], "observation grid", ObservationGrid._fields)
    split_start, split_stop = _pair(document["split_span"])
    receiver_details = {} if explain_receivers else None
    report = screen_regular_ledger_window(
        document["series_id"], ObservationGrid(**document["grid"]),
        source=tuple(map(_source, _array(document["source"]))),
        receivers=tuple(map(_receiver, _array(document["receivers"]))),
        receiver_roster_complete=document["receiver_roster_complete"],
        cutoff=document["cutoff"], split_start=split_start, split_stop=split_stop,
        source_journal_coverage=tuple(map(_pair, _array(document.get("source_journal_coverage", [])))),
        ticks_per_second=document.get("ticks_per_second", 1), previous_cutoff=document.get("previous_cutoff"),
        receiver_details=receiver_details,
    )
    paired = report.paired
    receipts = {} if paired is None else {
        key: {
            "captured": timing.deadline_timing.captured,
            "deadline_status": timing.deadline_timing.receipt,
            "first_bounds": timing.first_bounds,
            "first_copy": timing.first_copy,
        }
        for key, timing in paired.window.receipts.items()
    }
    output = {
        "timing_status": report.status,
        "first_receipt_status": report.first_receipt_status,
        "grid_compatible": report.grid_compatible,
        "slots": [slot._asdict() for slot in report.slots],
        "unattributed_receipt_ids": () if paired is None else paired.unattributed_receipt_ids,
        "receipts": receipts,
    }
    if receiver_details is not None:
        output["receiver_evidence"] = {
            "roster_complete": document["receiver_roster_complete"],
            "by_original": {
                original: {
                    receiver: {
                        "deadline_status": timing.deadline_timing.receipt,
                        "first_bounds": timing.first_bounds,
                        "first_copy_id": timing.first_copy_id,
                    }
                    for receiver, timing in paths.items()
                }
                for original, paths in receiver_details.items()
            },
        }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--explain-receivers", action="store_true", help="Include timing evidence for each receiver")
    args = parser.parse_args()
    try:
        document = json.load(sys.stdin, object_pairs_hook=_unique_keys, parse_constant=_invalid_constant)
        report = _screen(document, explain_receivers=args.explain_receivers)
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
