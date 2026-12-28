"""Screen one exact-outcome source manifest from JSON on standard input."""

import argparse
import json
import sys

from sara_engine.evaluation.calendar_slot_ceiling import ObservationGrid, ReceiptDelayEnvelope
from sara_engine.evaluation.history_credit_timing import regular_grid_timing
from sara_engine.evaluation.manifest_capacity_screen import (
    OutcomeSnapshot,
    OutcomeSnapshotBudget,
    PlacementCapacityScreen,
    ReceiptBatchSchedule,
    screen_manifest_capacity,
)
from sara_engine.evaluation.source_lineage import NativeSourceExtent


REQUIRED_FIELDS = {
    "development", "sealed", "historical", "fit_span", "confirmation_span", "catalogue_scope",
}
RECEIPT_BOUND_FIELDS = {
    "current_receipt_bounds", "history_receipt_bounds", "outcome_receipt_bounds",
    "current_batch_schedules", "outcome_batch_schedules",
    "shared_receipt_batch_schedules",
    "outcome_snapshot_budget",
    "outcome_snapshots",
}
OPTIONAL_FIELDS = {"ticks_per_second", "cutoff_grid", "observation_grids", "placement_change_bounds"} | RECEIPT_BOUND_FIELDS
EXTENT_FIELDS = {"entry_id", "deployment_id", "channel_id", "utc_span"}
BATCH_FIELDS = {"utc_span", "phase", "period", "minimum_completion_delay"}
BATCH_OPTIONAL_FIELDS = {"minimum_source_delay"}
SNAPSHOT_BUDGET_FIELDS = {"maximum_snapshots", "minimum_completion_delay"}
SNAPSHOT_FIELDS = {"snapshot_tick", "minimum_completion_delay"}


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON keys are not allowed")
        result[key] = value
    return result


def _array(value):
    if type(value) is not list:
        raise ValueError("Expected a JSON array")
    return value


def _interval(value):
    values = _array(value)
    if len(values) != 2 or any(type(tick) is not int for tick in values):
        raise ValueError("Expected a pair of exact integer ticks")
    return values[0], values[1]


def _inventory(records):
    for record in _array(records):
        if type(record) is not dict or record.keys() != EXTENT_FIELDS:
            raise ValueError("Expected entry_id, deployment_id, channel_id and utc_span on each extent")
        span = record["utc_span"]
        yield NativeSourceExtent(
            record["entry_id"], record["deployment_id"], record["channel_id"],
            None if span is None else _interval(span),
        )


def _receipt_bounds(records):
    for record in _array(records):
        if (type(record) is not dict or "utc_span" not in record
                or record.keys() - {"utc_span", "available_not_before", "minimum_delay"}):
            raise ValueError("Expected utc_span and optional timing fields on each receipt bound")
        yield ReceiptDelayEnvelope(
            *_interval(record["utc_span"]),
            record.get("available_not_before"),
            record.get("minimum_delay", 0),
        )


def _observation_grids(records):
    for record in _array(records):
        if type(record) is not dict or record.keys() != {"utc_span", "anchor", "period"}:
            raise ValueError("Expected utc_span, anchor and period for each observation grid")
        yield ObservationGrid(*_interval(record["utc_span"]), record["anchor"], record["period"])


def _batches(records):
    for record in _array(records):
        if type(record) is not dict or not BATCH_FIELDS <= record.keys() <= BATCH_FIELDS | BATCH_OPTIONAL_FIELDS:
            raise ValueError("Expected utc_span, phase, period, minimum_completion_delay and optional minimum_source_delay")
        yield ReceiptBatchSchedule(
            *_interval(record["utc_span"]),
            record["phase"],
            record["period"],
            record["minimum_completion_delay"],
            record.get("minimum_source_delay", 0),
        )


def _snapshot_budget(record):
    if type(record) is not dict or record.keys() != SNAPSHOT_BUDGET_FIELDS:
        raise ValueError("Expected maximum_snapshots and minimum_completion_delay in the snapshot budget")
    return OutcomeSnapshotBudget(record["maximum_snapshots"], record["minimum_completion_delay"])


def _snapshots(records):
    for record in _array(records):
        if type(record) is not dict or record.keys() != SNAPSHOT_FIELDS:
            raise ValueError("Expected snapshot_tick and minimum_completion_delay in each outcome snapshot")
        yield OutcomeSnapshot(record["snapshot_tick"], record["minimum_completion_delay"])


def _capacity_json(report):
    if report is None or report.gates is None:
        return None
    assert report.fit is not None and report.confirmation is not None
    return {
        "fit": report.fit._asdict(),
        "confirmation": report.confirmation._asdict(),
        "status": report.gates.status,
        "checks": [check._asdict() for check in report.gates.checks],
    }


def _evaluate(document, *, history_credit_timing=False, require_full_history=False):
    if type(document) is not dict or not REQUIRED_FIELDS <= document.keys() <= REQUIRED_FIELDS | OPTIONAL_FIELDS:
        raise ValueError("Expected the three inventories, both split spans and explicit catalogue scope")
    grid = document.get("cutoff_grid")
    snapshot_budget = (
        _snapshot_budget(document["outcome_snapshot_budget"]) if "outcome_snapshot_budget" in document else None
    )
    placement_change = (
        _interval(document["placement_change_bounds"]) if "placement_change_bounds" in document else None
    )
    report = screen_manifest_capacity(
        development=_inventory(document["development"]),
        sealed=_inventory(document["sealed"]),
        historical=_inventory(document["historical"]),
        fit_span=_interval(document["fit_span"]),
        confirmation_span=_interval(document["confirmation_span"]),
        catalogue_scope=tuple(_interval(span) for span in _array(document["catalogue_scope"])),
        ticks_per_second=document.get("ticks_per_second", 1),
        cutoff_grid=None if grid is None else _interval(grid),
        observation_grids=_observation_grids(document.get("observation_grids", [])),
        current_receipt_bounds=_receipt_bounds(document.get("current_receipt_bounds", [])),
        history_receipt_bounds=(
            _receipt_bounds(document["history_receipt_bounds"]) if "history_receipt_bounds" in document else None
        ),
        outcome_receipt_bounds=_receipt_bounds(document.get("outcome_receipt_bounds", [])),
        current_batch_schedules=_batches(document.get("current_batch_schedules", [])),
        outcome_batch_schedules=_batches(document.get("outcome_batch_schedules", [])),
        shared_receipt_batch_schedules=_batches(document.get("shared_receipt_batch_schedules", [])),
        placement_change_bounds=placement_change,
        outcome_snapshot_budget=snapshot_budget,
        outcome_snapshots=_snapshots(document["outcome_snapshots"]) if "outcome_snapshots" in document else None,
        require_full_history=require_full_history,
    )
    lineage = report.lineage
    capacity_key = (
        "receipt_bounded_capacity" if document.keys() & RECEIPT_BOUND_FIELDS
        else "immediate_receipt_capacity"
    )
    if isinstance(report, PlacementCapacityScreen):
        capacity_key = "single_placement_capacity"
        capacity = {
            "change_bounds": placement_change,
            "status": report.status,
            "before": _capacity_json(report.before),
            "after": _capacity_json(report.after),
        }
    else:
        capacity = _capacity_json(report)
    if require_full_history:
        capacity_key = "full_history_" + capacity_key
    result = {
        "lineage": {
            "status": lineage.status,
            "development_overlaps": [overlap._asdict() for overlap in lineage.development_overlaps],
            "sealed_overlaps": [overlap._asdict() for overlap in lineage.sealed_overlaps],
            "reused_deployments": lineage.reused_deployments,
            "unresolved_entries": lineage.unresolved_entries,
        },
        capacity_key: capacity,
    }
    if history_credit_timing:
        scale = document.get("ticks_per_second", 1)
        diagnostic = {"status": "unknown", "ticks_per_second": scale, "grids": []}
        if lineage.status != "clear_in_manifest":
            diagnostic["status"] = "lineage_hold"
        elif grid is not None or document.get("observation_grids"):
            periods = {item["period"] for item in document.get("observation_grids", [])}
            if grid is not None:
                periods.add(grid[1])
            diagnostic["status"] = "conditional_on_uninterrupted_grid"
            for period in sorted(periods):
                timing = regular_grid_timing(period, ticks_per_second=scale)
                diagnostic["grids"].append(dict(timing._asdict(), direct_all_eight=timing.direct_all_eight))
        result["history_credit_timing"] = diagnostic
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--history-credit-timing", action="store_true",
        help="Report conditional eight-event timing for each distinct native period.",
    )
    parser.add_argument(
        "--require-full-history", action="store_true",
        help="Bound cutoffs with eight possible consecutive observations on one documented native grid.",
    )
    args = parser.parse_args()
    try:
        document = json.load(sys.stdin, object_pairs_hook=_unique_keys)
        result = _evaluate(
            document, history_credit_timing=args.history_credit_timing, require_full_history=args.require_full_history,
        )
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
