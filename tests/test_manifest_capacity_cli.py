import json
import subprocess
import sys

import pytest


@pytest.fixture
def manifest():
    return {
        "development": [{
            "entry_id": "candidate",
            "deployment_id": "deployment",
            "channel_id": "channel",
            "utc_span": [0, 1202],
        }],
        "sealed": [],
        "historical": [],
        "fit_span": [0, 601],
        "confirmation_span": [601, 1202],
        "catalogue_scope": [[0, 1202]],
    }


def _run(document, *args):
    return subprocess.run(
        [sys.executable, "-B", "-m", "scripts.eval.manifest_capacity_screen", *args],
        input=document, text=True, capture_output=True, check=False,
    )


@pytest.mark.parametrize("case", ["missing", "global", "dated", "hold"])
def test_history_credit_diagnostic_preserves_capacity_and_lineage(manifest, case):
    if case == "global":
        manifest["cutoff_grid"] = [0, 60]
    if case == "dated":
        manifest["observation_grids"] = [
            {"utc_span": [0, 601], "anchor": 0, "period": 60},
            {"utc_span": [601, 1202], "anchor": 0, "period": 40},
        ]
    if case == "hold":
        manifest["development"][0]["deployment_id"] = None
        manifest["cutoff_grid"] = [0, 30]
    document = json.dumps(manifest)
    result = _run(document, "--history-credit-timing")
    assert result.returncode == 0, result.stderr
    output = json.loads(result.stdout)
    timing = output.pop("history_credit_timing")
    assert output == json.loads(_run(document).stdout)
    if case in ("hold", "missing"):
        assert timing["status"] == ("lineage_hold" if case == "hold" else "unknown")
        assert timing["grids"] == []
    else:
        assert timing["status"] == "conditional_on_uninterrupted_grid"
        assert not any(grid["direct_all_eight"] for grid in timing["grids"])
        assert timing["grids"][-1]["credit_positions"] == list(range(2, 8))
        if case == "dated":
            assert timing["grids"][0]["exact_outcome_on_grid"] is False


def test_cli_reports_limited_capacity_and_fixed_gates(manifest):
    result = _run(json.dumps(manifest))
    assert result.returncode == 0
    assert result.stderr == ""
    report = json.loads(result.stdout)
    assert report["lineage"]["status"] == "clear_in_manifest"
    capacity = report["immediate_receipt_capacity"]
    assert capacity["fit"] == capacity["confirmation"] == {"cutoffs": 1, "utc_days": 1}
    assert capacity["status"] == "excluded"
    assert {"condition": "development_arrivals", "ceiling": 2, "minimum": 70_212} in capacity["checks"]


def test_cli_full_history_keeps_default_pair_screen_and_rejects_credit_age_violation(manifest):
    manifest["cutoff_grid"] = [0, 60]
    document = json.dumps(manifest)
    pairs = json.loads(_run(document).stdout)
    assert pairs["immediate_receipt_capacity"]["fit"] == {"cutoffs": 1, "utc_days": 1}
    run = _run(document, "--require-full-history", "--history-credit-timing")
    assert run.returncode == 0, run.stderr
    report = json.loads(run.stdout)
    assert report["history_credit_timing"]["grids"][0]["direct_all_eight"] is False
    assert report["full_history_immediate_receipt_capacity"]["fit"] == {"cutoffs": 0, "utc_days": 0}
    assert "immediate_receipt_capacity" not in report


def test_cli_full_history_requires_grid_evidence_in_both_splits(manifest):
    manifest["observation_grids"] = [{"utc_span": [0, 601], "anchor": 0, "period": 30}]
    run = _run(json.dumps(manifest), "--require-full-history")
    assert run.returncode == 2
    assert "requires observation grids covering both development splits" in run.stderr
    assert not run.stdout


def test_cli_history_receipt_bounds_require_full_history_and_report_the_bounded_result(manifest):
    manifest["cutoff_grid"] = [0, 30]
    manifest["development"][0]["utc_span"] = [0, 1622]
    manifest["fit_span"] = [0, 811]
    manifest["confirmation_span"] = [811, 1622]
    manifest["catalogue_scope"] = [[0, 1622]]
    manifest["history_receipt_bounds"] = [{"utc_span": [180, 181], "minimum_delay": 31}]
    document = json.dumps(manifest)

    run = _run(document)
    assert run.returncode == 2
    assert "History receipt bounds require full-history capacity" in run.stderr
    assert not run.stdout

    run = _run(document, "--require-full-history")
    assert run.returncode == 0, run.stderr
    assert json.loads(run.stdout)["full_history_receipt_bounded_capacity"]["fit"] == {"cutoffs": 0, "utc_days": 0}


@pytest.mark.parametrize(("period", "fit_cutoffs"), [(600, 1), (601, 0), (86_400, 0)])
def test_cli_matches_shared_batches_to_the_inclusive_expiry(manifest, period, fit_cutoffs):
    manifest["shared_receipt_batch_schedules"] = [
        {"utc_span": [0, 1202], "phase": None, "period": period, "minimum_completion_delay": 0},
    ]
    result = _run(json.dumps(manifest))
    assert result.returncode == 0, result.stderr
    capacity = json.loads(result.stdout)["receipt_bounded_capacity"]
    assert capacity["fit"] == {"cutoffs": fit_cutoffs, "utc_days": fit_cutoffs}
    assert capacity["confirmation"] == capacity["fit"]


def test_cli_pairs_exact_outcome_across_a_cadence_change(manifest):
    manifest["development"][0]["utc_span"] = [0, 3600]
    manifest["fit_span"] = [0, 1800]
    manifest["confirmation_span"] = [1800, 3600]
    manifest["catalogue_scope"] = [[0, 3600]]
    manifest["observation_grids"] = [
        {"utc_span": [650, 3600], "anchor": 0, "period": 900},
        {"utc_span": [0, 650], "anchor": 0, "period": 300},
    ]
    result = _run(json.dumps(manifest))
    assert result.returncode == 0, result.stderr
    capacity = json.loads(result.stdout)["immediate_receipt_capacity"]
    # The cutoff at 600 still pairs with the new schedule's outcome at 900.
    assert capacity["fit"] == {"cutoffs": 3, "utc_days": 1}
    assert capacity["confirmation"] == {"cutoffs": 0, "utc_days": 0}

    manifest["outcome_receipt_bounds"] = [{"utc_span": [900, 901], "minimum_delay": 301}]
    result = _run(json.dumps(manifest))
    assert result.returncode == 0, result.stderr
    capacity = json.loads(result.stdout)["receipt_bounded_capacity"]
    assert capacity["fit"] == {"cutoffs": 2, "utc_days": 1}


@pytest.mark.parametrize(("grids", "global_grid", "reason"), [
    ([{"utc_span": [0, 602], "anchor": 0, "period": 60},
      {"utc_span": [601, 1202], "anchor": 0, "period": 300}], None, "disjoint"),
    ([{"utc_span": [1201, 1203], "anchor": 0, "period": 900}], None, "development"),
    ([{"utc_span": [0, 601], "anchor": False, "period": 60}], None, "integer"),
    ([{"utc_span": [0, 601], "anchor": 0, "period": 0}], None, "integer"),
    ([{"utc_span": [0, 601], "anchor": 0, "period": 60}], [0, 60], "either"),
])
def test_cli_rejects_invalid_dated_observation_grids(manifest, grids, global_grid, reason):
    manifest["observation_grids"] = grids
    if global_grid is not None:
        manifest["cutoff_grid"] = global_grid
    result = _run(json.dumps(manifest))
    assert result.returncode == 2
    assert reason in result.stderr
    assert result.stdout == ""


@pytest.mark.parametrize("case", ["alias", "seal", "unknown"])
def test_cli_reports_lineage_holds_without_numeric_capacity(manifest, case):
    candidate = manifest["development"][0]
    if case == "alias":
        manifest["development"].append(dict(candidate, entry_id="mirror", utc_span=[0, 300]))
    elif case == "seal":
        manifest["sealed"].append(dict(candidate, entry_id="seal", channel_id=None, utc_span=[1201, 1300]))
    else:
        candidate["deployment_id"] = None
    result = _run(json.dumps(manifest))
    assert result.returncode == 0
    report = json.loads(result.stdout)
    assert report["immediate_receipt_capacity"] is None
    details = report["lineage"]
    if case == "alias":
        assert details["development_overlaps"] == [{
            "development_entry": "candidate", "other_entry": "mirror", "utc_span": [0, 300],
        }]
    elif case == "seal":
        assert details["sealed_overlaps"] == [{
            "development_entry": "candidate", "other_entry": "seal", "utc_span": [1201, 1202],
        }]
    else:
        assert details["status"] == "unresolved"
        assert details["unresolved_entries"] == ["candidate"]


def test_cli_rejects_a_split_that_counts_a_sealed_gap(manifest):
    candidate = manifest["development"][0]
    candidate["utc_span"] = [0, 1]
    manifest["catalogue_scope"] = []
    manifest["sealed"] = [dict(candidate, entry_id="holdout", utc_span=[300, 301])]
    result = _run(json.dumps(manifest))
    assert result.returncode == 2
    assert "holdout" in result.stderr
    assert result.stdout == ""


def test_cli_reports_receipt_bounded_capacity(manifest):
    manifest["current_receipt_bounds"] = [{"utc_span": [601, 1202], "minimum_delay": 1}]
    manifest["outcome_receipt_bounds"] = [{"utc_span": [0, 601], "available_not_before": 600}]
    result = _run(json.dumps(manifest))
    assert result.returncode == 0
    report = json.loads(result.stdout)
    assert "immediate_receipt_capacity" not in report
    capacity = report["receipt_bounded_capacity"]
    assert capacity["fit"] == {"cutoffs": 1, "utc_days": 1}
    assert capacity["confirmation"] == {"cutoffs": 0, "utc_days": 0}
    assert capacity["status"] == "excluded"


def test_cli_applies_one_snapshot_budget_across_splits(manifest):
    manifest["outcome_snapshot_budget"] = {"maximum_snapshots": 1, "minimum_completion_delay": 300}
    result = _run(json.dumps(manifest))
    assert result.returncode == 0
    report = json.loads(result.stdout)
    capacity = report["receipt_bounded_capacity"]
    assert capacity["fit"] == capacity["confirmation"] == {"cutoffs": 1, "utc_days": 1}
    assert {"condition": "development_arrivals", "ceiling": 1, "minimum": 70_212} in capacity["checks"]


@pytest.mark.parametrize("budget", [
    None, {}, {"maximum_snapshots": True, "minimum_completion_delay": 0},
    {"maximum_snapshots": 1, "minimum_completion_delay": -1},
])
def test_cli_rejects_invalid_snapshot_budget(manifest, budget):
    manifest["outcome_snapshot_budget"] = budget
    result = _run(json.dumps(manifest))
    assert result.returncode == 2
    assert "snapshot budget" in result.stderr
    assert result.stdout == ""


def test_cli_empty_outcome_snapshot_inventory_rules_out_outcomes(manifest):
    manifest["outcome_snapshots"] = []
    result = _run(json.dumps(manifest))
    assert result.returncode == 0
    capacity = json.loads(result.stdout)["receipt_bounded_capacity"]
    assert capacity["fit"] == capacity["confirmation"] == {"cutoffs": 0, "utc_days": 0}


@pytest.mark.parametrize("snapshot", [
    {"snapshot_tick": 650, "minimum_completion_delay": 0},
    {"snapshot_tick": True, "minimum_completion_delay": 0},
    {"snapshot_tick": 600, "minimum_completion_delay": -1},
])
def test_cli_rejects_invalid_or_sealed_outcome_snapshots(manifest, snapshot):
    manifest["development"][0]["utc_span"] = [0, 601]
    manifest["confirmation_span"] = [700, 1301]
    manifest["catalogue_scope"] = []
    manifest["sealed"] = [dict(manifest["development"][0], entry_id="test", utc_span=[601, 700])]
    manifest["outcome_snapshots"] = [snapshot]
    result = _run(json.dumps(manifest))
    assert result.returncode == 2
    assert "outcome snapshot" in result.stderr
    assert result.stdout == ""


def test_cli_rejects_malformed_receipt_bound(manifest):
    manifest["outcome_receipt_bounds"] = [{"utc_span": [0, 601], "unexpected": 10}]
    result = _run(json.dumps(manifest))
    assert result.returncode == 2
    assert "receipt bound" in result.stderr
    assert result.stdout == ""


def test_cli_periodic_batches_use_original_outcome_tag_and_inclusive_deadline(manifest):
    manifest["outcome_batch_schedules"] = [
        {"utc_span": [300, 301], "phase": 600, "period": 1200, "minimum_completion_delay": 0},
        {"utc_span": [901, 902], "phase": 1201, "period": 1200, "minimum_completion_delay": 1},
    ]
    result = _run(json.dumps(manifest))
    assert result.returncode == 0
    capacity = json.loads(result.stdout)["receipt_bounded_capacity"]
    assert capacity["fit"] == {"cutoffs": 1, "utc_days": 1}
    assert capacity["confirmation"] == {"cutoffs": 0, "utc_days": 0}


@pytest.mark.parametrize("phase", [350, None])
def test_cli_requires_source_readiness_at_snapshot_and_completion_at_expiry(manifest, phase):
    manifest["outcome_batch_schedules"] = [
        {"utc_span": [300, 301], "phase": phase, "period": 900,
         "minimum_completion_delay": 250, "minimum_source_delay": 50},
        {"utc_span": [901, 902], "phase": 951 if phase is not None else None, "period": 900,
         "minimum_completion_delay": 250, "minimum_source_delay": 51},
    ]
    result = _run(json.dumps(manifest))
    assert result.returncode == 0, result.stderr
    capacity = json.loads(result.stdout)["receipt_bounded_capacity"]
    assert capacity["fit"] == {"cutoffs": 1, "utc_days": 1}
    assert capacity["confirmation"] == {"cutoffs": 0, "utc_days": 0}


def test_cli_source_and_transfer_delays_remove_different_snapshot_endpoints(manifest):
    manifest["outcome_batch_schedules"] = [
        {"utc_span": [300, 301], "phase": 300, "period": 900,
         "minimum_completion_delay": 1},
        {"utc_span": [901, 902], "phase": 1201, "period": 900,
         "minimum_completion_delay": 1},
    ]
    for delay_field, counts in (("minimum_completion_delay", (1, 0)), ("minimum_source_delay", (0, 1))):
        for schedule in manifest["outcome_batch_schedules"]:
            schedule.update(minimum_completion_delay=0, minimum_source_delay=0)
            schedule[delay_field] = 1
        result = _run(json.dumps(manifest))
        assert result.returncode == 0, result.stderr
        capacity = json.loads(result.stdout)["receipt_bounded_capacity"]
        assert (capacity["fit"]["cutoffs"], capacity["confirmation"]["cutoffs"]) == counts


@pytest.mark.parametrize("source_delay", [True, None, -1, 0.5])
def test_cli_rejects_invalid_snapshot_source_delay(manifest, source_delay):
    manifest["outcome_batch_schedules"] = [
        {"utc_span": [300, 301], "phase": 350, "period": 900,
         "minimum_completion_delay": 0, "minimum_source_delay": source_delay},
    ]
    result = _run(json.dumps(manifest))
    assert result.returncode == 2
    assert "batch source delay" in result.stderr
    assert result.stdout == ""


def test_cli_current_batch_keeps_only_receipts_available_at_original_cutoff(manifest):
    manifest["current_batch_schedules"] = [
        {"utc_span": [0, 601], "phase": 0, "period": 900, "minimum_completion_delay": 0},
        {"utc_span": [601, 1202], "phase": 601, "period": 900, "minimum_completion_delay": 1},
    ]
    result = _run(json.dumps(manifest))
    assert result.returncode == 0
    report = json.loads(result.stdout)
    assert "immediate_receipt_capacity" not in report
    capacity = report["receipt_bounded_capacity"]
    assert capacity["fit"] == {"cutoffs": 1, "utc_days": 1}
    assert capacity["confirmation"] == {"cutoffs": 0, "utc_days": 0}


@pytest.mark.parametrize("role", ["current", "outcome"])
@pytest.mark.parametrize("phase", [None, 0])
def test_cli_rejects_batch_schedule_spanning_a_sealed_gap(manifest, role, phase):
    manifest["development"][0]["utc_span"] = [0, 601]
    manifest["confirmation_span"] = [700, 1301]
    manifest["catalogue_scope"] = []
    manifest["sealed"] = [dict(manifest["development"][0], entry_id="test", utc_span=[601, 700])]
    manifest[f"{role}_batch_schedules"] = [
        {"utc_span": [300, 1000], "phase": phase, "period": 900, "minimum_completion_delay": 1},
    ]
    result = _run(json.dumps(manifest))
    assert result.returncode == 2
    assert f"{role} batch spans inside the registered development" in result.stderr
    assert result.stdout == ""


def test_cli_uses_batch_count_when_phase_is_null(manifest):
    manifest["fit_span"] = [0, 1501]
    manifest["confirmation_span"] = [1501, 3002]
    manifest["development"][0]["utc_span"] = [0, 3002]
    manifest["catalogue_scope"] = [[0, 3002]]
    manifest["cutoff_grid"] = [0, 300]
    manifest["current_batch_schedules"] = [
        {"utc_span": [0, 1501], "phase": None, "period": 900, "minimum_completion_delay": 0},
    ]
    result = _run(json.dumps(manifest))
    assert result.returncode == 0
    report = json.loads(result.stdout)["receipt_bounded_capacity"]
    assert report["fit"] == {"cutoffs": 2, "utc_days": 1}
    assert report["confirmation"] == {"cutoffs": 3, "utc_days": 1}


def test_cli_reports_only_separate_placement_capacities(manifest):
    manifest["placement_change_bounds"] = [601, 601]
    report = _run(json.dumps(manifest))
    assert report.returncode == 0
    output = json.loads(report.stdout)
    assert set(output) == {"lineage", "single_placement_capacity"}
    capacity = output["single_placement_capacity"]
    assert capacity["change_bounds"] == [601, 601]
    assert capacity["status"] == "excluded"
    assert capacity["before"]["fit"] == capacity["after"]["confirmation"] == {"cutoffs": 1, "utc_days": 1}
    assert capacity["before"]["confirmation"] == capacity["after"]["fit"] == {"cutoffs": 0, "utc_days": 0}


@pytest.mark.parametrize("bounds", [[602, 601], [-1, 601], [0, 1203], [False, 601], None])
def test_cli_rejects_invalid_placement_change_bounds(manifest, bounds):
    manifest["placement_change_bounds"] = bounds
    result = _run(json.dumps(manifest))
    assert result.returncode == 2
    assert result.stdout == ""


@pytest.mark.parametrize("case", ["json", "duplicate", "scope", "boolean", "inventory"])
def test_cli_rejects_malformed_metadata(manifest, case):
    if case == "json":
        data = "{"
    elif case == "duplicate":
        data = '{"historical":[],' + json.dumps(manifest)[1:]
    elif case == "scope":
        del manifest["catalogue_scope"]
        data = json.dumps(manifest)
    elif case == "boolean":
        manifest["fit_span"][0] = False
        data = json.dumps(manifest)
    else:
        manifest["development"] = ["unexpected"]
        data = json.dumps(manifest)
    result = _run(data)
    assert result.returncode == 2
    assert "error:" in result.stderr
    assert result.stdout == ""
