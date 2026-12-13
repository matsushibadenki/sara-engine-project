from copy import deepcopy

import pytest

from sara_engine.learning.sleep_consolidation import (
    SleepConsolidationConfig,
    evaluate_sleep_consolidation,
)


def test_sleep_consolidation_observes_retention_noise_and_energy_budget():
    replay_events = [
        {
            "memory_id": "anchor",
            "baseline_retention": 0.76,
            "post_retention": 0.86,
            "baseline_noise": 0.25,
            "post_noise": 0.18,
            "health_before": 0.74,
            "health_after": 0.82,
            "multimodal_bundle_affinity": 1.0,
            "event_cost": 0.40,
            "latent_branch_count": 3,
            "selected_branch": "stable-branch",
        },
        {
            "memory_id": "handoff",
            "baseline_retention": 0.72,
            "post_retention": 0.80,
            "baseline_noise": 0.22,
            "post_noise": 0.17,
            "health_before": 0.72,
            "health_after": 0.79,
            "event_cost": 0.35,
            "latent_branch_count": 2,
            "selected_branch": "handoff-branch",
        },
    ]

    report = evaluate_sleep_consolidation(
        replay_events,
        SleepConsolidationConfig(event_budget=1.0),
    )

    assert report["observed_only"] is True
    assert report["event_budget_ok"] is True
    assert report["metrics"]["sleep_consolidation_retention_observed"] == 1.0
    assert report["metrics"]["latent_replay_noise_resilience_observed"] == 1.0
    assert report["metrics"]["sleep_consolidation_memory_health_observed"] == 1.0
    assert report["metrics"]["latent_replay_counterfactual_branch_observed"] == 1.0
    assert report["metrics"]["multimodal_bundle_sleep_observed"] == 1.0
    assert report["metrics"]["sleep_consolidation_energy_budget_observed"] == 1.0
    assert report["traces"][0]["retention_delta"] > 0.0
    assert report["traces"][0]["noise_delta"] < 0.0
    assert report["traces"][0]["multimodal_bundle_affinity"] == 1.0


def test_sleep_consolidation_reports_energy_budget_failure():
    replay_events = [
        {
            "memory_id": "anchor",
            "baseline_retention": 0.76,
            "post_retention": 0.84,
            "baseline_noise": 0.25,
            "post_noise": 0.18,
            "health_before": 0.74,
            "health_after": 0.80,
            "event_cost": 1.2,
            "latent_branch_count": 2,
            "selected_branch": "stable-branch",
        }
    ]

    report = evaluate_sleep_consolidation(
        replay_events,
        SleepConsolidationConfig(event_budget=1.0),
    )

    assert report["event_budget_ok"] is False
    assert report["metrics"]["sleep_consolidation_energy_budget_observed"] == 0.0


def test_paired_reset_recall_exposes_losses_even_when_replay_estimates_improve():
    events = [
        {
            "memory_id": memory_id,
            "baseline_retention": 0.75,
            "post_retention": 0.9,
            "reset_recall": {"probe_id": probe_id, "before": before, "after": after},
        }
        for memory_id, probe_id, before, after in (
            ("old", "common", True, True),
            ("old", "rare", True, False),
            ("new", "common", False, True),
            ("new", "rare", False, False),
        )
    ]
    original = deepcopy(events)
    report = evaluate_sleep_consolidation(iter(events))
    assert events == original
    assert report["reset_recall_counts"] == {
        "retained": 1, "lost": 1, "gained": 1, "missed": 1, "unavailable": 0,
    }
    assert [trace["reset_recall"]["outcome"] for trace in report["traces"]] == [
        "retained", "lost", "gained", "missed",
    ]
    for event in events:
        event.pop("reset_recall")
    legacy = evaluate_sleep_consolidation(events)
    assert legacy["metrics"] == report["metrics"]
    assert legacy["metrics"]["sleep_consolidation_retention_observed"] == 1.0
    assert legacy["reset_recall_counts"]["unavailable"] == len(events)


@pytest.mark.parametrize("pair", [
    True,
    {"before": True, "after": True},
    {"probe_id": " ", "before": True, "after": True},
    {"probe_id": "p", "after": False},
    {"probe_id": "p", "before": True},
    {"probe_id": "p", "before": 1, "after": False},
    {"probe_id": "p", "before": True, "after": "false"},
])
def test_invalid_reset_recall_is_rejected(pair):
    with pytest.raises(ValueError, match="reset_recall"):
        evaluate_sleep_consolidation([{"memory_id": "m", "reset_recall": pair}])


def test_reset_recall_needs_a_unique_pair_and_does_not_infer_missing_results():
    pair = {"probe_id": "p", "before": False, "after": True}
    with pytest.raises(ValueError, match="explicit"):
        evaluate_sleep_consolidation([{"reset_recall": pair}])
    event = {"id": "m", "reset_recall": pair}
    with pytest.raises(ValueError, match="duplicate"):
        evaluate_sleep_consolidation([event, {"memory_id": "m", "reset_recall": pair}])
    report = evaluate_sleep_consolidation([event, {"id": "n"}])
    assert report["traces"][1]["reset_recall"] is None
    assert report["reset_recall_counts"]["unavailable"] == 1
    assert report["reset_recall_counts"]["gained"] == 1
    assert sum(evaluate_sleep_consolidation([])["reset_recall_counts"].values()) == 0
