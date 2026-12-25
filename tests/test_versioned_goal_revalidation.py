import json
import subprocess
import sys

from sara_engine.evaluation.versioned_goal_revalidation import replay_versioned_goals


# Literal preregistered outcomes in slot order A, B and C.
EXPECTED = [
    ["accept", "absent", "accept"],
    ["reject", "reject", "accept"],
    ["reject", "reject", "accept"],
    ["reject", "reject", "accept"],
    ["accept", "absent", "accept"],
    ["reject", "absent", "reject"],
    ["accept", "absent", "reject"],
    ["accept", "absent", "accept"],
    ["accept", "accept", "accept"],
    ["accept", "abstain", "accept"],
    ["accept", "reject", "accept"],
    ["accept", "accept", "accept"],
    ["accept", "accept", "abstain"],
    ["accept", "accept", "reject"],
    ["accept", "accept", "reject"],
    ["accept", "accept", "reject"],
]


def _statuses(verdicts):
    return [verdict["status"] for verdict in verdicts]


def test_full_and_differential_match_literal_statuses_and_scalar_reasons():
    replay = replay_versioned_goals(6)
    assert [_statuses(row) for row in replay["reference"]] == EXPECTED
    for role in ("full", "differential"):
        arm = replay["arms"][role]
        assert [list(point["verdicts"]) for point in arm["checkpoints"]] == replay["reference"]
        assert arm["summary"]["false_accepts"] == {}
        assert arm["summary"]["required_abstentions"] == 2
        assert arm["summary"]["excess_abstentions"] == 0
    reasons = replay["reference"]
    assert [v["reason"] for v in reasons[1][:2]] == ["shared_limit", "shared_limit"]
    assert [v["reason"] for v in reasons[5][::2]] == ["stale_goal", "stale_goal"]
    assert reasons[9][1]["reason"] == "missing_evidence"
    assert reasons[10][1]["reason"] == "stale_evidence"
    assert reasons[14][2]["reason"] == "local_invalid"


def test_local_validation_can_accept_incompatible_or_stale_proposals():
    local = replay_versioned_goals(6)["arms"]["local"]
    assert _statuses(local["checkpoints"][1]["verdicts"]) == ["accept"] * 3
    assert _statuses(local["checkpoints"][5]["verdicts"]) == ["accept", "absent", "accept"]
    assert local["summary"]["false_accepts"] == {
        "shared_limit": 6, "stale_goal": 3, "missing_evidence": 2, "stale_evidence": 2,
    }


def test_registered_budget_counts_fallback_and_skips_unrelated_events():
    arms = replay_versioned_goals(6)["arms"]
    full = arms["full"]["summary"]
    differential = arms["differential"]["summary"]
    assert (full["slots_checked"], full["pools_checked"], full["total_work"]) == (48, 32, 96)
    assert (differential["slots_checked"], differential["pools_checked"], differential["total_work"]) == (28, 17, 61)
    assert differential["full_fallbacks"] == 1
    points = arms["differential"]["checkpoints"]
    assert all(points[i]["work"] == 1 and points[i]["slots_checked"] == 0 for i in (2, 3))
    assert points[12]["full_fallback"]
    assert points[12]["slots_checked"] == 3


def test_insufficient_fallback_budget_invalidates_previous_acceptances():
    arms = replay_versioned_goals(4)["arms"]
    assert [arm["summary"]["excess_abstentions"] for arm in (arms["full"], arms["differential"])] == [41, 15]
    for role in ("full", "differential"):
        assert not arms[role]["summary"]["false_accepts"]
        assert arms[role]["summary"]["nonabstaining_mismatches"] == 0
    assert all(point["slots_checked"] == 0 for point in arms["full"]["checkpoints"])
    points = arms["differential"]["checkpoints"]
    assert _statuses(points[11]["verdicts"]) == ["accept"] * 3
    assert _statuses(points[12]["verdicts"]) == ["abstain"] * 3
    assert all(v["reason"] == "budget_exhausted" for v in points[12]["verdicts"])
    assert points[12]["full_fallback"] and points[12]["work"] == 1
    assert _statuses(points[13]["verdicts"]) == ["abstain", "abstain", "reject"]
    assert _statuses(points[15]["verdicts"]) == ["accept", "accept", "reject"]
    assert all(point["work"] <= 4 for arm in arms.values() for point in arm["checkpoints"])


def test_cli_reports_both_budgets_and_replays_exactly():
    args = [sys.executable, "-B", "-m", "sara_engine.evaluation.versioned_goal_revalidation"]
    first = subprocess.check_output(args)
    assert first == subprocess.check_output(args)
    report = json.loads(first)
    assert report["schema"] == "versioned-goal-revalidation-v1"
    assert [run["budget_per_event"] for run in report["replays"]] == [6, 4]
