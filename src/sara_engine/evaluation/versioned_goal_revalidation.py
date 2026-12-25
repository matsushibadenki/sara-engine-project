"""Replay the registered synthetic goal history without executing proposals."""

import json
from dataclasses import asdict, dataclass, replace
from typing import Literal

from sara_engine.reasoning.sparse_plan_trace import verify_sparse_plan_trace


POOLS = ((0, 1), (2,))
SLOT_POOL = (0, 0, 1)
ALL_POOLS = (0, 1)
SLOT_COUNT = len(SLOT_POOL)


@dataclass(frozen=True)
class Goal:
    revision: int
    limits: tuple[int, int]


@dataclass(frozen=True)
class Proposal:
    goal_revision: int
    evidence_revision: int
    slots: int
    ready: bool = True


@dataclass(frozen=True)
class Snapshot:
    goal: Goal
    proposals: tuple[Proposal | None, ...]
    evidence: tuple[int | None, ...]


@dataclass(frozen=True)
class ProposalChange:
    slot: int
    proposal: Proposal | None


@dataclass(frozen=True)
class EvidenceChange:
    slot: int
    revision: int | None
    coverage_known: bool = True


@dataclass(frozen=True)
class GoalChange:
    goal: Goal
    authorized: bool


@dataclass(frozen=True)
class Verdict:
    status: Literal["accept", "reject", "abstain", "absent"]
    reason: str


@dataclass(frozen=True)
class Checkpoint:
    verdicts: tuple[Verdict, ...]
    slots_checked: int
    pools_checked: int
    work: int
    full_fallback: bool = False


ACCEPT = Verdict("accept", "eligible")
ABSENT = Verdict("absent", "no_proposal")
LOCAL_INVALID = Verdict("reject", "local_invalid")
STALE_GOAL = Verdict("reject", "stale_goal")
MISSING_EVIDENCE = Verdict("abstain", "missing_evidence")
STALE_EVIDENCE = Verdict("reject", "stale_evidence")
SHARED_LIMIT = Verdict("reject", "shared_limit")
BUDGET = Verdict("abstain", "budget_exhausted")


def _history():
    snapshot = Snapshot(Goal(1, (6, 4)), (Proposal(1, 1, 4), None, Proposal(1, 1, 2)), (1, 1, 1, 1))
    revision = Goal(2, (8, 4))
    events = (
        ProposalChange(1, Proposal(1, 1, 4)),
        EvidenceChange(3, 2),
        GoalChange(revision, authorized=False),
        ProposalChange(1, None),
        GoalChange(revision, authorized=True),
        ProposalChange(0, Proposal(2, 1, 4)),
        ProposalChange(2, Proposal(2, 1, 2)),
        ProposalChange(1, Proposal(2, 1, 4)),
        EvidenceChange(1, None),
        EvidenceChange(1, 2),
        ProposalChange(1, Proposal(2, 2, 4)),
        EvidenceChange(2, None, coverage_known=False),
        EvidenceChange(2, 2),
        ProposalChange(2, Proposal(2, 2, 2, ready=False)),
        ProposalChange(1, Proposal(2, 2, 3)),
    )
    yield snapshot, ALL_POOLS, False
    for event in events:
        match event:
            case ProposalChange(slot, proposal):
                proposals = list(snapshot.proposals)
                proposals[slot] = proposal
                snapshot = replace(snapshot, proposals=tuple(proposals))
                affected = (SLOT_POOL[slot],)
                fallback = False
            case EvidenceChange(slot, revision, coverage_known):
                evidence = list(snapshot.evidence)
                evidence[slot] = revision
                snapshot = replace(snapshot, evidence=tuple(evidence))
                fallback = not coverage_known
                if fallback:
                    affected = ALL_POOLS
                else:
                    affected = (SLOT_POOL[slot],) if slot < len(SLOT_POOL) else ()
            case GoalChange(goal, authorized):
                affected = ()
                fallback = False
                if authorized:
                    snapshot = replace(snapshot, goal=goal)
                    affected = ALL_POOLS
        yield snapshot, affected, fallback


def _local(proposal: Proposal | None) -> Verdict:
    if proposal is None:
        return ABSENT
    if not 1 <= proposal.slots <= 4:
        return LOCAL_INVALID
    trace = verify_sparse_plan_trace({
        "case_id": "synthetic-reserve",
        "initial_state": ["ready"] if proposal.ready else [],
        "actions": {"reserve": {"pre": ["ready"], "add": ["reserved"]}},
        "plan": ["reserve"],
        "goal": ["reserved"],
    })
    return ACCEPT if trace.valid else LOCAL_INVALID


def _eligible(snapshot: Snapshot, slot: int) -> Verdict:
    proposal = snapshot.proposals[slot]
    local = _local(proposal)
    if proposal is None or local != ACCEPT:
        return local
    if proposal.goal_revision != snapshot.goal.revision:
        return STALE_GOAL
    revision = snapshot.evidence[slot]
    if revision is None:
        return MISSING_EVIDENCE
    return ACCEPT if revision == proposal.evidence_revision else STALE_EVIDENCE


def _check_pools(
    snapshot: Snapshot,
    previous: tuple[Verdict, ...],
    pools: tuple[int, ...],
    budget: int,
    fallback: bool = False,
) -> Checkpoint:
    slots = tuple(slot for pool in pools for slot in POOLS[pool])
    work = 1 + len(slots) + len(pools)
    verdicts = list(previous)
    if work > budget:
        for slot in slots:
            verdicts[slot] = ABSENT if snapshot.proposals[slot] is None else BUDGET
        return Checkpoint(tuple(verdicts), 0, 0, 1, fallback)

    for pool in pools:
        eligible_slots = []
        slots_requested = 0
        for slot in POOLS[pool]:
            verdict = _eligible(snapshot, slot)
            verdicts[slot] = verdict
            if verdict == ACCEPT:
                proposal = snapshot.proposals[slot]
                assert proposal is not None
                eligible_slots.append(slot)
                slots_requested += proposal.slots
        if slots_requested > snapshot.goal.limits[pool]:
            for slot in eligible_slots:
                verdicts[slot] = SHARED_LIMIT
    return Checkpoint(tuple(verdicts), len(slots), len(pools), work, fallback)


def _scalar_reference(snapshot: Snapshot) -> tuple[Verdict, ...]:
    """Compute the fixture rule independently of the plan verifier and cache."""
    decisions = []
    requests = [0, 0, 0]
    for position, proposal in enumerate(snapshot.proposals):
        if proposal is None:
            decisions.append(ABSENT)
        elif not proposal.ready or proposal.slots not in (1, 2, 3, 4):
            decisions.append(LOCAL_INVALID)
        elif snapshot.goal.revision != proposal.goal_revision:
            decisions.append(STALE_GOAL)
        elif snapshot.evidence[position] is None:
            decisions.append(MISSING_EVIDENCE)
        elif snapshot.evidence[position] != proposal.evidence_revision:
            decisions.append(STALE_EVIDENCE)
        else:
            decisions.append(ACCEPT)
            requests[position] = proposal.slots
    if requests[0] + requests[1] > snapshot.goal.limits[0]:
        for position in (0, 1):
            if requests[position]:
                decisions[position] = SHARED_LIMIT
    if requests[2] > snapshot.goal.limits[1]:
        decisions[2] = SHARED_LIMIT
    return tuple(decisions)


def _measure(checkpoints: list[Checkpoint], references: list[tuple[Verdict, ...]]) -> dict:
    reasons: dict[str, int] = {}
    required_abstentions = 0
    excess_abstentions = 0
    mismatches = 0
    nonabstaining_mismatches = 0
    for checkpoint, reference in zip(checkpoints, references):
        for actual, expected in zip(checkpoint.verdicts, reference):
            if actual.status == "accept" and expected.status != "accept":
                reasons[expected.reason] = reasons.get(expected.reason, 0) + 1
            if actual.status == "abstain":
                if expected.status == "abstain":
                    required_abstentions += 1
                else:
                    excess_abstentions += 1
            if actual != expected:
                mismatches += 1
                if actual.status != "abstain":
                    nonabstaining_mismatches += 1
    return {
        "false_accepts": reasons,
        "required_abstentions": required_abstentions,
        "excess_abstentions": excess_abstentions,
        "reference_mismatches": mismatches,
        "nonabstaining_mismatches": nonabstaining_mismatches,
        "slots_checked": sum(point.slots_checked for point in checkpoints),
        "pools_checked": sum(point.pools_checked for point in checkpoints),
        "full_fallbacks": sum(point.full_fallback for point in checkpoints),
        "total_work": sum(point.work for point in checkpoints),
    }


def replay_versioned_goals(budget: int) -> dict:
    """Return policy traces and the independent reference for the fixed history."""
    if type(budget) is not int or budget not in (4, 6):
        raise ValueError("Expected one of the two registered work budgets")
    checkpoints: dict[str, list[Checkpoint]] = {"local": [], "full": [], "differential": []}
    references = []
    empty = (ABSENT,) * SLOT_COUNT
    cached = empty
    for snapshot, affected, fallback in _history():
        local = tuple(_local(proposal) for proposal in snapshot.proposals)
        checkpoints["local"].append(Checkpoint(local, SLOT_COUNT, 0, 1 + SLOT_COUNT))
        checkpoints["full"].append(_check_pools(snapshot, empty, ALL_POOLS, budget))
        differential = _check_pools(snapshot, cached, affected, budget, fallback)
        checkpoints["differential"].append(differential)
        cached = differential.verdicts
        references.append(_scalar_reference(snapshot))
    return {
        "budget_per_event": budget,
        "reference": [[asdict(verdict) for verdict in row] for row in references],
        "arms": {
            role: {
                "summary": _measure(points, references),
                "checkpoints": [asdict(point) for point in points],
            }
            for role, points in checkpoints.items()
        },
    }


def main() -> None:
    report = {"schema": "versioned-goal-revalidation-v1", "replays": [replay_versioned_goals(n) for n in (6, 4)]}
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
