from __future__ import annotations

from dataclasses import replace

import pytest

from sara_engine.multimodal.relation_hypothesis import (
    BoundedCrossModalHypothesisLedger,
)
from sara_engine.multimodal.structural_verification import (
    ModalityEvidence,
    MultimodalStructuralVerifier,
)
from sara_engine.risa.adapters import observation_from_cross_modal_hypothesis


EXPECTED = ("audio", "vision")


def _evidence(source: str, *, contradiction: bool = False, claim: str = "impact"):
    return (
        ModalityEvidence(
            "vision", "contact_motion", 10.0, f"{source}:vision", claim_key=claim
        ),
        ModalityEvidence(
            "audio",
            "impact_sound" if not contradiction else "silence",
            18.0,
            f"{source}:audio",
            claim_key=claim if not contradiction else f"no-{claim}",
        ),
    )


def _observe(
    ledger, source, revision="v1", *, contradiction=False, evidence=None, expected=EXPECTED
):
    if evidence is None:
        evidence = _evidence(source, contradiction=contradiction)
    decision = MultimodalStructuralVerifier().verify(
        evidence, expected_modalities=expected
    )
    return ledger.observe(
        claim_key="impact",
        decision=decision,
        evidence=evidence,
        expected_modalities=expected,
        observation_source_id=source,
        source_revision=revision,
    )


def test_cross_modal_hypothesis_requires_repeated_independent_sources():
    ledger = BoundedCrossModalHypothesisLedger()

    first = _observe(ledger, "session-a")
    same_source_revision = _observe(ledger, "session-a", revision="v2")
    second_source = _observe(ledger, "session-b")

    assert first.hypothesis is not None
    assert first.hypothesis.state == "provisional_hypothesis"
    assert same_source_revision.hypothesis is not None
    assert same_source_revision.hypothesis.distinct_source_count == 1
    assert same_source_revision.hypothesis.eligible_for_review is False
    assert second_source.hypothesis is not None
    assert second_source.hypothesis.state == "eligible_for_review"
    assert second_source.hypothesis.distinct_source_count == 2
    assert second_source.hypothesis.durable_mutation_allowed is False


@pytest.mark.parametrize("extra_reference", [False, True])
def test_shared_origin_cannot_supply_two_modalities(extra_reference):
    ledger = BoundedCrossModalHypothesisLedger()
    vision, audio = _evidence("session-a")
    evidence = (vision, replace(audio, source_ref=vision.source_ref))
    if extra_reference:
        evidence += (audio,)

    result = _observe(ledger, "session-a", evidence=evidence)

    assert result.reason == "shared_source_ref_across_modalities"
    assert not result.accepted
    assert ledger.get("impact") is None


@pytest.mark.parametrize(
    "case", ["single", "unlabelled", "blank_ref", "blank_modality", "padded_ref"]
)
def test_cross_modal_support_needs_two_labelled_views_with_sources(case):
    ledger = BoundedCrossModalHypothesisLedger()
    vision, audio = _evidence("session-a")
    evidence, expected = {
        "single": ((vision,), ("vision",)),
        "unlabelled": ((vision, replace(audio, label="")), EXPECTED),
        "blank_ref": ((vision, replace(audio, source_ref="  ")), EXPECTED),
        "blank_modality": ((vision, replace(audio, modality=" ")), ("vision", " ")),
        "padded_ref": ((vision, replace(audio, source_ref=vision.source_ref + " ")), EXPECTED),
    }[case]
    result = _observe(ledger, "session-a", evidence=evidence, expected=expected)
    assert result.reason == "incomplete_cross_modal_support"
    assert not result.accepted
    assert ledger.get("impact") is None


@pytest.mark.parametrize("partial", [False, True])
def test_revision_cannot_inflate_support_or_use_the_last_slot(partial):
    ledger = BoundedCrossModalHypothesisLedger(
        min_verified_observations=3, min_distinct_sources=2, max_observations_per_hypothesis=3
    )
    _observe(ledger, "session-a")
    before = _observe(ledger, "session-b").hypothesis
    vision, audio = _evidence("session-a")
    if partial:
        audio = replace(audio, source_ref="another-audio")
    revised = _observe(ledger, "session-a", "v2", evidence=(vision, audio))
    assert revised.reason == "source_ref_reuse_within_observation_source"
    assert not revised.accepted
    assert revised.hypothesis == before == ledger.get("impact")
    assert before.support_count == 2
    assert not before.eligible_for_review

    third = _observe(ledger, "session-c")
    assert third.accepted
    assert third.hypothesis.support_count == 3
    assert third.hypothesis.eligible_for_review


def test_disjoint_observations_from_one_session_still_count_as_one_source():
    ledger = BoundedCrossModalHypothesisLedger()
    _observe(ledger, "session-a", evidence=_evidence("event-1"))
    result = _observe(ledger, "session-a", evidence=_evidence("event-2"))
    assert result.accepted
    assert result.hypothesis.support_count == 2
    assert result.hypothesis.distinct_source_count == 1
    assert not result.hypothesis.eligible_for_review


def test_reused_reference_does_not_hide_a_contradiction():
    ledger = BoundedCrossModalHypothesisLedger()
    _observe(ledger, "session-a")
    result = _observe(ledger, "session-a", "v2", contradiction=True)
    assert result.accepted
    assert result.hypothesis.frozen
    assert result.hypothesis.support_count == 1


def test_cross_modal_hypothesis_rejects_duplicates_and_stale_receipts():
    ledger = BoundedCrossModalHypothesisLedger()
    accepted = _observe(ledger, "session-a")
    duplicate = _observe(ledger, "session-a")
    assert accepted.accepted is True
    assert duplicate.accepted is False
    assert duplicate.reason == "duplicate_observation"

    evidence = _evidence("session-b")
    decision = MultimodalStructuralVerifier().verify(
        evidence, expected_modalities=EXPECTED
    )
    altered = evidence + (
        ModalityEvidence("tactile", "contact", 12.0, "session-b:tactile", claim_key="impact"),
    )
    stale = ledger.observe(
        claim_key="impact",
        decision=decision,
        evidence=altered,
        expected_modalities=EXPECTED,
        observation_source_id="session-b",
        source_revision="v1",
    )

    assert stale.accepted is False
    assert stale.reason == "invalid_or_stale_verification_receipt"


def test_cross_modal_hypothesis_rejects_relabelled_source_identity():
    ledger = BoundedCrossModalHypothesisLedger()
    _observe(ledger, "session-a")
    evidence = _evidence("session-a")
    decision = MultimodalStructuralVerifier().verify(
        evidence, expected_modalities=EXPECTED
    )

    reused = ledger.observe(
        claim_key="impact",
        decision=decision,
        evidence=evidence,
        expected_modalities=EXPECTED,
        observation_source_id="claimed-session-b",
        source_revision="v1",
    )

    assert reused.accepted is False
    assert reused.reason == "source_ref_reuse_across_independent_observations"


def test_cross_modal_contradiction_freezes_hypothesis():
    ledger = BoundedCrossModalHypothesisLedger()
    _observe(ledger, "session-a")
    result = _observe(ledger, "session-b", contradiction=True)

    assert result.hypothesis is not None
    assert result.hypothesis.frozen is True
    assert result.hypothesis.state == "frozen_contradiction"
    assert result.hypothesis.eligible_for_review is False


def test_risa_adapter_preserves_hypothesis_as_unverified():
    ledger = BoundedCrossModalHypothesisLedger()
    _observe(ledger, "session-a")
    hypothesis = _observe(ledger, "session-b").hypothesis
    assert hypothesis is not None

    observation = observation_from_cross_modal_hypothesis(hypothesis)

    assert hypothesis.eligible_for_review is True
    assert observation.action == "hypothesize_cross_modal_relation"
    assert observation.verified is False
    assert "durable_mutation_allowed:false" in observation.context_tags


def test_cross_modal_hypothesis_ledger_enforces_state_budgets():
    ledger = BoundedCrossModalHypothesisLedger(
        max_hypotheses=1, max_observations_per_hypothesis=1
    )
    _observe(ledger, "session-a")
    observation_limit = _observe(ledger, "session-b")

    evidence = _evidence("session-c", claim="different-claim")
    decision = MultimodalStructuralVerifier().verify(
        evidence, expected_modalities=EXPECTED
    )
    hypothesis_limit = ledger.observe(
        claim_key="different-claim",
        decision=decision,
        evidence=evidence,
        expected_modalities=EXPECTED,
        observation_source_id="session-c",
        source_revision="v1",
    )

    assert observation_limit.reason == "observation_budget_exceeded"
    assert hypothesis_limit.reason == "hypothesis_budget_exceeded"
