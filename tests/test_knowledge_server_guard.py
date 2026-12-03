"""Contract checks against the strict retrieval response projection."""

import json
import subprocess
import sys
from uuid import UUID

import pytest

from sara_engine.evaluation.knowledge_server_guard import check_response


def identifier(value):
    return str(UUID(int=value))


def evidence(value, supports, *, relation=10, source=20, revision=1, version=None):
    return {
        "id": identifier(value), "relation_id": identifier(relation), "supports": supports,
        "source_id": identifier(source), "source_revision": revision,
        "record_version_id": None if version is None else identifier(version),
        "record_excerpt": "Synthetic source text",
    }


def response(rows, *, reason=None, conflicts=(), truncated=False):
    return {
        "data": {
            "evidence": rows,
            "answer_guard": {
                "decision": "allow_generation" if reason is None else "abstain",
                "reason": reason, "conflicts": list(conflicts),
            },
        },
        "meta": {
            "truncated": truncated,
            "stop_reasons": ["max_evidence"] if truncated else ["frontier_exhausted"],
        },
        "error": None,
    }


def test_ready_projection_preserves_source_and_record_version_without_text():
    row = evidence(1, True, revision=2, version=30)
    payload = response([row, evidence(2, False, relation=11, revision=2)])
    report = check_response(payload)
    assert report["answer_guard"] == payload["data"]["answer_guard"]
    expected = dict(row)
    expected.pop("record_excerpt")
    assert report["evidence_pins"][0] == expected
    assert len(report["evidence_pins"]) == 2
    assert "Synthetic source text" not in json.dumps(report)


@pytest.mark.parametrize("truncated", [False, True])
def test_conflict_precedes_truncation_and_preserves_both_sides(truncated):
    supporting = evidence(1, True)
    counter = evidence(2, False, version=30, source=21)
    group = {
        "relation_id": identifier(10), "supporting_evidence_ids": [identifier(1)],
        "counterevidence_ids": [identifier(2)],
    }
    payload = response(
        [counter, evidence(3, True, relation=11), supporting],
        reason="conflicting_evidence", conflicts=[group], truncated=truncated,
    )
    report = check_response(payload)
    assert report["answer_guard"]["conflicts"] == [group]
    assert [(pin["id"], pin["supports"]) for pin in report["evidence_pins"]] == [
        (identifier(2), False), (identifier(1), True),
    ]
    group["counterevidence_ids"] = [identifier(3)]
    with pytest.raises(ValueError, match="answer guard"):
        check_response(payload)


@pytest.mark.parametrize(("rows", "truncated", "reason"), [
    ([], False, "insufficient_evidence"),
    ([evidence(1, False)], False, "insufficient_evidence"),
    ([evidence(1, True)], True, "incomplete_evidence"),
])
def test_abstention_does_not_release_pins(rows, truncated, reason):
    report = check_response(response(rows, reason=reason, truncated=truncated))
    assert report["answer_guard"]["reason"] == reason
    assert report["evidence_pins"] == []


@pytest.mark.parametrize("change", [
    lambda payload: payload.update(error={"code": "ERROR"}),
    lambda payload: payload["data"].pop("answer_guard"),
    lambda payload: payload["meta"].update(stop_reasons=["max_evidence"]),
    lambda payload: payload["data"]["evidence"].append(evidence(1, True)),
    lambda payload: payload["data"]["evidence"].append(evidence(2, True, revision=2)),
    lambda payload: payload["data"]["evidence"][0].update(supports=1),
    lambda payload: payload["data"]["evidence"][0].update(source_revision=True),
    lambda payload: payload["data"]["evidence"][0].pop("record_version_id"),
    lambda payload: payload["data"]["evidence"][0].update(record_version_id="unknown"),
    lambda payload: payload["data"].update(evidence=[evidence(n, True) for n in range(201)]),
])
def test_malformed_response_is_rejected(change):
    payload = response([evidence(1, True)])
    change(payload)
    with pytest.raises(ValueError):
        check_response(payload)


def test_cli_rejects_duplicate_json_keys_without_emitting_a_report():
    command = [sys.executable, "-m", "sara_engine.evaluation.knowledge_server_guard"]
    valid = json.dumps(response([evidence(1, True)]))
    ok = subprocess.run(command, input=valid, text=True, capture_output=True, check=True)
    assert json.loads(ok.stdout)["answer_guard"]["decision"] == "allow_generation"
    for raw in ('{"error": null, ' + valid[1:], '{"data": NaN}', "{"):
        rejected = subprocess.run(command, input=raw, text=True, capture_output=True)
        assert rejected.returncode == 2
        assert rejected.stdout == ""
