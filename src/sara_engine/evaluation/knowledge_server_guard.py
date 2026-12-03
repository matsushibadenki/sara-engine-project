"""Check the decision and source pins in one saved strict retrieval response."""

from __future__ import annotations

import argparse
import json
import re
import sys


MAX_RESPONSE_BYTES = 8 * 1024 * 1024
MAX_EVIDENCE_ROWS = 200
_UUID = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")
_LIMIT_STOPS = frozenset({
    "max_depth", "max_nodes", "max_edges", "candidate_limit", "max_evidence", "timeout",
})


def _identifier(value: object) -> str:
    if type(value) is not str or _UUID.fullmatch(value) is None:
        raise ValueError("Invalid retrieval identifier")
    return value


def _evidence_pins(rows: object) -> list[dict]:
    if type(rows) is not list or len(rows) > MAX_EVIDENCE_ROWS:
        raise ValueError("Invalid retrieval evidence count")
    pins = []
    ids: set[str] = set()
    revisions: dict[str, int] = {}
    for row in rows:
        if type(row) is not dict or type(row.get("supports")) is not bool:
            raise ValueError("Invalid retrieval evidence polarity")
        evidence_id = _identifier(row.get("id"))
        if evidence_id in ids:
            raise ValueError("Duplicate retrieval evidence identifier")
        ids.add(evidence_id)
        source_id = _identifier(row.get("source_id"))
        revision = row.get("source_revision")
        if type(revision) is not int or not 1 <= revision <= 2**31 - 1:
            raise ValueError("Invalid retrieval source revision")
        if revisions.setdefault(source_id, revision) != revision:
            raise ValueError("Conflicting retrieval source revisions")
        if "record_version_id" not in row:
            raise ValueError("Missing retrieval record version field")
        version = row["record_version_id"]
        pins.append({
            "id": evidence_id,
            "relation_id": _identifier(row.get("relation_id")),
            "supports": row["supports"],
            "source_id": source_id,
            "source_revision": revision,
            "record_version_id": None if version is None else _identifier(version),
        })
    return pins


def check_response(payload: object) -> dict:
    """Report decision parity and pins without granting authority or running a model."""
    if type(payload) is not dict or "error" not in payload or payload["error"] is not None:
        raise ValueError("Expected a successful strict retrieval response")
    data, meta = payload.get("data"), payload.get("meta")
    if type(data) is not dict or type(meta) is not dict:
        raise ValueError("Invalid retrieval response envelope")
    truncated = meta.get("truncated")
    stops = meta.get("stop_reasons")
    if type(truncated) is not bool or type(stops) is not list:
        raise ValueError("Missing retrieval completion metadata")
    if truncated:
        if not 1 <= len(stops) <= len(_LIMIT_STOPS) or any(
            type(stop) is not str or stop not in _LIMIT_STOPS for stop in stops
        ):
            raise ValueError("Invalid retrieval stop reasons")
    elif stops != ["frontier_exhausted"]:
        raise ValueError("Inconsistent retrieval completion metadata")

    pins = _evidence_pins(data.get("evidence"))
    by_relation: dict[str, dict] = {}
    for pin in pins:
        relation_id = pin["relation_id"]
        group = by_relation.setdefault(relation_id, {
            "relation_id": relation_id, "supporting_evidence_ids": [], "counterevidence_ids": [],
        })
        key = "supporting_evidence_ids" if pin["supports"] else "counterevidence_ids"
        group[key].append(pin["id"])
    conflicts = [
        group for group in by_relation.values()
        if group["supporting_evidence_ids"] and group["counterevidence_ids"]
    ]
    if conflicts:
        reason = "conflicting_evidence"
    elif truncated:
        reason = "incomplete_evidence"
    elif not any(pin["supports"] for pin in pins):
        reason = "insufficient_evidence"
    else:
        reason = None
    expected = {
        "decision": "allow_generation" if reason is None else "abstain",
        "reason": reason,
        "conflicts": conflicts,
    }
    if data.get("answer_guard") != expected:
        raise ValueError("Inconsistent retrieval answer guard")
    if reason is not None:
        conflict_ids = {
            evidence_id
            for group in conflicts
            for key in ("supporting_evidence_ids", "counterevidence_ids")
            for evidence_id in group[key]
        }
        pins = [pin for pin in pins if pin["id"] in conflict_ids]
    return {"schema": "sara-knowledge-server-guard-check-v1", "answer_guard": expected, "evidence_pins": pins}


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    value: dict[str, object] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("Duplicate retrieval JSON property")
        value[key] = item
    return value


def _invalid_constant(_: str) -> None:
    raise ValueError("Invalid retrieval JSON constant")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    raw = sys.stdin.buffer.read(MAX_RESPONSE_BYTES + 1)
    if len(raw) > MAX_RESPONSE_BYTES:
        parser.exit(2, "Retrieval response exceeds 8 MiB\n")
    try:
        payload = json.loads(
            raw.decode("utf-8"), object_pairs_hook=_unique_object, parse_constant=_invalid_constant,
        )
        report = check_response(payload)
    except (ValueError, RecursionError):
        parser.exit(2, "Invalid or inconsistent strict retrieval response\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
