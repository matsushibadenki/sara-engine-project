"""Offline regressions for the development catalogue and its pinned receipt."""

from datetime import date, timedelta
import json
from pathlib import Path
import subprocess
import sys
from uuid import UUID

import pytest

from scripts.eval.hyytiala_inventory import PID, REFERENCE, START, summarize


def entry(day):
    return {
        "uuid": str(UUID(int=day.toordinal())),
        "measurementDate": day.isoformat(),
        "filename": f"{day:%Y%m%d}parsi23.txt",
        "checksum": "a" * 32,
        "size": "10",
        "status": "processed",
        "site": {"id": "hyytiala"},
        "instrument": {"pid": PID, "instrumentId": "parsivel", "serialNumber": "291923"},
    }


def test_boundaries_order_gaps_and_digest():
    last_fit = entry(date(2022, 9, 30))
    first_confirmation = entry(date(2022, 10, 1))
    result = summarize([last_fit, first_confirmation])
    assert result == summarize([first_confirmation, last_fit])
    assert result["partitions"]["fit"] == {
        "listed_dates": 1, "missing_dates": 272, "listed_bytes": 10, "nominal_slots_at_60_seconds": 1440,
    }
    assert result["partitions"]["confirmation"]["missing_dates"] == 91
    assert not result["inventory_complete"]
    revised = dict(last_fit, checksum="b" * 32)
    assert result["object_metadata_sha256"] != summarize([revised, first_confirmation])["object_metadata_sha256"]


@pytest.mark.parametrize("changes", [
    {"site": {"id": "juelich"}},
    {"instrument": {"pid": PID, "instrumentId": "parsivel", "serialNumber": "other"}},
    {"instrument": {"pid": "other", "instrumentId": "parsivel", "serialNumber": "291923"}},
    {"filename": "20220101parsi60.txt"}, {"status": "invalid"}, {"size": True}, {"size": "0"},
    {"checksum": ""}, {"uuid": None},
])
def test_mixed_or_unverifiable_metadata_rejected(changes):
    with pytest.raises(ValueError):
        summarize([dict(entry(START), **changes)])


def test_holdout_and_duplicate_identifiers_rejected():
    with pytest.raises(ValueError, match="development"):
        summarize([entry(date(2023, 1, 1))])
    first, second = entry(START), entry(START + timedelta(days=1))
    with pytest.raises(ValueError, match="Repeated"):
        summarize([first, dict(first, uuid=second["uuid"])])
    with pytest.raises(ValueError, match="Repeated"):
        summarize([first, dict(second, uuid=first["uuid"])])


def test_complete_catalogue_cannot_establish_support_or_match_revised_inventory():
    files = [entry(START + timedelta(days=i)) for i in range(365)]
    result = summarize(files)
    assert result["inventory_complete"] and not result["observation_support_verified"]
    recorded = json.loads(REFERENCE.read_text())
    assert recorded["inventory_complete"] and not recorded["observation_support_verified"]
    for split in ("fit", "confirmation"):
        assert result["partitions"][split]["listed_dates"] == recorded["partitions"][split]["listed_dates"]
    script = Path(__file__).resolve().parents[1] / "scripts/eval/hyytiala_inventory.py"
    run = subprocess.run([sys.executable, str(script), "--verify"], input=json.dumps(files),
                         text=True, capture_output=True)
    assert run.returncode == 1 and "differs from the recorded inventory" in run.stderr
