"""Check the 2022 FMI Parsivel23 Cloudnet catalogue from stdin, offline."""

import argparse
from collections import Counter
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from uuid import UUID

from sara_engine.utils.project_paths import processed_data_path


PID = "https://hdl.handle.net/21.12132/3.69dddc0004b64b32"
START = date(2022, 1, 1)
CONFIRMATION = date(2022, 10, 1)
END = date(2023, 1, 1)
REFERENCE = Path(processed_data_path("benchmark_fixtures", "hyytiala_inventory_result_v1.json"))
MAX_METADATA_BYTES = 2 * 1024 * 1024


def summarize(entries):
    """Count dated catalogue objects. No field in this report certifies an observation."""
    if not isinstance(entries, list):
        raise ValueError("Expected a Cloudnet raw-file catalogue list")
    objects = {}
    uuids = set()
    days = Counter()
    sizes = Counter()
    for row in entries:
        if not isinstance(row, dict):
            raise ValueError("Expected an object in the catalogue")
        site = row.get("site")
        sensor = row.get("instrument")
        if (not isinstance(site, dict) or site.get("id") != "hyytiala"
                or not isinstance(sensor, dict) or sensor.get("pid") != PID
                or sensor.get("instrumentId") != "parsivel" or sensor.get("serialNumber") != "291923"):
            raise ValueError("Unexpected station or instrument")
        day = date.fromisoformat(row["measurementDate"])
        if (row["measurementDate"] != day.isoformat() or not START <= day < END
                or row["filename"] != f"{day:%Y%m%d}parsi23.txt"):
            raise ValueError("Date or filename outside the development manifest")
        if row["status"] != "processed":
            raise ValueError("Unexpected catalogue status")
        if not isinstance(row["uuid"], str):
            raise ValueError("Invalid file UUID")
        uid = str(UUID(row["uuid"]))
        if day in objects or uid in uuids:
            raise ValueError("Repeated measurement date or file UUID")
        size = row["size"]
        if type(size) is str and re.fullmatch(r"[0-9]+", size):
            size = int(size)
        if type(size) is not int or size <= 0:
            raise ValueError("Invalid listed file size")
        checksum = row["checksum"]
        if not isinstance(checksum, str) or not re.fullmatch(r"[0-9a-f]{32}", checksum):
            raise ValueError("Invalid published MD5 checksum")

        uuids.add(uid)
        objects[day] = (day.isoformat(), row["filename"], uid, size, checksum)
        split = "fit" if day < CONFIRMATION else "confirmation"
        days[split] += 1
        sizes[split] += size

    canonical = json.dumps([objects[d] for d in sorted(objects)], separators=(",", ":")).encode()
    partitions = {}
    for split, start, end in (("fit", START, CONFIRMATION), ("confirmation", CONFIRMATION, END)):
        partitions[split] = {
            "listed_dates": days[split],
            "missing_dates": (end - start).days - days[split],
            "listed_bytes": sizes[split],
            "nominal_slots_at_60_seconds": days[split] * 1440,
        }
    return {
        "schema": "sara-hyytiala-2022-inventory-v1",
        "object_metadata_sha256": sha256(canonical).hexdigest(),
        "partitions": partitions,
        "inventory_complete": all(p["missing_dates"] == 0 for p in partitions.values()),
        "observation_support_verified": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Compare with the recorded inventory")
    args = parser.parse_args()
    try:
        body = sys.stdin.buffer.read(MAX_METADATA_BYTES + 1)
        if len(body) > MAX_METADATA_BYTES:
            raise ValueError("Catalogue exceeds metadata budget")
        result = summarize(json.loads(body))
    except (KeyError, TypeError, ValueError) as exc:
        parser.exit(1, f"Invalid catalogue: {exc}\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    if args.verify and result != json.loads(REFERENCE.read_text(encoding="utf-8")):
        parser.exit(1, "Catalogue differs from the recorded inventory\n")
    return 0 if result["inventory_complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
