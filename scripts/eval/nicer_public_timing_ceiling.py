"""Report a deadline-aware ceiling from the NICER development catalogue on stdin."""

import argparse
import base64
from fractions import Fraction
import json
import math
import struct
import sys
from xml.etree import ElementTree

from sara_engine.evaluation.calendar_slot_ceiling import catalogued_arrival_ceiling
from sara_engine.evaluation.source_metadata_feasibility import TARGET


TARGET_NAME = b"PSR_J0030+0451"
SPLITS = {"fit": (58484, 59215, 199), "confirmation": (59215, 59945, 211)}
SECONDS_PER_DAY = 86400
MAX_METADATA_BYTES = 150_000
FIELDS = [
    ("name", "char"), ("obsid", "char"), ("time", "double"),
    ("end_time", "double"), ("public_date", "int"),
]
ROW = struct.Struct(f">i{len(TARGET_NAME)}si10sddi")


def summarize(payload):
    if len(payload) > MAX_METADATA_BYTES:
        raise ValueError("Metadata exceeds the byte budget")
    root = ElementTree.fromstring(payload)
    status = [node.get("value") for node in root.findall(".//{*}INFO")
              if node.get("name") == "QUERY_STATUS"]
    if status != ["OK"]:
        raise ValueError("Expected a complete successful catalogue response")
    fields = [(node.get("name"), node.get("datatype")) for node in root.findall(".//{*}FIELD")]
    stream = root.find(".//{*}BINARY/{*}STREAM")
    if fields != FIELDS or stream is None or stream.get("encoding") != "base64" or not stream.text:
        raise ValueError("Unexpected catalogue format")
    raw = base64.b64decode("".join(stream.text.split()), validate=True)
    if len(raw) % ROW.size:
        raise ValueError("Incomplete catalogue row")

    envelopes = {split: [] for split in SPLITS}
    seen = set()
    for name_size, name, id_size, obsid, start, end, public_day in ROW.iter_unpack(raw):
        if (name_size != len(name) or name != TARGET_NAME or id_size != len(obsid)
                or not obsid.isdigit() or obsid in seen):
            raise ValueError("Expected unique observations of the fixed target")
        seen.add(obsid)
        for split, (low, high, _) in SPLITS.items():
            if low <= start <= end < high:
                break
        else:
            raise ValueError("Observation outside a single development split")
        if not math.floor(end) <= public_day < 70000:
            raise ValueError("Expected a valid public release day")

        # Preserve the seconds containing the inclusive catalogue endpoints.
        first = math.floor(Fraction(start) * SECONDS_PER_DAY)
        stop = math.floor(Fraction(end) * SECONDS_PER_DAY) + 1
        envelopes[split].append((first, stop, public_day * SECONDS_PER_DAY))

    result = {}
    for split, (low, high, expected_count) in SPLITS.items():
        spans = envelopes[split]
        if len(spans) != expected_count:
            raise ValueError(f"Unexpected catalogue size for {split}")
        start, stop = low * SECONDS_PER_DAY, high * SECONDS_PER_DAY
        catalogue_scope = [(start, stop)]
        public_ceiling = catalogued_arrival_ceiling(spans, start, stop, catalogue_scope=catalogue_scope)
        result[split] = {
            "sequences": len(spans),
            "public_archive_arrival_ceiling": public_ceiling,
            "public_archive_ceiling_below_target": public_ceiling < TARGET,
            "arrival_ceiling_if_timing_unknown": catalogued_arrival_ceiling(
                ((begin, end, None) for begin, end, _ in spans), start, stop,
                catalogue_scope=catalogue_scope,
            ),
        }
    return {
        "target": TARGET_NAME.decode("ascii"),
        "required_arrivals": TARGET,
        "scope": "HEASARC public archive only. Ground receipt and source qualification remain unverified.",
        "splits": result,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        report = summarize(sys.stdin.buffer.read(MAX_METADATA_BYTES + 1))
    except (ValueError, ElementTree.ParseError) as exc:
        parser.exit(1, f"Invalid metadata: {exc}\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
