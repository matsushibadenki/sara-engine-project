"""Bound Hanford's O2 and O3a development capacity from H1_DATA metadata."""

import argparse
from datetime import date, timedelta
from hashlib import sha256
import json
import sys


RUNS = {
    "O2": (1164556817, 1187733618, date(2016, 11, 30), date(2017, 8, 25)),
    "O3a": (1238166018, 1253977218, date(2019, 4, 1), date(2019, 10, 1)),
}
GPS_EPOCH = date(1980, 1, 6)
LEAP_BOUNDARY = date(2017, 1, 1)
ONE_DAY = timedelta(days=1)
MIN_SPACING_SECONDS = 60
MAX_METADATA_BYTES = 1024 * 1024


def utc_midnight_gps(day):
    """Convert a UTC date boundary in the two fixed development runs."""
    offset = 17 if day < LEAP_BOUNDARY else 18
    return (day - GPS_EPOCH).days * 86400 + offset


def summarize(run, metadata):
    start, stop, first_day, last_day = RUNS[run]
    if (not isinstance(metadata, dict)
            or (metadata.get("dataset"), metadata.get("id")) != (run, "H1_DATA")
            or type(metadata.get("start")) is not int or type(metadata.get("end")) is not int
            or (metadata["start"], metadata["end"]) != (start, stop)):
        raise ValueError("Expected the fixed development run and H1_DATA timeline")

    segments = metadata.get("segments")
    if not isinstance(segments, list):
        raise ValueError("Expected a segment list")
    previous_stop = start - 1
    for segment in segments:
        if (not isinstance(segment, list) or len(segment) != 2
                or any(type(value) is not int for value in segment)):
            raise ValueError("Expected integer GPS endpoint pairs")
        begin, end = segment
        if not (start <= begin < end <= stop and previous_stop < begin):
            raise ValueError("Expected sorted, disjoint spans within the development run")
        previous_stop = end

    covered_dates = 0
    day = first_day
    while day <= last_day:
        day_start = utc_midnight_gps(day)
        day_stop = utc_midnight_gps(day + ONE_DAY)
        covered_dates += any(begin < day_stop and day_start < end for begin, end in segments)
        day += ONE_DAY

    # A half-open span of n integer seconds can hold ceil(n / spacing) cutoffs.
    # Restarting the spacing at a gap can overcount across gaps and preserves the upper bound.
    cutoff_ceiling = sum(
        (end - begin + MIN_SPACING_SECONDS - 1) // MIN_SPACING_SECONDS
        for begin, end in segments
    )
    return {
        "run": run,
        "timeline": "H1_DATA",
        "segments": len(segments),
        "segments_sha256": sha256(json.dumps(segments, separators=(",", ":")).encode()).hexdigest(),
        "covered_seconds": sum(end - begin for begin, end in segments),
        "utc_dates_with_coverage": covered_dates,
        "cutoff_ceiling_at_60_second_spacing": cutoff_ceiling,
        "trigger_processing_coverage_verified": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", choices=RUNS, help="Development run for the JSON on stdin")
    args = parser.parse_args()
    try:
        body = sys.stdin.buffer.read(MAX_METADATA_BYTES + 1)
        if len(body) > MAX_METADATA_BYTES:
            raise ValueError("Metadata exceeds the byte budget")
        result = summarize(args.run, json.loads(body))
    except ValueError as exc:
        parser.exit(1, f"Invalid metadata: {exc}\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
