"""Bounded development-only Hartheim visibility support audit."""

import csv
import hashlib
import io
import json
import re
from collections import Counter, defaultdict, deque
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from time import monotonic
from urllib.request import HTTPRedirectHandler, Request, build_opener

MANIFEST = (
    (2023, 18474615, 3851745, "d0e0d52660f39e40c4cd89a7e46be9c4"),
    (2024, 18474650, 3858780, "20c4230096fa9ea255244d37295820e7"),
)
STEP = timedelta(minutes=10)
FIELDS = ("Visibility_Avg_km", "Visibility_gap_filled_percent",
          "Visibility_missing_data_percent")
ENDPOINTS = re.compile(r"(from|to)(?:[ _]+UTC|\s*\(UTC\))?", re.IGNORECASE)
ISO = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2})?(?:Z|\+00:00)?")


def timestamp(value):
    if not ISO.fullmatch(value):
        raise ValueError("Invalid UTC endpoint spelling")
    return datetime.fromisoformat(value.removesuffix("Z")).replace(tzinfo=timezone.utc)


def bounded_number(raw, maximum):
    try:
        value = Decimal(raw)
    except InvalidOperation:
        return None
    return value if value.is_finite() and 0 <= value <= maximum else None


def audit(body, year):
    """Return aggregate-only coverage and exact-state support for one year."""
    if year not in (2023, 2024):
        raise ValueError("Unregistered development year")
    reader = csv.reader(io.StringIO(body.decode("utf-8-sig")), strict=True)
    header = next(reader, [])
    endpoint_names = {}
    for name in header:
        match = ENDPOINTS.fullmatch(name)
        if match:
            key = match[1].lower()
            if key in endpoint_names:
                raise ValueError("Ambiguous UTC endpoint columns")
            endpoint_names[key] = name
    if (len(set(header)) != len(header) or endpoint_names.keys() != {"from", "to"}
            or not set(FIELDS).issubset(header)):
        raise ValueError("Missing or ambiguous registered CSV fields")
    indexes = [header.index(name) for name in (endpoint_names["from"], endpoint_names["to"], *FIELDS)]
    start = datetime(year, 1, 1, tzinfo=timezone.utc)
    end = start.replace(year=year + 1)
    counts = Counter(dict.fromkeys(("rows", "measured", "unavailable", "positive_fill",
                                    "positive_missing", "invalid_fields"), 0))
    measured_dates = set()
    dates = {True: set(), False: set()}
    window = deque(maxlen=9)
    cells = defaultdict(Counter)
    previous = start
    for row in reader:
        if len(row) != len(header):
            raise ValueError("CSV row width mismatch")
        left, right, average, fill, missing = (row[index] for index in indexes)
        left, right = timestamp(left), timestamp(right)
        if (not previous <= left < right <= end or right - left != STEP
                or left.minute % 10 or left.second):
            raise ValueError("Out-of-year, overlapping or off-grid UTC interval")
        if previous != left:
            window.clear()
        previous = right
        counts["rows"] += 1
        average = bounded_number(average, 75)
        fill = bounded_number(fill, 100)
        missing = bounded_number(missing, 100)
        counts["positive_fill"] += fill is not None and fill > 0
        counts["positive_missing"] += missing is not None and missing > 0
        invalid = None in (average, fill, missing)
        counts["invalid_fields"] += invalid
        if invalid or fill != 0 or missing != 0:
            counts["unavailable"] += 1
            window.clear()
            continue
        counts["measured"] += 1
        measured_dates.add(left.date())
        window.append(average)
        if len(window) != 9:
            continue
        cutoff = left
        current = window[-2]
        direction = (current > window[0]) - (current < window[0])
        positive = average <= 1
        key = (current, cutoff.weekday(), cutoff.hour, cutoff.minute // 15)
        cells[key][direction, positive] += 1
        dates[positive].add(cutoff.date())
    if not counts["rows"]:
        raise ValueError("Empty development file")
    counts["absent_rows"] = (end - start) // STEP - counts["rows"]
    support = Counter(dict.fromkeys(("repeated_keys", "both_class_keys", "rising_falling_keys",
                                     "opposing_keys", "opposing_keys_4", "opposing_keys_80"), 0))
    outcomes = Counter()
    for cell in cells.values():
        support["repeated_keys"] += sum(cell.values()) >= 2
        support["both_class_keys"] += len({label for _, label in cell}) == 2
        directions = {direction for direction, _ in cell}
        support["rising_falling_keys"] += {-1, 1} <= directions
        opposing = max(min(cell[-1, label], cell[1, not label]) for label in dates)
        support["opposing_keys"] += opposing >= 1
        support["opposing_keys_4"] += opposing >= 4
        support["opposing_keys_80"] += (opposing >= 1 and all(
            sum(cell[direction, label] for label in dates) >= 80 for direction in (-1, 1)
        ))
        outcomes.update({label: sum(cell[direction, label] for direction in (-1, 0, 1))
                         for label in dates})
        outcomes["flat"] += sum(cell[0, label] for label in dates)
    return dict(counts, **support, measured_dates=len(measured_dates),
                eligible_dates=len(dates[True] | dates[False]), eligible=outcomes[True] + outcomes[False],
                positive=outcomes[True], negative=outcomes[False], flat=outcomes["flat"],
                positive_dates=len(dates[True]), negative_dates=len(dates[False]))


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def acquire():
    opener = build_opener(NoRedirect())
    deadline = monotonic() + 120
    for year, record, size, digest in MANIFEST:
        url = (f"https://zenodo.org/api/records/{record}/files/"
               f"HARTHM_{year}_Visibility_10min_UTC.csv/content")
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError("Acquisition deadline reached")
        request = Request(url, headers={"Accept-Encoding": "identity"})
        with opener.open(request, timeout=min(30, remaining)) as response:
            if (response.status != 200 or response.headers.get("Content-Encoding", "identity") != "identity"
                    or response.headers.get_all("Content-Length") != [str(size)]):
                raise ValueError("Unexpected development response framing")
            body = bytearray()
            while len(body) < size:
                if monotonic() >= deadline:
                    raise TimeoutError("Acquisition deadline reached")
                chunk = response.read1(min(65536, size - len(body)))
                if not chunk:
                    break
                body.extend(chunk)
        if (monotonic() >= deadline or len(body) != size
                or hashlib.md5(body, usedforsecurity=False).hexdigest() != digest):
            raise ValueError("Development deadline or file identity mismatch")
        receipt = dict(year=year, bytes=size, sha256=hashlib.sha256(body).hexdigest())
        print(json.dumps({"receipt": receipt}), flush=True)
        yield audit(body, year)


def gates(fit, confirmation):
    return {
        "eligible_dates": fit["eligible_dates"] >= 180,
        "arrivals": fit["eligible"] + confirmation["eligible"] >= 70_212,
        "class_support": all(
            split[label] >= count and split[f"{label}_dates"] >= days
            for split, count, days in ((fit, 500, 20), (confirmation, 200, 10))
            for label in ("positive", "negative")
        ),
        "opposing_support": all(split["opposing_keys_4"] >= 10 for split in (fit, confirmation)),
    }


if __name__ == "__main__":
    fit, confirmation = acquire()
    print(json.dumps(dict(fit=fit, confirmation=confirmation, gates=gates(fit, confirmation)), indent=2))
