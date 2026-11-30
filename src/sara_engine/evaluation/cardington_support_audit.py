"""Audit the development-only CEDA DAP2 visibility projection."""

import hashlib
import json
import math
import re
import signal
import struct
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, time, timedelta, timezone
from urllib.request import Request, build_opener

from sara_engine.evaluation.hartheim_support_audit import NoRedirect, gates

BASE = ("https://dap.ceda.ac.uk/thredds/dodsC/badc/ukmo-cardington/data/"
        "complete-collection/surface-met/01min-averages")
LIMIT = 49_152
MINUTES = 1440
EPOCH = date(1970, 1, 1)
LAYOUT = (
    ("Float64", "time", "[time = 1440]", "d", MINUTES),
    ("Float64", "time_bnds", "[time = 1440][bounds = 2]", "d", 2 * MINUTES),
    ("Float32", "visibility_cs125_2m", "[time = 1440]", "f", MINUTES),
    ("Byte", "qc_flag_visibility_cs125_2m", "[time = 1440]", "B", MINUTES),
)
FILL = struct.unpack(">f", struct.pack(">f", 1e10))[0]


def url(day):
    if day.year not in (2022, 2023):
        raise ValueError("Date is outside Cardington development")
    name = f"metoffice-obr-fluxtower_cardington_boundary-layer-met_{day:%Y%m%d}_01min_v1.nc"
    projection = ",".join(field[1] for field in LAYOUT)
    return f"{BASE}/{day.year}/{name}.dods?{projection}"


def decode(body):
    """Validate the projected DDS and decode the four primitive XDR arrays."""
    header, marker, data = body.partition(b"\nData:\n")
    fields = header.decode("ascii").strip().splitlines()
    declarations = [f"{kind} {name}{shape};" for kind, name, shape, _, _ in LAYOUT]
    if (not marker or len(fields) != 6 or fields[0].strip() != "Dataset {"
            or not re.fullmatch(r"}\s+\S+;", fields[-1].strip())
            or [line.strip() for line in fields[1:-1]] != declarations):
        raise ValueError("Unexpected DAP2 projection declaration")
    arrays = []
    offset = 0
    for _, _, _, code, count in LAYOUT:
        fmt = struct.Struct(f">II{count}{code}")
        if offset + fmt.size > len(data):
            raise ValueError("Truncated DAP2 array")
        first, second, *values = fmt.unpack_from(data, offset)
        if (first, second) != (count, count):
            raise ValueError("Unexpected XDR array length")
        arrays.append(values)
        offset += fmt.size
    if offset != len(data):
        raise ValueError("Unexpected trailing DAP2 bytes")
    return arrays


class SplitAudit:
    """Stream one year of validated minute windows into aggregate support."""

    def __init__(self, year):
        self.next_day = date(year, 1, 1)
        self.window = deque(maxlen=13)
        self.cells = defaultdict(Counter)
        self.dates = {False: set(), True: set()}
        self.measured_dates = set()
        self.quality = Counter()
        self.fills = self.invalid_good = self.measured = 0

    def add(self, day, arrays):
        if day != self.next_day:
            raise ValueError("Daily sequence discontinuity")
        midpoint, bounds, visibility, quality = arrays
        midnight = datetime.combine(day, time(), timezone.utc)
        base = (day - EPOCH).days * 86400
        for index, (center, value, flag) in enumerate(zip(midpoint, visibility, quality)):
            start = base + index * 60
            actual = (bounds[2 * index], center, bounds[2 * index + 1])
            expected = (start, start + 30, start + 60)
            if not all(abs(hours * 3600 - seconds) <= .001
                       for hours, seconds in zip(actual, expected)):
                raise ValueError(f"UTC grid mismatch at minute index {index}")
            if flag not in range(9):
                raise ValueError(f"Unknown QC code at minute index {index}")
            self.quality[flag] += 1
            self.fills += value == FILL
            good = math.isfinite(value) and 0 <= value <= 75
            self.invalid_good += flag == 1 and not good
            if flag != 1 or not good:
                self.window.clear()
                continue
            self.measured += 1
            self.measured_dates.add(day)
            self.window.append(value)
            if len(self.window) != self.window.maxlen:
                continue
            cutoff = midnight + timedelta(minutes=index + 1 - 5)
            current = self.window[7]
            direction = (current > self.window[0]) - (current < self.window[0])
            label = value <= 1
            key = (current, cutoff.weekday(), cutoff.hour, cutoff.minute // 15)
            self.cells[key][direction, label] += 1
            self.dates[label].add(cutoff.date())
        self.next_day += timedelta(days=1)

    def report(self):
        support = Counter(dict.fromkeys(("repeated_keys", "both_class_keys", "rising_falling_keys",
                                        "opposing_keys", "opposing_keys_4", "opposing_keys_80",
                                        "flat"), 0))
        counts = Counter()
        for cells in self.cells.values():
            support["repeated_keys"] += sum(cells.values()) >= 2
            support["both_class_keys"] += len({label for _, label in cells}) == 2
            support["rising_falling_keys"] += {-1, 1} <= {sign for sign, _ in cells}
            opposing = max(min(cells[-1, label], cells[1, not label]) for label in self.dates)
            support["opposing_keys"] += opposing >= 1
            support["opposing_keys_4"] += opposing >= 4
            support["opposing_keys_80"] += opposing >= 1 and all(
                sum(cells[sign, label] for label in self.dates) >= 80 for sign in (-1, 1)
            )
            for (sign, label), count in cells.items():
                counts[label] += count
                support["flat"] += count if sign == 0 else 0
        return dict(support, rows=sum(self.quality.values()), measured=self.measured,
                    measured_dates=len(self.measured_dates), flags=dict(sorted(self.quality.items())),
                    fills=self.fills, invalid_good=self.invalid_good, exact_keys=len(self.cells),
                    eligible=sum(counts.values()), eligible_dates=len(self.dates[True] | self.dates[False]),
                    positive=counts[True], negative=counts[False],
                    positive_dates=len(self.dates[True]), negative_dates=len(self.dates[False]))


def fetch(day):
    opener = build_opener(NoRedirect())
    request = Request(url(day), headers={"Accept-Encoding": "identity"})
    with opener.open(request, timeout=30) as response:
        if response.status != 200 or response.headers.get("Content-Encoding", "identity") != "identity":
            raise ValueError("Unexpected CEDA response framing")
        # Read at most the budget, reserving the final byte as an overflow indicator
        # for responses without a declared length.
        body = response.read(LIMIT)
        if len(body) == LIMIT:
            raise ValueError("Response reached the per-request byte cap")
    return body


def run():
    receipt = hashlib.sha256()
    total = 0
    completed = 0
    reports = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for year in (2022, 2023):
            audit = SplitAudit(year)
            days = [date(year, 1, 1) + timedelta(days=index) for index in range(365)]
            for index in range(0, len(days), 8):
                batch = [(day, pool.submit(fetch, day)) for day in days[index:index + 8]]
                for day, future in batch:
                    try:
                        body = future.result()
                        total += len(body)
                        receipt.update(hashlib.sha256(body).digest())
                        audit.add(day, decode(body))
                        completed += 1
                    except (ValueError, OSError, struct.error) as error:
                        raise RuntimeError(
                            f"{day}: {error}; validated files={completed}; "
                            f"body bytes accounted before drain={total}"
                        ) from error
            reports.append(audit.report())
            print(f"Validated {year} UTC and QC layout", flush=True)
    fit, confirmation = reports
    return dict(files=completed, body_bytes=total, ordered_receipt_sha256=receipt.hexdigest(),
                fit=fit, confirmation=confirmation, gates=gates(fit, confirmation))


if __name__ == "__main__":
    signal.alarm(45 * 60)
    try:
        print(json.dumps(run(), indent=2))
    finally:
        signal.alarm(0)
