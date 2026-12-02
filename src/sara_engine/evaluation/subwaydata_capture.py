"""Check Subway Data NYC archive timing using member names only."""

import re
from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo


_NEW_YORK = ZoneInfo("America/New_York")
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_MEMBER_NAME = re.compile(
    r"nycsubway_([A-Z0-9]+)_([0-9]{8}T[0-9]{6}\.[0-9]{3}Z)_[a-z2-7]{12}\.gtfsrt"
)


def _utc_milliseconds(instant: datetime) -> int:
    elapsed = instant - _EPOCH
    return (elapsed.days * 86400 + elapsed.seconds) * 1000 + elapsed.microseconds // 1000


def _civil_day_bounds_ms(day: date) -> tuple[int, int]:
    if type(day) is not date:
        raise ValueError("Expected a New York calendar date")
    start = datetime.combine(day, time.min, tzinfo=_NEW_YORK)
    stop = datetime.combine(day + timedelta(days=1), time.min, tzinfo=_NEW_YORK)
    return _utc_milliseconds(start), _utc_milliseconds(stop)


def archive_member_stamp_envelope_ms(day: date) -> tuple[int, int]:
    """Enclose possible UTC member timestamps from the reviewed daily exporter.

    The exporter admits the next midnight itself. The returned millisecond
    interval is half-open and describes member labels, not observation times.
    """
    start, stop = _civil_day_bounds_ms(day)
    return start, stop + 1


def member_receipt_upper_bound_ms(name: str, *, feed: str, day: date) -> int:
    """Bound receipt for one proven Hoard copy by rounding its stamp upward.

    The caller must establish provenance and the collector clock independently.
    Membership uses the declared half-open civil day, even if the exporter
    could have included a file at the start of the next day.
    """
    member = _MEMBER_NAME.fullmatch(name) if type(name) is str else None
    if member is None or member[1] != feed:
        raise ValueError("Expected a raw member of the selected feed")
    stamp = datetime.strptime(member[2], "%Y%m%dT%H%M%S.%fZ").replace(tzinfo=timezone.utc)
    captured_ms = _utc_milliseconds(stamp)
    start, stop = _civil_day_bounds_ms(day)
    if not start <= captured_ms < stop:
        raise ValueError("Member stamp falls outside the half-open archive day")

    # Hoard truncates the post-download stamp to milliseconds in the filename.
    return captured_ms + 1
