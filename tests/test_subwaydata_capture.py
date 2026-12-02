from datetime import date, datetime, timezone

import pytest

from sara_engine.evaluation.receipt_deadline import receipt_deadline_status
from sara_engine.evaluation.subwaydata_capture import (
    archive_member_stamp_envelope_ms,
    member_receipt_upper_bound_ms,
)


def _member(stamp, *, feed="L"):
    return f"nycsubway_{feed}_{stamp}_aaaaaaaaaaab.gtfsrt"


@pytest.mark.parametrize("day,start_hour,hours", [
    (date(2023, 1, 1), 5, 24),
    (date(2024, 3, 10), 5, 23),
    (date(2024, 11, 3), 4, 25),
])
def test_export_envelope_includes_the_next_local_midnight(day, start_hour, hours):
    start, stop = archive_member_stamp_envelope_ms(day)
    expected = datetime.combine(day, datetime.min.time(), tzinfo=timezone.utc)
    assert start == (int(expected.timestamp()) + start_hour * 3600) * 1000
    assert stop - start == hours * 3600 * 1000 + 1


def test_repeated_local_hour_keeps_both_utc_receipt_labels():
    day = date(2024, 11, 3)
    first = member_receipt_upper_bound_ms(_member("20241103T053000.000Z"), feed="L", day=day)
    second = member_receipt_upper_bound_ms(_member("20241103T063000.000Z"), feed="L", day=day)
    assert second - first == 3_600_000


def test_last_millisecond_is_allowed_but_next_midnight_is_rejected():
    day = date(2024, 12, 31)
    _, export_stop = archive_member_stamp_envelope_ms(day)
    upper = member_receipt_upper_bound_ms(_member("20250101T045959.999Z"), feed="L", day=day)
    assert upper == export_stop - 1
    assert receipt_deadline_status(upper - 1, available_by=upper) == "unknown"
    assert receipt_deadline_status(upper, available_by=upper) == "on_time"
    with pytest.raises(ValueError, match="half-open archive day"):
        member_receipt_upper_bound_ms(_member("20250101T050000.000Z"), feed="L", day=day)


@pytest.mark.parametrize("name", [
    _member("20240310T045959.999Z"),
    _member("20240311T040000.000Z"),
    _member("20240310T050000.000Z", feed="ACE"),
    _member("20240310T050000.00Z"),
    _member("20240310T050000.000-05:00"),
    _member("20240310T056000.000Z"),
    _member("20240310T050000.000Z").replace("aaaaaaaaaaab", "1aaaaaaaaaaa"),
    "nested/" + _member("20240310T050000.000Z"),
    ".hoard_manifest.json",
])
def test_bad_or_out_of_scope_member_labels_are_rejected(name):
    with pytest.raises(ValueError):
        member_receipt_upper_bound_ms(name, feed="L", day=date(2024, 3, 10))
