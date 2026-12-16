"""Synthetic cache audit inputs exercise the existing first-receipt checker."""

import pytest

from sara_engine.evaluation.loggernet_receipt import loggernet_cache_receipt_copies
from sara_engine.evaluation.receipt_deadline import first_complete_receipt_timing


def copies(lines, **evidence):
    return loggernet_cache_receipt_copies(
        lines, log_id="fixture", device="Ames, demo", table="MinSI",
        record_number=20, record_id="epoch-a/20", **evidence,
    )


def cache_event(time="01.000", *, device="Ames, demo", table="MinSI", first="20", last="20", suffix=""):
    return f'"1970-01-01 00:00:{time}","{device}","41","cache receipt","{table}","{first}","{last}"{suffix}\r\n'


def timing(rows, *, coverage=((0, 5_000),), offset=None, **evidence):
    return first_complete_receipt_timing(
        "epoch-a/20", 0, 1_000, captured=True, copies=copies(rows, **evidence),
        ledger_coverage_spans=coverage, receipt_clock_offset=offset,
    )


def test_receipt_filter_matches_inclusive_range_and_ignores_file_close():
    result = copies([
        cache_event(device="another"),
        cache_event(table="HrlySI"),
        cache_event(first="21", last="22"),
        '"1970-01-01 00:00:00.001","Ames, demo","145","output closed","MinSI","sample.dat"\r\n',
        cache_event(first="12", last="20", suffix=',"polling"'),
        cache_event(time="01.002", first="20", last="24"),
    ])
    assert result == (
        ("epoch-a/20", "fixture:5", (None, 1_000), (None, None)),
        ("epoch-a/20", "fixture:6", (None, 1_002), (None, None)),
    )


def test_code_41_needs_native_validity_before_proving_timely_complete_receipt():
    assert timing([cache_event()]).deadline_timing == (True, "unknown")
    result = timing([cache_event()], native_validity_in_table=True)
    assert result.deadline_timing == (True, "on_time")
    assert result.first_bounds == (0, 1_000)
    assert result.first_copy_id == "fixture:1"


def test_late_log_time_does_not_prove_late_cache_without_event_lag_bound():
    rows = [cache_event(time="01.002")]
    assert timing(rows, native_validity_in_table=True).deadline_timing == (True, "unknown")
    assert timing(rows, native_validity_in_table=True, maximum_event_lag_ms=1).deadline_timing == (True, "late")
    assert timing(rows, native_validity_in_table=True, maximum_event_lag_ms=2).deadline_timing == (True, "unknown")


def test_first_cache_copy_uses_time_bounds_and_independent_coverage():
    rows = [cache_event(time="01.400"), cache_event()]
    exact = dict(native_validity_in_table=True, maximum_event_lag_ms=0)
    assert timing(rows, **exact).first_copy_id == "fixture:2"
    assert timing(rows, coverage=(), **exact).first_copy_id is None
    assert timing([cache_event(), cache_event()], **exact).first_copy_id is None
    assert timing(rows, offset=(0, 1), **exact).deadline_timing == (True, "unknown")


@pytest.mark.parametrize("row", [
    cache_event(first="21", last="19"),
    cache_event(first="-1"),
    cache_event(time="01.00"),
    cache_event(time="99.000"),
    cache_event(suffix=',"polling","extra"'),
    '"unterminated',
])
def test_malformed_transaction_fails_closed(row):
    with pytest.raises(ValueError, match="line"):
        copies([row])


@pytest.mark.parametrize("evidence", [
    {"native_validity_in_table": 1},
    {"maximum_event_lag_ms": True},
    {"maximum_event_lag_ms": -1},
])
def test_invalid_provenance_assertions_are_rejected(evidence):
    with pytest.raises(ValueError):
        copies([cache_event()], **evidence)
