from datetime import datetime

import pytest

from sara_engine.evaluation.hartheim_support_audit import FIELDS, STEP, audit, gates


def body(*runs):
    rows = [",".join(("From (UTC)", "To UTC", *FIELDS))]
    for start, values in runs:
        for index, value in enumerate(values):
            left = start + index * STEP
            fields = value if isinstance(value, tuple) else (value, 0, 0)
            rows.append(",".join(map(str, (left, left + STEP, *fields))))
    return "\n".join(rows).encode()


def test_exact_state_opposing_outcomes_and_quality():
    result = audit(body(
        (datetime(2024, 1, 1), [0] + [2] * 7 + [1]),
        (datetime(2024, 1, 8), [3] + [2] * 7 + [2]),
        (datetime(2024, 2, 29), [(2, 1, 0), (2, 0, 1), (-9999, 0, 0)]),
    ), 2024)
    assert result["absent_rows"] == 52_704 - 21
    assert result["measured"] == 18
    assert result["unavailable"] == 3
    assert result["positive_fill"] == result["positive_missing"] == result["invalid_fields"] == 1
    assert result["eligible"] == 2
    assert result["positive"] == result["negative"] == 1
    assert result["repeated_keys"] == result["opposing_keys"] == 1
    assert result["opposing_keys_4"] == result["opposing_keys_80"] == 0


def test_missing_row_and_unmeasured_break_window():
    result = audit(body(
        (datetime(2023, 1, 1), [2] * 8),
        (datetime(2023, 1, 1, 2), [2] * 8 + [(2, 0, "NaN")] + [2] * 8),
    ), 2023)
    assert result["eligible"] == 0


@pytest.mark.parametrize("start", [datetime(2025, 1, 1), datetime(2024, 1, 1, 0, 1)])
def test_split_and_grid_violation(start):
    with pytest.raises(ValueError, match="UTC interval"):
        audit(body((start, [2])), 2024)


def test_last_interval_allowed_and_duplicate_rejected():
    last = datetime(2024, 12, 31, 23, 50)
    assert audit(body((last, [2])), 2024)["rows"] == 1
    with pytest.raises(ValueError, match="overlapping"):
        audit(body((last, [2]), (last, [2])), 2024)


def test_gates_at_boundary():
    fit = dict(eligible_dates=180, eligible=35_106, positive=500, negative=500,
               positive_dates=20, negative_dates=20, opposing_keys_4=10)
    confirmation = dict(fit, positive=200, negative=200, positive_dates=10, negative_dates=10)
    assert all(gates(fit, confirmation).values())
    assert not any(gates(dict(fit, eligible_dates=179, eligible=35_105, positive=499,
                             opposing_keys_4=9), confirmation).values())
