import struct
from datetime import date

import pytest

from sara_engine.evaluation.cardington_support_audit import EPOCH, FILL, LAYOUT, SplitAudit, decode, url


def arrays(day, flag=0):
    start = (day - EPOCH).days * 24
    return [
        [start + (index + .5) / 60 for index in range(1440)],
        [start + (index + offset) / 60 for index in range(1440) for offset in (0, 1)],
        [FILL] * 1440,
        [flag] * 1440,
    ]


def projection(values):
    declarations = [f"{kind} {name}{shape};" for kind, name, shape, _, _ in LAYOUT]
    header = "\n".join(["Dataset {", *declarations, "} synthetic;", "Data:", ""])
    return header.encode() + b"".join(
        struct.pack(f">II{count}{code}", count, count, *items)
        for (_, _, _, code, count), items in zip(LAYOUT, values)
    )


def test_projection_and_transport_scope():
    day = date(2022, 1, 1)
    body = projection(arrays(day))
    assert decode(body) == arrays(day)
    assert ".nc.dods?time,time_bnds,visibility_cs125_2m,qc_flag_visibility_cs125_2m" in url(day)
    for malformed in (body[:-1], body + b"0", body.replace(b"Float32", b"Float64")):
        with pytest.raises(ValueError):
            decode(malformed)
    with pytest.raises(ValueError, match="outside"):
        url(date(2024, 1, 1))


@pytest.mark.parametrize(("field", "value", "message"), [
    (1, 0, "UTC grid"), (3, 9, "Unknown QC"),
])
def test_bad_grid_and_flags(field, value, message):
    day = date(2022, 1, 1)
    inputs = arrays(day)
    inputs[field][0] = value
    with pytest.raises(ValueError, match=message):
        SplitAudit(2022).add(day, inputs)


def test_delayed_outcomes_and_unavailable_gap():
    audit = SplitAudit(2022)
    for index in range(8):
        day = date(2022, 1, 1 + index)
        inputs = arrays(day)
        if index in (0, 7):
            first, outcome = (0, 1) if index == 0 else (3, 2)
            inputs[2][:13] = [first] + [2] * 11 + [outcome]
            inputs[3][:13] = [1] * 13
        else:
            inputs[2][:13] = [2] * 13
            inputs[3][:13] = [1] * 12 + [7]
        audit.add(day, inputs)
    report = audit.report()
    assert report["eligible"] == 2
    assert report["positive"] == report["negative"] == 1
    assert report["repeated_keys"] == report["opposing_keys"] == 1
    assert report["opposing_keys_4"] == 0
    assert report["flags"][7] == 6


def test_midnight_keeps_history_and_attributes_cutoff_date():
    audit = SplitAudit(2022)
    day, following = date(2022, 1, 1), date(2022, 1, 2)
    first, second = arrays(day), arrays(following)
    first[2][-9:], first[3][-9:] = [2] * 9, [1] * 9
    second[2][:4], second[3][:4] = [1] * 4, [1] * 4
    audit.add(day, first)
    audit.add(following, second)
    assert audit.report()["positive"] == 1
    assert audit.dates[True] == {day}


def test_only_finite_physical_good_readings_count():
    day = date(2023, 1, 1)
    inputs = arrays(day)
    inputs[2][:8] = [0, 75, FILL, float("nan"), 76, 1, 1, 1]
    inputs[3][:8] = [1, 1, 1, 1, 1, 2, 7, 8]
    audit = SplitAudit(2023)
    audit.add(day, inputs)
    report = audit.report()
    assert report["measured"] == 2
    assert report["invalid_good"] == 3
    assert report["fills"] == 1433
    assert report["eligible"] == 0
    assert report["flags"][2] == report["flags"][7] == report["flags"][8] == 1
