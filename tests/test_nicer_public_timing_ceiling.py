import base64
import struct

import pytest

from scripts.eval.nicer_public_timing_ceiling import summarize


def catalogue(*, bad_row=None, extra_status="", drop_last=False):
    rows = []
    for start_day, count in [(58484, 199), (59215, 211)]:
        for offset in range(count):
            day = start_day + offset
            obsid = f"{day:010}".encode()
            rows.append((14, b"PSR_J0030+0451", 10, obsid, day, day + 0.25, day + 14))
    if bad_row is not None:
        rows[0] = bad_row(rows[0])
    if drop_last:
        rows.pop()
    binary = base64.b64encode(b"".join(struct.pack(">i14si10sddi", *row) for row in rows)).decode()
    return f"""<VOTABLE xmlns="http://www.ivoa.net/xml/VOTable/v1.3">
    <RESOURCE type="results">
      <INFO name="QUERY_STATUS" value="OK"/>
      <TABLE>
        <FIELD name="name" datatype="char"/><FIELD name="obsid" datatype="char"/>
        <FIELD name="time" datatype="double"/><FIELD name="end_time" datatype="double"/>
        <FIELD name="public_date" datatype="int"/>
        <DATA><BINARY><STREAM encoding="base64">{binary}</STREAM></BINARY></DATA>
      </TABLE>
      {extra_status}
    </RESOURCE></VOTABLE>""".encode()


def test_nicer_public_date_excludes_only_the_public_path():
    report = summarize(catalogue())
    assert report["required_arrivals"] == 70212
    for split, count in (("fit", 199), ("confirmation", 211)):
        summary = report["splits"][split]
        assert summary == {
            "sequences": count,
            "public_archive_arrival_ceiling": 0,
            "public_archive_ceiling_below_target": True,
            "arrival_ceiling_if_timing_unknown": 356 * count,
        }


@pytest.mark.parametrize("metadata,error", [
    (lambda: catalogue(extra_status='<INFO name="QUERY_STATUS" value="OVERFLOW"/>'), "complete"),
    (lambda: catalogue(drop_last=True), "catalogue size"),
    (lambda: catalogue(bad_row=lambda row: (*row[:1], b"OTHER_TARGET  ", *row[2:])), "fixed target"),
    (lambda: catalogue(bad_row=lambda row: (*row[:3], b"0000058485", *row[4:])), "unique"),
    (lambda: catalogue(bad_row=lambda row: (*row[:4], 59214.5, 59215.5, 59230)), "development split"),
    (lambda: catalogue(bad_row=lambda row: (*row[:4], 59945.0, 59945.5, 59960)), "development split"),
    (lambda: catalogue(bad_row=lambda row: (*row[:6], -2147483648)), "public release day"),
])
def test_nicer_refuses_incomplete_or_out_of_scope_metadata(metadata, error):
    with pytest.raises(ValueError, match=error):
        summarize(metadata())
