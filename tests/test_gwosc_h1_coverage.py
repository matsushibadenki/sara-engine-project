from datetime import date

import pytest

from scripts.eval.gwosc_h1_coverage import RUNS, summarize, utc_midnight_gps


def metadata(run, segments):
    start, stop, _, _ = RUNS[run]
    return {"dataset": run, "id": "H1_DATA", "start": start, "end": stop, "segments": segments}


def test_o2_utc_days_use_the_2016_leap_second_and_exclusive_stops():
    midnight = utc_midnight_gps(date(2017, 1, 1))
    assert midnight == 1167264018
    assert midnight - utc_midnight_gps(date(2016, 12, 31)) == 86401
    result = summarize("O2", metadata("O2", [[midnight - 61, midnight]]))
    assert result["utc_dates_with_coverage"] == 1
    assert result["covered_seconds"] == 61
    assert result["cutoff_ceiling_at_60_second_spacing"] == 2
    assert result["trigger_processing_coverage_verified"] is False
    assert summarize("O2", metadata("O2", [[midnight - 1, midnight + 1]]))[
        "utc_dates_with_coverage"
    ] == 2


def test_metadata_can_bound_short_separated_spans_without_merging_them():
    start, _, _, _ = RUNS["O3a"]
    result = summarize("O3a", metadata("O3a", [[start, start + 1], [start + 3, start + 4]]))
    assert result["segments"] == 2
    assert result["utc_dates_with_coverage"] == 1
    assert result["cutoff_ceiling_at_60_second_spacing"] == 2


@pytest.mark.parametrize("segments", [
    [[1238166017, 1238166018]],
    [[1238166018, 1238166078], [1238166018, 1238166078]],
    [[1238166018, 1238166078], [1238166070, 1238166090]],
    [[1238166018.0, 1238166078]],
    [[1253977217, 1253977219]],
])
def test_rejects_out_of_scope_or_invalid_spans(segments):
    with pytest.raises(ValueError, match="GPS endpoint|within the development run"):
        summarize("O3a", metadata("O3a", segments))


def test_rejects_other_run_or_timeline():
    with pytest.raises(ValueError, match="fixed development run"):
        summarize("O3a", metadata("O2", []))
    wrong_instrument = {**metadata("O3a", []), "id": "L1_DATA"}
    with pytest.raises(ValueError, match="H1_DATA timeline"):
        summarize("O3a", wrong_instrument)
