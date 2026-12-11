from itertools import product

import pytest

from sara_engine.evaluation.source_lineage import NativeSourceExtent, screen_source_lineage


def test_reports_native_overlap_for_alternate_exports_and_keeps_sealed_boundaries():
    raw = NativeSourceExtent("raw", "deployment-a", "channel-1", (0, 20))
    subset = NativeSourceExtent("subset", "deployment-a", "channel-1", (1, 3))
    adjacent = NativeSourceExtent("daily", "deployment-a", "channel-1", (20, 23))
    another_channel = NativeSourceExtent("derived", "deployment-a", "channel-2", (0, 20))
    separate = NativeSourceExtent("separate", "deployment-b", "channel-1", (0, 20))
    holdout = NativeSourceExtent("holdout", "deployment-a", "channel-3", (22, 25))
    later = NativeSourceExtent("later", "deployment-a", None, (23, 30))
    unrelated = NativeSourceExtent("unrelated", "deployment-c", None, (0, 23))
    development = (raw, subset, adjacent, another_channel, separate)
    sealed = (holdout, later, unrelated)
    report = screen_source_lineage(development=iter(development), sealed=iter(sealed), historical=())

    assert report.status == "review_required"
    assert report.development_overlaps == (("raw", "subset", (1, 3)),)
    assert report.sealed_overlaps == (("daily", "holdout", (22, 23)),)
    assert report.reused_deployments == ()
    assert report.unresolved_entries == ()
    assert report == screen_source_lineage(
        development=reversed(development), sealed=reversed(sealed), historical=(),
    )


def test_reports_historical_deployment_reuse_with_unknown_or_different_channel_and_dates():
    current = NativeSourceExtent("current", "deployment-a", "channel-2", (40, 50))
    older = NativeSourceExtent("previous-study", "deployment-a", "channel-1", (0, 10))
    assignment = NativeSourceExtent("previous-assignment", "deployment-a", None, None)
    other = NativeSourceExtent("other", "deployment-b", None, None)
    report = screen_source_lineage(development=(current,), sealed=(), historical=(older, assignment, other))
    assert report.status == "review_required"
    assert report.reused_deployments == ("deployment-a",)
    assert report.development_overlaps == report.sealed_overlaps == report.unresolved_entries == ()


def test_reports_unresolved_deployment_channel_and_time_without_inventing_overlaps():
    current = NativeSourceExtent("current", "deployment-a", "channel-1", (0, 10))
    unknown_channel = NativeSourceExtent("unknown-channel", "deployment-a", None, (1, 2))
    unknown_origin = NativeSourceExtent("unknown-origin", None, "channel-1", (1, 2))
    sealed = NativeSourceExtent("unknown-sealed-time", "deployment-a", None, None)
    past = NativeSourceExtent("unknown-past-origin", None, None, None)
    report = screen_source_lineage(
        development=(current, unknown_channel, unknown_origin), sealed=(sealed,), historical=(past,),
    )
    assert report.status == "unresolved"
    assert report.development_overlaps == report.sealed_overlaps == report.reused_deployments == ()
    assert report.unresolved_entries == (
        "unknown-channel", "unknown-origin", "unknown-past-origin", "unknown-sealed-time",
    )


def test_unknown_development_time_does_not_erase_known_historical_reuse():
    development = NativeSourceExtent("current", "deployment-a", "channel-1", None)
    history = NativeSourceExtent("previous", "deployment-a", None, None)
    report = screen_source_lineage(development=(development,), sealed=(), historical=(history,))
    assert report.status == "review_required"
    assert report.reused_deployments == ("deployment-a",)
    assert report.unresolved_entries == ("current",)


def test_clear_result_is_scoped_to_manifest_with_disjoint_native_extents():
    fit = NativeSourceExtent("fit", "deployment-a", "channel-1", (0, 10))
    confirmation = NativeSourceExtent("confirmation", "deployment-a", "channel-1", (10, 15))
    sealed = NativeSourceExtent("sealed", "deployment-a", None, (15, 20))
    other_history = NativeSourceExtent("past", "deployment-b", None, None)
    report = screen_source_lineage(development=(fit, confirmation), sealed=(sealed,), historical=(other_history,))
    assert report.status == "clear_in_manifest"
    assert report == ((), (), (), ())


def test_matches_exhaustive_tick_intersections_for_both_overlap_roles():
    spans = [(start, stop) for start in range(-1, 4) for stop in range(start + 1, 5)]
    for left, right in product(spans, repeat=2):
        ticks = sorted(set(range(*left)) & set(range(*right)))
        expected = (("left", "right", (ticks[0], ticks[-1] + 1)),) if ticks else ()
        first = NativeSourceExtent("left", "deployment", "channel", left)
        second = NativeSourceExtent("right", "deployment", "channel", right)
        assert screen_source_lineage(
            development=(first, second), sealed=(), historical=(),
        ).development_overlaps == expected
        assert screen_source_lineage(
            development=(first,), sealed=(second,), historical=(),
        ).sealed_overlaps == expected


@pytest.mark.parametrize("bad", [
    ("entry", "deployment", "channel", (0, 1)),
    NativeSourceExtent("", "deployment", "channel", (0, 1)),
    NativeSourceExtent("entry", "", "channel", (0, 1)),
    NativeSourceExtent("entry", "deployment", 1, (0, 1)),
    NativeSourceExtent("entry", "deployment", "channel", (0, 0)),
    NativeSourceExtent("entry", "deployment", "channel", (1, 0)),
    NativeSourceExtent("entry", "deployment", "channel", (True, 2)),
    NativeSourceExtent("entry", "deployment", "channel", (0, 1.0)),
    NativeSourceExtent("entry", "deployment", "channel", (0, None)),
    NativeSourceExtent("entry", "deployment", "channel", [0, 1]),
])
def test_rejects_malformed_extents(bad):
    with pytest.raises(ValueError):
        screen_source_lineage(development=(bad,), sealed=(), historical=())


def test_rejects_empty_development_and_duplicate_ids_across_roles():
    with pytest.raises(ValueError, match="nonempty development"):
        screen_source_lineage(development=(), sealed=(), historical=())
    entry = NativeSourceExtent("entry", "deployment", "channel", (0, 1))
    with pytest.raises(ValueError, match="unique catalogue entry IDs"):
        screen_source_lineage(development=(entry,), sealed=(), historical=(entry,))
