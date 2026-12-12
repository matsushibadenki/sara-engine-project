import pytest

from sara_engine.evaluation.calendar_slot_ceiling import ArrivalCapacity
from sara_engine.evaluation.manifest_capacity_screen import screen_manifest_capacity
from sara_engine.evaluation.source_lineage import NativeSourceExtent


SECONDS_PER_DAY = 86_400


def _extent(entry_id, start, stop, *, deployment="deployment", channel="channel"):
    return NativeSourceExtent(entry_id, deployment, channel, (start, stop))


def _screen(development, **options):
    defaults = {
        "fit_span": (0, 601),
        "confirmation_span": (601, 1202),
        "catalogue_scope": ((0, 1202),),
        "sealed": (),
        "historical": (),
    }
    return screen_manifest_capacity(development=development, **(defaults | options))


@pytest.mark.parametrize("scale", [1, 1000])
def test_requires_exact_native_outcome_at_each_split_boundary(scale):
    fit_stop = 600 * scale + 1
    confirmation_stop = fit_stop + 600 * scale + 1
    development = (
        _extent("fit-current", 0, 1),
        _extent("fit-exact", 300 * scale, 300 * scale + 1),
        _extent("confirmation-current", fit_stop, fit_stop + 1),
        _extent("confirmation-wrong-tick", fit_stop + 300 * scale + 1, fit_stop + 300 * scale + 2),
    )
    report = _screen(
        iter(development),
        fit_span=(0, fit_stop),
        confirmation_span=(fit_stop, confirmation_stop),
        catalogue_scope=((0, confirmation_stop),),
        ticks_per_second=scale,
    )
    assert report.fit == ArrivalCapacity(1, 1)
    assert report.confirmation == ArrivalCapacity(0, 0)
    assert report.lineage.status == "clear_in_manifest"
    assert report.gates.status == "excluded"
    assert report.gates.checks[0] == ("outer_utc_days", 1, 270)


def test_clips_a_common_export_at_fit_boundary_and_requires_expiry_inside_each_split():
    report = _screen(
        (_extent("common-export", 0, 1201),),
        fit_span=(0, 600), confirmation_span=(600, 1201), catalogue_scope=((0, 1201),),
    )
    assert report.fit == ArrivalCapacity(0, 0)
    assert report.confirmation == ArrivalCapacity(1, 1)


def test_absence_outside_evidenced_catalogue_scope_leaves_outcome_possible():
    entries = (_extent("fit-current", 0, 1), _extent("confirmation", 601, 1202))
    fully_listed = _screen(entries)
    incomplete = _screen(entries, catalogue_scope=((0, 300), (301, 1202)))
    assert fully_listed.fit == ArrivalCapacity(0, 0)
    assert incomplete.fit == ArrivalCapacity(1, 1)
    assert fully_listed.confirmation == incomplete.confirmation == ArrivalCapacity(1, 1)


@pytest.mark.parametrize("tick", [0, 300, 601, 901])
def test_unlisted_current_or_outcome_cannot_use_a_sealed_tick(tick):
    entries = tuple(_extent(str(t), t, t + 1) for t in (0, 300, 601, 901) if t != tick)
    scope = [(tick + 1, 1202)]
    if tick:
        scope.append((0, tick))
    assert _screen(entries, catalogue_scope=scope).gates is not None
    seal = _extent("withheld", tick, tick + 1, channel="other")
    with pytest.raises(ValueError, match="sealed interval.*withheld"):
        _screen(entries, sealed=iter([seal]), catalogue_scope=scope)


def test_seals_between_splits_or_on_other_deployments_do_not_block_capacity():
    report = _screen(
        (_extent("first", 0, 1),),
        confirmation_span=(700, 1301),
        catalogue_scope=(),
        sealed=iter([_extent("gap", 601, 700), _extent("unrelated", 300, 301, deployment="other")]),
    )
    assert report.fit == report.confirmation == ArrivalCapacity(1, 1)


@pytest.mark.parametrize("case", ["alternate", "sealed", "reused", "unresolved"])
def test_lineage_holds_before_consulting_the_catalogue_scope(case):
    entries = (_extent("candidate", 0, 1202),)
    sealed = ()
    historical = ()
    if case == "alternate":
        entries += (_extent("mirror", 300, 800),)
    elif case == "sealed":
        sealed = (_extent("withheld", 1201, 1400, channel="another-channel"),)
    elif case == "reused":
        historical = (NativeSourceExtent("earlier-deployment", "deployment", None, None),)
    else:
        entries = (entries[0]._replace(utc_span=None),)

    def unread_scope():
        pytest.fail("Capacity was evaluated before clearing lineage")
        yield ()

    report = _screen(entries, sealed=sealed, historical=historical, catalogue_scope=unread_scope())
    assert report.lineage.status == ("unresolved" if case == "unresolved" else "review_required")
    assert report.fit is report.confirmation is report.gates is None


@pytest.mark.parametrize("period,expected_status,arrivals", [(300, "not_ruled_out", 77_756), (70, "excluded", 0)])
def test_uses_fixed_numeric_gates_with_an_exact_shared_grid(period, expected_status, arrivals):
    boundary = 180 * SECONDS_PER_DAY
    stop = 270 * SECONDS_PER_DAY
    report = _screen(
        (_extent("development", 0, stop),),
        fit_span=(0, boundary),
        confirmation_span=(boundary, stop),
        catalogue_scope=((0, stop),),
        sealed=(_extent("test-period", stop, stop + SECONDS_PER_DAY),),
        cutoff_grid=(0, period),
    )
    checks = {check.condition: (check.ceiling, check.minimum) for check in report.gates.checks}
    assert report.gates.status == expected_status
    assert checks["outer_utc_days"] == (270, 270)
    assert checks["fit_utc_days"] == (180 if arrivals else 0, 180)
    assert checks["development_arrivals"] == (arrivals, 70_212)
    assert checks["fit_positive_arrivals"] == (report.fit.cutoffs, 500)
    assert checks["confirmation_negative_utc_days"] == (report.confirmation.utc_days, 10)


def test_counts_distinct_utc_dates_and_leaves_gap_between_splits_outside_development():
    start = -601
    next_split = 3 * SECONDS_PER_DAY
    report = _screen(
        (_extent("fit", start, 0), _extent("confirmation", next_split, next_split + 601)),
        fit_span=(start, 0), confirmation_span=(next_split, next_split + 601),
        catalogue_scope=((start, 0), (next_split, next_split + 601)),
    )
    assert report.fit == report.confirmation == ArrivalCapacity(1, 1)
    assert report.gates.checks[0] == ("outer_utc_days", 2, 270)


@pytest.mark.parametrize("second", [
    _extent("different-channel", 601, 1202, channel="different"),
    _extent("different-deployment", 601, 1202, deployment="different"),
])
def test_rejects_pooling_even_when_lineage_has_no_interval_overlap(second):
    entries = (_extent("fit", 0, 601), second)
    with pytest.raises(ValueError, match="single native deployment and channel"):
        _screen(entries)


@pytest.mark.parametrize("options", [
    {"fit_span": (0, 602)},
    {"confirmation_span": (-1, 0)},
    {"fit_span": (False, 601)},
])
def test_rejects_noninteger_overlapping_or_reversed_splits(options):
    with pytest.raises(ValueError, match="UTC span|chronological disjoint"):
        _screen((_extent("entry", 0, 1202),), **options)


@pytest.mark.parametrize("entry,scope", [
    (_extent("entry", 0, 1203), ((0, 1202),)),
    (_extent("entry", 0, 1202), ((0, 1203),)),
    (_extent("entry", -1, 1202), ((0, 1202),)),
])
def test_rejects_export_or_exhaustiveness_claim_outside_development(entry, scope):
    with pytest.raises(ValueError, match="inside the registered development windows"):
        _screen((entry,), catalogue_scope=scope)
