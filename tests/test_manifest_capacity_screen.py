import pytest

from sara_engine.evaluation.calendar_slot_ceiling import ArrivalCapacity, ReceiptDelayEnvelope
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

    report = _screen(
        entries, sealed=sealed, historical=historical, catalogue_scope=unread_scope(),
        current_receipt_bounds=unread_scope(), outcome_receipt_bounds=unread_scope(),
    )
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


@pytest.mark.parametrize("scale", [1, 1000])
def test_receipt_bounds_apply_to_each_role_even_in_uninspected_catalogue_time(scale):
    boundary = 600 * scale + 1
    stop = 2 * boundary
    options = {
        "fit_span": (0, boundary),
        "confirmation_span": (boundary, stop),
        "catalogue_scope": (),
        "ticks_per_second": scale,
    }
    entries = (_extent("known-only", stop - 1, stop),)
    # Only cutoff 0 and cutoff boundary leave a full expiry in their splits.
    # The fit outcome arrives at expiry, and the confirmation one tick late.
    outcomes = (
        ReceiptDelayEnvelope(300 * scale, 300 * scale + 1, 600 * scale, 300 * scale),
        ReceiptDelayEnvelope(boundary + 300 * scale, boundary + 300 * scale + 1,
                             minimum_delay=300 * scale + 1),
    )
    report = _screen(entries, outcome_receipt_bounds=outcomes, **options)
    assert report.fit == ArrivalCapacity(1, 1)
    assert report.confirmation == ArrivalCapacity(0, 0)
    report = _screen(
        entries, outcome_receipt_bounds=outcomes,
        current_receipt_bounds=(ReceiptDelayEnvelope(0, 1, minimum_delay=1),),
        **options,
    )
    assert report.fit == report.confirmation == ArrivalCapacity(0, 0)


def test_bounds_apply_only_to_their_role_when_a_tag_can_be_current_and_outcome():
    entries = (_extent("full", 0, 1802),)
    common = {
        "fit_span": (0, 901), "confirmation_span": (901, 1802),
        "catalogue_scope": ((0, 1802),), "cutoff_grid": (0, 300),
    }
    late = (ReceiptDelayEnvelope(300, 301, minimum_delay=301),)
    assert _screen(entries, **common).fit.cutoffs == 2
    assert _screen(entries, current_receipt_bounds=late, **common).fit.cutoffs == 1
    assert _screen(entries, outcome_receipt_bounds=late, **common).fit.cutoffs == 1
    assert _screen(entries, current_receipt_bounds=late, outcome_receipt_bounds=late, **common).fit.cutoffs == 0


def test_bound_can_cover_disjoint_candidate_intervals_and_cross_adjacent_splits():
    entries = tuple(_extent(str(t), t, t + 1) for t in (0, 300, 601, 901))
    late_on_both_outcomes = ReceiptDelayEnvelope(300, 902, available_not_before=1202)
    report = _screen(entries, outcome_receipt_bounds=(late_on_both_outcomes,))
    assert report.fit == report.confirmation == ArrivalCapacity(0, 0)
    # The bound still cannot make an exhaustively unlisted outcome possible.
    report = _screen(entries[1:], current_receipt_bounds=(ReceiptDelayEnvelope(0, 1),))
    assert report.fit == ArrivalCapacity(0, 0)
    assert report.confirmation == ArrivalCapacity(1, 1)


@pytest.mark.parametrize("phase, expected", [(0, 35_084), (900, 35_088)])
def test_hourly_batches_reproduce_feldbach_ceiling_with_locally_ready_current_records(phase, expected):
    boundary = 365 * SECONDS_PER_DAY
    stop = 731 * SECONDS_PER_DAY
    batches = []
    start = 0
    for completion in range(phase, stop + 3600, 3600):
        end = min(completion + 1, stop)
        batches.append(ReceiptDelayEnvelope(start, end, available_not_before=completion))
        if end == stop:
            break
        start = end
    report = _screen(
        (_extent("two-year-example", 0, stop),),
        fit_span=(0, boundary), confirmation_span=(boundary, stop),
        catalogue_scope=((0, stop),), cutoff_grid=(0, 300),
        sealed=(_extent("test", stop, stop + SECONDS_PER_DAY),),
        outcome_receipt_bounds=iter(reversed(batches)),
    )
    counts = [
        sum((phase - cutoff - 300) % 3600 <= 300 for cutoff in range(start, end - 600, 300))
        for start, end in ((0, boundary), (boundary, stop))
    ]
    assert report.fit == ArrivalCapacity(counts[0], 365)
    assert report.confirmation == ArrivalCapacity(counts[1], 366)
    assert sum(counts) == expected
    assert report.gates.status == "excluded"
    assert ("development_arrivals", expected, 70_212) in report.gates.checks


@pytest.mark.parametrize("bounds,error", [
    ([ReceiptDelayEnvelope(1, 601), ReceiptDelayEnvelope(0, 2)], "disjoint"),
    ([ReceiptDelayEnvelope(0, 1203)], "inside the registered development"),
    ([ReceiptDelayEnvelope(0, 1, minimum_delay=-1)], "nonnegative"),
    ([ReceiptDelayEnvelope(0, 1, available_not_before=True)], "integer receipt time"),
    ([ReceiptDelayEnvelope(False, 1)], "integer UTC span"),
])
def test_rejects_invalid_receipt_bounds(bounds, error):
    with pytest.raises(ValueError, match=error):
        _screen((_extent("candidate", 0, 1202),), current_receipt_bounds=bounds)


def test_rejects_receipt_bound_covering_gap_between_splits():
    with pytest.raises(ValueError, match="inside the registered development"):
        _screen(
            (_extent("fit", 0, 601),),
            confirmation_span=(700, 1301), catalogue_scope=(),
            outcome_receipt_bounds=(ReceiptDelayEnvelope(300, 901),),
        )


def test_original_outcome_must_be_in_the_same_placement():
    entries = tuple(_extent(str(tick), tick, tick + 1) for tick in (0, 300, 600))
    options = {"fit_span": (0, 901), "confirmation_span": (901, 1802), "catalogue_scope": ((0, 1802),)}
    exact = _screen(entries, placement_change_bounds=(300, 300), **options)
    assert exact.before.fit == ArrivalCapacity(0, 0)
    assert exact.after.fit == ArrivalCapacity(1, 1)  # The tag at the relocation belongs to the new placement.

    uncertain = _screen(entries, placement_change_bounds=(299, 301), **options)
    assert uncertain.before.fit == uncertain.after.fit == ArrivalCapacity(1, 1)
    assert uncertain.before.confirmation == uncertain.after.confirmation == ArrivalCapacity(0, 0)

    receipt_after_move = _screen(
        entries, placement_change_bounds=(301, 301),
        outcome_receipt_bounds=(ReceiptDelayEnvelope(300, 301, available_not_before=600),),
        **options,
    )
    assert receipt_after_move.before.fit == ArrivalCapacity(1, 1)


def test_unknown_catalogue_time_cannot_cross_placement_even_with_receipt_bounds():
    entries = (_extent("known-fit", 0, 1),)
    options = {"catalogue_scope": (), "placement_change_bounds": (601, 601)}
    report = _screen(entries, **options)
    assert report.before.fit == report.after.confirmation == ArrivalCapacity(1, 1)
    assert report.before.confirmation == report.after.fit == ArrivalCapacity(0, 0)

    delayed = _screen(entries, outcome_receipt_bounds=(ReceiptDelayEnvelope(901, 902, minimum_delay=301),), **options)
    assert delayed.before == report.before
    assert delayed.after.confirmation == ArrivalCapacity(0, 0)


def test_placement_gate_cannot_pool_fit_with_confirmation_from_another_placement():
    boundary = 180 * SECONDS_PER_DAY
    stop = 270 * SECONDS_PER_DAY
    entries = (_extent("candidate", 0, stop),)
    options = {"fit_span": (0, boundary), "confirmation_span": (boundary, stop), "catalogue_scope": ((0, stop),),
               "cutoff_grid": (0, 300)}
    assert _screen(entries, **options).gates.status == "not_ruled_out"
    report = _screen(entries, placement_change_bounds=(boundary, boundary), **options)
    assert report.status == "excluded"
    assert report.before.fit == ArrivalCapacity(51_838, 180)
    assert report.before.confirmation == report.after.fit == ArrivalCapacity(0, 0)
    assert report.after.confirmation == ArrivalCapacity(25_918, 90)
    for placement in (report.before, report.after):
        assert placement.gates.checks[0] == ("outer_utc_days", 270, 270)


def test_placement_envelope_does_not_bypass_lineage_or_seal_checks():
    entries = (_extent("first", 0, 300),)
    holdout = _extent("test", 601, 700, channel="other")
    with pytest.raises(ValueError, match="sealed interval"):
        _screen(entries, sealed=(holdout,), catalogue_scope=(), placement_change_bounds=(600, 600))
    report = _screen(entries + (_extent("overlapping", 0, 1202),), placement_change_bounds=(600, 600))
    assert report.lineage.status == "review_required"
    assert report.status == "lineage_hold"
    assert report.before is report.after is None
