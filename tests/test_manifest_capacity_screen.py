import pytest

from sara_engine.evaluation.calendar_slot_ceiling import ArrivalCapacity, ObservationGrid, ReceiptDelayEnvelope
from sara_engine.evaluation.manifest_capacity_screen import (
    OutcomeBatchSchedule,
    OutcomeSnapshot,
    OutcomeSnapshotBudget,
    ReceiptBatchSchedule,
    screen_manifest_capacity,
)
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


def test_dated_grids_keep_unknown_periods_possible_and_share_spacing_across_epochs():
    report = _screen(
        (_extent("fit", 0, 1000),),
        fit_span=(0, 1000), confirmation_span=(1000, 2000),
        catalogue_scope=((0, 2000),),
        observation_grids=(ObservationGrid(0, 1, 0, 1000), ObservationGrid(1, 1000, 0, 100)),
    )
    assert report.fit == ArrivalCapacity(4, 1)

    unverified = _screen(
        (_extent("fit", 0, 1800),),
        fit_span=(0, 1800), confirmation_span=(1800, 3600),
        catalogue_scope=((0, 3600),),
        observation_grids=(ObservationGrid(0, 650, 0, 300),),
    )
    assert unverified.fit == ArrivalCapacity(12, 1)

    same_date = _screen(
        (_extent("fit", 0, 1800),),
        fit_span=(0, 1800), confirmation_span=(1800, 3600),
        catalogue_scope=((0, 3600),),
        observation_grids=(
            ObservationGrid(0, 1, 0, SECONDS_PER_DAY),
            ObservationGrid(1, 1800, 0, 300),
        ),
    )
    assert same_date.fit == ArrivalCapacity(4, 1)


@pytest.mark.parametrize(("outcome_phase", "count"), [(10, 1), (11, 0)])
def test_dated_grid_pair_requires_compatible_timestamp_phases(outcome_phase, count):
    report = _screen(
        (_extent("fit", -310, 600),),
        fit_span=(-310, 600), confirmation_span=(600, 1500), catalogue_scope=((-310, 1500),),
        observation_grids=(
            ObservationGrid(-310, 0, 70, 120),
            ObservationGrid(0, 600, outcome_phase, 150),
        ),
    )
    assert report.fit == ArrivalCapacity(count, count)


@pytest.mark.parametrize(("gap", "exhaustive", "expected"), [(30, True, 0), (31, True, 1), (30, False, 1)])
def test_full_history_distinguishes_native_gaps_from_off_grid_or_unlisted_ticks(gap, exhaustive, expected):
    options = dict(
        fit_span=(0, 811), confirmation_span=(811, 1622),
        catalogue_scope=((0, 1622),) if exhaustive else ((0, gap), (gap + 1, 1622)),
        cutoff_grid=(0, 30), require_full_history=True,
    )
    entries = (_extent("before-gap", 0, gap), _extent("after-gap", gap + 1, 811))
    assert _screen(entries, **options).fit == ArrivalCapacity(expected, expected)
    assert _screen(entries, **(options | {"require_full_history": False})).fit == ArrivalCapacity(4, 1)


@pytest.mark.parametrize(("second_anchor", "expected"), [(30, 1), (15, 0)])
def test_full_history_combines_only_adjacent_grids_with_the_same_phase(second_anchor, expected):
    report = _screen(
        (_extent("development", 0, 1622),),
        fit_span=(0, 811), confirmation_span=(811, 1622), catalogue_scope=((0, 1622),),
        observation_grids=(ObservationGrid(0, 420, 0, 30), ObservationGrid(420, 1622, second_anchor, 30)),
        require_full_history=True,
    )
    assert report.fit == ArrivalCapacity(expected, expected)


@pytest.mark.parametrize("delay", [300, 301])
def test_full_history_keeps_inclusive_outcome_deadline_and_allows_gaps_during_the_wait(delay):
    report = _screen(
        (_extent("history", 0, 211), _extent("outcome", 510, 511)),
        fit_span=(0, 811), confirmation_span=(811, 1622), catalogue_scope=((0, 1622),),
        cutoff_grid=(0, 30), require_full_history=True,
        outcome_receipt_bounds=(ReceiptDelayEnvelope(510, 511, minimum_delay=delay),),
    )
    assert report.fit == ArrivalCapacity(301 - delay, 301 - delay)


@pytest.mark.parametrize(("tag", "delay", "ready", "expected"), [
    (180, 30_000, 210_000, 1),
    (180, 30_001, 210_000, 0),
    (180, 30_000, 210_001, 0),
    (0, 210_000, None, 1),
    (0, 210_001, None, 0),
    (181, 500_000, 900_000, 1),
    (210, 500_000, 900_000, 1),
    (510, 500_000, 900_000, 1),
])
def test_full_history_receipt_bounds_use_the_age_of_each_earlier_native_tag(tag, delay, ready, expected):
    report = _screen(
        (_extent("history", 0, 210_001), _extent("outcome", 510_000, 510_001)),
        fit_span=(0, 810_001), confirmation_span=(810_001, 1_620_002),
        catalogue_scope=((0, 1_620_002),),
        ticks_per_second=1000, cutoff_grid=(0, 30_000), require_full_history=True,
        history_receipt_bounds=(ReceiptDelayEnvelope(tag * 1000, tag * 1000 + 1, ready, delay),),
    )
    assert report.fit == ArrivalCapacity(expected, expected)


def test_full_history_excludes_late_backfill_and_keeps_unbounded_history_possible():
    entries = (_extent("development", 0, 2402),)
    options = dict(
        fit_span=(0, 1201), confirmation_span=(1201, 2402), catalogue_scope=((0, 2402),),
        observation_grids=(ObservationGrid(0, 2402, 0, 30),), require_full_history=True,
    )
    baseline = _screen(entries, **options)
    delayed = _screen(
        entries, **options, history_receipt_bounds=(ReceiptDelayEnvelope(0, 210, available_not_before=390),),
    )
    assert baseline.fit == ArrivalCapacity(7, 1)
    assert delayed.fit == ArrivalCapacity(4, 1)
    assert delayed.confirmation == baseline.confirmation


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
        current_batch_schedules=unread_scope(), outcome_batch_schedules=unread_scope(),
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


@pytest.mark.parametrize(("period", "scale", "delay", "maximum_snapshots", "ceiling"), [
    (300, 1, 0, 180, 360),
    (300, 1, 1, 180, 180),
    (300, 1000, 300_000, 180, 180),
    (300, 1000, 300_001, 180, 0),
    (60, 1, 0, 180, 1080),
    (60, 1, 0, 0, 0),
    (None, 1, 1, 180, 900),
])
def test_snapshot_budget_jointly_bounds_splits_and_support(period, scale, delay, maximum_snapshots, ceiling):
    boundary = 180 * SECONDS_PER_DAY * scale
    stop = 270 * SECONDS_PER_DAY * scale
    report = _screen(
        (_extent("development", 0, stop),),
        fit_span=(0, boundary), confirmation_span=(boundary, stop),
        catalogue_scope=((0, stop),),
        cutoff_grid=None if period is None else (0, period * scale),
        ticks_per_second=scale,
        outcome_snapshot_budget=OutcomeSnapshotBudget(maximum_snapshots, delay),
    )
    assert report.fit == ArrivalCapacity(ceiling, min(180, ceiling))
    assert report.confirmation == ArrivalCapacity(ceiling, min(90, ceiling))
    assert ("development_arrivals", ceiling, 70_212) in report.gates.checks
    assert ("fit_positive_arrivals", ceiling, 500) in report.gates.checks
    assert report.gates.status == "excluded"


def test_shared_snapshot_budget_can_exclude_when_neither_split_ceiling_does():
    boundary = 180 * SECONDS_PER_DAY
    stop = 270 * SECONDS_PER_DAY
    report = _screen(
        (_extent("development", 0, stop),),
        fit_span=(0, boundary), confirmation_span=(boundary, stop),
        catalogue_scope=((0, stop),), cutoff_grid=(0, 300),
        outcome_snapshot_budget=OutcomeSnapshotBudget(35_000, 0),
    )
    assert report.fit.cutoffs + report.confirmation.cutoffs == 77_756
    assert [check.condition for check in report.gates.checks if check.ceiling < check.minimum] == [
        "development_arrivals",
    ]
    assert ("development_arrivals", 70_000, 70_212) in report.gates.checks


@pytest.mark.parametrize("scale", [1, 1000])
def test_exhaustive_snapshots_combine_receivers_on_the_original_tag(scale):
    boundary = SECONDS_PER_DAY * scale
    stop = 2 * boundary
    snapshots = (
        OutcomeSnapshot(900 * scale, 0),
        OutcomeSnapshot(600 * scale, 300 * scale),
        OutcomeSnapshot(300 * scale, 300 * scale + 1),
        OutcomeSnapshot(900 * scale, 0),
        OutcomeSnapshot(boundary + 600 * scale, 1),
    )
    report = _screen(
        (_extent("development", 0, stop),),
        fit_span=(0, boundary), confirmation_span=(boundary, stop),
        catalogue_scope=((0, stop),), cutoff_grid=(0, 300 * scale),
        ticks_per_second=scale, outcome_snapshots=iter(snapshots),
    )
    assert report.fit == ArrivalCapacity(2, 1)
    assert report.confirmation == ArrivalCapacity(1, 1)


def test_snapshot_windows_intersect_with_catalogue_and_global_receipt_constraints():
    split = 1501
    stop = 2 * split
    entries = (_extent("fit", 0, 901), _extent("confirmation", split, stop))
    report = _screen(
        entries, fit_span=(0, split), confirmation_span=(split, stop),
        catalogue_scope=((0, stop),), cutoff_grid=(0, 300),
        outcome_snapshots=[OutcomeSnapshot(900, 0), OutcomeSnapshot(1200, 1), OutcomeSnapshot(2100, 1)],
        outcome_receipt_bounds=[ReceiptDelayEnvelope(600, 601, minimum_delay=301)],
        outcome_batch_schedules=[ReceiptBatchSchedule(900, 901, 900, 1200, 300)],
    )
    assert report.fit == ArrivalCapacity(1, 1)
    assert report.confirmation == ArrivalCapacity(1, 1)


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


@pytest.mark.parametrize("period,phase,delay,expected", [
    (1200, 0, 0, 105_260),  # Portland, instantaneous completion sensitivity.
    (1200, 0, 1, 52_630),  # Portland, payload fixed before positive completion.
    (900, 0, 1, 70_174),  # Falls Church, aligned snapshots with positive completion.
    (3600, 900, 0, 35_088),  # Feldbach, two tags per snapshot at this phase.
])
def test_periodic_outcome_batches_match_the_fixed_historical_scenarios(period, phase, delay, expected):
    boundary = 365 * SECONDS_PER_DAY
    stop = 731 * SECONDS_PER_DAY
    splits = ((0, boundary), (boundary, stop))
    report = _screen(
        (_extent("scenario", 0, stop),),
        fit_span=splits[0], confirmation_span=splits[1], catalogue_scope=((0, stop),),
        sealed=(_extent("test", stop, stop + SECONDS_PER_DAY),), cutoff_grid=(0, 300),
        outcome_batch_schedules=(OutcomeBatchSchedule(0, stop, phase, period, delay),),
    )
    counts = []
    for start, end in splits:
        count = 0
        for cutoff in range(start, end - 600, 300):
            outcome = cutoff + 300
            next_snapshot = phase + ((outcome - phase + period - 1) // period) * period
            count += next_snapshot + delay <= cutoff + 600
        counts.append(count)

    assert report.fit == ArrivalCapacity(counts[0], 365)
    assert report.confirmation == ArrivalCapacity(counts[1], 366)
    assert sum(counts) == expected
    assert ("development_arrivals", expected, 70_212) in report.gates.checks
    assert report.gates.status == ("excluded" if expected < 70_212 else "not_ruled_out")


@pytest.mark.parametrize("ticks_per_second", [1, 1000])
def test_combines_periodic_batches_with_exact_tags_gaps_and_manual_receipt_bounds(ticks_per_second):
    scale = ticks_per_second
    splits = ((-900 * scale, 901 * scale), (1201 * scale, 3601 * scale))
    extents = ((-900 * scale, 600 * scale), (601 * scale, 901 * scale), splits[1])
    schedules = (
        OutcomeBatchSchedule(-900 * scale, 600 * scale, -301 * scale, 900 * scale, scale),
        OutcomeBatchSchedule(1201 * scale, 2101 * scale, 1500 * scale, scale, 300 * scale),
        OutcomeBatchSchedule(2401 * scale, 3301 * scale, 2700 * scale, 900 * scale, 301 * scale),
    )
    late_current = (0, 1)
    late_outcome = (1800 * scale, 1801 * scale)
    report = _screen(
        tuple(_extent(str(index), *span) for index, span in enumerate(extents)),
        fit_span=splits[0], confirmation_span=splits[1], catalogue_scope=splits,
        cutoff_grid=(0, 300 * scale), ticks_per_second=scale,
        outcome_batch_schedules=reversed(schedules),
        current_receipt_bounds=(ReceiptDelayEnvelope(*late_current, minimum_delay=1),),
        outcome_receipt_bounds=(ReceiptDelayEnvelope(*late_outcome, minimum_delay=300 * scale + 1),),
    )
    expected = []
    for start, stop in splits:
        count = 0
        first_tag = ((start + 300 * scale - 1) // (300 * scale)) * 300 * scale
        for tag in range(first_tag, stop - 600 * scale, 300 * scale):
            outcome = tag + 300 * scale
            if late_current[0] <= tag < late_current[1] or late_outcome[0] <= outcome < late_outcome[1]:
                continue
            if not all(any(a <= tick < b for a, b in extents) for tick in (tag, outcome)):
                continue
            for schedule in schedules:
                if schedule.start <= outcome < schedule.stop:
                    last_snapshot = outcome + 300 * scale - schedule.minimum_completion_delay
                    if not any((tick - schedule.phase) % schedule.period == 0
                               for tick in range(outcome, last_snapshot + 1)):
                        break
            else:
                count += 1
        expected.append(count)
    assert expected == [1, 2]
    assert (report.fit.cutoffs, report.confirmation.cutoffs) == tuple(expected)


@pytest.mark.parametrize("period,delay,shared_route,counts", [
    (900, 0, False, (35_040, 35_136)),
    (900, 0, True, (0, 0)),
    (600, 0, True, (52_559, 52_703)),
    (600, 1, False, (0, 0)),
])
def test_periodic_current_batches_respect_both_roles_and_fixed_gates(period, delay, shared_route, counts):
    boundary, stop = 365 * SECONDS_PER_DAY, 731 * SECONDS_PER_DAY
    splits = ((0, boundary), (boundary, stop))
    schedule = (ReceiptBatchSchedule(0, stop, 0, period, delay),)
    report = _screen(
        (_extent("scenario", 0, stop),),
        fit_span=splits[0], confirmation_span=splits[1], catalogue_scope=((0, stop),),
        sealed=(_extent("test", stop, stop + SECONDS_PER_DAY),), cutoff_grid=(0, 300),
        current_batch_schedules=schedule, outcome_batch_schedules=schedule if shared_route else (),
    )

    enumerated = []
    for start, end in splits:
        count = 0
        for cutoff in range(start, end - 600, 300):
            first_current_snapshot = ((cutoff + period - 1) // period) * period
            if first_current_snapshot + delay > cutoff:
                continue
            outcome = cutoff + 300
            first_outcome_snapshot = ((outcome + period - 1) // period) * period
            if not shared_route or first_outcome_snapshot + delay <= cutoff + 600:
                count += 1
        enumerated.append(count)

    assert tuple(enumerated) == counts
    assert report.fit == ArrivalCapacity(counts[0], 365 if counts[0] else 0)
    assert report.confirmation == ArrivalCapacity(counts[1], 366 if counts[1] else 0)
    assert ("development_arrivals", sum(counts), 70_212) in report.gates.checks
    assert report.gates.status == ("not_ruled_out" if sum(counts) >= 70_212 else "excluded")


def test_current_schedule_preserves_uncovered_tags_with_a_millisecond_clock():
    # The fit cutoffs are -300s, 0s, 300s and 600s before receipt constraints.
    # Only -300s matches the first schedule and its manual bound is stricter.
    # 300s is in a schedule gap and 600s is one millisecond late.
    report = _screen(
        (_extent("calendar", -300_000, 2_100_002),), ticks_per_second=1000,
        fit_span=(-300_000, 1_200_001), confirmation_span=(1_200_001, 2_100_002),
        catalogue_scope=((-300_000, 2_100_002),), cutoff_grid=(0, 300_000),
        current_batch_schedules=(
            ReceiptBatchSchedule(600_000, 600_001, 600_000, 300_000, 1),
            ReceiptBatchSchedule(-300_000, 1, -300_000, 600_000, 0),
        ),
        current_receipt_bounds=(ReceiptDelayEnvelope(-300_000, -299_999, minimum_delay=1),),
    )

    assert report.fit == ArrivalCapacity(1, 1)
    assert report.confirmation == ArrivalCapacity(1, 1)


@pytest.mark.parametrize(("start", "stop", "expected"), [
    (0, 300_000, 1),
    (1, 300_001, 1),
    (0, 300_001, 0),
])
def test_long_shared_schedule_requires_both_tags_in_coverage(start, stop, expected):
    entries = (_extent("calendar", 0, 1_202_000),)
    report = _screen(
        entries, ticks_per_second=1000, cutoff_grid=(0, 60_000),
        fit_span=(0, 601_000), confirmation_span=(601_000, 1_202_000),
        catalogue_scope=((0, 1_202_000),),
        shared_receipt_batch_schedules=(ReceiptBatchSchedule(start, stop, None, 600_001, 0),),
    )
    assert report.fit == ArrivalCapacity(expected, expected)


def test_shared_schedule_rejects_overlapping_current_role_schedule():
    schedule = ReceiptBatchSchedule(0, 1202, None, 601, 0)
    with pytest.raises(ValueError, match="disjoint current batch schedule spans"):
        _screen((_extent("calendar", 0, 1202),),
                shared_receipt_batch_schedules=(schedule,), current_batch_schedules=(schedule,))


@pytest.mark.parametrize("role,period,delay,expected", [
    ("outcome", 900, 1, 70_176),
    ("outcome", 1200, 1, 52_632),
    ("current", 900, 0, 70_176),
    ("current", 900, 1, 0),
])
def test_unknown_phase_can_exclude_the_fixed_arrival_target(role, period, delay, expected):
    boundary, stop = 365 * SECONDS_PER_DAY, 731 * SECONDS_PER_DAY
    report = _screen(
        (_extent("scenario", 0, stop),),
        fit_span=(0, boundary), confirmation_span=(boundary, stop), catalogue_scope=((0, stop),),
        sealed=(_extent("test", stop, stop + SECONDS_PER_DAY),), cutoff_grid=(0, 300),
        **{f"{role}_batch_schedules": (ReceiptBatchSchedule(0, stop, None, period, delay),)},
    )
    assert report.fit.cutoffs + report.confirmation.cutoffs == expected
    assert report.fit.utc_days == (365 if expected else 0)
    assert ("development_arrivals", expected, 70_212) in report.gates.checks
    assert report.gates.status == "excluded"


@pytest.mark.parametrize("scale", [1, 1000])
def test_unknown_phase_allows_outcome_snapshot_after_its_covered_tag_span(scale):
    tags = (0, 300 * scale, 900 * scale - 1, 1200 * scale - 1)
    entries = tuple(_extent(str(tag), tag, tag + 1) for tag in tags)
    fit_stop = 1500 * scale
    schedule = ReceiptBatchSchedule(300 * scale, 1200 * scale, None, 900 * scale, 300 * scale - 1)
    options = {
        "fit_span": (0, fit_stop), "confirmation_span": (fit_stop, 2 * fit_stop),
        "catalogue_scope": ((0, 2 * fit_stop),), "ticks_per_second": scale,
    }
    unknown = _screen(entries, outcome_batch_schedules=(schedule,), **options)
    known = _screen(entries, outcome_batch_schedules=(schedule._replace(phase=300 * scale),), **options)
    assert unknown.fit == known.fit == ArrivalCapacity(2, 1)


@pytest.mark.parametrize("scale", [1, 10])
@pytest.mark.parametrize("role,shift,delay,source_delay,fit_count", [
    ("current", 0, 0, 0, 6),
    ("current", 0, 0, 1, 3),
    ("outcome", 300, 294, 0, 6),
    ("outcome", 300, 294, 4, 6),
    ("outcome", 300, 294, 7, 3),
])
def test_partial_batch_ceiling_covers_every_phase_and_keeps_uncovered_tags(
    scale, role, shift, delay, source_delay, fit_count,
):
    start, fit_end, end = -120 * scale, 840 * scale + 1, 1800 * scale + 1
    schedule = ReceiptBatchSchedule(
        shift * scale, (181 + shift) * scale, None, 83 * scale, delay * scale, source_delay * scale,
    )
    report = _screen(
        (_extent("calendar", start, end),),
        fit_span=(start, fit_end), confirmation_span=(fit_end, end),
        catalogue_scope=((start, end),), ticks_per_second=scale, cutoff_grid=(0, 60 * scale),
        **{f"{role}_batch_schedules": (schedule,)},
    )
    # The covered cutoffs are 0, 60, 120 and 180 seconds. The remaining
    # three fit cutoffs and all confirmation cutoffs have unknown timing.
    fit_cutoffs = range(start, fit_end - 600 * scale, 60 * scale)
    allowance = shift * scale
    for phase in range(schedule.period):
        timely = [
            cutoff for cutoff in fit_cutoffs
            if not schedule.start <= cutoff + allowance < schedule.stop
            or (
                (phase - cutoff - allowance - schedule.minimum_source_delay) % schedule.period
                + schedule.minimum_source_delay + schedule.minimum_completion_delay <= allowance
            )
        ]
        assert len(timely) <= report.fit.cutoffs
        assert len({cutoff // (SECONDS_PER_DAY * scale) for cutoff in timely}) <= report.fit.utc_days
    assert report.fit == ArrivalCapacity(fit_count, 2)
    assert report.confirmation == ArrivalCapacity(6, 1)


@pytest.mark.parametrize("phase,source_delay,counts", [
    (0, 0, (35_034, 35_130)),
    (0, 1, (29_195, 29_275)),
    (None, 1, (29_200, 29_280)),
])
def test_90_minute_batch_cap_accounts_for_source_ready_time(phase, source_delay, counts):
    scale = 1000
    boundary, stop = (days * SECONDS_PER_DAY * scale for days in (365, 731))
    period = 5400 * scale
    report = _screen(
        (_extent("scenario", 0, stop),),
        fit_span=(0, boundary), confirmation_span=(boundary, stop), catalogue_scope=((0, stop),),
        sealed=(_extent("sealed", stop, stop + SECONDS_PER_DAY * scale),),
        ticks_per_second=scale, cutoff_grid=(0, 60 * scale),
        outcome_batch_schedules=(ReceiptBatchSchedule(0, stop, phase, period, 0, source_delay),),
    )
    assert report.fit == ArrivalCapacity(counts[0], 365)
    assert report.confirmation == ArrivalCapacity(counts[1], 366)
    assert ("development_arrivals", sum(counts), 70_212) in report.gates.checks
    assert report.gates.status == "excluded"


@pytest.mark.parametrize("schedules,error", [
    ((OutcomeBatchSchedule(0, 601, True, 900, 1),), "phase"),
    ((OutcomeBatchSchedule(0, 601, 0, 0, 1),), "period"),
    ((OutcomeBatchSchedule(0, 601, 0, 900, -1),), "completion delay"),
    ((OutcomeBatchSchedule(601, 1203, 0, 900, 1),), "inside the registered development"),
    ((OutcomeBatchSchedule(300, 901, 0, 900, 1),
      OutcomeBatchSchedule(600, 1202, 0, 900, 1)), "disjoint"),
])
@pytest.mark.parametrize("role", ["current", "outcome"])
def test_rejects_invalid_periodic_schedules(schedules, error, role):
    with pytest.raises(ValueError, match=error):
        _screen((_extent("candidate", 0, 1202),), **{f"{role}_batch_schedules": schedules})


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
