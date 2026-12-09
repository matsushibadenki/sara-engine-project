import pytest

from sara_engine.evaluation.calendar_slot_ceiling import ArrivalCapacity, catalogued_arrival_capacity
from sara_engine.evaluation.development_capacity_screen import SplitCapacity, screen_development_capacity


FIT = SplitCapacity(ArrivalCapacity(69_812, 180), ArrivalCapacity(500, 20), ArrivalCapacity(69_312, 180))
CONFIRMATION = SplitCapacity(ArrivalCapacity(400, 10), ArrivalCapacity(200, 10), ArrivalCapacity(200, 10))


def test_existing_numeric_thresholds_at_equality_leave_source_possible():
    screen = screen_development_capacity(outer_utc_days=270, fit=FIT, confirmation=CONFIRMATION)
    checks = {check.condition: (check.ceiling, check.minimum) for check in screen.checks}
    assert checks == {
        "outer_utc_days": (270, 270),
        "fit_utc_days": (180, 180),
        "development_arrivals": (70_212, 70_212),
        "fit_total_arrivals": (69_812, 1_000),
        "fit_positive_arrivals": (500, 500),
        "fit_positive_utc_days": (20, 20),
        "fit_negative_arrivals": (69_312, 500),
        "fit_negative_utc_days": (180, 20),
        "confirmation_total_arrivals": (400, 400),
        "confirmation_positive_arrivals": (200, 200),
        "confirmation_positive_utc_days": (10, 10),
        "confirmation_negative_arrivals": (200, 200),
        "confirmation_negative_utc_days": (10, 10),
    }
    assert screen.status == "not_ruled_out"


@pytest.mark.parametrize("options,condition", [
    ({"outer_utc_days": 269}, "outer_utc_days"),
    ({"fit": FIT._replace(total=ArrivalCapacity(69_812, 179))}, "fit_utc_days"),
    ({"fit": FIT._replace(total=ArrivalCapacity(69_811, 180))}, "development_arrivals"),
    ({"fit": FIT._replace(positive=ArrivalCapacity(499, 20))}, "fit_positive_arrivals"),
    ({"fit": FIT._replace(positive=ArrivalCapacity(500, 19))}, "fit_positive_utc_days"),
    ({"confirmation": CONFIRMATION._replace(negative=ArrivalCapacity(199, 10))}, "confirmation_negative_arrivals"),
    ({"confirmation": CONFIRMATION._replace(negative=ArrivalCapacity(200, 9))}, "confirmation_negative_utc_days"),
])
def test_any_ceiling_below_fixed_threshold_excludes_candidate(options, condition):
    screen = screen_development_capacity(**{"outer_utc_days": 270, "fit": FIT, "confirmation": CONFIRMATION, **options})
    assert screen.status == "excluded"
    assert condition in {check.condition for check in screen.checks if check.ceiling < check.minimum}


def test_class_ceilings_tighten_split_total_and_total_caps_each_class():
    screen = screen_development_capacity(
        outer_utc_days=270,
        fit=SplitCapacity(positive=ArrivalCapacity(40_000, 80), negative=ArrivalCapacity(30_000, 80)),
        confirmation=SplitCapacity(total=ArrivalCapacity(200, 10)),
    )
    ceilings = {check.condition: check.ceiling for check in screen.checks}
    assert ceilings["fit_utc_days"] == 160
    assert ceilings["development_arrivals"] == 70_200
    assert ceilings["confirmation_positive_arrivals"] == ceilings["confirmation_negative_arrivals"] == 200
    assert ceilings["confirmation_total_arrivals"] == 200
    assert screen.status == "excluded"


def test_missing_bound_is_unknown_unless_another_gate_already_excludes():
    fit = SplitCapacity(positive=ArrivalCapacity(500, 20))
    screen = screen_development_capacity(outer_utc_days=None, fit=fit, confirmation=CONFIRMATION)
    ceilings = {check.condition: check.ceiling for check in screen.checks}
    assert ceilings["outer_utc_days"] is None
    assert ceilings["fit_positive_arrivals"] == 500
    assert ceilings["fit_negative_arrivals"] is None
    assert ceilings["development_arrivals"] is None
    assert screen.status == "insufficient_bounds"
    assert screen_development_capacity(outer_utc_days=269, fit=fit, confirmation=CONFIRMATION).status == "excluded"


@pytest.mark.parametrize("capacity", [(-1, 0), ArrivalCapacity(10, 11), ArrivalCapacity(True, 0), ArrivalCapacity(1, 1.0)])
def test_screen_validates_capacity_types(capacity):
    with pytest.raises(ValueError, match="nonnegative arrival capacity"):
        screen_development_capacity(outer_utc_days=270, fit=SplitCapacity(total=capacity), confirmation=CONFIRMATION)


@pytest.mark.parametrize("days", [False, 270.0, -1])
def test_screen_validates_outer_calendar(days):
    with pytest.raises(ValueError, match="nonnegative outer UTC date ceiling"):
        screen_development_capacity(outer_utc_days=days, fit=FIT, confirmation=CONFIRMATION)


def test_confirmed_receipts_exclude_negative_support_despite_calendar_and_arrival_capacity():
    fit_stop = 180 * 86_400
    confirmation_stop = 270 * 86_400
    total = catalogued_arrival_capacity([], 0, fit_stop, catalogue_scope=[], require_outcome_record=False)
    confirmed = ((tick, tick) for tick in range(300, fit_stop, 300))
    negative = catalogued_arrival_capacity(
        [], 0, fit_stop, catalogue_scope=[], require_outcome_record=False, confirmed_outcome_receipts=confirmed,
    )
    confirmation = catalogued_arrival_capacity([], fit_stop, confirmation_stop, catalogue_scope=[])
    screen = screen_development_capacity(
        outer_utc_days=270, fit=SplitCapacity(total=total, negative=negative),
        confirmation=SplitCapacity(total=confirmation),
    )
    assert screen.status == "excluded"
    assert {check.condition for check in screen.checks if check.ceiling < check.minimum} == {
        "fit_negative_arrivals", "fit_negative_utc_days",
    }


@pytest.mark.parametrize("exact,expected_status,expected_capacity", [
    (False, "not_ruled_out", (333_240, 180)),
    (True, "excluded", (0, 0)),
])
def test_shared_grid_cannot_substitute_a_later_sample_for_the_exact_outcome(exact, expected_status, expected_capacity):
    fit_stop = 180 * 86_400
    confirmation_stop = 270 * 86_400
    options = dict(catalogue_scope=(), cutoff_grid=(0, 70), outcome_on_cutoff_grid=True, exact_outcome=exact)
    fit = catalogued_arrival_capacity([], 0, fit_stop, **options)
    confirmation = catalogued_arrival_capacity([], fit_stop, confirmation_stop, **options)
    screen = screen_development_capacity(
        outer_utc_days=270, fit=SplitCapacity(fit), confirmation=SplitCapacity(confirmation),
    )
    assert screen.status == expected_status
    assert (fit.cutoffs + confirmation.cutoffs, fit.utc_days) == expected_capacity
    if exact:
        assert {check.ceiling for check in screen.checks if "positive" in check.condition
                or "negative" in check.condition} == {0}
