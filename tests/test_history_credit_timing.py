"""Independent timing oracles for the registered metadata-only preflight."""

from itertools import product

import pytest

from sara_engine.evaluation.history_credit_timing import regular_grid_timing, screen_history_credit
from sara_engine.evaluation.local_credit_contract import validate, witness
from sara_engine.evaluation.receipt_deadline import (
    MultiReceiverRecordEvidence,
    NativeObservationEvidence,
    ReceiptCopyEvidence,
    ReceiverReceiptEvidence,
    exact_pair_receipt_timing,
)


def record(key, tag, *, valid=True, captured=True, arrivals=None, covered=True):
    if arrivals is None:
        arrivals = [(tag, tag)]
    copies = tuple(
        ReceiptCopyEvidence(key, str(i), (value, value), (verdict, verdict))
        for i, (value, verdict) in enumerate(arrivals)
    )
    receiver = ReceiverReceiptEvidence("local", copies, ((tag, tag + 10000),) if covered else ())
    source = MultiReceiverRecordEvidence(key, tag, captured, (receiver,), True)
    return NativeObservationEvidence("sensor", source, valid)


def window(period=30):
    return tuple(record(f"e{i}", 6000 - (7 - i) * period) for i in range(8))


def check(history, outcome, **options):
    settings = dict(cutoff=6000, split_start=0, split_stop=6601)
    return screen_history_credit(history, outcome, **(settings | options))


def test_all_integer_periods_against_native_ticks_and_frozen_validator():
    for period in range(1, 601):
        grid = regular_grid_timing(period)
        history = window(period)
        ticks = [entry.receipt.observation for entry in history]
        assert grid.history_span_ticks == ticks[-1] - ticks[0]
        assert grid.adjacent_gaps_allowed == all(b - a <= 300 for a, b in zip(ticks, ticks[1:]))
        assert grid.exact_outcome_on_grid == (6300 in range(6000, 6601, period))
        proposal = witness()
        proposal["receipt"].update(created=6000, outcome=6300, delivered=6600, expires=6600)
        accepted = []
        for i, tick in enumerate(ticks):
            proposal["events"] = {"e0": tick, "e1": 6000}
            try:
                result = validate(proposal)
            except ValueError as error:
                assert str(error) == "Expected bounded integer" and tick < 5700
            else:
                assert result["actual_applied_writes"] == 0
                accepted.append(i)
        assert grid.credit_positions == tuple(accepted)
        assert grid.direct_all_eight == (6300 in range(6000, 6601, period) and len(accepted) == 8)
        candidate = check(history, record("out", 6300))
        assert candidate.credit_ids_by_age == tuple(f"e{i}" for i in accepted)
        assert (candidate.requested_credit == "compatible") == (len(accepted) == 8)


@pytest.mark.parametrize("period,span,exact,positions", [
    (30, 210, True, range(8)), (40, 280, False, range(8)),
    (60, 420, True, range(2, 8)), (300, 2100, True, range(6, 8)),
])
def test_registered_grids(period, span, exact, positions):
    for scale in (1, 1000):
        assert regular_grid_timing(period * scale, ticks_per_second=scale) == (
            period * scale, span * scale, True, exact, tuple(positions),
        )


def test_irregular_history_preserves_every_observation_for_a_subset():
    outcome = record("out", 6300)
    for gaps in product((0, 1, 300, 301), repeat=3):
        times = [6000]
        for gap in (*gaps, 0, 0, 0, 0):
            times.insert(0, times[0] - gap)
        history = tuple(record(f"h{i}", t) for i, t in enumerate(times))
        full = check(history, outcome)
        subset = check(history, outcome, credit_ids=("h7",))
        assert (full.status == "compatible") == (sum(gaps) <= 300)
        assert (subset.status == "compatible") == (max(gaps) <= 300)
        assert full.history == subset.history
        assert len(subset.receipts) == 9
        assert full.credit_ids_by_age == tuple(f"h{i}" for i, t in enumerate(times) if t >= 5700)


def test_order_split_and_spacing():
    history = window()
    outcome = record("out", 6300)
    assert check(history, outcome, previous_cutoff=5940, split_start=5790).status == "compatible"
    assert check(history, outcome, previous_cutoff=5941).spacing == "incompatible"
    assert check(history, outcome, split_start=5791, credit_ids=("e7",)).history == "incompatible"
    assert check(history, outcome, split_stop=6600).status == "incompatible"
    assert check((history[1], history[0], *history[2:]), outcome).history == "incompatible"
    assert check((*history[:-1], record("e7", 5999)), outcome).history == "incompatible"


@pytest.mark.parametrize("offset", [-1, 0, 1])
def test_exact_observation_and_independent_value_and_verdict_deadlines(offset):
    history = window()
    outcome = record("out", 6300 + offset)
    assert (check(history, outcome).exact_outcome == "compatible") == (offset == 0)
    for role in ("current", "outcome"):
        for field in (0, 1):
            current = record("e7", 6000)
            outcome = record("out", 6300)
            arrival = [6600, 6600] if role == "outcome" else [6000, 6000]
            arrival[field] += offset
            if role == "outcome":
                outcome = record("out", 6300, arrivals=[arrival])
            else:
                current = record("e7", 6000, arrivals=[arrival])
            if role == "current" and offset < 0:
                with pytest.raises(ValueError):
                    check((*history[:-1], current), outcome)
                continue
            pair = exact_pair_receipt_timing(current, outcome, 0, 6601)
            result = check((*history[:-1], current), outcome)
            assert (result.status == "compatible") == pair.timely_valid_pair == (offset <= 0)


def test_subsecond_boundaries_and_late_history():
    history = tuple(record(str(i), 100_000 + 30_000 * i) for i in range(8))
    for tick in (910_000, 910_001):
        outcome = record("out", 610_000, arrivals=[(910_000, tick)])
        result = check(history, outcome, cutoff=310_000, ticks_per_second=1000, split_stop=910_001)
        assert (result.status == "compatible") == (tick == 910_000)
    late = record("e0", 5790, arrivals=[(6000, 6001)])
    result = check((late, *window()[1:]), record("out", 6300), credit_ids=("e7",))
    assert result.status == "incompatible"


def test_copy_order_and_coverage_do_not_create_history_or_fake_a_first_id():
    for covered in (True, False):
        outcome = record("out", 6300, arrivals=[(6601, 6601), (6350, 6351)], covered=covered)
        report = check(window(), outcome)
        assert report.status == "compatible"
        assert report.receipts["out"].first_copy == (("local", "1") if covered else None)
        assert len(report.receipts) == 9
        assert len(report.credit_ids_by_age) == 8
    partials = record("out", 6300, arrivals=[(6300, None), (None, 6300)])
    assert check(window(), partials).availability == "unknown"


def test_unknown_missing_invalid_and_independent_exclusion():
    history = window()
    for i in range(9):
        records = [*history, record("out", 6300)]
        records[i] = None
        assert check(tuple(records[:-1]), records[-1]).status == "unknown"
    assert check(window(60), None).status == "incompatible"
    for kwargs, expected in [
        ({"valid": None}, "unknown"), ({"captured": None}, "unknown"),
        ({"valid": False}, "incompatible"), ({"arrivals": []}, "incompatible"),
        ({"arrivals": [], "covered": False}, "unknown"),
        ({"captured": False, "valid": None, "arrivals": []}, "incompatible"),
    ]:
        assert check(history, record("out", 6300, **kwargs)).status == expected


def test_reject_wrong_ids_malformed_evidence_and_reused_attempts():
    history = window()
    outcome = record("out", 6300)
    receiver, = outcome.receipt.receivers
    copy, = receiver.copies
    duplicate = receiver._replace(copies=(copy, copy))
    bad_outcomes = [
        record("e0", 6300), record("out", 6300, valid=1),
        outcome._replace(series_id="other"), record("out", 6300, captured=False),
        outcome._replace(receipt=outcome.receipt._replace(receivers=(duplicate,))),
    ]
    for bad in bad_outcomes:
        with pytest.raises(ValueError):
            check(history, bad)
    for bad_history in (history[:7], history + (history[0],), (history[1], *history[1:])):
        with pytest.raises(ValueError):
            check(bad_history, outcome)
    for ids in ((), ("out",), ("e7", "e7"), ("e9",)):
        with pytest.raises(ValueError):
            check(history, outcome, credit_ids=ids)
    for key in ("ticks_per_second", "cutoff", "previous_cutoff", "split_start", "split_stop"):
        with pytest.raises(ValueError):
            check(history, outcome, **{key: True})
    for period in (None, 0, -1, True, 30.0):
        with pytest.raises(ValueError):
            regular_grid_timing(period)
