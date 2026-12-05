import pytest

from sara_engine.evaluation.capture_coverage import capture_coverage_by_deadline, delayed_outcome_coverage


@pytest.mark.parametrize("observations,receipts,expected", [
    ([(0, 10)], [(0, 10, 12)], (True, True)),
    ([(0, 10)], [(0, 10, 13)], (True, False)),
    ([(0, 10)], [(0, 10, None)], (True, False)),
    ([(0, 10)], [], (True, False)),
    ([], [(0, 10, 12)], (False, True)),
    ([(0, 4), (5, 10)], [(0, 10, 12)], (False, True)),
    ([(0, 10)], [(0, 4, 5), (5, 10, 10)], (True, False)),
    ([(0, 10)], [(0, 4, 5), (4, 10, 13)], (True, False)),
    ([(3, 14), (-3, 4)], [(5, 10, 12), (-1, 5, 11)], (True, True)),
    ([(0, 10)], [(0, 10, 12), (0, 10, None), (0, 10, 13)], (True, True)),
    ([], [], (False, False)),
])
def test_full_window_requires_both_layers_by_the_deadline(observations, receipts, expected):
    coverage = capture_coverage_by_deadline(
        0, 10, 12, observation_spans=observations, receipt_spans=receipts,
    )
    assert tuple(coverage) == expected
    assert coverage.verified is all(expected)


@pytest.mark.parametrize("start,stop,deadline,receipts", [
    (0, 0, 10, []),
    (False, 10, 12, []),
    (0, 10, True, []),
    (0, 10, 12, [(0, 10, False)]),
    (0, 10, 12, [(0, 10.0, None)]),
    (0, 10, 12, [(9, 2, None)]),
    (0, 10, 12, [(0, 11, 10)]),
    (0, 10, 12, [(9, 9, None)]),
])
def test_window_proof_refuses_invalid_and_backdated_evidence(start, stop, deadline, receipts):
    with pytest.raises(ValueError):
        capture_coverage_by_deadline(start, stop, deadline, observation_spans=[], receipt_spans=receipts)


@pytest.mark.parametrize("observed,available_by,expected", [
    (True, 660, (True, True)),
    (True, 661, (True, False)),
    (True, None, (True, False)),
    (False, 660, (False, True)),
    (False, None, (False, False)),
])
def test_delayed_coverage_requires_separate_evidence_at_exact_expiry(observed, available_by, expected):
    coverage = delayed_outcome_coverage(
        60, 0, 661,
        observation_spans=[(360, 660)], receipt_spans=[(360, 660, 660)],
        expiry_observation_covered=observed, expiry_receipt_available_by=available_by,
    )
    assert coverage == expected
    assert coverage.verified is all(expected)


@pytest.mark.parametrize("observations,receipts,expected", [
    ([(360, 659)], [(360, 660, 660)], (False, True)),
    ([(360, 660)], [(360, 659, 660)], (True, False)),
    ([(360, 400), (401, 660)], [(360, 660, 660)], (False, True)),
    ([(360, 660)], [(360, 659, 659), (659, 660, 661)], (True, False)),
    ([(360, 400), (400, 660)], [(400, 660, 660), (360, 400, 425)], (True, True)),
])
def test_endpoint_evidence_cannot_close_a_prefix_gap(observations, receipts, expected):
    coverage = delayed_outcome_coverage(
        60, 0, 661, observation_spans=observations, receipt_spans=receipts,
        expiry_observation_covered=True, expiry_receipt_available_by=660,
    )
    assert coverage == expected


@pytest.mark.parametrize("cutoff,start,stop,observed,available_by", [
    (60, 0, 660, True, 660),
    (60, 61, 661, True, 660),
    (False, 0, 661, True, 660),
    (60, False, 661, True, 660),
    (60, 0, 661.0, True, 660),
    (60, 0, 661, 1, 660),
    (60, 0, 661, True, False),
    (60, 0, 661, True, 660.0),
    (60, 0, 661, True, 659),
])
def test_delayed_coverage_rejects_invalid_endpoint_proofs(cutoff, start, stop, observed, available_by):
    with pytest.raises(ValueError):
        delayed_outcome_coverage(
            cutoff, start, stop, observation_spans=[], receipt_spans=[],
            expiry_observation_covered=observed, expiry_receipt_available_by=available_by,
        )


@pytest.mark.parametrize("observation_stop,endpoint_receipt,expected", [
    (600_125, 600_125, (True, True)),
    (600_124, 600_125, (False, True)),
    (600_125, 600_126, (True, False)),
    (600_125, None, (True, False)),
])
def test_millisecond_coverage_distinguishes_gaps_and_expiry_receipt(observation_stop, endpoint_receipt, expected):
    assert delayed_outcome_coverage(
        125, 0, 600_126,
        observation_spans=[(300_125, observation_stop)],
        receipt_spans=[(300_125, 600_125, 600_125)],
        expiry_observation_covered=True, expiry_receipt_available_by=endpoint_receipt,
        ticks_per_second=1000,
    ) == expected


@pytest.mark.parametrize("stop,scale,reason", [
    (600_125, 1000, "inside one split"), (600_126, 0, "Positive integer"),
])
def test_millisecond_coverage_refuses_excluded_expiry_and_invalid_scale(stop, scale, reason):
    with pytest.raises(ValueError, match=reason):
        delayed_outcome_coverage(
            125, 0, stop, observation_spans=[], receipt_spans=[],
            expiry_observation_covered=False, expiry_receipt_available_by=None,
            ticks_per_second=scale,
        )


@pytest.mark.parametrize("observation_gaps,receipt_gaps,expected", [
    ([(20, 25)], [], (False, True)),
    ([], [(27, 31)], (True, False)),
    ([(15, 20)], [(30, 35)], (True, True)),
    ([(15, 21), (21, 23)], [(25, 26)], (False, False)),
])
def test_explicit_gaps_override_broad_coverage_in_their_own_layer(
    observation_gaps, receipt_gaps, expected,
):
    coverage = capture_coverage_by_deadline(
        20, 30, 35, observation_spans=[(10, 32)], receipt_spans=[(10, 32, 35)],
        known_observation_gaps=iter(observation_gaps), known_timely_receipt_gaps=iter(receipt_gaps),
    )
    assert coverage == expected
    assert coverage.verified is all(expected)


@pytest.mark.parametrize("layer,expected_if_inside", [
    ("known_observation_gaps", (False, True)),
    ("known_timely_receipt_gaps", (True, False)),
])
@pytest.mark.parametrize("tick,inside", [
    (300_124, False), (300_125, True), (450_125, True),
    (600_124, True), (600_125, True), (600_126, False),
])
def test_delayed_outcome_gaps_apply_at_exact_expiry_tick(layer, expected_if_inside, tick, inside):
    coverage = delayed_outcome_coverage(
        125, 0, 600_127,
        observation_spans=[(300_125, 600_125)], receipt_spans=[(300_125, 600_125, 600_125)],
        expiry_observation_covered=True, expiry_receipt_available_by=600_125, ticks_per_second=1000,
        **{layer: iter([(tick, tick + 1)])},
    )
    assert coverage == (expected_if_inside if inside else (True, True))


@pytest.mark.parametrize("layer", ["known_observation_gaps", "known_timely_receipt_gaps"])
@pytest.mark.parametrize("bad_gap", [(0, 0), (2, 1), (False, 1), (0, 1.0)])
def test_window_rejects_malformed_gaps_even_without_positive_evidence(layer, bad_gap):
    with pytest.raises(ValueError, match="integer capture gap"):
        capture_coverage_by_deadline(
            0, 10, 12, observation_spans=[], receipt_spans=[],
            **{layer: iter([(0, 1), bad_gap])},
        )
