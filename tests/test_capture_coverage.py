import pytest

from sara_engine.evaluation.capture_coverage import capture_coverage_by_deadline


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
