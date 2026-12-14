"""The same projected diversity can hide lost within-pair distinctions."""
from dataclasses import replace

import pytest

from scripts.eval.temporal_distinction_audit import audit, compare, observe


def test_matched_order_losses_are_localized():
    report = audit()
    controls = report["first_cue"]
    assert controls["population"]["unique_masked"] == 102
    assert controls["matched"]["masked_preserved"] == 0
    assert controls["matched"]["preserved"] == 102

    order = report["eight_events"]
    assert order["population"] == {
        "histories": 256, "unique_sequences": 256, "unique_packets": 168,
        "unique_channels": 168, "unique_masked": 58,
    }
    assert order["groups"] == 88
    assert order["matched"] == {
        "pairs": 404, "packet_collisions": 82, "projection_losses": 0,
        "preserved": 322, "masked_projection_losses": 186, "masked_preserved": 136,
    }
    assert order["opposing"] == {
        "pairs": 188, "packet_collisions": 45, "projection_losses": 0,
        "preserved": 143, "masked_projection_losses": 82, "masked_preserved": 61,
    }


def test_projection_loss_requires_distinct_packets():
    left = observe((0, 1, 0, 1))
    right = observe((1, 0, 0, 1))
    dropped = replace(right, channels=left.channels)
    assert compare([(left, dropped)])["projection_losses"] == 1
    with pytest.raises(ValueError, match="Equal packets"):
        compare([(left, replace(right, packet=left.packet))])
    with pytest.raises(ValueError, match="distinct bounded"):
        compare([(left, left)])
    assert set(compare([]).values()) == {0}
