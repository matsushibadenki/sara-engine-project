"""Localize lost distinctions in two fixed synthetic history populations."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations, product
import json

from sara_engine.evaluation.independent_temporal_design import synthetic_pairs
from sara_engine.evaluation.temporal_capability_boundary import BoundedSequenceObserver
from sara_engine.evaluation.temporal_information import TemporalInformationObserver


@dataclass(frozen=True)
class Signatures:
    sequence: bytes
    packet: bytes
    channels: tuple[tuple[int, float], ...]
    masked: tuple[tuple[int, float], ...]


def observe(events):
    sequence = BoundedSequenceObserver()
    observer = TemporalInformationObserver()
    for index, route in enumerate(events):
        sequence.observe(route, 0 if index == 0 else 1)
        observer.observe(route)
    packet = observer.snapshot()
    channels = packet.readout_routes()
    masked = tuple(item for item in channels if item[0] % 3 != 0)
    return Signatures(sequence.wire_bytes(), packet.wire_bytes(), channels, masked)


def population(signatures):
    return {
        "histories": len(signatures),
        "unique_sequences": len({item.sequence for item in signatures}),
        "unique_packets": len({item.packet for item in signatures}),
        "unique_channels": len({item.channels for item in signatures}),
        "unique_masked": len({item.masked for item in signatures}),
    }


def compare(pairs):
    """Partition each matched pair by the first stage losing its distinction."""
    counts = {
        "pairs": 0,
        "packet_collisions": 0,
        "projection_losses": 0,
        "preserved": 0,
        "masked_projection_losses": 0,
        "masked_preserved": 0,
    }
    for left, right in pairs:
        if left.sequence == right.sequence:
            raise ValueError("Expected distinct bounded input sequences")
        counts["pairs"] += 1
        if left.packet == right.packet:
            if left.channels != right.channels or left.masked != right.masked:
                raise ValueError("Equal packets gave different readout inputs")
            counts["packet_collisions"] += 1
            continue
        counts["projection_losses" if left.channels == right.channels else "preserved"] += 1
        counts["masked_projection_losses" if left.masked == right.masked else "masked_preserved"] += 1
    return counts


def match_key(history):
    edges = Counter(zip(history, history[1:]))
    return tuple(sorted(Counter(history).items())), tuple(sorted(edges.items())), history[-2:]


def ordered_label(history):
    point = 0
    transitions = ((1, 0, 2), (1, 2, 0))
    for event in history:
        point = transitions[event][point]
    return point == 2


def audit():
    controls = [(observe(pair.mode_zero), observe(pair.mode_one)) for pair in synthetic_pairs()]
    first_cue = compare(controls)
    if not (len(controls) == first_cue["preserved"] == first_cue["masked_projection_losses"] == 102):
        raise ValueError("First-cue controls changed")

    groups = defaultdict(list)
    signatures = {}
    for history in product((0, 1), repeat=8):
        groups[match_key(history)].append(history)
        signatures[history] = observe(history + (2,))

    matched = []
    opposing = []
    for group in groups.values():
        sums = {sum((3, 2)[event] for event in history) % 6 for history in group}
        if len(sums) != 1:
            raise ValueError("Additive control differs within a matched group")
        for left, right in combinations(group, 2):
            pair = signatures[left], signatures[right]
            matched.append(pair)
            if ordered_label(left) != ordered_label(right):
                opposing.append(pair)

    return {
        "first_cue": {
            "population": population([item for pair in controls for item in pair]),
            "matched": first_cue,
        },
        "eight_events": {
            "population": population(signatures.values()),
            "groups": len(groups),
            "matched": compare(matched),
            "opposing": compare(opposing),
        },
    }


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, sort_keys=True))
