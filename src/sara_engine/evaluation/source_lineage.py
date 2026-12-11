"""Check native recording ancestry using supplied catalogue metadata."""

from collections import defaultdict
from collections.abc import Iterable
from typing import Literal, NamedTuple


class NativeSourceExtent(NamedTuple):
    entry_id: str
    deployment_id: str | None
    channel_id: str | None
    utc_span: tuple[int, int] | None


class NativeExtentOverlap(NamedTuple):
    development_entry: str
    other_entry: str
    utc_span: tuple[int, int]


class SourceLineageScreen(NamedTuple):
    development_overlaps: tuple[NativeExtentOverlap, ...]
    sealed_overlaps: tuple[NativeExtentOverlap, ...]
    reused_deployments: tuple[str, ...]
    unresolved_entries: tuple[str, ...]

    @property
    def status(self) -> Literal["review_required", "unresolved", "clear_in_manifest"]:
        if self.development_overlaps or self.sealed_overlaps or self.reused_deployments:
            return "review_required"
        if self.unresolved_entries:
            return "unresolved"
        return "clear_in_manifest"


class _DatedExtent(NamedTuple):
    start: int
    stop: int
    entry_id: str
    channel_id: str | None
    sealed: bool


def screen_source_lineage(
    *,
    development: Iterable[NativeSourceExtent],
    sealed: Iterable[NativeSourceExtent],
    historical: Iterable[NativeSourceExtent],
) -> SourceLineageScreen:
    """Flag known shared ancestry and unresolved metadata before counting.

    The caller supplies canonical deployment and channel IDs based on source
    evidence, and half-open extents on the same original integer UTC clock.
    None marks unknown evidence. Catalogue entry IDs identify individual
    manifest rows across all three inventories. Empty reference inventories
    assert only that the caller supplied no entries for those roles.

    Within development, compare the same native channel. For seals, flag any
    overlapping extent from the same deployment so that a different channel
    cannot bypass review. Any historical use of the deployment warrants
    review. Intersections are areas of possible row overlap, and a clear
    result describes the supplied manifests only.
    """
    seen: set[str] = set()
    unresolved: set[str] = set()
    dated_extents: dict[str, list[_DatedExtent]] = defaultdict(list)
    development_deployments: set[str] = set()
    historical_deployments: set[str] = set()
    has_development = False
    for role, inventory in (("development", development), ("sealed", sealed), ("historical", historical)):
        for entry in inventory:
            _validate_extent(entry)
            entry_id, deployment_id, channel_id, span = entry
            if entry_id in seen:
                raise ValueError("Expected unique catalogue entry IDs across inventories")
            seen.add(entry_id)
            if role == "development":
                has_development = True
                if deployment_id is not None:
                    development_deployments.add(deployment_id)
                if channel_id is None:
                    unresolved.add(entry_id)
            if deployment_id is None:
                unresolved.add(entry_id)
            if role == "historical":
                if deployment_id is not None:
                    historical_deployments.add(deployment_id)
            elif span is None:
                unresolved.add(entry_id)
            elif deployment_id is not None:
                dated_extents[deployment_id].append(_DatedExtent(*span, entry_id, channel_id, role == "sealed"))
    if not has_development:
        raise ValueError("Expected a nonempty development inventory")

    development_overlaps = []
    sealed_overlaps = []
    for deployment_id in development_deployments:
        extents = sorted(dated_extents.get(deployment_id, ()))
        for index, left in enumerate(extents):
            for right_index in range(index + 1, len(extents)):
                right = extents[right_index]
                if right.start >= left.stop:
                    break
                overlap = (right.start, min(left.stop, right.stop))
                if left.sealed != right.sealed:
                    candidate, seal = (right, left) if left.sealed else (left, right)
                    sealed_overlaps.append(NativeExtentOverlap(candidate.entry_id, seal.entry_id, overlap))
                elif not left.sealed and left.channel_id is not None and left.channel_id == right.channel_id:
                    first_id, second_id = sorted((left.entry_id, right.entry_id))
                    development_overlaps.append(NativeExtentOverlap(first_id, second_id, overlap))

    return SourceLineageScreen(
        tuple(sorted(development_overlaps)),
        tuple(sorted(sealed_overlaps)),
        tuple(sorted(development_deployments & historical_deployments)),
        tuple(sorted(unresolved)),
    )


def _validate_extent(entry: NativeSourceExtent) -> None:
    if type(entry) is not NativeSourceExtent:
        raise ValueError("Expected native source extent metadata")
    if type(entry.entry_id) is not str or not entry.entry_id.strip():
        raise ValueError("Expected a nonempty catalogue entry ID")
    for source_id in (entry.deployment_id, entry.channel_id):
        if source_id is not None and (type(source_id) is not str or not source_id.strip()):
            raise ValueError("Expected a nonempty native source ID or unknown identity")
    span = entry.utc_span
    if span is not None and (
        type(span) is not tuple or len(span) != 2
        or any(type(tick) is not int for tick in span) or span[0] >= span[1]
    ):
        raise ValueError("Expected an increasing integer UTC span or unknown extent")
