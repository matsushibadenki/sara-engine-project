"""Screen exact delayed-outcome capacity after validating source ancestry."""

from collections.abc import Iterable
from typing import NamedTuple

from .calendar_slot_ceiling import (
    SECONDS_PER_UTC_DAY,
    ArrivalCapacity,
    ReceiptDelayEnvelope,
    _merged_spans,
    catalogued_arrival_capacity,
)
from .development_capacity_screen import DevelopmentCapacityScreen, SplitCapacity, screen_development_capacity
from .source_lineage import NativeSourceExtent, SourceLineageScreen, screen_source_lineage
from .source_metadata_feasibility import positive_integer


class ManifestCapacityScreen(NamedTuple):
    lineage: SourceLineageScreen
    fit: ArrivalCapacity | None = None
    confirmation: ArrivalCapacity | None = None
    gates: DevelopmentCapacityScreen | None = None


def screen_manifest_capacity(
    *,
    development: Iterable[NativeSourceExtent],
    sealed: Iterable[NativeSourceExtent],
    historical: Iterable[NativeSourceExtent],
    fit_span: tuple[int, int],
    confirmation_span: tuple[int, int],
    catalogue_scope: Iterable[tuple[int, int]],
    ticks_per_second: int = 1,
    cutoff_grid: tuple[int, int] | None = None,
) -> ManifestCapacityScreen:
    """Bound one native series using catalogue evidence and immediate receipt.

    All spans are half-open on the same integer UTC clock. The caller
    certifies where the catalogue exhaustively lists possible native extents.
    Unlisted observations remain possible outside that explicit scope.
    Both split windows must exclude sealed time on this deployment, even
    where the submitted development catalogue has no listed observations.
    A supplied grid applies to both current and required outcome tags.

    Hold calculation when lineage needs review. Development entries may span
    adjacent splits, but the exact outcome and expiry must stay within each
    cutoff's split. These bounds neither verify receipt nor authorize data
    access. The numeric screen uses generic total ceilings for the two classes.
    """
    _validate_span(fit_span)
    _validate_span(confirmation_span)
    if fit_span[1] > confirmation_span[0]:
        raise ValueError("Expected chronological disjoint fit and confirmation splits")
    ticks_per_second = positive_integer(ticks_per_second)

    entries = tuple(development)
    seals = tuple(sealed)
    lineage = screen_source_lineage(development=entries, sealed=seals, historical=historical)
    if lineage.status != "clear_in_manifest":
        return ManifestCapacityScreen(lineage)
    if len({(entry.deployment_id, entry.channel_id) for entry in entries}) != 1:
        raise ValueError("Expected a single native deployment and channel")

    splits = (fit_span, confirmation_span)
    # Lineage checks listed records. The calendar can also count unlisted ticks.
    for seal in seals:
        if seal.deployment_id != entries[0].deployment_id or seal.utc_span is None:
            continue
        start, stop = seal.utc_span
        if any(start < end and begin < stop for begin, end in splits):
            raise ValueError(f"Development window intersects sealed interval {seal.entry_id!r}")

    extents = tuple(entry.utc_span for entry in entries if entry.utc_span is not None)
    scope = tuple(catalogue_scope)
    development_ranges = _merged_spans(splits)
    for span in (*extents, *scope):
        _validate_span(span)
        if not any(start <= span[0] < span[1] <= stop for start, stop in development_ranges):
            raise ValueError("Expected catalogue spans inside the registered development windows")

    fit, confirmation = (
        catalogued_arrival_capacity(
            (ReceiptDelayEnvelope(*span) for span in _intersections(extents, split)),
            *split,
            catalogue_scope=_intersections(scope, split),
            ticks_per_second=ticks_per_second,
            cutoff_grid=cutoff_grid,
            outcome_on_cutoff_grid=cutoff_grid is not None,
            exact_outcome=True,
        )
        for split in splits
    )
    day_ticks = SECONDS_PER_UTC_DAY * ticks_per_second
    date_spans = ((start // day_ticks, (stop - 1) // day_ticks + 1) for start, stop in splits)
    outer_utc_days = sum(stop - start for start, stop in _merged_spans(date_spans))
    gates = screen_development_capacity(
        outer_utc_days=outer_utc_days,
        fit=SplitCapacity(fit),
        confirmation=SplitCapacity(confirmation),
    )
    return ManifestCapacityScreen(lineage, fit, confirmation, gates)


def _intersections(spans: Iterable[tuple[int, int]], window: tuple[int, int]) -> Iterable[tuple[int, int]]:
    for start, stop in spans:
        start, stop = max(start, window[0]), min(stop, window[1])
        if start < stop:
            yield start, stop


def _validate_span(span: tuple[int, int]) -> None:
    if (
        type(span) is not tuple or len(span) != 2
        or any(type(tick) is not int for tick in span) or span[0] >= span[1]
    ):
        raise ValueError("Expected an increasing half-open integer UTC span")
