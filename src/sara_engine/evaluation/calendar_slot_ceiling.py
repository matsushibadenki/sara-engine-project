"""Calendar capacity for metadata-only source screening."""
from .source_metadata_feasibility import calendar_envelope, positive_integer


def calendar_slot_ceiling(start, end, cadence_seconds):
    """Maximum fixed-cadence slots in whole calendar days, dates inclusive."""
    duration = calendar_envelope(start, end) * 86400
    cadence = positive_integer(cadence_seconds)
    return (duration + cadence - 1) // cadence
