"""Date-to-layer schedule for Gaza tent post-processing.

Maps an analysis date (YYYY-MM-DD) to the appropriate buffer and humanitarian
zone (HZ) GeoJSON layers, matching the historical progression from
``post_processing_may.ipynb``. Dates on or after 2025-10-10 use the current
``# AFTER OCT 10`` layers (``yellow-line-zone.json`` + ``humanitarian_zone_sept.json``).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

DEFAULT_LAYERS_DIR = Path(__file__).resolve().parent / "layers"

OUTLINE_LAYER = "gaza_strip.json"
GREENHOUSES_LAYER = "green_houses.geojson"
DBSCAN_EXCLUSION_LAYER = "humanitarian_min.geojson"
ORANGE_LINE_LAYER = "orange_line.geojson"
YELLOW_LINE_LAYER = "yellow_line.geojson"
LINE_CLEANUP_START_DATE = date(2025, 10, 10)


@dataclass(frozen=True)
class PeriodLayers:
    """Buffer and humanitarian zone layers active from ``start_date`` onwards."""

    label: str
    start_date: date
    buffer_file: str
    hz_file: str


# Ordered chronologically by start_date. The last entry whose start_date <= target_date wins.
LAYER_SCHEDULE: tuple[PeriodLayers, ...] = (
    PeriodLayers(
        label="OCT 2023 - APR 2024",
        start_date=date(2023, 10, 1),
        buffer_file="buffer_preMay24.geojson",
        hz_file="humanitarian_zone_oct24.json",
    ),
    PeriodLayers(
        label="MAY 2024",
        start_date=date(2024, 5, 1),
        buffer_file="buffer_may24.geojson",
        hz_file="humanitarian_zone_oct24.json",
    ),
    PeriodLayers(
        label="JUN - SEP 2024",
        start_date=date(2024, 6, 1),
        buffer_file="buffer_june24.geojson",
        hz_file="humanitarian_zone_oct24.json",
    ),
    PeriodLayers(
        label="OCT - NOV 2024",
        start_date=date(2024, 10, 1),
        buffer_file="ceasefire_end_buffers.json",
        hz_file="humanitarian_zone_oct24.json",
    ),
    PeriodLayers(
        label="DEC 2024 - FEB 2025",
        start_date=date(2024, 12, 1),
        buffer_file="buffer_january25.json",
        hz_file="humanitarian_zone_sept.json",
    ),
    PeriodLayers(
        label="MAR 2025",
        start_date=date(2025, 3, 1),
        buffer_file="ceasefire_end_buffers_march.json",
        hz_file="humanitarian_zone_sept.json",
    ),
    PeriodLayers(
        label="APR - MAY 2025",
        start_date=date(2025, 4, 1),
        buffer_file="buffer_april25.json",
        hz_file="humanitarian_zone_sept.json",
    ),
    PeriodLayers(
        label="JUN - JUL 2025",
        start_date=date(2025, 6, 1),
        buffer_file="buffer_jun25.json",
        hz_file="humanitarian_zone_sept.json",
    ),
    PeriodLayers(
        label="AUG - OCT 9 2025",
        start_date=date(2025, 8, 1),
        buffer_file="buffer_aug25.json",
        hz_file="humanitarian_zone_sept.json",
    ),
    PeriodLayers(
        label="AFTER OCT 10 2025",
        start_date=date(2025, 10, 10),
        buffer_file="yellow-line-zone.json",
        hz_file="humanitarian_zone_sept.json",
    ),
)


def resolve_period_layers(analysis_date: date) -> PeriodLayers:
    """Return the ``PeriodLayers`` entry active for ``analysis_date``."""
    selected = LAYER_SCHEDULE[0]
    for entry in LAYER_SCHEDULE:
        if analysis_date >= entry.start_date:
            selected = entry
        else:
            break
    return selected
