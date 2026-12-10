"""Streamlined FA tent prediction post-processing pipeline.

Consolidates the five-stage Jupyter workflow into a single reproducible CLI:
    1. GeoPackage (.gpkg) -> standardized Point features with 'date' property
       (geopackage_processing.ipynb, section 1)
    2. Spatial cleanup: trim to Gaza outline, protect active Humanitarian Zone
       (HZ), remove unprotected points inside the active buffer zone
       (post_processing_may.ipynb — auto-selects buffer & HZ layers by date,
       defaulting to #AFTER OCT 10 for dates >= 2025-10-10)
    3. Greenhouse removal: drop points intersecting greenhouse polygons
       (greenhouses.ipynb — runs BEFORE DBSCAN)
    4. DBSCAN clustering: protect points inside humanitarian_min.geojson,
       cluster remaining points per date (haversine, eps=20m, min_samples=5),
       and drop isolated noise points
       (DBSCAN.ipynb, section 1)
    5. Orange/Yellow line cleanup (auto-enabled for dates >= 2025-10-10):
       keep points west of orange_line.geojson, apply strict density check
       (eps=15m, min_samples=11 in EPSG:3857) between orange & yellow lines,
       and drop all points east of yellow_line.geojson
       (line_cleanup.ipynb)

Usage:
    .venv/bin/python post_processing/run_postprocessing.py results/20260805.gpkg
    .venv/bin/python post_processing/run_postprocessing.py results/
    .venv/bin/python post_processing/run_postprocessing.py data/merged/merged.gpkg --date 2026-09-09
"""

from __future__ import annotations

import json
import re
import warnings
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import click
import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Polygon, shape
from shapely.ops import unary_union
from shapely.prepared import prep
from shapely.validation import make_valid
from sklearn.cluster import DBSCAN

from layer_schedule import (
    DBSCAN_EXCLUSION_LAYER,
    DEFAULT_LAYERS_DIR,
    GREENHOUSES_LAYER,
    LINE_CLEANUP_START_DATE,
    ORANGE_LINE_LAYER,
    OUTLINE_LAYER,
    YELLOW_LINE_LAYER,
    resolve_period_layers,
)

# Suppress harmless geopandas/pyogrio runtime warnings on empty spatial joins
warnings.filterwarnings("ignore", category=UserWarning)

PROJECTED_CRS = "EPSG:32636"
WEB_MERCATOR_CRS = "EPSG:3857"
WGS84_CRS = "EPSG:4326"
EARTH_RADIUS_M = 6371000.0
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent.parent / "results_post-processing"


def _infer_date_from_filename(path: Path) -> str | None:
    """Extract YYYY-MM-DD from filenames containing YYYYMMDD (e.g. 20260909.gpkg)."""
    matches = re.findall(r"(?<!\d)(20\d{2})(\d{2})(\d{2})(?!\d)", path.stem)
    if not matches:
        return None
    year, month, day = matches[-1]
    try:
        dt = datetime(int(year), int(month), int(day))
        return dt.strftime("%Y-%m-%d")
    except ValueError:
        return None


def _default_output_path(formatted_date: str, output_dir: Path) -> Path:
    """Build default output filename matching tents_model_09sep26.json."""
    dt = datetime.strptime(formatted_date, "%Y-%m-%d")
    tag = dt.strftime("%d%b%y").lower()
    return output_dir / f"tents_model_{tag}.json"


def _clean_date_series(series: pd.Series) -> pd.Series:
    """Normalize a date column to 'YYYY-MM-DD' strings without timestamps."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return series.dt.strftime("%Y-%m-%d")
    return (
        series.astype(str)
        .str.strip()
        .str.replace(r"T:?00:00:00.*", "", regex=True)
        .str.replace(r"\s+00:00:00.*", "", regex=True)
    )


def _export_geojson(
    gdf: gpd.GeoDataFrame,
    output_path: Path,
    decimals: int = 6,
) -> int:
    """Write a Point GeoDataFrame as a minified WGS84 GeoJSON FeatureCollection."""
    if gdf.crs is None:
        gdf_wgs = gdf.set_crs(WGS84_CRS)
    elif gdf.crs.to_epsg() != 4326:
        gdf_wgs = gdf.to_crs(WGS84_CRS)
    else:
        gdf_wgs = gdf

    xs = np.round(gdf_wgs.geometry.x.to_numpy(), decimals)
    ys = np.round(gdf_wgs.geometry.y.to_numpy(), decimals)
    dates = _clean_date_series(gdf_wgs["date"]).tolist()

    features = [
        {
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [float(x), float(y)]},
            "properties": {"date": d},
        }
        for x, y, d in zip(xs, ys, dates)
    ]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(
            {"type": "FeatureCollection", "features": features},
            f,
            separators=(",", ":"),
        )
    return len(features)


def step1_load_predictions(
    input_path: Path,
    formatted_date: str | None,
) -> tuple[gpd.GeoDataFrame, str]:
    """Step 1: Load .gpkg (or .json/.geojson) and standardize geometry + date."""
    click.echo(f"[1/5] Loading predictions from {input_path}...")
    gdf = gpd.read_file(input_path)

    valid_mask = gdf.geometry.notna() & (~gdf.geometry.is_empty) & (gdf.geometry.geom_type == "Point")
    dropped = int((~valid_mask).sum())
    if dropped:
        click.echo(f"      Dropped {dropped} invalid/non-Point geometries.")
    gdf = gdf.loc[valid_mask].copy()

    if gdf.crs is None:
        gdf = gdf.set_crs(WGS84_CRS)
    elif gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs(WGS84_CRS)

    resolved_date = formatted_date or _infer_date_from_filename(input_path)
    if resolved_date:
        gdf["date"] = resolved_date
    elif "date" in gdf.columns and gdf["date"].notna().any():
        gdf["date"] = _clean_date_series(gdf["date"])
        resolved_date = str(pd.to_datetime(gdf["date"], errors="coerce").max().strftime("%Y-%m-%d"))
    else:
        raise click.ClickException(
            f"Could not infer analysis date from filename '{input_path.name}' or a 'date' column. "
            "Please pass --date YYYY-MM-DD."
        )

    gdf = gdf[["date", "geometry"]].reset_index(drop=True)
    click.echo(f"      Loaded {len(gdf):,} tent points (date: {resolved_date}).")
    return gdf, resolved_date


def _load_active_hz(hz_path: Path, target_dt: pd.Timestamp) -> gpd.GeoDataFrame:
    """Load Humanitarian Zone layer and filter to polygons active on target_dt."""
    hz_gdf = gpd.read_file(hz_path).to_crs(PROJECTED_CRS)
    if "safe_date" in hz_gdf.columns:
        hz_gdf["safe_date"] = pd.to_datetime(hz_gdf["safe_date"], errors="coerce")
        if "end_date" in hz_gdf.columns:
            hz_gdf["end_date"] = pd.to_datetime(hz_gdf["end_date"], errors="coerce")
            return hz_gdf[
                (hz_gdf["safe_date"] <= target_dt)
                & (hz_gdf["end_date"].isna() | (hz_gdf["end_date"] >= target_dt))
            ]
        return hz_gdf[hz_gdf["safe_date"] <= target_dt]
    return hz_gdf


def step2_spatial_cleanup(
    tents_gdf: gpd.GeoDataFrame,
    analysis_date: str,
    outline_path: Path,
    buffer_path: Path,
    hz_path: Path,
) -> gpd.GeoDataFrame:
    """Step 2: Trim to Gaza outline, protect active HZ, drop unprotected points in buffer."""
    click.echo(f"[2/5] Spatial cleanup for {analysis_date}...")
    click.echo(f"      Outline: {outline_path.name}")
    click.echo(f"      Buffer:  {buffer_path.name}")
    click.echo(f"      HZ:      {hz_path.name}")

    target_dt = pd.to_datetime(analysis_date)
    tents_proj = tents_gdf.to_crs(PROJECTED_CRS)
    outline_gdf = gpd.read_file(outline_path).to_crs(PROJECTED_CRS)
    buffer_gdf = gpd.read_file(buffer_path).to_crs(PROJECTED_CRS)
    active_hz = _load_active_hz(hz_path, target_dt)

    before_outline = len(tents_proj)
    tents_proj = gpd.sjoin(tents_proj, outline_gdf[["geometry"]], how="inner", predicate="within")
    tents_proj = tents_proj.drop(columns=["index_right"], errors="ignore")
    tents_proj = tents_proj[~tents_proj.index.duplicated(keep="first")].reset_index(drop=True)
    click.echo(
        f"      Gaza outline trim: {len(tents_proj):,} kept "
        f"({before_outline - len(tents_proj):,} outside outline dropped)"
    )

    if len(active_hz) > 0:
        hz_joined = gpd.sjoin(tents_proj, active_hz[["geometry"]], how="left", predicate="within")
        protected_idx = hz_joined.loc[hz_joined["index_right"].notna()].index.unique()
        is_protected = tents_proj.index.isin(protected_idx)
    else:
        is_protected = np.zeros(len(tents_proj), dtype=bool)

    protected_tents = tents_proj.loc[is_protected].copy()
    unprotected_tents = tents_proj.loc[~is_protected].copy()
    click.echo(
        f"      Protected (HZ): {len(protected_tents):,} | "
        f"Subject to buffer filter: {len(unprotected_tents):,}"
    )

    if len(unprotected_tents) > 0 and len(buffer_gdf) > 0:
        t_buf = gpd.sjoin(unprotected_tents, buffer_gdf[["geometry"]], how="inner", predicate="within")
        buf_idx = t_buf.index.unique()
        unprotected_clean = unprotected_tents.loc[~unprotected_tents.index.isin(buf_idx)].copy()
        removed_buf = len(unprotected_tents) - len(unprotected_clean)
    else:
        unprotected_clean = unprotected_tents
        removed_buf = 0

    tents_clean = pd.concat([protected_tents, unprotected_clean], ignore_index=True)
    click.echo(
        f"      Buffer filter removed {removed_buf:,} points -> {len(tents_clean):,} remaining."
    )
    return tents_clean.to_crs(WGS84_CRS)


def step3_remove_greenhouses(
    tents_gdf: gpd.GeoDataFrame,
    greenhouses_path: Path,
) -> gpd.GeoDataFrame:
    """Step 3: Remove points intersecting greenhouse polygons (before DBSCAN)."""
    click.echo(f"[3/5] Removing greenhouse overlaps ({greenhouses_path.name})...")
    greenhouses = gpd.read_file(greenhouses_path)

    points = tents_gdf
    if points.crs != greenhouses.crs:
        points = points.to_crs(greenhouses.crs)

    before = len(points)
    joined = gpd.sjoin(points, greenhouses[["geometry"]], how="left", predicate="intersects")
    outside = joined.loc[joined["index_right"].isna()]
    filtered = outside[points.columns].copy()
    filtered = filtered[~filtered.index.duplicated(keep="first")].reset_index(drop=True)
    filtered["date"] = _clean_date_series(filtered["date"])

    removed = before - len(filtered)
    click.echo(f"      Greenhouse filter removed {removed:,} points -> {len(filtered):,} remaining.")
    return filtered.to_crs(WGS84_CRS)


def _load_exclusion_polygon(exclusion_path: Path):
    """Load humanitarian_min.geojson as a prepared Shapely geometry."""
    with exclusion_path.open("r", encoding="utf-8") as f:
        poly_data = json.load(f)

    if poly_data.get("type") == "FeatureCollection":
        geoms = [shape(feat["geometry"]) for feat in poly_data.get("features", []) if feat.get("geometry")]
        if not geoms:
            return None
        geom = geoms[0] if len(geoms) == 1 else unary_union(geoms)
    elif poly_data.get("type") == "Feature":
        geom = shape(poly_data["geometry"])
    else:
        geom = shape(poly_data)

    return prep(geom)


def step4_dbscan_clustering(
    tents_gdf: gpd.GeoDataFrame,
    exclusion_path: Path,
    eps_m: float = 20.0,
    min_samples: int = 5,
) -> gpd.GeoDataFrame:
    """Step 4: Protect points inside humanitarian_min, run haversine DBSCAN on the rest."""
    click.echo(
        f"[4/5] Running DBSCAN clustering (eps={eps_m}m, min_samples={min_samples}, "
        f"protected zone={exclusion_path.name})..."
    )
    tents_wgs = tents_gdf.to_crs(WGS84_CRS).reset_index(drop=True)
    prepared_poly = _load_exclusion_polygon(exclusion_path)

    if prepared_poly is not None:
        is_protected = np.array([prepared_poly.contains(pt) for pt in tents_wgs.geometry], dtype=bool)
    else:
        is_protected = np.zeros(len(tents_wgs), dtype=bool)

    protected_indices = np.flatnonzero(is_protected)
    cluster_indices = np.flatnonzero(~is_protected)

    click.echo(
        f"      Protected (No DBSCAN): {len(protected_indices):,} | "
        f"To be clustered: {len(cluster_indices):,}"
    )

    date_bins: dict[str, list[int]] = defaultdict(list)
    dates_arr = tents_wgs["date"].to_numpy()
    for idx in cluster_indices:
        date_bins[str(dates_arr[idx])].append(int(idx))

    eps_rad = eps_m / EARTH_RADIUS_M
    dbscan = DBSCAN(
        eps=eps_rad,
        min_samples=min_samples,
        algorithm="ball_tree",
        metric="haversine",
    )

    kept_cluster_indices: list[int] = []
    total_noise = 0
    lons = tents_wgs.geometry.x.to_numpy()
    lats = tents_wgs.geometry.y.to_numpy()

    for _date_key, idx_list in date_bins.items():
        if len(idx_list) < min_samples:
            total_noise += len(idx_list)
            continue

        coords_rad = np.column_stack(
            [np.radians(lats[idx_list]), np.radians(lons[idx_list])]
        )
        labels = dbscan.fit_predict(coords_rad)

        for pos, label in enumerate(labels):
            if label != -1:
                kept_cluster_indices.append(idx_list[pos])
            else:
                total_noise += 1

    final_indices = list(protected_indices) + kept_cluster_indices
    final_gdf = tents_wgs.iloc[final_indices].reset_index(drop=True)
    click.echo(
        f"      DBSCAN complete: {len(final_gdf):,} kept | {total_noise:,} noise points removed."
    )
    return final_gdf


def _extract_2d_coords(geometry) -> list[tuple[float, float]]:
    """Safely extract 2D coordinates from a LineString or MultiLineString."""
    if geometry.geom_type == "LineString":
        raw_coords = list(geometry.coords)
    elif geometry.geom_type == "MultiLineString":
        raw_coords = [pt for part in geometry.geoms for pt in part.coords]
    else:
        raise ValueError(f"Unsupported geometry type for line layer: {geometry.geom_type}")
    return [(float(c[0]), float(c[1])) for c in raw_coords]


def _build_line_boundaries(
    orange_line_path: Path,
    yellow_line_path: Path,
    outline_path: Path,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Build Orange Zone and Between-Lines polygons clipped to Gaza outline (line_cleanup.ipynb)."""
    orange_line = gpd.read_file(orange_line_path)
    yellow_line = gpd.read_file(yellow_line_path)
    region = gpd.read_file(outline_path)

    coords_orange = _extract_2d_coords(orange_line.geometry.iloc[0])
    coords_yellow = _extract_2d_coords(yellow_line.geometry.iloc[0])

    between_poly = make_valid(Polygon(coords_orange + coords_yellow[::-1]))
    orange_poly = make_valid(Polygon(coords_orange))

    line_crs = orange_line.crs or WGS84_CRS
    between_gdf = gpd.GeoDataFrame(geometry=[between_poly], crs=line_crs)
    orange_gdf = gpd.GeoDataFrame(geometry=[orange_poly], crs=line_crs)

    if region.crs != line_crs:
        region = region.to_crs(line_crs)

    boundary_between = gpd.overlay(between_gdf, region[["geometry"]], how="intersection")
    boundary_orange = gpd.overlay(orange_gdf, region[["geometry"]], how="intersection")
    return boundary_orange, boundary_between


def step5_line_cleanup(
    tents_gdf: gpd.GeoDataFrame,
    orange_line_path: Path,
    yellow_line_path: Path,
    outline_path: Path,
    line_eps_m: float = 15.0,
    line_min_samples: int = 11,
) -> gpd.GeoDataFrame:
    """Step 5: Orange/Yellow line cleanup (line_cleanup.ipynb).

    - Inside Orange Zone: kept automatically.
    - Between Orange and Yellow lines: kept only if passing dense DBSCAN
      (eps=15m, min_samples=11 in EPSG:3857).
    - East of Yellow line (outside both zones): dropped completely.
    """
    click.echo(
        f"[5/5] Orange/Yellow line cleanup ({orange_line_path.name}, {yellow_line_path.name}; "
        f"between-zone eps={line_eps_m}m, min_samples={line_min_samples})..."
    )
    boundary_orange, boundary_between = _build_line_boundaries(
        orange_line_path, yellow_line_path, outline_path
    )

    points = tents_gdf.reset_index(drop=True)
    if points.crs != boundary_orange.crs:
        points = points.to_crs(boundary_orange.crs)

    before_total = len(points)
    in_orange = gpd.sjoin(points, boundary_orange[["geometry"]], how="inner", predicate="within")
    in_orange = in_orange.drop(columns=["index_right"], errors="ignore")
    in_orange = in_orange[~in_orange.index.duplicated(keep="first")].copy()
    in_orange["area_flag"] = "orange"

    in_between = gpd.sjoin(points, boundary_between[["geometry"]], how="inner", predicate="within")
    in_between = in_between.drop(columns=["index_right"], errors="ignore")
    in_between = in_between[~in_between.index.duplicated(keep="first")].copy()
    in_between["area_flag"] = "between"

    combined = pd.concat([in_orange, in_between])
    combined = combined[~combined.index.duplicated(keep="first")].copy()

    east_dropped = before_total - len(combined)
    click.echo(
        f"      Orange Zone (kept): {len(in_orange):,} | "
        f"Between Lines (density check): {len(combined) - len(in_orange):,} | "
        f"East of Yellow Line (dropped): {east_dropped:,}"
    )

    if len(combined) == 0:
        return points.iloc[0:0].to_crs(WGS84_CRS)

    points_metric = combined.to_crs(WEB_MERCATOR_CRS)
    coords = np.column_stack([points_metric.geometry.x.to_numpy(), points_metric.geometry.y.to_numpy()])
    labels = DBSCAN(eps=line_eps_m, min_samples=line_min_samples).fit_predict(coords)

    mask = (points_metric["area_flag"].to_numpy() == "orange") | (labels != -1)
    between_noise = int((~mask).sum())
    final_gdf = points_metric.loc[mask, ["date", "geometry"]].copy().to_crs(WGS84_CRS)
    final_gdf["date"] = _clean_date_series(final_gdf["date"])
    final_gdf = final_gdf.reset_index(drop=True)

    click.echo(
        f"      Line cleanup complete: {len(final_gdf):,} kept "
        f"({east_dropped:,} east of yellow line + {between_noise:,} sparse between-line points removed)."
    )
    return final_gdf


def run_single_file(
    input_path: Path,
    output_path: Path | None,
    output_dir: Path,
    date_override: str | None,
    layers_dir: Path,
    outline_layer: Path | None,
    buffer_layer: Path | None,
    hz_layer: Path | None,
    greenhouses_layer: Path | None,
    dbscan_exclusion_layer: Path | None,
    orange_line_layer: Path | None,
    yellow_line_layer: Path | None,
    eps_m: float,
    min_samples: int,
    line_eps_m: float,
    line_min_samples: int,
    skip_greenhouses: bool,
    skip_dbscan: bool,
    skip_line_cleanup: bool,
    force_line_cleanup: bool,
    skip_existing: bool,
    save_intermediates: bool,
) -> Path | None:
    """Execute the full post-processing pipeline on one input file."""
    # Check skip-existing early if date is inferable from filename
    inferred_date = date_override or _infer_date_from_filename(input_path)
    if skip_existing and inferred_date:
        candidate_output = output_path or _default_output_path(inferred_date, output_dir)
        if candidate_output.exists():
            click.echo(f"Skipping {input_path.name}: output already exists at {candidate_output}")
            return None

    click.echo("=" * 64)
    click.echo(f"FA Post-Processing Pipeline: {input_path.name}")
    click.echo("=" * 64)

    # Step 1: Load .gpkg -> standardized GeoDataFrame
    tents_gdf, analysis_date = step1_load_predictions(input_path, date_override)

    final_output = output_path or _default_output_path(analysis_date, output_dir)
    if skip_existing and final_output.exists():
        click.echo(f"Skipping {input_path.name}: output already exists at {final_output}")
        return None

    # Resolve layers based on analysis_date (defaults to #AFTER OCT 10 for >= 2025-10-10)
    analysis_dt = datetime.strptime(analysis_date, "%Y-%m-%d").date()
    period = resolve_period_layers(analysis_dt)
    click.echo(f"      Matched schedule period: {period.label}")

    resolved_outline = outline_layer or (layers_dir / OUTLINE_LAYER)
    resolved_buffer = buffer_layer or (layers_dir / period.buffer_file)
    resolved_hz = hz_layer or (layers_dir / period.hz_file)
    resolved_greenhouses = greenhouses_layer or (layers_dir / GREENHOUSES_LAYER)
    resolved_exclusion = dbscan_exclusion_layer or (layers_dir / DBSCAN_EXCLUSION_LAYER)
    resolved_orange = orange_line_layer or (layers_dir / ORANGE_LINE_LAYER)
    resolved_yellow = yellow_line_layer or (layers_dir / YELLOW_LINE_LAYER)

    interm_dir = final_output.parent / "intermediates" / final_output.stem

    if save_intermediates:
        _export_geojson(tents_gdf, interm_dir / "1_raw.json")

    # Step 2: Gaza outline + HZ protection + buffer removal
    tents_gdf = step2_spatial_cleanup(
        tents_gdf=tents_gdf,
        analysis_date=analysis_date,
        outline_path=resolved_outline,
        buffer_path=resolved_buffer,
        hz_path=resolved_hz,
    )
    if save_intermediates:
        _export_geojson(tents_gdf, interm_dir / "2_cleaned_buffer_hz.json")

    # Step 3: Greenhouse removal (before DBSCAN)
    if not skip_greenhouses:
        tents_gdf = step3_remove_greenhouses(tents_gdf, resolved_greenhouses)
        if save_intermediates:
            _export_geojson(tents_gdf, interm_dir / "3_no_greenhouses.json")
    else:
        click.echo("[3/5] Skipping greenhouse removal (--skip-greenhouses).")

    # Step 4: DBSCAN clustering
    if not skip_dbscan:
        tents_gdf = step4_dbscan_clustering(
            tents_gdf=tents_gdf,
            exclusion_path=resolved_exclusion,
            eps_m=eps_m,
            min_samples=min_samples,
        )
        if save_intermediates:
            _export_geojson(tents_gdf, interm_dir / "4_dbscan.json")
    else:
        click.echo("[4/5] Skipping DBSCAN clustering (--skip-dbscan).")

    # Step 5: Orange/Yellow line cleanup (auto-enabled for dates >= 2025-10-10)
    should_run_line_cleanup = (
        not skip_line_cleanup
        and (force_line_cleanup or analysis_dt >= LINE_CLEANUP_START_DATE)
    )
    if should_run_line_cleanup:
        tents_gdf = step5_line_cleanup(
            tents_gdf=tents_gdf,
            orange_line_path=resolved_orange,
            yellow_line_path=resolved_yellow,
            outline_path=resolved_outline,
            line_eps_m=line_eps_m,
            line_min_samples=line_min_samples,
        )
    elif skip_line_cleanup:
        click.echo("[5/5] Skipping Orange/Yellow line cleanup (--skip-line-cleanup).")
    else:
        click.echo(
            f"[5/5] Skipping Orange/Yellow line cleanup "
            f"(date {analysis_date} < {LINE_CLEANUP_START_DATE.isoformat()})."
        )

    written = _export_geojson(tents_gdf, final_output)
    click.echo(f"\nDone! Saved {written:,} tents to {final_output}")
    return final_output


@click.command()
@click.argument("input_path", type=click.Path(exists=True, path_type=Path))
@click.option(
    "-o",
    "--output",
    "output_path",
    type=click.Path(path_type=Path),
    default=None,
    help="Output GeoJSON path (single-file mode). Defaults to results_post-processing/tents_model_<DDmonYY>.json.",
)
@click.option(
    "--output-dir",
    type=click.Path(path_type=Path),
    default=DEFAULT_OUTPUT_DIR,
    show_default=True,
    help="Directory for output files when --output is not specified.",
)
@click.option(
    "--date",
    "date_override",
    type=str,
    default=None,
    help="Analysis date in YYYY-MM-DD format. Auto-inferred from YYYYMMDD filename if omitted.",
)
@click.option(
    "--layers-dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    default=DEFAULT_LAYERS_DIR,
    show_default=True,
    help="Directory containing geospatial layer files.",
)
@click.option("--outline-layer", type=click.Path(exists=True, path_type=Path), default=None, help="Override Gaza outline layer.")
@click.option("--buffer-layer", type=click.Path(exists=True, path_type=Path), default=None, help="Override buffer exclusion layer.")
@click.option("--hz-layer", type=click.Path(exists=True, path_type=Path), default=None, help="Override Humanitarian Zone layer.")
@click.option("--greenhouses-layer", type=click.Path(exists=True, path_type=Path), default=None, help="Override greenhouses polygon layer.")
@click.option("--dbscan-exclusion-layer", type=click.Path(exists=True, path_type=Path), default=None, help="Override DBSCAN protected zone layer.")
@click.option("--orange-line-layer", type=click.Path(exists=True, path_type=Path), default=None, help="Override orange line layer.")
@click.option("--yellow-line-layer", type=click.Path(exists=True, path_type=Path), default=None, help="Override yellow line layer.")
@click.option("--eps-m", type=float, default=20.0, show_default=True, help="Step 4 DBSCAN search radius in metres.")
@click.option("--min-samples", type=int, default=5, show_default=True, help="Step 4 DBSCAN minimum points per cluster.")
@click.option("--line-eps-m", type=float, default=15.0, show_default=True, help="Step 5 between-lines DBSCAN radius in metres.")
@click.option("--line-min-samples", type=int, default=11, show_default=True, help="Step 5 between-lines DBSCAN min samples.")
@click.option("--skip-greenhouses", is_flag=True, help="Skip greenhouse polygon filtering.")
@click.option("--skip-dbscan", is_flag=True, help="Skip Step 4 DBSCAN clustering.")
@click.option("--skip-line-cleanup", is_flag=True, help="Skip Step 5 Orange/Yellow line cleanup.")
@click.option("--force-line-cleanup", is_flag=True, help="Run Step 5 Orange/Yellow line cleanup even for dates before 2025-10-10.")
@click.option("--skip-existing", is_flag=True, help="Skip files whose output GeoJSON already exists.")
@click.option(
    "--save-intermediates",
    is_flag=True,
    help="Also save intermediate GeoJSONs after steps 1, 2, 3, and 4.",
)
def cli(
    input_path: Path,
    output_path: Path | None,
    output_dir: Path,
    date_override: str | None,
    layers_dir: Path,
    outline_layer: Path | None,
    buffer_layer: Path | None,
    hz_layer: Path | None,
    greenhouses_layer: Path | None,
    dbscan_exclusion_layer: Path | None,
    orange_line_layer: Path | None,
    yellow_line_layer: Path | None,
    eps_m: float,
    min_samples: int,
    line_eps_m: float,
    line_min_samples: int,
    skip_greenhouses: bool,
    skip_dbscan: bool,
    skip_line_cleanup: bool,
    force_line_cleanup: bool,
    skip_existing: bool,
    save_intermediates: bool,
) -> None:
    """Run FA post-processing on a prediction .gpkg file (or a folder of .gpkg files)."""
    if input_path.is_dir():
        if output_path is not None:
            raise click.ClickException("Use --output-dir (not --output) when input is a directory.")
        gpkg_files = sorted(input_path.glob("*.gpkg"))
        if not gpkg_files:
            raise click.ClickException(f"No .gpkg files found in {input_path}")
        for gpkg in gpkg_files:
            run_single_file(
                input_path=gpkg,
                output_path=None,
                output_dir=output_dir,
                date_override=date_override,
                layers_dir=layers_dir,
                outline_layer=outline_layer,
                buffer_layer=buffer_layer,
                hz_layer=hz_layer,
                greenhouses_layer=greenhouses_layer,
                dbscan_exclusion_layer=dbscan_exclusion_layer,
                orange_line_layer=orange_line_layer,
                yellow_line_layer=yellow_line_layer,
                eps_m=eps_m,
                min_samples=min_samples,
                line_eps_m=line_eps_m,
                line_min_samples=line_min_samples,
                skip_greenhouses=skip_greenhouses,
                skip_dbscan=skip_dbscan,
                skip_line_cleanup=skip_line_cleanup,
                force_line_cleanup=force_line_cleanup,
                skip_existing=skip_existing,
                save_intermediates=save_intermediates,
            )
    else:
        run_single_file(
            input_path=input_path,
            output_path=output_path,
            output_dir=output_dir,
            date_override=date_override,
            layers_dir=layers_dir,
            outline_layer=outline_layer,
            buffer_layer=buffer_layer,
            hz_layer=hz_layer,
            greenhouses_layer=greenhouses_layer,
            dbscan_exclusion_layer=dbscan_exclusion_layer,
            orange_line_layer=orange_line_layer,
            yellow_line_layer=yellow_line_layer,
            eps_m=eps_m,
            min_samples=min_samples,
            line_eps_m=line_eps_m,
            line_min_samples=line_min_samples,
            skip_greenhouses=skip_greenhouses,
            skip_dbscan=skip_dbscan,
            skip_line_cleanup=skip_line_cleanup,
            force_line_cleanup=force_line_cleanup,
            skip_existing=skip_existing,
            save_intermediates=save_intermediates,
        )


if __name__ == "__main__":
    cli()
