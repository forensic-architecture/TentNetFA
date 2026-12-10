#!/usr/bin/env python3
"""End-to-end TentNetFA + FA Post-Processing pipeline runner.

Drop GeoTIFFs into ``data/tiffs/`` and run a single command to execute:
    1. Image scanner / manifest generation (b2_image_scanner)
    2. Model inference (e_predict_json)
    3. Deduplication & GeoPackage merge (h_merge_geojsons, grouped by date
       automatically or combined under --date)
    4. FA 5-stage post-processing (outline/HZ/buffer, greenhouses, DBSCAN,
       and Orange/Yellow line cleanup) -> results_post-processing/

Usage:
    .venv/bin/python run_fa_pipeline.py
    .venv/bin/python run_fa_pipeline.py --clean
    .venv/bin/python run_fa_pipeline.py --date 2026-09-09
    .venv/bin/python run_fa_pipeline.py --skip-scan --skip-predict
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import click

REPO_ROOT = Path(__file__).resolve().parent
POST_PROCESSING_SCRIPT = REPO_ROOT / "post_processing" / "run_postprocessing.py"
DEFAULT_CONFIG = REPO_ROOT / "config.yaml"
DEFAULT_POST_OUTPUT_DIR = REPO_ROOT / "results_post-processing"


def _extract_yyyymmdd(filename: str) -> str | None:
    """Extract the last YYYYMMDD token from a filename."""
    matches = re.findall(r"(?<!\d)(20\d{2})(\d{2})(\d{2})(?!\d)", filename)
    if not matches:
        return None
    year, month, day = matches[-1]
    try:
        datetime(int(year), int(month), int(day))
        return f"{year}{month}{day}"
    except ValueError:
        return None


def _run_subprocess(cmd: list[str], step_label: str) -> None:
    """Run a pipeline stage subprocess, streaming stdout/stderr live."""
    click.echo("")
    click.echo("=" * 64)
    click.echo(step_label)
    click.echo("=" * 64)
    click.echo(f"$ {' '.join(str(c) for c in cmd)}\n")
    result = subprocess.run(cmd, cwd=str(REPO_ROOT))
    if result.returncode != 0:
        raise click.ClickException(
            f"{step_label} failed with exit code {result.returncode}."
        )


def _clear_folder(folder: Path, patterns: tuple[str, ...]) -> int:
    """Remove matching files from a folder (non-recursive)."""
    if not folder.is_dir():
        return 0
    removed = 0
    for pattern in patterns:
        for path in folder.glob(pattern):
            if path.is_file() or path.is_symlink():
                path.unlink()
                removed += 1
    return removed


def _merge_predictions(
    predictions_dir: Path,
    merged_dir: Path,
    merge_cfg: dict,
    date_override: str | None,
) -> list[tuple[Path, str]]:
    """Run h_merge_geojsons per date (or combined under date_override).

    Returns a list of ``(gpkg_path, 'YYYY-MM-DD')`` tuples for post-processing.
    """
    from displacement_tracker.h_merge_geojsons import merge_geojsons

    geojson_files = sorted(predictions_dir.glob("*.geojson")) + sorted(
        predictions_dir.glob("*.json")
    )
    if not geojson_files:
        raise click.ClickException(f"No prediction GeoJSON files found in {predictions_dir}")

    merge_kwargs = {
        key: merge_cfg[key]
        for key in (
            "min_distance_m",
            "agreement",
            "min_adj_peak",
            "adjustment_factor",
            "thresholds_config",
            "exclusion_zones_gpkg",
            "inclusion_zone",
        )
        if merge_cfg.get(key) is not None
    }

    merged_dir.mkdir(parents=True, exist_ok=True)

    # Mode A: Explicit --date -> combine all predictions into one dated GeoPackage
    if date_override:
        dt = datetime.strptime(date_override, "%Y-%m-%d")
        yyyymmdd = dt.strftime("%Y%m%d")
        out_gpkg = merged_dir / f"{yyyymmdd}.gpkg"
        click.echo(
            f"Merging all {len(geojson_files)} prediction file(s) -> {out_gpkg} (date: {date_override})"
        )
        merge_geojsons(str(predictions_dir), str(out_gpkg), **merge_kwargs)
        return [(out_gpkg, date_override)]

    # Mode B: Auto-group prediction files by YYYYMMDD in filename
    groups: dict[str, list[Path]] = defaultdict(list)
    undated: list[Path] = []
    for path in geojson_files:
        tag = _extract_yyyymmdd(path.name)
        if tag:
            groups[tag].append(path)
        else:
            undated.append(path)

    if undated:
        names = ", ".join(p.name for p in undated[:5])
        raise click.ClickException(
            f"Could not infer YYYYMMDD date from prediction file(s): {names}. "
            "Pass --date YYYY-MM-DD to merge them under a single date."
        )

    outputs: list[tuple[Path, str]] = []
    for yyyymmdd in sorted(groups):
        files = groups[yyyymmdd]
        formatted_date = f"{yyyymmdd[:4]}-{yyyymmdd[4:6]}-{yyyymmdd[6:8]}"
        out_gpkg = merged_dir / f"{yyyymmdd}.gpkg"
        click.echo(
            f"\nMerging {len(files)} prediction file(s) for {formatted_date} -> {out_gpkg}"
        )

        if len(groups) == 1:
            merge_geojsons(str(predictions_dir), str(out_gpkg), **merge_kwargs)
        else:
            # Stage symlinks for this date in a temp folder so merge_geojsons
            # deduplicates each date independently without moving user files.
            with tempfile.TemporaryDirectory(prefix=f"tentnet_merge_{yyyymmdd}_") as tmp:
                tmp_dir = Path(tmp)
                for src in files:
                    (tmp_dir / src.name).symlink_to(src.resolve())
                merge_geojsons(str(tmp_dir), str(out_gpkg), **merge_kwargs)

        outputs.append((out_gpkg, formatted_date))

    return outputs


@click.command()
@click.option(
    "-c",
    "--config",
    "config_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=DEFAULT_CONFIG,
    show_default=True,
    help="Path to TentNetFA config.yaml.",
)
@click.option(
    "--date",
    "date_override",
    type=str,
    default=None,
    help="Combine all predictions under one YYYY-MM-DD date (default: auto-group by YYYYMMDD in filenames).",
)
@click.option(
    "--output-dir",
    type=click.Path(path_type=Path),
    default=DEFAULT_POST_OUTPUT_DIR,
    show_default=True,
    help="Output directory for final post-processed GeoJSONs.",
)
@click.option(
    "--clean",
    is_flag=True,
    help="Clear existing files in manifest_folder and prediction output_folder before running.",
)
@click.option("--skip-scan", is_flag=True, help="Skip Stage 1 (b2_image_scanner).")
@click.option("--skip-predict", is_flag=True, help="Skip Stage 2 (e_predict_json).")
@click.option("--skip-merge", is_flag=True, help="Skip Stage 3 (h_merge_geojsons) and run post-processing on existing merged .gpkg files.")
@click.option("--skip-postprocess", is_flag=True, help="Stop after Stage 3 (.gpkg merge).")
@click.option("--save-intermediates", is_flag=True, help="Pass --save-intermediates to FA post-processing.")
@click.option("--skip-line-cleanup", is_flag=True, help="Pass --skip-line-cleanup to FA post-processing.")
@click.option(
    "--dry-run",
    is_flag=True,
    help="Print resolved paths and stages without executing them.",
)
def cli(
    config_path: Path,
    date_override: str | None,
    output_dir: Path,
    clean: bool,
    skip_scan: bool,
    skip_predict: bool,
    skip_merge: bool,
    skip_postprocess: bool,
    save_intermediates: bool,
    skip_line_cleanup: bool,
    dry_run: bool,
) -> None:
    """Run the full TentNetFA pipeline from GeoTIFFs to final post-processed GeoJSONs."""
    from displacement_tracker.util.config import load_flow_config

    if date_override:
        try:
            datetime.strptime(date_override, "%Y-%m-%d")
        except ValueError as exc:
            raise click.ClickException(
                f"Invalid --date '{date_override}'. Expected YYYY-MM-DD."
            ) from exc

    params = load_flow_config(str(config_path), "predict")
    geotiff_dir = Path(params["geotiff_dir"])
    manifest_dir = Path(params["manifest_folder"])
    predictions_dir = Path(params["prediction"]["output_folder"])
    merge_cfg = params.get("merge") or {}
    merge_output = Path(merge_cfg.get("output", "data/merged/merged.gpkg"))
    merged_dir = merge_output.parent

    python_exe = sys.executable

    click.echo("=" * 64)
    click.echo("TentNetFA Full Pipeline")
    click.echo("=" * 64)
    click.echo(f"Config:          {config_path}")
    click.echo(f"GeoTIFFs dir:    {geotiff_dir}")
    click.echo(f"Manifests dir:   {manifest_dir}")
    click.echo(f"Predictions dir: {predictions_dir}")
    click.echo(f"Merged dir:      {merged_dir}")
    click.echo(f"Final output:    {output_dir}")
    if date_override:
        click.echo(f"Date override:   {date_override}")

    if dry_run:
        click.echo("\n[Dry run] Stages that would run:")
        click.echo(f"  1. Scan GeoTIFFs -> manifests:   {'SKIP' if skip_scan else 'RUN'}")
        click.echo(f"  2. Model inference -> GeoJSONs:  {'SKIP' if skip_predict else 'RUN'}")
        click.echo(f"  3. Deduplicate & merge -> .gpkg: {'SKIP' if skip_merge else 'RUN'}")
        click.echo(f"  4. FA post-processing -> JSON:   {'SKIP' if skip_postprocess else 'RUN'}")
        return

    if clean:
        removed_m = _clear_folder(manifest_dir, ("*.parquet", "*.h5", "*.hdf5"))
        removed_p = _clear_folder(predictions_dir, ("*.json", "*.geojson"))
        click.echo(
            f"\n[--clean] Cleared {removed_m} manifest(s) and {removed_p} prediction file(s)."
        )

    # Pre-flight check for GeoTIFFs if scanning
    if not skip_scan:
        tiffs = list(geotiff_dir.glob("*.tif")) + list(geotiff_dir.glob("*.tiff"))
        if not tiffs:
            raise click.ClickException(
                f"No .tif/.tiff files found in {geotiff_dir}. "
                "Add GeoTIFFs there first, or pass --skip-scan to use existing manifests."
            )
        click.echo(f"Found {len(tiffs)} GeoTIFF file(s) in {geotiff_dir}.")

    # Stage 1: Image scanner (build manifests)
    if not skip_scan:
        _run_subprocess(
            [python_exe, "-m", "displacement_tracker.b2_image_scanner", str(config_path)],
            "Stage 1/4: Scanning GeoTIFFs & building manifests",
        )
    else:
        click.echo("\n[Stage 1/4] Skipped (--skip-scan).")

    # Stage 2: Model inference
    if not skip_predict:
        _run_subprocess(
            [python_exe, "-m", "displacement_tracker.e_predict_json", str(config_path)],
            "Stage 2/4: Running model predictions",
        )
    else:
        click.echo("\n[Stage 2/4] Skipped (--skip-predict).")

    # Stage 3: Deduplication & GeoPackage merge
    if not skip_merge:
        click.echo("")
        click.echo("=" * 64)
        click.echo("Stage 3/4: Deduplicating & merging predictions into GeoPackage(s)")
        click.echo("=" * 64)
        merged_targets = _merge_predictions(
            predictions_dir=predictions_dir,
            merged_dir=merged_dir,
            merge_cfg=merge_cfg,
            date_override=date_override,
        )
    else:
        click.echo("\n[Stage 3/4] Skipped (--skip-merge).")
        if date_override:
            yyyymmdd = datetime.strptime(date_override, "%Y-%m-%d").strftime("%Y%m%d")
            candidate = merged_dir / f"{yyyymmdd}.gpkg"
            if not candidate.exists():
                candidate = merge_output
            if not candidate.exists():
                raise click.ClickException(f"No merged .gpkg found at {candidate}")
            merged_targets = [(candidate, date_override)]
        else:
            dated_gpkgs = [
                (p, f"{tag[:4]}-{tag[4:6]}-{tag[6:8]}")
                for p in sorted(merged_dir.glob("*.gpkg"))
                if (tag := _extract_yyyymmdd(p.name)) is not None
            ]
            if not dated_gpkgs:
                raise click.ClickException(
                    f"No YYYYMMDD.gpkg files found in {merged_dir}. "
                    "Pass --date YYYY-MM-DD if using merged.gpkg."
                )
            merged_targets = dated_gpkgs

    # Stage 4: FA 5-stage post-processing
    if not skip_postprocess:
        for gpkg_path, formatted_date in merged_targets:
            cmd = [
                python_exe,
                str(POST_PROCESSING_SCRIPT),
                str(gpkg_path),
                "--date",
                formatted_date,
                "--output-dir",
                str(output_dir),
            ]
            if save_intermediates:
                cmd.append("--save-intermediates")
            if skip_line_cleanup:
                cmd.append("--skip-line-cleanup")

            _run_subprocess(
                cmd,
                f"Stage 4/4: FA Post-Processing ({gpkg_path.name} -> {formatted_date})",
            )
    else:
        click.echo("\n[Stage 4/4] Skipped (--skip-postprocess).")

    click.echo("")
    click.echo("=" * 64)
    click.echo("Full pipeline finished successfully!")
    click.echo(f"Final outputs in: {output_dir}")
    click.echo("=" * 64)


if __name__ == "__main__":
    cli()
