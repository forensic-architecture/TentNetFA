# FA Tent Post-Processing

Streamlined post-processing pipeline that takes TentNetFA `.gpkg` prediction outputs (from `h_merge_geojsons`) and produces final cleaned, clustered GeoJSONs in `results_post-processing/`.

## Pipeline Steps

1. **Standardize GeoPackage (`geopackage_processing.ipynb` §1):** Loads Point geometries in `EPSG:4326` and attaches a clean `YYYY-MM-DD` `date` property (inferred from `YYYYMMDD.gpkg` filename or `--date`).
2. **Spatial Cleanup (`post_processing_may.ipynb`):**
   - Trims points to the Gaza Strip outline (`layers/gaza_strip.json`) in `EPSG:32636`.
   - Protects points inside the temporally active Humanitarian Zone (`safe_date <= date <= end_date`).
   - Drops unprotected points inside the active buffer zone.
   - Automatically selects the right buffer & Humanitarian Zone layers from the date schedule (defaulting to **#AFTER OCT 10**: `yellow-line-zone.json` + `humanitarian_zone_sept.json` for all dates `>= 2025-10-10`).
3. **Greenhouse Removal (`greenhouses.ipynb`):** Drops any point intersecting `layers/green_houses.geojson` **before** DBSCAN clustering.
4. **DBSCAN Tent Clustering (`DBSCAN.ipynb` §1):**
   - Protects points inside `layers/humanitarian_min.geojson` (no DBSCAN applied).
   - Runs haversine DBSCAN (`eps=20m`, `min_samples=5`) per date on remaining points and drops isolated noise points.
5. **Orange/Yellow Line Cleanup (`line_cleanup.ipynb`, auto-enabled for dates `>= 2025-10-10`):**
   - **West of Orange Line** (`layers/orange_line.geojson`): kept automatically.
   - **Between Orange and Yellow Lines:** kept only if passing dense DBSCAN (`eps=15m`, `min_samples=11` in `EPSG:3857`).
   - **East of Yellow Line** (`layers/yellow_line.geojson`): dropped completely.
   - Exports minified GeoJSON with coordinates rounded to 6 decimal places to `results_post-processing/`.

## Usage

### Full End-to-End Pipeline (GeoTIFFs → Final GeoJSON)

Drop your `.tif` files into `data/tiffs/` and run one command from the repo root:

```bash
# Run scan -> predict -> deduplicate/merge -> 5-stage FA post-processing
./run_pipeline.sh
# (equivalent to: .venv/bin/python run_fa_pipeline.py)

# Clear old manifests & predictions before starting a fresh run
./run_pipeline.sh --clean

# Force all GeoTIFFs to merge under a single date
./run_pipeline.sh --date 2026-09-09

# Resume from an intermediate stage (e.g., skip scan & predict)
./run_pipeline.sh --skip-scan --skip-predict
```

### Post-Processing Only (on existing `.gpkg` files)

Run on a single `.gpkg` file (date is auto-detected from `YYYYMMDD`):

```bash
.venv/bin/python post_processing/run_postprocessing.py results/20260805.gpkg
```

This writes `results_post-processing/tents_model_05aug26.json` by default.

### Common Options

```bash
# Batch-process all .gpkg files in results/, skipping dates already generated
.venv/bin/python post_processing/run_postprocessing.py results/ --skip-existing

# Specify date explicitly (e.g. for merged.gpkg) and custom output path
.venv/bin/python post_processing/run_postprocessing.py data/merged/merged.gpkg \
  --date 2026-09-09 \
  -o results_post-processing/tents_model_09sep26.json

# Also save intermediate GeoJSONs after steps 1, 2, 3, and 4 (for inspection in QGIS)
.venv/bin/python post_processing/run_postprocessing.py results/20260805.gpkg --save-intermediates

# Override DBSCAN or line-cleanup settings
.venv/bin/python post_processing/run_postprocessing.py results/20260805.gpkg \
  --eps-m 20 --min-samples 5 \
  --line-eps-m 15 --line-min-samples 11
```

## Date-to-Layer Schedule

| Period | Buffer Layer | Humanitarian Zone Layer | Orange/Yellow Line Cleanup |
|---|---|---|---|
| Oct 2023 – Apr 2024 | `buffer_preMay24.geojson` | `humanitarian_zone_oct24.json` | Off |
| May 2024 | `buffer_may24.geojson` | `humanitarian_zone_oct24.json` | Off |
| Jun – Sep 2024 | `buffer_june24.geojson` | `humanitarian_zone_oct24.json` | Off |
| Oct – Nov 2024 | `ceasefire_end_buffers.json` | `humanitarian_zone_oct24.json` | Off |
| Dec 2024 – Feb 2025 | `buffer_january25.json` | `humanitarian_zone_sept.json` | Off |
| Mar 2025 | `ceasefire_end_buffers_march.json` | `humanitarian_zone_sept.json` | Off |
| Apr – May 2025 | `buffer_april25.json` | `humanitarian_zone_sept.json` | Off |
| Jun – Jul 2025 | `buffer_jun25.json` | `humanitarian_zone_sept.json` | Off |
| Aug – Oct 9 2025 | `buffer_aug25.json` | `humanitarian_zone_sept.json` | Off |
| **After Oct 10 2025 (current)** | **`yellow-line-zone.json`** | **`humanitarian_zone_sept.json`** | **On** |
