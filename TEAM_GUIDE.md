# TentNetFA — Team Guide & Operational Runbook

---

## 1. What TentNetFA Does (and Why It Exists)

### Purpose
Following October 2023, large-scale and repeated displacement across the Gaza Strip (~1.9 million people, ~90% of the population) created an urgent need for granular, time-series maps of tent settlements — both to document human rights violations and to support humanitarian population nowcasting (e.g., live monthly estimates for UN OCHA, Acted, IMPACT, and Gaza NowPop).

Manually annotating individual tents across high-resolution Planet satellite imagery takes volunteers **days per image** and cannot scale across the entire Strip over time. **TentNetFA** automates this detection, processing an entire GeoTIFF in **a few minutes** to produce georeferenced tent point clouds.

### How the Model Works (`SimpleCNN`)
TentNetFA uses a lightweight, pixel-wise **fully convolutional neural network (`SimpleCNN`)** trained on Forensic Architecture's manual tent annotations (re-annotated across a representative set of dates by ~40 volunteers to eliminate missing labels and outdated end-dates).

Key design ideas:
1. **Pre-war comparison (the biggest accuracy boost):**  
   Displacement tents only appear after October 2023. Every satellite image is sliced into overlapping tiles (`70 m × 70 m` core + `15 m` context margin on each side, at ~0.5 m/pixel) and paired with the exact same crop from a **pre-war reference raster (`prewar_gaza.tif`)**. The model sees a 3-part stack: **(current image, pre-war image, difference)**. Pre-existing white roofs and static buildings cancel out in the difference channel, while newly erected tents stand out clearly.
2. **Spatial context without losing resolution:**  
   Instead of downsampling like a heavy U-Net, `SimpleCNN` keeps the full pixel resolution through dilated (`dilation=2`) and large-kernel (`7×7`, `9×9`) convolutions so each pixel's prediction considers its surrounding neighborhood.
3. **Density-map output → Tent points (Adjusted-Peak NMS):**  
   During training, labeled tent points are Gaussian-blurred into small blobs. At inference time, the model outputs a continuous density map containing tent blobs plus scattered noise specks. To convert this into clean point coordinates:
   - We compute an **adjusted score** by adding a large-radius Gaussian blur of the prediction map (`score = prob + factor × blur(prob)`). This rewards **clustered tents** (real camps) and suppresses isolated false positives (like bright rubble).
   - **Non-Maximum Suppression (NMS)** selects local peaks inside a `7×7` pixel window above the threshold, crops off the `15 m` tile margin, and converts pixel coordinates back into geographic points.
   - **Deduplication (`h_merge_geojsons`)** filters by `min_adj_peak` and collapses duplicate detections from overlapping tiles within `3.0 m` into a single tent point.

### Known Strengths & Limitations (Why Post-Processing Is Essential)
- **Strengths:** High tile-level correlation with manual counts (Pearson `r = 0.922` linear, `r = 0.850` log) and very few systematic undercounts at the neighborhood level.
- **Limitations:**
  - **False positives in rubble & greenhouses:** Destroyed buildings look different from the pre-war image and create bright white lumps that resemble tents; agricultural greenhouses also trigger false detections.
  - **Under-prediction in ultra-dense camps:** In extremely dense tent cities (e.g., Al-Mawasi), closely packed tents can merge together and undercount relative to UNOSAT benchmarks.
  - **Geopolitical/spatial boundaries:** Raw predictions include detections outside the Gaza Strip outline, inside active military buffer zones, or east of the Yellow Line where isolated noise must be filtered differently from dense settlements.

Because raw CNN output has these known spatial biases, **every prediction run is followed by Forensic Architecture's 5-stage geospatial post-processing pipeline**.

---

## 2. End-to-End Pipeline Architecture

The repository provides a single unified runner (`./run_pipeline.sh` → `run_fa_pipeline.py`) that chains **4 stages** from raw Planet GeoTIFFs to final publication-ready GeoJSONs:

```mermaid
flowchart TB
    tifs["<b>Input GeoTIFFs</b><br/>data/tiffs/*.tif<br/>(filename must include YYYYMMDD)"]
    prewar["Pre-war reference<br/>data/prewar_gaza.tif"]
    bounds["Municipal boundaries<br/>gaza_boundaries/"]
    ckpt["Trained CNN weights<br/>data/model/best_model.pth"]
    layers["FA spatial layers<br/>post_processing/layers/"]

    s1["<b>Stage 1: Scan & Tile</b><br/>b2_image_scanner<br/>Clips to Gaza, pairs with pre-war,<br/>writes Parquet manifests"]
    s2["<b>Stage 2: Model Inference</b><br/>e_predict_json<br/>Runs SimpleCNN + adjusted-peak NMS,<br/>writes per-image GeoJSONs"]
    s3["<b>Stage 3: Deduplicate & Merge</b><br/>h_merge_geojsons<br/>Groups by YYYYMMDD, filters min_adj_peak,<br/>deduplicates within 3.0m → .gpkg"]
    s4["<b>Stage 4: FA 5-Stage Post-Processing</b><br/>post_processing/run_postprocessing.py<br/>Outline/HZ/Buffer → Greenhouses →<br/>DBSCAN → Orange/Yellow Lines"]
    out(["<b>Final Output</b><br/>results_post-processing/<br/>tents_model_DDmonYY.json"])

    tifs --> s1
    prewar --> s1
    bounds --> s1
    s1 -- "data/manifests/*.parquet" --> s2
    ckpt --> s2
    s2 -- "data/predictions/*.geojson" --> s3
    s3 -- "data/merged/YYYYMMDD.gpkg" --> s4
    layers --> s4
    s4 --> out
```

---

## 3. Prerequisites & Local Setup

### 1. Environment
- Python 3.10+ with the project virtual environment installed (`.venv/` or via `poetry install`).
- A `.env` file in the repo root pointing `DATA_DIR` to the local data directory:
  ```bash
  DATA_DIR="/path/to/TentNetFA/data"
  ```
  *(Optional: `GOOGLE_API_KEY` and `GDRIVE_ID` are only needed if using `a_tif_loader` to pull imagery from Drive automatically.)*

### 2. Required Static Files
Verify these exist before your first run:

| File | Default Path | Purpose |
|---|---|---|
| Trained model checkpoint | `data/model/best_model.pth` | `SimpleCNN` weights loaded in Stage 2 |
| Pre-war reference raster | `data/prewar_gaza.tif` | Baseline imagery paired with every tile in Stage 1 |
| Gaza municipal boundaries | `gaza_boundaries/GazaStrip_MunicipalBoundaries.shp` | Skips out-of-bounds tiles during scanning |
| FA post-processing layers | `post_processing/layers/` | Gaza outline, buffers, Humanitarian Zones, greenhouses, Orange/Yellow lines |

### 3. Folder Structure at a Glance
```text
TentNetFA/
├── config.yaml                  # Master config (shared / train / predict)
├── run_pipeline.sh              # One-command wrapper → run_fa_pipeline.py
├── run_fa_pipeline.py           # Full 4-stage orchestrator
├── data/
│   ├── prewar_gaza.tif          # Pre-war reference image
│   ├── model/best_model.pth     # Trained CNN checkpoint
│   ├── tiffs/                   # <-- DROP NEW GEOTIFFS HERE
│   ├── manifests/               # Stage 1 output (.parquet)
│   ├── predictions/             # Stage 2 output (.geojson)
│   └── merged/                  # Stage 3 output (YYYYMMDD.gpkg)
├── post_processing/
│   ├── run_postprocessing.py    # Stage 4 CLI (5-step FA cleanup)
│   ├── layer_schedule.py        # Date → Buffer & HZ layer mapping
│   └── layers/                  # Geospatial polygons & lines
└── results_post-processing/     # <-- FINAL OUTPUTS (tents_model_<DDmonYY>.json)
```

---

## 4. How to Run the Pipeline (Quick Start)

### Standard Run (New Satellite Imagery)
1. **Drop your Planet `.tif` / `.tiff` files into `data/tiffs/`.**  
   Make sure each filename contains its capture date as `YYYYMMDD` (e.g., `gaza_city_20260909_124935_ssc9_u0001_visual_clip.tif`). Stage 3 uses this token to group imagery by date automatically.
2. **Preview the plan (optional dry run):**
   ```bash
   ./run_pipeline.sh --dry-run
   ```
3. **Run the full pipeline:**
   ```bash
   # Recommended when starting a new batch (clears old manifests & predictions first)
   ./run_pipeline.sh --clean
   ```
   *(If you are adding more GeoTIFFs to an existing unfinished batch, omit `--clean` so already-scanned manifests are reused.)*
4. **Collect your final output** in `results_post-processing/tents_model_<DDmonYY>.json` (e.g., `tents_model_09sep26.json`).

---

### Common Operational Recipes

| Scenario | Command |
|---|---|
| **Fresh full run** (clear old manifests & predictions) | `./run_pipeline.sh --clean` |
| **Combine multi-day imagery under one date** (e.g., a 2-day mosaic) | `./run_pipeline.sh --clean --date 2026-09-09` |
| **Re-run merge + post-processing only** (e.g., after tweaking `min_adj_peak`) | `./run_pipeline.sh --skip-scan --skip-predict` |
| **Re-run FA post-processing only** on existing `.gpkg` files | `./run_pipeline.sh --skip-scan --skip-predict --skip-merge` |
| **Stop after `.gpkg` merge** (skip FA post-processing) | `./run_pipeline.sh --skip-postprocess` |
| **Save intermediate GeoJSONs** after each FA cleanup step (for QGIS QA) | `./run_pipeline.sh --save-intermediates` |
| **Run FA post-processing directly on one `.gpkg`** | `.venv/bin/python post_processing/run_postprocessing.py results/20260805.gpkg` |
| **Batch post-process a folder of `.gpkg` files** (skipping existing outputs) | `.venv/bin/python post_processing/run_postprocessing.py results/ --skip-existing` |

> **Alternative UI (Stages 1–3 only):** If you are running on a remote GPU server and want a web form to tune scan/predict/merge parameters or run training, you can launch the Streamlit UI with `poetry run pipeline-ui --remote` (then forward port `8501` over SSH). Note that the Streamlit UI covers Stages 1–3; run `post_processing/run_postprocessing.py` afterward for Stage 4.

---

## 5. Inside Stage 4: The 5-Step FA Post-Processing Logic

Understanding what happens to the raw `.gpkg` points in `post_processing/run_postprocessing.py` is critical for interpreting final counts and debugging anomalies:

| Step | What It Does | Key Layers & Parameters |
|---|---|---|
| **1. Standardize** | Loads `.gpkg` Point geometries in `EPSG:4326`, drops invalid/non-Point geometries, and attaches a normalized `YYYY-MM-DD` `date` property (inferred from `YYYYMMDD` filename or `--date`). | — |
| **2. Spatial Cleanup** | Projects to UTM (`EPSG:32636`), clips points to the Gaza Strip outline, **protects** points inside the active Humanitarian Zone (`safe_date <= date <= end_date`), and **drops** unprotected points inside the active military buffer zone. | `gaza_strip.json` + date-matched buffer & HZ from `layer_schedule.py` |
| **3. Greenhouse Removal** | Drops any point intersecting known agricultural greenhouse polygons. **Intentionally runs before DBSCAN** so greenhouse false positives cannot anchor a cluster. | `green_houses.geojson` |
| **4. DBSCAN Clustering** | **Protects** points inside `humanitarian_min.geojson` (no clustering filter applied). Runs haversine DBSCAN per date on all remaining points and removes isolated noise specks. | `humanitarian_min.geojson`, `eps=20 m`, `min_samples=5` |
| **5. Orange / Yellow Line Cleanup** *(auto-enabled for dates `>= 2025-10-10`)* | Splits Gaza into three zones:<br>• **West of Orange Line:** kept automatically.<br>• **Between Orange & Yellow Lines:** kept only if passing a stricter dense DBSCAN.<br>• **East of Yellow Line:** dropped completely.<br>Exports minified WGS84 GeoJSON (6 decimal places). | `orange_line.geojson`, `yellow_line.geojson`, `eps=15 m`, `min_samples=11` (`EPSG:3857`) |

### Automatic Date-to-Layer Schedule (`post_processing/layer_schedule.py`)
You do **not** need to swap buffer/HZ shapefiles manually when running historical vs. current dates. The pipeline picks them automatically based on the analysis date:

| Date Period | Buffer Layer | Humanitarian Zone Layer | Orange/Yellow Line Cleanup |
|---|---|---|---|
| Oct 2023 – Apr 2024 | `buffer_preMay24.geojson` | `humanitarian_zone_oct24.json` | Off |
| May 2024 | `buffer_may24.geojson` | `humanitarian_zone_oct24.json` | Off |
| Jun – Sep 2024 | `buffer_june24.geojson` | `humanitarian_zone_oct24.json` | Off |
| Oct – Nov 2024 | `ceasefire_end_buffers.json` | `humanitarian_zone_oct24.json` | Off |
| Dec 2024 – Feb 2025 | `buffer_january25.json` | `humanitarian_zone_sept.json` | Off |
| Mar 2025 | `ceasefire_end_buffers_march.json` | `humanitarian_zone_sept.json` | Off |
| Apr – May 2025 | `buffer_april25.json` | `humanitarian_zone_sept.json` | Off |
| Jun – Jul 2025 | `buffer_jun25.json` | `humanitarian_zone_sept.json` | Off |
| Aug – Oct 9, 2025 | `buffer_aug25.json` | `humanitarian_zone_sept.json` | Off |
| **Oct 10, 2025 – Present** | **`yellow-line-zone.json`** | **`humanitarian_zone_sept.json`** | **On** |

> **When ground conditions change:** If a new buffer zone, Humanitarian Zone, or line boundary takes effect, add the new GeoJSON to `post_processing/layers/` and append a new `PeriodLayers(...)` entry to `LAYER_SCHEDULE` in `post_processing/layer_schedule.py`.

---

## 6. Configuration Cheat Sheet (`config.yaml`)

`config.yaml` has three sections: `shared` (used by both training and prediction), `train`, and `predict`. Each stage deep-merges its flow section over `shared`.

### Safe to Adjust for Prediction Runs
| Key | Current Value | Effect |
|---|---|---|
| `predict.prediction.batch_size` | `8` | Lower to `4` if running out of GPU/RAM; raise on large GPUs |
| `predict.prediction.sample.enable` | `false` | Set `true` (`size: 200`) to test on a quick random sample of tiles |
| `predict.merge.min_adj_peak` | `0.003` | Higher = stricter (fewer false positives, may miss faint tents); Lower = more recall |
| `predict.merge.min_distance_m` | `3.0` | Deduplication radius (metres) when merging overlapping tiles |
| `--eps-m` / `--min-samples` | `20.0` / `5` | CLI flags on `run_postprocessing.py` for Step 4 DBSCAN |
| `--line-eps-m` / `--line-min-samples` | `15.0` / `11` | CLI flags on `run_postprocessing.py` for Step 5 between-lines DBSCAN |

### Do NOT Change Without Retraining the Model
- `shared.processing.core_metres` (`70`) and `shared.processing.margin_metres` (`15`): **Must match the exact tile geometry used during training.**
- `predict.prediction.per_tile_standardisation` (`true`): Must match how the checkpoint was trained.

---

## 7. Quality Control & Troubleshooting

### Visual QA in QGIS
When evaluating a new date or unusual count, run with `--save-intermediates`:
```bash
./run_pipeline.sh --skip-scan --skip-predict --skip-merge --save-intermediates
```
This writes intermediate GeoJSONs to `results_post-processing/intermediates/tents_model_<DDmonYY>/`:
- `1_raw.json` — Raw merged `.gpkg` points
- `2_cleaned_buffer_hz.json` — After Gaza outline, HZ protection, and buffer filter
- `3_no_greenhouses.json` — After greenhouse removal
- `4_dbscan.json` — After DBSCAN clustering (before Orange/Yellow line cleanup)

Load these alongside the Planet GeoTIFF in QGIS to see exactly which stage added or removed points in any neighborhood.

### Common Issues & Fixes
- **"Could not infer YYYYMMDD date from prediction file(s)"**  
  One or more `.tif` filenames in `data/tiffs/` don't contain an 8-digit date (`YYYYMMDD`). Either rename the file or pass `--date YYYY-MM-DD` to merge everything under one date.
- **Old dates keep re-appearing in `data/merged/` or `results_post-processing/`**  
  Old `.parquet` manifests or `.geojson` predictions were left in `data/manifests/` and `data/predictions/`. Run `./run_pipeline.sh --clean` when switching to a new batch of GeoTIFFs.
- **Where are the logs?**  
  Detailed per-stage logs are written in the repo root: `image_scanner.log`, `predict_json.log`, `merge_geojsons.log`, `deduplication.log`, and `raster_processing.log`.
- **Running on a date before Oct 10, 2025 vs. after**  
  Step 5 (Orange/Yellow line cleanup) toggles automatically at `2025-10-10`. Override with `--skip-line-cleanup` (to disable) or `--force-line-cleanup` (on `run_postprocessing.py` directly, to force it on an earlier date).
