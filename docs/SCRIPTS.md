# How to run the scripts

Every entry point lives in `scripts/`. This page says what each one does, what it needs before
it can run, what it writes, and the commands we actually use. For the design behind the steps,
see [pipeline.md](pipeline.md).

**Thermal-UAV is the primary dataset and the default** of every script with a `--dataset`
switch (`benchmark.py`, `make_priors.py`, `compare_runs.py`, `new_experiment.py`); UAV-VisLoc is
legacy (`--dataset uav_visloc`). The thermal setup is in [Thermal-UAV from scratch](#thermal-uav-from-scratch);
sections 1–5 below grew up with UAV-VisLoc and still describe it unless they say otherwise.

## Conventions (true for every script)

- Run from the **repo root** with `uv run python scripts/<name>.py ...` (after `uv sync`).
- `--help` prints the full docstring and every option.
- `--config` defaults to `configs/default.yaml`. Paths (`paths.maps`, `paths.map_store`, …),
  seeds, cell sizes and scoring all come from there, so nothing is hard-coded in the scripts.
- **Locked test set (sites 03, 04, 11).** Scripts that could touch it refuse to run on it unless
  you pass `--confirm-test`. Don't pass it during development.
- Scripts that write data skip outputs that already exist unless `--overwrite`, so re-running
  is cheap.
- Long jobs (map preprocessing, encoding, full coarse runs) are marked ⏱ below. Start them
  yourself in a terminal; use the smoke-test variants to check things first.

## Order: what depends on what

```
UAV-VisLoc in data/UAV_VisLoc/
        │
download_dem.py ──► build_uav_visloc_meta.py ──► preprocess_map.py --all ──► make_priors.py
                                                          │                        │
                                                    encode_map.py                  │
                                                          │                        │
                                                          └──────► run_coarse.py ◄─┘
                                                                         │
                                                       evaluate.py, analyse_coarse_failures.py
```

`make_priors.py` opens **every** site's map, so run `preprocess_map.py --all` before it, not
just one site.

## Quick reference

| Script | Purpose | Needs first | Writes |
|---|---|---|---|
| `download_dem.py` | Copernicus GLO-30 DEM tiles | internet | `data/dem/*.tif` |
| `build_uav_visloc_meta.py` | Clean metadata table (AGL, drop/flag rules, texture) | dataset, DEM | `data/processed/uav_visloc_meta.parquet` |
| `preprocess_map.py` ⏱ | O1: maps → UTM, 0.30 m, COG + overviews | dataset | `data/processed/maps/<site>/` |
| `python -m geoloc.io.thermal_uav build` / `prepare-map` | Thermal-UAV meta table / O1 map | `data/thermal_uav/` | `data/processed/thermal_uav_meta.parquet` / `data/processed/maps/thermal_uav_changsha/` |
| `make_priors.py [--dataset]` | Simulated 5 km prior per image (thermal: per-frame seed) | meta table, maps | `data/processed/priors_thermal_uav.parquet` (default) / `priors_uav_visloc.parquet` |
| `encode_map.py` ⏱ | O3/O4: DINOv2 feature grids per cell size | maps, GPU | `outputs/map_store/<site>/` |
| `run_coarse.py` ⏱ | Steps 2–3: coarse search | feature store, priors | `outputs/coarse/<run>/` |
| `run_verify.py` ⏱ | Step 4: verify a coarse run's candidates | a `run_coarse` run, maps | `outputs/verify/<run>/` |
| `train_confidence.py` | Step 5: train the confidence model | a `run_verify` run | `outputs/confidence/<run>/` |
| `decide.py` | Step 6: answer / no_match from out-of-fold confidence | a confidence run + its verify run | `outputs/decide/<run>/` |
| `export_queries.py` | UAV-VisLoc images → an input folder for `geoloc.cli` | meta table, priors | `<out>/queries.csv`, `<out>/images/` |
| `python -m geoloc.cli` ⏱ | The single entry point: map prep + encode (cached), steps 1–6 | reference GeoTIFFs, an input folder | output CSV + `.decisions.csv` |
| `evaluate.py` | Competition score + grouped report | a prediction CSV | `outputs/eval/<run>/` |
| `baselines.py` | Sanity prediction files | meta table, priors | `outputs/baselines/*.csv` |
| `check_map.py` | Thumbnail of a prepared map with image centres | maps | `outputs/maps/check_<site>.png` |
| `check_normalisation.py` | Step 1 vs map: NCC, conventions, heading sweep | maps, meta table | `outputs/normalisation/` |
| `analyse_heading.py` | Heading error model from a heading sweep | `check_normalisation --heading-sweep` | tables + `docs/figures/` plot |
| `check_features.py` | Feature grid: tile seams + self-match | feature store | `outputs/features/` |
| `check_query_edges.py` | Do the empty corners of a query spoil its features? | feature store, heading sweep | `outputs/coarse/edge_check_*.csv` |
| `analyse_coarse_failures.py` | Why coarse search fails | a `run_coarse` run | inside that run's folder |
| `inspect_dataset.py` | Stage 0 dataset audit (throwaway) | dataset | `outputs/audit/` |
| `setup_data.py` ⏱ | **One command from a fresh clone to benchmark-ready data** (download, DEM, meta, maps, priors, features, data hash) ([SERVER_RUNBOOK.md](SERVER_RUNBOOK.md)) | internet | everything under `data/` and `outputs/map_store/` |
| `benchmark.py` ⏱ | **The standard benchmark**: steps 1–6 (or `--stages coarse`) on a fixed set; accuracy, points, truth rank, latency, GPU use; compares with the dataset's baseline experiment ([BENCHMARK.md](BENCHMARK.md)) | feature stores, priors, maps | `outputs/benchmark/<name>/<set>/`, a row in `benchmarks/results_full.csv` |
| `new_experiment.py` | Next free `EXP-###`: override YAML (with `dataset:`) and report | – | `configs/experiments/`, `docs/experiments/` |
| `compare_runs.py` | Two runs on the same set: Δ points (block bootstrap) and Δ coarse recall / truth rank (cluster bootstrap over flights) | two benchmark runs | `outputs/benchmark/compare/*.json` |
| `refresh_results.py` | Recompute baselines, deltas and day / night scores of `results_full.csv` from the run folders (dry run, `--apply`; no run is repeated) and patch the reports' Summary tables ([benchmarks/README.md](../benchmarks/README.md)) | run folders | `results_full.csv`, `results.csv`, reports |
| `check_equivalence.py` | Are two run folders the same? PASS / FAIL per column group | two run folders | stdout |
| `diagnose_offset.py` | Thermal failure diagnosis A: do query cells collapse onto one direction, and where does it live on the map? | a thermal coarse run, feature store | `outputs/diagnosis/offset/` |
| `diagnose_decoys.py` | Diagnosis B: are wrong peaks water / low texture / no-data? | thermal coarse runs, prepared map | `outputs/diagnosis/decoys/`, `map_rasters_2m.npz` |
| `diagnose_stripes.py` | Diagnosis C: period and source of heat-map stripes | a thermal coarse run, feature store | `outputs/diagnosis/stripes/` |

---

## 1. Data setup (once per machine)

The dataset must be in `data/UAV_VisLoc/` (download from
https://github.com/IntelliSensing/UAV-VisLoc, then extract or symlink it there).

### `download_dem.py`
Downloads the Copernicus DEM GLO-30 tiles that cover every UAV-VisLoc map, from a public AWS
bucket (no key). We need it because the CSV `height` is above sea level, and AGL = height −
ground elevation. Tiles already on disk are skipped.

```bash
uv run python scripts/download_dem.py            # -> data/dem/*.tif
```

### `build_uav_visloc_meta.py`
Builds the clean table that every later script reads: one row per usable image, with AGL from
the DEM, the drop/flag rules (site 07 dropped, AGL < 100 m dropped, climb frames flagged, camera
B flagged) and a texture tag (low / medium / high). Takes about 2 minutes, mostly the texture
pass over all JPEGs.

```bash
uv run python scripts/build_uav_visloc_meta.py
```
Writes `data/processed/uav_visloc_meta.parquet` and `outputs/audit/dropped_rows.csv` (every
dropped or flagged row with the reason).

## 2. Offline map preparation

### `preprocess_map.py` ⏱ (O1)
Reprojects each site's satellite map to its own UTM zone at 0.30 m square pixels and writes
Cloud-Optimised GeoTIFFs with overviews. Site 09 is a mosaic of its 4 tiles; it alone is
about 4.5 GB.

```bash
uv run python scripts/preprocess_map.py --site 06              # one site (quick to try)
uv run python scripts/preprocess_map.py --all                  # every site except dropped ones
uv run python scripts/preprocess_map.py --site 09 --overwrite  # redo one site
```
Writes `data/processed/maps/<site>/{map_rgb.tif, map_gray.tif, manifest.json}`.

### `make_priors.py`
Simulates the location prior the competition will give us: one point per image, uniform in a
5 km disc around the truth, fixed seed. Same seed and same metadata give an identical file.
Needs the metadata table and **all** prepared maps (the search window is clipped to the map).

```bash
uv run python scripts/make_priors.py                        # Thermal-UAV -> priors_thermal_uav.parquet
uv run python scripts/make_priors.py --dataset uav_visloc   # legacy -> priors_uav_visloc.parquet
```
Thermal-UAV priors are seeded per frame name (`[seed, sha256(name)]`), so a frame's prior does
not depend on the rest of the table; the search area is measured on the one thermal map.

### `encode_map.py` ⏱ (O3/O4)
Encodes a prepared map into dense DINOv2 feature grids, one per cell size (8, 16, 32 m by
default): PCA 384 → 128, L2-normalised, fp16. GPU recommended; downloads DINOv2 the first
time. Takes 5–145 s per level per site on an RTX 4060 laptop.

```bash
uv run python scripts/encode_map.py --site 06              # one site, all levels
uv run python scripts/encode_map.py --site 06 --cells 16   # one level only
uv run python scripts/encode_map.py --all                  # every dev site with a map
```
Writes `outputs/map_store/<site>/{l008m,l016m,l032m}_{features,valid,valid_frac}.npy` and
`manifest.json`. Options: `--store DIR` to write somewhere else, `--overwrite`.

## 3. Running the pipeline

### `run_coarse.py` ⏱ (online steps 2–3)
For each image: builds the query features at every heading offset (±28°), cuts the map window
around the simulated prior, correlates, and keeps the top-K peaks. The truth is used only for
scoring. Only camera-A dev sites with a feature store are run. Median ~358 ms per image on an
RTX 4060 laptop.

```bash
uv run python scripts/run_coarse.py --split dev --every 3 --limit 20 # smoke test first
uv run python scripts/run_coarse.py --split dev --every 3            # the dev run (1344 images)
uv run python scripts/run_coarse.py --split dev --site 06 --every 10 # one site, sparser
uv run python scripts/run_coarse.py --split dev --sweep-images       # heading-recovery check
```
`--sweep-images` runs the images that `check_normalisation.py --heading-sweep` measured, instead
of every N-th frame. The run name defaults to `<split>_every<N>` (plus `_n<limit>`) or
`<split>_sweep`; override it with `--run-name`.

Writes `outputs/coarse/<run>/`:
- `predictions.csv`: top-1 answered for every image. Its confidence is **not** calibrated.
  Pass it to `evaluate.py --pred`.
- `candidates.csv`: the top-K per image. Pass it to `evaluate.py --candidates`.
- `signals.csv`: per-image signals and timings. The `gt_*` columns use the truth, so they are
  for analysis only.
- `report.md`: Recall@K by site and texture, heading recovery, timings.

### `run_verify.py` ⏱ (online step 4)
Checks the top `verify.top_k` candidates of a coarse run with point matches (SuperPoint +
LightGlue by default, `--matcher sift` for the baseline) and a MAGSAC++ homography, rejects
homographies far from a pure shift, and refines the answer through the verified one. It reads
`candidates.csv` and `signals.csv` of the coarse run, so coarse search is not repeated.

```bash
uv run python scripts/run_verify.py --coarse-run outputs/coarse/dev_every3 --limit 20  # smoke test
uv run python scripts/run_verify.py --coarse-run outputs/coarse/dev_every3
```
Writes `outputs/verify/<run>/`: `checks.csv` (one row per checked candidate), `candidates.csv`
and `predictions.csv` (for `evaluate.py`), `signals.csv` (coarse + `v_*` signals, the input of
step 5) and `report.md` (Recall@1 coarse vs verified, inliers right vs wrong, timings).

### `train_confidence.py` (online step 5, trained offline)
Trains the confidence model on a verification run's signals. Out-of-fold probabilities first
(each region group predicted by a model trained on the others), then one model on all images.

```bash
uv run python scripts/train_confidence.py --verify-run outputs/verify/dev_every3_superpoint_lightglue
uv run python scripts/train_confidence.py --verify-run ... --model logreg   # the fallback
```
Writes `outputs/confidence/<run>/`: `model.pkl`, `oof.csv` (out-of-fold P per band, step 6's
input) and `report.md` (log loss, Brier and AUC of P(positive) per held-out group, reliability).

### `decide.py` (online step 6)
Applies the expected-score rule (and any availability floors) to a confidence run's
out-of-fold probabilities and writes the final predictions with a reason per image.

```bash
uv run python scripts/decide.py --confidence-run outputs/confidence/<run> \n    --verify-run outputs/verify/dev_every3_superpoint_lightglue
uv run python scripts/evaluate.py --pred outputs/decide/<run>/predictions.csv --split dev --names-from-pred
```
Writes `outputs/decide/<run>/`: `predictions.csv`, `decisions.csv` (E, P(positive), group,
answer, floor, reason) and `report.md` (this rule vs answer-all, a threshold sweep, the oracle,
by altitude band / texture / site).

### `python -m geoloc.cli` ⏱ (end to end) and `export_queries.py`
The competition interface: `<reference_data_folder> <input_folder> <output_path>`. The reference
GeoTIFFs are prepared (O1) and encoded at `coarse.cell_m` (O3) on the first run and cached under
`outputs/cli/<folder>/` (redone when the files or the offline config change). Each query then
runs steps 1–4 (`geoloc/pipeline.py`); steps 5–6 run over all queries at the end, so
availability floors can apply. A failing image becomes a logged `no_match`, never a crash.

```bash
uv run python scripts/export_queries.py --site 06 --every 10 --out outputs/cli_inputs/06_every10
uv run python -m geoloc.cli data/UAV_VisLoc/06 outputs/cli_inputs/06_every10 outputs/cli/06_every10.csv \n    --confidence-model outputs/confidence/<run>/model.pkl     # optional
```
`export_queries.py` writes `queries.csv` (simulated prior, AGL, heading, camera) and hard links
to the JPEGs; the truth stays out of the input folder. Options: `--limit`, `--work-dir`,
`--config`.

## 4. Evaluation

### `evaluate.py`
Scores a prediction CSV against ground truth with the scoring table in the config, and writes
a report grouped by the config's `eval.group_by` (split, site, texture, altitude band, camera)
plus the large maps. Camera B images are left out unless
`--include-flagged`.

```bash
# a coarse run (every 3rd frame, so only score the images in the file)
uv run python scripts/evaluate.py --pred outputs/coarse/dev_every3/predictions.csv \
    --candidates outputs/coarse/dev_every3/candidates.csv --split dev --names-from-pred

# a baseline
uv run python scripts/evaluate.py --pred outputs/baselines/prior.csv --split dev
```
Without `--names-from-pred`, every image of the split must be in the file. `--split test` and
`--split all` need `--confirm-test`. Writes
`outputs/eval/<run>/{report.md, metrics.json, per_image.csv, cdf_*.png}`; the run name defaults
to `<pred file stem>_<split>`.

### `baselines.py`
Writes three sanity prediction files to check the evaluation harness:
- `prior.csv` answers with the prior, so it should score badly (about −4);
- `truth_noise30.csv` is the truth plus 30 m noise, about +8 (the ceiling);
- `no_match.csv` is exactly 0.

```bash
uv run python scripts/baselines.py        # -> outputs/baselines/{prior,truth_noise30,no_match}.csv
```

## 5. Checks and analysis

These don't change the pipeline. They answer "is this step working, and why not".

### `check_map.py`
Prints a prepared map's manifest and saves a thumbnail with the image centres drawn on it.
Grey means no data. Use it right after `preprocess_map.py`.

```bash
uv run python scripts/check_map.py --site 06      # -> outputs/maps/check_06.png
```

### `check_normalisation.py`
Checks step 1: it normalises real photos at the true position and compares them with the map
(NCC of gradient images, best shift within ±60 m). It also tries the wrong conventions (heading
+180, −heading, +90, mirrored) to show the right one wins. `--heading-sweep D` also searches
heading offsets in ±D° (2° steps). Its output is what `analyse_heading.py`,
`run_coarse.py --sweep-images` and `check_query_edges.py` read.

```bash
uv run python scripts/check_normalisation.py --site 01 06 08 --n 20 --gsd 0.6
uv run python scripts/check_normalisation.py --site 01 06 08 --n 20 --gsd 0.6 --heading-sweep 30
uv run python scripts/check_normalisation.py --site 01 --include-low-texture
```
Writes `outputs/normalisation/summary_<sites>.csv` (e.g. `summary_01_06_08.csv`) and per-image
panels under `outputs/normalisation/<site>/`.

### `analyse_heading.py`
Fits heading-error models (constant offset, crab angle, compass deviation) to a heading sweep
and reports the rotation range step 3 must search. The results are in
[HEADING_ANALYSIS.md](HEADING_ANALYSIS.md).

```bash
uv run python scripts/analyse_heading.py --summary outputs/normalisation/summary_01_06_08.csv
```
Prints markdown tables and saves `docs/figures/heading_offset_vs_crab.png` (change it with
`--plot`).

### `check_features.py`
Checks a feature grid: (1) tile seams, by encoding a region twice with shifted tiles; (2)
self-match, where 20 random 30×30-cell windows are re-encoded and searched over the stored grid
(each should find itself within 1 cell).

```bash
uv run python scripts/check_features.py --site 06 --cell 16
uv run python scripts/check_features.py --site 06 --cell 8 --region-km 1.5
```
Writes `outputs/features/check_<site>_<cell>m.csv`.

### `check_query_edges.py`
A query is the rotated photo on a square canvas with empty corners. This checks whether those
corners, and how they are filled, spoil the features near the photo edge. Needs the feature
store and the heading-sweep summaries.

```bash
uv run python scripts/check_query_edges.py                    # dev camera-A sites, 10 images each
uv run python scripts/check_query_edges.py --site 01 06 --n 5
```
Writes `outputs/coarse/edge_check_<cell>m.csv`.

### `analyse_coarse_failures.py`
Sorts every image with no correct top-10 candidate into a cause (low texture, heading out of
range, map edge, look-alike, appearance), and looks at near misses and timings. The results are
in [COARSE_FAILURES.md](COARSE_FAILURES.md). Takes about 6 min on the GPU.

```bash
uv run python scripts/run_coarse.py --split dev --every 3
uv run python scripts/run_coarse.py --split dev --sweep-images
uv run python scripts/analyse_coarse_failures.py --run outputs/coarse/dev_every3 \
    --sweep-run outputs/coarse/dev_sweep
```
Writes `failure_analysis.md`, `failures.csv` and example panels under `failures/<category>/`
inside the run folder, and appends the tables to its `report.md`.

### `inspect_dataset.py`
The throwaway Stage 0 audit of UAV-VisLoc; it is not pipeline code. Kept so the numbers in
[DATASET_UAV_VISLOC.md](DATASET_UAV_VISLOC.md) can be reproduced.

```bash
uv run python scripts/inspect_dataset.py meta      # CSV stats, yaw vs motion, containment
uv run python scripts/inspect_dataset.py hist      # height histograms -> outputs/audit/
uv run python scripts/inspect_dataset.py sift      # empirical scale/rotation/offset vs map
uv run python scripts/inspect_dataset.py visual    # side-by-side PNGs -> outputs/audit/
```

---

## Thermal-UAV from scratch

```bash
uv sync --all-groups
# data/thermal_uav/ = the extracted NUDT.zip (Thermal-UAV / SCC-Loc)
uv run python -m geoloc.io.thermal_uav build --root data/thermal_uav \
    --out data/processed/thermal_uav_meta.parquet                       # ~1 min
uv run python -m geoloc.io.thermal_uav prepare-map                      # ⏱ O1
uv run python scripts/encode_map.py --site thermal_uav_changsha --cells 4 8 16                  # ⏱ GPU ~9 min
uv run python scripts/encode_map.py --site thermal_uav_changsha --cells 4 8 16 --map-kind gray  # ⏱ GPU ~6 min
uv run python scripts/make_priors.py                                    # thermal priors
uv run python scripts/benchmark.py --name check --set thermal_smoke --stages coarse --no-results-row
uv run python scripts/benchmark.py --exp EXP-### --stages coarse        # ⏱ thermal_quick, logged
```
The data hash of the meta table + priors must match `data_hash` in
`configs/datasets/thermal_uav.yaml`, or runs are flagged not comparable.

## Thermal failure diagnosis

```bash
uv run python scripts/diagnose_decoys.py                    # ~1 min; both thermal_quick coarse runs
uv run python scripts/diagnose_offset.py                    # ~3 min CPU (--limit N for a subset)
uv run python scripts/diagnose_offset.py --center self --out outputs/diagnosis/offset_center
uv run python scripts/diagnose_stripes.py --frames 3        # ~1.5 min CPU
uv run --group nb jupyter lab notebooks/05_failure_diagnosis.ipynb
```
Read-only: none of them changes the search. Prefix `CUDA_VISIBLE_DEVICES=""` to force the CPU.

## From scratch to a scored dev run (UAV-VisLoc, legacy)

```bash
uv sync
uv run python scripts/download_dem.py
uv run python scripts/build_uav_visloc_meta.py
uv run python scripts/preprocess_map.py --all        # ⏱
uv run python scripts/make_priors.py --dataset uav_visloc
uv run python scripts/encode_map.py --all            # ⏱ GPU
uv run python scripts/run_coarse.py --split dev --every 3 --limit 20   # smoke test
uv run python scripts/run_coarse.py --split dev --every 3              # ⏱
uv run python scripts/evaluate.py --pred outputs/coarse/dev_every3/predictions.csv \
    --candidates outputs/coarse/dev_every3/candidates.csv --split dev --names-from-pred
```

When you add a script, give it a docstring with a `Usage:` block (like the existing ones) and
add a row to the quick reference above.
