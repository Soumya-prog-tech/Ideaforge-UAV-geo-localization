# Plan: the final pipeline on the high-altitude set

Status: proposal, 2026-11-24. Nothing below is implemented yet. Data analysis: `notebooks/11_high_altitude_data.ipynb`.

## Context
`data/high_altitude` is a new test of the shipped pipeline (`configs/serve/r3.yaml`, benchmark experiment `final`), which was tuned on
d1 (500 frames, 100-351 m, one 24 x 37 km pan map). The new set differs in three ways that the shipped config cannot absorb:

| | d1 | high altitude |
|---|---|---|
| altitude | 100-351 m | 100-2017 m (low 178, mid 172, high 150 with the r3 bands 500 / 1200 m) |
| native GSD / footprint | 0.5-1.8 m/px, up to 0.6 km | 0.5-10 m/px, up to 3.2 x 2.6 km |
| map | 2 Cartosat scenes, about 0.9 Gpx at 0.3 m | 7 Cartosat-3 PAN patches, 0.28 m, 77 GB raw, about 45 x 52 km (UTM 42N) |
| prior in metadata.csv | `lat_sc` = truth | `lat_sc` = truth |

Goal: run `bench` on the high-altitude frames with a fake 5 km prior, the full 7-patch map, and the minimum config changes that make
high frames work. The d1 setup (profile, experiment `final`, frozen preprocess) stays untouched.

## What has to change, and why

1. **Coarse levels 32 m and 64 m.** Adaptive mode keeps the query canvas near `target_cells` 48 cells. With only 8 / 16 m, every frame
   above about 600 m falls back to 16 m and gets a canvas of up to 257 cells; the DINOv2 TensorRT profile stops at 95, and the
   correlation becomes slow and blurry. With `levels_m: [8, 16, 32, 64]` (simulated on these 500 frames): 8 m 71 frames, 16 m 108,
   32 m 136, 64 m 185; canvas 27-65 cells, inside the engine profile. A 128 m level is never chosen.
2. **Verification resolution.** `verify.gsd_mode: fixed` matches at 1.2 m/px. A 2000 m frame (10 m/px) would be enlarged 8x and
   then shrunk again by the 1024 px XoFTR tile limit. New mode `floor`: GSD = max(`gsd_m` 1.2, native GSD / `max_upsample` 1.5).
   Frames below about 360 m keep exactly 1.2 m (so all d1 frames would be unchanged); a 2000 m frame is matched at 6.6 m/px.
   Largest XoFTR tile then about 860 px (< 1024). The existing `adaptive` mode is not used: it changes low frames too and makes
   the preprocess keep the whole 0.3 m map as the serve map.
3. **Serve-map overviews.** The serve map is one 1.2 m level without overviews. At 64 m cells CFOG reads each of its 50 candidate
   windows at 32 m (about 4.3 km wide), and verify reads at up to 6.6 m: from a 1.2 m file that is hundreds of Mpx per frame.
   New config key `map_prep.serve_overview_factors` (default absent = today's behaviour): internal overviews 2, 4, 8, 16 of the
   serve map (2.4-19.2 m), about +33 % size.
4. **Fake prior.** `bench` passes `lat_sc, lon_sc` unchanged, and here they equal the truth. A kit copy of metadata.csv gets
   `lat_sc, lon_sc` = truth moved by a seeded uniform draw in a 5 km disc (`geoloc.eval.priors.sample_offsets_by_name`, seed 0,
   per file name). The truth stays in `lat_gtruth, lon_gtruth` (scoring only). The dataset profile records radius and seed, and
   `bench` refuses a profile with a `prior` block whose `lat_sc` equals the truth.
5. **All 7 patches.** The search reaches about 10 km from the truth (5 km prior offset + 5 km disc); even all 7 patches cover
   95.7 % of that on average (the rest is off the map and clipped). Patch 7 declares no nodata value: `geoloc.preprocess.scenes`
   already treats 0 as nodata then (`nodata_value`), to be confirmed in the preprocess log.
6. **Storage on the Windows SSD.** 19 GB free on `/`; 222 GB on `/media/soumya/Windows-SSD` (ntfs3, writable). The 8 m feature grid
   alone is about 9.4 GB (16 m 2.3, 32 m 0.6, 64 m 0.15), the 0.3 m mosaic scratch tens of GB. Preprocess output and its scratch
   (`.work` lives inside the output folder) go to `/media/soumya/Windows-SSD/geoloc/high_altitude/preprocess`.
   Before using it: turn off Windows Fast Startup (`powercfg /h off`), or Windows may discard what Linux wrote.

Kept as shipped (to be judged from the first run, not changed blindly): `target_cells` 48, CFOG (cell/2, alpha 2), the query
transform Tungsten and CORAL (map statistics are computed per level, so 32 / 64 m get their own), the Thermal-UAV gate,
early exit 40, rotation search +-4 deg, `alt` used as AGL.

## Steps

**S1. Code (small, tested; d1 behaviour unchanged).**
- `geoloc/verify/verify.py` `verify_gsd`: mode `floor`; `geoloc/preprocess/run.py` treats `floor` like `fixed` for the serve map
  GSD (`gsd_m`) and adds the coarse levels' and the floor's largest GSD to the overview need.
- `geoloc/preprocess/mosaic.py` `derive_serve_map`: optional internal overviews (`map_prep.serve_overview_factors`).
- `bench`: a `prior` block in a dataset profile (radius, seed) and the check that `lat_sc` is not the truth; `bench config EXP --out FILE`
  writes an experiment's merged config (the preprocess must read exactly the config the run uses: the manifest hashes the coarse
  levels and the verify GSD mode).
- Tests for each: `floor` equals `fixed` below the threshold, overview list, the prior check, the config export.

**S2. Data (no GPU).**
- `scripts/make_high_altitude_kit.py`: `data/high_altitude_kit/images` -> symlink to `data/high_altitude/uav_images`,
  `metadata.csv` with the fake prior (metadata.csv order kept), and the meta table `data/processed/high_altitude_meta.parquet`
  (filename, 500 m spatial block, altitude band, split).
- Split (decision D1 below).
- `configs/datasets/ideaforge_high.yaml`: dataset, metadata, preprocess on the SSD, the same models as d1, split table, frame sets,
  `altitude_bands_m: [500, 1200]` (the r3 bands), `prior: {radius_m: 5000, seed: 0}`.
- `experiments/high_altitude.yaml`: dataset `ideaforge_high`, changes `coarse.levels_m: [8, 16, 32, 64]`, `verify.gsd_mode: floor`,
  `map_prep.serve_overview_factors: [2, 4, 8, 16]`. (The CI check wants a committed non-smoke row for every experiment file:
  commit the experiment together with its first result row.)

**S3. Preprocess (you run it; GPU and disk, estimated 3-4 h).** A data folder for the direct run (`UAVLOC_DATA`): `map/` = symlinks
to the 7 `BAND.tif`, `models` -> the d1 models, `code/config.yaml` from `bench config experiments/high_altitude.yaml`,
`preprocess` -> the SSD folder. Exact commands go into `docs/RUN_HIGH_ALTITUDE.md`.

**S4. Runs (you run them).** `bench run experiments/high_altitude.yaml --smoke` (20 frames: engines, levels, timing), then
`--frames dev`. Then `bench ui high_altitude` / `bench ui --page trends` (the bench ui app's run and trends pages): score per altitude band, coarse recall per level, verify success, declined frames.

**S5. Only after S4, from its numbers:** tune `target_cells` and the level set on dev, maybe refit the gate on dev frames, then one
holdout run. Not part of this plan.

## Decisions needed
- **D1 split:** 500 m spatial blocks with about 25 % held out and the same altitude mix (the d1 rule, `scripts/make_ideaforge_split.py`),
  or all 500 frames as one evaluation set (only fair if nothing is tuned on them).
- **D2 terrain check (optional):** `alt` is used as height above ground; the take-off point is at 191 m. If the ground under the frames
  varies by tens of metres, low frames get a wrong scale (verify allows about +-16 %). Checking it needs one Copernicus GLO-30 tile
  (N27 E071, a public download). Do it before S4, or skip.

## Verification
- S1: `uv run pytest` passes; the d1 smoke run (`bench run experiments/final.yaml --smoke`) gives the same answers as before.
- S2: `bench run experiments/high_altitude.yaml --check`; the kit's `lat_sc` differs from the truth for all 500 frames, offsets
  0-5 km, uniform in area.
- S3: the preprocess log shows 7 scenes, levels 8 / 16 / 32 / 64 m, statistics per level, the serve map with overviews; its manifest's
  config hash equals the hash of the exported experiment config.
- S4: the smoke run answers, uses all four levels, and no frame exceeds the 30 s deadline.
