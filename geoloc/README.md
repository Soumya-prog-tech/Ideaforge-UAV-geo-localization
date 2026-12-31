# `geoloc`: the package

`geoloc` finds where a drone photo was taken on a satellite map. You give it one UAV image,
a rough location (the **prior**, within 5 km of the truth), the altitude, the heading and the
camera model. It answers with the latitude/longitude of the ground point seen at the
**image centre**, or "no match" when it isn't sure. The heavy work happens offline: the map is
cut, encoded with a neural network and stored before any photo arrives. Online, each photo is
warped to look like the map and slid over it.

The target is thermal (IR) photos; the primary dataset is Thermal-UAV (day and night thermal photos
over Changsha). UAV-VisLoc (daytime EO photos of Chinese sites, ~400–550 m above ground) is the legacy dataset and
still works. Thermal runs go through `scripts/benchmark.py`; the UAV-VisLoc scripts are listed in
[docs/SCRIPTS.md](../docs/SCRIPTS.md). The full design is in [docs/pipeline.md](../docs/pipeline.md).

## 1. Pipeline map: what is built where

| Step | What it does | Code | Status |
|---|---|---|---|
| O1 Prepare map | Reproject to UTM, 0.30 m square pixels, overview pyramid | `offline/map_prep.py`, read with `offline/map_store.py` | built |
| O2 Adapt models | Fine-tune encoders on this map | – | not built (pretrained DINOv2 is used as is) |
| O3 Encode map | Dense DINOv2 feature grid, PCA 384→128, L2-normalised fp16 | `offline/features.py` | built |
| O4 Multi-scale | One grid per cell size (8, 16, 32 m) | `offline/features.py` | partial: all 3 levels are built, coarse search uses 16 m only |
| O5 Localizability map | Where on the map matches can be trusted | – | not built |
| O6 Store | `.npy` memmaps + `manifest.json` per site | `offline/features.py` | partial: no Zarr chunks or checksums of the grids |
| 1 Normalise | Warp the photo top-down, north-up, at map resolution | `normalize.py` + `geometry/` | built (nadir camera only, no lens distortion) |
| 2 Crop | Map features within prior ± (5 km + ½ footprint) | `coarse/window.py` | built |
| 3 Coarse | Slide query features over the window, rotation search, NMS top-K; optional query self-centring, adaptive cell size per image, and Coarse CropTTA signals | `coarse/query.py`, `coarse/search.py`, `coarse/levels.py`, `coarse/croptta.py` | built (`conv2d`; FFT via `coarse.search.backend: fft`) |
| 4 Verify | Point matches (SuperPoint+LightGlue, LoFTR, MINIMA-LoFTR, SIFT) + MAGSAC++ fit at each candidate, optional CLAHE and polarity hedge, re-ranking of the top-K, refine the centre | `verify/` | built; thermal results in [docs/FINE.md](../docs/FINE.md) |
| 5 Confidence | Calibrated P(error band) per image; gate feature groups `coarse_v0`, `image`, `croptta`, `verify_v0` | `confidence/` | built (one global calibration) |
| 6 Decide | Answer only if the expected score > 0; floors; per-image reasons | `decide/` | built |
| Evaluation | Competition score (metres, or the sigma bands of the official v2 scoring), Recall@K, reports, simulated priors | `eval/` | built |
| Figures | Notebook and report plots (coarse, CropTTA, fine matching, priors, maps) | `viz/` | built |

`normalize.py` sits at the top level (not in a subfolder): `normalize_image()` is step 1.
`pipeline.py` runs steps 1–4 (+ the step-5 signals) for one image, and `cli.py` is the
single entry point `python -m geoloc.cli <reference_data_folder> <input_folder> <output_path>`.
It builds the camera model from `geometry/` and warps with OpenCV.

## 2. Data flow

```
data/UAV_VisLoc/<site>/<site>.csv, drone/*.JPG, satellite*.tif      data/dem/*.tif (Copernicus DEM)
        |                                    |                              |
        | scripts/build_uav_visloc_meta.py   | scripts/preprocess_map.py    |
        | (io.uav_visloc.build_meta + io.dem.DEM) <-------------------------+
        v                                    v
data/processed/uav_visloc_meta.parquet    data/processed/maps/<site>/
(+ outputs/audit/dropped_rows.csv)          map_rgb.tif, map_gray.tif, manifest.json   (O1)
        |                                    |
        | scripts/make_priors.py             | scripts/encode_map.py  (DINOv2 + PCA)
        | (eval.priors.make_priors)          v
        v                                 outputs/map_store/<site>/
data/processed/priors_uav_visloc.parquet    l008m_*.npy, l016m_*.npy, l032m_*.npy, manifest.json  (O3/O4/O6)
        |                                    |
        +----------------+-------------------+
                         | scripts/run_coarse.py, per image (all in memory):
                         |   photo + metadata row + prior
                         |     -> normalise at 15 headings (coarse.query.build_query, step 1)
                         |     -> map window (coarse.window.read_window, step 2)
                         |     -> heatmap + top-10 (coarse.search.coarse_search, step 3)
                         v
outputs/coarse/<run>/candidates.csv, predictions.csv, signals.csv, report.md
                         |
                         | scripts/run_verify.py, per image: top-K candidates of a coarse run
                         |   -> point matches + MAGSAC++ at each (verify.verify_candidates, step 4)
                         v
outputs/verify/<run>/checks.csv, candidates.csv, predictions.csv, signals.csv, report.md
                         |
                         | scripts/train_confidence.py: signals -> features -> leave-one-region-out
                         |   probabilities + final model (confidence.features, confidence.model)
                         v
outputs/confidence/<run>/model.pkl, oof.csv, report.md
                         |
                         | scripts/decide.py: out-of-fold P -> E[points] -> answer / no_match
                         |   (decide.decide, decide.predictions_frame)
                         v
outputs/decide/<run>/predictions.csv, decisions.csv, report.md
                         |
                         | scripts/evaluate.py (eval.score + eval.report)
                         v
outputs/eval/<run>/report.md, metrics.json, per_image.csv, cdf_*.png
```

The paths come from `paths:` in `configs/default.yaml` (`processed`, `maps`, `map_store`,
`outputs`). Everything under `data/` and `outputs/` is git-ignored.

## 3. Who imports whom

```
geometry  (crs, camera, pose, homography)        <- no internal imports
io        uav_visloc -> io.dem                    <- no geometry
normalize -> geometry
offline   map_prep -> geometry.crs
          features -> offline.map_prep (code_version only)
          map_store                               <- no internal imports
coarse    query  -> normalize, geometry.homography, offline.features
          window -> geometry.crs
          search -> coarse.query, coarse.window
eval      score, report (-> eval.score)           <- no geometry
          priors    -> geometry.crs, offline.map_store
          alignment -> normalize
verify    verify -> normalize, geometry.homography, geometry.crs, verify.matchers
viz       figure helpers for notebooks and reports (read results; nothing in the pipeline imports viz)
confidence features, model -> confidence.features (no geometry, no eval)
decide    decide -> confidence.features, io.output
pipeline  -> coarse.search, verify.verify, io.uav_visloc, geometry
cli       -> pipeline, offline, confidence, decide, io.queries, io.output   (nothing imports cli)
```

`geometry` is the foundation; `coarse` sits on top of nearly everything. Nothing imports
`eval` except scripts and notebooks, so evaluation code can't leak into the pipeline.

## 4. Where to start reading

1. [docs/GEOMETRY.md](../docs/GEOMETRY.md): frames, angles and the pixel convention. Read it
   first; every other file assumes it.
2. `geometry/crs.py`: `latlon_to_utm()`, `pixel_to_utm()`. How a lat/lon becomes metres,
   and metres become a raster pixel.
3. `geometry/homography.py`: `normalisation_homography()`. One 3×3 matrix that turns a
   photo into a top-down, north-up map patch.
4. `normalize.py`: `normalize_image()`. Step 1 end to end, with the anti-aliasing trick.
5. `offline/map_store.py`: `PreparedMap.read()`. Any map window, at any metres-per-pixel.
6. `offline/features.py`: `encode_level()` and `load_feature_level()`. How the map becomes
   a grid of 128-number fingerprints, one per 16 m cell.
7. `coarse/query.py`: `build_query()`, then `coarse/search.py`: `coarse_search()`. How the
   photo's fingerprints are slid over the map. `coarse_locate()` ties steps 1–3 together.
8. `eval/score.py`: `score_rows()`. How an answer becomes competition points.

## 5. Glossary

| Term | Meaning |
|---|---|
| ASL / AGL | Height **a**bove **s**ea **l**evel vs **a**bove **g**round **l**evel. The dataset gives ASL; we use AGL = ASL − DEM ground height. Scale depends on AGL. |
| DEM | Digital elevation model: a raster of ground heights (Copernicus GLO-30, ~30 m). |
| GSD | Ground sampling distance: metres of ground per image pixel. Nadir camera: AGL / f_px. |
| HFOV | Horizontal field of view of the camera, edge to edge, in degrees (camera A: 52.5°). |
| f_px | Focal length in pixels: f = W / (2·tan(HFOV/2)), ~4030 px for camera A. |
| K | 3×3 intrinsic matrix [[f, 0, W/2], [0, f, H/2], [0, 0, 1]]. Maps camera rays to pixels. |
| Heading, phi1 | Compass direction of the **image top**: 0° = north, clockwise. UAV-VisLoc's `Phi1`. It can be ±30° wrong, so step 3 searches rotations. |
| phi2 | The dataset's second yaw angle; it behaves like the flight direction. We use it only to group flight legs. |
| Crab angle | phi2 − phi1: the angle between where the drone points and where it flies (wind). |
| UTM / EPSG | UTM: a map projection in metres, split into 6°-wide zones. EPSG code = zone id (e.g. 32650 = UTM zone 50 N). Each site uses **one** zone. |
| Affine transform | Six numbers mapping a raster pixel (x, y) to (E, N): `E = a·x + c`, `N = e·y + f` (e < 0, north up). rasterio's `Affine`. |
| Pixel corner convention | (0, 0) is the **top-left corner** of the first pixel; pixel centres are at +0.5. OpenCV puts centres at integers instead: use `to_cv2()`. |
| Homography | A 3×3 matrix mapping one plane to another (photo ↔ flat ground). Apply with a divide by the third coordinate. |
| Normalisation | Step 1: warping the photo so it looks like the map: top-down, north up, same m/px. |
| Pyramid / overview | Downscaled copies of the map (0.6, 1.2, …, 19.2 m/px) stored inside the GeoTIFF, so coarse reads are fast. |
| Cell, cell size | One square of the feature grid. Cell size 16 m = one 14×14-pixel ViT patch at 16/14 m/px. |
| Feature grid | For every map cell, a vector (128 numbers, unit length) describing what that area looks like. Similar places → similar vectors. |
| PCA projection | Compresses DINOv2's 384 numbers to 128. It is fitted per map; queries **must** use the same site's PCA. |
| Prior | The rough location given with each photo (simulated: uniform in a 5 km disc around the truth). |
| Search window | The part of the feature grid that could contain the answer: prior ± (5 km + ½ footprint). |
| Footprint | The ground area the photo covers (~380 × 255 m at 390 m AGL). |
| NCC | Normalised cross-correlation: template-matching score in [−1, 1]. Used in `eval/alignment.py` to check normalisation. |
| Cosine similarity | Dot product of two unit vectors: 1 = same direction, 0 = unrelated. The coarse score is the mean cosine over matching cells. |
| Heatmap | The coarse score at every possible image-centre position in the window. |
| NMS | Non-maximum suppression: take the best peak, blank out its neighbourhood, repeat. Gives distinct candidates. |
| Recall@K (within d) | Share of images where any of the top K candidates is within d metres of the truth. |
| Texture tag | low / medium / high from a gradient score of the photo. Low = water, bare fields, forest. |
| Region group / split | Neighbouring sites form a group; whole groups are dev or test. Test = {03, 04} and {11}: never tune on them. |

## 6. Folder READMEs and docs

- [io/](io/README.md) · [geometry/](geometry/README.md) · [offline/](offline/README.md) ·
  [coarse/](coarse/README.md) · [eval/](eval/README.md) · [verify/](verify/README.md) ·
  [confidence/](confidence/README.md) · [decide/](decide/README.md)
- [docs/pipeline.md](../docs/pipeline.md): the full design, offline and online steps, papers.
- [docs/GEOMETRY.md](../docs/GEOMETRY.md): every coordinate frame and convention.
- [docs/DATASET_UAV_VISLOC.md](../docs/DATASET_UAV_VISLOC.md): the dataset, its quirks and
  the decisions taken (cameras, AGL, splits).
- [docs/HEADING_ANALYSIS.md](../docs/HEADING_ANALYSIS.md): how wrong phi1 is, and why step 3
  searches ±28°.
- [docs/COARSE.md](../docs/COARSE.md): the coarse search design and the edge-fill check.
- [docs/COARSE_FAILURES.md](../docs/COARSE_FAILURES.md): why coarse search fails on dev.
- [docs/GATE.md](../docs/GATE.md): the confidence gate and Coarse CropTTA (thermal).
- [docs/FINE.md](../docs/FINE.md) · [docs/MATCHERS.md](../docs/MATCHERS.md): fine matching, re-ranking and the
  matchers for thermal, with the results so far.
- Top-level [README.md](../README.md): setup, running end to end, benchmarks.
