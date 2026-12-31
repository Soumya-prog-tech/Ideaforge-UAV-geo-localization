# `geoloc/coarse`: search window and coarse localisation (steps 2–3)

## Purpose

Given one photo and its prior, find the few places within 5 km where it could have been
taken. The photo is warped top-down at 15 headings and encoded into feature grids like the
map's (the **query**). The part of the map's feature grid around the prior is cut out (the
**window**). Then the query is slid over the window and scored by cosine similarity at every
position. The output is a **heatmap**, the top-10 **candidates** after NMS, and **signals**
for the confidence step. Built in Stage 6a at one level (16 m cells); since then optional per-image level choice
(`levels.py`), query self-centring and Coarse CropTTA signals have been added, all behind `coarse.*` config keys.

## Inputs and outputs

| In | Out |
|---|---|
| photo `(H, W, 3)` uint8 RGB (any decode size), metadata row (`agl`, `phi1`, …), camera config | `QueryFeatures`: `features` `(R, n, n, 128)` unit vectors (0 = invalid), `valid` `(R, n, n)`, R = 15 rotations, n odd (≈ footprint diagonal / 16 m) |
| `FeatureGrid` of the site (`offline/`), prior (E, N) in that grid's UTM zone, radius 5000 m | `SearchWindow`: `features` `(H, W, 128)` float16, `valid`, top-left grid cell `(row0, col0)` (may be negative = padding) |
| query + window + config `coarse` | `CoarseResult`: `heat` `(Hp, Wp)` (−inf = not allowed), `rot_idx`, `peaks` (list of dicts: `rank, y, x, e, n, score, rotation_deg`), `curve` `(R,)`, `signals` dict, `timings` |

Positions are image-centre points in UTM metres (`e`, `n`); `rotation_deg` is the offset
**added to phi1**.

## Files

| File | What it does |
|---|---|
| `query.py` | Normalise at each heading offset on one square canvas, fill the empty corners, encode in one batch, project with the site's PCA, L2-normalise, mark valid cells. |
| `window.py` | Window of the feature grid around the prior (zero-padded past the map); placement ↔ UTM conversions; the allowed-positions mask. |
| `search.py` | Masked cosine correlation (two `conv2d`, or `correlate_fft` with `coarse.search.backend: fft`), max over rotations, NMS, rotation curve, signals; `coarse_locate` = steps 1–3 for one image. |
| `levels.py` | `choose_cell(agl, camera, ccfg)`: the map cell size per image (`coarse.level_mode`: `fixed` = always `cell_m`, `adaptive` = the level whose query canvas is closest to `target_cells` cells). |
| `croptta.py` | Coarse CropTTA: re-correlate crops of the query at the chosen rotation and report how far each crop's top-1 is from the full top-1 (`crop_*` signals). Changes no answer; [docs/GATE.md](../../docs/GATE.md). |
| `cfog.py` | CFOG descriptor (oriented gradients folded to 0–180°): `cfog`, `cfog_batch` (a batch of windows in one go), masked correlation of every placement (`cfog_scores`). |
| `mind.py` | MIND descriptor (self-similarity over 8 neighbours): `mind`, `mind_batch`. |
| `cfog_rerank.py` | The coarse re-rank (`coarse.rerank.descriptor`): both descriptors over the DINOv2 pool at ±1 cell and the nearest rotations, z-scores, fusion, reorder. `score_pool` reads each map window once and shares it between descriptors; `pool_best_scores` runs all candidates in batched FFTs. Experiment keys, off by default: `coarse.rerank.input_scale` (`legacy` = query gray 0–255, `unit` = 0–1 like the map) `coarse.rerank.score` (`cos` = masked mean cosine, `zncc` = zero-mean normalised cross-correlation) and `coarse.rerank.render_match` (`score_pool_render_match`: the photo itself against the map drawn in its own view, instead of the top-down canvas against a top-down window). |

## Key functions and classes

**`query.py`**
- `build_query(image, meta_row, camera_cfg, ccfg, pca, encoder, epsg, centre_en) -> QueryFeatures`:
  the whole query side. `centre_en` = the **prior** (E, N), never the truth.
- `rotation_offsets(rcfg) -> ndarray`: 0, ±step, … ≤ max_deg. The default gives −28…+28 in 4° steps.
- `footprint_size_m(meta_row, camera_cfg, epsg) -> (width, height, diagonal)` in metres;
  `canvas_cells(diag_m, cell_m) -> n` (odd, n·cell ≥ diagonal).
- `normalise_rotations(image, meta_row, camera_cfg, gsd_m, epsg, offsets_deg, canvas_px, centre_en)`
  `-> (canvases (R, S, S, 3), valid_px (R, S, S))`.
- `fill_empty(img, valid, mode)`: pixel fills `zero`, `mean`, `pushpull` (`PIXEL_FILLS`).
  `FILL_MODES` adds `attnmask` (empty patches hidden from attention).
- `encode_canvases(canvases, valid_px, encoder, pca, qcfg) -> (features, valid, filled)`
- `query_cell_valid(valid_px, patch_px, min_valid_frac, erode_cells=0) -> (n, n) bool`

**`window.py`**
- `read_window(grid, prior_en, radius_m, query_cells, margin_m) -> SearchWindow | None`
  (None if the prior box misses the map).
- `placement_centres(win, ys, xs, query_cells) -> (E, N)`; `placement_of_centre(win, e, n,
  query_cells) -> (y, x)` (continuous): placement index ↔ image-centre point.
- `allowed_mask(win, counts, n_query_valid, query_cells, radius_m, min_map_overlap) -> (R, Hp, Wp)`:
  centre within the prior disc AND enough map under the query. `prior_disc_mask(...)` is the disc alone.

**`search.py`**
- `coarse_locate(image, meta_row, camera_cfg, grid, prior_en, ccfg, encoder, radius_m, device=None)`
  `-> (QueryFeatures, CoarseResult | None)`: steps 1–3. **Start here.**
- `coarse_search(win, q, ccfg, radius_m, device=None) -> CoarseResult`
- `correlate(win_feat, win_valid, q_feat, q_valid, device=None, fp16=False) -> (scores, counts)`,
  both `(R, Hp, Wp)`. Score = mean cosine over cells valid in **both** query and map.
- `nms_peaks(heat, radius_cells, k)`, `rotation_curve(scores, peak, radius_cells)`,
  `weighted_spread_m(e, n, s)`, `coarse_signals(heat, allowed, peaks, curve, spread_n, cell_m)`.
- Signals: `s1, s2, ratio_s1_s2, diff_s1_s2, z` (s1 vs. all allowed positions), `heat_mean,
  heat_std, spread_top_m, best_rotation_deg, rotation_sharpness, n_peaks, allowed_km2`.
- Query self-centring (`coarse.query.center: self`, `query.center_cells`): subtract the mean of the query's valid cells and
  re-normalise. Thermal photos share one feature direction (their tint), which rewards flat map areas; removing the
  mean keeps only how the cells differ inside the photo. On Thermal-UAV `thermal_quick` it took top-1 within 100 m from
  9.9 % to 77.5 % (EXP-005 to EXP-006, [docs/COARSE.md](../../docs/COARSE.md)).
- CropTTA signals (`croptta.crop_signals`): `crop_dmax_sigma, crop_dstd_sigma, crop_agree_frac, crop_s1_min,
  crop_margin_min, crop_rank_of_P0, crop_votes_top1, n_crops_used`.

## How it's used

- `scripts/run_coarse.py`: the dev run → `outputs/coarse/<run>/{candidates,predictions,signals}.csv`, `report.md`.
- `scripts/check_query_edges.py`: the edge-fill check (step 0). `scripts/analyse_coarse_failures.py`: failure analysis.
- App page 4 *Coarse search explorer* calls `coarse_locate` live.

One image, as in `scripts/run_coarse.py` (loads DINOv2; GPU if available, else ~2 s on CPU):

```python
import pandas as pd
import yaml
from geoloc.coarse.search import coarse_locate
from geoloc.geometry.crs import latlon_to_utm
from geoloc.io.uav_visloc import decode_reduction, drone_image_path, read_drone_image
from geoloc.offline.features import Dinov2Encoder, load_feature_level

cfg = yaml.safe_load(open("configs/default.yaml"))
cam = yaml.safe_load(open(cfg["uav_visloc"]["cameras"]))["cameras"]["A"]
r = pd.read_parquet("data/processed/uav_visloc_meta.parquet").set_index("filename").loc["01_0001.JPG"]
pr = pd.read_parquet("data/processed/priors_uav_visloc.parquet").set_index("name").loc["01_0001.JPG"]
grid = load_feature_level("outputs/map_store/01", cell_m=16)
enc = Dinov2Encoder(cfg["features"]["model"], fp16=cfg["features"]["fp16"])
img = read_drone_image(drone_image_path("data/UAV_VisLoc", "01", "01_0001.JPG"),
                       decode_reduction(r.gsd_m, 16 / 14))
pe, pn, _ = latlon_to_utm(pr.prior_lat, pr.prior_lon, epsg=grid.epsg)
q, res = coarse_locate(img, r, cam, grid, (float(pe), float(pn)), cfg["coarse"], enc,
                       cfg["prior"]["radius_m"])
print(q.n, res.peaks[0], round(res.signals["z"], 2))
```

## Conventions and gotchas

- **Placement (y, x)** = the query canvas's top-left cell sits on window cell (y, x). The answer
  is the canvas centre, i.e. cell `(row0 + y + n/2, col0 + x + n/2)` of the grid. Always convert
  with `placement_centres`, never by hand.
- **The camera is placed at the prior.** The image content doesn't depend on it, and using the
  truth would leak the answer into the georeference.
- **Same PCA as the map:** `build_query` gets `grid.pca`, the PCA stored with that site's grid.
- **The window is padded past the map** with invalid cells, so a photo near the map edge can
  still be placed. Positions with less than `min_map_overlap` (50%) of the query on map
  data are not allowed.
- **Rotations are offsets added to phi1**, and step 4° includes 0. Any heading error within
  ±30° is ≤ 2° from a tried offset.
- **The fill matters:** `pushpull` won the edge check (docs/COARSE.md); the `token` mask mode
  was tested and destroys every cell.
- **s1 is not a confidence:** featureless photos (water) get the *highest* s1 on uniform
  areas (docs/COARSE_FAILURES.md).
- **Rotation range is a config choice:** the UAV-VisLoc default searches ±28° in 4° steps; the thermal experiments use
  `coarse.rotation: {max_deg: 4, step_deg: 2}` because the benchmark gives the exact heading (no noise).
- Correlation is direct `conv2d` in float32 on the GPU by default (`search.fp16` is an untested
  option). `search.backend: fft` computes the same scores with `rfft2` / `irfft2` (float32, `fp16`
  ignored, channel sum on the spectra, tiles of one FFT size with the query spectra computed once;
  scores agree with `conv2d` to ~1e-5, counts exactly). Default stays `conv` until benchmarked.
  The FFT path in pipeline.md is not built.

## Tests

```bash
uv run pytest tests/test_coarse.py   # planted query found exactly (position, rotation, UTM), counts vs brute force
                                     # at map edges, query off the map, allowed mask, round trips, NMS, fills, batching
```

## Related docs

[docs/COARSE.md](../../docs/COARSE.md) (design + edge check) ·
[docs/COARSE_FAILURES.md](../../docs/COARSE_FAILURES.md) ·
[docs/HEADING_ANALYSIS.md](../../docs/HEADING_ANALYSIS.md) (why ±28°) ·
[docs/pipeline.md](../../docs/pipeline.md) (steps 2–3) · [geoloc/README.md](../README.md)
