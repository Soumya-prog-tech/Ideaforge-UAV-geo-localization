# `geoloc/io`: reading the dataset, writing answers

## Purpose

This folder turns the raw UAV-VisLoc download into one clean metadata table, reads drone
photos quickly, and defines the prediction CSV the competition expects. It sits before
every pipeline step: it is the source of each image's metadata (AGL, heading, ground truth)
and the format of step 6's output. Prior simulation lives in `eval/priors.py`, not here.

## Inputs and outputs

| In | Out |
|---|---|
| `data/UAV_VisLoc/<site>/<site>.csv` (num, filename, date, lat, lon, height, Omega, Kappa, Phi1, Phi2) | `data/processed/uav_visloc_meta.parquet`: one row per kept image, key `filename` |
| `data/dem/Copernicus_DSM_COG_10_*_DEM.tif` (ground height, m above EGM2008) | `ground_elev` and `agl` columns (m) |
| `configs/cameras_uav_visloc.yaml`, `configs/splits_uav_visloc.yaml` | `camera_id`, `region_group`, `split`, footprint and GSD columns, `flags` |
| `data/UAV_VisLoc/<site>/drone/*.JPG` | RGB `uint8` arrays `(H, W, 3)`, optionally decoded at 1/2, 1/4, 1/8 size |
| a predictions `DataFrame` | `name, status, latitude, longitude, confidence` CSV |
| `<input_folder>/queries.csv` + `images/` (the end-to-end input, `queries.py`) | validated queries with `path` and `camera` columns; `meta_row()` for `normalize` |

Metadata columns (`COLUMNS` in `uav_visloc.py`): `site, region_group, split, filename,
camera_id, lat, lon` (WGS84 degrees, the image-centre ground point), `height_asl, ground_elev,
agl` (m), `phi1, phi2, omega, kappa` (degrees), `footprint_w_m, footprint_h_m, gsd_m`, and
`flags` (`|`-separated: `climb`, `outside_map`, `uncalibrated_camera`).
`scripts/build_uav_visloc_meta.py` adds `texture_score` and `texture_tag` (low/medium/high).

## Files

| File | What it does |
|---|---|
| `uav_visloc.py` | Site CSVs → clean table (AGL from the DEM, drop and flag rules); fast photo decode; texture score and tags. |
| `dem.py` | Copernicus DEM tiles from `data/dem/`; bilinear ground height at any lat/lon (NaN where a tile is missing). |
| `output.py` | The prediction CSV: writer, reader and a validator that lists every problem at once. |
| `queries.py` | The end-to-end input: `read_queries(input_folder, cameras)` validates `queries.csv` + `images/` (raises `QueryError` listing the problems), `write_queries(rows, out_dir)` writes one, `meta_row(q_row)` gives `normalize` its row. |
| `thermal_uav.py` | Thermal-UAV (SCC-Loc, DJI M4T IR, Changsha) JSON + CSV → the same kind of table (`thermal_uav_meta.parquet`): AGL from the DSM's ground, grid-north heading, flags; CLI `python -m geoloc.io.thermal_uav build`. |

## Key functions and classes

**`uav_visloc.py`**
- `build_meta(root, dem, cameras, splits, rules) -> (meta, log)`: the clean table plus a
  log of dropped and flagged rows. `rules` = config `uav_visloc` (`min_agl_m`, `cruise_tol_m`).
- `read_site_csv(root, site) -> DataFrame`: one site's raw CSV with our column names; missing
  attitude columns become NaN.
- `footprint(agl, cam) -> (width_m, height_m, gsd_m)`: nadir footprint from AGL (m) and a
  camera config entry; NaN for an uncalibrated camera.
- `camera_for_site(cameras, site)`, `site_to_group(splits)`, `group_to_split(splits)`:
  config lookups.
- `list_sites(root)`, `map_files(root, site)`, `map_bounds(root, site)`: site folders,
  their `satellite*.tif` files and lat/lon bounds (degrees).
- `drone_image_path(root, site, filename) -> Path`
- `decode_reduction(native_gsd_m, out_gsd_m) -> int`: the largest of 1, 2, 4, 8 with
  `native_gsd × r ≤ out_gsd` (both m/px). Decoding at 1/8 is far faster than full size.
- `read_drone_image(path, reduction=1) -> (H, W, 3) uint8 RGB`
- `texture_score(path, width=512) -> (score, full_width_px)`: mean gradient magnitude of a
  512 px wide grey copy. `texture_tags(scores, q_low, q_high) -> (tags, lo, hi)`: quantile tags.

**`thermal_uav.py`** (every column is documented in the module docstring)
- `build_meta(root, dsm_path, ref_path, camera_cfg, ds_cfg, limit=None) -> (meta, log)`;
  `read_metadata(root)` (raw JSON + capture time); `image_path(root, row)`.
- `dsm_ground(dsm, e, n, radius_m, percentile)`: DSM at the centre + robust ground level in the
  footprint disc (decimated windowed read of the untiled DSM, ~8 ms per frame).
- `grid_convergence_deg(lat, lon, epsg)`, `heading_from_yaw(yaw, conv)`: phi1 = yaw − convergence.
- `parse_site`, `parse_sub_flight`, `assign_split`, `agl_from_dsm`, `spread_subset(df, limit)` (evenly spaced rows).
- `map_validity(ref_path, e, n, radius_m)`: is the frame's centre on valid map data, and what share of the footprint disc is.
  `add_texture(meta, root, tcfg)`: `texture_score` / `texture_tag` as for UAV-VisLoc.
- Build stamp: `write_table(meta, path, stamp)` stores the git commit and config hash in the parquet's schema metadata;
  `read_stamp(path)`, `stamp_warnings(stamp, head, cfg_hash)` and `summarize(meta_path)` say whether the table is stale
  (another commit, a dirty tree or another config).
- `prepare_map(ds_cfg)`: O1 for the dataset's reference map (the `prepare-map` command); `main()` is the CLI.

**`dem.py`**
- `DEM(tile_dir)`; `DEM.elevation(lat, lon) -> ndarray` (m): lazy-loads tiles; NaN outside them.
- `tile_name(lat_sw, lon_sw) -> str`: Copernicus tile name of a 1° cell.

**`output.py`**
- `write_predictions(df, path)`, `read_predictions(path)`.
- `validate_predictions(df, expected_names=None, allowed_names=None)`: raises
  `PredictionError`, whose `.problems` lists every issue (bad status, missing coordinates,
  duplicates, missing or unknown names).
- `COLUMNS = ["name", "status", "latitude", "longitude", "confidence"]`; `status` is
  `matched` or `no_match`.

## How it's used

- `scripts/build_uav_visloc_meta.py`: `build_meta`, `texture_score`, `texture_tags`, `DEM`.
- `scripts/download_dem.py`: `tile_name`, `map_bounds`. `scripts/preprocess_map.py`:
  `list_sites`, `map_files`.
- `scripts/run_coarse.py`, `scripts/check_query_edges.py`, `scripts/analyse_coarse_failures.py`:
  `drone_image_path`, `decode_reduction`,
  `read_drone_image`.
- `scripts/evaluate.py`, `scripts/baselines.py`, `scripts/run_coarse.py`: `output.py`.

Load one photo the way `scripts/run_coarse.py` does (needs the metadata table and the dataset):

```python
import pandas as pd
from geoloc.io.uav_visloc import decode_reduction, drone_image_path, read_drone_image

meta = pd.read_parquet("data/processed/uav_visloc_meta.parquet")
r = meta[meta.filename == "01_0001.JPG"].iloc[0]
img = read_drone_image(drone_image_path("data/UAV_VisLoc", r.site, r.filename),
                       decode_reduction(r.gsd_m, 16 / 14))     # 1/8 decode for 16 m cells
print(img.shape, f"AGL {r.agl:.0f} m, phi1 {r.phi1:.1f} deg, texture {r.texture_tag}")
```

## Conventions and gotchas

- **`filename` is the key**, e.g. `01_0001.JPG`. The CSV's `num` has gaps at site 08.
- **`height` in the CSV is ASL.** Always use `agl` for scale. Frames below `min_agl_m`
  (100 m: on the ground) are dropped. Climb and descent frames are kept but flagged `climb`.
- **Camera B** (sites 05, 10) is uncalibrated: its footprint and GSD are NaN, and evaluation
  excludes it (`eval.exclude_flags`). Site 07 is dropped.
- `lat, lon` is the **image-centre ground point**, not the drone position. Its noise is
  ~20–50 m, so differences below 50 m mean nothing.
- `read_drone_image` returns **RGB** (OpenCV reads BGR; the channels are flipped for you).
- The DEM is a *surface* model (roofs, tree tops). It doesn't consult a neighbouring tile
  within ~15 m of a tile edge.
- A `no_match` row may keep its would-be coordinates: the evaluator's oracle row uses them.
- **Thermal-UAV heights:** `rel_height` is the laser range to the surface under the centre
  (a rooftop over buildings), not height above take-off; `agl` defaults to the DSM ground
  (`agl_dsm`). Never pass `pitch_dji`/`roll_dji` (gimbal convention) to the pose code; use
  `tilt_pitch_deg`/`tilt_roll_deg`. `phi1` is from UTM grid north (yaw is from true north).

## Tests

```bash
uv run pytest tests/test_io_uav_visloc.py   # DEM tile name and bilinear, footprint, texture tags, build_meta rules
uv run pytest tests/test_eval.py            # includes the prediction-CSV validator
uv run pytest tests/test_io_thermal_uav.py  # Thermal-UAV parsing, AGL, heading sign, splits, drops, flags
```

## Related docs

[docs/DATASET_UAV_VISLOC.md](../../docs/DATASET_UAV_VISLOC.md) (fields, quirks, decisions) ·
[geoloc/README.md](../README.md)
