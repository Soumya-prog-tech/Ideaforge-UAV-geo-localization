# `geoloc/offline`: preparing and encoding the map

## Purpose

Everything that can be done before the photos arrive. **O1** turns the supplied satellite
GeoTIFF(s) into a clean UTM map with square 0.30 m pixels and an overview pyramid, and
`PreparedMap` reads any window of it at any metres-per-pixel. **O3/O4** run DINOv2 over
the whole map and store a *feature grid*: one 128-number unit vector per map cell, at cell
sizes 8, 16 and 32 m. **O6** writes those grids as `.npy` memmaps with a manifest. Step 2
reads small windows of these grids for each photo.

## Inputs and outputs

| Stage | In | Out |
|---|---|---|
| O1 `prepare_site` | `data/UAV_VisLoc/<site>/satellite*.tif` (EPSG:4326; site 09 = 4 tiles) | `data/processed/maps/<site>/map_rgb.tif`, `map_gray.tif` (Cloud-Optimized GeoTIFFs, UTM, 0.30 m/px, overviews ×2…×64 = 0.6…19.2 m/px, internal validity mask) + `manifest.json` (epsg, transform, bounds, overviews, code version) |
| read | a UTM box `(left, bottom, right, top)` in m and a GSD in m/px | `MapWindow`: `data` `(bands, H, W)` uint8, `valid` `(H, W)` bool, `transform` |
| O3/O4/O6 `write_feature_grids` | a `PreparedMap` + `Dinov2Encoder` + config `features` | `outputs/map_store/<site>/l008m_*.npy`, `l016m_*.npy`, `l032m_*.npy`: `features` `(rows, cols, 128)` float16, `valid` `(rows, cols)` bool, `valid_frac` float32; `manifest.json` with each level's grid transform and **PCA** |

## Files

| File | What it does |
|---|---|
| `map_prep.py` | O1: mosaic VRT for multi-tile maps, window-by-window warp to UTM (Lanczos), grey copy, averaged overviews, COG, manifest. Streams in 4096 px windows, so maps larger than RAM work. |
| `map_store.py` | `PreparedMap`: reads a window at an exact GSD from the best overview level; outside the map = invalid. |
| `features.py` | O3/O4/O6: grid geometry, DINOv2 encoder, PCA, tiled encoding with Hann blending, `.npy` storage and loading, brute-force similarity for checks. |

## Key functions and classes

**`map_prep.py`**
- `prepare_site(site, files, out_dir, cfg, log=print) -> manifest`: all of O1 for one site;
  `cfg` = config `map_prep`.
- `target_grid(src, gsd_m) -> (epsg, transform, width, height)`: the UTM zone from the map
  centre and a grid snapped to multiples of `gsd_m`.
- `build_mosaic_vrt(files, vrt_path)`, `code_version()` (git hash, `-dirty` if uncommitted).

**`map_store.py`**
- `PreparedMap(site_dir, kind="rgb", num_threads=1)`: `kind` is `"rgb"` or `"gray"`; has
  `.bounds` (UTM m), `.epsg` and `.manifest`.
- `PreparedMap.read(bounds_utm, gsd_m, resampling="bilinear") -> MapWindow`: the grid starts
  at `(left, top)`, `round(extent / gsd_m)` pixels, read from the coarsest overview that is
  still finer than `gsd_m`.

**`features.py`**
- `Dinov2Encoder(model_cfg, device=None, fp16=True)`: called as
  `enc(tiles)` with `tiles` uint8 `(B, H, W, 3)`, H and W multiples of 14. Returns final-layer
  patch tokens, float32 `(B, H/14, W/14, 384)`. Optional `masks=(B, H/14, W/14)` bool marks
  empty patches (`mask_mode="token"` or `"attention"`; coarse search's `attnmask` fill uses
  the latter).
- `PCA` (`mean`, `components`, `explained_variance_ratio`, `n_samples`): `PCA.project(tokens)`,
  `PCA.to_dict()`, `PCA.from_dict(d)`. `fit_pca(samples, dim) -> PCA`.
- `grid_spec(bounds_utm, cell_m) -> GridSpec(cell_m, transform, rows, cols)`: grid origins snap
  to multiples of `cell_m`, so the levels nest (one 32 m cell = 2 × 2 cells of 16 m).
- `encode_level(prepared_map, encoder, cell_m, fcfg, bounds_utm=None, pca=None, ...) -> LevelResult`:
  one level, in memory or into preallocated memmaps.
- `write_feature_grids(prepared_map, encoder, fcfg, out_dir, model_desc, cell_sizes=None, seed=0)`:
  every level to disk + `manifest.json`.
- `load_feature_level(store_dir, cell_m, mmap=True) -> FeatureGrid` (`features, valid,
  valid_frac, transform, epsg, cell_m, pca, meta`). `available_levels(store_dir)`.
- `read_cells(prepared_map, grid, row0, col0, n_rows, n_cols, patch_px)`: map pixels for a
  block of cells at `cell / 14` m/px.
- `cell_valid_fraction(valid_px, patch_px)`: the share of real pixels in each 14×14 block.
- `window_similarity(features, query, query_valid)`: brute-force mean cosine of a query over
  the grid. For checks only; the real search is in `coarse/`.

### How a level is encoded (cell size c)

1. Read the map at `c / 14` m/px: one ViT patch (14 px) = one cell.
2. Cut it into tiles of 37 × 37 cells (518 px), stride 18 (overlap ~50%).
3. DINOv2 ViT-S/14 with registers. Keep the final-layer patch tokens (CLS and registers dropped).
4. Project 384 → 128 with a PCA fitted on this map's tile-interior tokens.
5. Blend the overlapping tiles with a 2-D Hann weight (tile-edge tokens see less context, so
   they count less).
6. L2-normalise each valid cell (≥ 50% real pixels); invalid cells are 0. Store as float16.

## How it's used

- `scripts/preprocess_map.py` → `prepare_site`; `scripts/check_map.py` → `PreparedMap`.
- `scripts/encode_map.py` → `write_feature_grids`; `scripts/check_features.py` → seam
  test and self-match.
- `coarse/` loads grids with `load_feature_level`; `eval/priors.py` and `eval/alignment.py` read maps.
- App: pages 1–2 (map windows), page 3 *Feature grid viewer*, page 4 (encoder + grids).

Read a map window and a feature grid (needs site 06 prepared and encoded):

```python
from geoloc.offline.features import load_feature_level
from geoloc.offline.map_store import PreparedMap

pm = PreparedMap("data/processed/maps/06")
left, bottom, right, top = pm.bounds                       # UTM metres
w = pm.read((left, top - 500, left + 500, top), gsd_m=1.2)  # 500 m square, top-left corner
g = load_feature_level("outputs/map_store/06", cell_m=16)
print(w.data.shape, f"{w.valid.mean():.0%} valid", g.features.shape, g.pca.components.shape)
```

Commands: `uv run python scripts/preprocess_map.py --site 06`, then
`uv run python scripts/encode_map.py --site 06` (GPU, seconds to minutes per site).

## Conventions and gotchas

- **The PCA belongs to the map.** A query must be projected with the PCA stored in *that
  site's* `manifest.json` (`FeatureGrid.pca`), or its vectors live in a different space.
- **Grid transform:** cell `(col, row)` corner → (E, N) via `FeatureGrid.transform`. Rows go
  south, as in a raster.
- **Invalid cells are zero vectors** and `valid = False`; skip them, don't average over them.
- `features` is a read-only float16 **memmap**: slice it, never load the whole 100 km grid.
- `PreparedMap.read` never upsamples a coarse overview; outside the map it returns
  `valid = False` with black pixels. It pads by hand (rasterio's boundless mask read is
  misaligned on overviews: a regression test guards this).
- Map grids are snapped to multiples of the GSD, so rebuilds line up exactly.
- **Validity comes from the source's coverage** (warper alpha ≥ `valid_alpha_min`). A source
  with black filler but no nodata value (the Thermal-UAV ref.tif) needs `map_prep.src_nodata: 0`:
  then pixels whose bands are *all* 0 are invalid (one dark band alone is not). Default `null`
  (UAV-VisLoc); the manifest records it under `params`. Thermal-UAV runs O1 through
  `python -m geoloc.io.thermal_uav prepare-map`.
- **Helpers:** `store_for(cfg, site)` is the store directory for a full config; `check_store_compatible(old, new)` refuses to add a level to
  a store built from another map kind, model weights or prepared map; `pca_dim_for` reads `features.pca_dim` for one level;
  `truncate_unit` / `truncate_pca` implement `coarse.use_dim` (the first k dimensions, re-normalised). In `map_prep.py`,
  `source_path` (a mosaic VRT for several source tiles), `resolve_src_nodata`, `warp_to_utm`, `write_gray`,
  `build_overviews`, `to_cog` and `build_manifest` are the O1 steps in order.
- **Feature stores:** `store_dir(site, map_kind)` = `<map_store>/<site>/` for the RGB map (the
  original layout) and `<site>__gray/` for the gray one (`features.map_kind`; a 1-band map is
  given to DINOv2 as 3 identical channels). `write_feature_grids` merges new levels into an
  existing manifest and refuses a store built from another map kind, model or prepared map; a
  level it already has is replaced only with `overwrite=True`. Levels to encode:
  `geoloc.coarse.levels.encoding_levels` (`coarse.levels_m`, unless `features.cell_sizes_m`
  overrides it). `features.pca_dim` may be `{cell_m: dim}`. `coarse.use_dim` truncates map and
  query to the first k PCA dims at load time (re-normalised), no re-encoding.
- `scripts/encode_map.py` refuses test-split sites unless `--confirm-test`.

## Tests

```bash
uv run pytest tests/test_map_prep.py   # O1 on a tiny synthetic map: UTM zone, pattern position, mask, overviews, reader, mosaic
uv run pytest tests/test_features.py   # grid snapping, tiles, Hann, PCA, any-tiling equality, write/load/self-match (stub encoders)
```

## Related docs

[docs/pipeline.md](../../docs/pipeline.md) (O1–O6) · [docs/DATASET_UAV_VISLOC.md](../../docs/DATASET_UAV_VISLOC.md)
(satellite maps) · [geoloc/README.md](../README.md)
