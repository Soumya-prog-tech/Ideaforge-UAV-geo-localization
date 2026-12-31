# Coarse search (Stage 6a): online steps 2–3 at one level

**Dev sites only.** Code: `geoloc/coarse/{query,window,search}.py`; driver
`scripts/run_coarse.py`; edge check `scripts/check_query_edges.py`.
Config: `coarse` in `configs/default.yaml`.

## What happens to one image

1. **Query canvas** (`query.py`). The photo is normalised (step 1) at GSD = cell / 14 =
   1.143 m/px, so one ViT patch is exactly one 16 m map cell. The canvas is a square of
   n × n cells, with n odd and n·16 m ≥ the footprint diagonal. At *any* heading the rotated
   photo fits on it, and the image-centre ground point is the middle of the centre cell. The
   camera is placed at the **prior**, never at the truth. The image content does not depend on
   this placement; only the canvas's georeference does, and the search ignores it.
2. **Rotations.** Heading = φ1 + offset for offsets 0, ±4, …, ±28° (15 canvases). Any error
   within ±30° is at most 2° from a tried offset. All 15 canvases share one size, so they go
   through DINOv2 in **one batch**. Each token is projected with the PCA stored with *this
   site's* grid and L2-normalised, exactly as the map cells were.
3. **Valid query cells:** at least half the cell is real photo (`min_valid_frac`). The rest
   are zeroed and excluded from the score.
4. **Window** (`window.py`). Centres within prior ± (5 km + margin), clipped to the grid, grown
   by half a canvas on every side so the canvas fits at every such centre. Where this reaches
   past the map it is padded with invalid cells, so a photo near the map edge can still be
   placed with part of it hanging off.
5. **Score** (`search.py`). For rotation r and placement (y, x), the **mean cosine over cells
   valid in both** the query and the map. One `conv2d` (map features ⊛ R query kernels) gives
   the sum, and a second `conv2d` (map mask ⊛ query masks) gives the count.
6. **Allowed placements:** the centre lies within 5 km of the prior, AND at least half of the
   valid query cells land on valid map cells. All other placements get −∞.
7. **Max over rotations** gives the heatmap; the argmax rotation is kept per placement.
8. **NMS:** take the top-K peaks (K = 10), each more than 0.5·√(footprint w·h) from the
   earlier ones (≈ half the footprint, ~200 m at 400 m AGL).
9. **Signals:**
   - s1, s2, s1/s2, s1 − s2;
   - z = (s1 − mean)/std over allowed placements;
   - the score-weighted RMS spread of the top-5 (m);
   - the best rotation;
   - the rotation curve (best score per rotation within the NMS radius of top-1) and its
     sharpness (peak − median);
   - timings.

Placement → answer: the top-left of the canvas sits on window cell (y, x), so the centre point
is grid cell (row0 + y + n/2, col0 + x + n/2) → UTM through the grid transform. It is a cell
centre, so the quantisation error is at most 8 m per axis.

## Search region (`coarse.search.region`)

Steps 4 and 6 above describe the default, **`prior_disc`**: the window is the box around the
prior, and a placement is allowed only if its centre lies within `prior.radius_m` (5 km) of
the prior. **`whole_map`** searches the whole feature grid instead: the window is the whole grid
padded by half a canvas, and every placement with at least `window.min_map_overlap` of the
valid query cells on valid map cells is allowed. The prior is ignored by the search but kept in
the window (`SearchWindow.prior_en`) for the record. Peaks, NMS and `CoarseResult` are the same
in both modes, so verification does not change.

**Why whole-map is the unbiased reference on small maps.** In the competition the map is about
100 × 100 km, so the whole 5 km disc (78.5 km²) lies on the map. Thermal-UAV's map is about
12 × 8 km, so the disc is clipped by the map edge for every frame (`search_area_frac` about
0.03 to 0.9). Clipping **leaks the truth location**: the search only looks at the part of the
disc that is on the map, and the truth is always on the map, so a small `search_area_frac`
means few wrong places to choose from, an artificially easy search. `whole_map` gives every
frame the same search (the whole valid map, about 99 km², close to a full disc), with no
information from where the truth is. Prior-mode results must be read per `area_frac_bin`;
whole-map results need no such correction (docs/BENCHMARK.md §9 "Known bias").

**`allowed_km2` means something different in each mode.** It is always "the area actually
searched" (allowed placements × cell²), and it is a confidence feature. In `prior_disc` it
varies per frame with the clipping (and leaks the truth location as above); in `whole_map` it
is nearly the same for every frame (the valid map, minus edge placements with too little map
under the query). A confidence model trained in one mode must not be used in the other.

**Memory (thermal map, D = 128).** The whole-map window is the grid plus half a canvas on each
side (canvas 63 / 31 / 17 cells at ~300 m AGL):

| level | window (cells) | features fp16 | features fp32 | placements | scores + counts (R = 5 / 15) | conv MAC per rotation |
|---|---|---|---|---|---|---|
| 4 m | 2148 × 3137 (6.7 M) | 1.6 GiB | 3.2 GiB | 6.4 M | 245 / 734 MiB | 3.3e12 |
| 8 m | 1075 × 1569 (1.7 M) | 412 MiB | 824 MiB | 1.6 M | 61 / 184 MiB | 2.0e11 |
| 16 m | 540 × 787 (0.4 M) | 104 MiB | 208 MiB | 0.4 M | 15 / 46 MiB | 1.2e10 |

`correlate` runs in fp32 by default (`search.fp16: false`), so the GPU holds the fp32 tensor.
Windows larger than **`coarse.search.max_window_cells`** (default 2 000 000 cells, ~1 GiB in fp32
at D = 128) are correlated in square tiles that overlap by one canvas (n − 1 cells), so every
placement sees exactly the cells it covers and the stitched result equals the untiled one
(`correlate_tiled`; tested). At 4 m that is 6 tiles; 8 m and 16 m fit in one. A whole-map
window does not depend on the prior, so it is read once and reused for every frame with the
same canvas size (`search_window`). The adaptive level at ~300 m AGL is 8 m for these frames.

## Truth rank (diagnostics, `geoloc/eval/diagnostics.py`)

Per frame, beside `gt_truth_score` (heat at the true placement) and `gt_truth_frac_above`
(share of allowed placements scoring higher): `gt_truth_z` (how far above the average, in
standard deviations), `gt_distinct_above` (how many **different places** beat the truth:
greedy NMS over the whole allowed heat map with the search's radius, counting peaks above the
truth's score but not within one NMS radius of the truth), `gt_peak_rank` = 1 +
`gt_distinct_above`, `gt_hit_rank` (rank of the first NMS peak within `coarse.diag_hit_m` of the
truth, so Recall@K = share with `gt_hit_rank ≤ K` for any K, e.g. R@20 with only 10 kept peaks),
`gt_in_topk` and `gt_rank_capped` (the count stopped at `coarse.diag_max_peaks`). They never feed
a model and do not change the peaks given to verification. Headline: `coarse_r20_lt100`,
`coarse_rank_med`, `coarse_rank_le10`, `coarse_z_truth_med`.

## Query centring (`coarse.query.center`)

**Problem.** Every cell of a thermal photo shares one direction in feature space: the
photo's thermal "tint", the part DINOv2 encodes for the whole image (infrared look, night,
contrast). The failure diagnosis (notebook 05) measures it: the cells of a query lie much closer
to their own mean (|cos| 0.73) than the cells of a map window of the same size (0.49), all frames
share that direction, and the map cells closest to it are lakes, flat fields and the no-data
border. The score is a mean cosine, so the tint alone gives a high score wherever the map is
featureless, and those places win.

**Fix tested here (`center: self`).** Per rotated canvas, after the map's PCA projection:
1. L2-normalise each valid cell (as before);
2. subtract the mean of the canvas's **valid** cells (fill and invalid cells excluded, so the
   padding does not shift the mean);
3. L2-normalise each cell again (a cell equal to the mean becomes 0 and stays 0; the valid
   mask does not change).
The first normalisation gives every cell the same weight in the mean (bright, high-norm cells
would otherwise dominate the tint estimate); the second puts the centred cells back on the unit
sphere, which the cosine score expects. Only the query is centred: the map's PCA is already
centred on map tokens. Code: `geoloc.coarse.query.center_cells`, called by `encode_canvases`,
so the benchmark, the notebooks and the CLI share it. Default `none`: the query is unchanged.

**A 2-D example.** Tint (1, 0). The two query cells are the tint plus a little structure,
(1, ±0.3), normalised to (0.958, ±0.287). A lake on the map is pure tint: both cells (1, 0). The
true place has strong structure: cells (0.2, ±1), normalised to (0.196, ±0.981).

| | query cells | score at the lake | score at the truth |
|---|---|---|---|
| before centring | (0.958, ±0.287) | **0.958** | 0.470 |
| after centring | (0, ±1) | 0.000 | **0.981** |

Before centring the lake wins because the tint matches it; after centring the query only keeps
what distinguishes its cells from each other, which the lake does not have and the truth does.
Experiments: `t_center_self` vs `t_baseline` (whole map) and `t_center_self_prior` (prior disc,
reference only); notebook 06.

Placements near no-data were checked with other scoring rules and not changed: see [COARSE_FAILURES.md](COARSE_FAILURES.md) "No-data edges" (code: tag `archive/nodata-edges`).

## Feature statistics (`coarse.query.stats`, `geoloc/coarse/stats.py`)

Self-centring made the query and the map agree on the mean; these two options (both need
`center: self`, default `none` = unchanged) test whether matching more of the map's statistics helps.
Both read three numbers per feature level of the map, computed once from the valid cells and cached
at `<store dir>.stats/l008m_d128.npz` (outside the store; a key of the level's manifest entry
triggers a recompute): the mean `mu`, the per-dimension std `sigma` and the covariance `cov`.

- **M1** (`stats: m1`): per canvas, divide each of the D query dimensions by the query's own std over
  its valid cells, multiply by `sigma`, re-normalise each cell. A std under `stats_eps` is clamped to
  it. The map is not touched.
- **M2** (`stats: m2`): whiten both sides with `W = (cov + lam I)^(-1/2)`, `lam = m2_lambda x mean
  eigenvalue`. Map: `(m - mu) W`, re-normalised, applied to the loaded window in `read_window`
  (`search_window`; the whole-map window is cached per stats mode), nothing is re-encoded. Query:
  self-centred, `W`, re-normalised. `m2_dims: k` keeps the k whitened directions with the largest
  eigenvalues on both sides.
- CropTTA applies the same step to every crop (each crop is a canvas with its own valid cells).
- Each run prints the mode, lambda, eps and the statistics file with its hash once per level (also in
  the run's `run.log`).
- Cost: M1 is free. M2 on this map (whole-map windows, levels 4 / 8 / 16 m) adds about 2 s per image,
  because the whitened window is rebuilt whenever the level changes. A folded version (whiten the
  query only and cache one norm per map cell) would remove it (not built).

Experiments: EXP-043 (M1), EXP-044 (M2), EXP-045 (M2, 64 dims), all against EXP-006.

## Polarity hedge (`coarse.query.polarity`, `coarse.search.polarity_merge`; EXP-037..041)

At night thermal contrast is often a partial negative of the daytime RGB map (water and roads warm and bright,
fields cool and dark), and DINOv2 features follow the light / dark pattern. With `query.polarity: both` the
brightness-inverted photo (255 - pixel on the photo pixels) is encoded as extra canvases next to the R rotations, in
the same batch, and correlated in the same call; each canvas gives a score map. `search.polarity_merge` makes one list:
`max` keeps the best canvas per placement (default), `zmax` z-scores each polarity first, `union` interleaves the two
NMS lists. Each peak records its polarity; signals `best_polarity`, `s1_normal`, `s1_inverted`, `pol_gap` (gate
group `coarse_polarity`); CropTTA re-searches with the top-1's polarity. Default `polarity: normal` is unchanged.

| exp | coarse query | top-10 all / day / night | top-1 all / day / night | gate score |
|---|---|---|---|---|
| EXP-009 | normal | 86.1 / 91.8 / 81.9 % | 76.4 / 84.1 / 70.8 % | (EXP-023 with fine: 73.1 %) |
| EXP-037 | inverted only | 84.1 / 88.2 / 81.2 % | 73.2 / 76.4 / 70.8 % | – |
| **EXP-038** | **both, max** | **88.0 / 91.8 / 85.2 %** | 76.4 / 82.6 / 72.0 % | – |
| EXP-039 | both, zmax | 87.8 / 91.8 / 84.9 % | 76.4 / 82.6 / 72.0 % | – |
| EXP-040 | both, union | 86.7 / 90.3 / 84.1 % | 76.4 / 82.6 / 72.0 % | – |
| **EXP-041** | both, max + EXP-023's fine stage | 88.0 % | – | **74.3 %** (+1.2, CI -0.2 ... +2.7) |

thermal_quick; "top-k" = a coarse candidate within 8 sigma of the truth. +0.1-0.2 s per image. With MINIMA-LightGlue
instead of MINIMA-LoFTR as the fine matcher: 72.5 % at 4096 SuperPoint keypoints (EXP-049), 72.8 % at 2048 (EXP-050),
both within noise of EXP-041 and about 1.2 s per image faster.
thermal_quick; "top-k" = a coarse candidate within 8 sigma of the truth. +0.1-0.2 s per image.

## Step 0: edge artefact check (`scripts/check_query_edges.py`)

About half of each canvas is empty: the corners around the rotated photo. Two questions:
does the empty area, or how it is filled, spoil the photo cells near the edge? And how far in?

**Setup.** 49 images: the Stage 4 heading-sweep images of dev sites 01, 02, 06, 08 and 09, at
heading φ1 + the measured offset, on the true position snapped to the grid. Two sources:
- **photo:** the real normalised photo;
- **map:** map pixels inside the same footprint shape. This removes the domain gap and leaves
  only the edge effect.

Each canvas is encoded like a query. Every valid cell is compared with the stored grid cell at
the same place (cos). It is also compared with the grid one canvas away (cos_off, a wrong
placement). The columns give the distance of the cell centre to the photo edge, in cells.

Median cosine to the stored map cell:

| source | fill | [0,1) | [1,2) | [2,3) | [3,5) | ≥5 | all |
|---|---|---|---|---|---|---|---|
| map | context (real map around: ceiling) | 0.878 | 0.888 | 0.900 | 0.916 | 0.948 | 0.915 |
| map | attnmask | 0.670 | 0.785 | 0.816 | 0.852 | 0.900 | 0.840 |
| map | mean | 0.641 | 0.762 | 0.796 | 0.831 | 0.884 | 0.816 |
| map | pushpull | 0.667 | 0.758 | 0.792 | 0.829 | 0.879 | 0.814 |
| map | zero | 0.543 | 0.732 | 0.771 | 0.807 | 0.861 | 0.787 |
| photo | attnmask | 0.255 | 0.349 | 0.362 | 0.374 | 0.392 | 0.356 |
| photo | mean | 0.274 | 0.338 | 0.359 | 0.369 | 0.389 | 0.353 |
| photo | **pushpull** | **0.315** | 0.348 | 0.370 | 0.379 | 0.399 | **0.367** |
| photo | zero | 0.219 | 0.335 | 0.355 | 0.369 | 0.399 | 0.344 |

Separation, photo source: median per-cell cos(true place) − cos(one canvas away):

| fill | [0,1) | [1,2) | [2,3) | [3,5) | ≥5 | all |
|---|---|---|---|---|---|---|
| attnmask | 0.117 | 0.185 | 0.196 | 0.212 | 0.224 | 0.193 |
| mean | 0.137 | 0.184 | 0.195 | 0.212 | 0.223 | 0.195 |
| **pushpull** | **0.149** | 0.181 | 0.192 | 0.215 | 0.225 | **0.198** |
| zero | 0.105 | 0.182 | 0.193 | 0.210 | 0.227 | 0.188 |

(Cells per bin: 4050, 3820, 3366, 5610, 7619.)

**Findings**
- **There is an edge artefact, and it is mostly in the outer ring of cells.** With black
  (zero) fill, the outer ring's separation drops to 0.105, against 0.22 in the interior.
  Beyond one cell from the edge, every fill gives the same separation (±0.005).
- **Pushpull is best on real photos**, in the outer ring (0.149) and overall. Pushpull is a
  smooth extension of the photo's own edge colours. Mean colour is second, and zero is worst.
- **The empty area also lowers interior cells a little.** Even the "context" ceiling is only
  0.95, probably because the canvas (~37 cells) gives each cell less context than the map's 37-cell
  tiles with real neighbours do.
- **DINOv2's mask token is unusable.** Putting it on the empty patches gives cos −0.08 for
  every cell, interior included. It was removed.
- **Hiding empty patches from attention (attnmask)** is best on map pixels but not on photos.
  It stays as an option.
- **No erosion.** The outer ring keeps about 2/3 of the interior separation (0.149 vs 0.225),
  so it still helps tell right from wrong (`erode_cells: 0`).

**Rule (config):** `fill: pushpull`, `min_valid_frac: 0.5`, `erode_cells: 0`.

## Smoke test (20 dev images, CPU)

`run_coarse.py --split dev --every 3 --limit 20`:
- Recall@1 < 50 m: 80% (16/20); Recall@10 < 200 m: 90%.
- The truth placement was allowed in every image.
- Misses: 02_0241 (162 m), 02_0454, 06_0019 and 08_0106 (1–2 km).

20 images is anecdotal. The full dev run is the measurement.

## 384-d features without PCA (`features.projection: none`)

By default the map and the query tokens are projected 384 -> `features.pca_dim` (128) with a PCA fitted on the map.
`features.projection: none` keeps the encoder's own 384-d tokens: the map cells are the same Hann-weighted tile
average, L2-normalised per cell, but with no mean subtraction and no rotation. The query skips the projection too
(`encode_canvases` projects with the level's `pca`, which is an `IdentityPCA` read from the manifest), so normalising,
self-centring and the search are unchanged.

- It is a **separate store**, `<paths.map_store>/<site>__nopca` (`__gray__nopca` for the gray map), next to the PCA one.
  The PCA store is never touched, and a manifest of one projection cannot be extended with the other.
- Build it (GPU, about 3 min for the 8 and 16 m levels of the Thermal-UAV map; no PCA fit):
  `uv run python scripts/encode_map.py --site thermal_uav_changsha --cells 8 16 --projection none`.
  `thermal_quick` picks 8 m for 450 frames and 16 m for 16, never 4 m, so the variants add
  `-c coarse.levels_m=[8,16]` (dropping a level that is never chosen does not change any frame's level).
- Cost: 3x the store (fp16), and the FFT correlation measured on random data over the whole 8 m map
  (1043 x 1537 cells, 5 rotations, 31-cell canvas, RTX 4060 laptop): 0.32 s per image at 128-d,
  0.90 s at 384-d, peak VRAM about 700 MiB for both (the FFT tile edge shrinks with the channel count).
- Switch: `-c features.projection=none` (or `pca`, the default). The stage cache keys on it and on the store's manifest.

## Feature level per image (`geoloc/coarse/levels.py`)

The map is encoded at 8, 16 and 32 m cells (O4). The matching problem is set by
**n = footprint diagonal / cell** (query canvas cells across), not by the cell size: with a fixed
16 m cell, n follows the altitude (dev UAV-VisLoc, 190–552 m AGL: n ≈ 17–41).

- `coarse.level_mode: fixed` (default): always `coarse.cell_m`, exactly the behaviour above.
- `coarse.level_mode: adaptive`, per image, from the nadir footprint (AGL + camera HFOV/aspect):
  1. drop levels whose encoder input GSD (cell / 14) is finer than `min_input_gsd_ratio` (0.7) ×
     the photo's native GSD (never upsample the query; if none is left, the coarsest);
  2. pick the level of `levels_m` whose n is closest to `target_cells` (24) in log terms.
  With target 24 and camera A the level switches at ~220 m (8 → 16) and ~445 m (16 → 32) AGL;
  on dev `quick` that is 248 images at 16 m, 201 at 32 m, none at 8 m.
- The `Pipeline` holds one memmapped `FeatureGrid` per level, chooses the level before decoding
  (decode GSD = min(verify 0.6 m, cell / 14)) and passes the chosen grid to `coarse_locate`.
  The CLI encodes every `levels_m` in adaptive mode (only `cell_m` in fixed mode).
- The chosen `cell_m` is a context signal of the confidence model (next to `query_cells`).

**Measuring it.** The benchmark records per image `cell_m`, `query_cells` (= n), `agl`,
`search_area_frac` and `cand_count` = allowed placement area / footprint area, and reports
coarse recall per AGL band, cell size, share of the prior disc on the map and candidate count
(`benchmarks/groups.py`). Fixed-level runs at 8 / 16 / 32 m pooled by
`scripts/analyse_level_sweep.py` give coarse recall against n per cell size: if the curves
overlap at equal n, n is what matters and its peak sets `target_cells`. Dev covers only
190–552 m AGL, so the high end of the rule is untested.

