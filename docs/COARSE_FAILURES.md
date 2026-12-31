# Coarse search failure analysis (run `dev_every3`, dev sites only)

The pipeline is unchanged. This is analysis only. To regenerate everything:

```bash
uv run python scripts/run_coarse.py --split dev --every 3      # 1344 images (already done)
uv run python scripts/run_coarse.py --split dev --sweep-images # the 100 Stage 4 images
uv run python scripts/analyse_coarse_failures.py --run outputs/coarse/dev_every3 \
    --sweep-run outputs/coarse/dev_sweep                       # ~6 min on the GPU
```

The analysis writes `outputs/coarse/dev_every3/{failure_analysis.md, failures.csv,
failure_examples.csv, failures/<category>/*.png}` and appends the tables to that run's
`report.md`.

Run: 16 m cells, 15 rotations (±28° in 4° steps), pushpull fill, 5 km simulated prior.
Recall@1 within 100 m is **63.2%**; Recall@10 within 100 m is **74.0%**.

## Short answer

- **Low texture explains 70% of the failures** (246 of 350): water (the Changjiang river,
  Taihu lake), bare fields and forest canopy.
  - Low-texture images fail 61% of the time; all others fail 11%.
  - A featureless query scores best on any uniform area. That is why these misses have the
    *highest* s1 (0.57), the opposite of what a confidence model would naively assume.
  - Coarse search cannot fix this; step 5 must learn to answer `no match` for these images.
- **Without low texture, sites 01 and 02 are nearly solved** (2% failures). Two sites still
  fail on textured images:
  - **Site 06 (31%).** Its photos are 2022, so close to the map's 2021–2024 imagery that
    change over time is unlikely. More likely: the smallest query (23 cells, AGL ~310 m),
    hilly terrain under a flat-ground model, or both. Next test: the 8 m level for low AGL.
  - **Site 08 (19%).** Genuine changes between the 2019 flight and the later map, e.g. a
    village replaced by high-rise construction (08_0604). Plus look-alike river banks.
- **Heading is not the problem.**
  - The best rotation matches the Stage 4 measurement within 4° for 94% of correctly
    located images.
  - Site 08's eastbound leg needs −20…−26°, which is inside the ±28° range.
  - Only 6 failures are primarily "heading beyond range". 30 of the 36 images flagged that
    way are low-texture photos whose rotation curve says little.
- **The map edge is negligible.** 3 failures; 0.4% of images are near the edge.
- **Near misses are worth step 4.**
  - 145 images (10.8%) have the truth in the top-10 but not at rank 1; 46 of them at rank 2.
  - The score gap to rank 1 is tiny: median 0.026, which is 5.7% of s1.
  - Verification that re-ranks the top-10 could lift Recall@1 from 63% towards 74%.

## 1. Heading recovery and timing

### Best rotation vs the Stage 4 sweep, per site and leg

The heading offset found by the coarse search (best rotation, 4° steps) is compared with the
offset Stage 4 measured by gradient NCC at the true position (2° steps).
- Source: the `--sweep-images` run, i.e. all 100 measured images. Only 36 of them are in the
  every-3rd-frame run.
- Leg = φ2 rounded to 90°.
- "within_4" = |difference| ≤ 4°, the search step.

| site | leg | n | sweep median | best rot median | median abs diff | within 4° | top-1 ok | within 4° if top-1 ok |
|---|---|---|---|---|---|---|---|---|
| 01 | 000 | 10 | −13 | −10 | 2 | 70% | 8 | 88% |
| 01 | 180 | 10 | −2 | −4 | 2 | 80% | 9 | 89% |
| 02 | 000 | 9 | 4 | 4 | 0 | 100% | 9 | 100% |
| 02 | 180 | 11 | −2 | −4 | 2 | 100% | 11 | 100% |
| 06 | 000 | 9 | 4 | 4 | 2 | 67% | 5 | 100% |
| 06 | 180 | 11 | −6 | −4 | 4 | 55% | 7 | 86% |
| 08 | 090 | 9 | −24 | −24 | 2 | 89% | 8 | 100% |
| 08 | 270 | 11 | 16 | 16 | 2 | 73% | 7 | 100% |
| 09 | 090 | 10 | −1 | 0 | 2 | 80% | 9 | 89% |
| 09 | 270 | 10 | 4 | 4 | 0 | 70% | 8 | 88% |
| **all** | | **100** | −2 | 0 | **2** | **78%** | **81** | **94%** |

**When the position is right, the heading is right too.** Of the 19 images whose top-1 is
wrong, only 2 agree within 4°: the winner's rotation then says nothing about the heading.
Site 08 shows the per-flight compass bias from HEADING_ANALYSIS.md (−24° eastbound, +16°
westbound), and the search recovers both. All measured offsets lie within ±26°. The sweep
itself stopped at ±30°, so larger errors on other images cannot be ruled out.

### GPU time per image (RTX 4060 laptop, ms)

| stage | median, all | median, small maps (01, 02, 06) | median, large maps (08, 09) | p90, all | p90, large |
|---|---|---|---|---|---|
| decode (1/8 JPEG) | 18 | 18 | 20 | 25 | 24 |
| normalise (15 warps) | 48 | 42 | 65 | 68 | 70 |
| encode (DINOv2, 15 canvases, one batch) | 145 | 112 | 356 | 428 | 476 |
| window read | 5 | 3 | 15 | 123 | 149 |
| correlate (to GPU + 2 conv2d + back) | 143 | 102 | 426 | 583 | 757 |
| peaks (mask, max over rotations, NMS, signals; CPU) | 7 | 5 | 12 | 20 | 32 |
| **total** | **358** | **292** | **957** | **1157** | **1351** |

Wall time was 796 s for 1344 images (0.59 s per image including model load and I/O).

The large maps cost about 3× because both expensive steps grow there:
- **Queries are larger.** AGL 550 m gives a 41-cell canvas (1681 tokens) vs 29 cells (841)
  at 390 m, and attention is quadratic in the token count.
- **The window is wider.** The full 10 × 10 km prior disc fits on the map.

Correlation is direct `conv2d` in float32, so the FFT and fp16 options in pipeline.md are
the obvious levers. These timings may include contention with a Streamlit session on the
same GPU; that is not verified. They are a laptop baseline, not Jetson numbers.

## 2. Failures: no top-10 candidate within 100 m (350 of 1344, 26.0%)

Each failure was re-run with the same config. s1 reproduced exactly (difference 6e-17).
**s(truth)** = the best heatmap score within 100 m of the truth (to allow for ~20–50 m of
ground-truth noise and the 16 m cells). The flags, assigned in this order of priority:

| flag | rule |
|---|---|
| map_edge | truth closer than ½ footprint width to map nodata or the border, or the truth placement was not allowed |
| low_texture | texture tag `low` (Stage 0.5 gradient score: water, forest, bare fields) |
| rot_edge | best rotation near the truth is ±28° **and** the score there is ≥ 0.02 above the curve's median (still rising at the range limit) |
| lookalike | s(truth) ≥ 0.9 · s1: the truth scores almost as well as the winner |
| appearance | s(truth) < 0.9 · s1: the truth position itself scores poorly |

The "still rising" condition in `rot_edge` matters. A featureless photo has a flat rotation
curve, so its argmax lands anywhere, often at ±28°. An example is 01_0034 (river water):
its curve near the truth spans only 0.48–0.51.

### Primary category per site

| site | map_edge | low_texture | rot_edge | lookalike | appearance | failures | images | failure rate |
|---|---|---|---|---|---|---|---|---|
| 01 | 0 | 60 | 0 | 0 | 4 | 64 | 273 | 23.4% |
| 02 | 0 | 116 | 0 | 2 | 2 | 120 | 357 | 33.6% |
| 06 | 1 | 2 | 2 | 0 | 30 | 35 | 113 | 31.0% |
| **08** | 2 | 67 | 3 | 5 | 34 | **111** | 345 | **32.2%** |
| 09 | 0 | 1 | 1 | 6 | 12 | 20 | 256 | 7.8% |
| **all** | 3 | **246** | 6 | 13 | **82** | 350 | 1344 | 26.0% |

All flags (an image can have several):

| site | map_edge | low_texture | rot_edge | lookalike | appearance | winner at ±28° |
|---|---|---|---|---|---|---|
| 01 | 0 | 60 | 11 | 7 | 57 | 18 |
| 02 | 0 | 116 | 4 | 28 | 92 | 6 |
| 06 | 1 | 2 | 2 | 0 | 35 | 0 |
| 08 | 2 | 69 | 18 | 11 | 100 | 28 |
| 09 | 0 | 1 | 1 | 6 | 14 | 5 |
| all | 3 | 248 | 36 | 52 | 298 | 57 |

Base rates and the textured-only view:

| | share of all images | failure rate when flagged | failure rate otherwise |
|---|---|---|---|
| low_texture | 30.3% | **60.9%** | 10.9% |
| map_edge | 0.4% | 40% | 26% |

| site | images NOT low texture | failure rate | query canvas (cells) | AGL (m) |
|---|---|---|---|---|
| 01 | 181 | **2.2%** | 29 | 385 |
| 02 | 193 | **2.1%** | 29 | 387 |
| 06 | 106 | **31.1%** | 23 | 308 |
| 08 | 216 | **19.4%** | 41 | 549 |
| 09 | 241 | 7.9% | 41 | 543 |

Score at the truth vs the winner, median per primary category:

| primary | s1 | s(truth) | ratio |
|---|---|---|---|
| map_edge | 0.594 | 0.453 | 0.76 |
| low_texture | 0.569 | 0.448 | 0.79 |
| rot_edge | 0.341 | 0.232 | 0.68 |
| lookalike | 0.345 | 0.322 | 0.93 |
| appearance | 0.359 | 0.244 | 0.68 |

### What the categories mean

- **low_texture (246).** Water and uniform fields have almost no structure, so their query
  features are near-constant. Uniform map areas (lake, river, fields) then score highest:
  s1 ≈ 0.57, above most correct matches. The truth usually lies inside a broad bright band of
  similar texture (08_0142: Taihu lake shore).
  - Sites 01 and 02 are along the Changjiang. Their failures are almost all water or bank.
  - **Implication:** s1 is not a confidence by itself. Step 5 needs texture and z, under
    which these images look ambiguous, so it can abstain.
- **appearance (82).** The truth position scores poorly (median 0.24 vs 0.36 for the winner)
  although the photo has texture. This is concentrated on **site 06 (30)** and
  **site 08 (34)**.
  - **Site 08:** real change between the 2019 flight and the 2021–2024 map. 08_0604 is a
    low-rise village in the photo and a high-rise construction site on the map. Huzhou's
    suburbs urbanised fast.
  - **Site 06:** the photos (Oct 2022) are close to the map in time. Yet the map at the
    truth often doesn't visibly match the photo either: in 06_0154 the photo's row of houses
    is not clearly on the map at the true position. That points at geometry or placement
    more than at the encoder:
    - the smallest query (23-cell canvas, ~19 × 13 photo cells) averages the fewest cells;
    - steep hills, where the flat-ground homography misplaces off-centre content;
    - ground-truth noise is a larger fraction of a 300 m footprint.

    Not verified. The cheapest test is the 8 m level (4× more cells) for this altitude,
    which O4 plans anyway.
- **lookalike (13 primary; 52 flagged).** The truth scores within 10% of the winner, e.g.
  repetitive forest (09_0451). The same pattern appears among near misses on long linear
  features (08_0277, a river embankment). Step 4's keypoint verification is the right tool
  for these.
- **rot_edge (6 primary; 36 flagged, 30 of them also low texture).** Mostly site 08's
  eastbound leg, whose compass bias (≈ −24°) sits near the −28° limit. 08_0841 is a textured
  example whose truth curve still rises at −28°. A slightly wider range (±32°) would cover it
  at +1 rotation per side. That's a cheap change to test, not a cause of the 08 deficit.
- **map_edge (3).** Negligible on dev. Placements may hang off the map, and those images
  (08_0001: lake at the map's top edge) are low texture too.

### Site 08 in detail

| leg | images | failures | low texture | rot_edge (flag) | best rotation at truth, median | s1 | s(truth) |
|---|---|---|---|---|---|---|---|
| 090 (eastbound) | 178 | 57 | 40 | 17 | −24° | 0.58 | 0.49 |
| 270 (westbound) | 167 | 54 | 29 | 1 | +8° | 0.45 | 0.33 |

Both legs fail about 32% of the time, so the heading bias (eastbound near the edge) is not
what separates them. The eastbound leg crosses more lake (40 low texture). The westbound
leg has more textured failures with a poorly scoring truth: urban change and look-alike
farmland.

### Photo vs map year

| site | flight | map | gap |
|---|---|---|---|
| 01, 02 | Sep 2018 | Google, 2021–2024 (paper; no per-tile date in the GeoTIFFs) | 3–6 y |
| 06 | Oct 2022 | same | 0–2 y |
| 08, 09 | Jun 2019 | same | 2–5 y |

The GeoTIFFs carry no acquisition date (only `AREA_OR_POINT`), so the year can only be
compared per site. Change over time fits site 08 (visible construction). It does **not**
fit site 06, which has the smallest gap and the most appearance failures.

## 3. Near misses: truth in the top-10 but not top-1 (145 of 1344, 10.8%)

| rank of first hit (< 100 m) | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|
| images | 46 | 21 | 19 | 13 | 15 | 6 | 5 | 15 | 5 |
| cumulative | 46 | 67 | 86 | 99 | 114 | 120 | 125 | 140 | 145 |
| median gap s1 − s(hit) | 0.009 | 0.014 | 0.030 | 0.036 | 0.030 | 0.029 | 0.051 | 0.048 | 0.035 |
| relative gap | 2.4% | 4.3% | 8.4% | 9.2% | 8.2% | 7.7% | 9.6% | 12% | 12% |

Overall median gap is 0.026 (p90 0.066), i.e. 5.7% of s1. Per site: 01 25, 02 39, 06 14,
08 47, 09 20.

**What step 4 can recover.**
- The coarse score cannot separate these: the right answer trails the winner by a few
  hundredths.
- Keypoint verification of the top-5 would cover 99 of the 145 (68%); top-10 covers all.
- That is the gap between Recall@1 (63.2%) and Recall@10 (74.0%).
- Example 08_0277: the truth is rank 3 on a long river embankment; top-1 is another stretch
  of the same bank.

## 4. Examples (10 per category where available)

PNG panels:
- left column: the photo at the truth's best rotation (top) and at the top-1 rotation
  (bottom);
- middle column: the satellite map at the truth and at top-1, with the same footprint;
- right column: the heatmap with the prior circle, truth ★ and top-K, and the score vs
  rotation curves near the truth and near top-1.

Paths are relative to this file, under the git-ignored `outputs/` folder.

- **low_texture:** [01_0034](../outputs/coarse/dev_every3/failures/low_texture/01_0034.png),
  [01_0358](../outputs/coarse/dev_every3/failures/low_texture/01_0358.png),
  [01_0691](../outputs/coarse/dev_every3/failures/low_texture/01_0691.png),
  [02_0250](../outputs/coarse/dev_every3/failures/low_texture/02_0250.png),
  [02_0472](../outputs/coarse/dev_every3/failures/low_texture/02_0472.png),
  [02_0700](../outputs/coarse/dev_every3/failures/low_texture/02_0700.png),
  [02_0991](../outputs/coarse/dev_every3/failures/low_texture/02_0991.png),
  [08_0049](../outputs/coarse/dev_every3/failures/low_texture/08_0049.png),
  [08_0142](../outputs/coarse/dev_every3/failures/low_texture/08_0142.png),
  [09_0493](../outputs/coarse/dev_every3/failures/low_texture/09_0493.png)
- **appearance:** [01_0088](../outputs/coarse/dev_every3/failures/appearance/01_0088.png),
  [06_0022](../outputs/coarse/dev_every3/failures/appearance/06_0022.png),
  [06_0118](../outputs/coarse/dev_every3/failures/appearance/06_0118.png),
  [06_0154](../outputs/coarse/dev_every3/failures/appearance/06_0154.png),
  [08_0394](../outputs/coarse/dev_every3/failures/appearance/08_0394.png),
  [08_0424](../outputs/coarse/dev_every3/failures/appearance/08_0424.png),
  [08_0604](../outputs/coarse/dev_every3/failures/appearance/08_0604.png),
  [08_0811](../outputs/coarse/dev_every3/failures/appearance/08_0811.png),
  [09_0019](../outputs/coarse/dev_every3/failures/appearance/09_0019.png),
  [09_0745](../outputs/coarse/dev_every3/failures/appearance/09_0745.png)
- **lookalike:** [02_0118](../outputs/coarse/dev_every3/failures/lookalike/02_0118.png),
  [02_0619](../outputs/coarse/dev_every3/failures/lookalike/02_0619.png),
  [08_0610](../outputs/coarse/dev_every3/failures/lookalike/08_0610.png),
  [08_0805](../outputs/coarse/dev_every3/failures/lookalike/08_0805.png),
  [08_0817](../outputs/coarse/dev_every3/failures/lookalike/08_0817.png),
  [09_0244](../outputs/coarse/dev_every3/failures/lookalike/09_0244.png),
  [09_0451](../outputs/coarse/dev_every3/failures/lookalike/09_0451.png),
  [09_0508](../outputs/coarse/dev_every3/failures/lookalike/09_0508.png),
  [09_0739](../outputs/coarse/dev_every3/failures/lookalike/09_0739.png),
  [09_0742](../outputs/coarse/dev_every3/failures/lookalike/09_0742.png)
- **rot_edge** (all 6): [06_0133](../outputs/coarse/dev_every3/failures/rot_edge/06_0133.png),
  [06_0265](../outputs/coarse/dev_every3/failures/rot_edge/06_0265.png),
  [08_0631](../outputs/coarse/dev_every3/failures/rot_edge/08_0631.png),
  [08_0841](../outputs/coarse/dev_every3/failures/rot_edge/08_0841.png),
  [08_0844](../outputs/coarse/dev_every3/failures/rot_edge/08_0844.png),
  [09_0007](../outputs/coarse/dev_every3/failures/rot_edge/09_0007.png)
- **map_edge** (all 3): [06_0142](../outputs/coarse/dev_every3/failures/map_edge/06_0142.png),
  [08_0001](../outputs/coarse/dev_every3/failures/map_edge/08_0001.png),
  [08_0181](../outputs/coarse/dev_every3/failures/map_edge/08_0181.png)
- **near miss** (truth at rank 2–10): [01_0022](../outputs/coarse/dev_every3/failures/near_miss/01_0022.png),
  [01_0610](../outputs/coarse/dev_every3/failures/near_miss/01_0610.png),
  [02_0199](../outputs/coarse/dev_every3/failures/near_miss/02_0199.png),
  [02_0685](../outputs/coarse/dev_every3/failures/near_miss/02_0685.png),
  [06_0007](../outputs/coarse/dev_every3/failures/near_miss/06_0007.png),
  [08_0118](../outputs/coarse/dev_every3/failures/near_miss/08_0118.png),
  [08_0277](../outputs/coarse/dev_every3/failures/near_miss/08_0277.png),
  [08_0757](../outputs/coarse/dev_every3/failures/near_miss/08_0757.png),
  [09_0226](../outputs/coarse/dev_every3/failures/near_miss/09_0226.png),
  [09_0763](../outputs/coarse/dev_every3/failures/near_miss/09_0763.png)

## Candidate next steps (not done here)

1. **Step 5 must abstain on low texture.** Texture score, z and spread, not s1. It's the
   biggest lever on the competition score: 61% of low-texture answers are wrong.
2. **Step 4 re-ranks the top-5 or top-10:** up to +10.8 points of Recall@1.
3. **Site 06 test:** the 8 m level for AGL < ~350 m (config-only, `coarse.cell_m: 8`). If it
   helps, choose the level per altitude band (O4).
4. **Rotation ±32° instead of ±28°:** +2 rotations, covering compass biases like site 08's
   with a margin. Re-measure on the organiser data (A1) before fixing it.
5. **Speed:** FFT or fp16 correlation and fp16 encode for the large maps (957 ms median).

## No-data edges (Thermal-UAV, EXP-006 `thermal_quick`): rules tested, not adopted

The sections above are the UAV-VisLoc analysis. This one is Thermal-UAV: after query centring
(EXP-006, whole map, Recall@1 < 100 m 77.5 %), 24 of the 105 wrong top-1 windows touch no-data. Did
a different score for placements near no-data fix them?

**Mechanism.** A map cell is invalid where it has no data (black no-data pixels, black filler
leaking into neighbouring cells because tiles are encoded without a mask, valid only if ≥ 50 % of
its pixels are valid). `correlate` is the mean over the cells valid in both the query and the
placement, and `allowed_mask` accepts a placement that keeps ≥ `min_map_overlap` (0.5) of the valid
query cells. So a placement straddling no-data is scored on as few as half of the query. Centring
(`center_cells`) subtracts the mean over **all** valid query cells, so the cells that overlap are
not zero-sum, and a flat or half-empty map patch can again score above a true place.

**Rules tested** (diagnostic replay of EXP-006's frames, one search per rule, whole map):
R0 = the run's scoring; **R1** a higher overlap threshold (τ = 0.7, 0.9); **R5** centre over all
valid cells with no second L2; **R2-nr** re-centre over only the overlapping cells of each
placement, no re-normalisation; **R2-r** re-score R0's top-10 with the full per-placement R2
(centre + L2) and re-order.

**Results** (466 frames, hit = top-1 < 100 m; help / harm = frames the rule gets right / wrong
that R0 gets wrong / right):

| rule | R@1 | R@10 | wrong top-1 touching no-data | help / harm |
|---|---|---|---|---|
| R0 (the run) | 0.775 | 0.871 | 22.9 % | – |
| R1 τ = 0.7 | 0.777 | 0.873 | 19.2 % | 1 / 0 |
| R1 τ = 0.9 | 0.783 | 0.878 | 14.9 % | 4 / 0 |
| R5 | 0.783 | 0.867 | 18.8 % | 10 / 6 |
| R2-nr | 0.783 | 0.869 | 26.7 % | 10 / 6 |
| R2-r | 0.777 | 0.871 | 23.1 % | 2 / 1 |

R5 and R2-nr trade day against night: day R@1 0.851 → 0.836 (−1.5 pts), night 0.720 → 0.745
(+2.5 pts). R1 τ = 0.9: day 0.856, night 0.731. The best gain over R0 is +0.8 pts R@1 (4 of 466
frames), and the median truth rank (1) and z (6.1 → 6.2–6.3) barely move.

**Decision.** Keep `min_map_overlap: 0.5` and the current scoring. The edges cost at most about
4 of 466 frames (R1 τ = 0.9: help 4, harm 0; no significance test was run), and the rules that
gain more at night (R5, R2-nr) also break 6 frames that R0 gets right.

**Caveat.** The thermal sets exclude `map_edge` frames (`extra_flags` in the dataset profile), so
every frame here has its footprint on valid map. A stricter overlap (R1 τ = 0.9 shows no harm
here) could reject the true placement for a frame near the map border or a no-data wedge, and
such frames are not in the sets: **harm near no-data and the map border is unmeasured.** Re-check
on the organisers' data before changing any threshold.

**Where the code is.** Not in `main`. Tag `archive/nodata-edges` (commit `d02e0a1`):
`geoloc/eval/edges.py` (the rules), `geoloc/eval/edges_replay.py`, `geoloc/viz/edges.py`,
`scripts/diagnose_nodata_edges.py`, `notebooks/07_nodata_edges.ipynb`, `tests/test_edges*.py`,
`tests/test_viz_edges.py`. To use it: `git worktree add ../interiit15.0-nodata archive/nodata-edges`
(about 29 s per frame on the RTX 4060 for all six rules, ~3.7 h for 466 frames). The local
outputs are in `outputs/diagnosis/nodata_edges/` (gitignored).
