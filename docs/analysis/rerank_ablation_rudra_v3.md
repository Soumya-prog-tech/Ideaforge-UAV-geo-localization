# rudra_v3 re-rank ablation: CFOG + MIND, MIND only, CFOG only, neither (2026-12-01)

378 Pokhran dev frames (dataset `pp_dev_main_w1x`), one laptop (RTX 5050, TensorRT), no per-frame deadline, each setup run once.
Every other setting is rudra_v3's. Each remaining score keeps its rudra_v3 weight (MIND 2.0; CFOG 0.5, zero-mean NCC): nothing was refitted.
**Label: fitted on evaluation frames** (f 0.985; rudra_v3 was picked from dev results). The V7 gate is the stand-in 839c17ef, not b438b60c.

| | rudra_v3 (both) | MIND only | CFOG only | neither |
|---|---|---|---|---|
| experiment | `ours_v1_dev` | `abl_mind_only` | `abl_cfog_only` | `abl_none` |
| score | **90.85** | 90.26 | 89.10 | 87.01 |
| change vs both [95 % paired bootstrap] | | -0.58 [-1.27, +0.00] | -1.75 [-3.12, -0.63] | -3.84 [-5.98, -1.83] |
| points / with a perfect gate | 3434 / 3452 | 3412 / 3437 | 3368 / 3390 | 3289 / 3346 |
| answered / wrong | 371 / 0 | 370 / 0 | 364 / 0 | 356 / 0 |
| truth ranked first / in the top 15 | 363 / 370 | 361 / 369 | 342 / 363 | 317 / 354 |
| re-rank time, median s | 0.48 | 0.37 | 0.40 | 0 |
| frame time, median / p95 s | 2.66 / 5.00 | 2.51 / 4.87 | 2.59 / 5.68 | 2.07 / 5.33 |

Score by altitude:

| band | both | MIND only | CFOG only | neither |
|---|---|---|---|---|
| < 300 m | 84.9 | 84.9 | 84.9 | 84.9 |
| 300-1000 m | 96.0 | 95.7 | 96.0 | 95.5 |
| 1000-1500 m | 89.7 | 88.7 | 89.2 | 88.3 |
| 1500-2000 m | 95.4 | 96.6 | 90.9 | 85.1 |
| >= 2000 m (about 30 frames) | 79.3 | 74.7 | 64.0 | 49.3 |

Pairs: neither vs MIND only -3.25 [-5.24, -1.38]; neither vs CFOG only -2.09 [-3.84, -0.42]; CFOG only vs MIND only -1.16 [-2.43, -0.11].

## What it says
- Both help. MIND is the stronger of the two. CFOG's addition to MIND is the least certain (the interval just reaches zero).
- The re-rank matters mainly above 1500 m. Most of each drop remains with a perfect gate, so it is mostly the ranking, not the gate.

## Limits
- "CFOG only" runs CFOG at a weight chosen with MIND beside it; a weight fitted for CFOG alone might do better.
- In the single-score and "neither" runs the gate sees values it does not normally see (in "neither" the re-rank signals are missing).

## How to reproduce
`uv run bench run experiments/<name>.yaml` with `data/high_altitude_kit` = the **378-frame dev kit** (never the 500-frame kit: it holds the locked
test frames). `abl_none` needs this branch's change in `geoloc/coarse/search.py` (high_alt_nms refused to run without a re-rank).
The rows in `results/runs/` say commit 506352d: the runs were made from it plus the `coarse.rerank.cfog_score` change (on main since
5d07ec9), and for `abl_none` also the `search.py` change of this branch. Per-frame tables are not in git.

# Part 2 (2026-12-02): weights, scoring and the DEM

Same 378 dev frames, same laptop (RTX 5050, TensorRT), no per-frame deadline, one run each; every setting not named is rudra_v3's.
**Label: fitted on evaluation frames** (focal 0.985; rudra_v3 was picked from dev results; the stand-in V7 gate 839c17ef).
Columns: CFOG / MIND weight, scoring of CFOG / MIND (NCC = masked zero-mean NCC, cos = masked mean cosine), the GLO-30 DEM in the PnP solves.

| experiment | weights | scoring | DEM | score | change vs rudra_v3 [95 % paired bootstrap] | points / perfect-gate points | answered / wrong |
|---|---|---|---|---|---|---|---|
| `ours_v1_dev` (rudra_v3) | 0.5 / 2.0 | NCC / cos | off | 90.85 | | 3434 / 3452 | 371 / 0 |
| `abl_alpha_1_1` | 1.0 / 1.0 | NCC / cos | off | 91.19 | +0.34 [-0.40, +1.01] | 3447 / 3470 | 371 / 0 |
| `abl_cfog_cos` | 0.5 / 2.0 | cos / cos | off | 90.82 | -0.03 [-0.53, +0.45] | 3433 / 3452 | 372 / 0 |
| `abl_alpha_1_1_zncc_both` | 1.0 / 1.0 | NCC / NCC | off | 91.27 | +0.42 [-0.42, +1.43] | 3450 / 3453 | 373 / 0 |
| `abl_alpha_1_1_dem` | 1.0 / 1.0 | NCC / cos | **on** | 93.33 | **+2.49 [+1.22, +3.81]** | 3528 / 3557 | 370 / 0 |
| `abl_alpha_1_1_zncc_both_dem` | 1.0 / 1.0 | NCC / NCC | **on** | **93.54** | **+2.70 [+1.48, +4.02]** | 3536 / 3539 | 372 / 0 |

Pairs: equal weights + DEM vs without +2.14 [+0.98, +3.39]; NCC-for-both + DEM vs without +2.28 [+0.95, +3.60]; NCC-for-both + DEM vs
equal weights + DEM +0.21 [-0.53, +1.11]; NCC for both vs equal weights (no DEM) +0.08 [-1.01, +1.27].

## What it says
- Weights 1 / 1 and the choice of NCC or cosine for either score are within noise (all intervals contain zero).
- The DEM is the one clear gain: about +2.1 to +2.3 against its no-DEM twin, intervals above zero. Median position error on answered
  frames 8.2 m -> 6.7 m (equal weights) and 8.2 m -> 7.0 m (NCC for both). Retrieval is unchanged (same truth-first count), so the gain is
  in the final position. By altitude the gain is below 2000 m (below 300 m 84.9 -> 87.8 to 88.2, 300-1000 m 96.0 -> 99.2); above 2000 m none.
- The perfect-gate points of the NCC-for-both runs are not above rudra_v3's (3453 vs 3452; DEM: 3539 vs 3557 for equal weights), so their
  higher scores come from the gate answering more frames, not from better positions.

## DEM setup
`geometry.height: dem_agl`, `geometry.dem_scope: pnp` (the DEM only in the PnP solves; code of PR #62, on main since #63, merged into this
branch), `geometry.dem: data/processed/dem/pokhran_dem_utm.tif`: Copernicus GLO-30 N26 + N27 E071 on a 30 m grid in the map CRS, the same
grid `scripts/ops/prepare_dem_pokhran.py` writes (there named `pokhran_glo30_utm.tif`). The take-off height is the metadata column
`alt_takeoff_pt_dem` (191 m on all 378 dev frames). The final evaluation frames need that column (or `geometry.takeoff_height_m`) and the
GLO-30 tiles of the evaluation map. No value was fitted for the DEM; the `pnp` scope was chosen by the team by dev results (PR #62/#63).
The 12 smoke frames first failed because of a missing metadata file in the test copy; the full runs are unaffected.

## Reproduce
Rows of the first three runs say commit 506352d (dirty: plus the `coarse.rerank.cfog_score` change now on main); the DEM rows say 6a73cb5
(main with PR #63), clean. Dev kit with 378 frames only. Per-frame tables are not in git.

## Per altitude: rudra_v4 (= `abl_alpha_1_1_zncc_both_dem`, 93.54)

378 dev frames, one laptop run, 0 wrong. Within 1 sigma counts unanswered frames as misses; the median error is over answered frames.

| altitude | frames | score | with a perfect gate | answered | within 1 sigma | median error |
|---|---|---|---|---|---|---|
| < 300 m | 85 | 87.8 | 87.8 | 85 / 85 | 69 % | 6.7 m |
| 300-1000 m | 150 | 99.2 | 99.2 | 150 / 150 | 98 % | 5.2 m |
| 1000-1500 m | 78 | 91.5 | 91.9 | 75 / 78 | 85 % | 9.9 m |
| 1500-2000 m | 35 | 97.7 | 97.7 | 35 / 35 | 94 % | 11.8 m |
| >= 2000 m | 30 | 82.0 | 82.0 | 27 / 30 | 70 % | 17.9 m |
| all | 378 | 93.54 | 93.62 | 372 / 378 | 86 % | 7.0 m |
