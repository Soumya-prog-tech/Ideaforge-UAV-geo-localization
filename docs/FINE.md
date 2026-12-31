# Fine matching for thermal: verification, re-ranking, refinement (step 4 on Thermal-UAV)

Merged into `main` as PR #27 (built on the gate, PR #25, and the readable results, PR #26). The coarse search gives a
top-K of places; this stage looks at each with pixel-level evidence, may pick another one than the coarse top-1, moves
the answer to the matched position, and feeds the gate with what it saw. Everything is behind config keys; the
defaults reproduce the old behaviour (`rerank: inliers`, `model: homography`, no contrast, one polarity).

## Per candidate (`geoloc/verify/verify.py`, `check_candidate` -> `check_tile`)

1. **Query tile**: the thermal photo warped north-up at `phi1 + the peak's rotation_deg`, at `verify.gsd_m` (0.6 m
   default; `gsd_mode: adaptive` still exists), the camera above the candidate. So its georeference is the candidate.
2. **Map tile**: the query box plus `margin` metres from the prepared map. `verify.map_kind`: `gray` (the prepared
   gray raster) or `rgb` (the colour raster converted to gray). The matchers get gray tiles either way.
3. **Contrast** (`verify.contrast: none | clahe`, `verify.clahe: {clip, tile}`): CLAHE on both tiles; invalid pixels
   are filled with the tile mean for the equalisation and set back to 0.
4. **Polarity** (`verify.polarity: normal | both`): `both` also matches the inverted query tile (255 - gray on the
   valid pixels) and keeps the better result (verified first, then more inliers; ties keep normal). The winner is
   recorded (`v_polarity` per image). It doubles the matcher time.
5. **Match** with `verify.matcher` ([MATCHERS.md](MATCHERS.md)).
6. **Fit** (`verify.model`): `homography` (MAGSAC++), `affine` (MAGSAC++ via `cv2.estimateAffine2D`) or `similarity`
   (the MAGSAC++ affine inliers refitted by least squares to rotation + one scale + shift; OpenCV's similarity
   estimator has no MAGSAC). After step 1 the true transform is nearly a shift, so a similarity needs fewer inliers.
7. **Plausibility** (`verify.plausible`, unchanged): rotation, scale, anisotropy, shear, perspective of the transform.
8. **Refine**: the image-centre pixel (the nadir point; for these nadir frames it is the image-centre ground point)
   through the transform -> UTM. `shift_m` / `shift_sigma` = distance from the coarse peak.

A candidate is **verified** when it is plausible with at least `verify.min_inliers` inliers.

## Which candidate answers (`verify.rerank`, `select_best`)

| rule | answer |
|---|---|
| `coarse` | the coarse top-1, refined only (nothing if it did not verify) |
| `inliers` | the verified candidate with the most inliers (ties: better coarse rank); the old behaviour |
| `margin` | the coarse top-1 unless another verified candidate has >= `rerank_factor` (default 2) x its inliers; an unverified top-1 counts as 0 inliers |

Answer = the refined position of the chosen candidate; if nothing is chosen, the coarse top-1 position. `top_k` sets how
many candidates (coarse rank order) are checked.

**Cascade (`verify.fallback: {matcher: ..., <overrides>}`).** When the matcher verifies none of the candidates, the
fallback matcher checks the same candidates (config: `verify` with the `fallback` keys on top) and its checks are the
result; an image the first matcher verifies never runs the second. Gate group `verify_fallback` (`v_fallback`: 1 when
the fallback ran). A verified answer is right 98-99 % of the time with MINIMA-LoFTR or MINIMA-LightGlue, and the two
agree on 261 of the 262 images both verify, so stopping at the first verified result costs nothing.

## Gate features (`verify_v0`, `geoloc/confidence/features.py`)

The old `verify` group (UAV-VisLoc models depend on its exact columns) is untouched; the new group is `verify_v0`:
`v_verified, v_n_verified, v_n_plausible, v_inliers, v_inlier_ratio, v_ratio_best_second` (best / second-best inlier
ratio over the candidates), `v_inlier_margin, v_reproj_px, v_plausible, v_rotation_deg, v_log_scale, v_shift_sigma`
(shift / sigma), `v_reranked` (the answer is not the coarse top-1), `v_rank` (coarse rank of the chosen candidate),
`v_polarity, v_time_chosen_s`. The experiments train the gate on `[coarse_v0, image, croptta, verify_v0]` (the user
spec calls the first group `coarse`; in code it is `coarse_v0`, see GATE.md). The gate labels are the sigma band of
the **answer** (re-ranked, refined), as for every gate run; out of fold by area as before.

## Running it

`--stages coarse,croptta,verify,confidence,decide` with `confidence.features` containing a gate group makes a *gate run*
(no deployed rule). The coarse and CropTTA stages come from the cache of EXP-009 (same coarse config), the verify stage
is cached per `verify` config + code. Modules: `core,coarse,verify,confidence,breakdowns,latency,memory,gate,croptta,fine`.

## Metrics (module `fine`, `benchmarks/modules/fine.py`)

"Right" = the position earns points (<= 4 sigma). hit@1 within 1 / 8 sigma of the coarse top-1 vs the answer
(`fine_hit1_*`); **rescued** (top-1 not right -> answer right) and **broken** (top-1 right -> answer not); refinement
(median error in m and sigma, share within 1 sigma, before / after, on the images whose chosen candidate had a right
peak); verified rate, precision of verified answers (within 1 sigma), median inliers right / wrong; time per candidate
(median, p90). Scores (gate, answer-all, oracle: the oracle uses the re-ranked answers), AUROC > 8 sigma and the
rejected breakdown come from the core and gate modules; day / night tables are in the report. New readable columns:
`top1_le1s_after_pct, rescued_n, broken_n, verified_rate_pct, time_per_candidate_s` ([legend](../benchmarks/README.md)).

## Experiments

| id | name | what |
|---|---|---|
| EXP-014 | t_fine_splg | SuperPoint+LightGlue, top 5, 0.6 m, similarity, margin re-rank, CLAHE, polarity normal |
| EXP-015 | t_fine_loftr | the same with LoFTR (outdoor) |
| EXP-016 | t_fine_minima_loftr | the same with MINIMA-LoFTR |
| EXP-017..023 | t_fine_k3, _k10, _gsd10, _homography, _rerank_inliers, _rerank_coarse, _polarity_both | one change each from EXP-016 (matcher `minima_loftr`) |
| EXP-030 | t_uasthn | UASTHN instead of a point matcher (section "UASTHN") |
| EXP-031 | t_second_uasthn | EXP-023 + a UASTHN second opinion on the answer (gate signals only) |
| EXP-032 | t_uasthn_loose | EXP-030 with looser UASTHN limits, top 10 |
| EXP-033 | t_xoftr | EXP-023 with MINIMA-XoFTR |
| EXP-034 | t_xoftr_pol_normal | EXP-033 without the polarity hedge (= EXP-016's settings with MINIMA-XoFTR) |
| EXP-035 | t_xoftr_orig | EXP-034 with the original XoFTR weights |

`t_fine_minima_roma` was not created: that matcher is not available ([MATCHERS.md](MATCHERS.md)).
EXP-014..023 and EXP-030 have `baseline_exp: EXP-009`; EXP-031..035 name their closest neighbour.

## Results so far (thermal_quick, 466 images; thermal_dev_every3 not run yet)

Reference, EXP-009 (CropTTA gate, answer = coarse top-1): gate score 62.2 %, answer rate 70.0 %, coarse top-1 within
1 sigma 73.2 %, 4.62 s per image. Rescued / broken as defined above. The paired gain vs EXP-009 has a 95 % CI
(`delta_acc_score_ci_*` in `results_full.csv`); with 466 images the CIs are about 5-10 points wide, so differences of
1-2 points between variants are noise.

| exp | change | gate score | answer rate | answer within 1 sigma | rescued / broken | verified | s per image | s per candidate |
|---|---|---|---|---|---|---|---|---|
| 014 | SuperPoint+LightGlue | 63.3 % | 70.6 % | 73.6 % | 2 / 0 | 16.3 % | 4.96 | 0.07 |
| 015 | LoFTR | 67.6 % | 72.8 % | 76.2 % | 12 / 1 | 45.3 % | 5.59 | 0.18 |
| **016** | **MINIMA-LoFTR** | **70.7 %** | 76.4 % | 77.5 % | 21 / 2 | 66.5 % | 5.57 | 0.18 |
| 017 | top 3 | 70.0 % | 75.8 % | 76.2 % | 15 / 2 | 65.0 % | 5.19 | 0.18 |
| 018 | top 10 | 71.8 % | 77.5 % | 78.1 % | 23 / 2 | 67.6 % | 6.56 | 0.18 |
| 019 | 1.0 m/px | 70.9 % | 75.1 % | 78.1 % | 19 / 0 | 60.9 % | 5.03 | 0.08 |
| 020 | homography | 68.7 % | 74.5 % | 75.8 % | 12 / 0 | 45.3 % | 5.56 | 0.18 |
| 021 | rerank inliers | 71.2 % | 77.0 % | 77.5 % | 21 / 2 | 66.5 % | 5.57 | 0.17 |
| 022 | rerank coarse (refine only) | 69.4 % | 73.4 % | 74.0 % | 2 / 0 | 61.2 % | 5.57 | 0.18 |
| 023 | polarity both | **72.8 %** | 77.2 % | 77.7 % | 23 / 1 | 68.5 % | 6.44 | 0.33 |

What it shows (provisional, one small set):
- The matcher matters most: SuperPoint+LightGlue verifies 16 % of the thermal images, LoFTR 45 %, MINIMA-LoFTR 66 %.
- Precision is high everywhere: 97-100 % of the verified answers are within 1 sigma.
- Refinement alone (EXP-022) moves the answer within 1 sigma only from 73.2 % to 74.0 %, but the gate score is already
  69.4 % there. About 7 of the 8.5 points gained by EXP-016 over EXP-009 come with the fine-matching features in the
  gate, not with changing the answer. Re-ranking adds about 1.3 gate points and lifts answer-everything from 29.0 %
  to 39.9 %. No ablation of the `verify_v0` features has been run, so this is an inference.
- Candidates beyond rank 5, polarity hedging, and the full homography are within noise of EXP-016 or worse; 1.0 m/px
  keeps the score at about half the matcher time per candidate (EXP-019).
- Time: fine matching adds 0.3-1.0 s per image on the RTX 4060 (median per image 5.0-6.6 s against 4.62 s).

### EXP-030..036 (RTX 5050 laptop; EXP-023 re-run there as the paired reference: 73.1 %, median 4.95 s per image)

| exp | change | gate score | paired delta (95 % CI) | answered / wrong (> 8 sigma) | rescued / broken | verified | s per image |
|---|---|---|---|---|---|---|---|
| 023 | MINIMA-LoFTR, polarity both (re-run) | **73.1 %** | reference | 364 / 6 | 20 / 0 | 68 % | 4.95 |
| 030 | UASTHN | 67.9 % | -5.1 (-9.5 ... -0.5) | 345 / 8 | 8 / 2 | 35 % | 4.40 |
| 031 | 023 + UASTHN second opinion | 73.4 % | +0.3 (-2.3 ... +3.0) | 359 / 4 | 20 / 0 | 68 % | 5.13 |
| 032 | UASTHN, loose limits, top 10 | 60.3 % | -7.7 vs 030 (-11.2 ... -4.4) | 331 / 14 | – | 57 % | 6.58 |
| 033 | MINIMA-XoFTR, polarity both | 66.1 % | -6.9 (-10.4 ... -3.9) | 347 / 11 | 10 / 1 | 33 % | 4.36 |
| 034 | MINIMA-XoFTR, polarity normal | 65.5 % | -7.6 (-11.6 ... -3.9) | 345 / 11 | 8 / 1 | 30 % | 3.51 |
| **035** | **original XoFTR, polarity normal** | **72.7 %** | -0.4 (-5.0 ... +4.6) | 359 / 5 | 20 / 2 | 57 % | **3.62** |
| 036 | original XoFTR, polarity both | 70.7 % | -1.9 vs 035 (-4.6 ... +0.6) | 361 / 9 | 21 / 2 | 59 % | 4.56 |

- The original XoFTR weights (EXP-035, no MINIMA training) tie MINIMA-LoFTR with the polarity hedge and are about
  1.3 s per image faster; MINIMA's XoFTR checkpoint (EXP-033/034) is 7 points worse than the original. MINIMA's
  training helped LoFTR (EXP-015 -> 016: +3.1) but hurt XoFTR; MINIMA publishes no XoFTR training recipe.
- Neither UASTHN nor MINIMA-XoFTR beats MINIMA-LoFTR. Both verify about half as many answers, so they rescue half as many
  wrong coarse top-1s and give the gate weaker evidence.
- MINIMA-XoFTR is not just sparser but less consistent on these tiles: on the candidates within 8 sigma of the truth
  its median inlier count is 8 (MINIMA-LoFTR: 42, original XoFTR: 39), and inliers separate right from wrong
  candidates with AUROC 0.76 (0.95, original XoFTR 0.84). The weakness is in that checkpoint, not the architecture.
- The polarity hedge does not help XoFTR, original (EXP-036 vs 035: -1.9, more wrong answers) or MINIMA (EXP-033 vs 034: -0.6, CI -3.0 ... +1.7); its fine stage then takes
  0.19 s per candidate (MINIMA-LoFTR with the hedge 0.49 s).
- The UASTHN second opinion separates right from wrong cleanly (median 2.7 m vs 20.7 m from the answer) but adds
  little to MINIMA's inliers: 2 fewer wrong answers, a tie in score.

### EXP-055: matcher cascade (RTX 5050, on EXP-041's coarse polarity hedge)

| exp | fine stage | gate score | verified | answered / wrong | median / p90 s per image |
|---|---|---|---|---|---|
| 041 | MINIMA-LoFTR | 74.3 % | 69.7 % | 369 / 6 | 4.63 / 5.08 |
| 050 | MINIMA-LightGlue (2048 kp) | 72.8 % | 60.7 % | 364 / 9 | 3.33 / 3.64 |
| **055** | **MINIMA-LightGlue, MINIMA-LoFTR fallback** | **76.7 %** | **74.2 %** | 375 / 5 | **3.78** / 5.90 |

Paired vs EXP-041 +2.4 (CI -0.1 ... +5.2), vs EXP-050 +3.9 (CI +0.8 ... +7.3). LoFTR runs on 39 % of the images.

## UASTHN (`verify.matcher: uasthn`, `geoloc/verify/uasthn.py`; experiment EXP-030)

UASTHN (Xiao & Loianno, ICRA 2025) is a deep homography network for UAV thermal -> satellite alignment with an
uncertainty from CropTTA (the spread of its answer over shifted crops of the thermal image). It replaces matching +
MAGSAC++ for each candidate; normalisation (step 1), the plausibility checks, the refinement and the gate are shared.

Per candidate:
1. The photo is normalised north-up at the tile GSD (`verify.gsd_m`; 0.6 m in EXP-030, as EXP-016: a ~150 m square is then ~250 px, close to the 256 px input) with the candidate's rotation
   and centred on the candidate, as for the matchers.
2. **Thermal crop**: the largest all-valid square centred on the image-centre point, resized to 256 px (side s,
   about 110-150 m on Thermal-UAV at 300 m AGL; skipped below `min_side_m`).
3. **Map crop**: `window_factor` x s (3, the published model's 1536 / 512) centred on the candidate, read at
   3 s / 1536 m/px from the **rgb** map (the model was trained on RGB satellite). No-data is filled with the mean
   colour; below `min_map_valid` valid (0.9) the candidate is skipped.
4. UASTHN (two-stage, 6 + 6 iterations) with CropTTA (`crops` 5, grid shifts of `shift_px` 32 at 256 px) -> the four
   corners and their std. The corners define a transform query metres -> map metres, checked with
   `verify.plausible` and used to move the image centre (the refined answer). `std_m` = mean corner std in metres.
5. **Verified** = plausible and `std_m <= max_std_m` (8 m, about 1 sigma at 300 m). Re-rank `std`: the verified
   candidate with the smallest std; `coarse`: refine the top-1 only.

Gate group `verify_uasthn`: `v_verified, v_n_verified, v_n_plausible, v_plausible, v_std_sigma, v_std_2nd_sigma`
(the smallest std among the other candidates), `v_std_ratio, v_rotation_deg, v_log_scale, v_anisotropy,
v_perspective, v_shift_sigma, v_reranked, v_rank, v_polarity, v_side_m`. The std signals exist only for uasthn runs,
so the signals of the point-matcher runs are unchanged.

Known gaps against the training data (zero-shot, no fine-tuning): Boson night LWIR at ~2 m/px over desert and farms vs
DJI M4T day and night at ~0.5 m/px over Changsha; the thermal footprint here (~150 m) is far smaller than the
training crops (512 m), so at 0.6 m/px the thermal input has about 3x finer detail than in training (512 m at 256 px = 2 m/px). Its settings live in
`UasthnRegressor.DEFAULTS` and the experiment YAML, not in `configs/default.yaml`, so the verify cache keys of the
other experiments do not change.

## Cache note

`benchmarks/stages.py` is hashed into the coarse, croptta and imgfeat cache keys (`benchmarks/cache.py`, `_SHARED`):
editing it, even adding a table column, invalidates the cached coarse search. Keep fine-matching changes out of the
hashed files (`geoloc/coarse`, `geoloc/pipeline.py`, `geoloc/geometry`, `benchmarks/stages.py`, ...).

## Commands (GPU)

```bash
# the matcher comparison on the small set
for E in EXP-014 EXP-015 EXP-016; do
  uv run python scripts/benchmark.py --exp $E --set thermal_quick \
    --stages coarse,croptta,verify,confidence,decide \
    --modules core,coarse,verify,confidence,breakdowns,latency,memory,gate,croptta,fine
done
# the variants (EXP-017 .. EXP-023) the same way, then the paired comparisons
for E in EXP-014 EXP-015 EXP-016 EXP-017 EXP-018 EXP-019 EXP-020 EXP-021 EXP-022 EXP-023; do
  uv run python scripts/compare_runs.py EXP-009 $E --dataset thermal_uav --set thermal_quick
done
uv run python -m benchmarks.summary          # the readable table and its checks (also done after every run)
# next: the best variants on the full dev set, compared with EXP-009 and with each other
for E in EXP-016 EXP-023; do
  uv run python scripts/benchmark.py --exp $E --set thermal_dev_every3 \
    --stages coarse,croptta,verify,confidence,decide \
    --modules core,coarse,verify,confidence,breakdowns,latency,memory,gate,croptta,fine
done
```
