# Why `configs/serve/r3.yaml` is what it is

The shipped pipeline's config was reached in steps. Each step was an experiment of the old benchmark (removed in the benchmark refactor,
phase 2; the full text of those experiment notes and their result tables is in git history, tag `pre-bench-refactor`, under
`docs/experiments/`). This note keeps only the reasons behind the choices that are still visible in `r3.yaml`. The score of the
shipped system is measured with `bench/` (docs/BENCHMARK.md), not with the numbers quoted here.

## 1. Where it started: the ideaforge baseline (EXP-060)
The first run on the ideaforge d1 frames used a pipeline built for Thermal-UAV (a coarse polarity hedge, then a MINIMA-LightGlue /
MINIMA-LoFTR cascade, and the confidence gate). It scored **37.7 %** on the 377 tuning frames, against 76.7 % on Thermal-UAV: the d1 frames are
3-12x coarser in GSD, 16x smaller and tilted. Coarse recall at 100 m was 67.4 %, only 35.5 % of the frames verified, and every verified
answer was within 100 m: verification, not the search, was the weak part. The data side was new there (lens distortion removed, 16-bit frames
stretched to 8 bit, tilt rectified to a straight-down view with the answer anchored below the drone, `geoloc.normalize`); `docs/IDEAFORGE.md`.
This run is the baseline all later variants were measured against.

## 2. Matcher: the fine-tuned XoFTR (the "F4" settings)
`verify.matcher: xoftr` with the fine-tuned checkpoint (`xoftr_ft_visloc_step4000`, Hugging Face `MAOW-ir/xoftr-ft-visloc-synthetic`,
sha256 starting `a6e03b10`), top 10 candidates, 1.2 m/px verification GSD, no fallback matcher, `verify.contrast: clahe`,
`verify.polarity` both (serve: adaptive, see below), `rerank margin`, `min_inliers 15`.
CLAHE is applied to the **fine stage only** (`verify.frame_method: clahe`). Switching the dataset's `images.method` to clahe changed the
coarse query canvases too, and the data hash with them, so it was kept out of the coarse stage on purpose.

## 3. Coarse query: the 384-d token transform and CORAL (the "Q4" settings)
`coarse.query.stats: nce_place_384+coral_frame`, `transform_fold: all`, `coral_shrink: 0.1`. A learned affine map acts on the raw 384-d
DINOv2 tokens before the map's PCA (`nce_place_384`), then the frame is self-centred and CORAL-aligned to the map's statistics with a
shrink of 0.1 (0.1 is the tuned value; the code default of 0.5 is not). Among the variants compared (none, CORAL only, the transform only,
M1, the transform + CORAL, an ensemble), the transform + CORAL was the one kept. At shrink 1 CORAL equals M1, so the combination at shrink 1
equals the transform alone (unit test). The shipped Tungsten is now the pan-map fit `nce_place_384_pan_l2_mix_gray_s0`
(`models/query_transform/provenance.json`), seed 0 of the chosen variant.

## 4. CFOG re-rank of the DINOv2 peaks (`coarse.cfog`)
DINOv2 proposes K = 50 peaks; each is re-scored with CFOG (a structure descriptor, 9 orientations, sigma 0.8) against the gray prepared map
at cell/2, and fused as `z_dino + alpha * z_cfog` with `alpha = 2.0`, each term z-scored over the frame's 50 candidates
(`geoloc.coarse.cfog_rerank`). The pair (GSD divisor, alpha) was chosen out of fold by `region_group` (10 groups): every fold picked cell/2 and
alpha 2.0, the optimum is broad (alpha 1.5-3). On the pan-B dev frames, top-1 within 8 sigma went from 73.2 % to 82.2 % and top-10 from 85.9 % to
91.0 %; 36 frames were rescued and 2 broken. The pool of 50 holds a candidate within 8 sigma for 92.8 % of the frames (the ceiling for the
re-rank). It costs about 0.3 s per frame at one GSD (three GSDs: 2.4 s, not worth it). The vegetation / NIR-polarity explanation did not hold:
the rescued frames are less green than average; CFOG rescues by structure.

## 5. Map preprocessing for the pan map (`preprocess`)
`stretch_percentiles [2, 98]` per scene on the valid pixels. One global stretch pair (2-98 % of the valid histogram) is already per-strip for the
single-strip pan map. Nothing was added for anti-aliasing: the map side reads with GDAL `average` and the query side shrinks with `cv2.INTER_AREA`, both area filters.

## 6. Serve-only changes made when the benchmark config became `r3.yaml`
Listed in the header of `configs/serve/r3.yaml`: `coarse.search.region: prior_disc` (the benchmark searched the whole of a 27.5 km2 map; a
100 km map needs the 5 km prior), TensorRT engines (`verify.engine: trt_fp32`, `features.engine: trt`), `verify.early_exit_inliers: 40`
(a user decision of 2026-11-09: the sweep over 30 / 50 / 80 found 30 the smallest N within 0.3 points of "off", and 40 lies between its 30 and 50
results), `verify.polarity: adaptive` (the first polarity is the one the coarse search found; the second is matched only when the first did not verify).

## Where the numbers are now
`bench run experiments/final.yaml --frames all` is the benchmark. Its first row is `results/runs/20261123-1138-soumya_jhunjhunwala-final-dd6fc0.csv`.
