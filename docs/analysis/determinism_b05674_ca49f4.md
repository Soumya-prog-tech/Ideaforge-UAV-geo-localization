# Run-to-run differences: b05674 vs ca49f4 "none" (same settings)

`scripts/analysis/determinism_audit.py --a b05674 --b ca49f4` (b = the precision chain's first solve, sig_v_prec_raw_*; the chain changes no
gate input). Per-frame table: /media/soumya/Windows-SSD/geoloc/precision_ca49f4/determinism_b05674_ca49f4.csv.

500 frames: 4013 (b05674) vs 4058 (ca49f4 none), +45. 449 frames differ in position, answer or points; 21 change points (gross 117, net +45).

| first divergence | frames | change points | net points |
|---|---|---|---|
| verify: a candidate's inlier count differs (XoFTR output differs) | 358 | 17 | +38 |
| position only: same candidates and counts, the position moves (median 0.12 m, max 6.6 m) | 89 | 2 | +7 |
| time: hard timeout in one run only (c9f133b2 in b05674, e12e8493 in ca49f4; 8.1 s / 2.8 s in the other run) | 2 | 2 | 0 |
| coarse (DINO list, CFOG/MIND order, s1, s2, z) | 0 | 0 | 0 |

Of the 21: 10 gate flips (answered vs not), 11 band changes with both answered. In the verify group, the |error change| has median 0.12 m,
p90 2.6 m.

Causes:
- **TensorRT engine builds.** Both runs build all four engines (DINOv2, XoFTR backbone / coarse / fine) at start-up into /tmp/trt with
  `timing cache: none`; a build times kernel tactics, so two builds can choose different fp16 kernels. The coarse stage matched exactly on
  498 / 498 frames without a timeout; every other difference starts in XoFTR (verify + position groups: 447 frames).
- **Hard timeouts.** One per run, on different frames, both with cands=0 (stalled before verification; the stage is not in the trace).
- **Soft budget:** fired on 0 frames in either run. **Early exit** (>= 40 inliers, not time): 457 frames in both runs; it differs only when the
  inlier count differs (e.g. bef8cd30: 35 vs 42).
- **MAGSAC++:** cv2.estimateAffine2D(USAC_MAGSAC), 300 matches, 50 % outliers: identical output under cv2.setRNGSeed 0, 1, 12345 and after
  a prior call; serve reseeds every image anyway (geoloc/serve/determinism.py). Not a source.
- **cuDNN / cuBLAS:** deterministic settings are on in both runs (logged). PyTorch fallback calls (shapes outside the TensorRT profile): 14
  frames in each run.

Proposal (evaluation runs):
1. Prebuilt engines: copy one run's /tmp/trt/*.plan into `<models>/engines/` (supported: geoloc/serve/engine.py looks there first, by a key
   of ONNX, TensorRT version, GPU, precision, profile). Same engines -> no build differences. Cost: none at run time; start-up about 1 min
   shorter (no builds). ca49f4's plans are saved at /media/soumya/Windows-SSD/geoloc/engines_ca49f4. Alternative: timing caches
   (`<models>/trt_timing.cache`, `trt_timing_xoftr.cache`, docs/FREEZE.md section 5).
2. Check: `bench run --smoke` twice with the prebuilt engines, then determinism_audit --b-stage run: expected 0 differing frames (not run).
3. Hard timeout: a stall is not reproducible either way; for evaluation, a work-based budget (top_k only, no wall-clock alarm) with the time
   reported separately would remove it (2 frames here, net 0). Cost: a stalled frame runs to completion.
4. Seeds: nothing to add (reseed per image already; MAGSAC deterministic).
