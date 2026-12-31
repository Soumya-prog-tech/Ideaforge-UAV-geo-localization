# Geometry self-test (read-only)

Date 2026-11-26. Branches `analysis/geometry-selftest` (from `exp/t8k-w8b-gate2`; read-only) and `fix/pnp-centre-ippe` (section 4 and the
corrected part 1), which adds two pipeline changes: `fine.pnp.principal_point` (default `legacy` = the behaviour before, kept) and
`_ippe_starts` never raises. Facts only; n beside every number, † = n < 10.

Summary:
- **Part 1.** In the pixel convention the serve path hands PnP, the pure-geometry solve is exact (n = 192 per camera); a 0.5° prior attitude
  error is removed. The 0.5 px offset reported in the first version (812f279) was the test's own convention.
- **Part 2.** On 500 synthetic Pokhran-3 frames (exact metadata) the tilt slope k is −0.0028 ± 0.0016 (n = 473) and dh_frac +0.001 per
  altitude bin; on the real d975c3 they are −0.0422 ± 0.0045 (n = 464) and +0.019 to +0.070. The Mumbai set was not run.
- **Part 3.** The Pokhran-3 and Mumbai renderers share our camera conventions (corners, mount, grid convergence).
- **Section 4.** Pixel-convention trace: `legacy` is the consistent principal point; the IPPE crash is fixed.

Scripts:
- `scripts/analysis/geometry_selftest.py`: part 1, the pure-geometry sweep (also the core of `tests/test_geometry_selftest.py`).
- `scripts/analysis/make_geometry_syn_kits.py`: part 2, frame selection and the kits.
- `scripts/analysis/geometry_synthetic.py`: part 2, the analysis of the runs.
- `scripts/analysis/renderer_conventions.py`: part 3, the renderer's conventions.

The tables between `<!-- partN:start/end -->` are written by those scripts.

## Commands

Part 1 and part 3 run in seconds, without images or a GPU:
```
PYTHONPATH= .venv/bin/python scripts/analysis/geometry_selftest.py --doc docs/analysis/geometry_selftest.md
PYTHONPATH= .venv/bin/python -m pytest -q tests/test_geometry_selftest.py
PYTHONPATH= .venv/bin/python scripts/analysis/renderer_conventions.py --doc docs/analysis/geometry_selftest.md
```
Part 2 has to be run by hand: downloads, a GPU preprocess and two bench runs.
```
# 1. kits: downloads all 20 shards of each set to /media/soumya/Windows-SSD/geoloc/hf_shards (about 3.4 + 4.1 GB), writes data/syn_*_kit
PYTHONPATH= .venv/bin/python scripts/analysis/make_geometry_syn_kits.py build
# 2. the d1 Cartosat scenes with the t8k_w8b levels (8, 16, 32, 64 m) and overviews [2, 4, 8, 16]: the frozen d1 preprocess has 8 and 16 m only.
#    data/d1_high_run = map/scene_{a,b}.tif -> data/reference-2/26823492{1,31}/BAND.tif, models -> the restored mid-term models,
#    code/config.yaml = `bench config experiments/geom_syn_mumbai_z19.yaml` (identical to that of experiments/t8k_w8b.yaml), preprocess -> the SSD
CUDA_VISIBLE_DEVICES=0 UAVLOC_DATA=$PWD/data/d1_high_run .venv/bin/python -m geoloc.preprocess.run 2>&1 | tee logs/d1_high_preprocess.log
# 3. the runs (pipeline = experiments/t8k_w8b.yaml unchanged; dataset files configs/datasets/syn_pokhran3.yaml, syn_mumbai_z19.yaml)
uv run bench run experiments/geom_syn_pokhran3.yaml --check && uv run bench run experiments/geom_syn_pokhran3.yaml
# 4. the analysis (as written here: the Pokhran-3 run 3b2da4 against d975c3; the Mumbai run was stopped and not restarted)
PYTHONPATH= .venv/bin/python scripts/analysis/geometry_synthetic.py --run real=d975c3 --run pokhran3=3b2da4 --doc docs/analysis/geometry_selftest.md
```
The Mumbai run needs an experiment file `experiments/geom_syn_mumbai_z19.yaml` (the same changes as `geom_syn_pokhran3.yaml`, dataset
`syn_mumbai_z19`); it is not committed, because an experiment without a results row fails the bench CI check.

## 1. Pure geometry self-test (no images)

What is emulated:
- **Truth.** True pose from `rotation_world_to_camera_official` (mount Rz(−90)), in the UTM grid with grid convergence γ at the truth. The cameras sit at 27.06 N 71.48 E (Pokhran, EPSG:32642) and 19.124 N 73.084 E (d1, EPSG:32643).
- **Points.** A 15 × 15 grid of z = 0 points filling the frame, 8 px inset, is projected to distorted pixels with `cv2.projectPoints`.
- **Undistortion.** The pixels are moved into the prepared frame as `geoloc.serve.locator.frames` makes it: `cv2.undistort(raw, K, dist, None, K_new)`, with K_new from `row.lens_model` (f = (fx + fy)/2, principal point (w−1)/2, (h−1)/2). A raw pixel p therefore sits at `undistortPointsIter(p, K, dist, P=K_new)`, solved to 1e−14, in OpenCV's pixel-centre convention.
- **Pixel convention handed to PnP.** `corner`: + 0.5, the corner-origin convention in which the serve path hands the inlier pixels to PnP (section 4 traces it). `centre`: OpenCV's convention as is; this is what the first version of this test (812f279) handed PnP.
- **PnP.** K, R0 and C0 come from `geoloc.normalize.camera_pose`, given `row.meta_series` and `row.camera_cfg` + `with_geometry`, and K goes through `pnp_intrinsics` (`fine.pnp.principal_point` legacy | prepared), as in `apply_pnp`. Then `solve_pnp` runs with the shipped defaults, the anchor at the truth + (20, −15) m, and lat_sc = the truth.
- **Not modelled.** The verify warp (which `correspondences` inverts exactly), matching noise and terrain.

<!-- notes:part1 -->
**Findings** (corrected on fix/pnp-centre-ippe; the first version of these notes, 812f279, read the 0.5 px as a pipeline mismatch)
- **The serve path is exact.** With the pixels in the convention the serve path hands PnP (corner-origin) and `legacy` (w/2, h/2), every case is exact: max |error| 0.0000 m, dh_frac 0.000000, residual attitude 0.00000° (n = 192 per camera; table 1a).
- **`prepared` is exact only for OpenCV pixel-centre pixels.** `centre` + `prepared` is exact too (n = 192 per camera). The two mismatched pairs (`corner` + `prepared`, `centre` + `legacy`) are off by h·0.5·√2/f: max 6.99 m (Pokhran) and 7.06 m (d1) at 2000 m, |dh_frac| ≤ 0.0022 (n = 192 per camera and pair).
- **What 812f279 measured.** Its sweep handed PnP OpenCV pixel-centre pixels with the served K, i.e. `centre` + `legacy`: the 0.5 px was the test's own convention, not the pipeline's. Section 4 traces the serve chain step by step.
- **A 0.5° prior error is absorbed.** In the serve convention, an error of +0.5° in the prior roll, pitch or yaw leaves |error| ≤ 0.007 m and a residual attitude ≤ 0.0002° (n = 48 per camera, angle and altitude; table 1c). Uncorrected, h·tan 0.5° would be 1.3–17.5 m.
- **IPPE.** On exact planar points, `cv2.solvePnPGeneric(IPPE)`'s second solution can be non-finite; before fix/pnp-centre-ippe, `Rotation.from_matrix` in `_ippe_starts` then raised `LinAlgError` (it caught only `cv2.error`): 20 of 3072 cases in 812f279's sweep, all d1, nadir, yaw 90°. `_ippe_starts` now drops any start that raises or is not finite; in this sweep 32 of 6144 cases had a non-finite IPPE solution, all solved with status ok (line under 1c). The 20 cases of 812f279 are a regression test (`tests/test_geometry_selftest.py::test_ippe_nonfinite_cases_solve`; all 20 raise with the old `_ippe_starts`). None of the 24 run logs in `outputs/runs/` before the fix contains `LinAlgError` or `SVD did not converge`; nor does 3b2da4's.
<!-- /notes:part1 -->

<!-- part1:start -->
Cases per camera and setting: 4 altitudes × 16 attitudes (nadir, roll only 5–25°, pitch only 5–25°, both 5–25°) × 3 yaws = 192; 15×15 = 225 points each. Tilt = the angle of the optical axis from nadir (roll and pitch both 25° → 34.4°). Max round-trip of the grid (distorted pixel → ray → ground → cv2.projectPoints) 1.19e-07 px (n=6144).

**1a. Exact pixels, metadata attitude exact: pixel convention handed to PnP × `fine.pnp.principal_point`** (corner = the serve path's convention; error = PnP camera centre − true camera centre)

| pixels | principal_point | camera | n | status ok | max abs error (m) | max abs error at 2000 m (m) | median dh_frac | max abs dh_frac | max residual attitude (°) |
|---|---|---|---|---|---|---|---|---|---|
| corner | legacy | d1 | 192 | 192 | 0.0000 | 0.0000 | +0.000000 | 0.000000 | 0.00000 |
| corner | legacy | pokhran | 192 | 192 | 0.0000 | 0.0000 | +0.000000 | 0.000000 | 0.00000 |
| corner | prepared | d1 | 192 | 192 | 7.0626 | 7.0626 | -0.001013 | 0.002161 | 0.07585 |
| corner | prepared | pokhran | 192 | 192 | 6.9888 | 6.9888 | -0.000982 | 0.002094 | 0.07538 |
| centre | legacy | d1 | 192 | 192 | 7.0626 | 7.0626 | +0.001018 | 0.002173 | 0.07598 |
| centre | legacy | pokhran | 192 | 192 | 6.9888 | 6.9888 | +0.000988 | 0.002106 | 0.07553 |
| centre | prepared | d1 | 192 | 192 | 0.0000 | 0.0000 | +0.000000 | 0.000000 | 0.00000 |
| centre | prepared | pokhran | 192 | 192 | 0.0000 | 0.0000 | +0.000000 | 0.000000 | 0.00000 |

**1a. Serve convention (corner pixels, legacy): per altitude**

| camera | alt | n | status ok | mean de (m) | mean dn (m) | max abs error (m) | median dh_frac | max abs dh_frac | max rmse (px) |
|---|---|---|---|---|---|---|---|---|---|
| d1 | 150.0 | 48 | 48 | +0.000 | -0.000 | +0.000 | +0.00000 | +0.00000 | +0.0000 |
| d1 | 500.0 | 48 | 48 | -0.000 | +0.000 | +0.000 | +0.00000 | +0.00000 | +0.0000 |
| d1 | 1000.0 | 48 | 48 | +0.000 | +0.000 | +0.000 | +0.00000 | +0.00000 | +0.0000 |
| d1 | 2000.0 | 48 | 48 | +0.000 | +0.000 | +0.000 | +0.00000 | +0.00000 | +0.0000 |
| pokhran | 150.0 | 48 | 48 | -0.000 | +0.000 | +0.000 | +0.00000 | +0.00000 | +0.0000 |
| pokhran | 500.0 | 48 | 48 | +0.000 | -0.000 | +0.000 | +0.00000 | +0.00000 | +0.0000 |
| pokhran | 1000.0 | 48 | 48 | -0.000 | +0.000 | +0.000 | +0.00000 | +0.00000 | +0.0000 |
| pokhran | 2000.0 | 48 | 48 | +0.000 | +0.000 | +0.000 | +0.00000 | +0.00000 | +0.0000 |

**1a. Serve convention (corner pixels, legacy): per tilt bin**

| camera | tilt bin | n | status ok | mean de (m) | mean dn (m) | max abs error (m) | median dh_frac | max abs dh_frac | max rmse (px) |
|---|---|---|---|---|---|---|---|---|---|
| d1 | 0 | 12 | 12 | -0.000 | +0.000 | +0.000 | -0.00000 | +0.00000 | +0.0000 |
| d1 | 10 | 24 | 24 | -0.000 | +0.000 | +0.000 | +0.00000 | +0.00000 | +0.0000 |
| d1 | 15 | 36 | 36 | -0.000 | -0.000 | +0.000 | +0.00000 | +0.00000 | +0.0000 |
| d1 | 20 | 36 | 36 | +0.000 | -0.000 | +0.000 | +0.00000 | +0.00000 | +0.0000 |
| d1 | 25 | 24 | 24 | -0.000 | +0.000 | +0.000 | -0.00000 | +0.00000 | +0.0000 |
| d1 | 5 | 36 | 36 | +0.000 | -0.000 | +0.000 | +0.00000 | +0.00000 | +0.0000 |
| d1 | >27.5 | 24 | 24 | -0.000 | +0.000 | +0.000 | +0.00000 | +0.00000 | +0.0000 |
| pokhran | 0 | 12 | 12 | -0.000 | +0.000 | +0.000 | -0.00000 | +0.00000 | +0.0000 |
| pokhran | 10 | 24 | 24 | -0.000 | -0.000 | +0.000 | +0.00000 | +0.00000 | +0.0000 |
| pokhran | 15 | 36 | 36 | -0.000 | -0.000 | +0.000 | -0.00000 | +0.00000 | +0.0000 |
| pokhran | 20 | 36 | 36 | -0.000 | +0.000 | +0.000 | +0.00000 | +0.00000 | +0.0000 |
| pokhran | 25 | 24 | 24 | -0.000 | -0.000 | +0.000 | +0.00000 | +0.00000 | +0.0000 |
| pokhran | 5 | 36 | 36 | +0.000 | +0.000 | +0.000 | +0.00000 | +0.00000 | +0.0000 |
| pokhran | >27.5 | 24 | 24 | +0.000 | -0.000 | +0.000 | +0.00000 | +0.00000 | +0.0000 |

**1b. Mismatched (corner pixels, prepared): per altitude**

| camera | alt | n | status ok | mean de (m) | mean dn (m) | max abs error (m) | median dh_frac | max abs dh_frac | max rmse (px) |
|---|---|---|---|---|---|---|---|---|---|
| d1 | 150.0 | 48 | 48 | -0.061 | -0.076 | +0.530 | -0.00101 | +0.00216 | +0.1147 |
| d1 | 500.0 | 48 | 48 | -0.204 | -0.252 | +1.766 | -0.00101 | +0.00216 | +0.1147 |
| d1 | 1000.0 | 48 | 48 | -0.408 | -0.504 | +3.531 | -0.00101 | +0.00216 | +0.1147 |
| d1 | 2000.0 | 48 | 48 | -0.815 | -1.007 | +7.063 | -0.00101 | +0.00216 | +0.1147 |
| pokhran | 150.0 | 48 | 48 | -0.059 | -0.075 | +0.524 | -0.00098 | +0.00209 | +0.1121 |
| pokhran | 500.0 | 48 | 48 | -0.197 | -0.251 | +1.747 | -0.00098 | +0.00209 | +0.1121 |
| pokhran | 1000.0 | 48 | 48 | -0.395 | -0.503 | +3.494 | -0.00098 | +0.00209 | +0.1121 |
| pokhran | 2000.0 | 48 | 48 | -0.790 | -1.005 | +6.989 | -0.00098 | +0.00209 | +0.1121 |

Fit error · u = a + k · D (all tilted cases, metres)

| camera | n | k ± SE | a (m) ± SE | R² |
|---|---|---|---|---|
| d1 | 180 | -0.002900 ± 0.000364 | -1.1855 ± 0.1491 | +0.263 |
| pokhran | 180 | -0.002878 ± 0.000358 | -1.1643 ± 0.1466 | +0.267 |

**1b. Mismatched (centre pixels, legacy): per altitude**

| camera | alt | n | status ok | mean de (m) | mean dn (m) | max abs error (m) | median dh_frac | max abs dh_frac | max rmse (px) |
|---|---|---|---|---|---|---|---|---|---|
| d1 | 150.0 | 48 | 48 | +0.061 | +0.076 | +0.530 | +0.00102 | +0.00217 | +0.1148 |
| d1 | 500.0 | 48 | 48 | +0.204 | +0.252 | +1.766 | +0.00102 | +0.00217 | +0.1148 |
| d1 | 1000.0 | 48 | 48 | +0.408 | +0.504 | +3.531 | +0.00102 | +0.00217 | +0.1148 |
| d1 | 2000.0 | 48 | 48 | +0.816 | +1.008 | +7.063 | +0.00102 | +0.00217 | +0.1148 |
| pokhran | 150.0 | 48 | 48 | +0.059 | +0.075 | +0.524 | +0.00099 | +0.00211 | +0.1122 |
| pokhran | 500.0 | 48 | 48 | +0.198 | +0.251 | +1.747 | +0.00099 | +0.00211 | +0.1122 |
| pokhran | 1000.0 | 48 | 48 | +0.395 | +0.503 | +3.494 | +0.00099 | +0.00211 | +0.1122 |
| pokhran | 2000.0 | 48 | 48 | +0.791 | +1.006 | +6.989 | +0.00099 | +0.00211 | +0.1122 |

Fit error · u = a + k · D (all tilted cases, metres)

| camera | n | k ± SE | a (m) ± SE | R² |
|---|---|---|---|---|
| d1 | 180 | +0.002899 ± 0.000364 | +1.1879 ± 0.1494 | +0.262 |
| pokhran | 180 | +0.002875 ± 0.000358 | +1.1667 ± 0.1469 | +0.266 |

**1c. Prior attitude off by +0.5° (one angle at a time), exact pixels, serve convention (corner, legacy)** (h·tan(0.5°) = what that error moves a ground point; d_angle = solved − prior attitude in body axes, the `sig_v_pnp_d_*` signal; residual = rotation angle between the solved and the TRUE attitude)

| camera | prior error | alt (m) | n | status ok | h·tan 0.5° (m) | median abs error (m) | max abs error (m) | median d_angle (°) | residual attitude median / max (°) | median dh_frac |
|---|---|---|---|---|---|---|---|---|---|---|
| d1 | +0.5° pitch | 150 | 48 | 48 | 1.31 | +0.0005 | +0.0005 | -0.4951 | 0.0002 / 0.0002 | -0.00000 |
| d1 | +0.5° pitch | 500 | 48 | 48 | 4.36 | +0.0016 | +0.0017 | -0.4951 | 0.0002 / 0.0002 | -0.00000 |
| d1 | +0.5° pitch | 1000 | 48 | 48 | 8.73 | +0.0032 | +0.0035 | -0.4951 | 0.0002 / 0.0002 | -0.00000 |
| d1 | +0.5° pitch | 2000 | 48 | 48 | 17.45 | +0.0065 | +0.0069 | -0.4951 | 0.0002 / 0.0002 | -0.00000 |
| d1 | +0.5° roll | 150 | 48 | 48 | 1.31 | +0.0003 | +0.0004 | -0.4999 | 0.0001 / 0.0001 | -0.00000 |
| d1 | +0.5° roll | 500 | 48 | 48 | 4.36 | +0.0011 | +0.0012 | -0.4999 | 0.0001 / 0.0001 | -0.00000 |
| d1 | +0.5° roll | 1000 | 48 | 48 | 8.73 | +0.0021 | +0.0023 | -0.4999 | 0.0001 / 0.0001 | -0.00000 |
| d1 | +0.5° roll | 2000 | 48 | 48 | 17.45 | +0.0043 | +0.0047 | -0.4999 | 0.0001 / 0.0001 | -0.00000 |
| d1 | +0.5° yaw | 150 | 48 | 48 | 1.31 | +0.0000 | +0.0001 | -0.4829 | 0.0000 / 0.0000 | -0.00000 |
| d1 | +0.5° yaw | 500 | 48 | 48 | 4.36 | +0.0001 | +0.0002 | -0.4829 | 0.0000 / 0.0000 | -0.00000 |
| d1 | +0.5° yaw | 1000 | 48 | 48 | 8.73 | +0.0002 | +0.0004 | -0.4829 | 0.0000 / 0.0000 | -0.00000 |
| d1 | +0.5° yaw | 2000 | 48 | 48 | 17.45 | +0.0004 | +0.0007 | -0.4829 | 0.0000 / 0.0000 | -0.00000 |
| pokhran | +0.5° pitch | 150 | 48 | 48 | 1.31 | +0.0005 | +0.0006 | -0.4951 | 0.0002 / 0.0002 | -0.00000 |
| pokhran | +0.5° pitch | 500 | 48 | 48 | 4.36 | +0.0017 | +0.0019 | -0.4951 | 0.0002 / 0.0002 | -0.00000 |
| pokhran | +0.5° pitch | 1000 | 48 | 48 | 8.73 | +0.0033 | +0.0037 | -0.4951 | 0.0002 / 0.0002 | -0.00000 |
| pokhran | +0.5° pitch | 2000 | 48 | 48 | 17.45 | +0.0067 | +0.0074 | -0.4951 | 0.0002 / 0.0002 | -0.00000 |
| pokhran | +0.5° roll | 150 | 48 | 48 | 1.31 | +0.0003 | +0.0004 | -0.4999 | 0.0001 / 0.0001 | -0.00000 |
| pokhran | +0.5° roll | 500 | 48 | 48 | 4.36 | +0.0011 | +0.0013 | -0.4999 | 0.0001 / 0.0001 | -0.00000 |
| pokhran | +0.5° roll | 1000 | 48 | 48 | 8.73 | +0.0023 | +0.0025 | -0.4999 | 0.0001 / 0.0001 | -0.00000 |
| pokhran | +0.5° roll | 2000 | 48 | 48 | 17.45 | +0.0045 | +0.0050 | -0.4999 | 0.0001 / 0.0001 | -0.00000 |
| pokhran | +0.5° yaw | 150 | 48 | 48 | 1.31 | +0.0000 | +0.0001 | -0.4829 | 0.0000 / 0.0000 | +0.00000 |
| pokhran | +0.5° yaw | 500 | 48 | 48 | 4.36 | +0.0001 | +0.0002 | -0.4829 | 0.0000 / 0.0000 | +0.00000 |
| pokhran | +0.5° yaw | 1000 | 48 | 48 | 8.73 | +0.0002 | +0.0005 | -0.4829 | 0.0000 / 0.0000 | +0.00000 |
| pokhran | +0.5° yaw | 2000 | 48 | 48 | 17.45 | +0.0005 | +0.0009 | -0.4829 | 0.0000 / 0.0000 | +0.00000 |

IPPE returned a non-finite solution (dropped by `_ippe_starts`; before fix/pnp-centre-ippe it raised `LinAlgError`): 32 of 6144 cases, all status ok: 32 (d1 1000 m yaw 90 nadir 0°, d1 150 m yaw 90 nadir 0°, d1 2000 m yaw 90 nadir 0°, d1 500 m yaw 90 nadir 0°).

<!-- part1:end -->

## 2. Synthetic frames with images

| | syn_pokhran3 | syn_mumbai_z19 |
|---|---|---|
| Source | 500 frames of `benzene-ir/ideaforge-pokhran-generated-dataset-3` @201a8aa3 | 300 frames of `MAOW-ir/mumbai-variable-altitude-dataset-0.3m-px-dataset-2` @44cc3769 |
| Stratified by | tilt (0–5 … 20+°) × altitude (100–300 … 2000–3000 m), 16–17 per cell | altitude only, 48–51 per bin |
| Eligible | 19 999 of 20 000 on the Pokhran map | 5 953 of 20 000 on the d1 map (2000–3000 m: all 48 eligible taken) |
| Run | 3b2da4 (500 frames, 2026-11-26, code 812f279) | db4f8f stopped after 24 of 300 frames; not restarted (decision 2026-11-26): no results |
| Matched against | the Pokhran preprocess (`data/high_altitude_run/preprocess`) | the d1 Cartosat scenes, preprocessed with the t8k_w8b levels (`data/d1_high_run`) |
| Camera | real Pokhran (distortion), 16-bit counts | pinhole HFOV 92, no distortion, nadir; 8-bit ×257 |

Both sets:
- **Eligible frames.** The centre, the four corners and the corner centroid must be on non-zero map pixels.
- **Prior.** Truth + a seeded draw in a 5 km disc (`sample_offsets_by_name`, seed 0).
- **Pipeline.** `experiments/t8k_w8b.yaml`'s changes, unchanged, with models w8B and the shipped gate.
- **Real reference.** d975c3 (ideaforge_high, w8B). Its k is −0.042 ± 0.0045 (n = 464). The −0.048 of `heading_tilt.md` 2c is run 38a323; this script reproduces it on 38a323 (−0.0481 ± 0.0047, R² 0.190, n = 456).

<!-- part2:start -->
**2a. Overview and mean error vector (shift)**

| set | run | dataset | frames | with a position | n (PnP ok, ≤ 8σ) | within 1σ (bench: answered) | within 1σ (any position) | mean error E (m) ± SE | mean error N (m) ± SE | abs mean (m) | median abs error (m) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| real | d975c3 | ideaforge_high | 500 | 498 | 464 | 60.4 % (302) | 66.0 % (330) | +4.09 ± 0.77 | +1.77 ± 0.70 | 4.46 | 9.20 |
| pokhran3 | 3b2da4 | syn_pokhran3 | 500 | 497 | 473 | 83.6 % (418) | 90.0 % (450) | -0.77 ± 0.44 | -0.61 ± 0.40 | 0.98 | 2.88 |

**2b. Fit error · u = a + k · D** (metres; frames PnP ok, ≤ 8σ)

| set | error | n | k ± SE | a (m) ± SE | R² | median (error·u)/D, D ≥ 10 m |
|---|---|---|---|---|---|---|
| real | PnP | 464 | -0.0422 ± 0.0045 | +0.83 ± 0.76 | 0.161 | -0.031 (n=456) |
| real | anchor | 464 | -0.0605 ± 0.0053 | +4.12 ± 0.91 | 0.217 | -0.003 (n=456) |
| pokhran3 | PnP | 473 | -0.0028 ± 0.0016 | +0.56 ± 0.55 | 0.006 | -0.000 (n=470) |
| pokhran3 | anchor | 473 | -0.0000 ± 0.0006 | +0.04 ± 0.20 | 0.000 | +0.000 (n=470) |

**2b. k of the PnP error per tilt bin**

| tilt bin | n real | k fit real | median k real | n pokhran3 | k fit pokhran3 | median k pokhran3 |
|---|---|---|---|---|---|---|
| 0–5 | 151 | -0.0859 ± 0.0196 | +0.012 (n=144) | 100 | +0.0141 ± 0.0134 | +0.004 (n=97) |
| 5–10 | 152 | -0.0644 ± 0.0095 | -0.024 (n=151) | 93 | +0.0076 ± 0.0048 | +0.005 (n=93) |
| 10–15 | 103 | -0.0838 ± 0.0144 | -0.060 (n=103) | 99 | -0.0075 ± 0.0039 | -0.002 (n=99) |
| 15–20 | 44 | -0.0054 ± 0.0080 | -0.049 (n=44) | 92 | -0.0022 ± 0.0048 | -0.001 (n=92) |
| 20+ | 14 | +0.0235 ± 0.0562 | -0.023 (n=14) | 89 | -0.0031 ± 0.0036 | -0.002 (n=89) |

**2b. Within 1σ and mean |PnP error| per tilt bin**

| tilt (°) | within 1σ (any position) real | mean abs PnP error (m) real | within 1σ (any position) pokhran3 | mean abs PnP error (m) pokhran3 |
|---|---|---|---|---|
| 0–5 | 87.1 % (of 155) | 10.74 (n=151) | 97.1 % (of 102) | 5.18 (n=100) |
| 5–10 | 73.1 % (of 160) | 10.94 (n=152) | 95.8 % (of 96) | 5.29 (n=93) |
| 10–15 | 49.6 % (of 119) | 19.35 (n=103) | 94.1 % (of 102) | 6.58 (n=99) |
| 15–20 | 25.0 % (of 48) | 17.26 (n=44) | 79.4 % (of 102) | 10.51 (n=92) |
| 20+ | 38.9 % (of 18) | 39.53 (n=14) | 83.7 % (of 98) | 8.71 (n=89) |

**2c. Median sig_v_pnp_dh_frac and sig_v_log_scale per altitude bin**

| altitude (m) | n real | median dh_frac real | median log_scale real | within 1σ (any position) real | n pokhran3 | median dh_frac pokhran3 | median log_scale pokhran3 | within 1σ (any position) pokhran3 |
|---|---|---|---|---|---|---|---|---|
| 100–300 | 107 | +0.056 | +0.053 | 60.0 % (of 110) | 82 | +0.001 | +0.001 | 96.4 % (of 84) |
| 300–600 | 81 | +0.023 | +0.025 | 63.9 % (of 83) | 81 | +0.001 | +0.001 | 92.8 % (of 83) |
| 600–1000 | 116 | +0.019 | +0.019 | 87.9 % (of 116) | 80 | +0.001 | +0.001 | 96.4 % (of 83) |
| 1000–1500 | 95 | +0.019 | +0.019 | 71.2 % (of 104) | 76 | +0.002 | +0.001 | 81.0 % (of 84) |
| 1500–2000 | 46 | +0.025 | +0.025 | 47.3 % (of 55) | 77 | +0.001 | +0.001 | 83.1 % (of 83) |
| 2000–3000 | 19 | +0.070 | +0.068 | 28.1 % (of 32) | 77 | +0.001 | +0.001 | 90.4 % (of 83) |

**2d. PnP error per heading sector, alt ≥ 600 m** (frames PnP ok, ≤ 8σ)

| set | yaw sector (°) | n | mean error E (m) | mean error N (m) | mean abs error (m) | median abs error (m) | mean error image right (m) | mean error image down (m) | mean error right / down (nadir px) |
|---|---|---|---|---|---|---|---|---|---|
| real | 0–45 | 50 | +11.97 | +3.77 | 16.43 | 10.01 | -9.32 | +8.11 | -1.731 / +1.378 (SE 0.244 / 0.385) |
| real | 45–90 | 8† | +6.36 | -10.67 | 30.83 | 18.46 | -15.48 | +6.20 | -1.791 / +1.574 (SE 1.556 / 1.127) |
| real | 90–135 | 15 | +4.90 | -9.73 | 35.95 | 14.89 | -1.65 | +10.22 | +0.224 / +1.382 (SE 1.014 / 1.717) |
| real | 135–180 | 55 | -2.73 | +3.37 | 19.56 | 16.21 | -1.57 | -2.94 | +0.356 / -0.148 (SE 0.343 / 0.314) |
| real | 180–225 | 48 | -4.45 | -0.52 | 21.63 | 10.05 | -3.96 | +1.59 | +0.041 / -0.051 (SE 0.339 / 0.484) |
| real | 225–270 | 15 | -6.54 | +1.60 | 16.15 | 8.61 | -3.91 | +5.43 | -0.327 / +0.659 (SE 0.440 / 0.581) |
| real | 270–315 | 22 | +1.29 | +1.61 | 9.99 | 8.08 | -2.76 | -0.00 | -0.783 / +0.064 (SE 0.379 / 0.330) |
| real | 315–360 | 63 | +7.42 | +3.00 | 11.84 | 8.56 | -8.01 | -0.45 | -1.225 / -0.168 (SE 0.203 / 0.143) |
| real | all | 276 | +2.74 | +1.33 | 17.86 | 10.69 | -5.49 | +2.09 | -0.635 / +0.335 (SE 0.143 / 0.170) |
| pokhran3 | 0–45 | 35 | -2.20 | -0.39 | 8.72 | 4.75 | +1.99 | -1.24 | +0.203 / -0.188 (SE 0.221 / 0.193) |
| pokhran3 | 45–90 | 21 | -1.16 | -2.09 | 6.62 | 5.52 | -1.51 | -2.07 | -0.228 / -0.174 (SE 0.110 / 0.178) |
| pokhran3 | 90–135 | 36 | +0.67 | -4.60 | 14.70 | 9.08 | -3.95 | +2.25 | -0.484 / +0.412 (SE 0.190 / 0.462) |
| pokhran3 | 135–180 | 49 | -2.49 | +1.07 | 7.70 | 6.67 | -2.14 | -1.54 | -0.258 / -0.190 (SE 0.164 / 0.120) |
| pokhran3 | 180–225 | 55 | -0.93 | -2.68 | 12.04 | 8.42 | +0.75 | +2.54 | +0.129 / +0.353 (SE 0.181 / 0.205) |
| pokhran3 | 225–270 | 31 | -2.91 | +1.53 | 10.05 | 5.05 | -2.75 | +2.23 | -0.216 / +0.270 (SE 0.194 / 0.255) |
| pokhran3 | 270–315 | 37 | -3.41 | -0.99 | 7.67 | 4.63 | +1.92 | +3.04 | +0.299 / +0.238 (SE 0.166 / 0.181) |
| pokhran3 | 315–360 | 46 | +2.42 | +1.36 | 11.23 | 6.58 | -2.79 | -0.22 | -0.389 / -0.097 (SE 0.252 / 0.261) |
| pokhran3 | all | 310 | -1.15 | -0.79 | 10.08 | 6.65 | -1.00 | +0.74 | -0.110 / +0.088 (SE 0.072 / 0.088) |

<!-- part2:end -->

<!-- notes:part2 -->
**Findings** (labels only measure; nothing is fitted to them)
- **No tilt bias with exact metadata.** k = −0.0028 ± 0.0016 (R² 0.006, n = 473) on Pokhran-3 against −0.0422 ± 0.0045 (R² 0.161, n = 464) on
  d975c3; per tilt bin |k fit| ≤ 0.014 on Pokhran-3 (n = 89–100 per bin) against −0.064 to −0.086 in the 0–15° bins of d975c3 (n = 103–152).
- **No scale bias with exact metadata.** Median dh_frac +0.001 to +0.002 in every altitude bin on Pokhran-3 (n = 76–82 per bin) against +0.019 to
  +0.070 on d975c3 (n = 19–116).
- **Shift.** Mean PnP error (−0.77 ± 0.44, −0.61 ± 0.40) m on Pokhran-3 against (+4.09 ± 0.77, +1.77 ± 0.70) m on d975c3.
- **Image axes (2d, alt ≥ 600 m).** Mean PnP error along image right / down: −0.110 / +0.088 nadir px (SE 0.072 / 0.088, n = 310) on Pokhran-3;
  −0.635 / +0.335 nadir px (SE 0.143 / 0.170, n = 276) on d975c3.
- **Within 1σ** (bench, answered): 83.6 % (418 of 500) on Pokhran-3, 60.4 % (302 of 500) on d975c3.
- **So:** the pipeline's geometry (attitude model, mount, grid convergence, undistortion, PnP) carries no tilt or scale bias on frames whose
  metadata is exact; the biases of the real run come from what differs on real frames (camera calibration, altitude or attitude metadata,
  terrain: d975c3 assumes flat ground). This does not tell those apart.
- **Not comparable:** the absolute accuracy. The synthetic frames are rendered from the satellite map they are matched against.
<!-- /notes:part2 -->

## 3. How the renderer that made Pokhran-3 models the camera

The dataset card and `camera.json` were read at revision 201a8aa3; Mumbai's at 44cc3769.

<!-- notes:part3 -->
**What the files state**
- **Pokhran-3 camera.** `camera.json`: 320 × 256; K = [[202.4054565, 0, 163.4900665], [0, 202.302597, 121.6884155]]; distortion (k1, k2, p1, p2, k3) = (−0.27758503, 0.064913362, 0.000859941, −0.000142806, 0). The source is given as "organiser's Pokhran metadata.csv (identical for all 500 frames)". These are the values of `data/high_altitude_kit/metadata.csv`.
- **Pokhran-3 mount and attitude.**
  - Mount: `{"rotation_deg": 0, "mirror": false}`, note "camera ray -> body FRD: forward = y', right = −x'". So image right is UAV left and image down is UAV front: our Rz(−90) (`R_MOUNT`: x_cam = left, y_cam = front). The card's rotation 0 is its own origin, not our Rz(0).
  - Attitude: "body FRD -> NED, R = Rz(yaw) Ry(pitch) Rx(roll)". This is our `body_to_ned`.
  - Angles: "pitch_deg, roll_deg wrapped to [0, 360) like the organiser's metadata".
- **Pokhran-3 rendering.**
  - Both `ir/` and `pan/` are "rendered through the distorted real camera; registered pairs", over "flat ground".
  - The map is `pan_mosaic_056.tif` (Cartosat-3 PAN, 0.56 m, EPSG:32642) and its pseudo-LWIR.
  - `map_x`, `map_y` are the drone position in EPSG:32642: they match lat/lon to ≤ 0.001 m (n = 20 000).
  - The yaw reference is not stated in Pokhran-3's `camera.json`. Mumbai's says "true north".
  - The renderer code is not in any branch (`docs/analysis/synthetic_inventory.md` §3), so these statements and the corner check below are all the evidence there is.
- **Mumbai.**
  - Camera: K = [[154.51, 0, 160], [0, 154.51, 128]], principal point exactly W/2 and H/2, no distortion. The mount is stated as "Rz(−90)".
  - Attitude: as Pokhran-3. Ground truth: the UAV position. The map is EPSG:3857 web tiles at 0.2986 m/px (nominal).
  - `gsd_m_px` = alt / f (median ratio 1.00000, n = 20 000).

**What the corners show** (tables below, every frame):
- **Our model fits Pokhran-3 when three conditions hold:**
  - the corners are taken at pixel positions 0 and W (H), i.e. the outer image edges in a corner-origin pixel frame;
  - γ is applied (the yaw is true north);
  - the stated distortion is applied.

  Then the median max-corner error is 0.24 nadir px (p95 0.80, max 4.31; n = 20 000), the scale is 1.0005 and the rotation −0.0000°.
- **Each departure costs more.**
  - Without γ: rotation +1.12°, median error 7.75 px.
  - Pinhole: scale 1.44 and 126 px.
  - Corners at −0.5 … W−0.5: centroid shift 1.08 px, median error 1.41 px.
- **Residual by tilt (Pokhran-3).** The residual grows with tilt: 0.18 px median at 0–5° (n = 5220) and 1.17 px at 20+° (n = 797).
- **Mumbai.** Corners at 0 … W with γ: 0.077 px median, max 0.119 (n = 20 000), scale 1.0004, rotation −0.0000°. So the web-mercator scale (1/cos 19° = 1.058) was handled: the corners are not off by it.
- **What the corners cannot tell.** They fix the convention the renderer uses for pixel positions in its own K: the image edges are 0 and W. They do not say which point inside a pixel is sampled for pixel i (i or i + 0.5). Our `lens_model` reads cam_cx / cam_cy as OpenCV pixel-centre values. If the renderer samples pixel i at i + 0.5 in its own frame, its images are (0.5, 0.5) px off from that reading.
<!-- /notes:part3 -->

<!-- part3:start -->
**3a. Metadata corners against our model, every frame**

| set | corner pixels | grid convergence | distortion | n | median max-corner error (nadir px) | p95 | max | median scale (theirs / ours) | median rotation (°) | median centroid shift (nadir px) |
|---|---|---|---|---|---|---|---|---|---|---|
| syn_pokhran3 | 0 … W | yes | yes | 20000 | 0.237 | 0.804 | 4.306 | 1.00052 | -0.0000 | 0.045 |
| syn_pokhran3 | 0 … W | yes | pinhole | 20000 | 125.765 | 251.055 | 502.309 | 1.44129 | +0.0061 | 18.490 |
| syn_pokhran3 | 0 … W | no | yes | 20000 | 7.752 | 12.648 | 20.531 | 1.00052 | +1.1235 | 1.285 |
| syn_pokhran3 | 0 … W | no | pinhole | 20000 | 125.857 | 251.113 | 502.109 | 1.44129 | +1.1206 | 18.470 |
| syn_pokhran3 | −0.5 … W−0.5 | yes | yes | 20000 | 1.408 | 3.330 | 12.018 | 1.00055 | +0.0093 | 1.083 |
| syn_pokhran3 | −0.5 … W−0.5 | yes | pinhole | 20000 | 125.964 | 250.352 | 499.658 | 1.44135 | +0.0129 | 18.543 |
| syn_pokhran3 | −0.5 … W−0.5 | no | yes | 20000 | 8.516 | 13.178 | 23.077 | 1.00055 | +1.1264 | 1.975 |
| syn_pokhran3 | −0.5 … W−0.5 | no | pinhole | 20000 | 126.139 | 250.654 | 499.468 | 1.44135 | +1.1269 | 18.539 |
| syn_mumbai_z19 | 0 … W | yes | pinhole | 20000 | 0.077 | 0.114 | 0.119 | 1.00037 | -0.0000 | 0.000 |
| syn_mumbai_z19 | 0 … W | no | pinhole | 20000 | 2.349 | 2.370 | 2.392 | 1.00037 | -0.6560 | 0.000 |
| syn_mumbai_z19 | −0.5 … W−0.5 | yes | pinhole | 20000 | 0.783 | 0.818 | 0.825 | 1.00037 | -0.0000 | 0.707 |
| syn_mumbai_z19 | −0.5 … W−0.5 | no | pinhole | 20000 | 3.054 | 3.074 | 3.096 | 1.00037 | -0.6560 | 0.707 |

**3b. The best variant of each set, per tilt bin**

| set | tilt bin | n | median max-corner error (nadir px) | p95 | median scale | median rotation (°) | median centroid shift (nadir px) |
|---|---|---|---|---|---|---|---|
| syn_pokhran3 (0 … W, γ yes, distortion) | 0–5 | 5220 | 0.1808 | 0.2855 | 1.0005 | 0.0 | 0.022 |
| syn_pokhran3 (0 … W, γ yes, distortion) | 5–10 | 7886 | 0.2106 | 0.4234 | 1.0005 | -0.0 | 0.0402 |
| syn_pokhran3 (0 … W, γ yes, distortion) | 10–15 | 4239 | 0.3379 | 0.6344 | 1.0006 | -0.0 | 0.0907 |
| syn_pokhran3 (0 … W, γ yes, distortion) | 15–20 | 1858 | 0.4341 | 1.0796 | 1.0006 | 0.0001 | 0.127 |
| syn_pokhran3 (0 … W, γ yes, distortion) | 20+ | 797 | 1.1659 | 2.2812 | 1.0014 | 0.0002 | 0.3976 |
| syn_mumbai_z19 (0 … W, γ yes, pinhole) | 0–5 | 20000 | 0.0772 | 0.1137 | 1.0004 | -0.0 | 0.0003 |

**3c. The best variant, per altitude**

| set | alt | n | median max-corner error (nadir px) | median scale | median centroid shift (nadir px) |
|---|---|---|---|---|---|
| syn_pokhran3 | 100–600 | 7100 | 0.1749 | 1.0004 | 0.032 |
| syn_pokhran3 | 600–1500 | 7559 | 0.2291 | 1.0005 | 0.042 |
| syn_pokhran3 | 1500–3000 | 5341 | 0.4108 | 1.0008 | 0.1037 |
| syn_mumbai_z19 | 100–600 | 2778 | 0.039 | 1.0002 | 0.0002 |
| syn_mumbai_z19 | 600–1500 | 6425 | 0.0599 | 1.0003 | 0.0002 |
| syn_mumbai_z19 | 1500–3000 | 10797 | 0.0957 | 1.0005 | 0.0004 |

<!-- part3:end -->

## 4. Principal point and IPPE (branch fix/pnp-centre-ippe)

**4a. Pixel convention of every step the matched pixels pass through** (corner-origin: pixel i covers [i, i+1), its centre at i + 0.5; OpenCV: pixel i's centre at i)

| step | code | convention |
|---|---|---|
| raw frame → prepared frame | `geoloc/serve/locator.py:77-81`, `geoloc/io/frame_prep.py:18` `cv2.undistort(raw, K, dist, None, K_new)` | OpenCV on both sides (the organiser's cam_cx / cam_cy and the calibration are OpenCV's). K_new's principal point is ((w−1)/2, (h−1)/2) in OpenCV's convention (`geoloc/serve/row.py:46`), i.e. the optical axis of the prepared frame is at (w/2, h/2) corner-origin: the geometric image centre. |
| PnP's K (and the normalisation's) | `geoloc/normalize.py:72` `camera_pose` → `intrinsics_from_config` → `geoloc/geometry/camera.py:13` | corner-origin, principal point (w/2, h/2) = the same point as K_new's. |
| pre-downscale | `geoloc/normalize.py:126` `cv2.resize(INTER_AREA)`; K scaled by `scaled_intrinsics` (`normalize.py:42`) | `cv2.resize` maps x_dst + 0.5 = s (x_src + 0.5): a pure scale in corner-origin, which is what `scaled_intrinsics` assumes. |
| query tile warp | `geoloc/normalize.py:151-152` `warpPerspective(to_cv2(view.H))`; `geoloc/geometry/homography.py:112-118` | `view.H` is built in corner-origin; `to_cv2` = T(−0.5) H T(+0.5) converts it for OpenCV. Consistent. |
| map tile | `geoloc/offline/map_store.py:97` `Affine(gsd, 0, left, 0, −gsd, top)`, GDAL `reproject` | corner-origin (rasterio / GDAL: the Affine maps a pixel's corner; its centre is at + 0.5). |
| XoFTR output | `geoloc/verify/xoftr_net.py:535-544` `mkpts_f = (fine window index + coarse index × stride − W//2 + sub-pixel) × scale` | feature-grid index × stride (the LoFTR convention); treated as OpenCV by `to_full_res` (`geoloc/verify/matchers.py:189`, the undo of the shared tile resize, same factor for both tiles). The receptive-field centre of a stride-s feature k is at about s·k + (s−1)/2 in OpenCV's convention, so the points may carry a sub-pixel offset; it is the SAME for the query and the map tile (same network, same resize, same GSD, both north-up), so it cancels in the correspondence as long as the tile-to-tile map is close to a shift (what it leaves is (A − I)·offset, with A the fitted similarity: about 0.01–0.03 px at |log_scale| and rotation of a few %). |
| matcher → our pixels | `geoloc/verify/matchers.py:72` `pq, pm = pq + 0.5, pm + 0.5` | OpenCV → corner-origin, for both tiles. |
| query tile → prepared-frame pixel | `geoloc/verify/pnp.py:166-168` `inv(view.H)`, then ÷ the pre-scale | corner-origin throughout (`view.H` and the pre-scale are corner-origin). |
| map tile → E, N | `geoloc/verify/pnp.py:170` (the map tile's Affine; = `geoloc/geometry/crs.py:45` `pixel_to_utm`) | corner-origin. |
| PnP | `geoloc/verify/pnp.py:186` `pnp_intrinsics(K, src_size, principal_point)` → `solve_pnp` | uv corner-origin; `legacy`: principal point (w/2, h/2) corner-origin = the prepared frame's optical axis. |

**Which setting makes the chain consistent: `legacy`.** Every step from the matcher to PnP is corner-origin, and in corner-origin the prepared
frame's optical axis is at (w/2, h/2), which is `legacy`'s principal point. `prepared` uses K_new's numbers, which are OpenCV's, on corner-origin
pixels: it moves the assumed axis half a pixel up-left of the true one. Part 1 confirms it on exact points (table 1a: corner + legacy exact,
corner + prepared off by h·0.5·√2/f). Not covered by this trace: whether the organiser's cam_cx / cam_cy are in OpenCV's convention (assumed, as
by `row.lens_model`), and whether the synthetic renderer samples pixel i at i or i + 0.5 (part 3).

**4b. Decision (2026-11-26).** `fine.pnp.principal_point` stays `legacy` (the default). The two A/B runs on Pokhran-3 were not made: the trace
(4a), part 1 (corner + legacy exact) and run 3b2da4 (`legacy`; mean error along the image axes −0.110 / +0.088 nadir px, SE 0.072 / 0.088,
n = 310 at alt ≥ 600 m, table 2d: consistent with no principal-point offset, where `prepared` would put about 0.5 px on each axis) settle it.

**4c. IPPE.** `_ippe_starts` drops any IPPE start that raises or is not finite (`geoloc/verify/pnp.py`); the 20 failing cases of 812f279 are the
regression test `tests/test_geometry_selftest.py::test_ippe_nonfinite_cases_solve` (all 20 raise `LinAlgError` with the old `_ippe_starts`).

