# Render match (`verify.render_match`)

An alternative way to check a coarse candidate in the verify step. Decode, coarse search (DINOv2), CFOG re-rank and the gate are unchanged.

## Canvas view (the shipped check)
The **photo is warped into the map's view**: the undistorted 320x256 frame is projected with yaw/pitch/roll/AGL onto a north-up,
top-down ground canvas. XoFTR then matches that canvas against a map crop around the candidate, MAGSAC fits a similarity, and PnP gives
the position. At height and tilt the warp stretches and blurs the far part of the frame, and any attitude error distorts the whole canvas.

## Render match
The **map is warped into the photo's view**; the photo is left as the camera took it.
1. Put the virtual camera at the candidate (`camera_pose`: same K, R, attitude convention as canvas), padded by up to 96 px
   (`max_pad_px`, from the verify margin / native GSD) so an offset candidate still overlaps.
2. Cast every pixel ray onto the ground (rays steeper than `max_offnadir_deg` = 75 deg are dropped) and read the map at
   max(verify GSD, AGL / f), then remap it: a rendering of the map as seen from the candidate.
3. Skip the candidate if the rendering covers < 50 % of the frame.
4. Contrast (CLAHE) and polarity tries as in canvas; XoFTR matches photo vs rendering; MAGSAC similarity; same `min_inliers`.
5. Position: PnP from real photo pixels to the ground points of the matched rendering pixels (no warped image in between);
   the anchor answer is the projected nadir.

## Modes (`verify.render_match.mode`, default `off`)
- `off`     shipped path exactly; no new signals.
- `replace` render match instead of canvas for every candidate.
- `fallback` canvas first; only if no candidate verified, the same peaks are re-checked in render match.
- `best`    each candidate is checked in both views; the kept check is the larger of (verified, n_inliers), compared as a tuple:
            a verified check beats an unverified one, then more inliers win (ties keep canvas). `select_best` then picks the answer
            among candidates as usual (`verify.rerank`).
- `min_agl_m` (e.g. 800): below it render match is off, whatever the mode.

Extra signals when not off: `v_render_match_mode` (1 replace / 2 fallback / 3 best), `v_render_match_ran`, `v_render_match`. The gate was trained on canvas
runs and does not use them; retraining the gate on render-match runs is a follow-up.

Example: `changes: {verify.render_match: {mode: best}}` in an experiment yaml.

## Evaluation
`scripts/render_match_compare.py --exp <exp.yaml> --out <dir> [--limit N]` runs coarse once per frame and verifies the same peaks with each variant
(canvas, render_match_replace, render_match_fallback, render_match_best, render_match_replace_800), then the same gate. `scripts/render_match_report.py <dir>` writes report.md and
band tables (dev picks the variant, test reports it). Tests: `tests/test_render_match.py` (synthetic, CPU).

## In P′(high): the final P′ (`experiments/pprime_high.yaml`)
**Credit:** render match is the work of Advika-3 (PR #39: `geoloc/verify/render_match.py`, `tests/test_render_match.py`, this doc's sections above,
`scripts/render_match_compare.py`, `scripts/render_match_report.py`, committed unchanged first). PR #39 itself was not merged: its `verify.py` was based on an
older main and would have removed the precision chain (Anant's review, finding 1: `docs/analysis/pr39_review.md` on branch
`Anant's original branch (docs/RENAMES.md)`; his rebase and laptop runs are there too, superseded by this version).

**Result (Kaggle pair, `notebooks/kaggle/pprime_render_match_pair.ipynb`, 2026-11-28):** the same 500 frames, T4 + PyTorch engines, 60 s frame limit
for both runs (Kaggle only; compare the two runs only with each other). P′ without render match (d37938) vs with `{mode: best}` (f5bda5):
| set | n | points | perfect gate | answered | wrong | within 1σ | frames gained / lost |
|---|---|---|---|---|---|---|---|
| all | 500 | 4194 → 4477 (+283) | 4323 → 4486 | 465 → 491 | 0 / 0 | 72.6 → 77.6 % | 66 / 23 |
| held-out (30 blocks, reconstructed) | 140 | 1208 → 1279 | 1243 → 1282 | 133 → 139 | 0 / 0 | 75.7 → 80.0 % | 19 / 9 |
| PR #39 dev split | 332 | 2841 → 2969 | 2916 → 2978 | 310 → 324 | 0 / 0 | 75.9 → 78.3 % | 36 / 17 |
| PR #39 test split | 168 | 1353 → 1508 | 1407 → 1508 | 155 → 167 | 0 / 0 | 66.1 → 76.2 % | 30 / 6 |

By band (all 500): 100–600 m +109 (n 193), 600–1200 m +68 (n 157), 1200–2000 m +100 (n 118), 2000+ m +6 (n 32; −6 on the dev split's 23).
Render match kept on 351 of 498 frames with a verified candidate; on those, recentre ran in render match on 351, consensus pass 1 / 2 on 347 / 346,
refine on 350. Verify time median 2.51 → 2.17 s, p95 13.86 → 3.76 s, max 24.97 → 29.77 s (Kaggle times).

### How it is integrated
Ported by hand onto the current `verify.py` (PR #39's branch is cut from an older one, before the precision chain and `verify.high_alt`).
This also answers Anant's findings 2 (override key) and 4 (refine / recentre / consensus of a render-match check):
- **Precision chain** (`geoloc/verify/precision.py`). When the kept check has `view == "photo"`, recentre and every consensus pass use
  `check_candidate_render_match` (`verify_candidates` hands `run_chain` a view-aware check function). A consensus pass's GSD jitter scales the
  rendering GSD (`gsd_scale`). With render match on, the view of every stage is logged: `v_prec_raw_view`, `v_prec_rc_view`,
  `v_prec_cs<j>_view` (1 photo, 0 canvas).
- **`fine.pnp.refine` in render match.** The render-match check keeps every match with a ground point, its XoFTR confidence and the MAGSAC inlier
  mask in `c.pnp_in`, in the layout of the canvas path's `apply_pnp(keep=True)`. So the confidence-weighted refine runs as on a canvas check.
  The first solve uses the canvas path's arguments: K at the frame size, height prior = the row's agl, h_ref = the camera's height above the ground.
  The pose is logged too (`pose_log`).
- **`serve.camera_f_scale`** applies to the render-match camera. It scales the row the camera entry is built from, and render match reads K from
  that entry (`camera_pose`), as canvas does. Tested: `test_camera_f_scale_reaches_the_render_match_camera`.
- **Mode off is the shipped path.** The same `_check_peaks` call and the same chain function, and no render-match signal. Tested: `test_mode_off_is_the_shipped_path`.
  The existing verify / precision / PnP tests pass unchanged.
- The legacy recentre (`verify.recentre {max_shift_m}` without the chain) stays in canvas view. P′ uses the chain.
- `verify.render_match` is a bench override key (`geoloc/eval/overrides.py`).

Experiments: `experiments/pprime_high.yaml` (final P′ = `pprime_f985_render_match_best_high`), `experiments/pprime_no_render_match_high.yaml` (= `pprime_f985_high`,
the fallback), `experiments/pprime_d1.yaml` (final settings on d1). TensorRT: the same engines serve both views (`docs/PPRIME.md` section 4).
Kaggle pair: `notebooks/kaggle/pprime_render_match_pair.ipynb` (T4×2, one experiment per GPU, PyTorch engines, 60 s frame limit for both).
Report: `scripts/analysis/render_match_pair_report.py` covers all 500 frames, the standard held-out set (30 blocks of 500 m, 140 frames; reconstructed,
see the script) and this notebook's dev / test split (`configs/splits_high_altitude_render_match.csv`).
