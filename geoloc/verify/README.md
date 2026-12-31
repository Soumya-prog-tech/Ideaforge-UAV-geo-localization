# `geoloc/verify`: candidate verification (step 4)

## Purpose

Coarse search (step 3) ranks places by DINOv2 similarity, which look-alike areas can fool.
Step 4 checks each candidate with independent, pixel-level evidence: point matches between the
photo and the map at that place, and a homography fitted to them with MAGSAC++. After step 1 the
right homography is almost a pure shift, so a big rotation, scale or shear means a false match.
The inlier count is the strongest confidence signal, and the homography refines the answer from
a 16 m cell to a few metres. Design: [docs/pipeline.md](../../docs/pipeline.md#step-4--verify-each-candidate).

## Inputs and outputs

| In | Out |
|---|---|
| photo (any decode size), metadata row (`agl`, `phi1`), camera config | |
| coarse peaks (`rank, e, n, score, rotation_deg`, best first) in the map's UTM zone | `VerifyResult`: `checks` (one `CandidateCheck` per candidate), `best` (index or None), final `e, n`, `signals` (`v_*`) |
| `PreparedMap` of the site, config `verify` | per candidate: matches, inliers, reprojection error, homography parts, plausible / verified, refined `e_ref, n_ref` |

## How one candidate is checked (`check_candidate`)

1. **Query tile:** the photo normalised (step 1) at the tile GSD (`verify_gsd`), heading
   phi1 + the candidate's coarse rotation, camera above the candidate centre. Its georeference
   is the candidate's hypothesis. Tile GSD: `gsd_mode: fixed` (default) → `verify.gsd_m`
   (0.6 m/px); `adaptive` → max(`gsd_min_m` 0.3, native GSD / `max_upsample` 1.5, nadir
   footprint width / `target_px` 640), i.e. a ~640 px wide query tile at any altitude.
2. **Map tile:** the query's box + the margin on every side, same GSD, from the prepared map
   (`map_kind`: gray). Margin (`verify_margin`) = max(`margin_min_m` 150, `margin_cells` 4 ×
   the image's coarse cell); on UAV-VisLoc (cells ≤ 32 m) always 150 m.

Both values are recorded per image as `verify_gsd_m` and `verify_margin_m` (in `signals`, so in
the CLI's decisions CSV and the benchmark's per-image table; not confidence features).
3. **Match** (`matchers.py`): SuperPoint + LightGlue (default), SIFT, LoFTR or MINIMA-LoFTR. No resizing: both tiles
   share the GSD. Matches on or next to invalid pixels are dropped.
4. **MAGSAC++** (`cv2.USAC_MAGSAC`) fits query px → map px.
5. **Sanity check** (`homography_checks`): rotation, log scale, anisotropy, shear and
   perspective of H must be within `verify.plausible`.
6. **Refine:** the query's image-centre point through H → map tile px → UTM.

A candidate is **verified** if its H is plausible with ≥ `min_inliers` (15) inliers. The answer
is the verified candidate with the most inliers (ties: better coarse rank). If nothing is
verified, the answer stays at the coarse top-1, and step 5 should rarely trust it.
`early_exit_inliers` (off by default) stops at a strongly verified candidate.

## Thermal fine matching (options, all off by default)

In a thermal run the stage also re-ranks the top-K and its output feeds the gate. Per candidate the options add, in order:
CLAHE on both tiles (`contrast`), optionally the brightness-inverted query tile (`polarity: both`, the better result
wins), the match, a fit by `model`, the plausibility check and the refinement. `select_best` then picks the answer by
`rerank`: `coarse` (the top-1, refined only), `inliers` (most inliers) or `margin` (the top-1 unless another verified
candidate has `rerank_factor` times its inliers). Measured on `thermal_quick`: MINIMA-LoFTR verifies 66 % of the
images, LoFTR 45 %, SuperPoint+LightGlue 16 % ([docs/FINE.md](../../docs/FINE.md)).

`verify.model` (homography | affine | similarity), `verify.rerank` (inliers | coarse | margin, `rerank_factor`),
`verify.contrast` (none | clahe), `verify.polarity` (normal | both), `verify.map_kind` (gray | rgb) and the matchers
`loftr` and `minima_loftr` are described in [docs/FINE.md](../../docs/FINE.md); the matcher table with licences and the
unavailable ones is [docs/MATCHERS.md](../../docs/MATCHERS.md).

## Files

| File | What it does |
|---|---|
| `matchers.py` | `make_matcher(vcfg)`; `SuperPointLightGlueMatcher`, `SiftMatcher`, `LoftrMatcher`, `MinimaLoftrMatcher`; `matcher_status`. Points are returned in our corner-origin pixel convention. |
| `verify.py` | `verify_candidates` (loop + selection), `check_candidate` (steps 1–6 for one peak), `check_tile` (steps 3–6 on arrays, used by the tests), `homography_checks`, `select_best`, `verify_signals`. |

## Signals for step 5 (`verify_signals`)

Of the chosen candidate (or the one with the most inliers if none verified): `v_inliers`,
`v_matches`, `v_inlier_ratio`, `v_reproj_px`, `v_rotation_deg`, `v_log_scale`,
`v_anisotropy`, `v_shear`, `v_perspective`, `v_plausible`, `v_shift_m` (refined vs coarse),
`v_rank`. Across candidates: `v_verified`, `v_n_verified`, `v_inliers_2nd`,
`v_inlier_margin`, `v_agree_m` (distance to the nearest other verified answer),
`v_n_checked`, `v_time_s`. The thermal gate group `verify_v0` adds `v_n_plausible`, `v_ratio_best_second`
(inlier ratio of the best candidate over the second), `v_reranked` (the answer is not the coarse top-1),
`v_polarity` and `v_time_chosen_s`; lengths are divided by the image's sigma (`v_shift_sigma`).

## Running it

Thermal (the benchmark, with the gate): see the commands in [docs/FINE.md](../../docs/FINE.md); the verify stage is
cached per `verify` config and code. UAV-VisLoc scripts:

```bash
uv run python scripts/run_coarse.py --split dev --every 3                  # candidates first
uv run python scripts/run_verify.py --coarse-run outputs/coarse/dev_every3
uv run python scripts/evaluate.py --pred outputs/verify/dev_every3_superpoint_lightglue/predictions.csv \
    --split dev --names-from-pred
```

SuperPoint + LightGlue weights (github.com/cvg/LightGlue) download into the torch hub cache on
first use. SuperPoint's weights are licensed for non-commercial use (Magic Leap); declare them in
the report.
