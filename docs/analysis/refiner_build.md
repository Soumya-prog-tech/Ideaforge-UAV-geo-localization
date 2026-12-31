# Refiner build (step 1): loader, solver, network, training loop, sanity checks

Branch `feat/refiner` (worktree `interiit15.0-refiner`). It is cut from `docs/refiner-design` (main 417fda1 + PR #40 `log/pnp-pose` + the
design note) with `feat/synth-engine` merged in (for `geoloc/refine/`). Rebase onto main once PR #40 is merged.
Design: `docs/analysis/refiner_design.md`.

## Decisions (from the user)
1. **Our own implementation.** References: PiLoT's `main:pixloc/pixlib/geometry/costs.py`, the PiLoT v2 paper (arXiv 2606.31098) and
   PixLoc's optimiser. No PiLoT binaries, checkpoints or data.
2. **Vendored network.** MobileOne-S0 (first 3 stages, with inference re-parameterisation) + U-Net decoder [128, 64, 32], 32-dim
   L2-normalised features + confidence per level, written in `geoloc/refine/net.py` and trained from scratch.
3. **Local training first.** The first training runs are on this laptop; Kaggle is decided later.

## Files
| file | what |
|---|---|
| `geoloc/refine/prior_view.py` | the loader update: perturbation mix, the 640 patch warped into the prior's view, geo-anchors, metadata-prior targets; `PriorViewDataset` |
| `geoloc/refine/lm.py` | the batched LM solver: residuals, Jacobians, priors, damping, hypothesis grid + pruning (`refine`), unrolled training (`unroll`), loss, pose errors |
| `geoloc/refine/net.py` | `RefineNet` (MobileOne-S0 stem + stages 1-2, U-Net decoder, heads); `reparameterize` |
| `geoloc/refine/train.py` | the training loop (AMP, checkpoints, JSONL logs) and `evaluate` (single start and grid) |
| `scripts/refine_train.py` | training CLI |
| `scripts/refine_checks.py` | checks (a) jacobian, (b) oracle, (d) speed, (e) align, trainmem, and (c) eval of a checkpoint |
| `configs/refine/refiner_v1.yaml`, `overfit100.yaml`, `speed_clean1.yaml`, `clean5.yaml` | settings |
| `tests/test_refine_{net,lm,prior_view}.py` | CPU tests |

The old loader (`geoloc/refine/dataset.py RefineDataset`: 512 crop, uniform perturbation) is unchanged, and so are its tests.
`PriorViewDataset` subclasses it and reuses its shards, frame preparation and augmentation settings.

## Conventions
- **World:** the example's patch metres (E, N from the patch centre, z up).
- **Poses:** world → camera (R, t), X_c = R X + t. The dataset stores camera → ENU and the centre.
- **Update:** left update in the camera frame (PixLoc), δ = (ω, τ): R ← exp(ω) R, t ← exp(ω) t + τ.
- **Pixels:** integer = pixel centre. A level-l pixel is p / 2^l, which matches the network's stride-2 convolutions with padding 1.

## 1. Loader (`prior_view.py`)
**Prior view.**
1. The prepared frame's 4 corner rays at the prior pose meet the ground: z = `ground_height_m`, which is 0 in the synthetic sets. With a
   DEM, a per-corner fixed-point ray/DEM search is used (v2 supplement eq. 2). The DEM path is written but has no data yet.
2. One homography (4-point solve in float64) maps those patch points to the frame corners.
3. The patch (after the pipeline's tile contrast), its valid mask and the optional DEM are warped to the frame size (320×256).

For flat ground this equals the exact ground-plane projection (`test_warp_equals_ground_plane_projection_and_anchors_reproject`).

**Geo-anchors.**
- 500 reference pixels are drawn uniformly from the valid reference, with the mask eroded by 2 px.
- Each is lifted by the inverse homography to (E, N) in patch metres; z is the ground height (or the warped DEM).
- Fewer valid pixels than 500 → the rest are masked.

**Perturbation mix** (per call, `p_matched` 0.5):

| | matched | wide |
|---|---|---|
| position / σ | inverse CDF of P′'s cf6dd8 error / σ (answered, n 467): p50 0.73, p75 1.05, p90 1.46, p95 1.74, p99 2.49, max 6.08 (linear between) | uniform in a disc of radius 5σ |
| yaw | N(0, 1.65°), clipped ±8° (SD of the PnP heading minus the coarse offset, cf6dd8 n 485) | U(−8°, 8°) |
| pitch, roll | N(0, 1°), clipped ±2° | U(−2°, 2°) |
| height | ×(1 + N(0, 0.025)), clipped ±8 % | ×U(0.95, 1.05) |

**Where the mix departs from the request or the design note:**
- **Position is not half-normal.** The request said "half-normal ~0.75σ, p95 ~1.75σ", but a half-normal radius with median 0.75 has p95
  2.18. A 2-D Gaussian (Rayleigh) radius with median 0.75 has p95 1.56. The cf6dd8 quantile table gives both targets.
- **Matched height is centred on 0.** The design note said to take it from the PnP-vs-metadata height distribution (mean +3.2 %, SD 2.5 %).
  That is PnP vs metadata, not PnP vs truth, so it is centred on 0 here.
- **Matched yaw and tilt are placeholders.** P′'s real attitude errors need a synthetic P′ run with the pose logs (design note, open
  question 2).

**Metadata-prior targets** (for the optional prior terms):
- R_meta = true attitude with pitch and roll + N(0, 0.5°).
- h_prior = true height × (1 + N(0, 0.01)).
- Both noise levels are assumptions, set in the config.

**Draws:** `default_rng([seed, epoch, index])`. `fixed_epoch` freezes them (used by the overfit check and validation).

## 2. Solver (`lm.py`)
- **Visual residual:** r_j = F_q(π(R P_j + t)) − f_r,j. The reference is rendered at the prior, so f_r,j is fixed per anchor.
- **Weights:** w_j = valid · c_q · c_r · ρ′(|r_j|²), with ρ = Barron α 0 (Cauchy), c 0.1 (PiLoT).
- **Feature gradient:** central difference over ±1 level pixel.
- **System:** H = Σ w J_pixᵀ (J_fᵀ J_f) J_pix and g = Σ w J_pixᵀ J_fᵀ r. This avoids a C×6 tensor per anchor.
- **Priors** (optional, off by default):
  - tilt: r = (g_c − g_meta)/σ, the gravity direction in the camera; yaw is free;
  - height: r = (C_z − h)/(σ h).
  - Both use a robust gate (Barron α 0 at `gate` σ) and a weight, added to H and g (v2 supplement eq. 5-6).
- **Step:** δ = −(H + diag(λ ⊙ diag H).clamp(eps))⁻¹ g.
  - λ = 10^(−6 + sigmoid(p)·11) per parameter, with p the learnable 6-vector (PixLoc's DampingNet constant).
  - Batched Cholesky on the GPU; a failed or non-finite solve gives δ = 0.
- **Inference (`refine`):**
  - Hypothesis grid: x, y ∈ {−2, −1, 0, 1, 2}σ × yaw ∈ {−8, …, 8}° in 2° steps (clockwise > 0, about the world vertical through the
    camera) = 225.
  - Levels 2 → 1 → 0 with 2 / 3 / 4 iterations.
  - After level 2, keep the 32 lowest-cost hypotheses.
  - Answer = the lowest final cost.
  - Cost = confidence-weighted mean robust residual + prior costs; +inf when fewer than 30 % of the anchors are visible.
  - All solver arithmetic runs in float32 with autocast off.
- **Training (`unroll`):** one GN step per entry of [2, 2, 1, 1, 1, 0, 0, 0, 0] from the single perturbed start (as PiLoT trains), with the
  pose detached between steps (PiLoT).

## 3. Training loop (`train.py`)
- **Forward:** query + reference in one batch through the network under fp16 autocast with a GradScaler.
- **Loss:** PiLoT's per-step reprojection loss (Barron α 1, c 2, /4, clamp 50, success threshold 3·(S − i)), averaged over the 9 steps,
  using the anchors visible at the true pose.
- **Optimiser:** Adam 1e-3 (damping ×100, as PixLoc), StepLR ×0.25 every 10 epochs, 30 epochs, batch 8 (v2 supplement Sec. III-D except
  the batch size).
- **Every epoch:** validation on 256 fixed val examples with fixed draws, single start and grid; `last.pt`, plus `best.pt` (lowest grid
  median position error / σ).
- **Logs:** `log.jsonl` every 20 steps (loss, per-step losses, initial and final median errors, λ, step time, GPU memory) and `val.jsonl`.
- **Outputs:** `/media/soumya/Windows-SSD/geoloc/refiner_runs/<name>/`.

## 4. Sanity checks: commands (GPU; run only when no bench run is active)
```
cd /home/soumya/INTER_IIT/interiit15.0-refiner
PYTHONPATH=. ../interiit15.0/.venv/bin/python -m pytest -q tests/test_refine_net.py tests/test_refine_lm.py tests/test_refine_prior_view.py tests/test_refine_data.py
PYTHONPATH=. ../interiit15.0/.venv/bin/python scripts/refine_checks.py jacobian                          # (a) CPU, seconds
PYTHONPATH=. ../interiit15.0/.venv/bin/python scripts/refine_checks.py oracle                            # (b) GPU, seconds
PYTHONPATH=. ../interiit15.0/.venv/bin/python scripts/refine_train.py --config configs/refine/overfit100.yaml --overfit 100 --name overfit100   # (c) GPU
PYTHONPATH=. ../interiit15.0/.venv/bin/python scripts/refine_checks.py eval --config configs/refine/overfit100.yaml --overfit 100 \
    --ckpt /media/soumya/Windows-SSD/geoloc/refiner_runs/overfit100/last.pt                              # (c) with the grid
PYTHONPATH=. ../interiit15.0/.venv/bin/python scripts/refine_checks.py speed                             # (d) GPU, about a minute
PYTHONPATH=. ../interiit15.0/.venv/bin/python scripts/refine_checks.py align                             # (e) CPU, seconds
PYTHONPATH=. ../interiit15.0/.venv/bin/python scripts/refine_checks.py trainmem --config configs/refine/speed_clean1.yaml --batches 8,16
```
Results go to `/media/soumya/Windows-SSD/geoloc/refiner_checks/*.json`.

## 5. Results (2026-11-28, RTX 4060 Laptop 8 GB, torch 2.8.0+cu126)
JSON files: `/media/soumya/Windows-SSD/geoloc/refiner_checks/`.

**Fixes made while running the checks**
- **Initial damping.** PixLoc's constant (sigmoid(0) → λ = 10^−0.5 ≈ 0.32 × diag H) converged about 6 % per iteration along the coupled
  tilt / translation direction: the oracle reached only 0.67σ → 0.19σ. `SolverConfig.damping_init_log10` = −2 (λ 0.01) and
  `lm.damping_init()` now set the starting value; it is still learned.
- **`pose_errors`** in float64 with angle = atan2(|antisymmetric part|, (trace − 1)/2). float32 arccos read 0.02–0.03° for identical rotations.
- **`lm_update`:** a non-finite δ now counts as a failed solve (δ = 0).
- **Map valid mask** (`prior_view.map_valid`). `map > 0` also dropped dark ground, because the JPEG returns 0 for some valid pixels. In
  patches fully inside the mosaic that was 1.2 % of pixels on average (521 of 1407 examples above 1 %; sample of 2000). Now only zero
  regions that touch the border and cover ≥ 0.5 % of the patch are invalid.
- Tests: reparameterisation compared in float64 (1e-10); einsum subscripts; a 1e-12 tolerance in the mix test. 23 tests pass.

**(a) Jacobians: pass.**

| term | max relative error |
|---|---|
| pixel Jacobian (n 14 400) | 1.1e-5 (median 1.6e-10) |
| tilt prior, H / g | 1.4e-9 / 1.0e-10 |
| height prior, H / g | 4.9e-5 / 2.8e-5 |
| assembly, H / g | 1.2e-15 / 9.1e-15 |

Residual Jacobian vs a finite difference of about 1 px: median 1.8e-4, p95 0.026 (n 57 600). Smaller steps give larger differences
(median 0.0024, p95 0.16), because the bilinear features change slope at cell borders.

**(b) Oracle (true features, σ 9.15 m, 300 m, gsd 1.19 m): pass within the designed range.**
- The grid recovers every offset up to 3σ and 8° of yaw to 0.009–0.077 m, ≤ 0.016°.
- 5σ fails (29.5 m): outside the ±2σ grid.
- A single start is good up to 2σ and 4° (0.03–0.075 m). It fails at 8° yaw (10.6 m), 1.4σ + 6° (8.3 m), 2.8σ + 8° (15.8 m) and 3σ (32 m).

**(d) Speed (N 500 anchors, 320×256).**

| | time |
|---|---|
| grid, 225 hypotheses: levels 2 / 1 / 0 / final cost | 66.3 / 15.2 / 20.2 / 0.45 ms; total median 102 ms (p90 103) |
| single start | 9.5 ms |
| network, frame pair (training form / reparameterised) | 6.5 / 4.3 ms |
| Orin NX, spec-ratio bound (not measured) | 0.27–0.82 s |

**(e) Alignment at the true pose (16 val examples spread over 100–3000 m): pass.**
- The anchors' homography (reference pixel → true-pose thermal pixel) fits to ≤ 2.4e-5 px. The scene is a plane, as expected.
- In `montage_align.png`, same-coloured anchors sit on the same ground features in the thermal frame and the PAN.
- Thermal vs the PAN re-rendered at the true pose (phase correlation of gradient magnitude): shift median 0.29 px, p90 0.86 px, max 1.03 px.
- The montage also shows dark terrain saturated by the per-set stretch: 0.7 % of examples have more than 30 % of the patch at ≤ 3, all
  Pokhran-4 (sample of 2000). This is not fixed (it needs the converter).

**(c) Overfit, 100 train examples, 150 epochs (1950 steps, 5 s per epoch): pass.**

| | median error / σ | p90 / σ | median m | median rotation | within 1σ |
|---|---|---|---|---|---|
| start | 1.66 | 4.43 | 24.5 | 2.89° | 38 % |
| single start | 0.032 | 0.081 | 0.55 | 0.037° | 96 % |
| grid | 0.036 | 0.128 | 0.64 | 0.036° | 96 % |
| single, matched half (n 46) | 0.031 | 0.063 | 0.47 | 0.027° | 100 % |
| single, wide half (n 54; start p50 3.3σ) | 0.036 | 0.124 | 0.60 | 0.039° | 93 % |

The 4 examples not within 1σ are in the wide half, and the grid does not recover them either.
Curve (single, median / σ): epoch 0 2.16, 15 0.47, 30 0.22, 60 0.12, 90 0.071, 105 0.041, 149 0.032.
