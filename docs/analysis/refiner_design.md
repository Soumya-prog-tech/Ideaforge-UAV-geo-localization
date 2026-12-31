# Refiner design: PiLoT-style feature-metric pose refinement after P′'s PnP

Read and write only; nothing here was trained or run on a GPU. Sources:

- **PiLoT code**: `github.com/nudt-sawlab/PiLoT` (the official repo, "Code for PiLoT ... CVPR 2026"; the address `github.com/Choyaa/PiLoT` does not exist, the README's own clone line still names it). Cloned to `/media/soumya/Windows-SSD/geoloc/ext/PiLoT`, branch `main` @ `a27028f` (inference). The branch `train` @ `417fadd` (training, a separate code layout) is checked out next to it at `.../ext/PiLoT-train`. Paths below are `main:<path>` or `train:<path>`.
- **PiLoT v2 paper**: arXiv 2606.31098v1 (30 Jun 2026), "PiLoT v2: Pixel-to-Orthogonal Map Alignment for Free-view UAV Geo-localization". PDF at `.../ext/pilot_v2_paper/paper.pdf`. Sections are cited as §IV-B (main paper) or S§II-B (supplementary). The paper links no code. The v2 changes are not in either branch: both render 3D (3DGS / OSG) references.
- **Ours**:
  - run cf6dd8 (`pprime_high`, P′ with ca49f4's engines, n 500) and its pose logs (`sig_v_pnp_*`, PR #40);
  - `scripts/analysis/pnp_heading_offset.py` (new, this branch);
  - the refine data `feat/synth-engine` 2855bf7 (`geoloc/refine/`, `docs/analysis/refine_data.md`).

## a) How PiLoT implements it

### Feature network
- **Code:** `train:models/backbone_unet_fusion.py` `BackboneUnet` (inference copy `main:pixloc/pixlib/models/unet_fusion.py`).
- **Encoder:** `segmentation_models_pytorch.encoders.get_encoder(conf.encoder, in_channels=3, depth, weights)`, i.e. `mobileone_s0`, `encoder_depth: 3`, ImageNet weights.
- **Decoder:** a U-Net decoder (`UnetDecoder`, built from smp's `DecoderBlock`) with `decoder_channels: [128, 64, 32]`.
- **Heads,** per decoder output (3 levels):
  - descriptor head: `Conv2d(3x3) -> output_dim 32`;
  - confidence head: `Conv2d(1x1) -> 1` + sigmoid (`compute_uncertainty: true`).
- **Normalisation:** features are L2-normalised along channels (`PiLoT._forward`, `normalize_features: true`).
- **Shared weights:** query and reference go through the same network, concatenated in the batch (`train:models/PiLoT.py:367-368`).
- **Inputs:** RGB resized to 512 (`resize: 512, crop: 512`).
- **Pins:** `smp==0.3.3`, `timm==0.9.2` (`main:requirements.txt`). Neither branch calls MobileOne's reparameterisation (no `reparameterize` anywhere).
- **Unused:** `train:models/GATs.py` (graph attention over reference features) is off (`train_GAT: false`).
- **Paper:** S§II-A, Table S-I describes the same network.

### Geo-anchors: sampling and projection
- **Inference** (`main:main.py:618 back_project` → `main:pixloc/utils/get_depth.py:521 sample_3d_points`):
  1. Render RGB + depth at the prior pose.
  2. Pick 500 random pixels (`refine_conf.num_samples`, default 500) with depth in [1, 5000] (ECEF) and optional black-background and edge masks.
  3. Back-project them with the render's K and pose.
  4. Scale by `mul` (0.001), subtract an origin, then subtract the bounding-box centre `dd` of the points; poses are shifted to match (numerical conditioning).
- **Training** (`train:dataset/training_generation.py:25 generate_refer_info`):
  1. The reference is another frame of the same synthetic sequence (±200 / ±100 frames, else random within ±50).
  2. 10,000 reference depth pixels (depth ≤ 2000) are back-projected and projected into the query.
  3. A point is kept if query depth agrees within 0.1 % and the reference re-projects within 1 px. Points outside the query are allowed up to 30 %.
  4. A pair needs ≥ 800 valid points; 800 are saved.
  5. The loader samples `num_samples` 500 (`train:dataset/base_loader.py:301`) and uses every 5th (`'aligned_vertex': points3D[::5]`, i.e. 100) in training.
- **Projection:** pinhole `project_p3d` with an in-image validity test; feature lookup by `grid_sample` (bilinear, `align_corners=True`) with an interior margin of 4 px (`interpolate_feature_map`, `train:models/PiLoT.py:151`).

### LM optimiser: residuals, Jacobians, damping, levels / iterations
- **Residual** per anchor P and hypothesis m: `r = F_q(π(K_q, T_m P)) − F_r(π(K_r, T_r P))`, both L2-normalised descriptors (`main:pixloc/pixlib/geometry/costs.py:200 residual_jacobian_batch_quat`; training `train:models/PiLoT.py:179 run_photometirc_constraint_fusion`). This is paper eq. (1).
- **Robust weight:** Barron α = 0 with scale c = 0.1 (`cost_fn: scaled_barron(0, 0.1)`, `train:utils/geometry/losses.py`). The paper text says Huber (§IV-C eq. 2); the code uses Barron.
- **Per-anchor weight:** `w_loss · valid · c_q(p_q) · c_r(p_r)`, i.e. the two confidence maps sampled at the two projections.
- **Jacobian:** `J = J_f · J_proj · J_pose`.
  - `J_f`: feature gradient by central differences of ±1 px (`interpolate_feature_map(..., return_gradients=True)`).
  - `J_proj`: `diag(fx, fy) · [[1/z, 0, −x/z²], [0, 1/z, −y/z²]]`.
  - `J_pose = R · [−[P]× | I]`: rotation columns first. `costs.py:256-258`; training `train:utils/geometry/wrappers.py:280 J_transform` returns `[J_rot, J_t]`.
- **Normal equations:** `g = Σ w Jᵀr`, `H = Σ w JᵀJ` per hypothesis.
- **Step and damping:**
  - The step is `Δ = (H + D)⁻¹(−g)`, then `T ← T @ Pose.from_aa(Δ[:3], Δ[3:])`, a right-multiplied update (`train:models/learned_optimizer.py:109-110`; inference `main:pixloc/pixlib/models/learned_optimizer.py:250-255`). The paper writes `exp(Δξ)·T` (§IV-E eq. 9).
  - With `trainable: false` (the released train config), D is the fixed `tikhonov_matrix` 0.1·I.
  - The damping net (`DampingNet`, `log_range [-6, 5]`, λ = 10^(min + sigmoid(c)·(max − min)) times diag(H)) is used only when `trainable` is true.
  - Training solves on the CPU (`A.cpu()`, Cholesky; on failure it drops into `ipdb.set_trace()`, `train:models/learned_optimizer.py:70-90`).
  - Inference calls the closed CUDA function `direct_abs_cost_cuda.optimizer_step_cuda(g, H, 0.1, mask)`.
- **Levels and iterations:**
  - Training unrolls `scales: [2, 2, 1, 1, 1, 0, 0, 0, 0]`, one GN step per entry (9 steps, coarsest first).
  - Inference runs 2, 3 and 4 iterations on levels 2, 1 and 0 (`main:pixloc/localization/base_refiner.py:229 n_iters = {0: 4, 1: 3, 2: 2}`): the same 9 steps.
  - The paper says the same (§V-A "2, 3, and 4 iterations").
- **Closed CUDA kernel:** the deployed residual/Jacobian and step are in `DirectAbsoluteCostCuda/direct_abs_cost_cuda.*.so`: prebuilt binaries only, "To rebuild from source ... use the internal build system" (`main:DirectAbsoluteCostCuda/setup.py`). They are x86-64 ELF for CPython 3.8 / 3.9 / 3.10, with PTX for `sm_86`. Exported symbols: `residual_jacobian_batch_quat_cuda`, `optimizer_step_cuda` (+ `_v2`, `_v3`).
- **PyTorch versions:**
  - `costs.py:DirectAbsoluteCost2.residual_jacobian_batch_quat` has the same signature as the CUDA kernel.
  - `main:pixloc/pixlib/geometry/optimization.py:optimizer_step` is a PyTorch step (0.1·I + CPU Cholesky).
  - The PyTorch loop in `main:pixloc/pixlib/models/base_optimizer.py:115,153` calls `residual_jacobian` / `residual_jacobian_batch`, which do not exist on `DirectAbsoluteCost2`. **That path cannot run as released.**
- **Temporal terms (inference only):**
  - previous-frame features, weight `ratio_last` 0.5;
  - a keyframe prior with λ 1e-3 when `prior` and the level has 4 iterations (`main:.../learned_optimizer.py:210-243`).

### Multi-hypothesis sampling and pruning
- **v1 code** (`main:pixloc/utils/get_depth.py:379-500`), Euler (pitch, roll, yaw) + translation grids:
  - First frame (ECEF): yaw {0, ±2, ±4, ±6, ±8}° × translation {0, ±5, ±10} m in x and y (`generate_translation_grid`, steps applied on the ECEF axes, not local E/N) = 9 × 25 = **225**.
  - Later frames: pitch × yaw from {0, ±1, ±3, ±5, ±7, ±9}° = **121** at the previous position.
  - The config key `num_init_pose: 64` is stored (`main:main.py:239`) and never used on this path.
- **Pruning:** after the coarsest level (the stage with `num_iters == 2`), keep the `num_filter_pose` 32 lowest-cost hypotheses (`main:.../learned_optimizer.py:263-275`).
- **Answer:** the lowest final cost among non-failed hypotheses (`main:pixloc/localization/base_refiner.py:156`).
- **v2 paper** (S§II-C): x, y ±10 m in 2 m steps (11 × 11) × yaw {±1, ±3, ±5, ±7, ±9}° (no 0) = **1210**, top **128** kept after the coarse level. Ablation (S-Table VI): joint (x, y, ψ) beats ψ-only and (x, y)-only.

### Unrolled training loss
- **Code** (`train:models/PiLoT.py:438 loss`):
  - Per unrolled step i: `err_i = mean_j barron_{1,2}(‖π(T_i P_j) − π(T* P_j)‖²)/4` over anchors visible at the true pose, clamped at 50.
  - `success = err_i < success_thresh(3) × (number of steps − i)`; step i's loss averages err over the successful samples (the first step counts all).
  - The total averages the steps.
- **Paper:** S§III-C eq. 8 ("averages the reprojection losses over all unrolled steps").
- **Confidence maps** have no label; they are trained through this loss (§IV-F).
- **Perturbation** (`train:utils/utils.py:90 generate_random_aa_and_t`): rotation about a random axis of 5–15°; translation in a random 3D direction, applied in the camera frame (`base_loader.py:352-355`).
  - The released config sets 0.0005–0.0015 at `mul` 0.001, i.e. **0.5–1.5 m**.
  - The paper says **5–15 m** (§V-A, S§III-B). They disagree.
  - One hypothesis per training sample (`num_init_pose: 1`).
- **Schedule:** Adam lr 1e-3, StepLR (config: step 5, γ 0.25; paper: every 10 epochs), 30 epochs, batch 8 per GPU (config) / 12 per GPU on 8 RTX 4090 (paper S§III-D).
- **Augmentation:** PASTA spectral augmentation + imgaug (`base_loader.py:162`).

### Inference speed (paper only; the repo has no timing)
- **FPS (Table II):** PiLoT 28 FPS, v2 17 FPS, on an RTX 5090 (§V-A).
- **v2 per-frame times (S-Table III):**

  | stage | time |
  |---|---|
  | TDOM/DSM crop (separate thread) | 13.17 ms |
  | back-projection | 3.84 ms |
  | feature extraction | 8.44 ms |
  | optimiser | 43.82 ms |
  | post-processing | 2.67 ms |
  | **pose thread total** | **60.51 ms** |

- **Inside the v2 optimiser (S-Table IV):**

  | part | time |
  |---|---|
  | residual / Jacobian | 29.45 ms |
  | — of which fused visual kernel | 1.32 ms |
  | — of which range / gravity priors | 17.88 ms |
  | — of which visual–sensor assembly | 8.58 ms |
  | cost-only re-evaluation | 7.12 ms |
  | batched 6×6 LM solve | 2.22 ms |

## b) What PiLoT v2 changes, and where each maps in our code

| v2 change (paper) | what it does | our code |
|---|---|---|
| TDOM + DSM crop instead of mesh rendering (§IV-B, S§II-B, S-Fig. 1) | (1) cast the 4 image-corner rays of the prior pose and take the point most consistent with the DSM (`argmin_s |z_ray(s) − h_DSM|`); (2) the 4 points give a quadrilateral footprint; (3) warp TDOM, DSM and the E/N coordinate grids from that quadrilateral to a rectangle with **one homography**, so the 4 layers stay pixel-aligned; (4) anchors = (x_m, y_m, D) at sampled valid pixels. DSM is never a network input (S-Table I). | We cut **north-up** 640 px PAN patches (`geoloc/refine/convert.py`, synth 2855bf7). Corner rays are cast only to **z = 0** (`geoloc/refine/geometry.py ground_points`; record field `ground_height_m 0.0`). A DEM surface exists (`geoloc/geometry/dem_height.py load_dem / height_above_ground`, Copernicus GLO-30 in `data/dem`). The serve path warps the *query* to the map (`geoloc/normalize.py normalize_image`), the opposite direction. **New:** a warp of patch + DEM + E/N grids into the prior's view. |
| Gravity prior (§IV-D eq. 3, S§II-D) | `r_imu = R(T_m)ᵀγ_W − γ_imu`: constrains roll / pitch, not yaw; fused as `H += α_grav H_grav`, `g += α_grav g_grav`, α from relative gradient magnitudes, down-weighted when the residual is large (S eq. 5-6) | γ_meta from the metadata pitch / roll through the official attitude (`geoloc/geometry/attitude.py rotation_world_to_camera_official`; serve row parsing `geoloc/serve/row.py meta_series`). The boresight in `camera.boresight_deg` applies. |
| Single-point laser range prior (§IV-D eq. 4-6) | the centre ray's range point should lie on the DSM: `r = z − D(x, y)` | No rangefinder in the problem statement. The available quantity is camera height: metadata `alt` (above take-off) + take-off ground height (`geoloc/geometry/dem_height.py takeoff_height`; `geometry.height: dem_agl`). P′'s PnP already uses a height prior (`geoloc/verify/pnp.py`: `h0` = metadata alt, rule `max_h_frac`). A direct residual on the camera height replaces the range term; it needs no ray–DSM search. |
| Cross-view training (§III-A, §IV-F, S§III-A/B) | 1.125 M oblique-to-orthographic pairs (375 sequences, each orthophoto reference used ≤ 5 times) mixed per epoch with 50,000 oblique-to-oblique pairs from the v1 set; ablation (Table IV): median 2.438 → 1.458 m | Our pairs are thermal query vs PAN map (cross-modal and cross-view): 40,000 synthetic Pokhran examples (`geoloc/refine/dataset.py RefineDataset`; train 32,113 / val 4,177 / test 3,710). We have no oblique-to-oblique set and no RGB. |
| Multi-hypothesis in (x, y, ψ) (§IV-E, S§II-C) | 1210 seeds, top 128 after the coarse level | New: the grid below, scaled by σ. |
| Two threads (S§IV) | the crop is made for upcoming frames while the current one is localised | Not applicable: frames are independent, one at a time within the 29 s limit (`bench/core/runner.py`). |

## c) Our design

### Inputs
- **Query:** the thermal frame after pipeline normalisation: the prepared fine frame (undistorted to `K_new`, CLAHE; `geoloc/serve/locator.py frames` → `prepare_frame(..., "clahe", serve.clahe)`). Its K is `K_new`, with the principal point at the image centre.
- **Map:** the Cartosat PAN patch (the refine data: 640×640 north-up from the Pokhran mosaic `pan_mosaic_056` at the 512-crop GSD rule; at serve time, the preprocess map `map/map_gray.tif`) + Copernicus DEM heights at the patch pixels.
- **Start pose:** the PnP pose P′ already computes and now logs: `sig_v_pnp_rv_*` (world→camera rotation vector), `sig_v_pnp_e/n/h_m`, `sig_v_pnp_fx..height`. Where the precision chain refined it: `sig_v_prec_ref_rv_*`, `sig_v_prec_ref_h`.
- **cf6dd8 coverage:** 488 / 500 frames have a solve; 485 were accepted (`pose_log_check.py`; R0 rebuilt from metadata within 6.2e-14°).
- **Terrain:** cf6dd8 runs on flat ground (`geometry.attitude_model: official` only; no `geometry.height: dem_agl`), so its PnP heights are above the take-off datum on z = 0.

### Priors
- **Tilt:** metadata pitch / roll as a gravity-direction residual, gated as in v2.
  - P′'s PnP disagrees with the metadata by an optical-axis angle of median 0.75°, p95 2.02°, max 9.62° (n 485).
  - Body offsets: `d_pitch` mean +0.51° (SD 0.79), `d_roll` mean −0.23° (SD 0.82).
- **Yaw:** loose (no yaw prior term in v1). The section below has the numbers.
- **Height:** metadata altitude + DEM (camera height above the datum).
  - On cf6dd8 (flat ground) the PnP height exceeds the metadata altitude by median +2.46 % (mean +3.22 %, p5 +0.81 %, p95 +8.71 %, range −5.36 to +11.69 %; n 485).
  - The prior's width must allow that. Whether the offset shrinks with the DEM is open (e).

### Heading: metadata yaw is biased on this set
- **Coarse search** (cf6dd8, coarse rotation grid {−4, −2, 0, +2, +4}°, n 485 accepted solves): +2° on 213 frames, +4° on 141, 0° on 75, −2° on 32, −4° on 24.
  - That is 354 positive vs 56 negative.
  - The 500-frame count from the same run: +2 213, +4 143, −2/−4 57.
- **Per-frame offset implied by the PnP rotation:** image-top azimuth of the solved R minus that of R from the metadata alone (`scripts/analysis/pnp_heading_offset.py`, n 485):
  - median **+1.93°**, mean **+1.78°**, SD 2.14°;
  - p1 −4.23°, p5 −2.60°, p95 +5.38°, p99 +7.08°;
  - min −7.13°, max **+7.70°**.
- **Offset magnitudes:** 258 frames exceed 2°, 56 exceed 4°, 14 exceed 6°, none exceeds 8°.
- **Precision chain:** the refined pose gives the same distribution (mean +1.78°, p99 +7.01°).
- **PnP vs the coarse offset:** the PnP offset minus the coarse candidate's offset has mean +0.07°, SD 1.65°, range −7.91° to +7.35°; correlation with the coarse offset 0.703.
- **By altitude band (median, p5..p95):**

  | band | n | median | p5..p95 |
  |---|---|---|---|
  | 100–600 m | 188 | +1.97° | −3.44..+6.31° |
  | 600–1200 m | 154 | +2.30° | −0.63..+5.51° |
  | 1200–2000 m | 114 | +1.65° | −2.20..+4.85° |
  | 2000–3000 m | 29 | **−0.34°** | −1.96..+1.59° |

- **Scored subset** (answers within 1σ, n 335): median +1.98°, range −4.18..+7.70°.
- **Caveats:**
  - The PnP rotation is itself an estimate; the true attitude of these frames is unknown.
  - The kit metadata has no flight ID, so the A1 per-flight check (CLAUDE.md) cannot be repeated here.
  - The 2000–3000 m band (n 29) differs from the rest.
- **Sizing:**
  - Yaw hypotheses **centred on the PnP yaw** absorb the bias.
  - A span of ±8° in 2° steps (9 values, PiLoT's own first-frame yaw grid) also covers every observed metadata-vs-PnP disagreement (max |offset| 7.70°), in case PnP's yaw is the wrong one.
  - Centred on the metadata yaw instead, the grid would have to cover at least −7.1..+7.7°.
- **Prior:** no yaw prior term (v2's gravity term does not constrain yaw either, S§II-D).

### Hypothesis grid
- **Grid:** around the PnP pose in local ENU, (x, y) offsets in units of the frame's σ (`bench.metrics.score.sigma_m`) × yaw offsets.
- **Initial setting** (to be tuned on synthetic data, e): x, y ∈ {0, ±0.5, ±1, ±1.5, ±2}σ (81) × yaw {0, ±2, ±4, ±6, ±8}° (9) = 729 seeds; keep the best 64 after the coarse level.
- **Why ±2σ** (cf6dd8, answered frames, n 467): P′'s final error is median 0.73σ, p90 1.46σ, p95 1.74σ, p99 2.49σ, max 6.08σ. 129 exceed 1σ, 10 exceed 2σ, 4 exceed 3σ, 1 exceeds 5σ.
- **Error by band:**

  | band | n | median | p95 | median error |
  |---|---|---|---|---|
  | 100–600 m | 189 | 0.84σ | 1.82σ | 8.1 m |
  | 600–1200 m | 147 | 0.57σ | 1.32σ | 8.2 m |
  | 1200–2000 m | 106 | 0.66σ | 1.87σ | 14.7 m |
  | 2000–3000 m | 25 | 0.91σ | 2.00σ | 28.3 m |

### Our patches, warped into the prior's view at load time
- **From** the 640 px north-up patch (`geoloc/refine/dataset.py`, which already perturbs first and cuts 512 around the perturbed footprint):
  1. Cast the prepared frame's 4 corner rays (K_new) at the prior pose onto the DEM surface (z = 0 while `ground_height_m` is 0).
  2. Fit the homography from that quadrilateral (patch pixels) to the query-shaped rectangle.
  3. Warp the PAN patch, the DEM heights and the E/N grids with it.
  4. Sample anchors as (E, N, DEM) at valid warped pixels (500, as PiLoT).
- **Pixel-centre convention:** the warp uses the same convention check (a) of `docs/analysis/refine_data.md` verified (shift median 0.106 px, n 200).

### Perturbation mix (training)
- **Half matched to P′'s real errors:**
  - Position: resample P′'s answered err/σ (the 467 values above) with a uniform direction.
  - Height: ×(1 + dh) with dh from the PnP-vs-metadata height distribution.
  - Tilt and yaw: P′'s real attitude errors cannot be measured on real frames (no true attitude), so they come from a synthetic run with the new pose logs (e, step 5). Until then: tilt N(0, 1°) per axis, yaw from the PnP − coarse residual (SD 1.65°).
- **Half wide:**
  - position uniform in a disc of radius 5σ (`PerturbConfig.k` 5, as now);
  - yaw ±8° (now ±3°);
  - pitch / roll ±2° (as now);
  - height ±5 % (as now).

### Network
- MobileOne-S0 (first 3 stages, ImageNet) + U-Net decoder [128, 64, 32] → per level a 32-dim L2-normalised descriptor + a 1-channel sigmoid confidence. This is PiLoT's `backbone_unet_fusion` configuration.
- Inputs are single-channel (thermal, PAN); smp's `get_encoder(in_channels=1)` adapts the first convolution.
- Weights are shared between query and map, as in PiLoT. A modality-specific stem is an open question.

### Optimiser
- Feature-metric residual + gravity residual + height residual, weights fused as in v2 (S eq. 5-6).
- LM with 9 steps: 2 / 3 / 4 iterations on levels 2 / 1 / 0.
- Barron (α 0, c 0.1) robust weight, confidence-weighted.
- Batched over the hypotheses on the GPU; lowest final cost wins.

## d) Reuse vs rewrite

**License.**
- The code is MIT, © 2026 Saw Lab, NUDT (`main:LICENSE`, also on `train`). Copied files must keep the copyright and permission notice.
- The README badge says "Saw Lab" license; the LICENSE file and GitHub say MIT.
- The data and pretrained checkpoints (`choyaa/PiLoT-data` on Hugging Face, `license: other`, gated) are "for non-commercial research or education only. Do not redistribute". We use **no PiLoT data or weights**, only code.
- The encoder's ImageNet weights come through smp / timm; their license is not checked yet (e).

| PiLoT part | decision | why |
|---|---|---|
| `train:utils/geometry/losses.py` (`barron_loss`, `scaled_barron`, `scaled_loss`) | take as-is | small, generic |
| `train:models/backbone_unet_fusion.py BackboneUnet` (encoder + `UnetDecoder` + heads; drop the mask / box / key-value parts) | take, trim | it is the network we want; needs `segmentation_models_pytorch` (not in our venv) |
| `train:models/PiLoT.py interpolate_feature_map`, `project_p3d`, `run_photometirc_constraint_fusion`, `loss` | take, change | add the hypothesis batch (training uses 1), the gravity / height residuals, our camera conventions |
| `main:pixloc/pixlib/geometry/costs.py DirectAbsoluteCost2.residual_jacobian_batch_quat` | take as the reference for the batched residual / Jacobian | the only readable equivalent of the closed CUDA kernel |
| `train:models/learned_optimizer.py` / `main:.../optimization.py optimizer_step` | rewrite | CPU Cholesky with a `ipdb.set_trace()` on failure; we solve the batched 6×6 systems on the GPU |
| `train:utils/geometry/wrappers.py Pose / Camera` | do not take | we have our own conventions (`geoloc/geometry/attitude.py`, `geoloc/refine/geometry.py`); mixing two pose libraries invites sign errors |
| `train:dataset/*` (Mapscape loader, `training_generation.py`), `main:main.py` (two-process render / localise), renderers (`pixloc/utils/gs3d`, `citygs`, OSG), ECEF transforms, `target_indicator.py`, `GATs.py` | do not take | mesh / 3DGS specific or unused; our loader is `geoloc/refine/dataset.py` |
| `DirectAbsoluteCostCuda/*.so` | cannot use | closed, x86-64 only (Jetson is aarch64, sm_87) |

**New code:**
- the warp into the prior's view (patch + DEM + E/N grids);
- anchor sampling from it;
- the σ-scaled hypothesis generator in local ENU, with pruning;
- the gravity and height residuals;
- the training loop (unrolled 9 steps, PiLoT's loss);
- a serve-side stage after the precision chain's refine (`geoloc/verify/precision.py run_chain`), logging-only first, answers unchanged until it is evaluated;
- the evaluation scripts.

**Jetson:**
- **Network:** ONNX → TensorRT as `geoloc/accel/trt_dinov2.py` does for DINOv2 (TensorRT 10.3 on the team image). MobileOne's training-time branches should be reparameterised before export; PiLoT never does this (e).
- **Optimiser:** stays in PyTorch on the GPU (not exported); the features come from the engine.
- **Solve:** v2's batched LM solve is 2.22 ms on an RTX 5090; PiLoT's training solve is on the CPU.
- **Budget:** P′'s per-frame time on cf6dd8 is median 4.96 s, max 27.58 s, against the 29 s limit. The refiner's time on the Orin NX has to be measured (e).

## e) Open questions and build plan

**Open questions**
1. **Convergence basin:** the success rate vs initial offset (σ, yaw) decides the grid spacing (0.5σ, 2° assumed above). Measure it on the synthetic val split.
2. **P′'s real attitude errors:** needs a synthetic P′ run with the pose logs (the earlier `geom_syn_pokhran3` 3b2da4 predates them).
3. **DEM:** does the synthetic Pokhran data carry terrain? Its records say `ground_height_m 0.0`. Does P′'s +2.5 % height offset vanish with `geometry.height: dem_agl`?
4. **Shared vs modality-specific stem** for thermal vs PAN.
5. **Dependencies:** `segmentation_models_pytorch` and `timm` in the team image (they also go to the Jetson image), or a vendored MobileOne + decoder. Also the license of their ImageNet weights.
6. **MobileOne reparameterisation** before the TensorRT export: does smp 0.3.3's encoder provide it?
7. **Kaggle:** training there means putting the 12.39 GB refine data into a private Kaggle dataset. It is derived from organiser imagery (team use only), so this needs the team's decision.
8. **Yaw by band:** the 2000–3000 m band's offset (median −0.34°, n 29) differs from the rest. Is this one flight?

**Build plan**
1. **Loader** (`geoloc/refine/dataset.py`): warp into the prior's view (patch + DEM + E/N), 500 anchors, the perturbation mix of (c). Test: projecting the warped patch at the true pose matches the frame (check (a) style), and anchors re-project within 0.5 px.
2. **Network** (`geoloc/refine/net.py`): the PiLoT backbone, single-channel inputs, 3 levels × (32 + 1). Tests: shapes, normalisation, ONNX export round trip.
3. **Optimiser** (`geoloc/refine/lm.py`): batched residual / Jacobian (port of `costs.py`), gravity + height residuals, GPU 6×6 solve, hypotheses + pruning. Tests: analytic Jacobian vs finite differences (as PiLoT's `main:pixloc/pixlib/geometry/check_jacobians.py`), convergence on a synthetic textured plane from known offsets.
4. **Training on Kaggle:** unrolled 9 steps, PiLoT's loss, 30 epochs, Adam 1e-3; split by block as now (train / val / test).
5. **Synthetic evaluation** on the test split: position and attitude error vs the start pose, success vs initial offset, hypotheses kept, time per frame.
6. **Real evaluation** from cf6dd8's PnP poses: an offline replay that cuts the map at each logged pose (`sig_v_pnp_*` / `sig_v_prec_ref_*`), runs the refiner, and scores against the truth only. Compare with cf6dd8's answers (4121 points) through `precision_offline.py`-style scoring; no change to answers until then.
7. **Jetson:** TensorRT engine for the network, optimiser timing on the Orin NX, the serve-side stage behind a config switch (default off).
