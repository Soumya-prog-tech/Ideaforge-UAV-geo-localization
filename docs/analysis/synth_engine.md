# Synthetic thermal ↔ PAN pair engine and real held-out eval harness

Branch `feat/synth-engine` (worktree `../interiit15.0-synth`, from `feat/mind-rerank` 40d944e). No model is trained here.
Code: `geoloc/synth/{render,sensor_stage,engine,heldout}.py`, `geoloc/synth/lwir_gen/` (vendored generator),
`scripts/synth_engine.py`, `configs/synth/engine.yaml`, `scripts/eval_arch/{harness,plugins}.py`; tests
`tests/test_synth_engine.py` (15), `tests/test_eval_arch.py` (6).

## 1. Inventory (2026-11-27, after `git fetch --prune`)

| Item | Where | In git? |
|---|---|---|
| Renderer of `benzene-ir/ideaforge-pokhran-generated-dataset-3` (`alt_sim`: real camera + sensor stage) | not found | **No.** No `alt_sim` in any branch; the earlier inventory (`analysis/synthetic-inventory` 78c28f2, `docs/analysis/synthetic_inventory.md`) found the same |
| Pokhran-3 dataset | HF `benzene-ir/ideaforge-pokhran-generated-dataset-3` @ 201a8aa (2026-11-19), private | data only |
| Pseudo-LWIR generator, inference package | `origin/pseudo-rgb-lwir-generator`, folder `pseudo_lwir_generator/` (f1cbc4c, 157ead3) | yes; now vendored as `geoloc/synth/lwir_gen/` (unchanged copy of `lwir_gen/`) |
| Generator weights | HF `MAOW-ir/pseudo-rgb-lwir-generator` @ f0ffa9af (2026-10-28), `rgb2lwir_r7_fp32.pt`, 129,883,825 B | no (private HF); downloaded to `data/models_lwir_gen/` |
| Generator training code, physics sensor model | `origin/AK_coarse_finetune_thermal_generator`: `rgb2lwir/` (train_v6.py, dataset_a.py, convert_map.py …), `uav_pseudo_ir/…/{sensor,physics,pipeline,geometry,materials,pairs}.py`, `PSEUDO_IR_PROJECT_LOG.md` | yes, on that branch |
| DINOv2 ViT-B/14 (generator's frozen feature branch) | torch hub `facebookresearch/dinov2`, `dinov2_vitb14_pretrain.pth` | no; fetched to `~/.cache/torch/hub/checkpoints/` |

Facts about the weights:
- The checkpoint loads into the vendored `LWIRGenerator` with all keys matched: 32.5 M parameters, `arch` dino_v6, `iter` 6000.
- It is R7_lr1e4 at checkpoint 6000 (PROJECT_LOG §5.17: "Best generator: runs_rgb2lwir/R7_lr1e4/ckpt_006000.pt").

**What the generator was trained on** (PSEUDO_IR_PROJECT_LOG §5.12–5.17):
- NUDT Thermal-UAV RGB-T pairs (Changsha), including the MINIMA-aligned pairs, and the NUDT thermal mosaics;
- Caltech aerial RGB-T (validation flights removed);
- the IR-500K aerial sets: VisDrone, DUTUAV, AVIID;
- Sentinel-2 [NIR, NDVI, NDWI] channels warped onto the NUDT pairs and mosaics.

**It does not include ideaforge_high or ideaforge_d1 frames:**
- R7 is a continuation of R6_full and finished 2026-10-28.
- The d1 frames reached HF on 2026-11-05 and the Pokhran frames on 2026-11-18.
- The log names no ideaforge frame in any training set.
- Its first ideaforge use is §5.24–5.25 (2026-11-05/08): a PAN map conversion and a realism measurement on the d1 dev frames ("no model trained yet").

**The Pokhran-3 renderer conditions on ideaforge_high** (its `camera.json`; its card says "leakage accepted"):
- Its donor frames are the 500 real Pokhran frames.
- Altitude = donor × lognormal(0.08).
- Yaw is 50 % uniform, otherwise donor ± 10°.
- Pitch and roll are donor ± 1° / 2°.

This engine does not copy that: see §2.

The generator's input domain:
- It was trained on RGB.
- The engine feeds the PAN view replicated to 3 channels, scaled to mean 93 (§5.24 used "mean 93 like training" for its own PAN conversion; `generator_input_mean`).
- Source flag `nudt` (satellite/aerial); conditions `day` (p 0.6) or `night`.

## 2. Engine

**Maps** (`configs/synth/engine.yaml`): the serve maps of the two real sets, single-band (PAN).

| Map | Source | GSD | Zone |
|---|---|---|---|
| high | Pokhran 7-patch map, `data/high_altitude_run/preprocess/map` | 1.2 m | EPSG:32642 |
| d1 | `../artifacts/serve_worktree_leftovers/.../pan_final/preprocess/map` | 1.2 m | EPSG:32643 |

**DEM.** Copernicus GLO-30, reprojected once to the map zone at 30 m with a 5 km margin (`build_dem`):
- high: tiles N26/N27 E071, giving `synth_high_dem_utm.tif`, heights 145–254 m (1–99 %);
- d1: tiles N18/N19 E072/E073, giving `synth_d1_dem_utm.tif`, heights 0–418 m.
- The N26 E071 tile and the three N18/N19 E072/E073 tiles were downloaded on 2026-11-27 from the public AWS bucket.

**Geographic split.**
- 1 km UTM blocks with ≥ 50 % map data, split 80 / 10 / 10 by a seeded permutation (seed 0).
- Blocks whose square is within the nadir footprint radius of a real held-out frame are forced into test first.
- A sample belongs to the block of its image-centre ground point.

| Map | Blocks | train / val / test | Forced test | Real held-out frames |
|---|---|---|---|---|
| high | 1881 | 1505 / 188 / 188 | 77 | 140 |
| d1 | 589 | 471 / 59 / 59 | 6 | 123 |

**Leak guard.**
- A train or val frame whose rendered footprint touches a forced-test block is redrawn (`leak_redraws`).
- Forced-test blocks are zeroed and marked invalid in train and val search crops (`masked_forced_frac`).
- Non-forced test blocks can appear in a train or val footprint; their share is `foreign_frac` per sample.

**Pose.**
- Image-centre ground point uniform in a block of the split.
- AGL log-uniform in 100–3000 m, above the DEM under the camera.
- Pitch, roll and yaw taken jointly from one real **dev** frame (360 high + 377 d1; never a held-out frame), plus N(0, 0.5°), N(0, 0.5°) and N(0, 5°).
- The camera centre is solved so that the centre ray (pixel W/2, H/2, as `image_centre_ground_point`) meets the DEM at that point.

**Camera.** The real intrinsics and distortion of the map's set (one camera per set; 320×256):
- high: fx 202.4, k1 −0.278;
- d1: fx 200.3, k1 −0.257.

**Rendering.**
- Every pixel's ray, with the distortion removed (`cv2.undistortPointsIter`, 1e-14), is rotated with `geoloc.geometry.attitude.camera_to_world` (official definition, ENU, grid convergence).
- The ray is intersected with the DEM by a fixed-point iteration on the height.
- The map is read at the 10th percentile of the ground spacing (≥ the map GSD), rendered at 2× (640×512), then area-downsampled.

**Thermal.**
- The R7 generator runs on the 640×512 PAN view.
- Then the sensor stage (`geoloc/synth/sensor_stage.py`), all parameters drawn per sample and stored:
  - polarity inverted with p 0.5;
  - Gaussian blur, σ 0.3–1.2 px;
  - vignette ±6 %;
  - smooth non-uniformity up to 5 %;
  - column fixed-pattern noise up to 1.2 % (rows half that);
  - noise 0.2–1.2 %;
  - counts set to p1 + span × x, with (p1, span) taken from a real dev frame's 1st percentile and p99 − p1, span × U(0.8, 1.25).
- Output: 16-bit PNG.

**Search crop.**
- The map around a prior uniform in the 5 km disc of the truth, with half side = 5 km + the footprint radius, clipped to the map.
- Longer side 1024 px; GSD = max(map GSD, side / 1024).
- 0.5–99.5 % stretch, then gamma U(0.7, 1.4), contrast U(0.85, 1.15), offset U(−0.05, 0.05).
- Band weights do not apply: both sources are single-band PAN.

**Per sample** (tar shards of 1000, key `<map>_<split>_<index>`):
- `thermal.png`: uint16;
- `pan.png`: the rendered map view;
- `search.png` (or `.jpg` when `search_jpeg_quality` > 0) and `search_valid.png`;
- `corr.npz`: at 1/8 resolution, a 32×40 grid at u = 8i + 3.5, v = 8j + 3.5, holding:
  - the search-crop pixel `px`;
  - the ground point `enz` relative to the crop corner;
  - `ok`;
- `json`: pose, camera, sensor and style parameters, crop bounds, GSD and prior, split, block, seed, timings.

Each run also writes `manifest_<map>-<split>-<start>.parquet` and `run_<…>.json` (config, commit, timings, bytes).

**Determinism.** The seed of sample i of split s is `default_rng([seed, split_id, i])`; generator GPU non-determinism aside.

### Verification (CPU)

- **Unit tests** (`tests/test_synth_engine.py`, 15 passed), on a fake map and DEM (slope + hills):
  - The rotation equals `rotation_world_to_camera_official` (1e-12).
  - The camera sits h above the DEM, and its centre ray meets G (< 1e-3 m).
  - Ray-cast points lie on the DEM (≤ 0.05 m).
  - `cv2.projectPoints` of the cast points returns the pixels (< 1e-6 px; 4 attitudes × h 100 / 3000 m).
  - The sensor stage is deterministic, and inverts with polarity.
  - The split is 116 / 14 / 14 of 144 and seeded.
  - End to end: shapes; reprojection of the stored float32 correspondences < 0.05 px; the rendered view correlates > 0.9 with the analytic texture at the correspondences; no forced-test ground in a train frame; same index gives the same sample.
  - The forced-test mask in crops.
  - The shard round trip.
- **Convention check on real frames** (d1 dev, n = 377; `lat_sc/lon_sc` is the camera position there).
  - Ray-casting the image centre from the metadata pose onto the DEM lands a median 23.6 m from the truth (p90 68.1).
  - The pipeline's flat-ground pinhole projection gives 24.9 m (p90 69.6).
  - On high, `lat_sc/lon_sc` is a noised prior (median 3.47 km from the camera's ground point), so this check is d1-only.
- **Real-map CPU smoke** (generator `none`, 6 samples: 4 train, 2 test, high map):
  - Stored correspondences reproject to the 1/8 grid with median 1.7e-4 px and max 7.4e-4 px (float32 storage).
  - Map-pixel consistency: max 8.7e-5 px.
  - The montage (thermal | rendered view | search crop warped by the correspondences | overlay) is aligned.

### Throughput and disk

- **CPU, generator `none`:**
  - 0.65 s/sample (render 0.33 s, crop + correspondences 0.22 s) with 2 threads, niced, while a bench run used the machine.
  - That is about 5,500 samples/h for one process, before the ray cache only 918/h.
  - The generator's GPU time is not in these numbers; the 1000-sample smoke measures it.
- **GPU sanity run with the R7 generator** (6 high train samples, `/media/soumya/Windows-SSD/geoloc/synth/sanity_r7`; a CPU analysis job ran
  alongside with 6 threads):
  - Median per sample: render 0.30 s, generator 0.11 s, crop + correspondences 0.11 s.
  - 3,792 samples/h for the run including model loading and warm-up.
  - 4.6 MB for 6 samples, i.e. 76 GB per 100k (the generator's thermal compresses less than the `none` stand-in).
  - Reprojection max 7.4e-4 px.
  - The 1000-sample smoke (§4) gives the numbers to keep.
- **Disk, from the 4-sample train smoke** (generator `none`, so the thermal PNG size is indicative only):

| Member | Mean bytes |
|---|---|
| search.png (1024²) | 483,609 |
| thermal.png (16-bit) | 103,362 |
| pan.png | 49,325 |
| corr.npz | 21,600 |
| search_valid.png | 4,184 |
| json | 1,604 |
| **total** | ≈ 670 KB → **67 GB per 100k** |

Search-crop encodings on the 6 smoke crops (mean KB / mean abs error):

| Encoding | KB | Error |
|---|---|---|
| PNG | 582 | 0 |
| WebP lossless | 540 | 0 |
| JPEG 95 | 437 | 1.2 DN |
| JPEG 90 | 321 | 2.2 DN |

JPEG 90 (`--search-jpeg-quality 90`) gives ≈ 51 GB per 100k. The Windows SSD has 201 GB free; the root disk has 13 GB.

## 3. Eval harness (`scripts/eval_arch/`)

**Fixed real held-out sets** (`geoloc/synth/heldout.py`):

| Set | Frames | Definition |
|---|---|---|
| d1 | 123 | the locked test split (`data/processed/ideaforge_meta.parquet`, 4 region groups) |
| high | 140 | 30 held-out 500 m blocks |

How the high blocks are rebuilt:
- Their file `high_alt_split.csv` is not in git.
- Rule: blocks floor(E/500), floor(N/500) of the truth in EPSG:32642, ids sorted, `default_rng(0).permutation(87)[:30]`.
- This gives their counts, 87 blocks and 140 frames. Identity with their blocks cannot be checked without the file.

**Metrics** per set and altitude band:
- **Coarse top-1 / top-10 / in-pool at f = 0.25, 0.5, 1:** a candidate within f × the footprint radius (half the footprint diagonal at the prior) at rank 1, in the first 10, or in the pool of 50. Outputs and caches: `$EVAL_ARCH_OUT`, default `/media/soumya/Windows-SSD/geoloc/eval_arch`.
- **Matcher and answers of a run:**
  - verify saw truth;
  - median inliers on the truth candidate vs the best wrong one;
  - the chosen candidate's homography reprojection error (`sig_v_reproj_px`);
  - position error vs truth in m, and in px (m × f / alt);
  - answered / within 1σ / wrong / points.
- On real frames the only geometric ground truth is the image-centre point. Dense GT correspondences exist only for synthetic samples (§2).

**Plug-ins** (`scripts/eval_arch/plugins.py`):
- (a) A re-rank descriptor implements `describe(images, valid) → (unit descriptors, ok)`, the shape of CFOG/MIND.
  - The harness scores the run's saved pool of 50 with `cfog_rerank.best_score` at cell / fuse_div, over all 5 polarity-0 rotations × ±1 cell.
  - It fuses z(DINOv2) + α·z(desc), with α fixed by the plug-in.
- (b) A coarse extractor implements `query(ctx)` and `window(ctx)`, and the harness runs the pipeline's `coarse_search`.
  - `PixelExtractor` needs only `features(images, valid, patch_px)`, applied to the pipeline's normalised canvases and to the gray map on the stored grid's cell lattice.
  - `dinov2_w` is the pipeline's own `build_query` + stored map features: GPU, with `--check` against the saved pool.
- Built-ins: re-rank `cfog` (α 2.0), `mind` (α 3.0); extractors `dinov2_w`, `cfog_cells` (a 36-D hand-made CPU reference).
- External plug-ins: `--plugin module.path:ClassName`.

**Baselines on the held-out frames from the saved pools** (no GPU; `harness.py report`, 2026-11-27).

The DINOv2+W pools are d975c3 (high) and ecb016 (d1). "CFOG as run" is the shipped re-rank order of those runs (DINOv2 rotation ±1). The `re-rank cfog` / `re-rank mind` rows use the harness protocol (all 5 rotations); their scores were imported from scripts/analysis/mind_rerank.py score (2026-11-27), whose per-rotation scores reproduce every saved CFOG score.

<!-- eval-arch-baselines -->
### high: 140 held-out frames

Coarse: share of frames with a candidate within f x the footprint radius (f = 0.25, 0.5, 1; footprint radius median 903 m, range 133-3483 m) at rank 1 (top1@f), within the first 10 (top10@f), or anywhere in the pool (pool@f).

| method | band | n | top1@0.25 | top10@0.25 | pool@0.25 | top1@0.5 | top10@0.5 | pool@0.5 | top1@1 | top10@1 | pool@1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| DINOv2+W (d975c3 pool) | all | 139 | 91.4 % | 97.1 % | 97.8 % | 91.4 % | 100.0 % | 100.0 % | 92.1 % | 100.0 % | 100.0 % |
| DINOv2+W (d975c3 pool) | 0–600 m | 42 | 95.2 % | 100.0 % | 100.0 % | 95.2 % | 100.0 % | 100.0 % | 95.2 % | 100.0 % | 100.0 % |
| DINOv2+W (d975c3 pool) | 600–1000 m | 43 | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % |
| DINOv2+W (d975c3 pool) | 1000–2000 m | 51 | 86.3 % | 96.1 % | 96.1 % | 86.3 % | 100.0 % | 100.0 % | 88.2 % | 100.0 % | 100.0 % |
| DINOv2+W (d975c3 pool) | 2000+ m | 3 | 0.0 % | 33.3 % | 66.7 % | 0.0 % | 100.0 % | 100.0 % | 0.0 % | 100.0 % | 100.0 % |
| CFOG as run (d975c3) | all | 139 | 94.2 % | 97.8 % | 97.8 % | 96.4 % | 100.0 % | 100.0 % | 97.1 % | 100.0 % | 100.0 % |
| CFOG as run (d975c3) | 0–600 m | 42 | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % |
| CFOG as run (d975c3) | 600–1000 m | 43 | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % |
| CFOG as run (d975c3) | 1000–2000 m | 51 | 88.2 % | 96.1 % | 96.1 % | 90.2 % | 100.0 % | 100.0 % | 92.2 % | 100.0 % | 100.0 % |
| CFOG as run (d975c3) | 2000+ m | 3 | 33.3 % | 66.7 % | 66.7 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % |
| re-rank cfog (alpha 2, 5 rot) | all | 139 | 94.2 % | 97.1 % | 97.8 % | 95.0 % | 99.3 % | 100.0 % | 95.7 % | 99.3 % | 100.0 % |
| re-rank cfog (alpha 2, 5 rot) | 0–600 m | 42 | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % |
| re-rank cfog (alpha 2, 5 rot) | 600–1000 m | 43 | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % |
| re-rank cfog (alpha 2, 5 rot) | 1000–2000 m | 51 | 88.2 % | 94.1 % | 96.1 % | 88.2 % | 98.0 % | 100.0 % | 90.2 % | 98.0 % | 100.0 % |
| re-rank cfog (alpha 2, 5 rot) | 2000+ m | 3 | 33.3 % | 66.7 % | 66.7 % | 66.7 % | 100.0 % | 100.0 % | 66.7 % | 100.0 % | 100.0 % |
| re-rank mind (alpha 3, 5 rot) | all | 139 | 97.1 % | 97.8 % | 97.8 % | 98.6 % | 100.0 % | 100.0 % | 98.6 % | 100.0 % | 100.0 % |
| re-rank mind (alpha 3, 5 rot) | 0–600 m | 42 | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % |
| re-rank mind (alpha 3, 5 rot) | 600–1000 m | 43 | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % |
| re-rank mind (alpha 3, 5 rot) | 1000–2000 m | 51 | 96.1 % | 96.1 % | 96.1 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % |
| re-rank mind (alpha 3, 5 rot) | 2000+ m | 3 | 33.3 % | 66.7 % | 66.7 % | 33.3 % | 100.0 % | 100.0 % | 33.3 % | 100.0 % | 100.0 % |


Matcher and answers of run d975c3 on these frames:

| band | n | verify_saw_truth | truth_inliers_med | wrong_inliers_med | chosen_reproj_px_med | n_position | err_m_med | err_m_p90 | err_px_med | answered | within_1sigma | wrong | points |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 140 | 95.7 % | 242.0 | 13.0 | 1.1 | 139 | 9.4 | 30.3 | 2.8 | 122 | 88 | 0 | 1081.0 |
| 0–600 m | 42 | 100.0 % | 199.5 | 12.0 | 1.2 | 42 | 9.1 | 13.5 | 5.3 | 42 | 22 | 0 | 340.0 |
| 600–1000 m | 43 | 100.0 % | 673.0 | 15.0 | 1.0 | 43 | 5.5 | 10.0 | 1.8 | 42 | 40 | 0 | 412.0 |
| 1000–2000 m | 52 | 92.3 % | 169.5 | 10.5 | 1.2 | 51 | 20.8 | 80.6 | 2.7 | 37 | 25 | 0 | 319.0 |
| 2000+ m | 3 | 33.3 % | 342.0 | 38.0 | 1.5 | 3 | 39.6 | 953.7 | 4.0 | 1 | 1 | 0 | 10.0 |

### d1: 123 held-out frames

Coarse: share of frames with a candidate within f x the footprint radius (f = 0.25, 0.5, 1; footprint radius median 188 m, range 115-495 m) at rank 1 (top1@f), within the first 10 (top10@f), or anywhere in the pool (pool@f).

| method | band | n | top1@0.25 | top10@0.25 | pool@0.25 | top1@0.5 | top10@0.5 | pool@0.5 | top1@1 | top10@1 | pool@1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| DINOv2+W (ecb016 pool) | all | 123 | 69.9 % | 87.0 % | 93.5 % | 69.9 % | 90.2 % | 96.7 % | 69.9 % | 92.7 % | 96.7 % |
| DINOv2+W (ecb016 pool) | 0–300 m | 102 | 68.6 % | 84.3 % | 92.2 % | 68.6 % | 88.2 % | 96.1 % | 68.6 % | 91.2 % | 96.1 % |
| DINOv2+W (ecb016 pool) | 300–1000 m | 21 | 76.2 % | 100.0 % | 100.0 % | 76.2 % | 100.0 % | 100.0 % | 76.2 % | 100.0 % | 100.0 % |
| CFOG as run (ecb016) | all | 123 | 71.5 % | 90.2 % | 93.5 % | 71.5 % | 91.9 % | 96.7 % | 71.5 % | 93.5 % | 96.7 % |
| CFOG as run (ecb016) | 0–300 m | 102 | 69.6 % | 88.2 % | 92.2 % | 69.6 % | 90.2 % | 96.1 % | 69.6 % | 92.2 % | 96.1 % |
| CFOG as run (ecb016) | 300–1000 m | 21 | 81.0 % | 100.0 % | 100.0 % | 81.0 % | 100.0 % | 100.0 % | 81.0 % | 100.0 % | 100.0 % |
| re-rank cfog (alpha 2, 5 rot) | all | 123 | 69.9 % | 88.6 % | 93.5 % | 69.9 % | 91.1 % | 96.7 % | 70.7 % | 93.5 % | 96.7 % |
| re-rank cfog (alpha 2, 5 rot) | 0–300 m | 102 | 68.6 % | 86.3 % | 92.2 % | 68.6 % | 89.2 % | 96.1 % | 69.6 % | 92.2 % | 96.1 % |
| re-rank cfog (alpha 2, 5 rot) | 300–1000 m | 21 | 76.2 % | 100.0 % | 100.0 % | 76.2 % | 100.0 % | 100.0 % | 76.2 % | 100.0 % | 100.0 % |
| re-rank mind (alpha 3, 5 rot) | all | 123 | 73.2 % | 91.1 % | 93.5 % | 73.2 % | 93.5 % | 96.7 % | 74.8 % | 95.1 % | 96.7 % |
| re-rank mind (alpha 3, 5 rot) | 0–300 m | 102 | 72.5 % | 89.2 % | 92.2 % | 72.5 % | 92.2 % | 96.1 % | 74.5 % | 94.1 % | 96.1 % |
| re-rank mind (alpha 3, 5 rot) | 300–1000 m | 21 | 76.2 % | 100.0 % | 100.0 % | 76.2 % | 100.0 % | 100.0 % | 76.2 % | 100.0 % | 100.0 % |


Matcher and answers of run ecb016 on these frames:

| band | n | verify_saw_truth | truth_inliers_med | wrong_inliers_med | chosen_reproj_px_med | n_position | err_m_med | err_m_p90 | err_px_med | answered | within_1sigma | wrong | points |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 123 | 91.1 % | 122.5 | 15.0 | 1.3 | 123 | 4.4 | 9.4 | 4.4 | 99 | 96 | 0 | 978.0 |
| 0–300 m | 102 | 89.2 % | 107.0 | 15.5 | 1.3 | 102 | 4.0 | 11.0 | 5.2 | 80 | 77 | 0 | 788.0 |
| 300–1000 m | 21 | 100.0 % | 300.0 | 14.0 | 1.4 | 21 | 6.2 | 7.7 | 3.6 | 19 | 19 | 0 | 190.0 |
<!-- /eval-arch-baselines -->

## 4. Pokhran-3 leakage audit (2026-11-27, no GPU)

Script: `scripts/analysis/pokhran3_audit.py --cache /media/soumya/Windows-SSD/geoloc/audit_pokhran3` (writes `audit.json` there).
Sources, pinned: `benzene-ir/ideaforge-pokhran-generated-dataset-3` @201a8aa3 (created 2026-11-19; `metadata.csv`, `camera.json`, README) and the
real repo `benzene-ir/pokhran-uav-geoloc` @5c5b7a95 (`metadata.csv`, 500 rows; all 500 file names match our high kit). No generation script is
published in the Pokhran-3 repo (files: README, camera.json, metadata.csv, 20 tar shards, 2 map GeoTIFFs).

**What the card states.** `camera.json` "sampling": donor uniform over the 500 real frames; altitude = donor altitude × lognormal(σ 0.08),
clipped to [100, 2100] m, 0.12 of samples uniform in [2000, 3000] m; yaw 0.5 uniform else donor ± 10°; pitch / roll donor ± 1 / 2°. Nothing on
position. README: "Source maps cover the real test area (leakage accepted)." Its map is `pan_mosaic_056.tif` (Cartosat-3 PAN, 0.56 m, EPSG:32642).

**Donor index.** It indexes the 500 real frames sorted by altitude (stable sort), not file order:

| ordering of the real frames | altitude ratio in 0.8–1.25 | pitch within 1° | roll within 2° |
|---|---|---|---|
| file order | 14.7 % | 29.8 % | 16.1 % |
| sorted by file name | 15.1 % | 28.4 % | 14.3 % |
| sorted by altitude | 93.2 % | 68.0 % | 68.3 % |

(n = 20 000 samples each. The 6.8 % outside 0.8–1.25 include the 12 % uniform-in-[2000, 3000] m share and clipping.)

**Positions do not come from the donors.**

| distance (n = 20 000 samples) | p10 | median | p90 | other |
|---|---|---|---|---|
| sample (lat, lon) → its donor's truth | 4 955 m | 13 958 m | 23 835 m | |
| sample → nearest of the 500 real high frames | 1 749 m | 8 573 m | 16 783 m | nearest is the donor 0.15 %; < 100 m 0.7 % |
| sample → nearest of the 140 held-out frames | 1 952 m | 8 984 m | 17 235 m | < 500 m 2.6 %; < 1 km 5.2 % |
| uniform points in the samples' bounding box → nearest real frame (reference) | 3 545 m | 12 101 m | 20 064 m | |

- `lat, lon` = `map_x, map_y` (median 0.0 m apart) = the camera position. The footprint-corner mean lies a median 244 m away (it grows with altitude, r = 0.68).
- 26.0 % of samples have a held-out frame as donor (the held-out share of the 500 is 28 %). So altitude and attitude of the held-out frames were sampled.
- **Ground coverage:** every one of the 140 held-out truth points lies inside at least one Pokhran-3 footprint, with a median of 256.5 samples per frame (max 290). 1 592 of the 20 000 samples cover at least one held-out truth point. The 360 dev frames have the same coverage: median 255, max 282.
- **Positions:** they are not copied from the real frames, but the samples image the held-out ground densely, from the same map family (Cartosat-3 PAN of the test area).

**Our artifacts and Pokhran data** (evidence is quoted from the files named):

| artifact | trained / fitted on | evidence |
|---|---|---|
| w8B query transform | "synthetic Pokhran frames rendered over the test-area map (leakage accepted)"; donors = the real **dev** frames; start = shipped W | `benzene-ir/geoloc-models` `query_transform/w8B/provenance.json` and README; `origin/nano-t8k-best-hardened:nano_t8k/T8K_RUN.md`, `gate_synthetic/GATE_NOTES.md` ("The synthetic frames use the dev frames as donors (w8B)"). Committed by era 2026-11-22 (a6d24cb). |
| gate2 (`gate2_t8k_synthetic`) | "synthetic Pokhran-like frames (4 runs, rendered from the map, true error exact)"; no real label | same files; gate2.joblib committed 2026-11-24 (5dd5b03) |
| CFOG C-C (α 1.0, σ_px 0.6, k 40) | "the synthetic CFOG pick", given to us in the 2026-11-26 brief; its fitting set is not recorded in any branch or HF card we have | `docs/analysis/cfog_cc_high.md`; not adopted (default kept 2026-11-27) |
| shipped CFOG (α 2.0, σ_px 0.8, d) | real frames ≥ 1000 m (191 frames, 5-fold out of fold) | `T8K_RUN.md` "Fine-tuning and fitted parameters" |
| MIND (radius 1, σ 1.0, α 3) | nothing fitted | `docs/analysis/mind_rerank.md` line 6 |
| f × 0.985 (`t8k_w8b_f985`) | label-free refit of the **real** PnP dump (e1620b); Pokhran-3 (4cede8) was the exact-camera control | `docs/analysis/calib_residuals.md` parts c and follow-up |
| cfog_fusion rule (e) margin α | one variant was fitted on Pokhran-3 run 3b2da4 ("fit syn"); rule c (shipped in cfog_keep3 tests) has no fitted parameter | `docs/analysis/cfog_fusion.md` §e |
| geometry self-test, calib_residuals | evaluated on Pokhran-3 (3b2da4, 4cede8), nothing fitted | `docs/analysis/geometry_selftest.md`, `calib_residuals.md` |

**What is open:**
- Is w8B's or gate2's training set Pokhran-3 itself? No file names the dataset. Their notes say the donors were the dev frames. Pokhran-3 draws donors from all 500, held-out included (26 % of samples). So either they used another render, or the notes are inaccurate. The t8k branches carry no generation script or sample list that would settle it.
- Dataset-4 (`ideaforge-pokhran-generated-dataset-4`, 2026-11-26) uses new Cartosat scenes over the same area and the same donor rule (all 500). Its card says "Not trained/evaluated on yet".

## 4b. Second appearance source: a pre-generated thermal map (`geoloc/synth/thermal_map.py`)

`generator: thermal_map` samples a thermal raster, the generator run once over a whole PAN map, instead of running R7 per sample. Set it with `maps.<map>.thermal_map` or `--thermal-map`.

**How a sample is made from the raster:**
- The raster is read through the same ray-cast ground points as the PAN view, at the same read GSD (or the raster's own GSD if that is coarser). It then goes through the same sensor stage.
- Pose, condition draw, search crop and correspondences use the same random stream as the r7 and none sources. A sample index therefore gives the same pose and search crop under every source (paired; unit test). The exception: a pose is redrawn when the raster covers < `min_valid` of the frame.
- The style's condition is the raster's own (`thermal_map_condition`), recorded per sample with `thermal_valid` and the raster's file name.

**How the raster is read (`ThermalRaster`):**
- Any CRS (warped to the map's zone) and any dtype. uint8 is used as is. Other dtypes are mapped lo..hi to 0..255, taking lo/hi from the config `thermal_map_scale`, else the tags THERMAL_LO/HI, else the 0.5/99.5 percentiles.
- Only the requested window is read, decimated through the overviews. Invalid (nodata, NaN, masked) pixels never leak into valid ones: the read is a coverage-normalised average, and a pixel needs coverage > 0.99 to be valid.

**Raster checks:** `synth_engine.py thermal-check --map M --thermal-map F --out DIR` (single process). It writes:
- the raster's self-description (dataset/band tags and descriptions, CRS, GSD, dtype, overviews), as the provenance record;
- the PAN map's manifest, for comparison;
- per 2 km tile at 8 m: valid shares, Pearson r against the PAN (its sign is the polarity look), and the shift by phase correlation of gradient magnitudes (polarity-blind). Shift statistics use only tiles with response ≥ 0.1; on fake rasters, matched content gives 0.51–0.54 and unrelated content 0.010–0.025;
- a side-by-side preview image.

**Tests** (fake rasters, 7 new; `tests/test_synth_engine.py`):
- values against the analytic texture at 1, 2 and 8 m;
- a nodata hole, and requests outside the raster;
- float rasters with an explicit scale, with tags, and with automatic percentiles;
- a raster in another UTM zone;
- the engine source, paired with the PAN source;
- config loading;
- a known 24 m E / 16 m S shift, recovered within 3 m.

## 5. Commands (run from `../interiit15.0-synth`; GPU steps only when no bench run is active)

```bash
cd /home/soumya/INTER_IIT/interiit15.0-synth
PY="env PYTHONPATH=$PWD ../interiit15.0/.venv/bin/python"
S=/media/soumya/Windows-SSD/geoloc/synth          # all outputs and caches on the SSD (root disk: 13 GB free)

# step 3: 1000-sample smoke with the generator (GPU): 500 high + 500 d1 train, parallel path, GPU utilisation logged
$PY scripts/synth_engine.py generate --map high --split train --n 500 --out $S/smoke1k --workers 8 --batch 16 --gpu-log --wait-for-bench
$PY scripts/synth_engine.py generate --map d1   --split train --n 500 --out $S/smoke1k --workers 8 --batch 16 --gpu-log --wait-for-bench
$PY scripts/synth_engine.py check --out $S/smoke1k --montage 16

# step 4: realism vs real DEV frames (CPU; renders the PAN view at each real dev frame's pose)
$PY scripts/analysis/synth_realism.py --shards $S/smoke1k --out $S/realism --doc docs/analysis/synth_engine.md

# step 5: synthetic eval sets, 150 val + 150 test blocks per altitude stratum (>= 300 per band), indices from 1e6 x stratum (no overlap
# with a later full set's val / test indices 0..2999)
for M in high d1; do
  if [ $M = high ]; then BANDS="100:600 600:1000 1000:2000 2000:3000"; else BANDS="100:300 300:1000 1000:2000 2000:3000"; fi
  k=1
  for B in $BANDS; do
    for SP in val test; do
      $PY scripts/synth_engine.py generate --map $M --split $SP --n 150 --start $((k * 1000000)) --alt-min ${B%:*} --alt-max ${B#*:} \
          --out $S/eval_$M --workers 8 --batch 16 --wait-for-bench
    done
    k=$((k + 1))
  done
done
$PY scripts/synth_engine.py export-kit --shards $S/eval_high --out $S/kit_eval_high --name syn_eval_high --like configs/datasets/ideaforge_high_w8b.yaml
$PY scripts/synth_engine.py export-kit --shards $S/eval_d1   --out $S/kit_eval_d1   --name syn_eval_d1   --like configs/datasets/ideaforge_d1.yaml
for X in syn_high syn_d1; do
  $PY scripts/eval_arch/harness.py coarse --plugin dinov2_w --set $X --device cuda --yield-to-bench     # the pipeline's coarse pools (GPU)
  $PY scripts/eval_arch/harness.py rerank --plugin cfog --set $X --device cuda --yield-to-bench
  $PY scripts/eval_arch/harness.py rerank --plugin mind --set $X --device cuda --yield-to-bench
done
$PY scripts/eval_arch/harness.py report            # real held-out + synthetic tables -> $EVAL_ARCH_OUT/report.md

# step 6: parallel generation, measurement only (workers x batch); the full 70k / 30k set is NOT started (waits for the source decision)
for W in 4 8 12; do $PY scripts/synth_engine.py generate --map high --split train --n 300 --start 9000000 --out $S/par_w$W --workers $W --batch 16 --gpu-log; done
```

<!-- synth-realism -->
<!-- /synth-realism -->

### Parallel generation (step 6)

- **Split.** `generate` runs stage A in `--workers` forked CPU processes, in index order. Stage A covers pose, render, condition, generator input, search crop and correspondences.
- **GPU side.** The R7 generator runs in the main process, one forward pass per `--batch`. Stage B (sensor stage) and the shard writer also run there.
- **Seeds.** Stage A uses rng [seed, split, index]; stage B uses [seed, split, index, 1]. The serial and parallel paths therefore give the same samples: a unit test checks this with forked workers on the fake map, and on the real high map 24 samples matched with 0 differences outside the timings.
- **Change from the earlier serial engine:** the sensor stage has its own rng stream. Samples generated before commit 139f628 differ in sensor draws and search-crop draws (only the 6-sample sanity runs exist).
- CPU measurement (generator none, high map, n = 24, 24 cores): serial 7 966 samples/h, 4 workers 19 969 samples/h. The GPU measurement is pending (commands above).

