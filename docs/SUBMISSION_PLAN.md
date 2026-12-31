# Competition submission plan

Status: **approved with changes 2026-11-06; S0-S2 done (section 12)**. Not committed. Nothing was pushed. Nothing was installed on the laptop.
Goal: turn the pipeline into the kit's `code/` + `models/` + `preprocess/` + team image. **Ship first = R3**, row
`EXP-060+F4_fft_trt_nocroptta_att_R3` (config hash `51186d627635`): Q4 coarse (Tungsten + centring + CORAL), fine-tuned XoFTR,
`fine.position=pnp`, `geometry.attitude_model=official`, cropTTA off, F4 profile. Gate changes and pan work come later.
First test machine: the user's Orin Nano 8 GB.

## 0. Decisions (resolved) and what is still open

| # | Decision | Resolved as |
|---|---|---|
| D1 | Gate | **Fitted on Thermal-UAV only** (nothing shipped is fitted on ideaforge, so all 500 ideaforge frames are out-of-sample evidence). Features `[coarse_v0, verify_v0]` minus three columns (below), gbm + isotonic, scikit-learn **1.7.2**, saved with joblib (no numpy export). The 123 held-out frames are evaluation only: no choice is made from their result (`--confirm-test` discipline). The check on the 377 dev frames is in §3.6. |
| D2 | Store size | 8 m + 16 m first; size optimisation later. |
| D3 | Preprocess image | x86 image, run on a teammate's machine (this laptop's driver is below 560) and later on the H100. `docs/RUNBOOK_X86.md`. **Update 2026-11-08 (corrected):** `NVIDIA_REQUIRE_CUDA` is not enforced (Docker 29 + CDI), but the twin ships `cuda-compat` 560, which wins over the host `libcuda`, and on a GeForce with driver 550 torch fails with Error 804. For laptop tests only: a shim image without `/usr/local/cuda-12.6/compat` (`uavloc:x86-laptop`, `docs/RUN_PAN_FINAL.md` section 1); the shipped image is unchanged. |
| D4 | Prior | `prior_disc`, centred on the row's `lat_sc, lon_sc`, radius 5 km (+ footprint). Dev rows get a seeded uniform 5 km jitter around the truth. |
| D5 | Test maps | **Both reference-2 pan scenes** as `/data/map` (two 11-bit GeoTIFFs); preprocess must read both (overlap / mosaic, per-scene 8-bit stretch). Expect about 84 (pan B rehearsal F2), not 93. The old RGB map stays as a secondary regression check. See §6 for what the scenes force on the design. |
| D6 | Timing | Still open: measured on the Nano (ladder step 3). |
| D7 | Deny-list | `scripts/submission_denylist.txt`: iitk, kanpur, aerialrobotics (3 spellings), interiit / inter-iit, IIT as a word, `/home/`, any e-mail address. Personal names, user names, roll numbers and the checkpoint's Hugging Face org go into the git-ignored `scripts/submission_denylist.local.txt` (same format; `build_submission.py build --final` is refused without it). `ideaforge` is allowed. The package keeps the name `geoloc` (no rename needed). |
| D8 | Credentials | The service-account key stays in git history: you rotate (revoke) it; no history rewrite. It is no longer tracked, and `credentials/` and the logging that used it were removed from the repo; the `.gitignore` / `.dockerignore` entries stay. |

**New findings that need your decision (not in the first draft):**
- **F-1 timing feature in the gate.** `verify_v0` contains `v_time_chosen_s`, the verify time of the chosen candidate. SPEC section 6 lists "use of ... timing" as not permitted, and the Jetson is about 10x slower than the laptop, so the gate would also see an out-of-range value. I dropped it from the shipped gate, together with `allowed_km2` (the search area: 98.7 km2 for Thermal-UAV, 19 km2 on the old map, 78 km2 for a 5 km disc) and `valid_cells`. On the 377 dev frames this costs nothing (§3.6). **Please confirm the three dropped columns.**
- **F-2 the TRT engine is not built at run time in the repo.** `Dinov2TrtEncoder` loads a ready engine from `outputs/engines/` (built by a separate script). Start-up must build it in `/tmp`. Plan: ship the exported ONNX (about 86 MB fp32) in `models/` and build only the engine at start-up with a timed fallback to PyTorch (stage S3).
- **F-3 reference-2 scene A covers none of the ideaforge frames** (0 valid pixels under any frame); scene B covers all 500. Scene A only adds map area, and the two scenes are 2.8 m apart (B is +1.3 m E, -2.5 m N of A). Each scene is 11.75 GB, so the two-scene test set is 23.5 GB (§6, runbook).
- **F-4 the quoted dev score of the fine+coarse gate.** The 94.3 you quoted for the OOF "fine + coarse" gate on the old map is not what `[coarse_v0, verify_v0]` gives on the R3 run (92.68 out of fold by region_group; the run's own gate, with the image and polarity features, gives 92.94). I could not find the 94.3 run, so I do not rely on it.

## 1. Safety status (checked today)

**`git status` / `.gitignore` (branch `exp/cfog-pan`).** Untracked and NOT ignored today:
`team_kit/` (organiser material), `blobs/`, `index.json`, `manifest.json`, `oci-layout` (these four are the extracted
`uav-geoloc-base_jp6-arm64.tar.gz`, 2.4 GB), `models/` (our gate files), `.vscode/`, `download_synthetic.py`.
`.gitignore` already covers `*.tar`, `*.tar.gz`, `*.zip`, `*.tif`, `data/`, `outputs/`, `weights/*`, `dist/`, `CLAUDE.md`, `AGENTS.md`,
but **not** `team_kit/` or the extracted OCI layout, so a careless `git add -A` would stage 2.4 GB of organiser files.

Lines appended to `.gitignore` (stage S0, done; the block is at its end):
```
# competition material: organiser kit + the extracted base image (never commit)
/team_kit/
/blobs/
/index.json
/manifest.json
/oci-layout
/uav-geoloc-base*
# submission build output (generated, contains models and maps' derived data)
/submission/
/frozen/
*.frozen
.vscode/
```
Also: the old `models/` gate files (`gate_g2`, `gate_tu`, 7 MB, features `coarse_t`, `verify_t`) stay untracked and are not shipped; the shipped gate is built by `scripts/fit_serve_gate.py`.
S0 also moved the extracted base image (`blobs/`, `index.json`, `manifest.json`, `oci-layout`) into `team_kit/base_image_oci/`, which is ignored. The original `uav-geoloc-base_jp6-arm64-001.tar.gz` stays in `~/Downloads`.

**Credentials.** A real service-account key (project `interiit-ideaforge`) was committed in `f4be117` and is still in history
on many branches, so it is probably on GitHub. It is no longer tracked, and the `credentials/` folder and the logging that used it
were removed from the repo. Decision D8: rotate (revoke) the key; no history rewrite. `.gitignore` and `.dockerignore` keep
excluding `credentials/`.

**What must never enter the submission:** `.git`, `credentials/`, `data/`, `outputs/`, `weights/` as a whole, `notebooks/`,
`tests/`, `docs/`, `kaggle/`, UAV images, the organiser's dev images, the map, and anything under `team_kit/` (we copy
nothing from it except `starter/` as a template for our own files).

**Names in what we ship (scan done on `geoloc/**/*.py`).** Strings with `iit`/`ideaforge`/home paths appear in 12 files
(`io/ideaforge.py` ×14, `eval/syn_nce.py`, `eval/datasets.py`, `geometry/dem_height.py`, `geometry/attitude.py`,
`normalize.py`, `__init__.py` docstring "Inter IIT 15.0, ideaForge", `accel/trt_dinov2.py`, ...). The base image's own label
says "Inter IIT UAV geo-localisation base image" (`team_kit/base/Dockerfile.jp6-base:94`); that is organiser text in the base
layers and is not ours to change (it is in the organisers' own published base).

**Scrub + check step (a script, run on every build and before freezing):**
1. `scripts/build_submission.py` builds `submission/code` from the **static import closure** of the serve entry points (53 modules, 7.8k lines, 410 kB incl. the config; `models` and `preprocess` are added by their stages)
   (copy, never symlink to the repo; no `.git`, no `__pycache__`, no `.pyc`).
2. It fails on any match of the deny-list (D7), case-insensitive, over file *names* and *contents*: text in full, binaries through their printable strings (random float bytes are not searched), and the members of zip-based files (`.npz`, `.pth`, `.ckpt`) and tars. The same `check` runs on the produced `solution.tar` and on `docker history --no-trunc IMAGE | ... check -` and `docker inspect`. Implemented in `scripts/build_submission.py` (S1). One hit was found and fixed in the repo: the `geoloc/__init__.py` docstring. The XoFTR checkpoint and the DINOv2 weights scan clean.
3. Build with `--no-cache --label` set to neutral values only; build context = a clean `submission/image/` folder (not the repo
   root), `docker build` run from a neutral directory (no `/home/<user>/...` build path leaks into `docker history`), image name
   `uavloc:dev`, user inside the image = root as in the base (no username to leak), `--build-arg`s limited to the kit's pins.
4. A last `grep -rIl` / `strings` pass over `frozen/` before `freeze.py`, plus a manual listing of the tar.
5. Also check the `models/*.json` provenance fields: `gate_*.json` contain `train_runs: outputs/benchmark/...` and a git hash,
   and the XoFTR `SOURCE.txt` names the private HF repo `<team-hf-org>/xoftr-ft-visloc-synthetic` (the org name is in the local deny-list). The submission copies strip these
   to `{features, n_frames, seed}`.

## 2. Kit facts, verified against the files

Verified (SPEC §2–§5, `docs/platform.md`): `/data/code/run serve`; start-up unlimited-untimed but ≤ 10 min (marked TBD); `READY`; CSV
header then one row per image; image 16-bit gray PNG 320×256, raw, distortion not removed; `RESULT,<file>,match,<lat>,<lon>,<conf>` /
`no_match,,,`; answer = **UAV GPS position**, WGS84; 30 s per image; 30–60 s = `no_match` and continue; > 60 s or crash = restart; 3 in a
row = all remaining `no_match`; flags `--network none --read-only --tmpfs /tmp:size=8g,exec -e HOME=/tmp --shm-size=2g --runtime nvidia`;
16 GB shared CPU/GPU, 15 W (`nvpmodel` mode 2); page cache dropped before serve; preprocess may run in any image on any hardware;
base L4T R36.4, CUDA 12.6, cuDNN 9.3, TensorRT 10.3, Python 3.10, torch 2.8.0 / torchvision 0.23.0 / **numpy 1.26.4** pinned by `PIP_CONSTRAINT`.

**Corrections / additions to what you told me:**
1. **`preprocess/` counts in the storage tie-breaker** (SPEC §5: layers added to the base + the files in `solution.tar` =
   `code/` + `models/` + `preprocess/`). So the ~51 GB feature store is a direct cost, not free.
2. `confidence` is **not scored**. `no_match` lines may carry a position and confidence (kept for the organisers' records, never scored). We can put our best guess there.
3. Late answer (30–60 s) is `no_match` **and the container continues**; only > 60 s or a crash restarts it. A silent hang at 61 s costs a restart (re-start-up) and counts toward the three-in-a-row rule.
4. **Latency = sum over all images including `no_match`**; an image without a valid answer within 30 s counts as 30 s. Answering `no_match` fast is cheaper than a slow answer that gets cut.
5. The organisers re-run a **random subset, one container per image, in a different order**, and compare answers. So answers must be deterministic across cold starts (seeds, TRT engine rebuilt each time, no state).
6. Section 6 (independence): per-image CLAHE / percentile stretch / per-frame centring are fine (own-image statistics). I checked `prepare_frame`: all statistics come from the one image. Cross-image state in the repo today: only the benchmark's coarse/verify **result caches** (not in the serve path) and the gate calibration (offline, frozen). Nothing in `Pipeline.locate` carries state between images.
7. Final map: Cartosat-3 pan ~0.28 m, 11-bit in 16-bit GeoTIFF, **"these details are tentative"**; released 24–48 h before.
8. `starter/code/run` and `starter/code/preprocess` are mode `0664` in the kit: `code/run` must be made executable (`chmod +x`) when assembling.

## 3. Run-path inventory (R3)

### 3.1 Flow and what each step reads today

Today the benchmark drives it (`benchmarks/stages.py`: `coarse_stage_pipeline` → `verify_stage_pipeline` → `confidence_stage` → `decide_stage`),
over `geoloc/pipeline.py::Pipeline` (`cell_for` → `decode` → `coarse` → `verify`). For serve I write one thin driver (`serve.py`) that calls the same methods, **no benchmark code**.

| Step | Module (repo today) | Config keys (R3 effective) | Files read today → kit source |
|---|---|---|---|
| Row → meta | `geoloc/io/ideaforge.py::build`, `raw_camera` | camera `raw` block, `conventions` | `data/d1/images/metadata.csv` + `configs/cameras_ideaforge.yaml` + `data/processed/ideaforge/*.parquet` → **one stdin row** (`filename, lat_sc, lon_sc, alt, yaw, pitch, roll, cam_fx..cam_cy, cam_k1..k3, cam_p1, cam_p2`). Camera comes from the row; the yaml `raw` block is only a regression check. |
| Frame prep | `ideaforge.prepare_frame` | `images.method` percentile (coarse) / clahe (fine), `stretch_percentiles [1,99]`, CLAHE clip 2 tile 8 | `data/processed/ideaforge/images/` and `images_clahe/` (pre-baked 8-bit undistorted PNGs) → **computed per image** from `/data/dataset/images/<f>`: Brown undistort with the row's `cam_k*`, principal point re-centred, f=(fx+fy)/2, then both 8-bit variants. |
| Heading/tilt/AGL | `geoloc/normalize.py::camera_pose`, `geometry/attitude.py`, `geometry/crs.py`, `grid_convergence_deg` | `geometry.attitude_model=official` (R_b2n Rz(-90) on `yaw_dji/pitch_dji/roll_dji`), `conventions`, `fine.position=pnp`; `alt` = AGL | Today: parquet columns `yaw_dji/pitch_dji/roll_dji`, `agl` made by the loader. Kit: **raw `yaw, pitch, roll, alt`** (SPEC says body-to-NED ZYX, FRD, `pitch/roll` may be in [0,360) → wrap). I must show that the loader's columns equal the kit's raw ones (§10 R3). |
| Prior | `geoloc/eval/priors.py`, `scripts/make_priors.py` | `prior.radius_m=5000`, `coarse.search.region` (**profile says `whole_map`**) | `data/processed/**/priors*.parquet` → **`lat_sc, lon_sc` of the row**; region `prior_disc` (D4). |
| Map crop + coarse | `geoloc/coarse/{search,fastcorr,window,qtransform,query,levels}.py`, `offline/map_store.py` | `level_mode adaptive`, `levels_m [8,16]`, `target_cells 48`, `rotation {max_deg 4, step 2}`, `search.backend fft`, `polarity both/merge max`, `query.stats nce_place_384+coral_frame`, `coral_shrink 0.1`, `center self`, `cropTTA.enabled false`, `min_input_gsd_ratio 0.45` | `outputs/map_store/<site>/l008m_features.npy, l016m_*.npy, *_valid*.npy, manifest.json` (+ PCA per level inside the manifest), `outputs/map_store/<site>.stats` (CORAL map stats), `outputs/query_transforms/dinov2/nce_place_384/all.npz` (Tungsten, 592 KB) → map store + stats + manifest from **`/data/preprocess`** (memory-mapped), Tungsten from **`/data/models`**. |
| Encoder | `offline/features.py` (DINOv2 ViT-S/14 reg4), `accel/trt_dinov2.py` (`features.engine=trt`) | `features.model.name dinov2_vits14_reg`, fp16, `patch_px 14` | `~/.cache/torch/hub/checkpoints/dinov2_vits14_reg4_pretrain.pth` (sha256 `f4331770…`) + `~/.cache/torch/hub/facebookresearch_dinov2_main/` (hub code, cloned from GitHub at first use) → **both inside `models/`** (weights + vendored hub code, loaded offline). TRT engine built at start-up in `/tmp`. |
| Verify | `geoloc/verify/{verify,matchers,xoftr_net,pnp}.py` | `verify.matcher xoftr`, `top_k 10`, `gsd_m 1.2`, `model similarity`, `rerank margin factor 2`, `contrast clahe`, `polarity both`, `fine.position pnp` | `weights/xoftr/xoftr_ft_visloc_step4000.ckpt` (a symlink; 44.5 MB, sha256 `a6e03b10…`) → `models/`. `lightglue.weights` path in the profile is **unused with xoftr** but is a hard-coded key in the config hash; the submission config must not require the file (§3.5). |
| Confidence | `geoloc/confidence/{features,model}.py`, `benchmarks/stages.py::confidence_stage` | `confidence.features [coarse_v0, image, verify_v0, coarse_polarity]`, `model gbm`, `calibration isotonic`, `model_path null` (!) | R3 never loaded a model (D1). → `models/gate.npz`. |
| Decide | `geoloc/decide/decide.py` | `decide.min_expected_score 0.0`, `group_by [agl_band]` | rule: answer iff E[points] > 0 where points = {+10, +6, +3, 0, −20} by σ-band (the `scoring.mode: sigma` block already matches the kit's `score.py`: floor 8 m, 3·GSD, GSD = max(alt,100)/fx, ≤1σ +10, ≤2σ +6, ≤4σ +3, ≤8σ 0, > 8σ −20). Answer = PnP camera centre (the UAV position), not the image-centre ground point. |

### 3.2 Output position = UAV position
`fine.position=pnp` returns the camera centre; the repo's scoring truth for ideaforge is already `lat_gtruth/lon_gtruth` (UAV GPS). So the answer needs **no** extra
image-centre→UAV conversion. (If the PnP rejects, the fallback is the nadir-anchor answer; that is *also* a ground point of the image centre, not the UAV, so in that
branch I would have to add the camera-centre offset from attitude + AGL, or answer `no_match`. This is an item to settle in the first coding step by reading `verify/pnp.py` fallback.)

### 3.3 Modules to copy (the "whitelist"; estimated 6.5k lines of the 17.5k)
`pipeline.py`, `normalize.py`, `coarse/{search,fastcorr,window,qtransform,query,levels,stats}.py`, `geometry/*`, `offline/{features,map_store,map_prep}.py`,
`accel/trt_dinov2.py`, `verify/{verify,matchers,xoftr_net,pnp}.py` (`matchers.py` lazily imports `lightglue`; the XoFTR path must not import it),
`confidence/{features}.py` + a numpy gate evaluator (new), `decide/decide.py`, `io/{ideaforge→frames, uav_visloc (decode_reduction, read_drone_image, texture_score)}`.
**Not copied:** everything in `eval/`, `viz/`, `synth/`, `train/`, `cli.py`, `benchmarks/`, `scripts/`, UASTHN, CFOG, croptta, SPECTRA-DINO, `thermal_uav.py`.

### 3.4 Dependencies actually imported on the run path
`numpy, cv2, rasterio, pyproj, torch (+torchvision not needed), scipy (3 imports), pandas (6 imports, to be removed in serve), sklearn (7, gate only), pyarrow (2, loader only), yaml, pygeomag` (grid convergence / declination, if used by `grid_convergence_deg`). `lightglue` and `kornia` are not needed by XoFTR; to be proven by the import audit in step S1 (`python -X importtime`/`pyflakes`).

### 3.5 Config
One frozen file `code/config.yaml` (the merged effective R3 config as data, hash recorded), no `configs/` tree, no profile `override:` mechanism. Keys that exist only for the config-hash compatibility (`lightglue.weights`, `data/thermal_uav/...`) are dropped, and I verify equivalence against the R3 result by running the new driver on the same frames with the same prior (§9 step a).

### 3.6 Gate (D1: fitted on Thermal-UAV only)

**What ships.** `HistGradientBoostingClassifier(max_depth 3, lr 0.05, max_iter 300, min_samples_leaf 20)` in `CalibratedClassifierCV(isotonic)`,
multinomial over the five sigma bands, then E = 10 P(<=1s) + 6 P(1-2s) + 3 P(2-4s) + 0 P(4-8s) - 20 P(>8s); answer iff E > 0 (i.e. P(<=1 sigma) above about 2/3 when
the rest is >8 sigma). Fitted by `scripts/fit_serve_gate.py` on `outputs/benchmark/TU_gate_run/thermal_dev_every3` (2765 Thermal-UAV dev frames, R3 pipeline
settings except the four listed below), features `coarse_v0 + verify_v0` **minus `v_time_chosen_s`, `allowed_km2`, `valid_cells`** (F-1), scikit-learn 1.7.2 (the
image's version: the pickle is not portable across versions, so `ServeGate.load` refuses another major.minor), joblib + a JSON sidecar. Nothing from ideaforge is read.

**Settings of the Thermal-UAV run that differ from R3 (config diff of the two run folders, everything else is equal, incl. engine trt, cropTTA off, adaptive levels 8/16):**
| setting | Thermal-UAV run | R3 | why it has to differ |
|---|---|---|---|
| `coarse.query.transform_fold` | `area` | `all` | Tungsten is fitted on Thermal-UAV; with `all` the Thermal-UAV frames would be in the fit of their own Tungsten (optimistic features). `area` = the Tungsten of the other areas. |
| `fine.position` | `anchor` | `pnp` | Thermal-UAV has DJI gimbal angles, not the body attitude PnP needs. The answer there is the nadir-anchor centre; the verify signals are the same quantities. |
| `geometry.attitude_model` | legacy | `official` | the official model reads the ideaforge raw body angles only (R_b2n); Thermal-UAV has none. |
| `verify.frame_method` | none (frames as prepared) | `clahe` | the fine-stage CLAHE frames exist only for ideaforge; on Thermal-UAV the frames come from the dataset loader. |
Plus the camera, dataset and map (Changsha). The consequence is a residual domain gap in the verify features (PnP-based answer vs anchor answer), which the check below measures.

**Check before any 500-frame run (377 dev frames, `scripts/gate_tu_check.py`, scikit-learn 1.9.1 for this check; same decide rule).**
TU = this gate, frozen. OOF = same features, leave-one-region_group-out on the run's own frames. RUN = the run's own gate (R3: image + polarity features too).
| map (run) | gate | acc_decide | answer rate | wrong answers (rate) | missed | AUROC <=1s |
|---|---|---|---|---|---|---|
| old RGB (R3) | **TU, shipped features** | **93.58** | 96.3 % | 1 (0.28 %) | 5 | 0.868 |
| | OOF, same features | 92.36 | 96.6 % | 3 (0.82 %) | 6 | 0.861 |
| | RUN (R3's own OOF gate) | 92.94 | 97.4 % | 3 (0.82 %) | 3 | 0.834 |
| | TU, all of `coarse_v0 + verify_v0` | 92.79 | 95.5 % | 1 (0.28 %) | 8 | 0.852 |
| pan B (F2) | **TU, shipped features** | **83.69** | 85.4 % | 1 (0.31 %) | 9 | 0.939 |
| | OOF, same features | 84.06 | 86.5 % | 2 (0.61 %) | 6 | 0.892 |
| | RUN (F2's own OOF gate) | 83.69 | 87.0 % | 3 (0.91 %) | 5 | 0.909 |
| | TU, all of `coarse_v0 + verify_v0` | 83.95 | 84.9 % | 0 | 10 | 0.929 |
Reading: the Thermal-UAV gate is **not worse** than the in-domain out-of-fold gates (old +1.2, pan -0.4 points; the differences are a few frames and well inside the dev set's bootstrap
interval of about +-5 points), and it is more conservative (fewer wrong answers, more skipped). Dropping the timing / search-area columns costs nothing. So the fallback you described
(TU gate + isotonic recalibration on the 377 dev frames) is **not needed on this evidence**; I do not propose it.
Calibration of P(<=1 sigma), TU gate, shipped features (predicted -> observed, 5 bins): old map 0.15 -> 0.09 (n 11), 0.52 -> 0.80 (5), 0.72 -> 0.50 (12), 0.96 -> 0.96 (349); pan 0.14 -> 0.04 (46), 0.29 -> 0.67 (6), 0.54 -> 0.50 (8),
0.74 -> 0.92 (12), 0.96 -> 0.98 (305). The bulk of the mass (the high bin) is well calibrated; the middle bins hold 5-12 frames each and are noisy.
Feature shift (ideaforge median minus Thermal-UAV median, in Thermal-UAV inter-quartile ranges), largest: `v_log_scale` +1.7/+1.8 (old/pan), `v_ratio_best_second` +1.2/+1.4,
`spread_top_sigma` -1.2 (old), `z` -0.8/-1.2, `s1` -0.8/-1.1, `v_shift_sigma` +0.9 (pan). Full tables: `outputs/diagnostics/gate_tu_check/gate_tu_check.json`.
**Two honest caveats:** (1) I could not reproduce the 94.3 you quoted for "fine + coarse" on the old map (F-4). (2) The 377 dev frames come from one flight area; the dev numbers say the
gate transfers, they do not say by how much on the final Cartosat map.

## 4. Folder layout and sizes

| Folder | Contents | Size now (measured) |
|---|---|---|
| `code/` | `run` (shebang python3), `preprocess`, `uavloc/` package (whitelist), `config.yaml`, `VERSION` | est. 0.5 MB (6.5k lines) |
| `models/` | `dinov2_vits14_reg4_pretrain.pth` (86 MB fp32; optionally fp16 43 MB), `dinov2_hub/` (vendored code, ~1 MB), `xoftr_ft_step4000.ckpt` (**44.5 MB**), `W_nce_place_384_all.npz` (**0.6 MB**), `gate.npz` (≤ 1 MB), `models_manifest.json` (sha256s), `DECLARATIONS.md` inputs | ≈ 135 MB (fp32) / 90 MB (fp16 DINOv2) |
| `preprocess/` | `prepared_map/` (UTM COGs; only if serve needs them for verify), `features/l008m_*.npy, l016m_*.npy`, `*.stats`, `manifest.json`, `preprocess.log` | **≈ 51 GB for 100×100 km** (measured: pan B 458 km² → l008m 1.84 GB + l016m 0.46 GB; scaling ×21.8) + the map crops for verify |
| Team image (added over base) | python deps (§7) | est. 1.3–1.7 GB torch 2.8 + 0.5 GB libs; the starter's number is the reference (to be measured in S3) |

The 4 m level (441 MB for the small map) is **not** needed by R3 (`levels_m [8,16]`) and is not stored.
**Verify needs the map pixels** (XoFTR matches against a rendered map crop). Today that is `PreparedMap` COGs at 0.3 m. For a 100 km map at 0.28 m the pixels are 100k/0.28 = 357k × 357k = 128 Gpx (≈ 255 GB uint16): we **cannot** copy the map. Plan: serve reads the released GeoTIFF directly from `/data/map` (read-only, mounted at serve per the SPEC table) with windowed `rasterio` reads, converting that window with the same stretch used in `map_prep` (global per-map stretch constants computed in preprocess and stored in `preprocess/map_stats.json`). This removes the 255 GB problem and makes storage ≈ the feature store.

## 5. `code/run serve` design

**Start-up (≤ 10 min, untimed, target < 3 min):**
1. Parse nothing; read `/data/preprocess/manifest.json`; check it matches `models_manifest.json` hashes (fail → a clear stderr line, then answer `no_match` for everything rather than exit, so the container does not hit the restart rule).
2. Load DINOv2 weights (fp16), build a **TensorRT engine into `/tmp/trt_*`** (`accel/trt_dinov2.py`), with a *timed fallback*: if the build exceeds 4 min or raises, use PyTorch fp16 (slower, correct). Record which path ran in stderr.
3. Load XoFTR (PyTorch fp16), Tungsten, gate, `np.load(mmap_mode='r')` the feature levels, open the map with `rasterio`.
4. Warm-up: run one synthetic frame through coarse + verify (CUDA context, cuDNN autotune off for determinism).
5. `print("READY", flush=True)`.

**Loop:** `csv.reader` header, then rows (never `split(',')`). For each row: `try:` run `locate(row)`; on any exception log to stderr and answer `no_match`.
**Watchdog:** a monotonic deadline per image, **25 s** after the row is read. The pipeline is checkpointed: after coarse (top-K peaks known), after each verified candidate (best so far). At the deadline the driver answers with the best gate-approved result so far, else `no_match` (with the unverified coarse peak as the optional position). No thread kill is needed: the verify loop checks the deadline between candidates, and a hard `SIGALRM`-based guard at 28 s prints `no_match` and lets the next row proceed. (If a CUDA call hangs past 60 s, that is the restart case; the design makes it unlikely by bounding every loop.)
**Stdout discipline:** `sys.stdout` is re-bound to `sys.stderr` for all libraries; the protocol writes through a private handle (`os.fdopen(os.dup(1))`), one `RESULT,` line + flush per image. `PYTHONUNBUFFERED=1`, `warnings` to stderr.
**Determinism:** fixed seeds (`torch`, `numpy`, `cv2.setRNGSeed`), `cudnn.deterministic`, TRT engine built each start with fixed builder settings, MAGSAC++ seeded from the filename-independent constant (never from file names/order — SPEC §6), no caches keyed on anything but this row. A test sends the same row in two orders and checks identical output.
**Answer format:** `RESULT,<file>,match,<lat:.8f>,<lon:.8f>,<P(≥+3)>` (confidence = calibrated probability of landing within 4σ, informational only).

## 6. `code/preprocess` design

Input `/data/map/*.tif` (+ `/data/models`, `/data/code`) → output `/data/preprocess`, no arguments, log to `/data/preprocess/preprocess.log`, also stderr; idempotent (wipes partial output first); fully automatic (SPEC §4).
Steps (mapping to the repo): O1 `map_prep` (per-map CRS → UTM zone; **pan 11-bit → stretch constants**; no 255 GB copy, §4) → PCA(128) fit per level on a seeded sample of encoded tiles → DINOv2 encode (fp16, tile 37 / stride 18, Hann blend) at 8 and 16 m → CORAL `.stats` (map statistics used by `coral_frame`) → manifest with sha256 of `models/`. The encoder weights are in `models/`; a unit test asserts preprocess reads nothing outside `/data/{map,code,models}`.
**Several scenes (D5).** The final map is a multi-strip Cartosat product and the test map is the two reference-2 scenes (11.75 GB each, EPSG:32643, 0.28 m, 1 band uint16, nodata 0, no overviews, 256 px tiles, uncompressed). What that forces:
1. every `*.tif` under `/data/map` is a scene (sorted by name, so the order is deterministic); each is read in windows, never whole;
2. **per-scene 8-bit stretch** from that scene's own valid-pixel histogram (2-98 %: 344/503 counts for scene B; scene B is 7.4 % brighter than A in the overlap, so one global stretch would leave a radiometric seam);
3. a **mosaic on the union grid** with a fixed overlap rule (first scene in sorted order wins inside its valid footprint, the next fills the rest, with a feathered seam of a few cells so the descriptors do not see a hard edge); the scenes are 2.8 m apart (B is +1.3 m E, -2.5 m N of A), which is below one 8 m coarse cell and about one sigma: the plan does **not** co-register them (that would be a manual-looking decision), it records the offset in the log;
4. one UTM zone for the whole map (all reference-2 content is in 32643; a multi-zone map would be reprojected to the zone of its centre, logged);
5. the pixel source for the verify stage is the scenes themselves, windowed (§4), so nothing the size of the map is copied.
Scene A covers no ideaforge frame (F-3): with a 5 km prior disc around any dev frame the window lies inside scene B, so the harness exercises the mosaic only at the seam, not for localisation. The number to expect is the pan-B figure (about 84). The old RGB map stays as the regression map (ladder step a).

**Image:** the x86 twin (`base/build.sh x86` → my own `FROM` that image, same pinned numpy/torch), run on a teammate's machine (driver >= 560, `docs/RUNBOOK_X86.md`) and later the H100, with `harness/evaluate.py --run-preprocess --preprocess-image`. Freezing then stores `preprocess_image.tar`. The Orin can run the same preprocess as a fallback (slower).
**Time for a 100×100 km map** (the two test scenes together are 646 km2 of valid area, about twice scene B alone): measured scaling from this repo's runs: small map 44 s for 27.5 km² (→ 16,020 s = **4.4 h**), pan B 553 s for 458 km² (→ ~12,000 s = **3.4 h**), both on the 4060 laptop GPU. On an Orin NX expect ~8x (≈ 30 h, too long for the 24–48 h window), so x86 it is. Every number here is extrapolated, not measured on 100 km; a dry run on a synthetic 100 km mosaic is part of S4.
**Open point:** numerical agreement between a store built with torch fp16 on x86 and queries encoded by TRT fp16 on the Orin. R3 already mixes a torch-built store and a TRT query encoder on the 4060, but the Orin build is not yet tested (checked in step c).

## 7. Team image

`Dockerfile`: `FROM uav-geoloc-base:jp6-arm64`, based on `starter/Dockerfile` (torch/torchvision/cusparseLt/`PIP_CONSTRAINT` kept unchanged). Neutral name `uavloc:dev`, labels only `org.opencontainers.image.title="uav localisation runtime"`; no `--build-arg` with paths; build from a clean context folder; `.dockerignore` = `*` + allow-list.
**Extra pip packages** (checked on PyPI today: newest release with a `cp310 manylinux aarch64` wheel; numpy 1.26.4 compatible):

| Package | Pin | cp310 aarch64 wheel? | numpy 1.26.4 OK? | Needed? |
|---|---|---|---|---|
| opencv-contrib-python-headless | 4.10.0.84 (kit pin) | yes (starter) | yes | yes |
| rasterio | **1.4.4** (1.5.x has no cp310 wheel) | yes `manylinux_2_28_aarch64` | yes (≥ 1.24) | yes (map windows) |
| pyproj | **3.7.1** (3.8 has none) | yes | yes | yes |
| pyyaml | 6.0.3 | yes | yes | config |
| scipy | **1.15.3** | yes | yes (≥ 1.23.5) | only if the 3 imports remain after audit |
| scikit-learn / joblib / pandas / pyarrow | 1.7.2 / 1.6.0 / 2.3.3 / 25.0.1 (wheels exist) | yes | yes | **avoided** by the numpy gate and a pandas-free serve (saves ~250 MB) |
| pygeomag | 1.1.0 (pure python) | none-any | n/a | maybe (declination); if only used for convergence it is replaced by `pyproj` |
| kornia, safetensors, lightglue | — | not needed | — | not needed for R3 |

All are pre-built wheels, so nothing compiles under QEMU. **Numpy-2-only code:** none found on the run path (grep for `np.float_`, `np.in1d`, `np.trapz`, `np.row_stack`, `copy=False` found only `geoloc/synth/pairs.py`, not copied). The repo itself runs on numpy 2 today, so the real check is the S2 test under numpy 1.26.4 (a venv with `numpy==1.26.4` on the laptop, **will ask before installing**). **torch 2.6.0 (repo) → 2.8.0 (Jetson wheel)** is a bigger risk than numpy: XoFTR/DINOv2/TRT behaviour must be re-validated on 2.8.0 + TRT 10.3; the x86 twin (also 2.8.0) is the first place that shows differences.

## 8. Memory and time budget

**Measured (R3 on the 4060, 377 frames):** mean 3.31 s/image, median 2.67, p90 6.03, 0 frames over 30 s (`n_over_time_limit`); `torch_peak` 2.2 GiB, `rss_peak` 2.3 GiB; 8 m level used for 71 % of the frames, 16 m for 29 %; fine stage 0.18 s median per candidate (0.50 p90), ≤ 10 candidates. (The `n_le1s`/`pct_le1s` columns of the results row are accuracy buckets in σ, not time.)
**Unmeasured:** the Jetson. The Orin NX has roughly an eighth of this laptop GPU's compute, so 3.3 s could become 20–30 s, with p90 over the 30 s limit. This is the main schedule risk and is exactly what the Nano run measures (Nano is slower than the NX, so it is a conservative upper bound).
**Memory (16 GB NX / 8 GB Nano, shared with GPU, `/tmp` tmpfs counts):** DINOv2 + TRT engine ≈ 0.3 GB + XoFTR ≈ 0.2 GB + CUDA/torch context ≈ 1.5–2 GB + working set 2.2 GiB (measured torch peak) + **map window per image**: prior disc 10 km at 8 m = 1250² × 128 × 2 B = **400 MB** (+25 % at 16 m) read from the memmapped store + `/tmp` ≈ 0.2 GB engines. ≈ 5 GB peak on the NX, **tight but plausible on the 8 GB Nano** (the Nano runs the dev frames, not the 51 GB store: a ~2 GB pan-B store). First-touch reads are cold (page cache dropped) → 400 MB per image from NVMe adds ≈ 0.2–0.5 s; hot cache after the first image of a region.
**Where the time goes (4060):** decode+prep, coarse (FFT over the window, 0.74 s on the small map, 1.1–5.5 s on pan B depending on window), XoFTR top-k, PnP. Cut list, in order of loss/benefit, each A/B-able with the existing benchmark: (1) top_k 10 → 5 with early exit once a candidate has ≥ N inliers and the gate P is high; (2) skip the 4 m level (already off); (3) fp16 XoFTR; (4) restrict rotation search `max_deg 4/step 2` to 3 angles; (5) 16 m only when AGL is high; (6) smaller PCA dim (storage and bandwidth). I will not change R3's accuracy settings until the Nano numbers exist.

## 9. Test ladder (order fixed by you: x86 -> arm64/QEMU -> Orin Nano -> Orin NX)

Paths: `K=team_kit`, `S=submission` (both ignored by git). Exact, copy-paste commands for step 1 are in **`docs/RUNBOOK_X86.md`** (it is written for a teammate's machine).

**Data we may use (made in S2, `scripts/make_kit_devset.py`).**
- `submission/devset/`: the **377 dev frames** in the kit's format (raw 16-bit PNG, lens not removed, the schema's columns incl. `lat_gtruth/lon_gtruth`), with **`lat_sc/lon_sc` = truth + a seeded uniform draw in a 5 km disc** (the shipped csv has `lat_sc` = truth, which would leak; checked: max offset 5000 m, mean 3291 m, seed 0, seeded per file name so subsets and orders give the same centres).
- The **123 held-out frames** (`--split test --confirm-test`, `submission/testset/`): not created. They are evaluation only: one run of the frozen pipeline at the end, no choice made from it. I do not run it and no step of this plan reads it before you say so.
- Maps: **both reference-2 pan scenes** as `/data/map` (23.5 GB; two hard links or copies in one folder `submission/map_pan/`), and the old Pleiades tile as the regression map. The sample set from `harness/make_sample_data.py` tests the interface only.

**Step 1 - laptop x86 twin + harness (on a teammate's machine, driver >= 560).** (a) `base/build.sh x86`, the team image on the twin; (b) `harness/evaluate.py` on the sample set; (c) then on the converted dev set with the pan map and `--run-preprocess --preprocess-image` (the x86 preprocess image), `--limit 40 --shuffle 1` first, then all 377. Pass criteria: protocol OK, no stdout leakage, same per-image answers as `scripts/serve_equivalence.py` (S2) within TensorRT noise, `preprocess.log` present, score near 84 on pan (not 93).
**Step 2 - arm64 cross-build + QEMU smoke:** `base/build.sh starter-arm64 --context submission/image --tag uavloc:arm64 --export`; `harness/evaluate.py --platform linux/arm64 --cpu --limit 3` on the sample set. Proves the wheels and imports (numpy 1.26.4, torch 2.8.0 aarch64, scikit-learn 1.7.2); the PyTorch fallback path is the one exercised.
**Step 3 - Orin Nano (JetPack 6.2.2 as is):** `docker load -i uav-geoloc-base_jp6-arm64.tar.gz && python3 tools/freeze.py --check-base` (BASE OK); `first_boot_check.py`; `docker load -i uavloc-arm64.tar`; `harness/evaluate.py` on the sample set, then on the converted dev set (a pan store from step 1 is copied over; `--any-power-mode`, `--limit 60` first). Record start-up time, TRT build time, seconds/image (mean, p90, max), peak memory (minus idle), watts, any 30 s miss, and compare the answers with step 1.
**Step 4 - Orin NX at 15 W:** the frozen files, `tools/freeze.py ...` then `harness/evaluate.py --submission ... --freeze-value ...` without `--any-power-mode`, plus `--shuffle` and a one-container-per-image subset to check determinism. Only after the map release.
**NX day 1 (order matters; details in `docs/FREEZE.md` sections 5 and 6):**
1. Load the image, `freeze.py --check-base`, `first_boot_check.py`; power mode 15 W; `tegrastats` running.
2. **Timing caches on the NX itself** (SPEC 3.1): the `docs/RUN_NANO.md` 9.2 procedure (`UAVLOC_TIMING_CACHE_OUT`, `rm -rf /tmp/trt` first, writable `/out`) -> `trt_timing.cache` + `trt_timing_xoftr.cache`. The Nano caches never ship (a cache from another GPU is ignored silently); `ls submission/models | grep cache` is empty until now.
3. Copy both into `models/` **before the freeze** (`build_models.py --timing-cache ... --xoftr-timing-cache ...`), `sha256sum` them.
4. Start the server twice from fresh `/tmp`: both logs must say `timing cache: read trt_timing.cache` and `timing cache: read trt_timing_xoftr.cache` (3 XoFTR parts); record `ready after` of each (must be under 10 min even without caches: report that worst case too).
5. 20 frames, both starts: identical answers (determinism); then the deadline measurement of `docs/RUN_NANO.md` 9.6 (`MARGIN` lines, 40 frames with deadlines 1.0 / 1.5 s) -> `scripts/deadline_margin.py` -> set `SOFT_S` / `HARD_S` (p99 of the answer time < 29.5 s).
6. Only then the freeze rehearsal and the real freeze (FREEZE.md section 10).

## 10. Risks and open questions

1. **Dev set the organisers expect for tests.** We use their schema and `harness/evaluate.py`; the only truth-bearing data we have is the 500 ideaforge frames (377 dev). Is a 377-frame, one-scene dev set enough to calibrate the gate? It is what R3 was tuned on; the gate is the most fragile part.
2. **GeoTIFF format of the final map vs our PreparedMap.** The kit says 16-bit, 11-bit values, single band, ~0.28 m, "tentative". Open: CRS (EPSG vs UTM; our code reprojects), tiling/overviews (windowed reads need tiles), nodata, one file or many tiles, and the radiometric stretch. `map_prep` was written for 8-bit RGB (`sat_rgb8.tif`) and the gray path (`__gray`, `ideaforge_pan_b`) is experimental. This is a rewrite of the front of O1, not a copy.
3. **Metadata column names vs our loader.** The kit row has `yaw, pitch, roll, alt, cam_*`; our table has `yaw_dji/pitch_dji/roll_dji`, `agl`, `phi1`, `tilt_*`, `region_group`, etc. They should coincide (the loader copies the same raw metadata) but the R3 equivalence test must prove it on all 377 frames (position, heading, footprint within 1e-6).
4. **Pan quality.** Expected end-to-end ≈ 83.7 (pan-B rehearsal) instead of 92.9. Not addressed here by design.
5. **Weight licences for `DECLARATIONS.md`:** DINOv2 (Apache-2.0 in the code; weights licence text to confirm), XoFTR (code licence, upstream weights), **our fine-tune: "licence not settled, do not redistribute"** (profile header; the HF repo is private). Submitting it inside `models/` is a redistribution to the organisers: please confirm with the owner. `freeze.py` also asks for `--public-datasets`: we trained on Thermal-UAV, UAV-VisLoc synthetic pairs, and organiser dev data → to be listed.
6. **Independence rule and organiser's re-run:** we fit the gate and Tungsten offline on dev/our data (allowed: models). `coral_frame` uses the *map's* stats (allowed) and the frame's own (allowed). I found nothing else that crosses images.
7. **numpy 2 → 1.26.4, torch 2.6 → 2.8.0:** a regression risk I cannot measure until step (a)/(c).
8. **Timing (D6)** is the biggest unknown; the Jetson factor in `benchmark.jetson_factor` is null in the repo.
9. **Prior outside the 5 km claim:** if the organiser's `lat_sc` is off by more than the footprint margin, `prior_disc` misses the truth. R3 on `whole_map` could not fail this way; this is a conscious trade for speed (D4). A cheap safety: `prior radius = 5 km + footprint + 0.5 km`.
10. **TensorRT start-up:** an engine built with a different TRT version does not load (SPEC); we build at start-up, so the risk is the build time on the NX at 15 W (to measure) and a failing build (PyTorch fallback is the answer).
11. **First-boot/page-cache:** cold 400 MB window reads per image on a 51 GB store; if NVMe is slower than expected, a coarse spatial block cache in `/tmp` (counted in the 16 GB) is the mitigation.
12. **`.git` and names** are handled by the whitelist copy + scrub (§1); the remaining human risk is a file added to `submission/` by hand: the check script runs on `frozen/` as the last step.

## 11. Implementation order (one stage at a time, each ends with a test). S0-S2 are done (section 12)

- **S0** housekeeping: `.gitignore` lines, move the extracted base out of the repo root (your call), credentials decision.
- **S1** import audit + whitelist + `build_submission.py` with the scrub check; no behaviour change.
- **S2** serve driver reproducing R3 on the 377 dev frames in-process (equivalence test against the R3 per-image parquet, same prior), the Thermal-UAV joblib gate (D1), `prior_disc`.
- **S3** `code/run serve` (protocol, watchdog, stdout discipline), harness sample run (test ladder (a)).
- **S4** `code/preprocess` + the pan GeoTIFF reader; x86 image; synthetic-100 km dry run for time/size.
- **S5** the team image and QEMU smoke (b); Nano run (c); cut list as measured.
- **S6** NX run at 15 W, `DECLARATIONS.md`, freeze rehearsal on a throwaway copy (never on the real map before it is released).

Long jobs (encodings, full evaluations, image builds, QEMU runs) are given to you as commands, not run by me (project rule).

## 12. Status: what S0-S2 delivered (2026-11-06), and what you run

**S0 housekeeping (done).** `.gitignore` block added; `blobs/ index.json manifest.json oci-layout` moved into `team_kit/base_image_oci/` (ignored). Nothing committed.

**S1 import audit + scrub (done).** `scripts/import_closure.py` (static closure incl. lazy imports: 53 modules, 7,820 lines; third-party it can reach: cv2, joblib, numpy, pandas, pyproj, rasterio, scipy, sklearn, tensorrt, torch, plus kornia and lightglue behind matcher branches that the frozen config does not enable - the image deliberately lacks them, and S3 asserts they are never imported); `scripts/build_submission.py build|check` (410 kB `submission/code`, 0 hits; the only hit in the repo was a docstring in `geoloc/__init__.py`, edited); `scripts/submission_denylist.txt` (**add the other members' names / user names / roll numbers**). Two small refactors so the serve path avoids the dataset loaders: `prepare_frame` moved to `geoloc/io/frame_prep.py`, `wrap_deg` / `grid_convergence_deg` to `geoloc/geometry/convergence.py` (both re-exported from the old modules; 71 related tests and the full suite pass: 982 passed, 3 skipped).

**S2 serve driver (done, smoke-tested on 4 frames, full run is yours).** `geoloc/serve/{row,gate,locator}.py`, `configs/serve/r3.yaml` (the effective R3 config, hash source `51186d627635`, `prior_disc`), `scripts/export_serve_config.py`, `scripts/fit_serve_gate.py`, `scripts/gate_tu_check.py`, `scripts/serve_equivalence.py`, `scripts/make_kit_devset.py`, tests `tests/test_serve_row.py` and `tests/test_submission_tools.py` (12 tests). Facts established:
- Frames from the raw PNG equal the benchmark's pre-baked 8-bit frames **bit for bit** (6 dev frames, both variants); the row-derived `phi1`, tilts, AGL and convergence equal the meta table to 1e-9.
- The Locator runs with the **true position set to NaN** and still works, so the R3 path does not read the truth anywhere (on the 4 smoke frames, and by code reading: the only read is `normalize.camera_pose`'s default centre, which the pipeline overrides).
- 4-frame smoke, R3 settings: answers within 0.40 m of the benchmark's (median 0.23 m, the yaml's 4-decimal hfov), s1 within 2e-4, verified flags equal. With the jittered prior and `prior_disc`: the same answers, 3.5 s/image.

**Commands for you (laptop GPU unless noted).**
```
# 1. the Thermal-UAV gate with the image's scikit-learn (1.7.2). Needs a throwaway venv = an install: tell me if you want me to do it.
cd ~/INTER_IIT/interiit15.0
uv venv /tmp/gate_venv --python 3.11 && uv pip install --python /tmp/gate_venv/bin/python "scikit-learn==1.7.2" "numpy<2.3" pandas pyarrow pyyaml joblib pyproj rasterio opencv-python-headless scipy
PYTHONPATH=. /tmp/gate_venv/bin/python scripts/fit_serve_gate.py --tu outputs/benchmark/TU_gate_run/thermal_dev_every3 --out submission/models/gate.joblib
# 2. equivalence with the R3 run (reproduces the benchmark; 377 frames, about 20 min)
PYTHONPATH=.:scripts .venv/bin/python scripts/serve_equivalence.py --prior run
# 3. the serve setting: jittered 5 km prior, prior_disc, with a DEV-ONLY gate fitted by .venv (scikit-learn 1.9.1; the shipped 1.7.2 gate loads only in the image's version)
PYTHONPATH=. .venv/bin/python scripts/fit_serve_gate.py --tu outputs/benchmark/TU_gate_run/thermal_dev_every3 --out /tmp/gate_dev.joblib
PYTHONPATH=.:scripts .venv/bin/python scripts/serve_equivalence.py --prior jitter --gate /tmp/gate_dev.joblib
# 4. rebuild and rescan the package (any time)
.venv/bin/python scripts/build_submission.py build
```
Step 1 needs no torch (the fit imports only pandas / scikit-learn / yaml / joblib). The equivalence runs write `outputs/serve_equivalence/equivalence_<prior>_<region>.{csv,json}`; the json has the median / p95 / max distance to the benchmark's answers and how many differ by more than 1 m and 10 m.

**Open for S3 (next):** `code/run serve` (start-up, watchdog, stdout discipline), the TRT engine build in `/tmp` with the ONNX in `models/` (F-2), the answer when the PnP rejects (§3.2), the DINOv2 hub code vendored under `models/torch/hub/` (`TORCH_HOME=/data/models/torch`; scanned clean: 1.2 MB without notebooks).


## 13. Status: S3 (serve loop, determinism, gate provenance, team image) - 2026-11-06

**Why the serve path differs from the R3 run by 0.2-0.4 m (measured, `scripts/serve_attribution.py`, 8 frames, same GPU, same engine file).**
Two inputs differ, nothing else: (1) the grid convergence (and so phi1) is computed at the *search centre* in serve, because the true position is unknown, and at the *true position* in the benchmark's meta table (differences of 0.002-0.015 deg); (2) the benchmark's camera has the yaml's hfov rounded to 4 decimals. With both aligned the 8 answers equal the benchmark's to 0.000 m; with one only, 0.01-0.34 m remain. The fine stage is not a smooth function of its input (a 1e-6 relative change of f moves 4 of 8 answers by up to 0.55 m; 1e-9 moves none), so any float-level input difference gives this size of change; it is not an error and has no bias. Not the cause: the region (whole_map used for the comparison), the engine (same file), TensorRT vs torch, GPU non-determinism (below).

**Determinism (SPEC section 6), measured:** same frames twice in one process, in the opposite order, in a fresh process: **bit-identical** positions (8 frames); through the real `code/run serve` (engine rebuilt in every process): 4 frames x (fresh process, shuffled order, one process per frame) all byte-identical RESULT lines. TensorRT engine builds (`scripts/trt_determinism.py`, n up to 27 only, TensorRT 10.16): the plan files differ between builds, **outputs bit-identical**; with a shared timing cache the plans are identical. Not yet measured: n up to 95, TensorRT 10.3 on the Orin (this is what the full command below tests). What the code does: `geoloc/serve/determinism.py` (cudnn deterministic / benchmark off, `use_deterministic_algorithms(warn_only)`, fixed `CUBLAS_WORKSPACE_CONFIG`, constant reseed of random / numpy / torch / cv2 before every image), engine built with a timing cache when `models/trt_timing.cache` exists, a prebuilt engine in `models/engines/` preferred, TensorRT output checked against torch fp16 (cosine >= 0.98 else torch).

**Gate provenance.** `fit_serve_gate.py` refuses a training run that is not thermal_uav and a scikit-learn other than 1.7.2 (`--smoke-only` writes `purpose: smoke_only`); the sidecar records `trained_on`, `purpose`, `scikit_learn`, `joblib_sha256`. `build_submission.py check` (and so `build`, and `build_models.py`) refuses any `*.joblib` whose sidecar is missing, not thermal_uav, not `ship`, not 1.7.2, hash-mismatched, or lacking the dropped timing feature. `build_models.py --smoke` writes only to `submission/models_smoke/`.

**S3 delivered.** `geoloc/serve/server.py` (protocol, stdout discipline, one line per row, soft deadline 25 s via `verify(deadline=)`, hard SIGALRM guard 28 s, start-up failure = READY + no_match), `engine.py`, `warmup.py`, `determinism.py`, `configs/serve/run` (-> `code/run`), `configs/serve/image/` (-> `submission/image/`: the starter Dockerfile plus pinned requirements, neutral label), `scripts/build_models.py`, `scripts/serve_driver.py`, `scripts/serve_determinism.py`, `scripts/trt_determinism.py`. Tests: `tests/test_serve_server.py` (10), gate rules and image pins in `tests/test_submission_tools.py`; full suite 1002 passed, 3 skipped. **Not done:** `code/preprocess` (S4: the multi-scene mosaic, the 100 km store, the prepared map layout `preprocess/{manifest.json,features/,map/}` that the server already expects), the shipped gate (needs scikit-learn 1.7.2), the arm64 build and any Jetson run.

Commands for you:
```
# gate for shipping (needs a throwaway venv with scikit-learn 1.7.2 = an install: your go-ahead first)
uv venv /tmp/gate_venv --python 3.11 && uv pip install --python /tmp/gate_venv/bin/python "scikit-learn==1.7.2" "numpy<2.3" pandas pyarrow pyyaml joblib pyproj rasterio opencv-python-headless scipy
PYTHONPATH=. /tmp/gate_venv/bin/python scripts/fit_serve_gate.py --tu outputs/benchmark/TU_gate_run/thermal_dev_every3 --out submission/models_in/gate.joblib
.venv/bin/python scripts/build_models.py --gate submission/models_in/gate.joblib
# TensorRT build determinism at the real profile (about 20 min on the 4060)
PYTHONPATH=. .venv/bin/python scripts/trt_determinism.py --builds 3 --n-max 95
# the SPEC section 6 test on 24 frames with the dev-only gate (about 15 min)
PYTHONPATH=. .venv/bin/python scripts/serve_determinism.py --data /tmp/uavloc_data --n 24 --fresh 6      # layout exists: see the script's --setup
```

## S4 delivered: `code/preprocess` (geoloc/preprocess/{scenes,mosaic,run}.py, configs/serve/preprocess)

Reads every `*.tif` under `/data/map` (sorted by relative path), per-scene valid-pixel 2-98 % stretch for non-8-bit scenes (exact histogram for uint16; scene B gives 344/503 as in the pan experiments), mosaic on the union UTM grid at 0.30 m with **first scene wins, no feathering, no co-registration** (a deviation from the sketch in section 6: simpler and deterministic; the 2.8 m offset of the two reference-2 scenes shows as a seam only where both have data), 0.30 m COG with overviews 2 and 4 only (the pipeline reads 0.3, 0.6 and 1.2 m), DINOv2 + PCA features at 8 and 16 m (torch fp16, same code as `scripts/encode_map.py`), `features.stats/` (the CORAL statistics, precomputed because `preprocess/` is read-only at serve time), and the **small serve map**: only the verify GSD level (1.2 m, `verify.gsd_m`) as its own COG (16x fewer pixels; `PreparedMap.read` returns exactly the values it returned from the overview of the big file, tested). The 0.30 m map lives in `/data/preprocess/.work` and is removed at the end (disk need on the 100 km map: roughly 2x the compressed 0.30 m map, measure on the dry run). Log: `/data/preprocess/preprocess.log`; every failure ends in a `PREPROCESS FAILED` line and exit status 1; `PREPROCESS_RESUME=1` continues an interrupted run. Tests: `tests/test_preprocess.py` (stretch, mosaic rules, serve-map equivalence, a whole run on two synthetic scenes twice = byte-identical features and statistics).
Measured on the 4060 (python 3.10 venv, torch 2.8 cu126): old RGB map (27.5 km2): 84 s, 0.14 GB output (features 0.13 GB, serve map 10 MB); the features are not bit-identical to the store of the benchmark (cell cosine mean 0.984 at 8 m / 0.977 at 16 m, min 0.69 at one cell; 5.6 % of the 8 m cells below 0.95, 0.6 % below 0.9). **Cause found (2026-11-07, CPU only, `/tmp` scripts not kept):** the PCA basis, nothing else. (1) valid mask and valid_frac of the two stores are identical, the 1.2 m gray maps are identical (max abs diff 0), so stretch / resampling / nodata / edges are not involved; the low-cosine cells are isolated (clusters of 1 to 19 cells), unrelated to the distance to the map edge. (2) Re-encoding a 91 x 91 cell window (16 tiles, same tile layout) on the CPU in fp32 with the NEW store's PCA gives cosine 1.0000 against the new store; with the OLD store's PCA it gives 0.99999 (min 0.9998) against the old store. So the encoder, the tiling and the map pixels are the same, GPU fp16 equals CPU fp32 to 4 digits, and torch 2.6 (main .venv) = torch 2.8 (image pins). (3) The two PCA fits agree on the 120 strong components (|cos| >= 0.999) but 8 weak components (the tail, 2.2 to 2.5 % of the variance) differ by |cos| 0.995 to 0.999; the fit samples tokens produced by the GPU encoder, so the tail rotates a little between runs. A cell whose vector has a large tail share has the lower cosine. Consequence: serve encodes the query with the PCA stored in the same feature store (manifest), so query and map always share one basis; the difference between the two stores has no meaning for matching. The end-to-end run on 377 frames is still the check.

**Gate on hold.** The Thermal-UAV gate was fitted once with scikit-learn 1.7.2 (`gate_tu_check`: old map 93.3 / pan 84.5 against 92.4 / 84.1 for the in-domain out-of-fold gate) and then withdrawn from `submission/models`: the TensorRT XoFTR and the early exit change `v_inlier_margin` and friends, so the shipped gate must be refitted on features computed with the final serve settings. Until then `submission/models_testonly` (`fit_serve_gate.py --test-only`, `build_models.py --smoke`, file `TEST_ONLY_GATE.txt`) is the only gate around, and build_submission refuses to package it.


## 15. TensorRT XoFTR + CFOG + early exit (branch feat/serve-trt-cfog, uncommitted; 2026-11-07)
Serve wiring done and CPU-tested: `verify.engine` (torch | trt | trt_fp32; shipped config = **trt_fp32** until the fp16 pipeline check), engines built at start-up per
part with PyTorch fallback (counted), timing cache, per-stage stderr log + `scripts/stage_table.py`, soft/hard 29.0 s deadline (`geoloc/verify/budget.py`), CFOG rerank
(`coarse.cfog`, reads the same 1.2 m serve map; `features.preprocess` stays refused). Engine profile from the geometry of EVERY dev frame of old-map, pan and Thermal-UAV
(`scripts/xoftr_shapes.py`, CPU, 90330 tiles incl. the 5 coarse rotations; the synthetic 100 km map gives the same sizes as pan: tile size does not depend on the map):
backbone side 104-1024 px (old/pan 120-1024, Thermal-UAV 104-472, 18 % of tiles < 160), coarse sequence 182-15488, fine M bound 182-9108 (median 396). The first
profile (hw min 160) was wrong for 18 % of the tiles. Now one wide profile hw 64/416/1024, seq 64/1024/16384, M 1/512/2048 (M > 2048 runs in chunks).
Laptop RTX 4060 (`scripts/xoftr_profile_bench.py`, fp32): the wide profile builds faster (backbone 5.8 s vs 8.4, coarse 6.2 vs 7.0, fine 7.5 vs 9.8) and runs within
about 5 % of the old narrow one (backbone 448 px 11.7 vs 11.5 ms, 960 px 56.4 vs 54.1; coarse 1400 tokens 5.4 vs 5.1 ms, 15000 59.4 vs 56.2; fine 1024 windows 22.1 vs 21.3), so no
second profile. A small-only profile (64-512) is no faster, so it is not used. **The profile is also the limit**: the matcher reads its tile limits from the profile's hw range (`MinimaXoftrMatcher.tile_limits`; a separate `max_side` / `min_side` key is refused) and
both tiles of a call share one scale (`trt_xoftr.fit_scale`): a side above 1024 is scaled down (the old rule `min(1, 1024 / longest side)`, unchanged), a side below 64 is scaled up, a
pair no single scale fits (aspect 16:1 or worse) is skipped (no matches, counted in `tile_stats`). Coarse tokens are then (side / 8)^2 = 64..16384 (the profile's seq range; `resolve_profile`
refuses a profile where it does not contain that), and the fine engine splits any M into chunks of at most 2048 (min 1). On all dev tiles (45165 pairs): raised to the minimum 0, skipped 0, scaled down by the 1024 cap 118
(old-map and pan only, 59 each; Thermal-UAV 0). Before this the minimum was not enforced: a tile below the profile minimum went to PyTorch (counted as a fallback). **Precision and speed of the TensorRT path (laptop, 20-frame stress subset = the 7 frames with flips in the full step-1 runs + 13 regular ones, 80 candidates; `scripts/xoftr_variants.py`, `xoftr_variants_compare.py`):**
the PyTorch reference is not true fp32 either (no autocast anywhere, matmul TF32 off, but cuDNN TF32 ON for the convolutions, torch's default) and TensorRT's TF32 flag is ON by default (TensorRT 10.3,
checked on the builder config). True fp32 = `torch_strict` (cuDNN TF32 off) and `trt_fp32_notf32` (`verify.xoftr_trt.tf32: false`): they agree with 0 flips, position difference median 0, p95 0.025 m, max 0.027 m,
so the engines are sound; every TF32 variant differs from true fp32 by 2 verified flips and up to 10 m on one wrong-place candidate. All flips but one are within 1-4 inliers of the threshold 15; the exception is a
wrong place with 234 mostly wrong matches (RANSAC lottery). fp16 flips 5-7 candidates, only wrong places go up (false verifications), and its engines are not reproducible across builds (a rebuild changed 2 flips and the inlier count of 27 % of the candidates).
**A bug made TensorRT slower than PyTorch**: `XoftrTrt._backbone` took the three outputs with three engine calls (`(bb(image=img)[k] for k in ...)`), 3x the backbone time since the first TensorRT commit; results unchanged. Fixed.
Seconds per candidate, median (mean), alone on the GPU, 80 candidates: torch 0.201 (0.289), torch_strict 0.212, trt_fp32 0.136 (0.202), trt_fp32_notf32 0.153 (0.222), trt_fp16 0.081 (0.121); before the fix trt_fp32 0.234, fp16 0.111.
Backbone alone (`scripts/xoftr_backbone_bench.py`): 30 vs 40 ms at 704 px, 56 vs 77 ms at 960 px, TensorRT vs PyTorch; the dedicated CUDA stream and alternating shapes cost nothing (`xoftr_backbone_alt_bench.py`).
Early-exit replay on Thermal-UAV: `scripts/early_exit_replay.py`. All GPU checks, in order, with commands: `docs/RUN_TRT_CFOG.md`.
Licence facts for the declarations: `docs/LICENCE_FACTS.md`.

## 16. Gate decisions (2026-11-08): engine, polarity, early exit, the shipped gate
Decided on the numbers below; all measured on the 4060 laptop, CPU-only steps re-run with the commands in `docs/RUN_TRT_CFOG.md`.

| setting | decision | evidence |
|---|---|---|
| `verify.engine` | **trt_fp32** (TF32 on; `verify.xoftr_trt.tf32` absent = on) | pan map, serve path, 377 frames: torch 50.578 / 2 wrong / 4.32 s per image, **fp32 50.897 / 1 wrong / 3.55 s**, fp16 50.674 / 1 wrong / 2.74 s (-0.22 points, 23 % faster, but its engines are not reproducible across builds). The fp32 / fp16 choice for the Nano waits for the Nano timings (`docs/RUN_NANO.md` section 9). |
| `verify.polarity` | **both** (adaptive rejected) | adaptive against fp32 on pan: score 50.674 (-0.223, inside the 0.3 limit), wrong answers 1 -> 1, but **not faster** (3.63 against 3.55 s per image, max 12.7 s against 8.2 s); 2 frames changed, both worse (net -14 points) |
| `verify.early_exit_inliers` | **30** (was null; changed to 40 on 2026-11-09, section 20) | `scripts/pick_early_exit.py` on Thermal-UAV thermal_quick (466 frames), all serve settings: off 50.549 (6 wrong, verify 0.697 s per frame, 10.0 candidates), **30 50.549 (6 wrong, 0.160 s, 2.22 candidates)**, 50 50.678 (6 wrong, 0.183 s), 80 50.549 (6 wrong, 0.246 s). Smallest N within 0.3 points of off with no more wrong answers: 30. |
| deadlines | soft 29.0 s / hard 29.0 s (`geoloc/serve/server.py`); `serve.per_candidate_s` 2.5 | unchanged |
| `coarse.cfog` | on: rerank, k 50, cell/2, alpha 2.0 | unchanged (EXP cfog_C2b) |

**The shipped gate** (`submission/models_in/gate.joblib`, copied to `models/gate.joblib` by `scripts/build_models.py`): gradient boosting + isotonic, sigma-band multiclass, seed 0, features `coarse_v0` + `verify_v0` minus
`v_time_chosen_s` (a timing), `allowed_km2`, `valid_cells` (26 columns), fitted on the 2765 frames of `TU_ee30` (Thermal-UAV `thermal_dev_every3`, the serve settings above, code commit `d0fe11d`) with scikit-learn 1.7.2 (the image's).
Its `gate.json` says `purpose: ship`, `trained_on: thermal_uav` and `train_run` (name, set, frames, full git commit); `build_submission.gate_problems` refuses a gate without them, with another scikit-learn, or whose joblib hash does not match.
The run named is the one it was fitted on: `fit_serve_gate.py --annotate` recomputed the table of `TU_ee30` and checked its hash against `train_matrix_sha256` before adding `train_run` (the gate itself was not refitted). Nothing from ideaforge was used to fit it.

`scripts/gate_tu_check.py --unverified-no-match`, the Thermal-UAV gate applied to the 377 ideaforge dev frames (benchmark path with the serve settings; out-of-sample for the gate; the 123 held-out frames were not used):

| map | score (of 1) | answer rate | wrong answers | missed (answerable but not answered) |
|---|---:|---:|---:|---:|
| pan (reference-2 pan map) | **0.8573** | 86.5 % | 0 | 17 |
| old map | **0.9194** | 93.6 % | 0 | 18 |

For comparison, a gate fitted out-of-fold on the ideaforge frames themselves (not shipped; fitted on the data it is scored on) gives pan 0.8737 (3 wrong) and old 0.9279 (6 wrong): the Thermal-UAV gate gives up 1.6 / 0.9 points and never answers wrongly on either map.
Not yet measured with this gate and the early-exit-30 serve config: the end-to-end serve runs (`serve_e2e.py` on pan, then old; commands in `docs/RUN_TRT_CFOG.md` section 11).


## 17. SPEC compliance follow-ups (2026-11-08, CPU only)
1. **Deadline margin (SPEC 3.5).** `serve` now logs `MARGIN <file> total= to_limit= over_hard= write= [alarm_lag=]` per image (`geoloc/serve/server.py`; `alarm_lag` = when Python ran the SIGALRM handler minus when the hard timer was due), `UAVLOC_SOFT_S` / `UAVLOC_HARD_S` override the deadlines for a measurement run (never set in the image), and `scripts/deadline_margin.py` turns runs into harness-minus-server overhead, `alarm_lag`, candidate times and a proposal. No Nano run exists (`~/INTER_IIT/nano_runs` absent): the numbers below are the laptop's, `submission/runs/pan/e2e_final` (377 frames, final config): harness seconds mean 2.58 / p99 8.15 / max 8.88; overhead p99 5 ms; candidate p99 0.57 s, max 0.62 s; no timeout happened, so the lag bound is the largest candidate: **proposal HARD_S 28.6 / SOFT_S 28.0**, not applied (29.0 / 29.0 stay; worst case 29.63 s). The Nano / NX measurement is `docs/RUN_NANO.md` 9.6.
2. **NX timing caches (SPEC 3.1):** the "NX day 1" block under step 4 above; `docs/FREEZE.md` section 5.
3. **Preprocess determinism (SPEC 4).** `scripts/preprocess_determinism.py` (two runs, one root path, compares every file; `preprocess.log` without time stamps). First result: **not repeatable** (7 files differed). Causes and fixes: (a) the math thread count changed the float16 features by one ulp in ~0.04 % of values (4 vs 2 threads) -> `determinism.fix_threads(4)` pins the count for the preprocess; (b) `created` / per-level `seconds` in the manifests (and the map-statistics key that hashes them) -> `record_times = False` in the preprocess, times only in the log. After the fixes: **13 of 13 files identical** with `OMP_NUM_THREADS` 4 and 2 given to the two runs (CPU encoder, synthetic two-scene map, `outputs/preprocess_determinism_v3.json`). The GPU path is not yet checked (command in `docs/FREEZE.md` section 3), and the list of what can differ on other hardware plus the questions for the organisers are there too. Tests: `tests/test_preprocess_determinism.py` (CPU), assertions added to the GPU test in `tests/test_serve_preprocess.py`.
4. **`docs/FREEZE.md`**: attestation-free build, pinned dependencies (Nano pip freeze still to take), cleaning, NX caches, deadline proposal, the `freeze.py` commands, storage table (`preprocess/` about 51 GB is an estimate; image layers unmeasured), `DECLARATIONS.md` items (fine-tune licence pending), final tick list.
5. **Final pan preprocess (2026-11-08, `docs/RUN_PAN_FINAL.md`).** The preprocess manifest now records `code.git_commit` (the built code carries `BUILD_INFO.json`: no git in the container) and the sha256 of every model file; `submission/code` rebuilt from commit 79b8809 (clean). Container finding: the unmodified x86 image does not run torch on this laptop (driver 550, GeForce: the image's forward-compat libcuda, Error 804); a laptop-only shim image works (D3 update). `scripts/final_preprocess_check.py` checks the output (`output`) and compares a serve run with `e2e_final` (`serve`). Commands for the build, the harness preprocess into `submission/runs/pan_final/preprocess`, the checks and the Nano rsync are in the doc; the run itself is the user's (GPU, about 55 min).


## 18. Query transform Tungsten: the fine-tuned set from the coarse fine-tune branch (opened 2026-11-09; the rule below is registered BEFORE any number)
Source: branch `origin/AK_coarse_finetune_thermal_generator`, commit **a1282257843c91b6135a447a05a6c76d73289c14**, `pan_coarse_ft/weights/*/all.npz` (read: `pan_coarse_ft/README.md`, `REPLICATE_LEVEL2.md`). Seven files: `nce_place_384_pan_r8s0`, `nce_place_384_pan_l2_pneo_gray_S_s{0,1,2}`,
`nce_place_384_pan_l2_mix_gray_s{0,1,2}` (Tungsten 384 x 384 + b, meta step 6000). Installed as `outputs/query_transforms/dinov2/<name>/{all.npz,SOURCE.json}` (git-ignored; SOURCE.json: commit, variant, seed, meta, sha256). The 123 held-out frames are never used.

### 18.1 Compatibility (CPU, checked by reading code and by running our loader on the files)
| item | their side | our serve path | verdict |
|---|---|---|---|
| file format | `all.npz` with `W`, `b`, `meta` (JSON string); Tungsten 384 x 384 float32, b 384; meta `step 6000`, `areas_held_out []` | `qtransform.load_affine` reads `W`, `b`, `meta`; `transform_fold: all` reads only `all.npz` (no `held_out` check) | all 8 files (the shipped one + 7) load unchanged; test `test_branch_files_load_unchanged_...` |
| where Tungsten acts | `Adapter`: x' = mu + d + d dW^T + b, d = x - mu, mu = mean of the canvas's valid tokens; the saved Tungsten is `I + dW` | `apply_pre`: x' = mu + Tungsten (x - mu) + b, same mu, on the raw DINOv2 tokens before the map PCA | identical formula; the test applies our function and their formula to random tokens with each of the 7 W (atol 2e-4) |
| token space | raw tokens of `encode_canvases(..., return_tokens=True)`, torch fp32 encoder | the same function; serve encodes with the TensorRT plan (fp16) | same space. The current Tungsten has the same torch-vs-TRT situation. The comparison below uses the TRT encoder, i.e. the serve path |
| after Tungsten | training tail: PCA, L2, self-centre, M1 re-scaling (the training loss) | `nce_place_384+coral_frame`, `coral_shrink 0.1`, `transform_fold: all` | their own deployed score (README step 6) used the same `nce_place_384+coral_frame` with `transform_fold=all`; the current Tungsten has the same M1-trained / CORAL-deployed split: not a new mismatch. The profile `ideaforge_f4.yaml` and all coarse code are unchanged on the branch (`git diff` empty) |
| map side | none: Tungsten is query-side only | `load_map_stats` key = level manifest entry + array shape; the coarse benchmark cache key contains the transform files | **no map-store / preprocess rebuild needed**: `preprocess/` does not depend on Tungsten (the old pan preprocess is reused for the e2e below) |
Mismatches to know about (none stops the comparison):
1. **The benchmark `ideaforge_pan` is scene B alone** (`map_site ideaforge_pan_b`, 323 km2), not the A+B mosaic. The mosaic exists only in the serve path (`code/preprocess`). The coarse sweep and the full benchmark therefore run on pan B (the same map as `serve_pan_N30` and the gate check); the A+B mosaic is exercised by the e2e run of step 4.
2. **Same ground.** Their crops are cut from scene 268234931 (= our scene B) on the d1 tile and moved onto the d1 georeference by (-3.82 E, +2.65 N): the same ground as our 377 dev frames, whose truth lies on it. The shipped Tungsten was fitted on Thermal-UAV and never saw this ground. A better dev score is therefore partly same-ground adaptation and says less about the unseen evaluation map; the numbers below are an upper bound of the gain. Variants were also compared on these dev frames (selection on dev), as their README says.
3. Their quoted 80.8 -> 85.9 % is a different pipeline (torch fp32 encoder, search on the 27.5 km2 d1 tile, no CFOG, no TensorRT, no early exit): not comparable with ours. Our baseline in the serve settings is the shipped Tungsten: coarse top-1 81.96 / top-10 91.78 % on pan B (`serve_pan_N30`, within 100 m), to be re-measured in the same sweep.
4. Their crop generator and the pseudo-thermal maps need organisation-private data (a Pleiades scene, a private generator checkpoint): only r8 (PAN crops) could be retrained on the evaluation map during the 24-48 h window, and only with the generator and crop tools on the preprocessing machine (not part of the frozen `code/` today).

### 18.2 The pre-registered rule (scripts/pick_query_transform.py implements it; unit-tested)
Coarse-only runs on `ideaforge_pan` / `ideaforge_dev` in the serve settings (prior disc, CFOG on, TRT encoder, polarity both): `qt_current` (the shipped Tungsten) and the 7 files. Metric: coarse top-1 within 100 m (`coarse_r1_lt100`); top-10 is reported.
1. a variant's score = the mean top-1 over its seeds (pneo_gray_S and mix_gray: 3 seeds; r8: one seed);
2. leader = the 3-seed variant with the highest mean top-1 (tie: higher mean top-10);
3. r8 cannot win on a mean; the tie rule: if |leader mean - r8| <= 0.5 points, **prefer r8** (it can be retrained on the evaluation map);
4. if r8 is better than the leader by more than 0.5 points, the rule keeps the leader and the case is **flagged** to the user;
5. the shipped Tungsten is **seed 0** of the chosen variant (never the best seed).
**When it wins (my proposal for "if it wins", to be confirmed; not part of the choice):** it replaces the shipped Tungsten only if (a) its coarse top-1 is not below the shipped Tungsten's (seed 0 and the variant mean), (b) the full serve benchmark on pan B (`serve_pan_N30_qt`) has a score >= `serve_pan_N30` and no more wrong answers, (c) the Thermal-UAV gate is not refitted and its check on the new run (`gate_tu_check.py`, row TU+V) has no more wrong answers than the current 0 and an answer rate not lower by more than 2 points (otherwise: report that the calibration broke and stop), (d) the e2e run on the same old pan preprocess has no more wrong answers than `e2e_final` and a score >= it.

### 18.3 Commands (GPU, yours; wait until no preprocess is running, one job at a time)
```bash
cd ~/INTER_IIT/interiit15.0-submission
.venv/bin/python -c "import torch; print(torch.cuda.is_available())"                    # True first (after the suspend problem)
bash scripts/run_qt_sweep.sh coarse        # step 2+3: 8 coarse-only runs (about 6-10 min each), then the rule; logs/qt_<tag>.log, outputs/benchmark/qt_<tag>/ideaforge_dev
# CHOSEN=<the SHIP name it prints>, e.g. nce_place_384_pan_l2_mix_gray_s0
bash scripts/run_qt_sweep.sh full $CHOSEN serve_pan_N30_qt                                   # step 4: the full serve benchmark, 377 frames, about 15-20 min
.venv/bin/python scripts/gate_tu_check.py --tu outputs/benchmark/TU_ee30/thermal_dev_every3 --features coarse_v0 verify_v0 --drop v_time_chosen_s allowed_km2 valid_cells \
    --if pan=outputs/benchmark/serve_pan_N30_qt/ideaforge_dev --unverified-no-match 2>&1 | tee logs/gate_tu_check_qt.log     # CPU; compare the pan rows with the current: TU+V pan 0.8573 (86.5 % answered, 0 wrong)
# e2e on pan with the chosen Tungsten and the SAME old pan preprocess as e2e_final (Tungsten is query-side, the only difference is W); models in a separate folder, submission/models is not touched
.venv/bin/python scripts/build_models.py --gate submission/models_in/gate.joblib --query-transform outputs/query_transforms/dinov2/$CHOSEN --out submission/models_qt   # CPU
R=submission/runs/pan_qt; mkdir -p $R
ln -sfn $PWD/submission/code $R/code; ln -sfn $PWD/submission/models_qt $R/models; ln -sfn $PWD/submission/runs/pan/preprocess $R/preprocess
ln -sfn $PWD/submission/devset $R/dataset; ln -sfn $PWD/submission/runs/pan/e2e_final $R/e2e_final
{ echo "git HEAD $(git rev-parse HEAD)"; .venv/bin/python scripts/serve_e2e.py --root $R --dataset submission/devset --out $R/e2e_qt --python .venv/bin/python; } 2>&1 | tee logs/e2e_qt_pan.log
.venv/bin/python scripts/compare_e2e_runs.py --dir $R --runs final qt --ref final --candidate qt --out outputs/e2e_compare_qt.json
```
### 18.4 Result (2026-11-09; the user cut the plan short: no coarse sweep, no seeds, no e2e)
Decision taken by the user: run the full pan benchmark with `nce_place_384_pan_l2_mix_gray_s0` and keep it only if it beats the shipped Tungsten (`scripts/adopt_query_transform.sh`). `serve_pan_N30` (shipped Tungsten) vs `serve_pan_N30_mixs0` (same serve settings, Tungsten only), 377 dev frames:

| | shipped Tungsten | `nce_place_384_pan_l2_mix_gray_s0` |
|---|---|---|
| `final_score_decide` (points) / share of the maximum (`acc_score_decide`) | 52.42 / 87.37 % | **52.84 / 88.06 %** |
| wrong answers / answer rate | 3 / 90.7 % | 2 / 90.7 % |
| oracle / answer-all score | 54.02 / 43.19 | 54.37 / 44.50 |
| bootstrap 95 % CI of `acc_score_decide` | 77.8-94.7 % | 77.8-96.0 % |

**Adopted** (strictly higher): `submission/models` now ships it (`models/query_transform/provenance.json`: source commit a128225, seed 0, sha256 36e58df8...); the old folder is `submission/models_prev`. The gain is +0.41 points (one fewer wrong answer), inside the CIs; the branch trained on crops of scene B on the same d1 tile as the dev frames, so it is an upper bound. The pre-registered coarse rule was not run (3-seed comparison skipped by decision).


## 19. Mid-term submission (deadline 2026-11-10 23:59; opened 2026-11-09)
Source: `ideaForge_mid_revised-3.pdf` (the guidelines) + `team_kit/interface/SPEC.md` (wins on any disagreement). Scoring text in the guidelines: +10 / +6 / +3 / 0 / -20 (`harness/score.py`); the review is 20 % of the total: idea 40 %, documentation + evidence 40 %, container + interface 20 %.

### 19.1 The ZIP `<team_code>_midterm_submission.zip` (the team code is `$TEAM_CODE` in every command; it is not written anywhere in the repo, and it is never an IIT name)
```
report/<team_code>_midterm_design_note.pdf         design note, <= 10 pages main content: approach, data + models + licences, reject strategy, edge feasibility (Orin profile), limitations, evolution
evidence/results.csv score.json runtime_profile.csv summary.json     the four files of ONE `evaluate.py --submission` run, copied UNCHANGED
evidence/ablation_study.csv                 contribution of components (matcher, EO-to-thermal translation, the reject step ...): from the benchmark runs
evidence/failure_analysis.pdf (+ .md)         where and why it fails or declines (water, cloud, haze, featureless, night, season, high altitude)
evidence/reproduce.sh                       runs `evaluate.py --submission` on the frozen files; sets the seeds; lists the versions added to the base image
container/Dockerfile (+ requirements.txt)   FROM uav-geoloc-base:jp6-arm64
frozen/solution.tar image.tar freeze.json preprocess_image.tar       tools/freeze.py output, unchanged
DECLARATIONS.md                             every public dataset and pretrained model, with licences
```
`scripts/make_midterm_zip.py` (section 19.6) lays this out, checks it and writes the ZIP. Portal: the Mid-Term Submission Link of the contingent; only the last upload counts; auto-submit at the deadline.

### 19.2 Hardware route (organisers' answer, 2026-11-09)
No Orin NX 16 GB before the deadline is allowed: run `harness/evaluate.py --submission` on the closest hardware (a Jetson preferred), put the outputs in `evidence/` unchanged, **declare the device and power mode in the design note's Edge Feasibility section and state that the runtime profile was not measured on an Orin NX 16 GB at 15 W**, and submit complete `frozen/` files that pass `freeze.py --check`. We use the **Orin Nano in the NX-15W simulation mode** (`docs/RUN_NANO.md` section 9: nvpmodel mode 3). Record `cat /proc/device-tree/model`, `sudo nvpmodel -q` and `jetson_clocks --show` into `evidence/` notes (not into the four harness files). Consequences: **no NX timing caches** (a cache or engine made on another GPU is wrong for the NX; engines are built at start-up, 10-minute limit: record the Nano's `engines: done in N s`), HARD_S 29.0 / SOFT_S 29.0 unchanged, the final evaluation is on the NX.

### 19.3 Order: ALL code / model changes first, then ONE preprocess, then the freeze on the Nano
| # | Step | Where | State |
|---|---|---|---|
| 1 | Query transform Tungsten adopted (18.4) | laptop | done 2026-11-09 |
| 2 | Narrow the preprocess manifest to what the preprocess reads (`geoloc/preprocess/provenance.py`: loaded modules + entry point, `models/torch/**`, the config values it reads; tests) | laptop | done |
| 3 | Engine-build robustness (`geoloc/serve/engine.py`: all four engines built FIRST by `build_engines`, before any PyTorch model or the feature store; `gc` + `empty_cache` before each build; one retry of a FAILED child (a timeout is not retried: 10-minute start-up); `MemAvailable` in the log before / after every build and at start-up; `tests/test_engine_build.py`). Why: a TensorRT build that ran out of memory fell back to PyTorch for that part, and a fallback changes the answers between two containers on the organisers' Orin | laptop | done (CPU tests only; the Nano shows the `retry worked` / `MemAvailable` lines) |
| 4 | Commit, `build_submission.py build --final` (clean tree), scan 0 hits, print `BUILD_INFO.json` | laptop | below |
| 5 | The final preprocess (RUN_PAN_FINAL section 4, new output folder), `final_preprocess_check.py output` | laptop GPU | user |
| 6 | Image anonymity: `scripts/check_image_anonymity.py` on the serve image (19.4) and on the preprocess image (19.5) | Nano + laptop | user |
| 7 | Retag + `docker save` the preprocess image; copy `code/`, `models/`, `preprocess/` and the image tar to the Nano (19.5) | laptop -> Nano | user |
| 8 | `freeze.py --team "$TEAM_CODE" --image <serve image> --preprocess-image uavloc:preprocess-x86`, `--check`, back up `frozen/` (19.5) | Nano | user |
| 9 | `evaluate.py --submission frozen ... --freeze-value V` on the dev set at NX-15W, tegrastats on; the four files -> `evidence/` | Nano | user |
| 10 | Design note, ablation, failure analysis, reproduce.sh, DECLARATIONS.md (19.7) | laptop | open |
| 11 | `make_midterm_zip.py check` then `zip`; upload | laptop | open |
A change to `models/torch`, to a loaded preprocess module, or to the preprocess config values after step 5 makes the preprocess stale (`final_preprocess_check.py output` names the file); anything else (gate, Tungsten, XoFTR, serve code or config, the image) does not. `code/` is rebuilt only if serve code changes, and a rebuilt `code/` stamps a new commit into `BUILD_INFO.json`; the preprocess stays valid.

### 19.4 Anonymity of the IMAGE (guidelines: "check your image with docker history and docker inspect")
`scripts/check_image_anonymity.py IMAGE... [--show]` takes `docker history --no-trunc` and `docker image inspect` and scans both with the shared deny-list + `scripts/submission_denylist.local.txt` (names, the Nano's and laptop's user names; `/home/` catches build paths; any e-mail address). Allowed and counted: the organisers' own base labels ("Inter IIT UAV geo-localisation base image", the x86 twin's description) and NVIDIA's `maintainer` label. Exit 1 on a hit. Measured 2026-11-09 on the laptop: `uavloc:x86`, `uavloc:x86-laptop` and `uavloc:preprocess-x86` = **0 hits** (local list loaded). On the Nano (copy the script, `build_submission.py`, `import_closure.py` and BOTH deny-list files into one folder; the local list stays on your devices and goes into no submission artifact):
```
python3 tools/scripts/check_image_anonymity.py uavloc:nano --show        # if "ANONYMOUS (0 hits)": docker tag uavloc:nano uavloc:serve
# else (or to be safe), rebuild with a neutral tag; same Dockerfile, no host path, no attestations
cd ~/nano_bundle/kit/base && BUILDX_NO_DEFAULT_ATTESTATIONS=1 ./build.sh starter-arm64 --context ../../team --tag uavloc:serve
python3 tools/scripts/check_image_anonymity.py uavloc:serve --show
```
Check also the freeze output: `python3 scripts/build_submission.py check frozen/solution.tar` and the final ZIP check (19.6) scan the image tars' config + history.

### 19.5 The preprocess image: DECLARED = the real `uavloc:x86` (decision 2026-11-09: size is no issue)
`preprocess/` was made with this environment's x86 build, not the arm64 serve image, so `freeze.py --preprocess-image` names it. The laptop run used the local shim copy `uavloc:x86-laptop` (CUDA forward-compat library removed, driver 550 on a GeForce); **the declared image is the unmodified one, never the shim**. Facts about `freeze.py` (read from `team_kit/tools/freeze.py`): `--preprocess-image` only has to exist in the local docker store (`docker image inspect`); it is not checked for architecture or base; its tar digest (the image config digest) is recorded as `preprocess_image_digest` and re-verified by `--check`; the storage tie-breaker counts only the layers the serve image adds to the base plus `solution.tar`, **not** the preprocess image. `docker load` of an amd64 image on the arm64 Nano works (it is never run there). Expected sizes (solution.tar 4.9 GB = preprocess 4.86 + models 0.27; uncompressed layers of `uavloc:x86` 10.4 GB; the serve `image.tar` is measured on the Nano, estimate 6-8 GB; tars are stored in the ZIP):
| Option | Frozen files | ZIP size | DECLARATIONS.md |
|---|---|---|---|
| A. declare the serve image only | `image.tar`, `solution.tar`, `freeze.json` | about 11-13 GB | "preprocess/ was produced by code/preprocess in an x86_64 build of the same Dockerfile (same package versions), not in the submitted arm64 image" |
| **B. declare the x86 image (chosen)** | + `preprocess_image.tar` (10.4 GB) | about 21-24 GB | wording below; the image is the one that produced preprocess/ |
Wording for B: "`preprocess/` was produced by `code/preprocess` (commit in `code/BUILD_INFO.json`, recorded in `preprocess/manifest.json`) in the image `preprocess_image.tar` (`uavloc:preprocess-x86`): the team image Dockerfile built on the kit's x86_64 twin of the base image. It ran on an NVIDIA GeForce RTX 4060 Laptop GPU (driver 550), through a local copy of that image without the CUDA forward-compatibility library (`/usr/local/cuda-12.6/compat`), because that library refuses a GeForce GPU on a driver older than 560; the unmodified image was verified on a machine with driver 595 [fill in after the teammate run: the result of `docs/TEAMMATE_PAN_PREPROCESS.md`]. On identical hardware and image the output is byte-identical (CPU path proven by `scripts/preprocess_determinism.py`; GPU path [fill in]); across GPUs float16 features can differ by rounding, the final answers on our 377 dev frames did not change [fill in]." 
Commands (laptop, after the final preprocess; about 10.4 GB free needed; the tag is already set: `docker tag uavloc:x86 uavloc:preprocess-x86`):
```
cd ~/INTER_IIT/interiit15.0-submission
.venv/bin/python scripts/check_image_anonymity.py uavloc:preprocess-x86 --show           # 0 hits (done once; repeat after any rebuild)
mkdir -p outputs/share && docker save uavloc:preprocess-x86 -o outputs/share/preprocess_image_x86.tar
sha256sum outputs/share/preprocess_image_x86.tar | tee outputs/share/preprocess_image_x86.tar.sha256
tar -xOf outputs/share/preprocess_image_x86.tar manifest.json | python3 -c "import json,sys; m=json.load(sys.stdin)[0]; print(m['RepoTags'], m['Config'])"      # Config = the digest freeze.json will record; RepoTags must show only uavloc:preprocess-x86
( cd submission/code && find . -type f | sort | xargs sha256sum ) > outputs/share/freeze_code.sha256
( cd submission/models && find . -type f | sort | xargs sha256sum ) > outputs/share/freeze_models.sha256
( cd submission/runs/pan_final/preprocess && find . -type f | sort | xargs sha256sum ) > outputs/share/freeze_preprocess.sha256
```
On the Nano (needs about 45 GB free: loaded image 10.4 + frozen/ about 25 + working copies; `df -h`; `docker image prune` first if short):
```
cd ~/nano_bundle
# copy outputs/share/preprocess_image_x86.tar (+ .sha256) and the three freeze_*.sha256 here, then:
sha256sum -c preprocess_image_x86.tar.sha256 && docker load -i preprocess_image_x86.tar
docker image inspect uavloc:preprocess-x86 --format '{{.Os}}/{{.Architecture}} {{.Id}}'                       # linux/amd64 on the arm64 Nano is expected; it is never run here
python3 kit/tools/freeze.py --check-base uavloc:serve                                                         # BASE OK
# the freeze root: real files only (freeze.py stores symlinks as the files they point to)
rm -rf freeze && mkdir freeze && cp -a team/code freeze/code && cp -a team/models freeze/models && cp -al team/preprocess_pan freeze/preprocess
( cd freeze/code && find . -type f | sort | xargs sha256sum ) | diff - freeze_code.sha256 && ( cd freeze/models && find . -type f | sort | xargs sha256sum ) | diff - freeze_models.sha256 \
  && ( cd freeze/preprocess && find . -type f | sort | xargs sha256sum ) | diff - freeze_preprocess.sha256 && echo "freeze inputs identical to the laptop's"
find freeze \( -name __pycache__ -o -name '*.pyc' -o -name .git -o -name .ipynb_checkpoints \) -print          # must print nothing
python3 kit/tools/freeze.py freeze/ --image uavloc:serve --preprocess-image uavloc:preprocess-x86 --team "$TEAM_CODE" \
  --public-datasets "UAV-VisLoc; Thermal-UAV; [the list of DECLARATIONS.md]" \
  --preprocess-hardware "x86_64 laptop, NVIDIA GeForce RTX 4060 Laptop GPU (driver 550), unmodified preprocess image run through a local copy without the CUDA forward-compat library"
python3 kit/tools/freeze.py freeze/ --check <the freeze value it printed>                                       # FREEZE OK
```
Extra needs of `freeze.py` for a foreign-arch preprocess image: none beyond the image being in the Nano's docker store. It runs `docker save` of it on the Nano (a few minutes, the digest equals the laptop's tar's `Config`); if that `docker save` fails on the Nano (an image store that cannot export a non-native platform), stop and send the error: the fallback is to run the freeze on an x86 machine with the arm64 `image.tar` loaded, which `freeze.py` refuses (it needs the serve image to be linux/arm64 in the local store), so the answer would then be option A.

### 19.6 `scripts/make_midterm_zip.py`
```
python3 scripts/make_midterm_zip.py collect submission/midterm --team "$TEAM_CODE" --run <harness out of step 9> --frozen <freeze/frozen>      # evidence (unchanged, sha256 compared), frozen/ (hard links), container/
# put report/<team_code>_midterm_design_note.pdf, evidence/{ablation_study.csv,failure_analysis.md,reproduce.sh}, DECLARATIONS.md into submission/midterm/ yourself
python3 scripts/make_midterm_zip.py check submission/midterm --team "$TEAM_CODE" --freeze-value <V> [--deep]
python3 scripts/make_midterm_zip.py zip   submission/midterm --team "$TEAM_CODE" --freeze-value <V> --out outputs/midterm
```
`check`: required names present (nothing else except `container/requirements.txt`, `frozen/preprocess_image.tar`), no map / UAV image file, the forms of results.csv (header, one row per image) / runtime_profile.csv / score.json / summary.json, Dockerfile FROM `uav-geoloc-base:jp6-arm64`, reproduce.* runs `evaluate.py --submission` and names the seeds, `freeze.json` names the team and agrees with the tars and the value (`tools/freeze.py --check`), and the **deny-list over everything**: PDF text + metadata (pdftotext / pdfinfo), every text file, all members of `solution.tar`, manifest + config of the image tars (history = build paths, labels, env, tags; `--deep` also the file names in every layer), the sizes. `zip` writes the ZIP only if everything passes and reads it back (names, sizes, CRC). Tests: `tests/test_make_midterm_zip.py`.

### 19.7 Still to write (nothing of these exists yet)
Design note (10 pages), `ablation_study.csv` (from the benchmark runs: matcher on/off, CFOG rerank, early exit, gate vs answer-all, Tungsten old/new, the reject step), `failure_analysis.pdf` (generated: `scripts/make_failure_analysis.py --out-dir submission/midterm/evidence`, CPU, ~10 min with the example replays; after the Nano run add `--evidence <frozen run folder>`; `docs/FAILURE_ANALYSIS.md` is the laptop-only text), `reproduce.sh`, `DECLARATIONS.md` (datasets and licences: `docs/LICENCE_FACTS.md`; the XoFTR fine-tune licence decision is open), the real team code, and the Nano measurements (idle memory / power, `engines: done in N s`, `retry worked` lines).


## 20. Nano-run optimisations adopted (2026-11-09, branch nano-s1-run, `nano_s1/code_vs_original.patch`)
Adopted: `geoloc/accel/trt_shared.py` (one shared TensorRT activation buffer for the four engines, about 3.2 -> 1.1 GB; `UAVLOC_TRT_SHARE=0` turns it off), `PYTORCH_CUDA_ALLOC_CONF` in `configs/serve/run`, `FFT_QUERY_BYTES` 256 MB / `FFT_CHUNK_BYTES` 64 MB (`coarse/search.py`), `verify.polarity: adaptive` (user decision; it replaces the section 16 choice `both`), and per-image memory release + one retry after a failed GPU allocation.
The release and the retry are in `Locator.locate` with the helpers in `geoloc/serve/memory.py` (`UAVLOC_RELEASE_MEM=0` turns them off), NOT in `geoloc/serve/server.py`: the preprocess imports server.py, so changing it would make the finished preprocess stale (`provenance.stale`).
Adopted 2026-11-09 on the user's decision: `early_exit_inliers` 40 (was 30; the sweep measured 30, 50 and 80, not 40; it is not in the preprocess fingerprint). Not adopted: the S1 query transform (kept the pan_l2_mix_gray_s0 W), the nano Dockerfile.
Effects to remember: the gate was fitted under polarity `both`; adaptive changes `v_inliers` on frames where the second polarity has more inliers. The FFT tile size changes the float rounding of the coarse scores.
