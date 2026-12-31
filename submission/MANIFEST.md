# Submission manifest

`submission/code` and `submission/image` were built from git commit `01263f81470d229446803dc7e744680d122cf0c2` with `scripts/build_submission.py build`; everything below the committed part is NOT in git (see `submission/README.md`).

## Committed

| folder | files | bytes | sha256 over the sorted `path sha256` lines |
|---|---:|---:|---|
| `submission/code/` | 67 | 528606 B | `a626e8b5d8245c0f6a3a978394c6d887193e563e322b675198108dbffb46bf0c` |
| `submission/image/` | 3 | 6427 B | `ba441eed9950f7fa25dc2dfb0c2fbff1788e5f5cd0f25de54f5dd6080c3dc38c` |

`code/config.yaml` (the resolved serve config, `configs/serve/r3.yaml`), sha256 `e7a41c1a39e7e3e308780ea8cf951e5317e70d2aab8bcb6721c4ece26b76d60a`:

```yaml
# Effective config of the shipped pipeline (scripts/export_serve_config.py). Source: the merged config of the R3 run
# (EXP-060+F4_fft_trt_nocroptta_att_R3). Serve-only changes:
#   coarse.search.region: prior_disc (the benchmark R3 row searched whole_map on a 27.5 km2 map; a 100 km map needs the 5 km prior)
#   verify.lightglue / verify.xoftr.weights: dropped / supplied by the caller (not used by the xoftr matcher)
#   coarse.cropTTA: stays disabled
#   confidence: dropped: the gate is the saved model (geoloc.serve.gate), decide.group_by is null
#   verify.engine: trt_fp32: the three static parts of XoFTR as fp32 TensorRT engines built at start-up (fp16 = "trt" only after the pipeline-level check, loss < 0.3 points) (geoloc.serve.engine.prepare_matcher; per part PyTorch fallback)
#   serve.per_candidate_s / xoftr_build_timeout_s: soft-deadline default per verify candidate; time limit of one XoFTR engine build at start-up
#   coarse.cfog: added: CFOG rerank of the top-50 DINOv2 peaks on the gray map, cell/2, alpha 2.0 (EXP cfog_C2b; the choice is the same in all 10 region-group folds; geoloc.coarse.cfog_rerank)
#   preprocess: added: stretch_percentiles [2, 98] per scene (valid pixels), the setting of the pan-map experiments (geoloc.preprocess)
altitude_bands:
- max_m: 500
  min_m: 0
  name: low
- max_m: 1200
  min_m: 500
  name: mid
- max_m: 3000
  min_m: 1200
  name: high
coarse:
  cell_m: 16
  cfog:
    alpha: 2.0
    enabled: true
    fuse_div: 2
    gsd_div:
    - 2
    k: 50
    mode: rerank
    n_orient: 9
    rot_neighbours: 1
    shift_cells: 1
    sigma_px: 0.8
  cropTTA:
    enabled: false
    keep_frac: 0.75
    layouts:
    - corners
    min_cells: 60
    min_cells_frac: 0.4
    recenter: crop
  diag_hit_m: 100
  diag_max_peaks: 1000
  encoder:
    query: dinov2
    query_ckpt: null
  level_mode: adaptive
  levels_m:
  - 8
  - 16
  min_input_gsd_ratio: 0.45
  nms:
    radius_frac: 0.5
    top_k: 10
  query:
    center: self
    coral_shrink: 0.1
    erode_cells: 0
    fill: pushpull
    m2_dims: null
    m2_lambda: 0.1
    max_batch: 16
    min_valid_frac: 0.5
    polarity: both
    stats: nce_place_384+coral_frame
    stats_eps: 0.001
    transform_fold: all
  report:
    out_dir: outputs/coarse
    recall_d_m:
    - 50
    - 100
    - 200
    recall_k:
    - 1
    - 3
    - 5
    - 10
  rotation:
    max_deg: 4
    step_deg: 2
  scales:
  - 1.0
  search:
    backend: fft
    fp16: false
    max_window_cells: 2000000
    polarity_merge: max
    region: prior_disc
  spread_top_n: 5
  target_cells: 48
  use_dim: null
  window:
    margin_m: 100
    min_map_overlap: 0.5
decide:
  group_by: null
  min_expected_score: 0.0
features:
  batch_size: 16
  cell_sizes_m: null
  engine: trt
  fp16: true
  map_kind: rgb
  min_valid_frac: 0.5
  model:
    dim: 384
    name: dinov2_vits14_reg
    patch_px: 14
    repo: facebookresearch/dinov2
  pca_dim: 128
  pca_sample_cells: 100000
  pca_sample_tiles: 96
  projection: pca
  read_threads: 8
  resampling: average
  stride_patches: 18
  tile_patches: 37
  window: hann
  window_floor: 0.001
fine:
  position: pnp
geometry:
  attitude_model: official
map_prep:
  block_px: 512
  compress: deflate
  gsd_m: 0.3
  overview_factors:
  - 2
  - 4
  - 8
  - 16
  - 32
  - 64
  overview_resampling: average
  resampling: lanczos
  src_nodata: null
  valid_alpha_min: 128
  warp_mem_mb: 512
  window_px: 4096
preprocess:
  stretch_percentiles:
  - 2
  - 98
prior:
  clip_to_map: true
  mask_gsd_m: 19.2
  radius_m: 5000
  simulate: true
scoring:
  beyond_points: -4
  bins:
  - max_error_m: 100
    points: 8
  - max_error_m: 250
    points: 4
  - max_error_m: 500
    points: 2
  min_answer_rate: {}
  mode: sigma
  no_match_points: 0
  sigma:
    altitude_col: agl
    bands:
    - max_sigma: 1
      points: 10
    - max_sigma: 2
      points: 6
    - max_sigma: 4
      points: 3
    - max_sigma: 8
      points: 0
    beyond_points: -20
    boundary: inclusive
    camera: dataset
    competition_f_px: 196.4
    final_scale: 60
    floor_m: 8
    gsd_mult: 3
    min_altitude_m: 100
    no_match_points: 0
  truth:
    lat: gnss_lat
    lon: gnss_lon
seed: 0
serve:
  clahe:
    clip: 2.0
    tile: 8
  conventions:
    heading_offset_deg: 180
    pitch_sign: -1
    roll_sign: 1
  per_candidate_s: 2.5
  stretch_percentiles:
  - 1
  - 99
  trt_build_timeout_s: 240
  xoftr_build_timeout_s: 300
uav_visloc:
  texture:
    quantiles:
    - 0.3333
    - 0.6667
    width_px: 512
verify:
  clahe:
    clip: 2.0
    tile: 8
  contrast: clahe
  early_exit_inliers: null
  engine: trt_fp32
  fallback: null
  frame_method: clahe
  gsd_m: 1.2
  gsd_min_m: 0.3
  gsd_mode: fixed
  map_kind: gray
  margin_cells: 4
  margin_min_m: 150
  mask_erode_px: 4
  matcher: xoftr
  max_upsample: 1.5
  min_inliers: 15
  min_matches: 8
  minima_loftr:
    max_side: 1024
    min_conf: 0.2
    weights: data/thermal_uav/checkpoint/MINIMA/minima_loftr.ckpt
  model: similarity
  plausible:
    max_anisotropy: 0.1
    max_log_scale: 0.15
    max_perspective: 0.15
    max_rotation_deg: 8
    max_shear: 0.1
  polarity: both
  ransac:
    confidence: 0.999
    max_iters: 10000
    thresh_px: 3.0
  report:
    out_dir: outputs/verify
    recall_d_m:
    - 25
    - 50
    - 100
    - 200
  rerank: margin
  rerank_factor: 2.0
  sift:
    max_keypoints: 4000
    ratio: 0.8
  superpoint:
    detection_threshold: 0.0005
    max_keypoints: 2048
  target_px: 640
  top_k: 10
  xoftr: {}
  xoftr_trt:                       # optimisation profile [min, opt, max] of the three engines AND the limit of what the matcher feeds them (geoloc.accel.trt_xoftr):
    profile:                       # hw: tile side in px (min / max are also the matcher's clamp: larger is scaled down, smaller scaled up, 16:1 aspect or worse skipped)
      hw: [64, 416, 1024]          # seq: coarse tokens per tile, (side / 8)^2: 64 .. 16384 follows from hw; m: fine windows per call, more run as chunks of max
      seq: [64, 1024, 16384]
      m: [1, 512, 2048]
```

## models/ (test-only build; not committed)

| path | size | sha256 | how it is produced |
|---|---:|---|---|
| `models/TEST_ONLY_GATE.txt` | 260 B (260 B) | `d46f1fdd9ba9de36f71b5c194c88a388a593371705d611ec32a185091fe4c2af` | marker written by scripts/build_models.py when the gate has purpose smoke_only: the gate in this folder must not be shipped |
| `models/dinov2_blocks.onnx` | 85.4 MB (85379761 B) | `3148d87f3017e7bf5c17bca1e23db7832cfd0bac5ffc9770c7a4f931f96268f2` | scripts/build_models.py: ONNX export of the DINOv2 ViT-S/14+reg blocks (geoloc.accel.trt_dinov2.export_onnx) from the encoder weights below |
| `models/gate.joblib` | 3.7 MB (3731162 B) | `c0dcaca93d3a675242839650597c6af0ce45f17dcf46f75f24aa29a748297e6f` | confidence gate: scripts/fit_serve_gate.py (this build: a TEST-ONLY gate, see TEST_ONLY_GATE.txt; the shipped gate is fitted on Thermal-UAV with the image's scikit-learn) |
| `models/gate.json` | 940 B (940 B) | `033a181c5fc888200de962b45c9ea33dae237ea6e86a2226575c8dbba3ff47dc` | metadata of the gate (scripts/fit_serve_gate.py) |
| `models/models_manifest.json` | 35.6 kB (35585 B) | `676dc51774e57440a8d619bd18054e6fe64496233d415a1450cde0085e1993a2` | scripts/build_models.py: sha256 and size of every file of models/ (a copy is committed as submission/models_manifest.json) |
| `models/query_transform/all.npz` | 592.5 kB (592538 B) | `ca1a261a225e6fda7f2eeaaa6a59d2b397a3fe324b55a13e2b2d25abb7ffc812` | fitted query transform W (nce_place_384, all areas): scripts/t1_w384.py fit --all-areas; copied by build_models.py |
| `models/torch/hub/checkpoints/dinov2_vits14_reg4_pretrain.pth` | 88.3 MB (88291785 B) | `f433177089a681826f849f194ece3bb48f4d63fb38d32fc837e3dc7a4e5641fb` | external weights: Meta's DINOv2 ViT-S/14 with registers, from the torch hub cache (Apache-2.0); copied by build_models.py |
| `models/xoftr.ckpt` | 44.5 MB (44484863 B) | `a6e03b1073f419709cf04a4b0c412d09711ff79edba89877808e21f1a2dfbf1f` | external weights: the fine-tuned XoFTR matcher (F4), not in git (licence of the fine-tune unsettled; fetched with scripts/download_weights.py); copied by build_models.py |
| `models/xoftr_backbone.onnx` | 17.1 MB (17123348 B) | `e02f118803637479c7fbd3b00d89a5a3dce3377d06fd776e96e8fa8f68794fa2` | scripts/build_models.py: ONNX export of one static part of XoFTR (geoloc.accel.trt_xoftr.export_all_onnx) from xoftr.ckpt (same licence question) |
| `models/xoftr_coarse.onnx` | 21.2 MB (21169064 B) | `87464e742fe2a097eaa69524886ade1a7a02327de7a544eebcf04686dbeb71ff` | scripts/build_models.py: ONNX export of one static part of XoFTR (geoloc.accel.trt_xoftr.export_all_onnx) from xoftr.ckpt (same licence question) |
| `models/xoftr_fine.onnx` | 4.4 MB (4390853 B) | `e99be3ece870df36c4a0e2b885e0feaf7c12eb04aece94dc51ffef3502effbb7` | scripts/build_models.py: ONNX export of one static part of XoFTR (geoloc.accel.trt_xoftr.export_all_onnx) from xoftr.ckpt (same licence question) |
| `models/torch/hub/facebookresearch_dinov2_main/` | 850.9 kB (850944 B) | `4d2fed46ea6bc13a6188803e223b1318db4c47433cdce75f5bf847fc15ed167c` | 188 files (group hash = sha256 over the sorted `path sha256` lines): the DINOv2 repository code (Apache-2.0) copied from the torch hub cache by build_models.py (no notebooks, no git data); every file's hash is in models_manifest.json |

**This models/ folder carries a TEST-ONLY gate**: it was built to run the serve path on the laptop; the shipped gate (fitted on Thermal-UAV with the image's scikit-learn 1.7.2) is built later and `build_models.py` refuses a gate that fails `gate_problems()`. No TensorRT engine or timing cache is part of models/: the engines are built at start-up from the ONNX files.

## preprocess/ `pan` (a development build of `code/preprocess`; not committed)

| path | size | sha256 | how it is produced |
|---|---:|---|---|
| `preprocess[pan]/features.stats/l008m_d128.npz` | 134.4 kB (134414 B) | `faa7caa7df72cdb9bc5d60f442e255eb13e6f6ca7517571bd4cb61d5de0bf5d0` | code/preprocess: per-level feature statistics (used for the query statistics) |
| `preprocess[pan]/features.stats/l016m_d128.npz` | 134.4 kB (134414 B) | `a1b7a19c88b776cfce51e067d40299f49748485df42fd60a5ecdede415ec3386` | code/preprocess: per-level feature statistics (used for the query statistics) |
| `preprocess[pan]/features/l008m_features.npy` | 3.6 GB (3560906880 B) | `805b50cbfe8224d7226bbd7f696f072e4fd69f24b9880c974c47d3a3b151711a` | code/preprocess (geoloc.preprocess.run): DINOv2 feature grid of the map, PCA 128, one array per level |
| `preprocess[pan]/features/l008m_valid.npy` | 13.9 MB (13909920 B) | `dad03df911b3288a90d8d48ff7f46995c4eb9d8e80966db2e75bf189b71dff2e` | code/preprocess: validity mask / fraction of valid map pixels per feature cell |
| `preprocess[pan]/features/l008m_valid_frac.npy` | 55.6 MB (55639296 B) | `288e5d7d72ebd6d6e24e0ae6f2dee18e386c63cd5e49dfe6ffe9b917fceab810` | code/preprocess: validity mask / fraction of valid map pixels per feature cell |
| `preprocess[pan]/features/l016m_features.npy` | 890.2 MB (890226816 B) | `be8f7a8d0e8174bf1ee19b03087e91dad3305a1c860b93098ae0c1fc5072dc1f` | code/preprocess (geoloc.preprocess.run): DINOv2 feature grid of the map, PCA 128, one array per level |
| `preprocess[pan]/features/l016m_valid.npy` | 3.5 MB (3477576 B) | `a9b9a6a69b1fee6ad696529dee8998ee21834338418ff816b771930e0bf121d1` | code/preprocess: validity mask / fraction of valid map pixels per feature cell |
| `preprocess[pan]/features/l016m_valid_frac.npy` | 13.9 MB (13909920 B) | `9d4b2113d70d74703b6d3b1a84b9c9ebc344ff365916a1494e5d5202bc6958fa` | code/preprocess: validity mask / fraction of valid map pixels per feature cell |
| `preprocess[pan]/features/manifest.json` | 2.2 MB (2186693 B) | `5dd78885e86e89e034dcda7770dbf90c00ea220a93cff21726355f49b522c823` | code/preprocess: index of the feature store |
| `preprocess[pan]/manifest.json` | 1.7 kB (1676 B) | `13fa3726e39472cc7cd6f0962435dc86bcbde8529995631a24694ecac751b60c` | code/preprocess: inputs (map bounds, scene list, config hash, weights hash) of this preprocess run |
| `preprocess[pan]/map/manifest.json` | 1.1 kB (1116 B) | `ea13fb7790598b81384970f70e8c97a37df96cfbbd1436d61370f50fc4ae02d7` | code/preprocess: description of the grey map |
| `preprocess[pan]/map/map_gray.tif` | 314.8 MB (314825213 B) | `7e5723a541c91ecf0e3f4f7ae2eb342857b6542c1a0363b57869d54ae0188f17` | code/preprocess: the organiser map reduced to one grey band at the working resolution |
| `preprocess[pan]/preprocess.log` | 8.9 kB (8926 B) | `8e5f7bbf567c5768dcaa6503f71225ae31e48dd6e75b31974524199af27faee3` | code/preprocess: log of the run |

## preprocess/ `old` (a development build of `code/preprocess`; not committed)

| path | size | sha256 | how it is produced |
|---|---:|---|---|
| `preprocess[old]/features.stats/l008m_d128.npz` | 134.4 kB (134414 B) | `44d52f4b541382d150a79fbe7626ea2fad6cfcfe2980760edd8c2be1e005bf7f` | code/preprocess: per-level feature statistics (used for the query statistics) |
| `preprocess[old]/features.stats/l016m_d128.npz` | 134.4 kB (134414 B) | `481a516f02ec379270c0005edfe6c7c7fbd161e6239eafae47b38407c3128fad` | code/preprocess: per-level feature statistics (used for the query statistics) |
| `preprocess[old]/features/l008m_features.npy` | 110.4 MB (110356608 B) | `0f39e1e0985db04563472a767b9b33d099ac77d7b00b37d5d92a9720da66aa25` | code/preprocess (geoloc.preprocess.run): DINOv2 feature grid of the map, PCA 128, one array per level |
| `preprocess[old]/features/l008m_valid.npy` | 431.2 kB (431208 B) | `0f755d2682f9aa1bdc6fe21968cbe5c40d0c2e03aa729e559421480f0efc7c3d` | code/preprocess: validity mask / fraction of valid map pixels per feature cell |
| `preprocess[old]/features/l008m_valid_frac.npy` | 1.7 MB (1724448 B) | `58d4e395ab0fd7ca0d69b4cb852105a17fffa550105d504ccc2e87e80f138ecf` | code/preprocess: validity mask / fraction of valid map pixels per feature cell |
| `preprocess[old]/features/l016m_features.npy` | 27.7 MB (27728768 B) | `5763d6e037bfc90ceecb13b0f6b0b8358288fa5c43d45bf1bb026b480a51a362` | code/preprocess (geoloc.preprocess.run): DINOv2 feature grid of the map, PCA 128, one array per level |
| `preprocess[old]/features/l016m_valid.npy` | 108.4 kB (108443 B) | `4861d66b636a51f1029b6d0eb9ac1ba812946c81c54b3c97b0a88250830800fb` | code/preprocess: validity mask / fraction of valid map pixels per feature cell |
| `preprocess[old]/features/l016m_valid_frac.npy` | 433.4 kB (433388 B) | `7e7aa3663277a4bf39e56297f3c343c43a92bca76bbb621ff95a9bd27f7f3361` | code/preprocess: validity mask / fraction of valid map pixels per feature cell |
| `preprocess[old]/features/manifest.json` | 2.2 MB (2183570 B) | `a53f4002ec1d889732440f5d7752669859a762c59d9a237978f0479d7949a146` | code/preprocess: index of the feature store |
| `preprocess[old]/manifest.json` | 1.1 kB (1098 B) | `bf979ff58fdff70c3f9f4ec8077f486b4114beb9c725735583c7017aba32f72e` | code/preprocess: inputs (map bounds, scene list, config hash, weights hash) of this preprocess run |
| `preprocess[old]/map/manifest.json` | 970 B (970 B) | `4c1b2d10a52af28a96d417a1e20938b27906266f640f06b200037d894df6416c` | code/preprocess: description of the grey map |
| `preprocess[old]/map/map_gray.tif` | 10.7 MB (10726151 B) | `6c44660b98e915776e3b29202eada1a0488ccd357be39aece96627de764d1ded` | code/preprocess: the organiser map reduced to one grey band at the working resolution |
| `preprocess[old]/preprocess.log` | 2.1 kB (2128 B) | `d35defb17d2d38ed20bbeb721dff9cb288ff94b43139bb93cf1dfd988f7626a9` | code/preprocess: log of the run |

The development preprocess folders were made on the maps of the development sets, to run the serve path on dev frames; the preprocess of the competition is made from the organisers' map by `code/preprocess` inside the time budget. Nothing derived from a map is committed.
