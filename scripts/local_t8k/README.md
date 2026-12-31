# scripts/local_t8k — local experiments with the nano_t8k pipeline (fused-score W, gates, CFOG fusion)

The scripts behind `docs/LOCAL_T8K_FUSEDW_GATES.md`. They drive the **`nano_t8k` code of branch `pranesh` (commit a6d24cb)** in a local
`/data`-style layout (`UAVLOC_DATA=<root>` with `code/ models/ map/ preprocess/ dataset/`), run with `scripts/serve_e2e.py` of that branch, PyTorch
only (`features.engine` and `verify.engine` set to `torch`). Paths inside them are relative to the folder they were run from
(`~/interiit_local/` and its sub-folders `nce_fused/`, `cfog_adapt/`, `highalt/`); adjust them when reusing. No weights, gates, maps or frames
are in git: they are organiser- or team-derived (see the doc for where they live).

| script | what it does |
|---|---|
| `score.py` | stand-in for the organiser harness `score.py` (not in the repo): official sigma rule, accuracy, /60, per-image CSV |
| `compress_patches.py` | unzip Cartosat patches and store BAND.tif losslessly (deflate + predictor 2, 256 px tiles), pixel check before the raw copy is removed |
| `compress_inplace.py` | the same for an existing GeoTIFF, verified pixel by pixel over the whole image before it replaces the original |
| `fit_local_gate.py` | stand-in gate (ConfidenceModel gbm + isotonic, coarse_v0 + verify_v0) from a **bench** run's per_image signals |
| `fit_gate_from_runs.py` | the same recipe from one or several **serve_e2e** runs' TUNE signals (comma-separated run folders); a label for the sidecar |
| `replay_gate.py` | replay a gate (or `base.joblib+gate2.joblib`, gate2 with per-altitude t) on a run's logged signals with the nano_t8k locator rules; reproduces the real runs exactly |
| `export_replay.py` | write a replay as a serve_e2e-style folder (only the answer decision changes), for `to_bench.py` |
| `to_bench.py` | turn a serve_e2e (or replay) folder into a LOCAL bench bundle in `outputs/runs/<run_id>/` (bench's own frame_table / build_row; no results/runs row, no upload) so `bench ui <suffix>` opens it |
| `fusedw_build_cache.py` | per-frame cache for the fused-W training: raw DINOv2 tokens of all canvases, the 40-candidate coarse pool with CFOG z-scores, the truth; checks the training chain against the deployed query cells (cosine 1.0) |
| `fusedw_chain.py` | verbatim copy of the differentiable deployed chain from `geoloc/eval/t1_w384.py` (pipeline_t_coral) |
| `fusedw_train.py` | `prep` (mined negatives) / `select` (grid on held-out dev region groups) / `final` (fit on d1 dev, score test once, save W) |
| `cfog_cache_pool.py` | per-frame coarse pool (DINOv2 score, CFOG score, distance to truth) under the current W, JSON lines |
| `cfog_fit_alpha.py` | per-frame CFOG fusion weight alpha(frame) = exp(w0 + w . phi) from pool evidence only; CV by block; held-out report |
