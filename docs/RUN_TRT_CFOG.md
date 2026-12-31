# TensorRT XoFTR + CFOG + early exit: the checks, in order

Everything here is a GPU job unless it says CPU. Run them one at a time, after `nvidia-smi` shows the card free (the pan preprocess and
the two 377-frame e2e runs use it). Branch `feat/serve-trt-cfog` in the worktree `interiit15.0-submission`; commands run from there with
the py3.10 environment: `.venv/bin/python`. No command here reads the 123 held-out frames.

Shipped defaults decided so far: `verify.engine: trt_fp32` (fp32 engines; fp16 = `trt` only if step 3 shows a pipeline-level loss below
0.3 points), `coarse.cfog` on (alpha 2.0, cell/2, k 50), `verify.early_exit_inliers: null` until step 5 chooses, soft/hard deadline 29.0 s.

## Environment notes (laptop)
- **glibc >= 2.41 and TensorRT 10.3**: the wheel's `libnvinfer_builder_resource.so.10.3.0` is flagged executable-stack and glibc refuses it, so `trt.Builder` fails.
  `bash scripts/setup_venv.sh --fix-execstack` (also done by `--tensorrt`) clears the flag on a new file (the uv cache hard link is untouched, `*.orig` kept), idempotent, glibc >= 2.41 only,
  never inside a container. Laptop only: the Jetson uses JetPack's TensorRT.
- **Strict mode**: `export UAVLOC_TRT_STRICT=1` turns any engine-build failure, engine/PyTorch disagreement or PyTorch fallback into a hard error. Without it serve keeps the fallback, logs one
  `TRT FALLBACK <part>: <why>` line per part at start-up and writes `fb=<n>` (fallbacks during that image) in every `STAGES` line. `serve_e2e.py` and `xoftr_trt_equiv.py` exit 1 when an engine
  is configured and any fallback happened. A failed build shows the child's full stderr in the log.
- GPU check of the child-process build path (1-2 min): `.venv/bin/python -m pytest tests/test_trt_build_child_gpu.py -v -s`.

## 0. Models with the XoFTR ONNX parts (CPU, minutes; done for models_testonly)
```bash
CUDA_VISIBLE_DEVICES="" PYTHONPATH=. .venv/bin/python scripts/build_models.py \
    --gate /tmp/x/gate_test.joblib --smoke --out submission/models_testonly      # writes xoftr_{backbone,coarse,fine}.onnx too
```

## 1. TensorRT against PyTorch on the same candidates (about 20-30 min each; this includes the start-up engine builds)
True place plus three wrong places per frame, every 4th dev frame. Prints verified-flag agreement (and the flips each way), inlier
differences, position differences and errors against the truth, seconds per candidate, the number of PyTorch fallbacks.
```bash
export OMP_NUM_THREADS=4
mkdir -p logs
UAVLOC_TRT_STRICT=1 .venv/bin/python scripts/xoftr_trt_equiv.py --preprocess submission/runs/old/preprocess --models submission/models_testonly \
    --dataset submission/devset --every 4 --wrong 3 --engine trt_fp32 --report-fallbacks --out outputs/xoftr_tiles/equiv_old_fp32.json 2>&1 | tee logs/equiv_fp32.log
UAVLOC_TRT_STRICT=1 .venv/bin/python scripts/xoftr_trt_equiv.py --preprocess submission/runs/old/preprocess --models submission/models_testonly \
    --dataset submission/devset --every 4 --wrong 3 --engine trt --report-fallbacks --out outputs/xoftr_tiles/equiv_old_fp16.json 2>&1 | tee logs/equiv_fp16.log
```
`--report-fallbacks`: in strict mode the run does not stop at the first fallback; it counts every one by part, reason and input shape, prints the table at the
end (also `<out>.fallbacks.json`) and then exits 1 if the table is not empty.
Pass: no `verified` flips on true places, position difference median below 0.1 m / p95 below 1 m (fp32), fallbacks 0. The profile covers every tile size
the verify geometry produces on the old-map, pan and Thermal-UAV dev sets (`scripts/xoftr_shapes.py`, see `geoloc/accel/trt_xoftr.py`); a fallback here
means a shape outside that range and the table says which one.
Engines run on their own CUDA stream (no TensorRT "default stream" warning); outputs equal the caller-stream outputs bit for bit (checked by
`scripts/xoftr_profile_bench.py --check-streams`).

## 2. Early-exit threshold (CPU, seconds): replay on the Thermal-UAV run
```bash
.venv/bin/python scripts/early_exit_replay.py outputs/benchmark/TU_gate_run/thermal_dev_every3 --thresholds 30 50 80 120
```
Already run on the existing run (verify on 10 candidates, no early exit, 2765 frames): N=30 saves 76 % of the candidate time and could change
the chosen candidate on 0.9 % of the frames; N=50 72 % / 1.3 %; N=80 64 % / 2.0 %; N=120 53 % / 3.8 %. "Changed" is a worst case (two
candidates can be the same place). The real pipeline-level number is step 5.

## 3. Pipeline level: serve path on the dev frames, four variants per map (377 frames each, about 15-25 min per variant plus the start-up engine builds)
`make_variant_root.py` copies `code/` with a few config keys changed and links models / preprocess / map / dataset. `submission/runs/{old,pan}/code` are symlinks to
`submission/code`, which was rebuilt from HEAD (cfog on, trt_fp32), so no rebuild is needed; both preprocess folders are complete (`PREPROCESS OK` in each log).
Run ONE job at a time on the GPU (the four variants one after the other, not in parallel).
`UAVLOC_TIMING_CACHE_OUT` makes every start-up after the first one reuse the first build's tactics (same engines in all variants, shorter start-ups; the cache is only a development aid here,
the shipped cache is made on the Nano, docs/RUN_NANO.md section 8).
```bash
cd ~/INTER_IIT/interiit15.0-submission && mkdir -p logs && set -o pipefail
export UAVLOC_TIMING_CACHE_OUT=/tmp/uavloc_timing_cache
for MAP in old pan; do
  R=submission/runs/$MAP
  for spec in "torch|verify.engine=torch" "fp32|verify.engine=trt_fp32" "fp32notf32|verify.engine=trt_fp32 --set verify.xoftr_trt.tf32=false" "fp16|verify.engine=trt"; do
    v=${spec%%|*}; sets=${spec#*|}
    .venv/bin/python scripts/make_variant_root.py --root $R --name $v --set $sets 2>&1 | tee logs/variant_${MAP}_$v.log
    .venv/bin/python scripts/serve_e2e.py --root ${R}__$v --dataset submission/devset --out $R/e2e_$v --python .venv/bin/python 2>&1 | tee logs/e2e_${MAP}_$v.log
  done
done
```
Then, on the engine step 3 chooses, `adaptive` (matcher calls per candidate roughly halve): `--name adaptive --set verify.engine=trt_fp32 --set verify.polarity=adaptive` (or `verify.engine=trt` if fp16 wins), same two commands.
Compare per map: score, answer rate, wrong answers, seconds per image (`<out>/summary.json`, `score.json`, `stages.json`). `fp32notf32` is true fp32 (TensorRT's TF32 flag cleared, `verify.xoftr_trt.tf32: false`; its engine files have their own names). The rule: fp16 is the default only if its score is within 0.3 points of fp32 (verified flag and position error, not only the match counts: step 1).

## 4. CFOG: full pipeline on pan B (benchmark, exactly the `pan_B_F2_pan_disc_full` settings plus the CFOG block)
From the main folder (the benchmark and the data live there):
```bash
export PYTHONPATH=.:scripts OMP_NUM_THREADS=4
F4="--override configs/profiles/ideaforge_f4.yaml --no-cache -c coarse.search.backend=fft -c features.engine=trt -c coarse.cropTTA.enabled=false -c geometry.attitude_model=official"
FULL="--stages coarse,verify,confidence,decide --modules core,coarse,verify,confidence,breakdowns,latency,memory,gate,fine -c coarse.search.region=prior_disc -c fine.position=pnp -c confidence.features=[coarse_v0,image,verify_v0,coarse_polarity]"
uv run python scripts/benchmark.py --dataset ideaforge_pan --set ideaforge_dev --name cfog_F2_full_v2 $FULL $F4 \
    -c 'coarse.cfog={enabled: true, mode: rerank, k: 50, gsd_div: [2], fuse_div: 2, alpha: 2.0}'
```
Baseline `pan_B_F2_pan_disc_full` F2 = 83.7. Alpha 2.0 and cell/2 were chosen out of fold over region_group (all 10 folds the same choice;
OOF top-1 8 sigma 82.23, top-10 90.98: `docs/cfog_pan_note.md`).

## 5. Regression with CFOG on (coarse only)
```bash
CF='coarse.cfog={enabled: true, mode: rerank, k: 50, gsd_div: [2], fuse_div: 2, alpha: 2.0}'
# old RGB map, ideaforge dev: reference coral_train_Q4_IF = 88.3 (top-1) / 97.4 (top-10), whole_map
uv run python scripts/benchmark.py --dataset ideaforge --set ideaforge_dev --name cfog_oldmap_Q4 --stages coarse --modules core,coarse $F4 \
    -c coarse.query.stats=nce_place_384+coral_frame -c "$CF"
# Thermal-UAV thermal_quick, coarse only, without and with CFOG
uv run python scripts/benchmark.py --dataset thermal_uav --set thermal_quick --name tu_quick_base --stages coarse --modules core,coarse $F4
uv run python scripts/benchmark.py --dataset thermal_uav --set thermal_quick --name tu_quick_cfog --stages coarse --modules core,coarse $F4 -c "$CF"
```

## 6. Early-exit sweep at pipeline level on Thermal-UAV, then the gate features with exactly the serve settings
(**Superseded by section 10**: the sweep runs on thermal_quick only, the commands run from this worktree with `.venv`, and each run checks first that it is serve-like.)
Engines for the benchmark path (`verify.engine`) are built once by `scripts/export_xoftr_trt.py` (default profile = the measured one):
```bash
uv run python scripts/export_xoftr_trt.py --timing-cache outputs/engines/xoftr_timing.cache         # fp32 engines, no tile check without captured tiles
CF='coarse.cfog={enabled: true, mode: rerank, k: 50, gsd_div: [2], fuse_div: 2, alpha: 2.0}'      # as in step 5 (repeated so this block stands alone)
TUF4="--override configs/profiles/ideaforge_f4.yaml --no-cache -c coarse.search.backend=fft -c features.engine=trt -c coarse.cropTTA.enabled=false -c confidence.features=[coarse_v0,image,verify_v0,coarse_polarity] -c coarse.query.transform_fold=area -c verify.frame_method= -c fine.position=anchor -c coarse.search.region=whole_map -c verify.engine=trt_fp32"
for N in 30 50 80; do
  uv run python scripts/benchmark.py --dataset thermal_uav --set thermal_dev_every3 --name TU_ee$N --stages coarse,verify,confidence,decide \
      --modules core,coarse,verify,confidence,breakdowns,latency,memory,gate,fine $TUF4 -c "$CF" -c verify.early_exit_inliers=$N
done
```
Pick N from score / time (error, answer rate, verify seconds) on these three; then the final gate-features run is the chosen one
(`TU_ee<N>` becomes the training table of `scripts/fit_serve_gate.py`, see step 7). A fourth run with early exit off (`TU_ee_off`) is the reference.
Every difference between this run and the shipped serve config (config diff of `TU_gate_run`, R3 and `configs/serve/r3.yaml`, and what each does to the gate features):

| key (TU run -> serve) | why | gate features it can move |
|---|---|---|
| `fine.position` anchor -> pnp | forced: Thermal-UAV has gimbal angles, no body attitude | `v_shift_sigma` only (PnP replaces the answer position and `shift_m`): median 0.45 (TU, anchor) vs 0.59 (ideaforge, PnP) sigma, p90 1.50 vs 1.52 |
| `geometry.attitude_model` legacy -> official | forced: the official model reads the ideaforge raw body angles | the ground-plane tiles, so every verify feature a little; unavoidable domain gap |
| `verify.frame_method` none -> clahe | forced: the CLAHE fine frames exist only for the raw 16-bit ideaforge PNGs | `v_inliers`, `v_inlier_ratio`, `v_reproj_px`, `v_ratio_best_second` (TU tiles are smaller: inliers median 142 vs 153 but p90 239 vs 968) |
| `coarse.query.transform_fold` area -> all | deliberate: with `all` the TU frames would be inside the fit of their own Tungsten (optimistic `s1`, `z`) | `s1`, `s2`, `z`, ratios |
| camera, dataset, map, priors | forced | everything that is in sigma units or depends on the scene |
| `coarse.search.region` whole_map -> prior_disc | NOT forced. Kept at whole_map on purpose: the TU map is 99 km2, close to serve's 78.5 km2 disc, while a prior disc on this small map is clipped to 2-71 km2 (median 43) | `spread_top_sigma` (TU whole_map 292 vs pan B serve-like 341; TU prior_disc 101), `z`, `heat_*` (smaller shifts), `allowed_km2` and `valid_cells` (dropped from the gate anyway) |
| `coarse.cfog`, `verify.engine`, `verify.early_exit_inliers` | NOT forced, and now equal to serve (set in the command) | early exit changes `v_n_verified`, `v_n_plausible`, `v_ratio_best_second`, `v_inlier_margin` (fewer candidates are checked): the existing `TU_gate_run` (no early exit, 10 candidates) is NOT serve-like and must not be the final training table |

This is 4 x 2765 frames: start with `--set thermal_quick` if you want the order of magnitude first.

## 7. Gate refit and recheck (after step 6; N = the chosen threshold)
(**Superseded by section 10**: the old-map command below lacked `coarse.search.region=prior_disc` and would have run on `whole_map`, which is not what serve does.)
The recheck needs benchmark runs of the SERVE settings on the two ideaforge maps (the gate reads their per-image tables):
```bash
SERVE="-c verify.engine=trt_fp32 -c "$CF" -c verify.early_exit_inliers=$N"
FULLM="--stages coarse,verify,confidence,decide --modules core,coarse,verify,confidence,breakdowns,latency,memory,gate,fine"
# old map: the R3 command plus the serve settings (R3's own row is the baseline)
uv run python scripts/benchmark.py --dataset ideaforge --set ideaforge_dev --name serve_old_N$N $FULLM $F4 -c fine.position=pnp \
    -c 'confidence.features=[coarse_v0,image,verify_v0,coarse_polarity]' $SERVE
# pan B: the cfog_F2_full_v2 command plus engine and early exit
uv run python scripts/benchmark.py --dataset ideaforge_pan --set ideaforge_dev --name serve_pan_N$N $FULL $F4 $SERVE
# the shipped gate from the chosen Thermal-UAV run: .venv already has the image's pins (scikit-learn 1.7.2, pandas 2.3.3, scipy 1.15.3), no throwaway venv needed
PYTHONPATH=. .venv/bin/python scripts/fit_serve_gate.py --tu outputs/benchmark/TU_ee$N/thermal_dev_every3 \
    --features coarse_v0 verify_v0 --drop v_time_chosen_s allowed_km2 valid_cells --out submission/models_in/gate.joblib
PYTHONPATH=.:scripts .venv/bin/python scripts/gate_tu_check.py --tu outputs/benchmark/TU_ee$N/thermal_dev_every3 \
    --features coarse_v0 verify_v0 --drop v_time_chosen_s allowed_km2 valid_cells \
    --if old=outputs/benchmark/serve_old_N$N/ideaforge_dev --if pan=outputs/benchmark/serve_pan_N$N/ideaforge_dev --unverified-no-match
```
`--unverified-no-match` adds the rows TU+V / OOF+V: the same gate, but a frame with no verified candidate is always `no_match`. On the existing R3 (old map)
and `pan_B_F2_pan_disc_full` runs (scikit-learn 1.9.1, indicative): old map 93.58 -> 93.58 (no change), pan B 83.69 -> 84.22, wrong answers 1 -> 0, answer rate 85.4 -> 85.2 %.

## 8. Determinism with the final settings (fresh processes, shuffled order)
```bash
.venv/bin/python scripts/serve_determinism.py --data /tmp/uavloc/old --dataset submission/devset --n 24 --fresh 6 --out outputs/serve_determinism_trt
```
Must be byte-identical (T1 = T2 = T3 = T4).

## 9. For the teammate: Nano NX-15W simulation, pan map
After `bash scripts/make_nano_bundle.sh`, on the Jetson (or the laptop under the NX-15W power/clock cap):
```bash
.venv/bin/python team_tools/serve_e2e.py --root <UAVLOC root with the pan preprocess> --dataset <devset> --out run_nano_pan
```
Report: `READY after ... s` (start-up incl. engine build; must be well inside 10 min), `stages.json` (median / p90 / max per stage), frames over
25 s and any `DEADLINE` lines, peak memory (`tegrastats` during the run), `score.json`.


## 10. Gate plan (2026-11-07): polarity, early-exit N, the gate's training table, the serve-settings runs (replaces the commands of steps 6 and 7)
Order: A (pan comparison, e2e adaptive) -> engines -> B (N sweep on thermal_quick) -> ONE full thermal_dev_every3 run -> C (serve_pan_N, serve_old_N, gate fit, gate check).
Never the 123 held-out frames: every set below is a dev set.

**Which code runs.** The features (trt_fp32, CFOG, early exit, adaptive polarity, the clamped profile, the backbone fix) are on `feat/serve-trt-cfog`, so every command runs from THIS worktree with `.venv`
(`PYTHONPATH=.` makes `geoloc` this folder's, there is no installed copy; `data/`, `outputs/`, `weights/` are links to the main folder, so results land in the main folder's `outputs/benchmark/`).
Do not use `uv run` and do not run from the main folder: that is branch `exp/cfog-pan` (no trt_fp32 / early exit / adaptive polarity). The benchmark records the commit in `metrics.json` (`env.git_commit`).
`bm` below prints `git rev-parse HEAD` and the imported `geoloc` path at the top of every log and refuses to start a run whose settings are not serve-like (`scripts/bench_vs_serve.py`: the benchmark's resolved config against
`configs/serve/r3.yaml`, key by key; the documented Thermal-UAV differences are listed as `known`, anything else is `UNEXPECTED` and stops the run; with a GPU visible it also checks that the three XoFTR engines
exist). `UAVLOC_TRT_STRICT=1`: a PyTorch fallback is an error, not a silent slowdown.

**A. Adaptive polarity on the pan e2e runs (CPU, after `logs/e2e_pan_adaptive.log` ends).** Rule: adopt `verify.polarity=adaptive` if its score is within 0.3 points of fp32 / both, wrong answers do not increase, and it is faster.
```bash
cd ~/INTER_IIT/interiit15.0-submission
.venv/bin/python scripts/compare_e2e_runs.py --dir submission/runs/pan --runs torch fp32 fp16 adaptive --ref fp32 --candidate adaptive --faster-than-ref \
    --out outputs/e2e_compare_pan.json 2>&1 | tee logs/compare_pan_adaptive.log
```
Exit code 0 = ADOPT, 1 = KEEP both (the failing conditions are listed). A run that did not start (START-UP FAILED) is printed as INVALID and left out.
`POL=adaptive` or `POL=both` below is the outcome.

**Engines for the benchmark path (GPU, 2-4 min, once).** `outputs/engines/` holds no XoFTR plan at all (the keys include the new profile, so older plans would not be found anyway):
```bash
cd ~/INTER_IIT/interiit15.0-submission
export PYTHONPATH=.:scripts OMP_NUM_THREADS=4 UAVLOC_TRT_STRICT=1
.venv/bin/python scripts/export_xoftr_trt.py --timing-cache outputs/engines/xoftr_timing.cache 2>&1 | tee logs/export_xoftr_trt.log
ls -l outputs/engines | grep xoftr                                                 # three xoftr_*_<key>.plan (+ the ONNX files and the timing cache)
```
The build settings come from the serve config (`configs/serve/r3.yaml`: `verify.engine` trt_fp32, `verify.xoftr_trt` profile, TF32 on); `-c verify.engine=trt` / `-c verify.xoftr_trt.tf32=false` change them, and the log prints the `engine key inputs` line. The plan name is made by `geoloc.accel.trt_xoftr.engine_paths`, the same function the benchmark's matcher and `bench_vs_serve.py` use (`tests/test_engine_key.py`). (A first version of the `bench_vs_serve.py` check hashed the MINIMA default weights instead of the F4 weights the `xoftr` matcher loads, so it asked for plans that no export would build; fixed. The plans built on 2026-11-07, backbone 31d5fdeaba, coarse 3594be1926, fine 916d3fc355, are the right ones.)
Check: the log shows `weights ... sha256 a6e03b10...`, the rewrite check (small max abs differences), one line per part `... ONNX + engine in N s`, and `engines: {... "fp32" ...}`; there are no captured tiles, so the match-level check is skipped (the pipeline-level runs are the check).

**DINOv2 plan for the benchmark path (GPU, a few minutes, once; `features.engine=trt`).** The benchmark's query encoder needs `outputs/engines/dinov2_dinov2_vits14_reg_<key>.plan`, and the key includes the TensorRT version of the interpreter that runs the benchmark. The plans already in `outputs/engines/` were built by the main `.venv` (TensorRT 10.16.1.11); `.venv` has TensorRT 10.3.0 (the version of the image), so it needs its own (expected `dinov2_dinov2_vits14_reg_11d1764707.plan`). `bench_vs_serve.py` prints `dinov2: ... present | MISSING` before a run starts.
```bash
cd ~/INTER_IIT/interiit15.0-submission
export PYTHONPATH=.:scripts OMP_NUM_THREADS=4
.venv/bin/python scripts/export_dinov2.py 2>&1 | tee logs/export_dinov2_trt103.log     # reuses outputs/engines/dinov2_dinov2_vits14_reg.onnx if the export step finds it
ls -l outputs/engines | grep 11d1764707                                                  # .plan + .json
```
Check: `dinov2_dinov2_vits14_reg_11d1764707.plan` exists; the log's per-token cosine (engine vs PyTorch fp32) is close to 1; then `PYTHONPATH=.:scripts .venv/bin/python scripts/bench_vs_serve.py <the TU flags>` ends with `TensorRT engines of this config: all present`.

**Setup for B and C (paste once per shell).**
```bash
cd ~/INTER_IIT/interiit15.0-submission
export PYTHONPATH=.:scripts OMP_NUM_THREADS=4 UAVLOC_TRT_STRICT=1
POL=adaptive                                    # or both: the outcome of A
CF='coarse.cfog={enabled: true, mode: rerank, k: 50, gsd_div: [2], fuse_div: 2, alpha: 2.0}'
bm () {   # bm <run name> <benchmark arguments...>: code identity, serve-likeness check (stops on UNEXPECTED / missing engine), then the benchmark with the same arguments
  local name=$1; shift
  echo "== $name: git HEAD $(git rev-parse HEAD) ($(git rev-parse --abbrev-ref HEAD)); uncommitted changes in geoloc/ scripts/ configs/ benchmarks/: $(git status --short geoloc scripts configs benchmarks | wc -l)"
  .venv/bin/python scripts/bench_vs_serve.py "$@" || { echo "STOPPED: not serve-like (see UNEXPECTED above)"; return 1; }
  .venv/bin/python scripts/benchmark.py --name $name "$@" --no-results-row
}
TU=(--dataset thermal_uav --override configs/profiles/ideaforge_f4.yaml
    -c coarse.search.backend=fft -c features.engine=trt -c coarse.cropTTA.enabled=false
    -c "confidence.features=[coarse_v0,image,verify_v0,coarse_polarity]" -c coarse.query.transform_fold=area -c verify.frame_method= -c fine.position=anchor
    -c coarse.search.region=whole_map -c verify.engine=trt_fp32 -c "$CF" -c verify.polarity=$POL
    --stages coarse,verify,confidence,decide --modules core,coarse,verify,confidence,breakdowns,latency,memory,gate,fine)
```
(`--no-results-row`: the runs do not append to the tracked `benchmarks/results_full.csv`.)

**B. Early-exit N: four runs on thermal_quick (466 frames).** The first run computes the coarse stage (`--no-cache`, and writes its cache); the other three read that cache (the coarse key does not contain `verify.*`; it does contain the code version
and `coarse.cfog`), so each of them only runs the verify stage. Check in their logs: `coarse: cached`.
```bash
bm TU_ee_off "${TU[@]}" --set thermal_quick --no-cache 2>&1 | tee logs/TU_ee_off.log                              # ~20-25 min (coarse ~12-15 min with CFOG, verify ~5-8 min)
bm TU_ee30   "${TU[@]}" -c verify.early_exit_inliers=30 --set thermal_quick 2>&1 | tee logs/TU_ee30.log          # ~6-9 min (verify only)
bm TU_ee50   "${TU[@]}" -c verify.early_exit_inliers=50 --set thermal_quick 2>&1 | tee logs/TU_ee50.log          # ~6-9 min
bm TU_ee80   "${TU[@]}" -c verify.early_exit_inliers=80 --set thermal_quick 2>&1 | tee logs/TU_ee80.log          # ~6-9 min
.venv/bin/python scripts/pick_early_exit.py --runs off=TU_ee_off 30=TU_ee30 50=TU_ee50 80=TU_ee80 2>&1 | tee logs/pick_early_exit.log      # CPU, seconds
```
After each run: the log starts with the HEAD / `geoloc imported from .../interiit15.0-submission/geoloc` / `SERVE-LIKE: 0 unexpected` / `XoFTR engines ... all present` lines; at the end `outputs/benchmark/<run>/thermal_quick/` exists; no `PyTorch fallback`
lines (strict mode would have stopped). `pick_early_exit.py` prints the table (score of 60, answer rate, wrong answers, verify seconds per frame mean / median / p90, candidates checked per frame) and `CHOSEN N = ...`:
the smallest N whose score is within 0.3 points of `off` and whose wrong answers do not increase (exit 1 and "keep early exit off" when none qualifies).

**Then ONE full run with the chosen N: the gate's training table** (`N=<chosen>`; when `off` was the answer use `-c verify.early_exit_inliers=null`):
```bash
N=50
bm TU_ee$N "${TU[@]}" -c verify.early_exit_inliers=$N --set thermal_dev_every3 --no-cache 2>&1 | tee logs/TU_ee${N}_full.log      # 2765 frames: ~1.2-1.8 h (coarse ~45-60 min with CFOG, verify ~20-30 min)
```
Check: `outputs/benchmark/TU_ee$N/thermal_dev_every3/{per_image.parquet,metrics.json,config.yaml}`; `grep -c "PyTorch fallback" logs/TU_ee${N}_full.log` is 0; `env.git_commit` in `metrics.json` is the HEAD printed at the top of the log.

**C. Step 7: the serve-settings runs on the two ideaforge maps, the gate fit and the gate check.**
```bash
SV=(-c verify.engine=trt_fp32 -c "$CF" -c verify.early_exit_inliers=$N -c verify.polarity=$POL)
IF=(--override configs/profiles/ideaforge_f4.yaml -c coarse.search.backend=fft -c features.engine=trt -c coarse.cropTTA.enabled=false -c geometry.attitude_model=official
    -c coarse.search.region=prior_disc -c fine.position=pnp -c "confidence.features=[coarse_v0,image,verify_v0,coarse_polarity]"
    --stages coarse,verify,confidence,decide --modules core,coarse,verify,confidence,breakdowns,latency,memory,gate,fine --set ideaforge_dev --no-cache)
bm serve_pan_N$N --dataset ideaforge_pan "${IF[@]}" "${SV[@]}" 2>&1 | tee logs/serve_pan_N$N.log     # 377 frames: ~15-20 min
bm serve_old_N$N --dataset ideaforge     "${IF[@]}" "${SV[@]}" 2>&1 | tee logs/serve_old_N$N.log     # 377 frames: ~15-20 min
```
Both commands set `coarse.search.region=prior_disc` (serve's 5 km prior disc). The `ideaforge` profile defaults to `whole_map`, which the old step-7 command did not override: `bench_vs_serve.py` flags that as UNEXPECTED.
Check after each: `SERVE-LIKE: 0 unexpected`, `outputs/benchmark/serve_{pan,old}_N$N/ideaforge_dev/` exists, the headline in `metrics.json` (`core.headline`: final score, answer rate, wrong answers) against the pan e2e table of A (the benchmark is not the serve loop, so
small differences are expected, not identical numbers).
```bash
.venv/bin/python scripts/fit_serve_gate.py --tu outputs/benchmark/TU_ee$N/thermal_dev_every3 --features coarse_v0 verify_v0 \
    --drop v_time_chosen_s allowed_km2 valid_cells --out submission/models_in/gate.joblib 2>&1 | tee logs/fit_serve_gate.log                                  # CPU, ~1 min
.venv/bin/python scripts/gate_tu_check.py --tu outputs/benchmark/TU_ee$N/thermal_dev_every3 --features coarse_v0 verify_v0 \
    --drop v_time_chosen_s allowed_km2 valid_cells \
    --if old=outputs/benchmark/serve_old_N$N/ideaforge_dev --if pan=outputs/benchmark/serve_pan_N$N/ideaforge_dev --unverified-no-match 2>&1 | tee logs/gate_tu_check.log   # CPU, ~1 min
```
Check: the fit log prints scikit-learn 1.7.2 (the image's pin) and the gate's `purpose` is not `smoke_only`; in the check, the `TU` and `TU+V` rows (frozen TU gate, with and without "unverified -> no_match") per map: accuracy, answer rate, wrong answers, against `OOF` (in-domain reference).
`gate_tu_check.py` was run under `.venv` (sklearn 1.7.2) on the existing R3 / pan_B runs as a dry check: old map TU 0.9332 (96.0 % answered, 1 wrong), pan B 0.8448 (85.4 %, 0 wrong); about 1 minute.
The result is a candidate gate in `submission/models_in/`; the models folder of the bundle is rebuilt from it only after the decision.

## 11. Final serve settings: end-to-end runs with the shipped gate (2026-11-08)
Settings (`configs/serve/r3.yaml`, rebuilt into `submission/code`): `verify.engine` trt_fp32 (TF32 on), CFOG on, `verify.polarity` adaptive (was both until 2026-11-09), `verify.early_exit_inliers` 40 (was 30 until 2026-11-09), soft / hard deadline 29.0 / 29.0 s.
`submission/models/` was built with the shipped gate (`models_in/gate.joblib`: Thermal-UAV, scikit-learn 1.7.2, `train_run` TU_ee30 / thermal_dev_every3); `submission/runs/pan` and `submission/runs/old` have `code` and `models`
linked to `submission/code` and `submission/models` (the preprocess folders and maps are the same as before; the older `e2e_*` folders next to them were made with the previous code and the test-only gate). The ONNX files of this `models/` were exported with torch 2.8.0 (the image's),
so they differ byte for byte from the test-only build (torch 2.6) and the start-up builds its engines from them (no `trt_timing*.cache` in models/: made on the target device).
GPU runs, one after the other (pan first), each about 20-25 min (READY 1-2 min with the engine builds, then about 3 s per image; an estimate from the pan fp32 run: 3.55 s per image before early exit):
```bash
cd ~/INTER_IIT/interiit15.0-submission
export PYTHONPATH=.:scripts OMP_NUM_THREADS=4
{ echo "git HEAD $(git rev-parse HEAD)"; .venv/bin/python scripts/serve_e2e.py --root submission/runs/pan --dataset submission/devset --out submission/runs/pan/e2e_final --python .venv/bin/python; } 2>&1 | tee logs/e2e_final_pan.log
{ echo "git HEAD $(git rev-parse HEAD)"; .venv/bin/python scripts/serve_e2e.py --root submission/runs/old --dataset submission/devset --out submission/runs/old/e2e_final --python .venv/bin/python; } 2>&1 | tee logs/e2e_final_old.log
.venv/bin/python scripts/compare_e2e_runs.py --dir submission/runs/pan --runs fp32 final --ref fp32 --out outputs/e2e_compare_final_pan.json 2>&1 | tee logs/compare_final_pan.log     # CPU, seconds
```
Check after each run: `summary.json` has `start_up_failed: false` and the log's last lines show no `FAILED:` (a TensorRT fallback makes serve_e2e.py exit 1); `TRT fallbacks` 0 and `DEADLINE/SLOW lines` 0 in the compare table;
answer rate and wrong answers next to the gate check (`gate_tu_check`: pan 86.5 % answered, 0 wrong; old 93.6 %, 0 wrong; the end-to-end serve path differs from the benchmark path in the documented keys, so close, not identical);
seconds per image mean / p90 / max (the verify stage should be about 0.5 s per frame faster than the fp32 run without early exit).
