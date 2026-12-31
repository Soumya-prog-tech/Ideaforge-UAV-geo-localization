# P′(high): what it is and how to run it

**P′(high) = `experiments/pprime_high.yaml`** (final, 2026-11-28): the best configuration on the high-altitude set (`ideaforge_high`,
500 thermal frames, 100–2017 m). Fallback without render match: `experiments/pprime_no_render_match_high.yaml`. The same settings on d1:
`experiments/pprime_d1.yaml`. Everything below is private: derived from organiser imagery, team use only, do not redistribute.

**Decisions of 2026-11-28 (section 7):** the final settings are now `experiments/pprime_final_high.yaml` / `pprime_final_d1.yaml` = P′ +
gate2 rescue rule r2 + `serve.camera_f_scale: 1.0`, refiner off, chain-PnP rotation. Their runs are in the table: high lost 162
points with f 1.0, so the focal scale is under review (section 7); the guide below still runs `pprime_high`.

## What P′ is (each part is off by default in configs/serve/r3.yaml; the experiment turns it on)
- **Fused query transform Tungsten** (nce_coral_384_fused): the models folder's `query_transform/all.npz`. `docs/LOCAL_T8K_FUSEDW_GATES.md`
- **MIND re-rank** instead of CFOG, smaller NMS above 1000 m: `coarse.rerank.descriptor: mind`, `coarse.high_alt_nms`. `docs/analysis/mind_rerank.md`
- **Adaptive verify GSD** above 600 m / 2000 m: `verify.high_alt`, `verify.very_high_alt`. `docs/analysis/t8k_w8b_gate2.md`
- **Candidate counts** of nano_t8k: `verify.top_k: 15`, `coarse.nms.top_k: 40`.
- **XoFTR and DINOv2 as TensorRT fp16 engines**, PyTorch fallback kept: `verify.engine: trt`. `docs/RUN_TRT_CFOG.md`, section 4 below
- **gate2 in the run** + two decide overrides: `decide.gate2`, `decide.high_alt_min_conf`, `decide.min_candidates_checked`.
- **Precision chain**: PnP refine, recentre, 3 consensus passes: `fine.pnp.refine`, `verify.recentre`, `verify.consensus`. `docs/analysis/precision_high.md`
- **Focal ×0.985** in the camera model (prepared frame + PnP; σ and scoring keep the stated f): `serve.camera_f_scale: 0.985`. `docs/analysis/f985_high.md`.
  **Final: 1.0** (section 7): the scale is dataset-specific, +45 on high but −63 on d1.
- **Render match, mode best** (Advika-3, PR #39): each candidate checked in canvas AND render match, the better kept; the precision chain of a
  render-match check runs in render match: `verify.render_match: {mode: best}`. `docs/RENDER_MATCH.md`

## The numbers and their status
| what | result | status |
|---|---|---|
| P′ without render match (`pprime_no_render_match_high` = `pprime_f985_high`), laptop RTX 4060, TensorRT, 29 s limit | run 6ecab0: **4166 points**, accuracy 0.8332, 465 / 500 answered, 1 wrong | measured |
| P′ without → with render match, Kaggle T4 pair, PyTorch engines, 60 s limit (compare only with each other) | **4194 → 4477 (+283)**, answered 465 → 491, wrong 0 / 0; held-out 140: +71; PR #39 test split (168): +155 | measured on Kaggle |
| P′ (older base) without → with render match, Anant's laptop pair (`Anant's original branch (docs/RENAMES.md)`, `docs/analysis/pr39_compare_high.md`) | **+179**, 95 % CI +67 … +287, 1 wrong | measured (his rebase, no refine in render match) |
| **Final P′ (`pprime_high`), laptop RTX 4060, TensorRT, 29 s limit** | run 12c564: **4463 points**, accuracy 0.8926, 491 / 500 answered, 0 wrong, within 1σ 77.2 %, perfect gate 4472; slowest frame 25.4 s, no deadline hit; 20 encoder calls on PyTorch (canvas > 95 cells) | measured |
| Same, encoder profile n ≤ 104 (`dinov2_2ba447eb154b.plan`) | run c837ad: **identical** to 12c564 on all 500 frames (answers, points, positions); encoder fallbacks 20 → 6 (canvases 105–125 cells) | measured |
| `verify.render_match.gsd: verify` (render match matched at the canvas verify GSD; `pprime_render_match_gsd_high`) | run 746485: 4466 (+3), 1 wrong, 2 hard timeouts below 600 m (the photo is enlarged up to 1.5× there), within 1σ 78.8 %, perfect gate 4495 | measured: **not adopted**, the default stays `gsd: native` |
| **Final P′ on d1 (`pprime_d1`)**, laptop RTX 4060, TensorRT, 29 s limit | run e92ce3: **4782 points**, accuracy 0.9564, 494 / 500 answered, **3 wrong** (all gate2 rescues, section 6), within 1σ 94.8 %, perfect gate 4842; slowest 29.1 s: 2 hard timeouts (see section 6); no encoder call on PyTorch. The 2 timeout frames rerun on an idle machine: both right (+20), so **4802** spliced | measured |
| `pprime_d1` at `serve.camera_f_scale: 1.0` (`pprime_d1_f100`) | run 9eb62d: **4865 points**, 498 / 500 answered, **2 wrong** (gate2 rescues), within 1σ 96.6 %, perfect gate 4905, slowest 28.5 s, no hard timeout | measured |
| `pprime_final_high` (P′ + r2 + f 1.0), pair c837ad | run 2b7207: **4301 points (−162 vs c837ad)**, 0 wrong, 483 / 500 answered, within 1σ 71.8 % (77.2), perfect gate 4357 (4472), slowest 23.9 s. r2's part is −21 offline, so about −140 comes from f 1.0 | measured: **f 1.0 costs high far more than the +45 measured before render match**; under review (section 7) |
| `pprime_final_d1` (P′ + r2 + f 1.0), pair 9eb62d | run f29d51: **4816 points**, 0 wrong, 486 / 500 answered, within 1σ 95.0 %, perfect gate 4895, slowest 29.1 s (one likely hard timeout: offline 4826) | measured |
| `pprime_clean_w1x`: clean values + W_clean + XoFTR_OrthoThermal + **f 0.985 (Pokhran fit)**, laptop, TensorRT, all 500 | run 37a0eb: **4474 points**, accuracy 0.8948, 482 / 500 answered, 0 wrong, 79.4 % within 1σ (P′ c837ad, PR #44: 4463, 491, 0, 77.2 %) | measured; not the pure clean baseline (`docs/CLEAN_BASELINE.md`) |

The weak spot of render match so far: the 2000+ m band of PR #39's dev split (−6 points, n 23). The row `…-pprime_high-cf6dd8` (4121) was
made under the name `pprime_high` with the earlier settings (ca49f4's), before the focal scale and render match. History: 6ecab0 4166;
cf6dd8 4121; ca49f4 4111; b05674 4013 (before the precision chain). `docs/analysis/precision_high.md`, `docs/analysis/f985_high.md`.

**Experiment files whose code is not on main yet** (committed with their rows, byte-identical to their branches; each row's `git_commit` is the code
that ran): `pprime_refiner_high` needs `verify.refiner` (branch `feat/refiner`; main refuses the key). Three resolve on main but **main silently
ignores one of their settings**, so a run on main is not the same experiment: `pprime_final_high` / `pprime_final_d1` (`decide.gate2.rescue`, rule r2,
`feat/refiner`) and `pprime_render_match_gsd_high` (`verify.render_match.gsd`, PR #44). `pprime_d1_f100` runs as recorded.

## 1. Set up (once): code and weights
```
git clone https://github.com/AerialRobotics-IITK/interiit15.0.git && cd interiit15.0
uv sync                                       # Python 3.10 venv with the pinned stack (torch 2.8 cu126, TensorRT 10.3, scikit-learn 1.7.2)
uv run hf auth login                          # a Read token with access to the benzene-ir and MAOW-ir orgs; no script prints it
uv run python scripts/download_models.py --only gates/base_gate_t8k --only gates/gate2_t8k_synthetic --only query_transform/nce_coral_384_fused
uv run python scripts/pprime_midterm_models.py          # data/pprime_midterm (or pass your own mid-term models/ folder below)
uv run python scripts/pprime_models.py --midterm data/pprime_midterm   # data/models_ncf_gates_t8k, the folder the experiments read
```
The weights P′ needs, all on Hugging Face (private) or public, every file sha256-checked by the scripts:
| weights | where | fetched by |
|---|---|---|
| gate + gate.json (gates_t8k base gate) | `benzene-ir/geoloc-models` @ db29d1d: `gates/base_gate_t8k/` | `download_models.py` |
| gate2 + gate2.json | `benzene-ir/geoloc-models` @ db29d1d: `gates/gate2_t8k_synthetic/` | `download_models.py` |
| fused query transform Tungsten (`all.npz`) | `benzene-ir/nce_coral_384_fused` @ f76ada7 | `download_models.py` |
| XoFTR fine-tuned checkpoint (`xoftr.ckpt`) | `MAOW-ir/xoftr-ft-visloc-synthetic` @ 17ac922: `xoftr_ft_visloc_step4000.ckpt` | `pprime_midterm_models.py` |
| DINOv2 ViT-S/14 + registers | torch.hub `facebookresearch/dinov2` `dinov2_vits14_reg` (public) | `pprime_midterm_models.py` |
| DINOv2 / XoFTR ONNX (for the TensorRT engines) | exported locally from the two above, byte-identical to the mid-term files | `pprime_midterm_models.py` |
`pprime_models.py` links them into `data/models_ncf_gates_t8k` (12 entries, every sha256 verified). If you already have the mid-term
`models/` folder (`models.tar.gz`), pass it to `--midterm` instead and skip `pprime_midterm_models.py`.

**Datasets: use your own copy** (nothing to download for this guide): the high-altitude kit `data/high_altitude_kit` + its meta table
(`scripts/make_high_altitude_kit.py`, seed 0), the preprocess `data/high_altitude_run/preprocess` (`benzene-ir/high-altitude-preprocess`
@ d54673c if you lack it), and for d1 `data/d1`, `data/processed/ideaforge_meta.parquet`, `data/d1_high_run/preprocess`. The d1 frames
stay where they are (organiser data, not uploaded). `bench run --check` (section 2) says which path is missing.

## 2. First run: 20 frames, then check the fallback summary
```
uv run bench run experiments/pprime_high.yaml --check      # seconds: config, dataset, models, preprocess
uv run bench run experiments/pprime_high.yaml --smoke      # 20 frames; the first run also builds the TensorRT engines (about 80 s)
```
At the end of the smoke run's `outputs/runs/<run_id>/run.log` there is a **`TRT FALLBACK SUMMARY`**: every TensorRT call that ran on
PyTorch, by stage (encoder / XoFTR backbone / coarse / fine), reason and frame. The PyTorch fallback stays on in the final pipeline; the
summary only reports it.
- Expected: nothing, or only `encoder: canvas outside the profile` (a very large canvas, above the encoder profile's 104 cells a
  side; on the 500 high-altitude frames 6 canvases are larger: 105, 111, 121, 123, 125, 125).
- Anything marked **UNEXPECTED** (an XoFTR part outside its profile, `no engine`, `engine error`, a start-up fallback), render match or
  otherwise: send us the summary lines. Per frame: the `TRT FALLBACK FRAME` lines of run.log and the `fb_*` columns of `per_image.parquet`.
Do not commit the smoke row (`results/runs/<run_id>.csv` with smoke=yes): delete it.

## 3. The run
```
uv run bench run experiments/pprime_high.yaml              # the final P'; its row lands in results/runs/
uv run bench run experiments/pprime_no_render_match_high.yaml         # the fallback without render match (optional)
```
Runtime on a laptop GPU: about an hour for the 500 frames (ca49f4: 52 min on an RTX 4060 laptop). Render match `best` checks every
candidate twice, but on the Kaggle pair the median frame time did not grow (5.99 → 5.76 s) because a render-match check verifies sooner.
Commit the row and remove the experiment's line from `experiments/planned.txt` in the same commit (CI fails while a planned
experiment has a row). Then check the run's `TRT FALLBACK SUMMARY` again.

## 4. TensorRT engines: built on the first run, reused after (deterministic)
Two runs with the same settings scored 4013 and 4058 (b05674 vs ca49f4's "none", n 500), and 449 frames differ between them
(`docs/analysis/determinism_b05674_ca49f4.md`). 447 of those start in XoFTR. Every run rebuilds the four TensorRT engines (DINOv2, XoFTR
backbone / coarse / fine) at start-up into `/tmp/trt` with no timing cache, so two builds can choose different fp16 kernels. The other
2 are hard timeouts. `geoloc/serve/engine.py` first looks for a prebuilt engine in
`<models>/engines/<name>_<key>.plan`. The key covers the ONNX, the TensorRT version, the GPU name, the precision and the profile, so a
plan from another GPU or TensorRT version is never used.

The encoder profile was widened from 95 to 104 cells on 2026-11-28: the engine key hashes the profile, so a DINOv2 plan built
before that is no longer used (the run builds a new one at start-up); install the new plan as below. On the RTX 4060 laptop the n ≤ 104
build takes 19 s with a peak of 1.8 GB of GPU memory (TensorRT skips one tactic that asks for 3.2 GB; the n = 135 build ran out of
memory). Built by hand: `python -m geoloc.accel.trt_dinov2 build data/models_ncf_gates_t8k/dinov2_blocks.onnx <out>.plan --dim 384
--n-extra 5`, named `dinov2_<key>.plan` (key: `geoloc.serve.engine.engine_key(onnx, DEFAULT_PROFILE)`). The old n ≤ 95 plan has a
different key, so both can stay in `engines/`.

**Do this after your first run** (the smoke run is enough), on your own GPU:
```
mkdir -p data/models_ncf_gates_t8k/engines
cp /tmp/trt/dinov2_*.plan /tmp/trt/xoftr_*_*.plan data/models_ncf_gates_t8k/engines/
```
Every later run then loads these engines and builds nothing. That also shortens start-up by about the build time (ca49f4's four builds
took 79 s).

**Render match uses the same engines.** Its XoFTR calls (the photo, 256 × 320 on ideaforge_high, against the rendering, padded by up to
96 px a side: at most 448 × 512) go through the same matcher as the canvas calls. The matcher's one shared scale keeps every tile inside
the engines' dynamic profile (sides 64–1024 px, coarse sequence 64–16384 cells; fine batches run in chunks of 2048). So the engines built
on a fresh laptop's first run, or the prebuilt ones above, cover both views; no extra profile and no rebuild. Ideaforge_high pairs need
no resize at all. Tested on CPU for that size and for any frame of 64–1024 px with every pad: `tests/test_trt_profile.py::test_render_match_pairs_fit_the_engine_profile`.
On the GPU: the run's `TRT FALLBACK SUMMARY` (section 2) lists any render-match call that fell back.

Remove: `rm -r data/models_ncf_gates_t8k/engines`. Engines are never committed (`.gitignore`). `pprime_models.py --force` refuses to
replace a models folder that holds real files such as these.

Checked: run **cf6dd8** (`pprime_high` on 05a06ed = ca49f4's code + logging only; identical resolved config) loaded ca49f4's four engines
(the plans ca49f4 built at start-up). `scripts/analysis/determinism_audit.py --a ca49f4 --b cf6dd8 --b-stage run`: 1 differing frame of 500,
`e12e8493…` (286.6 m): a hard timeout in ca49f4 (29.1 s, no stage finished; 4.9 s in cf6dd8), +10 points. The other 499 frames have
the same status, lat / lon, confidence and every non-timing signal. cf6dd8: 4121 points, accuracy 0.8242, 93.4 % answered, 0 wrong (n 500).

## 5. PENDING: please run and report
1. ~~Laptop TensorRT run of the final P′~~: done, 12c564 and c837ad (n ≤ 104 engine), see the table. On another GPU: `uv run bench run experiments/pprime_high.yaml` (sections 1–4).
2. ~~**d1 check**~~: done on the laptop, e92ce3 (section 6). On another GPU: `uv run bench run experiments/pprime_d1.yaml --check`, then without `--check`. It needs `data/d1` (organiser drop),
   `data/processed/ideaforge_meta.parquet`, `data/d1_high_run/preprocess` (`benzene-ir/d1-ab-preprocess`) and the same
   `data/models_ncf_gates_t8k` (with `engines/` if your plans match; otherwise they are built at start-up, as the run log says).

For each, report in the team channel: **points, wrong answers, the slowest frame** (`max_s` in the row; run.log `MARGIN` lines), your GPU,
and the **TRT FALLBACK SUMMARY** lines. Commit the row as in section 3.

Also open: the gate for the final submission (6ecab0's perfect gate is 4321, so about 155 points sit in the decisions); MIND alone on d1
(`experiments/mind_d1.yaml`) and `pprime_f985_d1` are written, not run.

## 6. P′ on a new region: d1 (run e92ce3)

Same settings as `pprime_high` (resolved configs identical key by key with c837ad), same models (`data/models_ncf_gates_t8k`) and encoder
engine; d1 frames (100–351 m) on the d1 scenes at 8–64 m (`data/d1_high_run/preprocess`). The closest earlier d1 run is ecb016 (`final`,
the mid-term pipeline: other models, other map preprocess, 34 settings different), so the comparison is the whole P′ change, not one setting.

| (n = 500) | ecb016 (`final`) | e92ce3 (P′) |
|---|---|---|
| points | 4206 | **4782 (+576)** |
| wrong | 0 | **3** (−60) |
| within 1σ | 82.8 % | 94.8 % |
| answered | 85.0 % (75 declined) | 98.8 % (6 declined) |
| median / p95 s | 5.0 / 10.8 | 5.2 / 14.5 |
| hard timeouts | 0 | 2 (92b00ce6, e99dde2a; `cands=0`) |

- Paired by frame: 72 better (+684), 12 worse (−108). 71 frames ecb016 declined are answered (+608). By AGL: 100–150 m 2664 vs 2254 (n 287),
  150–250 m 552 vs 522 (n 56), 250–351 m 1566 vs 1430 (n 157).
- **The 3 wrong answers are all gate2 rescues** (answered while the base gate's E ≤ 0): 15 rescues on d1, 12 right (+112) and 3 wrong (−60),
  all at 100–150 m; high (c837ad): 19 rescues, 0 wrong (+123), all at ≥ 1000 m. Without rescues d1 scores 4730 with 0 wrong.
  Mechanism and rule options: `docs/analysis/gate2_rescue_d1.md`. n = 3 wrong is small.
- The 2 hard timeouts overlapped light CPU work of mine (19:40–19:43) during the run. Clean rerun of the 2 frames
  (`scripts/ops/rerun_frames.py`, idle machine): both answered right in about 1.9 s (0.45σ, 0.64σ, +20), so e92ce3 spliced = **4802**,
  3 wrong. The row stays as measured.

## 7. Final decisions (2026-11-28) and their evidence

| decision | evidence |
|---|---|
| **gate2 rescue rule r2** (`decide.gate2.rescue: {rule: consensus, max_spread_sigma: 1.0, min_cs_used: 3}`) | below |
| **`serve.camera_f_scale: 1.0`** | below |
| **Rotation: the chain's PnP rotation, no tilt prior** | refiner rotation variants, offline on c837ad (n 495): none gains above 600 m |
| **Refiner off** | below |

### r2: a gate2 rescue (answer while E ≤ 0) is kept only if the consensus agrees (spread < 1σ AND both extra passes re-verified)
`geoloc/serve/gate2.py`; mechanism and alternatives in `docs/analysis/gate2_rescue_d1.md`.

| run | without r2 | with r2 (offline, the shipped code path) | in or out of sample |
|---|---|---|---|
| e92ce3 (d1, f 0.985) | 4782, 3 wrong | 4806, 1 wrong | **in-sample**: r2 was chosen looking at these 3 frames |
| c837ad (high) | 4463, 0 wrong | 4442, 0 wrong (5 right rescues vetoed) | in-sample for "no harm on high" |
| 9eb62d (d1, f 1.0) | 4865, 2 wrong | **4826, 0 wrong** (9 right rescues vetoed) | **out of sample**: its 2 wrong rescues (764e3a5e, 271f7a48) are other frames than e92ce3's 3; r2 vetoes both |

- Online = offline: 40-frame smokes of `pprime_d1_r2` and `pprime_high_r2` (every rescue of e92ce3 / c837ad + seeded others): the run's
  decision and reason string equal the offline recomputation on 40 / 40 frames each (`scripts/ops/smoke_gate2_frames.py`).
- What r2 cannot catch: a wrong position that every consensus pass re-verifies (e92ce3's 0b22ad84, 171σ, spread 4.5 m, 3 passes).
- Cost: on the runs so far r2 trades 21–39 points of right rescues for 0 wrong. n wrong = 5 in total; small.

### Focal scale: dataset-specific, final 1.0
| dataset | pair (f 1.0 vs f 0.985), n 500 | result |
|---|---|---|
| high | cf6dd8 (1.0) 4121 vs 6ecab0 (0.985) 4166, before render match | **0.985 better by 45**: 95 frames differ (+240 / −195), the gain above 600 m (`docs/analysis/f985_high.md`) |
| d1 | 9eb62d (1.0) 4865, 2 wrong vs e92ce3 spliced (0.985) 4802, 3 wrong | **1.0 better by 63**: 26 frames differ (17 better +141, 9 worse −78), all at 100–150 m; 250–351 m identical; mean position offset E / N 14.5 / 9.4 m → 9.4 / 1.3 m |

- Label-free check (`scripts/analysis/focal_from_height.py`, PnP height / metadata AGL): high s ≈ 0.98, which supports 0.985 there; d1 s = 0.934,
  varying with AGL, which is an altitude-reference bias, not a focal length. So the two datasets' intrinsics (or their metadata) differ,
  and one stated f is the choice that assumes nothing about an unseen region.
- Measured cost on high (with render match): `pprime_final_high` 2b7207 = 4301 vs c837ad 4463, **−162**; r2's part is −21 offline, so the
  focal scale costs about −140 there, three times the pre-render-match +45. Run-to-run noise on d1 is not measured.
- Under investigation (2026-11-29): the scale may enter before the first PnP rather than through the lens. Every pre-PnP scale (canvas,
  render-match render height, verify GSD, consensus jitter radius, the PnP height prior) is metadata AGL ÷ f, and every later re-render
  (recentre, consensus, render match) also uses metadata AGL, never the solved height. `verify.scale_from_solve` (default off) makes the
  later stages use the first solve's height; an 80-frame paired smoke tests whether it recovers the f 1.0 loss.

### Refiner off
`scripts/analysis/refiner_select_eval.py` (the shipped selector: refined pose kept only with more inliers), clean30 checkpoint:

| poses | refined / used (of frames run) | select vs chain | new wrong |
|---|---|---|---|
| c837ad, high, < 600 m (n 192) | 186 / 94 | +19 (8d9f80 run, clean rerun: 4482 vs 4463) | 0 |
| c837ad, high, 600–2000 m | 255 / 113 | −67 (not gated in) | 0 |
| **e92ce3, d1 (its clean test: training covered high only)** | 402 / 193 of 467 | **−143** (51 better +20, 142 worse −163) | 0 |
| **9eb62d, d1** | 408 / 174 of 461 | **−176** (43 better +8, 131 worse −184) | 0 |

The +19 on high does not carry to a new region, so the refiner stays off. The frozen-feature refiner (Phase 2) is evaluated separately.
