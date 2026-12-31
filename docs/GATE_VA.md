# Venn-Abers answer gate (V7 / V5)

`geoloc/confidence/va_gate.py`. An offline-tested replacement for the answer decision (base gate + gate2 + overrides). It is **not wired
into serve** on this branch: it runs as a replay on a bench run's logged signals (the gate is the last stage, so a replay gives exactly the
answers a run with this gate would give). Weights: private HF `benzene-ir/confidence-gate-v7-venn-abers` (`gate_v7.joblib`, `gate_v5.joblib`
+ `.json` sidecars, model card), or rebuild them with the fit script below.

## Rule
```
q = P(error > 8 sigma)        5 HistGradientBoosting classifiers (stratified 5-fold); each calibrated by inductive Venn-Abers on its held-out
                              fold; merged by the mean log-odds
m = E[points | <= 8 sigma]    HistGradientBoosting regressor on the points of the frames that are not badly wrong (10 / 6 / 3 / 0)
E = (1 - q) m - 20 q          expected points of answering (official sigma bands); answer iff E > 0 and v_n_checked >= 1
```
Main's base gate predicts all 5 bands with isotonic calibration and answers iff E > 0. The difference that mattered: the rare, expensive
class (> 8 sigma, -20 points) gets its own model and a calibration that does not overfit small classes the way isotonic does (Venn-Abers,
Vovk et al. 2015). Hyperparameters = main's gate recipe (depth 3, lr 0.05, 300 iterations, min leaf 20, L2 1.0); every feature constant is
fixed a priori.

## Features
- **V5** (`ag`): `coarse_v0` + `verify_v0` (main's gate groups) + agreement of the precision chain's positions in sigma units
  (consensus passes, recentre, refine, PnP vs anchor; idea from Slice-Loc arXiv 2508.05369 / UASTHN arXiv 2502.01035). Signals only.
- **V7** (`all`): V5 + statistics of the coarse candidate list (Weibull meta-recognition, Scheirer TPAMI 2011; separation / ratio spread,
  arXiv 2510.13464; NQC; score-weighted spatial spread, SUE arXiv 2404.00546) + a-contrario significance of the inliers (log NFA, ORSA /
  AC-RANSAC). Needs the per-candidate list (`dino_candidates` of per_image.parquet).

In the study the extra V7 features added little over V5 (the gain comes from the decision model), so V5 is the simpler one to wire into serve.

## Training data (no Pokhran frame)
Bench runs from `MAOW-ir/Experiments`: `pprime_synth_gate-d5d5e9` (900 synthetic Pokhran-style frames), `clean_v0_syn-f7b01e` (400 synthetic),
`pprime_final_d1-f29d51` (500 real d1 frames); 1789 rows. The synthetic sets borrow camera style from Pokhran donor frames (allowed, label
`clean (synthetic style from Pokhran donors)`). Those runs used the P'(high) settings and gate2, so every Pokhran score of a build with this
gate is labelled **fitted on evaluation frames**. The approach (V7 / V5 among 7 variants) was picked after Pokhran replays: allowed as
picking an approach (CLAUDE.md); no parameter was tuned on Pokhran.

Leave-one-run-out on the training runs, points short of a perfect gate on the held-out run (d1 / syn4 / syn): main's logged decisions
79 / 110 / 324; V5 50 / 30 / 534; V7 70 / 10 / 527 (V5 / V7 are cautious when the 900-frame synthetic run is held out).

## Results (replays on logged Pokhran runs; label: fitted on evaluation frames; accuracy = points / 10 N)
Dev 378 / test 122 = the team's locked split (1 km cells); the test list itself is not in this repo.

| build | main gate (all 500) | V7 all 500 | V7 dev / test | V5 all 500 | wrong (V7) |
|---|---|---|---|---|---|
| pprime_clean + latest_W_clean (932a7744) + XOFTR_FineTunedonOrthoThermal (2c7492d7), cgs1, PyTorch | 87.08 % | **87.26 %** | 86.43 / 89.84 | 87.20 % | 0 |
| pprime_clean + latest_W_clean + F4, cgs1, PyTorch | 87.10 % | 87.62 % | 87.12 / 89.18 | 87.56 % | 0 |
| pprime_clean + clean W rebuilt on cgs1 (4c665c47) + F4 | 87.04 % | 87.50 % | 86.80 / 89.67 | 87.50 % | 0 |
| P' 2b7207 (laptop, TensorRT) | 86.52 % | 86.64 % | 85.71 / 89.51 | 86.64 % | 0 |
| P' 6ecab0 (laptop, TensorRT) | 83.32 % | 85.22 % | 86.19 / 82.21 | 85.02 % | 0 |

V7 / V5 were never below main's gate on any build or split and gave no wrong answer. The gain is bounded by the perfect-gate ceiling, which
is within 0.6-1.4 points of main's gate on the clean builds. cgs1 runs: GTX 1080 Ti, `features.engine` / `verify.engine` torch,
`features.fp16` false, 600 s per-frame limit (the shipped 29 s would cut a few frames). Ensembles (mean of V1 / V5 / V7, majority vote,
AND with main) were tried: none beat V7 consistently.

## Commands
```bash
# fit (writes gate_v5 / gate_v7 .joblib + .json; --lodo prints the leave-one-run-out table)
python scripts/gate_va/fit_gate_va.py --train <run>/pprime_synth_gate-d5d5e9 <run>/clean_v0_syn-f7b01e <run>/pprime_final_d1-f29d51 --out models/gate_va --lodo
# replay on a finished bench run (optionally split by a CSV with filename,set)
python scripts/gate_va/replay_gate_va.py --run outputs/runs/<run_id> --gate models/gate_va/gate_v7.joblib [--split <csv>]
pytest tests/test_gate_va.py
```
Needs scikit-learn 1.7.2 (main's pin; `va_gate.load` refuses another major.minor).

## Open
- Serve wiring: a `decide.va_gate` option in `geoloc/serve` (V5 needs only the signals dict; V7 also the coarse candidate list).
- Refit on `pprime_clean` runs (d1 + synthetic) instead of P'(high) runs, so the training signals match the deployed build.

## Timing-free V7 (2026-11-30)

V7's 50 features included one wall-clock measurement, `v_time_chosen_s` (seconds spent verifying the chosen candidate), so its
input depended on how fast the machine is. `fit_gate_va.py --no-timing` drops every wall-clock feature (`va_gate.timing_columns`;
on V7 only `v_time_chosen_s`). The fitted model scores through its own column list, so serve needs no change.

Refit on the same 2000 synthetic Pokhran-map frames (`syn_hw1x`), replayed offline (n = 500 each):

| run | shipped V7 (50 features) | timing-free V7 (49) | decisions that differ |
|---|---|---|---|
| 37a0eb (pprime_clean_w1x) | 4537 pts, 0 wrong, 489 answered | 4537, 0, 489 | 0 |
| ce42e1 (rerank3_w1x) | 4529, 0, 489 | 4529, 0, 489 | 0 |

Refitting the old 50-feature V7 with the same script reproduces the shipped file's scores exactly (max |dE| = 0), so the comparison
is like for like. Shipped from now on: the timing-free V7, `/media/soumya/Windows-SSD/geoloc/gate_va/hw1x_notime/gates/gate_v7.joblib`
(sha256 b438b60c...).

The bench models folder `data/models_clean_w1x` links this file since 2026-11-30 (`docs/CLEAN_BASELINE.md`), and so does the
preprocessing lock (`preprocessing/models.lock.yaml`).
