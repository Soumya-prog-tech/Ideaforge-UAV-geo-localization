# Fine-tuning matchers on synthetic thermal pairs

Goal: fine-tune a cross-modal matcher (XoFTR first, MINIMA-LoFTR as the control) for the fine stage on pseudo-LWIR
thermal <-> satellite pairs, then test it once in the full pipeline on Thermal-UAV.

## Data and split (`configs/splits_visloc_synthetic.yaml`, locked 2026-10-30)

`data/visloc-synthetic`: UAV-VisLoc maps rendered to thermal by the pseudo-LWIR generator (R7_lr1e4@6000; code on
branch `pseudo-rgb-lwir-generator`). Per sample: `q_ir_day.png` / `q_ir_night.png` (320 x 256, pixel-aligned with
`q_rgb.jpg`), `ref.jpg` (512 x 512 north-up satellite), `H_q2r` (query px -> ref px). `T1_sat`: the query is a warped
crop of the map; `T2_drone`: a real UAV-VisLoc photo (100-164 m, 0.65-1.06 m/px; label error < 1 px).

| role | maps | samples | T2_drone | use |
|---|---|---|---|---|
| train | visloc01, 02, 04, 06, 08, 10 | 36,136 | 2,298 | fine-tuning |
| val | visloc05, visloc11 | 881 | 219 | checkpoint / hyperparameter selection only |
| report | visloc03 | 1,479 | 181 | reported only; neighbours visloc04 (train), so optimistic |

Thermal-UAV is the test set: never used in training or selection. `data/NUDT-synthetic` is not used: its reference
tiles are crops of the Thermal-UAV Changsha map (85 % of sampled tiles contain thermal_quick frames). The generator
was trained on real NUDT (Changsha) thermal; which flights is still to be confirmed with its author.

## Evaluation (`scripts/eval_synth_pairs.py`, `geoloc/synth/pairs.py`)

As the fine stage sees a pair: the thermal query rotated north-up and scaled to the reference GSD, with a seeded error
per sample (rotation U(-4, 4) deg, scale x U(0.95, 1.05); the same for every matcher), CLAHE on both, the fine stage's
matcher settings (configs/default.yaml `verify`). Metrics: homography corner-error AUC@3/5/10 px (ref px); verified
(similarity fit, >= 15 MAGSAC++ inliers); verified and right (centre within 3 px) / wrong (> 12 px); match precision
(within 3 px of the truth). Selection metric: val AUC@5px, day and night.

## Before fine-tuning (Kaggle T4, kernel billubadmos2/synth-pre-eval, 43 min)

| matcher | val AUC@5 day / night | val verified right day / night | val precision day / night | report AUC@5 day / night | s / pair |
|---|---|---|---|---|---|
| **MINIMA-LoFTR** | **0.645 / 0.608** | **93.4 / 91.6 %** | 0.87 / 0.86 | 0.715 / 0.624 | 0.14 |
| MINIMA-LightGlue (2048 kp) | 0.543 / 0.589 | 88.5 / 93.3 % | 0.74 / 0.75 | 0.690 / 0.658 | **0.05** |
| original XoFTR | 0.400 / 0.351 | 66.7 / 61.2 % | 0.29 / 0.25 | 0.662 / 0.648 | 0.12 |
| MINIMA-XoFTR | 0.401 / 0.315 | 57.2 / 50.3 % | 0.84 / 0.82 | 0.620 / 0.561 | 0.11 |

- Same order as on Thermal-UAV (EXP-023 / 050 / 035 / 033): MINIMA-LoFTR ahead, MINIMA-LightGlue close and 3x
  faster, the two XoFTR checkpoints behind.
- Original XoFTR is weakest on the unseen val terrain (visloc11, arid): only 25-29 % of its matches are right, and it is
  the only matcher with verified-but-wrong answers (1.4-1.5 %). On visloc03 (report) it is close to the others. It has
  the most room to gain; the bar is MINIMA-LoFTR's val AUC@5 0.645 / 0.608.
- The synthetic pairs are easier than real Thermal-UAV (93 % verified right here vs about 70 % verified there), so the
  absolute numbers do not carry over; the ranking is what selection uses.
- T2_drone (real photos) is harder than T1_sat for every matcher (MINIMA-LoFTR val AUC@5 0.51 vs 0.69, day).
Full per-pair table: Kaggle kernel billubadmos2/synth-pre-eval output (pairs.parquet); summary: docs/synth_eval/pre_finetune_summary.csv.

## Training code (this branch)

`scripts/train_matcher.py` fine-tunes XoFTR from the original weights on the `train` role: homography ground truth
(`geoloc/synth/supervision.py`, ported from upstream's depth-based `spvs_coarse` / `spvs_fine`), upstream's focal losses with
a homography sub-pixel term (`geoloc/synth/loss.py`), the data of `geoloc/synth/train_data.py` (random residual rotation
+-8 deg / scale +-10 %, thermal augmentation incl. polarity inversion, CLAHE, mean-filled invalid pixels, crop / pad to
384), AdamW + cosine, fp16, frozen BatchNorm, batch 8 as micro-batch x accumulation. Network training branches are behind
`XoFTR.set_supervised(True)` in `geoloc/verify/xoftr_net.py` (inference output unchanged, tests/test_xoftr.py).
`scripts/make_kaggle_kernel.py` generates the Kaggle kernel. Supervision checked on known-warp pairs: the pretrained network's
coarse matches hit the ground-truth cell pairs 86 % exactly (99 % within one cell), its fine matches have a median error of
0.17 px. Speed: 0.21 s per pair on an RTX 5050, about 0.25 s on a Kaggle T4 (micro-batch 4: 7.7 GiB).

## Pilot (1500 steps, effective batch 8, quick-validation = 200 `val` pairs, day and night, AUC@5px mean)

| step | lr 5e-5 (local RTX 5050) | lr 1e-5 (Kaggle T4) |
|---|---|---|
| 0 | 0.421 | 0.420 |
| 500 | 0.814 | 0.812 |
| 1000 | **0.820** | 0.815 |
| 1500 | 0.818 | 0.816 |

Overfit check (64 samples, 300 steps): loss 0.60 -> 0.11, AUC@5 on those samples 0.715 -> 0.886. The learning rate does not
matter here (within 0.005); lr 5e-5 is used for the main run (rule fixed before the pilot: the better quick-validation).
The curve is flat after about 500 steps, so the main run is one epoch (4,517 steps) instead of the planned three.

Full evaluation of the lr 5e-5 step-1000 checkpoint (`scripts/eval_synth_pairs.py --xoftr-weights`), AUC@5px:

| split, thermal | fine-tuned XoFTR | original XoFTR | MINIMA-LoFTR |
|---|---|---|---|
| val, day | **0.818** | 0.400 | 0.645 |
| val, night | **0.831** | 0.351 | 0.608 |
| report (visloc03), day | **0.820** | 0.662 | 0.715 |
| report (visloc03), night | **0.817** | 0.648 | 0.624 |

Real drone photos (`T2_drone`) stay the hardest: val 0.688 / 0.666 (MINIMA-LoFTR 0.506 / 0.444), report 0.351 / 0.342
(original 0.162 / 0.140). These are gains on the synthetic domain; the test is the pipeline on Thermal-UAV (not yet run).
