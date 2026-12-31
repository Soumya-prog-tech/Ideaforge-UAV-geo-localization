# Averaged answer gate `gate_final_ens12`

The answer gate for P'(high) with W = w8B and MIND alpha 2.25 (`experiments/pprime_w8b_gate_ens12.yaml`), in place of gate2.
**No Pokhran frame was used to fit it.** Training rows come from d1 (real, Mumbai) and the synthetic sets dataset-3 and dataset-4.

## 1. What it is
- The shipped gate's recipe (`geoloc.confidence.model.ConfidenceModel`: scikit-learn `HistGradientBoostingClassifier`, depth 3,
  lr 0.05, 300 iterations, min 20 samples per leaf, L2 1.0, isotonic calibration over 3 folds; 5 classes = the official sigma bands),
  features `coarse_v0` + `verify_v0` (the same 26 as the shipped gate). Rule: answer iff E[points] > 0.
- **The mean of 12 fits** (`geoloc/confidence/ensemble.py`, `EnsembleConfidence`) over 12 orders of the same rows. One fit's result
  depends on the row order (the calibration folds follow it): 12 orders scored 82.8-84.2 % on the same dev run (std 0.41). The mean
  removes that noise. `scripts/fit_gate_ens.py` rebuilds it byte for byte (sha256 below) from the 9 runs of section 2.
- Files: `gate_final_ens12.joblib` (sha256 `8edb2d5fcc78...`), `.json` (features, training runs, versions), `.rows.csv` (the 6498
  training rows). Not in git (`*.joblib` is ignored): `s3://ifg-team-store-2026/models/gates/gate_final_ens12/` (team bucket).
  Loading needs `geoloc/confidence/ensemble.py`. Fitted with scikit-learn 1.7.2.

## 2. Training data (9 bench runs, P'(high) settings + w8B + MIND 2.25, `experiments/gate_data/`)
| run | data | frames |
|---|---|---|
| `data_pp_d1` | ideaForge d1, real thermal, fake 5 km prior (`scripts/make_kit_fake_prior.py`) | 500 |
| `data_pp_syn4_p0..p3` | `benzene-ir/ideaforge-pokhran-generated-dataset-4`, 4000 frames in 4 shards (`scripts/make_syn_kit.py`) | 4000 |
| `data_pp_syn3_p0..p3` | `benzene-ir/ideaforge-pokhran-generated-dataset-3`, 2000 of 4000 in 4 shards | 2000 |
6498 rows (frames with a verified position). The synthetic sets borrow donor style and altitude/attitude from real Pokhran frames
(accepted by the team on 2026-11-27); no true position of a real frame is used anywhere.

## 3. Models folder (`data/models_w8b_ens12`)
P'(high)'s folder (`scripts/pprime_models.py`, `data/models_ncf_gates_t8k`) with two swaps:
```
mkdir -p data/models_w8b_ens12/query_transform
for f in data/models_ncf_gates_t8k/*; do b=$(basename $f); [ "$b" = query_transform ] || [ "$b" = gate.joblib ] || [ "$b" = gate.json ] || ln -s ../models_ncf_gates_t8k/$b data/models_w8b_ens12/$b; done
git show origin/nano-t8k-best:nano_t8k/models_w8B/query_transform/all.npz > data/models_w8b_ens12/query_transform/all.npz   # w8B, sha256 0c19ec6b...
aws s3 cp s3://ifg-team-store-2026/models/gates/gate_final_ens12/gate_final_ens12.joblib data/models_w8b_ens12/gate.joblib
aws s3 cp s3://ifg-team-store-2026/models/gates/gate_final_ens12/gate_final_ens12.json data/models_w8b_ens12/gate.json
uv run bench run experiments/pprime_w8b_gate_ens12.yaml --check
```

## 4. Results (replays on our Pokhran dev split, 378 of the 500 frames; label: fitted on evaluation frames)
The dev split is a 75 / 25 split of the 500 high-altitude frames by 1 km cells (the other 122 frames are held out and were not used).
"Fitted on evaluation frames" because P'(high) itself carries settings chosen on Pokhran frames; the gate does not.
Replays: the gate is the last stage, so replaying it on a run's logged signals gives that run's exact score with this gate.

| on run `pp_d_w8b_mind225` (P'(high) + w8B + MIND 2.25) | score | wrong | answered |
|---|---|---|---|
| gate2 (live in the run) | 82.9 % (49.71 / 60) | 0 | 93.9 % |
| shipped Thermal-UAV gate | 77.1 % | 0 | 87.6 % |
| **gate_final_ens12** | **83.6 % (50.17 / 60)** | 2 | 97.6 % |
| single fits (12 row orders) | 83.45 % +- 0.41 (82.8-84.2) | 1-2 | |
| perfect gate on the same positions | 85.4 % | 0 | |

By band (score %): < 500 m 83.7 (perfect gate 83.9); 500-1200 m 86.7 (89.0); 1200-2000 m 86.0 (86.0); >= 2000 m 63.3 (74.3; gate2 68.0,
30 frames, one frame = 3.3 points). Below 2000 m the gate is within 0-2.3 points of the perfect gate; >= 2000 m is its weak band.

## 5. Tried and not kept
- Metadata (altitude, tilt, |roll|, |pitch|) and PnP (attitude / height change, reprojection error, anchor distance, inlier spread)
  as extra features: no gain on the dev split (-0.4 to -0.6, CIs include 0). Out of fold on the fit rows the PnP features improve the
  log loss (0.252 -> 0.164) but not the separation of wrong answers (AUC 0.992 either way): they mostly tell +10 from +6 answers,
  which the answer decision does not need. Most are predicted by the coarse + verify features (out-of-fold R2 0.4-0.97).
- d1 rows weighted x3 / x10, a threshold on E chosen on d1 out of fold, per-altitude thresholds: no gain.

## 6. Open
- No live bench run with this gate yet (`experiments/planned.txt`): the numbers above are replays.
- >= 2000 m: below gate2; a threshold for that band chosen on synthetic data is the obvious next try.
- d1 check of the whole build.
