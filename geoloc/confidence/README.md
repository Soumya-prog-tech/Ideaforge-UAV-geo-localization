# `geoloc/confidence`: how likely is the answer right? (step 5)

## Purpose

With a −4 penalty for a wrong answer, knowing when **not** to answer is worth as much as the
matcher. Step 5 turns everything we know about one image into calibrated probabilities of each
scoring band (the placeholder metre bands, or the sigma bands of the official scoring: ≤1σ, 1–2σ, 2–4σ, 4–8σ, >8σ),
which step 6 turns into an expected score. Design: [docs/pipeline.md](../../docs/pipeline.md#step-5--confidence).

## Inputs and outputs

| In | Out |
|---|---|
| per-image signals: coarse (`s1`, `z`, spread, …), verification (`v_*`), context (`agl`, `texture_score`, `query_cells`, `cell_m`) | feature table `X` (`feature_frame`) |
| `X`, error band labels from the truth (training only) | `ConfidenceModel`: `predict_proba(X)` → `(N, n_bands)`, rows sum to 1, columns follow `scoring.bins` + beyond |

## Files

| File | What it does |
|---|---|
| `features.py` | `GROUPS` of signal names (`coarse`, `verify`, `context` for UAV-VisLoc; thermal gate groups `coarse_v0`, `image`, `croptta`, `verify_v0`, see [docs/GATE.md](../../docs/GATE.md) and [docs/FINE.md](../../docs/FINE.md)); `DERIVED` columns such as `spread_top_sigma`; `feature_frame(signals, groups)` (log of counts, absolute angles, NaN kept); `error_bands(error_m, scoring)` labels; `band_points(scoring)`. |
| `model.py` | `ConfidenceModel` (fit / predict_proba / save / load), `cross_val_proba` (leave-one-group-out), `calibration_metrics` (log loss, Brier and AUC of P(positive), reliability table). |

## Model

- `gbm` (default): scikit-learn `HistGradientBoostingClassifier`, LightGBM-style trees that
  handle missing values natively.
- `logreg` (fallback): median imputation with missing indicators, standardisation,
  multinomial logistic regression.
- Both are wrapped in `CalibratedClassifierCV` (`isotonic` by default). If a band has too few
  images, the folds are reduced, or calibration is skipped below 2 per band. Bands never seen in
  training get probability 0. All-NaN feature columns are left out.
- **Honest numbers:** `cross_val_proba` predicts every region group with a model trained on the
  others (config `cv_group: region_group`), so evaluation and step-6 tuning never use a model that
  saw that area.
- Not built yet: per-group (EO/IR × altitude band) calibration. UAV-VisLoc is EO-only, and
  nearly all of it is below 850 m.

## Running it

```bash
uv run python scripts/train_confidence.py --verify-run outputs/verify/dev_every3_superpoint_lightglue
```

Writes `outputs/confidence/<run>/model.pkl` (fitted on all dev images; point
`confidence.model_path` at it), `oof.csv` (out-of-fold probabilities, the input of step 6) and
`report.md`.
