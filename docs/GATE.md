# Gate v0 and Coarse CropTTA

Question: how much of the gap between "answer everything" and the oracle can a confidence gate close
using only coarse-search signals (plus image statistics)? Measured on EXP-006's coarse top-1
(`thermal_dev_every3`, scoring sigma_v2). Branch `feat/gate-v0`; nothing changes by default, every
addition sits behind a config key or a `--stages` choice.

## What runs

`--stages coarse,confidence,decide` (v0) or `--stages coarse,croptta,confidence,decide` (v0 + CropTTA).
No verify stage: the answer is the coarse top-1. Labels = the sigma band of its error
(≤1σ +10, 1–2σ +6, 2–4σ +3, 4–8σ 0, >8σ −20). The gate predicts the band probabilities,
`E = Σ points·p`, and answers iff `E > decide.min_expected_score` (0). Out-of-fold by
`confidence.cv_group` (`region_group`, the areas); `confidence.extra_cv: [sub_flight]` adds a second
fold grouping. There is no deployed policy in these runs (`deployed_rule` = "none (coarse-only run)",
the deployed columns stay empty).

| stage | what | where | cached as |
|---|---|---|---|
| coarse | EXP-006's search (unchanged) | GPU | `coarse` |
| imgfeat | image statistics + valid query cells at r* | CPU | `imgfeat` (parent = coarse key) |
| croptta | Coarse CropTTA | GPU, one extra encoder pass at r* | `croptta` (parent = coarse key + `coarse.cropTTA`) |
| confidence, decide | the gate | CPU, seconds | not cached |

The coarse key ignores `coarse.cropTTA`, and the new code (`geoloc/coarse/croptta.py`,
`benchmarks/gate_stages.py`, `benchmarks/gate.py`) is outside the coarse code hash
(`benchmarks.cache.EXCLUDE`), so enabling the gate never recomputes the coarse search. (The cached
EXP-006 `thermal_dev_every3` coarse result was already stale before this branch: commit `1572358`,
scoring v2, edited `benchmarks/stages.py`, which is part of the hash. The first gate run recomputes it
once and EXP-008..013 then share it.)

## Features (`confidence.features` groups)

The pre-existing `coarse`, `verify`, `context` groups are untouched, so default behaviour is unchanged.
Gate groups:

- **`coarse_v0`**: s1, s2, ratio_s1_s2, diff_s1_s2, z, heat_mean, heat_std, spread_top_sigma
  (`spread_top_m / sigma_m`), rotation_sharpness, |best_rotation_deg|, n_peaks (log1p), allowed_km2,
  valid_cells (valid query cells at r*, from the `imgfeat` stage).
- **`image`**: texture_score, img_entropy, img_grad_energy, img_flat_frac (5×5 gray std < 2),
  img_sat_frac (gray ≤3 or ≥252), from the decoded 8-bit photo.
- **`croptta`**: crop_dmax_sigma, crop_dstd_sigma, crop_agree_frac, crop_s1_min, crop_margin_min,
  crop_rank_of_P0 (log1p), crop_votes_top1, n_crops_used.

No raw altitude. Day/night is a reporting group only. The user spec called the first group `coarse`;
it is `coarse_v0` here so the existing `coarse` group (used by the full pipeline) keeps its meaning.

## Coarse CropTTA (`geoloc/coarse/croptta.py`)

At the best rotation r* the valid-cell bounding box is cut into crops (`layouts`: `corners` 4,
`centre` 1, `halves` 4; each keeps `keep_frac` of the box). A crop's mask is box ∩ valid cells;
crops below `min_cells_frac`·|V| or `min_cells` valid cells are skipped. Crops stay in place on the
n×n canvas, so the canvas centre keeps its meaning (the image-centre ground point). Cell vectors:
`recenter: crop` starts from the pre-centring cells and subtracts the crop's own mean; `none` uses the
full photo's centred cells. All crops are correlated in one batch over the same window with the same
allowed-placement rule (`min_map_overlap` on the crop's own cells), NMS per crop.

Signals (sigma = this image's σ): `crop_d_sigma` = distance of each crop's top-1 from the full top-1;
`crop_dmax_sigma`, `crop_dstd_sigma` its max and std; `crop_agree_frac` share of crops within 1σ;
`crop_s1_min` / `crop_margin_min` score and margin of the weakest crop; `crop_rank_of_P0` worst rank
of the full top-1 in a crop's heat map; `crop_votes` (per full top-K peak, crops whose top-1 is within
1σ of it), `crop_votes_top1`; `n_crops_used`. The re-ranking check (report only) asks how often the
most-voted peak (ties → better coarse rank) is within 1σ / 8σ, against the coarse top-1.
Cost: `t_croptta_s` (extra encoder pass + crop correlation) is added to `t_e2e` and shown in the
latency module; the decode is shared with the coarse stage.

## TabPFN (evaluation only)

`confidence.model: tabpfn` swaps the gate's estimator for TabPFN-2.5, a pre-trained tabular transformer that is used
in-context (fitting only stores the training rows; every prediction attends to them). It is **not** a dependency of this
repo and **not for production**: the weights are under `tabpfn-2.5-license-v1.1`, which per the model card
(huggingface.co/Prior-Labs/tabpfn_2_5) means "cannot be used for any commercial or production purpose" (commercial use
needs Prior Labs' enterprise licence). So `ConfidenceModel.save` refuses to write it, building it warns, and the benchmark
preflight names the package if it is missing. Used in EXP-059 only. Install and weights: see the commands in
docs/experiments/EXP-059_t_pol_lg_uasthn_tabpfn.md. The licence of every other model used in the offline gate-model
comparison (scikit-learn GBM / logistic regression: BSD-3-Clause) is listed next to its results when that comparison is written up.

## Reports

Module `gate`: AUROC and Brier for "top-1 ≤1σ" and "top-1 >8σ", reliability tables, per-group
(day/night, area) metrics, other fold groupings, threshold sweep E > {−2, 0, 1, 2, 4}
(`decide.gate_sweep`), risk-coverage curve (figure `risk_coverage`), permutation importance on the
out-of-fold predictions. Module `croptta`: per-signal AUROC, right vs wrong medians, histogram of
`crop_dmax_sigma` (figure `crop_dmax_hist`), the re-ranking check. The `core` module gives the
accuracy score with its CI, final score, answer rate, wrong rate and the gap decomposition
(`loss_wrong + loss_missed = oracle − policy`; the residual is `−loss_partial`).
`compare_runs` adds the paired Δ accuracy score with a cluster bootstrap over `sub_flight`
(`delta_acc_score`, `_ci_low`, `_ci_high` in results_full.csv). Each run is represented by its gate
when it has one, else by answer-all, so EXP-008 is compared with EXP-006 as gate vs answer-all and
EXP-009 with EXP-008 as gate vs gate (`baseline_exp:` in their YAMLs). The readable table
(`benchmarks/results.csv`, [benchmarks/README.md](../benchmarks/README.md)) shows both. Notebook: `notebooks/08_gate_v0.ipynb`.

## Results

Gate score = max(total points, 0) / (10 N), out of fold by region group.

| exp | set | gate score | answer rate | note |
|---|---|---|---|---|
| EXP-006 | thermal_dev_every3 | 27.6 % (answer everything) | 100 % | the coarse top-1 with no gate |
| EXP-008 | thermal_dev_every3 | 61.1 % | 68.2 % | +33.6 points vs EXP-006 (paired CI +26.0 ... +41.6) |
| EXP-009 | thermal_dev_every3 | 63.2 % | 70.7 % | +2.1 points vs EXP-008 (CI +0.5 ... +3.6); +2 s per image |
| EXP-008 / EXP-009 | thermal_quick | 61.1 % / 62.2 % | 69.7 % / 70.0 % | EXP-009 vs EXP-008: +1.1 (CI -1.1 ... +3.2) |

On dev, EXP-008 rejects 878 of 2765 images: 595 would have been wrong, 273 would have earned points, 10 sit in the zero
band. Day 73.0 %, night 52.6 %. Fine matching adds the `verify_v0` group on top of EXP-009's features
([FINE.md](FINE.md)).

## Commands (GPU; not run by the assistant)

```bash
# 1. smoke on thermal_quick: v0, then CropTTA
uv run python scripts/benchmark.py --exp EXP-008 --set thermal_quick --stages coarse,confidence,decide --modules core,coarse,confidence,breakdowns,latency,gate
uv run python scripts/benchmark.py --exp EXP-009 --set thermal_quick --stages coarse,croptta,confidence,decide --modules core,coarse,confidence,breakdowns,latency,gate,croptta
# 2. the real set, both
uv run python scripts/benchmark.py --exp EXP-008 --set thermal_dev_every3 --stages coarse,confidence,decide --modules core,coarse,confidence,breakdowns,latency,gate
uv run python scripts/benchmark.py --exp EXP-009 --set thermal_dev_every3 --stages coarse,croptta,confidence,decide --modules core,coarse,confidence,breakdowns,latency,gate,croptta
# 3. paired comparison v0 vs v0+CropTTA
uv run python scripts/compare_runs.py EXP-008 EXP-009 --dataset thermal_uav --set thermal_dev_every3
```

Later variants (YAML + report stubs exist, not run): EXP-010 `recenter: none`, EXP-011 layouts
corners+centre+halves, EXP-012 `keep_frac 0.6`, EXP-013 `keep_frac 0.9`.

Fine matching on top of the gate (verification, re-ranking, refinement, the `verify_v0` features): [FINE.md](FINE.md), matchers: [MATCHERS.md](MATCHERS.md).
