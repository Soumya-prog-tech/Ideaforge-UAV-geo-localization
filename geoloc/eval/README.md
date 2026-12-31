# `geoloc/eval`: scoring, priors and checks

## Purpose

How good is an answer? This folder turns prediction CSVs into competition points and
grouped reports, computes Recall@K for candidate lists, and simulates the 5 km location
prior that neither dataset ships. It also holds the **dataset profiles** the benchmark runs on
(Thermal-UAV primary, UAV-VisLoc legacy), the **truth-rank diagnostics** of the coarse search,
the **failure diagnosis**, a **replay** of a benchmark run's coarse search for notebooks, and the
**alignment check** used to validate step 1. Nothing in the pipeline imports `eval` (except the
search's truth diagnostics, which only the benchmark calls); scripts and notebooks do.

## Inputs and outputs

| In | Out |
|---|---|
| predictions (`name, status, latitude, longitude, confidence`) + truth (`name, lat, lon` + group columns) | per-image rows with `error_m` (geodesic, m), `band`, `points`, `answered` |
| candidates (`name, rank, latitude, longitude, score`) | Recall@K table: rows K, columns `within_<d>m` |
| config `scoring` (bands, points), `altitude_bands`, `eval.group_by` | `outputs/eval/<run>/report.md, metrics.json, per_image.csv, cdf_*.png` |
| metadata table + seed + radius (+ the dataset profile's priors options) | `data/processed/priors_thermal_uav.parquet` / `priors_uav_visloc.parquet` (`prior_lat, prior_lon, prior_dist_m, search_area_km2, …`) |
| a coarse result + the truth | `gt_*` truth-rank columns (`gt_truth_z`, `gt_peak_rank`, `gt_hit_rank`, …) |
| normalised photo + `PreparedMap` | NCC peak and best shift (output pixels) |

## Files

| File | What it does |
|---|---|
| `score.py` | Geodesic error, score bands from the config in two modes (`metres`: the placeholder table; `sigma`: the official v2 bands in multiples of each image's sigma), per-image points, summary metrics, oracle / answer-everything references, Recall@K (overall and per group). |
| `report.py` | Grouped metrics (split, site, texture, AGL band, camera), markdown tables, error-CDF plots, `write_report`. |
| `priors.py` | Simulated priors: uniform **in area** over a 5 km disc, geodesic offset, effective search area on the map. Seeding `table` (UAV-VisLoc: one generator in filename order) or `name` (Thermal-UAV: per frame, `[seed, sha256(name)]`, independent of the table). |
| `datasets.py` | Dataset profiles: which meta table, priors, cameras, photo paths, map, sets, extra flags, breakdown / block columns, baseline experiment and reference data hash a run uses (`resolve_dataset`, `load_meta`, `image_path`, `map_name`, `sets`, …). No `dataset` key = UAV-VisLoc. |
| `benchmark.py` | `load_config(path, overrides, dataset)` (merge order default → profile overrides → experiment → `--override`), `select_set(meta, cfg, name, set_def, extra_flags)`, `data_hash`, `config_hash`, GPU monitor. |
| `diagnostics.py` | Truth diagnostics of a coarse result: score at the true placement, share of placements above it, and the truth rank among distinct places (blocked NMS, capped at `coarse.diag_max_peaks`). |
| `coarse_replay.py` | Load a benchmark run folder and replay chosen frames' coarse search with the run's own config (`Replay.frame(name, region=, overrides=)`), frame picking for notebooks 04 / 06. |
| `failure.py` | Failure diagnosis: query-collapse statistics, map rasters (texture, water proxy, no-data distance) aligned with the feature grid, window statistics, line spectra (stripes). |
| `alignment.py` | Step-1 check: score of the normalised photo vs the map within a shift window (`grad_mag` = gradient-magnitude NCC, the default; `orient2` = doubled-angle orientation, contrast-polarity free); heading sweep; the 5 UAV-VisLoc heading-convention variants. |
| `orientation.py` | The same check for any dataset: `check_orientation(meta, load_image, camera_for, map_for, ...)` over 8 variants (phi1 + 0/90/180/270°, ± left-right flip) and both scores, `summarise_orientation`, `heading_sweep_best`, `spread_rows`, per-modality blur (`alignment.blur_sigma_px`). Used by `scripts/check_normalisation.py` (5 variants) and `notebooks/02`. |

## Key functions

**`score.py`**
- `score_rows(pred, truth, scoring) -> DataFrame`: merges on `name`. Adds `pred_lat, pred_lon,
  error_m, answered, band, points`.
- `summarize(rows, scoring) -> dict`: `n, answered, answer_rate, total_score, mean_score,
  accuracy_answered, within_<edge>m, error_p50/75/90_m`.
- `points_for_error(error_m, scoring) -> (points, band_label)`; `band_labels(scoring)`.
- `geodesic_m(lat1, lon1, lat2, lon2) -> m` (WGS84; NaN where any input is NaN).
- `oracle_rows(rows, scoring)` (answer only when < 100 m), `answer_everything_rows(rows, scoring)`,
  `has_all_coordinates(rows)`.
- `recall_at_k(cands, truth, ks, ds) -> DataFrame`; `recall_by_group(cands, truth, ks, ds, col)`;
  `hit_within_sigma(cands, truth, ks, mults)` and `top_k_min_error_m(cands, truth, k)` (the sigma-unit versions).
- **Sigma scoring (`scoring.mode: sigma`, Thermal-UAV):** `sigma_m(altitude, f_px, scoring)` = sqrt(floor² + (gsd_mult x GSD)²),
  `gsd_m`, `focal_px`, `sigma_columns(df, cameras, scoring)` add `gsd_m`/`sigma_m` to a table; `error_units(err_m, sigma_m,
  scoring)` converts an error to the scoring's unit; `score_errors` gives band and points per image;
  `accuracy_score(points)` = total points / (max points x N), floored at 0, and `final_score` = 60 x that.
  Mode helpers: `scoring_mode`, `is_sigma`, `scoring_unit` (`m` | `sigma`), `scoring_tag` (`metres_v0` | `sigma_v2`),
  `band_edges`, `band_point_values`, `band_index`, `band_keys`, `no_match_points`; `require_metres` guards the
  UAV-VisLoc tools that only report metres.
- **Gate and fine-matching helpers:** `earns_points(error, scoring)` (the error is within the last positive band),
  `policy_points(answer, error, scoring)`, `band_counts(answer, error, scoring)`, `policy_metrics(...)` (answer rate, points,
  wrong answers) for a decision rule.

**`report.py`**
- `write_report(out_dir, rows, header, group_by, large_sites, scoring, recall=None)`
- `grouped_metrics(rows, group_by, large_sites, scoring)`, `reference_metrics(rows, scoring)`
- `agl_band(agl, bands) -> names` (half-open `[min_m, max_m)`), `large_map_sites(splits)`
- `md_table(...)`, `table_cols(scoring)`, `cdf_plot(...)`

**`priors.py`**
- `make_priors(meta, radius_m, seed, maps_root, mask_gsd_m, *, centre=("lat", "lon"),
  seeding="table", map_names=None) -> DataFrame`: one prior per image. `seeding="name"` seeds each
  frame from its name; `map_names` says which prepared map measures each frame's search area
  (default its site); `maps_root=None` gives positions only.
- `row_seeds(names, seed)`, `sample_offsets_by_name(names, radius_m, seed)`.
- `sample_offsets(n, radius_m, rng) -> (azimuth_deg, distance_m)` (distance = R·√u);
  `offset_points(lat, lon, az_deg, dist_m) -> (lat, lon)`.
- `disc_coverage(centres_en, cells_en, radius_m, cell_area_m2)`, `valid_cell_centres(site_map, gsd_m)`.

**`alignment.py`**
- `align_with_map(nv, prepared_map, margin_m) -> Alignment` (`map_rgb, map_valid, uav_grad,
  map_grad, ncc_map, margin_px, ncc, dx, dy`).
- `heading_sweep_curve(image, meta_row, camera_cfg, gsd_m, prepared_map, margin_m, offsets) -> list[dict]`
- `best_shift_ncc(...)`, `ncc_shift_map(...)`, `gradient_magnitude(img, blur_sigma_px=1.0)`,
  `inscribed_square(valid, centre_px)`. `CONVENTION_VARIANTS`: heading +180, −phi1, +90 and
  flipped variants, used for the convention test.

**`benchmark.py`** (besides `load_config`, `select_set`, `data_hash`, `config_hash`): `deep_merge(base, override)`,
`latency_stats(df, cols, warmup)` ({median, p90, mean, n} after a warm-up), `GpuMonitor`, `idle_gpu`, `environment()`,
`append_results(path, row)` (writes a row into `benchmarks/results_full.csv`, widening the header for new columns; the
readable `results.csv` is built from it by `benchmarks/summary.py`).

**`datasets.py`** (the profile accessors): `load_profile(name)`, `experiment_dataset(overrides)`, `apply_dataset(cfg, name)`,
`default_set`, `baseline_exp`, `reference_hash`, `owner_of_set`, `priors_options`, `breakdown_columns`, `block_column`.

**`diagnostics.py`**: `truth_rank(res, q, true_en, truth_score, ccfg)` (the `gt_*` columns) and `sweep_offsets(norm_dir)`.
**`coarse_replay.py`**: `load_run`, `latest_run`, `pick_frames`, `pick_centering_frames` (fixed frames for notebooks).

## How it's used

- `scripts/evaluate.py`: `score_rows`, `recall_at_k`, `write_report`, `agl_band`, `large_map_sites`.
- `scripts/make_priors.py [--dataset]`: `make_priors` with the profile's options.
  `scripts/baselines.py`: `offset_points`.
- `scripts/benchmark.py` / `benchmarks/`: `datasets`, `load_config`, `select_set`, `data_hash`,
  `truth_diagnostics`.
- `scripts/diagnose_{offset,decoys,stripes}.py` and notebook 05: `failure`; notebooks 04 / 06:
  `coarse_replay`.
- `scripts/run_coarse.py`: `geodesic_m`, `recall_at_k`, `recall_by_group`, `large_map_sites`.
- `scripts/check_normalisation.py` and app page 2: `align_with_map`, `heading_sweep_curve`,
  `CONVENTION_VARIANTS`. Page 4: `geodesic_m`.

Score a prediction file (as in `scripts/evaluate.py`; needs `scripts/baselines.py` output):

```python
import pandas as pd
import yaml
from geoloc.eval.score import score_rows, summarize
from geoloc.io.output import read_predictions

cfg = yaml.safe_load(open("configs/default.yaml"))
meta = pd.read_parquet("data/processed/uav_visloc_meta.parquet")
truth = meta[meta.split == "dev"].rename(columns={"filename": "name"})   # never tune on test
pred = read_predictions("outputs/baselines/truth_noise30.csv")   # truth + 30 m noise, all images
pred = pred[pred.name.isin(truth.name)]
rows = score_rows(pred, truth[["name", "lat", "lon", "site"]], cfg["scoring"])
print(summarize(rows, cfg["scoring"]))                            # mean_score close to +8
```

Command line: `uv run python scripts/evaluate.py --pred <predictions.csv> --candidates
<candidates.csv> --split dev` (add `--names-from-pred` for a subsample run).

## Conventions and gotchas

- **The scoring table lives in the config**, never in code: `configs/default.yaml` (metres, placeholder) and the Thermal-UAV
  profile (sigma bands: ≤1σ +10, 1–2σ +6, 2–4σ +3, 4–8σ 0, >8σ −20; no match 0).
- **Band edges, metres mode, are half-open:** 99.9 m → +8, exactly 100 m → +4, 500 m → −4. **In sigma mode they are closed on
  the upper side:** exactly 1σ is +10, exactly 8σ is 0, just above 8σ is −20.
- **Every points function takes the error in the scoring's unit** (metres, or multiples of sigma). Keep `err_m` for reports and
  `err_score` for points; do not mix them.
- **Recall@K and `accuracy_answered` are different things.** Recall uses every candidate;
  accuracy counts answered rows only. `mean_score` is per image, answered or not.
- Images without candidates count as misses in Recall@K (the denominator is the truth table).
- **Test-split guard:** `scripts/evaluate.py` refuses `--split test` without `--confirm-test`.
  Camera B images are excluded by `eval.exclude_flags`.
- **Priors are uniform in area** (distance = R·√u), so the mean distance is ⅔ R, not ½ R. Same
  seed and same table → identical priors; with `seeding="name"` a frame's prior does not depend
  on the rest of the table.
- **Read Thermal-UAV prior-disc results by `area_frac_bin`**: the small map clips the disc, which
  leaks the truth location; whole-map search is the unbiased reference.
- `meta.flags` is pandas' `DataFrame.flags`; always read the column as `meta["flags"]`.
- Alignment NCC is a **diagnostic**: ~0.12+ means aligned; wrong conventions give 0.06–0.09.
  Low-texture images can't be checked.

## Tests

```bash
uv run pytest tests/test_eval.py        # band edges, geodesic values, score_rows/summarize, Recall@K, AGL bands,
                                        # prior distribution and determinism, disc coverage, CSV validator
uv run pytest tests/test_normalize.py   # includes best_shift_ncc finding a known offset
uv run pytest tests/test_datasets.py tests/test_priors_seeding.py tests/test_coarse_region_rank.py \
    tests/test_failure.py                # profiles, priors seeding, truth rank, failure diagnosis
```

## Related docs

[docs/pipeline.md](../../docs/pipeline.md) (section 5, Evaluation) ·
[docs/COARSE_FAILURES.md](../../docs/COARSE_FAILURES.md) · top-level [README.md](../../README.md) · [geoloc/README.md](../README.md)
