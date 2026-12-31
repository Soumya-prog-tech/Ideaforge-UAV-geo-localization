# Renames

The record of names retired by a rename, so that old run folders, Hugging Face uploads, branches and notebook outputs can still be
found. No other tracked file may contain an old name: `bench/sharing/old_names.py` (run by `bench.sharing.ci_check` in CI and by
`tests/test_no_old_names.py`) fails on any hit. The exceptions are this file, `geoloc/eval/renamed_columns.py` (the load-time column
names of old run tables) and the pattern file itself.

## photo view -> render match (2026-11-30)

The verify path that draws the map in the photo's own camera view and matches the photo against that rendering was called
"photo view" (abbreviated `pv`). It is now **render match**: config `verify.render_match`, module `geoloc/verify/render_match.py`,
prefix `render_match_`. (`rmatch` was not used because it already occurs in 14 unrelated files.) The behaviour is unchanged: the 20-frame
smoke of `pprime_clean_w1x_v7` gives identical answers before and after (see the PR).

### Code, config and signals

| old | new |
|---|---|
| config `verify.photo_view` (`mode`, `min_agl_m`, `max_pad_px`, `gsd`, ...) | `verify.render_match` (same keys) |
| module `geoloc/verify/photo_view.py` | `geoloc/verify/render_match.py` |
| `check_candidate_pv`, `_apply_pnp_pv` | `check_candidate_render_match`, `_apply_pnp_render_match` |
| `CandidateCheck.view` value `"photo"` | `"render_match"` (`"canvas"` unchanged) |
| locals `pv_mode`, `pv_ran` (verify.py) | `render_match_mode`, `render_match_ran` |
| test module alias `PV` | `RM` |
| budget stages `pv_map_read`, `pv_remap`, `pv_render`, `pv_match` | `render_match_map_read`, `render_match_remap`, `render_match_render`, `render_match_match` |
| signal `v_photo_view` / `sig_v_photo_view` | `v_render_match` / `sig_v_render_match` |
| signal `v_pv_mode` / `sig_v_pv_mode` | `v_render_match_mode` / `sig_v_render_match_mode` |
| signal `v_pv_ran` / `sig_v_pv_ran` | `v_render_match_ran` / `sig_v_render_match_ran` |
| prose "photo view", "Photo view", "photo-view" | "render match", "Render match", "render-match" |

Old run tables (`outputs/runs/<run_id>/per_image.parquet`, their Hugging Face copies) keep the old column names. The analysis scripts
that read these columns load tables through `geoloc.eval.renamed_columns.upgrade`, which renames the three signals (with and without
`sig_`).

**Gates.** No gate reads any renamed column. Checked on 2026-11-30: the base gate (26 features), gate2 (44), the 50-feature V7 and the
timing-free V7 (49): no feature name contains `pv` or `photo`, and neither do the strings inside the base gate's and gate2's pickles.
`tests/test_no_old_names.py` replays both V7 files on run 37a0eb, which was written under the old names. The tables as written and
as renamed give identical decisions: 4537 points, 489 answered, 0 wrong (n = 500).

### Files

| old | new |
|---|---|
| `geoloc/verify/photo_view.py` | `geoloc/verify/render_match.py` |
| `docs/PHOTO_VIEW.md` | `docs/RENDER_MATCH.md` |
| `tests/test_photo_view.py`, `tests/test_photo_view_chain.py`, `tests/test_pv_pair_report.py` | `tests/test_render_match.py`, `tests/test_render_match_chain.py`, `tests/test_render_match_pair_report.py` |
| `scripts/pv_compare.py`, `scripts/pv_report.py` | `scripts/render_match_compare.py`, `scripts/render_match_report.py` |
| `scripts/analysis/pv_pair_report.py` | `scripts/analysis/render_match_pair_report.py` |
| `notebooks/kaggle/pprime_pv_pair.ipynb` | `notebooks/kaggle/pprime_render_match_pair.ipynb` |
| `configs/splits_high_altitude_pv.csv` | `configs/splits_high_altitude_render_match.csv` |

Names produced by these scripts:

| old | new |
|---|---|
| compare variants `pv_replace`, `pv_fallback`, `pv_best`, `pv_replace_800` | `render_match_replace`, `render_match_fallback`, `render_match_best`, `render_match_replace_800` |
| compare usage example `outputs/pv_compare/<name>` | `outputs/render_match_compare/<name>` |
| pair-report sets `pv_dev`, `pv_test` and file `pair_pv_test.csv` | `render_match_dev`, `render_match_test`, `pair_render_match_test.csv` |
| pair-report usage examples `--out outputs/pv_pair`, `--split pv_split.csv` | `outputs/render_match_pair`, `render_match_split.csv` |
| Kaggle results zip `pprime_pv_pair_results.zip` | `pprime_render_match_pair_results.zip` |
| Kaggle code dataset zip `interiit15.0_pprime_pv-best_<commit>.zip` | `interiit15.0_pprime_render_match_best_<commit>.zip` |

### Experiments and result rows

| old | new |
|---|---|
| `experiments/pprime_nopv_high.yaml` (name `pprime_nopv_high`; planned, never run) | `experiments/pprime_no_render_match_high.yaml` (`pprime_no_render_match_high`) |
| `experiments/pprime_f985_pvbest_high.yaml` (`pprime_f985_pvbest_high`; planned) | `experiments/pprime_f985_render_match_best_high.yaml` (`pprime_f985_render_match_best_high`) |
| `experiments/pprime_pvgsd_high.yaml` (`pprime_pvgsd_high`) | `experiments/pprime_render_match_gsd_high.yaml` (`pprime_render_match_gsd_high`) |
| row `results/runs/20261128-1611-soumya_jhunjhunwala-pprime_pvgsd_high-746485.csv` | `results/runs/20261128-1611-soumya_jhunjhunwala-pprime_render_match_gsd_high-746485.csv` |

In the migrated row, only `run_id` and `experiment` changed. The other columns are as measured, including `config_hash` and
`git_commit`, which describe the run as it ran under the old key `verify.photo_view`. Resolving the renamed experiment today gives a
different `config_hash`, because the key name is part of the hashed config.

The run folder **keeps its old name**: on Hugging Face it is `MAOW-ir/Experiments/runs/20261128-1611-soumya_jhunjhunwala-pprime_pvgsd_high-746485`,
and locally it is `outputs/runs/` under the same name. Use the old run_id to download it (`bench sync` / `hub.download_run`). Every other
row was already free of old names.

### External names (not renamed: they live outside this repository)

| name | what |
|---|---|
| `origin/Photoview`, `origin/Photoview-Anant` | the original render-match branches (PR #39, Anant's laptop runs) |
| `origin/pprime/pv-best`, `origin/pprime/n104-pvgsd` | the branches of the `pv-best` Kaggle pair and of `pprime_pvgsd_high` |
| `Photoview Code/photo-view-testing.ipynb` | PR #39's testing notebook (its dev / test split = `configs/splits_high_altitude_render_match.csv`) |

The Kaggle pair notebook used to clone `pprime/pv-best`. It now clones `main`, where both of its experiments exist under their new names.
