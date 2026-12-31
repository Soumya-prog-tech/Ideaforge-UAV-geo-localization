# bench/: the benchmark of the shipped serve path

One command runs the pipeline exactly as `code/run serve` does on a set of frames, scores the answers with the official sigma rule and writes
one results row. Code: `bench/`. Environment: the project's `.venv` (Python 3.10, the team image's stack: the shipped gate needs
scikit-learn 1.7.2 and the serve path TensorRT 10.3).

> The previous benchmark (`scripts/benchmark.py`, `benchmarks/`, numbered experiments `EXP-nnn`, `benchmarks/results_full.csv`) was removed in the
> benchmark refactor. Everything it held, with its experiment notes, is in git history under the tag `pre-bench-refactor`. The reasons
> behind the shipped configuration are kept in [design/serve_choices.md](design/serve_choices.md).

Code: `bench/core/` (define, run, look up and list runs), `bench/metrics/` (scoring, the per-frame table, the 52 columns and the row), `bench/analysis/`
(the maths behind the app's pages), `bench/sharing/` (Hugging Face bundles, the CI check), `bench/ui/` (the app: rendering only). One line per module:
section 11; file map: `bench/__init__.py`.

## Team workflow
1. Write an experiment file: copy `experiments/final.yaml`, give it a unique `name` and put the changed keys under `changes:`.
2. `uv run bench run experiments/<name>.yaml --check`: files, models, preprocess, every `changes:` key in `configs/serve/r3.yaml`, a unique name, HF login (a warning only).
3. `uv run bench run experiments/<name>.yaml --frames dev` (`--smoke` first if you want 20 frames). The row goes to `results/runs/<run_id>.csv`, the bundle to Hugging Face.
4. Commit the experiment file and its row (`git add experiments/<name>.yaml results/runs/<run_id>.csv`); never edit a row by hand.
5. Open a PR. The `bench-check` Action checks every row (52 columns, valid values, its `git_commit` exists), unique names, and a non-smoke row per experiment file.
Everyone's rows: `uv run bench table` builds `results/all.csv` (git-ignored) and prints the rows sorted by score; `uv run bench ui` opens the app to explore them (section 8). A run whose upload failed is `unsynced`: `uv run bench sync`.

```bash
uv run bench run experiments/final.yaml --frames dev --smoke     # the first 20 dev frames, row marked smoke=yes
uv run bench run experiments/final.yaml --frames all             # all 500 ideaforge d1 frames
uv run bench run experiments/final.yaml --frames holdout --confirm-holdout
uv run bench run experiments/final.yaml --check                  # only the pre-flight checks
uv run bench table [--open]                                      # rows by accuracy in the terminal + results/all.csv (--open: the leaderboard)
uv run bench ui                                                  # the app: the leaderboard
uv run bench ui dd6fc0                                           # the run page: where a run lost points
uv run bench ui dd6fc0 --frame NAME                              # one frame's page
uv run bench ui final --vs dd6fc0                                # the compare page: two runs on the same frames (A = final, B = dd6fc0)
uv run bench ui --page trends                                    # any page: leaderboard | trends | run | frame | compare
uv run bench sync                                                # upload the bundles of unsynced runs
uv run bench config experiments/<name>.yaml [--out FILE]         # the resolved serve config a run uses (input of a dataset's preprocess)
```

## 1. What a run does
1. Loads `experiments/<name>.yaml` and the dataset file it names, and resolves the config: `configs/serve/r3.yaml` with the experiment's `changes`.
2. Starts the serve path once with `geoloc.serve.server.startup` (engines, encoder, matcher, gate, Locator, warm-up), given that config.
3. Feeds the frames to `geoloc.serve.server.serve_loop` as CSV rows without the `*_gtruth` columns (what the kit harness sends), in `metadata.csv` order, with
   the serve deadlines (soft and hard 29 s: the kit's 30 s limit). The position of a declined frame is kept for the table.
4. Scores every answer with the official sigma rule, builds the per-frame table and the row, and writes the outputs (section 4).
5. Uploads the run's bundle to Hugging Face (section 7); a failed upload does not fail the run.
`--check` and the start of every run first verify the experiment (section 2 and `bench/core/check.py`). If start-up fails, no row is written. If a frame raises, the serve loop answers `no_match` for it, exactly as in the competition, and the run goes on.

## 2. Experiment and dataset files
**Experiment** (`experiments/<name>.yaml`): exactly the fields `name`, `owner`, `dataset`, `frames` (`dev` | `holdout` | `all`) and `changes`, a mapping of
dotted keys applied on top of `configs/serve/r3.yaml` (for example `verify.early_exit_inliers: 30`). A key must exist in `r3.yaml` and keep its type
and, for enumerations, a valid value (`geoloc.eval.overrides.apply_changes`). `experiments/final.yaml` has `changes: {}`: the shipped pipeline.

**Dataset** (`configs/datasets/<name>.yaml`): the kit-format folder (`images/` + `metadata.csv` with `lat_gtruth`, `lon_gtruth`), the preprocess output, the
`models/` folder, the frame sets (taken from the split table, kept in `metadata.csv` order), `altitude_bands_m` and `truth_candidate_sigma`.
`ideaforge_d1` is the one in use: 500 frames, `dev` 377, `holdout` 123 (needs `--confirm-holdout`: no choice may be made from its result), `all` 500.

## 3. Scoring (`bench/metrics/score.py`, on `geoloc.eval.score`)
sigma = sqrt(8^2 + (3 GSD)^2) m, with GSD = max(alt, 100) / f and f = (cam_fx + cam_fy) / 2. Points: +10 up to 1 sigma, +6 up to 2, +3 up to 4,
0 up to 8, -20 beyond, 0 for no match. An error exactly on an edge takes the better band. accuracy = total points / (10 N), floored at 0.
The rule is fixed in the code: an experiment cannot change the scoring. It reproduces the kit's `score.json` of the mid-term evidence run exactly
(4160 points, the same points on every frame).

## 4. Outputs
`outputs/runs/<run_id>/` (git-ignored): `config.yaml` (the resolved serve config), `per_image.parquet` (one row per frame: the answer, error, band, points, the
DINOv2 candidates, the order after the CFOG re-rank and every verify check with its inliers, as JSON, and since phase 4 the gate's input signals as `sig_*` columns, NaN for frames that never reached the gate), `row.csv`, `run.log` (the serve log),
`changes.diff` (`git diff HEAD`, only when `uncommitted_changes` is yes) and `unsynced` (an empty marker while the bundle is not on Hugging Face).
Since the bench ui change, `per_image.parquet` also has stage seconds per frame (`t_decode`, `t_coarse` without CFOG, `t_cfog`, `t_verify`, `t_gate`, from the
serve trace; the answers do not change); for older runs the app reads them from the `STAGES` lines of `run.log`. The app's GPU replays of one frame are
cached under `frames/<frame>/` of the run folder.
`results/runs/<run_id>.csv` (committed): a copy of the row. `run_id` = `<YYYYMMDD-HHMM>-<owner>-<experiment>-<6 hex>`, owner = `git config user.name`
(lowercase, `_` for anything that is not a letter or digit).

**Results root (git worktrees).** Both folders sit under the results root (`bench/core/paths.py`): the environment variable `BENCH_RESULTS_ROOT`,
else `bench.results_root` in `configs/bench.yaml`, else (`null`, the default) the **main worktree** of the repository. A run made in any
`git worktree add` folder therefore writes its row and bundle into the main folder, where `bench ui` and `bench table` see every run; commit
rows from there. In a plain clone the main worktree is the clone itself. `bench.sharing.ci_check` still checks the rows committed in its own checkout.

## 5. The row: 52 columns
A **truth candidate** is the highest-ranked candidate whose coarse centre is within `truth_candidate_sigma` (8) sigma of the truth. Percentages are %
of all frames of the run, except the `verify_*` columns, which use the frames where verify tried the truth candidate. Scores are fractions
(points / (10 x frames)). An empty cell means not defined for the run (for example `score_high` with no frame at or above 1000 m).

| column | definition |
|---|---|
| `run_id` | <YYYYMMDD-HHMM>-<owner>-<experiment>-<6 hex> (bench/core/ids.py) |
| `experiment` | the experiment's name |
| `owner` | who ran it: git config user.name |
| `date` | start of the run, local time (YYYY-MM-DDTHH:MM) |
| `git_commit` | short hash of HEAD |
| `uncommitted_changes` | yes when tracked files differed from HEAD |
| `config_hash` | hash of the resolved serve config (configs/serve/r3.yaml + changes; config.yaml of the run) |
| `dataset` | the dataset file's name (configs/datasets/<dataset>.yaml) |
| `frames_set` | dev | holdout | all |
| `frames` | number of frames run |
| `gpu` | GPU name |
| `smoke` | yes for a --smoke run (the first 20 frames of the set) |
| `accuracy_score` | total points / (10 x frames), the official score (floored at 0) |
| `final_score_60` | 60 x accuracy_score |
| `total_points` | sum of the points of all frames |
| `score_if_all_answered` | accuracy if every frame with a position (declined ones too) had been answered |
| `score_perfect_rejection` | accuracy if exactly the frames that earn points (within 4 sigma) had been answered |
| `answered_pct` | % of frames answered (match) |
| `declined` | number of frames answered no_match |
| `points_per_answer` | total points / answered frames |
| `wrong_answers` | answered frames beyond 8 sigma (-20 each) |
| `within_1sigma_pct` | % of frames answered within 1 sigma (+10) |
| `sigma_1_to_2_pct` | % of frames answered within (1, 2] sigma (+6) |
| `sigma_2_to_4_pct` | % of frames answered within (2, 4] sigma (+3) |
| `sigma_4_to_8_pct` | % of frames answered within (4, 8] sigma (0) |
| `score_low` | accuracy on the frames below the first altitude edge (alt < 300 m) |
| `answered_low_pct` | % of those frames answered |
| `score_mid` | accuracy on the frames between the altitude edges (300 m <= alt < 1000 m) |
| `answered_mid_pct` | % of those frames answered |
| `score_high` | accuracy on the frames at or above the last altitude edge (alt >= 1000 m) |
| `answered_high_pct` | % of those frames answered |
| `coarse_truth_rank_median` | median rank of the truth candidate in the DINOv2 list (frames whose list has one) |
| `coarse_top1_pct` | % of frames whose DINOv2 top-1 is the truth candidate |
| `coarse_top10_pct` | % of frames with the truth candidate in the DINOv2 top 10 |
| `coarse_top50_pct` | % of frames with the truth candidate in the DINOv2 top 50 |
| `cfog_top1_pct` | % of frames whose top-1 after the CFOG rerank is the truth candidate |
| `cfog_top10_pct` | % of frames with the truth candidate in the top 10 after the CFOG rerank (the list verify gets) |
| `verify_truth_inliers_median` | median inliers of the truth candidate (frames where verify tried the truth candidate) |
| `verify_best_wrong_inliers_median` | median, over the frames where verify tried the truth candidate and a candidate beyond 8 sigma, of that wrong candidate's most inliers (empty when no frame has one) |
| `verify_max_inliers_median` | median of the most inliers among the tried candidates (frames where verify tried the truth candidate) |
| `verify_max_is_truth_pct` | % of the frames where verify tried the truth candidate whose most-inlier candidate is the truth (within 8 sigma) |
| `verify_max_rank_median` | median rank (in the list verify gets) of the most-inlier candidate (frames where verify tried the truth candidate) |
| `verify_candidates_tried_mean` | mean number of candidates verify tried, over the frames where it tried the truth candidate (not all frames) |
| `early_exit_pct` | % of frames where verify stopped early (a candidate reached verify.early_exit_inliers) |
| `gate_auc` | AUC of the gate confidence for 'earns points' (within 4 sigma), frames with a confidence |
| `declined_would_score` | number of declined frames whose position is within 4 sigma |
| `median_s` | median seconds per frame |
| `p90_s` | 90th percentile of the seconds per frame |
| `max_s` | slowest frame, seconds |
| `over_30s` | number of frames that took more than 30 s |
| `total_s` | sum of the seconds per frame |
| `peak_gpu_mem_mb` | peak GPU memory of the run's process, MiB |

## 6. Reading a row
- Compare rows only on the same dataset and frame set (`dataset`, `frames_set`, `frames`) and check `smoke`, `git_commit`, `uncommitted_changes` and
  `config_hash` (two runs with equal hashes ran the same config).
- `score_if_all_answered` against `accuracy_score` shows what the gate costs or gains; `score_perfect_rejection` is the upper bound for any gate.
- `coarse_top10_pct` and `cfog_top10_pct` are the ceiling of the search that verify can reach; the `verify_*` columns say how well the inlier count
  separates the truth candidate from the wrong ones.
- Times are for the machine in `gpu` (a laptop GPU is not the Jetson Orin NX); `over_30s` counts frames over the competition limit.
- Frames and their metrics are written for every run, so a question about one frame is answered from `per_image.parquet`.

## 7. Sharing runs
**Rows** are the team's table: `results/runs/<run_id>.csv` is committed with the experiment file, and `bench table` collects all of them into
`results/all.csv`. Two runs on different branches add different files, so their PRs never conflict.
**Bundles** (`config.yaml`, `per_image.parquet`, `run.log`, `changes.diff`) go to `runs/<run_id>/` of the private Hugging Face dataset repo, one commit
per run, right after the run (`bench/sharing/hub.py`). The repo id is `bench.hf_repo` in `configs/bench.yaml` (`MAOW-ir/Experiments`), or the environment variable
`BENCH_HF_REPO`. If the upload fails (no network, no login, no write access) the run stays valid, `outputs/runs/<run_id>/unsynced` remains and `bench sync`
uploads it later.
**CI** (`.github/workflows/bench-check.yml`, `python -m bench.sharing.ci_check`, no GPU and no token): every `results/runs/*.csv` has the 52 columns in order and
valid values, a name equal to its `run_id`, and a `git_commit` that exists in the repository; experiment names are unique; every `experiments/*.yaml` has
at least one non-smoke row. Push the commit a row names before the PR (a rebased or squashed commit disappears from the history and fails the check).

## 8. Reports: the bench ui app
`uv run bench ui [REF] [--frame NAME] [--vs REF2] [--page P]` starts a local Streamlit app (`bench/ui/`, the `ui` dependency group: streamlit, plotly,
argcomplete) on localhost:8501 (`BENCH_UI_PORT`) and opens the browser at a page: no REF the leaderboard, REF its run page, with `--frame` that frame's
page, with `--vs` the compare page (A = REF, B = REF2); `--page` picks another. A second command reuses the running app (`--no-browser`: only start it,
or print the address). Nothing is uploaded: rows come from `results/runs/`, bundles from `outputs/runs/` (missing
ones are downloaded from Hugging Face), pictures from this machine's `data/` and preprocess map. Where a number is not available the page shows "—" or one
line saying why; nothing is estimated. Scores show 3 decimals. The app opens in light mode (`.streamlit/config.toml`, like `docs/ui_mockups/`); ⋮ →
Settings switches to dark (remembered per browser).
- **Leaderboard** (`bench table --open`): one row per experiment (its latest), best first, Δ against the baseline (sidebar; default the latest `final`),
  column groups, each experiment's score as a dot with its 95 % bootstrap interval. Tick one row for its run page, two to compare them.
- **Trends** (`bench ui --page trends`): points lost per experiment by cause, score against seconds per frame (best-for-the-time runs in blue), best score so far,
  funnel per experiment (the stage that moved most against the baseline highlighted; "Most inliers = truth" there is the row's
  `verify_max_is_truth_pct`, % of the frames where verify tried the truth), score per altitude band on a fixed 0.5-1.0 colour scale.
- **Run** (`bench ui RUN`): score cards, where the points went (every frame gets one cause, below), funnel (% of all frames), sigma bands, the
  coarse search (truth's rank bins, best-minus-second score by outcome), verify (truth inliers against the best wrong candidate's), altitude bins, the
  gate (score against share answered, with how many frames had no position at all and why; confidence histogram with the cut-off where
  expected points = 0, reliability, AUC, and a what-if that starts from the gate's own decisions (Δ = 0) and then takes another cut-off and / or
  an inliers rule that only adds answers: measured on the same frames, a direction, not a result), error offsets (east / north error, mean
  offset, 1σ circles, and the mean offset with its spread per altitude band, map patch and heading sector), outcome against camera tilt and
  heading, outcomes along the flight (in capture order when a metadata column, the file names or EXIF give a time, else groups of nearby frames
  along a nearest-neighbour path; not drawn when the median group has fewer than 10 frames), failure thumbnails per cause, failures on the map,
  time per frame and per stage, and the frame table. Opening a run sets the dataset and frame set filters to its own; the baseline is the
  latest `final` on that dataset, else its best run (the sidebar says so). Clicking a cause, a band, a dot or a thumbnail filters the page or opens the frame. The gate confidence is P(not wrong) =
  P(error ≤ 8σ); P(earns points) = P(error ≤ 4σ) is the smaller number shown next to it on the frame page.
- **Frame** (`bench ui RUN --frame NAME`): the list starts with the failures (ties by confidence, each entry in its cause's colour); the stages for
  this frame with the one where it was lost; the overlay (the warped frame over the map at our position or the truth, blended or as a checkerboard, with
  its footprint); the raw and normalised frame, the map around the truth with the candidates, the candidate table (with each candidate's CFOG score for
  runs made since bench ui), the gate signals against the scored frames. "Compute the heat map" and "Re-run verify" replay the frame on
  the local GPU (`python -m bench.core.replay`, about a minute; cached). ← → step through frames.
- **Compare** (`bench ui A --vs B`): B defaults to the newest other run on A's frames ("nothing to compare yet" when there is none); refuses runs on
  different frame sets ("different frame sets"), warns about a different GPU or dataset; then a verdict
  from the paired bootstrap (1000 resamples, seed 0), side-by-side metrics with intervals, the outcome flip grid, how the score moved (the Δ points
  of each kind of flip), per-frame changes,
  altitude bands, the funnel, and the config / code differences.

**Causes** (`bench/analysis/causes.py`), the first rule that matches: over 30 s; answered beyond 8σ "Wrong answer"; answered 1-8σ "Imprecise"; answered within
1σ "Right"; declined with its position within 4σ "Declined, would score"; else declined, by the first failing step: truth not in the coarse top 50 "Coarse
miss", not in the CFOG top 10 "Lost by CFOG", most inliers not on the truth "Verify picked wrong", else "Declined, other". Lost points per frame are
10 − points, so the causes add up to 10 × frames − total points.

**Run references** (`bench/core/refs.py`), anywhere a command takes a run: a full run id, its 6-hex suffix (`dd6fc0`, 3-5 characters if unique), an
experiment name (its latest non-smoke run), `final~1` (the one before), `latest` (your newest run), `#3` (row 3 of `bench table`). An ambiguous reference
lists the matches and asks. Tab completion: `eval "$(register-python-argcomplete bench)"` in a shell with the venv active (add it to `~/.bashrc`).
`bench table [--dataset D] [--frames F] [--owner O] [--all]` prints the rows (drafts and smoke runs hidden unless `--all`) and rebuilds `results/all.csv`.

## 9. One-time Hugging Face setup
1. Ask for access to the `MAOW-ir` organisation and its dataset repo `MAOW-ir/Experiments` (private; write role).
2. Create an access token at huggingface.co/settings/tokens: a classic token with the **write** role, or a fine-grained one with **Write access to the
   contents of the `MAOW-ir` repos** (a fine-grained token with only read access to `MAOW-ir` fails with 403 on upload).
3. `uv run hf auth login` and paste the token (or export `HF_TOKEN`).
4. `uv run bench run experiments/final.yaml --check` must show no Hugging Face warning.

## 10. Adding an experiment or a dataset
- Experiment: copy `experiments/final.yaml`, give it a name and put the changed keys under `changes`.
- Dataset: copy `configs/datasets/ideaforge_d1.yaml` and point it at the new kit-format folder, preprocess folder and models; the `frames` entries say
  which rows of the split table form each set.

## 11. Code layout
```
bench/
  cli.py, __init__.py, __main__.py   the `bench` command: run, config, sync, table, ui
  core/       define, run, look up and list runs
  metrics/    scoring, the per-frame table, the results row
  analysis/   the maths behind the pages (no Streamlit; tests/bench/test_bench_analysis.py)
  sharing/    Hugging Face bundles, the CI check (bare Python)
  ui/         the app: loads, calls analysis, draws
```
| Module | What it holds |
|---|---|
| `cli.py` | the `bench` command; `bench run` re-runs itself in the serve environment when needed |
| `core/experiment.py` | experiment and dataset files, the resolved config (`configs/serve/r3.yaml` + changes), frame sets |
| `core/check.py` | pre-flight checks (`bench run --check`) |
| `core/runner.py` | start-up and the serve loop of `geoloc.serve.server`, the outputs, the bundle upload |
| `core/ids.py` | run ids, git owner / commit, uncommitted changes |
| `core/refs.py` | short run references (`dd6fc0`, `final`, `final~1`, `latest`, `#3`) and tab completion |
| `core/table.py` | the committed rows as a table, `results/all.csv`, `bench table` |
| `core/replay.py` | one frame of a run again on this machine's GPU (the frame page's heat map and matches) |
| `metrics/score.py` | official sigma scoring (on `geoloc.eval.score`) |
| `metrics/frames.py` | the per-frame table: answers, scores, where the truth was among the candidates, stage times |
| `metrics/columns.py` | the 52 columns of the row, one line of definition each (pure Python) |
| `metrics/row.py` | builds and writes the row |
| `analysis/causes.py` | one cause and one outcome per frame, the lost points, failures, the frame lists and their orders |
| `analysis/summary.py` | a run's score cards: accuracy, answered, wrong, within 1σ, what the gate gives away, times |
| `analysis/funnel.py` | the funnel and its two "most inliers = truth" denominators, per-band tables, coarse ranks and margins |
| `analysis/gate.py` | score against share answered, AUC, reliability, P(earns points), gate signals |
| `analysis/cutoff.py` | the gate's confidence cut-off (where expected points cross 0) and the what-if of another answer rule |
| `analysis/bootstrap.py` | 95 % intervals of a run's score and of a paired change, the verdict |
| `analysis/flips.py` | two runs frame by frame: outcome classes, the flip matrix, the points per kind of flip |
| `analysis/compare.py` | whether two runs compare (frame fingerprint), side-by-side metrics, bands, config differences |
| `analysis/rows.py` | choosing rows: filters, baseline, compare's default B, best for the time, best so far |
| `analysis/altitude.py` | altitude bands and bins, GSD, sigma curves |
| `analysis/positions.py` | UTM positions of the truth and the answers, east / north error offsets and their breakdown, map patches |
| `analysis/candidates.py` | one frame's candidate table, the chosen and truth candidates, the map crop's size |
| `analysis/flights.py` | flight order (capture time, else groups by place) and camera attitude (tilt, heading sector) |
| `analysis/timing.py` | stage seconds (`per_image.parquet` or `run.log`), the slowest frames, peak GPU memory |
| `sharing/hub.py` | run bundles on Hugging Face, `bench sync` |
| `sharing/ci_check.py` | the pull-request checks (bare `python3`: no numpy, PyYAML optional) |
| `ui/app.py` | the Streamlit entry: the five pages in `st.navigation` |
| `ui/pages/` | `leaderboard.py`, `trends.py`, `run.py`, `frame.py`, `compare.py`: one `render()` each |
| `ui/data.py` | loading and caching: rows, bundles, dataset profiles, metadata |
| `ui/plots.py` | the Plotly charts (they draw what analysis computed) |
| `ui/images.py` | pictures from this machine: frames, overlay, thumbnails, map crops, basemap |
| `ui/theme.py` | colours (light and dark), CSS, heat cells, contrast |
| `ui/widgets.py` | sidebar filters and baseline, cards, tables, navigation |
| `ui/launch.py` | starts or reuses the app and opens a page |
