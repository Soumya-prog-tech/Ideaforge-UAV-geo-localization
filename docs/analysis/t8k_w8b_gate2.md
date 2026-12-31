# t8k's Tungsten (w8B) and gate2 on main's pipeline, ideaforge_high

Branch `exp/t8k-w8b-gate2` (from main a5fb742). Only two t8k pieces are tested here: the fine-tuned query transform w8B and the synthetic-only
answer gate gate2. No other t8k setting (CFOG alpha / sigma / k, NMS 40, verify top_k 15, adaptive GSD, rotation, recentre, stop rule).
Status: complete. Run 1 (w8B, `20261125-1534-soumya_jhunjhunwala-t8k_w8b-d975c3`, config hash 05a92540dbf2 = 38a323's) finished; replays (a) and (b) done.

Gate2 was fitted on signals from t8k's pipeline (other CFOG / NMS / top_k, `verify.recentre`, stop rule), so some mismatch on main's pipeline is expected.

## 1. The files

| File | Source | sha256 |
|---|---|---|
| w8B `query_transform/all.npz` | `origin/nano-t8k-best:nano_t8k/models_w8B/query_transform/all.npz` (blob 969bd40, commit a6d24cb) | `0c19ec6b19032ce74b77037019c0dcb5b0de3100f540146e0d6064611aaf7c66` |
| main's current W | `../artifacts/restored_midterm_models/models/query_transform/all.npz` (its provenance: variant `nce_place_384_pan_l2_mix_gray_s0`, step 6000) | `36e58df8778a190afb30e97edf20dbf008270f880be94ed0628ff249a3fc7a53` (equals `models_manifest.json`) |
| gate2 (git) | `origin/nano-t8k-best-hardened:nano_t8k/gate_synthetic/gate2.joblib` (blob 9cd9907, commit dc47409) | `099c7469d843cccbdcf1cc4724d26964e9618ea26c236ff524fe231ff576daa5` |
| main's shipped gate | `../artifacts/restored_midterm_models/models/gate.joblib` (+ `gate.json`) | `fb22b9b6011d39daeaf4784eb0f22f29cd1fd04619299cb88c3b86a83ad85c7f` (`gate.json`: `9d5010aec0c0c4e2d612c0957cd1a5c1914a7bd8e5250152c7473350d37cd210`) |

- **Loader.** `geoloc.coarse.qtransform.load_affine` accepts w8B: W (384, 384), b (384,), finite, meta `{'step': 2664, 'tau': 0.02, 'l2': 0.003, 'lr': 0.0005, 'start': 'shipped'}`. Main's W has the same shapes. The `provenance.json` beside w8B in git is stale (it is a copy of main's Tungsten's provenance: tag `l2_mix_gray_s0`, sha 36e58df8...) and was not used.
- **Local copies.** `data/models_t8k_w8b/` (restored mid-term models folder as symlinks, `query_transform/all.npz` = w8B, `SOURCE.txt`); `data/t8k_gate2/gate2.joblib` (+ `SOURCE.txt`).
- **t8k machine (`era@172.29.110.93`, reachable on the second attempt, key login), sha256 computed there:**
  - base gate `/home/era/pk/pkg_t8k/models/gate.joblib` = `fb22b9b6011d39daeaf4784eb0f22f29cd1fd04619299cb88c3b86a83ad85c7f`, `gate.json` = `9d5010aec0c0c4e2d612c0957cd1a5c1914a7bd8e5250152c7473350d37cd210`: **identical to main's shipped gate** (both files). So the E fed to gate2 is the same function of the same signals here and there.
  - `/home/era/pk/gate_synthetic/gate2.joblib` = `099c7469d843cccbdcf1cc4724d26964e9618ea26c236ff524fe231ff576daa5`: **identical to the git one**.
  - `/home/era/pk/pkg_t8k/models/query_transform/all.npz` = `0c19ec6b...` = w8B (same as git); its `provenance.json` (`fd899af8...`) is main's Tungsten's provenance file, i.e. stale there too.
  - Not the file asked for, noted so it is not confused with gate2: `/home/era/pk/pkg_t8k/models/gate2.joblib` (5,077 bytes, 15 Nov, sha256 `d9de435e5cb0d1783702abbef21aae45b893f3afd5cc853465f8764caccb2271`) is an older gate2: a scikit-learn `Pipeline`, 47 features, `t` = 0.8, no `t_bands`. It was not used. (T8K_RUN.md: `GATE=none` uses "the gate2 inside the models folder".)
  - The t8k docs call their gate `gate_l2mix` (T8K_RUN.md lines 15, 28) while GATE_NOTES.md says Thermal-UAV `gate.joblib`; the file on the machine is byte-identical to main's Thermal-UAV gate (`gate.json`: trained_on thermal_uav, 2,765 frames, run TU_ee30).
- `geoloc/serve/gate.py` (the base gate loader and the E > 0 rule) and `geoloc/confidence/features.py` are byte-identical between main and t8k's tree (`nano_t8k/code/geoloc/`); `geoloc/coarse/search.py` too.

## 2. gate2 loaded in main's environment (scikit-learn 1.7.2)

`joblib.load` works. It is a dict `{model, features, t, t_bands}`: `HistGradientBoostingClassifier`, 44 features, `t` = 0.90, `t_bands` = [[0, 0.65], [600, 0.95], [1000, 0.90], [2000, 0.95]]
(the t of the highest entry with lo <= AGL; GATE_NOTES.md in git: "thresholds per altitude band 0 / 600 / 1000 / 2000 m: 0.65 / 0.95 / 0.90 / 0.95").

Features, in model order: `E`, `s1`, `s2`, `ratio_s1_s2`, `diff_s1_s2`, `z`, `heat_mean`, `heat_std`, `spread_top_m`, `best_rotation_deg`, `rotation_sharpness`, `best_polarity`,
`s1_normal`, `s1_inverted`, `pol_gap`, `cfog_top1_rank_dino`, `cfog_top1_fused`, `cfog_top1_s`, `v_verified`, `v_n_checked`, `v_n_verified`, `v_rank`, `v_inliers`, `v_matches`,
`v_inlier_ratio`, `v_reproj_px`, `v_rotation_deg`, `v_log_scale`, `v_anisotropy`, `v_shear`, `v_plausible`, `v_shift_m`, `v_inliers_2nd`, `v_inlier_margin`, `v_n_plausible`, `v_reranked`,
`v_polarity`, `v_inlier_spread`, `v_pnp_ok`, `v_pnp_rmse_px`, `v_pnp_datt_deg`, `v_pnp_dh_frac`, `v_pnp_anchor_dist_m`, `sigma_m`.

**Features main's `per_image.parquet` lacks: none.** (Run 38a323 has the PnP columns; runs made before the PnP logging commit 03daeac would lack `v_pnp_*`.)
Mapping, every one of the 44: a feature `X` is the column `sig_X` of per_image.parquet (bench stores the signals dict with the prefix `sig_`); the single exception is `E`, which is the plain column `E`.
No renamed feature. The names are the same in both code trees and are produced in the same files (`coarse/search.py`, `coarse/cfog_rerank.py`, `verify/verify.py`, `confidence/features.py`);
`coarse/search.py` and `confidence/features.py` are byte-identical, `verify/verify.py` differs only in `gsd_mode`, the stop rule, `verify.recentre` and main's logging-only signals, `cfog_rerank.py` in the batched CFOG path.
So the definitions agree; the values on main's pipeline differ only through those settings. NaN in a signal column stays NaN (HistGradientBoosting accepts it): `sig_cfog_top1_s` 1 frame, `sig_v_pnp_rmse_px` / `datt_deg` / `dh_frac` 30 frames.

## 3. Run 1

`experiments/t8k_w8b.yaml` = `experiments/high_altitude.yaml` (same three `changes`, identical) on the dataset file `configs/datasets/ideaforge_high_w8b.yaml`, which is `ideaforge_high.yaml` with
`models: data/models_t8k_w8b`. The server always reads the Tungsten from `<models>/query_transform` (`geoloc/serve/server.py:162`), so a different W needs a different models folder; the experiment file cannot carry it.
The dataset file keeps `name: ideaforge_high`, so the run is recorded under dataset ideaforge_high and bench compare accepts it against 38a323.
Command: `uv run bench run experiments/t8k_w8b.yaml` (all 500 frames, started 15:34, finished 16:30, no traceback; bundle uploaded to MAOW-ir/Experiments).
Only the query transform differs from 38a323 (w8B instead of main's Tungsten; ||W_w8B - I|| / ||I|| = 0.55 vs 0.32, ||W_w8B - W_main|| / ||W_main|| = 0.45, bias norm 1.40 vs 0.30). Same map, preprocess, models, base gate, config.

## 4. Replay (a): 38a323 (main's Tungsten), the gate rule only

Script `scripts/analysis/gate_replay.py` (`uv run python scripts/analysis/gate_replay.py --gate2 data/t8k_gate2/gate2.joblib --run main_W=38a323 --run w8B=<run 1 id>`).
Checks it passes on 38a323: E recomputed from the logged P equals the logged E (max abs difference 1.8e-15); `E > 0` reproduces the logged answers exactly; the replayed "main as logged" points equal the run's 3576.
gate2 rule as in t8k's `locator.py` (code_tune branch): p2 >= t_band(AGL), then no answer if `v_n_checked < 1`, then no answer at AGL >= 2000 m if p_pos < 0.2 (p_pos recomputed from the logged P by `geoloc.decide`).
Frames with no position are never answered (all 500 have one). E and p_pos are those of main's base gate on these signals; that gate is byte-identical to t8k's (section 1).

| 38a323 (main W) | points | accuracy | answered | wrong (> 8 sigma) | pts 0-600 | 600-1000 | 1000-2000 | 2000+ |
|---|---|---|---|---|---|---|---|---|
| main gate (as logged) | 3576 | 0.7152 | 403 | 0 | 1470 | 1095 | 1001 | 10 |
| gate2 | 3804 | 0.7608 | 432 | 0 | 1510 | 1099 | 1129 | 66 |

Frames per band: 193 / 116 / 159 / 32. Answered per band: main gate 177 / 115 / 110 / 1; gate2 183 / 115 / 127 / 7. gate2 declines 2 frames main answered and answers 31 frames main declined, none of the extra answers wrong.
gate2's p2 quantiles (5 / 25 / 50 / 75 / 95 %): 0.143 / 0.996 / 0.9994 / 0.9996 / 0.9998.

Coarse and verify on 38a323 (bench metrics): coarse top-1 81.0 %, top-10 90.2 %, top-50 93.8 %; verify-max-is-truth 95.0 % (frames whose candidates included the truth).

## 5. The 2x2: W (main / w8B) x gate (main as logged / gate2 replay)

Replay (b) = the same script on run 1 (`--run mainW=38a323 --run w8B=d975c3`, output `data/t8k_gate2/replay_ab.json`). Same checks pass on run 1 (E recomputed from the logged P equals the logged E; `E > 0` reproduces the logged answers).
Frames per band 193 / 116 / 159 / 32 (altitude bands 0-600 / 600-1000 / 1000-2000 / 2000+ m). "Wrong" = answered with error > 8 sigma (-20 points).

| W | gate | points | accuracy | answered | wrong | pts 0-600 | 600-1000 | 1000-2000 | 2000+ |
|---|---|---|---|---|---|---|---|---|---|
| main (38a323) | main (as logged) | 3576 | 0.7152 | 403 | 0 | 1470 | 1095 | 1001 | 10 |
| main (38a323) | gate2 | 3804 | 0.7608 | 432 | 0 | 1510 | 1099 | 1129 | 66 |
| w8B (run 1) | main (as logged) | 3641 | 0.7282 | 410 | 0 | 1540 | 1091 | 967 | 43 |
| w8B (run 1) | gate2 | 3933 | 0.7866 | 445 | 0 | 1582 | 1101 | 1153 | 97 |

Answered per band (0-600 / 600-1000 / 1000-2000 / 2000+): main W + main gate 177 / 115 / 110 / 1; main W + gate2 183 / 115 / 127 / 7; w8B + main gate 183 / 115 / 107 / 5; w8B + gate2 188 / 116 / 129 / 12. No wrong answer in any cell or band.

- gate2 effect with W fixed: +228 points on main W (declines 2 frames the main gate answered, answers 31 it declined); +292 on w8B (declines 0, answers 35 more).
- w8B effect with the gate fixed: +65 points with the main gate (per frame: 30 frames up, 23 down, 447 equal), +129 with gate2. By band with the main gate: +70 / -4 / -34 / +33; with gate2: +72 / +2 / +24 / +31.
- Run 1 has 498 frames with a position, 38a323 has 500: two frames hit `HardTimeout` in run 1 and have no position (alt 178 m, which 38a323 answered for 3 points, and alt 1349 m, which 38a323 declined). Median seconds per frame 5.57 (run 1) vs 4.74 (38a323), slowest frame 29.09 s vs 21.91 s; the machine was also running small checks of mine during run 1, so the timing is not a clean comparison.
- gate2's p2 on run 1 (5 / 25 / 50 / 75 / 95 %): 0.237 / 0.997 / 0.9994 / 0.9996 / 0.9998 (38a323: 0.143 / 0.996 / 0.9994 / 0.9996 / 0.9998).
- gate2 was fitted on signals from t8k's pipeline (other CFOG alpha / sigma / k, NMS 40, verify top_k 15, adaptive GSD, rotation, `verify.recentre`, the stop rule), so some mismatch on main's pipeline is expected. Its E input comes from main's base gate, which is byte-identical to t8k's (section 1). Each replayed number is one run on 500 frames, not a repeat.

## 6. Coarse and verify, run 1 against 38a323 (bench metrics, positions of the runs, no gate involved)

| | 38a323 (main W) | run 1 (w8B) |
|---|---|---|
| coarse top-1 | 81.0 % (405 / 500) | 85.8 % (429 / 500) |
| coarse top-10 | 90.2 % (451) | 94.4 % (472) |
| coarse top-50 | 93.8 % (469) | 95.6 % (478) |
| verify-max-is-truth (of frames where verification saw the truth) | 95.0 % (439 / 462) | 94.5 % (446 / 472) |
| frames where verification saw the truth | 462 | 472 |

Coarse top-1 / top-50 by altitude band (38a323 -> run 1): 0-600 m 91.2 -> 96.9 / 97.4 -> 99.5; 600-1000 m 99.1 -> 100.0 / 100.0 -> 100.0; 1000-2000 m 68.6 -> 76.7 / 89.9 -> 93.7; 2000+ m 15.6 -> 12.5 / 68.8 -> 65.6.
Frames within 1 sigma: 297 (38a323) vs 302 (run 1).

## 7. The gate2 replays as bench runs (for `bench ui`)

`scripts/analysis/gate_replay.py --write-runs` writes each gate2 replay as a run (outputs/runs/<id>/ and results/runs/<id>.csv, made from commit 09cb257):

| Run | Ref | Experiment | Base run | Score | Answered | Wrong |
|---|---|---|---|---|---|---|
| `20261125-1641-soumya_jhunjhunwala-gate2_replay_mainw-d96c6d` | d96c6d | gate2_replay_mainW | 38a323 (main W) | 0.7608 (3804 points) | 86.4 % | 0 |
| `20261125-1641-soumya_jhunjhunwala-gate2_replay_w8b-9dccb1` | 9dccb1 | gate2_replay_w8B | d975c3 (w8B) | 0.7866 (3933 points) | 89.0 % | 0 |

They are NOT served runs: no frame was run again. Positions, signals, E, P, `seconds` and the stage times are the base run's (so median seconds, max seconds and GPU memory in the row are the base run's);
`status`, `answered`, `band`, `points` are the gate2 rule's, `confidence` is gate2's p2 and `reason` says which condition decided. `config.yaml` is the base run's, so the config hash equals the base run's.
The dataset is ideaforge_high, 500 frames, so the leaderboard and compare accept them against 38a323 and d975c3. Nothing was uploaded (no `bench sync` mark). The 2x2 above and these rows agree (same function).
The four runs to compare in the UI: 38a323, d96c6d (main W), d975c3, 9dccb1 (w8B): `uv run bench ui d975c3 --vs 9dccb1`.
