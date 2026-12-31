# Clean P'(high) baseline (2026-11-29)

`experiments/pprime_clean.yaml` is main's P'(high) with every value that was swept or fitted on Pokhran frames replaced by a value chosen on fit data
(d1 + synthetic dataset-3/4). The locked 122 test frames were never read.

## What changed against `experiments/pprime_high.yaml`

| Value | P'(high) | Clean | How the clean value was chosen |
| --- | --- | --- | --- |
| MIND re-rank alpha | 3.0 (swept on Pokhran dev blocks) | 1.5 | `scripts/analysis/alpha_sweep.py`: highest mean top-1 over d1 (498 frames) and synthetic (1,478), ties to the smaller alpha. Generic alternative 1.0 |
| High-altitude NMS | 0.25 / pool 80 above 1,000 m (probed on 191 Pokhran frames) | 0.1 / 200 above 1,200 m | `scripts/analysis/nms_choice.py`: most top-1 hits on 668 synthetic frames at 600 m and above (659 vs 650 with no rule). Generic alternative: no rule |
| CFOG alpha inside the fused Tungsten | 2.4976 (fitted on 191 Pokhran frames) | 1.0 | fitted 1.0 on the same sweep; Tungsten retrained by the shipped recipe (`scripts/local_t8k/fusedw_*.py`, start w8B, d1 dev 377 frames, lam 1.0, l2 0.001, 1,200 steps) |
| Focal scale | 0.985 (label-free refit on Pokhran) | 1.0 (stated focal) | no clean source yet; see Open items |

Untouched: the verify matcher (F4), render match, coarse threshold 0.1 (chosen on the tile benchmark), precision chain, gate2, levels, GSD floor.

## Files

- `experiments/pprime_clean.yaml`, `configs/datasets/pp_dev_clean_w1.yaml` (dev set 378 frames, models folder `data/models_clean_w1`).
- The models folder is `data/models_ncf_gates_t8k` with `query_transform/all.npz` replaced by the retrained Tungsten: sha256
  `932a77445711925609602767d1621bd1629542f0ecb3dfe65e585a2dfafe7003` (593,298 bytes). Weights are not in git; rebuild it with the recipe above or
  ask for the file.
- `scripts/analysis/mind_rerank.py` (NMS grid widened, `PROBE_NO_CFOG=1` skips the CFOG scores), `alpha_sweep.py`, `nms_choice.py`.

## Results (Pokhran dev, 378 frames, focal 1.0, no per-frame deadline, 0 timeouts)

Label: clean (P' exception, see Open items). Score is points / 60 as a percentage.

| Build | Runs | Mean | Answered | Within 1 sigma |
| --- | --- | --- | --- | --- |
| Clean, all fitted (this config) | 86.8, 86.3 | 86.5 | 96.5% | 73% |
| Clean, all generic (MIND 1.0, no NMS rule) | 85.9, 86.0 | 85.9 | 95.8% | 72% |
| P'(high) with the Pokhran-chosen values | 86.5, 86.7, 86.4 | 86.5 | 97.9% | 72% |

Run-to-run noise at a fixed setting is 0.3 to 1.1 points.

## Variant `pprime_clean_w1x` (2026-11-29): NOT the pure clean baseline

`experiments/pprime_clean_w1x.yaml` = this config with three changes. Label: **clean values + W_clean + XoFTR_OrthoThermal + f 0.985**.

| Change | Value | Clean? |
| --- | --- | --- |
| W | `benzene-ir/latest_W_clean` @ 329b5ebf, `all.npz` sha256 `932a7744...`: the same file as this config's W | yes |
| Verify matcher | `benzene-ir/XOFTR_FineTunedonOrthoThermal` @ 85e73eb8, `best.ckpt` sha256 `2c7492d789300162fa34b95ab945f17cf0d15de54eb9799572a113b49dc0b94e` (bare state_dict, no model card) | training data confirmed clean by the team (not recorded in the repo) |
| Focal | `serve.camera_f_scale` 0.985 | **no**: a label-free refit on Pokhran frames |

Models folder `data/models_clean_w1x`, made by `scripts/ops/swap_models_folder.py`: the gates and DINOv2 of `data/models_ncf_gates_t8k`, the Tungsten above, and
the XoFTR with its own ONNX export and fp16 engines, built once (`--build-engines`). The export path reproduces the shipped XoFTR ONNX byte for byte
from the shipped checkpoint. Dataset profile `configs/datasets/ideaforge_high_clean_w1x.yaml`: all 500 frames, recorded as `ideaforge_high`.

**`gate_v7.joblib` in this folder (changed 2026-11-30).** It now links the timing-free V7
(`/media/soumya/Windows-SSD/geoloc/gate_va/hw1x_notime/gates/gate_v7.joblib`, sha256 b438b60c..., 49 features, `docs/GATE_VA.md`).
Before that it linked the 50-feature V7 (`gate_va/hw1x/gates/gate_v7.joblib`, 3e504a98...), whose expected-points regressor reads
the verify wall time `v_time_chosen_s`. Runs of `pprime_clean_w1x_v7` before 2026-11-30 17:40 used the old file. Their answers are
the same on 37a0eb and ce42e1 (0 decisions differ, n = 500 each), but the `E_va` / `m` numbers in `reason` were time-dependent.

Run `20261129-1625-soumya_jhunjhunwala-pprime_clean_w1x-37a0eb` (laptop RTX 4060, TensorRT, 29 s limit, all 500 frames, so the 122 locked frames are
included: the 378 / 122 list is not on that machine) against P′ c837ad (row in PR #44), same frames:

| AGL band | n | points w1x / P′ | answered | wrong | within 1 sigma % | perfect gate | slowest s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| < 500 m | 178 | 1584 / 1549 | 178 / 178 | 0 / 0 | 72.5 / 68.0 | 1584 / 1549 | 15.8 / 14.4 |
| 500-1200 m | 172 | 1610 / 1619 | 167 / 170 | 0 / 0 | 88.4 / 88.4 | 1633 / 1622 | 17.4 / 13.6 |
| >= 1200 m | 150 | 1280 / 1295 | 137 / 143 | 0 / 0 | 77.3 / 75.3 | 1343 / 1301 | 29.1 / 20.8 |
| all | 500 | **4474 / 4463** (accuracy 0.8948 / 0.8926) | 482 / 491 | 0 / 0 | 79.4 / 77.2 | 4560 / 4472 | 29.1 / 20.8 |

Paired: 40 frames better (+161), 31 worse (−150), net +11. TensorRT fallbacks: 6 frames each (the expected large-canvas encoder case). One hard
timeout (29.1 s). The scale above is this document's "points / 60 as a percentage": w1x 89.5, P′ 89.3, on 500 frames with the 29 s limit, so not
directly comparable with the 378-frame, no-deadline table above.

## Open items

- **Focal length.** A correct focal is worth about +3 to +4 points on dev (0.985: 90.2 on P', 85.5 to 88.2 on the w8B build), but 0.985 was fitted on Pokhran
  frames. Clean options: organiser intrinsics, a label-free refit on d1 only, or pooled self-calibration at test time (needs a ruling).
- **Borrowed values without a recorded origin** (nano_t8k config): verify top-k 15 and NMS top-k 40, adaptive verify GSD above 600 m,
  `max_upsample` 0.7 above 2,000 m, `decide.high_alt_min_conf` 0.2 above 2,000 m. Kept under an explicit exception until their authors confirm they
  were not swept on Pokhran.
- gate2 was not refitted for this configuration (answer rate is about 1.5 points below the Pokhran-tuned build).
- The retrained Tungsten starts from w8B, which was fine-tuned on synthetic frames with camera style borrowed from Pokhran donor frames (allowed:
  label `clean (synthetic style from Pokhran donors)`).
