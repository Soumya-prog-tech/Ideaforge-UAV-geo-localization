# gate2_t8k_synthetic: provenance, and a reproducible map → gate2.joblib script

## 1. What is known about the shipped gate2

The shipped file is `benzene-ir/geoloc-models` `gates/gate2_t8k_synthetic/` = `data/models_ncf_gates_t8k/gate2.joblib`, sha256 `099c7469…daa5`.
Its git source is `origin/nano-t8k-best-hardened:nano_t8k/gate_synthetic/gate2.joblib`, commit 5dd5b03 (2026-11-24, by teammate era); the branch
head is dc47409. The facts below come from the files of that folder (`GATE_NOTES.md`, `gate_syn_fit.py`, `gate_band_fit.py`,
`refresh_after_release.sh`) and from `gate2.json`.

| item | what the files say | recorded? |
|---|---|---|
| fit script | `gate_band_fit.py`, variant **hgb/bands**: HistGradientBoosting (depth 3, lr 0.05, 150 iterations, l2 1.0, seed 0); global t = argmax of the out-of-fold points; per band (0 / 600 / 1000 / 2000 m) t = argmax of the bootstrap mean (200 resamples) of that band's out-of-fold points; GroupKFold(5) over 1 km blocks of the truth (`gate_syn_fit.load`) | yes |
| label | the answer earns points (> 0), with t8k's own sigma: √(64 + (3h / 202)²) | yes |
| features | the 47 of an older real-fitted gate2 (`/pk/pkg_t8k/models/gate2.joblib`, not in git) minus `v_time_s`, `v_time_chosen_s`, `allowed_km2` → 44 | yes (the list is in gate2.json) |
| E | the base gate `gates/base_gate_t8k` (Thermal-UAV), computed from the same frame's signals | yes |
| training runs | `SYN = ["syndrop_A", "t8k_synheld_A", "syn2a_A", "syn2b_A"]`: TUNE lines of t8k's pipeline (docker `uavloc:serve`, PyTorch) on 4 synthetic runs under `/home/era/pk/runs/` | names only, on a teammate's machine |
| frames | `/pk/ftdata` (`metadata.csv`, `camera.json`); "synthetic Pokhran-like frames, rendered from the map, true error exact"; "the dev frames as donors (w8B)" | **frame count and file list not recorded** |
| generator | "not part of this folder" (`refresh_after_release.sh` stage 2) | **not in any branch** (`docs/analysis/synth_engine.md` §1 and §4) |
| map | the Pokhran serve map (t8k preprocess `pkg_t8k/preprocess`) | yes |
| real data | "no dev labels used to fit or choose the gate"; the 500 real frames only scored it (4017 points, 0 wrong on t8k's pipeline) | yes |

Most likely source of the frames: Pokhran-3 (`benzene-ir/ideaforge-pokhran-generated-dataset-3`, 20 000 frames, real camera + sensor stage,
`donor` column). But Pokhran-3 draws donors from all 500 real frames, held-out included, while the notes say "dev frames". Either another
render was used or the notes are loose (`synth_engine.md` §4, "What is open"). Only era can settle it: ask for `ftdata/metadata.csv` (row count,
donor list) and the 4 run folders.

So the shipped gate2 **cannot be reproduced byte for byte** from what we have: the renderer, the frame list and t8k's run logs are missing.

## 2. Reproducible re-implementation: `scripts/gate2_from_map.py`

Input: a map of `configs/synth/engine.yaml` (e.g. `high`, `d1`). Output: `<root>/<tag>/gate2.joblib` (+ `gate2.json` with counts, the
out-of-fold table, sha256, sklearn version). Stages, each resumable:

1. **generate**: our engine (`scripts/synth_engine.py generate`, R7 pseudo-LWIR + sensor stage), N frames, log-uniform AGL.
2. **kit**: `export-kit --truth camera`. The new flag writes the camera position as the label, the convention of the organiser labels and of the
   pipeline's answer (the PnP camera centre). The default stays `ground` (the image-centre point), which is what the eval kits use.
3. **run**: the base experiment's resolved config (e.g. `pprime_d1.yaml`) on every kit frame through the bench serve loop. No row, no upload.
4. **fit**: the hgb/bands recipe above, ported to bench `per_image` columns. Label = `points_if_answered > 0` (bench's official sigma). The
   rule's overrides (v_n_checked ≥ 1; ≥ 2000 m and p_pos < 0.2) are applied when picking thresholds, as the run applies them.

Differences from the shipped gate2, all deliberate or forced: our renderer instead of the unknown one; P′'s signals instead of t8k's
pipeline; the official sigma instead of t8k's. Tests: `tests/test_gate2_from_map.py` (fit stage, overrides, rows). The fit stage runs on a real
per_image table (plumbing check on e92ce3: 498 rows, all 44 features present).

```bash
# rehearsal on d1 (docs/analysis/gate2_rescue_d1.md section 4); GPU for generate and run (~5 s / frame), only when no bench run is active
PYTHONPATH=. .venv/bin/python scripts/gate2_from_map.py --map d1 --tag d1r --like configs/datasets/ideaforge_d1_ncf_g2.yaml \
    --base-experiment experiments/pprime_d1.yaml --n 1200 --alt-min 100 --alt-max 600
# then re-gate the real d1 run with the new gate
PYTHONPATH=. .venv/bin/python scripts/analysis/gate2_rescue_rules.py --gate2 /media/soumya/Windows-SSD/geoloc/gate2_from_map/d1r/gate2.joblib \
    --run d1_e92ce3 outputs/runs/20261128-1916-soumya_jhunjhunwala-pprime_d1-e92ce3
```

Open before a real use:
- The engine's `blocks` split puts blocks near real held-out frames into test first. On a competition map there are no real frames, so all
  frames would be train.
- The engine's pose sampling (AGL range, attitude jitter) is not t8k's donor sampling.
- The time budget against the 24–48 h map window is not measured end to end.
