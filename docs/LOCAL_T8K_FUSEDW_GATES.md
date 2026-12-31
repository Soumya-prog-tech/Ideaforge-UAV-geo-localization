# Local nano_t8k experiments: fused-score Tungsten, gates, CFOG fusion (2026-11-24 .. 26)

Local runs of the `nano_t8k` pipeline (branch `pranesh`, commit a6d24cb) on an RTX 3050 6 GB laptop GPU, **PyTorch only** (no TensorRT), with
`scripts/serve_e2e.py` and a stand-in scorer (`scripts/local_t8k/score.py`, the official sigma rule; the organiser harness is not in the repo).
Scripts: `scripts/local_t8k/` (README there). **These are not bench runs** and are not in `results/runs/`: the code is nano_t8k, not main's bench
path, and most gate comparisons are replays (below). Absolute scores are not official; comparisons inside one table are paired (one change).

## Setup
- **d1**: 500 frames (100-351 m), 2-scene Cartosat PAN map (reference-2; scene 268234921 re-extracted from its zip), preprocessed locally with
  `code/preprocess` (8/16/32 m features). Split: the locked dev (377) / test (123) split of `configs/datasets/ideaforge.yaml`.
- **High altitude**: the 500 frames of `ideaforge_high` (100-2017 m, the same frames as bench run 253766), on the 7-patch map (4 patches from
  reference-3 + 3 new ones), preprocessed locally (3 h 57 min; 8/16/32 m). For the CFOG experiment, 30 of 87 500 m blocks (140 frames) were held
  out **before any tuning** (seed 0).
- **Synthetic**: `reference_gen1` (MAOW-ir/synthetic-uav-lwir, 16-bit, real camera, Pleiades tile, 100-1200 m).
- Every frame gets a simulated 5 km prior seeded per file name (`geoloc.eval.priors.sample_offsets_by_name`, seed 0), the same draw as bench's
  high-altitude kit; the organiser metadata has prior = truth.
- **Replays**: a frame's signals and position do not depend on the gate, so a gate can be replayed on a run's logged TUNE signals with the locator
  rules (`replay_gate.py`). Replays reproduce the real runs exactly (47.78 and 48.84 below).

## 1. Fused-score Tungsten (coarse query transform)
`w8B` fine-tuned so that the **fused** coarse ranking (z_dino + 2.4976 z_cfog over the 40-candidate pool) puts the right place first:
multi-positive cross-entropy over the pool + placement NCE (max over the 10 canvases, negatives within the NMS radius excluded) + L2 to w8B
(1e-3); trained on the **377 d1 dev frames** only; hyperparameters chosen on held-out dev region groups; |W - W_w8B| / |W_w8B| = 0.246.

| d1, same gate (high-altitude stand-in) | w8B | fused Tungsten |
|---|---|---|
| **test split, 123 frames (held out)** | 50.54 | **55.02** (+4.49, paired bootstrap 95 % CI +1.07 .. +8.10) |
| dev split, 377 frames (Tungsten trained on these) | 50.88 | 57.82 |
| coarse only, test: fused top-1 is the right place (fixed pool) | 69.1 % | 78.0 % |

Synthetic, 250 SYN-VAL frames, full pipeline: 51.07 -> 52.46 (CI -1.0 .. +3.9).

## 2. Gates (fused Tungsten)
| gate | trained on | d1 **test** (123) | high altitude (500) |
|---|---|---|---|
| **t8k base + gate2_t8k_synthetic** | Thermal-UAV (base) + synthetic Pokhran (gate2) | **56.68** | 47.78 (2 wrong) |
| d1 stand-in | our d1 nano_t8k run (all 500 d1 frames) | 56.98 (in-sample) | **48.84** (0 wrong) |
| synthetic, 1000 frames | reference_gen1 100-1200 m | 53.27 | 47.81 (3 wrong) |
| synthetic, 1250 frames | + 250 low-altitude frames | 51.80 | 43.06 (very cautious >= 1200 m) |
| t8k base only | Thermal-UAV | 50.73 | 44.82 |
| (bench, r3, TensorRT, mid-term gate: high_altitude 253766 / 38a323 with the PyTorch canvas fallback; final on d1 dd6fc0 / ecb016) | | (d1, all 500: 49.94 / 50.47) | 42.59 / 42.91 |

- gate2 adds +3 to +6 over the base gate alone (it answers ~40 correct frames the base gate declines on high altitude).
- The t8k gate2 per-altitude thresholds (t_bands) are not in `pranesh`'s locator; the runs used a copy with exactly the rule of the gate2
  sidecar (the hardened branch, commit dc47409, was not available locally).
- Synthetic-only gates are unstable where they extrapolate: 25 % more (low-altitude) training frames moved the >= 1200 m band from 42.8 to 30.8.
  Fixes proposed: altitude-invariant (normalised) features, monotonic constraints, leave-one-altitude-band-out selection, synthetic frames > 1200 m.

## 3. High altitude, fused Tungsten: where the gain over the bench runs comes from (48.84 / 47.78 vs 42.59 in 253766, 42.91 in 38a323)
Not only Tungsten: nano_t8k caps the canvas at 95 cells (253766 lost 14 frames to the TensorRT profile limit; 38a323 runs them with the per-call PyTorch
fallback, +0.3 only), and the gates differ (the mid-term gate declined many correct frames >= 1200 m: that is where most of the gap is). The answered positions keep the map offset of about +5.2 m E / +1.7 m N seen in 253766.

## 4. CFOG fusion weight per frame (ranking only, no full run yet)
alpha(frame) = exp(w0 + w . phi), phi = CFOG margin / spread / coverage, DINOv2 margin, coarse z, DINOv2-CFOG rank agreement (no altitude);
trained on high-altitude dev blocks; held out: high-altitude test blocks (140) + d1 test (123).

| held out (263) | DINOv2 only | fixed alpha 2.50 | per-frame alpha |
|---|---|---|---|
| fused top-1 right place | 85.9 % | 86.3 % | 87.8 % |
| d1 test (<500 m) | **93.5 %** | 86.2 % | 88.6 % |
| high >= 1200 m | 53.7 % | **70.7 %** | **70.7 %** |

Small gain, not consistent in every band. **Finding: with the fused Tungsten, CFOG fusion hurts on d1 test (93.5 -> 86.2 % top-1) while it is essential
>= 1200 m.** Next: multi-scale CFOG (cell/2 and cell/4), edge-energy weighting, alpha refitted with d1 included (w8B pools to avoid Tungsten leakage).

## Where the artefacts are (not in git)
Local only: `~/interiit_local/` on the machine that ran them (fused Tungsten `nce_fused/W_fused/all.npz` sha256 2911a9d3...; t8k gates from
`benzene-ir/geoloc-models` `gates/`; stand-in gates `gate_d1/`, `gate_syn/`, `gate_synall/`; run folders `e2e_*`; bench bundles in
`outputs/runs/` (local, open with `bench ui <suffix>`).
