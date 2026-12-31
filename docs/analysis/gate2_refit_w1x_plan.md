# gate2 refit for the w1x setup, without Pokhran data (plan, 2026-11-29; nothing run yet)

Goal: a `gate2.joblib` for `pprime_clean_w1x` (models `data/models_clean_w1x`: clean W, XoFTR OrthoThermal, f 0.985), fitted only on
non-Pokhran data, then scored on Pokhran **once**. Recipe: `scripts/gate2_from_map.py` (the shipped gate2's hgb/bands recipe on our engine).

## Where the upside is (run 37a0eb, all 500 Pokhran frames)

Perfect gate 4560 vs 4474 = **at most +86**, all of it in **10 declined frames above 1000 m** (gate2 bands 0 / 600 / 1000 / 2000 m):

| gate2 band | n | declined but good | their points | answered but not good |
| --- | --- | --- | --- | --- |
| 0-600 m | 193 | 0 | 0 | 0 |
| 600-1000 m | 116 | 0 | 0 | 0 |
| 1000-2000 m | 159 | 4 | +33 | 0 |
| >= 2000 m | 32 | 6 | +53 | 0 |

All 10 were refused by the band threshold (t 0.90 / 0.95), none by the `high_alt_min_conf` override; 3 sat just below it (p2 0.88, 0.91, 0.95).
The base gate's E was strongly negative for all 10 (−9 to −15). 0 wrong answers today, so the risk is adding wrongs: a refit is only useful if it
reopens high-altitude frames without them. The timed-out frame 242cbdc3 (1858 m) is not counted (no position; a stall, see below).

## Data (no Pokhran frames, no Pokhran map)

1. **d1 real, dev 377 frames** (100-351 m). Run `pprime_clean_w1x` on them: new dataset profile `ideaforge_d1_clean_w1x` = `ideaforge_d1_ncf_g2`
   with `models: data/models_clean_w1x`. The holdout 123 stays untouched (evaluation only). Caveat: the clean W was trained on these 377 frames,
   so their coarse signals are in-sample (optimistic). Weight them down or use them only as a check if the fit leans on them.
2. **Synthetic over the d1 map, low**: the existing rehearsal kit `d1r` (1200 frames, 100-598 m, generated and exported 2026-11-29; SSD
   `gate2_from_map/d1r/kit`). Only the `run` and `fit` stages are missing.
3. **Synthetic over the d1 map, high (new)**: tag `d1h`, ~800 frames, AGL 600-2100 m log-uniform. The d1 map is 24 x 37 km (UTM 43N), large
   enough for a 2000 m footprint plus the 5 km prior window. This is the data that matters: every frame of the upside is above 1000 m, and
   neither 1 nor 2 reaches 600 m.

**Contamination to fix first.** The synth engine draws attitudes and sensor levels (p1, span) from the dev frames of *both* real sets
(`geoloc/synth/engine.py`: 737 frames = d1 dev 377 + Pokhran dev 360). So `d1r` carries Pokhran camera statistics (the label Shrey allowed
for w8B: "synthetic style from Pokhran donors"). For a strictly Pokhran-free gate, add an engine option `real_sets: [d1]` (default unchanged)
and regenerate `d1r` and `d1h` with it (~10 min / 1200 frames). Decide before generating.

**Config for the signals = the Pokhran evaluation config** (f 0.985 included, although f 1.0 was better on d1 full runs): the gate learns the
signals as that pipeline produces them.

## Steps and commands (GPU steps one at a time, nothing else running)

| step | what | where | time |
| --- | --- | --- | --- |
| 0 | engine option `real_sets` + test; dataset profile `ideaforge_d1_clean_w1x`; `gate2_from_map.py --fit-tags d1r,d1h,d1dev` (fit on several per_image tables) + test | CPU | ~1 h work |
| 1 | regenerate `d1r` (if 0 says d1-only), generate + kit `d1h` | GPU | ~20 min |
| 2 | run w1x on `d1r` (1200) and `d1h` (800) kits (`--stage run --base-experiment experiments/pprime_clean_w1x.yaml`) | GPU | ~2 h 50 min at ~5 s / frame |
| 3 | run w1x on d1 dev 377 (per_image only, no row needed; or a bench row `pprime_clean_w1x_d1`) | GPU | ~30 min |
| 4 | fit: hgb/bands recipe, out-of-fold by 1 km blocks; per-band thresholds | CPU | seconds |
| 5 | **checks before Pokhran**: rows per band >= ~150 with a position (else widen d1h); out-of-fold points by band vs the **shipped** gate2 replayed on the same signals; 0 new wrong on d1 dev | CPU | minutes |
| 6 | **Pokhran once**: offline replay of 37a0eb's `sig_*` columns with the new gate (gate2 reads only logged signals; r2 smokes: online = offline 40/40). Report points, wrong, answered per band vs 4474 | CPU | seconds |
| 7 | if 6 is better: models folder `models_clean_w1x_g2` (swap_models_folder gains `--gate2`), one live bench run to confirm and commit the row | GPU | ~51 min |

Total GPU about 4 h (steps 1-3) + 51 min for the confirmation run.

## Go / stop

- Stop after 5 if the new gate does not beat the shipped gate2 out of fold in the 1000-2000 and >= 2000 m bands, or adds a wrong answer on d1 dev.
- Pokhran is scored once (step 6); no thresholds are tuned on it afterwards.
- Expected: below +86 (the bound needs all 10 reopened and nothing else changed); 3 of the 10 are within 0.05 of today's thresholds.

## Related facts (2026-11-29)

- The 29.1 s frame of 37a0eb (242cbdc3, 1858 m) was a stall: re-run alone it took 5.0 s (coarse 3.99 s, CFOG 1.86 s, verify 0.93 s) and
  answered at 39 m (1.36 sigma; E −3.04, a gate2 rescue). c837ad did the frame in 3.9 s.
- XoFTR is slower in w1x: verify match median 0.300 s vs 0.107 s per frame (per candidate 0.286 vs 0.106), render-match match 0.109 vs 0.073 s,
  median frame 5.44 vs 4.32 s, on 499 paired frames. Median first-candidate inliers 862 vs 547. The new weights and the coarse threshold
  (0.1 vs 0.3) are confounded here; a fixed-input benchmark of both checkpoints at one threshold would separate them.
