# Gate2 rescues on d1: mechanism, rule options, rehearsal plan

Runs: d1 = e92ce3 (`pprime_d1`), high = c837ad (`pprime_high`), same settings and models. Script: `scripts/analysis/gate2_rescue_rules.py`
(CPU, seconds; recomputes gate2 from the logged signals: the recomputed decision equals the run's on 100 % of the frames with signals, 498 / 500
on d1 (the 2 hard timeouts have none) and 500 / 500 on high).

## 1. How the decision is made (geoloc/serve/gate2.py, `gate2.joblib` of `gates/gate2_t8k_synthetic`)

1. The base gate (`gate.joblib`, Thermal-UAV) gives E (expected score) and p_pos = P(points > 0). **p_pos is the `confidence` column**.
2. gate2 = HistGradientBoostingClassifier (depth 3, lr 0.05, 150 iterations) on 44 signals, E among them. **p2** = predict_proba[:, 1] =
   P(the answer earns points). Trained on synthetic Pokhran-like frames only (4 runs rendered from the map, label points > 0, out-of-fold by
   1 km block groups; no real labels), `origin/nano-t8k-best-hardened:nano_t8k/gate_synthetic/` (`gate_syn_fit.py`, `gate_band_fit.py`,
   `GATE_NOTES.md`).
3. **Answer iff p2 ≥ t2(AGL)**, t2 = 0.65 below 600 m, 0.95 at 600–1000, 0.90 at 1000–2000, 0.95 at ≥ 2000 m (chosen on the synthetic
   out-of-fold points). This **replaces** the base rule E > 0. Then: no answer at ≥ 2000 m if p_pos < 0.2; no answer if v_n_checked < 1.
4. A **rescue** = answered with E ≤ 0. The 0.65 threshold is on p2, not on p_pos: the wrong d1 rescues have p_pos 0.18 / 0.38 / 0.18 but
   p2 0.77 / 0.95 / 0.77 (≥ 0.65). The `reason` string ("E=… > 0") is written for every match and is misleading for rescues.
5. gate2 never vetoed (E > 0 and not answered) on either run.

## 2. The rescues

| run | rescues | right | wrong | points | AGL |
|---|---|---|---|---|---|
| high c837ad | 19 | 19 | 0 | +123 | 1057–2016 m |
| d1 e92ce3 | 15 | 12 | 3 | +52 (+112 − 60) | 100–150 m |

The 3 wrong d1 rescues (errors 1.4–4.6 km, 16–22 inliers):

| frame | AGL | E | p_pos | p2 | consensus spread m (σ) | passes used of 3 | v_agree_m | ecb016 |
|---|---|---|---|---|---|---|---|---|
| 2e1fe9fd | 147 | −14.8 | 0.18 | 0.77 | 0 (8.3) | 1 | — | no_match |
| a4c69e1f | 107 | −9.3 | 0.38 | 0.95 | 0 (8.2) | 1 | 3989 | no_match |
| 0b22ad84 | 101 | −15.5 | 0.18 | 0.77 | 4.5 (8.1) | 3 | 1392 | no_match (its position was within 1σ) |

Two had neither extra consensus pass re-verified; 0b22ad84 re-verified all passes at the same wrong place (a consistent wrong lock).

## 3. Rule options (offline; each changes only the answer / no-answer decision)

- **a_off**: rescues off (answer iff gate2 says answer AND E > 0; gate2 can only veto).
- **b_cons**: a rescue is kept only with extra evidence of the same position: consensus spread < 1σ AND both extra consensus passes
  re-verified (`verify.consensus.passes 3` = the original + 2 jittered re-checks; `v_prec_cs_used` 3 is the maximum).
  **b_cons1**: at least 1 of the 2 extra passes. Photo / canvas agreement is **not logged** (`render_match: best` keeps one view per candidate),
  so it is not in the rule; logging the other view's position would be needed.
- **b_agree**: a rescue is kept only when another verified candidate lands within 1σ (`v_agree_m` < σ).
- **c_t{x}**: the gate2 threshold below 150 m raised to x (applies to all frames below 150 m, not only rescues).

Points (wrong) per AGL band:

| rule | high: points | wrong | answered | ≥ 2000 m | d1: points | wrong | answered | 0–150 m | 150–351 m |
|---|---|---|---|---|---|---|---|---|---|
| current | 4463 | 0 | 491 | 222 | 4782 | 3 | 494 | 2664 (3) | 2118 |
| a_off | 4340 (−123) | 0 | 472 | 167 | 4730 (−52) | 0 | 479 | 2622 | 2108 |
| b_cons | 4442 (−21) | 0 | 486 | 210 | 4806 (+24) | 1 | 490 | 2688 (1) | 2118 |
| b_cons1 | 4442 (−21) | 0 | 486 | 210 | 4822 (+40) | 1 | 492 | 2704 (1) | 2118 |
| b_agree | 4340 (−123) | 0 | 472 | 167 | 4786 (+4) | 0 | 485 | 2678 | 2108 |
| c_t0.75 | 4463 | 0 | 491 | 222 | 4782 | 3 | 494 | 2664 (3) | 2118 |
| c_t0.85 / 0.9 | 4463 | 0 | 491 | 222 | 4822 (+40) | 1 | 492 | 2704 (1) | 2118 |
| c_t0.95 | 4463 | 0 | 491 | 222 | 4812 (+30) | 0 | 488 | 2694 | 2118 |

Reading (n = 3 wrong on d1 is small; every threshold above was chosen while looking at these 3 frames, so the d1 numbers are in-sample):
- a_off is safe on both regions but costs 123 on high and 52 on d1.
- b_cons / b_cons1 keep most of high's rescues (−21: drops 5 rescues with spread > 1σ at ≥ 1000 m, 4 of them with points) and remove 2 of the 3
  wrong d1 rescues; the third (0b22ad84) is a consistent wrong lock that consensus cannot catch.
- b_agree removes all 3 wrong on d1 but also every high rescue (high rescues rarely have a second verified candidate nearby).
- c (stricter threshold below 150 m) does not touch high (no rescue below 150 m there); 0.85 removes the two p2 = 0.77 frames; only ≥ 0.95
  removes a4c69e1f (p2 0.95) and then loses one right frame.

## 4. Plan (no run yet): in-window rehearsal of gate2 on d1

Question: does gate2 trained by the final's recipe on synthetic frames of the competition map still make wrong rescues there? d1 plays the
competition map (its frames as the unseen real test).

1. **Synthetic frames from the d1 map**, the same generator and settings as the Pokhran gate2 data (rendered from the map, true error
   exact): d1's AGL range (100–351 m, plus some above for the band thresholds), d1's camera (stated intrinsics), tilts and headings drawn
   like the real metadata, the pseudo-thermal appearance of the Pokhran set. Open point: which generator made the 4 Pokhran runs (GATE_NOTES
   says "rendered from the map, dev frames as donors"); it must be the same one (or `feat/synth-engine`), and only metadata (no d1 labels)
   may be used. `syn_mumbai_z19` (web tiles, HFOV 92, nadir) is NOT this: other imagery, other camera.
2. **Signals**: bench runs of `pprime_d1`'s exact settings on the synthetic set (GPU; at ~5 s / frame, 1000 frames ≈ 1.5 h).
3. **Fit** with `gate_syn_fit.py` / `gate_band_fit.py` unchanged (HistGB depth 3, lr 0.05, 150 iterations, label points > 0, out-of-fold by
   1 km block groups, thresholds per band by synthetic out-of-fold points); E from the shipped base gate.
4. **Re-gate e92ce3 offline** (`gate2_rescue_rules.py --gate2 <new>`): points, wrong, rescues; are 2e1fe9fd / a4c69e1f / 0b22ad84 still
   answered? Also the same new gate on high (c837ad) as a cross-region check.
5. **Time budget** of the recipe (generation + runs + fit) against the 24–48 h map window, on the laptop and estimated on the Orin.

## 5. Plan (no run yet): "gate-real", a gate trained on real run logs

Goal: a second gate fitted on REAL P′ signals and labels, compared with gate2 (synthetic Pokhran) on **rescue precision**: among answers
with E ≤ 0, the share that earn points.

Data. Only P′ runs, so the signals come from the same pipeline:

| region | run | frames | AGL | comment |
|---|---|---|---|---|
| Pokhran (high) | c837ad | 500 (130 at ≤ 351 m) | 101–2017 m | the only real data above 351 m |
| Navi Mumbai (d1) | e92ce3 | 500 | 100–351 m | |
| Changsha (Thermal-UAV) | none yet | 11 887 (sample ~1000) | 167–330 m | needs its map preprocessed for P′ and a P′ run (~1.5 h per 1000 frames); the images are not on the laptop |

Label: `points_if_answered > 0`, as gate2. Model: gate2's architecture and 44 features, so the comparison is about the data. A variant adds
monotonic constraints (+ on E and v_inliers, − on the consensus spread).

Validation, leave-one-REGION-out, only at 100–351 m (the only band with ≥ 2 regions):
- folds = {d1}, {high ≤ 351 m}, {Thermal-UAV} if it is run. Train on the other regions, test on the held-out one.
- Thresholds are chosen inside the training regions (nested), never on the held-out region.
- Above 351 m only high exists, so nothing can be validated there: gate2 (or r2) stays in charge, and gate-real is applied only below 351 m.

Report per held-out region and band, against gate2, gate2 + r2 and E > 0 alone:
- points, answered, wrong;
- rescues: count, right, wrong, and precision with a Wilson 95 % interval. The counts are small (d1 15 rescues, high ≤ 351 m none), so
  intervals will be wide; say so.

Adopt only if, on every held-out region, wrong ≤ gate2's and points ≥ gate2's. Its training set is the frames we evaluate on, so any
in-sample number is reported as such.

Leakage: P′'s settings were chosen while looking at high, and r2 while looking at d1's 3 wrong frames. A gate-real tuned on both would
inherit that; the Thermal-UAV fold is the clean test.
