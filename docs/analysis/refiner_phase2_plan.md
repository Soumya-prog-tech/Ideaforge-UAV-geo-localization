# Phase 2 plan: frozen-feature refiner (shipped XoFTR 1/8 → 1/4 in the LM), three combiners

Written 2026-11-28 (no run yet). Starts 2026-11-29, time-boxed about 1 day. Private: organiser-derived, team use only.

## Refiner
- Shipped XoFTR features, coarse-to-fine: the 1/8 level (wide basin) to converge, then the 1/4 level (sharp minimum) to finish, in
  `geoloc/refine/lm.py`. Zero training first. Verify's XoFTR features are reused where the shapes allow.
- Levels and solver settings are chosen on **d1 only**. High is used once, at the end.

## Poses
- **d1:** 9eb62d (f 1.0 = the final camera model), or `pprime_final_d1` once it exists (same poses; r2 changes only decisions).
- **High (the one check):** `pprime_final_high` (f 1.0) rather than c837ad (f 0.985), so the refiner starts from the final chain.

## Combiners: how the answer is chosen between the chain position C and the refined position R
Per frame, σ = the frame's sigma_m and d = |R − C|.

| combiner | rule | free parameter |
|---|---|---|
| **selector** (as now) | R if R's re-verify check has more inliers than C's, else C | none |
| **fusion** | (C + R) / 2 if d < 1σ, else C | none |
| **margin** | R if inliers(R) ≥ (1 + m) · inliers(C) AND d < 1σ, else C | m from a grid fixed in advance: 0.10, 0.25, 0.50 |

- **Choosing m:** on d1. The table reports all three values, so the sensitivity is visible.
- **If the check fails:** when R's check doesn't run or fails, all three combiners keep C.
- **Answer/no-match decisions:** these stay the run's own (the gate doesn't read refiner signals), so only positions change.

## Report (d1, per band 100–150 / 150–250 / 250–351 m and all)
For each of chain, always-R, selector, fusion, margin(m) and oracle:
- within 1σ %;
- points with the run's gate, and wrong answers;
- frames better / worse than the chain, with their points;
- R used (frames);
- extra time per frame (median / p95 / max).

## Success bar
- Apply it to the best combiner on d1, then check that one combiner once on high, per band 100–600 / 600–1200 / 1200–2000 / 2000+.
- Reading of "≥ +20 total": **≥ +20 points vs the chain on d1**, plus on high **no band below the chain**, plus **0 new wrong answers on
  either set**.
- If the bar is missed, stop and report.
- Also: the three combiners will be applied tomorrow to the CURRENT refiner's saved d1 output (`refiner_select_clean30_best/scored.parquet`
  of e92ce3 / 9eb62d) as a cheap check of the combiner code, if the inlier counts of both checks are saved there.
