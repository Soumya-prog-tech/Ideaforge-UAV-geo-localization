# P′ with camera f × 0.985 on high altitude: pprime_f985_high (6ecab0) vs pprime_high (cf6dd8)

- **Runs:** both are P′ (ca49f4's settings and prebuilt engines), on `ideaforge_high`, n 500.
  - 6ecab0 adds `serve.camera_f_scale: 0.985` (`experiments/pprime_f985_high.yaml`; the focal length comes from
    `docs/analysis/calib_residuals.md`). It ran in the `-mind` worktree at 4aea972 plus uncommitted changes.
  - cf6dd8 is the reference (`docs/PPRIME.md` section 4).
- **Script:** `scripts/analysis/run_pair_bands.py --a <cf6dd8> --b <6ecab0>`. The truth is used only to score.

## Result

| | cf6dd8 | 6ecab0 (f × 0.985) |
|---|---|---|
| points (accuracy) | 4121 (0.8242) | **4166 (0.8332)** |
| answered | 467 (93.4 %) | 465 (93.0 %) |
| wrong answers (> 8σ) | 0 | **1** (c476e026…, 346 m altitude, 445σ, −20; no_match in cf6dd8) |
| within 1σ, frames with a position | 68.4 % | 72.2 % |
| perfect-gate score | 4239 | **4321** |
| PnP height vs metadata, median (accepted solves) | +2.46 % (n 485) | **+0.69 %** (n 489) |

- **Frames with different points:** 95. 56 gained (+240) and 39 lost (−195): net +45.
- **Status:** 458 match in both, 26 no_match in both, 9 match → no_match, 7 no_match → match.

## Per band

Offsets are position − truth over frames within 8σ, paired (frames within 8σ in both runs).

| band | n paired | mean dE / dN m, cf6dd8 | mean dE / dN m, 6ecab0 | median dE / dN m, cf6dd8 | median dE / dN m, 6ecab0 | SD dE / dN m, cf6dd8 | SD dE / dN m, 6ecab0 |
|---|---|---|---|---|---|---|---|
| 100–600 | 190 | +6.42 / +2.64 | +6.52 / +2.59 | +6.55 / +2.44 | +6.57 / +2.45 | 5.09 / 4.10 | 5.11 / 3.89 |
| 600–1200 | 151 | +5.01 / +1.33 | +4.72 / +1.46 | +4.84 / +1.08 | +4.25 / +1.35 | 9.26 / 6.79 | 7.38 / 6.73 |
| 1200–2000 | 116 | +2.19 / +0.34 | +2.78 / +0.04 | +5.59 / +2.37 | +3.33 / +3.85 | 22.86 / 24.81 | 18.01 / 24.88 |
| 2000+ | 29 | **−15.85 / +18.08** | **−3.03 / +10.64** | **−18.16 / +16.88** | **−3.25 / +5.85** | 32.36 / 20.33 | 34.75 / 28.78 |

- **Within 1σ**, cf6dd8 → 6ecab0:
  - 100–600: 62.7 → 60.6 %
  - 600–1200: 80.3 → 86.0 %
  - 1200–2000: 68.6 → 77.1 %
  - 2000+: 43.8 → 56.3 %
- **Perfect gate**, cf6dd8 → 6ecab0:
  - 100–600: 1621 → 1611
  - 600–1200: 1413 → 1443
  - 1200–2000: 990 → 1033
  - 2000+: 215 → 234
- **Gained / lost:**
  - 100–600: 18 / 22 (+71 / −113)
  - 600–1200: 13 / 3 (+52 / −12)
  - 1200–2000: 15 / 9 (+79 / −44)
  - 2000+: 10 / 5 (+38 / −26)
- **PnP height vs metadata, median:**
  - 100–600: +3.73 → +1.93 %
  - 600–1200: +1.88 → +0.11 %
  - 1200–2000: +2.04 → +0.23 %
  - 2000+: +7.10 → +5.28 %
