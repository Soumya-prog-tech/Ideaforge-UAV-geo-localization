# Precision chain on high (ca49f4)

Run `20261127-1854-soumya_jhunjhunwala-precision_high-ca49f4` = `t8k_gate_topk_high` (b05674) + `fine.pnp.refine` + `verify.recentre
{max_shift_frac 0.2, keep_better}` + `verify.consensus {passes 3}`; gate2 decides in the run. 500 high frames; chain ran on 487 (verified).
Scripts: `scripts/analysis/precision_offline.py --run ca49f4 --base 29d0a8 --base b05674`, `scripts/analysis/precision_extras.py --run ca49f4`.
The "all" positions reproduce the run's err_m exactly (max |diff| 0.0 m, 487 frames). Combinations are scored with the run's own answered set.

## Within the run (n 500; 499 with a position)

| combo | within 1σ % | imprecise (answered, 1-8σ) | points | perfect gate |
|---|---|---|---|---|
| none (first solve) | 66.9 | 134 | 4058 | 4159 |
| refine | 67.1 | 134 | 4070 | 4175 |
| refine + recentre | 67.5 | 132 | 4081 | 4189 |
| all (refine + recentre + consensus) | 68.3 | 129 | 4111 | 4229 |
| consensus alone (approx.) | 68.5 | 128 | 4100 | 4215 |
| recentre + consensus (approx.) | 69.3 | 125 | 4112 | 4231 |

Per band, none -> all (mean / median error in σ; within 1σ %; imprecise answered):
100-600 (n 192) 4.161/0.857 -> 4.031/0.856; 59.4 -> 62.5 %; 74 -> 69.
600-1200 (n 157) 6.162/0.579 -> 6.150/0.589; 80.3 -> 80.3 %; 22 -> 22.
1200-2000 (n 118) 3.245/0.725 -> 3.187/0.699; 67.8 -> 68.6 %; 27 -> 27.
2000+ (n 32) 12.295/1.293 -> 12.281/1.122; 43.8 -> 43.8 %; 11 -> 11.
Means are dominated by the few wrong frames; medians are the precision measure.

## Run score vs baselines (gate2 in the run)
ca49f4 4111 (0.8222, final 49.332, 93.2 % answered, 0 wrong); 29d0a8 4036 (0.8072); b05674 4013 (0.8026).
This run's own "none" is 4058 (+45 over b05674 with the same settings): run-to-run variation; the chain's own gain is +53 (4058 -> 4111).

## Offset and scatter (m; frames within 4σ under none, the same frames for both)
| band | n | σ med | none mean E/N | none SD E/N | all mean E/N | all SD E/N |
|---|---|---|---|---|---|---|
| 100-600 | 187 | 9.1 | +6.33 / +2.58 | 5.44 / 4.63 | +6.45 / +2.65 | 5.09 / 4.09 |
| 600-1200 | 152 | 14.0 | +5.43 / +1.24 | 10.33 / 7.72 | +4.63 / +1.42 | 11.97 / 6.85 |
| 1200-2000 | 110 | 22.6 | +1.08 / +2.46 | 22.71 / 22.46 | +1.91 / +1.33 | 19.97 / 23.70 |
| 2000+ | 28 | 30.9 | -16.70 / +14.64 | 34.46 / 20.49 | -16.90 / +16.10 | 32.46 / 17.61 |

## v_consensus_spread_m as uncertainty (479 frames with >= 2 positions; 463 answered, 127 > 1σ)
Spearman with err_m 0.484, with err in σ 0.179. AUC for answered > 1σ: spread 0.566; v_inliers 0.690; E 0.612; v_pnp_rmse_px 0.559.
Quartiles of spread (median m): 0.89 / 2.43 / 5.95 / 19.29 -> > 1σ 28.3 / 19.2 / 28.6 / 40.8 %.

## Time (s per frame, 500 frames)
| | median | p95 | max | mean |
|---|---|---|---|---|
| ca49f4 total | 4.86 | 12.57 | 29.05 | 5.92 |
| b05674 total | 4.69 | 11.04 | 29.10 | 5.60 |
| ca49f4 verify | 0.663 | 3.723 | 8.879 | 0.951 |
| b05674 verify | 0.149 | 3.453 | 7.466 | 0.475 |
| v_refine | 0.014 | 0.027 | 0.041 | 0.015 |
| v_recentre | 0.160 | 0.275 | 0.518 | 0.155 |
| v_consensus | 0.318 | 0.568 | 1.045 | 0.315 |
Hard timeouts 1 / 1. Consensus passes skipped 0. Refine accepted 390 / 487; recentre kept 112 / 487.
