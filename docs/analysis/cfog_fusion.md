# CFOG fusion rule, offline on the saved pools

Branch `analysis/cfog-fusion` (from main ca204de). Read-only: no GPU, no pipeline change. Facts only; n beside every number.

**Question.** The verify list is the first 10 of the fused order z_dino + 2.0 · z_cfog over the 50-candidate DINOv2 pool
(geoloc/coarse/cfog_rerank.py). How often does it drop a truth the pool had, and do other fusion rules keep more truths in the list?

**Data.** The per-frame pools saved by the runs (per_image.parquet: `dino_candidates` = rank, centre, DINOv2 score and raw CFOG score of
all K candidates; `cfog_order`; `verify_checks` = inliers and verified flag of every candidate verify matched):

| set | run | config | frames |
|---|---|---|---|
| high | d975c3 | t8k_w8b | 500 (498 with a pool) |
| high_rep | e1620b | t8k_w8b (+ PnP dump) | 500 |
| d1 | ecb016 | final | 500 |
| d1_rep | 75f215 | final (+ PnP dump) | 500 (499 with a pool) |
| syn | 3b2da4 | t8k_w8b on synthetic Pokhran-3 (geom_syn_pokhran3) | 500 (497 with a pool) |

Truth candidate = the bench definition (bench/metrics/frames.py): a candidate within 8 sigma_m of the truth; a list's truth position is the
first such candidate in it. Rules, the fit of (e) and the early-exit check count are defined in the docstring of
`scripts/analysis/cfog_fusion.py`. Rule (e) is fitted on one set and scored only on the others; the synthetic Pokhran-3 frames lie on the
**same map as high**, so "fit syn → score high" is out of sample in frames and labels but not in site. (a)–(d) have no fitted parameter
(alpha 2.0 is the served value, alpha 1 in (d) and N = 3, 5 in (c) fixed in advance).

```bash
PYTHONPATH= /home/soumya/INTER_IIT/interiit15.0/.venv/bin/python scripts/analysis/cfog_fusion.py --root /home/soumya/INTER_IIT/interiit15.0 \
    --run high=d975c3:configs/datasets/ideaforge_high.yaml --run high_rep=e1620b:configs/datasets/ideaforge_high.yaml \
    --run d1=ecb016:configs/datasets/ideaforge_d1.yaml --run d1_rep=75f215:configs/datasets/ideaforge_d1.yaml \
    --run syn=3b2da4:configs/datasets/syn_pokhran3.yaml --doc docs/analysis/cfog_fusion.md            # CPU, ~10 s
```

Tests: tests/test_cfog_fusion.py (rule (a) = the served rerank, the union keeps DINOv2 top-N and the total, rank fusion with unscored
CFOG, margin-alpha limits, truth position and early-exit bounds, the fit recovers a planted margin rule).

## Results

<!-- cfog_fusion:start -->
### Check: the saved numbers reproduce the run

| set | run | frames | frames with a pool | alpha | served order reproduced | DINOv2 truth rank = bench | fused truth rank = bench |
|---|---|---|---|---|---|---|---|
| high | d975c3 | 500 | 498 | 2.0 | 498 / 498 | 500 / 500 | 500 / 500 |
| high_rep | e1620b | 500 | 500 | 2.0 | 500 / 500 | 500 / 500 | 500 / 500 |
| d1 | ecb016 | 500 | 500 | 2.0 | 500 / 500 | 500 / 500 | 500 / 500 |
| d1_rep | 75f215 | 500 | 499 | 2.0 | 499 / 499 | 500 / 500 | 500 / 500 |
| syn | 3b2da4 | 500 | 497 | 2.0 | 497 / 497 | 500 / 500 | 500 / 500 |

### 0. Ceiling, high (d975c3): truth in the DINOv2 pool 478 of 500; not in the verify list (fused top 10) 5; brought into the top 10 from DINOv2 rank > 10: 5

| set | frame | alt (m) | DINOv2 rank | fused rank | raw CFOG rank | dz = z1 - z2 |
|---|---|---|---|---|---|---|
| high | 5a4435ed1b9b | 1512 | 9.0 | 26.0 | 34.0 | 0.21 |
| high | fe8a7e58b1bc | 1057 | 6.0 | 44.0 | 48.0 | 0.43 |
| high | 56f674de51a2 | 1503 | 20.0 | 14.0 | 14.0 | 0.71 |
| high | 15ec9090632e | 1056 | 1.0 | 18.0 | 47.0 | 2.11 |
| high | 31717c069f37 | 1366 | 1.0 | 11.0 | 42.0 | 0.34 |

Brought in:

| set | frame | alt (m) | DINOv2 rank | fused rank | raw CFOG rank | dz = z1 - z2 |
|---|---|---|---|---|---|---|
| high | ed42c39e2d2a | 1377 | 21.0 | 5.0 | 2.0 | 0.58 |
| high | 723973282431 | 1524 | 13.0 | 1.0 | 1.0 | 0.14 |
| high | 8656a9ee7796 | 2016 | 14.0 | 2.0 | 2.0 | 0.34 |
| high | 9efcffdf301b | 2016 | 11.0 | 1.0 | 1.0 | 0.29 |
| high | 449b8713df64 | 2015 | 12.0 | 1.0 | 1.0 | 0.37 |

### 0. Ceiling, high_rep (e1620b): truth in the DINOv2 pool 480 of 500; not in the verify list (fused top 10) 5; brought into the top 10 from DINOv2 rank > 10: 5

| set | frame | alt (m) | DINOv2 rank | fused rank | raw CFOG rank | dz = z1 - z2 |
|---|---|---|---|---|---|---|
| high_rep | 5a4435ed1b9b | 1512 | 9.0 | 26.0 | 34.0 | 0.21 |
| high_rep | fe8a7e58b1bc | 1057 | 6.0 | 44.0 | 48.0 | 0.43 |
| high_rep | 56f674de51a2 | 1503 | 20.0 | 14.0 | 14.0 | 0.71 |
| high_rep | 15ec9090632e | 1056 | 1.0 | 18.0 | 47.0 | 2.11 |
| high_rep | 31717c069f37 | 1366 | 1.0 | 11.0 | 42.0 | 0.34 |

Brought in:

| set | frame | alt (m) | DINOv2 rank | fused rank | raw CFOG rank | dz = z1 - z2 |
|---|---|---|---|---|---|---|
| high_rep | ed42c39e2d2a | 1377 | 21.0 | 5.0 | 2.0 | 0.58 |
| high_rep | 723973282431 | 1524 | 13.0 | 1.0 | 1.0 | 0.14 |
| high_rep | 8656a9ee7796 | 2016 | 14.0 | 2.0 | 2.0 | 0.34 |
| high_rep | 9efcffdf301b | 2016 | 11.0 | 1.0 | 1.0 | 0.29 |
| high_rep | 449b8713df64 | 2015 | 12.0 | 1.0 | 1.0 | 0.37 |

### 0. Ceiling, d1 (ecb016): truth in the DINOv2 pool 477 of 500; not in the verify list (fused top 10) 13; brought into the top 10 from DINOv2 rank > 10: 17

| set | frame | alt (m) | DINOv2 rank | fused rank | raw CFOG rank | dz = z1 - z2 |
|---|---|---|---|---|---|---|
| d1 | e644b638ba1a | 100 | 7.0 | 16.0 | 34.0 | 0.13 |
| d1 | f235dc83ba97 | 350 | 18.0 | 12.0 | 14.0 | 0.12 |
| d1 | fd9783d83914 | 110 | 48.0 | 30.0 | 16.0 | 1.09 |
| d1 | 586921f20f33 | 109 | 23.0 | 24.0 | 22.0 | 0.03 |
| d1 | a0c0b0fa1711 | 100 | 30.0 | 33.0 | 35.0 | 0.05 |
| d1 | 2ab6f41eec69 | 300 | 26.0 | 11.0 | 5.0 | 0.75 |
| d1 | 77392dcd5fa8 | 120 | 5.0 | 31.0 | 44.0 | 3.08 |
| d1 | 9f1fc84cde14 | 350 | 26.0 | 22.0 | 16.0 | 0.01 |
| d1 | d83274e17f26 | 109 | 10.0 | 12.0 | 20.0 | 1.43 |
| d1 | a4c69e1fb8a3 | 107 | 29.0 | 12.0 | 3.0 | 0.15 |
| d1 | 2cafb897f9f5 | 350 | 15.0 | 18.0 | 18.0 | 0.44 |
| d1 | b5712ec65420 | 133 | 7.0 | 22.0 | 35.0 | 0.24 |
| d1 | 60cc76048776 | 100 | 17.0 | 19.0 | 30.0 | 0.48 |

Brought in:

| set | frame | alt (m) | DINOv2 rank | fused rank | raw CFOG rank | dz = z1 - z2 |
|---|---|---|---|---|---|---|
| d1 | be5b8f3c7c77 | 109 | 45.0 | 8.0 | 1.0 | 1.39 |
| d1 | 5272f17f1ae0 | 110 | 34.0 | 7.0 | 4.0 | 0.80 |
| d1 | 43d773661c8b | 121 | 29.0 | 2.0 | 1.0 | 0.44 |
| d1 | da20c60eb75f | 148 | 15.0 | 10.0 | 18.0 | 0.56 |
| d1 | 325e2578fa90 | 107 | 26.0 | 5.0 | 1.0 | 2.31 |
| d1 | c2709578f935 | 350 | 12.0 | 9.0 | 1.0 | 0.64 |
| d1 | 532d401b7c14 | 109 | 39.0 | 8.0 | 2.0 | 0.33 |
| d1 | 921453e7dbb9 | 109 | 18.0 | 5.0 | 6.0 | 0.41 |
| d1 | 57f3e1efe30b | 144 | 18.0 | 10.0 | 6.0 | 0.43 |
| d1 | 9ac89491b1fc | 109 | 14.0 | 1.0 | 1.0 | 1.38 |
| d1 | 04008516161a | 104 | 47.0 | 3.0 | 1.0 | 2.39 |
| d1 | 2e1fe9fd5b0c | 147 | 21.0 | 5.0 | 1.0 | 0.25 |
| d1 | e2a8628cffd6 | 107 | 48.0 | 2.0 | 1.0 | 0.79 |
| d1 | 7a9e018a735e | 350 | 13.0 | 5.0 | 9.0 | 0.06 |
| d1 | 085ccaa57d57 | 109 | 18.0 | 1.0 | 1.0 | 1.22 |
| d1 | d7f9771e6e13 | 109 | 11.0 | 1.0 | 1.0 | 1.27 |
| d1 | b0c214864825 | 149 | 48.0 | 6.0 | 2.0 | 0.35 |

### 0. Ceiling, d1_rep (75f215): truth in the DINOv2 pool 476 of 500; not in the verify list (fused top 10) 13; brought into the top 10 from DINOv2 rank > 10: 17

| set | frame | alt (m) | DINOv2 rank | fused rank | raw CFOG rank | dz = z1 - z2 |
|---|---|---|---|---|---|---|
| d1_rep | e644b638ba1a | 100 | 7.0 | 16.0 | 34.0 | 0.13 |
| d1_rep | f235dc83ba97 | 350 | 18.0 | 12.0 | 14.0 | 0.12 |
| d1_rep | fd9783d83914 | 110 | 48.0 | 30.0 | 16.0 | 1.09 |
| d1_rep | 586921f20f33 | 109 | 23.0 | 24.0 | 22.0 | 0.03 |
| d1_rep | a0c0b0fa1711 | 100 | 30.0 | 33.0 | 35.0 | 0.05 |
| d1_rep | 2ab6f41eec69 | 300 | 26.0 | 11.0 | 5.0 | 0.75 |
| d1_rep | 77392dcd5fa8 | 120 | 5.0 | 31.0 | 44.0 | 3.08 |
| d1_rep | 9f1fc84cde14 | 350 | 26.0 | 22.0 | 16.0 | 0.01 |
| d1_rep | d83274e17f26 | 109 | 10.0 | 12.0 | 20.0 | 1.43 |
| d1_rep | a4c69e1fb8a3 | 107 | 29.0 | 12.0 | 3.0 | 0.15 |
| d1_rep | 2cafb897f9f5 | 350 | 15.0 | 18.0 | 18.0 | 0.44 |
| d1_rep | b5712ec65420 | 133 | 7.0 | 22.0 | 35.0 | 0.24 |
| d1_rep | 60cc76048776 | 100 | 17.0 | 19.0 | 30.0 | 0.48 |

Brought in:

| set | frame | alt (m) | DINOv2 rank | fused rank | raw CFOG rank | dz = z1 - z2 |
|---|---|---|---|---|---|---|
| d1_rep | be5b8f3c7c77 | 109 | 45.0 | 8.0 | 1.0 | 1.39 |
| d1_rep | 5272f17f1ae0 | 110 | 34.0 | 7.0 | 4.0 | 0.80 |
| d1_rep | 43d773661c8b | 121 | 29.0 | 2.0 | 1.0 | 0.44 |
| d1_rep | da20c60eb75f | 148 | 15.0 | 10.0 | 18.0 | 0.56 |
| d1_rep | 325e2578fa90 | 107 | 26.0 | 5.0 | 1.0 | 2.31 |
| d1_rep | c2709578f935 | 350 | 12.0 | 9.0 | 1.0 | 0.64 |
| d1_rep | 532d401b7c14 | 109 | 39.0 | 8.0 | 2.0 | 0.33 |
| d1_rep | 921453e7dbb9 | 109 | 18.0 | 5.0 | 6.0 | 0.41 |
| d1_rep | 57f3e1efe30b | 144 | 18.0 | 10.0 | 6.0 | 0.43 |
| d1_rep | 9ac89491b1fc | 109 | 14.0 | 1.0 | 1.0 | 1.38 |
| d1_rep | 04008516161a | 104 | 47.0 | 3.0 | 1.0 | 2.39 |
| d1_rep | 2e1fe9fd5b0c | 147 | 21.0 | 5.0 | 1.0 | 0.25 |
| d1_rep | e2a8628cffd6 | 107 | 48.0 | 2.0 | 1.0 | 0.79 |
| d1_rep | 7a9e018a735e | 350 | 13.0 | 5.0 | 9.0 | 0.06 |
| d1_rep | 085ccaa57d57 | 109 | 18.0 | 1.0 | 1.0 | 1.22 |
| d1_rep | d7f9771e6e13 | 109 | 11.0 | 1.0 | 1.0 | 1.27 |
| d1_rep | b0c214864825 | 149 | 48.0 | 6.0 | 2.0 | 0.35 |

### 0. Ceiling, syn (3b2da4): truth in the DINOv2 pool 492 of 500; not in the verify list (fused top 10) 4; brought into the top 10 from DINOv2 rank > 10: 2

| set | frame | alt (m) | DINOv2 rank | fused rank | raw CFOG rank | dz = z1 - z2 |
|---|---|---|---|---|---|---|
| syn | s001686 | 1847 | 1.0 | 14.0 | 32.0 | 1.73 |
| syn | s003901 | 792 | 2.0 | 41.0 | 50.0 | 1.09 |
| syn | s004750 | 1390 | 3.0 | 34.0 | 36.0 | 0.20 |
| syn | s018805 | 114 | 2.0 | 11.0 | 38.0 | 0.05 |

Brought in:

| set | frame | alt (m) | DINOv2 rank | fused rank | raw CFOG rank | dz = z1 - z2 |
|---|---|---|---|---|---|---|
| syn | s006850 | 116 | 23.0 | 4.0 | 1.0 | 0.11 |
| syn | s012431 | 141 | 18.0 | 1.0 | 1.0 | 0.55 |

### e. Fitted (a_max, b, t)

| fitted on | frames | a_max | b | t | fit-set hits / top-1 |
|---|---|---|---|---|---|
| high | 500 | 1.0 | 1.0 | 2.3 | 475 / 460 |
| d1 | 500 | 2.0 | 4.0 | 2.4 | 465 / 401 |
| syn | 500 | 1.0 | 1.0 | 0.5 | 491 / 476 |

### 1-2. Rules

| set | rule | n | in verify list | top-1 | mean position (hits) | checks: mean lower / upper | frames with exact checks |
|---|---|---|---|---|---|---|---|
| d1 | a  z-fusion, top 10 | 500 | 464 (92.8 %) | 401 (80.2 %) | 1.53 | 2.51 / 2.51 | 500 |
| d1 | b  z-fusion, top 15 | 500 | 468 (93.6 %) | 401 (80.2 %) | 1.62 | 2.63 / 3.14 | 437 |
| d1 | c  fused ∪ DINOv2 top-3, total 10 | 500 | 461 (92.2 %) | 401 (80.2 %) | 1.48 | 2.49 / 2.51 | 493 |
| d1 | c  fused ∪ DINOv2 top-3, total 12 | 500 | 468 (93.6 %) | 401 (80.2 %) | 1.62 | 2.63 / 2.76 | 437 |
| d1 | c  fused ∪ DINOv2 top-5, total 10 | 500 | 463 (92.6 %) | 401 (80.2 %) | 1.51 | 2.43 / 2.50 | 472 |
| d1 | c  fused ∪ DINOv2 top-5, total 12 | 500 | 465 (93.0 %) | 401 (80.2 %) | 1.55 | 2.61 / 2.76 | 437 |
| d1 | d  rank fusion, alpha 1, top 10 | 500 | 462 (92.4 %) | 368 (73.6 %) | 1.63 | 2.09 / 2.64 | 396 |
| d1 | e  margin alpha (fit high: 1.0, 1.0, 2.3) | 500 | 458 (91.6 %) | 394 (78.8 %) | 1.45 | 1.92 / 2.56 | 414 |
| d1 | e  margin alpha (fit syn: 1.0, 1.0, 0.5) | 500 | 455 (91.0 %) | 392 (78.4 %) | 1.48 | 1.73 / 2.63 | 400 |
| d1_rep | a  z-fusion, top 10 | 500 | 463 (92.6 %) | 400 (80.0 %) | 1.53 | 2.50 / 2.50 | 500 |
| d1_rep | b  z-fusion, top 15 | 500 | 467 (93.4 %) | 400 (80.0 %) | 1.62 | 2.63 / 3.13 | 437 |
| d1_rep | c  fused ∪ DINOv2 top-3, total 10 | 500 | 460 (92.0 %) | 400 (80.0 %) | 1.48 | 2.49 / 2.50 | 493 |
| d1_rep | c  fused ∪ DINOv2 top-3, total 12 | 500 | 467 (93.4 %) | 400 (80.0 %) | 1.62 | 2.63 / 2.76 | 437 |
| d1_rep | c  fused ∪ DINOv2 top-5, total 10 | 500 | 462 (92.4 %) | 400 (80.0 %) | 1.51 | 2.43 / 2.50 | 472 |
| d1_rep | c  fused ∪ DINOv2 top-5, total 12 | 500 | 464 (92.8 %) | 400 (80.0 %) | 1.56 | 2.61 / 2.76 | 437 |
| d1_rep | d  rank fusion, alpha 1, top 10 | 500 | 461 (92.2 %) | 367 (73.4 %) | 1.63 | 2.09 / 2.64 | 395 |
| d1_rep | e  margin alpha (fit high: 1.0, 1.0, 2.3) | 500 | 457 (91.4 %) | 393 (78.6 %) | 1.45 | 1.92 / 2.56 | 415 |
| d1_rep | e  margin alpha (fit syn: 1.0, 1.0, 0.5) | 500 | 454 (90.8 %) | 391 (78.2 %) | 1.48 | 1.73 / 2.63 | 400 |
| high | a  z-fusion, top 10 | 500 | 473 (94.6 %) | 453 (90.6 %) | 1.14 | 2.34 / 2.34 | 500 |
| high | b  z-fusion, top 15 | 500 | 475 (95.0 %) | 453 (90.6 %) | 1.19 | 2.46 / 2.95 | 439 |
| high | c  fused ∪ DINOv2 top-3, total 10 | 500 | 475 (95.0 %) | 453 (90.6 %) | 1.17 | 2.30 / 2.33 | 486 |
| high | c  fused ∪ DINOv2 top-3, total 12 | 500 | 475 (95.0 %) | 453 (90.6 %) | 1.19 | 2.46 / 2.58 | 439 |
| high | c  fused ∪ DINOv2 top-5, total 10 | 500 | 475 (95.0 %) | 453 (90.6 %) | 1.16 | 2.20 / 2.34 | 459 |
| high | c  fused ∪ DINOv2 top-5, total 12 | 500 | 475 (95.0 %) | 453 (90.6 %) | 1.18 | 2.40 / 2.58 | 439 |
| high | d  rank fusion, alpha 1, top 10 | 500 | 475 (95.0 %) | 433 (86.6 %) | 1.21 | 1.92 / 2.42 | 411 |
| high | e  margin alpha (fit d1: 2.0, 4.0, 2.4) | 500 | 474 (94.8 %) | 456 (91.2 %) | 1.14 | 2.12 / 2.36 | 482 |
| high | e  margin alpha (fit syn: 1.0, 1.0, 0.5) | 500 | 474 (94.8 %) | 457 (91.4 %) | 1.08 | 1.56 / 2.38 | 420 |
| high_rep | a  z-fusion, top 10 | 500 | 475 (95.0 %) | 455 (91.0 %) | 1.14 | 2.32 / 2.32 | 500 |
| high_rep | b  z-fusion, top 15 | 500 | 477 (95.4 %) | 455 (91.0 %) | 1.19 | 2.44 / 2.92 | 440 |
| high_rep | c  fused ∪ DINOv2 top-3, total 10 | 500 | 477 (95.4 %) | 455 (91.0 %) | 1.17 | 2.29 / 2.32 | 487 |
| high_rep | c  fused ∪ DINOv2 top-3, total 12 | 500 | 477 (95.4 %) | 455 (91.0 %) | 1.18 | 2.44 / 2.56 | 440 |
| high_rep | c  fused ∪ DINOv2 top-5, total 10 | 500 | 477 (95.4 %) | 455 (91.0 %) | 1.16 | 2.19 / 2.32 | 460 |
| high_rep | c  fused ∪ DINOv2 top-5, total 12 | 500 | 477 (95.4 %) | 455 (91.0 %) | 1.18 | 2.39 / 2.56 | 440 |
| high_rep | d  rank fusion, alpha 1, top 10 | 500 | 477 (95.4 %) | 435 (87.0 %) | 1.21 | 1.92 / 2.40 | 412 |
| high_rep | e  margin alpha (fit d1: 2.0, 4.0, 2.4) | 500 | 476 (95.2 %) | 458 (91.6 %) | 1.13 | 2.12 / 2.34 | 483 |
| high_rep | e  margin alpha (fit syn: 1.0, 1.0, 0.5) | 500 | 476 (95.2 %) | 459 (91.8 %) | 1.08 | 1.56 / 2.36 | 421 |
| syn | a  z-fusion, top 10 | 500 | 488 (97.6 %) | 469 (93.8 %) | 1.11 | 2.19 / 2.19 | 500 |
| syn | b  z-fusion, top 15 | 500 | 490 (98.0 %) | 469 (93.8 %) | 1.16 | 2.32 / 2.78 | 442 |
| syn | c  fused ∪ DINOv2 top-3, total 10 | 500 | 492 (98.4 %) | 469 (93.8 %) | 1.18 | 2.18 / 2.19 | 492 |
| syn | c  fused ∪ DINOv2 top-3, total 12 | 500 | 492 (98.4 %) | 469 (93.8 %) | 1.20 | 2.31 / 2.43 | 442 |
| syn | c  fused ∪ DINOv2 top-5, total 10 | 500 | 491 (98.2 %) | 469 (93.8 %) | 1.16 | 2.10 / 2.19 | 470 |
| syn | c  fused ∪ DINOv2 top-5, total 12 | 500 | 492 (98.4 %) | 469 (93.8 %) | 1.19 | 2.29 / 2.43 | 442 |
| syn | d  rank fusion, alpha 1, top 10 | 500 | 492 (98.4 %) | 456 (91.2 %) | 1.17 | 1.85 / 2.24 | 429 |
| syn | e  margin alpha (fit d1: 2.0, 4.0, 2.4) | 500 | 488 (97.6 %) | 470 (94.0 %) | 1.11 | 2.02 / 2.19 | 487 |
| syn | e  margin alpha (fit high: 1.0, 1.0, 2.3) | 500 | 489 (97.8 %) | 475 (95.0 %) | 1.06 | 1.74 / 2.19 | 452 |

Frames gained / lost against (a) (first 8 characters of the file name, or the synthetic frame number; AGL):

| set | rule | gained vs a | lost vs a |
|---|---|---|---|
| d1 | a  z-fusion, top 10 | - | - |
| d1 | b  z-fusion, top 15 | f235dc83 (350 m), 2ab6f41e (300 m), d83274e1 (109 m), a4c69e1f (107 m) | - |
| d1 | c  fused ∪ DINOv2 top-3, total 10 | - | da20c60e (148 m), 882b1bfd (130 m), 57f3e1ef (144 m) |
| d1 | c  fused ∪ DINOv2 top-3, total 12 | f235dc83 (350 m), 2ab6f41e (300 m), d83274e1 (109 m), a4c69e1f (107 m) | - |
| d1 | c  fused ∪ DINOv2 top-5, total 10 | 77392dcd (120 m) | da20c60e (148 m), 57f3e1ef (144 m) |
| d1 | c  fused ∪ DINOv2 top-5, total 12 | 77392dcd (120 m) | - |
| d1 | d  rank fusion, alpha 1, top 10 | 2ab6f41e (300 m), a4c69e1f (107 m) | da20c60e (148 m), 0a487bfb (350 m), 57f3e1ef (144 m), 7a9e018a (350 m) |
| d1 | e  margin alpha (fit high: 1.0, 1.0, 2.3) | 77392dcd (120 m), d83274e1 (109 m) | be5b8f3c (109 m), 5272f17f (110 m), 325e2578 (107 m), c2709578 (350 m), 532d401b (109 m), 57f3e1ef (144 m), 04008516 (104 m), b0c21486 (149 m) |
| d1 | e  margin alpha (fit syn: 1.0, 1.0, 0.5) | e644b638 (100 m), 77392dcd (120 m), d83274e1 (109 m) | be5b8f3c (109 m), 5272f17f (110 m), da20c60e (148 m), 325e2578 (107 m), c2709578 (350 m), 532d401b (109 m), 921453e7 (109 m), 57f3e1ef (144 m), 04008516 (104 m), 2e1fe9fd (147 m), e2a8628c (107 m), b0c21486 (149 m) |
| d1_rep | a  z-fusion, top 10 | - | - |
| d1_rep | b  z-fusion, top 15 | f235dc83 (350 m), 2ab6f41e (300 m), d83274e1 (109 m), a4c69e1f (107 m) | - |
| d1_rep | c  fused ∪ DINOv2 top-3, total 10 | - | da20c60e (148 m), 882b1bfd (130 m), 57f3e1ef (144 m) |
| d1_rep | c  fused ∪ DINOv2 top-3, total 12 | f235dc83 (350 m), 2ab6f41e (300 m), d83274e1 (109 m), a4c69e1f (107 m) | - |
| d1_rep | c  fused ∪ DINOv2 top-5, total 10 | 77392dcd (120 m) | da20c60e (148 m), 57f3e1ef (144 m) |
| d1_rep | c  fused ∪ DINOv2 top-5, total 12 | 77392dcd (120 m) | - |
| d1_rep | d  rank fusion, alpha 1, top 10 | 2ab6f41e (300 m), a4c69e1f (107 m) | da20c60e (148 m), 0a487bfb (350 m), 57f3e1ef (144 m), 7a9e018a (350 m) |
| d1_rep | e  margin alpha (fit high: 1.0, 1.0, 2.3) | 77392dcd (120 m), d83274e1 (109 m) | be5b8f3c (109 m), 5272f17f (110 m), 325e2578 (107 m), c2709578 (350 m), 532d401b (109 m), 57f3e1ef (144 m), 04008516 (104 m), b0c21486 (149 m) |
| d1_rep | e  margin alpha (fit syn: 1.0, 1.0, 0.5) | e644b638 (100 m), 77392dcd (120 m), d83274e1 (109 m) | be5b8f3c (109 m), 5272f17f (110 m), da20c60e (148 m), 325e2578 (107 m), c2709578 (350 m), 532d401b (109 m), 921453e7 (109 m), 57f3e1ef (144 m), 04008516 (104 m), 2e1fe9fd (147 m), e2a8628c (107 m), b0c21486 (149 m) |
| high | a  z-fusion, top 10 | - | - |
| high | b  z-fusion, top 15 | 56f674de (1503 m), 31717c06 (1366 m) | - |
| high | c  fused ∪ DINOv2 top-3, total 10 | 15ec9090 (1056 m), 31717c06 (1366 m) | - |
| high | c  fused ∪ DINOv2 top-3, total 12 | 15ec9090 (1056 m), 31717c06 (1366 m) | - |
| high | c  fused ∪ DINOv2 top-5, total 10 | 15ec9090 (1056 m), 31717c06 (1366 m) | - |
| high | c  fused ∪ DINOv2 top-5, total 12 | 15ec9090 (1056 m), 31717c06 (1366 m) | - |
| high | d  rank fusion, alpha 1, top 10 | 15ec9090 (1056 m), 31717c06 (1366 m) | - |
| high | e  margin alpha (fit d1: 2.0, 4.0, 2.4) | 15ec9090 (1056 m) | - |
| high | e  margin alpha (fit syn: 1.0, 1.0, 0.5) | 15ec9090 (1056 m), 31717c06 (1366 m) | ed42c39e (1377 m) |
| high_rep | a  z-fusion, top 10 | - | - |
| high_rep | b  z-fusion, top 15 | 56f674de (1503 m), 31717c06 (1366 m) | - |
| high_rep | c  fused ∪ DINOv2 top-3, total 10 | 15ec9090 (1056 m), 31717c06 (1366 m) | - |
| high_rep | c  fused ∪ DINOv2 top-3, total 12 | 15ec9090 (1056 m), 31717c06 (1366 m) | - |
| high_rep | c  fused ∪ DINOv2 top-5, total 10 | 15ec9090 (1056 m), 31717c06 (1366 m) | - |
| high_rep | c  fused ∪ DINOv2 top-5, total 12 | 15ec9090 (1056 m), 31717c06 (1366 m) | - |
| high_rep | d  rank fusion, alpha 1, top 10 | 15ec9090 (1056 m), 31717c06 (1366 m) | - |
| high_rep | e  margin alpha (fit d1: 2.0, 4.0, 2.4) | 15ec9090 (1056 m) | - |
| high_rep | e  margin alpha (fit syn: 1.0, 1.0, 0.5) | 15ec9090 (1056 m), 31717c06 (1366 m) | ed42c39e (1377 m) |
| syn | a  z-fusion, top 10 | - | - |
| syn | b  z-fusion, top 15 | s001686 (1847 m), s018805 (114 m) | - |
| syn | c  fused ∪ DINOv2 top-3, total 10 | s001686 (1847 m), s003901 (792 m), s004750 (1390 m), s018805 (114 m) | - |
| syn | c  fused ∪ DINOv2 top-3, total 12 | s001686 (1847 m), s003901 (792 m), s004750 (1390 m), s018805 (114 m) | - |
| syn | c  fused ∪ DINOv2 top-5, total 10 | s001686 (1847 m), s003901 (792 m), s004750 (1390 m), s018805 (114 m) | s018013 (1447 m) |
| syn | c  fused ∪ DINOv2 top-5, total 12 | s001686 (1847 m), s003901 (792 m), s004750 (1390 m), s018805 (114 m) | - |
| syn | d  rank fusion, alpha 1, top 10 | s001686 (1847 m), s003901 (792 m), s004750 (1390 m), s018805 (114 m) | - |
| syn | e  margin alpha (fit d1: 2.0, 4.0, 2.4) | - | - |
| syn | e  margin alpha (fit high: 1.0, 1.0, 2.3) | s001686 (1847 m), s018805 (114 m) | s006850 (116 m) |

<!-- cfog_fusion:end -->

## Notes

- **Reproduction.** On every set the served fused order is reproduced from the saved numbers for every frame with a pool
  (498 / 500 / 500 / 499 / 497), and the bench's DINOv2 and fused truth ranks for all 500 frames of each set.
- **Ceiling (rule a).** Truth in the DINOv2 pool but not in the verify list: high 5 (both runs, the same 5 frames), d1 13 (both runs, the
  same 13), syn 4. Of these, DINOv2 rank <= 10: high 4 of 5 (two at DINOv2 rank 1: 15ec9090, dz 2.11, and 31717c06, dz 0.34), d1 4 of 13,
  syn 4 of 4 (DINOv2 rank 1–3). The reverse, truth brought into the list from DINOv2 rank > 10: high 5, d1 17, syn 2. Lost / brought in:
  high 5 / 5, d1 13 / 17, syn 4 / 2.
- **Fixed rules (b–d) against (a), verify-list hits.** high: +2 for each of b, c (all four), d (d975c3 473 → 475; e1620b 475 → 477): the
  same 2 frames in both runs for c and d (15ec9090, 31717c06), 56f674de and 31717c06 for b. d1: b and c(top-3, 12) +4, c(top-5, 12) +1,
  c(top-3, 10) −3, c(top-5, 10) −1, d −2 (2 gained, 4 lost). syn: b +2, c +3 / +4, d +4.
  The two runs of each real set give the same changes against their own (a). Their (a) differs by 2 frames on high (473 / 475) and 1 on
  d1 (464 / 463); d975c3 has 2 frames without a pool and 75f215 has 1.
- **Top-1.** b and c leave the first candidate unchanged by construction (same fused order). d lowers top-1 on every set: d1 401 → 368,
  high 453 → 433, syn 469 → 456.
- **Margin alpha (e), out of site.** The fitted values differ by fit set: high (1.0, 1.0, 2.3), d1 (2.0, 4.0, 2.4), syn (1.0, 1.0, 0.5).
  Scored on d1 (fit high / fit syn): hits 464 → 458 / 455, top-1 401 → 394 / 392; it loses 8 / 12 frames that (a) brought in from far down
  the DINOv2 order and gains 2 / 3. Scored on high (fit d1 / fit syn): hits 473 → 474 / 474, top-1 453 → 456 / 457. Scored on syn (fit d1 /
  fit high, the latter same map): hits 488 → 488 / 489, top-1 469 → 470 / 475.
- **Candidates checked.** (a) is exact (the run's own checks): mean 2.51 (d1), 2.34 (high), 2.19 (syn) per frame. For the other rules
  candidates the run never matched are unknown, so only bounds exist (lower = stops at the first unknown, upper = goes on); exact for
  395–493 of 500 frames depending on the rule. Longer lists (b, c total 12) raise the upper bound by 0.2–0.6 per frame; their extra
  candidates are only matched when no earlier candidate exits.
- Rules were not chosen on the set they are scored on: (a)–(d) have no fitted parameter; (e) is fitted on another set.
