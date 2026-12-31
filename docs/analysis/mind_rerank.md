# MIND in the re-rank and the high-altitude NMS (port of the nano_t8k study)

Source: Vendetta675's local nano_t8k runs, origin/nano-t8k-best commits 1c0a69d and 5ffb374, `docs/LOCAL_T8K_MIND.md` there (fused-score W,
RTX 3050, their own score script). Their findings: fused top-1 CFOG 93.5 % → MIND 97.2 % on 248 held-out frames (9 / 0 discordant), full
pipeline high altitude 47.78 → 48.46 / 60; at ≥ 1000 m NMS radius_frac 0.25 with 80 candidates: top-1 +8 / −0 of 191 frames.
Nothing here is fitted: MIND radius 1, sigma 1.0, alpha 3 and (0.25, 80, 1000 m) are their values, fixed before any of our frames were scored.

## Pipeline options (default off; branch feat/mind-rerank)

| key | values | what it does |
|---|---|---|
| `coarse.rerank.descriptor` | `cfog` (default) / `mind` | the descriptor the re-rank scores the pool with (`geoloc/coarse/cfog_rerank.py`) |
| `coarse.rerank.mind` | `{alpha: 3.0, radius: 1, sigma: 1.0}` | MIND (`geoloc/coarse/mind.py`); its alpha replaces `coarse.cfog.alpha` in the fusion |
| `coarse.high_alt_nms` | `{above_m: 1000, radius_frac: 0.25, k: 80}` | at AGL ≥ above_m: `coarse.nms.radius_frac` = radius_frac and the re-rank pool `coarse.cfog.k` = k |

- MIND uses the same windows, shifts, rotation windows and masked-correlation search as CFOG; only the descriptor changes. It is computed
  batched: the K map windows in one pass, the query canvases the pool needs in another (`cfog_rerank.mind_scores`).
- The names stay CFOG's (`s_cfog_d<d>`, gate signals `cfog_top1_s`, `cfog_top1_fused`, `cfog_top1_rank_dino`, timing `cfog_s`, per_image `cfog` /
  `cfog_order`); `res.rerank_descriptor` and the new per_image column `rerank_descriptor` record which descriptor produced them.
  The gate was not refitted: under MIND these three gate2 inputs carry MIND values.
- `coarse.high_alt_nms` keeps `coarse.nms.top_k` (10): the coarse signals (`n_peaks`, `s2`, `spread_top_m`, ...) and the verify list stay the
  fused top 10. Their hook also set `top_k` to k (80). The smaller radius itself changes which peaks survive NMS, so `s2` etc. can change.
  The option needs the re-rank on (k is its pool); the pipeline checks the keys when it starts.
- Absent keys leave the config hash unchanged (`geoloc/eval/overrides.py` OPTIONAL).
- Tests (`tests/test_mind_rerank.py`): `mind` and `mind_batch` equal their `mind_desc.mind` / `mind_batch` (file kept unchanged at
  `scripts/local_t8k/mind/mind_desc.py`); the batched serve scores equal the per-candidate scores through their `mind`; settings, fusion with the
  MIND alpha, `cfog_order_ok`, the hook below / at / above the altitude, the pipeline applying it per image, the experiment keys.

## Offline comparison of the descriptors (saved pools, CPU)

`scripts/analysis/mind_rerank.py score` / `report`, runs d975c3 (ideaforge_high, w8B) and ecb016 (ideaforge_d1). Method in the script's
docstring. In short: per_image keeps each frame's pool but not each candidate's DINOv2 rotation; the query canvases are rebuilt without
the encoder, every candidate is scored at every rotation, and its rotation window is recovered from the run's own saved CFOG score. Where
several windows match and give different MIND values, "pess" gives the truth candidates the lower and the others the higher MIND value,
"opt" the reverse. Truth candidate: within 8 sigma_m (bench). top-10 = the list verify gets.

### High altitude (d975c3)

<!-- high-descriptor:start -->
Frames with a pool: 498; candidates 23568, CFOG reproduced (a window within 0.0001 of the saved score) 23568, MIND ambiguous (matching windows with different MIND values) 9444; frames with every candidate reproduced 498. CFOG fused order = the run's own order (cfog_order) in 498 of 498 frames. Frames where pess and opt differ: top-1 1, top-10 0.

| band (AGL) | n | truth in pool | top-1 DINOv2 | top-1 CFOG a=2 | top-1 MIND a=3 (pess / opt) | top-10 CFOG | top-10 MIND (pess / opt) | alone top-1 CFOG / MIND (pess / opt) |
|---|---|---|---|---|---|---|---|---|
| all | 498 | 96.0 (478) | 86.1 (429) | 91.0 (453) | 94.0 (468) / 94.2 (469) | 95.0 (473) | 95.8 (477) / 95.8 (477) | 76.3 (380) / 88.4 (440) / 89.6 (446) |
| 0–600 m | 192 | 100.0 (192) | 97.4 (187) | 99.0 (190) | 100.0 (192) / 100.0 (192) | 100.0 (192) | 100.0 (192) / 100.0 (192) | 83.9 (161) / 99.5 (191) / 99.5 (191) |
| 600–1000 m | 116 | 100.0 (116) | 100.0 (116) | 100.0 (116) | 100.0 (116) / 100.0 (116) | 100.0 (116) | 100.0 (116) / 100.0 (116) | 78.4 (91) / 94.8 (110) / 96.6 (112) |
| 1000–2000 m | 158 | 94.3 (149) | 77.2 (122) | 82.3 (130) | 89.2 (141) / 89.9 (142) | 91.1 (144) | 93.7 (148) / 93.7 (148) | 70.9 (112) / 76.6 (121) / 79.1 (125) |
| 2000+ m | 32 | 65.6 (21) | 12.5 (4) | 53.1 (17) | 59.4 (19) / 59.4 (19) | 65.6 (21) | 65.6 (21) / 65.6 (21) | 50.0 (16) / 56.2 (18) / 56.2 (18) |

Gained / lost frames, MIND against CFOG (same frames):

| band (AGL) | n | top-1 gained / lost (pess) | top-10 (pess) | top-1 (opt) | top-10 (opt) |
|---|---|---|---|---|---|
| all | 498 | +16 / −1 | +4 / −0 | +17 / −1 | +4 / −0 |
| 0–600 m | 192 | +2 / −0 | +0 / −0 | +2 / −0 | +0 / −0 |
| 600–1000 m | 116 | +0 / −0 | +0 / −0 | +0 / −0 | +0 / −0 |
| 1000–2000 m | 158 | +12 / −1 | +4 / −0 | +13 / −1 | +4 / −0 |
| 2000+ m | 32 | +2 / −0 | +0 / −0 | +2 / −0 | +0 / −0 |
<!-- high-descriptor:end -->

### d1 (ecb016)

<!-- d1-descriptor:start -->
Frames with a pool: 500; candidates 25000, CFOG reproduced (a window within 0.0001 of the saved score) 25000, MIND ambiguous (matching windows with different MIND values) 9963; frames with every candidate reproduced 500. CFOG fused order = the run's own order (cfog_order) in 500 of 500 frames. Frames where pess and opt differ: top-1 6, top-10 6.

| band (AGL) | n | truth in pool | top-1 DINOv2 | top-1 CFOG a=2 | top-1 MIND a=3 (pess / opt) | top-10 CFOG | top-10 MIND (pess / opt) | alone top-1 CFOG / MIND (pess / opt) |
|---|---|---|---|---|---|---|---|---|
| all | 500 | 95.4 (477) | 77.8 (389) | 80.2 (401) | 83.8 (419) / 85.0 (425) | 92.8 (464) | 92.6 (463) / 93.8 (469) | 51.8 (259) / 70.2 (351) / 73.4 (367) |
| 0–300 m | 410 | 94.4 (387) | 78.0 (320) | 79.8 (327) | 84.1 (345) / 84.9 (348) | 92.2 (378) | 91.2 (374) / 92.7 (380) | 52.7 (216) / 71.7 (294) / 73.9 (303) |
| 300–1000 m | 90 | 100.0 (90) | 76.7 (69) | 82.2 (74) | 82.2 (74) / 85.6 (77) | 95.6 (86) | 98.9 (89) / 98.9 (89) | 47.8 (43) / 63.3 (57) / 71.1 (64) |

Gained / lost frames, MIND against CFOG (same frames):

| band (AGL) | n | top-1 gained / lost (pess) | top-10 (pess) | top-1 (opt) | top-10 (opt) |
|---|---|---|---|---|---|
| all | 500 | +23 / −5 | +4 / −5 | +26 / −2 | +6 / −1 |
| 0–300 m | 410 | +19 / −1 | +1 / −5 | +21 / −0 | +3 / −1 |
| 300–1000 m | 90 | +4 / −4 | +3 / −0 | +5 / −2 | +3 / −0 |
<!-- d1-descriptor:end -->

## NMS radius probe at ≥ 1000 m (GPU)

`scripts/analysis/mind_rerank.py probe` (their `pool_probe.py` approach): per frame of d975c3 at AGL ≥ 1000 m, one coarse correlation, then
NMS + pool for (radius_frac, k) = (0.5, 50) (current) and (0.25, 80), each pool scored with CFOG (alpha 2) and MIND (alpha 3) with the
exact DINOv2 rotations. No verification.

<!-- high-nms:start -->
| NMS radius_frac / pool k | descriptor (alpha) | n | truth in pool | top-1 | top-10 | top-1 vs CFOG 0.5/50 (+/−) | top-10 vs CFOG 0.5/50 (+/−) | median / max re-rank s |
|---|---|---|---|---|---|---|---|---|
| 0.5 / 50 | cfog (2) | 191 | 89.5 (171) | 77.5 (148) | 86.9 (166) | +0 / −0 | +0 / −0 | 0.422 / 0.843 |
| 0.5 / 50 | mind (3) | 191 | 89.5 (171) | 84.8 (162) | 89.0 (170) | +15 / −1 | +4 / −0 | 0.329 / 0.731 |
| 0.25 / 80 | cfog (2) | 191 | 95.3 (182) | 80.6 (154) | 91.6 (175) | +8 / −2 | +9 / −0 | 0.660 / 1.497 |
| 0.25 / 80 | mind (3) | 191 | 95.3 (182) | 87.4 (167) | 94.8 (181) | +22 / −3 | +15 / −0 | 0.561 / 1.577 |

Reproduction: the current setting's pool equals the run's dino_candidates (e, n, order) in 190 of 191 frames. Coarse (encode + correlate + NMS) median 0.79 s.
<!-- high-nms:end -->

## Full runs

| experiment | = | baselines |
|---|---|---|
| `mind_high` | t8k_w8b + MIND | d975c3 / e1620b, gate2 replay 9dccb1 |
| `mind_nms_high` | mind_high + high_alt_nms | the same, and mind_high |
| `mind_d1` | final + MIND | ecb016 / 75f215 |

There is no `mind_nms_d1`: d1 has no frame at ≥ 1000 m (ecb016: AGL 100.0–350.7 m, 500 frames), so the hook would not change one frame.

<!-- full-runs:start -->
(pending)
<!-- full-runs:end -->
