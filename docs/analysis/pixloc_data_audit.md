# Data audit: synthetic Pokhran sets for a PixLoc-style refinement network

Script: `scripts/analysis/pixloc_data_audit.py` (inventory, geometry, coverage, dists, loadtime, lists). Downloads and outputs:
/media/soumya/Windows-SSD/geoloc/pixloc_audit (dl/, inventory.json, geometry/, coverage/, dists.csv, loadtime.csv, lists/).

## 1. Inventory
| repo (dataset, private) | shards | maps/ | other |
|---|---|---|---|
| ideaforge-pokhran-generated-dataset-3 (201a8aa) | 20 x 1000 samples, 3.43 GB | pan_mosaic_056.tif 3.54 GB, _lwir_day 2.74 GB | metadata.csv 5.2 MB, camera.json, README |
| ideaforge-pokhran-generated-dataset-4 (e122a0b) | 20 x 1000 samples, 3.41 GB | pan_mosaic2_056.tif 3.15 GB, _lwir_day 2.52 GB | same |
| pokhran-thermal-maps-7-scenes (0dbac66) | - | 7 x *_lwir_day.tif, 4.31 GB | previews, README |

- Shard k = samples k*1000 .. k*1000+999: ir/NNNNNN.png (uint16 counts), pan/NNNNNN.png (uint8); metadata row i = sample i.
- metadata.csv (29 columns): image_ir, image_pan, lat, lon (deg; the CAMERA position, see 2), alt_m (m above flat ground h = 0),
  yaw_deg (0-360, from true north), pitch_deg, roll_deg (wrapped to [0, 360)), condition (all "day"), map_x, map_y (= UTM 42N of lat, lon,
  max diff 1 mm), gsd_m_px, c_{tl,tr,br,bl}_{lat,lon} (footprint corners), donor (real frame index), style_L/a/h/sd/noise/blur/lam,
  level_factor (1-32).
- camera.json identical in both: 320x256, K fx 202.405 fy 202.303 cx 163.490 cy 121.688, k1 -0.27759 k2 0.06491 p1 0.00086 p2 -0.00014 k3 0;
  mount rotation 0, no mirror; attitude R = Rz(yaw) Ry(pitch) Rx(roll), body FRD -> NED.
- Maps: EPSG:32642, 0.56 m. PAN uint16 (stretch p2/p98 522/809 in ds3, 561/788 in ds4), tiled 512, deflate, NO overviews.
  _lwir_day uint8, tiled 256, overviews 2-64. ds3 mosaic 60375 x 92838 px, ds4 97932 x 90391 px.
- 7 scenes: uint8, nodata 0, tiled 512, no overviews; 268453231, 2684532111, 2684532121, 2684532171 on the ds3 mosaic grid (same origin
  phase 0.456 / 0.429 m); 2684532131, 2684532221, 268703331 on the ds4 grid (0.299 / 0.446 m).
- Realism version: per dataset (README / camera.json), not per sample: ds3 v1, obscure 1.0; ds4 v2, obscure 1.5.

## 2. Geometry (200 samples, 100 per dataset, seed 0, from shards 12, 13 (ds3) and 01, 08 (ds4))
Our projection code (geoloc.synth.render, attitude.camera_to_world), their camera and ground (flat, h = 0). Shift = phase correlation of
gradient images, px; NCC = gradient NCC.

| variant vs pan/*.png | shift median | p90 | max | NCC median |
|---|---|---|---|---|
| camera at (lat, lon), grid convergence applied | 0.093 | 0.195 | 0.462 | 0.981 |
| same, no grid convergence | 0.473 | 0.927 | 1.828 | 0.538 |
| (lat, lon) = image-centre ground point | 28.8 | 50.2 | 154.3 | 0.074 |
| yaw + 180 (control) | 42.4 | 99.7 | 600.7 | -0.006 |

Per band (stated convention): 100-600 n 77: 0.102 / 0.191 / 0.334 px, NCC 0.985; 600-1200 n 38: 0.066 / 0.145 / 0.234, 0.980;
1200-2000 n 42: 0.107 / 0.271 / 0.462, 0.976; 2000-3000 n 43: 0.106 / 0.191 / 0.279, 0.980.

## 5. Thermal geometry (same 200 samples, stated convention)
| ir/*.png vs | shift median | p90 | max | NCC median |
|---|---|---|---|---|
| the dataset's own *_lwir_day.tif | 0.162 | 0.315 | 0.787 | 0.657 |
| the 7-scenes file with the most valid pixels | 0.160 | 0.324 | 6.951 | 0.676 |
Per band vs 7 scenes: 100-600 0.142 / 0.311 / 6.951 px, NCC 0.792; 600-1200 0.144 / 0.349 / 0.515, 0.675; 1200-2000 0.230 / 0.374 / 0.817,
0.535; 2000-3000 0.150 / 0.269 / 0.525, 0.513.
The 6.95 px case: ds4 sample 1409, where the 7-scenes pick was 2684532121 (an older ds3-group scene overlapping the ds4 area); ds4's mosaic
took those pixels from another scene (own map vs that scene file: NCC 0.28). Against its own map the sample gives 0.23 px, NCC 0.88.
Own map vs 7-scenes file at the same pose: median 0.019 px, NCC 0.980.

## 3. Coverage and split (40 000 samples)
Block = 1 km UTM block of the footprint centroid (mean of the 4 corners); 1885 blocks, seed 0 permutation: 1508 train / 188 val / 189 test.
Real high footprints: edge pixels cast to flat ground, camera placed so the image centre meets the truth (alt, attitude, grid convergence).
Footprint overlaps: ds3 5131 samples overlap a real high frame (4498 a held-out one: train 3578, val 378, test 542); ds4 0.
Median footprint area: 0.38 km2 (100-600), 2.83 (600-1200), 10.5 (1200-2000), 26.8 (2000-3000).

## 4. Distributions
| | ds3 | ds4 |
|---|---|---|
| altitude min / p5 / median / p95 / max m | 100 / 124 / 818 / 2579 / 2999 | 100 / 134 / 1134 / 2818 / 3000 |
| 100-600 / 600-1200 / 1200-2000 / 2000-3000 % | 35.5 / 26.6 / 21.6 / 16.2 | 29.1 / 22.7 / 18.0 / 30.3 |
| pitch p5 / median / p95 deg | -5.7 / 2.7 / 5.4 | -5.1 / 2.6 / 5.3 |
| roll p5 / median / p95 deg | -15.4 / -2.2 / 16.1 | -14.7 / -0.7 / 16.4 |
| tilt median deg | 7.7 | 8.1 |
| yaw, 12 bins of 30 deg: min-max % | 5.7-11.3 | 5.2-12.4 |
| style_noise / style_blur / style_sd median | 13.1 / 0.3 / 78.7 | 14.8 / 0.5 / 102.8 |
| donors | 500 | 500 |
| realism | v1, obscure 1.0 | v2, obscure 1.5 |

## Training lists (lists/all.csv, lists/clean.csv; 1 km block split)
all (40 000): train 32 113, val 4 177, test 3 710.
clean = all ds4 + ds3 without overlap with any of the 500 real high frames (34 869; ds3 14 869): train 28 014, val 3 727, test 3 128.
Per band (train / val / test): all 100-600 10329 / 1306 / 1280; 600-1200 7907 / 1019 / 934; 1200-2000 6370 / 810 / 741; 2000-3000 7507 / 1042 / 755.
clean 100-600 9380 / 1213 / 1135; 600-1200 6914 / 911 / 792; 1200-2000 5282 / 685 / 575; 2000-3000 6438 / 918 / 626.
Real test sets: only the 140 held-out high frames and the d1 frames (EPSG:32643, outside both synthetic maps).

## 6. Download and load time (local SSD, this laptop)
Downloads: shards 170 MB each in 12-14 s; PAN maps 3.54 GB in 374 s and 3.15 GB in 277 s; lwir maps 231 s and 198 s; 7 scenes 37-73 s each.
Load one example (n 600, 300 per dataset): frame from the tar by member offset + PNG decode 1.0 ms; thermal map patch (footprint bbox + 25 %
margin, at the sample's gsd_m_px, from the *_lwir_day.tif with overviews) 6.5 ms median, 9.8 p90; pose < 0.01 ms; total 7.6 / 11.0 ms.
PAN map patch (no overviews; n 300): median 251 ms, p90 1664 ms; per band median 40 / 219 / 710 / 1684 ms (100-600 ... 2000-3000).
The page cache held about 7 GB during the test (16 GB maps on disk), so part of the reads may have been cached.
Bytes per sample (median): ir 97 KB, pan 69 KB; a pre-cut thermal patch PNG 467 KB (patch side median 870 px).
Totals: 40 000 samples = 6.84 GB of shards (ir alone about 3.9 GB); PAN maps 6.69 GB; lwir maps 5.26 GB; 7 scenes 4.31 GB;
pre-cut patches for 40 000 samples about 18.7 GB.
