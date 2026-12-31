# Refinement training data (PixLoc step 2): example format, loader, checks

Code: `geoloc/refine/` (geometry.py, convert.py, dataset.py), `scripts/refine_data.py` (convert, check, clamp, montage, speed),
`tests/test_refine_data.py` (6 tests). Inputs: the data audit folder (docs/analysis/pixloc_data_audit.md; lists/all.csv, lists/clean.csv,
dl/ds{3,4}/shards, metadata.csv, camera.json, maps/). Output: /media/soumya/Windows-SSD/geoloc/refine_data/v1
(shards/ds{n}_shard_{k}.tar, index.parquet, examples.parquet, manifest.json, check_projection.csv, montage.png).

## Format (one example per source sample, key ds{n}_{idx:06d}, webdataset tar, one output shard per source shard)
- `thermal.png`: the source ir/NNNNNN.png bytes, unchanged (uint16, raw distorted frame; test: byte-identical).
- `map.jpg`: 640 x 640 north-up PAN patch, JPEG 90, from the dataset's own mosaic (pan_mosaic_056 / pan_mosaic2_056), rasterio
  `Resampling.average` read through external overviews (built first: [2..64], average, DEFLATE, 32 s / 42 s, .ovr 1.2 / 1.1 GB; the .tif
  files are unchanged). Stretched with the set's p2/p98 (camera.json) to 1..255; 0 = outside the mosaic.
- GSD: base = max(0.56, 0.8 x nadir GSD (alt / fx)). Centre = centre of the bounding box of the true footprint (raw frame border rays,
  distortion removed exactly, cast to z = 0). Half side needed = (max footprint half-extent + 5 sigma + alt tan 2 deg) x 1.1; if it does
  not fit in 512 x base, GSD = 2 x half / 512 and `coarsened` = true. sigma = bench.metrics.score.sigma_m (official). The GSD is set by
  this 512 rule; the stored patch is 640 x 640 at that GSD (64 px of extra margin per side) so the loader can move its 512 window.
- `json`: key, dataset, idx, realism ("v1 (obscure 1.0)" / "v2 (obscure 1.5)"), split, block, in_all, in_clean, overlaps_real_high,
  overlaps_heldout_high, donor, alt_m, sigma_m, nadir_gsd_m, ground_height_m 0; patch {size 640, crop_size 512, gsd_m, base_gsd_m, coarsened, crs EPSG:32642,
  centre_en, origin_en_top_left_corner, transform (affine), valid_frac, half_needed_m, k_cut, tilt_deg, margin, stretch_counts, jpeg_quality};
  pose_true {C_utm, C_patch_m (e, n from the patch centre, height above z = 0), C_patch_px, R_cam_to_enu, yaw / pitch / roll (pitch, roll
  wrapped to [-180, 180)), grid_convergence_deg, convention}; image_centre_ground_patch_m; footprint_raw_patch_px; camera {K, dist, K_new,
  width, height}; source {repo, member_ir, shard, lat, lon}.
- Pose convention: R = geoloc.geometry.attitude.camera_to_world(yaw, pitch, roll, None, "enu", grid convergence), camera axes x right,
  y down, z forward (the convention checked in the audit, section 2). Patch pixel (x, y) = (e / gsd + 319.5, -n / gsd + 319.5).

## Loader (`geoloc.refine.dataset.RefineDataset`, `collate`)
- thermal: `geoloc.io.frame_prep.prepare_frame` (imported) with configs/serve/r3.yaml serve.stretch_percentiles and serve.clahe:
  undistort to K_new (`geoloc.serve.row.lens_model`), min-max, CLAHE; / 255.
- map: a 512 x 512 crop of the 640 patch, centred to the nearest pixel on the footprint centre (same bounding-box rule as the converter) of
  the PERTURBED initial pose, as inference centres its tile on the PnP pose; clamped inside the patch if needed (crop_clamped). Then the
  optional GSD coarsening, `geoloc.verify.verify.contrast_enhance` (imported) with r3.yaml verify.contrast / verify.clahe; / 255; map_valid.
  The crop's georeference is derived per draw: crop_xy (top-left px in the 640 patch), crop_origin_en (float64 E, N of its top-left
  corner), gsd; C_true and C_init are in crop metres (from the crop centre).
- rays: (H, W, 3) K_new^-1 (u, v, 1), one cached array per camera.
- R_true, C_true; R_init, C_init drawn per call from default_rng([seed, epoch, index]): position uniform in a disc of k sigma
  (k = PerturbConfig.k, default 5, may be a callable epoch -> k: the curriculum hook, with set_epoch), height x U(0.95, 1.05),
  pitch / roll + U(-2, 2) deg, yaw + U(-3, 3) deg; the draws are returned (init_draws).
- Augmentations (AugmentConfig): thermal polarity flip of the raw counts p 0.5 (before the normalisation), gamma U(0.7, 1.4),
  Gaussian noise sd U(0, 0.03), blur p 0.3 sigma U(0.3, 1.2); map gamma U(0.8, 1.25), contrast U(0.8, 1.2), offset U(-0.08, 0.08);
  map GSD coarsening to U(1.2, 2.0) m with p 0.3, applied only when the patch GSD < 1.2 m (pixel grid and georeference unchanged).
- Subsets: split train / val / test (1 km blocks, lists/*.csv), subset "all" or "clean".

## Results
All 40 source shards (40000 examples): converted in 70.6 s wall with 8 workers (560 s CPU, of which map reads 404 s); 12.39 GB,
310 KB / example. Every example is coarsened (see notes); patch GSD median per band: 100-600 m 2.03 m, 600-1200 5.27, 1200-2000 10.09,
2000-3000 15.93; valid fraction of the 640 patch: median 1.0 (0.983 in 2000-3000), min 0.641.

| split | 100-600 | 600-1200 | 1200-2000 | 2000-3000 |
|---|---|---|---|---|
| train | 10329 | 7907 | 6370 | 7507 |
| val | 1306 | 1019 | 810 | 1042 |
| test | 1280 | 934 | 741 | 755 |

"clean" subset: 34869 of 40000.

(a) Projection through the loader (augment off, crop cut around a perturbed pose, k 5): the crop projected into the camera at the TRUE pose
(crop-relative C_true, the crop's own georeference) vs their pan/*.png undistorted to K_new; phase-correlation shift of gradient images and
gradient NCC, 200 random examples (seed 0):

| band | n | shift median px | p90 | max | NCC median |
|---|---|---|---|---|---|
| 100-600 | 63 | 0.076 | 0.198 | 0.323 | 0.854 |
| 600-1200 | 42 | 0.096 | 0.302 | 0.519 | 0.835 |
| 1200-2000 | 46 | 0.137 | 0.288 | 0.676 | 0.841 |
| 2000-3000 | 49 | 0.141 | 0.232 | 0.624 | 0.853 |
| all | 200 | 0.106 | 0.266 | 0.676 | 0.846 |

Median dx, dy 0.012, -0.005 px. NCC is lower than the pilot's 0.915 (512 patch, n 200) because the projected map is now the loader's
CLAHE-enhanced crop, not the raw patch. Same 200: true footprint inside the crop 200 / 200, clamped 0 / 200; the true footprint centre is
5.92 sigma (median; p90 9.18, max 18.39) from the crop centre while the drawn position offset is 3.57 sigma (median; max 4.99): the
attitude / height draws (pitch, roll +-2 deg, yaw +-3 deg, height +-5 %) also move the footprint centre. The true CAMERA is 18.3 sigma
(median; p90 56.9) from the crop centre: camera vs footprint-centre offset of the tilted wide lens (next note).

Clamp (`clamp --draws 5`, every example x 5 draws = 200000): 14 clamped (0.007 %): 13 in 100-600 m, 1 in 1200-2000 m; at most 7.5 px
beyond the 64 px margin.

(b) `montage.png` (16 train examples, 198-2499 m, augment on): prepared frame | 512 crop with the true (green) and initial (red) footprints
of the prepared frame and camera positions.

(c) DataLoader, 4 workers, batch 16, augment on: 352 examples / s (960 examples). Shards 12.39 GB.

## Notes (facts)
- Every example is coarsened: base GSD (0.8 x nadir) x 512 never covers footprint + 5 sigma + tilt shift + 10 %. Patch GSD / nadir GSD
  median 1.368 (n 40000).
- Patch-centring bias (pilot: the patch was centred on the TRUE footprint): removed by the 640 patch + crop around the perturbed pose.
  Test `test_true_camera_in_the_crop_is_spread_by_the_perturbation` (400 draws): per-axis SD of the true camera's crop position within
  20 % of k sigma / 2, correlation with minus the draw > 0.8, crop centre within 0.71 px of the perturbed footprint centre, 0 clamps.
- Footprint centre vs camera: the raw frame's border rays reach about 54 deg (k1 -0.28), so a 2 deg pitch / roll moves the footprint's
  bounding-box centre about 27 m from the camera at 150 m (about 13 m per degree of tilt there).
- `GDAL_CACHEMAX=256` in a rasterio.Env made the same windowed read 625 ms instead of 6 ms (median, n 40); the converter uses the default.
- Map GSD coarsening augmentation applies only to patches with GSD < 1.2 m: 2758 of 40000 (6.9 %), i.e. about 2 % of draws.
