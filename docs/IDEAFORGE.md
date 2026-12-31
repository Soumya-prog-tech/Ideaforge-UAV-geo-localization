# ideaforge d1 benchmark

500 thermal frames (320 x 256, 16-bit raw counts) over one Pleiades Neo tile (6 bands, 0.3 m, EPSG:32643, about 19 km2 of valid imagery).
Given by ideaforge: `lat/lon_gtruth` is the **drone position** (the scored truth) and `alt` is the **height above ground**.
Loader and column meaning: `geoloc/io/ideaforge.py`; profile: `configs/datasets/ideaforge.yaml`; camera: `configs/cameras_ideaforge.yaml`.
Results: the main `benchmarks/results_full.csv` (full log, `dataset` column = `ideaforge`) and `benchmarks/results.csv` (readable table: the numbered ideaforge experiments, and for ideaforge also its `--name` variant runs, which show their overrides as the change). Before 2026-11-02 they were kept in `results_ideaforge*.csv`; those rows were moved into the main files.

## Best pipeline so far: profile `configs/profiles/ideaforge_f4.yaml`
F4 = V6 level rule + Q4 query transform (`nce_place_384+coral_frame`) + the fine-tuned XoFTR fine stage (CLAHE frames for the fine stage only): accuracy score (decide) 0.9077 on `ideaforge_dev`
(run `EXP-060+F4_v6_q4_xoftr_ft`). Run it with `python scripts/benchmark.py --dataset ideaforge --set ideaforge_dev --override configs/profiles/ideaforge_f4.yaml --name <name> --stages coarse,croptta,verify,confidence,decide --modules ...`
(the file header lists what it needs: the Q4 transform weights, `images_clahe/`, the XoFTR checkpoint with its Hugging Face revision and SHA-256).

## Data preparation (nothing is committed: data/ is ignored)
```
uv run python -m geoloc.io.ideaforge prepare-images   # undistort, re-centre the principal point, 1-99 % stretch to 8 bit
uv run python -m geoloc.io.ideaforge prepare-sat      # 6-band uint16 tile -> 8-bit RGB GeoTIFF (bands 1-3; 2-98 % stretch per band)
uv run python -m geoloc.io.ideaforge prepare-map      # O1: UTM COGs at 0.3 m with overviews
uv run python -m geoloc.io.ideaforge build            # meta table
uv run python scripts/make_priors.py --dataset ideaforge
uv run python scripts/encode_map.py --site ideaforge_small_sat --cells 4 8 16 32
```
The map is never converted to PNG: tile -> 8-bit RGB GeoTIFF -> COGs (0.3 m, overviews 0.6 ... m) -> DINOv2 feature levels.

## Attitude and camera
The pipeline rectifies a tilted frame to a straight-down view (`geoloc.normalize`: `tilt_pitch_deg`, `tilt_roll_deg` of the meta row) and
anchors the output on the point below the camera, so the answer is the drone position. For a nadir frame this is the image-centre point
as before (Thermal-UAV output is byte-identical). The lens distortion (Brown, k1 -0.257) is removed when the frames are prepared.
Conventions (heading = yaw + 180 deg - grid convergence; pitch sign -1; roll sign +1) were checked by `scripts/check_ideaforge_conventions.py`:
gradient correlation of the rectified frame with the satellite at the reported pose. Heading 180 deg beats 0 / 90 / 270; pitch -1 beats +1
about 5x; on frames with |roll| > 5 deg the chosen roll sign scores 0.096 against 0.035 (wins on 81 % of the frames). The absolute scores are low (about 0.1: no search).

## Split
500 m spatial blocks of the drone position are the groups (14). 4 blocks (123 frames, 25 %) are held out (`split = test`, locked: `--confirm-test`),
chosen once by `scripts/make_ideaforge_split.py` from position and altitude only. The other 377 frames (`ideaforge_dev`) are for tuning.
Neighbouring blocks touch, so a held-out frame at a block edge can overlap a tuning scene a little.

## Results so far (ideaforge_dev, 377 frames, score under the PS rules)
| experiment | change | score | recall@10 | verified |
|---|---|---|---|---|
| EXP-060 | EXP-055 pipeline | 37.7 % | 67.4 % | 35.5 % |
| EXP-061 | + adaptive matching resolution | 37.7 % | 67.4 % | 33.4 % |
| EXP-062 | + coarse levels 8/16/32 m (Kaggle T4) | 34.5 % | 62.1 % | 31.0 % |

Verification: every verified answer is within 100 m of the truth. Of the frames with the true place among the 5 checked candidates, 55 % verify; 87 of 239 have
zero inliers there, mostly below 150 m (about half of those frames) while all frames at 200-300 m verify.
