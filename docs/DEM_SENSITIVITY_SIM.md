# DEM sensitivity of the PnP answer (simulation, 2026-12-01)

**Result.** In simulation, a realistic DEM (Copernicus GLO-30: 30 m grid, 2 m vertical noise) removes the flat-ground error on sloped
terrain almost completely and costs at most 0.04 sigma on flat ground. A vertical offset of ±30 m (a wrong DEM datum or take-off height)
does no harm. Two DEM errors do: a long-wavelength **tilt error** acts like an unmodelled slope (0.5° costs about 0.5 sigma at
800–1500 m), and a **misregistration of 60 m or more** matters over short relief such as dunes. Break-even: the DEM is worth turning on
wherever the footprint's mean slope exceeds roughly 0.1–0.2°. That range is interpolated between the flat and 0.5° cases, not
simulated directly.

Script: [scripts/analysis/dem_sensitivity_sim.py](../scripts/analysis/dem_sensitivity_sim.py) (repo `solve_pnp` and `DemSurface`, exactly
as `apply_pnp` calls them). Output: `outputs/dem_sim/` (frames.csv, summary.csv). 300 frames per terrain × altitude, the same frames
solved by every variant, 37 s on 10 CPU workers. Label: `clean` (no Pokhran frame, position or result used; camera = the kit's stated
intrinsics).

## Setup

- Camera: the Pokhran kit's intrinsics as served by rudra_v1: f = 0.985 × 202.355 = 199.3 px, 320 × 256 px, undistorted. The solve's K equals the true K.
- Pose and matches: pitch and roll N(0, 3°), uniform yaw, metadata attitude off by 0.5° in a random direction. 40 matches spread over the
  frame, ray-cast onto the true terrain, 0.5 px noise.
- Terrains: flat; planar slopes of 0.5°, 1° and 2°; dunes with 5 m height std (three sinusoids, wavelengths 150–600 m); 15 m dunes on a
  0.5° slope. Ground under the frame is ±20 m from the take-off level.
- Variants, all on the same frame: `flat` = rudra_v1 (z = 0). `dem exact` = the true terrain. `dem 30 m, noise 2 m` = GLO-30-like,
  sampled bilinearly. The rest add one error to the GLO-30-like DEM: 5 m noise, a 90 m grid, a ±30 m vertical bias (equivalent to a
  take-off height error of the opposite sign), a 60 m or 120 m horizontal shift, or a 0.2° or 0.5° tilt error.
- Score: sigma = √(8² + (3 · alt / 202.355)²). When a fixed rule fires, the anchor answer is used, as in the pipeline.
- Error counted: the PnP step's alone. The real pipeline adds matching and map errors on top; rudra_v1 already has 17.2 % of its answers
  at 1–2 sigma, so even a few tenths of a sigma of extra error costs points there.

## Median horizontal error (sigma), 800 m AGL

| variant             |   flat |   slope 0.5 |   slope 1 |   slope 2 |   dunes 5 m |   dunes 15 m + slope 0.5 |
|:--------------------|-------:|------------:|----------:|----------:|------------:|-------------------------:|
| flat (rudra_v1)     |   0.15 |        0.49 |      0.97 |      1.94 |        0.26 |                     0.83 |
| dem exact           |   0.15 |        0.15 |      0.16 |      0.14 |        0.15 |                     0.13 |
| dem 30 m, noise 2 m |   0.16 |        0.17 |      0.17 |      0.16 |        0.16 |                     0.15 |
| dem noise 5 m       |   0.21 |        0.21 |      0.21 |      0.20 |        0.20 |                     0.21 |
| dem 90 m grid       |   0.17 |        0.16 |      0.17 |      0.16 |        0.18 |                     0.25 |
| dem bias +30 m      |   0.17 |        0.16 |      0.16 |      0.15 |        0.16 |                     0.16 |
| dem bias −30 m      |   0.17 |        0.17 |      0.17 |      0.15 |        0.16 |                     0.16 |
| dem shift 60 m      |   0.16 |        0.16 |      0.17 |      0.15 |        0.25 |                     0.49 |
| dem shift 120 m     |   0.16 |        0.16 |      0.17 |      0.16 |        0.34 |                     0.55 |
| dem tilt err 0.2°   |   0.25 |        0.23 |      0.25 |      0.25 |        0.24 |                     0.24 |
| dem tilt err 0.5°   |   0.49 |        0.50 |      0.51 |      0.52 |        0.52 |                     0.51 |

At 300 m and 1500 m the pattern is the same. Flat ground on a 1° slope gives 0.58 and 1.08 sigma; a 0.5° tilt error gives 0.31 and 0.56
sigma. The flat-ground slope error grows with altitude because h·sin α rises faster than sigma.

## Rule failures on rough terrain (15 m dunes on a 0.5° slope): % of solves accepted

| variant             |   300 m |   800 m |   1500 m |
|:--------------------|--------:|--------:|---------:|
| flat (rudra_v1)     |       9 |     100 |      100 |
| dem 30 m, noise 2 m |     100 |     100 |      100 |
| dem 90 m grid       |      95 |     100 |      100 |
| dem shift 30 m      |      87 |     100 |      100 |
| dem shift 60 m      |      37 |     100 |      100 |
| dem shift 120 m     |       6 |      79 |      100 |

Low over relief, the flat-ground solve fails the 3 px RMSE rule on 91 % of frames, and every one falls back to the anchor answer. The
tables above therefore understate the flat-ground loss on rough terrain. The simulated anchor is ideal: the true ground point under the
prior nadir pixel, with no similarity extrapolation. The real anchor answer is worse.

## Pokhran dev footprints (GLO-30, 2026-12-01)

Pokhran's dev footprints sit in the zone where the DEM starts to pay. The median footprint slope is 0.29°, and on about half the dev
frames the predicted flat-ground PnP bias exceeds 0.2 sigma.

[scripts/analysis/dem_footprint_slopes.py](../scripts/analysis/dem_footprint_slopes.py) works on the 378 dev frames of the locked split
only; the test frames are dropped before any row is read. For each frame it ray-casts a 16 × 13 pixel grid from the true pose onto the
Copernicus GLO-30 tile N27 E071 and fits a plane to the hit points. The predicted bias is h_ground · sin(slope) / sigma. Label:
`fitted on evaluation frames`, since it uses the dev frames' true positions; it only informs the DEM on/off choice.

| altitude band | frames | slope p50 / p90 (°) | relief std p50 / p90 (m) | predicted bias p50 / p90 (sigma) | frames > 0.2 sigma | frames > 0.5 sigma |
|---|---:|---|---|---|---:|---:|
| all | 378 | 0.29 / 0.70 | 1.9 / 3.5 | 0.22 / 0.49 | 55 % | 10 % |
| < 500 m | 136 | 0.43 / 1.07 | 0.5 / 1.5 | 0.20 / 0.52 | 54 % | 12 % |
| 500–1200 m | 132 | 0.26 / 0.55 | 2.0 / 3.2 | 0.25 / 0.51 | 59 % | 12 % |
| ≥ 1200 m | 110 | 0.19 / 0.34 | 2.9 / 4.9 | 0.21 / 0.38 | 53 % | 4 % |

Checks:
- **Pixel noise:** smoothing the DEM with a Gaussian of 2 or 4 pixels (60 or 120 m) leaves the median unchanged (0.28–0.29°, about 0.2
  sigma). It trims the tails, mostly below 500 m: frames over 0.5 sigma drop from 10 % to 7 % and 3 %. So most of the slope is real, and
  the small low-altitude footprints (312 m wide at p10) carry some DEM noise.
- **Vertical reference:** GLO-30 under the dev nadirs minus the metadata take-off height (191 m) is −2.8 / +2.8 / +10.2 m (p10 / p50 / p90).
  The take-off reference and GLO-30 agree to a few metres, and the simulation says vertical offsets of that size do no harm.

For comparison, the simulation's realistic DEM leaves about 0.15–0.17 sigma, against about 0.15 sigma plus this bias with flat ground.

## What this means for the decision

1. **Pokhran:** worth a real dev run. `experiments/pnp_dev_dem.yaml` = pnp_dev_base + `geometry.height: dem_agl` with
   `data/processed/dem/pokhran_glo30_utm.tif` (built by `scripts/ops/prepare_dem_pokhran.py`). Before this branch, the render-match
   view's PnP ignored the DEM; rudra_v1 serves through it (`verify.render_match: best`), so that support was added here.
2. **The final map:** compute the same slope statistics over the evaluation map once it is released (48 h before the final; the map is
   allowed). If typical footprints exceed about 0.2°, turn on `geometry.height: dem_agl` with `geometry.dem_scope: pnp` (see below).
3. **What to check about the DEM before trusting it:**
   - Registration: within about 30 m is safe even over dunes.
   - No regional tilt: a 0.2° tilt error costs about 0.1 sigma, which equals the gain from correcting a 0.2–0.3° slope.
   - The vertical datum and take-off height are not critical.

## Dev bench result (2026-12-01)

The DEM pays on Pokhran, but only inside the PnP solves. Using it for every camera height also changes retrieval, which costs some of the
gain back. All runs: the locked split's 378 dev frames, rudra_v1's changes, V7 gate off (the gate file was not available), compared on
`score_perfect_rejection` (answer exactly the frames within 4 sigma; positions do not depend on the gate). Label of every number:
`fitted on evaluation frames`.

| arm (experiment) | run | perfect-gate score | vs base (paired bootstrap 95 %) | median error | frames within 1 sigma | frames beyond 8 sigma |
|---|---|---:|---|---|---:|---:|
| flat ground (`pnp_dev_base`) | b57c7a | 0.9127 | | 0.61 sigma / 8.2 m | 303 | 4 |
| DEM everywhere (`pnp_dev_dem`) | 7021f0 | 0.9294 | +63 pts (+4 to +121) | 0.49 sigma / 7.1 m | 324 | 6 |
| DEM in the PnP solves only (`pnp_dev_dem_pnp`) | 760859 | **0.9341** | **+81 pts (+38 to +125)** | 0.51 sigma / 6.9 m | 324 | 3 |

- **The PnP part is the gain.** On the frames whose chosen candidate did not change, `pnp_dev_dem` gains +92 points (+48 to +136). The gain
  grows with the predicted slope bias of the section above (median error change −0.06 sigma in the lowest quarter, −0.16 in the highest).
- **DEM everywhere also moves retrieval.** `geoloc/normalize.py` `camera_pose` then puts the camera at the height above the DEM under the
  prior, a few metres off the take-off height (0.1–0.7 % of the scale on the affected frames). That reorders near-tied retrieval candidates:
  17 frames changed candidate, net −29 points (−65 to +5), and 3 frames went from within 3 sigma to kilometres off. The runs are
  deterministic (identical retrieval ranks between two flat-ground runs), so this is not run noise.
- **`geometry.dem_scope: pnp`** keeps the DEM heights in the canvas-view and render-match PnP and in the refine (the 5 % height prior is still
  of the height above the DEM), and leaves every other camera height at the take-off height. Retrieval ranks then match the flat-ground run
  on all 378 frames; the 2 frames that differ timed out before verification.
- **Timing caveat:** the laptop lost AC power part-way through `pnp_dev_dem_pnp` (frames 118–378), which made it about 28 % slower there and
  caused its 2 timeouts. On AC it was as fast as the flat-ground run. Its score is, if anything, slightly low.

Config for a DEM build: `geometry.height: dem_agl`, `geometry.dem: <map-CRS DEM>`, `geometry.dem_scope: pnp`; the frame's
`alt_takeoff_pt_dem` (or `geometry.takeoff_height_m`) gives the take-off height.
