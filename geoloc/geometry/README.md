# `geoloc/geometry`: coordinates, camera and homographies

## Purpose

This folder answers "which point on the ground does this pixel see?" and "where is that
point on the map?". It converts between lat/lon, UTM metres and raster pixels. It also
builds the pinhole camera model and the 3×3 homographies that warp a photo onto flat ground.
Step 1 (normalisation, in `geoloc/normalize.py`) is built from these pieces, and so are the
footprints drawn in the figures. Every convention is pinned in
[docs/GEOMETRY.md](../../docs/GEOMETRY.md); if code and doc disagree, the code is wrong.

## Inputs and outputs

- **Lat/lon:** WGS84 degrees. **UTM:** (E, N) in metres, one zone (EPSG 326zz) per map.
- **Pixels:** continuous `(x, y)` = (column, row), with (0, 0) at the top-left **corner**.
  A raster's `rasterio.Affine` transform maps pixel → (E, N).
- **Camera:** `K` is 3×3 intrinsics in pixels. `R` is the 3×3 world→camera rotation (world =
  East, North, Up). `C = (E, N, AGL)` is the camera centre in metres. Angles are in degrees.
- **Homographies:** 3×3 float64 arrays acting on `(x, y, 1)`.

## Files

| File | What it does |
|---|---|
| `crs.py` | lat/lon ↔ UTM (pyproj) and pixel ↔ UTM through an affine transform; UTM zone of a point. |
| `camera.py` | Pinhole `K` from a focal length or an HFOV; nadir GSD and footprint. |
| `pose.py` | World→camera rotation from heading (plus optional pitch and roll). |
| `homography.py` | Ground↔image homographies, the image-centre ground point, the footprint, the normalisation homography, OpenCV conversion and decomposition. |

## Key functions and classes

**`crs.py`**
- `latlon_to_utm(lat, lon, epsg=None) -> (E, N, epsg)`: picks the zone from the mean point if `epsg` is None.
- `utm_to_latlon(e, n, epsg) -> (lat, lon)`
- `pixel_to_utm(x, y, transform) -> (E, N)`; `utm_to_pixel(e, n, transform) -> (x, y)`
- `utm_epsg(lon, lat) -> int`. Note the **(lon, lat)** order here.

**`camera.py`**
- `focal_from_hfov(hfov_deg, width) -> f_px`; `intrinsics_from_hfov(hfov_deg, width, height) -> K`
- `intrinsics_from_focal(f_px, width, height, cx=None, cy=None) -> K` (principal point defaults to W/2, H/2)
- `intrinsics_from_config(cam) -> K`: from a `configs/cameras_*.yaml` entry; raises for an uncalibrated camera.
- `gsd(agl, K) -> m/px`; `footprint(agl, K, width, height) -> (width_m, height_m)`

**`pose.py`**
- `nadir_rotation(heading_deg) -> R`: camera looking straight down, image top along the heading.
- `rotation_world_to_camera(heading_deg, pitch_deg=0.0, roll_deg=0.0) -> R`
- `rot_x(deg)`, `rot_y(deg)`: right-handed rotations about the camera axes.

**`homography.py`**
- `ground_to_image_homography(K, R, C)`, `image_to_ground_homography(K, R, C)`: ground (E, N) ↔ pixel (x, y).
- `apply_homography(H, pts) -> (N, 2)`: applies H with the perspective divide.
- `pixel_ray_ground_point(K, R, C, x, y) -> (E, N)`: where a pixel's ray hits the ground.
- `image_centre_ground_point(K, R, C, width, height) -> (E, N)`: **the point we must output**.
- `ground_footprint(K, R, C, width, height) -> (4, 2)`: ground corners TL, TR, BR, BL.
- `normalisation_homography(K, R, C, width, height, gsd_m, size=None) -> NormalisedView`: the
  homography from the photo to a top-down, north-up raster at `gsd_m` m/px, with the centre
  point in the middle. `NormalisedView` has `H, size, centre_px, centre_en, gsd_m, transform`.
- `to_cv2(H)`: converts H to OpenCV's pixel-centre convention. Call it before
  `cv2.warpPerspective`.
- `decompose_homography(H) -> HomographyParts` (rotation, scales, shear, translation,
  perspective, reflection). Step 4's "is it almost a pure shift?" check will use it.

**Step 1 itself, `geoloc/normalize.py`** (top level, built on this folder):
- `normalize_image(image, meta_row, camera_cfg, out_gsd_m, epsg, centre_en=None, pitch_deg=0.0,
  roll_deg=0.0, size=None) -> NormalisedImage` (`image, valid, centre_px, transform, gsd_m,
  epsg, pre_scale, view`).
- `camera_pose(meta_row, camera_cfg, epsg, image_size=None, centre_en=None, ...) -> (K, R, C)`
- `pre_downscale(image, K, agl, out_gsd_m) -> (image, K, scale)`: shrinks the photo with
  INTER_AREA (area averaging) to about the output GSD before warping, to avoid aliasing.

## How it's used

- `geoloc/normalize.py` (step 1) uses `camera`, `pose`, `crs` and `homography`.
- `coarse/query.py` uses `ground_footprint` and `image_centre_ground_point` to size the
  query canvas. `coarse/window.py` uses `pixel_to_utm` and `utm_to_pixel`.
- `offline/map_prep.py` picks each map's zone with `utm_epsg`. `eval/priors.py` uses `crs`.
- Scripts: `check_map.py`,
  `run_coarse.py` and others for lat/lon ↔ UTM.

Where does the image centre land? (from `tests/test_geometry.py`'s nadir check):

```python
import numpy as np
from geoloc.geometry.camera import intrinsics_from_hfov
from geoloc.geometry.crs import latlon_to_utm, utm_to_latlon
from geoloc.geometry.homography import ground_footprint, image_centre_ground_point
from geoloc.geometry.pose import nadir_rotation

e, n, epsg = latlon_to_utm(29.76096, 115.97480)        # 01_0001's centre point
K = intrinsics_from_hfov(52.5, 3976, 2652)             # camera A
C = np.array([float(e), float(n), 400.0])              # 400 m AGL above it
R = nadir_rotation(164.0)                              # image top points SSE
print(epsg, image_centre_ground_point(K, R, C, 3976, 2652) - C[:2])   # ~(0, 0): straight below
print(np.linalg.norm(ground_footprint(K, R, C, 3976, 2652)[0] - C[:2]))  # ~237 m to a corner
print(utm_to_latlon(e, n, epsg))
```

## Conventions and gotchas

- **Pixel corners, not centres.** Pixel (i, j) has its centre at (j + 0.5, i + 0.5). OpenCV
  uses integer centres: forget `to_cv2()` and everything shifts by half a pixel.
- **Always (x, y) = (column, row).** NumPy indexing is `[row, col]` = `[y, x]`; don't mix them.
- **Heading = direction of the image top**, 0 = north, clockwise. At heading 0 the image is
  north-up, east-right, and not mirrored.
- **One UTM zone per map**, chosen from the map's centre. Pass `epsg=` explicitly when
  converting points for a map, or a point near a zone border may land in the wrong zone.
- `utm_epsg` takes **(lon, lat)**; `latlon_to_utm` takes **(lat, lon)**.
- **The ground is flat (U = 0)** within one footprint. This is wrong in steep hills (site 06).
- **Pitch and roll are not used for UAV-VisLoc**: the signs of its Omega/Kappa are unknown, so
  the camera is treated as nadir.
- `AGL`, not ASL, goes into `C`.

## Tests

```bash
uv run pytest tests/test_geometry.py    # UTM round trips, rotations, homography round trip, normalisation, decomposition
uv run pytest tests/test_normalize.py   # normalize_image on a rendered synthetic photo
```

## Related docs

[docs/GEOMETRY.md](../../docs/GEOMETRY.md) · [docs/pipeline.md](../../docs/pipeline.md)
(step 1) · [geoloc/README.md](../README.md)
