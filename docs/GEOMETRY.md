# Geometry conventions (`geoloc/geometry`)

This document defines every frame, angle and matrix used in the code. If a function and this
document disagree, the function is wrong. Tests in `tests/test_geometry.py` pin each convention.

---

## 1. World frame: local UTM, East-North-Up (metres)

```
        N (y)
        ^
        |        U (z) points out of the page, towards the sky
        |
        +-----> E (x)
   ground plane: U = 0
```

- **Lat/lon** are WGS84 degrees.
- **Metric work** happens in UTM (WGS84 / UTM zone *z*, EPSG 326zz for the northern hemisphere and 327zz for the southern).
  E and N are metres. A whole map uses **one** zone, picked from its centre longitude:
  `zone = floor((lon + 180) / 6) + 1`. The Norway/Svalbard exceptions are ignored.
- **U is height above the local ground.** The ground under the image is a flat plane at U = 0, and the
  camera sits at U = AGL. AGL = `height_asl − DEM ground elevation` (see CLAUDE.md).
  The flat-ground assumption holds over one footprint (a few hundred metres).

## 2. Pixel coordinates (images and rasters)

```
 (0,0) corner
   +-------+-------+---> x (column, right)
   |  0,0  |  1,0  |
   |   .   |   .   |     the centre of pixel (row i, col j) is at (x, y) = (j + 0.5, i + 0.5)
   +-------+-------+
   |  0,1  |  1,1  |
   v
   y (row, down)
```

- **Pixel coordinates are continuous `(x, y)`.** `(0, 0)` is the top-left **corner** of the top-left pixel.
- This is the GDAL/rasterio convention, so a raster's affine transform maps `(x, y)` → `(E, N)`
  directly. The image centre is exactly `(W/2, H/2)`.
- **OpenCV puts pixel centres at integers.** Convert a homography with `to_cv2(H)` before calling
  `cv2.warpPerspective`. Forgetting this shifts everything by half a pixel.
- Points are always ordered `(x, y)` = (column, row), never (row, column).

## 3. Camera frame

```
          image top
     +--------------------+
     |                    |
     |      +----> x      |      x: right in the image
     |      |             |      y: down in the image
     |      v y           |      z: forward, out of the lens, into the scene
     |                    |
     +--------------------+
```

- A **pinhole model with no distortion.**
- Intrinsics: `K = [[f, 0, cx], [0, f, cy], [0, 0, 1]]`, with `f = W / (2 tan(HFOV/2))` and
  `(cx, cy) = (W/2, H/2)`.
- A camera-frame point `Xc` projects to the pixel `~ K Xc`.
- **Rotation:** `R` maps world → camera, so `Xc = R (Xw − C)`. Here `C = (E, N, AGL)` is the camera
  centre in world coordinates. The rows of `R` are the camera's x, y and z axes written in world (E, N, U) coordinates.

## 4. Heading and the nadir camera

```
   top-down view (north up)              heading ψ = 90°: image top points east

        N                                         N
        ^   image top                             ^
        |   points along ψ                        |     +-----------+
      __|__                                       |     |         ^ |  ^ = image top
     |  ^  |  ψ = 0                                +---->|  image  | |      -> E
     |     |                                            +-----------+
     |_____|  -> E
```

- **Heading ψ** (`phi1` in UAV-VisLoc) is the compass direction the **image top** points.
  `0 = north`, angles increase clockwise, so `90 = east`. Units are degrees.
- **Nadir camera** (pitch = roll = 0): the optical axis points straight down, `z_cam = (0, 0, −1)`.
  - `−y_cam` (image top) = `(sin ψ, cos ψ, 0)`. Image right `x_cam` = `(cos ψ, −sin ψ, 0)`.
  - So at ψ = 0 the image is north-up with east to the right, like a map. It is **not mirrored**.
- **Pitch θ and roll φ.** These are body rotations of the camera away from nadir, applied as pitch then roll.
  - **Pitch θ > 0:** the optical axis tilts towards the image top (forward, along ψ), so the image-centre
    ground point moves ahead of the drone.
  - **Roll φ > 0:** the optical axis tilts towards the image right, so the image-centre ground point
    moves to the right of the drone.
  - Formula: `R = (Rx(θ) · Ry(φ))ᵀ · R_nadir(ψ)`, where `Rx` and `Ry` are right-handed rotations about the camera x and y axes.
  - **Unused for UAV-VisLoc for now.** The camera is treated as nadir. The signs of the dataset's
    Omega/Kappa are unknown, so they are *not* wired to θ/φ.

## 5. Homographies

The code uses three homographies. Each is a 3×3 matrix acting on homogeneous `(x, y, 1)`.

| Name | Maps **from** → **to** | Built by |
|---|---|---|
| `H_img←ground` | ground `(E, N)` in UTM metres → image pixel `(x, y)` | `ground_to_image_homography(K, R, C)` = `K [r1 r2 −R·C]` |
| `H_ground←img` | image pixel → ground `(E, N)` | its inverse |
| `H_norm` (`H_out←img`) | original image pixel → pixel of the normalised top-down raster | `normalisation_homography(...)` |

- Ground points use **absolute UTM metres**. All maths runs in float64, and the round-trip error is below 1e-6 m.
- **Applying H:** `p' ~ H p` means compute `(u, v, w) = H (x, y, 1)`, then the point is `(u/w, v/w)`.
- **Image-centre ground point.** Cast the ray through pixel `(W/2, H/2)`, with direction `Rᵀ K⁻¹ (W/2, H/2, 1)`, and intersect it with `U = 0`.
  For a nadir camera this is the point directly below the drone.
  This is the **point the competition asks for** and what UAV-VisLoc's `lat, lon` mean.

### The normalised (top-down, north-up) raster

```
   original image ──H_norm──>  output raster (north up, east right, `gsd_m` metres per pixel)
                                +----------------------+
                                |                      |
                                |          * <- image-centre ground point at `centre_px`
                                |                      |    (the middle of the output)
                                +----------------------+
```

- An output pixel `(u, v)` covers the ground point `E = E0 + u·gsd`, `N = N0 − v·gsd`.
  That is exactly the rasterio affine `Affine(gsd, 0, E0, 0, −gsd, N0)`, returned as `transform`.
  `crs.pixel_to_utm(u, v, transform)` therefore converts any output pixel back to UTM.
- **Size:** just large enough to contain the whole footprint, symmetric about the centre point. The
  centre point lands at `centre_px = (W_out/2, H_out/2)`.
- **Building H_norm:** `H_norm = A⁻¹ · H_ground←img`, where `A` is the 3×3 form of `transform`.

## 6. Decomposing a 2D homography (sanity checks)

- **Write H in blocks.** Scale H so that `H[2,2] = 1` and write it as `[[A, t], [vᵀ, 1]]`.
- **Remove the perspective part.** Then `H = [[M, t], [0, 1]] · [[I, 0], [vᵀ, 1]]` with `M = A − t vᵀ`.
  `v` is the perspective part; it is ≈ 0 for a nadir view.
- **Factor the rest.** `M = Rot(α) · [[sx, k], [0, sy]]`:
  - `Rot(α) = [[cos α, −sin α], [sin α, cos α]]`
  - `sx`, `sy` are the scales and `k` is the shear.
- **Sign of α.** Image y points down, so **α > 0 is a clockwise rotation as seen on screen**.
  For a nadir camera with heading ψ, `H_norm` has α = ψ and scale = (image GSD / output GSD).
- **Mirroring:** `det(M) < 0` means the transform mirrors the image, which is always a bug here. It is reported as `reflection=True`.

## 7. Angle summary

| Angle | Zero | Positive direction | Units |
|---|---|---|---|
| Heading ψ (`phi1`) | image top points north | clockwise seen from above (90 = east) | deg |
| Pitch θ | nadir | optical axis tilts towards the image top / forward | deg |
| Roll φ | nadir | optical axis tilts towards the image right | deg |
| Decomposition α | no rotation | clockwise on screen (y down) | deg |
| HFOV | — | full horizontal field of view, edge to edge | deg |

## 8. The official attitude definition (ideaForge) and the switches built on it

**Definition (from the problem statement).** Attitude (yaw, pitch, roll) in degrees is the body-to-world rotation from the FRD body axes (x front, y right, z down) to NED:
`R_b2n = Rz(yaw) · Ry(pitch) · Rx(roll)` (aerospace ZYX; yaw clockwise from north, pitch positive = nose up, roll positive = right wing down). The camera is hard-mounted
looking straight down and rotated −90° about its optical axis, `Rz(-90)`: **image right = UAV left, image down = UAV front** (the image top points to the rear, i.e. along yaw + 180).

`geoloc/geometry/attitude.py` implements it once: `camera_to_world(yaw, pitch, roll, boresight=None, frame="ned"|"enu", grid_convergence_deg=0)` returns `R_cam2world = R_b2n · R_bs · R_mount`
with the camera frame of §3 (x right, y down, z optical axis) as the columns. `rotation_world_to_camera_official` is its transpose in ENU, the form `pose.rotation_world_to_camera` returns.
`tests/test_attitude.py` derives the expected directions from the definition (image down = north at zero attitude, east at yaw 90; nose-up moves the optical-axis ground point forward by
`h tan(pitch)`; right-wing-down moves it to the UAV left by `h tan(roll)`; the order with all three angles non-zero is checked against a hand computation).

**Result of the comparison with the empirical conventions** (`conventions.heading_offset_deg: 180`, `pitch_sign: -1`, `roll_sign: +1`, `phi1 = yaw + 180 − grid convergence`): on all 377 ideaforge_dev rows
the rotations agree to 2e-15 (optical-axis ground point 6e-13 m, image-up heading 1e-13 deg). They are the same rotation, so `geometry.attitude_model: official` changes no result.

**Switches** (all absent by default = the behaviour before; they enter a run's config hash and cache keys only when set):

| key | values | effect |
|---|---|---|
| `geometry.attitude_model` | `legacy` (default) / `official` | which function builds R in `normalize.camera_pose` (coarse canvas, fine normalisation, nadir anchor, footprint). `official` reads the raw `yaw_dji / pitch_dji / roll_dji` columns, so it is for ideaforge rows only. |
| `camera.boresight_deg` | `[roll, pitch, yaw]`, default `[0,0,0]` | the mount offset `R_bs` (body axes, after the attitude); needs `official`. |
| `geometry.height` | `takeoff` (default) / `dem_agl` | `h_agl = alt` / `alt + H_takeoff − H_ground(E, N)` at the point below the camera (`geoloc/geometry/dem_height.py`); `geometry.dem` = the cropped DEM raster, `geometry.takeoff_height_m` = H_takeoff when the frame has no `alt_takeoff_pt_dem`. Level choice, verify GSD and scoring sigma keep using `alt`. |
| `fine.position` | `anchor` (default) / `pnp` | the answer is the similarity at the nadir anchor / the camera centre of a PnP solve on the inliers (`geoloc/verify/pnp.py`, `fine.pnp` overrides its priors and rejection rules). |
| `fine.pnp.principal_point` | `legacy` (default) / `prepared` | PnP's principal point: `camera_pose`'s w/2, h/2 (corner-origin, the convention the inlier pixels arrive in) / ((w−1)/2, (h−1)/2), the prepared frame's K_new numbers as is (`geoloc.verify.pnp.pnp_intrinsics`; trace in docs/analysis/geometry_selftest.md). |

The switches travel inside the camera dicts (`geoloc.geometry.attitude.with_geometry`, key `_geometry`), so every caller of `camera_pose` sees them.
