"""Step 1: normalise a UAV image to a top-down, north-up raster at the map's resolution.

    nv = normalize_image(image, meta_row, cameras["A"], out_gsd_m=0.6, epsg=32650)
    nv.image, nv.valid, nv.centre_px, nv.transform   # transform: output pixel -> UTM (E, N)

Model (docs/GEOMETRY.md): pinhole camera K from the config HFOV, nadir pose with
heading = phi1 (direction of the image top), camera above the image-centre ground point at
height AGL. For now the camera is placed at the TRUE image-centre point (meta lat/lon): this
stage only checks that the geometry lines the image up with the map.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from rasterio import Affine

from geoloc.geometry.camera import intrinsics_from_config
from geoloc.geometry.crs import latlon_to_utm
from geoloc.geometry.homography import NormalisedView, normalisation_homography, to_cv2
from geoloc.geometry.attitude import rotation_world_to_camera_official
from geoloc.geometry.pose import rotation_world_to_camera


@dataclass
class NormalisedImage:
    """image: (H, W[, 3]) top-down north-up; valid: (H, W) bool (False outside the footprint);
    centre_px: output pixel (x, y) of the point below the camera (the image-centre ground point for
    a nadir camera); transform: pixel -> UTM."""
    image: np.ndarray
    valid: np.ndarray
    centre_px: tuple[float, float]
    transform: Affine
    gsd_m: float
    epsg: int
    pre_scale: float      # factor applied by the INTER_AREA pre-downscale (1 = none)
    view: NormalisedView  # geometry of the final warp (H maps the pre-scaled image)
    src_size: tuple[int, int] = (0, 0)       # (w, h) of the photo before the pre-downscale
    pre_size: tuple[int, int] = (0, 0)       # (w, h) of the pre-scaled photo that `view.H` maps


def scaled_intrinsics(K: np.ndarray, sx: float, sy: float) -> np.ndarray:
    """K for an image resized by (sx, sy). Exact in the corner-origin pixel convention,
    where resizing maps x -> sx * x (which is also what cv2.resize does)."""
    return np.diag([sx, sy, 1.0]) @ K


def row_tilt(meta_row) -> tuple[float, float]:
    """(pitch, roll) in degrees from the meta row's tilt_pitch_deg / tilt_roll_deg (geoloc.geometry.pose
    convention: pitch > 0 tilts the axis towards the image top, roll > 0 towards the right); 0 where
    a column is missing or NaN (nadir datasets)."""
    def val(name):
        v = getattr(meta_row, name, None) if not isinstance(meta_row, dict) else meta_row.get(name)
        return 0.0 if v is None or not np.isfinite(float(v)) else float(v)
    return val("tilt_pitch_deg"), val("tilt_roll_deg")


def camera_pose(meta_row, camera_cfg: dict, epsg: int, image_size=None, centre_en=None,
                pitch_deg: float | None = None, roll_deg: float | None = None):
    """(K, R, C) of the camera model used by normalize_image.

    K: from the config HFOV, scaled to image_size = (w, h) if given (e.g. a reduced decode).
    R: world->camera, heading = meta_row.phi1, tilt = pitch_deg / roll_deg (default: the meta row's
    tilt_pitch_deg / tilt_roll_deg, 0 for a nadir dataset). C: (E, N, AGL), above centre_en (default:
    the meta lat/lon, i.e. the camera position) in UTM zone `epsg`.
    """
    explicit_tilt = pitch_deg is not None or roll_deg is not None
    if pitch_deg is None or roll_deg is None:
        row_p, row_r = row_tilt(meta_row)
        pitch_deg = row_p if pitch_deg is None else pitch_deg
        roll_deg = row_r if roll_deg is None else roll_deg
    K = intrinsics_from_config(camera_cfg)
    if image_size is not None:
        K = scaled_intrinsics(K, image_size[0] / camera_cfg["width_px"],
                              image_size[1] / camera_cfg["height_px"])
    if centre_en is None:
        e, n, _ = latlon_to_utm(meta_row.lat, meta_row.lon, epsg=epsg)
        centre_en = (float(e), float(n))
    geo = camera_cfg.get("_geometry") or {}                 # the run's switches (geoloc.geometry.attitude.with_geometry); absent = legacy
    if geo.get("height") == "dem_agl" and geo.get("dem_scope", "all") == "all":   # dem_scope pnp: the DEM only in the PnP solves (geoloc/verify/pnp.py)
        from geoloc.geometry.dem_height import height_above_ground
        agl = height_above_ground(meta_row, geo, float(centre_en[0]), float(centre_en[1]))
    else:
        agl = float(meta_row.agl)
    C = np.array([centre_en[0], centre_en[1], agl])
    if geo.get("attitude_model") == "official":
        R = official_rotation(meta_row, geo, pitch_deg, roll_deg, explicit_tilt)
    else:
        R = rotation_world_to_camera(float(meta_row.phi1), pitch_deg, roll_deg)
    return K, R, C


def official_rotation(meta_row, geo: dict, pitch_deg: float, roll_deg: float, explicit_tilt: bool):
    """World -> camera R of the official attitude definition (geoloc.geometry.attitude), for a meta row with the raw body attitude
    (yaw_dji, pitch_dji, roll_dji = the problem statement's yaw / pitch / roll, ideaforge only).

    The heading is phi1 - 180 (= yaw - grid convergence + the rotation search increment: the image top is yaw + 180 by the mount), the
    tilt the row's raw pitch / roll, unless the caller passed an explicit tilt (pitch_deg / roll_deg in the pose convention: > 0 towards the
    image top / right), which converts as pitch = -tilt_pitch, roll = tilt_roll. Boresight (roll, pitch, yaw) from `camera.boresight_deg`."""
    def val(name):
        return float(meta_row[name] if isinstance(meta_row, dict) else getattr(meta_row, name))
    if explicit_tilt:
        pitch_b, roll_b = -float(pitch_deg), float(roll_deg)
    else:
        pitch_b, roll_b = val("pitch_dji"), val("roll_dji")
    return rotation_world_to_camera_official(val("phi1") - 180.0, pitch_b, roll_b, geo.get("boresight_deg"), 0.0)


def pre_downscale(image: np.ndarray, K: np.ndarray, agl: float,
                  out_gsd_m: float) -> tuple[np.ndarray, np.ndarray, float]:
    """INTER_AREA shrink to about the output GSD. Returns (image, K for it, scale factor).

    Anti-aliasing. The UAV image samples the ground at ~0.1-0.2 m/px; the output is
    0.6-2.4 m/px, i.e. 3-20x coarser. A perspective warp only interpolates between the few
    source pixels nearest each output pixel (bilinear = 2x2), so warping directly would
    skip most of the source and alias fine texture (roofs, crop rows) into noise. Instead,
    first shrink with INTER_AREA (a box filter that averages every source pixel) to about
    the output GSD, then do the warp, which is now close to 1:1 (rotation only).
    Resizing is a pure scale of pixel coordinates, so K is scaled to match.
    """
    native_gsd = agl / K[0, 0]
    pre_scale = min(1.0, native_gsd / out_gsd_m)
    if pre_scale < 1.0:
        h0, w0 = image.shape[:2]
        w1, h1 = max(1, round(w0 * pre_scale)), max(1, round(h0 * pre_scale))
        image = cv2.resize(image, (w1, h1), interpolation=cv2.INTER_AREA)
        K = scaled_intrinsics(K, w1 / w0, h1 / h0)
    return image, K, pre_scale


def normalize_image(image: np.ndarray, meta_row, camera_cfg: dict, out_gsd_m: float,
                    epsg: int, centre_en=None, pitch_deg: float | None = None,
                    roll_deg: float | None = None, size: tuple[int, int] | None = None) -> NormalisedImage:
    """Warp a UAV image to top-down, north-up at out_gsd_m m/px, centred on its centre point.

    meta_row: needs lat, lon (image-centre ground point), agl, phi1 (heading, deg).
    image may be smaller than the camera's native size (e.g. decoded at 1/2): K is scaled.
    centre_en: camera ground position (E, N) in `epsg`; default = the meta lat/lon (truth).
    size: output (W, H) in pixels, centre point at (W/2, H/2); default = the footprint's box.
    A tilted camera (tilt_pitch_deg / tilt_roll_deg of the meta row, or pitch_deg / roll_deg) is
    rectified to the straight-down view: the output is centred on the point below the camera
    (`centre_en`, the position the pipeline answers with), the footprint sits off-centre in it.
    For a nadir camera that point is the image-centre ground point, as before.
    """
    h0, w0 = image.shape[:2]
    K, R, C = camera_pose(meta_row, camera_cfg, epsg, (w0, h0), centre_en, pitch_deg, roll_deg)
    image, K, pre_scale = pre_downscale(image, K, float(meta_row.agl), out_gsd_m)
    h1, w1 = image.shape[:2]
    view = normalisation_homography(K, R, C, w1, h1, gsd_m=out_gsd_m, size=size, anchor="nadir")

    Hcv = to_cv2(view.H)
    out = cv2.warpPerspective(image, Hcv, view.size, flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    # validity: warp a full-coverage mask; keep pixels fully inside the footprint
    ones = np.full((h1, w1), 255, np.uint8)
    valid = cv2.warpPerspective(ones, Hcv, view.size, flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0) == 255
    out[~valid] = 0
    return NormalisedImage(out, valid, view.centre_px, view.transform, out_gsd_m, epsg,
                           pre_scale, view, (w0, h0), (w1, h1))
