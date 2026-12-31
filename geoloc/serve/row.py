"""A metadata row of the kit (interface/metadata.schema.json, values as csv strings) -> what the pipeline reads.

Nothing here looks at the ground truth: `lat` / `lon` of the meta Series are NaN on purpose, so any code path that still reads
the true position fails loudly instead of leaking it. The search centre is `lat_sc, lon_sc`. Every number comes from the one row.

Conventions (config `serve.conventions`, copied from the dataset profile and checked against it by a test):
  heading_offset_deg  the image top points along true azimuth yaw + offset;  phi1 = wrap(yaw + offset - grid convergence)
  pitch_sign, roll_sign   tilt_pitch_deg = pitch_sign * wrap(pitch),  tilt_roll_deg = roll_sign * wrap(roll)
`alt` is used as the height above ground (AGL), as the development set's loader does.
"""

import math

import numpy as np
import pandas as pd

from geoloc.eval.score import sigma_m
from geoloc.geometry.convergence import grid_convergence_deg, wrap_deg

NUMERIC = ["lat_sc", "lon_sc", "alt", "yaw", "pitch", "roll", "cam_fx", "cam_fy", "cam_cx", "cam_cy"]
LENS = ["cam_k1", "cam_k2", "cam_k3", "cam_p1", "cam_p2"]       # absent -> 0 (no distortion)


def parse_row(row: dict) -> dict:
    """Floats for the numeric columns (csv strings), the filename as given. KeyError / ValueError if a required column is
    missing or not finite: the caller answers no_match for that image."""
    out = {"filename": str(row["filename"])}
    for c in NUMERIC:
        out[c] = float(row[c])
        if not math.isfinite(out[c]):
            raise ValueError(f"{c} is not finite: {row[c]!r}")
    for c in LENS:
        v = row.get(c)
        out[c] = float(v) if v not in (None, "") else 0.0
    v = row.get("alt_takeoff_pt_dem")                              # optional: the take-off ground height (geometry.height dem_agl only)
    try:
        out["alt_takeoff_pt_dem"] = float(v) if v not in (None, "") else math.nan
    except ValueError:
        out["alt_takeoff_pt_dem"] = math.nan
    if not (out["cam_fx"] > 0 and out["cam_fy"] > 0):
        raise ValueError("cam_fx / cam_fy must be positive")
    return out


def scale_focal(r: dict, scale: float) -> dict:
    """The row with cam_fx and cam_fy times `scale` (config serve.camera_f_scale; 1 = the row as given). For the camera model only:
    lens_model / camera_cfg. meta_series keeps the stated f, so sigma_m (a gate signal; the bench scores with the metadata's own f) is unchanged."""
    scale = float(scale)
    if not (math.isfinite(scale) and scale > 0):
        raise ValueError(f"serve.camera_f_scale must be a positive number, got {scale!r}")
    if scale == 1.0:
        return r
    return {**r, "cam_fx": r["cam_fx"] * scale, "cam_fy": r["cam_fy"] * scale}


def lens_model(r: dict, width: int, height: int):
    """(K, dist, K_new): the row's intrinsics (OpenCV pixel centres), Brown coefficients (k1, k2, p1, p2, k3), and the ideal
    camera of the prepared frame (principal point on the image centre, f = (fx + fy) / 2) - as geoloc.io.ideaforge.raw_camera."""
    K = np.array([[r["cam_fx"], 0, r["cam_cx"]], [0, r["cam_fy"], r["cam_cy"]], [0, 0, 1.0]])
    dist = np.array([r["cam_k1"], r["cam_k2"], r["cam_p1"], r["cam_p2"], r["cam_k3"]])
    f = (r["cam_fx"] + r["cam_fy"]) / 2
    K_new = np.array([[f, 0, (width - 1) / 2], [0, f, (height - 1) / 2], [0, 0, 1.0]])
    return K, dist, K_new


def camera_cfg(r: dict, width: int, height: int) -> dict:
    """The camera entry of the prepared (undistorted, centred) frame: pinhole, hfov = 2 atan((w / 2) / f)."""
    f = (r["cam_fx"] + r["cam_fy"]) / 2
    return {"width_px": int(width), "height_px": int(height), "model": "pinhole",
            "hfov_deg": float(2 * math.degrees(math.atan((width / 2) / f))), "distortion": None, "calibrated": True, "modality": "IR"}


def meta_series(r: dict, utm_epsg: int, conventions: dict, scoring: dict) -> pd.Series:
    """The meta row the pipeline reads (attribute access, like a benchmark row)."""
    conv = float(grid_convergence_deg(r["lat_sc"], r["lon_sc"], utm_epsg))
    f = (r["cam_fx"] + r["cam_fy"]) / 2
    phi1 = float(wrap_deg(r["yaw"] + float(conventions["heading_offset_deg"]) - conv))
    return pd.Series({
        "filename": r["filename"], "agl": r["alt"],
        "region_group": "all", "area": "all",              # the query transform is the one fitted on all areas (transform_fold: all)
        "yaw_dji": r["yaw"], "pitch_dji": r["pitch"], "roll_dji": r["roll"],
        "tilt_pitch_deg": float(conventions["pitch_sign"]) * float(wrap_deg(r["pitch"])),
        "tilt_roll_deg": float(conventions["roll_sign"]) * float(wrap_deg(r["roll"])),
        "grid_convergence_deg": conv, "phi1": phi1, "phi2": phi1,
        "lat": np.nan, "lon": np.nan,                      # the true position is never available; NaN so a stray read is visible
        "alt_takeoff_pt_dem": float(r.get("alt_takeoff_pt_dem", np.nan)),   # NaN when absent: dem_agl then needs geometry.takeoff_height_m
        "sigma_m": float(sigma_m(r["alt"], f, scoring))})
