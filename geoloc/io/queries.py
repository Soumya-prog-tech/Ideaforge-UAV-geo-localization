"""Input folder of the end-to-end pipeline (geoloc.cli): one CSV of queries + the images.

**Interim format** until the organisers publish theirs; only this file should change then.

    <input_folder>/queries.csv
    <input_folder>/images/<name>

queries.csv columns:
    name        image file name under images/ (the output key)
    prior_lat   approximate location (WGS84 degrees), the true point is within prior.radius_m
    prior_lon
    agl         height above ground (m)
    heading     direction of the image top, degrees clockwise from north (UAV-VisLoc phi1)
    camera_id   a key of the cameras config (configs/cameras_uav_visloc.yaml), OR the three
                explicit columns hfov_deg, width_px, height_px
    modality    optional, EO (default) | IR
Optional pitch_deg / roll_deg: the camera's tilt from nadir (pitch > 0 towards the image top, roll > 0
towards the right); a tilted photo is rectified to the straight-down view (geoloc.normalize). Empty = nadir.

    q = read_queries(input_folder, cameras)    # DataFrame, + columns path, camera (dict)
    write_queries(rows, out_dir)               # the other direction (scripts/export_queries.py)
"""

from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED = ["name", "prior_lat", "prior_lon", "agl", "heading"]
CAMERA_COLS = ["hfov_deg", "width_px", "height_px"]
OPTIONAL = ["camera_id", *CAMERA_COLS, "modality", "pitch_deg", "roll_deg"]


class QueryError(ValueError):
    pass


def camera_for(row, cameras: dict) -> dict:
    """Camera config of one query: explicit hfov/size columns win over camera_id."""
    if all(c in row and pd.notna(row[c]) for c in CAMERA_COLS):
        return {"width_px": int(row["width_px"]), "height_px": int(row["height_px"]),
                "hfov_deg": float(row["hfov_deg"]), "model": "pinhole", "calibrated": True}
    cid = row.get("camera_id")
    if pd.isna(cid) or str(cid) not in cameras:
        raise QueryError(f"{row['name']}: no camera (camera_id {cid!r} unknown and no "
                         f"{CAMERA_COLS} columns)")
    cam = cameras[str(cid)]
    if cam.get("hfov_deg") is None:
        raise QueryError(f"{row['name']}: camera {cid} is not calibrated (no hfov_deg)")
    return cam


def read_queries(input_folder, cameras: dict) -> pd.DataFrame:
    """Validated queries with `path` (image file) and `camera` (dict) columns added."""
    folder = Path(input_folder)
    path = folder / "queries.csv"
    if not path.exists():
        raise QueryError(f"{path} not found (see geoloc/io/queries.py for the input format)")
    q = pd.read_csv(path, dtype={"name": str, "camera_id": str})
    missing = [c for c in REQUIRED if c not in q]
    if missing:
        raise QueryError(f"{path}: missing columns {missing}")
    if q.name.duplicated().any():
        raise QueryError(f"{path}: duplicated names {q.name[q.name.duplicated()].tolist()[:5]}")
    for c in OPTIONAL:
        if c not in q:
            q[c] = np.nan
    q["modality"] = q.modality.fillna("EO").str.upper()
    q["path"] = [folder / "images" / n for n in q.name]
    q["camera"] = [camera_for(r, cameras) for _, r in q.iterrows()]
    return q


def meta_row(q_row) -> pd.Series:
    """The metadata row geoloc.normalize expects (agl, phi1; lat/lon = the prior, which is
    only a placeholder: callers always pass the camera position explicitly)."""
    tilt = {f"tilt_{a}_deg": float(q_row[f"{a}_deg"]) for a in ("pitch", "roll")
            if f"{a}_deg" in q_row and pd.notna(q_row[f"{a}_deg"])}
    return pd.Series({"name": q_row["name"], "agl": float(q_row["agl"]),
                      "phi1": float(q_row["heading"]), "lat": float(q_row["prior_lat"]),
                      "lon": float(q_row["prior_lon"]), **tilt})


def write_queries(rows: pd.DataFrame, out_dir) -> Path:
    """Write <out_dir>/queries.csv from rows with the REQUIRED (+ optional) columns."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = REQUIRED + [c for c in OPTIONAL if c in rows]
    rows[cols].to_csv(out_dir / "queries.csv", index=False, float_format="%.8f")
    return out_dir / "queries.csv"
