"""UAV-VisLoc loader: raw per-site CSVs -> one clean metadata table.

Decisions this module applies (see docs/DATASET_UAV_VISLOC.md, "Decisions"):
- `filename` is the key (`num` has gaps at site 08).
- `height` is above sea level; AGL = height - DEM ground elevation at the image's lat/lon.
- `lat, lon` is the image-centre ground point; heading = Phi1 (0 = north, clockwise).
- Dropped sites (07) and frames with AGL below a minimum (taken on the ground) are removed.
- Frames away from the flight's cruise height (climb/descent) are kept but flagged.
Every dropped or flagged row is returned in a separate log table.
"""

import glob
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import rasterio

from geoloc.io.dem import DEM

COLUMNS = ["site", "region_group", "split", "filename", "camera_id", "lat", "lon",
           "height_asl", "ground_elev", "agl", "phi1", "phi2", "omega", "kappa",
           "footprint_w_m", "footprint_h_m", "gsd_m", "flags"]


def list_sites(root: str | Path) -> list[str]:
    """Site folder names ('01', '02', ...) under the dataset root."""
    return sorted(p.name for p in Path(root).iterdir() if p.is_dir() and p.name.isdigit())


def map_files(root: str | Path, site: str) -> list[str]:
    """The site's satellite GeoTIFF(s); site 09 has four tiles."""
    return sorted(glob.glob(str(Path(root) / site / "satellite*.tif")))


def map_bounds(root: str | Path, site: str) -> tuple[float, float, float, float]:
    """(left, bottom, right, top) in degrees: union of the site's GeoTIFF bounds."""
    bs = []
    for f in map_files(root, site):
        with rasterio.open(f) as src:
            bs.append(src.bounds)
    return (min(b.left for b in bs), min(b.bottom for b in bs),
            max(b.right for b in bs), max(b.top for b in bs))


def read_site_csv(root: str | Path, site: str) -> pd.DataFrame:
    """One site's CSV with columns renamed to ours. Missing attitude columns become NaN."""
    df = pd.read_csv(Path(root) / site / f"{site}.csv")
    df = df.rename(columns={"height": "height_asl", "Phi1": "phi1", "Phi2": "phi2",
                            "Omega": "omega", "Kappa": "kappa"})
    for c in ("phi1", "phi2", "omega", "kappa"):
        if c not in df:
            df[c] = np.nan
    df.insert(0, "site", site)
    return df[["site", "filename", "lat", "lon", "height_asl", "phi1", "phi2", "omega", "kappa"]]


def camera_for_site(cameras: dict, site: str) -> str:
    """Camera id whose `sites` list contains this site."""
    for cam_id, cam in cameras.items():
        if site in cam["sites"]:
            return cam_id
    raise KeyError(f"site {site} not assigned to any camera")


def footprint(agl: np.ndarray, cam: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Nadir pinhole ground footprint (width, height in m) and GSD (m/px) from AGL.

    width = 2 * AGL * tan(HFOV / 2); height scales by the image aspect ratio.
    An uncalibrated camera (hfov_deg null) gives NaN: we refuse to guess its scale.
    """
    if cam.get("hfov_deg") is None:
        nan = np.full_like(agl, np.nan, dtype=float)
        return nan, nan, nan
    w = 2 * agl * np.tan(np.radians(cam["hfov_deg"]) / 2)
    return w, w * cam["height_px"] / cam["width_px"], w / cam["width_px"]


def site_to_group(splits: dict) -> dict[str, str]:
    """site -> region-group name, from the splits config."""
    return {s: g for g, sites in splits["region_groups"].items() for s in sites}


def group_to_split(splits: dict) -> dict[str, str]:
    """region-group name -> 'test' or 'dev'."""
    test = set(splits["test_groups"])
    return {g: ("test" if g in test else "dev") for g in splits["region_groups"]}


def build_meta(root: str | Path, dem: DEM, cameras: dict, splits: dict, rules: dict
               ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clean metadata table + log of dropped/flagged rows.

    rules: {min_agl_m, cruise_tol_m}. Each flight holds a near-constant height above sea
    level, so a frame is flagged `climb` when height_asl differs from the site's median (cruise)
    height by more than cruise_tol_m. (AGL is not used here: it varies with the terrain.)
    Other flags: `outside_map` (centre outside the site's map), `uncalibrated_camera`.
    """
    log = []
    s2g, g2s = site_to_group(splits), group_to_split(splits)
    frames = []
    for site in list_sites(root):
        df = read_site_csv(root, site)
        if site in splits["dropped_sites"]:
            log.append(df.assign(action="dropped", reason="site dropped"))
            continue
        df["ground_elev"] = dem.elevation(df.lat.values, df.lon.values)
        df["agl"] = df.height_asl - df.ground_elev
        low = df.agl < rules["min_agl_m"]
        log.append(df[low].assign(action="dropped", reason=f"agl < {rules['min_agl_m']} m"))
        df = df[~low].copy()

        flags = [[] for _ in range(len(df))]
        climb = (df.height_asl - df.height_asl.median()).abs() > rules["cruise_tol_m"]
        left, bottom, right, top = map_bounds(root, site)
        outside = ~df.lon.between(left, right) | ~df.lat.between(bottom, top)
        cam_id = camera_for_site(cameras, site)
        cam = cameras[cam_id]
        for i, (c, o) in enumerate(zip(climb, outside)):
            if c:
                flags[i].append("climb")
            if o:
                flags[i].append("outside_map")
            if not cam["calibrated"]:
                flags[i].append("uncalibrated_camera")
        df["flags"] = ["|".join(f) for f in flags]
        for name, mask in (("climb", climb), ("outside_map", outside)):
            log.append(df[mask].assign(action="flagged", reason=name))

        df["camera_id"] = cam_id
        df["footprint_w_m"], df["footprint_h_m"], df["gsd_m"] = footprint(df.agl.values, cam)
        df["region_group"] = s2g[site]
        df["split"] = g2s[s2g[site]]
        frames.append(df)

    meta = pd.concat(frames, ignore_index=True)[COLUMNS]
    assert meta.filename.is_unique, "filename must be a unique key"
    log_cols = ["site", "filename", "lat", "lon", "height_asl", "agl", "action", "reason"]
    log_df = pd.concat(log, ignore_index=True).reindex(columns=log_cols)
    return meta, log_df


JPEG_REDUCTIONS = {1: cv2.IMREAD_COLOR, 2: cv2.IMREAD_REDUCED_COLOR_2,
                   4: cv2.IMREAD_REDUCED_COLOR_4, 8: cv2.IMREAD_REDUCED_COLOR_8}


def drone_image_path(root: str | Path, site: str, filename: str) -> Path:
    return Path(root) / site / "drone" / filename


def decode_reduction(native_gsd_m: float, out_gsd_m: float) -> int:
    """Largest JPEG decode reduction (1, 2, 4, 8) that keeps the image at least as sharp as
    the output GSD, i.e. native_gsd * r <= out_gsd. The remaining shrink is left to
    normalize_image's INTER_AREA pre-downscale."""
    return max([r for r in JPEG_REDUCTIONS if native_gsd_m * r <= out_gsd_m * (1 + 1e-6)],
               default=1)


def read_drone_image(path: str | Path, reduction: int = 1) -> np.ndarray:
    """RGB uint8 image, decoded at 1/reduction size directly by libjpeg (fast; equivalent to
    an area average). normalize_image accepts the smaller image and rescales K."""
    img = cv2.imread(str(path), JPEG_REDUCTIONS[reduction])
    if img is None:
        raise FileNotFoundError(path)
    return np.ascontiguousarray(img[:, :, ::-1])


def texture_score(path: str | Path, width: int = 512) -> tuple[float, int]:
    """Mean gradient magnitude of a downscaled grayscale image, plus the full-res width.

    The JPEG is decoded at 1/8 size directly (fast), resized to `width` px so both cameras
    are compared at the same pixel count, and lightly blurred to suppress JPEG noise.
    Water, forest canopy and bare fields score low; towns and roads score high.
    """
    g = cv2.imread(str(path), cv2.IMREAD_REDUCED_GRAYSCALE_8)
    if g is None:
        raise FileNotFoundError(path)
    full_w = g.shape[1] * 8
    g = cv2.resize(g, (width, round(g.shape[0] * width / g.shape[1])), interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(g.astype(np.float32) / 255.0, (3, 3), 0)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return float(np.mean(np.hypot(gx, gy))), full_w


def texture_tags(scores: pd.Series, q_low: float, q_high: float) -> tuple[pd.Series, float, float]:
    """low / medium / high by global quantiles of the score. Returns tags and the thresholds."""
    lo, hi = float(scores.quantile(q_low)), float(scores.quantile(q_high))
    tags = pd.Series(np.where(scores < lo, "low", np.where(scores < hi, "medium", "high")),
                     index=scores.index)
    return tags, lo, hi
