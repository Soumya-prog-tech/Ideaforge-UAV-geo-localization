"""Read-only helpers for the high-altitude dataset in data/high_altitude (notebooks/11_high_altitude_data.ipynb).

Layout: satellite_patch_<k>/BAND.tif (Cartosat-3 PAN, 1-band uint16, 11 bit, about 11 GB each, 256 x 256 tiles, no overviews)
with BAND_META.txt next to it, and uav_images/ (16-bit 320 x 256 PNG frames + metadata.csv in the kit's format).

    inv = inventory(root)                                  # one row per patch: product, date, raster header, UTM bounds
    frames = read_frames(root, epsg, bands)                # metadata.csv + UTM position, GSD, footprint, image-top heading, band
    thumbs = load_thumbs(cache_dir, inv)                   # patch -> Thumb (decimated copy, UTM extent), from scripts/inspect_high_altitude.py
    inside = patches_at(thumbs, e, n)                      # (N, P) bool: which patches hold valid pixels at each point
    cov = search_coverage(frames, thumbs, combos, radius)  # share of each frame's search disc that a set of patches covers
    img = load_frame(root, row)                            # one frame undistorted and stretched to 8 bit (the pipeline's prepare_frame)
    a = read_mosaic_m(inv, thumbs, bounds, gsd)            # a UTM window from the patches (latest date first), read in chunks

Nothing here reads a whole patch except `scan_map` in geoloc.io.reference2 (used by the script); other reads are windows.
Pixel value 0 is treated as "no data" in every patch, also in a patch whose header declares no nodata value.
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from pyproj import Transformer

from geoloc.geometry.convergence import grid_convergence_deg
from geoloc.io.frame_prep import prepare_frame
from geoloc.io.reference2 import parse_meta_txt, raster_info

PATCH_GLOB = "satellite_patch_*"
FRAMES_DIR = "uav_images"


def patch_dirs(root) -> list[Path]:
    """satellite_patch_<k> folders sorted by k."""
    return sorted(Path(root).glob(PATCH_GLOB), key=lambda p: int(p.name.rsplit("_", 1)[1]))


def _corners_ok(meta: dict) -> bool:
    """False when the corner coordinates in BAND_META.txt are unusable (all four the same point)."""
    pts = {(meta.get(f"Image{c}Lat"), meta.get(f"Image{c}Lon")) for c in ("UL", "UR", "LR", "LL")}
    return len(pts) == 4


def inventory(root) -> pd.DataFrame:
    """One row per patch from the GeoTIFF header and BAND_META.txt (no pixels read)."""
    rows = []
    for d in patch_dirs(root):
        meta = parse_meta_txt(d / "BAND_META.txt")
        info = raster_info(d / "BAND.tif")
        l, b, r, t = info["bounds"]
        rows.append({"patch": int(d.name.rsplit("_", 1)[1]), "product_id": str(meta.get("ProductID")),
                     "satellite": meta.get("SatID"), "sensor": meta.get("Sensor"),
                     "date": pd.to_datetime(meta.get("DateOfPass"), format="%d-%b-%Y"),
                     "level": meta.get("ProcessingLevel"), "epsg": info["epsg"], "pixel_m": info["pixel_m"][0],
                     "width": info["width"], "height": info["height"], "dtype": info["dtype"], "nodata": info["nodata"],
                     "size_gb": info["size_bytes"] / 1e9, "left": l, "bottom": b, "right": r, "top": t,
                     "extent_km": f"{(r - l) / 1e3:.1f} x {(t - b) / 1e3:.1f}", "meta_corners_ok": _corners_ok(meta),
                     "path": str(d / "BAND.tif")})
    return pd.DataFrame(rows).set_index("patch")


def band_of(alt, bands: list[dict]) -> np.ndarray:
    """Altitude band name per value (config `altitude_bands`: name, min_m, max_m; min inclusive)."""
    alt = np.asarray(alt, float)
    out = np.full(alt.shape, "", dtype=object)
    for b in bands:
        out[(alt >= b["min_m"]) & (alt < b["max_m"])] = b["name"]
    return out


def read_frames(root, epsg: int, bands: list[dict]) -> pd.DataFrame:
    """metadata.csv plus e, n (UTM of the true position), gsd_m (alt / f), the nadir footprint, the compass direction of the
    image top (yaw + 180 - grid convergence: geoloc.geometry.attitude; north-up in the UTM grid) and the altitude band."""
    m = pd.read_csv(Path(root) / FRAMES_DIR / "metadata.csv")
    e, n = Transformer.from_crs(4326, epsg, always_xy=True).transform(m.lon_gtruth.to_numpy(), m.lat_gtruth.to_numpy())
    f = (m.cam_fx + m.cam_fy) / 2
    m["e"], m["n"] = e, n
    m["gsd_m"] = m.alt / f
    w, h = frame_size(root)
    m["footprint_w_m"], m["footprint_h_m"] = w * m.gsd_m, h * m.gsd_m
    m["footprint_diag_m"] = np.hypot(m.footprint_w_m, m.footprint_h_m)
    gamma = grid_convergence_deg(m.lat_gtruth, m.lon_gtruth, epsg)
    m["heading_deg"] = (m.yaw + 180.0 - gamma) % 360.0
    m["pitch_w"] = (m.pitch + 180.0) % 360.0 - 180.0         # angles in [-180, 180)
    m["roll_w"] = (m.roll + 180.0) % 360.0 - 180.0
    m["band"] = band_of(m.alt, bands)
    return m


def frame_size(root) -> tuple[int, int]:
    """(width, height) of the frames (all frames have the same camera)."""
    first = pd.read_csv(Path(root) / FRAMES_DIR / "metadata.csv", nrows=1).filename[0]
    h, w = cv2.imread(str(Path(root) / FRAMES_DIR / first), cv2.IMREAD_UNCHANGED).shape[:2]
    return w, h


def load_frame(root, row, pct=(1, 99)) -> np.ndarray:
    """One frame undistorted with the metadata's intrinsics and stretched to 8 bit (geoloc.io.frame_prep.prepare_frame)."""
    raw = cv2.imread(str(Path(root) / FRAMES_DIR / row.filename), cv2.IMREAD_UNCHANGED)
    K = np.array([[row.cam_fx, 0, row.cam_cx], [0, row.cam_fy, row.cam_cy], [0, 0, 1.0]])
    dist = np.array([row.cam_k1, row.cam_k2, row.cam_p1, row.cam_p2, row.cam_k3])
    h, w = raw.shape
    f = (row.cam_fx + row.cam_fy) / 2
    K_new = np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1.0]])
    return prepare_frame(raw, K, dist, K_new, pct)


@dataclass
class Thumb:
    """Decimated copy of one patch: every `factor`-th pixel, its UTM extent (left, right, bottom, top) and cell size (m)."""
    a: np.ndarray
    extent: tuple
    step_m: float
    hist: np.ndarray

    def valid_at(self, e, n) -> np.ndarray:
        """True where (e, n) falls on a non-zero cell of the thumbnail."""
        l, r, b, t = self.extent
        j = np.floor((np.asarray(e) - l) / self.step_m).astype(int)
        i = np.floor((t - np.asarray(n)) / self.step_m).astype(int)
        ok = (i >= 0) & (j >= 0) & (i < self.a.shape[0]) & (j < self.a.shape[1])
        out = np.zeros(np.shape(e), bool)
        out[ok] = self.a[i[ok], j[ok]] > 0
        return out


def thumb_extent(row, factor: int, shape) -> tuple:
    """UTM extent of a decimated copy whose cell (i, j) is the pixel (i * factor, j * factor) of the patch."""
    step = row.pixel_m * factor
    return (row.left, row.left + shape[1] * step, row.top - shape[0] * step, row.top), step


def load_thumbs(cache_dir, inv: pd.DataFrame, factor: int) -> dict:
    """patch -> Thumb from the scan caches (scan_<patch>.npz: hist, thumb)."""
    out = {}
    for k, row in inv.iterrows():
        z = np.load(Path(cache_dir) / f"scan_{k}.npz")
        ext, step = thumb_extent(row, factor, z["thumb"].shape)
        out[k] = Thumb(z["thumb"], ext, step, z["hist"])
    return out


def patches_at(thumbs: dict, e, n) -> pd.DataFrame:
    """(N points x patches) bool: valid pixels of each patch at each point."""
    return pd.DataFrame({k: t.valid_at(e, n) for k, t in thumbs.items()})


def disc_points(e: float, n: float, radius_m: float, rng, k: int = 400) -> tuple[np.ndarray, np.ndarray]:
    """k points uniform in a disc (area-uniform: r = R sqrt(u))."""
    th = rng.uniform(0, 2 * np.pi, k)
    rr = radius_m * np.sqrt(rng.uniform(0, 1, k))
    return e + rr * np.cos(th), n + rr * np.sin(th)


def search_coverage(frames: pd.DataFrame, thumbs: dict, combos: list[tuple], radius_m: float, seed: int = 0,
                    k: int = 400) -> pd.DataFrame:
    """Per frame and set of patches: the share of its search disc (prior radius + half the footprint diagonal, around the
    true position) on valid pixels of at least one patch of the set. Monte-Carlo with k points per frame, fixed seed."""
    rng = np.random.default_rng(seed)
    out = {"+".join(map(str, c)): [] for c in combos}
    for row in frames.itertuples():
        pe, pn = disc_points(row.e, row.n, radius_m + row.footprint_diag_m / 2, rng, k)
        inside = patches_at(thumbs, pe, pn)
        for c in combos:
            out["+".join(map(str, c))].append(float(inside[list(c)].any(axis=1).mean()))
    return pd.DataFrame(out, index=frames.filename)


def coverage_grid(thumbs: dict, step_m: float, bounds=None) -> tuple[np.ndarray, tuple]:
    """Number of patches with valid pixels on a step_m grid over the union of the patches (or `bounds` l, b, r, t)."""
    if bounds is None:
        l = min(t.extent[0] for t in thumbs.values()); r = max(t.extent[1] for t in thumbs.values())
        b = min(t.extent[2] for t in thumbs.values()); t_ = max(t.extent[3] for t in thumbs.values())
    else:
        l, b, r, t_ = bounds
    ee, nn = np.meshgrid(np.arange(l, r, step_m) + step_m / 2, np.arange(t_, b, -step_m) - step_m / 2)
    count = sum(t.valid_at(ee, nn).astype(np.uint8) for t in thumbs.values())
    return count, (l, l + ee.shape[1] * step_m, t_ - ee.shape[0] * step_m, t_)


def read_mosaic_m(inv: pd.DataFrame, thumbs: dict, bounds_en: tuple, gsd: float, chunk_m: float = 2000.0) -> np.ndarray:
    """A UTM window (e0, n0, e1, n1) at `gsd` (average resampling) filled from the patches, the most recent date first, in
    chunks of chunk_m (a read never holds more than one chunk at full resolution). 0 = no patch has data there."""
    from geoloc.io.reference2 import read_window_m
    e0, n0, e1, n1 = bounds_en
    cols, rows = int(round((e1 - e0) / gsd)), int(round((n1 - n0) / gsd))
    out = np.zeros((rows, cols), np.float32)
    order = inv.sort_values("date", ascending=False).index
    step = max(1, int(chunk_m // gsd))
    for r0 in range(0, rows, step):
        for c0 in range(0, cols, step):
            r1, c1 = min(rows, r0 + step), min(cols, c0 + step)
            b = (e0 + c0 * gsd, n1 - r1 * gsd, e0 + c1 * gsd, n1 - r0 * gsd)
            ee, nn = np.meshgrid(np.linspace(b[0], b[2], 5), np.linspace(b[1], b[3], 5))
            sub = out[r0:r1, c0:c1]
            for k in order:
                if not thumbs[k].valid_at(ee, nn).any():
                    continue
                w = read_window_m(inv.loc[k, "path"], b, gsd)
                fill = (sub == 0) & (w > 0)
                sub[fill] = w[fill]
                if (sub > 0).all():
                    break
    return out
