"""Read-only helpers for the two Cartosat-3 panchromatic maps in data/reference-2 (scripts/inspect_reference2.py).

Each map is one 11.7 GB uncompressed, 256 x 256 tiled, 1-band uint16 GeoTIFF (EPSG:32643, 0.28 m) with no overviews,
so nothing here loads a whole map: `scan_map` streams it in row strips and keeps only an exact 65536-bin histogram,
a decimated copy (every `factor`-th pixel, nearest; at 16 about 4.5 m) and the nodata count; every other read is a window.

    meta = parse_meta_txt(folder / "BAND_META.txt")        # sensor, date, processing level, corners, sun, ...
    info = raster_info(folder / "BAND.tif")                # CRS, transform, size, dtype, nodata, tiling, overviews, RPCs/GCPs
    hist, thumb, n_nodata = scan_map(path, factor=16)      # one pass over the file
    stats = histogram_stats(hist)                          # percentiles, bit depth, saturation, zero share
    share = polygon_valid_share(corners, thumb != 0, origin, step)
    a = read_window_m(path, (e0, n0, e1, n1), gsd=0.3)     # a UTM window resampled to a fixed grid (float32, nodata -> 0)
    dx, dy, response = phase_shift_m(old, new, gsd=0.3)    # shift of `new` relative to `old` in metres (east, north)

Shift convention: (dx, dy) is where the new map's content sits relative to the old map's, in metres east and north: a feature
at (E, N) in the old map is at (E + dx, N + dy) in the new one. Both windows must cover the same UTM bounds on the same grid.
"""

from pathlib import Path

import cv2
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import from_bounds

NODATA = 0


def parse_meta_txt(path) -> dict:
    """BAND_META.txt (key=value per line) -> {key: str}; numbers are converted where they parse."""
    out = {}
    for line in Path(path).read_text().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            v = v.strip()
            try:
                out[k.strip()] = int(v) if v.lstrip("-").isdigit() else float(v)
            except ValueError:
                out[k.strip()] = v
    return out


def raster_info(path) -> dict:
    """Header facts of a GeoTIFF without reading pixels."""
    with rasterio.open(path) as r:
        return {"crs": str(r.crs), "epsg": r.crs.to_epsg(), "width": r.width, "height": r.height, "count": r.count,
                "dtype": r.dtypes[0], "nodata": r.nodata, "pixel_m": (abs(r.transform.a), abs(r.transform.e)),
                "transform": tuple(r.transform)[:6], "bounds": tuple(r.bounds), "overviews": r.overviews(1),
                "block": r.block_shapes[0], "compression": str(r.compression), "interleave": r.profile.get("interleave"),
                "rpcs": r.rpcs is not None, "gcps": len(r.gcps[0]), "tags": r.tags(), "size_bytes": Path(path).stat().st_size}


def scan_map(path, factor: int = 16, strip_rows: int = 1024, log=None):
    """One pass over the map in row strips: (histogram over all 65536 uint16 values, decimated copy (H//factor, W//factor)
    uint16 taking every `factor`-th pixel, number of nodata pixels). strip_rows must be a multiple of factor."""
    assert strip_rows % factor == 0
    with rasterio.open(path) as r:
        W, H = r.width, r.height
        Ws, Hs = W // factor, H // factor
        hist = np.zeros(65536, np.int64)
        thumb = np.zeros((Hs, Ws), np.uint16)
        from rasterio.windows import Window
        for r0 in range(0, H, strip_rows):
            rows = min(strip_rows, H - r0)
            a = r.read(1, window=Window(0, r0, W, rows))
            hist += np.bincount(a.ravel(), minlength=65536)
            sub = a[::factor, : Ws * factor : factor]
            i0 = r0 // factor
            thumb[i0: i0 + len(sub)] = sub[: Hs - i0]
            if log and (r0 // strip_rows) % 20 == 0:
                log(f"  {path}: row {r0}/{H}")
    return hist, thumb, int(hist[NODATA])


def histogram_stats(hist: np.ndarray, percentiles=(0.1, 1, 50, 99, 99.9)) -> dict:
    """Exact statistics of the valid (non-zero) pixels from a 65536-bin histogram: min, max, percentiles, the bit depth
    needed for the maximum, the number of distinct levels, saturation (share at the maximum) and the zero share."""
    h = hist.astype(np.int64).copy()
    total = int(h.sum())
    zero = int(h[NODATA])
    h[NODATA] = 0
    n = int(h.sum())
    vals = np.flatnonzero(h)
    cum = np.cumsum(h)
    pct = {str(p): int(np.searchsorted(cum, p / 100 * n)) for p in percentiles}
    vmax = int(vals.max())
    top = int(h[vmax])
    return {"pixels": total, "nodata": zero, "nodata_share": zero / total, "valid": n, "min": int(vals.min()), "max": vmax,
            "mean": float((h * np.arange(65536)).sum() / n), "percentiles": pct, "bits_needed": int(np.ceil(np.log2(vmax + 1))),
            "distinct_levels": int(len(vals)), "share_at_max": top / n, "share_ge_2047": float(h[2047:].sum() / n),
            "share_le_1": float(h[1] / n)}


def polygon_valid_share(corners_en: np.ndarray, valid: np.ndarray, origin_en: tuple, step_m: float) -> float:
    """Share of the polygon (4 corners, E N) lying on valid cells of a mask whose cell (i, j) covers
    [origin_e + j step, +step] x [origin_n - i step, -step] (origin = the mask's upper-left corner).
    NaN if the polygon touches nothing of the mask's frame; cells outside the mask count as invalid."""
    pts = np.column_stack([(corners_en[:, 0] - origin_en[0]) / step_m, (origin_en[1] - corners_en[:, 1]) / step_m])
    x0, y0 = np.floor(pts.min(0)).astype(int) - 1
    x1, y1 = np.ceil(pts.max(0)).astype(int) + 1
    w, h = x1 - x0, y1 - y0
    canvas = np.zeros((h, w), np.uint8)
    cv2.fillPoly(canvas, [np.round((pts - [x0, y0]) * 16).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=4)
    inside = canvas.astype(bool)
    n = int(inside.sum())
    if n == 0:
        return float("nan")
    sub = np.zeros((h, w), bool)
    ys, xs = max(y0, 0), max(x0, 0)
    ye, xe = min(y1, valid.shape[0]), min(x1, valid.shape[1])
    if ye > ys and xe > xs:
        sub[ys - y0: ye - y0, xs - x0: xe - x0] = valid[ys:ye, xs:xe]
    return float((inside & sub).sum() / n)


def read_window_m(path, bounds_en: tuple, gsd: float, band: int = 1, bands=None) -> np.ndarray:
    """A UTM window (e0, n0, e1, n1) of a raster resampled (average) onto a gsd grid -> float32 (rows, cols), or (bands, rows, cols)
    for `bands`. Pixels outside the file or equal to nodata become 0 (the area is read with boundless fill 0)."""
    e0, n0, e1, n1 = bounds_en
    cols, rows = int(round((e1 - e0) / gsd)), int(round((n1 - n0) / gsd))
    with rasterio.open(path) as r:
        win = from_bounds(e0, n0, e1, n1, r.transform)
        idx = list(bands) if bands else [band]
        a = r.read(idx, window=win, out_shape=(len(idx), rows, cols), resampling=Resampling.average, boundless=True,
                   fill_value=0).astype(np.float32)
    return a if bands else a[0]


def valid_fraction(a: np.ndarray) -> float:
    return float((a > 0).mean())


def bandpass(a: np.ndarray, s1: float = 1.5, s2: float = 8.0) -> np.ndarray:
    """Difference of Gaussians (px): keeps edges and blobs, drops the brightness level and the smooth radiometry
    differences between two sensors / dates."""
    a = a.astype(np.float32)
    return cv2.GaussianBlur(a, (0, 0), s1) - cv2.GaussianBlur(a, (0, 0), s2)


def phase_shift_m(old: np.ndarray, new: np.ndarray, gsd: float, band=(1.5, 8.0)) -> tuple[float, float, float]:
    """Shift of `new` relative to `old` (metres east dx, north dy) and the phase-correlation peak response (0..1, OpenCV),
    both windows on the same grid. Band-passed and Hanning-windowed; sub-pixel peak."""
    a, b = bandpass(old, *band), bandpass(new, *band)
    win = cv2.createHanningWindow((a.shape[1], a.shape[0]), cv2.CV_32F)
    (sx, sy), resp = cv2.phaseCorrelate(a.astype(np.float32), b.astype(np.float32), win)
    # cv2 returns the content shift of b relative to a in image axes (x east, y south): checked on a synthetic shift in the tests
    return float(sx * gsd), float(-sy * gsd), float(resp)


def grid_points(bounds_en: tuple, nx: int, ny: int, margin_m: float) -> np.ndarray:
    """nx x ny points (E, N) evenly spread over the bounds shrunk by margin_m, row by row from the north."""
    e0, n0, e1, n1 = bounds_en
    es = np.linspace(e0 + margin_m, e1 - margin_m, nx)
    ns = np.linspace(n1 - margin_m, n0 + margin_m, ny)
    return np.array([(e, n) for n in ns for e in es])


def window_around(e: float, n: float, size_m: float) -> tuple:
    h = size_m / 2
    return (e - h, n - h, e + h, n + h)


def rect_overlap(a: tuple, b: tuple):
    """Intersection of two (e0, n0, e1, n1) rectangles, or None."""
    e0, n0, e1, n1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    return (e0, n0, e1, n1) if e1 > e0 and n1 > n0 else None


def frame_view(path, e: float, n: float, w_m: float, h_m: float, heading_deg: float, gsd: float = 0.3):
    """The map around a frame's ground position for a visual check: (north-up crop with side 1.15 x the footprint diagonal,
    its UTM bounds, the same ground re-sampled in the frame's own orientation (w_m x h_m, image top = heading_deg clockwise
    from north), both float32 at `gsd`)."""
    side = max(120.0, 1.15 * float(np.hypot(w_m, h_m)))
    bounds = window_around(e, n, side)
    crop = read_window_m(path, bounds, gsd)
    cols, rows = int(round(w_m / gsd)), int(round(h_m / gsd))
    u, v = np.meshgrid(np.arange(cols) + 0.5, np.arange(rows) + 0.5)
    x, y = (u - cols / 2) * gsd, (rows / 2 - v) * gsd
    a = np.radians(heading_deg)
    ee, nn = x * np.cos(a) + y * np.sin(a), -x * np.sin(a) + y * np.cos(a)            # offsets (E, N) from the centre
    h, w = crop.shape
    mx = ((ee + side / 2) / gsd - 0.5).astype(np.float32) * (w / (side / gsd))
    my = ((side / 2 - nn) / gsd - 0.5).astype(np.float32) * (h / (side / gsd))
    return crop, bounds, cv2.remap(crop, mx, my, cv2.INTER_LINEAR, borderValue=0)


def grey_window_m(path, bounds_en: tuple, gsd: float, luma=(0.299, 0.587, 0.114)) -> np.ndarray:
    """A multi-band (R, G, B first) raster window as grey on a gsd grid: the luminance of the raw counts (the project's
    Rec.601 weights, geoloc.offline.map_prep.LUMA)."""
    rgb = read_window_m(path, bounds_en, gsd, bands=(1, 2, 3))
    return luma[0] * rgb[0] + luma[1] * rgb[1] + luma[2] * rgb[2]


# ---- preparing scene B as a map site (scripts/prepare_pan_map.py) -----------------------------------------------------------

def histogram_limits(hist: np.ndarray, pct=(2, 98)) -> tuple[float, float]:
    """Exact (lo, hi) percentiles of the valid (non-zero) pixels from a 65536-bin histogram: the ONE pair of stretch limits of a 1-band map."""
    h = np.asarray(hist, np.int64).copy()
    h[NODATA] = 0
    cum = np.cumsum(h)
    n = cum[-1]
    return tuple(float(np.searchsorted(cum, p / 100 * n)) for p in pct)


def stretch_value(a: np.ndarray, lo: float, hi: float, gamma: float = 1.0) -> np.ndarray:
    """uint16 counts -> uint8: valid pixels (> 0) map onto 1..255 with the limits clipped, nodata (0) stays 0. gamma 1 (default) is linear;
    otherwise t = clip((a - lo) / (hi - lo), 0, 1) ** gamma, so gamma < 1 brightens the shadows."""
    if gamma == 1.0:
        v = np.clip(1 + 254 * (a.astype(np.float32) - lo) / (hi - lo), 1, 255)
    else:
        t = np.clip((a.astype(np.float32) - lo) / (hi - lo), 0.0, 1.0) ** float(gamma)
        v = 1 + 254 * t
    return np.where(a > 0, v, 0).astype(np.uint8)


def stretch_to_rgb8(src_path, dst_path, lo: float, hi: float, window_px: int = 2048, log=None, gamma: float = 1.0) -> Path:
    """A 1-band uint16 map -> an 8-bit 3-band GeoTIFF on the same grid, the same value in the three bands (R = G = B), nodata 0.
    O1 (map_prep) then runs unchanged and its gray map (Rec.601 weights, which sum to 1) equals the value itself."""
    from rasterio.windows import Window
    dst_path = Path(dst_path)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(src_path) as src:
        prof = dict(driver="GTiff", dtype="uint8", count=3, width=src.width, height=src.height, crs=src.crs, transform=src.transform,
                    tiled=True, blockxsize=512, blockysize=512, compress="deflate", predictor=2, BIGTIFF="IF_SAFER", photometric="RGB")
        with rasterio.open(dst_path, "w", **prof) as dst:
            for row in range(0, src.height, window_px):
                for col in range(0, src.width, window_px):
                    win = Window(col, row, min(window_px, src.width - col), min(window_px, src.height - row))
                    v = stretch_value(src.read(1, window=win), lo, hi, gamma)
                    dst.write(np.stack([v, v, v]), window=win)
                if log:
                    log(f"  stretched rows up to {min(row + window_px, src.height)} / {src.height}")
    return dst_path
