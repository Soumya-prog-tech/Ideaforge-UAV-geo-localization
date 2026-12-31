"""Failure diagnosis of the zero-shot thermal coarse search (scripts/diagnose_*.py,
notebooks/05_failure_diagnosis.ipynb). Diagnostics only: nothing here changes the search.

A. Query collapse ("common thermal offset"): do the cells of one thermal query point in almost
   the same direction after the map's PCA and L2 normalisation?
       cos_to_own_mean(f, v)       |cos| of each cell with its own set's mean direction
       unit_mean(f, v)             (mean direction, norm of the mean of the unit vectors)
       pre_norm_offset(proj, v)    |mean| / mean |x| of the projected, not yet normalised tokens
       random_window(F, V, n, rng) a map window of the query's size, as the reference
       direction_cos(F, V, d)      cos of every map cell with a direction (where it "lives")
       top_share(score, masks, v)  share of each mask among the best-aligned cells vs overall
B. Decoys: what is under a peak? Map rasters aligned to the feature grid (MapRasters, built
   from the prepared RGB map), window statistics by integral images (window_stats):
       texture        mean gradient magnitude of the map's luminance (Sobel, light blur)
       invalid_share  share of no-data pixels in the window (black wedges, off the map)
       dist_invalid_m distance from the window centre to the nearest no-data pixel
       water_share    share of water-like cells (water_proxy) in the window
   Water proxy: a map cell is water-like if its texture is below the map's p10 AND its colour
   spread (mean over R, G, B of the pixel std inside the cell) is below the map's p20. Lakes
   and rivers in the RGB map are flat and uniformly coloured: no edges and little colour
   variation. Without a near-infrared band (no NDVI) this is the cheapest test; it also catches
   other featureless flat surfaces (uniform roofs, bare fields, deep shadow), which for a
   DINOv2 decoy is the property that matters anyway.
C. Stripes: line_spectrum / strongest_lines find periodic lines (period in cells) along x or
   y of a heat map, a feature grid or an image.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt, gaussian_filter, median_filter, sobel


# ---- A. query collapse -----------------------------------------------------------------------

def unit_mean(f: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, float]:
    """(unit mean direction (D,), norm of the mean of the valid unit vectors in [0, 1])."""
    x = np.asarray(f, np.float32)[np.asarray(v, bool)]
    if not len(x):
        return np.zeros(np.asarray(f).shape[-1], np.float32), float("nan")
    m = x.mean(axis=0)
    nm = float(np.linalg.norm(m))
    return (m / nm if nm > 0 else m), nm


def cos_to_own_mean(f: np.ndarray, v: np.ndarray) -> np.ndarray:
    """|cos| between each valid cell vector (unit) and the mean direction of the same set."""
    d, _ = unit_mean(f, v)
    return np.abs(np.asarray(f, np.float32)[np.asarray(v, bool)] @ d)


def pre_norm_offset(proj: np.ndarray, v: np.ndarray) -> float:
    """|mean x| / mean |x| over the valid cells of projected (PCA, not normalised) tokens: 0 for
    vectors scattered around the PCA mean (the map's own tokens), near 1 for a common offset."""
    x = np.asarray(proj, np.float64)[np.asarray(v, bool)]
    if not len(x):
        return float("nan")
    return float(np.linalg.norm(x.mean(axis=0)) / np.mean(np.linalg.norm(x, axis=1)))


def random_window(features, valid, n: int, rng, min_valid: float = 0.9, tries: int = 500):
    """(features (n, n, D) float32, valid (n, n)) of a random n x n map window with at least
    min_valid valid cells, or None."""
    rows, cols = valid.shape
    for _ in range(tries):
        y, x = int(rng.integers(0, rows - n + 1)), int(rng.integers(0, cols - n + 1))
        v = np.asarray(valid[y:y + n, x:x + n])
        if v.mean() >= min_valid:
            return np.asarray(features[y:y + n, x:x + n], np.float32), v
    return None


def direction_cos(features, valid, direction: np.ndarray, chunk: int = 256) -> np.ndarray:
    """(rows, cols) cos of every map cell (unit vectors) with a unit direction; NaN invalid."""
    rows = valid.shape[0]
    d = np.asarray(direction, np.float32)
    out = np.empty(valid.shape, np.float32)
    for r in range(0, rows, chunk):
        out[r:r + chunk] = np.asarray(features[r:r + chunk], np.float32) @ d
    return np.where(np.asarray(valid, bool), out, np.nan)


def top_share(score: np.ndarray, masks: dict, valid: np.ndarray, frac: float = 0.01) -> dict:
    """{name: (share among the top-frac valid cells by score, share among all valid cells)}."""
    valid = np.asarray(valid, bool) & np.isfinite(score)
    s = score[valid]
    thr = np.quantile(s, 1 - frac)
    top = valid & (score >= thr)
    return {k: (float(np.asarray(m, bool)[top].mean()), float(np.asarray(m, bool)[valid].mean()))
            for k, m in masks.items()}


# ---- B. map rasters and window statistics ----------------------------------------------------

def gradient_magnitude(gray: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """Sobel gradient magnitude of a luminance image in [0, 255] (scaled to [0, 1]), after a
    light Gaussian blur against JPEG noise."""
    g = gaussian_filter(np.asarray(gray, np.float32) / 255.0, sigma)
    return np.hypot(sobel(g, axis=1), sobel(g, axis=0))


def block_mean(a: np.ndarray, k: int) -> np.ndarray:
    """Mean over non-overlapping k x k blocks (the array is cropped to a multiple of k)."""
    h, w = a.shape[0] // k * k, a.shape[1] // k * k
    return a[:h, :w].reshape(h // k, k, w // k, k).mean(axis=(1, 3))


def water_proxy(texture_cell: np.ndarray, colour_std_cell: np.ndarray, valid_cell: np.ndarray,
                tex_q: float = 0.10, col_q: float = 0.20) -> np.ndarray:
    """Water-like cells: texture below the map's tex_q quantile AND colour spread below its col_q
    quantile (quantiles over valid cells; module docstring)."""
    v = np.asarray(valid_cell, bool)
    t = np.quantile(texture_cell[v], tex_q)
    c = np.quantile(colour_std_cell[v], col_q)
    return v & (texture_cell < t) & (colour_std_cell < c)


@dataclass
class MapRasters:
    """Per-pixel rasters at gsd_m, aligned with a feature grid (same top-left), plus per-cell
    versions (block = cell / gsd). left, top: UTM of the top-left corner."""
    gsd_m: float
    cell_m: float
    left: float
    top: float
    valid: np.ndarray          # (H, W) bool
    texture: np.ndarray        # (H, W) float32, 0 where invalid
    water: np.ndarray          # (H, W) bool, per cell expanded to pixels
    dist_invalid_m: np.ndarray  # (H, W) float32
    texture_cell: np.ndarray   # (rows, cols)
    water_cell: np.ndarray     # (rows, cols) bool
    valid_cell: np.ndarray     # (rows, cols) share of valid pixels

    def to_px(self, e, n):
        return (np.asarray(e, float) - self.left) / self.gsd_m, (self.top - np.asarray(n, float)) / self.gsd_m


def build_rasters(rgb: np.ndarray, valid: np.ndarray, gsd_m: float, cell_m: float, left: float,
                  top: float) -> MapRasters:
    """MapRasters from an RGB map (3, H, W) uint8 and its validity, read at gsd_m on the grid's
    top-left; cells are blocks of cell_m / gsd_m pixels."""
    k = int(round(cell_m / gsd_m))
    v = np.asarray(valid, bool)
    gray = (0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]).astype(np.float32)
    tex = np.where(v, gradient_magnitude(gray), 0.0).astype(np.float32)
    rgbf = rgb.astype(np.float32)
    mean_c = np.stack([block_mean(c, k) for c in rgbf])
    sq_c = np.stack([block_mean(c * c, k) for c in rgbf])
    colour_std = np.sqrt(np.maximum(sq_c - mean_c ** 2, 0)).mean(axis=0)
    valid_cell = block_mean(v.astype(np.float32), k)
    tex_cell = block_mean(tex, k) / np.maximum(valid_cell, 1e-6)
    water_cell = water_proxy(tex_cell, colour_std, valid_cell >= 0.5)
    water = np.zeros(v.shape, bool)
    hh, ww = water_cell.shape
    water[:hh * k, :ww * k] = np.repeat(np.repeat(water_cell, k, 0), k, 1)
    dist = (distance_transform_edt(v) * gsd_m).astype(np.float32)
    return MapRasters(float(gsd_m), float(cell_m), float(left), float(top), v, tex, water & v,
                      dist, tex_cell.astype(np.float32), water_cell, valid_cell)


def _integral(a: np.ndarray) -> np.ndarray:
    out = np.zeros((a.shape[0] + 1, a.shape[1] + 1), np.float64)
    out[1:, 1:] = np.cumsum(np.cumsum(a, axis=0, dtype=np.float64), axis=1)
    return out


def _box(I: np.ndarray, r0, r1, c0, c1) -> np.ndarray:
    return I[r1, c1] - I[r0, c1] - I[r1, c0] + I[r0, c0]


def window_stats(r: MapRasters, e, n, half_m) -> pd.DataFrame:
    """Per window (square of side 2 half_m centred at (e, n)): texture (mean over its valid
    pixels), invalid_share (no-data or off the raster), dist_invalid_m (at the centre),
    water_share (of its valid pixels). Arrays broadcast; windows are clipped to the raster."""
    e, n, half_m = (np.atleast_1d(a) for a in np.broadcast_arrays(
        np.asarray(e, float), np.asarray(n, float), np.asarray(half_m, float)))
    H, W = r.valid.shape
    x, y = r.to_px(e, n)
    h = half_m / r.gsd_m
    c0, c1 = np.floor(x - h).astype(int), np.ceil(x + h).astype(int)
    r0, r1 = np.floor(y - h).astype(int), np.ceil(y + h).astype(int)
    area = (c1 - c0) * (r1 - r0)
    cc0, cc1, rr0, rr1 = (np.clip(c0, 0, W), np.clip(c1, 0, W), np.clip(r0, 0, H), np.clip(r1, 0, H))
    Iv, It, Iw = (_integral(r.valid.astype(np.float32)), _integral(r.texture),
                  _integral(r.water.astype(np.float32)))
    nv = _box(Iv, rr0, rr1, cc0, cc1)
    with np.errstate(invalid="ignore", divide="ignore"):
        tex = _box(It, rr0, rr1, cc0, cc1) / nv
        water = _box(Iw, rr0, rr1, cc0, cc1) / nv
    xi, yi = np.clip(x.astype(int), 0, W - 1), np.clip(y.astype(int), 0, H - 1)
    inside = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    return pd.DataFrame({"texture": tex, "invalid_share": 1 - nv / np.maximum(area, 1),
                         "dist_invalid_m": np.where(inside, r.dist_invalid_m[yi, xi], 0.0),
                         "water_share": water})


def classify(stats: pd.DataFrame, texture_lo: float, water_min: float = 0.5) -> pd.DataFrame:
    """low_texture (texture < texture_lo), touches_nodata (any invalid pixel), water (water
    share >= water_min), and any of them."""
    out = pd.DataFrame({"low_texture": stats.texture.fillna(0) < texture_lo,
                        "touches_nodata": stats.invalid_share > 1e-9,
                        "water": stats.water_share.fillna(0) >= water_min})
    out["any"] = out.any(axis=1)
    return out


# ---- C. stripes ------------------------------------------------------------------------------

def line_spectrum(a: np.ndarray, valid: np.ndarray, axis: int):
    """(frequencies in cycles per cell, power) of a along axis, averaged over the other axis;
    invalid cells set to the mean (so they add no lines)."""
    a = np.asarray(a, np.float64)
    v = np.asarray(valid, bool) & np.isfinite(a)
    a = np.where(v, a - a[v].mean(), 0.0)
    P = (np.abs(np.fft.rfft(a, axis=axis)) ** 2).mean(axis=1 - axis)
    return np.fft.rfftfreq(a.shape[axis])[1:], P[1:]


def strongest_lines(freq, power, lo: float = 2, hi: float = 200, k: int = 3,
                    median_size: int = 15) -> list[tuple[float, float]]:
    """[(period in cells, power / local median power)] of the k strongest lines with period in
    [lo, hi]: a ratio near 1 is noise, >> 1 a periodic pattern."""
    rel = power / np.maximum(median_filter(power, size=median_size), 1e-30)
    period = 1 / freq
    m = (period >= lo) & (period <= hi)
    idx = np.argsort(rel[m])[::-1][:k]
    return [(float(period[m][i]), float(rel[m][i])) for i in idx]


def grid_spectrum(features, valid, axis: int, dims=None):
    """line_spectrum summed over feature dims (all by default) of a (rows, cols, D) grid."""
    dims = range(features.shape[2]) if dims is None else dims
    acc = None
    for d in dims:
        f, P = line_spectrum(np.asarray(features[..., d], np.float32), valid, axis)
        acc = P if acc is None else acc + P
    return f, acc


# ---- shared: rasters aligned with a feature grid ---------------------------------------------

def rasters_for_grid(prepared_map, grid, gsd_m: float = 2.0, cache=None) -> MapRasters:
    """MapRasters over the whole feature grid (same top-left, cell = grid.cell_m), read from the
    prepared RGB map at gsd_m. cache: an .npz path to reuse (rebuilt if missing)."""
    from pathlib import Path
    rows, cols = grid.valid.shape
    left, top, cell = float(grid.transform.c), float(grid.transform.f), float(grid.cell_m)
    if cache is not None and Path(cache).exists():
        z = np.load(cache)
        if float(z["gsd_m"]) == gsd_m and float(z["cell_m"]) == cell and float(z["left"]) == left \
                and float(z["top"]) == top:
            return MapRasters(gsd_m, cell, left, top, z["valid"], z["texture"], z["water"],
                              z["dist_invalid_m"], z["texture_cell"], z["water_cell"],
                              z["valid_cell"])
    w = prepared_map.read((left, top - rows * cell, left + cols * cell, top), gsd_m=gsd_m,
                          resampling="average")
    r = build_rasters(w.data[:3], w.valid, gsd_m, cell, left, top)
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, gsd_m=gsd_m, cell_m=cell, left=left, top=top, valid=r.valid,
                            texture=r.texture, water=r.water, dist_invalid_m=r.dist_invalid_m,
                            texture_cell=r.texture_cell, water_cell=r.water_cell,
                            valid_cell=r.valid_cell)
    return r


def random_valid_points(r: MapRasters, k: int, rng, centre=None, radius_m=None,
                        tries: int = 50) -> np.ndarray:
    """(k, 2) UTM points uniform over the valid map, or over its part within radius_m of centre
    (rejection sampling); fewer rows if the disc has too little valid map."""
    H, W = r.valid.shape
    out = []
    for _ in range(tries):
        if centre is None:
            e = r.left + rng.uniform(0, W * r.gsd_m, 4 * k)
            n = r.top - rng.uniform(0, H * r.gsd_m, 4 * k)
        else:
            a, d = rng.uniform(0, 2 * np.pi, 4 * k), radius_m * np.sqrt(rng.uniform(0, 1, 4 * k))
            e, n = centre[0] + d * np.sin(a), centre[1] + d * np.cos(a)
        x, y = r.to_px(e, n)
        ok = (x >= 0) & (x < W) & (y >= 0) & (y < H)
        ok[ok] = r.valid[y[ok].astype(int), x[ok].astype(int)]
        out += list(zip(e[ok], n[ok]))
        if len(out) >= k:
            break
    return np.array(out[:k], float).reshape(-1, 2)
