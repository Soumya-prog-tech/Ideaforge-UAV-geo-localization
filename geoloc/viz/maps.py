"""Map thumbnails, flight tracks over them, and frame galleries (matplotlib).

    thumb, extent = map_thumbnail(ref_tif)                 # (H, W, 3) uint8, (l, r, b, t) map units
    fig, ax = plt.subplots()
    plot_tracks(ax, meta, thumb, extent, color_by="split", crs="EPSG:32649")
    fig = show_frames(meta.iloc[:8], root)                 # Thermal-UAV rows (column `path`)
    heading_rose(fig.add_subplot(projection="polar"), meta.phi1)
    rows = pick_examples(meta, {"test": meta.split == "test", ...})

Large GeoTIFFs (the 40961 x 27770 untiled ref.tif) are read decimated with nearest sampling, so
only the sampled rows are read, and the result is cached in `cache_dir` as .npz keyed by the
file's absolute path, mtime and max_px. Track axes are km from the map's lower-left corner.
"""

import hashlib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.enums import Resampling

from geoloc.io.uav_visloc import read_drone_image


def thumbnail_shape(width: int, height: int, max_px: int) -> tuple[int, int]:
    """(h, w) of a thumbnail whose longer side is at most max_px (never enlarged)."""
    s = min(1.0, max_px / max(width, height))
    return max(1, round(height * s)), max(1, round(width * s))


def _to_uint8(a: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """uint8 unchanged; anything else stretched between its 2nd and 98th valid percentiles."""
    if a.dtype == np.uint8:
        return a
    v = a[valid] if valid.any() else a.ravel()
    lo, hi = np.percentile(v, [2, 98]) if v.size else (0.0, 1.0)
    return (np.clip((a - lo) / max(hi - lo, 1e-9), 0, 1) * 255).astype(np.uint8)


def map_thumbnail(raster_path, max_px: int = 2048, cache_dir="outputs/cache/thumbs"):
    """(rgb (h, w, 3) uint8, extent (left, right, bottom, top) in the raster's CRS units).

    The extent is matplotlib's imshow order. 1 band -> grey RGB; more -> the first 3; non-uint8
    bands are stretched to 2-98 % (nodata excluded). cache_dir=None disables the cache."""
    path = Path(raster_path).resolve()
    cache = None
    if cache_dir is not None:
        key = hashlib.sha1(f"{path}|{path.stat().st_mtime_ns}|{max_px}".encode()).hexdigest()[:16]
        cache = Path(cache_dir) / f"{path.stem}_{key}.npz"
        if cache.exists():
            z = np.load(cache)
            return z["rgb"], tuple(float(x) for x in z["extent"])
    with rasterio.open(path) as src:
        h, w = thumbnail_shape(src.width, src.height, max_px)
        bands = list(range(1, min(src.count, 3) + 1))
        a = src.read(bands, out_shape=(len(bands), h, w), resampling=Resampling.nearest)
        valid = np.ones((h, w), bool) if src.nodata is None else (a != src.nodata).all(axis=0)
        b = src.bounds
    rgb = _to_uint8(np.moveaxis(a, 0, -1), valid)
    rgb = np.repeat(rgb, 3, axis=-1) if rgb.shape[-1] == 1 else rgb
    rgb = np.concatenate([rgb, rgb[..., -1:]], -1) if rgb.shape[-1] == 2 else rgb
    extent = (float(b.left), float(b.right), float(b.bottom), float(b.top))
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, rgb=rgb, extent=np.array(extent))
    return rgb, extent


def km_extent(extent) -> tuple[float, float, float, float]:
    """(left, right, bottom, top) in map units -> km from the lower-left corner."""
    left, right, bottom, top = extent
    return 0.0, (right - left) / 1e3, 0.0, (top - bottom) / 1e3


def points_km(meta, extent, crs=None) -> tuple[np.ndarray, np.ndarray]:
    """Image-centre points as km from the map's lower-left corner: from columns e, n (map
    units) if present, else lat, lon projected to `crs` (the raster's CRS)."""
    if "e" in meta and "n" in meta:
        e, n = np.asarray(meta["e"], float), np.asarray(meta["n"], float)
    elif crs is not None:
        e, n = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(
            np.asarray(meta["lon"], float), np.asarray(meta["lat"], float))
    else:
        raise ValueError("meta has no e, n columns: pass crs= (the raster's CRS) to project lat, lon")
    return (np.asarray(e) - extent[0]) / 1e3, (np.asarray(n) - extent[2]) / 1e3


def plot_tracks(ax, meta, thumb, extent, color_by: str = "split", crs=None, colors=None,
                s: float = 3.0, alpha: float = 0.8):
    """Image-centre points over the map thumbnail, one colour per category of `color_by`.

    colors: {category: colour} (default: tab10/tab20 in sorted category order). Categories are
    drawn in sorted order except "excluded", drawn last so it is not hidden. Equal aspect,
    axes in km from the map's lower-left corner. Returns ax."""
    ax.imshow(thumb, extent=km_extent(extent), origin="upper", interpolation="nearest")
    x, y = points_km(meta, extent, crs)
    cats = np.asarray(meta[color_by]).astype(str)
    order = sorted(set(cats), key=lambda c: (c == "excluded", c))    # excluded drawn last, on top
    cmap = plt.get_cmap("tab10" if len(order) <= 10 else "tab20")
    colors = colors or {c: cmap(i % cmap.N) for i, c in enumerate(order)}
    for c in order:
        m = cats == c
        ax.scatter(x[m], y[m], s=s, color=colors.get(c, "grey"), alpha=alpha, linewidths=0,
                   label=f"{c} ({m.sum()})")
    ax.set_aspect("equal")
    ax.set_xlabel("km east of the map's lower-left corner")
    ax.set_ylabel("km north")
    ax.legend(title=color_by, markerscale=4, fontsize="small", loc="best")
    return ax


def show_frames(meta_rows, root, ncols: int = 4, size: float = 3.2, agl_col: str = "agl_dsm"):
    """Grid of frames (rows with `path` relative to root, area, day_night, agl_col, phi1),
    each titled "area / day_night / <agl_col> m / phi1 deg". Returns the figure."""
    rows = list(meta_rows.itertuples()) if hasattr(meta_rows, "itertuples") else list(meta_rows)
    nrows = max(1, -(-len(rows) // ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * size, nrows * size * 0.85),
                             squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, r in zip(axes.ravel(), rows):
        img = read_drone_image(Path(root) / r.path, reduction=2)
        ax.imshow(img[..., 0] if np.ptp(img, axis=-1).max() == 0 else img, cmap="gray")
        ax.set_title(f"{r.area} / {r.day_night} / {getattr(r, agl_col):.0f} m / {r.phi1:.0f} deg",
                     fontsize="small")
    fig.tight_layout()
    return fig


def heading_rose(ax, heading_deg, bins: int = 36, title: str | None = None, color="C0"):
    """Polar histogram of headings (deg clockwise from north) on a polar `ax`: north up,
    clockwise, like a compass; bins are centred on north, east, ... (k x 360 / bins). Returns ax."""
    w = 2 * np.pi / bins
    a = np.mod(np.radians(np.asarray(heading_deg, float)) + w / 2, 2 * np.pi)   # bin 0 = north
    counts, _ = np.histogram(a, bins=bins, range=(0.0, 2 * np.pi))
    ax.bar(np.arange(bins) * w, counts, width=w, align="center", color=color, alpha=0.8)
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_yticklabels([])
    if title:
        ax.set_title(title, fontsize="small")
    return ax


def pick_examples(meta, masks: dict) -> "pd.DataFrame":
    """One row per named boolean mask over meta: the middle matching row (deterministic), with
    the name in column `example`; masks that match nothing are skipped."""
    import pandas as pd
    rows = []
    for name, m in masks.items():
        hit = meta[np.asarray(m, bool)]
        if len(hit):
            rows.append(hit.iloc[[len(hit) // 2]].assign(example=name))
    return pd.concat(rows) if rows else meta.iloc[:0].assign(example=[])
