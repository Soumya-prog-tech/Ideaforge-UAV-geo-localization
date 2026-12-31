"""Priors and search areas on the map (matplotlib): the valid-map mask, frames by category, one
prior step by step, and prior statistics. Axes are km from a reference extent's lower-left
corner (the map thumbnail's, geoloc.viz.maps.km_extent), so layers line up.

    valid, mext = map_valid_mask(pm, cfg["prior"]["mask_gsd_m"])     # mask the search area uses
    ax.imshow(thumb, extent=km_extent(text)); draw_invalid(ax, valid, mext, text)
    scatter_by(ax, meta, text, "area", marker_by="day_night", crs="EPSG:32649")
    plot_prior_example(ax, row, (thumb, text), text, valid, mext, 5000.0, pm.epsg)
    plot_dist_hist(ax, priors.prior_dist_m, 5000.0); plot_area_hist(ax, a, disc_km2, map_km2)
    max_diff = plot_seed_check(ax, priors_a, priors_b)               # both indexed by name

clipped_disc uses the rule of geoloc.eval.priors (valid cell centres strictly within R of the
prior), so its area equals the priors' search_area_km2.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, Patch, Polygon

from geoloc.geometry.crs import latlon_to_utm
from geoloc.viz.maps import points_km

PRIOR_COLS = ["prior_lat", "prior_lon", "prior_az_deg", "prior_dist_m", "search_area_km2",
              "search_area_frac"]


def km_box(extent, ref_extent) -> tuple[float, float, float, float]:
    """(left, right, bottom, top) in map units -> km from ref_extent's lower-left corner."""
    l0, b0 = ref_extent[0], ref_extent[2]
    return ((extent[0] - l0) / 1e3, (extent[1] - l0) / 1e3,
            (extent[2] - b0) / 1e3, (extent[3] - b0) / 1e3)


def map_valid_mask(pm, gsd_m: float) -> tuple[np.ndarray, tuple]:
    """(valid (H, W) bool, extent (l, r, b, t) map units) of a PreparedMap read at gsd_m: the
    window geoloc.eval.priors.valid_cell_centres reads for the search area."""
    w = pm.read(pm.bounds, gsd_m=gsd_m)
    h, wd = w.valid.shape
    left, top = w.transform.c, w.transform.f
    return w.valid, (left, left + wd * gsd_m, top - h * gsd_m, top)


def map_patch(pm, e: float, n: float, half_m: float, gsd_m: float) -> tuple[np.ndarray, tuple]:
    """(rgb (H, W, 3) uint8, extent map units) of the prepared map around (e, n), for a zoom."""
    ext = (e - half_m, e + half_m, n - half_m, n + half_m)
    w = pm.read((ext[0], ext[2], ext[1], ext[3]), gsd_m=gsd_m)
    img = np.moveaxis(w.data, 0, -1)
    return (np.repeat(img, 3, -1) if img.shape[-1] == 1 else img[..., :3]), ext


def _overlay(ax, mask, extent, ref_extent, color, alpha):
    rgba = np.zeros(mask.shape + (4,))
    rgba[mask] = (*plt.matplotlib.colors.to_rgb(color), alpha)
    ax.imshow(rgba, extent=km_box(extent, ref_extent), origin="upper", interpolation="nearest")


def draw_invalid(ax, valid, extent, ref_extent, color="red", alpha=0.35,
                 label="no map data") -> Patch:
    """Shade the invalid cells (black wedges, outside the raster). Returns a legend handle."""
    _overlay(ax, ~np.asarray(valid, bool), extent, ref_extent, color, alpha)
    return Patch(color=color, alpha=alpha, label=label)


def scatter_by(ax, meta, ref_extent, color_by: str, marker_by: str | None = None, crs=None,
               colors=None, markers=None, s: float = 4.0, alpha: float = 0.8):
    """Image-centre points, one colour per `color_by` value and one marker per `marker_by`
    value, labelled "colour / marker (n)"; the legend lists every labelled artist. Returns ax."""
    x, y = points_km(meta, ref_extent, crs)
    cv = np.asarray(meta[color_by]).astype(str)
    mv = np.asarray(meta[marker_by]).astype(str) if marker_by else np.full(len(cv), "")
    cats, kinds = sorted(set(cv)), sorted(set(mv))
    cmap = plt.get_cmap("tab10" if len(cats) <= 10 else "tab20")
    colors = colors or {c: cmap(i % cmap.N) for i, c in enumerate(cats)}
    markers = markers or dict(zip(kinds, "o^sDvP*X"))
    for c in cats:
        for k in kinds:
            m = (cv == c) & (mv == k)
            if m.any():
                label = f"{c} / {k} ({m.sum()})" if k else f"{c} ({m.sum()})"
                ax.scatter(x[m], y[m], s=s, color=colors.get(c, "grey"), marker=markers[k],
                           alpha=alpha, linewidths=0, label=label)
    ax.set_aspect("equal")
    ax.legend(markerscale=3, fontsize="x-small", loc="best", ncol=2)
    return ax


def footprint_corners(e: float, n: float, width_m: float, height_m: float,
                      heading_deg: float) -> np.ndarray:
    """(4, 2) ground corners (E, N) of a nadir frame centred at (e, n): width along the image's
    x axis, height along its y axis, image top pointing to heading_deg (clockwise from north)."""
    x = np.array([-1, 1, 1, -1]) * width_m / 2           # image right
    y = np.array([1, 1, -1, -1]) * height_m / 2          # image up
    a = np.radians(heading_deg)
    return np.column_stack([e + x * np.cos(a) + y * np.sin(a), n - x * np.sin(a) + y * np.cos(a)])


def clipped_disc(valid, extent, e: float, n: float, radius_m: float) -> np.ndarray:
    """Valid cells whose centre lies strictly within radius_m of (e, n): the allowed area."""
    h, w = valid.shape
    gx, gy = (extent[1] - extent[0]) / w, (extent[3] - extent[2]) / h
    ce = extent[0] + (np.arange(w) + 0.5) * gx
    cn = extent[3] - (np.arange(h) + 0.5) * gy
    d2 = (ce[None, :] - e) ** 2 + (cn[:, None] - n) ** 2
    return np.asarray(valid, bool) & (d2 < radius_m ** 2)


def plot_prior_example(ax, row, background, ref_extent, valid, mask_extent, radius_m: float,
                       epsg: int, zoom_m: float | None = None):
    """One prior on the map: background (img, extent map units), the disc clipped to valid map
    (shaded), the full disc (circle), truth (star), prior (cross), the frame footprint to scale.
    row: meta row merged with its prior (lat, lon, prior_lat, prior_lon, footprint_w_m,
    footprint_h_m, phi1, prior_dist_m, search_area_km2, search_area_frac). zoom_m: half-width
    of a view around the truth (default: the whole disc). Returns the allowed-area mask."""
    img, img_ext = background
    ax.imshow(img, extent=km_box(img_ext, ref_extent), origin="upper", interpolation="nearest")
    te, tn, _ = latlon_to_utm(row["lat"], row["lon"], epsg=epsg)
    pe, pn, _ = latlon_to_utm(row["prior_lat"], row["prior_lon"], epsg=epsg)
    te, tn, pe, pn = (float(v) for v in (te, tn, pe, pn))
    allowed = clipped_disc(valid, mask_extent, pe, pn, radius_m)
    _overlay(ax, allowed, mask_extent, ref_extent, "cyan", 0.25)

    def km(e, n):
        return (e - ref_extent[0]) / 1e3, (n - ref_extent[2]) / 1e3

    ax.add_patch(Circle(km(pe, pn), radius_m / 1e3, fill=False, color="cyan", lw=1.2,
                        label=f"{radius_m / 1e3:g} km disc around the prior"))
    corners = footprint_corners(te, tn, row["footprint_w_m"], row["footprint_h_m"], row["phi1"])
    ax.add_patch(Polygon(np.column_stack(km(corners[:, 0], corners[:, 1])), closed=True,
                         fill=False, color="yellow", lw=1.2, label="frame footprint"))
    ax.plot(*zip(km(pe, pn), km(te, tn)), color="white", lw=0.8, ls="--")
    ax.plot(*km(te, tn), marker="*", color="lime", ms=12, ls="", label="truth")
    ax.plot(*km(pe, pn), marker="X", color="red", ms=9, ls="", label="prior")
    cx, cy, half = (*km(te, tn), zoom_m / 1e3) if zoom_m else (*km(pe, pn), radius_m / 1e3 * 1.1)
    ax.set_xlim(cx - half, cx + half)
    ax.set_ylim(cy - half, cy + half)
    ax.set_aspect("equal")
    ax.set_title(f"prior_dist_m {row['prior_dist_m']:.0f} m · search_area_km2 "
                 f"{row['search_area_km2']:.1f} · search_area_frac {row['search_area_frac']:.2f}",
                 fontsize="small")
    ax.legend(fontsize="x-small", loc="lower left")
    return allowed


def uniform_disc_pdf(r, radius_m: float) -> np.ndarray:
    """Density of the distance of a point uniform in area over a disc: 2 r / R^2 on [0, R]."""
    r = np.asarray(r, float)
    return np.where((r >= 0) & (r <= radius_m), 2 * r / radius_m ** 2, 0.0)


def plot_dist_hist(ax, dist_m, radius_m: float, bins: int = 25):
    """Density histogram of prior -> truth distances with the uniform-in-area density."""
    ax.hist(np.asarray(dist_m, float), bins=bins, range=(0, radius_m), density=True, alpha=0.6,
            label=f"priors (n = {len(dist_m)})")
    r = np.linspace(0, radius_m, 200)
    ax.plot(r, uniform_disc_pdf(r, radius_m), color="k", label="2r / R² (uniform in area)")
    ax.set_xlabel("prior_dist_m")
    ax.set_ylabel("density (1/m)")
    ax.legend(fontsize="small")
    return ax


def plot_area_hist(ax, area_km2, disc_km2: float, map_km2: float, bins: int = 30):
    """Histogram of search_area_km2 with the full disc and the whole valid map as lines."""
    a = np.asarray(area_km2, float)
    ax.hist(a[np.isfinite(a)], bins=bins, alpha=0.6, label=f"frames (n = {np.isfinite(a).sum()})")
    ax.axvline(disc_km2, color="k", ls="--", label=f"full disc {disc_km2:.1f} km²")
    ax.axvline(map_km2, color="C3", ls=":", label=f"whole valid map {map_km2:.1f} km²")
    ax.set_xlabel("search_area_km2")
    ax.set_ylabel("frames")
    ax.legend(fontsize="small")
    return ax


def plot_frac_by(ax, df, by: str = "area", value: str = "search_area_frac"):
    """Box plot of `value` per `by` group, groups in order of their median."""
    order = df.groupby(by)[value].median().sort_values().index.tolist()
    ax.boxplot([df.loc[df[by] == g, value].dropna() for g in order], tick_labels=order)
    ax.set_ylabel(value)
    ax.tick_params(axis="x", rotation=45)
    return ax


def prior_diffs(a: pd.DataFrame, b: pd.DataFrame, cols=PRIOR_COLS) -> dict:
    """Max |a - b| per column over the names in both (frames indexed by name); NaN == NaN."""
    shared = a.index.intersection(b.index)
    out = {}
    for c in [c for c in cols if c in a and c in b]:
        x, y = a.loc[shared, c].to_numpy(float), b.loc[shared, c].to_numpy(float)
        both_nan = np.isnan(x) & np.isnan(y)
        d = np.abs(x - y)
        out[c] = float(np.max(np.where(both_nan, 0.0, d))) if len(d) else np.nan
    return out


def plot_seed_check(ax, a: pd.DataFrame, b: pd.DataFrame, col: str = "prior_lat",
                    labels=("full table", "subset"), cols=PRIOR_COLS) -> dict:
    """Scatter of `col` for the frames in both tables (indexed by name) with y = x; the title
    gives n and the max |difference|. Returns prior_diffs(a, b, cols)."""
    shared = a.index.intersection(b.index)
    x, y = a.loc[shared, col].to_numpy(float), b.loc[shared, col].to_numpy(float)
    ax.scatter(x, y, s=6)
    lo, hi = np.nanmin(np.r_[x, y]), np.nanmax(np.r_[x, y])
    ax.plot([lo, hi], [lo, hi], color="k", lw=0.8)
    diffs = prior_diffs(a, b, cols)
    ax.set_xlabel(f"{col} ({labels[0]})")
    ax.set_ylabel(f"{col} ({labels[1]})")
    ax.set_title(f"{len(shared)} shared frames · max |Δ{col}| = {diffs.get(col, np.nan):.3g}",
                 fontsize="small")
    return diffs
