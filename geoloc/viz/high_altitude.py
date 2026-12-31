"""Figures of the high-altitude dataset (notebooks/11_high_altitude_data.ipynb). Data access: geoloc.io.high_altitude.

    fig_overview(inv, thumbs, frames, radius_m)       # all patches on one UTM map, their dates, the frames and their search discs
    fig_coverage(thumbs, frames)                      # how many patches cover each place (overlaps)
    fig_strip(inv, thumbs, frames)                    # zoom on the frames: footprints over the pan map, altitude along the strip
    fig_metadata(frames, bands)                       # altitude, GSD / footprint, heading, pitch / roll
    fig_patch_values(inv, thumbs)                     # pixel-value distribution of each patch (exact histograms)
    fig_gallery(root, frames, n)                      # frames from the lowest to the highest altitude
    fig_frames_vs_map(root, frames, inv, thumbs, n)   # frame | pan north up with the footprint | pan in the frame's orientation
    fig_overlap(inv, thumbs, pairs)                   # the same ground in two patches (of different dates), centre of the overlap

Axes are UTM kilometres (zone of the patches, EPSG:32642 here). The pan map is shown with a 1-99 % stretch of each patch's
valid pixels; pixel value 0 is no data.
"""

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, Polygon

from geoloc.io import high_altitude as ha
from geoloc.io import reference2 as r2
from geoloc.viz.priors import footprint_corners

PATCH_COLORS = plt.get_cmap("tab10").colors
ALT_CMAP = "viridis"


def patch_color(k: int):
    return PATCH_COLORS[(int(k) - 1) % len(PATCH_COLORS)]


def hist_limits(hist: np.ndarray, pct=(1, 99)) -> tuple[float, float]:
    """Value limits of the valid (non-zero) pixels at the pct percentiles of an exact histogram."""
    h = hist.astype(np.int64).copy()
    h[0] = 0
    cum = np.cumsum(h) / h.sum()
    return float(np.searchsorted(cum, pct[0] / 100)), float(np.searchsorted(cum, pct[1] / 100))


def show_patch(ax, t: ha.Thumb, every: int = 4, km: bool = True, alpha: float = 1.0):
    """Draw one thumbnail (stretched, no-data transparent) at its UTM extent."""
    a = block_mean(t.a, every)
    lo, hi = hist_limits(t.hist)
    img = np.ma.masked_equal(np.clip((a - lo) / max(hi - lo, 1.0), 0, 1) * (a > 0), 0)
    s = 1e-3 if km else 1.0
    l, r, b, top = t.extent
    ax.imshow(img, cmap="gray", vmin=0, vmax=1, extent=(l * s, r * s, b * s, top * s), alpha=alpha, interpolation="nearest")


def block_mean(a: np.ndarray, k: int) -> np.ndarray:
    """Mean of the non-zero values in k x k blocks (0 where a block has none): smooths the point-sampled thumbnail."""
    h, w = (a.shape[0] // k) * k, (a.shape[1] // k) * k
    x = a[:h, :w].astype(np.float32).reshape(h // k, k, w // k, k)
    n = (x > 0).sum(axis=(1, 3))
    return np.where(n > 0, x.sum(axis=(1, 3)) / np.maximum(n, 1), 0.0)


def valid_outline(t: ha.Thumb, every: int = 4) -> np.ndarray:
    """(K, 2) UTM outline (E, N) of the valid area of a thumbnail (largest contour, simplified)."""
    m = (t.a[::every, ::every] > 0).astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cs, key=cv2.contourArea)
    c = cv2.approxPolyDP(c, 2.0, True)[:, 0, :].astype(float)
    step = t.step_m * every
    return np.column_stack([t.extent[0] + c[:, 0] * step, t.extent[3] - c[:, 1] * step])


def _km(ax):
    ax.set_xlabel("E (km, UTM)")
    ax.set_ylabel("N (km, UTM)")
    ax.set_aspect("equal")


def fig_overview(inv: pd.DataFrame, thumbs: dict, frames: pd.DataFrame, radius_m: float):
    """All patches (later patch numbers drawn on top), their valid outlines with number and date, the frames coloured by
    altitude and each frame's search disc (prior radius + half the footprint diagonal) as a thin circle."""
    fig, ax = plt.subplots(figsize=(10, 11))
    for k, t in thumbs.items():
        show_patch(ax, t, every=6)
    for k, t in thumbs.items():
        o = valid_outline(t) * 1e-3
        ax.add_patch(Polygon(o, fill=False, ec=patch_color(k), lw=1.6))
        c = o.mean(0)
        ax.text(c[0], c[1], f"P{k}\n{inv.loc[k, 'date']:%Y-%m-%d}", color=patch_color(k), ha="center", va="center", fontsize=10,
                weight="bold", bbox=dict(fc="white", alpha=0.6, lw=0))
    for row in frames.itertuples():
        ax.add_patch(Circle((row.e * 1e-3, row.n * 1e-3), (radius_m + row.footprint_diag_m / 2) * 1e-3, fill=False,
                            ec="tab:red", lw=0.3, alpha=0.25))
    sc = ax.scatter(frames.e * 1e-3, frames.n * 1e-3, c=frames.alt, cmap=ALT_CMAP, s=6, zorder=5)
    fig.colorbar(sc, ax=ax, shrink=0.5, label="frame altitude (m)")
    ax.set_title(f"7 Cartosat-3 PAN patches, {len(frames)} UAV frames (dots) and their search discs (red circles: "
                 f"{radius_m / 1e3:.0f} km prior + half footprint)", fontsize=10)
    _km(ax)
    fig.tight_layout()
    return fig


def fig_coverage(thumbs: dict, frames: pd.DataFrame, step_m: float = 100.0):
    """Number of patches with valid pixels at each place (100 m grid) and the frame positions."""
    count, ext = ha.coverage_grid(thumbs, step_m)
    fig, ax = plt.subplots(figsize=(8, 9))
    n = int(count.max())
    cmap = plt.get_cmap("magma_r", n + 1)
    im = ax.imshow(count, cmap=cmap, vmin=-0.5, vmax=n + 0.5, extent=tuple(v * 1e-3 for v in ext), interpolation="nearest")
    fig.colorbar(im, ax=ax, ticks=range(n + 1), shrink=0.5, label="patches covering the place")
    ax.scatter(frames.e * 1e-3, frames.n * 1e-3, s=3, c="tab:cyan")
    for k, t in thumbs.items():
        o = valid_outline(t) * 1e-3
        ax.add_patch(Polygon(o, fill=False, ec=patch_color(k), lw=1))
    ax.set_title("Overlaps between the patches (frames in cyan)", fontsize=10)
    _km(ax)
    fig.tight_layout()
    return fig


def fig_strip(inv: pd.DataFrame, thumbs: dict, frames: pd.DataFrame, margin_m: float = 1500.0, gsd: float = 8.0):
    """Left: the frames' footprints (coloured by altitude) over the pan map around the flight area (read from the patches at
    `gsd`, most recent date first). Right: altitude against northing (the strip runs north-south)."""
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 9), gridspec_kw={"width_ratios": [1.4, 1]})
    l, r = frames.e.min() - margin_m, frames.e.max() + margin_m
    b, t = frames.n.min() - margin_m, frames.n.max() + margin_m
    m = ha.read_mosaic_m(inv, thumbs, (l, b, r, t), gsd)
    v = m[m > 0]
    lo, hi = np.percentile(v, [1, 99]) if v.size else (0, 1)
    ax.imshow(np.clip((m - lo) / max(hi - lo, 1.0), 0, 1), cmap="gray", extent=(l * 1e-3, r * 1e-3, b * 1e-3, t * 1e-3))
    norm = plt.Normalize(frames.alt.min(), frames.alt.max())
    cmap = plt.get_cmap(ALT_CMAP)
    for row in frames.sort_values("alt", ascending=False).itertuples():
        p = footprint_corners(row.e, row.n, row.footprint_w_m, row.footprint_h_m, row.heading_deg) * 1e-3
        ax.add_patch(Polygon(p, fill=False, ec=cmap(norm(row.alt)), lw=0.6, alpha=0.7))
    ax.scatter(frames.e * 1e-3, frames.n * 1e-3, s=2, c="red", zorder=5)
    ax.set_xlim(l * 1e-3, r * 1e-3)
    ax.set_ylim(b * 1e-3, t * 1e-3)
    ax.set_title("Frame footprints (outline colour = altitude, red = centre)", fontsize=10)
    _km(ax)
    sc = ax2.scatter(frames.alt, frames.n * 1e-3, c=frames.alt, cmap=ALT_CMAP, norm=norm, s=8)
    ax2.set_xlabel("altitude (m)")
    ax2.set_ylabel("N (km, UTM)")
    ax2.set_ylim(b * 1e-3, t * 1e-3)
    ax2.grid(alpha=0.3)
    ax2.set_title("Altitude along the strip", fontsize=10)
    fig.colorbar(sc, ax=ax2, label="altitude (m)")
    fig.tight_layout()
    return fig


def fig_metadata(frames: pd.DataFrame, bands: list[dict]):
    """Altitude histogram with the band edges, GSD and footprint against altitude, heading, pitch and roll."""
    fig, ax = plt.subplots(2, 3, figsize=(14, 7.5))
    a = ax[0, 0]
    a.hist(frames.alt, bins=40, color="tab:blue")
    for bd in bands[1:]:
        a.axvline(bd["min_m"], color="k", ls="--", lw=0.8)
    counts = frames.band.value_counts()
    a.set_title("altitude (m); bands: " + ", ".join(f"{b['name']} {counts.get(b['name'], 0)}" for b in bands), fontsize=9)
    a = ax[0, 1]
    a.plot(frames.alt, frames.gsd_m, ".", ms=3)
    a.set_xlabel("altitude (m)")
    a.set_ylabel("native GSD (m/px)")
    a.grid(alpha=0.3)
    a2 = a.twinx()
    a2.plot(frames.alt, frames.footprint_diag_m / 1e3, ".", ms=3, color="tab:orange")
    a2.set_ylabel("footprint diagonal (km)", color="tab:orange")
    a.set_title("GSD (blue) and footprint (orange)", fontsize=9)
    a = ax[0, 2]
    a.hist(frames.heading_deg, bins=36, range=(0, 360), color="tab:green")
    a.set_title("image-top heading (deg, yaw + 180 - convergence)", fontsize=9)
    a = ax[1, 0]
    a.hist(frames.pitch_w, bins=60, color="tab:purple")
    a.set_title(f"pitch (deg; median {frames.pitch_w.median():.1f}, p95 |.| {frames.pitch_w.abs().quantile(.95):.1f})", fontsize=9)
    a = ax[1, 1]
    a.hist(frames.roll_w, bins=60, color="tab:brown")
    a.set_title(f"roll (deg; median {frames.roll_w.median():.1f}, p95 |.| {frames.roll_w.abs().quantile(.95):.1f})", fontsize=9)
    a = ax[1, 2]
    a.scatter(frames.pitch_w, frames.roll_w, c=frames.alt, cmap=ALT_CMAP, s=5)
    a.set_xlabel("pitch")
    a.set_ylabel("roll")
    a.set_title("tilt by altitude (colour)", fontsize=9)
    for x in ax.ravel():
        x.tick_params(labelsize=8)
    fig.tight_layout()
    return fig


def patch_stats(inv: pd.DataFrame, thumbs: dict) -> pd.DataFrame:
    """Exact value statistics of each patch (geoloc.io.reference2.histogram_stats) as a table."""
    rows = {}
    for k, t in thumbs.items():
        s = r2.histogram_stats(t.hist)
        rows[k] = {"date": f"{inv.loc[k, 'date']:%Y-%m-%d}", "valid_km2": s["valid"] * inv.loc[k, "pixel_m"] ** 2 / 1e6,
                   "nodata_share": s["nodata_share"], "min": s["min"], "p1": s["percentiles"]["1"], "median": s["percentiles"]["50"],
                   "p99": s["percentiles"]["99"], "max": s["max"], "mean": s["mean"], "bits": s["bits_needed"]}
    return pd.DataFrame(rows).T.rename_axis("patch")


def fig_patch_values(inv: pd.DataFrame, thumbs: dict):
    """Cumulative distribution of the valid pixel values of each patch (exact histograms)."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for k, t in thumbs.items():
        h = t.hist.astype(float).copy()
        h[0] = 0
        cum = np.cumsum(h) / h.sum()
        hi = int(np.searchsorted(cum, 0.9995))
        ax.plot(np.arange(hi), cum[:hi], color=patch_color(k), label=f"P{k} {inv.loc[k, 'date']:%Y-%m-%d}")
    ax.set_xlabel("pixel value (11-bit)")
    ax.set_ylabel("share of valid pixels")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("Pixel values per patch (brightness differs between dates)", fontsize=10)
    fig.tight_layout()
    return fig


def pick_by_altitude(frames: pd.DataFrame, n: int) -> pd.DataFrame:
    """n frames at evenly spaced altitude quantiles (lowest to highest), deterministic."""
    s = frames.sort_values(["alt", "filename"]).reset_index(drop=True)
    idx = np.unique(np.round(np.linspace(0, len(s) - 1, n)).astype(int))
    return s.iloc[idx]


def fig_gallery(root, frames: pd.DataFrame, n: int = 15, cols: int = 5):
    """Frames from the lowest to the highest altitude, undistorted, 1-99 % stretch."""
    pick = pick_by_altitude(frames, n)
    rows = int(np.ceil(len(pick) / cols))
    fig, ax = plt.subplots(rows, cols, figsize=(3.2 * cols, 2.8 * rows), squeeze=False)
    for a, row in zip(ax.ravel(), pick.itertuples()):
        a.imshow(ha.load_frame(root, row), cmap="gray")
        a.set_title(f"{row.alt:.0f} m, {row.gsd_m:.1f} m/px, {row.footprint_w_m / 1e3:.2f} km wide", fontsize=8)
        a.axis("off")
    for a in ax.ravel()[len(pick):]:
        a.axis("off")
    fig.tight_layout()
    return fig


def latest_patch_at(inv: pd.DataFrame, thumbs: dict, e: float, n: float):
    """The most recent patch with valid pixels at (e, n), or None."""
    ok = [k for k, t in thumbs.items() if t.valid_at(np.array([e]), np.array([n]))[0]]
    return max(ok, key=lambda k: inv.loc[k, "date"]) if ok else None


def fig_frames_vs_map(root, frames: pd.DataFrame, inv: pd.DataFrame, thumbs: dict, n: int = 6, max_px: int = 500):
    """Per frame (spread over the altitudes): the frame | the most recent patch north up around the true position with the
    footprint | the same patch re-sampled in the frame's orientation (image top = heading_deg). Visual check of the
    position, the heading convention and the content."""
    pick = pick_by_altitude(frames, n)
    fig, ax = plt.subplots(len(pick), 3, figsize=(11, 3.4 * len(pick)), squeeze=False)
    for a3, row in zip(ax, pick.itertuples()):
        k = latest_patch_at(inv, thumbs, row.e, row.n)
        gsd = max(0.3, 1.15 * row.footprint_diag_m / max_px)
        crop, b, rot = r2.frame_view(inv.loc[k, "path"], row.e, row.n, row.footprint_w_m, row.footprint_h_m, row.heading_deg, gsd)
        lo, hi = hist_limits(thumbs[k].hist)
        a3[0].imshow(ha.load_frame(root, row), cmap="gray")
        a3[0].set_title(f"frame: {row.alt:.0f} m, heading {row.heading_deg:.0f} deg", fontsize=8)
        a3[1].imshow(np.clip((crop - lo) / (hi - lo), 0, 1), cmap="gray", extent=(b[0] - row.e, b[2] - row.e, b[1] - row.n, b[3] - row.n))
        a3[1].add_patch(Polygon(footprint_corners(0, 0, row.footprint_w_m, row.footprint_h_m, row.heading_deg), fill=False, ec="red"))
        a3[1].plot([0], [0], "r+")
        a3[1].set_title(f"P{k} ({inv.loc[k, 'date']:%Y-%m-%d}) north up, metres from truth", fontsize=8)
        a3[2].imshow(np.clip((rot - lo) / (hi - lo), 0, 1), cmap="gray")
        a3[2].set_title("same ground in the frame's orientation", fontsize=8)
        for a in a3:
            a.tick_params(labelsize=6)
    fig.tight_layout()
    return fig


def overlap_point(thumbs: dict, a: int, b: int, step_m: float = 100.0):
    """The point of the overlap of patches a and b farthest from its edge (distance transform on a step_m grid)."""
    count, ext = ha.coverage_grid({a: thumbs[a], b: thumbs[b]}, step_m)
    d = cv2.distanceTransform((count == 2).astype(np.uint8), cv2.DIST_L2, 5)
    i, j = np.unravel_index(int(np.argmax(d)), d.shape)
    return ext[0] + (j + 0.5) * step_m, ext[3] - (i + 0.5) * step_m


def fig_overlap(inv: pd.DataFrame, thumbs: dict, pairs: list[tuple], side_m: float = 800.0, gsd: float = 0.6):
    """The same side_m window in two patches of an overlap (dates in the titles), each with its own stretch."""
    fig, ax = plt.subplots(len(pairs), 2, figsize=(9, 4.5 * len(pairs)), squeeze=False)
    for a2, (a, b) in zip(ax, pairs):
        e, n = overlap_point(thumbs, a, b)
        bounds = r2.window_around(e, n, side_m)
        for x, k in zip(a2, (a, b)):
            w = r2.read_window_m(inv.loc[k, "path"], bounds, gsd)
            lo, hi = hist_limits(thumbs[k].hist)
            x.imshow(np.clip((w - lo) / (hi - lo), 0, 1), cmap="gray")
            x.set_title(f"P{k} {inv.loc[k, 'date']:%Y-%m-%d} at E {e / 1e3:.2f} N {n / 1e3:.2f} km", fontsize=8)
            x.axis("off")
    fig.tight_layout()
    return fig
