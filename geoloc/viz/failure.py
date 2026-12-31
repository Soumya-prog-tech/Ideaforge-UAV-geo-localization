"""Figures for the failure diagnosis (notebooks/05_failure_diagnosis.ipynb), drawn from the
outputs of scripts/diagnose_offset.py, diagnose_decoys.py and diagnose_stripes.py.

    plot_cos_hists(ax, cos_values, "night")          query vs map cell-to-own-mean |cos|
    plot_direction_map(ax, cosmap, extent_km)        where the mean query direction lives
    plot_share_bars(ax, summary, run="prior")        decoy texture / no-data / water shares
    plot_line_spectrum(ax, freq_power, stride, tile) power over local median vs period
    crop_pairs(axes, items, prepared_map)            wrong top-1 crop above the truth crop
"""

import numpy as np
from scipy.ndimage import median_filter

SHARES = ["low_texture", "touches_nodata", "water", "any"]
GROUPS = ["wrong top-1", "wrong rank 2-10", "right top-1", "truth", "random allowed"]


def plot_cos_hists(ax, cos_values, split: str, bins: int = 50):
    """Density of |cos(cell, own mean)| for query cells and same-size map windows."""
    q, m = cos_values.get(f"q_{split}"), cos_values.get(f"m_{split}")
    rng = (0, 1)
    if m is not None and len(m):
        ax.hist(m, bins=bins, range=rng, density=True, alpha=0.6, color="C0",
                label=f"map windows (mean {np.mean(m):.2f})")
    if q is not None and len(q):
        ax.hist(q, bins=bins, range=rng, density=True, alpha=0.6, color="C3",
                label=f"thermal queries (mean {np.mean(q):.2f})")
    ax.set_xlabel("|cos(cell, mean of its own image)|")
    ax.set_ylabel("density")
    ax.set_title(split, fontsize="small")
    ax.legend(fontsize="small")
    return ax


def plot_direction_map(ax, cosmap, extent_km, top_frac: float = 0.01):
    """cos of every map cell with the dataset-mean query direction; the top_frac best-aligned
    cells outlined in cyan."""
    c = np.asarray(cosmap, np.float32)
    im = ax.imshow(c, extent=extent_km, origin="upper", cmap="viridis", interpolation="nearest")
    thr = np.nanquantile(c, 1 - top_frac)
    ax.contour(np.nan_to_num(c, nan=-1) >= thr, levels=[0.5], colors="cyan", linewidths=0.6,
               extent=extent_km, origin="upper")
    ax.set_xlabel("km east")
    ax.set_ylabel("km south")
    return im


def plot_share_bars(ax, summary, run: str, day_night: str = "all"):
    """Grouped bars: share of windows that are low-texture / touch no-data / water-like / any,
    per group (wrong top-1, ..., random allowed), for one run."""
    s = summary[(summary.run == run) & (summary.day_night == day_night)].set_index("group")
    groups = [g for g in GROUPS if g in s.index]
    x = np.arange(len(SHARES))
    w = 0.8 / max(len(groups), 1)
    for i, g in enumerate(groups):
        ax.bar(x + (i - (len(groups) - 1) / 2) * w, [s.loc[g, k] for k in SHARES], w,
               label=f"{g} (n={int(s.loc[g, 'n'])})")
    ax.set_xticks(x, SHARES)
    ax.set_ylim(0, 1)
    ax.set_ylabel("share of windows")
    ax.set_title(f"{run} · {day_night}", fontsize="small")
    ax.legend(fontsize="x-small")
    return ax


def relative_power(freq_power, median_size: int = 15):
    """(period in cells, power / local median power) of a stacked [freq, power] array."""
    f, P = np.asarray(freq_power)
    return 1 / f, P / np.maximum(median_filter(P, size=median_size), 1e-30)


def plot_line_spectrum(ax, freq_power, stride: float | None = None, tile: float | None = None,
                       label: str = "", lo: float = 2, hi: float = 200):
    """Line strength (power over the local median) vs period, with the encoding stride / tile."""
    period, rel = relative_power(freq_power)
    m = (period >= lo) & (period <= hi)
    ax.plot(period[m], rel[m], lw=0.8, label=label)
    for v, s, c in ((stride, "stride", "red"), (tile, "tile", "orange")):
        if v:
            ax.axvline(v, color=c, ls="--", lw=0.8, label=f"encoding {s} {v:g} cells")
    ax.set_xscale("log")
    ax.set_xlabel("period (cells)")
    ax.set_ylabel("power / local median")
    ax.legend(fontsize="x-small")
    return ax


def crop_pairs(axes, items, prepared_map, gsd_m: float = 1.0):
    """axes (2 * rows, cols): for each item (dict with e, n, te, tn, half_m, title) the map crop
    at the peak (upper row) and at the truth (lower row), same size and GSD."""
    from geoloc.viz.priors import map_patch

    axes = np.asarray(axes)
    cols = axes.shape[1]
    for ax in axes.ravel():
        ax.axis("off")
    for i, it in enumerate(items):
        r, c = 2 * (i // cols), i % cols
        if r + 1 >= axes.shape[0]:
            break
        for k, (e, n, t) in enumerate(((it["e"], it["n"], it["title"]),
                                       (it["te"], it["tn"], "truth"))):
            img, _ = map_patch(prepared_map, e, n, it["half_m"], gsd_m)
            axes[r + k, c].imshow(img)
            axes[r + k, c].set_title(t, fontsize="x-small")
    return axes
