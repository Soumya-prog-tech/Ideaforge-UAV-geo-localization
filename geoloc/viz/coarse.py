"""Figures that explain one frame's coarse search (notebooks/04_coarse_search_explained.ipynb).
Input: a replayed frame (geoloc.eval.coarse_replay.Frame) or its parts.

    plot_canvas(ax, q.canvases[r], q.valid_px[r]); plot_rotations(axes, q, chosen=r)
    rgbs = pca_rgb([qf, mf], [qv, mv]); plot_cells(ax, rgbs[0]); plot_cosine(ax, cell_cosine(...))
    plot_heat(ax, fr); plot_score_hist(ax, fr); gallery(axes, fr, prepared_map)
    plot_rotation_curves(ax, fr); plot_heat(ax, fr_whole, ref=fr) with the prior disc drawn

Map coordinates: km east and km south of the feature grid's top-left corner (the same for
every region and level of one map, so prior_disc and whole_map panels line up).
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

from geoloc.coarse.search import rotation_curve
from geoloc.coarse.window import placement_centres


def to_km(win, e, n):
    """UTM (E, N) -> (km east, km south) of the grid's top-left corner."""
    tf = win.grid_transform
    return (np.asarray(e, float) - tf.c) / 1e3, (tf.f - np.asarray(n, float)) / 1e3


def heat_extent(res) -> tuple:
    """imshow extent (left, right, bottom, top) of res.heat in km (to_km), origin upper."""
    win, n = res.window, res.query_cells
    hp, wp = res.heat.shape
    x0, y0 = to_km(win, *placement_centres(win, 0, 0, n))
    x1, y1 = to_km(win, *placement_centres(win, hp - 1, wp - 1, n))
    c = win.cell_m / 2 / 1e3
    return float(x0 - c), float(x1 + c), float(y1 + c), float(y0 - c)


def map_cells_at(win, y: int, x: int, n: int):
    """(features (n, n, D) float32, valid (n, n)) of the map under placement (y, x)."""
    return (win.features[y:y + n, x:x + n].astype(np.float32), win.valid[y:y + n, x:x + n].copy())


def cell_cosine(qf, qv, mf, mv) -> np.ndarray:
    """(n, n) cosine of query and map cell vectors (both unit), NaN where either is invalid."""
    c = np.sum(np.asarray(qf, np.float32) * np.asarray(mf, np.float32), axis=-1)
    return np.where(np.asarray(qv, bool) & np.asarray(mv, bool), c, np.nan)


def pca_rgb(features: list, valids: list, lo: float = 2, hi: float = 98) -> list:
    """The first 3 principal components of the cell vectors as RGB in [0, 1], one projection
    and one scaling for all inputs (so colours are comparable); NaN where invalid."""
    pts = np.concatenate([np.asarray(f, np.float32)[np.asarray(v, bool)]
                          for f, v in zip(features, valids)])
    mean = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - mean, full_matrices=False)
    comp = vt[:3]
    proj = (pts - mean) @ comp.T
    a, b = np.percentile(proj, lo, axis=0), np.percentile(proj, hi, axis=0)
    out = []
    for f, v in zip(features, valids):
        p = (np.asarray(f, np.float32) - mean) @ comp.T
        rgb = np.clip((p - a) / np.maximum(b - a, 1e-9), 0, 1)
        rgb[~np.asarray(v, bool)] = np.nan
        out.append(rgb)
    return out


def plot_canvas(ax, canvas, valid_px=None, title: str = ""):
    """A query canvas (filled photo), with the outline of the real-photo pixels."""
    ax.imshow(canvas, cmap="gray" if canvas.ndim == 2 else None)
    if valid_px is not None and np.asarray(valid_px).any() and not np.asarray(valid_px).all():
        ax.contour(np.asarray(valid_px, float), levels=[0.5], colors="yellow", linewidths=0.8)
    ax.set_title(title, fontsize="small")
    ax.axis("off")
    return ax


def plot_rotations(axes, q, chosen: int | None = None):
    """Every rotation's canvas side by side, titled with its heading offset."""
    for r, ax in enumerate(np.ravel(axes)):
        if r >= len(q.offsets_deg):
            ax.axis("off")
            continue
        mark = " (best)" if chosen == r else ""
        plot_canvas(ax, q.canvases[r], q.valid_px[r], f"{q.offsets_deg[r]:+g}°{mark}")
    return axes


def plot_cells(ax, rgb, title: str = ""):
    """Cell vectors shown as RGB (pca_rgb); invalid cells grey."""
    img = np.where(np.isnan(rgb), 0.5, rgb)
    ax.imshow(img, interpolation="nearest")
    ax.set_title(title, fontsize="small")
    ax.axis("off")
    return ax


def plot_cosine(ax, cos, title: str = "cosine per cell"):
    """Per-cell cosine (cell_cosine) on a diverging scale; the mean is in the title."""
    im = ax.imshow(cos, cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
    ax.set_title(f"{title}: mean {np.nanmean(cos):.3f}" if np.isfinite(cos).any() else title,
                 fontsize="small")
    ax.axis("off")
    return im


def plot_heat(ax, fr, k: int = 10, zoom_km: float | None = None, centre: str = "truth",
              vmin=None, vmax=None, extent_of=None, disc: bool = True):
    """The heat map (max over rotations) over the allowed placements, with the prior disc,
    the truth (star), the top-k peaks numbered and their NMS circles. zoom_km: half-width of a
    view around the truth (centre="truth") or the top-1 ("top1"). extent_of: another frame
    whose extent sets the axis limits (e.g. the whole-map panel for a prior-disc one)."""
    res = fr.res
    h = np.where(np.isfinite(res.heat), res.heat, np.nan)
    im = ax.imshow(h, extent=heat_extent(res), origin="upper", cmap="magma", vmin=vmin,
                   vmax=vmax, interpolation="nearest")
    win = res.window
    if disc:
        px, py = to_km(win, *fr.prior_en)
        ax.add_patch(Circle((px, py), fr.radius_m / 1e3, fill=False, color="cyan", lw=1,
                            ls="-" if fr.region == "prior_disc" else "--"))
        ax.plot(px, py, "x", color="cyan", ms=7, label="prior")
    tx, ty = to_km(win, *fr.truth_en)
    r_km = fr.nms_radius_cells * win.cell_m / 1e3
    for p in res.peaks[:k]:
        x, y = to_km(win, p["e"], p["n"])
        ax.add_patch(Circle((x, y), r_km, fill=False, color="white", lw=0.6))
        ax.text(x, y, str(p["rank"]), color="white", fontsize=7, ha="center", va="center",
                clip_on=True)     # unclipped labels outside a zoom stretch a tight-saved figure
    ax.plot(tx, ty, "*", color="lime", ms=12, mec="k", label="truth")
    if extent_of is not None:
        l, r, b, t = heat_extent(extent_of.res)
        ax.set_xlim(l, r)
        ax.set_ylim(b, t)
    if zoom_km:
        cx, cy = (tx, ty) if centre == "truth" or not res.peaks else \
            to_km(win, res.peaks[0]["e"], res.peaks[0]["n"])
        ax.set_xlim(cx - zoom_km, cx + zoom_km)
        ax.set_ylim(cy + zoom_km, cy - zoom_km)
    ax.set_xlabel("km east")
    ax.set_ylabel("km south")
    ax.legend(fontsize="x-small", loc="lower left")
    return im


def outside_disc(fr) -> list:
    """Ranks of the frame's peaks whose centre is outside its prior disc (whole-map decoys)."""
    pe, pn = fr.prior_en
    return [p["rank"] for p in fr.res.peaks
            if np.hypot(p["e"] - pe, p["n"] - pn) > fr.radius_m]


def plot_score_hist(ax, fr, bins: int = 80):
    """All allowed placement scores, with the truth's and the top-1's as vertical lines and
    the truth-rank diagnostics in the title."""
    vals = fr.res.heat[fr.res.allowed]
    ax.hist(vals, bins=bins, color="0.6")
    d = fr.diag
    ts = d.get("gt_truth_score", np.nan)
    if np.isfinite(ts):
        ax.axvline(ts, color="lime", lw=2, label=f"truth {ts:.3f}")
    if fr.res.peaks:
        s1 = fr.res.peaks[0]["score"]
        ax.axvline(s1, color="red", lw=1.5, ls="--", label=f"top-1 {s1:.3f}")
    ax.set_yscale("log")
    ax.set_xlabel("placement score (mean cosine)")
    ax.set_ylabel("placements")
    ax.set_title(f"z {d.get('gt_truth_z', np.nan):.2f} · frac_above "
                 f"{d.get('gt_truth_frac_above', np.nan):.4f} · distinct_above "
                 f"{d.get('gt_distinct_above', np.nan)} · rank {d.get('gt_peak_rank', np.nan)}",
                 fontsize="small")
    ax.legend(fontsize="small")
    return ax


def gallery_items(fr, k: int = 5) -> list[dict]:
    """The top-k peaks and the truth: label, (e, n), rotation index, score."""
    items = [{"label": f"#{p['rank']} {p['score']:.3f} "
                       f"({np.hypot(p['e'] - fr.truth_en[0], p['n'] - fr.truth_en[1]):.0f} m)",
              "en": (p["e"], p["n"]), "rot": int(fr.res.rot_idx[p["y"], p["x"]]), "score": p["score"]}
             for p in fr.res.peaks[:k]]
    y, x = fr.truth_yx
    ok = 0 <= y < fr.res.heat.shape[0] and 0 <= x < fr.res.heat.shape[1]
    items.append({"label": f"truth {fr.diag.get('gt_truth_score', np.nan):.3f}",
                  "en": fr.truth_en, "rot": int(fr.res.rot_idx[y, x]) if ok else 0,
                  "score": fr.diag.get("gt_truth_score", np.nan)})
    return items


def gallery(axes, fr, prepared_map, k: int = 5):
    """axes (2, k + 1): the query canvas at each item's best rotation (top row) next to the
    map crop of the same size and GSD at the item's place (bottom row)."""
    from geoloc.viz.priors import map_patch

    q = fr.q
    half = q.n * fr.cell_m / 2
    for j, it in enumerate(gallery_items(fr, k)):
        plot_canvas(axes[0][j], q.canvases[it["rot"]], q.valid_px[it["rot"]],
                    f"{it['label']}\n{q.offsets_deg[it['rot']]:+g}°")
        img, _ = map_patch(prepared_map, it["en"][0], it["en"][1], half, fr.cell_m / 14)
        axes[1][j].imshow(img)
        axes[1][j].axis("off")
    for j in range(len(gallery_items(fr, k)), len(axes[0])):
        axes[0][j].axis("off")
        axes[1][j].axis("off")
    return axes


def rotation_curves(fr) -> dict:
    """{label: (R,) best score per rotation} within the NMS radius of the top-1 and the truth."""
    out = {}
    if fr.res.peaks:
        p = fr.res.peaks[0]
        out["top-1"] = rotation_curve(fr.scores, (p["y"], p["x"]), fr.nms_radius_cells)
    y, x = fr.truth_yx
    if 0 <= y < fr.scores.shape[1] and 0 <= x < fr.scores.shape[2]:
        out["truth"] = rotation_curve(fr.scores, (y, x), fr.nms_radius_cells)
    return out


def plot_rotation_curves(ax, fr):
    """Score vs heading offset at the top-1 peak and at the truth (rotation_curves)."""
    for (label, c), style in zip(rotation_curves(fr).items(), ("r--o", "g-*")):
        ax.plot(fr.q.offsets_deg, c, style, label=label, ms=5)
    ax.set_xlabel("heading offset added to phi1 (deg)")
    ax.set_ylabel("best score within the NMS radius")
    ax.legend(fontsize="small")
    return ax


def truth_cells(fr):
    """(query features, query valid, map features, map valid) at the true placement, with the
    query rotation that scores best there."""
    y, x = fr.truth_yx
    r = int(fr.res.rot_idx[y, x]) if (0 <= y < fr.res.heat.shape[0]
                                       and 0 <= x < fr.res.heat.shape[1]) else 0
    mf, mv = map_cells_at(fr.res.window, y, x, fr.q.n)
    return fr.q.features[r], fr.q.valid[r], mf, mv, r


def explain_cells(axes, fr):
    """axes (3,): query cells, map cells at the truth (one PCA-RGB projection), cosine map."""
    qf, qv, mf, mv, r = truth_cells(fr)
    rq, rm = pca_rgb([qf, mf], [qv, mv])
    plot_cells(axes[0], rq, f"query cells ({fr.q.offsets_deg[r]:+g}°)")
    plot_cells(axes[1], rm, "map cells under the true placement")
    return plot_cosine(axes[2], cell_cosine(qf, qv, mf, mv))


def new_figure(cols: int, rows: int = 1, size: float = 3.2):
    return plt.subplots(rows, cols, figsize=(cols * size, rows * size), squeeze=False)
