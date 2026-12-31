"""Figures for Coarse CropTTA: the full heat map and the crops' heat maps of one frame, with peaks.

    names = pick_frames(per_image_df, n_right=2, n_wrong=2, seed=0)   # fixed frame names
    res = crop_heatmaps(win, raw, centred, valid, n, ccfg, radius_m, p0_en)    # synthetic or real cells
    res = frame_heatmaps(image, meta_row, camera, grid, encoder, prior_en, p0_en, offset_deg, ccfg, radius_m)
    fig = plot_crop_heats(res, truth_en, title="...")           # one panel per heat map

A heat map is the masked mean cosine of the query cells (all valid cells, or one crop's) over the
placements of the canvas in the search window (geoloc.coarse.search.correlate). Panel titles give
the crop name and its top score; the white number is the peak's rank within that panel, the lime
star the true position, the red cross the full query's top-1 (P0). Needs the GPU only in
frame_heatmaps (one encoder pass); crop_heatmaps works on cells you already have.
"""

from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

from geoloc.coarse import croptta as C
from geoloc.coarse.search import nms_peaks, search_window
from geoloc.coarse.stats import bind_stats, encoder_of, grid_transform
from geoloc.coarse.window import placement_centres
from geoloc.viz.coarse import heat_extent, to_km


def pick_frames(per_image, n_right: int = 2, n_wrong: int = 2, seed: int = 0) -> dict:
    """{"right": [names], "wrong": [names]}: frames whose coarse top-1 is within 1 sigma (right) or
    beyond 8 sigma (wrong), drawn with a fixed seed from the name-sorted lists so the notebook shows
    the same frames on every run. per_image: a run's per_image.parquet (needs name, err_score)."""
    e = per_image.set_index("name").err_score.astype(float).sort_index()
    rng = np.random.default_rng(seed)
    pools = {"right": e.index[(e <= 1.0).to_numpy()], "wrong": e.index[(e > 8.0).to_numpy()]}
    out = {}
    for tag, k in (("right", n_right), ("wrong", n_wrong)):
        pool = list(pools[tag])
        out[tag] = sorted(rng.choice(pool, size=min(k, len(pool)), replace=False).tolist()) if pool else []
    return out


def crop_heatmaps(win, raw, centred, valid, n: int, ccfg: dict, radius_m: float, p0_en,
                  device: str | None = None, stats=None) -> SimpleNamespace:
    """Heat maps of the full query and of every kept crop (panel 0 = full). raw / centred / valid:
    the (n, n, D) cells at r* before / after self-centring and the (n, n) valid mask. Returns
    names, heats (K+1, Hp, Wp), masks, win, n, peaks (per panel: list of (e, n, score)), radius_cells."""
    cc = C.settings(ccfg)
    masks, names, _ = C.crop_masks(valid, cc)
    allm = np.concatenate([valid[None], masks]) if len(masks) else valid[None]
    feats = np.concatenate([(np.asarray(centred, np.float32) * valid[..., None])[None],
                            C.crop_cells(raw, centred, masks, cc["recenter"], stats)]) if len(masks) else \
        (np.asarray(centred, np.float32) * valid[..., None])[None]
    ys, xs = np.nonzero(valid)
    fw = fh = max(ys.max() - ys.min() + 1, xs.max() - xs.min() + 1) * win.cell_m
    radius_cells = ccfg["nms"]["radius_frac"] * float(np.sqrt(fw * fh)) / win.cell_m
    out = C.crop_search(win, feats, allm, n, radius_cells, ccfg, radius_m, p0_en, device, keep_heats=True)
    peaks = []
    for h in out["heats"]:
        yx = nms_peaks(h, radius_cells, 3)
        e, nn = placement_centres(win, [p[0] for p in yx], [p[1] for p in yx], n) if yx else ([], [])
        peaks.append([(float(a), float(b), float(h[p])) for a, b, p in zip(np.atleast_1d(e), np.atleast_1d(nn), yx)])
    return SimpleNamespace(names=["full", *names], heats=out["heats"], masks=allm, win=win, n=n,
                           peaks=peaks, radius_cells=radius_cells, p0_en=p0_en)


def frame_heatmaps(image, meta_row, camera_cfg: dict, grid, encoder, prior_en, p0_en, offset_deg: float,
                   ccfg: dict, radius_m: float, device: str | None = None) -> SimpleNamespace:
    """crop_heatmaps for one real frame: one encoder pass at heading phi1 + offset_deg (GPU)."""
    stats = bind_stats(grid_transform(grid, ccfg.get("query") or {}, encoder=encoder_of(ccfg)), meta_row)
    raw, centred, valid, n, _ = C.query_at_rotation(image, meta_row, camera_cfg, ccfg, grid.pca, encoder,
                                                    grid.epsg, prior_en, offset_deg, stats)
    win = search_window(grid, prior_en, radius_m, n, ccfg)
    if win is None:
        raise ValueError("the search window is empty (prior outside the map)")
    return crop_heatmaps(win, raw, centred, valid, n, ccfg, radius_m, p0_en, device, stats)


def run_frame_heatmaps(cfg: dict, name: str, per_image, candidates, encoder=None, device: str | None = None):
    """Heat maps of one frame of a saved benchmark run (GPU, one encoder pass): reads the run's
    per_image / candidates tables (read-only), the dataset's meta and priors, the feature store and
    the photo, and replays CropTTA at the frame's best rotation with the run's own config `cfg`
    (the run folder's config.yaml). Returns (heatmaps, truth_en) for plot_crop_heats."""
    import yaml

    from geoloc.eval import datasets as ds
    from geoloc.eval.datasets import cameras_path, image_path, map_name
    from geoloc.geometry.crs import latlon_to_utm
    from geoloc.offline.features import Dinov2Encoder, load_feature_level, store_for
    from geoloc.coarse.levels import levels_needed
    from geoloc.pipeline import Pipeline

    meta = ds.load_meta(cfg)
    r = meta[meta.filename == name].iloc[0]
    pr = ds.load_priors(cfg).set_index("name").loc[name]
    img_row = per_image.set_index("name").loc[name]
    cam = yaml.safe_load(open(cameras_path(cfg)))["cameras"][r.camera_id]
    enc = encoder or Dinov2Encoder(cfg["features"]["model"], fp16=cfg["features"]["fp16"])
    m, cell = map_name(cfg, r), float(img_row.cell_m)
    use_dim = cfg["coarse"].get("use_dim")
    grids = {lv: load_feature_level(store_for(cfg, m), lv, use_dim=use_dim) for lv in levels_needed(cfg["coarse"])}
    pipe = Pipeline(cfg, grids, None, enc, None)
    grid = grids[cell]
    ccfg = cfg["coarse"] if cell == float(cfg["coarse"]["cell_m"]) else {**cfg["coarse"], "cell_m": cell}
    pe, pn, _ = latlon_to_utm(pr.prior_lat, pr.prior_lon, epsg=grid.epsg)
    top1 = candidates[(candidates.name == name) & (candidates["rank"] == 1)].iloc[0]
    te, tn, _ = latlon_to_utm(img_row.true_lat, img_row.true_lon, epsg=grid.epsg)
    image = pipe.decode(image_path(cfg, r), r, cam, cell)
    res = frame_heatmaps(image, r, cam, grid, enc, (float(pe), float(pn)), (float(top1.e), float(top1.n)),
                         float(img_row.best_rotation_deg), ccfg, float(cfg["prior"]["radius_m"]), device)
    return res, (float(te), float(tn))


def plot_crop_heats(res, truth_en=None, cols: int = 5, title: str | None = None):
    """One panel per heat map (full first): heat, peaks (white, ranked), the full top-1 (red cross),
    the truth (lime star). Returns the figure."""
    k = len(res.heats)
    rows = -(-k // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(2.6 * cols, 2.5 * rows), squeeze=False)
    win, n = res.win, res.n
    r_km = res.radius_cells * win.cell_m / 1e3
    for i, ax in enumerate(axes.ravel()):
        if i >= k:
            ax.axis("off")
            continue
        h = np.where(np.isfinite(res.heats[i]), res.heats[i], np.nan)
        ext = heat_extent(SimpleNamespace(heat=h, window=win, query_cells=n))
        ax.imshow(h, extent=ext, origin="upper", cmap="magma", interpolation="nearest")
        for j, (e, nn, _) in enumerate(res.peaks[i], 1):
            x, y = to_km(win, e, nn)
            ax.add_patch(Circle((x, y), r_km, fill=False, color="white", lw=0.5))
            ax.text(x, y, str(j), color="white", fontsize=6, ha="center", va="center", clip_on=True)
        px, py = to_km(win, *res.p0_en)
        ax.plot(px, py, "+", color="red", ms=9, mew=1.5)
        if truth_en is not None:
            tx, ty = to_km(win, *truth_en)
            ax.plot(tx, ty, "*", color="lime", ms=9, mec="k", mew=0.5)
        top = res.peaks[i][0][2] if res.peaks[i] else float("nan")
        ax.set_title(f"{res.names[i]}  s1={top:.3f}", fontsize=7)
        ax.tick_params(labelsize=5)
    if title:
        fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    return fig
