"""Coarse CropTTA: does every part of the photo agree on where it is?

    r = run_croptta(img, meta_row, cam, ccfg, grid, encoder, prior_en, radius_m, p0_en, offset_deg)
    r["e"], r["n"]                 UTM of each crop's top-1 (K crops), r["s1"], r["s2"], r["p0_rank"]
    sig = crop_signals(r["e"], r["n"], r["s1"], r["s2"], r["p0_rank"], p0_en, peaks_en, sigma_m)

Idea. If the top match is real, every part of the photo points at the same place; a decoy is
usually carried by one part, so hiding that part moves the answer. We re-run only the
correlation, with some query cells masked; DINO runs once, for the one rotation the coarse
search chose (r*), and the crops are cut from those cells.

Crops (config coarse.cropTTA). V = the photo's valid cells at r*; take V's bounding box on the
canvas. `corners`: four boxes of keep_frac x keep_frac of that box, anchored at its corners;
`centre`: one centred box; `halves`: left / right / top / bottom 50 % boxes. A crop mask = box
intersect V. A crop with fewer than min_cells_frac * |V| or fewer than min_cells cells is skipped
(n_crops_used counts the rest). Crops stay IN PLACE on the n x n canvas, other cells masked, nothing
shifted: a crop's best placement is again the position of the canvas centre, directly comparable (in
metres) with the full query's top-1 P0.

Cell vectors per crop (recenter): `crop` (default) starts from the cells BEFORE self-centring (PCA
projected, L2-normalised), subtracts the mean of THIS crop's cells and re-normalises; `none` uses
the full-photo-centred cells (what the main search used) and only masks them.

Correlation: all crops in one batched call (the crops are the "rotations" axis of
geoloc.coarse.search.correlate_tiled), over the same window and the same allowed-placement rule as
the main search, min_map_overlap applied to the crop's own cell count; NMS per crop.

Signals (crop_signals; sigma = the image's sigma): per crop the distance of its top-1 from P0, then
crop_dmax_sigma, crop_dstd_sigma, crop_agree_frac (share of crops within 1 sigma of P0), crop_s1_min,
crop_margin_min (s1 - s2 of the weakest crop), crop_rank_of_P0 (worst rank of P0's location in the
crops' heat maps), crop_votes (for each full top-K peak, the crops whose top-1 is within 1 sigma of it).
Nothing here changes the coarse answer.
"""

import time

import numpy as np

from geoloc.coarse import qtransform as qt
from geoloc.coarse.query import (canvas_cells, center_cells, encode_canvases, footprint_size_m,
                                 invert_canvases, normalise_rotations, tokens_to_cells)
from geoloc.coarse.search import correlate_tiled, nms_peaks, nms_peaks_blocked, search_window
from geoloc.coarse.stats import apply_query_stats, bind_stats, encoder_of, grid_transform
from geoloc.coarse.window import allowed_mask, placement_centres, placement_of_centre

LAYOUTS = ("corners", "centre", "halves")
RECENTERS = ("crop", "none")
DEFAULTS = {"enabled": False, "layouts": ["corners"], "keep_frac": 0.75, "min_cells_frac": 0.4,
            "min_cells": 60, "recenter": "crop"}


def settings(ccfg: dict) -> dict:
    """coarse.cropTTA with the defaults filled in, validated."""
    cc = {**DEFAULTS, **((ccfg or {}).get("cropTTA") or {})}
    bad = [x for x in cc["layouts"] if x not in LAYOUTS]
    if bad or not cc["layouts"]:
        raise ValueError(f"coarse.cropTTA.layouts must be a non-empty list of {LAYOUTS}, got {cc['layouts']!r}")
    if cc["recenter"] not in RECENTERS:
        raise ValueError(f"coarse.cropTTA.recenter must be one of {RECENTERS}, got {cc['recenter']!r}")
    if not 0 < float(cc["keep_frac"]) <= 1:
        raise ValueError(f"coarse.cropTTA.keep_frac must be in (0, 1], got {cc['keep_frac']!r}")
    return cc


def crop_masks(valid: np.ndarray, cc: dict) -> tuple[np.ndarray, list[str], int]:
    """(masks (K, n, n) bool of the crops that are kept, their names, number of crops asked for).

    valid: (n, n) valid query cells at r*. See the module docstring for the boxes and the skip rule."""
    cc = settings({"cropTTA": cc})
    ys, xs = np.nonzero(valid)
    n = valid.shape[0]
    if not len(ys):
        return np.zeros((0, n, n), bool), [], 0
    r0, r1, c0, c1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    h, w = r1 - r0, c1 - c0
    kh = max(1, int(round(cc["keep_frac"] * h)))
    kw = max(1, int(round(cc["keep_frac"] * w)))
    hh, hw = -(-h // 2), -(-w // 2)
    boxes = []                                            # (name, row_lo, row_hi, col_lo, col_hi)
    for layout in cc["layouts"]:
        if layout == "corners":
            boxes += [("corner_tl", r0, r0 + kh, c0, c0 + kw), ("corner_tr", r0, r0 + kh, c1 - kw, c1),
                      ("corner_bl", r1 - kh, r1, c0, c0 + kw), ("corner_br", r1 - kh, r1, c1 - kw, c1)]
        elif layout == "centre":
            rr, cc_ = r0 + (h - kh) // 2, c0 + (w - kw) // 2
            boxes.append(("centre", rr, rr + kh, cc_, cc_ + kw))
        else:
            boxes += [("half_left", r0, r1, c0, c0 + hw), ("half_right", r0, r1, c1 - hw, c1),
                      ("half_top", r0, r0 + hh, c0, c1), ("half_bottom", r1 - hh, r1, c0, c1)]
    need = max(float(cc["min_cells_frac"]) * int(valid.sum()), int(cc["min_cells"]))
    masks, names = [], []
    for name, a, b, c, d in boxes:
        m = np.zeros((n, n), bool)
        m[a:b, c:d] = valid[a:b, c:d]
        if m.sum() >= need:
            masks.append(m)
            names.append(name)
    return (np.stack(masks) if masks else np.zeros((0, n, n), bool)), names, len(boxes)


def crop_cells(raw: np.ndarray, centred: np.ndarray, masks: np.ndarray, recenter: str,
               stats=None, tokens=None, pca=None) -> np.ndarray:
    """(K, n, n, D) float32 cell vectors of the crops, 0 outside each crop's mask.

    raw / centred: (n, n, D) cells at r* before / after the full-photo self-centring. recenter
    `crop`: raw cells, minus the mean of this crop's cells, re-normalised (a one-cell crop becomes
    0); `none`: the centred cells, masked. stats: StatsTransform (coarse.query.stats): applied to
    the re-centred crops (each crop is a canvas with its own cells); with `none` the centred cells
    already carry it. tokens (n, n, C) + pca: the raw encoder tokens of the photo, needed by a pre-PCA stats mode
    (nce_place_384): each crop is then a canvas of its own - its W acts on the crop's tokens (mu = the mean of the
    crop's valid tokens), exactly as the main search treats a canvas - and `raw` is not used."""
    if recenter not in RECENTERS:
        raise ValueError(f"recenter must be one of {RECENTERS}, got {recenter!r}")
    m = np.asarray(masks, bool)
    pre = stats is not None and stats.mode in qt.PRE_MODES
    if recenter == "crop" and pre:
        if tokens is None or pca is None:
            raise ValueError(f"stats {stats.mode} acts on the raw tokens: crop_cells needs tokens= and pca=")
        t = np.repeat(np.asarray(tokens, np.float32)[None], len(m), axis=0)
        return apply_query_stats(center_cells(tokens_to_cells(t, m, pca, stats), m), m, stats)
    src = raw if recenter == "crop" else centred
    feats = np.repeat(np.asarray(src, np.float32)[None], len(m), axis=0) * m[..., None]
    if recenter != "crop":
        return feats
    return apply_query_stats(center_cells(feats, m), m, stats)


def peak_rank_at(heat: np.ndarray, win, n: int, en, radius_cells: float, cap: int) -> tuple[float, bool]:
    """(rank, capped) of the location `en` (UTM) among the distinct NMS peaks of one heat map, as
    geoloc.eval.diagnostics.truth_rank: 1 + distinct peaks (further than one NMS radius from the
    location) that score higher. NaN if the location is outside the heat map or not allowed; capped:
    the NMS stopped at `cap` peaks still above it (a lower bound)."""
    y, x = placement_of_centre(win, en[0], en[1], n)
    y, x = int(round(float(y))), int(round(float(x)))
    if not (0 <= y < heat.shape[0] and 0 <= x < heat.shape[1]) or not np.isfinite(heat[y, x]):
        return float("nan"), False
    s = float(heat[y, x])
    yx = nms_peaks_blocked(heat, radius_cells, cap, stop_below=s)
    above = 0
    if yx:
        ys, xs = np.array(yx).T
        e, nn = placement_centres(win, ys, xs, n)
        d = np.hypot(np.asarray(e) - en[0], np.asarray(nn) - en[1])
        above = int(np.sum((heat[ys, xs] > s) & (d > radius_cells * win.cell_m)))
    capped = len(yx) >= cap and bool(heat[yx[-1]] >= s)
    return float(1 + above), capped


def crop_search(win, feats: np.ndarray, masks: np.ndarray, n: int, radius_cells: float, ccfg: dict,
                radius_m: float, p0_en=None, device: str | None = None, keep_heats: bool = False) -> dict:
    """Correlate the K crops (one batched call), apply the main search's allowed rule, NMS per crop.

    Returns arrays over the crops: e, n (UTM of the top-1; NaN if none), s1, s2, p0_rank (rank of
    p0_en's location, NaN without p0_en), plus heats (K, Hp, Wp) when keep_heats."""
    K = len(masks)
    out = {k: np.full(K, np.nan) for k in ("e", "n", "s1", "s2", "p0_rank")}
    if K == 0:
        return {**out, "heats": np.zeros((0, 0, 0), np.float32)}
    scores, counts = correlate_tiled(win.features, win.valid, feats, masks, device,
                                     ccfg["search"]["fp16"], ccfg["search"].get("max_window_cells"),
                                     ccfg["search"].get("backend", "conv"))
    ok = allowed_mask(win, counts, masks.sum(axis=(1, 2)), n, radius_m, ccfg["window"]["min_map_overlap"])
    scores = np.where(ok, scores, -np.inf).astype(np.float32)
    cap = int(ccfg.get("diag_max_peaks", 1000))
    for k in range(K):
        yx = nms_peaks(scores[k], radius_cells, 2)
        if yx:
            e, nn = placement_centres(win, yx[0][0], yx[0][1], n)
            out["e"][k], out["n"][k], out["s1"][k] = float(e), float(nn), float(scores[k][yx[0]])
            if len(yx) > 1:
                out["s2"][k] = float(scores[k][yx[1]])
        if p0_en is not None:
            out["p0_rank"][k] = peak_rank_at(scores[k], win, n, p0_en, radius_cells, cap)[0]
    return {**out, "heats": scores if keep_heats else None}


def query_at_rotation(image, meta_row, camera_cfg: dict, ccfg: dict, pca, encoder, epsg: int, centre_en,
                      offset_deg: float, stats=None, inverted: bool = False, with_tokens: bool = False):
    """The photo at heading phi1 + offset_deg only, one encoder pass. Returns (raw (n, n, D) cells
    before self-centring, centred cells (and M1 / M2 when `stats`) as the main search used them, valid (n, n), n,
    footprint_m). Same normalisation, canvas, fill, PCA and L2 norm as build_query; inverted: the
    brightness-inverted photo (the polarity the main search's top-1 was found with). with_tokens: a sixth item, the raw
    tokens (n, n, C); `raw` is then the cells WITHOUT the stats' pre-PCA transform, `centred` the full photo with it
    (what the main search used)."""
    cell, p = float(ccfg["cell_m"]), encoder.patch_px
    fw, fh, diag = footprint_size_m(meta_row, camera_cfg, epsg, centre_en)
    n = canvas_cells(diag, cell)
    canv, vpx = normalise_rotations(image, meta_row, camera_cfg, cell / p, epsg, [float(offset_deg)],
                                    n * p, centre_en)
    if inverted:
        canv = invert_canvases(canv, vpx)
    qcfg = ccfg["query"]
    raw, valid, _, tokens = encode_canvases(canv, vpx, encoder, pca, {**qcfg, "center": "none"}, return_tokens=True)
    base = tokens_to_cells(tokens, valid, pca, stats) if stats is not None and stats.mode in qt.PRE_MODES else raw
    centred = (apply_query_stats(center_cells(base, valid), valid, stats)
               if qcfg.get("center", "none") == "self" else base)
    out = (raw[0], centred[0], valid[0], n, (fw, fh, diag))
    return out + (tokens[0],) if with_tokens else out


def run_croptta(image, meta_row, camera_cfg: dict, ccfg: dict, grid, encoder, prior_en, radius_m: float,
                p0_en, offset_deg: float, device: str | None = None, keep_heats: bool = False,
                inverted: bool = False) -> dict:
    """CropTTA of one image: crops at r* = offset_deg, the same window as the main search.

    Returns the arrays of crop_search plus names, n_requested, n_used, masks, window and timings.
    p0_en: the full query's top-1 (UTM) from the coarse stage."""
    cc = settings(ccfg)
    t0 = time.perf_counter()
    stats = bind_stats(grid_transform(grid, ccfg.get("query") or {}, encoder=encoder_of(ccfg)), meta_row)
    if stats is not None and stats.members is not None:
        raise NotImplementedError("coarse.query.stats ensemble: CropTTA needs one set of cells (run it with croptta off)")
    pre = stats is not None and stats.mode in qt.PRE_MODES
    q = query_at_rotation(image, meta_row, camera_cfg, ccfg, grid.pca, encoder, grid.epsg, prior_en, offset_deg,
                          stats, inverted, with_tokens=pre)
    raw, centred, valid, n, fp = q[:5]
    tokens = q[5] if pre else None
    t1 = time.perf_counter()
    masks, names, requested = crop_masks(valid, cc)
    win = search_window(grid, prior_en, radius_m, n, ccfg)
    out = {"names": names, "n_requested": requested, "n_used": len(names), "masks": masks, "n": n,
           "window": win}
    if win is None or not len(names):
        out.update({k: np.full(len(names), np.nan) for k in ("e", "n", "s1", "s2", "p0_rank")})
        out["heats"] = None
        out["timings"] = {"query_s": t1 - t0, "corr_s": 0.0}
        return out
    feats = crop_cells(raw, centred, masks, cc["recenter"], stats, tokens, grid.pca)
    radius_cells = ccfg["nms"]["radius_frac"] * np.sqrt(fp[0] * fp[1]) / win.cell_m
    out.update(crop_search(win, feats, masks, n, radius_cells, ccfg, radius_m, p0_en, device, keep_heats))
    out["timings"] = {"query_s": t1 - t0, "corr_s": time.perf_counter() - t1}
    return out


def crop_signals(crop_e, crop_n, crop_s1, crop_s2, crop_p0_rank, p0_en, peaks_en, sigma_m: float) -> dict:
    """The per-frame CropTTA signals from the crops' top-1 positions (module docstring).

    crop_* arrays over the kept crops; p0_en: (E, N) of the full top-1; peaks_en: (K, 2) of the full
    top-K peaks (rank order); sigma_m: this image's sigma in metres. NaN when no crop was kept."""
    nan = float("nan")
    e, n = np.asarray(crop_e, float), np.asarray(crop_n, float)
    s1, s2 = np.asarray(crop_s1, float), np.asarray(crop_s2, float)
    k = len(e)
    keys = ("crop_d_m", "crop_d_sigma")
    if k == 0 or not np.isfinite(sigma_m) or sigma_m <= 0:
        return {"crop_d_m": [], "crop_d_sigma": [], "crop_dmax_sigma": nan, "crop_dstd_sigma": nan,
                "crop_agree_frac": nan, "crop_s1_min": nan, "crop_margin_min": nan,
                "crop_rank_of_P0": nan, "crop_votes": [], "crop_votes_top1": nan, "n_crops_used": k}
    d_m = np.hypot(e - p0_en[0], n - p0_en[1])
    d_s = d_m / sigma_m
    pk = np.asarray(peaks_en, float).reshape(-1, 2)
    votes = [int(np.sum(np.hypot(e - a, n - b) / sigma_m <= 1.0)) for a, b in pk]
    weakest = int(np.nanargmin(s1)) if np.isfinite(s1).any() else 0
    ranks = np.asarray(crop_p0_rank, float)
    return {"crop_d_m": d_m.tolist(), "crop_d_sigma": d_s.tolist(),
            "crop_dmax_sigma": float(np.nanmax(d_s)) if np.isfinite(d_s).any() else nan,
            "crop_dstd_sigma": float(np.nanstd(d_s)) if np.isfinite(d_s).any() else nan,
            "crop_agree_frac": float(np.mean(np.nan_to_num(d_s, nan=np.inf) <= 1.0)),
            "crop_s1_min": float(np.nanmin(s1)) if np.isfinite(s1).any() else nan,
            "crop_margin_min": float(s1[weakest] - s2[weakest]),
            "crop_rank_of_P0": float(np.nanmax(ranks)) if np.isfinite(ranks).any() else nan,
            "crop_votes": votes, "crop_votes_top1": float(votes[0]) if votes else nan,
            "n_crops_used": k}


def most_voted(votes) -> int:
    """Index (0-based, coarse rank order) of the peak with the most crop votes; ties -> better
    coarse rank. 0 for an empty list."""
    v = np.asarray(votes, float)
    return int(np.argmax(v)) if len(v) else 0      # argmax returns the first maximum = best rank
