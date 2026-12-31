"""Coarse search, CFOG mode A (rerank): the top-K DINOv2 peaks re-scored with CFOG on the gray map (default off).

    coarse.cfog: {enabled: true, mode: rerank, k: 50, gsd_div: [4], shift_cells: 1, rot_neighbours: 1,
                  alpha: 0.5, n_orient: 9, sigma_px: 0.8, fuse_div: 4}
    res = rerank(res, q, gray_map, ccfg)        # CoarseResult with the peaks reordered; no-op when not enabled

Why. DINOv2 + W is trained on thermal-vs-RGB pairs; a panchromatic map (NIR in the band, vegetation bright) flips contrast
polarity for some scenes. CFOG (geoloc.coarse.cfog) is invariant to the sign of contrast, needs no training and works on the
gray map we already have. The DINOv2 search stays the proposer (K = 50 NMS peaks instead of nms.top_k = 10); CFOG re-scores each.

For every candidate (placement centre e, n; chosen rotation r):
  - query: the canvas of r and of its +-rot_neighbours rotations (the polarity-0 canvases: CFOG does not need the inverted
    ones), gray, area-resampled to g = cell_m / d metres per pixel (d in gsd_div), CFOG with its valid mask;
  - map: the gray map around (e, n), (n + 2 shift_cells) cells wide, read at g with area averaging, CFOG;
  - s_cfog(d) = the best masked mean dot product (geoloc.coarse.cfog.cfog_scores) over the rotations and the (2 shift_cells d + 1)^2
    shifts, i.e. the search is +-shift_cells cells around the DINOv2 placement.
Fused score = z_dino + alpha z_cfog(d = fuse_div), each z-scored over the frame's K candidates (a candidate CFOG could not score,
because the map under it is missing, gets z_cfog = 0). The first nms.top_k of the fused order replace res.peaks; a peak keeps its DINOv2
`score` (what the confidence features expect) and gains rank_dino, z_dino, z_cfog, fused and s_cfog_d<d>. Every candidate's
numbers are in res.cfog_pool (and per_image.cfog_pool as JSON, geoloc/coarse/cfog_rerank.pool_json) so alpha and the GSD can be
chosen offline, out of fold (scripts/cfog_cv.py). The heat map and the heat-based truth diagnostics (gt_peak_rank, gt_truth_z)
are the DINOv2 ones, unchanged.
"""

import dataclasses
import json
import time

import cv2
import numpy as np

from geoloc.coarse.cfog import cfog, cfog_scores

DEFAULTS = {"enabled": False, "mode": "rerank", "k": 50, "gsd_div": [4], "fuse_div": 4, "shift_cells": 1,
            "rot_neighbours": 1, "alpha": 0.5, "n_orient": 9, "sigma_px": 0.8}
MODES = ("rerank",)


def settings(ccfg: dict) -> dict:
    """coarse.cfog with the defaults filled in, validated."""
    s = {**DEFAULTS, **(ccfg.get("cfog") or {})}
    if s["mode"] not in MODES:
        raise ValueError(f"coarse.cfog.mode must be one of {MODES}, got {s['mode']!r}")
    s["gsd_div"] = [int(d) for d in np.atleast_1d(s["gsd_div"])]
    if int(s["fuse_div"]) not in s["gsd_div"]:
        raise ValueError(f"coarse.cfog.fuse_div {s['fuse_div']} must be one of gsd_div {s['gsd_div']}")
    return s


def enabled(ccfg: dict) -> bool:
    return bool((ccfg.get("cfog") or {}).get("enabled", False))


def pool_size(ccfg: dict) -> int:
    """NMS peaks the search must produce: nms.top_k, or the CFOG pool K when mode A is on."""
    k = int(ccfg["nms"]["top_k"])
    return max(k, int(settings(ccfg)["k"])) if enabled(ccfg) else k


def _gray(canvas: np.ndarray) -> np.ndarray:
    return canvas.mean(axis=-1).astype(np.float32) if canvas.ndim == 3 else canvas.astype(np.float32)


def query_cfog(q, ci: int, d: int, s: dict, device=None):
    """(desc, ok) of canvas ci at cell_m / d m/px. The canvas has n * 14 px per side at cell_m / 14; the result n * d px."""
    t = q.n * d
    g = cv2.resize(_gray(q.canvases[ci]), (t, t), interpolation=cv2.INTER_AREA)
    v = cv2.resize(q.valid_px[ci].astype(np.float32), (t, t), interpolation=cv2.INTER_AREA) > 0.999
    return cfog(g, v, s["n_orient"], s["sigma_px"], device=device)


def map_cfog(gray_map, e: float, n: float, q, d: int, s: dict, device=None):
    """(desc, ok) of the gray map around (e, n): (q.n + 2 shift_cells) cells wide, at cell_m / d m/px."""
    half = (q.n / 2.0 + s["shift_cells"]) * q.cell_m
    w = gray_map.read((e - half, n - half, e + half, n + half), gsd_m=q.cell_m / d, resampling="average")
    return cfog(w.data[0], w.valid, s["n_orient"], s["sigma_px"], device=device)


def candidate_score(gray_map, peak: dict, q, s: dict, d: int, qcache: dict, device=None) -> float:
    """s_cfog of one candidate at divisor d (NaN if the map under it is missing)."""
    pol0 = np.flatnonzero(q.polarity == 0)
    offs = q.offsets_deg[pol0]
    j = int(np.argmin(np.abs(offs - peak["rotation_deg"])))
    use = [pol0[i] for i in range(max(0, j - s["rot_neighbours"]), min(len(pol0), j + s["rot_neighbours"] + 1))]
    md, mo = map_cfog(gray_map, peak["e"], peak["n"], q, d, s, device)
    if not mo.any():
        return float("nan")
    for ci in use:
        if (ci, d) not in qcache:
            qcache[(ci, d)] = query_cfog(q, ci, d, s, device)
    Q = np.stack([qcache[(ci, d)][0] for ci in use])
    O = np.stack([qcache[(ci, d)][1] for ci in use])
    sc, ct = cfog_scores(Q, O, md, mo, device, backend="fft")         # all rotations in one FFT pass (the conv2d path is 10-20x slower here)
    sc = np.where(ct > 0.5 * O.sum(axis=(1, 2))[:, None, None], sc, -np.inf)    # at least half of the query's valid pixels over valid map
    best = float(sc.max())
    return best if np.isfinite(best) else float("nan")


def zscore(x: np.ndarray) -> np.ndarray:
    """(x - mean) / std over the finite entries; NaN entries -> 0; all-equal -> 0."""
    x = np.asarray(x, float)
    fin = np.isfinite(x)
    out = np.zeros_like(x)
    if fin.sum() > 1 and x[fin].std() > 0:
        out[fin] = (x[fin] - x[fin].mean()) / x[fin].std()
    return out


def fuse(z_dino: np.ndarray, z_cfog: np.ndarray, alpha: float) -> np.ndarray:
    return np.asarray(z_dino, float) + float(alpha) * np.asarray(z_cfog, float)


def rerank(res, q, gray_map, ccfg: dict, device=None):
    """res with the K pool peaks re-scored and the first nms.top_k of the fused order as its peaks. No-op (res) when mode A is off,
    there is no gray map or no peak."""
    if not enabled(ccfg) or res is None or not res.peaks or gray_map is None:
        return res
    from geoloc.coarse.search import coarse_signals
    s = settings(ccfg)
    t0 = time.perf_counter()
    pool = res.peaks[:int(s["k"])]
    qcache: dict = {}
    sc = {d: np.array([candidate_score(gray_map, p, q, s, d, qcache, device) for p in pool]) for d in s["gsd_div"]}
    z_dino = zscore([p["score"] for p in pool])
    z = {d: zscore(sc[d]) for d in s["gsd_div"]}
    fused = fuse(z_dino, z[s["fuse_div"]], s["alpha"])
    order = np.argsort(-fused, kind="stable")
    pool_rows = [{"rank_dino": i + 1, "e": p["e"], "n": p["n"], "score": p["score"], "rotation_deg": p["rotation_deg"],
                  "z_dino": float(z_dino[i]), **{f"s_cfog_d{d}": (None if not np.isfinite(sc[d][i]) else float(sc[d][i])) for d in s["gsd_div"]}}
                 for i, p in enumerate(pool)]
    top_k = int(ccfg["nms"]["top_k"])
    peaks = []
    for new_rank, i in enumerate(order[:top_k], 1):
        p = dict(pool[i])
        p.update({"rank": new_rank, "rank_dino": i + 1, "z_dino": float(z_dino[i]), "z_cfog": float(z[s["fuse_div"]][i]),
                  "fused": float(fused[i]), **{f"s_cfog_d{d}": float(sc[d][i]) for d in s["gsd_div"]}})
        peaks.append(p)
    signals = {**res.signals, **coarse_signals(res.heat, res.allowed, peaks, res.curve, ccfg["spread_top_n"], res.window.cell_m)}
    signals.update({"cfog_top1_rank_dino": float(peaks[0]["rank_dino"]), "cfog_top1_fused": float(peaks[0]["fused"]),
                    "cfog_top1_s": float(peaks[0][f"s_cfog_d{s['fuse_div']}"])})
    timings = {**res.timings, "cfog_s": time.perf_counter() - t0}
    out = dataclasses.replace(res, peaks=peaks, signals=signals, timings=timings)
    out.cfog_pool = pool_rows
    return out


def pool_json(res) -> str:
    """The pool numbers of a reranked result as JSON (the per_image.cfog_pool column); '' without a pool."""
    rows = getattr(res, "cfog_pool", None)
    return json.dumps(rows, separators=(",", ":")) if rows else ""
