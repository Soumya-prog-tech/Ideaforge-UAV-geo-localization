"""Diagnostics that use the truth: coarse search (score at the true placement, its rank among
distinct places, heading recovery vs the Stage 4 sweep). Shared by scripts/run_coarse.py and the
benchmark (benchmarks/stages.py). Never a model input; the peaks given to verify do not change.

Truth rank (truth_diagnostics with ccfg): greedy NMS over the whole allowed heat map with the
search's radius (geoloc.coarse.search.nms_peaks_blocked), down to the truth's score or
coarse.diag_max_peaks peaks:
    gt_truth_z         (gt_truth_score - heat_mean) / heat_std: how far above the average
    gt_distinct_above  distinct places (NMS peaks) scoring higher than the truth, not counting
                       peaks within one NMS radius of the truth
    gt_peak_rank       1 + gt_distinct_above: the truth's rank among distinct places
    gt_hit_rank        rank of the first NMS peak within coarse.diag_hit_m of the truth
                       (Recall@K within that distance = share of frames with gt_hit_rank <= K)
    gt_in_topk         a kept peak (coarse.nms.top_k) lies within coarse.diag_hit_m of the truth
    gt_rank_capped     the NMS stopped at diag_max_peaks still above the truth: the counts are
                       lower bounds
"""

from pathlib import Path

import numpy as np
import pandas as pd

from geoloc.coarse.search import nms_peaks_blocked, nms_radius_cells
from geoloc.coarse.window import placement_centres, placement_of_centre

RANK_KEYS = ("gt_truth_z", "gt_distinct_above", "gt_peak_rank", "gt_hit_rank", "gt_in_topk",
             "gt_rank_capped")


def sweep_offsets(norm_dir: Path) -> pd.Series:
    """Stage 4 measured heading offsets (deg, added to phi1) by image name."""
    out = []
    for p in sorted(norm_dir.glob("summary_*.csv")):
        d = pd.read_csv(p)
        if "sweep_offset_deg" in d:
            out.append(d[["name", "sweep_offset_deg"]])
    if not out:
        return pd.Series(dtype=float)
    return pd.concat(out).drop_duplicates("name").set_index("name").sweep_offset_deg


def truth_diagnostics(res, q, true_en, ccfg: dict | None = None) -> dict:
    """Score at the true placement and the share of allowed placements that beat it; with ccfg
    (config `coarse`) also the truth-rank metrics (module docstring)."""
    y, x = placement_of_centre(res.window, true_en[0], true_en[1], q.n)
    yf, xf = float(y), float(x)
    y, x = int(round(yf)), int(round(xf))
    nan = np.nan
    if not (0 <= y < res.heat.shape[0] and 0 <= x < res.heat.shape[1]):
        out = {"gt_truth_score": nan, "gt_truth_frac_above": nan, "gt_truth_allowed": False}
        return out if ccfg is None else {**out, **dict.fromkeys(RANK_KEYS, nan)}
    s = float(res.heat[y, x])
    vals = res.heat[res.allowed]
    out = {"gt_truth_score": s if np.isfinite(s) else nan,
           "gt_truth_frac_above": float(np.mean(vals > s)) if np.isfinite(s) else nan,
           "gt_truth_allowed": bool(res.allowed[y, x]),
           "gt_truth_rotation_deg": float(res.offsets_deg[res.rot_idx[y, x]])
           if np.isfinite(s) else nan}
    if ccfg is not None:
        out.update(truth_rank(res, q, true_en, s, ccfg))
    return out


def truth_rank(res, q, true_en, truth_score: float, ccfg: dict) -> dict:
    """The truth-rank metrics of one result (module docstring); NaN if the truth score is not
    finite (truth outside the allowed placements)."""
    nan = np.nan
    hit_m = float(ccfg.get("diag_hit_m", 100.0))
    kept = [np.hypot(p["e"] - true_en[0], p["n"] - true_en[1]) < hit_m for p in res.peaks]
    sd, mean = res.signals.get("heat_std", nan), res.signals.get("heat_mean", nan)
    if not np.isfinite(truth_score):
        return {**dict.fromkeys(RANK_KEYS, nan), "gt_in_topk": bool(any(kept))}
    radius = nms_radius_cells(q, ccfg, res.window.cell_m)
    cap = int(ccfg.get("diag_max_peaks", 1000))
    yx = nms_peaks_blocked(res.heat, radius, cap, stop_below=truth_score)
    above, hit_rank = 0, nan
    if yx:
        ys, xs = np.array(yx).T
        e, n = placement_centres(res.window, ys, xs, q.n)
        d_m = np.hypot(np.asarray(e) - true_en[0], np.asarray(n) - true_en[1])
        sc = res.heat[ys, xs]
        above = int(np.sum((sc > truth_score) & (d_m > radius * res.window.cell_m)))
        hit = np.flatnonzero(d_m < hit_m)
        hit_rank = float(hit[0] + 1) if hit.size else nan
    capped = len(yx) >= cap and bool(res.heat[yx[-1]] >= truth_score)
    return {"gt_truth_z": (truth_score - mean) / sd if np.isfinite(sd) and sd > 0 else nan,
            "gt_distinct_above": above, "gt_peak_rank": 1 + above, "gt_hit_rank": hit_rank,
            "gt_in_topk": bool(any(kept)), "gt_rank_capped": capped}
