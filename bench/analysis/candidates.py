"""One frame's candidates, as the frame page lists them: the DINOv2 pool with its CFOG rank and score, verify's inliers, the distance to the
truth, and which one is the truth / the one verify chose.

    t = candidates(r, epsg, sigma)        # one row per DINOv2 candidate, in CFOG order (all 50; .head(10) = the list verify got)
    chosen_rank(r)                        # the DINOv2 rank verify answered with, None if verify chose none
    replay_ranks(r, t)                    # (chosen, truth) ranks to re-run verify on: chosen falls back to the most-inlier one, then the first
    crop_span(t, r, epsg, radius, prior)  # half-size (m) of the map crop that holds the top 10, our position and the search disc
"""

import json

import numpy as np
import pandas as pd

from bench.analysis.positions import to_utm


def _checks(r) -> list[dict]:
    return json.loads(r.verify_checks or "[]")


def chosen_rank(r) -> int | None:
    vc = _checks(r)
    vb = r.verify_best
    if vb is None or vb != vb or int(vb) >= len(vc):
        return None
    return int(vc[int(vb)]["rank"])


def candidates(r, epsg: int, sigma: float) -> pd.DataFrame:
    """DINOv2 pool with its CFOG rank and score, verify inliers, distance to the truth (m and sigma), truth / chosen tags and the map label
    (the CFOG rank). Empty when the frame recorded no candidate."""
    dino = json.loads(r.dino_candidates or "[]")
    if not dino:
        return pd.DataFrame()
    order = json.loads(r.cfog_order or "[]")
    cpos = {k: i for i, k in enumerate(order, 1)} if order else {c["rank"]: c["rank"] for c in dino}
    checks = {c["rank"]: c for c in _checks(r)}
    te, tn = to_utm(r.lat_true, r.lon_true, epsg)
    t = pd.DataFrame([{"cfog_rank": cpos.get(c["rank"], np.nan), "dino_rank": c["rank"], "dino_score": c["score"], "e": c["e"], "n": c["n"],
                       "cfog_score": np.nan if c.get("cfog") is None else float(c["cfog"]),
                       "verified": checks[c["rank"]].get("verified") if c["rank"] in checks else None,
                       "inliers": checks[c["rank"]].get("inliers") if c["rank"] in checks else np.nan} for c in dino])
    t["dist_m"] = np.hypot(t.e - float(te), t.n - float(tn))
    t["dist_sigma"] = t.dist_m / sigma
    t = t.sort_values(["cfog_rank", "dino_rank"], na_position="last").reset_index(drop=True)
    chosen = chosen_rank(r)
    t["tags"] = [" · ".join(x for x, on in (("truth", k == r.dino_truth_rank), ("chosen", k == chosen)) if on) for k in t.dino_rank]
    t["label"] = [str(int(c)) if c == c else "" for c in t.cfog_rank]
    return t


def replay_ranks(r, cands: pd.DataFrame) -> tuple[int | None, int | None]:
    """(chosen, truth) DINOv2 ranks for "re-run verify": the chosen candidate, else the most-inlier one, else the first; the truth's rank."""
    chosen = chosen_rank(r)
    if chosen is None:
        chosen = int(r.verify_max_rank) if np.isfinite(r.verify_max_rank) else (int(cands.dino_rank.iloc[0]) if len(cands) else None)
    return chosen, (int(r.dino_truth_rank) if np.isfinite(r.dino_truth_rank) else None)


def crop_span(top: pd.DataFrame, ours_dist_m: float | None, radius: float, has_prior: bool) -> float:
    """Half-size (m) of the frame page's map crop: the farthest of the shown candidates and our position (+15 %), at least 400 m, the whole
    search disc when the prior is known, at most 2.2 search radii."""
    span = max(400.0, float(np.nanmax(np.r_[top.dist_m.to_numpy(float), 0])) * 1.15) if len(top) else 1500.0
    if ours_dist_m is not None and np.isfinite(ours_dist_m):
        span = max(span, ours_dist_m * 1.15)
    return min(max(span, radius * 1.05 if has_prior else span), radius * 2.2)
