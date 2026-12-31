"""Matcher accuracy on synthetic thermal <-> satellite pairs: the evaluation core shared by scripts/eval_synth_pairs.py
and the training script's validation (scripts/train_matcher.py).

    p = normalise_pair(read_sample(row, "night"), rot_err_deg=4.0, scale_err=0.05)
    r = eval_pair(matcher, p, vcfg, px=3.0, ref_gsd=row["ref_gsd_m"])      # n_matches, precision, verified, corner_err_px, ...
    summarise(df_of_rows, px)                                              # per matcher x role x thermal x kind

vcfg is the fine stage's `verify` config with `contrast: clahe, polarity: normal` (see scripts/eval_synth_pairs.py).
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd

from geoloc.synth.pairs import apply_h, corner_error, pose_auc
from geoloc.verify.verify import contrast_enhance, fit_transform

WEIGHT_KEYS = {"xoftr": ("xoftr", "weights"), "minima_xoftr": ("minima_xoftr", "weights"),
               "minima_loftr": ("minima_loftr", "weights"), "superpoint_lightglue": ("lightglue", "weights")}
DEFAULT_WEIGHTS = {"xoftr": "weights/xoftr/xoftr_640.safetensors",
                   "minima_xoftr": "data/thermal_uav/checkpoint/MINIMA/minima_xoftr.ckpt",
                   "minima_loftr": "data/thermal_uav/checkpoint/MINIMA/minima_loftr.ckpt",
                   "superpoint_lightglue": "data/thermal_uav/checkpoint/MINIMA/minima_lightglue.pth"}


def matcher_cfg(vcfg: dict, name: str, weights_dir: str | None = None, xoftr_weights: str | None = None) -> dict:
    """vcfg with the matcher `name` and its weights file (weights_dir: a folder holding the default files' names;
    xoftr_weights: a fine-tuned checkpoint for `xoftr`)."""
    v = {**vcfg, "matcher": name}
    if name in WEIGHT_KEYS:
        block, key = WEIGHT_KEYS[name]
        w = DEFAULT_WEIGHTS[name]
        if weights_dir:
            w = str(Path(weights_dir) / Path(w).name)
        if name == "xoftr" and xoftr_weights:
            w = xoftr_weights
        v[block] = {**(v.get(block) or {}), key: w}
    return v


def eval_pair(matcher, p, vcfg: dict, px: float, ref_gsd: float) -> dict:
    q = contrast_enhance(p.query, p.valid, vcfg)
    rv = np.ones(p.ref.shape, bool)
    m = contrast_enhance(p.ref, rv, vcfg)
    t0 = time.perf_counter()
    pq, pm, _ = matcher.match(q, p.valid, m, rv)
    dt = time.perf_counter() - t0
    err = np.linalg.norm(apply_h(p.H_n2r, pq) - pm, axis=1) if len(pq) else np.zeros(0)
    r = {"n_matches": len(pq), "n_correct": int((err <= px).sum()),
         "precision": float((err <= px).mean()) if len(pq) else np.nan, "t_match_s": dt}
    rc = vcfg["ransac"]
    ok = len(pq) >= int(vcfg.get("min_matches", 8))
    S, inl = fit_transform(pq, pm, rc, "similarity") if ok else (None, None)
    c = p.corners.mean(0, keepdims=True)
    r["sim_inliers"] = int(inl.sum()) if inl is not None else 0
    r["verified"] = r["sim_inliers"] >= int(vcfg["min_inliers"])
    r["centre_err_px"] = float(np.linalg.norm(apply_h(S, c) - apply_h(p.H_n2r, c))) if S is not None else np.inf
    r["centre_err_m"] = r["centre_err_px"] * ref_gsd
    H, _ = fit_transform(pq, pm, rc, "homography") if ok else (None, None)
    r["corner_err_px"] = corner_error(H, p.H_n2r, p.corners)
    return r


def summarise(df: pd.DataFrame, px: float) -> pd.DataFrame:
    rows = []
    keys = ["matcher", "role", "thermal", "kind"]
    for g, d in [*df.groupby(keys), *df.assign(kind="all").groupby(keys)]:
        rows.append({**dict(zip(keys, g)), "n": len(d), **pose_auc(d["corner_err_px"]),
                     "verified": d["verified"].mean(), "verified_right": (d["verified"] & (d["centre_err_px"] <= px)).mean(),
                     "verified_wrong": (d["verified"] & (d["centre_err_px"] > 4 * px)).mean(),
                     "centre_err_px_med": d["centre_err_px"].median(), "precision_med": d["precision"].median(),
                     "n_correct_med": d["n_correct"].median(), "n_matches_med": d["n_matches"].median(),
                     "t_match_s_med": d["t_match_s"].median()})
    return pd.DataFrame(rows).sort_values(keys).reset_index(drop=True)
