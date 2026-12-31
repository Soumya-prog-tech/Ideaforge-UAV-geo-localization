"""Small helpers shared by the T1 offline evaluator and fitter (geoloc.eval.t1*): effective dimension, a window read
from a feature grid, the score of one placement, and the M1 transform of a grid. Copied from the SpectraDINO-T
diagnostics so that T1 does not depend on geoloc.train."""

import numpy as np
import torch

from geoloc.coarse.stats import MapStats, StatsTransform, _key, compute_map_stats, stats_path

EPS = 1e-12
NAN = float("nan")


def eff_dim(x) -> float:
    """Participation ratio of the covariance eigenvalues (how many directions carry the variance)."""
    x = torch.as_tensor(x).detach().cpu().double()
    if len(x) < 2:
        return NAN
    ev = torch.linalg.eigvalsh(torch.cov(x.T)).clamp_min(0)
    return float(ev.sum() ** 2 / ev.pow(2).sum().clamp_min(EPS))


def window_at(feats, valid, y: int, x: int, n: int):
    """(n, n, D) float32 features and (n, n) validity of the n x n cells with top-left (y, x), zero /
    invalid where the block leaves the grid (as read_window pads)."""
    rows, cols = valid.shape
    m = np.zeros((n, n, feats.shape[2]), np.float32)
    mv = np.zeros((n, n), bool)
    a0, a1, b0, b1 = max(y, 0), min(y + n, rows), max(x, 0), min(x + n, cols)
    if a1 > a0 and b1 > b0:
        m[a0 - y:a1 - y, b0 - x:b1 - x] = feats[a0:a1, b0:b1]
        mv[a0 - y:a1 - y, b0 - x:b1 - x] = valid[a0:a1, b0:b1]
    return m, mv


def allowed_rotations(qv: np.ndarray, mv: np.ndarray, min_overlap: float) -> np.ndarray:
    """(R,) bool: cells valid in both reach min_overlap x the query's valid cells (coarse.window.allowed_mask)."""
    cnt = (qv & mv[None]).sum(axis=(1, 2))
    return cnt >= np.maximum(min_overlap * qv.sum(axis=(1, 2)), 1.0) - 1e-6


def placement_score(q: np.ndarray, qv: np.ndarray, m: np.ndarray, mv: np.ndarray, min_overlap: float):
    """(score, rotation index) of one placement: masked mean cosine, best allowed rotation; (nan, -1)
    when no rotation is allowed. q (R, n, n, D), qv (R, n, n), m (n, n, D), mv (n, n)."""
    both = qv & mv[None]
    cnt = both.sum(axis=(1, 2))
    s = np.where(both, np.einsum("rijd,ijd->rij", q, m, optimize=True), 0.0).sum(axis=(1, 2)) / np.maximum(cnt, 1)
    ok = allowed_rotations(qv, mv, min_overlap)
    if not ok.any():
        return NAN, -1
    s = np.where(ok, s, -np.inf)
    r = int(np.argmax(s))
    return float(s[r]), r


def m1_transform(grid, qcfg: dict):
    """The M1 transform of a grid from its existing statistics file; never writes one (if the file is
    missing or stale the statistics are computed in memory)."""
    q = {**qcfg, "stats": "m1", "center": "self"}
    p = stats_path(grid)
    if p is not None and p.exists():
        z = np.load(p)
        if str(z["key"]) == _key(grid):
            return StatsTransform(q, MapStats(z["mu"], z["sigma"], z["cov"], int(z["n_cells"]), str(p)))
    return StatsTransform(q, compute_map_stats(grid.features, grid.valid))
