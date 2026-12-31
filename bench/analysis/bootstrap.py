"""95 % intervals by resampling frames: of one run's accuracy, and of the change between two runs on the same frames (paired).

    bootstrap_ci(points)                 # (lo, hi) of the accuracy, 2000 resamples, seed 0
    paired_boot(a, b, fn)                # (lo, hi) of fn(B) - fn(A), the same frames resampled together, 1000 resamples
    verdict(delta, lo, hi)               # "B is better by +0.012" when the interval excludes 0
"""

import numpy as np
import pandas as pd

N_BOOT = 2000


def bootstrap_ci(points, n_boot: int = N_BOOT, seed: int = 0) -> tuple[float, float]:
    """95 % interval of the accuracy of one run, resampling its frames."""
    p = np.asarray(points, float)
    if not len(p):
        return np.nan, np.nan
    idx = np.random.default_rng(seed).integers(0, len(p), (n_boot, len(p)))
    s = np.maximum(p[idx].sum(axis=1), 0) / (10 * len(p))
    return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def paired_boot(m_a: pd.DataFrame, m_b: pd.DataFrame, fn, n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95 % interval of fn(B) - fn(A) over frames resampled together (paired). fn: per-frame table -> number."""
    n = len(m_a)
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        d.append(fn(m_b.iloc[i]) - fn(m_a.iloc[i]))
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    return (float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))) if len(d) else (np.nan, np.nan)


def verdict(delta: float, lo: float, hi: float) -> str:
    if not np.isfinite(lo):
        return "no interval"
    if lo > 0:
        return f"B is better by {delta:+.3f}"
    if hi < 0:
        return f"B is worse by {delta:+.3f}"
    return f"no clear difference (Δ {delta:+.3f})"
