"""The gate's decision as a confidence threshold, and what another answer rule would have scored.

The gate answers when E = sum P x band points > 0 (decide.min_expected_score). With c = P(error <= 8 sigma) the gate confidence,
E <= 10 c - 20 (1 - c), so no frame with c <= 2/3 can have E > 0 (CONF_FLOOR).

    cut, agreement = gate_cutoff(df)          # the confidence where E crosses 0 on these frames
    what_if(df)                               # the gate's own decisions: the run's score, Δ = 0
    what_if(df, cutoff, min_inliers)          # another rule (same frames: a direction, not a result)

The what-if starts from the gate's actual decisions, not from "confidence >= cut-off": the gate decides on E, so a confidence threshold
agrees with it on most frames but not always (dd6fc0: one frame with a confidence above the cut-off was declined). A cut-off replaces the
gate's decisions with the threshold rule; the inliers rule only adds answers to whichever rule is in force.
"""

import numpy as np
import pandas as pd

from bench.metrics.score import accuracy

CONF_FLOOR = 2 / 3


def gate_cutoff(df: pd.DataFrame, min_e: float = 0.0) -> tuple[float, float]:
    """(cut-off, agreement): the gate confidence where the expected points E cross min_e (decide.min_expected_score, 0) on these frames,
    and the share of frames with a gate decision that the rule "answer when confidence >= cut-off" decides as the gate did. The gate's rule
    is on E (all five band probabilities), not on the confidence alone, so the cut-off is the threshold that best separates E > 0 from
    E <= 0 (the middle one among equally good thresholds). NaN when no frame has both a confidence and an E."""
    if "E" not in df:
        return np.nan, np.nan
    c, e = df.confidence.to_numpy(float), df.E.to_numpy(float)
    ok = np.isfinite(c) & np.isfinite(e)
    if not ok.any():
        return np.nan, np.nan
    order = np.argsort(c[ok], kind="stable")
    cs, y = c[ok][order], (e[ok] > min_e)[order]
    n = len(cs)
    # threshold before element i (answer elements i..n-1): errors = answers below it + declines at or above it
    err = np.r_[0, np.cumsum(y)] + ((~y).sum() - np.r_[0, np.cumsum(~y)])
    best = np.flatnonzero(err == err.min())
    i = int(best[len(best) // 2])
    cut = cs[0] if i == 0 else (np.inf if i == n else (cs[i - 1] + cs[i]) / 2)
    return float(cut), float(1 - err[i] / n)


def what_if(df: pd.DataFrame, cutoff: float | None = None, min_inliers: float | None = None) -> dict:
    """Score the frames with another answer rule, from points_if_answered. cutoff None: the gate's actual decisions (df.answered); a number:
    answer every frame with a position whose confidence >= cutoff. min_inliers adds every frame with a position whose most inliers reach
    it (never removes one). Score, answered %, answered, wrong answers (beyond 8 sigma) and the change against what the run did. Measured
    on the same frames, so it shows a direction, not a result."""
    pos = df.has_position.astype(bool).to_numpy()
    if cutoff is None:
        ans = df.answered.astype(bool).to_numpy() & pos
    else:
        conf = df.confidence.to_numpy(float)
        ans = pos & np.isfinite(conf) & (conf >= cutoff)
    if min_inliers is not None:
        ans = ans | (pos & (df.verify_max_inliers.to_numpy(float) >= min_inliers))
    pts = np.where(ans, df.points_if_answered.to_numpy(float), 0.0)
    score = accuracy(pts)
    return {"score": score, "answered_pct": 100 * float(ans.mean()) if len(ans) else np.nan, "answered": int(ans.sum()),
            "wrong": int((ans & ~(df.err_sigma.to_numpy(float) <= 8)).sum()), "delta": score - accuracy(df.points), "answers": ans}
