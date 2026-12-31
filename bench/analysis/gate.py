"""How well the gate ranks and decides: the score against the share answered, its AUC, the reliability of its confidence, the signals.

The gate confidence (the `confidence` column) is P(not wrong) = P(error <= 8 sigma) (geoloc.decide.p_positive); P(earns points) =
P(error <= 4 sigma) is the sum of the first three band probabilities (`P`), a smaller number. The gate answers when the expected points
E = sum P x band points > decide.min_expected_score (0); bench/analysis/cutoff.py turns that into a confidence threshold.

    gate_curve(df), gate_points(df)   # the run page's "score vs share answered" curve and its three marked points
    no_position(df)                   # the frames no rule can answer (no position at all), by why
    gate_auc(df), reliability(df)
    signal_columns(df)                # the sig_* columns with a value (none: the page says so instead of an empty section)
    signal_table(df)                  # median of each signal per outcome
    signals_of_frame(r, df)           # one frame's gate signals against the scored frames
"""

import json

import numpy as np
import pandas as pd

from bench.metrics.score import EARNS_SIGMA, accuracy


def no_position(df: pd.DataFrame) -> pd.DataFrame:
    """The frames with no position at all (no answer possible whatever the gate does), by why: a hard timeout, the error the serve path
    raised (numbers taken out, so one cause is one line), no coarse candidate, else "other". Columns why, frames; most first."""
    d = df[~df.has_position.astype(bool)]
    if not len(d):
        return pd.DataFrame(columns=["why", "frames"])
    err = d.error.fillna("").astype(str) if "error" in d else pd.Series("", index=d.index)
    hard = d.hard_deadline.astype(bool) if "hard_deadline" in d else pd.Series(False, index=d.index)
    n_dino = d.n_dino.to_numpy(float) if "n_dino" in d else np.full(len(d), np.nan)
    why = np.where(hard | err.str.contains("HardTimeout"), "hard timeout (30 s)",
                   np.where(err.str.strip() != "", "error: " + err.str.replace(r"\d+", "N", regex=True).str.split(";").str[0].str.strip(),
                            np.where(n_dino == 0, "no coarse candidate", "other")))
    t = pd.Series(why).value_counts()
    return pd.DataFrame({"why": t.index, "frames": t.to_numpy(int)})


def gate_curve(df: pd.DataFrame) -> pd.DataFrame:
    """Score against the share of frames answered when answering the k most confident frames with a position, k = 0..; NaN confidence last."""
    n = len(df)
    can = df.has_position.astype(bool).to_numpy() & np.isfinite(df.confidence.to_numpy(float))
    sub = df[can].sort_values("confidence", ascending=False, kind="stable")
    pts = np.concatenate([[0.0], np.cumsum(sub.points_if_answered.to_numpy(float))])
    conf = np.concatenate([[np.inf], sub.confidence.to_numpy(float)])
    return pd.DataFrame({"answered_share": np.arange(len(pts)) / n, "score": np.maximum(pts, 0) / (10 * n), "cutoff": conf})


def perfect_gate(df: pd.DataFrame) -> pd.Series:
    """The frames a perfect gate answers: those with a position within 4 sigma (the ones that earn points)."""
    return df.has_position.astype(bool) & (df.err_sigma <= EARNS_SIGMA)


def gate_points(df: pd.DataFrame) -> dict:
    """The three marked points of the gate curve (share answered, score): now, perfect gate, answer all with a position."""
    n = len(df)
    good = perfect_gate(df)
    allp = df.points_if_answered.where(df.has_position.astype(bool), 0)
    return {"now": (df.answered.mean(), accuracy(df.points)),
            "perfect": (good.mean(), accuracy(df.points_if_answered.where(good, 0))),
            "all": (df.has_position.astype(bool).mean(), float(max(allp.sum(), 0) / (10 * n)) if n else np.nan)}


def gate_auc(df: pd.DataFrame) -> float:
    """AUC of the confidence for 'earns points' (within 4 sigma), frames with a confidence and a position."""
    sel = np.isfinite(df.confidence.to_numpy(float)) & df.has_position.astype(bool).to_numpy()
    y = (df.err_sigma.to_numpy(float)[sel] <= EARNS_SIGMA)
    s = df.confidence.to_numpy(float)[sel]
    return auc(s, y)


def auc(s, y) -> float:
    """Area under the ROC curve of score s for labels y (rank formula, ties averaged); NaN without both classes."""
    y = np.asarray(y, bool)
    npos, nneg = y.sum(), (~y).sum()
    if not npos or not nneg:
        return np.nan
    r = pd.Series(s).rank().to_numpy()
    return float((r[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def reliability(df: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
    """10 confidence bins: the mean gate confidence (P(not wrong) = P(error <= 8 sigma)) against the share of frames whose position was within
    8 sigma (frames with a confidence and a position)."""
    sel = df[np.isfinite(df.confidence.to_numpy(float)) & df.has_position.astype(bool)]
    if not len(sel):
        return pd.DataFrame(columns=["bin", "predicted", "actual", "frames"])
    b = np.clip((sel.confidence.to_numpy(float) * bins).astype(int), 0, bins - 1)
    g = pd.DataFrame({"bin": b, "p": sel.confidence.to_numpy(float), "y": (sel.err_sigma <= 8).to_numpy(float)}).groupby("bin")
    return pd.DataFrame({"predicted": g.p.mean(), "actual": g.y.mean(), "frames": g.size()}).reset_index()


def p_earns(P) -> float | None:
    """P(earns points) = P(error <= 4 sigma): the sum of the first three of the five band probabilities (the `P` column, JSON); None without them."""
    try:
        p = json.loads(P) if isinstance(P, str) else P
    except (TypeError, ValueError):
        return None
    return None if not p or len(p) < 3 else float(sum(p[:3]))


def signal_columns(df: pd.DataFrame) -> list[str]:
    """The sig_* columns that hold a value for at least one frame (a bundle can have the columns but no values)."""
    return [c for c in df if c.startswith("sig_") and pd.to_numeric(df[c], errors="coerce").notna().any()]


def signal_table(df: pd.DataFrame) -> pd.DataFrame:
    """Median of each gate signal for the scored, declined-would-score and declined-would-not-score frames; signals with no median in any
    group are left out (empty: no signal has a value)."""
    sig = signal_columns(df)
    if not sig:
        return pd.DataFrame()
    groups = {"scored": df.outcome == "scored", "declined, would score": df.outcome == "declined_good",
              "declined, would not score": df.outcome == "declined_bad"}
    t = pd.DataFrame({k: df.loc[m, sig].apply(pd.to_numeric, errors="coerce").median() for k, m in groups.items()})
    return t.dropna(how="all").rename_axis("signal").reset_index()


def signals_of_frame(r, df: pd.DataFrame) -> pd.DataFrame:
    """One frame's gate signals against the run's scored frames: signal, value, the scored frames' 10th and 90th percentiles, and the
    frame's percentile among them (signals no scored frame has are left out)."""
    ref = df[df.outcome == "scored"]
    rows = []
    for c in signal_columns(df):
        v = r[c]
        vals = ref[c].dropna().to_numpy(float)
        if not len(vals):
            continue
        rows.append({"signal": c[4:].replace("_", " "), "value": v, "p10": np.percentile(vals, 10), "p90": np.percentile(vals, 90),
                     "pct": 100 * (vals < v).mean() if np.isfinite(v) else np.nan})
    return pd.DataFrame(rows, columns=["signal", "value", "p10", "p90", "pct"])

