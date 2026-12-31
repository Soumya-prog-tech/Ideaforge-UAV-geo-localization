"""The pipeline funnel and the per-stage numbers: where the truth was among the candidates, at each stage, and on which denominator.

Two definitions of "most inliers = truth" exist, and every label names its denominator:
  MOST_ALL  % of all frames: the truth was in the list verify got (coarse top 50, CFOG top 10) and verify's most-inlier candidate was it
            (the run page's funnel);
  MOST_SAW  % of the frames where verify tried the truth candidate (the results row's verify_max_is_truth_pct, the trends page).

    funnel(df)            # stage, frames, % of all frames
    verify_numbers(df)    # verify on both denominators (and the candidates tried on both)
    group_table(df, by)   # per altitude band / bin: score, answered, within 1 sigma, funnel stages, time
    funnel_table(rows, base)   # trends: stages x experiments from the results rows
"""

import json

import numpy as np
import pandas as pd

from bench.analysis import causes as C
from bench.metrics.score import accuracy

MOST_ALL = "Most inliers = truth (% of all frames)"
MOST_SAW = "Most inliers = truth (% of frames where verify tried the truth)"


def in_coarse(df: pd.DataFrame) -> np.ndarray:
    """The truth was in the coarse (DINOv2) top 50."""
    return df.dino_truth_rank.to_numpy(float) <= C.COARSE_TOP


def in_verify_list(df: pd.DataFrame) -> np.ndarray:
    """The truth was in the list verify got: the coarse top 50 and, after the CFOG re-rank, the top 10."""
    return in_coarse(df) & (df.verify_rank.to_numpy(float) <= C.CFOG_TOP)


def most_inliers_truth(df: pd.DataFrame) -> np.ndarray:
    """Per frame: the truth was in the list verify got and verify's most-inlier candidate is the truth (MOST_ALL)."""
    return in_verify_list(df) & C.is_true(df.verify_max_is_truth)


def verify_numbers(df: pd.DataFrame) -> dict:
    """Verify on two denominators. saw: frames where verify tried the truth candidate (the results row's verify_* columns use these);
    all: every frame of the run (the run page's funnel). Also the coarse top-1 and early-exit shares the funnel caption shows."""
    n = len(df)
    saw = df.verify_saw_truth.astype(bool).to_numpy() if "verify_saw_truth" in df else np.zeros(n, bool)
    mx = C.is_true(df.verify_max_is_truth)
    tried = df.candidates_tried.to_numpy(float)
    return {"n": n, "n_saw": int(saw.sum()),
            "max_truth_of_saw_pct": 100 * float(mx[saw].mean()) if saw.any() else np.nan,
            "max_truth_of_all_pct": 100 * float(most_inliers_truth(df).mean()) if n else np.nan,
            "tried_all_mean": float(np.nanmean(tried)) if n else np.nan,
            "tried_saw_mean": float(np.nanmean(tried[saw])) if saw.any() else np.nan,
            "coarse_top1_pct": 100 * float((df.dino_truth_rank == 1).mean()) if n else np.nan,
            "early_exit_pct": 100 * float(df.early_exit.astype(bool).mean()) if n and "early_exit" in df else np.nan}


def funnel(df: pd.DataFrame) -> pd.DataFrame:
    """all -> coarse top 50 -> CFOG top 10 -> most inliers is the truth (each within the one before) ; answered ; within 1 sigma. Every
    percentage is of all frames."""
    n = len(df)
    steps = [("All frames", n), ("Truth in coarse top 50", in_coarse(df).sum()), ("Truth in CFOG top 10 (the list verify gets)", in_verify_list(df).sum()),
             (MOST_ALL, most_inliers_truth(df).sum()), ("Answered", df.answered.sum()), ("Within 1σ (+10)", (df.outcome == "scored").sum())]
    return pd.DataFrame({"stage": [s for s, _ in steps], "frames": [int(v) for _, v in steps],
                         "pct": [100 * v / n if n else np.nan for _, v in steps]})


def band_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Frames and points per scoring band (the run page's outcome-by-band bars)."""
    rows = []
    for lab, key, pts in C.BANDS:
        sel = df.band == key
        rows.append({"band": lab, "frames": int(sel.sum()), "points_each": pts, "points": float(df.loc[sel, "points"].sum())})
    return pd.DataFrame(rows)


def group_table(df: pd.DataFrame, by: str) -> pd.DataFrame:
    """Per group (an altitude band or bin): frames, score, answered %, within 1 sigma %, coarse top 50 %, CFOG top 10 %, median and max s."""
    def one(g):
        return pd.Series({"frames": len(g), "score": accuracy(g.points), "answered": 100 * g.answered.mean(),
                          "within_1s": 100 * (g.outcome == "scored").mean(), "coarse_top50": 100 * in_coarse(g).mean(),
                          "cfog_top10": 100 * in_verify_list(g).mean(), "most_inliers_truth": 100 * most_inliers_truth(g).mean(),
                          "median_s": g.seconds.median(), "max_s": g.seconds.max(), "declined_good": int((g.outcome == "declined_good").sum())})
    return df.groupby(by, observed=False).apply(one, include_groups=False).reset_index() if len(df) else pd.DataFrame()


FUNNEL_COLS = [("coarse_top50_pct", "Coarse top 50 (% of all frames)"), ("cfog_top10_pct", "CFOG top 10 (% of all frames)"),
               ("verify_max_is_truth_pct", MOST_SAW), ("answered_pct", "Answered (% of all frames)"), ("within_1sigma_pct", "Within 1σ (% of all frames)")]


def funnel_table(rows: pd.DataFrame, base: dict | None) -> tuple[pd.DataFrame, dict]:
    """Stages (rows) x experiments (columns) from the results rows, and for each experiment the stage that moved most against the baseline."""
    t = pd.DataFrame({r.experiment: [getattr(r, c) for c, _ in FUNNEL_COLS] for r in rows.itertuples()}, index=[l for _, l in FUNNEL_COLS])
    big = {}
    if base:
        b = np.array([base[c] for c, _ in FUNNEL_COLS], float)
        for e in t.columns:
            d = np.abs(t[e].to_numpy(float) - b)
            if np.isfinite(d).any() and np.nanmax(d) > 0:
                big[e] = t.index[int(np.nanargmax(d))]
    return t, big


RANK_BINS = ["1", "2–5", "6–10", "11–50", "not found"]


def coarse_rank_bins(df: pd.DataFrame) -> pd.DataFrame:
    """Frames per bin of the truth's coarse (DINOv2) rank: 1, 2-5, 6-10, 11-50, not in the list."""
    r = df.dino_truth_rank.to_numpy(float)
    lab = np.select([r == 1, r <= 5, r <= 10, r <= C.COARSE_TOP], RANK_BINS[:4], default="not found")
    c = pd.Series(lab).value_counts().reindex(RANK_BINS, fill_value=0)
    return pd.DataFrame({"bin": RANK_BINS, "frames": c.to_numpy(int), "pct": 100 * c.to_numpy(float) / max(len(df), 1)})


def coarse_margin(df: pd.DataFrame) -> pd.Series:
    """Best minus second coarse (DINOv2) score of each frame, from its stored candidate list; NaN with fewer than two candidates."""
    def one(js):
        try:
            c = sorted(json.loads(js or "[]"), key=lambda x: x["rank"])
        except (TypeError, ValueError):
            return np.nan
        return float(c[0]["score"] - c[1]["score"]) if len(c) >= 2 else np.nan
    return pd.Series([one(v) for v in df.dino_candidates], index=df.index, dtype=float)


def truth_vs_wrong(df: pd.DataFrame) -> dict:
    """The frames where verify tried the truth candidate: how many, how many had a wrong candidate with more inliers than the truth ("above
    the diagonal"), and how many had no wrong candidate verified."""
    d = df[np.isfinite(df.verify_truth_inliers.to_numpy(float))]
    return {"n": len(d), "above": int((d.verify_best_wrong_inliers > d.verify_truth_inliers).sum()),
            "no_wrong": int(d.verify_best_wrong_inliers.isna().sum())}
