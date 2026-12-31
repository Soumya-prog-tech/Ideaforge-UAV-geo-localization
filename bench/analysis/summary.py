"""One run in numbers: the run page's score cards (accuracy, answered, wrong, within 1 sigma, what the gate gives away, times).

    m = run_summary(df)        # df: an enriched per-frame table (bench.analysis.causes.enrich)
"""

import numpy as np
import pandas as pd

from bench.analysis.gate import perfect_gate
from bench.metrics.score import accuracy


def run_summary(df: pd.DataFrame) -> dict:
    """The run page's score cards: frames, points, accuracy, answered, wrong, within 1 sigma, the perfect gate's score and what the gate gives
    away, the declined frames that would have scored (and their points), times."""
    n = len(df)
    acc = accuracy(df.points)
    perfect = accuracy(df.points_if_answered.where(perfect_gate(df), 0))
    dg = df.outcome == "declined_good"
    return {"n": n, "points": float(df.points.sum()), "acc": acc, "final60": 60 * acc, "answered_pct": 100 * df.answered.mean() if n else np.nan,
            "n_ans": int(df.answered.sum()), "declined": int((~df.answered.astype(bool)).sum()), "wrong": int((df.outcome == "wrong").sum()),
            "within1_pct": 100 * (df.outcome == "scored").mean() if n else np.nan, "n_within1": int((df.outcome == "scored").sum()),
            "perfect": perfect, "gate_away": perfect - acc, "declined_good": int(dg.sum()),
            "declined_good_points": float(df.loc[dg, "points_if_answered"].sum()),
            "median": df.seconds.median(), "p90": df.seconds.quantile(0.9), "max": df.seconds.max(),
            "over_30": int((df.seconds > 30).sum()), "total_s": float(df.seconds.sum())}
