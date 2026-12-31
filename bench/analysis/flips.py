"""How two runs on the same frames differ, frame by frame: each frame's outcome class in A and B, the flip matrix, the points per kind of flip.

    m = pair(da, db)                 # one row per frame both ran: class, points, cause in A and B, delta = B - A
    cnt, pts = flip_matrix(m)        # frames and points B - A, A's class (rows) x B's class (columns)
    bridge(m)                        # the points of each kind of flip: they add up to B's total - A's total
"""

import numpy as np
import pandas as pd

COMPARE_CLASSES = ["≤ 1σ", "1-8σ", "> 8σ", "declined"]


def compare_class(df: pd.DataFrame) -> pd.Series:
    es, ans = df.err_sigma.to_numpy(float), df.answered.astype(bool).to_numpy()
    return pd.Series(np.where(~ans, "declined", np.where(es <= 1, "≤ 1σ", np.where(es <= 8, "1-8σ", "> 8σ"))), index=df.index)


def pair(da: pd.DataFrame, db: pd.DataFrame) -> pd.DataFrame:
    """One row per frame both runs ran (joined on filename, in A's order): class, points, cause in A and B, the change, altitude."""
    a = da.assign(cls=compare_class(da))[["filename", "cls", "points", "cause", "alt", "err_sigma", "order"]]
    b = db.assign(cls=compare_class(db))[["filename", "cls", "points", "cause", "err_sigma"]]
    m = a.merge(b, on="filename", suffixes=("_a", "_b"))
    m["delta"] = m.points_b - m.points_a
    return m


def flip_matrix(m: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(frames, points B - A) with A's class as rows and B's as columns."""
    cnt = pd.crosstab(m.cls_a, m.cls_b).reindex(index=COMPARE_CLASSES, columns=COMPARE_CLASSES, fill_value=0)
    pts = m.pivot_table(index="cls_a", columns="cls_b", values="delta", aggfunc="sum", fill_value=0) \
        .reindex(index=COMPARE_CLASSES, columns=COMPARE_CLASSES, fill_value=0)
    return cnt, pts


def bridge(m: pd.DataFrame) -> pd.DataFrame:
    """Steps from A's total points to B's: one per flip type (A class -> B class) that moved points, gains first; 'same class' collects the rest."""
    steps = []
    for (ca, cb), g in m.groupby(["cls_a", "cls_b"]):
        d = float(g.delta.sum())
        if d:
            steps.append({"step": "same class" if ca == cb else f"{ca} → {cb}", "points": d, "frames": int((g.delta != 0).sum())})
    s = pd.DataFrame(steps, columns=["step", "points", "frames"])
    if len(s):
        s = s.groupby("step", as_index=False).sum().sort_values("points", ascending=False, kind="stable")
    return s.reset_index(drop=True)


def flipped(m: pd.DataFrame, losses_first: bool = True) -> pd.DataFrame:
    """The frames whose class changed, biggest loss (or gain) first, then run order."""
    return m[m.cls_a != m.cls_b].sort_values(["delta", "order"], ascending=[losses_first, True], kind="stable")
