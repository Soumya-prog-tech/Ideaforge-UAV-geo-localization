"""Where each frame's points went: one main cause per frame, and the outcome classes the app colours by.

    df = enrich(per_image)          # + outcome, cause, lost, verify_rank (the truth's rank in the list verify gets)
    by_cause(df)                    # cause, frames, points lost, share of lost: the totals add up to 10 x frames - total points
    failures(df)                    # the frames that lost points, most lost first
    frame_list(df, "failures", "Points lost")   # the frame page's list: failures / all / one cause, in one of SORTS
    outcome_shares(df, by)          # frames and % per outcome in each bin of a column

Every frame gets exactly one cause, tried in this order (lost = 10 - points):
  1. over 30 s                                   -> over_time      "Over time"
  2. answered, beyond 8 sigma                    -> wrong          "Wrong answer"
  3. answered, 1-8 sigma                         -> imprecise      "Imprecise"
  4. answered, within 1 sigma                    -> right          "Right" (nothing lost)
  5. declined, its position within 4 sigma       -> declined_good  "Declined, would score" (the gate)
  6. declined, otherwise:
       truth not in the coarse top 50            -> coarse_miss    "Coarse miss"
       else not in the CFOG top 10               -> cfog_lost      "Lost by CFOG"
       else most inliers is not the truth        -> verify_wrong   "Verify picked wrong"
       else                                      -> declined_other "Declined, other"
"""

import numpy as np
import pandas as pd

from bench.metrics.score import MAX_POINTS

OVER_S = 30.0
COARSE_TOP, CFOG_TOP = 50, 10

# key: (label, colour, stage to fix, one line)
CAUSES = {
    "right": ("Right", "#1D4ED8", "—", "answered within 1σ: +10"),
    "declined_good": ("Declined, would score", "#F59E0B", "Gate", "declined, but its position was within 4σ"),
    "coarse_miss": ("Coarse miss", "#6B7280", "Coarse search", "declined; the truth was not in the coarse top 50"),
    "cfog_lost": ("Lost by CFOG", "#9CA3AF", "CFOG", "declined; truth in the coarse top 50, pushed out of the CFOG top 10"),
    "verify_wrong": ("Verify picked wrong", "#B91C1C", "Verify", "declined; the truth was in the list, another candidate had the most inliers"),
    "declined_other": ("Declined, other", "#6B7280", "Gate", "declined; verify's best was the truth candidate but its position was beyond 4σ"),
    "imprecise": ("Imprecise", "#93C5FD", "Verify refinement", "answered within 1-8σ: +6, +3 or 0 instead of +10"),
    "wrong": ("Wrong answer", "#B91C1C", "Gate / verify", "answered beyond 8σ: -20"),
    "over_time": ("Over time", "#111827", "Time", "took more than 30 s"),
}
LOSS_ORDER = ["declined_good", "coarse_miss", "cfog_lost", "verify_wrong", "declined_other", "imprecise", "wrong", "over_time"]

# outcome classes (the colours of every outcome chart)
OUTCOMES = {
    "scored": ("Scored (≤ 1σ)", "#1D4ED8"),
    "imprecise": ("Imprecise (1-8σ)", "#93C5FD"),
    "declined_good": ("Declined, would score", "#F59E0B"),
    "declined_bad": ("Declined, would not score", "#6B7280"),
    "wrong": ("Wrong (> 8σ)", "#B91C1C"),
}
# the scoring bands of the run page, in order
BANDS = [("≤ 1σ", "<=1s", 10), ("1-2σ", "1-2s", 6), ("2-4σ", "2-4s", 3), ("4-8σ", "4-8s", 0), ("> 8σ", ">8s", -20), ("Declined", "no_match", 0)]


def label(key: str) -> str:
    return CAUSES[key][0]


def colour(key: str) -> str:
    return CAUSES.get(key, OUTCOMES.get(key, ("", "#9CA3AF")))[1]


def is_true(s: pd.Series) -> np.ndarray:
    """A boolean column as stored in per_image.parquet (bool, 0 / 1 or the text "True"), as a bool array."""
    return s.map(lambda v: v is True or v == 1 or v == "True").to_numpy(bool)


def verify_rank(df: pd.DataFrame) -> pd.Series:
    """The truth's rank in the list verify gets: after the CFOG re-rank when the run re-ranked, else the coarse (DINOv2) rank."""
    reranked = df["cfog_order"].fillna("").astype(str).str.len() > 2 if "cfog_order" in df else pd.Series(False, index=df.index)
    return pd.Series(np.where(reranked, df["cfog_truth_rank"], df["dino_truth_rank"]), index=df.index, dtype=float)


def outcome(df: pd.DataFrame) -> pd.Series:
    ans = df["answered"].astype(bool).to_numpy()
    es = df["err_sigma"].to_numpy(float)
    good = df["has_position"].astype(bool).to_numpy() & (es <= 4)
    out = np.where(ans, np.where(es <= 1, "scored", np.where(es <= 8, "imprecise", "wrong")), np.where(good, "declined_good", "declined_bad"))
    return pd.Series(out, index=df.index)


def assign(df: pd.DataFrame) -> pd.Series:
    """The one main cause of every frame (module docstring)."""
    ans = df["answered"].astype(bool).to_numpy()
    es = df["err_sigma"].to_numpy(float)
    pos = df["has_position"].astype(bool).to_numpy()
    secs = df["seconds"].to_numpy(float)
    coarse = df["dino_truth_rank"].to_numpy(float)
    vr = verify_rank(df).to_numpy(float)
    max_truth = is_true(df["verify_max_is_truth"])
    conds = [
        secs > OVER_S,
        ans & ~(es <= 8),                          # NaN error on an answered frame (no position) scores as beyond 8 sigma
        ans & (es > 1),
        ans,
        pos & (es <= 4),
        ~(coarse <= COARSE_TOP),
        ~(vr <= CFOG_TOP),
        ~max_truth,
    ]
    keys = ["over_time", "wrong", "imprecise", "right", "declined_good", "coarse_miss", "cfog_lost", "verify_wrong"]
    return pd.Series(np.select(conds, keys, default="declined_other"), index=df.index)


def enrich(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["outcome"] = outcome(df)
    df["cause"] = assign(df)
    df["lost"] = MAX_POINTS - df["points"].astype(float)
    df["verify_rank"] = verify_rank(df)
    return df


def by_cause(df: pd.DataFrame) -> pd.DataFrame:
    """One row per cause that lost points (LOSS_ORDER): frames, points lost, share of all lost points; plus the earned points as a separate total."""
    lost = df.groupby("cause")["lost"].agg(["size", "sum"])
    total = float(df["lost"].sum())
    rows = []
    for k in LOSS_ORDER:
        if k in lost.index and lost.loc[k, "size"]:
            n, s = int(lost.loc[k, "size"]), float(lost.loc[k, "sum"])
            rows.append({"cause": k, "label": label(k), "frames": n, "lost": s, "share": s / total if total else np.nan,
                         "stage": CAUSES[k][2], "what": CAUSES[k][3]})
    out = pd.DataFrame(rows, columns=["cause", "label", "frames", "lost", "share", "stage", "what"])
    return out.sort_values("lost", ascending=False, kind="stable").reset_index(drop=True)


def check_totals(df: pd.DataFrame) -> tuple[float, float]:
    """(sum of the per-cause lost points, 10 x frames - total points): equal for every frame table."""
    return float(by_cause(df)["lost"].sum() + df.loc[df.cause == "right", "lost"].sum()), float(MAX_POINTS * len(df) - df["points"].sum())


def failures(df: pd.DataFrame) -> pd.DataFrame:
    """Frames that lost points, most lost first (then run order)."""
    return df[df.lost > 0].sort_values(["lost", "order"], ascending=[False, True], kind="stable")


def next_failure(df: pd.DataFrame, order: int):
    """The frame page's "Next failure": the worst failure (failures() order) among the frames after run position `order`, else the worst
    one; None when no frame lost points."""
    f = failures(df)
    after = f[f.order > order]
    return after.iloc[0] if len(after) else (f.iloc[0] if len(f) else None)


FAIL = "failures"
# The frame page's orders. Ties are broken by the gate confidence, most confident first (a confident failure is the more surprising one), then
# run order.
SORTS = {"Points lost": (["lost", "confidence", "order"], [False, False, True]), "Altitude": (["alt", "confidence", "order"], [True, False, True]),
         "Confidence": (["confidence", "order"], [True, True]), "Flight order": (["order"], [True])}


def shown(df: pd.DataFrame, which: str) -> pd.DataFrame:
    """The frames of a list: FAIL (lost points), "all", or one cause key."""
    return df if which == "all" else (df[df.lost > 0] if which == FAIL else df[df.cause == which])


def frame_list(df: pd.DataFrame, which: str = FAIL, sort: str = "Points lost") -> pd.DataFrame:
    """shown(df, which) in the order SORTS[sort], renumbered from 0."""
    by, asc = SORTS[sort]
    return shown(df, which).sort_values(by, ascending=asc, kind="stable", na_position="last").reset_index(drop=True)


def lost_step(r) -> int | None:
    """Which of the five steps of the frame page's trail lost this frame (1 coarse, 2 CFOG, 3 verify, 4 gate, 5 answer / time), None if none."""
    c = r.cause
    if c == "coarse_miss":
        return 1
    if c == "cfog_lost":
        return 2
    if c in ("verify_wrong", "imprecise"):
        return 3
    if c == "wrong":
        return 3 if not (r.verify_max_is_truth is True or r.verify_max_is_truth == 1) else 4
    if c in ("declined_good", "declined_other"):
        return 4
    if c == "over_time":
        return 5
    return None


def outcome_shares(df: pd.DataFrame, by: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(frames, % of the bin) per bin of `by` (rows, empty bins left out) and outcome (columns)."""
    t = pd.crosstab(df[by], df.outcome)
    t = t[t.sum(axis=1) > 0]
    return t, t.div(t.sum(axis=1), axis=0) * 100
