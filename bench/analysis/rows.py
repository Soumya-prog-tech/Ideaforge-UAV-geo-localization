"""Choosing and ordering results rows (results/runs/*.csv as a table): filters, the baseline, which runs compare, the best runs for the time,
the best score so far.

    filter_rows(rows, dataset, frames, owner, drafts, smoke)   # the leaderboard's sidebar filters
    default_baseline(rows, dataset, frames)                    # the latest non-smoke `final` run (the sidebar's first dataset)
    baseline_for(rows, dataset, frames)                        # the baseline picker's default on a dataset, and why
    default_b(rows, a)                                         # compare's B: the newest other run on A's frames
    comparable(a, b)                                           # a delta between two rows means something
    delta_vs_base(rows, base)                                  # the leaderboard's "Δ vs base" column
"""

import numpy as np
import pandas as pd


def filter_rows(rows: pd.DataFrame, dataset=None, frames=None, owner=None, drafts=False, smoke=False) -> pd.DataFrame:
    df = rows
    if dataset:
        df = df[df.dataset == dataset]
    if frames:
        df = df[df.frames_set == frames]
    if owner:
        df = df[df.owner == owner]
    if not drafts:
        df = df[df.uncommitted_changes != "yes"]
    if not smoke:
        df = df[df.smoke != "yes"]
    return df


def latest_per_experiment(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(["date", "run_id"], kind="stable").groupby("experiment", sort=False).tail(1)


def best_first(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(["accuracy_score", "date"], ascending=[False, False], kind="stable").reset_index(drop=True)


def default_baseline(rows: pd.DataFrame, dataset=None, frames=None) -> dict | None:
    """The latest non-smoke `final` run (on the dataset / frame set when given, else anywhere)."""
    fin = rows[(rows.experiment == "final") & (rows.smoke != "yes")]
    narrow = filter_rows(fin, dataset, frames, drafts=True)
    pool = narrow if len(narrow) else fin
    return pool.sort_values(["date", "run_id"]).iloc[-1].to_dict() if len(pool) else None


def baseline_for(rows: pd.DataFrame, dataset, frames=None) -> tuple[dict | None, str]:
    """(default baseline, note) on one dataset (and frame set): its latest non-smoke `final` run (note ""); without one, its best run by
    accuracy (committed runs before drafts) with a note saying so; (None, note) when the dataset has no full run."""
    pool = filter_rows(rows, dataset, frames, drafts=True)
    if not len(pool):
        return None, f"no full run on {dataset}" + (f" / {frames}" if frames else "")
    fin = pool[pool.experiment == "final"]
    if len(fin):
        return fin.sort_values(["date", "run_id"]).iloc[-1].to_dict(), ""
    best = pool.assign(_draft=pool.uncommitted_changes == "yes").sort_values(["_draft", "accuracy_score", "date"], ascending=[True, False, False],
                                                                             kind="stable").iloc[0].drop("_draft").to_dict()
    return best, f"no `final` run on {dataset}: the baseline is its best run, {best['experiment']} ({best['accuracy_score']:.3f})"


def comparable(a: dict | None, b: dict | None) -> bool:
    """A delta between two rows means something only on the same dataset, frame set and number of frames."""
    return bool(a and b and a["dataset"] == b["dataset"] and a["frames_set"] == b["frames_set"] and int(a["frames"]) == int(b["frames"]))


def default_b(rows: pd.DataFrame, a: dict | None) -> dict | None:
    """Compare's default B: the newest other run on the same frames as A (dataset, frame set, number of frames); None when there is none."""
    if a is None:
        return None
    same = rows[(rows.run_id != a["run_id"]) & (rows.dataset == a["dataset"]) & (rows.frames_set == a["frames_set"])
                & (rows.frames.astype(int) == int(a["frames"]))]
    return same.sort_values(["date", "run_id"]).iloc[-1].to_dict() if len(same) else None


def delta_vs_base(rows: pd.DataFrame, base: dict | None) -> list[str]:
    """Per row: "baseline", the accuracy change against the baseline ("+0.012"), or "—" when the two did not run the same frames."""
    return [("baseline" if base and r.run_id == base["run_id"] else
             (f"{r.accuracy_score - base['accuracy_score']:+.3f}" if comparable(r._asdict(), base) else "—")) for r in rows.itertuples()]


def pareto(df: pd.DataFrame, x: str, y: str = "accuracy_score") -> pd.Series:
    """True for the runs no other run beats on both (higher score, lower time)."""
    d = df[[x, y]].to_numpy(float)
    ok = np.isfinite(d).all(axis=1)
    out = np.zeros(len(d), bool)
    for i in np.where(ok)[0]:
        out[i] = not any((d[j, 0] <= d[i, 0]) and (d[j, 1] >= d[i, 1]) and ((d[j, 0] < d[i, 0]) or (d[j, 1] > d[i, 1])) for j in np.where(ok)[0])
    return pd.Series(out, index=df.index)


def best_so_far(df: pd.DataFrame) -> pd.DataFrame:
    """Runs by date with the best score so far and, where it rose, the experiment that beat the previous best."""
    d = df.sort_values(["date", "run_id"], kind="stable").reset_index(drop=True)
    best, rows, prev = -np.inf, [], None
    for r in d.itertuples():
        new = r.accuracy_score > best
        if new:
            best = r.accuracy_score
        rows.append({"date": r.date, "run_id": r.run_id, "experiment": r.experiment, "score": r.accuracy_score, "best": best,
                     "step": bool(new), "beat": prev if new else None})
        if new:
            prev = r.experiment
    return pd.DataFrame(rows)


ALT_COLS = [("score_low", "answered_low_pct"), ("score_mid", "answered_mid_pct"), ("score_high", "answered_high_pct")]


def band_scores(rows: pd.DataFrame, labels: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(score, answered %) per experiment (rows) and altitude band (columns, the row's low / mid / high columns), from the results rows."""
    sc = pd.DataFrame({lab: rows[s].to_numpy() for lab, (s, _) in zip(labels, ALT_COLS)}, index=rows.experiment)
    an = pd.DataFrame({lab: rows[a].to_numpy() for lab, (_, a) in zip(labels, ALT_COLS)}, index=rows.experiment)
    return sc, an
