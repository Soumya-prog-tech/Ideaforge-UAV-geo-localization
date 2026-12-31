"""The results row of a bench run: exactly the 52 columns of bench/metrics/columns.py, in this order (each has one line of definition there);
docs/BENCHMARK.md repeats them (tests/bench/test_bench_core.py keeps the two in step).

Conventions. A truth candidate is the highest-ranked candidate within truth_candidate_sigma sigma of the truth (the dataset file, 8).
Percentages are % of all frames of the run, except the verify_* columns, which use only the frames where verify tried the truth
candidate. Scores (accuracy_score, score_*) are fractions: points / (10 x frames). An empty cell = not defined for this run.
"""

import numpy as np
import pandas as pd

from bench.metrics import score as B
from bench.metrics.columns import COLUMNS, NAMES          # noqa: E402,F401  (the definitions live in bench/metrics/columns.py: CI reads them without numpy)


def _pct(mask, n) -> float:
    return 100.0 * float(np.sum(mask)) / n if n else float("nan")


def _med(x) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.median(x)) if len(x) else float("nan")


def auc(score, label) -> float:
    """Area under the ROC curve (Mann-Whitney, ties count half); NaN without both classes."""
    s, y = np.asarray(score, float), np.asarray(label, bool)
    ok = np.isfinite(s)
    s, y = s[ok], y[ok]
    pos, neg = s[y], s[~y]
    if not len(pos) or not len(neg):
        return float("nan")
    gt = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(gt / (len(pos) * len(neg)))


def band_masks(alt, edges) -> dict:
    lo, hi = float(edges[0]), float(edges[-1])
    a = np.asarray(alt, float)
    return {"low": a < lo, "mid": (a >= lo) & (a < hi), "high": a >= hi}


def metrics(df: pd.DataFrame, altitude_bands_m) -> dict:
    """The score / coarse / verify / timing columns from the per-frame table (bench.metrics.frames.frame_table)."""
    n = len(df)
    ans = df.answered.to_numpy(bool)
    pts = df.points.to_numpy(float)
    band = df.band.to_numpy(object)
    out = {"accuracy_score": B.accuracy(pts), "final_score_60": B.final_score_60(pts), "total_points": float(pts.sum()),
           "score_if_all_answered": B.accuracy(df.points_if_answered),
           "score_perfect_rejection": B.accuracy(np.where(df.points_if_answered > 0, df.points_if_answered, 0.0)),
           "answered_pct": _pct(ans, n), "declined": int(n - ans.sum()),
           "points_per_answer": float(pts[ans].sum() / ans.sum()) if ans.any() else float("nan"),
           "wrong_answers": int(np.sum(ans & (band == ">8s"))),
           "within_1sigma_pct": _pct(band == "<=1s", n), "sigma_1_to_2_pct": _pct(band == "1-2s", n),
           "sigma_2_to_4_pct": _pct(band == "2-4s", n), "sigma_4_to_8_pct": _pct(band == "4-8s", n)}
    for name, m in band_masks(df.alt, altitude_bands_m).items():
        out[f"score_{name}"] = B.accuracy(pts[m]) if m.any() else float("nan")
        out[f"answered_{name}_pct"] = _pct(ans[m], m.sum())
    dr, cr = df.dino_truth_rank.to_numpy(float), df.cfog_truth_rank.to_numpy(float)
    out.update({"coarse_truth_rank_median": _med(dr), "coarse_top1_pct": _pct(dr <= 1, n), "coarse_top10_pct": _pct(dr <= 10, n),
                "coarse_top50_pct": _pct(dr <= 50, n)})
    has_cfog = df.cfog_order.ne("[]").any()
    out.update({"cfog_top1_pct": _pct(cr <= 1, n) if has_cfog else float("nan"),
                "cfog_top10_pct": _pct(cr <= 10, n) if has_cfog else float("nan")})
    v = df[df.verify_saw_truth.astype(bool)]
    out.update({"verify_truth_inliers_median": _med(v.verify_truth_inliers), "verify_best_wrong_inliers_median": _med(v.verify_best_wrong_inliers),
                "verify_max_inliers_median": _med(v.verify_max_inliers),
                "verify_max_is_truth_pct": _pct(v.verify_max_is_truth.astype(bool), len(v)),
                "verify_max_rank_median": _med(v.verify_max_rank),
                "verify_candidates_tried_mean": float(v.candidates_tried.mean()) if len(v) else float("nan"),
                "early_exit_pct": _pct(df.early_exit.astype(bool), n),
                "gate_auc": auc(df.confidence, df.points_if_answered > 0),
                "declined_would_score": int(np.sum(~ans & df.has_position.to_numpy(bool) & (df.err_sigma.to_numpy(float) <= B.EARNS_SIGMA)))})
    t = df.seconds.to_numpy(float)
    out.update({"median_s": _med(t), "p90_s": float(np.nanpercentile(t, 90)) if n else float("nan"), "max_s": float(np.nanmax(t)) if n else float("nan"),
                "over_30s": int(np.sum(t > 30.0)), "total_s": float(np.nansum(t))})
    return out


ROUND = {"accuracy_score": 4, "final_score_60": 3, "score_if_all_answered": 4, "score_perfect_rejection": 4, "score_low": 4, "score_mid": 4,
         "score_high": 4, "points_per_answer": 3, "gate_auc": 4, "verify_candidates_tried_mean": 2}


def build_row(provenance: dict, df: pd.DataFrame, altitude_bands_m, peak_gpu_mem_mb) -> dict:
    """The full row: provenance (run_id ... smoke) + metrics + peak_gpu_mem_mb, exactly NAMES in order. Numbers are rounded for
    reading (scores 4 decimals, percentages and medians 2, seconds 2); NaN stays NaN (an empty cell in the CSV)."""
    row = {**provenance, **metrics(df, altitude_bands_m), "peak_gpu_mem_mb": peak_gpu_mem_mb}
    missing, extra = [c for c in NAMES if c not in row], [c for c in row if c not in NAMES]
    if missing or extra:
        raise ValueError(f"row columns: missing {missing}, unexpected {extra}")
    for k, v in row.items():
        if isinstance(v, float) and np.isfinite(v):
            row[k] = round(v, ROUND.get(k, 2))
    return {c: row[c] for c in NAMES}


def write_row(row: dict, path) -> None:
    """One-row CSV with the header NAMES; NaN / None as empty cells."""
    pd.DataFrame([row], columns=NAMES).to_csv(path, index=False, na_rep="")
