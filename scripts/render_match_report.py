"""Metrics of a render_match_compare run: every variant against the shipped canvas verification, by split and altitude band.

    python scripts/render_match_report.py outputs/render_match_compare/<name>          # writes report.md, summary.csv, bands.csv, paired.csv there

Score / 60 = 60 x sum(points) / (10 x frames), points by the sigma bands of the config (+10 / +6 / +3 / 0 within 1 / 2 / 4 / 8 sigma,
-20 beyond, 0 for no answer). Decisions compared:
  gate      the shipped gate (answer iff E[points] > 0): the pipeline's real result
  verified  answer exactly the frames whose verification verified a candidate (no gate)
  oracle    answer exactly the frames that would earn > 0 points (the ceiling of any gate for this verification)
The best variant is chosen on the dev split by the gate score; the test split is reported for it without any further choice.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TEAM_BANDS = [(0, 500, "low <500 m"), (500, 1200, "mid 500-1200 m"), (1200, 1e9, "high >=1200 m")]
FINE_BANDS = [(0, 300), (300, 500), (500, 800), (800, 1000), (1000, 1300), (1300, 1600), (1600, 2100)]


def score60(p) -> float:
    p = np.asarray(p, float)
    return float(60 * p.sum() / (10 * len(p))) if len(p) else float("nan")


def summarise(g: pd.DataFrame) -> dict:
    pa = g["pts_if_answered"].fillna(0).to_numpy(float)
    ans = g["answered"].fillna(False).to_numpy(bool)
    ver = g["verified"].fillna(False).to_numpy(bool)
    has = g["err_sigma"].notna().to_numpy()
    k = g["err_sigma"].to_numpy(float)
    return {"frames": len(g),
            "score_gate": score60(np.where(ans, pa, 0)),
            "answered_pct": 100 * ans.mean(),
            "wrong": int((ans & has & (k > 8)).sum()),
            "within1s_pct": 100 * (ans & has & (k <= 1)).mean(),
            "within2s_pct": 100 * (ans & has & (k <= 2)).mean(),
            "verified_pct": 100 * ver.mean(),
            "score_verified_rule": score60(np.where(ver, pa, 0)),
            "wrong_verified_rule": int((ver & has & (k > 8)).sum()),
            "score_oracle": score60(np.maximum(np.where(has, pa, 0), 0)),
            "median_err_sigma_answered": float(np.nanmedian(k[ans & has])) if (ans & has).any() else float("nan"),
            "coarse_hit_pct": 100 * g["peak_truth_rank"].notna().mean(),
            "verify_s_mean": float(g["t_verify_s"].mean()) if "t_verify_s" in g else float("nan"),
            "coarse_s_mean": float(g["t_coarse_s"].mean())}


def band_of(alt, bands):
    for lo, hi, *name in bands:
        if lo <= alt < hi:
            return name[0] if name else f"{lo:.0f}-{hi:.0f} m"
    return "other"


def paired(df: pd.DataFrame, base: str, other: str, rng) -> dict:
    a = df[df.variant == base].set_index("filename")["points"]
    b = df[df.variant == other].set_index("filename")["points"]
    idx = a.index.intersection(b.index)
    d = (b[idx] - a[idx]).to_numpy(float)
    if not len(d):
        return {}
    boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    lo, hi = np.percentile(boots, [2.5, 97.5]) * 6
    return {"frames": len(d), "delta_score60": 6 * d.mean(), "ci95_lo": lo, "ci95_hi": hi,
            "frames_better": int((d > 0).sum()), "frames_worse": int((d < 0).sum())}


def fmt(df: pd.DataFrame) -> str:
    try:
        return df.to_markdown(floatfmt=".2f")
    except ImportError:                                       # no tabulate: plain text
        return "```\n" + df.round(2).to_string() + "\n```"


def main(argv=None) -> int:
    run = Path((argv or sys.argv[1:])[0])
    df = pd.DataFrame([json.loads(ln) for ln in (run / "rows.jsonl").read_text().splitlines() if ln.strip()])
    df = df.drop_duplicates(["filename", "variant"], keep="last")
    for c in ("err_sigma", "t_verify_s", "pts_if_answered", "peak_truth_rank"):
        if c not in df:
            df[c] = np.nan
    variants = list(dict.fromkeys(df.variant))
    df["team_band"] = df.alt.map(lambda a: band_of(a, TEAM_BANDS))
    df["fine_band"] = df.alt.map(lambda a: band_of(a, [(lo, hi) for lo, hi in FINE_BANDS]))
    splits = [s for s in ("dev", "test") if s in set(df.split)] + ["all"]
    sel = lambda s: df if s == "all" else df[df.split == s]                                          # noqa: E731

    summ = pd.DataFrame([{"split": s, "variant": v, **summarise(sel(s)[sel(s).variant == v])} for s in splits for v in variants])
    bands = pd.DataFrame([{"split": s, "band": b, "variant": v, **summarise(g)}
                          for s in splits for (b, v), g in sel(s).groupby(["team_band", "variant"], sort=False)])
    fine = pd.DataFrame([{"split": s, "band": b, "variant": v, **summarise(g)}
                         for s in splits for (b, v), g in sel(s).groupby(["fine_band", "variant"], sort=False)])
    rng = np.random.default_rng(0)
    pair_rows = []
    for s in splits:
        for v in variants[1:]:
            pair_rows.append({"split": s, "band": "all", "variant": v, **paired(sel(s), variants[0], v, rng)})
            for b, g in sel(s).groupby("team_band"):
                pair_rows.append({"split": s, "band": b, "variant": v, **paired(g, variants[0], v, rng)})
    pairs = pd.DataFrame(pair_rows)
    summ.to_csv(run / "summary.csv", index=False)
    bands.to_csv(run / "bands.csv", index=False)
    fine.to_csv(run / "fine_bands.csv", index=False)
    pairs.to_csv(run / "paired.csv", index=False)

    choose_on = "dev" if "dev" in splits else "all"
    cand = summ[(summ.split == choose_on)].set_index("variant")
    best = cand["score_gate"].idxmax()
    cols = ["frames", "score_gate", "answered_pct", "wrong", "within1s_pct", "verified_pct", "score_verified_rule", "wrong_verified_rule",
            "score_oracle", "coarse_hit_pct", "verify_s_mean"]
    md = [f"# Render match vs canvas verification ({run.name})", "",
          f"Variants: {', '.join(variants)} (baseline: {variants[0]}). Best variant by the gate score on `{choose_on}`: **{best}**.", ""]
    for s in splits:
        md += [f"## {s}: overall", "", fmt(summ[summ.split == s].set_index("variant")[cols]), ""]
        piv = bands[bands.split == s].pivot(index="variant", columns="band", values="score_gate")
        md += [f"### {s}: score / 60 (gate) by altitude band", "", fmt(piv[[b for _, _, b in TEAM_BANDS if b in piv]]), ""]
        piv = bands[bands.split == s].pivot(index="variant", columns="band", values="answered_pct")
        md += [f"### {s}: answered % by altitude band", "", fmt(piv[[b for _, _, b in TEAM_BANDS if b in piv]]), ""]
        piv = fine[fine.split == s].pivot(index="variant", columns="band", values="score_gate")
        order = [f"{lo:.0f}-{hi:.0f} m" for lo, hi in FINE_BANDS]
        md += [f"### {s}: score / 60 (gate) by fine band", "", fmt(piv[[b for b in order if b in piv]]), ""]
        piv = fine[fine.split == s].pivot(index="variant", columns="band", values="verified_pct")
        md += [f"### {s}: verified % by fine band", "", fmt(piv[[b for b in order if b in piv]]), ""]
        md += [f"### {s}: paired difference vs {variants[0]} (score / 60, bootstrap 95 % CI)", "",
               fmt(pairs[pairs.split == s].set_index(["variant", "band"])), ""]
    (run / "report.md").write_text("\n".join(md))
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
