#!/usr/bin/env python
"""Gate2 rescue rules, offline from a run's logged signals (CPU, seconds).

    PYTHONPATH=. python scripts/analysis/gate2_rescue_rules.py --run NAME RUN_DIR [--run NAME RUN_DIR ...] \
        [--gate2 data/models_ncf_gates_t8k/gate2.joblib] [--data-root /home/soumya/INTER_IIT/interiit15.0]

The run's decision (geoloc/serve/gate2.py apply): p2 = gate2 model on the frame's signals (E = the base gate's expected score);
t2 = 0.65 below 600 m (t_bands of gate2.joblib); answer iff p2 >= t2 (this REPLACES the base gate's E > 0), then the overrides
high_alt_min_conf (no answer at >= 2000 m with p_pos < 0.2) and min_candidates_checked 1. p2 is not logged: it is recomputed here and the
recomputed decision is checked against the run's (frames without signals, e.g. hard timeouts, are left as the run answered them).
A RESCUE = answered with E <= 0 (the base gate alone would decline). Rules (each changes only the answer / no-answer decision):
  current   the run's rule
  a_off     rescues off: answer iff gate2 says answer AND E > 0 (gate2 can only veto)
  b_cons    rescue kept only with extra evidence of the same position: consensus spread < 1 sigma AND both extra consensus passes
            re-verified (verify.consensus passes 3 = the original + 2 jittered re-checks, so v_prec_cs_used 3 is the maximum); photo /
            canvas agreement is not logged (render_match best keeps one view per candidate)
  b_cons1   as b_cons with at least 1 of the 2 extra passes re-verified (v_prec_cs_used >= 2)
  b_agree   rescue kept only when another verified candidate lands within 1 sigma (v_agree_m < sigma_m)
  r2_online the shipped option decide.gate2.rescue {rule: consensus} through geoloc.serve.gate2.apply (must equal b_cons)
  c_t{x}    the gate2 threshold below 150 m raised to x (all frames below 150 m, not only rescues)
Points = points_if_answered of the frames answered under the rule; wrong = answered with negative points.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
import sys

sys.path.insert(0, str(REPO))
from geoloc.serve import gate2 as G2

DCFG = {"high_alt_min_conf": {"above_m": 2000, "min_conf": 0.2}, "min_candidates_checked": 1}
BANDS = [(0, 150), (150, 600), (600, 2000), (2000, 1e9)]
C_THRESHOLDS = (0.75, 0.85, 0.9, 0.95)


def md(df: pd.DataFrame) -> str:
    cells = [[str(c) for c in df.columns]] + [["" if (isinstance(v, float) and np.isnan(v)) else (f"{v:g}" if isinstance(v, float) else str(v))
                                              for v in row] for row in df.itertuples(index=False)]
    return "\n".join(["| " + " | ".join(cells[0]) + " |", "|" + "---|" * len(cells[0])] + ["| " + " | ".join(r) + " |" for r in cells[1:]])


def signals(r: pd.Series) -> dict:
    s = {k[4:]: v for k, v in r.items() if k.startswith("sig_")}
    s.setdefault("sigma_m", r.sigma_m)
    return s


def replay(pi: pd.DataFrame, g2: dict) -> pd.DataFrame:
    """Per frame: p2, t2, gate (gate2 + overrides as the run), has_sig; rescue = gate & E <= 0."""
    out = []
    for _, r in pi.iterrows():
        s = signals(r)
        has = np.isfinite(r.E) and any(np.isfinite(float(v)) for k, v in s.items() if k.startswith("v_") and isinstance(v, (int, float)))
        if not has:
            out.append({"p2": np.nan, "t2": np.nan, "gate": bool(r.answered), "has_sig": False})
            continue
        ans, info = G2.apply(True, s, float(r.E), float(r.confidence) if np.isfinite(r.confidence) else 0.0, float(r.alt), DCFG, g2,
                             log=lambda m: None)
        out.append({"p2": info.get("gate2_p2", np.nan), "t2": info.get("gate2_t", np.nan), "gate": ans, "has_sig": True})
    d = pd.concat([pi.reset_index(drop=True), pd.DataFrame(out)], axis=1)
    d["rescue"] = d.gate & (d.E <= 0)
    r2 = {**DCFG, "gate2": {"enabled": True, "rescue": {"rule": "consensus", "max_spread_sigma": 1.0, "min_cs_used": 3}}}
    d["r2"] = [G2.apply(True, signals(r), float(r.E), float(r.confidence) if np.isfinite(r.confidence) else 0.0, float(r.alt), r2, g2,
                        log=lambda m: None)[0] if h else bool(r.answered) for (_, r), h in zip(d.iterrows(), d.has_sig)]
    return d


def rules(d: pd.DataFrame) -> dict:
    sig = d.sigma_m
    spread, used, agree = d.sig_v_consensus_spread_m, d.sig_v_prec_cs_used, d.sig_v_agree_m
    base = d.answered.astype(bool)                                           # the run (hard timeouts etc. as answered)
    keep = lambda ok: base & (~d.rescue | ok)
    R = {"current": base,
         "a_off": keep(pd.Series(False, index=d.index)),
         "b_cons": keep((spread < sig) & (used >= 3)),
         "b_cons1": keep((spread < sig) & (used >= 2)),
         "r2_online": d.r2,                                                  # geoloc.serve.gate2.apply with decide.gate2.rescue (= b_cons)
         "b_agree": keep(agree < sig)}
    low = d.alt < 150
    for x in C_THRESHOLDS:
        R[f"c_t{x:g}"] = base & ~(low & d.has_sig & (d.p2 < x))
    return R


def score(d: pd.DataFrame, ans: pd.Series) -> dict:
    pts = d.points_if_answered.where(ans, 0.0)
    out = {"points": float(pts.sum()), "wrong": int((ans & (d.points_if_answered < 0)).sum()), "answered": int(ans.sum())}
    for lo, hi in BANDS:
        m = (d.alt >= lo) & (d.alt < hi)
        out[f"{lo:.0f}-{min(hi, 9999):.0f}"] = f"{pts[m].sum():.0f} ({int((ans & m & (d.points_if_answered < 0)).sum())})"
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", nargs=2, action="append", metavar=("NAME", "RUN_DIR"), required=True)
    ap.add_argument("--gate2", default="data/models_ncf_gates_t8k/gate2.joblib")
    ap.add_argument("--data-root", type=Path, default=Path("/home/soumya/INTER_IIT/interiit15.0"))
    a = ap.parse_args(argv)
    g2 = G2.load(a.data_root / a.gate2)
    print(f"gate2: {a.gate2}, t {g2['t']}, t_bands {g2['t_bands']}\n")
    for name, run in a.run:
        d = replay(pd.read_parquet(Path(run) / "per_image.parquet"), g2)
        hs = d[d.has_sig]
        match = (hs.gate == hs.answered).mean() * 100
        res = d[d.rescue]
        print(f"## {name} ({Path(run).name})\n")
        print(f"recomputed decision = run's on {match:.1f} % of {len(hs)} frames with signals ({len(d) - len(hs)} without); "
              f"gate2 vetoes (E > 0, not answered by gate2): {int((hs.E > 0).sum() - (hs.gate & (hs.E > 0)).sum())}")
        print(f"rescues: {len(res)}, wrong {int((res.points_if_answered < 0).sum())}, points {res.points_if_answered.sum():.0f}\n")
        cols = ["alt", "E", "confidence", "p2", "t2", "sigma_m", "sig_v_consensus_spread_m", "sig_v_prec_cs_used", "sig_v_agree_m",
                "sig_v_inliers", "err_sigma", "points_if_answered"]
        print(md(res.assign(frame=res.filename.str[:8])[["frame"] + cols].round(2)) + "\n")
        R = rules(d)
        rows = [{"rule": k, **score(d, v)} for k, v in R.items()]
        print(md(pd.DataFrame(rows)) + "\n")
        print("band columns: points (wrong)\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
