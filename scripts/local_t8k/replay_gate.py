"""Replay a base-style gate (ServeGate: answer iff E > 0) on the logged signals of a serve_e2e run, with the nano_t8k locator rules:
no answer unless >= 1 candidate was checked (decide.min_candidates_checked), and at AGL >= 2000 m no answer if P(points > 0) < 0.2
(decide.high_alt_min_conf). Positions are the run's own (they do not depend on the gate), so only the answer decision changes.

    ~/interiit15.0/.venv/bin/python replay_gate.py <e2e_dir> <gate.joblib> [<gate.joblib> ...]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from pyproj import Geod

sys.path.insert(0, str(Path.home() / "interiit_local/code_torch"))
from geoloc.serve.gate import ServeGate  # noqa: E402

cfg = yaml.safe_load(open(Path.home() / "interiit_local/code_torch/config.yaml"))
e2e = Path(sys.argv[1])
meta = pd.read_csv(e2e / "dataset_subset.csv").set_index("filename")
T = {}
for line in (e2e / "serve.stderr.log").read_text(errors="replace").splitlines():
    if "TUNE " in line:
        j = json.loads(line.split("TUNE ", 1)[1])
        if j["f"] in meta.index:
            T[j["f"]] = j
fn = list(T)
sig = pd.DataFrame([{k: v for k, v in T[f]["sig"].items() if isinstance(v, (int, float))} for f in fn], index=fn)
m = meta.loc[fn]
sigma = np.sqrt(64 + (3 * np.maximum(m.alt, 100) / m.cam_fx) ** 2)
lat = np.array([T[f]["lat"] for f in fn]); lon = np.array([T[f]["lon"] for f in fn])
_, _, d = Geod(ellps="WGS84").inv(m.lon_gtruth.values, m.lat_gtruth.values, lon, lat)
e = d / sigma.values
pts_if = np.select([e <= 1, e <= 2, e <= 4, e <= 8], [10, 6, 3, 0], -20)
alt = m.alt.values
nchk = sig.get("v_n_checked", pd.Series(0, index=fn)).fillna(0).values
band = pd.cut(alt, [0, 500, 1200, 3000], right=False, labels=["<500 m", "500-1200 m", ">=1200 m"])
N = len(meta)
print(f"{e2e.name}: {N} frames, {len(fn)} with a gate decision")
import joblib  # noqa: E402
for gp in sys.argv[2:]:
    base, _, g2p = gp.partition("+")                     # "base.joblib+gate2.joblib": gate2 decides (p2 >= t of the altitude band), E from base
    g = ServeGate.load(base)
    P, E, p_pos, ans = g.decide(sig, cfg["scoring"], cfg["decide"])
    if g2p:
        g2 = joblib.load(g2p)
        X = sig.reindex(columns=g2["features"]).astype(float)
        X["E"] = E
        p2 = g2["model"].predict_proba(X)[:, 1]
        t = np.full(len(fn), float(g2["t"]))
        for above_m, tb in sorted(g2.get("t_bands") or []):
            t = np.where(alt >= float(above_m), float(tb), t)
        ans = p2 >= t
    a = ans.astype(bool) & (nchk >= 1) & ~((alt >= 2000) & (p_pos < 0.2))
    p = np.where(a, pts_if, 0)
    by = pd.DataFrame({"b": band, "p": p}).groupby("b", observed=True).p.apply(lambda x: round(6 * x.sum() / len(x), 2)).to_dict()
    print(f"  {('t8k base+gate2' if g2p else Path(gp).parent.name + '/' + Path(gp).name):38s} score60 {6 * p.sum() / N:6.2f}  answered {int(a.sum())}  within1s {int((a & (e <= 1)).sum())}"
          f"  wrong {int((a & (e > 8)).sum())}  | by band {by}")
