"""Write a gate REPLAY as a serve_e2e-style folder (so to_bench.py can turn it into a bench-UI run): same frames, positions, signals and
timings as the source run; only the answer decision (results.csv status) comes from the replayed gate, with the nano_t8k locator rules.

    ~/interiit15.0/.venv/bin/python export_replay.py <source e2e_dir> <gate spec> <out_dir>
    gate spec: path/gate.joblib  or  base.joblib+gate2.joblib  (gate2 decides with its per-altitude t, E from base)
"""
import csv
import json
import shutil
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path.home() / "interiit_local/code_torch"))
from geoloc.serve.gate import ServeGate  # noqa: E402

src, spec, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
cfg = yaml.safe_load(open(Path.home() / "interiit_local/code_torch/config.yaml"))
meta = pd.read_csv(src / "dataset_subset.csv").set_index("filename")
T = {}
for line in (src / "serve.stderr.log").read_text(errors="replace").splitlines():
    if "TUNE " in line:
        j = json.loads(line.split("TUNE ", 1)[1])
        if j["f"] in meta.index:
            T[j["f"]] = j
fn = list(T)
sig = pd.DataFrame([{k: v for k, v in T[f]["sig"].items() if isinstance(v, (int, float))} for f in fn], index=fn)
alt = meta.loc[fn, "alt"].values
nchk = sig.get("v_n_checked", pd.Series(0, index=fn)).fillna(0).values
base, _, g2p = spec.partition("+")
P, E, p_pos, ans = ServeGate.load(base).decide(sig, cfg["scoring"], cfg["decide"])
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
dec = dict(zip(fn, zip(a, p_pos)))
out.mkdir(parents=True, exist_ok=True)
for name in ("dataset_subset.csv", "timing.csv", "stages.json"):
    if (src / name).exists():
        shutil.copy(src / name, out / name)
lines = []
for line in (src / "serve.stderr.log").read_text(errors="replace").splitlines():     # TUNE lines carry the replayed decision
    if "TUNE " in line:
        head, body = line.split("TUNE ", 1)
        j = json.loads(body)
        if j["f"] in dec:
            j["ans"], j["p_pos"], j["p2"] = bool(dec[j["f"]][0]), float(dec[j["f"]][1]), None
        line = head + "TUNE " + json.dumps(j)
    lines.append(line)
(out / "serve.stderr.log").write_text(f"[replay] gate {spec} on the signals of {src}\n" + "\n".join(lines) + "\n")
with open(src / "results.csv") as fi, open(out / "results.csv", "w", newline="") as fo:
    r, w = csv.DictReader(fi), None
    for row in r:
        if w is None:
            w = csv.DictWriter(fo, fieldnames=r.fieldnames); w.writeheader()
        f = row["filename"]
        if f in dec:
            t_ = T[f]
            if dec[f][0]:
                row.update(status="match", lat=t_["lat"], lon=t_["lon"], confidence=dec[f][1])
            else:
                row.update(status="no_match", lat="", lon="", confidence="")
        w.writerow(row)
# score.py output so to_bench has everything a real run folder has
import subprocess  # noqa: E402
subprocess.run([sys.executable, str(Path.home() / "interiit_local/score.py"), str(out / "results.csv"), str(out / "dataset_subset.csv"),
                "--json", str(out / "score.json")], capture_output=True)
print(out, "answered", int(a.sum()))
