"""Turn a scripts/serve_e2e.py run folder into a LOCAL bench run bundle that `bench ui` can open (by run id / suffix).

    ~/interiit15.0/.venv/bin/python to_bench.py <e2e_dir> <experiment> <dataset> <frames_set>

Writes only ~/interiit15.0/outputs/runs/<run_id>/ (git-ignored): per_image.parquet + row.csv built by bench's OWN frame_table / build_row,
config.yaml (the run's config + a note), run.log (the server's stderr: STAGES lines for the timing views). No results/runs row (nothing to commit,
not in the team table) and no `unsynced` marker (bench sync uploads nothing). The nano_t8k server does not record the candidate lists
(dino_candidates / cfog_order / verify_checks), so the coarse / CFOG / verify truth-rank views are empty; score, bands, gate, answers and timings are complete.
"""
import csv
import json
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import yaml

REPO = Path.home() / "interiit15.0"
sys.path.insert(0, str(REPO))
from bench.core import ids  # noqa: E402
from bench.metrics import frames as F, row as R  # noqa: E402
from geoloc.eval.benchmark import config_hash  # noqa: E402

e2e, experiment, dataset, frames_set = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
rows = list(csv.DictReader(open(e2e / "dataset_subset.csv")))
results = {}
for r in csv.DictReader(open(e2e / "results.csv")):
    f = lambda v: float(v) if v not in ("", None) else math.nan  # noqa: E731
    results[r["filename"]] = (r["status"], f(r["lat"]), f(r["lon"]), f(r["confidence"]))
secs = {r["filename"]: (float(r["seconds"]), r.get("note", "")) for r in csv.DictReader(open(e2e / "timing.csv"))}
tune = {}
log_text = (e2e / "serve.stderr.log").read_text(errors="replace")
for line in log_text.splitlines():
    if "TUNE " in line:
        j = json.loads(line.split("TUNE ", 1)[1])
        tune[j["f"]] = j
records = {}
for r in rows:
    fn = r["filename"]
    st, lat, lon, conf = results.get(fn, ("no_match", math.nan, math.nan, math.nan))
    t = tune.get(fn)
    info = {}
    if t:
        sig = {k: v for k, v in t["sig"].items() if isinstance(v, (int, float))}
        info = {"signals": sig, "P": t["P"], "E": t["E"], "cell_m": sig.get("cell_m", math.nan)}
        lat, lon = t["lat"], t["lon"]                                     # position kept on no_match too, as bench does
    s, note = secs.get(fn, (math.nan, ""))
    records[fn] = {"ans": SimpleNamespace(lat=lat, lon=lon, confidence=(t or {}).get("p_pos", conf),
                                           reason=("" if not t else f"E={t['E']:+.2f}"), info=info),
                   "seconds": s, "error": note}
df = F.frame_table(rows, records, results, 8.0)
cfg = yaml.safe_load(open(e2e.parent / "code_torch" / "config.yaml"))
stages = json.loads((e2e / "stages.json").read_text()) if (e2e / "stages.json").exists() else {}
peak = stages.get("memory", {}).get("gpu", {}).get("max") if isinstance(stages.get("memory"), dict) else None
when = (e2e / "results.csv").stat().st_mtime
run_id = ids.make_run_id(ids._git("config", "user.name") or "local", experiment, when=when)
prov = {"run_id": run_id, "experiment": experiment, "owner": ids._git("config", "user.name") or "local",
        "date": time.strftime("%Y-%m-%dT%H:%M", time.localtime(when)), "git_commit": "a6d24cb", "uncommitted_changes": "yes",
        "config_hash": config_hash(cfg), "dataset": dataset, "frames_set": frames_set, "frames": len(rows),
        "gpu": "NVIDIA GeForce RTX 3050 6GB Laptop GPU", "smoke": "no"}
row = R.build_row(prov, df, [300, 1000], int(peak) if peak else 0)
out = REPO / "outputs" / "runs" / run_id
out.mkdir(parents=True, exist_ok=True)
df.to_parquet(out / "per_image.parquet", index=False)
R.write_row(row, out / "row.csv")
note = {"note": "LOCAL conversion of a serve_e2e run (not a bench run): branch pranesh nano_t8k code, PyTorch only (no TensorRT), "
                "stand-in gate fitted on high-altitude bench run 253766, query transform as in models/query_transform. "
                f"Source folder {e2e}. Candidate-list views are empty (not recorded by this server)."}
(out / "config.yaml").write_text(yaml.safe_dump({**note, **cfg}, sort_keys=False))
(out / "run.log").write_text(f"converted from {e2e} (serve_e2e); bench run {run_id}: experiment {experiment}, dataset {dataset}, frames {frames_set}\n" + log_text)
print(run_id, f"final {row['final_score_60']}, answered {row['answered_pct']} %, wrong {row['wrong_answers']}")
