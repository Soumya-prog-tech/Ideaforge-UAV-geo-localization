"""Stand-in gate for the HIGH-ALTITUDE test, fitted on the d1 nano_t8k run (e2e_full): different map, different frames, same serve code.
Same recipe as scripts/fit_serve_gate.py (ConfidenceModel gbm + isotonic, sigma bands, coarse_v0 + verify_v0, same drops, seed 0).

    ~/interiit15.0/.venv/bin/python fit_gate_d1.py <e2e_dir> <out gate.joblib>

Signals: the TUNE line of each frame (the gate's own inputs); label: the frame's error band from score_per_image.csv (has_position frames)."""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path.home() / "interiit15.0-pranesh"))
import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
import yaml  # noqa: E402
from geoloc.confidence.features import error_bands, feature_frame  # noqa: E402
from geoloc.confidence.model import ConfidenceModel  # noqa: E402

out = Path(sys.argv[2])
from pyproj import Geod  # noqa: E402
S_parts, err_parts, n_runs = [], [], 0
for e2e in map(Path, sys.argv[1].split(",")):          # one or several serve_e2e run folders (comma separated)
    sig, tune = {}, {}
    for line in (e2e / "serve.stderr.log").read_text(errors="replace").splitlines():
        if "TUNE " in line:
            j = json.loads(line.split("TUNE ", 1)[1])
            sig[j["f"]] = {k: v for k, v in j["sig"].items() if isinstance(v, (int, float))}
            tune[j["f"]] = (j["lat"], j["lon"])
    sc = pd.read_csv(e2e / "score_per_image.csv").set_index("filename")
    fn = [f for f in sc.index if f in sig]
    S = pd.DataFrame([sig[f] for f in fn], index=[f"{e2e.name}/{f}" for f in fn])
    S["sigma_m"] = sc.loc[fn, "sigma_m"].values
    lat = np.array([tune[f][0] for f in fn]); lon = np.array([tune[f][1] for f in fn])
    _, _, d = Geod(ellps="WGS84").inv(sc.loc[fn, "lon_gtruth"].values, sc.loc[fn, "lat_gtruth"].values, lon, lat)
    S_parts.append(S); err_parts.append(d / sc.loc[fn, "sigma_m"].values); n_runs += 1
S = pd.concat(S_parts); err_sigma = np.concatenate(err_parts); fn = list(S.index)
cfg = yaml.safe_load(open(Path.home() / "interiit_local/code_torch/config.yaml"))
dflt = yaml.safe_load(open(Path.home() / "interiit15.0-pranesh/configs/default.yaml"))
groups, drop = ["coarse_v0", "verify_v0"], ["v_time_chosen_s", "allowed_km2", "valid_cells"]
X = feature_frame(S, groups)
X = X.drop(columns=[c for c in drop if c in X])
y = error_bands(err_sigma, cfg["scoring"])
ccfg = {**dflt["confidence"], "features": groups}
model = ConfidenceModel(ccfg, cfg["scoring"], seed=0).fit(X, y)
out.parent.mkdir(parents=True, exist_ok=True)
joblib.dump({"model": model}, out)
meta = {"groups": groups, "dropped": drop, "features": model.features, "frames": len(fn), "seed": 0, "model": ccfg["model"],
        "calibration": ccfg.get("calibration"), "bands": int(model.n_bands), "scikit_learn": sklearn.__version__, "numpy": np.__version__,
        "trained_on": (sys.argv[3] if len(sys.argv) > 3 else "ideaforge d1, local nano_t8k PyTorch run e2e_full (500 frames, no high-altitude frame or map)"), "purpose": "smoke_only",
        "joblib_sha256": hashlib.sha256(out.read_bytes()).hexdigest()}
out.with_suffix(".json").write_text(json.dumps(meta, indent=1))
print("fitted on", len(fn), "frames; band counts", np.bincount(y, minlength=5).tolist(), "; features", len(model.features))
