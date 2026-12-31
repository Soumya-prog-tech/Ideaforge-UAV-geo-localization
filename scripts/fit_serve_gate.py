"""Fit the shipped gate on the Thermal-UAV frames only and save it (submission plan decision D1).

    # in an environment with the IMAGE's scikit-learn (1.7.2), see docs/SUBMISSION_PLAN.md "Gate":
    PYTHONPATH=. python scripts/fit_serve_gate.py --tu outputs/benchmark/TU_gate_run/thermal_dev_every3 \
        --features coarse_v0 verify_v0 --drop v_time_chosen_s allowed_km2 valid_cells --out submission/models/gate.joblib

Nothing from ideaforge is read. The training table is the per_image.parquet of a Thermal-UAV run made with the R3 pipeline
settings (see the list of differing settings in the plan). gbm + isotonic, sigma-band multiclass, seed 0 (the repository's
ConfidenceModel). --drop removes feature columns after the group expansion: v_time_chosen_s is a timing (SPEC section 6 forbids
using timing), allowed_km2 / valid_cells depend on the search area and the query size, not on the scene.
Writes <out> (joblib) and <out>.json (features groups, dropped, frames, seed, scikit-learn / numpy versions, a hash of the
training table's feature matrix, the dataset the training run used, the training run itself (`train_run`: its name, set, number of frames and the full git commit of the code that made it, from its metrics.json), a hash
of the joblib). No paths, no names.
`--annotate` adds `train_run` to the json of a gate that was fitted before the field existed, after checking that the training table of the given run hashes to the
gate's `train_matrix_sha256` (so the run named is the one the gate was fitted on) and that the joblib hash is unchanged; the joblib itself is not touched.
Provenance (read by scripts/build_submission.py, which REFUSES to package a gate unless trained_on is "thermal_uav", scikit-learn is the
image's version and the joblib matches its hash): the script itself refuses a training run whose dataset is not thermal_uav, and
--smoke-only marks a gate fitted with another scikit-learn as "smoke_only" (it can run the serve path on a laptop, never ships).
"""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import yaml

from geoloc.confidence.features import error_bands, feature_frame
from geoloc.confidence.model import ConfidenceModel

IMAGE_SKLEARN = "1.7.2"            # the team image's scikit-learn (submission/image/requirements.txt); build_submission checks the same pin


def train_run(tu: Path) -> dict:
    """The training run as its metrics.json records it: name, set, frames, and the full git commit of the code that made it (no author, no paths)."""
    prov = json.loads((tu / "metrics.json").read_text())["provenance"]
    commit = str((prov.get("env") or {}).get("git_commit") or "")
    full = subprocess.run(["git", "rev-parse", commit], capture_output=True, text=True).stdout.strip() if commit else ""
    return {"name": prov["name"], "set": prov["set"], "frames": int(prov["n"]), "git_commit": full or commit}


def annotate(out: Path, tu: Path, X) -> int:
    """Add train_run to the json of an existing gate; refuse unless this run's table is the one the gate was fitted on."""
    meta_path = out.with_suffix(".json")
    meta = json.loads(meta_path.read_text())
    got = hashlib.sha256(np.ascontiguousarray(X[meta["features"]].to_numpy(float)).tobytes()).hexdigest()
    if got != meta["train_matrix_sha256"]:
        raise SystemExit(f"the training table of {tu.name} hashes to {got[:12]}..., the gate was fitted on {meta['train_matrix_sha256'][:12]}...: not the same run, nothing written")
    if hashlib.sha256(out.read_bytes()).hexdigest() != meta["joblib_sha256"]:
        raise SystemExit("the joblib does not match joblib_sha256 of its json: nothing written")
    meta["train_run"] = train_run(tu)
    meta_path.write_text(json.dumps(meta, indent=1))
    print(f"train_run added to {meta_path}: {meta['train_run']}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tu", required=True, help="Thermal-UAV run dir (per_image.parquet + config.yaml)")
    ap.add_argument("--features", nargs="+", default=["coarse_v0", "verify_v0"])
    ap.add_argument("--drop", nargs="*", default=["v_time_chosen_s", "allowed_km2", "valid_cells"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--test-only", action="store_true", help="mark the gate purpose=smoke_only whatever the scikit-learn version (a gate for tests of the image "
                    "and the harness, e.g. the Nano bundle, while the shipped gate waits for the final serve settings); build_submission refuses to package it")
    ap.add_argument("--smoke-only", action="store_true", help="allow a scikit-learn other than the image's; the gate is marked smoke_only")
    ap.add_argument("--annotate", action="store_true", help="add train_run to the existing <out>.json after checking the run against train_matrix_sha256; no refit")
    a = ap.parse_args(argv)
    df = pd.read_parquet(Path(a.tu) / "per_image.parquet").reset_index(drop=True)
    cfg = yaml.safe_load(open(Path(a.tu) / "config.yaml"))
    dataset = str((cfg.get("dataset") or {}).get("name"))
    if dataset != "thermal_uav":
        raise SystemExit(f"the training run is on dataset {dataset!r}: the shipped gate is fitted on thermal_uav only (plan D1)")
    if sklearn.__version__ != IMAGE_SKLEARN and not a.smoke_only:
        raise SystemExit(f"scikit-learn {sklearn.__version__} is not the image's {IMAGE_SKLEARN}: fit in an environment with {IMAGE_SKLEARN}, "
                         "or pass --smoke-only for a laptop-only gate that build_submission will refuse to package")
    ccfg = {**cfg["confidence"], "features": a.features}
    ok = df.has_pos.to_numpy(bool)
    X = feature_frame(df, a.features).drop(columns=a.drop)[ok]
    if a.annotate:
        return annotate(Path(a.out), Path(a.tu), X)
    y = error_bands(df.err_score[ok], cfg["scoring"])
    model = ConfidenceModel(ccfg, cfg["scoring"], seed=a.seed).fit(X, y)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model}, out)
    meta = {"groups": a.features, "dropped": a.drop, "features": model.features, "frames": int(ok.sum()), "seed": a.seed,
            "model": ccfg["model"], "calibration": ccfg.get("calibration"), "bands": int(model.n_bands),
            "scikit_learn": sklearn.__version__, "numpy": np.__version__, "trained_on": dataset,
            "purpose": "smoke_only" if (sklearn.__version__ != IMAGE_SKLEARN or a.test_only) else "ship", "joblib_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
            "train_matrix_sha256": hashlib.sha256(np.ascontiguousarray(X[model.features].to_numpy(float)).tobytes()).hexdigest(),
            "train_run": train_run(Path(a.tu))}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print(f"fitted on {int(ok.sum())} Thermal-UAV frames, features {model.features}\nscikit-learn {sklearn.__version__} -> {out}")


if __name__ == "__main__":
    main()
