"""Where do the 0.2-0.4 m between the serve path and the R3 benchmark run come from? (submission plan, S2 follow-up)

    PYTHONPATH=.:scripts .venv/bin/python scripts/serve_attribution.py --n 8 --out /tmp/attr_a.json
    PYTHONPATH=.:scripts .venv/bin/python scripts/serve_attribution.py --n 8 --out /tmp/attr_b.json --compare /tmp/attr_a.json

One process runs the first N dev frames of the R3 run through the Locator in the benchmark's own setting (prior = the run's prior centre,
region whole_map) in these variants, and prints the distance (m) between the answers of every pair and to the benchmark's answer:

  base      the serve path as it is
  again     the same frames a second time in the same process            -> same-process (GPU / TensorRT / RANSAC) noise
  reversed  the same frames in the opposite order                        -> order dependence (SPEC section 6)
  hfov4     the camera's hfov rounded to 4 decimals, as the yaml of the benchmark has it -> the effect of the one known input difference
  tablephi1 phi1 / phi2 / grid convergence from the benchmark's meta table (convergence at the TRUE position) instead of at the search centre
  both      tablephi1 + hfov4  -> should reproduce the benchmark's answers exactly if these two are the only differences
  eps       phi1 + 1e-9 deg and AGL * (1 + 1e-9): a float-level change of the inputs, far below what any sensor resolves -> the sensitivity floor
            of the fine stage (RANSAC / fp16 network are not smooth functions of the input)

`--compare other.json` (a second, FRESH process) adds the base-vs-base distance across processes -> process-to-process noise.
Every distance is between WGS84 positions of the answer; a variant that answers differently (match vs no_match) is counted separately.
Small job (N frames x 4 variants x ~3 s). Nothing here changes any file but --out.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from pyproj import Geod

GEOD = Geod(ellps="WGS84")


def dist(a, b):
    if a is None or b is None:
        return np.nan
    return GEOD.inv(a[1], a[0], b[1], b[0])[2]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="outputs/benchmark/EXP-060+F4_fft_trt_nocroptta_att_R3/ideaforge_dev")
    ap.add_argument("--config", default="configs/serve/r3.yaml")
    ap.add_argument("--csv", default="data/d1/images/metadata.csv")
    ap.add_argument("--images", default="data/d1/images")
    ap.add_argument("--store", default="outputs/map_store/ideaforge_small_sat")
    ap.add_argument("--map", default="data/processed/maps/ideaforge_small_sat")
    ap.add_argument("--xoftr", default="weights/xoftr/xoftr_ft_visloc_step4000.ckpt")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--variants", default="base,again,reversed,hfov4,eps")
    ap.add_argument("--out", required=True)
    ap.add_argument("--compare", help="json of an earlier run of this script (a different process)")
    a = ap.parse_args(argv)

    from geoloc.accel.trt_dinov2 import make_online_encoder
    from geoloc.serve import row as R
    from geoloc.serve.locator import Locator
    from geoloc.verify.matchers import make_matcher

    run = pd.read_parquet(Path(a.run) / "per_image.parquet").set_index("name")
    if "split" in run and set(run.split.astype(str)) != {"dev"}:
        raise SystemExit("the run table contains non-dev frames: refused")
    cfg = yaml.safe_load(open(a.config))
    cfg["coarse"]["search"]["region"] = "whole_map"
    cfg["verify"]["xoftr"]["weights"] = a.xoftr
    cfg["coarse"].setdefault("cfog", {})["enabled"] = False          # the R3 benchmark row has no CFOG
    raw = pd.read_csv(a.csv, dtype=str).set_index("filename", drop=False)
    names = list(run.index)[:a.n]

    class Always:
        def decide(self, signals, scoring, dcfg):
            n = len(signals)
            return np.zeros((n, 5)), np.ones(n), np.ones(n), np.ones(n, bool)

    loc = Locator(cfg, store_dir=a.store, map_dir=a.map, encoder=make_online_encoder(cfg), matcher=make_matcher({**cfg["verify"], "engine": "torch"}), gate=Always())

    def rows():
        for fn in names:
            r = {k: v for k, v in raw.loc[fn].to_dict().items() if k not in ("lat_gtruth", "lon_gtruth")}
            r["lat_sc"], r["lon_sc"] = repr(float(run.loc[fn, "prior_lat"])), repr(float(run.loc[fn, "prior_lon"]))
            yield fn, r

    orig_camera_cfg, orig_meta = R.camera_cfg, R.meta_series

    def hfov4(r, w, h):
        c = orig_camera_cfg(r, w, h)
        c["hfov_deg"] = round(c["hfov_deg"], 4)
        return c

    table = pd.read_parquet("data/processed/ideaforge_meta.parquet").set_index("filename")

    def table_meta(r, epsg, conv, scoring):
        s = orig_meta(r, epsg, conv, scoring)
        t = table.loc[r["filename"]]
        print(f"    {r['filename'][:8]} phi1 serve {s['phi1']:.5f} table {t.phi1:.5f}  conv serve {s['grid_convergence_deg']:.5f} table {t.grid_convergence_deg:.5f}", file=sys.stderr)
        s["phi1"], s["phi2"], s["grid_convergence_deg"] = float(t.phi1), float(t.phi2), float(t.grid_convergence_deg)
        return s

    def eps_meta(r, epsg, conv, scoring):
        s = orig_meta(r, epsg, conv, scoring)
        s["phi1"] = s["phi2"] = s["phi1"] + 1e-9
        s["agl"] = s["agl"] * (1 + 1e-9)
        return s

    out = {}
    def go(tag, order, patch=None):
        res = {}
        for fn, r in order:
            if patch in ("hfov4", "both"):
                R.camera_cfg = hfov4
            if patch in ("tablephi1", "both"):
                R.meta_series = table_meta
            if patch == "eps":
                R.meta_series = eps_meta
            try:
                ans = loc.locate(r, Path(a.images) / fn)
            finally:
                R.camera_cfg, R.meta_series = orig_camera_cfg, orig_meta
            res[fn] = [ans.lat, ans.lon] if np.isfinite(ans.lat) else None
        out[tag] = res
        print(f"  ran {tag}", file=sys.stderr, flush=True)

    allrows = list(rows())
    want = a.variants.split(",")
    if "base" in want:
        go("base", allrows)
    if "again" in want:
        go("again", allrows)
    if "reversed" in want:
        go("reversed", allrows[::-1])
    if "hfov4" in want:
        go("hfov4", allrows, "hfov4")
    if "tablephi1" in want:
        go("tablephi1", allrows, "tablephi1")
    if "both" in want:
        go("both", allrows, "both")
    if "eps" in want:
        go("eps", allrows, "eps")
    out["_names"] = names
    Path(a.out).write_text(json.dumps(out))

    ref = {fn: ([float(run.loc[fn, "answer_lat"]), float(run.loc[fn, "answer_lon"])] if bool(run.loc[fn, "has_pos"]) else None) for fn in names}
    other = json.loads(Path(a.compare).read_text()) if a.compare else None
    pairs = [("base", "ref")] + [(v, "base") for v in want if v != "base"] + [(v, "ref") for v in want if v != "base"]
    if other:
        pairs.append(("base", "other-process base"))
    print(f"\n{'pair (A vs B)':36s} {'n':>3s} {'median m':>9s} {'p95 m':>8s} {'max m':>8s} {'#>1 m':>6s} {'#>0.01 m':>9s} {'match differs':>14s}")
    for A, B in pairs:
        d, differ = [], 0
        for fn in names:
            pa = out[A][fn] if A in out else None
            pb = ref[fn] if B == "ref" else (other["base"][fn] if B.startswith("other") else out[B][fn])
            if (pa is None) != (pb is None):
                differ += 1
                continue
            if pa is not None:
                d.append(dist(pa, pb))
        d = np.array(d, float)
        if d.size:
            print(f"{A + ' vs ' + B:36s} {d.size:3d} {np.median(d):9.3f} {np.quantile(d, .95):8.3f} {d.max():8.3f} {int((d > 1).sum()):6d} {int((d > .01).sum()):9d} {differ:14d}")
        else:
            print(f"{A + ' vs ' + B:36s}   - (no common answers) differ={differ}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
