"""TensorRT XoFTR against PyTorch XoFTR on the SAME candidates (GPU job; item "equivalence" of the TRT integration).

    .venv/bin/python scripts/xoftr_trt_equiv.py --preprocess submission/runs/old/preprocess --models submission/models --dataset submission/devset \
        --every 4 --wrong 3 --out outputs/xoftr_tiles/equiv_old_fp32.json [--engine trt]

For every n-th DEV frame the verify stage runs twice on identical candidates (the true place, plus `--wrong` seeded random places 0.5-3 km away;
the truth only places them): once with the PyTorch matcher, once with the engines exactly as the serve start-up builds them (geoloc.serve.engine.
prepare_matcher: same ONNX, profile, timing cache, per-part checks). Per candidate it keeps the match count, inliers, verified flag, the refined
position and its error against the truth. Summary: verified-flag agreement (and the flips in each direction), inlier differences, position
differences between the two paths (median / p95 / max, metres) and errors against the truth for each path, fallbacks counted by the engines.
This is the candidate-level check. The pipeline-level numbers (score, answer rate) come from scripts/serve_e2e.py on variants of the config
(scripts/make_variant_root.py).
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preprocess", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--config", default="configs/serve/r3.yaml")
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--wrong", type=int, default=3)
    ap.add_argument("--engine", default="trt_fp32", choices=["trt_fp32", "trt"], help="trt_fp32 (the shipped default) or trt (fp16 engines)")
    ap.add_argument("--report-fallbacks", action="store_true",
                    help="count EVERY PyTorch fallback of the engines by part, reason and shape instead of stopping at the first one (UAVLOC_TRT_STRICT), print the table "
                         "at the end and exit 1 if there was any: one run shows all problems")
    ap.add_argument("--out", default="outputs/xoftr_tiles/equiv.json")
    a = ap.parse_args(argv)

    import cv2
    from pyproj import Geod

    from geoloc.geometry.crs import latlon_to_utm, utm_to_latlon
    from geoloc.serve import determinism
    from geoloc.serve import row as R
    from geoloc.serve.engine import prepare_matcher
    from geoloc.serve.locator import Locator
    from geoloc.verify.matchers import make_matcher
    from geoloc.verify.verify import verify_candidates

    determinism.prepare_environment()
    determinism.configure_torch(print)
    cfg = yaml.safe_load(open(a.config))
    cfg["verify"]["xoftr"]["weights"] = os.path.join(a.models, "xoftr.ckpt")
    cfg["coarse"]["query"]["transform_dir"] = os.path.join(a.models, "query_transform")
    cfg["coarse"]["cfog"] = {"enabled": False}
    cfg["verify"]["engine"] = a.engine
    m_torch = make_matcher({**cfg["verify"], "engine": "torch"})
    m_trt = prepare_matcher(cfg, a.models, lambda s: print(s, flush=True), make_matcher({**cfg["verify"], "engine": "torch"}))
    if a.report_fallbacks:
        m_trt.model.collect = True
    loc = Locator(cfg, store_dir=os.path.join(a.preprocess, "features"), map_dir=os.path.join(a.preprocess, "map"), encoder=None, matcher=m_torch,
                  gate=None, log=lambda s: None)
    geod = Geod(ellps="WGS84")
    meta = pd.read_csv(Path(a.dataset) / "metadata.csv", dtype=str)
    rng = np.random.default_rng(0)
    rows = []
    for k in range(0, len(meta), a.every):
        raw_row = meta.iloc[k].to_dict()
        truth = (float(raw_row["lat_gtruth"]), float(raw_row["lon_gtruth"]))
        r = R.parse_row({c: v for c, v in raw_row.items() if c not in ("lat_gtruth", "lon_gtruth")})
        raw = cv2.imread(str(Path(a.dataset) / "images" / r["filename"]), cv2.IMREAD_UNCHANGED)
        m = R.meta_series(r, loc.epsg, loc.conventions, cfg["scoring"])
        _, p_fine, cam = loc.frames(raw, r)
        cell = loc.pipe.cell_for(m, cam)
        fine = loc.pipe.decode(p_fine, m, cam)
        te, tn, _ = latlon_to_utm(truth[0], truth[1], epsg=loc.epsg)
        peaks = [{"rank": 1, "e": float(te), "n": float(tn), "score": 1.0, "rotation_deg": 0.0}]
        for j in range(a.wrong):
            ang, dist = rng.uniform(0, 2 * np.pi), rng.uniform(500, 3000)
            peaks.append({"rank": j + 2, "e": float(te + dist * np.cos(ang)), "n": float(tn + dist * np.sin(ang)), "score": 1.0, "rotation_deg": 0.0})
        for pk in peaks:
            out = {}
            for tag, mt in (("torch", m_torch), ("trt", m_trt)):
                before = mt.engine_stats()
                v = verify_candidates(fine, m, cam, loc.pipe.map, [pk], mt, loc.pipe.vcfg, cell)
                c = v.checks[0]
                err = float("nan")
                if np.isfinite(c.e_ref):
                    lat, lon = utm_to_latlon(c.e_ref, c.n_ref, loc.epsg)
                    err = geod.inv(lon, lat, truth[1], truth[0])[2]
                out[tag] = dict(n_matches=c.n_matches, inliers=c.n_inliers, verified=bool(c.verified), e=c.e_ref, n=c.n_ref, err_m=err, time_s=c.time_s,
                                fallbacks=(mt.engine_stats()["fallbacks"] - before["fallbacks"]) if before else 0)
            d = float(np.hypot(out["torch"]["e"] - out["trt"]["e"], out["torch"]["n"] - out["trt"]["n"])) \
                if np.isfinite(out["torch"]["e"]) and np.isfinite(out["trt"]["e"]) else float("nan")
            rows.append({"frame": r["filename"], "true_place": pk["rank"] == 1, "d_pos_m": d, **{f"{t}_{k2}": v2 for t in out for k2, v2 in out[t].items()}})
        if (k // a.every) % 10 == 0:
            print(f"  frame {k}/{len(meta)}", flush=True)
    df = pd.DataFrame(rows)
    q = lambda s: {"median": float(s.median()), "p95": float(s.quantile(.95)), "max": float(s.max())} if len(s.dropna()) else {}    # noqa: E731
    both_v = df[df.torch_verified & df.trt_verified]
    summ = {"candidates": len(df), "frames": df.frame.nunique(), "engine": a.engine,
            "verified_agree": float((df.torch_verified == df.trt_verified).mean()),
            "verified_torch_only": int((df.torch_verified & ~df.trt_verified).sum()), "verified_trt_only": int((~df.torch_verified & df.trt_verified).sum()),
            "verified_true_place": {"torch": float(df[df.true_place].torch_verified.mean()), "trt": float(df[df.true_place].trt_verified.mean())},
            "verified_wrong_place": {"torch": float(df[~df.true_place].torch_verified.mean()), "trt": float(df[~df.true_place].trt_verified.mean())},
            "inliers_diff_abs_when_both_verified": q((both_v.torch_inliers - both_v.trt_inliers).abs()),
            "position_diff_m_when_both_verified": q(both_v.d_pos_m),
            "error_m_true_place_verified": {"torch": q(df[df.true_place & df.torch_verified].torch_err_m), "trt": q(df[df.true_place & df.trt_verified].trt_err_m)},
            "wrong_verified_far_from_truth_(>100 m)": {"torch": int(((df.torch_err_m > 100) & df.torch_verified).sum()), "trt": int(((df.trt_err_m > 100) & df.trt_verified).sum())},
            "seconds_per_candidate": {"torch": q(df.torch_time_s), "trt": q(df.trt_time_s)}, "pytorch_fallbacks_in_trt_path": int(df.trt_fallbacks.sum()),
            "engine_stats": m_trt.engine_stats()}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"summary": summ, "candidates": rows}, indent=1, default=str))
    print(json.dumps(summ, indent=1, default=str))
    if a.report_fallbacks:
        tab = m_trt.model.fallback_table()
        print("FALLBACKS BY PART, REASON AND SHAPE:" if tab else "no fallbacks")
        for r in tab:
            print(f"  {r['count']:>6} x {r['part']:<9} {r['reason']:<22} {r['shape']}")
        Path(a.out).with_suffix(".fallbacks.json").write_text(json.dumps(tab, indent=1))
    if summ["pytorch_fallbacks_in_trt_path"] or summ["engine_stats"]["fallbacks"]:           # a "TensorRT" result that partly ran in PyTorch proves nothing
        print(f"FAILED: {summ['engine_stats']['fallbacks']} PyTorch fallbacks in the {a.engine} path: {summ['engine_stats']['by_part']}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
