"""One precision / engine variant of the XoFTR verify matcher on a fixed list of candidates, with a per-stage time breakdown (GPU job, minutes).

    .venv/bin/python scripts/xoftr_variants.py --variant torch|torch_strict|trt_fp32|trt_fp32_notf32|trt_fp16 \
        --preprocess submission/runs/old/preprocess --models submission/models_testonly --dataset submission/devset \
        --every 4 --wrong 3 --frames-file outputs/xoftr_tiles/subset_frames.txt --out outputs/xoftr_tiles/variants/<variant>.json

Candidates are exactly those of scripts/xoftr_trt_equiv.py with the same --every / --wrong (the true place plus `--wrong` seeded random places 0.5-3 km away;
the generator advances over EVERY n-th frame, so a --frames-file only chooses which of those frames are processed and the wrong places are the same
as in the full run). Variants:
  torch            PyTorch fp32 as the pipeline runs it: no autocast anywhere in the XoFTR code, torch.backends.cuda.matmul.allow_tf32 is False (torch default),
                   torch.backends.cudnn.allow_tf32 is True (torch default: convolutions use TF32 on Ampere / Ada)
  torch_strict     the same with cudnn.allow_tf32 = False and matmul precision "highest": true fp32 everywhere
  trt_fp32         engines built as before: TensorRT's TF32 flag at its default (on)
  trt_fp32_notf32  fp32 engines with the TF32 flag cleared (verify.xoftr_trt.tf32: false): true fp32
  trt_fp16         fp16 engines
Every candidate is verified twice in a row; the first call is the warm-up, the second one is recorded (the two results must agree: `repeat_identical`).
Per candidate the time is split (CUDA synchronised around every piece, the same for every variant):
  render      v_normalize + v_map_read: the query warp and the map tile read
  tensor      resize of both tiles, to the GPU
  backbone    the two backbone calls (PyTorch: net.backbone; TensorRT: the backbone engine or its fallback)
  coarse      the coarse transformer (PyTorch module / engine)
  fine        PyTorch: the whole fine stage (net.fine_process: conv merge, window gather, window attention); TensorRT: the fine engine only
  heads       coarse_matching + fine_matching (similarity, dual softmax, nonzero, sub-pixel refinement; PyTorch in all variants)
  net_other   the rest of the network call (normalisation, positional encoding, the TensorRT variants' conv merge / window gather, copies)
  post        matcher output to numpy, mask erosion and point filtering
  ransac      cv2 MAGSAC++ fit of the verify model
  pnp         the PnP position refinement (fine.position pnp)
  other       everything else of the candidate (CLAHE, polarity inversion, bookkeeping)
Writes {"variant", "precision": {...flags...}, "rows": [...], "summary": {...}}; scripts/xoftr_variants_compare.py compares any two variants.
"""

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

VARIANTS = ("torch", "torch_strict", "trt_fp32", "trt_fp32_notf32", "trt_fp16")
PARTS = ("render", "tensor", "backbone", "coarse", "fine", "heads", "net_other", "post", "ransac", "pnp", "other")


class Clock:
    """Accumulates CUDA-synchronised times per name; `wrap(obj, attr, name)` replaces a method / forward by a timed one."""

    def __init__(self, torch):
        self.torch, self.t = torch, {}

    def reset(self):
        self.t = {}

    def sync(self):
        if self.torch.cuda.is_available():
            self.torch.cuda.synchronize()

    def timed(self, fn, name):
        def run(*a, **k):
            self.sync()
            t0 = time.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                self.sync()
                self.t[name] = self.t.get(name, 0.0) + time.perf_counter() - t0
        return run

    def wrap(self, obj, attr, name):
        setattr(obj, attr, self.timed(getattr(obj, attr), name))


def instrument(matcher, clock, variant):
    net_total = "net_total"
    if variant.startswith("torch"):
        net = matcher.model
        clock.wrap(net.backbone, "forward", "backbone")
        clock.wrap(net.loftr_coarse, "forward", "coarse")
        clock.wrap(net.fine_process, "forward", "fine")
        clock.wrap(net.coarse_matching, "forward", "heads")
        clock.wrap(net.fine_matching, "forward", "heads")
        matcher.model = _Call(net, clock.timed(net, net_total))
    else:
        xt = matcher.model
        clock.wrap(xt, "_backbone", "backbone")
        clock.wrap(xt, "_fine", "fine")
        clock.wrap(xt.net.coarse_matching, "forward", "heads")
        clock.wrap(xt.net.fine_matching, "forward", "heads")
        if "coarse" in xt.parts:
            xt.parts["coarse"] = _Part(xt.parts["coarse"], clock.timed(xt.parts["coarse"], "coarse"))
        matcher.model = _Call(xt, clock.timed(xt, net_total))
    clock.wrap(matcher, "_tensor", "tensor")
    clock.wrap(matcher, "match", "matcher_total")
    from geoloc.verify import verify as V
    V.fit_transform = clock.timed(V.fit_transform, "ransac")           # check_tile looks the function up in the module at every call


class _Call:
    """matcher.model replacement: calls the timed version, forwards every other attribute to the real model."""

    def __init__(self, real, timed_call):
        object.__setattr__(self, "_real", real)
        object.__setattr__(self, "_timed", timed_call)

    def __call__(self, *a, **k):
        return self._timed(*a, **k)

    def __getattr__(self, n):
        return getattr(self._real, n)


class _Part:
    def __init__(self, real, timed_call):
        self._real, self._timed = real, timed_call
        self.shapes, self.fits = real.shapes, real.fits

    def __call__(self, **k):
        return self._timed(**k)

    def __getattr__(self, n):
        return getattr(self._real, n)


def precision_state(torch):
    out = {"cudnn.allow_tf32": bool(torch.backends.cudnn.allow_tf32), "cuda.matmul.allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
           "float32_matmul_precision": torch.get_float32_matmul_precision(), "autocast_enabled": bool(torch.is_autocast_enabled())}
    try:
        import tensorrt as trt
        b = trt.Builder(trt.Logger(trt.Logger.ERROR))
        out["tensorrt_version"] = trt.__version__
        out["tensorrt_TF32_flag_default"] = bool(b.create_builder_config().get_flag(trt.BuilderFlag.TF32))
    except Exception as e:                                                 # noqa: BLE001
        out["tensorrt"] = f"unavailable ({type(e).__name__})"
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", required=True, choices=VARIANTS)
    ap.add_argument("--preprocess", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--config", default="configs/serve/r3.yaml")
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--wrong", type=int, default=3)
    ap.add_argument("--frames-file", help="text file: one file name per line, the frames (of the --every stride) to process; default all")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    import cv2
    from pyproj import Geod

    from geoloc.geometry.crs import latlon_to_utm, utm_to_latlon
    from geoloc.serve import determinism
    from geoloc.serve import row as R
    from geoloc.serve.engine import prepare_matcher
    from geoloc.serve.locator import Locator
    from geoloc.verify import budget
    from geoloc.verify.matchers import make_matcher
    from geoloc.verify.verify import verify_candidates
    determinism.prepare_environment()
    determinism.configure_torch(print)
    import torch
    cfg = yaml.safe_load(open(a.config))
    cfg["verify"]["xoftr"]["weights"] = os.path.join(a.models, "xoftr.ckpt")
    cfg["coarse"]["query"]["transform_dir"] = os.path.join(a.models, "query_transform")
    cfg["coarse"]["cfog"] = {"enabled": False}
    if a.variant == "torch_strict":
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
    prec = precision_state(torch)
    print("precision:", prec, flush=True)
    base = make_matcher({**cfg["verify"], "engine": "torch"})
    if a.variant.startswith("torch"):
        matcher = base
    else:
        cfg["verify"]["engine"] = "trt" if a.variant == "trt_fp16" else "trt_fp32"
        cfg["verify"].setdefault("xoftr_trt", {})["tf32"] = a.variant != "trt_fp32_notf32"
        matcher = prepare_matcher(cfg, a.models, lambda s: print(s, flush=True), base)
        matcher.model.collect = True
    loc = Locator(cfg, store_dir=os.path.join(a.preprocess, "features"), map_dir=os.path.join(a.preprocess, "map"), encoder=None, matcher=matcher,
                  gate=None, log=lambda s: None)
    clock = Clock(torch)
    instrument(matcher, clock, a.variant)
    wanted = set(Path(a.frames_file).read_text().split()) if a.frames_file else None
    geod = Geod(ellps="WGS84")
    meta = pd.read_csv(Path(a.dataset) / "metadata.csv", dtype=str)
    rng = np.random.default_rng(0)
    rows = []
    for k in range(0, len(meta), a.every):
        raw_row = meta.iloc[k].to_dict()
        truth = (float(raw_row["lat_gtruth"]), float(raw_row["lon_gtruth"]))
        te, tn, _ = latlon_to_utm(truth[0], truth[1], epsg=loc.epsg)
        peaks = [{"rank": 1, "e": float(te), "n": float(tn), "score": 1.0, "rotation_deg": 0.0}]
        for j in range(a.wrong):
            ang, dist = rng.uniform(0, 2 * np.pi), rng.uniform(500, 3000)
            peaks.append({"rank": j + 2, "e": float(te + dist * np.cos(ang)), "n": float(tn + dist * np.sin(ang)), "score": 1.0, "rotation_deg": 0.0})
        if wanted is not None and raw_row["filename"] not in wanted:
            continue
        r = R.parse_row({c: v for c, v in raw_row.items() if c not in ("lat_gtruth", "lon_gtruth")})
        raw = cv2.imread(str(Path(a.dataset) / "images" / r["filename"]), cv2.IMREAD_UNCHANGED)
        m = R.meta_series(r, loc.epsg, loc.conventions, cfg["scoring"])
        _, p_fine, cam = loc.frames(raw, r)
        cell = loc.pipe.cell_for(m, cam)
        fine = loc.pipe.decode(p_fine, m, cam)
        for pk in peaks:
            res = []
            for rep in range(2):
                clock.reset()
                tr = budget.begin()
                try:
                    clock.sync()
                    t0 = time.perf_counter()
                    v = verify_candidates(fine, m, cam, loc.pipe.map, [pk], matcher, loc.pipe.vcfg, cell)
                    clock.sync()
                    total = time.perf_counter() - t0
                finally:
                    budget.finish()
                c = v.checks[0]
                t = dict(clock.t)
                st = tr.stages
                part = {"render": st.get("v_normalize", 0.0) + st.get("v_map_read", 0.0), "tensor": t.get("tensor", 0.0), "backbone": t.get("backbone", 0.0),
                        "coarse": t.get("coarse", 0.0), "fine": t.get("fine", 0.0), "heads": t.get("heads", 0.0), "ransac": t.get("ransac", 0.0),
                        "pnp": st.get("v_pnp", 0.0)}
                part["net_other"] = max(0.0, t.get("net_total", 0.0) - part["backbone"] - part["coarse"] - part["fine"] - part["heads"])
                part["post"] = max(0.0, t.get("matcher_total", 0.0) - t.get("net_total", 0.0) - part["tensor"])
                part["other"] = max(0.0, total - sum(part.values()))
                err = float("nan")
                if np.isfinite(c.e_ref):
                    lat, lon = utm_to_latlon(c.e_ref, c.n_ref, loc.epsg)
                    err = geod.inv(lon, lat, truth[1], truth[0])[2]
                res.append(dict(n_matches=c.n_matches, inliers=c.n_inliers, verified=bool(c.verified), plausible=bool(c.plausible), e=c.e_ref, n=c.n_ref,
                                err_m=err, polarity=c.polarity, total_s=total, parts=part))
            row = {"frame": r["filename"], "rank": pk["rank"], "true_place": pk["rank"] == 1, **res[1],
                   "repeat_identical": res[0]["inliers"] == res[1]["inliers"] and res[0]["n_matches"] == res[1]["n_matches"] and res[0]["verified"] == res[1]["verified"]}
            rows.append(row)
        print(f"  frame {k}/{len(meta)} done", flush=True)
    df = pd.DataFrame(rows)
    med = lambda xs: float(statistics.median(xs)) if len(xs) else float("nan")      # noqa: E731
    summ = {"candidates": len(df), "frames": int(df.frame.nunique()), "verified": int(df.verified.sum()), "repeat_identical": float(df.repeat_identical.mean()),
            "seconds_per_candidate_median": med(df.total_s.tolist()), "seconds_per_candidate_mean": float(df.total_s.mean()),
            "median_seconds_by_part": {p: round(med([x["parts"][p] for x in rows]), 4) for p in PARTS},
            "mean_seconds_by_part": {p: round(float(np.mean([x["parts"][p] for x in rows])), 4) for p in PARTS}}
    if hasattr(matcher.model, "engine_stats"):
        summ["engine_stats"] = matcher.model.engine_stats()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"variant": a.variant, "precision": prec, "rows": rows, "summary": summ}, indent=1, default=str))
    print(json.dumps(summ, indent=1, default=str))
    return 1 if summ.get("engine_stats", {}).get("fallbacks") else 0


if __name__ == "__main__":
    raise SystemExit(main())
