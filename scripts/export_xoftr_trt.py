"""Export the fine-tuned XoFTR (F4 verify matcher) to TensorRT and check it against PyTorch (geoloc/accel/trt_xoftr.py).

    python scripts/export_xoftr_trt.py                       # the SERVE settings (configs/serve/r3.yaml: verify.engine, verify.xoftr_trt): rewrite check, ONNX, 3 engines, equivalence on real tiles
    python scripts/export_xoftr_trt.py -c verify.engine=trt  # the same with fp16 engines (a separate engine key); `--fp16` is the same
    python scripts/export_xoftr_trt.py -c verify.xoftr_trt.tf32=false -c 'verify.xoftr_trt.profile={hw: [64, 416, 1024]}'
    python scripts/export_xoftr_trt.py --check-only          # engines already built: only the equivalence + timing

Build settings: the matcher comes from --profile (default configs/serve/r3.yaml, the shipped pipeline) on top of --base, the weights from --weights (default
weights/xoftr/xoftr_ft_visloc_step4000.ckpt, the F4 fine-tune; the serve config carries no weights path), the engine settings from the serve config
(--serve, default configs/serve/r3.yaml: verify.engine -> fp16 / fp32, verify.xoftr_trt.profile, verify.xoftr_trt.tf32 absent = on), then `-c KEY=VALUE` on top
(only verify.engine and verify.xoftr_trt.* are accepted: they are what decides an engine). The engine key comes from geoloc.accel.trt_xoftr.engine_paths, the function
the matcher uses, so a run with the same verify.engine / verify.xoftr_trt finds exactly these plans.

Needs the tiles written by scripts/xoftr_trt_capture.py (outputs/xoftr_trt/capture/call*_q.png, _m.png: real F4 inputs).
Weights: --weights (the fine-tune; sha256 is printed and must start
a6e03b10). Engines and ONNX go to outputs/engines/ (not in git; do not redistribute them: the weights' licence is
unsettled). Order of the checks: (1) the rewritten attention against the original in PyTorch fp32, (2) per-engine
tensors against PyTorch, (3) the matches of the whole model on real tile pairs.
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
F4_WEIGHTS = "weights/xoftr/xoftr_ft_visloc_step4000.ckpt"      # the F4 fine-tune (sha256 a6e03b10...); r3.yaml has no weights path (code/run supplies models/xoftr.ckpt)


def resolve_verify(profile, base, serve, sets=(), fp16=False, trt_profile=None, weights=None):
    """(verify config for the matcher with its engine switched off, verify config of the build): the matcher block / weights of base + profile, the engine
    settings of the serve config, then the `-c` sets (verify.engine / verify.xoftr_trt.* only), --fp16 and --trt-profile as aliases of two of them."""
    import yaml
    from geoloc.eval.benchmark import load_config
    vcfg = copy.deepcopy(load_config(base, [profile])["verify"])
    xs = dict(vcfg.get("xoftr") or {})
    xs["weights"] = weights or xs.get("weights") or F4_WEIGHTS
    vcfg["xoftr"] = xs
    sv = (yaml.safe_load(Path(serve).read_text()) or {}).get("verify") or {}
    vcfg["engine"] = sv.get("engine") or "trt_fp32"
    vcfg["xoftr_trt"] = copy.deepcopy(sv.get("xoftr_trt") or {})
    sets = list(sets) + (["verify.engine=trt"] if fp16 else []) + ([f"verify.xoftr_trt.profile={trt_profile}"] if trt_profile else [])
    for kv in sets:
        key, _, val = kv.partition("=")
        if not (key == "verify.engine" or key.startswith("verify.xoftr_trt.")):
            raise SystemExit(f"-c {key}: only verify.engine and verify.xoftr_trt.* decide a XoFTR engine")
        node = vcfg
        *path, last = key.split(".")[1:]
        for k in path:
            node = node.setdefault(k, {})
        node[last] = yaml.safe_load(val)
    return {**vcfg, "engine": "torch"}, vcfg


def load_matcher(vcfg, device=None):
    from geoloc.verify.matchers import make_matcher
    m = make_matcher(vcfg, device)
    return m, type(m).weights_file(vcfg)


def rewrite_check(net):
    """The patched modules against the original ones, PyTorch fp32 CPU, random inputs of the real shapes."""
    import torch
    from geoloc.accel import trt_xoftr as T
    ref = copy.deepcopy(net).cpu().eval()
    new = T._patch_attention(copy.deepcopy(net).cpu().eval())
    T.warm_up(ref), T.warm_up(new)
    g = torch.Generator().manual_seed(0)
    out = {}
    x0, x1 = torch.randn(1, 1700, 256, generator=g), torch.randn(1, 3100, 256, generator=g)
    with torch.no_grad():
        a, b = ref.loftr_coarse(x0, x1), new.loftr_coarse(x0, x1)
        out["coarse"] = max(float((p - q).abs().max()) for p, q in zip(a, b))
        win = [torch.randn(37, *s, generator=g) for s in
               ((1, 196), (1, 196), (9, 196), (9, 196), (25, 128), (25, 128))]
        fa = T.make_modules(ref)[2](*win)
        fb = T.make_modules(new)[2](*win)
        out["fine"] = max(float((p - q).abs().max()) for p, q in zip(fa, fb))
    return out


def tiles(capdir, mt):
    import torch
    out = []
    for q in sorted(capdir.glob("call*_q.png")):
        m = q.with_name(q.name.replace("_q.png", "_m.png"))
        out.append((q.stem[:7], mt._tensor(cv2.imread(str(q), 0), 1.0), mt._tensor(cv2.imread(str(m), 0), 1.0)))
    return out


def compare(ref, got, tol=1.0):
    """Match-level agreement of two runs on one pair: each reference match needs a counterpart within `tol` px at both ends."""
    n0, n1 = len(ref["conf"]), len(got["conf"])
    if n0 == 0 or n1 == 0:
        return {"n_ref": n0, "n_got": n1, "frac_within": 1.0 if n0 == n1 == 0 else 0.0, "p_med": np.nan, "p_max": np.nan,
                "conf_max": np.nan, "coarse_equal": ref["coarse"] == got["coarse"]}
    d = np.linalg.norm(ref["p0"][:, None, :] - got["p0"][None, :, :], axis=2)
    j = d.argmin(1)
    e0 = d[np.arange(n0), j]
    e1 = np.linalg.norm(ref["p1"] - got["p1"][j], axis=1)
    ok = (e0 <= tol) & (e1 <= tol)
    return {"n_ref": n0, "n_got": n1, "frac_within": float(ok.mean()), "p_med": float(np.median(np.maximum(e0, e1))),
            "p_max": float(np.maximum(e0, e1).max()), "conf_max": float(np.abs(ref["conf"] - got["conf"][j]).max()),
            "coarse_equal": ref["coarse"] == got["coarse"]}


def run(model, i0, i1, torch):
    data = {"image0": i0, "image1": i1}
    with torch.inference_mode():
        model(data)
    torch.cuda.synchronize()
    return {"p0": data["mkpts0_f"].cpu().numpy(), "p1": data["mkpts1_f"].cpu().numpy(),
            "conf": data["mconf_f"].cpu().numpy(),
            "coarse": set(zip(data["i_ids"].tolist(), data["j_ids"].tolist())), "M": int(len(data["b_ids"]))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", default="configs/serve/r3.yaml", help="config merged on --base: the matcher block (default: the shipped pipeline)")
    ap.add_argument("--weights", default=None, help=f"XoFTR weights file (default: the profile's verify.xoftr.weights, else {F4_WEIGHTS})")
    ap.add_argument("--base", default="configs/default.yaml")
    ap.add_argument("--capture", default="outputs/xoftr_trt/capture")
    ap.add_argument("--serve", default="configs/serve/r3.yaml", help="serve config: verify.engine and verify.xoftr_trt are the default build settings")
    ap.add_argument("-c", "--cfg", action="append", default=[], metavar="KEY=VALUE", help="override: verify.engine=trt | trt_fp32, verify.xoftr_trt.profile=..., verify.xoftr_trt.tf32=false")
    ap.add_argument("--fp16", action="store_true", help="same as -c verify.engine=trt")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--out", default="outputs/xoftr_trt/equivalence")
    ap.add_argument("--trt-profile", help='same as -c verify.xoftr_trt.profile=..., e.g. {"hw": [192, 384, 704]} (default: the serve config\'s)')
    ap.add_argument("--timing-cache", help="TensorRT timing cache file: read if present, written after the builds (same device = same tactics)")
    a = ap.parse_args()

    import torch
    from geoloc.accel import trt_xoftr as T

    mvcfg, vcfg = resolve_verify(a.profile, a.base, a.serve, a.cfg, a.fp16, a.trt_profile, a.weights)
    mt, wpath = load_matcher(mvcfg)
    fp16 = T.engine_spec(vcfg)["fp16"]
    sha = T.weights_sha(wpath)
    print(f"weights {wpath}  sha256 {sha}...  matcher {mt.name}  device {mt.device}")
    if not sha.startswith("a6e03b10"):
        sys.exit("these are not the F4 fine-tuned weights (expected sha256 a6e03b10...): stop")

    print("(1) rewritten attention vs original, fp32 CPU, max abs difference:", rewrite_check(mt.model))

    spec = T.engine_spec(vcfg)
    profile = spec["profile"]
    print(f"engine key inputs: weights sha {sha}, fp16 {spec['fp16']}, tf32 {spec['tf32']}, profile {({**T.DEFAULT_PROFILE, **(profile or {})})}, workspace {T.WORKSPACE_GB} GB")
    engines = T.engine_paths(wpath, vcfg)
    if not a.check_only:
        net = T._patch_attention(copy.deepcopy(mt.model).cpu().eval())
        T.warm_up(net)
        for p in T.PARTS:
            onnx = T.ENGINE_DIR / f"xoftr_{p}.onnx"
            t0 = time.perf_counter()
            T.export_onnx(net, p, onnx)
            T.build_engine(onnx, engines[p], T._profiles(net, p, {**T.DEFAULT_PROFILE, **(profile or {})}), fp16=fp16, tf32=spec["tf32"],
                           timing_cache_in=a.timing_cache, timing_cache_out=a.timing_cache)
            print(f"    {p}: ONNX + engine in {time.perf_counter() - t0:.0f} s -> {engines[p].name} "
                  f"({engines[p].stat().st_size / 1e6:.1f} MB)")

    trt_model = T.XoftrTrt(mt.model, engines)
    print("engines:", json.dumps({k: v["precision"] for k, v in trt_model.describe()["engines"].items()}))
    pairs = tiles(ROOT / a.capture, mt)
    if not pairs:
        print(f"(3) no tile pairs in {a.capture}: engines are built, the match-level check is skipped "
              "(capture tiles with scripts/xoftr_capture.py; the pipeline-level check is the benchmark run)")
        return
    res, t_ref, t_trt = [], [], []
    for k, (name, i0, i1) in enumerate(pairs):
        for _ in range(1 if k else 2):                          # warm-up on the first pair
            r_ref, r_trt = run(mt.model, i0, i1, torch), run(trt_model, i0, i1, torch)
        t0 = time.perf_counter(); run(mt.model, i0, i1, torch); t_ref.append(time.perf_counter() - t0)
        t0 = time.perf_counter(); run(trt_model, i0, i1, torch); t_trt.append(time.perf_counter() - t0)
        c = compare(r_ref, r_trt)
        res.append({"pair": name, "hw0": list(i0.shape[2:]), "hw1": list(i1.shape[2:]), "M_ref": r_ref["M"],
                    "M_trt": r_trt["M"], **c})
    ok = [r for r in res]
    fr = np.array([r["frac_within"] for r in ok])
    print(f"(3) {len(res)} real tile pairs, {'fp16' if fp16 else 'fp32'} engines")
    print(f"    coarse match sets identical in {sum(r['coarse_equal'] for r in res)}/{len(res)} pairs; "
          f"M ref/trt median {int(np.median([r['M_ref'] for r in res]))}/{int(np.median([r['M_trt'] for r in res]))}, "
          f"max {max(r['M_ref'] for r in res)}")
    print(f"    final matches: ref median {int(np.median([r['n_ref'] for r in res]))}, trt median "
          f"{int(np.median([r['n_got'] for r in res]))}; share with a counterpart within 1 px (both ends): "
          f"mean {fr.mean():.4f}, min {fr.min():.4f}")
    print(f"    point difference median-of-medians {np.nanmedian([r['p_med'] for r in res]):.4f} px, worst {np.nanmax([r['p_max'] for r in res]):.3f} px; "
          f"confidence worst {np.nanmax([r['conf_max'] for r in res]):.4f}")
    print(f"    time per pair (sync): torch median {np.median(t_ref) * 1e3:.0f} ms, trt median {np.median(t_trt) * 1e3:.0f} ms")
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    tag = "fp16" if fp16 else "fp32"
    (out / f"{tag}.json").write_text(json.dumps({"weights_sha": sha, "engines": trt_model.describe(), "pairs": res,
                                                 "t_torch_s": t_ref, "t_trt_s": t_trt}, indent=1, default=str))


if __name__ == "__main__":
    main()
