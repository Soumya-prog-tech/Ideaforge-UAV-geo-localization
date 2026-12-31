#!/usr/bin/env python
"""A serve models folder that is --base with the query transform Tungsten and / or the XoFTR weights swapped, plus its TensorRT engines built once.

    PYTHONPATH=. python scripts/ops/swap_models_folder.py --base data/models_ncf_gates_t8k --out data/models_clean_w1x \
        --w /SSD/weights/latest_W_clean_329b5ebf/all.npz --xoftr /SSD/weights/xoftr_orthothermal_85e73eb8/best.ckpt \
        [--onnx-dir /SSD/weights/xoftr_orthothermal_85e73eb8/onnx] [--build-engines --experiment experiments/X.yaml]

Layout of --out (a real folder; every file a symlink except SOURCE.txt and engines/):
  everything of --base except query_transform, xoftr*, engines   <- links to --base's entries (gates, DINOv2 ONNX, torch/, manifest)
  query_transform/all.npz                                       <- --w (else --base's query_transform)
  xoftr.ckpt, xoftr_{backbone,coarse,fine}.onnx                 <- --xoftr and its ONNX export (geoloc.accel.trt_xoftr.export_all_onnx, CPU)
                                                                   (else --base's files)
  engines/                                                      <- --base's dinov2_* plans linked (same encoder ONNX = same key); with
                                                                   --build-engines the serve start-up's engine step (geoloc.serve.engine.build_engines
                                                                   on --experiment's resolved config) builds the missing XoFTR plans in $TMPDIR/trt
                                                                   and they are copied here, so every later run finds them prebuilt (GPU, ~2.5 min).
--base and its engines are never written. The checkpoint is loaded with torch.load (a pickle): inspect an unknown file before using it.
"""

import argparse
import hashlib
import os
import shutil
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
SWAPPED = {"query_transform", "xoftr.ckpt", "xoftr_backbone.onnx", "xoftr_coarse.onnx", "xoftr_fine.onnx", "engines", "SOURCE.txt"}


def sha256(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def export_onnx(ckpt: Path, out_dir: Path) -> dict:
    """The three serve ONNX parts of an XoFTR checkpoint (loaded as the matcher loads it: state_dict, strict)."""
    import torch

    from geoloc.accel.trt_xoftr import export_all_onnx
    from geoloc.verify.xoftr_net import CONFIG, XoFTR
    net = XoFTR(CONFIG)
    net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"], strict=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    return {k: Path(v) for k, v in export_all_onnx(net.eval(), out_dir).items()}


def build(a) -> list:
    base, out = a.base.resolve(), a.out
    if out.exists():
        if not a.force:
            raise SystemExit(f"{out} exists (--force replaces it)")
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for e in sorted(base.iterdir()):
        if e.name not in SWAPPED:
            os.symlink(e.resolve(), out / e.name)
    lines = [f"models folder = {base} with swaps (scripts/ops/swap_models_folder.py)"]
    if a.w:
        (out / "query_transform").mkdir()
        os.symlink(a.w.resolve(), out / "query_transform" / "all.npz")
        lines.append(f"query_transform/all.npz -> {a.w.resolve()} sha256 {sha256(a.w)}")
    else:
        os.symlink((base / "query_transform").resolve(), out / "query_transform")
    if a.xoftr:
        os.symlink(a.xoftr.resolve(), out / "xoftr.ckpt")
        lines.append(f"xoftr.ckpt -> {a.xoftr.resolve()} sha256 {sha256(a.xoftr)}")
        for p in export_onnx(a.xoftr, a.onnx_dir or a.xoftr.parent / "onnx").values():
            os.symlink(p.resolve(), out / p.name)
            lines.append(f"{p.name} -> {p.resolve()} sha256 {sha256(p)} (exported from xoftr.ckpt)")
    else:
        for n in ("xoftr.ckpt", "xoftr_backbone.onnx", "xoftr_coarse.onnx", "xoftr_fine.onnx"):
            os.symlink((base / n).resolve(), out / n)
    (out / "engines").mkdir()
    for p in sorted((base / "engines").glob("dinov2_*")):
        os.symlink(p.resolve(), out / "engines" / p.name)
    return lines


def build_engines(models: Path, experiment: Path) -> list:
    """The serve engine step on the experiment's resolved config; plans built in $TMPDIR/trt are copied to models/engines (with their .json)."""
    from bench.core import experiment as X
    from geoloc.serve.engine import build_engines as serve_build
    cfg, _ = X.resolve_config(X.load_experiment(experiment))
    tmp = Path(tempfile.mkdtemp(prefix="swap_models_"))
    os.environ["TMPDIR"] = str(tmp)
    plans = serve_build(cfg, str(models), print)
    lines = []
    for p in [plans["encoder"], *(plans["xoftr"] or {}).values()]:
        if p is None:
            raise SystemExit("an engine is missing (its build failed or timed out): see the log above")
        p = Path(p)
        if p.parent != models / "engines":
            for f in (p, p.with_suffix(".json")):
                if f.is_file():
                    shutil.copyfile(f, models / "engines" / f.name)
            lines.append(f"engines/{p.name} built {experiment.name} sha256 {sha256(models / 'engines' / p.name)}")
        else:
            lines.append(f"engines/{p.name} prebuilt (linked from the base)")
    shutil.rmtree(tmp, ignore_errors=True)
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--w", type=Path)
    ap.add_argument("--xoftr", type=Path)
    ap.add_argument("--onnx-dir", type=Path)
    ap.add_argument("--build-engines", action="store_true")
    ap.add_argument("--experiment", type=Path, help="with --build-engines: whose verify.engine / xoftr_trt settings name the engines")
    ap.add_argument("--engines-only", action="store_true", help="--out exists: only build its missing engines")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    if (a.build_engines or a.engines_only) and not a.experiment:
        raise SystemExit("--build-engines needs --experiment")
    lines = [] if a.engines_only else build(a)
    if a.build_engines or a.engines_only:
        lines += build_engines(a.out, a.experiment)
    with open(a.out / "SOURCE.txt", "a") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
