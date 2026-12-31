"""Assemble submission/models/ (what code/run reads from /data/models) and scan it (submission plan, stage S3).

    .venv/bin/python scripts/build_models.py --gate submission/models_in/gate.joblib [--timing-cache F] [--out submission/models]
    .venv/bin/python scripts/build_models.py --gate /tmp/gate_dev.joblib --smoke          # laptop tests only -> submission/models_smoke

Layout written (every name is what geoloc.serve.server reads):
  dinov2_blocks.onnx          transformer blocks of DINOv2 ViT-S/14 +4 registers (TensorRT builds its engine from it at start-up)
  torch/hub/facebookresearch_dinov2_main/   the model code (no notebooks / git data)         TORCH_HOME=/data/models/torch
  torch/hub/checkpoints/dinov2_vits14_reg4_pretrain.pth                                       the encoder weights (fp32)
  xoftr.ckpt                  the fine matcher (PyTorch: the data-dependent steps and the fallback)
  xoftr_{backbone,coarse,fine}.onnx   the three static parts of XoFTR, exported from xoftr.ckpt (geoloc.accel.trt_xoftr); TensorRT builds an engine
                              from each at start-up (derived from the fine-tuned weights: the same licence question as xoftr.ckpt)
  trt_timing_xoftr.cache      optional: timing cache of the XoFTR engine builds on the target device (--xoftr-timing-cache)
  query_transform/all.npz     the fitted query transform Tungsten (nce_place_384, all areas; --query-transform DIR ships another, with query_transform/provenance.json)
  gate.joblib + gate.json     the confidence gate. build_submission.gate_problems() must pass: fitted on Thermal-UAV with the image's
                              scikit-learn. A gate that fails is refused; --smoke accepts any gate but writes to models_smoke/ only.
  trt_timing.cache            optional: TensorRT timing cache from scripts/trt_determinism.py (same device + TensorRT as the target)
  models_manifest.json        sha256 and size of every file
The result is scanned with the deny-list (build_submission check); a hit makes this script fail.
"""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_submission as BS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HUB = Path.home() / ".cache/torch/hub"
SOURCES = {
    "dinov2_blocks.onnx": ROOT / "outputs/engines/dinov2_dinov2_vits14_reg.onnx",
    "torch/hub/checkpoints/dinov2_vits14_reg4_pretrain.pth": HUB / "checkpoints/dinov2_vits14_reg4_pretrain.pth",
    "xoftr.ckpt": ROOT / "weights/xoftr/xoftr_ft_visloc_step4000.ckpt",
    "query_transform/all.npz": ROOT / "outputs/query_transforms/dinov2/nce_place_384/all.npz",
}
HUB_CODE = HUB / "facebookresearch_dinov2_main"
SKIP_DIRS = {".git", ".github", "notebooks", "__pycache__", ".ipynb_checkpoints", "docs", "assets"}
SKIP_FILES = {"CODE_OF_CONDUCT.md", "CONTRIBUTING.md", "MODEL_CARD.md"}      # upstream housekeeping with contact addresses; LICENSE is kept


def query_transform_source(directory) -> tuple[Path, dict]:
    """(all.npz, provenance) of a fitted query transform folder (outputs/query_transforms/dinov2/<name>/): the folder needs all.npz and SOURCE.json (where it came from:
    source commit, variant, seed, meta). The provenance that goes into models/ names no person and no branch: the source commit, the variant, the seed, the npz meta, its sha256."""
    d = Path(directory)
    npz, src = d / "all.npz", d / "SOURCE.json"
    if not npz.is_file() or not src.is_file():
        raise SystemExit(f"{d}: needs all.npz and SOURCE.json (the provenance of the transform)")
    s = json.loads(src.read_text())
    sha = hashlib.sha256(npz.read_bytes()).hexdigest()
    if s.get("sha256") != sha:
        raise SystemExit(f"{d}: all.npz does not match the sha256 in SOURCE.json")
    return npz, {"what": "coarse query transform Tungsten (384 x 384) + b, acts on the raw DINOv2 tokens before the map PCA", "source_commit": s["source_commit"],
                 "variant": s["variant"], "seed": s["seed"], "name": s["name"], "meta": s["meta"], "sha256": sha}


def copy_hub_code(dst: Path) -> None:
    for f in sorted(HUB_CODE.rglob("*")):
        rel = f.relative_to(HUB_CODE)
        if f.is_file() and f.name not in SKIP_FILES and not (set(rel.parts) & SKIP_DIRS) and f.suffix in (".py", ".yaml", ".yml", ".txt", ".md", ".json", ".cfg", ".toml", ""):
            (dst / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, dst / rel)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gate", required=True)
    ap.add_argument("--timing-cache")
    ap.add_argument("--xoftr-timing-cache")
    ap.add_argument("--query-transform", help="folder with all.npz + SOURCE.json to ship as query_transform/ instead of outputs/query_transforms/dinov2/nce_place_384 (provenance goes to query_transform/provenance.json)")
    ap.add_argument("--no-xoftr-onnx", action="store_true", help="do not export the XoFTR parts (the matcher then runs in PyTorch)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--smoke", action="store_true", help="accept a gate that would not ship; the output is models_smoke/ (never models/)")
    a = ap.parse_args(argv)
    gate = Path(a.gate)
    problems = BS.gate_problems(gate)
    if problems and not a.smoke:
        print("\n".join(problems), file=sys.stderr)
        print("REFUSED: this gate may not be packaged (fit it with scripts/fit_serve_gate.py in the image's environment)", file=sys.stderr)
        return 1
    out = Path(a.out or ("submission/models_smoke" if a.smoke else "submission/models"))
    if a.smoke and out.name == "models":
        print("REFUSED: --smoke never writes to a folder called models", file=sys.stderr)
        return 1
    if out.exists():
        shutil.rmtree(out)
    sources, qt_prov = dict(SOURCES), None
    if a.query_transform:
        sources["query_transform/all.npz"], qt_prov = query_transform_source(a.query_transform)
    for rel, src in sources.items():
        if not src.is_file():
            print(f"missing source {src}", file=sys.stderr)
            return 1
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, out / rel)
    if qt_prov:
        (out / "query_transform/provenance.json").write_text(json.dumps(qt_prov, indent=1, sort_keys=True) + "\n")
    copy_hub_code(out / "torch/hub/facebookresearch_dinov2_main")
    if not a.no_xoftr_onnx:
        from geoloc.accel import trt_xoftr
        from geoloc.verify.matchers import XoftrMatcher
        net = XoftrMatcher({"matcher": "xoftr", "xoftr": {"weights": str(out / "xoftr.ckpt")}}, device="cpu").model
        trt_xoftr.export_all_onnx(net, out)
    shutil.copyfile(gate, out / "gate.joblib")
    shutil.copyfile(gate.with_suffix(".json"), out / "gate.json")
    if a.smoke:
        (out / "TEST_ONLY_GATE.txt").write_text("The gate in this folder is a TEST-ONLY gate (gate.json: purpose smoke_only). It is not the shipped gate: it was fitted before the final\n"
                                                "serve settings (TensorRT XoFTR, early exit) existed. Use it to test the image, the harness and the device; never freeze it.\n")
    if a.timing_cache:
        shutil.copyfile(a.timing_cache, out / "trt_timing.cache")
    if a.xoftr_timing_cache:
        shutil.copyfile(a.xoftr_timing_cache, out / "trt_timing_xoftr.cache")
    files = {str(f.relative_to(out)): {"sha256": hashlib.sha256(f.read_bytes()).hexdigest(), "bytes": f.stat().st_size}
             for f in sorted(out.rglob("*")) if f.is_file()}
    (out / "models_manifest.json").write_text(json.dumps(files, indent=1))
    hits = BS.check([str(out)] if not a.smoke else [str(out)]) if not a.smoke else [h for h in BS.check([str(out)]) if "GATE REFUSED" not in h]
    total = sum(v["bytes"] for v in files.values())
    print(f"wrote {out}: {len(files)} files, {total / 1e6:.1f} MB; scan: {len(hits)} hit(s)")
    for h in hits:
        print("  HIT", h)
    return 1 if hits else 0


if __name__ == "__main__":
    raise SystemExit(main())
