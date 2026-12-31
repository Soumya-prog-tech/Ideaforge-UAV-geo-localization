#!/usr/bin/env python
"""Rebuild the mid-term models folder that scripts/pprime_models.py --midterm reads, without the mid-term models.tar.gz (docs/PPRIME.md).

    python scripts/pprime_midterm_models.py --list                   # what would be downloaded / made; nothing is written
    python scripts/pprime_midterm_models.py [--out data/pprime_midterm]
    python scripts/pprime_models.py --midterm data/pprime_midterm      # then, as before

What it makes (CPU only, about a minute plus the downloads):
  xoftr.ckpt                       <- MAOW-ir/xoftr-ft-visloc-synthetic @ XOFTR_REVISION, xoftr_ft_visloc_step4000.ckpt (private; Hugging Face login)
  torch/hub/checkpoints/dinov2_vits14_reg4_pretrain.pth   <- torch.hub (dl.fbaipublicfiles.com, public)
  torch/hub/facebookresearch_dinov2_main/                  <- torch.hub (github.com/facebookresearch/dinov2, the model code)
  dinov2_blocks.onnx, xoftr_backbone.onnx, xoftr_coarse.onnx, xoftr_fine.onnx   <- exported here from the two weight files
                                   (geoloc.accel.trt_dinov2 / trt_xoftr.export_onnx, the code that made the mid-term files)
  models_manifest.json             sha256 and bytes of every file above
Every file must match the mid-term sha256 (pprime_models.MIDTERM): the exports were checked byte-identical to the mid-term ONNX with this
repo's pinned torch (uv.lock). A mismatch stops the script and names the file (the folder is left for inspection, never used silently).
Private: derived from organiser imagery, team use only, do not redistribute.
"""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pprime_models import MIDTERM, sha256_of  # noqa: E402

XOFTR_REPO, XOFTR_REVISION, XOFTR_FILE = "MAOW-ir/xoftr-ft-visloc-synthetic", "17ac9226b21a3198165f9385261a18653eb76657", \
    "xoftr_ft_visloc_step4000.ckpt"
DINO_PTH = "torch/hub/checkpoints/dinov2_vits14_reg4_pretrain.pth"
DINO_URL = "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_reg4_pretrain.pth"
ONNX = ["dinov2_blocks.onnx", "xoftr_backbone.onnx", "xoftr_coarse.onnx", "xoftr_fine.onnx"]


def plan() -> list[tuple[str, str, str]]:
    """(file in the folder, where it comes from, sha256 it must have)."""
    return [("xoftr.ckpt", f"{XOFTR_REPO} @ {XOFTR_REVISION[:7]}: {XOFTR_FILE} (download, private)", MIDTERM["xoftr.ckpt"]),
            (DINO_PTH, f"torch.hub: {DINO_URL} (download, public)", MIDTERM[DINO_PTH]),
            ("torch/hub/facebookresearch_dinov2_main/", "torch.hub: github.com/facebookresearch/dinov2 main (download, public, code)", "-"),
            *[(f, "exported here from the weights above (CPU)", MIDTERM[f]) for f in ONNX],
            ("models_manifest.json", "written here", "-")]


def fail(msg: str) -> int:
    print(f"ERROR: {msg}", file=sys.stderr)
    return 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/pprime_midterm", help="the folder to make (default: data/pprime_midterm)")
    ap.add_argument("--list", action="store_true", help="only print what would be downloaded / made")
    ap.add_argument("--force", action="store_true", help="replace an existing --out")
    a = ap.parse_args(argv)
    out = Path(a.out)
    for f, src, sha in plan():
        print(f"  {f:<58} {src}  sha256 {sha[:16]}{'...' if len(sha) > 1 else ''}")
    if a.list:
        return 0
    if out.exists():
        if not a.force:
            return fail(f"{out} exists; pass --force to replace it")
        shutil.rmtree(out)
    (out / "torch/hub").mkdir(parents=True)

    from huggingface_hub import (
        hf_hub_download,  # the stored `hf auth login` token; never printed
    )
    shutil.copyfile(hf_hub_download(XOFTR_REPO, XOFTR_FILE, revision=XOFTR_REVISION), out / "xoftr.ckpt")
    if sha256_of(out / "xoftr.ckpt") != MIDTERM["xoftr.ckpt"]:
        return fail("xoftr.ckpt: sha256 differs from the mid-term file")

    os.environ["TORCH_HOME"] = str((out / "torch").resolve())         # the hub code and weights land in the folder, where the serve reads them
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")                # exports run on the CPU (the same files as on a GPU machine)
    import torch
    torch.hub.set_dir(str((out / "torch/hub").resolve()))
    torch.hub.load("facebookresearch/dinov2", "dinov2_vits14_reg", trust_repo=True)
    for junk in (out / "torch/hub").glob("*.zip"):
        junk.unlink()
    if sha256_of(out / DINO_PTH) != MIDTERM[DINO_PTH]:
        return fail(f"{DINO_PTH}: sha256 differs from the mid-term file")

    import yaml

    from geoloc.accel import trt_dinov2, trt_xoftr
    from geoloc.verify.matchers import XoftrMatcher
    mcfg = yaml.safe_load((REPO / "configs/default.yaml").read_text())["features"]["model"]
    trt_dinov2.export_onnx(mcfg, out / "dinov2_blocks.onnx")
    net = XoftrMatcher({"matcher": "xoftr", "xoftr": {"weights": str(out / "xoftr.ckpt")}}, device="cpu").model
    trt_xoftr.export_all_onnx(net, out)
    bad = [f for f in ONNX if sha256_of(out / f) != MIDTERM[f]]
    if bad:
        return fail(f"{', '.join(bad)}: the export differs from the mid-term ONNX (torch {torch.__version__}; the files were checked with the "
                    f"repo's pinned torch: run inside `uv run`); {out} is left for inspection")

    man = {f: {"sha256": sha256_of(out / f), "bytes": (out / f).stat().st_size} for f in ["xoftr.ckpt", DINO_PTH, *ONNX]}
    (out / "models_manifest.json").write_text(json.dumps(man, indent=1, sort_keys=True) + "\n")
    (out / "SOURCE.txt").write_text(f"made by scripts/pprime_midterm_models.py: {XOFTR_REPO} @ {XOFTR_REVISION}, torch.hub dinov2_vits14_reg, "
                                    "ONNX exported here; every file matches the mid-term sha256. Private: team use only.\n")
    print(f"{out}: {len(man)} files, every sha256 equal to the mid-term models; next: python scripts/pprime_models.py --midterm {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
