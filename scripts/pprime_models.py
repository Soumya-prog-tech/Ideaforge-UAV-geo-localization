#!/usr/bin/env python
"""Assemble the models folder of P'(high) (docs/PPRIME.md): data/models_ncf_gates_t8k, the folder ca49f4 ran with
(configs/datasets/ideaforge_high_ncf_g2.yaml `models:`), as symlinks to checked files.

  python scripts/download_models.py --only gates/base_gate_t8k --only gates/gate2_t8k_synthetic --only query_transform/nce_coral_384_fused
  python scripts/pprime_models.py --midterm /path/to/submission/models        # the mid-term models/ (models.tar.gz, docs/RUNBOOK_X86.md)

Layout (every entry a symlink):
  dinov2_blocks.onnx, xoftr_backbone.onnx, xoftr_coarse.onnx, xoftr_fine.onnx, xoftr.ckpt, torch/, models_manifest.json   <- --midterm
  gate.joblib, gate.json            <- <downloads>/gates/base_gate_t8k/      (byte-identical to the shipped gate)
  gate2.joblib, gate2.json          <- <downloads>/gates/gate2_t8k_synthetic/
  query_transform/all.npz           <- <downloads>/query_transform/nce_coral_384_fused/all.npz   (the fused Tungsten)
Every file is checked against its pinned sha256 first (mid-term: the values of the mid-term models_manifest.json; downloads: the table of
scripts/download_models.py). Nothing is copied or downloaded here. An existing --out is replaced only with --force.
"""

import argparse
import hashlib
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from download_models import FILES  # noqa: E402

MIDTERM = {                                                   # path in the mid-term models/ -> sha256 (its models_manifest.json)
    "dinov2_blocks.onnx": "4d0bf9f9b30207f36d63f7172ac7e8b5b8411b1cb2e653e3e7e5aac6b78344f3",
    "xoftr_backbone.onnx": "3c5a770289166ae53989360b17c4541a31bbc3d68c0031a44112b9ce0b374dbe",
    "xoftr_coarse.onnx": "90da4ef967c0d2c4c58c723a148f6d60d3967ce48f26056e8486053d87dc2100",
    "xoftr_fine.onnx": "be1bc19b7ad05313baaf26e9be1610b06bffe65c608b451e5520ae0fd34822ff",
    "xoftr.ckpt": "a6e03b1073f419709cf04a4b0c412d09711ff79edba89877808e21f1a2dfbf1f",
    "torch/hub/checkpoints/dinov2_vits14_reg4_pretrain.pth": "f433177089a681826f849f194ece3bb48f4d63fb38d32fc837e3dc7a4e5641fb",
}
MIDTERM_LINKS = ["dinov2_blocks.onnx", "xoftr_backbone.onnx", "xoftr_coarse.onnx", "xoftr_fine.onnx", "xoftr.ckpt", "torch",
                 "models_manifest.json"]
DOWNLOADED = {                                                # link in --out -> path under --downloads (a key of download_models.FILES)
    "gate.joblib": "gates/base_gate_t8k/gate.joblib",
    "gate.json": "gates/base_gate_t8k/gate.json",
    "gate2.joblib": "gates/gate2_t8k_synthetic/gate2.joblib",
    "gate2.json": "gates/gate2_t8k_synthetic/gate2.json",
    "query_transform/all.npz": "query_transform/nce_coral_384_fused/all.npz",
}


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def problems(midterm: Path, downloads: Path) -> list[str]:
    """Every missing file or sha256 mismatch of the inputs."""
    out = []
    checks = [(midterm / p, sha, "--midterm") for p, sha in MIDTERM.items()] + \
             [(downloads / p, FILES[p][0], "--downloads") for p in DOWNLOADED.values()]
    for path, sha, where in checks:
        if not path.is_file():
            out.append(f"missing {path} ({where})")
        elif sha256_of(path) != sha:
            out.append(f"sha256 mismatch {path} ({where}): want {sha[:16]}...")
    for p in MIDTERM_LINKS:
        if not (midterm / p).exists():
            out.append(f"missing {midterm / p} (--midterm)")
    return out


def assemble(midterm: Path, downloads: Path, out: Path) -> None:
    """Create `out` with the symlinks of the module doc (absolute targets)."""
    out.mkdir(parents=True)
    (out / "query_transform").mkdir()
    for p in MIDTERM_LINKS:
        (out / p).symlink_to((midterm / p).resolve())
    for link, p in DOWNLOADED.items():
        (out / link).symlink_to((downloads / p).resolve())
    (out / "SOURCE.txt").write_text("P'(high) models folder, made by scripts/pprime_models.py (docs/PPRIME.md)\n"
                                    f"mid-term models: {midterm.resolve()}\ndownloads: {downloads.resolve()}\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--midterm", required=True, help="the mid-term models/ folder (DINOv2 + XoFTR ONNX, xoftr.ckpt, torch/)")
    ap.add_argument("--downloads", default="models", help="the --root of scripts/download_models.py (default: models)")
    ap.add_argument("--out", default="data/models_ncf_gates_t8k", help="the folder to make (default: the one the P' dataset profile reads)")
    ap.add_argument("--force", action="store_true", help="replace an existing --out (only symlinks and SOURCE.txt are removed)")
    a = ap.parse_args(argv)
    midterm, downloads, out = Path(a.midterm).expanduser(), Path(a.downloads).expanduser(), Path(a.out)
    errs = problems(midterm, downloads)
    if errs:
        print("\n".join(errs))
        return 1
    if out.exists() or out.is_symlink():
        if not a.force:
            print(f"{out} exists; pass --force to replace it")
            return 1
        entries = list(out.iterdir()) + (list((out / "query_transform").iterdir()) if (out / "query_transform").is_dir() else [])
        real = [p for p in entries if not p.is_symlink() and p.name not in ("SOURCE.txt", "query_transform")]   # never follows a link
        if real:
            print(f"{out} holds real files ({real[0]}, ...); not removing it")
            return 1
        shutil.rmtree(out)
    assemble(midterm, downloads, out)
    print(f"{out}: {len(MIDTERM_LINKS) + len(DOWNLOADED)} links, every sha256 verified")
    return 0


if __name__ == "__main__":
    sys.exit(main())
