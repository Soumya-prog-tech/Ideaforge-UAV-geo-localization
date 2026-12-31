"""scripts/make_submission_manifest.py: the manifest names the commit, the hashes of the committed folders and every uncommitted model / preprocess file, and
writes no absolute path."""

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import make_submission_manifest as M  # noqa: E402


def _tree(tmp):
    sub, models, pre = tmp / "submission", tmp / "m" / "models", tmp / "p" / "preprocess"
    (sub / "code").mkdir(parents=True)
    (sub / "image").mkdir()
    (sub / "code" / "config.yaml").write_text("verify:\n  engine: trt_fp32\n")
    (sub / "code" / "run").write_text("#!/bin/sh\n")
    (sub / "image" / "Dockerfile").write_text("FROM x\n")
    (models / "torch/hub/facebookresearch_dinov2_main/dinov2").mkdir(parents=True)
    (models / "torch/hub/facebookresearch_dinov2_main/dinov2/a.py").write_text("a")
    (models / "torch/hub/facebookresearch_dinov2_main/LICENSE").write_text("l")
    (models / "xoftr.ckpt").write_bytes(b"weights")
    (models / "xoftr_fine.onnx").write_bytes(b"onnx")
    (models / "models_manifest.json").write_text("{}")
    (pre / "features").mkdir(parents=True)
    (pre / "features" / "l008m_features.npy").write_bytes(b"npy")
    (pre / "manifest.json").write_text("{}")
    return sub, models, pre


def test_manifest_lists_every_uncommitted_file_with_hash_and_origin(tmp_path):
    sub, models, pre = _tree(tmp_path)
    assert M.main(["--submission", str(sub), "--models", str(models), "--preprocess", f"dev={pre}", "--git-hash", "abc123"]) == 0
    md = (sub / "MANIFEST.md").read_text()
    assert "commit `abc123`" in md and "engine: trt_fp32" in md
    assert hashlib.sha256(b"weights").hexdigest() in md and "models/xoftr.ckpt" in md and "licence" in md
    assert "models/xoftr_fine.onnx" in md and "preprocess[dev]/features/l008m_features.npy" in md
    assert "2 files" in md and "facebookresearch_dinov2_main/` |" in md           # the hub code is one group row
    assert "NOT KNOWN" not in md
    assert str(tmp_path) not in md                                                # no absolute path
    assert (sub / "models_manifest.json").exists()


def test_unknown_file_is_flagged_not_silently_described(tmp_path):
    sub, models, pre = _tree(tmp_path)
    (models / "surprise.bin").write_bytes(b"?")
    M.main(["--submission", str(sub), "--models", str(models), "--git-hash", "x"])
    assert "NOT KNOWN" in (sub / "MANIFEST.md").read_text()
