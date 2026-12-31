"""The query-transform comparison (docs/SUBMISSION_PLAN.md section 18): the registered rule, the build option and the compatibility of the branch's files."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_query_transform_source_needs_provenance_and_names_no_person(tmp_path):
    import hashlib
    bm = load("build_models")
    d = tmp_path / "t"
    d.mkdir()
    np.savez(d / "all.npz", W=np.eye(4, dtype=np.float32), b=np.zeros(4, np.float32), meta=json.dumps({"variant": "v", "step": 6000}))
    with pytest.raises(SystemExit):
        bm.query_transform_source(d)                                                                # no SOURCE.json
    sha = hashlib.sha256((d / "all.npz").read_bytes()).hexdigest()
    (d / "SOURCE.json").write_text(json.dumps({"source_commit": "a128225", "variant": "r8", "seed": 0, "name": "x_r8s0", "sha256": sha, "meta": {"step": 6000},
                                               "source_branch": "some-branch-name", "source": "path"}))
    npz, prov = bm.query_transform_source(d)
    assert npz == d / "all.npz" and prov["source_commit"] == "a128225" and prov["variant"] == "r8" and prov["seed"] == 0 and prov["sha256"] == sha
    assert "some-branch-name" not in json.dumps(prov)                                               # the branch name (may hold initials) never goes into models/
    (d / "SOURCE.json").write_text(json.dumps({"source_commit": "a", "variant": "r8", "seed": 0, "name": "n", "sha256": "0" * 64, "meta": {}}))
    with pytest.raises(SystemExit):
        bm.query_transform_source(d)                                                                # sha mismatch


@pytest.mark.skipif(not (ROOT / "outputs/query_transforms/dinov2/nce_place_384_pan_r8s0/all.npz").is_file(), reason="the branch transforms are not installed")
def test_branch_files_load_unchanged_and_apply_pre_is_their_adapter_formula():
    from geoloc.coarse.qtransform import apply_pre, load_affine
    names = ["nce_place_384_pan_r8s0"] + [f"nce_place_384_pan_l2_{v}_s{k}" for v in ("pneo_gray_S", "mix_gray") for k in range(3)]
    rng = np.random.default_rng(0)
    for n in names:
        W, b, meta = load_affine(ROOT / "outputs/query_transforms/dinov2" / n / "all.npz")
        assert W.shape == (384, 384) and b.shape == (384,) and meta["step"] == 6000
        tok = rng.normal(size=(2, 5, 5, 384)).astype(np.float32)
        valid = rng.random((2, 5, 5)) > 0.3
        got = apply_pre(tok, valid, W, b)
        dW = (W - np.eye(384)).astype(np.float32)                                                    # their Adapter: x' = mu + d + d dW^T + b, d = x - mu, mu = mean of the valid tokens
        for r in range(2):
            mu = tok[r][valid[r]].mean(axis=0)
            d = tok[r] - mu
            ref = mu + d + d @ dW.T + b.astype(np.float32)
            assert np.allclose(got[r], ref, atol=2e-4)
