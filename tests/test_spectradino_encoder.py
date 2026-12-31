"""The student as the pipeline's query encoder, and the coarse.encoder config switch."""

from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from geoloc.train.spectradino import encoder as E
from geoloc.train.spectradino import model as M

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load(open(ROOT / "configs/default.yaml"))

pytestmark = pytest.mark.skipif(not (M._hub_local(CFG["features"]["model"]).exists()
                                     and M.teacher_weights_file(CFG["features"]["model"])),
                                reason="DINOv2 weights are not in the torch hub cache")


@pytest.fixture(scope="module")
def merged(tmp_path_factory):
    s = M.SpectraDinoStudent(CFG["features"]["model"], rank=2, alpha=2)
    with torch.no_grad():
        for n, p in s.named_parameters():
            if "lora_" in n:
                p.add_(0.05 * torch.randn_like(p))
    return s, M.merge_and_export(s, tmp_path_factory.mktemp("m") / "student_merged.pt")


def test_encoder_matches_the_student_on_channel_0(merged):
    s, path = merged
    enc = E.SpectraDinoEncoder(path, device="cpu", fp16=False)
    g = np.random.default_rng(0).integers(0, 256, (2, 56, 84), dtype=np.uint8)
    tiles = np.repeat(g[..., None], 3, axis=3)
    out = enc(tiles)
    assert out.shape == (2, 4, 6, 384) and out.dtype == np.float32 and enc.patch_px == 14 and enc.dim == 384
    with torch.no_grad():
        want = s(torch.from_numpy(g).float().div(255).unsqueeze(1))["patches"].numpy()
    assert np.abs(out - want).max() < 1e-3
    tiles2 = tiles.copy()
    tiles2[..., 1:] = 0                                  # channels 1 and 2 are ignored
    assert np.array_equal(enc(tiles2), out)


def test_masked_token_modes_are_refused(merged):
    enc = E.SpectraDinoEncoder(merged[1], device="cpu", fp16=False)
    with pytest.raises(NotImplementedError):
        enc(np.zeros((1, 28, 28, 3), np.uint8), masks=np.zeros((1, 2, 2), bool))


def test_factory_default_is_the_map_encoder_and_switch(merged):
    from geoloc.offline.features import Dinov2Encoder
    cfg = yaml.safe_load(open(ROOT / "configs/default.yaml"))
    assert type(E.make_query_encoder(cfg, fp16=False)) is Dinov2Encoder          # nothing set -> as before
    cfg["coarse"]["encoder"] = {"query": "spectradino", "query_ckpt": None}
    with pytest.raises(ValueError, match="query_ckpt"):
        E.make_query_encoder(cfg)
    cfg["coarse"]["encoder"] = {"query": "spectradino", "query_ckpt": str(merged[1])}
    assert isinstance(E.make_query_encoder(cfg, fp16=False), E.SpectraDinoEncoder)
    cfg["coarse"]["encoder"] = {"query": "nope"}
    with pytest.raises(ValueError, match="unknown"):
        E.make_query_encoder(cfg)


def test_build_query_works_with_the_student(merged):
    """The unchanged query code path (canvases -> encoder -> map PCA -> L2 -> centring) accepts it."""
    from geoloc.coarse.query import encode_canvases
    from geoloc.offline.features import PCA
    enc = E.SpectraDinoEncoder(merged[1], device="cpu", fp16=False)
    rng = np.random.default_rng(1)
    canv = rng.integers(0, 256, (2, 56, 56, 3), dtype=np.uint8)
    canv[..., 1] = canv[..., 0]
    canv[..., 2] = canv[..., 0]
    valid = np.ones((2, 56, 56), bool)
    comps = np.linalg.qr(rng.normal(size=(384, 32)))[0].T.astype(np.float32)
    pca = PCA(np.zeros(384, np.float32), comps, np.ones(32, np.float32), 100)
    for center in ("none", "self"):
        qcfg = {"fill": "pushpull", "min_valid_frac": 0.5, "max_batch": 16, "center": center}
        f, v, _ = encode_canvases(canv, valid, enc, pca, qcfg)
        assert f.shape == (2, 4, 4, 32) and v.all()
        assert np.allclose(np.linalg.norm(f, axis=-1), 1.0, atol=1e-4)
