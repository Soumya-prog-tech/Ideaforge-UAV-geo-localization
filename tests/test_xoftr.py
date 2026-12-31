"""MINIMA-XoFTR (geoloc/verify/xoftr_net.py, matcher minima_xoftr): the vendored network's output shapes, the published
MINIMA checkpoint loading with strict keys, a missing file, and the experiment configs. The planted-shift recovery is
in tests/test_fine.py (parametrised over the matchers)."""

from pathlib import Path

import pytest

from geoloc.eval.benchmark import load_config
from geoloc.verify import matchers as mt

CFG = load_config("configs/default.yaml", dataset="thermal_uav")
VCFG = {**CFG["verify"], "matcher": "minima_xoftr"}
WEIGHTS = Path(mt.MinimaXoftrMatcher.DEFAULTS["weights"])


def test_network_runs_on_random_tiles_and_returns_matches_in_the_image():
    torch = pytest.importorskip("torch")
    from geoloc.verify.xoftr_net import CONFIG, XoFTR
    net = XoFTR(CONFIG).eval()
    torch.manual_seed(0)
    img = torch.rand(1, 1, 96, 128)
    data = {"image0": img, "image1": img.clone()}
    with torch.inference_mode():
        net(data)
    k0, k1, conf = data["mkpts0_f"], data["mkpts1_f"], data["mconf_f"]
    assert k0.shape == k1.shape and k0.shape[1] == 2 and conf.shape == (k0.shape[0],)
    if len(k0):
        assert (k0[:, 0] <= 128).all() and (k0[:, 1] <= 96).all()


def test_the_window_unfold_matches_the_einops_layout():
    torch = pytest.importorskip("torch")
    from geoloc.verify.xoftr_net import _unfold_windows
    feat = torch.arange(2 * 3 * 4 * 4, dtype=torch.float32).view(2, 3, 4, 4)
    u = _unfold_windows(feat, 3, 1)                       # [N, L, W*W, C]
    assert u.shape == (2, 16, 9, 3)
    assert torch.equal(u[1, 5, 4], feat[1, :, 1, 1])     # window centre of location (1, 1) = that pixel, all channels


@pytest.mark.skipif(not WEIGHTS.exists(), reason="MINIMA/minima_xoftr.ckpt not downloaded")
def test_published_checkpoint_loads_with_strict_keys():
    m = mt.make_matcher(VCFG, device="cpu")
    assert m.name == "minima_xoftr" and m.min_conf == 0.0
    assert m.model.coarse_matching.thr == 0.3 and m.model.fine_matching.fine_thr == 0.1


@pytest.mark.skipif(not Path(mt.XoftrMatcher.DEFAULTS["weights"]).exists(), reason="weights/xoftr/ not downloaded")
def test_original_xoftr_weights_load_from_safetensors_and_differ_from_minima():
    orig = mt.make_matcher({**VCFG, "matcher": "xoftr"}, device="cpu")
    assert orig.name == "xoftr"
    if WEIGHTS.exists():
        minima = mt.make_matcher(VCFG, device="cpu")
        w = lambda m: m.model.coarse_matching.final_proj.weight            # noqa: E731
        assert not w(orig).equal(w(minima))


def test_missing_weights_are_reported(tmp_path):
    with pytest.raises(mt.MatcherUnavailable, match="not found"):
        mt.make_matcher({**VCFG, "minima_xoftr": {"weights": str(tmp_path / "missing.ckpt")}}, device="cpu")


FT = Path("weights/xoftr/xoftr_ft_visloc_step4000.ckpt")


@pytest.mark.skipif(not FT.exists(), reason="fine-tuned XoFTR weights not linked into weights/xoftr/ (docs/MATCHERS.md)")
def test_finetuned_xoftr_loads_strictly_and_matches_a_synthetic_pair():
    """verify.xoftr.weights = the fine-tuned checkpoint: strict load, and a textured image against its own shifted copy returns
    matches whose shift is the planted one (+- 2 px)."""
    import hashlib
    import numpy as np
    assert hashlib.sha256(FT.read_bytes()).hexdigest() == "a6e03b1073f419709cf04a4b0c412d09711ff79edba89877808e21f1a2dfbf1f"
    m = mt.make_matcher({**VCFG, "matcher": "xoftr", "xoftr": {"weights": str(FT)}}, device="cpu")
    ref = mt.make_matcher({**VCFG, "matcher": "xoftr"}, device="cpu") if Path(mt.XoftrMatcher.DEFAULTS["weights"]).exists() else None
    if ref is not None:                                                  # fine-tuned != original
        w = lambda x: x.model.coarse_matching.final_proj.weight           # noqa: E731
        assert not w(m).equal(w(ref))
    import cv2
    rng = np.random.default_rng(0)
    base = cv2.GaussianBlur(rng.random((256, 256)).astype(np.float32), (0, 0), 3)
    img = np.clip(255 * (base - base.min()) / (np.ptp(base) + 1e-9), 0, 255).astype(np.uint8)
    q = img[16:208, 16:208]
    t = img[16 + 8:208 + 8, 16 + 8:208 + 8]                               # the same scene shifted by (8, 8) px
    k0, k1, conf = m._match(q, t)
    assert k0.shape == k1.shape and k0.shape[1] == 2 and len(k0) >= 10
    shift = np.median(k0 - k1, axis=0)                                    # q point minus t point: +8 in x and y
    assert np.all(np.abs(shift - 8) < 2.0)
