"""IR-500K loader: index, split, weights, paired geometry, padding fill, crop sizes, context modes."""

from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from geoloc.coarse.query import fill_empty
from geoloc.train.spectradino import data as D
from geoloc.train.spectradino.fake import make_ir500k

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    return make_ir500k(tmp_path_factory.mktemp("ir500k"))


def dcfg(**kw):
    c = yaml.safe_load(open(ROOT / "configs/spectradino_t.yaml"))["data"]
    c.update({"context_px": 112, "num_workers": 0, **kw})
    return c


def test_index_drops_errors_and_orphans(root):
    df = D.build_index(root)
    assert len(df) == 48 and "visdrone_bad" not in set(df.stem) and "orphan_0001" not in set(df.stem)
    assert set(df.source) == set(D.SOURCES) and df.groupby("source").size().eq(8).all()
    assert (df.w == 160).all() and (df.h == 128).all()


def test_source_from_stem_prefix_with_fallback():
    assert D.source_of("LLVIP_000123") == "LLVIP" and D.source_of("dutuav_5") == "DUTUAV"
    assert D.source_of("xyz_1", "weird") == "weird" and D.source_of("xyz_1") == "other"


def test_split_is_deterministic_and_disjoint(root):
    df = D.build_index(root)
    tr, va = D.split_index(df, 0.25, seed=0)
    tr2, va2 = D.split_index(df, 0.25, seed=0)
    assert list(va.stem) == list(va2.stem) and not set(tr.stem) & set(va.stem)
    assert len(tr) + len(va) == len(df) and 3 <= len(va) <= 24
    assert list(D.split_index(df, 0.25, seed=1)[1].stem) != list(va.stem)


def test_sampling_share_follows_weights(root):
    df = D.build_index(root)
    w = D.sampling_weights(df, {"visdrone": 2, "DUTUAV": 2, "AVIID": 2, "LLVIP": 1, "FLIR": 0.5, "MSRS": 0.5})
    t = D.describe_sampling(df, w)
    assert abs(t["share"].sum() - 1) < 1e-9
    assert t.loc["visdrone", "share"] == pytest.approx(2 / 8) and t.loc["FLIR", "share"] == pytest.approx(0.5 / 8)
    print("\n" + t.to_string())


def test_fit_crop_uses_largest_multiple_of_14():
    assert D.fit_crop(160, 128, 224) == (126, 154)
    assert D.fit_crop(640, 512, 434) == (434, 434)
    assert D.fit_crop(640, 512, 336, 196) == (336, 196)
    assert D.fit_crop(100, 512, 336, 196) == (336, 98)      # narrow image: width capped to 98
    assert D.fit_crop(10, 10, 56) == (14, 14)


def test_photometric_off_and_inversion():
    g = np.random.default_rng(0).random((20, 20)).astype(np.float32)
    off = {k: 0.0 for k in ("p_stretch", "p_gamma", "p_contrast", "p_blur", "p_noise")}
    pc = {**dcfg()["photometric"], **off}
    base = D.photometric_ir(g, np.random.default_rng(1), pc)
    assert base.dtype == np.uint8 and np.abs(base.astype(int) - np.rint(g * 255)).max() == 0
    inv = D.photometric_ir(g, np.random.default_rng(1), pc, invert_p=1.0)
    assert np.abs(inv.astype(int) - (255 - base.astype(int))).max() <= 1
    on = D.photometric_ir(g, np.random.default_rng(2), dcfg()["photometric"])
    assert on.shape == g.shape


def grey_of(rgb_chw):
    r = rgb_chw.numpy().astype(np.float32)
    return 0.299 * r[0] + 0.587 * r[1] + 0.114 * r[2]


def test_geometry_is_identical_for_rgb_and_ir(root):
    df = D.build_index(root)
    c = dcfg()
    c["photometric"] = {**c["photometric"], **{k: 0.0 for k in ("p_stretch", "p_gamma", "p_contrast", "p_blur", "p_noise")}}
    ds = D.PairDataset(df, root, c, train=True, seed=3)
    n = 0
    for i in range(0, len(df), 5):
        it = ds[(i, 56, 84)]
        assert it["rgb"].shape == (3, 56, 84) and it["ir"].shape == (1, 56, 84)
        v = it["valid"].numpy()
        if v.sum() < 500:
            continue
        a, b = grey_of(it["rgb"])[v], it["ir"][0].numpy().astype(np.float32)[v]
        assert np.corrcoef(a, b)[0, 1] > 0.95       # IR is a monotone function of the RGB grey
        n += 1
    assert n >= 4


def test_padding_is_filled_not_black_and_masked(root):
    df = D.build_index(root)
    ds = D.PairDataset(df, root, dcfg(scale_range=[0.6, 0.6], min_crop_valid=0.0), train=True, seed=1)
    seen = 0
    for i in range(len(df)):
        it = ds[(i, 112, 112)]
        inv = ~it["valid"].numpy()
        if inv.sum() < 300:
            continue
        seen += 1
        assert it["ir"][0].numpy()[inv].mean() > 20            # pushpull fill, not black
        assert it["patch_valid"].shape == (8, 8)
        assert (~it["patch_valid"]).any() or inv.sum() < 112 * 112 * 0.5
        assert 0 < it["patch_valid"].float().mean() <= 1
    assert seen > 3


def test_padding_fill_is_the_pipelines_function(root):
    df = D.build_index(root)
    ds = D.PairDataset(df, root, dcfg(scale_range=[0.6, 0.6], min_crop_valid=0.0), train=True, seed=1)
    for i in range(len(df)):
        it = ds[(i, 112, 112)]
        v = it["valid"].numpy()
        if (~v).sum() > 500 and v.sum() > 500:
            ir = it["ir"][0].numpy()
            refill = fill_empty(np.repeat(np.where(v, ir, 0)[..., None], 3, 2), v, "pushpull")[..., 0]
            assert np.abs(refill[v].astype(int) - ir[v].astype(int)).max() == 0   # valid pixels untouched
            return
    pytest.fail("no sample with padding")


def test_full_teacher_context_window_and_alignment(root):
    df = D.build_index(root)
    c = dcfg(teacher_context="full", context_px=112)
    c["photometric"] = {**c["photometric"], **{k: 0.0 for k in ("p_stretch", "p_gamma", "p_contrast", "p_blur", "p_noise")}}
    ds = D.PairDataset(df, root, c, train=True, seed=5)
    ok = 0
    for i in range(0, len(df), 3):
        it = ds[(i, 56, 56)]
        assert it["rgb"].shape == (3, 112, 112) and it["ir"].shape == (1, 56, 56)
        oy, ox = (int(x) * 14 for x in it["off"])
        assert 0 <= oy <= 56 and 0 <= ox <= 56
        v = it["valid"].numpy()
        if v.sum() < 300:
            continue
        under = grey_of(it["rgb"])[oy:oy + 56, ox:ox + 56][v]      # teacher window under the crop
        assert np.corrcoef(under, it["ir"][0].numpy().astype(np.float32)[v])[0, 1] > 0.95
        ok += 1
    assert ok >= 4


def test_validation_item_is_a_deterministic_centred_crop(root):
    df = D.build_index(root)
    ds = D.PairDataset(df, root, dcfg(), train=False)
    a, b = ds[(0, 112, 112)], ds[(0, 112, 112)]
    assert torch.equal(a["ir"], b["ir"]) and torch.equal(a["rgb"], b["rgb"])
    assert a["valid"].all() and a["patch_valid"].all()
    assert ds[(0, 224, 224)]["ir"].shape == (1, 126, 154 // 14 * 14)   # smaller image: largest multiple of 14


def test_batch_sampler_sizes(root):
    df = D.build_index(root)
    w = np.ones(len(df))
    s = D.MixedSizeBatchSampler(df, w, 4, [56, 84, 112], nonsquare_p=1.0, seed=0)
    seen = set()
    for _ in range(60):
        b = s.draw()
        assert len({(h, w_) for _, h, w_ in b}) == 1            # one size per batch
        _, h, w_ = b[0]
        assert h % 14 == 0 and w_ % 14 == 0 and h <= 126 and w_ <= 154
        seen.add((h, w_))
    assert len(seen) > 3 and any(h != w_ for h, w_ in seen)
    sq = D.MixedSizeBatchSampler(df, w, 4, [56, 84], nonsquare_p=0.0, seed=0)
    assert all(h == w_ for _ in range(20) for _, h, w_ in [sq.draw()[0]])


def test_batch_sampler_never_draws_weight_zero(root):
    df = D.build_index(root)
    w = D.sampling_weights(df, {"FLIR": 0.0})
    s = D.MixedSizeBatchSampler(df, w, 8, [56], 0.0, seed=1)
    drawn = {df.source[i] for _ in range(40) for i, _, _ in s.draw()}
    assert "FLIR" not in drawn and len(drawn) == 5


def test_collate(root):
    df = D.build_index(root)
    ds = D.PairDataset(df, root, dcfg(), train=True)
    b = D.collate([ds[(i, 56, 70)] for i in range(3)])
    assert b["rgb"].shape == (3, 3, 56, 70) and b["ir"].shape == (3, 1, 56, 70)
    assert b["patch_valid"].shape == (3, 4, 5) and b["valid"].dtype == torch.bool
