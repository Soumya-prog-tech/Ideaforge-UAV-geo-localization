"""Profile coverage, --report-fallbacks bookkeeping and the dedicated CUDA stream (the GPU part is skipped without CUDA)."""

import importlib.util
from pathlib import Path

import pytest

from geoloc.accel import trt_xoftr as T

ROOT = Path(__file__).resolve().parents[1]


def _bare(strict, collect):
    """An XoftrTrt without engines: only the fallback bookkeeping is exercised."""
    m = T.XoftrTrt.__new__(T.XoftrTrt)
    m.strict, m.collect, m.records, m.fallbacks, m.log, m.max_log = strict, collect, [], {}, None, 5
    return m


def test_default_profile_covers_the_measured_tile_range():
    """Measured over all dev frames of the three datasets (scripts/xoftr_shapes.py): side 104-1024, sequence 182-15488, M bound 182-9108."""
    p = T.DEFAULT_PROFILE
    assert p["hw"][0] <= 104 - 8 and p["hw"][2] >= 1024            # margin below the smallest tile; the verify cap on top
    assert p["seq"][0] <= 182 and p["seq"][2] >= 15488
    assert p["m"][0] == 1 and p["m"][2] >= 1024                    # bigger batches run as chunks
    for lo, opt, hi in p.values():
        assert lo <= opt <= hi


def test_collect_mode_records_every_fallback_instead_of_stopping_at_the_first():
    m = _bare(strict=True, collect=True)
    for shape in [(1, 1, 160, 120), (1, 1, 160, 120), (1, 1, 96, 96)]:
        m._fallback("backbone", "outside the profile", shape)
    m._fallback("coarse", "engine failed")
    table = m.fallback_table()
    assert table[0] == {"part": "backbone", "reason": "outside the profile", "shape": "(1, 1, 160, 120)", "count": 2}
    assert {(r["part"], r["count"]) for r in table} == {("backbone", 2), ("backbone", 1), ("coarse", 1)}
    assert m.fallbacks == {"backbone: outside the profile": 3, "coarse: engine failed": 1}


def test_strict_without_collect_still_stops_at_the_first_fallback():
    m = _bare(strict=True, collect=False)
    with pytest.raises(RuntimeError, match="PyTorch fallback"):
        m._fallback("backbone", "outside the profile", (1, 1, 160, 120))
    assert m.records == []


def test_shape_helpers_of_the_range_script():
    spec = importlib.util.spec_from_file_location("xoftr_shapes", ROOT / "scripts" / "xoftr_shapes.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert callable(mod.frame_shapes) and callable(mod.summarize)
    h, w = T.tensor_hw(1111, 957, 1024 / 1111)
    assert h % 8 == 0 and w % 8 == 0 and max(h, w) <= 1024


# ---- the profile is the limit: nothing outside it can reach an engine ------------------------------------------------

def test_config_profile_equals_the_code_default_and_the_matcher_limits_are_its_hw_range():
    import yaml
    from geoloc.verify.matchers import MinimaXoftrMatcher, XoftrMatcher
    cfg = yaml.safe_load((ROOT / "configs" / "serve" / "r3.yaml").read_text())
    assert T.resolve_profile(cfg["verify"]["xoftr_trt"]["profile"]) == T.resolve_profile(None) == {k: tuple(v) for k, v in T.DEFAULT_PROFILE.items()}
    lo, _, hi = T.resolve_profile(cfg["verify"]["xoftr_trt"]["profile"])["hw"]
    for cls in (MinimaXoftrMatcher, XoftrMatcher):
        assert cls.tile_limits(cfg["verify"]) == (lo, hi) == T.tile_limits(None) == (T.DEFAULT_PROFILE["hw"][0], T.DEFAULT_PROFILE["hw"][2])
    custom = {"xoftr_trt": {"profile": {"hw": [96, 256, 512], "seq": [144, 512, 4096]}}}
    assert XoftrMatcher.tile_limits(custom) == (96, 512)


def test_limits_cannot_be_set_apart_from_the_profile():
    from geoloc.verify.matchers import XoftrMatcher
    with pytest.raises(ValueError, match="not set separately"):
        XoftrMatcher.tile_limits({"xoftr": {"max_side": 1024}})
    with pytest.raises(ValueError, match="not set separately"):
        XoftrMatcher.tile_limits({"xoftr": {"min_side": 64}})


def test_inconsistent_profiles_are_refused():
    bad = [{"hw": [60, 416, 1024]},                      # not a multiple of 8
           {"hw": [64, 416, 1032], "seq": [64, 1024, 16384]},      # seq max below (1032 / 8)^2
           {"hw": [64, 416, 1024], "seq": [128, 1024, 16384]},     # seq min above (64 / 8)^2
           {"m": [2, 512, 2048]},                        # chunks can end on any size
           {"hw": [64, 32, 1024]},                       # opt outside
           {"bogus": [1, 2, 3]}]
    for prof in bad:
        with pytest.raises(ValueError):
            T.resolve_profile(prof)


def test_fit_scale_keeps_every_side_inside_the_profile_for_any_pair_and_changes_nothing_it_already_served():
    import random
    lo, hi = T.tile_limits(None)
    seq_lo, _, seq_hi = T.DEFAULT_PROFILE["seq"]
    rnd, n_none, n_raised, n_down = random.Random(0), 0, 0, 0
    for _ in range(20000):
        q = (rnd.randint(1, 4000), rnd.randint(1, 4000))
        m = (q[0] + rnd.randint(0, 600), q[1] + rnd.randint(0, 600))
        s = T.fit_scale([q, m], lo, hi)
        if s is None:
            n_none += 1
            assert max(*q, *m) / min(*q, *m) > hi / lo * 0.95               # only (close to) 16:1 or worse shapes cannot be fitted
            continue
        for sh in (q, m):
            h, w = T.tensor_hw(sh[0], sh[1], s)
            assert lo <= h <= hi and lo <= w <= hi
            assert seq_lo <= (h // 8) * (w // 8) <= seq_hi
        old = min(1.0, hi / max(*q, *m))                                     # the rule the matcher always had
        if all(lo <= d for sh in (q, m) for d in T.tensor_hw(*sh, old)):
            assert s == old
        n_raised += s > min(1.0, hi / max(*q, *m))
        n_down += s < 1
    assert n_none and n_raised and n_down                                    # the sweep did reach every branch


def test_fit_scale_cases():
    lo, hi = 64, 1024
    assert T.fit_scale([(448, 448), (748, 748)], lo, hi) == 1.0
    assert T.fit_scale([(3000, 2800), (3300, 3100)], lo, hi) == pytest.approx(1024 / 3300)        # downscaled to the cap
    s = T.fit_scale([(40, 40), (340, 340)], lo, hi)                                                # upscaled so the query reaches 64
    assert s > 1 and T.tensor_hw(40, 40, s) == (64, 64)
    assert T.fit_scale([(20, 2000), (270, 2250)], lo, hi) is None                                 # a pair no single scale fits: skipped
    assert T.fit_scale([(100, 1600), (100, 1600)], lo, hi) is not None                            # 16:1 exactly still fits


def test_matcher_skips_unfittable_pairs_and_never_hands_the_network_a_tile_outside_the_limits():
    import numpy as np
    torch = pytest.importorskip("torch")
    from geoloc.verify.matchers import MinimaXoftrMatcher
    seen = []

    def model(data):
        seen.append((tuple(data["image0"].shape[2:]), tuple(data["image1"].shape[2:])))
        data.update(mconf_f=torch.zeros(0), mkpts0_f=torch.zeros(0, 2), mkpts1_f=torch.zeros(0, 2))

    m = MinimaXoftrMatcher.__new__(MinimaXoftrMatcher)
    m.torch, m.device, m.model, m.min_conf = torch, "cpu", model, 0.0
    m.min_side, m.max_side = T.tile_limits(None)
    m.tile_stats = {"calls": 0, "downscaled": 0, "upscaled": 0, "skipped": 0}
    img = lambda h, w: np.zeros((h, w), np.uint8)                                                  # noqa: E731
    m._match(img(448, 448), img(748, 748))
    m._match(img(3000, 2900), img(3300, 3200))                                                     # too big
    m._match(img(30, 30), img(330, 330))                                                           # too small
    pq, pm, c = m._match(img(10, 3000), img(260, 3250))                                            # impossible
    assert len(pq) == len(pm) == len(c) == 0
    assert len(seen) == 3                                                                          # the impossible one never reached the network
    for pair in seen:
        for h, w in pair:
            assert 64 <= h <= 1024 and 64 <= w <= 1024
    assert m.tile_stats == {"calls": 4, "downscaled": 1, "upscaled": 1, "skipped": 1}


def test_fine_chunking_covers_any_number_of_matches():
    torch = pytest.importorskip("torch")
    sizes = []

    def fine(**part):
        sizes.append(part["c0"].shape[0])
        n = part["c0"].shape[0]
        return {"g0": torch.zeros(n, 1), "g1": torch.zeros(n, 1)}

    x = T.XoftrTrt.__new__(T.XoftrTrt)
    x.parts, x.max_m, x.records, x.fallbacks, x.log, x.max_log, x.strict, x.collect = {"fine": fine}, 2048, [], {}, None, 5, True, False
    for M in (1, 2, 2047, 2048, 2049, 4096, 9108, 50000):
        sizes.clear()
        win = tuple(torch.zeros(M, 1) for _ in range(6))
        g0, g1 = x._fine(win)
        assert g0.shape[0] == g1.shape[0] == M
        assert all(1 <= n <= 2048 for n in sizes) and sum(sizes) == M
    assert x.fallbacks == {}


@pytest.fixture
def cuda():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    pytest.importorskip("tensorrt")
    return torch


def test_part_on_its_own_stream_gives_identical_output(cuda, tmp_path):
    """Needs the serve bundle's ONNX (UAVLOC_TEST_ONNX=<folder with xoftr_backbone.onnx>); builds a tiny-profile engine."""
    import os
    folder = os.environ.get("UAVLOC_TEST_ONNX")
    if not folder or not (Path(folder) / "xoftr_backbone.onnx").exists():
        pytest.skip("UAVLOC_TEST_ONNX not set")
    prof = {**T.DEFAULT_PROFILE, "hw": (64, 128, 256)}
    plan = tmp_path / "b.plan"
    T.build_engine(Path(folder) / "xoftr_backbone.onnx", plan, T._profiles(None, "backbone", prof), fp16=False)
    x = {"image": cuda.randn(1, 1, 128, 128, device="cuda")}
    a, b = T.TrtPart(plan)(**x), T.TrtPart(plan, side_stream=False)(**x)
    cuda.cuda.synchronize()
    assert all(bool(cuda.equal(a[k], b[k])) for k in a)


# ---- tf32 switch of the fp32 engines ---------------------------------------------------------------------------

def test_tf32_flag_is_part_of_the_engine_name_only_when_cleared(tmp_path):
    pytest.importorskip("tensorrt")
    pytest.importorskip("torch")
    onnx = tmp_path / "xoftr_backbone.onnx"
    onnx.write_bytes(b"x")
    a = T.serve_key(onnx, "backbone", {}, False)
    assert T.serve_key(onnx, "backbone", {}, False, True) == a                    # the default keeps the existing names
    assert T.serve_key(onnx, "backbone", {}, False, False) != a                  # a no-TF32 engine never reuses a TF32 one


def test_no_tf32_reaches_the_build_child_and_the_matcher(monkeypatch):
    import yaml
    from geoloc.serve import engine
    cfg = yaml.safe_load((ROOT / "configs" / "serve" / "r3.yaml").read_text())
    assert "tf32" not in (cfg["verify"].get("xoftr_trt") or {})                    # shipped: TensorRT's default, until the precision study decides
    import inspect
    assert "--no-tf32" in inspect.getsource(engine.matcher_plans)
    assert "tf32" in inspect.signature(T.wrap).parameters and "tf32" in inspect.signature(T.build_engine).parameters


def test_backbone_engine_is_called_once_per_tile():
    """Regression: the three outputs were taken with three engine calls (c, m, f), tripling the backbone time of every candidate."""
    torch = pytest.importorskip("torch")
    calls = []

    class Part:
        shapes = {"image": [(1, 1, 64, 64), (1, 1, 416, 416), (1, 1, 1024, 1024)]}

        def fits(self, **k):
            return True

        def __call__(self, **k):
            calls.append(k["image"].shape)
            return {"c": torch.zeros(1), "m": torch.ones(1), "f": torch.full((1,), 2.0)}

    x = T.XoftrTrt.__new__(T.XoftrTrt)
    x.parts = {"backbone": Part()}
    c, m, f = x._backbone(torch.zeros(1, 1, 128, 128))
    assert len(calls) == 1 and (float(c), float(m), float(f)) == (0.0, 1.0, 2.0)


def _engine_shapes(shapes, prof):
    """What the matcher feeds the engines for one call of tiles `shapes` ((h, w) each): None when fit_scale skips the pair, else the
    backbone tensor sides and the coarse sequence of each tile (MinimaXoftrMatcher._match: one fit_scale for both tiles, then tensor_hw)."""
    lo, hi = T.tile_limits(prof)
    s = T.fit_scale(shapes, lo, hi)
    if s is None:
        return None
    hw = [T.tensor_hw(h, w, s) for h, w in shapes]
    return s, hw, [(h // 8) * (w // 8) for h, w in hw]


def _inside(shapes_out, prof):
    p = T.resolve_profile(prof)
    _, hw, seq = shapes_out
    return all(p["hw"][0] <= d <= p["hw"][2] for t in hw for d in t) and all(p["seq"][0] <= q <= p["seq"][2] for q in seq)


def test_render_match_pairs_fit_the_engine_profile():
    """Render match (geoloc/verify/render_match.py) matches the photo (h x w) against a rendering padded by `pad` <= max_pad_px on every side.
    The engines built on first run (one dynamic profile per part, DEFAULT_PROFILE) must take those pairs as they take the canvas ones:
    every render-match pair reaches the engines inside the profile (backbone sides, coarse sequences; fine M is chunked), none is skipped."""
    from geoloc.verify.render_match import DEFAULTS
    max_pad = int(DEFAULTS["max_pad_px"])
    # Pokhran / ideaforge_high frames: 320 x 256 -> no resize at all (scale 1); the rendering is at most 448 x 512
    for pad in range(max_pad + 1):
        out = _engine_shapes([(256, 320), (256 + 2 * pad, 320 + 2 * pad)], None)
        assert out is not None and out[0] == 1.0 and _inside(out, None), (pad, out)
    assert _engine_shapes([(256, 320), (448, 512)], None)[2] == [40 * 32, 56 * 64]
    # any frame from 64 to 1024 px a side (aspect up to 4:1), every pad: inside the profile, never skipped
    for h in range(64, 1025, 40):
        for w in range(64, 1025, 40):
            if max(h, w) > 4 * min(h, w):
                continue
            for pad in (0, 1, 7, 33, max_pad):
                out = _engine_shapes([(h, w), (h + 2 * pad, w + 2 * pad)], None)
                assert out is not None and _inside(out, None), (h, w, pad, out)
