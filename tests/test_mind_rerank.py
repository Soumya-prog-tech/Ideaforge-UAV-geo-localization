"""MIND as the re-rank descriptor (coarse.rerank.descriptor: mind) and the high-altitude NMS hook (coarse.high_alt_nms), CPU only.

The reference is Vendetta675's scripts/local_t8k/mind/mind_desc.py (origin/nano-t8k-best 1c0a69d, kept unchanged): geoloc.coarse.mind must
give its per-image `mind` and its `mind_batch`, and the batched serve scoring (cfog_rerank.mind_scores) must give the per-candidate scores
(one window, one canvas at a time through the reference `mind`)."""

import copy
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from geoloc.coarse import cfog_rerank as C
from geoloc.coarse.mind import mind, mind_batch
from geoloc.coarse.search import CoarseResult, high_alt_nms

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def ref():
    spec = importlib.util.spec_from_file_location("mind_desc", ROOT / "scripts/local_t8k/mind/mind_desc.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.DEV = "cpu"
    return m


def _images(rng, b=5, h=37, w=41, dtype=np.uint8):
    base = cv2.GaussianBlur(rng.uniform(0, 255, (b, h, w)).astype(np.float32).transpose(1, 2, 0), (0, 0), 1.5).transpose(2, 0, 1)
    img = base.astype(dtype) if dtype == np.uint8 else base
    val = np.ones((b, h, w), bool)
    val[0, :6] = False                                                   # a missing strip
    val[1, 10:20, 5:15] = False                                          # a hole
    val[2] = False                                                       # nothing valid
    return img, val


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
@pytest.mark.parametrize("radius,sigma", [(1, 1.0), (2, 1.5)])
def test_mind_matches_the_reference(ref, dtype, radius, sigma):
    img, val = _images(np.random.default_rng(1), dtype=dtype)
    D, O = mind_batch(img, val, radius, sigma, device="cpu")
    for i in range(len(img)):
        rd, ro = ref.mind(img[i], val[i], radius, sigma)                 # the per-candidate version
        np.testing.assert_array_equal(O[i], ro)
        np.testing.assert_allclose(D[i], rd, atol=1e-6)
        d1, o1 = mind(img[i], val[i], radius, sigma, device="cpu")
        np.testing.assert_array_equal(d1, D[i])
        np.testing.assert_array_equal(o1, O[i])
    scaled = img.astype(np.float32) / (255.0 if dtype == np.uint8 else 1.0)
    RD, RO = ref.mind_batch(scaled, val, radius, sigma, device="cpu")    # their batched version takes images already in [0, 1]
    np.testing.assert_allclose(D, RD.numpy(), atol=1e-6)
    np.testing.assert_array_equal(O, RO.numpy())
    assert D.shape == (len(img), 8) + img.shape[1:] and not D[2].any() and not O[2].any()


class GrayMap:
    """A gray map at 1 m/px with the PreparedMap.read interface (UTM: x = column, y = SIZE - row)."""

    def __init__(self, rng, size=420):
        a = cv2.GaussianBlur(rng.uniform(0, 255, (size, size)).astype(np.float32), (0, 0), 2.0)
        self.data, self.valid, self.size = a.astype(np.uint8), np.ones((size, size), bool), size
        self.valid[:, :60] = False                                        # the map ends on the west

    def read(self, bounds, gsd_m, resampling="average"):
        assert gsd_m == 1.0
        left, bottom, right, top = bounds
        w, h = round(right - left), round(top - bottom)
        c0, r0 = int(round(left)), int(round(self.size - top))
        data, valid = np.zeros((1, h, w), np.uint8), np.zeros((h, w), bool)
        rs, cs = slice(max(r0, 0), min(r0 + h, self.size)), slice(max(c0, 0), min(c0 + w, self.size))
        if rs.stop > rs.start and cs.stop > cs.start:
            data[0, rs.start - r0:rs.stop - r0, cs.start - c0:cs.stop - c0] = self.data[rs, cs]
            valid[rs.start - r0:rs.stop - r0, cs.start - c0:cs.stop - c0] = self.valid[rs, cs]
        return SimpleNamespace(data=data, valid=valid)


def _query(rng, gm, n=10, cell=4.0, d=4):
    """Canvases cut from the map around (200, 200) at offsets -10, -5, 0, 5, 10 deg (only the middle one is right), plus noise."""
    S = n * 14
    offs = np.array([-10.0, -5.0, 0.0, 5.0, 10.0])
    crop = gm.data[gm.size - 200 - 20:gm.size - 200 + 20, 180:220].astype(np.float32)
    canv, valid = [], []
    for o in offs:
        rot = cv2.warpAffine(crop, cv2.getRotationMatrix2D((19.5, 19.5), o, 1.0), (40, 40))
        g = cv2.resize(rot, (S, S), interpolation=cv2.INTER_LINEAR) + rng.normal(0, 3, (S, S))
        canv.append(np.repeat(np.clip(g, 0, 255).astype(np.uint8)[..., None], 3, axis=2))
        v = np.ones((S, S), bool)
        v[:8] = False
        valid.append(v)
    return SimpleNamespace(n=n, cell_m=cell, canvases=np.stack(canv), valid_px=np.stack(valid), polarity=np.zeros(len(offs), int),
                           offsets_deg=offs)


def test_batched_scores_equal_the_per_candidate_scores(ref):
    rng = np.random.default_rng(2)
    gm = GrayMap(rng)
    q = _query(rng, gm)
    s = C.settings({"nms": {"top_k": 10}, "cfog": {"enabled": True, "gsd_div": [4], "fuse_div": 4},
                    "rerank": {"descriptor": "mind"}})
    pool = [{"e": e, "n": n, "rotation_deg": r} for e, n, r in
            [(200.0, 200.0, 0.0), (204.0, 197.0, 5.0), (300.0, 120.0, -10.0), (30.0, 200.0, 10.0), (-100.0, 200.0, 0.0), (150.0, 330.0, -5.0)]]
    got = C.mind_scores(gm, pool, q, s, 4, device="cpu")
    want = []
    for p in pool:                                                        # per candidate, through the reference descriptor
        mg, mv = C.map_inputs(gm, [p], q, 4, s)
        md, mo = ref.mind(mg[0], mv[0], 1, 1.0)
        if not mo.any():
            want.append(np.nan)
            continue
        use = C.rotation_set(q, p["rotation_deg"], s)
        qs = [ref.mind(*[a[0] for a in C.query_inputs(q, [ci], 4)], 1, 1.0) for ci in use]
        want.append(C.best_score(np.stack([a for a, _ in qs]), np.stack([b for _, b in qs]), md, mo, "cpu"))
    np.testing.assert_allclose(got, want, atol=1e-5, equal_nan=True)
    assert np.isfinite(got[:3]).all() and np.isnan(got[3:5]).all()       # 3: less than half over valid map; 4: no map
    assert min(got[0], got[1]) > got[2] + 0.1                             # the true place (1 is within the +-1 cell shift) beats a wrong one


def test_batched_cfog_scores_equal_the_per_candidate_reference():
    """score_pool's CFOG (batched descriptors + batched FFT search) = candidate_score (one window, one correlate call at a time)."""
    rng = np.random.default_rng(2)
    gm = GrayMap(rng)
    q = _query(rng, gm)
    s = C.settings({"nms": {"top_k": 10}, "cfog": {"enabled": True, "gsd_div": [4], "fuse_div": 4}})
    pool = [{"e": e, "n": n, "rotation_deg": r} for e, n, r in
            [(200.0, 200.0, 0.0), (204.0, 197.0, 5.0), (300.0, 120.0, -10.0), (30.0, 200.0, 10.0), (-100.0, 200.0, 0.0), (150.0, 330.0, -5.0)]]
    got = C.score_pool(gm, pool, q, s, device="cpu")["cfog"][4]
    want = [C.candidate_score(gm, p, q, s, 4, {}, "cpu") for p in pool]
    np.testing.assert_allclose(got, want, atol=1e-5, equal_nan=True)
    assert np.isfinite(got[:3]).all() and np.isnan(got[3:5]).all()       # 3: less than half over valid map; 4: no map
    assert min(got[0], got[1]) > got[2]                                   # the true place beats a wrong one


def test_three_way_reads_each_map_window_once():
    """cfog+mind: one map read per candidate and divisor (it used to be two), and the same scores as each descriptor alone."""
    rng = np.random.default_rng(4)
    gm = GrayMap(rng)
    calls = []
    read = gm.read
    gm.read = lambda *a, **k: calls.append(a[0]) or read(*a, **k)
    q = _query(rng, gm)
    pool = [{"e": e, "n": n, "rotation_deg": r} for e, n, r in [(200.0, 200.0, 0.0), (300.0, 120.0, -10.0), (150.0, 330.0, -5.0)]]
    base = {"nms": {"top_k": 10}, "cfog": {"enabled": True, "gsd_div": [4], "fuse_div": 4}}
    both = C.score_pool(gm, pool, q, C.settings({**base, "rerank": {"descriptor": "cfog+mind"}}), device="cpu")
    assert len(calls) == len(pool)
    alone = {k: C.score_pool(gm, pool, q, C.settings({**base, "rerank": {"descriptor": k}}), device="cpu")[k][4] for k in ("cfog", "mind")}
    for k in ("cfog", "mind"):
        np.testing.assert_array_equal(both[k][4], alone[k])


def _small_stacks(seed=7, nc=4, H=14, h=10):
    """Window descriptors (K = 3, the last one without map) and query canvases (Nq = 2) with holes; 0 outside the masks."""
    rng = np.random.default_rng(seed)
    Wd = rng.uniform(0, 1, (3, nc, H, H)).astype(np.float32) + np.array([0.0, 0.5, 2.0], np.float32)[:, None, None, None]
    Wo = np.ones((3, H, H), bool)
    Wo[0, :, :3] = False                                                  # a map border
    Wo[1, 5:8, 5:9] = False                                               # a hole
    Wo[2] = False                                                         # no map
    Qd = rng.uniform(0, 1, (2, nc, h, h)).astype(np.float32)
    Qo = np.ones((2, h, h), bool)
    Qo[1, :2] = False
    Qd[1, :, :2] = 0.0
    return Wd * Wo[:, None], Wo, Qd, Qo, [[0, 1], [1], [0]]


def _zncc_brute(Q, O, Wd, Wo):
    """The best ZNCC of the canvases Q / O over one window, one placement at a time (numpy, float64)."""
    best = -np.inf
    h, w = Q.shape[2:]
    for r in range(len(Q)):
        for y in range(Wd.shape[1] - h + 1):
            for x in range(Wd.shape[2] - w + 1):
                m = O[r] & Wo[y:y + h, x:x + w]
                n = int(m.sum())
                if n == 0 or n <= 0.5 * O[r].sum():
                    continue
                qv = Q[r][:, m].astype(float)
                wv = Wd[:, y:y + h, x:x + w][:, m].astype(float)
                qc, wc = qv - qv.mean(axis=1, keepdims=True), wv - wv.mean(axis=1, keepdims=True)
                den = np.sqrt((qc ** 2).sum() * (wc ** 2).sum())
                if den <= C.ZNCC_MIN_VAR * n:
                    continue
                best = max(best, float((qc * wc).sum() / den))
    return best if np.isfinite(best) else np.nan


def test_pool_best_scores_cos_and_zncc_equal_the_one_placement_at_a_time_scores():
    Wd, Wo, Qd, Qo, uses = _small_stacks()
    cos = C.pool_best_scores(Wd, Wo, Qd, Qo, uses, "cpu", "cos")
    want = [C.best_score(Qd[u], Qo[u], Wd[b], Wo[b], "cpu") if Wo[b].any() else np.nan for b, u in enumerate(uses)]
    np.testing.assert_allclose(cos, want, atol=1e-5, equal_nan=True)
    z = C.pool_best_scores(Wd, Wo, Qd, Qo, uses, "cpu", "zncc")
    want = [_zncc_brute(Qd[u], Qo[u], Wd[b], Wo[b]) if Wo[b].any() else np.nan for b, u in enumerate(uses)]
    np.testing.assert_allclose(z, want, atol=1e-4, equal_nan=True)
    assert np.isnan(z[2]) and (np.abs(z[:2]) <= 1 + 1e-5).all()
    with pytest.raises(ValueError):
        C.pool_best_scores(Wd, Wo, Qd, Qo, uses, "cpu", "ncc")


def test_zncc_ignores_a_window_offset_that_moves_the_mean_cosine():
    """The baseline problem: adding the same vector to every valid window pixel shifts the mean cosine, not the ZNCC."""
    Wd, Wo, Qd, Qo, uses = _small_stacks()
    lifted = (Wd + np.float32(0.7)) * Wo[:, None]
    for score, moved in (("zncc", False), ("cos", True)):
        a = C.pool_best_scores(Wd, Wo, Qd, Qo, uses, "cpu", score)[:2]
        b = C.pool_best_scores(lifted, Wo, Qd, Qo, uses, "cpu", score)[:2]
        assert (np.abs(a - b).max() > 0.05) == moved, (score, a, b)


def test_input_scale_and_score_settings_and_their_effect():
    rng = np.random.default_rng(2)
    gm = GrayMap(rng)
    q = _query(rng, gm)
    pool = [{"e": e, "n": n, "rotation_deg": r} for e, n, r in [(200.0, 200.0, 0.0), (300.0, 120.0, -10.0), (150.0, 330.0, -5.0)]]
    base = {"nms": {"top_k": 10}, "cfog": {"enabled": True, "gsd_div": [4], "fuse_div": 4}}
    old = C.settings({**base, "rerank": {"descriptor": "cfog+mind"}})
    assert old["input_scale"] == "legacy" and old["score"] == "cos" and C.query_scale(old) == 1.0
    unit = C.settings({**base, "rerank": {"descriptor": "cfog+mind", "input_scale": "unit"}})
    assert C.query_scale(unit) == 255.0
    g1, _ = C.query_inputs(q, [2], 4)
    g255, _ = C.query_inputs(q, [2], 4, 255.0)
    np.testing.assert_allclose(g255, g1 / 255.0, rtol=1e-6)
    a = C.score_pool(gm, pool, q, old, device="cpu")
    b = C.score_pool(gm, pool, q, unit, device="cpu")
    assert np.abs(a["cfog"][4] - b["cfog"][4]).max() > 1e-3                 # CFOG's eps now means the same on both sides
    np.testing.assert_allclose(a["mind"][4], b["mind"][4], atol=1e-4)       # MIND is a ratio: the scale hardly matters
    z = C.score_pool(gm, pool, q, C.settings({**base, "rerank": {"descriptor": "cfog+mind", "input_scale": "unit", "score": "zncc"}}),
                     device="cpu")
    for k in ("cfog", "mind"):
        assert np.isfinite(z[k][4]).all() and z[k][4][0] > z[k][4][1:].max()     # the true place still wins
    for bad in ({"input_scale": "raw"}, {"score": "ncc"}):
        with pytest.raises(ValueError):
            C.settings({**base, "rerank": bad})


def ccfg(**rerank):
    c = {"nms": {"top_k": 10}, "spread_top_n": 5, "cfog": {"enabled": True, "k": 50, "gsd_div": [2], "fuse_div": 2, "alpha": 2.0}}
    if rerank:
        c["rerank"] = rerank
    return c


def test_settings():
    s = C.settings(ccfg())
    assert s["descriptor"] == "cfog" and s["alpha"] == 2.0
    s = C.settings(ccfg(descriptor="mind"))
    assert s["descriptor"] == "mind" and s["alpha"] == 3.0 and s["alpha_cfog"] == 2.0 and s["mind"] == {"alpha": 3.0, "radius": 1, "sigma": 1.0}
    assert C.settings(ccfg(descriptor="mind", mind={"alpha": 1.5}))["alpha"] == 1.5
    assert C.settings(ccfg(descriptor="cfog", mind={"alpha": 1.5}))["alpha"] == 2.0          # the MIND alpha is used only with MIND
    for bad in ({"descriptor": "sfoc"}, {"descriptor": "mind", "mind": {"rho": 1}}, {"descriptor": "mind", "mind": {"radius": 0}},
                {"descriptor": "mind", "mind": {"radius": 1.5}}, {"descriptr": "mind"}):
        with pytest.raises(ValueError):
            C.settings(ccfg(**bad))


def _result(scores, extra):
    peaks = [{"rank": i + 1, "y": 0, "x": i, "e": 1000.0 * i, "n": 0.0, "score": float(s), "rotation_deg": 0.0, "polarity": 0, "_x": float(x)}
             for i, (s, x) in enumerate(zip(scores, extra))]
    heat = np.zeros((4, len(peaks)), np.float32)
    return CoarseResult(heat, np.zeros_like(heat, int), np.ones_like(heat, bool), peaks, np.zeros(3), np.zeros(3), {}, 4,
                        SimpleNamespace(cell_m=16.0))


def test_rerank_with_mind_fuses_with_the_mind_alpha_and_records_it(monkeypatch):
    from geoloc.serve.locator import coarse_lists
    rng = np.random.default_rng(3)
    sc, x = np.sort(rng.normal(size=50))[::-1], rng.normal(size=50)
    monkeypatch.setattr(C, "score_pool", lambda gm, pool, q, s, device=None:
                        {k: {d: np.array([p["_x"] for p in pool]) for d in s["gsd_div"]} for k in C.descriptors(s)})
    out = {}
    for desc in ("cfog", "mind"):
        c = ccfg(descriptor=desc)
        res = C.rerank(_result(sc, x), q=None, gray_map=object(), ccfg=c)
        alpha = 2.0 if desc == "cfog" else 3.0
        want = np.argsort(-(C.zscore(sc) + alpha * C.zscore(x)), kind="stable")[:10]
        assert [p["rank_dino"] - 1 for p in res.peaks] == list(want)
        assert res.rerank_descriptor == desc and {"cfog_top1_s", "cfog_top1_fused", "cfog_top1_rank_dino"} <= set(res.signals)
        lists = coarse_lists(res, c)
        assert lists["cfog_order_ok"] and lists["rerank_descriptor"] == desc
        out[desc] = res
    assert [p["rank_dino"] for p in out["cfog"].peaks] != [p["rank_dino"] for p in out["mind"].peaks]



def test_three_way_fusion_settings_and_order(monkeypatch):
    """cfog+mind: fused = z_dino + alpha_cfog z_cfog + alpha_mind z_mind; both scores kept per pool row; missing scores -> z 0."""
    from geoloc.serve.locator import coarse_lists
    s = C.settings(ccfg(descriptor="cfog+mind", mind={"alpha": 0.3}))
    assert s["alphas"] == {"cfog": 2.0, "mind": 0.3} and C.descriptors(s) == ["cfog", "mind"]
    assert C.settings(ccfg(descriptor="mind"))["alphas"] == {"mind": 3.0} and C.settings(ccfg())["alphas"] == {"cfog": 2.0}
    rng = np.random.default_rng(5)
    sc, xc, xm = np.sort(rng.normal(size=50))[::-1], rng.normal(size=50), rng.normal(size=50)
    xc[[3, 7]] = np.nan                                                  # no map under two candidates (CFOG)
    monkeypatch.setattr(C, "score_pool", lambda gm, pool, q, s, device=None:
                        {"cfog": {d: np.array([p["_x"] for p in pool]) for d in s["gsd_div"]},
                         "mind": {d: np.array([p["_m"] for p in pool]) for d in s["gsd_div"]}})
    for ac, am in ((0.0, 0.0), (0.3, 0.2), (2.0, 0.0), (0.0, 1.5), (0.5, 0.5)):
        c = ccfg(descriptor="cfog+mind", mind={"alpha": am})
        c["cfog"]["alpha"] = ac
        r0 = _result(sc, xc)
        for p, m in zip(r0.peaks, xm):
            p["_m"] = float(m)
        res = C.rerank(r0, q=None, gray_map=object(), ccfg=c)
        want = np.argsort(-(C.zscore(sc) + ac * C.zscore(xc) + am * C.zscore(xm)), kind="stable")[:10]
        assert [p["rank_dino"] - 1 for p in res.peaks] == list(want)
        row = res.cfog_pool[3]
        assert row["s_cfog_d2"] is None and row["s_mind_d2"] == pytest.approx(xm[3])
        top = res.peaks[0]
        assert res.signals["cfog_top1_s"] == pytest.approx(top["s_mind_d2"])            # MIND, as in mind mode
        assert res.signals["cfog_top1_cfog_s"] == pytest.approx(top["s_cfog_d2"], nan_ok=True)
        lists = coarse_lists(res, c)
        assert lists["cfog_order_ok"] and lists["rerank_descriptor"] == "cfog+mind"
        assert {"cfog", "mind", "fused"} <= set(lists["dino_candidates"][0])

def test_high_alt_nms():
    base = ccfg()
    base["nms"]["radius_frac"] = 0.5
    assert high_alt_nms(base, 5000.0) is base                             # absent: off
    c = {**base, "high_alt_nms": {"above_m": 1000, "radius_frac": 0.25, "k": 80}}
    assert high_alt_nms(c, 999.9) is c
    hi = high_alt_nms(c, 1000.0)
    assert hi["nms"] == {"top_k": 10, "radius_frac": 0.25} and hi["cfog"]["k"] == 80
    assert c["nms"]["radius_frac"] == 0.5 and c["cfog"]["k"] == 50       # the shared config is not changed
    assert C.pool_size(hi) == 80
    for bad in ({"above_m": 1000, "radius_frac": 0.25}, {"above_m": 1000, "radius_frac": 0.25, "k": 5},
                {"above_m": 1000, "radius_frac": 0.0, "k": 80}):
        with pytest.raises(ValueError):
            high_alt_nms({**base, "high_alt_nms": bad}, 2000.0)
    off = copy.deepcopy(c)
    off["cfog"]["enabled"] = False
    no_rr = high_alt_nms(off, 2000.0)                                     # no re-rank: only the NMS radius applies (experiments/abl_none)
    assert no_rr["nms"]["radius_frac"] == 0.25 and no_rr["cfog"]["k"] == 50


def test_pipeline_applies_the_hook_per_image(monkeypatch):
    import yaml

    from geoloc import pipeline as P
    cfg = yaml.safe_load((ROOT / "configs/default.yaml").read_text())
    cfg["coarse"]["cfog"] = {"enabled": True, "k": 50, "gsd_div": [4], "fuse_div": 4, "alpha": 2.0}
    cfg["coarse"]["high_alt_nms"] = {"above_m": 1000, "radius_frac": 0.25, "k": 80}
    seen = []
    monkeypatch.setattr(P, "coarse_locate", lambda img, meta, cam, grid, pe, c, enc, rad: (seen.append(c) or (None, None)))
    grid = SimpleNamespace(cell_m=float(cfg["coarse"]["cell_m"]), epsg=32643)
    pipe = P.Pipeline(cfg, grid, None, None, None)
    for agl in (400.0, 1500.0):
        pipe.coarse(None, SimpleNamespace(agl=agl), {}, 27.0, 71.0, cell_m=grid.cell_m)
    assert seen[0]["nms"]["radius_frac"] == cfg["coarse"]["nms"]["radius_frac"] and seen[0]["cfog"]["k"] == 50
    assert seen[1]["nms"]["radius_frac"] == 0.25 and seen[1]["cfog"]["k"] == 80
    bad = copy.deepcopy(cfg)
    bad["coarse"]["high_alt_nms"]["k"] = 3
    with pytest.raises(ValueError):
        P.Pipeline(bad, grid, None, None, None)


def test_experiment_keys_apply_and_absent_keys_leave_the_config_alone():
    import yaml

    from geoloc.eval.overrides import OverrideError, apply_changes
    base = yaml.safe_load((ROOT / "configs/default.yaml").read_text())
    out, applied = apply_changes(base, {"coarse.rerank.descriptor": "mind", "coarse.rerank.mind": {"alpha": 3.0, "radius": 1, "sigma": 1.0},
                                        "coarse.high_alt_nms": {"above_m": 1000, "radius_frac": 0.25, "k": 80}})
    assert out["coarse"]["rerank"] == {"descriptor": "mind", "mind": {"alpha": 3.0, "radius": 1, "sigma": 1.0}} and len(applied) == 3
    assert out["coarse"]["high_alt_nms"]["k"] == 80
    assert "rerank" not in base["coarse"] and "high_alt_nms" not in base["coarse"] and apply_changes(base, {})[0] == base
    with pytest.raises(OverrideError):
        apply_changes(base, {"coarse.rerank.descriptor": "sfoc"})
