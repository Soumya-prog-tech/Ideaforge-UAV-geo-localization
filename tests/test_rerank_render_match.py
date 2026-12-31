"""coarse.rerank.render_match: the re-rank in the photo's own view (geoloc/coarse/cfog_rerank.py score_pool_render_match).

A synthetic textured ground stands in for the gray map; the "photo" is that ground drawn by the same camera model at a known pose, so the
truth must win against far decoys, and the heading search must pick the canvas offset of the true heading."""

import types

import numpy as np
import pandas as pd
import pytest

from geoloc.coarse import cfog_rerank as C
from geoloc.normalize import camera_pose

EPSG = 32642
CAM = {"hfov_deg": 76.6, "width_px": 320, "height_px": 256}


class FakeMap:
    """PreparedMap stand-in: read(box, gsd_m, resampling) of a smooth random texture defined everywhere (uint8, all valid)."""
    epsg = EPSG

    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)
        self.k = rng.uniform(0.004, 0.05, (24, 2)) * rng.choice([-1, 1], (24, 2))
        self.ph = rng.uniform(0, 2 * np.pi, 24)
        self.amp = rng.uniform(0.5, 1.0, 24)

    def value(self, E, N):
        v = sum(a * np.sin(kx * E + ky * N + p) for (kx, ky), p, a in zip(self.k, self.ph, self.amp))
        return np.clip(128 + 9 * v, 0, 255).astype(np.uint8)

    def read(self, box, gsd_m, resampling="average"):
        left, bottom, right, top = box
        w, h = int(np.ceil((right - left) / gsd_m)), int(np.ceil((top - bottom) / gsd_m))
        E = left + (np.arange(w) + 0.5) * gsd_m
        N = top - (np.arange(h) + 0.5) * gsd_m
        EE, NN = np.meshgrid(E, N)
        return types.SimpleNamespace(data=self.value(EE, NN)[None], valid=np.ones((h, w), bool),
                                     transform=types.SimpleNamespace(a=gsd_m, c=left, e=-gsd_m, f=top))


def _meta(agl=600.0, phi1=30.0, pitch=0.0, roll=0.0):
    return pd.Series({"phi1": phi1, "agl": agl, "tilt_pitch_deg": pitch, "tilt_roll_deg": roll})


def _photo(gm, meta, e, n):
    """The ground as the camera above (e, n) sees it, at the camera's full size, as an RGB uint8 frame."""
    size = (CAM["width_px"], CAM["height_px"])
    K, R, Cc = camera_pose(meta, CAM, EPSG, size, centre_en=(e, n))
    g, v = C.draw_view(K, R, Cc, size, 0, gm, 1.0, 75.0)
    assert v.all()
    return np.repeat(g[..., None], 3, axis=-1)


def _settings(**pv):
    ccfg = {"nms": {"top_k": 10}, "cfog": {"enabled": True, "gsd_div": [2], "fuse_div": 2, "rot_neighbours": 1},
            "rerank": {"descriptor": "cfog+mind", "score": "zncc", "input_scale": "unit", "render_match": {"enabled": True, **pv}}}
    return C.settings(ccfg)


OFFSETS = (-8.0, -4.0, 0.0, 4.0, 8.0)


def _q(cell, offsets=OFFSETS):
    return types.SimpleNamespace(cell_m=cell, offsets_deg=np.asarray(offsets, float), polarity=np.zeros(len(offsets), int))


def test_render_match_settings_default_off_and_validated():
    s = C.settings({"nms": {"top_k": 10}, "cfog": {"enabled": True}})
    assert s["render_match"] == C.RM_DEFAULTS and not C.render_match_on(s, 1000.0)
    assert C.render_match_on(_settings(), 50.0)
    assert not C.render_match_on(_settings(min_agl_m=600.0), 599.0) and C.render_match_on(_settings(min_agl_m=600.0), 600.0)
    for bad in ({"enable": True}, {"enabled": 1}, {"enabled": True, "max_offnadir_deg": 95.0}, {"enabled": True, "min_agl_m": -1.0}):
        with pytest.raises(ValueError):
            C.settings({"nms": {"top_k": 10}, "cfog": {"enabled": True}, "rerank": {"render_match": bad}})


def test_render_match_query_inputs_scale_size_and_turned_corners():
    img = np.random.default_rng(1).integers(0, 256, (64, 80, 3), np.uint8)
    g, v = C.render_query_inputs(img, [0.0, 10.0], (40, 32), 255.0)
    assert g.shape == (2, 32, 40) and v.shape == (2, 32, 40) and g.dtype == np.float32
    assert g.max() <= 1.0 and v[0].all()
    assert not v[1].all() and v[1][16, 20]                     # turned: corners come from outside the photo, the centre stays


def test_render_match_size_gives_the_divisor_gsd():
    img = np.zeros((256, 320, 3), np.uint8)
    f = 160.0 / np.tan(np.radians(76.6 / 2))
    w, h = C.render_size(img, _meta(agl=600.0), CAM, 600.0 / f * 0.5)           # half the photo's ground pixel -> twice the size
    assert (w, h) == (640, 512)


@pytest.mark.parametrize("pitch,roll", [(0.0, 0.0), (8.0, -12.0)])
def test_truth_beats_far_decoys(pitch, roll):
    gm = FakeMap()
    meta = _meta(pitch=pitch, roll=roll)
    e, n, cell = 500000.0, 3000000.0, 32.0
    img = _photo(gm, meta, e, n)
    rng = np.random.default_rng(2)
    pool = [{"e": e, "n": n, "rotation_deg": 0.0}] + [
        {"e": e + r * np.cos(a), "n": n + r * np.sin(a), "rotation_deg": 0.0}
        for a, r in zip(rng.uniform(0, 2 * np.pi, 8), rng.uniform(4, 10, 8) * cell)]
    sc = C.score_pool_render_match(gm, pool, _q(cell), _settings(), img, meta, CAM)
    for desc in ("cfog", "mind"):
        x = sc[desc][2]
        assert np.all(np.isfinite(x)) and int(np.argmax(x)) == 0 and x[0] > 0.8, (desc, x)


def test_heading_search_picks_the_true_heading():
    """A candidate whose DINOv2 rotation is +4 deg off: of the canvas offsets it is scored with (0, 4, 8), the true one (0) must win,
    i.e. the photo is turned by rotation - offset."""
    gm = FakeMap(3)
    meta = _meta()
    e, n, cell = 500000.0, 3000000.0, 32.0
    img = _photo(gm, meta, e, n)
    s = _settings()
    q = _q(cell)
    p = {"e": e, "n": n, "rotation_deg": 4.0}
    d = 2
    size = C.render_size(img, meta, CAM, cell / d)
    mg, mv = C.render_map_inputs(gm, [p], size, 2, cell / d, meta, CAM, s)
    use = C.rotation_set(q, 4.0, s)
    offs = [float(q.offsets_deg[ci]) for ci in use]
    assert offs == [0.0, 4.0, 8.0]
    qg, qv = C.render_query_inputs(img, [4.0 - o for o in offs], size, 255.0)
    Wd, Wo = C.batch_descriptors("mind", mg, mv, s)
    Qd, Qo = C.batch_descriptors("mind", qg, qv, s)
    per = [C.pool_best_scores(Wd, Wo, Qd, Qo, [[j]], None, "zncc")[0] for j in range(3)]
    assert int(np.argmax(per)) == 0, per


def test_rerank_uses_render_match_only_when_enabled_and_given_the_frame(monkeypatch):
    calls = []
    monkeypatch.setattr(C, "score_pool", lambda *a, **k: calls.append("canvas") or {"cfog": {2: np.zeros(2)}, "mind": {2: np.zeros(2)}})
    monkeypatch.setattr(C, "score_pool_render_match", lambda *a, **k: calls.append("pv") or {"cfog": {2: np.zeros(2)}, "mind": {2: np.zeros(2)}})
    monkeypatch.setattr("geoloc.coarse.search.coarse_signals", lambda *a, **k: {})
    res = types.SimpleNamespace(peaks=[{"e": 0.0, "n": 0.0, "score": 0.5, "rotation_deg": 0.0, "rank": 1},
                                       {"e": 9.0, "n": 0.0, "score": 0.4, "rotation_deg": 0.0, "rank": 2}],
                                signals={}, timings={}, heat=None, allowed=None, curve=None, window=types.SimpleNamespace(cell_m=32.0))
    import dataclasses
    monkeypatch.setattr(dataclasses, "replace", lambda r, **k: types.SimpleNamespace(**{**vars(r), **k}))
    ccfg = {"nms": {"top_k": 10}, "spread_top_n": 3, "cfog": {"enabled": True, "gsd_div": [2], "fuse_div": 2},
            "rerank": {"descriptor": "cfog+mind", "render_match": {"enabled": True, "min_agl_m": 300.0}}}
    q = _q(32.0)
    img = np.zeros((8, 8, 3), np.uint8)
    out = C.rerank(res, q, FakeMap(), ccfg, image=img, meta_row=_meta(agl=600.0), camera_cfg=CAM)
    assert calls == ["pv"] and out.signals["cfog_render_match"] == 1.0
    out = C.rerank(res, q, FakeMap(), ccfg, image=img, meta_row=_meta(agl=200.0), camera_cfg=CAM)          # below min_agl_m
    assert calls[-1] == "canvas" and out.signals["cfog_render_match"] == 0.0
    C.rerank(res, q, FakeMap(), ccfg)                                                                     # no frame given
    assert calls[-1] == "canvas"
    off = {**ccfg, "rerank": {"descriptor": "cfog+mind"}}
    out = C.rerank(res, q, FakeMap(), off, image=img, meta_row=_meta(), camera_cfg=CAM)
    assert calls[-1] == "canvas" and "cfog_render_match" not in out.signals
