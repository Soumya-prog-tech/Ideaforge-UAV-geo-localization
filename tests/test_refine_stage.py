"""geoloc/refine/stage.py (verify.refiner): settings, the start pose from the chain's signals, the inliers selector and apply() with the
refiner stubbed. CPU, no data, no checkpoint."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from geoloc.refine import geometry as G
from geoloc.refine import stage
from geoloc.serve import row as R

R_CW = G.rotation(30.0, 2.0, -1.0, 1.0)
RV = Rotation.from_matrix(R_CW.T).as_rotvec()
CHAIN = {"v_prec_ref_rv_x": RV[0], "v_prec_ref_rv_y": RV[1], "v_prec_ref_rv_z": RV[2], "v_prec_ref_h": 410.0}
VCFG = {"refiner": {"ckpt": "x.pt", "max_agl_m": 600}}
META = {"agl": 400.0, "sigma_m": 10.0}
BEST = SimpleNamespace(rank=1, score=0.5, rotation_deg=4.0, polarity="normal")


def test_settings_and_gate():
    assert stage.settings({}) is None and not stage.active({}, 100.0)
    s = stage.settings(VCFG)
    assert (s["max_agl_m"], s["cap_sigma"], s["selector"]) == (600, 3.0, "inliers")
    assert stage.active(VCFG, 599.0) and not stage.active(VCFG, 600.0)
    with pytest.raises(ValueError):
        stage.settings({"refiner": {"ckpt": "x.pt", "selector": "best"}})
    with pytest.raises(ValueError):
        stage.settings({"refiner": {"max_agl_m": 600}})


def test_start_pose_from_the_chain_signals():
    sp = stage.start_pose({**CHAIN, "v_prec_final_e": 1.0, "v_prec_final_n": 2.0}, 400.0, "final", prefix="")
    assert (sp["e"], sp["n"], sp["h"], sp["pos_src"], sp["rot_src"]) == (1.0, 2.0, 410.0, "prec_final", "prec_ref")
    assert np.allclose(sp["R_cw"], R_CW, atol=1e-9)
    assert stage.start_pose({"v_prec_final_e": 1.0, "v_prec_final_n": 2.0}, 400.0, "final", prefix="") is None


class Checks:
    """check_fn stub: inliers by position (the key (e, n)), verified when inliers >= 10; records the calls."""

    def __init__(self, inl: dict):
        self.inl, self.calls = inl, []

    def __call__(self, pk, g):
        self.calls.append((pk["e"], pk["n"], g, pk["rotation_deg"], pk["rank"]))
        k = self.inl.get((pk["e"], pk["n"]))
        return None if k is None else SimpleNamespace(n_inliers=k, verified=k >= 10)


@pytest.mark.parametrize("i0, i1, use", [(50, 60, True), (60, 60, False), (60, 50, False), (5, 12, True), (50, 5, False)])
def test_select_keeps_the_refined_position_only_with_more_inliers(i0, i1, use):
    ck = Checks({(0.0, 0.0): i0, (3.0, 4.0): i1})
    r = stage.select(ck, {"rank": 1, "rotation_deg": 4.0}, 1.5, 0.0, 0.0, 3.0, 4.0)
    assert r["use_refined"] is use and (r["inl_chain"], r["inl_ref"]) == (i0, i1)
    assert [c[:3] for c in ck.calls] == [(0.0, 0.0, 1.5), (3.0, 4.0, 1.5)]         # same view and GSD, only the position differs


def test_select_without_a_refined_check_keeps_the_chain():
    r = stage.select(Checks({(0.0, 0.0): 50}), {"rank": 1, "rotation_deg": 0.0}, 1.0, 0.0, 0.0, 3.0, 4.0)
    assert not r["use_refined"] and math.isnan(r["inl_ref"])


def _stub(monkeypatch, status, e_ref=103.0, n_ref=204.0):
    rec = {"status": status, "e_ref": e_ref, "n_ref": n_ref, "move_m": 5.0, "cost_start": 0.5, "cost_ref": 0.4, "t_refiner_s": 0.1}
    monkeypatch.setattr(stage, "run_refiner", lambda *a, **k: dict(rec))


def test_apply_uses_the_selector(monkeypatch):
    _stub(monkeypatch, "refined")
    ck = Checks({(100.0, 200.0): 40, (103.0, 204.0): 45})
    e, n, sig = stage.apply(None, META, {}, None, 100.0, 200.0, CHAIN, BEST, ck, 1.2, VCFG)
    assert (e, n, sig["v_rf_used"], sig["v_rf_status"]) == (103.0, 204.0, 1.0, "refined")
    assert ck.calls[0][3:] == (4.0, 1)                                                   # the chosen candidate's coarse rotation and rank
    ck = Checks({(100.0, 200.0): 45, (103.0, 204.0): 40})
    e, n, sig = stage.apply(None, META, {}, None, 100.0, 200.0, CHAIN, BEST, ck, 1.2, VCFG)
    assert (e, n, sig["v_rf_used"], sig["v_rf_inl_chain"], sig["v_rf_inl_ref"]) == (100.0, 200.0, 0.0, 45.0, 40.0)


def test_apply_fallback_and_selector_none(monkeypatch):
    _stub(monkeypatch, "cost_worse")
    ck = Checks({})
    e, n, sig = stage.apply(None, META, {}, None, 100.0, 200.0, CHAIN, BEST, ck, 1.2, VCFG)
    assert (e, n, sig["v_rf_used"], ck.calls) == (100.0, 200.0, 0.0, [])                # no re-check on a fallback
    _stub(monkeypatch, "refined")
    e, n, sig = stage.apply(None, META, {}, None, 100.0, 200.0, CHAIN, BEST, ck, 1.2, {"refiner": {**VCFG["refiner"], "selector": "none"}})
    assert (e, n, sig["v_rf_used"], ck.calls) == (103.0, 204.0, 1.0, [])
    e, n, sig = stage.apply(None, META, {}, None, 100.0, 200.0, {}, BEST, ck, 1.2, VCFG)  # no pose logged
    assert (e, n, sig["v_rf_status"]) == (100.0, 200.0, "no_pose")


def test_frame_and_camera_match_the_serve_prepared_frame():
    r = {"cam_fx": 1000.0, "cam_fy": 1010.0, "cam_cx": 320.0, "cam_cy": 256.0}
    K_new, w, h = stage.camera_k_new(R.camera_cfg(r, 640, 512))
    _, _, K_ref = R.lens_model({**r, "cam_k1": 0, "cam_k2": 0, "cam_p1": 0, "cam_p2": 0, "cam_k3": 0}, 640, 512)
    assert (w, h) == (640, 512) and np.allclose(K_new, K_ref)
    img = np.full((256, 320, 3), 255, np.uint8)                                          # an RGB fine frame decoded at half size
    g = stage.fine_gray(img, 640, 512)
    assert g.shape == (512, 640) and g.dtype == np.float32 and np.allclose(g, 1.0)


def test_start_rot_and_tilt_prior_settings():
    s = stage.settings(VCFG)
    assert (s["start_rot"], s["tilt_prior_deg"]) == ("chain", None)                    # defaults: unchanged behaviour
    with pytest.raises(ValueError):
        stage.settings({"refiner": {**VCFG["refiner"], "start_rot": "gps"}})
    with pytest.raises(ValueError):
        stage.settings({"refiner": {**VCFG["refiner"], "tilt_prior_deg": 0}})


def test_meta_rotation_swaps_rotation_and_height_only():
    R_meta = G.rotation(10.0, 3.0, -2.0, 0.5)
    rv = Rotation.from_matrix(R_meta.T).as_rotvec()
    sp = stage.start_pose({**CHAIN, "v_prec_final_e": 1.0, "v_prec_final_n": 2.0}, 400.0, "final", prefix="")
    m = stage.meta_rotation(sp, {"v_pnp_r0_rv_x": rv[0], "v_pnp_r0_rv_y": rv[1], "v_pnp_r0_rv_z": rv[2]}, 395.0)
    assert (m["e"], m["n"], m["h"], m["rot_src"]) == (1.0, 2.0, 395.0, "meta") and np.allclose(m["R_cw"], R_meta, atol=1e-9)
    assert stage.meta_rotation(sp, {}, 395.0) is None
