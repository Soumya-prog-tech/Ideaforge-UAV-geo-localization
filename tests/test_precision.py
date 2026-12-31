"""The precision chain (geoloc/verify/precision.py, default off): fine.pnp.refine, verify.recentre {max_shift_frac, rule keep_better},
verify.consensus. Refine on synthetic correspondences (noise + outliers); recentre / consensus with fake checks (no GPU)."""

import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from geoloc.eval.benchmark import load_config
from geoloc.geometry.attitude import rotation_world_to_camera_official
from geoloc.geometry.camera import intrinsics_from_focal
from geoloc.verify import budget
from geoloc.verify import precision as PR
from geoloc.verify import verify as vf
from geoloc.verify.pnp import DEFAULTS, refine_pnp, refine_settings, solve_pnp
from geoloc.verify.verify import CandidateCheck

K = intrinsics_from_focal(200.0, 320, 256)
RCFG = refine_settings({"refine": True})


def _scene(seed, n=160, h=600.0, noise=0.5, gross=0.3, moderate=10):
    """Every match of a candidate: true inliers (noise px), `moderate` inliers-by-RANSAC with 2-6 px errors (sel0 includes them),
    and a fraction `gross` of gross outliers (not in sel0). conf: inliers U(0.5, 1), moderate U(0.2, 0.5), gross U(0.1, 0.4)."""
    rng = np.random.default_rng(seed)
    R_true = rotation_world_to_camera_official(15.0, 4.0, -3.0, (0.0, 1.0, 0.0))
    R_prior = rotation_world_to_camera_official(15.0, 4.0, -3.0, None)
    C = np.array([40.0, -25.0, h])
    uv = np.c_[rng.uniform(5, 315, n), rng.uniform(5, 251, n)]
    d = (np.c_[uv, np.ones(n)] - [K[0, 2], K[1, 2], 0]) / [K[0, 0], K[1, 1], 1.0] @ R_true
    X = C + d * (-C[2] / d[:, 2:3])
    Xc = (X - C) @ R_true.T
    uv = Xc[:, :2] / Xc[:, 2:3] * K[0, 0] + K[:2, 2] + rng.normal(0, noise, (n, 2))
    conf = rng.uniform(0.5, 1.0, n)
    sel0 = np.ones(n, bool)
    idx = rng.permutation(n)
    mod, gro = idx[:moderate], idx[moderate:moderate + int(gross * n)]
    ang = rng.uniform(0, 2 * np.pi, moderate)
    uv[mod] += np.c_[np.cos(ang), np.sin(ang)] * rng.uniform(2.0, 6.0, moderate)[:, None]
    conf[mod] = rng.uniform(0.2, 0.5, moderate)
    uv[gro] = np.c_[rng.uniform(5, 315, len(gro)), rng.uniform(5, 251, len(gro))]
    conf[gro] = rng.uniform(0.1, 0.4, len(gro))
    sel0[gro] = False
    return uv, X, conf, sel0, R_prior, C


@pytest.mark.parametrize("seed", range(12))
def test_refine_never_worse_than_the_first_solve_in_fit(seed):
    """What the acceptance rule guarantees per frame: the conf-weighted reprojection RMSE over the final selection never rises, the move
    stays within the cap, and a rejected refine returns the first solve unchanged. (Per frame the camera centre can still move away from the
    truth: on a planar scene tilt and translation trade off; here seeds 0 and 8 do, 1.35 -> 1.36 m and 0.50 -> 2.28 m.)"""
    uv, X, conf, sel0, R0, C = _scene(seed)
    anchor = (C[0] + 6.0, C[1] - 4.0)
    start = solve_pnp(uv[sel0], X[sel0], K, R0, anchor, C[2], (0.0, 0.0))
    assert start.status == "ok"
    r, info = refine_pnp(uv, X, conf, sel0, K, R0, anchor, C[2], (0.0, 0.0), DEFAULTS, C[2], start, 20.0, RCFG)
    if info["accepted"]:
        assert info["wrmse_after"] <= info["wrmse_before"] and info["move_m"] <= 0.5 * 20.0 and r.status == "ok"
    else:
        assert r is start


def test_refine_improves_on_average():
    """Over 12 seeded scenes the refined camera centre is closer to the truth on average and in the median."""
    errs = []
    for seed in range(12):
        uv, X, conf, sel0, R0, C = _scene(seed)
        anchor = (C[0] + 6.0, C[1] - 4.0)
        start = solve_pnp(uv[sel0], X[sel0], K, R0, anchor, C[2], (0.0, 0.0))
        r, _ = refine_pnp(uv, X, conf, sel0, K, R0, anchor, C[2], (0.0, 0.0), DEFAULTS, C[2], start, 20.0, RCFG)
        errs.append((np.hypot(start.e - C[0], start.n - C[1]), np.hypot(r.e - C[0], r.n - C[1])))
    e = np.array(errs)
    assert e[:, 1].mean() < e[:, 0].mean() and np.median(e[:, 1]) < np.median(e[:, 0])


def test_refine_keeps_the_first_solve_beyond_the_move_cap():
    uv, X, conf, sel0, R0, C = _scene(3, moderate=16)
    start = solve_pnp(uv[sel0], X[sel0], K, R0, (C[0], C[1]), C[2], (0.0, 0.0))
    r, info = refine_pnp(uv, X, conf, sel0, K, R0, (C[0], C[1]), C[2], (0.0, 0.0), DEFAULTS, C[2], start, 1e-6, RCFG)
    assert r is start and not info["accepted"] and info["why"] == "move > cap"


def test_refine_settings():
    assert refine_settings({}) is None and refine_settings({"refine": False}) is None
    assert refine_settings({"refine": {"huber_px": 2.0}})["huber_px"] == 2.0
    with pytest.raises(ValueError):
        refine_settings({"refine": {"hubr": 1}})
    with pytest.raises(ValueError):
        refine_settings({"refine": {"weights": "x"}})


# ---- recentre / consensus with fake checks ------------------------------------------------------------------------------------------

def _check(e, n, inl=60, verified=True, reproj=1.0):
    c = CandidateCheck(1, e, n, 0.5, 0.0)
    c.e_ref, c.n_ref, c.n_inliers, c.verified, c.plausible, c.reproj_px = e, n, inl, verified, verified, reproj
    c.pnp_in = {"src_size": (320, 256), "K": K}          # footprint radius only (PnP not ok: refine is skipped)
    return c


ROW = pd.Series({"agl": 500.0, "sigma_m": 30.0})


def test_footprint_radius():
    assert PR.footprint_radius_m(_check(0, 0), 500.0) == pytest.approx(500.0 * np.hypot(160, 128) / 200.0)


def test_recentre_keep_better():
    best = _check(1000.0, 2000.0, inl=60, reproj=1.2)
    better = lambda pk, g: _check(pk["e"] + 4.0, pk["n"], inl=70, reproj=1.0)          # noqa: E731
    fewer = lambda pk, g: _check(pk["e"] + 4.0, pk["n"], inl=50, reproj=0.5)           # noqa: E731
    vc = {"recentre": {"max_shift_frac": 0.2, "rule": "keep_better"}}
    e, n, s = PR.run_chain(best, ROW, better, vc, None, 2.0)
    assert (e, n) == (1004.0, 2000.0) and s["v_prec_rc_used"] == 1.0
    e, n, s = PR.run_chain(best, ROW, fewer, vc, None, 2.0)
    assert (e, n) == (1000.0, 2000.0) and s["v_prec_rc_used"] == 0.0
    far = lambda pk, g: _check(pk["e"] + 500.0, pk["n"], inl=90, reproj=0.5)           # noqa: E731
    e, n, s = PR.run_chain(best, ROW, far, vc, None, 2.0)                                # 500 m > 0.2 x 256 m
    assert (e, n) == (1000.0, 2000.0) and s["v_prec_rc_limit_m"] == pytest.approx(0.2 * PR.footprint_radius_m(best, 500.0))


def test_consensus_median_deterministic_and_logged():
    best = _check(0.0, 0.0)
    calls = []

    def fn(pk, g):
        calls.append((pk["e"], pk["n"], g))
        return _check(pk["e"] * 0.5 + 3.0, pk["n"] * 0.5 - 1.0)            # the pass lands half-way back, plus a bias

    vc = {"consensus": {"passes": 5}}
    out1 = PR.run_chain(best, ROW, fn, vc, None, 2.0)
    out2 = PR.run_chain(best, ROW, fn, vc, None, 2.0)
    assert out1[:2] == out2[:2] and calls[:4] == calls[4:]
    r = PR.footprint_radius_m(best, 500.0)
    assert [c[:2] for c in calls[:4]] == [(0.1 * r, 0.0), (-0.1 * r, 0.0), (0.0, 0.1 * r), (0.0, -0.1 * r)]
    assert [c[2] for c in calls[:4]] == [2.0 * 1.05, 2.0 * 0.95, 2.0 * 0.95, 2.0 * 1.05]
    P = np.array([(0.0, 0.0)] + [(x * 0.5 + 3.0, y * 0.5 - 1.0) for x, y, _ in calls[:4]])
    assert out1[0] == pytest.approx(np.median(P[:, 0])) and out1[1] == pytest.approx(np.median(P[:, 1]))
    s = out1[2]
    assert s["v_prec_cs_used"] == 5 and s["v_consensus_spread_m"] > 0 and "v_prec_cs4_ref_e" in s


def test_consensus_skips_unverified_passes():
    best = _check(10.0, 10.0)
    e, n, s = PR.run_chain(best, ROW, lambda pk, g: _check(999.0, 999.0, verified=False), {"consensus": {"passes": 3}}, None, 2.0)
    assert (e, n) == (10.0, 10.0) and s["v_prec_cs_used"] == 1


def test_consensus_time_guard(monkeypatch):
    monkeypatch.setattr(budget, "current", SimpleNamespace(t0=time.perf_counter() - 20.0, flags={}, add=lambda *a: None))
    calls = []
    e, n, s = PR.run_chain(_check(5.0, 5.0), ROW, lambda pk, g: calls.append(1) or _check(0, 0), {"consensus": {"passes": 5}}, None, 2.0)
    assert not calls and s["v_prec_cs_skipped"] == 4 and (e, n) == (5.0, 5.0)


def test_settings_validation_and_activity():
    assert not PR.chain_active({}, None) and not PR.chain_active({"recentre": {"max_shift_m": 50}}, {})
    assert PR.chain_active({"recentre": {"max_shift_frac": 0.2}}, None)
    assert PR.chain_active({"recentre": {"max_shift_m": 50, "rule": "keep_better"}}, None)
    assert PR.chain_active({}, {"refine": True}) and PR.chain_active({"consensus": {"passes": 3}}, None)
    for bad in ({"recentre": {"rule": "keep_better"}}, {"recentre": {"max_shift_m": 5, "rule": "x"}}, {"consensus": {"passes": 9}},
                {"consensus": {"passes": 3, "jitter": 1}}):
        with pytest.raises(ValueError):
            PR.chain_active(bad, None)


# ---- verify_candidates: all off = the old path ----------------------------------------------------------------------------------------

CFG = load_config("configs/default.yaml", dataset="thermal_uav")
PEAKS = [{"rank": k, "e": 100.0 * k, "n": 0.0, "score": 0.5, "rotation_deg": 0.0} for k in (1, 2, 3)]


def _fake_check(image, row, cam, pmap, peak, matcher, vcfg, gsd, m, debug=False):
    c = _check(peak["e"] + 1.0, peak["n"], inl=60 if peak["rank"] == 2 else 3, verified=peak["rank"] == 2)
    c.rank, c.e, c.n = peak["rank"], peak["e"], peak["n"]
    return c


def test_all_off_answers_and_signals_unchanged(monkeypatch):
    monkeypatch.setattr(vf, "check_candidate", _fake_check)
    vcfg = {**CFG["verify"], "top_k": 3}
    res = vf.verify_candidates(None, pd.Series({"agl": 300.0}), {}, None, PEAKS, None, vcfg)
    assert (res.e, res.n) == (201.0, 0.0) and not any(k.startswith("v_prec") or k == "v_consensus_spread_m" for k in res.signals)
    on = vf.verify_candidates(None, pd.Series({"agl": 300.0, "sigma_m": 30.0}), {}, None, PEAKS, None,
                              {**vcfg, "consensus": {"passes": 3}})
    gate = [k for k in res.signals if not k.startswith("v_time")]
    assert pd.Series({k: res.signals[k] for k in gate}, dtype=object).equals(pd.Series({k: on.signals[k] for k in gate}, dtype=object))
    assert on.signals["v_prec_raw_e"] == 201.0
