"""UASTHN fine stage (geoloc/verify/uasthn.py): the vendored network's shapes and checkpoint keys, the query square,
the corner -> metres transform, the std re-rank, the gate group, and a planted end-to-end refinement with a fake
regressor (no weights needed). The real checkpoint test is skipped when weights/uasthn/ is missing."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from rasterio import Affine

from geoloc.confidence.features import GROUPS, feature_frame
from geoloc.eval.benchmark import load_config
from geoloc.verify import matchers as mt
from geoloc.verify import uasthn as ua
from geoloc.verify.verify import CandidateCheck, homography_checks, select_best, verify_signals

CFG = load_config("configs/default.yaml", dataset="thermal_uav")
VCFG = {**CFG["verify"], "matcher": "uasthn"}
WEIGHTS = Path(ua.UasthnRegressor.DEFAULTS["weights"])


# ---- network ----------------------------------------------------------------------------------------------------

def test_network_runs_with_cropTTA_and_returns_corner_shapes():
    torch = pytest.importorskip("torch")
    from geoloc.verify.uasthn_net import UASTHN
    net = UASTHN({"resize_width": 256, "database_size": 1536, "corr_level": 4,
                  "iters_lev0": 2, "iters_lev1": 2}).eval()
    with torch.inference_mode():
        four, std = net.forward_with_uncertainty(torch.rand(1, 3, 1536, 1536), torch.rand(1, 3, 256, 256),
                                                 ue_num_crops=3, ue_shift=32)
    assert four.shape == (1, 2, 2, 2) and std.shape == (1, 2, 2, 2)
    assert torch.isfinite(four).all() and (std >= 0).all()


@pytest.mark.skipif(not WEIGHTS.exists(), reason="weights/uasthn/model.safetensors not downloaded")
def test_published_checkpoint_loads_with_strict_keys():
    reg = mt.make_matcher(VCFG, device="cpu")
    assert reg.regresses and (reg.rw, reg.ds) == (256, 1536)
    with pytest.raises(TypeError, match="regresses"):
        reg.match(None, None, None, None)


def test_missing_weights_are_reported(tmp_path):
    with pytest.raises(mt.MatcherUnavailable, match="not found"):
        mt.make_matcher({**VCFG, "uasthn": {"weights": str(tmp_path / "missing.safetensors")}}, device="cpu")


# ---- geometry ---------------------------------------------------------------------------------------------------

def test_centred_valid_square_stops_at_the_invalid_area():
    valid = np.ones((100, 160), bool)
    assert ua.centred_valid_square(valid, (80.0, 50.0)) == 50
    valid[:, 120:] = False                                  # 40 px to the right of the centre
    assert ua.centred_valid_square(valid, (80.0, 50.0)) == 40
    valid[:] = False
    assert ua.centred_valid_square(valid, (80.0, 50.0)) == 0


def _centred_corners(side_m, rw=256, ds=1536, factor=3.0, shift_m=(0.0, 0.0)):
    """Window-pixel corners of a thermal square of side_m centred in a factor x wider window (plus a shift)."""
    mg = factor * side_m / ds
    k = side_m / rw
    src = np.array([[0.5, 0.5], [rw - 0.5, 0.5], [0.5, rw - 0.5], [rw - 0.5, rw - 0.5]]) * k
    off = (factor - 1) / 2 * side_m
    return (src + off + np.array(shift_m)) / mg, mg


def test_centred_prediction_is_a_pure_shift_and_maps_the_centre_to_the_window_centre():
    side = 150.0
    corners, mg = _centred_corners(side)
    H = ua.thermal_to_map_metres(corners, side, 256, mg)
    parts, ok = homography_checks(H, side, CFG["verify"]["plausible"])
    assert ok and abs(parts["rotation_deg"]) < 1e-6 and abs(parts["log_scale"]) < 1e-6
    c = H @ [side / 2, side / 2, 1.0]
    assert np.allclose(c[:2] / c[2], [1.5 * side, 1.5 * side])


def test_a_rotated_prediction_is_not_plausible():
    side = 150.0
    corners, mg = _centred_corners(side)
    centre = corners.mean(0)
    a = np.deg2rad(20)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    H = ua.thermal_to_map_metres((corners - centre) @ R.T + centre, side, 256, mg)
    assert not homography_checks(H, side, CFG["verify"]["plausible"])[1]


class FakeRegressor(ua.UasthnRegressor):
    """Predicts the thermal square shifted by `shift_m` (east, south) in the window, with a fixed std."""

    def __init__(self, shift_m, std_px=2.0):
        self.c = {**self.DEFAULTS}
        self.rw, self.ds = 256, 1536
        self.shift_m, self.std_px, self.side_m = shift_m, std_px, None

    def predict(self, sat, thermals):
        corners, _ = _centred_corners(self.side_m, shift_m=self.shift_m)
        return np.stack([corners] * len(thermals)), np.full(len(thermals), self.std_px)


class FlatMap:
    """A PreparedMap stand-in: any window, all valid, grey."""
    epsg = 32649

    def read(self, bounds, gsd):
        left, bottom, right, top = bounds
        w, h = round((right - left) / gsd), round((top - bottom) / gsd)
        from geoloc.offline.map_store import MapWindow
        return MapWindow(np.full((3, h, w), 120, np.uint8), Affine(gsd, 0, left, 0, -gsd, top),
                         np.ones((h, w), bool), gsd, self.epsg, 0)


class FakeNormalised:
    def __init__(self, side_px):
        self.image = np.full((side_px + 40, side_px + 60), 100, np.uint8)
        self.valid = np.ones_like(self.image, bool)
        self.valid[:, -20:] = False
        self.centre_px = ((side_px + 60) / 2 - 10, (side_px + 40) / 2)
        self.transform = None


def test_planted_refinement_moves_the_candidate_by_the_predicted_shift(monkeypatch):
    gsd = 0.3
    nv = FakeNormalised(500)
    monkeypatch.setattr(ua, "normalize_image", lambda *a, **k: nv)
    r = ua.centred_valid_square(nv.valid, nv.centre_px)
    reg = FakeRegressor(shift_m=(12.0, -7.0))
    reg.side_m = 2 * r * gsd
    row = pd.Series({"phi1": 0.0})
    peak = {"rank": 1, "e": 500_000.0, "n": 3_300_000.0, "score": 0.5, "rotation_deg": 0.0}
    c = ua.check_candidate_uasthn(None, row, {}, FlatMap(), peak, reg, VCFG, gsd)
    assert c.plausible and c.verified and abs(c.side_m - reg.side_m) < 1e-9
    # window y is down: +12 m east, -7 m in y = 7 m north
    assert np.isclose(c.e_ref - peak["e"], 12.0, atol=1e-6) and np.isclose(c.n_ref - peak["n"], 7.0, atol=1e-6)
    assert np.isclose(c.shift_m, np.hypot(12.0, 7.0))
    assert np.isclose(c.std_m, 2.0 * 3 * reg.side_m / 1536)


def test_large_std_is_not_verified(monkeypatch):
    nv = FakeNormalised(500)
    monkeypatch.setattr(ua, "normalize_image", lambda *a, **k: nv)
    reg = FakeRegressor(shift_m=(0.0, 0.0), std_px=1e4)
    reg.side_m = 2 * ua.centred_valid_square(nv.valid, nv.centre_px) * 0.3
    c = ua.check_candidate_uasthn(None, pd.Series({"phi1": 0.0}), {}, FlatMap(),
                                  {"rank": 1, "e": 0.0, "n": 0.0, "score": 0.5, "rotation_deg": 0.0}, reg, VCFG, 0.3)
    assert c.plausible and not c.verified


# ---- re-rank, signals, gate group -------------------------------------------------------------------------------

def _ck(rank, std, verified=True):
    c = CandidateCheck(rank, 0.0, 0.0, 0.5, 0.0)
    c.std_m, c.verified, c.plausible, c.side_m = std, verified, verified, 150.0
    c.e_ref = c.n_ref = 0.0
    return c


def test_std_rerank_picks_the_smallest_verified_std():
    checks = [_ck(1, 5.0), _ck(2, 1.0), _ck(3, 0.5, verified=False)]
    assert select_best(checks, {"rerank": "std"}) == 1
    assert select_best(checks, {"rerank": "coarse"}) == 0
    assert select_best([_ck(1, 5.0, False)], {"rerank": "std"}) is None


def test_signals_and_gate_group_carry_the_std_in_sigma():
    checks = [_ck(1, 5.0), _ck(2, 1.0)]
    sig = verify_signals(checks, 1)
    assert sig["v_std_m"] == 1.0 and sig["v_std_2nd_m"] == 5.0 and sig["v_reranked"] == 1.0
    f = feature_frame(pd.DataFrame([{**sig, "v_shift_m": 0.0, "sigma_m": 8.0}]), ["verify_uasthn"])
    assert np.isclose(f["v_std_sigma"].iloc[0], np.log1p(1.0 / 8.0))
    assert set(GROUPS["verify_uasthn"]) <= set(f.columns)


def test_point_matcher_signals_have_no_std_columns():
    c = CandidateCheck(1, 0.0, 0.0, 0.5, 0.0)
    assert "v_std_m" not in verify_signals([c], None)


# ---- loose limits (EXP-032) and the second opinion (EXP-031) ---------------------------------------------------

def test_uasthn_plausible_override_loosens_only_uasthn(monkeypatch):
    nv = FakeNormalised(500)
    monkeypatch.setattr(ua, "normalize_image", lambda *a, **k: nv)
    reg = FakeRegressor(shift_m=(0.0, 0.0))
    reg.side_m = 2 * ua.centred_valid_square(nv.valid, nv.centre_px) * 0.3
    side = reg.side_m
    corners, _ = _centred_corners(side)
    centre = corners.mean(0)
    a = np.deg2rad(12)                                      # beyond verify.plausible (8 deg), within 16
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    reg.predict = lambda sat, th: (np.stack([(corners - centre) @ R.T + centre] * len(th)), np.full(len(th), 2.0))
    peak = {"rank": 1, "e": 0.0, "n": 0.0, "score": 0.5, "rotation_deg": 0.0}
    row = pd.Series({"phi1": 0.0})
    assert not ua.check_candidate_uasthn(None, row, {}, FlatMap(), peak, reg, VCFG, 0.3).plausible
    reg.c = {**reg.c, "plausible": {"max_rotation_deg": 16}}
    assert ua.check_candidate_uasthn(None, row, {}, FlatMap(), peak, reg, VCFG, 0.3).plausible


def test_second_config_defaults_and_errors():
    assert ua.second_config({"matcher": "minima_loftr"}) is None
    s = ua.second_config({"matcher": "minima_loftr", "contrast": "clahe", "polarity": "both", "map_kind": "gray",
                          "second": {"matcher": "uasthn", "uasthn": {"max_std_m": 5.0}}})
    assert (s["matcher"], s["contrast"], s["polarity"], s["map_kind"]) == ("uasthn", "none", "normal", "rgb")
    assert s["uasthn"] == {"max_std_m": 5.0}
    with pytest.raises(ValueError, match="second.matcher"):
        ua.second_config({"second": {"matcher": "loftr"}})


def test_second_opinion_reports_agreement_with_the_answer(monkeypatch):
    nv = FakeNormalised(500)
    monkeypatch.setattr(ua, "normalize_image", lambda *a, **k: nv)
    reg = FakeRegressor(shift_m=(3.0, -4.0))
    reg.side_m = 2 * ua.centred_valid_square(nv.valid, nv.centre_px) * 0.3
    peak = {"rank": 2, "e": 500_000.0, "n": 3_300_000.0, "score": 0.5, "rotation_deg": 0.0}
    sig = ua.second_opinion(None, pd.Series({"phi1": 0.0}), {}, FlatMap(), peak, reg, VCFG, 0.3)
    assert sig["u_ran"] == 1.0 and sig["u_verified"] == 1.0 and np.isclose(sig["u_agree_m"], 5.0)
    f = feature_frame(pd.DataFrame([{**sig, "sigma_m": 10.0}]), ["verify_second"])
    assert np.isclose(f["u_agree_sigma"].iloc[0], np.log1p(0.5)) and set(GROUPS["verify_second"]) == set(f.columns)


def test_verify_candidates_runs_the_second_opinion_on_the_answer(monkeypatch):
    from geoloc.verify import verify as vf

    def fake_check(image, row, cam, pmap, peak, matcher, vcfg, gsd, m, debug=False):
        c = CandidateCheck(peak["rank"], peak["e"], peak["n"], peak["score"], 0.0)
        c.verified = c.plausible = peak["rank"] == 2
        c.e_ref, c.n_ref, c.n_inliers = peak["e"] + 1.0, peak["n"] + 2.0, 50
        return c

    seen = {}
    monkeypatch.setattr(vf, "check_candidate", fake_check)
    monkeypatch.setattr(ua, "second_opinion", lambda *a: seen.update(peak=a[4]) or {"u_ran": 1.0, "u_agree_m": 0.5})

    class PointMatcher:
        second, second_cfg = object(), {}

    peaks = [{"rank": k, "e": 100.0 * k, "n": 0.0, "score": 0.5, "rotation_deg": 0.0} for k in (1, 2, 3)]
    res = vf.verify_candidates(None, pd.Series({"agl": 300.0}), {}, None, peaks, PointMatcher(), CFG["verify"])
    assert res.signals["u_agree_m"] == 0.5 and (seen["peak"]["e"], seen["peak"]["n"]) == (201.0, 2.0)
    assert (res.e, res.n) == (201.0, 2.0)                     # the answer is not moved


def _stub_tabpfn(monkeypatch):
    """A fake `tabpfn` package: TabPFNClassifier is a scikit-learn logistic regression that records its arguments."""
    import sys
    import types
    from sklearn.linear_model import LogisticRegression

    class TabPFNClassifier(LogisticRegression):
        def __init__(self, device="cpu", random_state=0, n_estimators=8):
            super().__init__(max_iter=500)
            self.device, self.random_state, self.n_estimators = device, random_state, n_estimators

    mod = types.ModuleType("tabpfn")
    mod.TabPFNClassifier = TabPFNClassifier
    monkeypatch.setitem(sys.modules, "tabpfn", mod)


def test_tabpfn_gate_model_trains_predicts_warns_and_is_never_saved(tmp_path, monkeypatch):
    import numpy as np
    import pandas as pd
    import pytest
    from geoloc.confidence.model import ConfidenceModel, cross_val_proba
    from geoloc.eval.benchmark import load_config
    _stub_tabpfn(monkeypatch)
    cfg = load_config("configs/default.yaml", dataset="thermal_uav")
    ccfg = {**cfg["confidence"], "model": "tabpfn", "tabpfn": {"device": "cpu", "n_estimators": 4}}
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(120, 3)), columns=list("abc"))
    y = np.where(X.a > 0, 0, 4)
    with pytest.warns(UserWarning, match="evaluation only"):
        m = ConfidenceModel(ccfg, cfg["scoring"]).fit(X, y)
    P = m.predict_proba(X)
    assert P.shape == (120, 5) and np.allclose(P.sum(1), 1) and (P[:, 0].argmax() >= 0)
    assert m.calibrated.startswith("isotonic")
    est = m.estimator.calibrated_classifiers_[0].estimator
    assert (est.device, est.n_estimators, est.random_state) == ("cpu", 4, 0)
    with pytest.raises(ValueError, match="never saved"):
        m.save(tmp_path / "gate.pkl")
    assert not (tmp_path / "gate.pkl").exists()
    groups = np.array(list("ab") * 60)
    assert np.isfinite(cross_val_proba(X, y, groups, ccfg, cfg["scoring"])).all()


