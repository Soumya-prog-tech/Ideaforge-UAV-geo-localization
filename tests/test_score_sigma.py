"""Scoring v2 (problem statement, sigma bands): geoloc.eval.score in sigma mode; the metres mode
(UAV-VisLoc) must not change."""

import copy

import numpy as np
import pandas as pd
import pytest
from pyproj import Geod

from geoloc.confidence.features import band_points, error_bands
from geoloc.decide.decide import decide, expected_score
from geoloc.eval import score as S
from geoloc.eval.benchmark import load_config

CFG = load_config("configs/default.yaml")
METRES = CFG["scoring"]
SIGMA = {**copy.deepcopy(METRES), "mode": "sigma"}
F_COMP = 196.4                      # the PS example: sigma ~ 17 m at h = 1000 m


def sig(h, f=F_COMP):
    return float(S.sigma_m(h, f, SIGMA))


def test_config_defaults_are_the_official_table():
    s = CFG["scoring"]
    assert s["mode"] == "metres"                             # UAV-VisLoc keeps its metre bands
    sg = s["sigma"]
    assert (sg["floor_m"], sg["gsd_mult"], sg["min_altitude_m"]) == (8, 3, 100)
    assert [(b["max_sigma"], b["points"]) for b in sg["bands"]] == [(1, 10), (2, 6), (4, 3), (8, 0)]
    assert (sg["beyond_points"], sg["no_match_points"], sg["boundary"]) == (-20, 0, "inclusive")
    assert sg["camera"] == "dataset" and sg["competition_f_px"] == 196.4
    thermal = load_config("configs/default.yaml", dataset="thermal_uav")["scoring"]
    assert thermal["mode"] == "sigma" and thermal["truth"] == {"lat": "gnss_lat", "lon": "gnss_lon"}
    assert METRES["truth"] == {"lat": "lat", "lon": "lon"}


def test_sigma_formula_ps_example_and_the_altitude_floor():
    assert float(S.gsd_m(1000, F_COMP, SIGMA)) == pytest.approx(5.09, abs=0.01)
    assert sig(1000) == pytest.approx(17.3, abs=0.1)         # PS: GSD ~ 5.09 m, sigma ~ 17.3 m
    assert sig(1000) == pytest.approx(np.sqrt(8**2 + (3 * 1000 / F_COMP) ** 2))
    assert sig(50) == sig(100) == sig(0)                     # h_eff = max(h, 100)
    assert float(S.gsd_m(50, F_COMP, SIGMA)) == pytest.approx(100 / F_COMP)
    assert sig(100) == pytest.approx(8.1, abs=0.05)          # table of docs/ps_v2_implications.md
    assert sig(3000) == pytest.approx(46.5, abs=0.1)
    # Thermal-UAV M4T: f = 2005 px, sigma ~ 8.0 m at 300 m
    assert sig(300, 2005.4) == pytest.approx(8.01, abs=0.01)
    s = S.sigma_m(np.array([100.0, 1000.0]), np.array([F_COMP, F_COMP]), SIGMA)
    assert s.shape == (2,) and s[1] > s[0]                   # vectorised


def test_ps_example_points():
    s = sig(1000)
    pts, band = S.points_for_error(S.error_units([17.0, 139.0], [s, s], SIGMA), SIGMA)
    assert pts.tolist() == [10.0, -20.0] and band.tolist() == ["<=1s", ">8s"]


@pytest.mark.parametrize("k, expected", [(1, 10), (2, 6), (4, 3), (8, 0)])
def test_boundaries_are_inclusive_and_the_better_band_wins(k, expected):
    s = sig(300, 2005.4)
    assert S.points_for_error(k * s / s, SIGMA)[0].item() == expected      # exactly k sigma
    just_above = S.points_for_error(np.nextafter(float(k), 10.0), SIGMA)[0].item()
    assert just_above == {1: 6, 2: 3, 4: 0, 8: -20}[k]                       # next band down


def test_bands_cover_the_range_and_nan_is_beyond():
    err = np.array([0.0, 0.99, 1.0, 1.01, 2.0, 3.9, 4.0, 7.99, 8.0, 8.01, 1e9, np.nan])
    pts, _ = S.points_for_error(err, SIGMA)
    assert pts.tolist() == [10, 10, 10, 6, 6, 3, 3, 0, 0, -20, -20, -20]
    assert error_bands(err, SIGMA).tolist() == [0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4]
    assert band_points(SIGMA).tolist() == [10, 6, 3, 0, -20]


def test_labels_keys_and_the_oracle():
    assert S.band_labels(SIGMA) == ["<=1s", "1-2s", "2-4s", "4-8s", ">8s"]
    assert S.band_keys(SIGMA) == ["le1s", "1s_2s", "2s_4s", "4s_8s", "gt8s", "no_match"]
    err = np.array([0.5, 3.0, 4.0, 4.5, 9.0, np.nan])
    assert S.earns_points(err, SIGMA).tolist() == [True, True, True, False, False, False]  # <= 4 sigma


def test_score_errors_table_and_no_match():
    s = np.array([10.0, 10.0, 10.0, 10.0])
    t = S.score_errors([10.0, 25.0, 90.0, 5.0], s, SIGMA, answered=[True, True, True, False])
    assert t.points.tolist() == [10, 3, -20, 0]
    assert t.band.tolist() == ["<=1s", "2-4s", ">8s", "no_match"]
    assert t.err_sigma.tolist() == [1.0, 2.5, 9.0, 0.5]


def test_accuracy_score_counts_no_match_and_floors_at_zero():
    assert S.accuracy_score([10, 10, 10, 10], SIGMA) == 1.0
    assert S.accuracy_score([10, 6, 0, 0], SIGMA) == pytest.approx(16 / 40)
    assert S.accuracy_score([10, 0, 0, 0], SIGMA) == pytest.approx(0.25)      # no match counts in N
    assert S.accuracy_score([10, -20, 0], SIGMA) == 0.0                       # negative -> 0
    assert S.accuracy_score([-20, -20], SIGMA) == 0.0
    assert S.final_score([10, 6, 0, 0], SIGMA) == pytest.approx(60 * 0.4)
    assert np.isnan(S.accuracy_score([], SIGMA))


def test_policy_metrics_in_sigma_mode():
    err_sigma = np.array([0.5, 1.5, 3.0, 9.0, 0.2])
    err_m = err_sigma * 10
    answer = np.array([True, True, True, True, False])
    m = S.policy_metrics(answer, err_sigma, SIGMA, error_m=err_m)
    assert m["points_total"] == 10 + 6 + 3 - 20 and m["points_per_image"] == pytest.approx(-1 / 5)
    assert (m["n_le1s"], m["n_1s_2s"], m["n_2s_4s"], m["n_4s_8s"], m["n_gt8s"], m["n_no_match"]) == \
        (1, 1, 1, 0, 1, 1)
    assert m["wrong_n"] == 1 and m["wrong_rate"] == pytest.approx(0.25)
    assert m["err_median_answered_m"] == pytest.approx(np.median([5, 15, 30, 90]))   # metres
    assert m["acc_score"] == 0.0 and m["final_score"] == 0.0                  # total -1 -> floor
    allx = S.policy_metrics(np.ones(5, bool), np.array([0.5] * 5), SIGMA)
    assert allx["acc_score"] == 1.0 and allx["final_score"] == 60.0


def test_sigma_columns_use_the_dataset_or_the_competition_camera():
    cams = {"M4T_IR": {"hfov_deg": 35.4, "width_px": 1280, "height_px": 1024},
            "other": {"hfov_deg": 60.0, "width_px": 640, "height_px": 512}}
    df = pd.DataFrame({"agl": [300.0, 50.0, 1000.0], "camera_id": ["M4T_IR", "M4T_IR", "other"]})
    t = S.sigma_columns(df, cams, SIGMA)
    f_m4t = 640 / np.tan(np.radians(17.7))
    assert t.gsd_m.iloc[0] == pytest.approx(300 / f_m4t)
    assert t.sigma_m.iloc[0] == pytest.approx(8.01, abs=0.01)
    assert t.gsd_m.iloc[1] == pytest.approx(100 / f_m4t)                     # the 100 m floor
    assert t.sigma_comp_m.iloc[2] == pytest.approx(sig(1000))                # competition f
    assert t.sigma_m.iloc[2] == pytest.approx(np.sqrt(64 + (3 * 1000 / (320 / np.tan(np.radians(30)))) ** 2))
    comp = {**SIGMA, "sigma": {**SIGMA["sigma"], "camera": "competition"}}
    assert S.sigma_columns(df, cams, comp).sigma_m.tolist() == t.sigma_comp_m.tolist()
    named = {**SIGMA, "sigma": {**SIGMA["sigma"], "camera": "other"}}
    assert S.sigma_columns(df, cams, named).gsd_m.iloc[0] == pytest.approx(300 / (320 / np.tan(np.radians(30))))
    with pytest.raises(ValueError, match="camera"):
        S.focal_px(["x"], cams, {**SIGMA, "sigma": {**SIGMA["sigma"], "camera": "nope"}})


def test_decide_in_sigma_mode_answers_iff_p_is_above_two_thirds():
    d_cfg = {"min_expected_score": 0.0}
    for p, ans in ((0.70, True), (0.67, True), (0.66, False), (0.30, False)):
        P = np.array([[p, 0, 0, 0, 1 - p]])                  # only "<= 1 sigma" or "> 8 sigma"
        assert expected_score(P, SIGMA)[0] == pytest.approx(10 * p - 20 * (1 - p))
        assert bool(decide(P, None, d_cfg, SIGMA).answer.iloc[0]) is ans
    # the 4-8 sigma band costs nothing, so its probability only helps
    P = np.array([[0.4, 0.0, 0.0, 0.4, 0.2]])                # E = 4 + 0 - 4 = 0 -> not > 0
    assert not decide(P, None, d_cfg, SIGMA).answer.iloc[0]
    P = np.array([[0.4, 0.0, 0.0, 0.5, 0.1]])                # E = 4 - 2 = 2 > 0
    assert decide(P, None, d_cfg, SIGMA).answer.iloc[0]
    # the metres table keeps the old threshold: 8 p - 4 (1 - p) > 0 iff p > 1/3
    Pm = np.array([[0.34, 0, 0, 0.66]])
    assert decide(Pm, None, d_cfg, METRES).answer.iloc[0]


def test_hit_within_sigma_on_a_synthetic_candidate_table():
    lat0, lon0 = 28.0, 113.0
    truth = pd.DataFrame({"name": ["a", "b", "c"], "lat": lat0, "lon": lon0,
                          "sigma_m": [10.0, 10.0, 20.0]})
    offs = {"a": [50, 5], "b": [95, 500], "c": [1000]}       # metres north of the truth, by rank
    rows = []
    for n, v in offs.items():
        for r, d in enumerate(v, 1):
            lon, lat, _ = Geod(ellps="WGS84").fwd(lon0, lat0, 0.0, d)
            rows.append({"name": n, "rank": r, "latitude": lat, "longitude": lon, "score": 1.0})
    cands = pd.DataFrame(rows)
    h = S.hit_within_sigma(cands, truth, ks=[1, 10], mults=[1, 4, 8])
    # best of top-1: a 50 m (5.0 s), b 95 m (9.5 s), c 1000 m (50 s); top-10: a 5 m (0.5 s)
    assert h.loc[1].to_dict() == {"within_1s": 0.0, "within_4s": 0.0,
                                  "within_8s": pytest.approx(1 / 3)}      # only a (5 sigma)
    assert h.loc[10, "within_1s"] == pytest.approx(1 / 3)    # a only
    assert h.loc[10, "within_8s"] == pytest.approx(1 / 3)    # b: min(95, 500) = 95 m = 9.5 sigma
    assert S.hit_within_sigma(cands[cands.name == "a"], truth, [10], [1]).loc[10, "within_1s"] \
        == pytest.approx(1 / 3)                              # images without candidates miss
    best = S.top_k_min_error_m(cands, truth, 10)
    assert best[:2] == pytest.approx([5.0, 95.0], abs=0.01) and best[2] == pytest.approx(1000, abs=0.01)


def test_hit_boundary_is_closed():
    truth = pd.DataFrame({"name": ["a"], "lat": 28.0, "lon": 113.0, "sigma_m": [100.0]})
    lon, lat, _ = Geod(ellps="WGS84").fwd(113.0, 28.0, 0.0, 100.0)
    c = pd.DataFrame({"name": ["a"], "rank": [1], "latitude": lat, "longitude": lon, "score": 1.0})
    err = float(S.geodesic_m(28.0, 113.0, lat, lon))
    t = truth.assign(sigma_m=err)                            # error exactly 1 sigma
    assert S.hit_within_sigma(c, t, [1], [1]).loc[1, "within_1s"] == 1.0


# ---- the metres mode (UAV-VisLoc) is unchanged -------------------------------------------------

def test_metres_mode_is_unchanged():
    assert S.scoring_mode(METRES) == "metres" and S.scoring_unit(METRES) == "m"
    pts, band = S.points_for_error(np.array([99.9, 100.0, 249.9, 250.0, 499.9, 500.0, np.nan]), METRES)
    assert pts.tolist() == [8, 4, 4, 2, 2, -4, -4]           # half-open: an edge takes the next band
    assert band.tolist() == ["<100", "100-250", "100-250", "250-500", "250-500", ">=500", ">=500"]
    assert S.band_keys(METRES) == ["lt100", "100_250", "250_500", "gt500", "no_match"]
    assert S.band_labels(METRES) == ["<100", "100-250", "250-500", ">=500"]
    assert error_bands(np.array([100.0, 99.0]), METRES).tolist() == [1, 0]
    assert band_points(METRES).tolist() == [8, 4, 2, -4]
    m = S.policy_metrics([True, True, False], [50.0, 600.0, 10.0], METRES)
    assert m["points_total"] == 4 and m["wrong_n"] == 1 and "acc_score" not in m
    assert (m["n_lt100"], m["n_gt500"], m["n_no_match"]) == (1, 1, 1)
    assert S.scoring_tag(METRES) == "metres_v0" and S.scoring_tag(SIGMA) == "sigma_v2"
    with pytest.raises(ValueError, match="mode"):
        S.scoring_mode({"mode": "bogus"})
    with pytest.raises(ValueError, match="reports in metres"):
        S.require_metres(SIGMA, "x")
    S.require_metres(METRES, "x")


def test_score_rows_in_sigma_mode_needs_the_truth_sigma():
    truth = pd.DataFrame({"name": ["a", "b"], "lat": [28.0, 28.0], "lon": [113.0, 113.0],
                          "sigma_m": [10.0, 10.0]})
    lon, lat, _ = Geod(ellps="WGS84").fwd(113.0, 28.0, 0.0, 15.0)
    pred = pd.DataFrame({"name": ["a", "b"], "status": ["matched", "no_match"],
                         "latitude": [lat, 28.0], "longitude": [lon, 113.0]})
    r = S.score_rows(pred, truth, SIGMA)
    assert r.points.tolist() == [6, 0] and r.band.tolist() == ["1-2s", "no_match"]
    o = S.oracle_rows(r, SIGMA)
    assert o.points.tolist() == [6, 10]
