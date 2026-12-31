"""Evaluation harness: scoring bands, geodesic distance, priors, validator (synthetic data)."""

import numpy as np
import pandas as pd
import pytest

from geoloc.eval.priors import disc_coverage, offset_points, sample_offsets
from geoloc.eval.report import agl_band
from geoloc.eval.score import (answer_everything_rows, geodesic_m, oracle_rows,
                               points_for_error, recall_at_k, score_rows, summarize)
from geoloc.io.output import COLUMNS, PredictionError, validate_predictions

SCORING = {"bins": [{"max_error_m": 100, "points": 8}, {"max_error_m": 250, "points": 4},
                    {"max_error_m": 500, "points": 2}],
           "beyond_points": -4, "no_match_points": 0}


# ---- scoring ------------------------------------------------------------------------------

def test_band_edges_are_half_open():
    err = [0.0, 99.9, 100.0, 249.99, 250.0, 499.9, 500.0, 1e6]
    pts, band = points_for_error(err, SCORING)
    assert pts.tolist() == [8, 8, 4, 4, 2, 2, -4, -4]
    assert band.tolist() == ["<100", "<100", "100-250", "100-250", "250-500", "250-500",
                             ">=500", ">=500"]


def test_geodesic_known_values():
    # one degree of latitude at the equator on WGS84: 110574.39 m (standard value)
    assert geodesic_m(0.0, 0.0, 1.0, 0.0) == pytest.approx(110574.39, abs=0.01)
    # one degree of longitude on the equator: a * pi / 180 = 111319.49 m
    assert geodesic_m(0.0, 0.0, 0.0, 1.0) == pytest.approx(111319.49, abs=0.01)
    d = geodesic_m([30.0, np.nan], [120.0, 120.0], [30.0, 30.0], [120.0, 120.0])
    assert d[0] == 0.0 and np.isnan(d[1])


def _truth_pred(errors_m, statuses):
    """Truth at a fixed point; predictions offset due north by the given errors."""
    n = len(errors_m)
    truth = pd.DataFrame({"name": [f"i{k}" for k in range(n)], "lat": 30.0, "lon": 120.0})
    lat, lon = offset_points(truth.lat, truth.lon, np.zeros(n), np.asarray(errors_m, float))
    pred = pd.DataFrame({"name": truth.name, "status": statuses, "latitude": lat,
                         "longitude": lon, "confidence": 0.5})
    return truth, pred


def test_score_rows_and_summary():
    # 100.01, not 100: a geodesic round trip turns 100 into 99.99999 (edges: test above)
    truth, pred = _truth_pred([50, 99.9, 100.01, 300, 600, 40],
                              ["matched"] * 5 + ["no_match"])
    rows = score_rows(pred, truth, SCORING)
    assert rows.error_m.to_numpy() == pytest.approx([50, 99.9, 100.01, 300, 600, 40], abs=1e-6)
    assert rows.points.tolist() == [8, 8, 4, 2, -4, 0]
    assert rows.band.tolist()[-1] == "no_match"
    m = summarize(rows, SCORING)
    assert m["total_score"] == 18 and m["mean_score"] == pytest.approx(3.0)
    assert m["answer_rate"] == pytest.approx(5 / 6)
    assert m["accuracy_answered"] == pytest.approx(2 / 5)
    assert m["within_250m"] == pytest.approx(3 / 5) and m["within_500m"] == pytest.approx(4 / 5)
    assert m["error_p50_m"] == pytest.approx(100.01, abs=1e-6)
    # references on the same rows
    # oracle = answer iff it earns points: 8 + 8 + 4 + 2 + 8 (the 600 m row stays unanswered)
    assert summarize(oracle_rows(rows, SCORING), SCORING)["total_score"] == 30
    assert summarize(answer_everything_rows(rows, SCORING), SCORING)["total_score"] == 26


def test_recall_at_k():
    truth = pd.DataFrame({"name": ["a", "b", "c"], "lat": 30.0, "lon": 120.0})
    lat, lon = offset_points([30.0] * 4, [120.0] * 4, [0, 0, 90, 0], [500, 50, 200, 2000])
    cands = pd.DataFrame({"name": ["a", "a", "b", "b"], "rank": [1, 2, 1, 2],
                          "latitude": lat, "longitude": lon, "score": 1.0})
    r = recall_at_k(cands, truth, [1, 2], [100, 250])
    # a: rank 2 within 100; b: rank 1 within 250 only; c: no candidates
    assert r.loc[1, "within_100m"] == 0 and r.loc[2, "within_100m"] == pytest.approx(1 / 3)
    assert r.loc[1, "within_250m"] == pytest.approx(1 / 3)
    assert r.loc[2, "within_250m"] == pytest.approx(2 / 3)


def test_agl_band():
    bands = [{"name": "low", "min_m": 0, "max_m": 500}, {"name": "mid", "min_m": 500, "max_m": 1200}]
    assert agl_band([10, 499.9, 500, 1300], bands).tolist() == ["low", "low", "mid", "out_of_bands"]


# ---- priors -------------------------------------------------------------------------------

def test_prior_uniform_in_area():
    R = 5000.0
    az, d = sample_offsets(200_000, R, np.random.default_rng(0))
    assert d.max() <= R and d.min() >= 0
    assert d.mean() == pytest.approx(2 / 3 * R, rel=0.01)          # E[r] = 2R/3
    assert np.mean(d < R / 2) == pytest.approx(0.25, abs=0.005)    # area fraction (1/2)^2
    assert az.min() >= 0 and az.max() < 360


def test_prior_deterministic_and_exact_distance():
    a1, d1 = sample_offsets(100, 5000, np.random.default_rng(7))
    a2, d2 = sample_offsets(100, 5000, np.random.default_rng(7))
    assert np.array_equal(a1, a2) and np.array_equal(d1, d2)
    lat, lon = offset_points(np.full(100, 30.9), np.full(100, 120.1), a1, d1)
    assert geodesic_m(30.9, 120.1, lat, lon) == pytest.approx(d1, abs=1e-3)


def test_disc_coverage_full_and_half():
    # 10 m cells over a 2 km x 1 km strip; disc of 300 m inside -> pi r^2, on the edge -> half
    xs, ys = np.meshgrid(np.arange(5, 2000, 10.0), np.arange(5, 1000, 10.0))
    cells = np.column_stack([xs.ravel(), ys.ravel()])
    area = disc_coverage(np.array([[1000.0, 500.0], [0.0, 500.0]]), cells, 300.0, 100.0)
    assert area[0] == pytest.approx(np.pi * 300**2, rel=0.01)
    assert area[1] == pytest.approx(np.pi * 300**2 / 2, rel=0.02)


# ---- validator ----------------------------------------------------------------------------

def _good():
    return pd.DataFrame({"name": ["a", "b", "c"], "status": ["matched", "no_match", "no_match"],
                         "latitude": [30.0, np.nan, 31.0], "longitude": [120.0, np.nan, 121.0],
                         "confidence": [0.9, 0.1, 0.2]})


def test_validator_accepts_good_file():
    validate_predictions(_good(), expected_names=["a", "b", "c"])
    validate_predictions(_good(), expected_names=["a"], allowed_names=["a", "b", "c", "d"])


@pytest.mark.parametrize("mutate, message", [
    (lambda d: d.drop(columns="confidence"), "columns must be exactly"),
    (lambda d: d[["status", "name", "latitude", "longitude", "confidence"]], "columns must be"),
    (lambda d: d.assign(status=["matched", "maybe", "no_match"]), "status not in"),
    (lambda d: d.assign(latitude=[95.0, np.nan, 31.0]), "latitudes outside"),
    (lambda d: d.assign(longitude=[120.0, np.nan, 200.0]), "longitudes outside"),
    (lambda d: d.assign(latitude=["x", np.nan, 31.0]), "non-numeric values in latitude"),
    (lambda d: d.assign(latitude=[np.nan, np.nan, 31.0], longitude=[np.nan, np.nan, 121.0]),
     "matched rows without latitude"),
    (lambda d: d.assign(confidence=[1.5, 0.1, 0.2]), "confidences outside"),
    (lambda d: d.assign(longitude=[120.0, 5.0, 121.0]), "both set or both empty"),
    (lambda d: d.assign(name=["a", "a", "c"]), "duplicated names"),
    (lambda d: d.iloc[:2], "expected images missing"),
    (lambda d: d.assign(name=["a", "b", "zzz"]), "unknown names"),
])
def test_validator_errors(mutate, message):
    with pytest.raises(PredictionError, match=message):
        validate_predictions(mutate(_good()), expected_names=["a", "b", "c"])


def test_validator_reports_all_problems_at_once():
    bad = _good().assign(confidence=[1.5, 0.1, 0.2], name=["a", "a", "c"])
    with pytest.raises(PredictionError) as e:
        validate_predictions(bad, expected_names=["a", "b", "c"])
    assert len(e.value.problems) == 3  # confidence, duplicate, missing 'b'
    assert list(_good().columns) == COLUMNS
