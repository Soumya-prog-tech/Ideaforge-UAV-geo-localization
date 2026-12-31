"""Step 5 confidence: features, labels, model, out-of-fold probabilities (synthetic signals)."""

import numpy as np
import pandas as pd
import pytest

from geoloc.confidence.features import band_points, error_bands, feature_columns, feature_frame
from geoloc.confidence.model import ConfidenceModel, calibration_metrics, cross_val_proba

SCORING = {"bins": [{"max_error_m": 100, "points": 8}, {"max_error_m": 250, "points": 4},
                    {"max_error_m": 500, "points": 2}],
           "beyond_points": -4, "no_match_points": 0}
CCFG = {"model": "gbm", "features": ["coarse", "verify", "context"],
        "gbm": {"max_depth": 3, "learning_rate": 0.1, "max_iter": 100, "min_samples_leaf": 5,
                "l2_regularization": 1.0},
        "logreg": {"C": 1.0}, "calibration": "isotonic", "calibration_cv": 3}


def synthetic(n=600, seed=0):
    """Verified images with many inliers are right (< 100 m); the rest mostly far off."""
    rng = np.random.default_rng(seed)
    good = rng.random(n) < 0.5
    inl = np.where(good, rng.integers(40, 400, n), rng.integers(0, 15, n))
    err = np.where(good, rng.uniform(0, 90, n), rng.uniform(600, 3000, n))
    mid = rng.random(n) < 0.08                         # a few medium errors
    err[mid] = rng.uniform(110, 480, mid.sum())
    sig = pd.DataFrame({"s1": rng.uniform(0.2, 0.7, n), "z": rng.normal(2, 1, n),
                        "v_inliers": inl, "v_verified": (inl >= 15).astype(float),
                        "v_rotation_deg": rng.normal(0, 3, n), "agl": rng.uniform(300, 600, n),
                        "region_group": rng.choice(["a", "b", "c"], n)})
    sig.loc[rng.random(n) < 0.1, "z"] = np.nan        # missing values
    return sig, err


def test_error_bands_half_open_edges():
    assert error_bands([0, 99.9, 100, 249.9, 250, 500, 1e6], SCORING).tolist() == \
        [0, 0, 1, 1, 2, 3, 3]
    assert band_points(SCORING).tolist() == [8, 4, 2, -4]


def test_feature_frame_transforms_and_missing_columns():
    sig = pd.DataFrame({"v_inliers": [0, 99], "v_rotation_deg": [-5.0, 3.0]})
    X = feature_frame(sig, ["verify", "context"])
    assert list(X.columns) == feature_columns(["verify", "context"])
    assert X.v_inliers.tolist() == pytest.approx([0.0, np.log(100)])
    assert X.v_rotation_deg.tolist() == [5.0, 3.0]
    assert X.agl.isna().all()                          # absent signal -> NaN column
    with pytest.raises(ValueError):
        feature_columns(["nope"])


@pytest.mark.parametrize("kind", ["gbm", "logreg"])
def test_model_separates_right_from_wrong(kind, tmp_path):
    sig, err = synthetic()
    X, y = feature_frame(sig, CCFG["features"]), error_bands(err, SCORING)
    m = ConfidenceModel({**CCFG, "model": kind}, SCORING).fit(X, y)
    P = m.predict_proba(X)
    assert P.shape == (len(X), 4) and np.allclose(P.sum(1), 1)
    good = err < 100
    assert P[good, 0].mean() > 0.7 and P[~good, 0].mean() < 0.3
    m.save(tmp_path / "m.pkl")
    assert np.allclose(ConfidenceModel.load(tmp_path / "m.pkl").predict_proba(X), P)


def test_unseen_band_gets_zero_and_single_band_is_constant():
    sig, err = synthetic()
    err = np.where(err < 100, err, 2000.0)             # no 100-500 m errors at all
    X, y = feature_frame(sig, CCFG["features"]), error_bands(err, SCORING)
    P = ConfidenceModel(CCFG, SCORING).fit(X, y).predict_proba(X)
    assert np.all(P[:, 1:3] == 0)
    P1 = ConfidenceModel(CCFG, SCORING).fit(X, np.zeros(len(X), int)).predict_proba(X)
    assert np.all(P1[:, 0] == 1)


def test_cross_val_proba_is_out_of_group_and_metrics():
    sig, err = synthetic()
    X, y = feature_frame(sig, CCFG["features"]), error_bands(err, SCORING)
    P = cross_val_proba(X, y, sig.region_group, CCFG, SCORING)
    assert not np.isnan(P).any() and np.allclose(P.sum(1), 1)
    m, rel = calibration_metrics(P, y, SCORING, n_bins=5)
    assert m["auc_positive"] > 0.9 and rel.n.sum() == len(y)
