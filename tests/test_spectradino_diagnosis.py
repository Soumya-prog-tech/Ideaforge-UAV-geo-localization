"""The small helper of the SpectraDINO-T diagnosis: the cosine at a placement (scripts/feature_check.py)."""

import numpy as np

from scripts.feature_check import cells_cos


def test_cells_cos_is_the_mean_cosine_of_the_valid_cells_and_nan_off_the_window():
    class Win:
        features = np.zeros((4, 4, 2), np.float32)
        valid = np.ones((4, 4), bool)
    Win.features[..., 0] = 1.0
    q = np.zeros((2, 2, 2), np.float32)
    q[..., 0] = 1.0
    ok = np.array([[True, True], [True, False]])
    assert cells_cos(q, ok, Win, 1, 1, 2) == 1.0
    assert np.isnan(cells_cos(q, ok, Win, 3, 3, 2))
