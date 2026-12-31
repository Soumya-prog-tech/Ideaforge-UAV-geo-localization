"""Official sigma scoring of a bench run. Thin layer over geoloc.eval.score (one scoring code in the project).

    sigma = sigma_m(alt, f_px)                     # sqrt(8^2 + (3 GSD)^2) m, GSD = max(alt, 100) / f
    s = score(err_m, sigma, answered)             # per frame: err_sigma, band, points
    accuracy(points)                              # total points / (10 N)

Bands (an error exactly on an edge takes the better band): <= 1 sigma +10, <= 2 sigma +6, <= 4 sigma +3, <= 8 sigma 0,
beyond 8 sigma -20, no match 0. The bands are fixed here (OFFICIAL), not read from the experiment: an experiment can change
the pipeline, never the scoring. tests/test_bench.py checks that OFFICIAL equals the scoring of configs/serve/r3.yaml.
"""

import numpy as np
import pandas as pd

from geoloc.eval import score as S

OFFICIAL = {
    "mode": "sigma",
    "sigma": {
        "floor_m": 8, "gsd_mult": 3, "min_altitude_m": 100, "boundary": "inclusive",
        "bands": [{"max_sigma": 1, "points": 10}, {"max_sigma": 2, "points": 6},
                  {"max_sigma": 4, "points": 3}, {"max_sigma": 8, "points": 0}],
        "beyond_points": -20, "no_match_points": 0, "final_scale": 60,
    },
}
MAX_POINTS = 10
EARNS_SIGMA = 4.0          # the widest band that still earns points (+3)


def focal_px(cam_fx, cam_fy) -> np.ndarray:
    """f of the prepared frame, as the serve path uses it: (fx + fy) / 2 (geoloc.serve.row.lens_model)."""
    return (np.asarray(cam_fx, float) + np.asarray(cam_fy, float)) / 2


def sigma_m(alt_m, f_px) -> np.ndarray:
    return S.sigma_m(alt_m, f_px, OFFICIAL)


def score(err_m, sigma, answered=None) -> pd.DataFrame:
    """Per frame: err_m, err_sigma, band ('<=1s', '1-2s', '2-4s', '4-8s', '>8s' or 'no_match'), points. A frame without a position
    (err_m NaN) that is marked answered falls in the beyond band, so pass answered = has a position."""
    return S.score_errors(err_m, sigma, OFFICIAL, answered=answered)


def accuracy(points) -> float:
    """Total points / (10 N) (floored at 0, as geoloc.eval.score.accuracy_score); NaN for no frame."""
    return S.accuracy_score(points, OFFICIAL)


def final_score_60(points) -> float:
    return S.final_score(points, OFFICIAL)
