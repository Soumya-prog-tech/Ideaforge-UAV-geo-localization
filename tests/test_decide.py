"""Step 6 decide: expected-score rule, availability floors, reasons, output rows."""

import numpy as np
import pandas as pd

from geoloc.decide.decide import decide, expected_score, p_positive, predictions_frame
from geoloc.io.output import validate_predictions

SCORING = {"bins": [{"max_error_m": 100, "points": 8}, {"max_error_m": 250, "points": 4},
                    {"max_error_m": 500, "points": 2}],
           "beyond_points": -4, "no_match_points": 0, "min_answer_rate": {}}
DCFG = {"min_expected_score": 0.0}
# P(<100), P(100-250), P(250-500), P(beyond)
P = np.array([[0.9, 0.05, 0.0, 0.05],     # E = 7.2 + 0.2 - 0.2 = +7.2
              [0.2, 0.0, 0.0, 0.8],       # E = 1.6 - 3.2 = -1.6
              [1 / 3, 0.0, 0.0, 2 / 3],   # E = 0 exactly: not > 0 -> no match
              [0.1, 0.1, 0.1, 0.7]])      # E = 0.8 + 0.4 + 0.2 - 2.8 = -1.4


def test_expected_score_and_p_positive():
    assert np.allclose(expected_score(P, SCORING), [7.2, -1.6, 0.0, -1.4])
    assert np.allclose(p_positive(P), [0.95, 0.2, 1 / 3, 0.3])


def test_rule_answers_only_positive_expected_score():
    d = decide(P, None, DCFG, SCORING)
    assert d.answer.tolist() == [True, False, False, False]
    assert not d.floor_applied.any()
    assert d.reason[0].endswith("answer") and d.reason[1].endswith("no match")


def test_threshold_moves_the_cut():
    d = decide(P, None, {"min_expected_score": -1.5}, SCORING)
    assert d.answer.tolist() == [True, False, True, True]


def test_availability_floor_answers_best_expected_score_first():
    scoring = {**SCORING, "min_answer_rate": {"low": 0.75}}
    groups = ["low", "low", "low", "low"]
    d = decide(P, groups, DCFG, scoring)
    # 1 answered by the rule, the floor needs ceil(0.75 * 4) = 3: add E = 0.0 then -1.4
    assert d.answer.tolist() == [True, False, True, True]
    assert d.floor_applied.tolist() == [False, False, True, True]
    assert "availability floor 75% of group low (#1" in d.reason[2]


def test_floor_ignores_other_groups_and_nan_probabilities():
    scoring = {**SCORING, "min_answer_rate": {"mid": 1.0}}
    Pn = P.copy()
    Pn[3] = np.nan
    d = decide(Pn, ["low", "mid", "low", "mid"], DCFG, scoring)
    assert d.answer.tolist() == [True, True, False, False]     # NaN row is never answered
    assert d.reason[3] == "no confidence: no match"


def test_predictions_frame_validates():
    d = decide(P, None, DCFG, SCORING)
    pred = predictions_frame([f"{i}.JPG" for i in range(4)], [30.0] * 4, [120.0] * 4, d)
    validate_predictions(pred, expected_names=pred.name)
    assert pred.status.tolist() == ["matched", "no_match", "no_match", "no_match"]
    assert pred.confidence.between(0, 1).all()
    assert isinstance(pred, pd.DataFrame) and pred.latitude.notna().all()
