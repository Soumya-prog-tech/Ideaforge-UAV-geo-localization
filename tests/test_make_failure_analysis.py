"""scripts/make_failure_analysis.py: the pure parts (outcome taxonomy, bands, fixed example rule, harness tables); no GPU, no benchmark runs."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import make_failure_analysis as M                                 # noqa: E402


def frame(**k):
    base = dict(name="a", coarse_err_m=4.0, ans_ship=True, points_if_answered=10.0, v_verified=True, top10_err_m=5.0, E_ship=9.0, p_ship=0.95)
    base.update(k)
    return base


def test_harness_band_edges():
    assert [M.harness_band(a) for a in (0, 299.9, 300, 999, 1000, 1999, 2000, 5000)] == ["0-300 m", "0-300 m", "300-1000 m", "300-1000 m", "1000-2000 m", "1000-2000 m", ">=2000 m", ">=2000 m"]


def test_every_frame_gets_exactly_one_outcome():
    d = pd.DataFrame([frame(name="correct"), frame(name="wrong", points_if_answered=-20.0),
                      frame(name="gate", ans_ship=False), frame(name="unver", ans_ship=False, v_verified=False),
                      frame(name="miss", ans_ship=False, points_if_answered=-20.0, top10_err_m=900.0),
                      frame(name="wcand", ans_ship=False, points_if_answered=-20.0, top10_err_m=50.0)])
    out = M.classify(d).set_index("name").outcome.to_dict()
    assert out == {"correct": "correct", "wrong": "wrong", "gate": "gate_caution", "unver": "unverified", "miss": "coarse_miss", "wcand": "wrong_candidate"}
    assert set(out.values()) == set(M.OUTCOMES)


def test_example_rule_is_by_quantile_of_expected_score_and_is_deterministic():
    d = M.classify(pd.DataFrame([frame(name=f"g{i}", ans_ship=False, E_ship=-float(i)) for i in range(9)]))
    a = M.pick_examples(d, {"gate_caution": 3}).name.tolist()
    assert a == M.pick_examples(d.sample(frac=1, random_state=3), {"gate_caution": 3}).name.tolist()           # independent of the row order
    assert len(a) == 3 and a[1] == "g4"                                                                         # the median-confidence frame is among them
    assert M.pick_examples(d, {"coarse_miss": 2}).empty                                                         # no frame of that type: nothing picked


def test_table_by_counts_and_points_share():
    d = M.classify(pd.DataFrame([frame(name="a", g="x"), frame(name="b", g="x", points_if_answered=-20.0), frame(name="c", g="x", ans_ship=False, v_verified=False)]))
    t = M.table_by(d, "g", ["x", "none"]).set_index("group")
    assert t.loc["x", "n"] == 3 and t.loc["x", "answered"] == 2 and t.loc["x", "wrong"] == 1 and abs(t.loc["x", "points_share"] - (10 - 20) / 30) < 1e-9
    assert t.loc["none", "n"] == 0


def test_harness_outcome_table_from_results_and_score(tmp_path):
    (tmp_path / "results.csv").write_text("filename,status,lat,lon,confidence\na,match,1,1,1\nb,no_match,,,\nc,match,1,1,1\n")
    (tmp_path / "score.json").write_text(json.dumps({"per_image": [{"filename": "a", "alt": 100, "points": 10}, {"filename": "b", "alt": 350, "points": 0}, {"filename": "c", "alt": 120, "points": -20}]}))
    t = M.harness_outcome_table(tmp_path / "results.csv", tmp_path / "score.json").set_index("group")
    assert t.loc["0-300 m", "n"] == 2 and t.loc["0-300 m", "wrong"] == 1 and t.loc["300-1000 m", "declined"] == 1 and t.loc["1000-2000 m", "n"] == 0


def test_md_table_prints_counts_as_integers_and_missing_as_dash():
    t = pd.DataFrame([{"group": "g", "n": 3.0, "answered": 2.0, "answer_rate": 0.6667, "wrong": 1.0}, {"group": "h", "n": 0}])
    md = M.md_table(t, [("group", "group"), ("n", "n"), ("answered", "answered"), ("answer_rate", "rate"), ("wrong", "wrong")])
    assert "| g | 3 | 2 | 66.7% | 1 |" in md and "| h | 0 | - | - | - |" in md


def test_the_pending_marker_is_present_without_an_evidence_run():
    assert "EVIDENCE RUN PENDING" in M.PENDING
