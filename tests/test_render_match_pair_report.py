"""scripts/analysis/render_match_pair_report.py: the held-out set, the paired table and the view counts on a synthetic pair of runs."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "analysis"))
import render_match_pair_report as P  # noqa: E402


def runs(tmp_path):
    n = 8
    fn = [f"f{i}.png" for i in range(n)]
    base = pd.DataFrame({"filename": fn, "alt": [150, 300, 700, 900, 1300, 1500, 2100, 2500], "has_position": True,
                         "answered": [True] * 6 + [False, True], "points": [8, 8, 4, 8, 2, 8, 0, -4],
                         "points_if_answered": [8, 8, 4, 8, 2, 8, 4, -4], "err_sigma": [0.5, 0.8, 1.5, 0.2, 3, 0.9, 1.2, 50],
                         "t_verify": [1.0, 2.0, 1.5, 1.0, 3.0, 2.0, 4.0, 5.0], "verify_best": [0, 0, 1, 0, 0, 0, np.nan, 0]})
    b = base.copy()
    b["points"] = [8, 8, 8, 8, 2, 4, 4, -4]
    b["answered"] = [True] * 8
    b["sig_v_render_match"] = [0, 1, 1, 0, 0, 1, 1, 0]
    for name, df in (("A", base), ("B", b)):
        (tmp_path / name).mkdir()
        df.to_parquet(tmp_path / name / "per_image.parquet", index=False)
    return tmp_path / "A", tmp_path / "B", fn


def test_heldout_is_30_blocks_from_a_seeded_permutation():
    rg = pd.Series([f"E{i}_N{j}" for i in range(10) for j in range(9)] * 2)
    hb = P.heldout_blocks(rg)
    assert len(hb) == 30 and hb == P.heldout_blocks(rg.sample(frac=1, random_state=3))      # order of the rows does not matter


def test_pair_table_counts(tmp_path):
    a, b, _ = runs(tmp_path)
    A, B = P.load_run(a), P.load_run(b)
    t = P.pair_table(A, B).set_index("band")
    r = t.loc["all"]
    assert r.points_a == 34 and r.points_b == 38 and r.net == 4
    assert r.gained == 2 and r.gained_pts == 8 and r.lost == 1 and r.lost_pts == -4
    assert r.wrong_a == 1 and r.wrong_b == 1 and r.answered_a == 7 and r.answered_b == 8
    assert r.perfect_gate_a == 42                # max(points_if_answered, 0) over frames with a position: 8+8+4+8+2+8+4
    assert r.within_1sigma_pct_a == 50.0
    assert r.kept_photo_b == 3 and r.kept_canvas_b == 4 and r.answered_photo_b == 4      # f6 has no verified best: not in kept_*
    assert t.loc["2000+"].n == 2 and t.loc["100-600"].t_verify_max_s_a == 2.0


def test_report_writes_every_set(tmp_path):
    a, b, fn = runs(tmp_path)
    meta = pd.DataFrame({"filename": fn, "region_group": [f"E{i}_N0" for i in range(8)]})
    split = pd.DataFrame({"filename": fn, "split": ["dev"] * 5 + ["test"] * 3})
    md = P.report(a, b, meta, split, tmp_path / "out")
    assert "### all (n 8)" in md and "### render_match_dev (n 5)" in md and "### render_match_test (n 3)" in md and "### heldout" in md
    assert (tmp_path / "out" / "pair_render_match_test.csv").is_file()
