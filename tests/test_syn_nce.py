"""Competition rehearsal helpers (scripts/syn_nce.py): the spatial split, the accept rule, the Q4-bar table code."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import syn_nce as S          # noqa: E402


def test_block_split_is_deterministic_spatial_and_about_20_percent():
    xs, ys = np.meshgrid(np.arange(0, 6000, 250.0), np.arange(0, 4000, 250.0))
    blocks = S.block_ids(xs.ravel(), ys.ravel())
    a = [S.is_val_block(b) for b in blocks]
    assert a == [S.is_val_block(b) for b in blocks]                              # stable
    assert 0.1 < np.mean(a) < 0.3
    assert S.block_ids([10.0, 240.0, 260.0], [10.0, 10.0, 10.0]).tolist() == ["syn_0_0", "syn_0_0", "syn_1_0"]   # frames of one 250 m block share the split


def test_accept_rule_needs_two_points_of_r1_and_no_top10_drop():
    assert S.rule_accepts(90.0, 97.0, 88.0, 97.0)
    assert not S.rule_accepts(89.9, 97.0, 88.0, 97.0)             # 1.9 points: no
    assert not S.rule_accepts(95.0, 96.9, 88.0, 97.0)             # top-10 dropped: no
    assert not S.rule_accepts(100.0, 100.0, 100.0, 100.0)         # saturated: nothing to gain, keep the Thermal-UAV W


def test_cluster_ci_is_zero_for_identical_runs_and_signed_for_a_gain():
    a = np.array([1, 0, 1, 1, 0, 0, 1, 0], float)
    cl = np.array(list("aabbccdd"))
    assert S.cluster_ci(a, a, cl) == (0.0, 0.0, 0.0)
    d, lo, hi = S.cluster_ci(a, np.ones(8), cl)
    assert d == 0.5 and lo <= d <= hi

