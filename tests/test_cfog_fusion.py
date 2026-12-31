"""scripts/analysis/cfog_fusion.py: the verify-list rules and the early-exit check count (synthetic pools)."""

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

SPEC = importlib.util.spec_from_file_location("cfog_fusion", Path(__file__).resolve().parents[1] / "scripts/analysis/cfog_fusion.py")
F = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(F)


def pool(score, cfog, truth, checks=None, name="f.png"):
    cands = [{"rank": i + 1, "e": 1000.0 * i, "n": 0.0, "score": s, "cfog": c} for i, (s, c) in enumerate(zip(score, cfog))]
    return F.Pool(name, 500, cands, truth, checks or {}, None)


def test_z_fusion_is_the_served_rerank():
    from geoloc.coarse.cfog_rerank import fuse, zscore
    rng = np.random.default_rng(0)
    s, c = rng.normal(size=50), rng.normal(size=50)
    c[[3, 7]] = np.nan
    p = pool(s, c, [False] * 50)
    want = np.argsort(-fuse(zscore(s), zscore(c), 2.0), kind="stable")
    assert F.rule_z(p, 2.0, 50) == list(want) and len(F.rule_z(p, 2.0)) == 10


def test_union_keeps_the_dino_top_n_and_the_total():
    rng = np.random.default_rng(1)
    p = pool(np.linspace(1, 0, 30), rng.normal(size=30), [False] * 30)
    for total, n in ((10, 3), (12, 5)):
        lst = F.rule_union(p, 2.0, total, n)
        assert len(lst) == total and set(range(n)) <= set(lst)
        order = list(F.fused_order(p, 2.0))
        assert lst == [i for i in order if i in set(lst)]                       # verified in fused order


def test_rank_fusion_and_unscored_cfog():
    p = pool([3, 2, 1, 0], [np.nan, 0.1, 0.9, 0.5], [False] * 4)
    assert list(F.cfog_ranks(p)) == [4, 3, 1, 2]
    s = 1 / (10 + np.arange(1, 5)) + 1 / (10 + np.array([4, 3, 1, 2]))
    assert F.rule_rank(p, 1.0, 4) == list(np.argsort(-s, kind="stable"))


def test_margin_alpha_limits():
    assert F.margin_alpha(0.0, 2.0, 50.0, 1.0) == pytest.approx(2.0)          # small DINOv2 margin: full CFOG weight
    assert F.margin_alpha(3.0, 2.0, 50.0, 1.0) == pytest.approx(0.0, abs=1e-9)   # clear DINOv2 winner: DINOv2 alone
    assert F.margin_alpha(1.0, 2.0, 5.0, 1.0) == pytest.approx(1.0)
    assert F.margin_alpha(math.inf, 2.0, 1.0, 1.0) == 0.0


def test_position_and_early_exit_bounds():
    truth = [False, False, True, False]
    checks = {(0.0, 0.0): (10, True), (1000.0, 0.0): (45, False), (3000.0, 0.0): (60, True)}
    p = pool([4, 3, 2, 1], [0, 0, 0, 0], truth, checks)
    assert F.position(p, [0, 1, 2, 3]) == 3 and math.isnan(F.position(p, [0, 1]))
    assert F.checks_needed(p, [0, 1, 3, 2]) == (3, 3)          # 45 inliers but not verified: no exit; exit at the third
    assert F.checks_needed(p, [0, 2, 3]) == (2, 3)             # candidate 2 never checked: lower bound stops there
    assert F.checks_needed(p, []) == (0, 0)


def test_fit_recovers_a_planted_margin_rule():
    """CFOG helps only when the DINOv2 margin is small: the fit must give alpha > 0 there and ~0 for clear winners."""
    rng = np.random.default_rng(2)
    pools = []
    for k in range(60):
        s = np.sort(rng.normal(size=20))[::-1]
        c = rng.normal(size=20)
        if k % 2:                                    # small margin, truth at DINOv2 rank 15, CFOG finds it
            s[0] = s[1] + 0.01
            t = 14
            c[t] = 6.0
        else:                                        # clear winner is the truth, CFOG prefers a wrong one
            s[0] = s[1] + 3.0
            t = 0
            c[5] = 6.0
            c[0] = -3.0
        truth = [i == t for i in range(20)]
        pools.append(pool(s, c, truth))
    (a, b, t), (hits, top1) = F.fit_margin(pools)
    assert hits == 60 and a > 0
