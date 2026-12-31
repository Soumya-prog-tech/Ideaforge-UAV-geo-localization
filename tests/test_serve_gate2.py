"""geoloc/serve/gate2.py: nano_t8k's second gate and decide overrides, applied during a run (default off)."""

import numpy as np
import pandas as pd
import pytest

from geoloc.serve import gate2 as G2


class Model:
    """p2 = the feature `a` (clipped to [0, 1])."""
    def predict_proba(self, X):
        p = np.clip(X["a"].to_numpy(float), 0, 1)
        return np.stack([1 - p, p], axis=1)


G = {"model": Model(), "features": ["E", "a"], "t": 0.9, "t_bands": [[0.0, 0.65], [600.0, 0.95], [1000.0, 0.9], [2000.0, 0.95]]}


def test_threshold_per_band():
    assert [G2.threshold(G, h) for h in (100, 600, 999, 1000, 2000, 2500)] == [0.65, 0.95, 0.95, 0.9, 0.95, 0.95]
    assert G2.threshold({"t": 0.7}, 1500) == 0.7


def test_gate2_replaces_the_base_answer():
    sig = {"a": 0.7, "v_n_checked": 3}
    assert G2.apply(False, sig, -1.0, 0.5, 300, {}, G)[0] is True          # p2 0.7 >= 0.65 at 300 m
    assert G2.apply(True, sig, 5.0, 0.5, 800, {}, G)[0] is False           # p2 0.7 < 0.95 at 800 m
    ans, info = G2.apply(True, sig, 5.0, 0.5, 800, {}, G)
    assert info["gate2_p2"] == 0.7 and info["gate2_t"] == 0.95


def test_E_feature_is_the_base_gate_E():
    class M:
        def predict_proba(self, X):
            assert float(X["E"].iloc[0]) == 2.5
            return np.array([[0.0, 1.0]])
    assert G2.p2_of({"model": M(), "features": ["E"], "t": 0.5}, {"E": -9.0}, 2.5) == 1.0


def test_overrides_without_gate2_and_default_off():
    sig = {"a": 1.0, "v_n_checked": 0}
    assert G2.apply(True, sig, 1.0, 0.1, 2500, {}, None)[0] is True                                   # nothing configured: unchanged
    assert G2.apply(True, {"v_n_checked": 0}, 1.0, 0.9, 300, {"min_candidates_checked": 1}, None)[0] is False
    hc = {"high_alt_min_conf": {"above_m": 2000, "min_conf": 0.2}}
    assert G2.apply(True, {"v_n_checked": 2}, 1.0, 0.1, 2500, hc, None)[0] is False
    assert G2.apply(True, {"v_n_checked": 2}, 1.0, 0.1, 1999, hc, None)[0] is True
    assert G2.apply(True, {"v_n_checked": 2}, 1.0, 0.3, 2500, hc, None)[0] is True
    assert not G2.active({}) and not G2.active({"gate2": {"enabled": False}}) and G2.active({"min_candidates_checked": 1})


def test_override_wins_over_gate2():
    d = {"high_alt_min_conf": {"above_m": 2000, "min_conf": 0.2}, "min_candidates_checked": 1}
    assert G2.apply(False, {"a": 1.0, "v_n_checked": 1}, 0.0, 0.1, 2100, d, G)[0] is False
    assert G2.apply(False, {"a": 1.0, "v_n_checked": 0}, 0.0, 0.9, 300, d, G)[0] is False
    assert G2.apply(False, {"a": 1.0, "v_n_checked": 1}, 0.0, 0.9, 300, d, G)[0] is True


def test_gate2_error_keeps_the_base_answer():
    class Bad:
        def predict_proba(self, X):
            raise RuntimeError("boom")
    logs = []
    assert G2.apply(True, {"a": 0.0}, 1.0, 0.5, 300, {}, {"model": Bad(), "features": ["a"], "t": 0.5}, logs.append)[0] is True
    assert logs and "gate2 failed" in logs[0]


def test_matches_the_offline_replay_rule():
    """The online rule equals scripts/analysis/gate_replay.gate2_answers on the same inputs."""
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("gr", Path(__file__).resolve().parents[1] / "scripts/analysis/gate_replay.py")
    gr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gr)
    rng = np.random.default_rng(0)
    n = 400
    df = pd.DataFrame({"E": rng.normal(0, 3, n), "sig_a": rng.uniform(0, 1, n), "alt": rng.uniform(100, 3000, n),
                       "sig_v_n_checked": rng.integers(0, 3, n).astype(float), "has_position": True})
    p_pos = rng.uniform(0, 1, n)
    ref, _, _, _ = gr.gate2_answers(df, G, p_pos)
    d = {"high_alt_min_conf": {"above_m": 2000, "min_conf": 0.2}, "min_candidates_checked": 1}
    on = [G2.apply(False, {"a": r.sig_a, "v_n_checked": r.sig_v_n_checked}, r.E, p, r.alt, d, G)[0] for r, p in zip(df.itertuples(), p_pos)]
    assert np.array_equal(np.array(on), ref)


R2 = {"gate2": {"enabled": True, "rescue": {"rule": "consensus", "max_spread_sigma": 1.0, "min_cs_used": 3}}}


def test_rescue_rule_off_by_default_keeps_t8k():
    sig = {"a": 0.9, "v_n_checked": 1, "sigma_m": 8.0, "v_consensus_spread_m": 50.0, "v_prec_cs_used": 1}
    ans, info = G2.apply(False, sig, -5.0, 0.2, 120, {}, G)
    assert ans is True and info["gate2_rescue"] == "kept" and G2.rescue_settings({}) is None


def test_rescue_rule_consensus():
    base = {"a": 0.9, "v_n_checked": 1, "sigma_m": 8.0}
    ok = {**base, "v_consensus_spread_m": 4.0, "v_prec_cs_used": 3}
    assert G2.apply(False, ok, -5.0, 0.2, 120, R2, G)[0] is True                                     # both passes, spread < 1 sigma
    assert G2.apply(False, {**ok, "v_prec_cs_used": 2}, -5.0, 0.2, 120, R2, G)[0] is False           # one pass missing
    assert G2.apply(False, {**ok, "v_consensus_spread_m": 8.0}, -5.0, 0.2, 120, R2, G)[0] is False   # spread = 1 sigma
    assert G2.apply(False, base, -5.0, 0.2, 120, R2, G)[0] is False                                  # signals missing
    ans, info = G2.apply(True, {**base, "v_consensus_spread_m": 99.0, "v_prec_cs_used": 1}, 2.0, 0.9, 120, R2, G)
    assert ans is True and "gate2_rescue" not in info                                                # E > 0: not a rescue, rule not applied
    assert G2.apply(False, {**ok, "a": 0.5}, -5.0, 0.2, 120, R2, G)[0] is False                      # p2 < t: no answer, no rescue
    with pytest.raises(ValueError):
        G2.rescue_settings({"gate2": {"rescue": {"rule": "photo"}}})


def test_reason_names_the_rule_that_decided():
    ans, info = G2.apply(False, {"a": 0.9, "v_n_checked": 1, "sigma_m": 8.0, "v_consensus_spread_m": 20.0, "v_prec_cs_used": 3},
                         -14.8, 0.2, 147, R2, G)
    r = G2.reason(ans, -14.8, info)
    assert r.startswith("no match: gate2 p2=0.90 >= t=0.65, E=-14.80; rescue (E <= 0) vetoed: consensus spread 20.0 m >= 8.0 m")
    ans, info = G2.apply(False, {"a": 0.9, "v_n_checked": 1}, -1.0, 0.2, 120, {}, G)
    assert G2.reason(ans, -1.0, info) == "answer: gate2 p2=0.90 >= t=0.65, E=-1.00; rescue (E <= 0) kept: no rescue rule"
    ans, info = G2.apply(True, {"v_n_checked": 0}, 3.0, 0.9, 300, {"min_candidates_checked": 1}, None)
    assert G2.reason(ans, 3.0, info) == "no match: E=+3.00 > 0; override: v_n_checked < 1"
    assert G2.reason(True, 3.0, {}) == "answer: E=+3.00 > 0"


def test_require_verified_override_without_va_gate():
    from geoloc.serve import gate2 as G2r
    assert G2r.active({"require_verified": True}) and not G2r.active({"require_verified": False})
    sig = {"v_n_checked": 2, "v_verified": 0}
    assert G2r.apply(True, sig, 3.0, 0.9, 300, {"min_candidates_checked": 1}, None)[0] is True
    ans, info = G2r.apply(True, sig, 3.0, 0.9, 300, {"min_candidates_checked": 1, "require_verified": True}, None)
    assert ans is False and info["decide_override"] == "no verified candidate (v_verified < 1)"
    assert G2r.apply(True, {**sig, "v_verified": 1}, 3.0, 0.9, 300, {"require_verified": True}, None)[0] is True
