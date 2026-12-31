"""geoloc/serve/va.py: decide.va_gate settings, the serve-path features = the offline replay's, the decision with rescue and
min_candidates_checked (synthetic tables from tests/test_gate_va.py, CPU, seconds)."""
import json

import joblib
import numpy as np
import pytest
import sklearn

from geoloc.confidence import va_gate as G
from geoloc.serve import va as VA
from tests.test_gate_va import _per_image


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    df, band = _per_image(300)
    g = G.VAGate("ag").fit(G.build_X(df, "ag"), band)
    p = tmp_path_factory.mktemp("va") / "gate_v5.joblib"
    joblib.dump({"model": g, "variant": "v5", "features": "ag", "scikit_learn": sklearn.__version__}, p)
    return df, band, p


def sig_of(df, i):
    r = df.iloc[i]
    s = {c[4:]: r[c] for c in df.columns if c.startswith("sig_")}
    s["sigma_m"] = float(r["sigma_m"])
    return s


def test_settings():
    assert VA.settings({}) is None and VA.settings({"va_gate": {"enabled": False}}) is None
    s = VA.settings({"va_gate": {"enabled": True}, "min_candidates_checked": 1})
    assert s == {"file": "gate_v5.joblib", "rescue": None, "on_load_error": "fail"}
    s = VA.settings({"va_gate": {"enabled": True, "rescue": {"rule": "consensus"}}})
    assert s["rescue"] == {"rule": "consensus", "max_spread_sigma": 1.0, "min_cs_used": 3}
    for bad in ({"va_gate": {"enabled": True}, "gate2": {"enabled": True}},
                {"va_gate": {"enabled": True}, "high_alt_min_conf": {"above_m": 2000, "min_conf": 0.2}},
                {"va_gate": {"enabled": True, "threshold": 1.0}}):
        with pytest.raises(ValueError):
            VA.settings(bad)


@pytest.fixture(scope="module")
def fitted_v7(fitted, tmp_path_factory):
    df, band, _ = fitted
    g = G.VAGate("all").fit(G.build_X(df, "all"), band)
    p = tmp_path_factory.mktemp("va7") / "gate_v7.joblib"
    joblib.dump({"model": g, "variant": "v7", "features": "all", "scikit_learn": sklearn.__version__}, p)
    return p


def test_load_takes_v5_and_v7_only(fitted, fitted_v7, tmp_path):
    _df, _band, p = fitted
    assert VA.load(p)["features"] == "ag" and VA.load(fitted_v7)["features"] == "all"
    q = tmp_path / "gate_x.joblib"
    joblib.dump({**joblib.load(p), "features": "other"}, q)
    with pytest.raises(ValueError):
        VA.load(q)


def test_v7_serve_path_equals_offline(fitted, fitted_v7):
    """V7 in serve (signals dict + the locator's candidate list) = the offline replay (per_image row, dino_candidates as stored)."""
    df, _band, _ = fitted
    d = VA.load(fitted_v7)
    E_off = d["model"].score(G.build_X(df, "all"))
    ans_off = G.decide(E_off, df)
    s, dcfg = VA.settings({"va_gate": {"enabled": True, "file": "gate_v7.joblib"}}), {"min_candidates_checked": 1}
    for i in range(0, 300, 7):
        c = df["dino_candidates"].iloc[i]
        cands = json.loads(c) if isinstance(c, str) else c
        a, info = VA.apply(False, sig_of(df, i), 1.0, d, s, dcfg, candidates=cands)
        assert info["va_E"] == pytest.approx(E_off[i], abs=1e-9) and a == ans_off[i]
    X_none = VA.features(sig_of(df, 0), "all", None)                     # no candidate list: the list statistics are NaN, no error
    assert X_none.filter(like="ss_").drop(columns="ss_k").isna().all(axis=None) and float(X_none["ss_k"].iloc[0]) == 0


def test_serve_path_equals_offline(fitted):
    df, _band, p = fitted
    d = VA.load(p)
    E_off = d["model"].score(G.build_X(df, "ag"))
    ans_off = G.decide(E_off, df)
    s, dcfg = VA.settings({"va_gate": {"enabled": True}, "min_candidates_checked": 1}), {"min_candidates_checked": 1}
    for i in range(0, 300, 7):
        a, info = VA.apply(False, sig_of(df, i), 1.0, d, s, dcfg)
        assert info["va_E"] == pytest.approx(E_off[i], abs=1e-9) and a == ans_off[i]
        assert VA.reason(a, 1.0, info).startswith("answer: " if a else "no match: ")


def test_rescue_and_min_candidates(fitted):
    df, band, p = fitted
    d = VA.load(p)
    i = int(np.flatnonzero(band < 4)[0])
    sig = sig_of(df, i)
    assert VA.apply(False, sig, -5.0, d, VA.settings({"va_gate": {"enabled": True}}), {})[0]        # V5 answers whatever E is
    r2 = VA.settings({"va_gate": {"enabled": True, "rescue": {"rule": "consensus"}}})
    a, info = VA.apply(False, sig, -5.0, d, r2, {})                       # a rescue: consensus passes used missing -> vetoed
    assert not a and info["va_rescue"] == "vetoed"
    a, info = VA.apply(False, {**sig, "v_prec_cs_used": 3.0}, -5.0, d, r2, {})
    assert a and info["va_rescue"] == "kept"                              # spread 2 m < 1 sigma (10 m), 3 passes
    assert VA.apply(False, sig, +5.0, d, r2, {})[0]                       # not a rescue (E > 0): the rule does not apply
    a, info = VA.apply(True, {**sig, "v_n_checked": 0.0}, 5.0, d, r2, {"min_candidates_checked": 1})
    assert not a and info["decide_override"] == "v_n_checked < 1"


def test_failure_keeps_base_answer(fitted):
    df, _band, p = fitted
    d = {**VA.load(p), "model": None}
    msgs = []
    a, info = VA.apply(True, sig_of(df, 0), 2.0, d, VA.settings({"va_gate": {"enabled": True}}), {}, log=msgs.append)
    assert a and "va_E" not in info and msgs and "va_gate failed" in msgs[0]


def test_require_verified_turns_an_unverified_answer_into_no_answer(fitted):
    df, _band, p = fitted
    d, s = VA.load(p), VA.settings({"va_gate": {"enabled": True}})
    sig = {**sig_of(df, 0), "v_n_checked": 1.0}
    for verified, want_override in ((1.0, False), (0.0, True)):
        a_off, i_off = VA.apply(True, {**sig, "v_verified": verified}, 5.0, d, s, {"min_candidates_checked": 1})
        a_on, i_on = VA.apply(True, {**sig, "v_verified": verified}, 5.0, d, s, {"min_candidates_checked": 1, "require_verified": True})
        assert "decide_override" not in i_off                    # the rule is off unless asked for
        if want_override:
            assert a_on is False and i_on["decide_override"] == "no verified candidate (v_verified < 1)"
            assert "override: no verified candidate" in VA.reason(a_on, 5.0, i_on)
        else:
            assert a_on == a_off and "decide_override" not in i_on


def test_on_load_error_setting_and_fallback(fitted, tmp_path):
    _df, _band, p = fitted
    assert VA.settings({"va_gate": {"enabled": True, "on_load_error": "base_gate"}})["on_load_error"] == "base_gate"
    with pytest.raises(ValueError):
        VA.settings({"va_gate": {"enabled": True, "on_load_error": "ignore"}})
    missing = tmp_path / "gate_v7.joblib"
    with pytest.raises(FileNotFoundError):                       # default: start-up fails (a bench run never silently changes gate)
        VA.load_or_fallback(missing, {"on_load_error": "fail"})
    logs = []
    assert VA.load_or_fallback(missing, {"on_load_error": "base_gate"}, logs.append) is None
    assert len(logs) == 1 and logs[0].startswith("VA GATE NOT LOADED, FALLING BACK TO THE BASE GATE")
    assert VA.load_or_fallback(p, {"on_load_error": "base_gate"}, logs.append)["features"] == "ag" and len(logs) == 1
