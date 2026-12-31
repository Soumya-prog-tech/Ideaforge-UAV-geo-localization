"""Timing of the answer gates on the serve path: the parts of the "gate" stage (gate_feat, gate_pred, gate_rule), the V7 gate as its own
stage "va" (va_feat, va_pred) and the garbage collector's time per image ("gc"). Only the STAGES line gets the new names; the run row's
t_gate is still the "gate" stage alone (CPU, seconds)."""
import gc
import types

import numpy as np
import pandas as pd

from geoloc.serve import gate as SG
from geoloc.serve import va as VA
from geoloc.verify import budget
from tests.test_serve_va import fitted, sig_of  # noqa: F401 - fixture


class _Model:
    features = ["a"]

    def predict_proba(self, X):
        return np.full((len(X), 5), 0.2)


def test_base_gate_records_its_three_parts(monkeypatch):
    monkeypatch.setattr(SG, "feature_frame", lambda signals, groups: signals)
    out = types.SimpleNamespace(expected_score=pd.Series([1.0]), p_positive=pd.Series([0.9]), answer=pd.Series([True]))
    monkeypatch.setattr(SG, "decide", lambda P, groups, dcfg, scoring: out)
    g = SG.ServeGate(_Model(), [], {})
    budget.begin()
    try:
        with budget.stage("gate"):
            g.decide(pd.DataFrame([{"a": 1.0}]), {}, {})
    finally:
        t = budget.finish()
    assert {"gate", "gate_feat", "gate_pred", "gate_rule"} <= set(t.stages)
    assert t.stages["gate_feat"] + t.stages["gate_pred"] + t.stages["gate_rule"] <= t.stages["gate"] + 1e-9
    assert g.decide(pd.DataFrame([{"a": 1.0}]), {}, {})[3].tolist() == [True]          # no trace: the stages are no-ops


def test_va_gate_records_its_two_parts(fitted):  # noqa: F811
    df, _band, p = fitted
    d, s = VA.load(p), VA.settings({"va_gate": {"enabled": True}})
    budget.begin()
    try:
        with budget.stage("va"):
            a, info = VA.apply(False, sig_of(df, 0), 1.0, d, s, {})
    finally:
        t = budget.finish()
    assert {"va", "va_feat", "va_pred"} <= set(t.stages) and "va_E" in info
    a2, info2 = VA.apply(False, sig_of(df, 0), 1.0, d, s, {})                          # same answer without a trace
    assert a2 == a and info2["va_E"] == info["va_E"]


def test_garbage_collector_time_goes_to_stage_gc():
    budget.begin()
    try:
        gc.collect()
    finally:
        t = budget.finish()
    assert t.stages.get("gc", 0.0) > 0.0
    gc.collect()                                                                        # outside an image: nothing recorded, no error
    assert budget.current is None


def test_the_row_reads_only_the_gate_stage():
    from bench.metrics.frames import stage_times
    t = types.SimpleNamespace(stages={"gate": 0.5, "gate_pred": 0.4, "va": 0.3, "gc": 0.2})
    assert stage_times(t)["t_gate"] == 0.5
