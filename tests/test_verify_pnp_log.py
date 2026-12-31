"""The PnP detail columns (v_pnp_d_roll_deg ... v_anchor_n) are logging only: they are written when PnP ran, NaN / absent when it did not, and
the gate never reads them (its inputs are the explicit lists of geoloc.confidence.features.GROUPS)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from geoloc.confidence.features import GROUPS, feature_columns, feature_frame
from geoloc.verify.verify import CandidateCheck, verify_signals

NEW = ["v_pnp_d_roll_deg", "v_pnp_d_pitch_deg", "v_pnp_d_yaw_deg", "v_pnp_h_m", "v_anchor_e", "v_anchor_n", "v_pnp_e", "v_pnp_n"]
GATE_JSON = Path("../artifacts/restored_midterm_models/models/gate.json")


def checked(pnp, e_anchor=float("nan"), n_anchor=float("nan")):
    c = CandidateCheck(1, 500_000.0, 3_300_000.0, 0.5, 0.0)
    c.verified, c.n_inliers, c.n_matches = True, 80, 100
    c.e_ref, c.n_ref, c.e_anchor, c.n_anchor, c.pnp = 500_010.0, 3_300_020.0, e_anchor, n_anchor, pnp
    return c


def test_the_new_signals_hold_the_pnp_fit_and_the_anchor():
    pnp = {"status": "ok", "rmse_px": 1.2, "datt_deg": 3.0, "dh_frac": 0.04, "n": 80, "d_roll": 1.5, "d_pitch": -2.5, "d_yaw": 0.5,
           "e": 500_011.5, "n_": 3_300_021.5, "h": 612.3}
    s = verify_signals([checked(pnp, 500_000.0, 3_300_000.0)], 0)
    assert [s[k] for k in NEW] == [1.5, -2.5, 0.5, 612.3, 500_000.0, 3_300_000.0, 500_011.5, 3_300_021.5]
    assert s["v_pnp_ok"] == 1.0 and s["v_pnp_dh_frac"] == 0.04                          # the existing signals are unchanged


def test_a_rejected_fit_is_logged_too_and_an_unverified_one_is_nan():
    rej = {"status": "height", "rmse_px": 1.0, "datt_deg": 2.0, "dh_frac": 0.3, "n": 40, "d_roll": 0.1, "d_pitch": 0.2, "d_yaw": 0.3,
           "e": 500_050.0, "n_": 3_300_060.0, "h": 900.0}
    s = verify_signals([checked(rej, 500_000.0, 3_300_000.0)], 0)
    assert s["v_pnp_ok"] == 0.0 and s["v_pnp_e"] == 500_050.0 and s["v_pnp_h_m"] == 900.0
    u = verify_signals([checked({"status": "unverified"}, 500_000.0, 3_300_000.0)], 0)
    assert all(np.isnan(u[k]) for k in NEW if not k.startswith("v_anchor"))
    assert u["v_anchor_e"] == 500_000.0


def test_no_pnp_means_no_new_signal():
    s = verify_signals([checked(None)], 0)
    assert not any(k in s for k in NEW) and "v_pnp_ok" not in s


def test_no_gate_feature_group_names_a_new_signal():
    names = {c for g in GROUPS for c in feature_columns([g])}
    assert not names & set(NEW)


def test_the_gate_features_do_not_change_when_the_new_signals_are_present():
    base = {"s1": 0.5, "s2": 0.4, "v_inliers": 80.0, "v_pnp_ok": 1.0, "v_pnp_dh_frac": 0.04, "v_pnp_anchor_dist_m": 12.0, "sigma_m": 9.0}
    a = pd.DataFrame([base])
    b = pd.DataFrame([{**base, **{k: 1.0 + i for i, k in enumerate(NEW)}}])
    pd.testing.assert_frame_equal(feature_frame(a, list(GROUPS)), feature_frame(b, list(GROUPS)))


@pytest.mark.skipif(not GATE_JSON.is_file(), reason="the shipped gate is not on this machine")
def test_the_shipped_gate_lists_no_new_signal():
    meta = json.loads(GATE_JSON.read_text())
    cols = {c for c in feature_columns(meta["groups"])}
    assert not cols & set(NEW), cols & set(NEW)
    import joblib
    model = joblib.load(GATE_JSON.with_suffix(".joblib"))["model"]
    assert not set(model.features) & set(NEW)
