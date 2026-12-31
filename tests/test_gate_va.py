"""geoloc/confidence/va_gate.py: features, Venn-Abers calibration, the decision rule (synthetic tables, CPU, seconds)."""
import json

import numpy as np
import pandas as pd

from geoloc.confidence import va_gate as G


def _per_image(n=240, seed=0):
    rng = np.random.default_rng(seed)
    good = rng.random(n) < 0.8
    inl = np.where(good, rng.integers(150, 600, n), rng.integers(5, 40, n)).astype(float)
    sig = pd.DataFrame({
        "s1": rng.random(n), "s2": rng.random(n) * 0.5, "z": np.where(good, 6, 2) + rng.normal(0, 1, n),
        "v_inliers": inl, "v_matches": inl * 1.5 + 20, "v_inliers_2nd": rng.integers(0, 30, n).astype(float),
        "v_inlier_ratio": inl / (inl * 1.5 + 20), "v_n_checked": np.ones(n), "v_verified": good.astype(float),
        "v_consensus_spread_m": np.where(good, 2, 60) + rng.random(n), "v_prec_final_e": np.zeros(n), "v_prec_final_n": np.zeros(n),
        "v_prec_raw_e": np.where(good, 1, 80) * rng.random(n), "v_prec_raw_n": np.zeros(n),
    })
    df = sig.add_prefix("sig_")
    df["sigma_m"] = 10.0
    df["has_position"] = True
    cands = []
    for g in good:
        s = np.sort(rng.random(20))[::-1] * 0.1
        if g:
            s[0] += 0.1
        cands.append(json.dumps([{"score": float(x), "e": float(rng.normal(0, 500)), "n": float(rng.normal(0, 500)), "fused": float(x * 10)}
                                 for x in s]))
    df["dino_candidates"] = cands
    band = np.where(good, rng.integers(0, 3, n), 4)
    return df, band


def test_features_shapes_and_values():
    df, _ = _per_image(50)
    for which in ("ag", "all"):
        X = G.build_X(df, which)
        assert len(X) == 50 and X.index.equals(df.index)
    X = G.build_X(df, "all")
    for c in ("ag_consensus_spread_sigma", "ss_evt_cdf", "ss_sd", "ss_sue_sigma", "ac_log_nfa"):
        assert c in X and X[c].notna().any(), c
    assert (X["ss_evt_cdf"].dropna().between(0, 1)).all()


def test_ivap_is_a_probability_and_monotone():
    rng = np.random.default_rng(1)
    s_cal = rng.random(200)
    y_cal = (rng.random(200) < s_cal).astype(int)
    p = G._ivap(s_cal, y_cal, np.array([0.05, 0.5, 0.95]))
    assert np.all((p > 0) & (p < 1)) and p[0] < p[1] < p[2]


def test_gate_separates_and_decides():
    df, band = _per_image(300)
    X = G.build_X(df, "all")
    g = G.VAGate("all").fit(X, band)
    E = g.score(X)
    bad = band == 4
    assert E[~bad].mean() > 0 > E[bad].mean()
    ans = G.decide(E, df)
    assert ans[~bad].mean() > 0.9 and ans[bad].mean() < 0.1
    df2 = df.copy()
    df2["sig_v_n_checked"] = 0
    assert not G.decide(E, df2).any()                     # main's min_candidates_checked rule


def test_timing_columns_are_exactly_the_wall_clock_features():
    cols = ["v_time_chosen_s", "v_time_s", "v_prec_t_refine_s", "seconds", "t_verify", "v_inliers", "v_rotation_deg", "ss_k",
            "ag_cs_used", "v_shift_sigma", "heat_std"]
    got = G.timing_columns(pd.DataFrame(columns=cols))
    assert got == ["v_time_chosen_s", "v_time_s", "v_prec_t_refine_s", "seconds", "t_verify"]


def test_gate_fitted_without_timing_ignores_the_time_column():
    df, band = _per_image(200)
    df["sig_v_time_chosen_s"] = 1.0
    X = G.build_X(df, "all")
    g = G.VAGate("all").fit(X.drop(columns=G.timing_columns(X)), band)
    assert not G.timing_columns(pd.DataFrame(columns=g.cols))
    X2 = X.copy()
    X2["v_time_chosen_s"] = 50.0                          # a 50x slower machine: same scores
    assert np.array_equal(g.score(X), g.score(X2))


def test_cs_pass_max_sigma_is_the_same_for_one_row_and_for_the_whole_table():
    """A frame whose consensus pass 2 did not run: its feature must not depend on the other rows of the table (serve = 1 row)."""
    df, _ = _per_image(40)
    df = df.copy()
    for c in ("e", "n"):
        df[f"sig_v_prec_final_{c}"] = 0.0
        df[f"sig_v_prec_cs1_ref_{c}"] = 3.0
        df[f"sig_v_prec_cs2_ref_{c}"] = 4.0
    df.loc[df.index[0], ["sig_v_prec_cs2_ref_e", "sig_v_prec_cs2_ref_n"]] = np.nan            # pass 2 skipped on frame 0
    df.loc[df.index[1], [f"sig_v_prec_cs{j}_ref_{c}" for j in (1, 2) for c in ("e", "n")]] = np.nan   # no pass on frame 1
    whole = G.agreement(G.signals(df))["ag_cs_pass_max_sigma"].to_numpy()
    rows = np.array([G.agreement(G.signals(df.iloc[[i]]))["ag_cs_pass_max_sigma"].iloc[0] for i in range(len(df))])
    np.testing.assert_allclose(rows, whole, equal_nan=True)
    sg = df["sigma_m"].to_numpy()
    assert np.isclose(whole[0], np.hypot(3, 3) / sg[0]) and np.isnan(whole[1]) and np.isclose(whole[2], np.hypot(4, 4) / sg[2])


def test_offline_decide_require_verified():
    df, _ = _per_image(20)
    df = df.copy()
    df["sig_v_n_checked"] = 1.0
    df["sig_v_verified"] = [1.0, 0.0] * 10
    E = np.ones(len(df))
    assert G.decide(E, df).all()
    np.testing.assert_array_equal(G.decide(E, df, require_verified=True), df["sig_v_verified"].to_numpy() >= 1)
