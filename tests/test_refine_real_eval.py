"""scripts/analysis/refine_real_eval.py: the start pose from a run's pose log, the heading convention, the keep / fall-back rule. CPU, no data."""

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "analysis"))
import refine_real_eval as X  # noqa: E402

from geoloc.refine import geometry as G  # noqa: E402
from geoloc.refine import lm  # noqa: E402

R_CW = G.rotation(30.0, 2.0, -1.0, 1.0)                    # camera -> ENU, the pipeline's attitude


def row(**kw) -> pd.Series:
    rv = Rotation.from_matrix(R_CW.T).as_rotvec()          # world -> camera, as geoloc.verify.pnp.rotvec logs it
    base = {"sig_v_prec_final_e": 100.0, "sig_v_prec_final_n": 200.0, "sig_v_prec_ref_e": 90.0, "sig_v_prec_ref_n": 190.0,
            "sig_v_prec_ref_rv_x": rv[0], "sig_v_prec_ref_rv_y": rv[1], "sig_v_prec_ref_rv_z": rv[2], "sig_v_prec_ref_h": 1010.0,
            "sig_v_pnp_rv_x": rv[0], "sig_v_pnp_rv_y": rv[1], "sig_v_pnp_rv_z": rv[2], "sig_v_pnp_h_m": 1020.0, "E_ans": 1.0, "N_ans": 2.0}
    base.update(kw)
    return pd.Series(base)


def test_start_pose_prefers_the_final_position_and_the_refined_pose():
    sp = X.start_pose(row(), 1000.0)
    assert (sp["e"], sp["n"], sp["h"]) == (100.0, 200.0, 1010.0)
    assert (sp["pos_src"], sp["rot_src"], sp["h_src"]) == ("prec_final", "prec_ref", "prec_ref")
    assert np.allclose(sp["R_cw"], R_CW, atol=1e-9)


def test_start_pose_fallbacks():
    nan = math.nan
    sp = X.start_pose(row(sig_v_prec_final_e=nan, sig_v_prec_ref_rv_x=nan, sig_v_prec_ref_h=nan), 1000.0)
    assert (sp["e"], sp["pos_src"], sp["rot_src"], sp["h"], sp["h_src"]) == (90.0, "prec_ref", "pnp", 1020.0, "pnp")
    sp = X.start_pose(row(sig_v_prec_final_e=nan, sig_v_prec_ref_e=nan, sig_v_prec_ref_h=nan, sig_v_pnp_h_m=nan), 1000.0)
    assert (sp["e"], sp["pos_src"], sp["h"], sp["h_src"]) == (1.0, "answer", 1000.0, "agl")
    assert X.start_pose(row(sig_v_prec_ref_rv_x=nan, sig_v_pnp_rv_x=nan), 1000.0) is None


def test_heading_follows_the_grid_convention():
    """lm.hypothesis_grid turns the heading clockwise by psi; heading_deg must read +psi."""
    psi = 6.0
    Rz = lm.rot_z(torch.tensor(-math.radians(psi), dtype=torch.float64)).numpy()
    d = X.heading_deg(Rz @ R_CW) - X.heading_deg(R_CW)
    assert (d + 180) % 360 - 180 == pytest.approx(psi, abs=1e-9)


def test_decide():
    ok = {"status": "ok", "C0": np.array([0.0, 0.0, 1000.0]), "C1": np.array([20.0, 0.0, 1000.0]), "cost_start": 0.5, "cost_ref": 0.4}
    assert X.decide(ok, sigma=10.0, cap_sigma=3.0) == "refined"
    assert X.decide({**ok, "cost_ref": 0.6}, 10.0, 3.0) == "cost_worse"
    assert X.decide({**ok, "C1": np.array([31.0, 0.0, 1000.0])}, 10.0, 3.0) == "move_cap"
    assert X.decide({"status": "no_reference"}, 10.0, 3.0) == "no_reference"


def test_first_start_uses_the_first_solve_or_the_prior_when_pnp_was_rejected():
    r0 = Rotation.from_matrix(G.rotation(25.0, 0.0, 0.0, 1.0).T).as_rotvec()
    extra = {"sig_v_prec_raw_e": 80.0, "sig_v_prec_raw_n": 180.0, "sig_v_pnp_e": 81.0, "sig_v_pnp_n": 181.0,
             "sig_v_pnp_r0_rv_x": r0[0], "sig_v_pnp_r0_rv_y": r0[1], "sig_v_pnp_r0_rv_z": r0[2]}
    sp = X.start_pose(row(sig_v_pnp_ok=1.0, **extra), 1000.0, "first")
    assert (sp["e"], sp["n"], sp["h"], sp["pos_src"], sp["rot_src"], sp["h_src"]) == (80.0, 180.0, 1020.0, "prec_raw", "pnp", "pnp")
    assert np.allclose(sp["R_cw"], R_CW, atol=1e-9)
    sp = X.start_pose(row(sig_v_pnp_ok=0.0, **extra), 1000.0, "first")
    assert (sp["rot_src"], sp["h"], sp["h_src"]) == ("prior", 1000.0, "agl")
    assert X.heading_deg(sp["R_cw"]) == pytest.approx(X.heading_deg(G.rotation(25.0, 0.0, 0.0, 1.0)), abs=1e-9)


def test_report_tables_oracle_and_mean_move():
    """Two frames: the refiner (final start) moves frame a 30 m closer to the truth (refined), frame b falls back. The oracle picks the
    better per frame; the mean move is the change in the mean offset."""
    from geoloc.geometry.crs import latlon_to_utm, utm_to_latlon
    epsg = 32642
    te, tn = np.array([750000.0, 751000.0]), np.array([3016000.0, 3017000.0])
    lat_t, lon_t = utm_to_latlon(te, tn, epsg)
    ae, an = te + [40.0, 5.0], tn                                                       # the run's answers: 40 m and 5 m east
    lat_a, lon_a = utm_to_latlon(ae, an, epsg)
    pi = pd.DataFrame({"filename": ["a", "b"], "alt": [300.0, 1500.0], "sigma_m": [10.0, 30.0], "answered": [True, True],
                       "has_position": [True, True], "lat": lat_a, "lon": lon_a, "lat_true": lat_t, "lon_true": lon_t, "err_m": [40.0, 5.0]})
    re_ = ae + [-30.0, 0.0]
    lat_r, lon_r = utm_to_latlon(re_, an, epsg)
    df = pd.DataFrame({"filename": ["a", "b"], "start": ["final", "final"], "status": ["refined", "cost_worse"],
                       "lat_out": [lat_r[0], lat_a[1]], "lon_out": [lon_r[0], lon_a[1]], "lat_in": lat_a, "lon_in": lon_a,
                       "t_total_s": [1.0, 2.0], "t_refiner_s": [0.5, 0.6]})
    s = X.positions(pi, df, epsg)
    assert X.present(s) == ["chain", "ref_final", "best_final"]
    assert s.err_m_ref_final.to_numpy() == pytest.approx([10.0, 5.0], abs=0.05)
    assert s.err_m_best_final.to_numpy() == pytest.approx([10.0, 5.0], abs=0.05)
    pr = X.pair_table(s).set_index(["band", "pair"])
    r = pr.loc[("all", "chain -> ref_final")]
    assert r.move_e_mean == pytest.approx(-15.0, abs=0.05) and abs(r.move_n_mean) < 0.05
    assert r.refined_move_e_mean == pytest.approx(-30.0, abs=0.05) and (r.improved, r.worsened, r.n_refined, r.n_cost_worse) == (1, 0, 1, 1)
    pt = X.position_table(s).set_index(["band", "position"])
    assert pt.loc[("all", "ref_final")].de_mean - pt.loc[("all", "chain")].de_mean == pytest.approx(r.move_e_mean, abs=0.05)
    assert "chain -> ref_final" in X.report_md(X.position_table(s), X.pair_table(s), "t")
    _ = latlon_to_utm
