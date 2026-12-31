"""The full-pose PnP logging (logging only): sig_v_pnp_rv_* (the solved world -> camera rotation vector), sig_v_pnp_r0_rv_* (the prior's),
sig_v_pnp_fx / fy / cx / cy / width / height (the solve's K and photo size), and the precision chain's sig_v_prec_ref_rv_* / _h.
They agree with the solve, with the existing d_roll / d_pitch / d_yaw, and the gate never reads them."""

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from geoloc.confidence.features import GROUPS, feature_columns, feature_frame
from geoloc.verify import precision as PR
from geoloc.verify.pnp import DEFAULTS, R_MOUNT, pose_log, refine_pnp, refine_settings, rotvec, solve_pnp
from geoloc.verify.verify import CandidateCheck, verify_signals
from tests.test_precision import K, _scene

POSE = ["v_pnp_rv_x", "v_pnp_rv_y", "v_pnp_rv_z", "v_pnp_r0_rv_x", "v_pnp_r0_rv_y", "v_pnp_r0_rv_z",
        "v_pnp_fx", "v_pnp_fy", "v_pnp_cx", "v_pnp_cy", "v_pnp_width", "v_pnp_height"]
PREC = ["v_prec_ref_rv_x", "v_prec_ref_rv_y", "v_prec_ref_rv_z", "v_prec_ref_h"]


def _solved(seed=1):
    uv, X, conf, sel0, R0, C = _scene(seed, gross=0.0, moderate=0)
    anchor = (C[0] + 6.0, C[1] - 4.0)
    r = solve_pnp(uv, X, K, R0, anchor, C[2], (0.0, 0.0))
    assert r.status == "ok"
    return r, R0, C, (uv, X, conf, sel0, anchor)


def test_rotvec_round_trips_and_matches_the_logged_body_offset():
    r, R0, _, _ = _solved()
    log = pose_log(r.R, R0, K, (320, 256))
    R, Rp = Rotation.from_rotvec(log["rv"]).as_matrix(), Rotation.from_rotvec(log["r0_rv"]).as_matrix()
    assert np.allclose(R, r.R, atol=1e-12) and np.allclose(Rp, R0, atol=1e-12)
    D = R_MOUNT @ (Rp @ R.T) @ R_MOUNT.T                                  # the existing d_roll / d_pitch / d_yaw, from the logged pair
    assert np.allclose(np.degrees(Rotation.from_matrix(D).as_rotvec()), r.d_body, atol=1e-9)
    assert (log["fx"], log["fy"], log["cx"], log["cy"], log["width"], log["height"]) == (K[0, 0], K[1, 1], K[0, 2], K[1, 2], 320.0, 256.0)
    assert all(np.isnan(rotvec(None)))


def checked(pnp):
    c = CandidateCheck(1, 500_000.0, 3_300_000.0, 0.5, 0.0)
    c.verified, c.n_inliers, c.n_matches = True, 80, 100
    c.e_ref, c.n_ref, c.e_anchor, c.n_anchor, c.pnp = 500_010.0, 3_300_020.0, 500_000.0, 3_300_000.0, pnp
    return c


def test_the_signals_carry_the_pose_and_are_nan_or_absent_without_one():
    r, R0, _, _ = _solved()
    pnp = {"status": "ok", "rmse_px": 1.0, "datt_deg": 1.0, "dh_frac": 0.0, "n": 80, "d_roll": 0.0, "d_pitch": 0.0, "d_yaw": 0.0,
           "e": 500_011.0, "n_": 3_300_021.0, "h": 600.0, **pose_log(r.R, R0, K, (320, 256))}
    s = verify_signals([checked(pnp)], 0)
    assert np.allclose([s[k] for k in POSE[:3]], rotvec(r.R)) and np.allclose([s[k] for k in POSE[3:6]], rotvec(R0))
    assert s["v_pnp_width"] == 320.0 and s["v_pnp_fx"] == K[0, 0]
    c = checked(pnp)
    c.rotation_deg, c.parts = -2.0, {"rotation_deg": 0.37}                 # the coarse offset, not the homography's residual rotation
    s2 = verify_signals([c], 0)
    assert s2["v_pnp_cand_rotation_deg"] == -2.0 and s2["v_rotation_deg"] == 0.37
    u = verify_signals([checked({"status": "unverified"})], 0)
    assert all(np.isnan(u[k]) for k in POSE)
    assert not any(k in verify_signals([checked(None)], 0) for k in POSE)


def test_no_gate_feature_reads_the_new_signals():
    names = {c for g in GROUPS for c in feature_columns([g])}
    assert not names & set(POSE + PREC + ["v_pnp_cand_rotation_deg"])
    base = {"s1": 0.5, "s2": 0.4, "v_inliers": 80.0, "v_pnp_ok": 1.0, "v_pnp_dh_frac": 0.04, "v_pnp_anchor_dist_m": 12.0, "sigma_m": 9.0}
    a, b = pd.DataFrame([base]), pd.DataFrame([{**base, **{k: 1.0 + i for i, k in enumerate(POSE + PREC)}}])
    pd.testing.assert_frame_equal(feature_frame(a, list(GROUPS)), feature_frame(b, list(GROUPS)))


def test_precision_logs_the_refined_pose_or_the_first_solve():
    r, R0, C, (uv, X, conf, sel0, anchor) = _solved(2)
    c = checked({"status": "ok", "rmse_px": r.rmse_px, "h": r.h, **pose_log(r.R, R0, K, (320, 256))})
    c.pnp_in = {"uv": uv, "X": X, "conf": conf, "sel": sel0, "K": K, "R0": R0, "anchor": anchor, "h0": C[2], "origin": (0.0, 0.0),
                "cfg": DEFAULTS, "h_ref": C[2], "start": r, "src_size": (320, 256)}
    _, _, off = PR.refined(c, 20.0, None)                                  # refine off: the first solve's pose
    assert np.allclose(off["rv"], rotvec(r.R)) and off["h"] == r.h
    rcfg = refine_settings({"refine": True})
    rr, _ = refine_pnp(uv, X, conf, sel0, K, R0, anchor, C[2], (0.0, 0.0), DEFAULTS, C[2], r, 20.0, rcfg)
    _, _, on = PR.refined(c, 20.0, rcfg)
    assert np.allclose(on["rv"], rotvec(rr.R)) and np.isclose(on["h"], rr.h)
    _, _, nope = PR.refined(checked({"status": "rmse"}), 20.0, rcfg)      # no accepted solve: nothing to log
    assert "rv" not in nope


def test_pose_log_check_rebuilds_r0_like_camera_pose():
    """scripts/analysis/pose_log_check.py rebuilds R0 from the metadata row, the candidate rotation and the boresight with the attitude formula
    itself; it equals what geoloc.normalize.camera_pose (the R0 apply_pnp logs) gives for the serve row, official and legacy attitude."""
    import importlib.util
    from pathlib import Path

    import yaml

    from geoloc.geometry.attitude import with_geometry
    from geoloc.normalize import camera_pose
    from geoloc.serve import row as R
    spec = importlib.util.spec_from_file_location("plc", Path(__file__).resolve().parents[1] / "scripts/analysis/pose_log_check.py")
    plc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plc)
    base = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/serve/r3.yaml").read_text())
    raw = {"filename": "a.png", "lat_sc": 26.95, "lon_sc": 71.75, "alt": 1500.0, "yaw": 237.0, "pitch": 3.5, "roll": -2.25,
           "cam_fx": 900.0, "cam_fy": 902.0, "cam_cx": 319.0, "cam_cy": 255.0}
    r = R.parse_row(raw)
    for geometry, camera in (({"attitude_model": "official"}, {"boresight_deg": [0.4, -0.7, 1.1]}), ({}, {})):
        cfg = {**base, "geometry": geometry, "camera": camera}
        meta = R.meta_series(r, 32642, cfg["serve"]["conventions"], cfg["scoring"])
        for rot in (0.0, 15.0, -30.0):
            row = meta.copy()
            row["phi1"] = float(meta.phi1) + rot
            cam = with_geometry({"CAM": R.camera_cfg(r, 640, 512)}, cfg)["CAM"]
            _, R0, _ = camera_pose(row, cam, 32642, (640, 512), centre_en=(500_000.0, 2_980_000.0))
            assert plc.angle_deg(plc.rebuilt_r0(r, rot, cfg, 32642), R0) < 1e-9
