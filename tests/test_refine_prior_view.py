"""geoloc/refine/prior_view.py: the prior-view warp vs exact projection, anchor lifting, the perturbation mix, the dataset (CPU)."""

import json

import numpy as np
import pytest

from geoloc.refine import geometry as G
from geoloc.refine.prior_view import CF6DD8_ERR_SIGMA_Q, MixConfig, PriorViewDataset, PriorViewSettings, lift_anchors, map_valid, perturb_mix, prior_view

K = np.array([[202.4, 0.0, 159.5], [0.0, 202.4, 127.5], [0.0, 0.0, 1.0]])
W, H = 320, 256


def test_warp_equals_ground_plane_projection_and_anchors_reproject():
    S, gsd = 640, 1.5
    patch = np.tile(np.arange(S, dtype=np.float32), (S, 1))                 # value = patch column
    R, C = G.rotation(40.0, 2.0, -1.5, 0.8), np.array([12.0, -30.0, 350.0])
    pv = prior_view(patch, np.ones_like(patch, bool), gsd, R, C, K, W, H)
    exact, ok = G.project_patch(patch, gsd, R, C, G.pinhole_rays(K, W, H))
    both = ok & pv["valid"]
    assert both.mean() > 0.95 and np.abs(pv["ref"] - exact)[both].max() < 0.05     # interpolation steps of 1/32 px
    A, px, aok = lift_anchors(np.random.default_rng(0), pv, gsd, S, 500, 2)
    assert aok.all() and np.allclose(A[:, 2], 0.0)
    Xc = (A - C) @ R                                                           # camera coordinates (R camera -> ENU)
    p = Xc[:, :2] / Xc[:, 2:3] * K[0, 0] + K[:2, 2]
    assert np.abs(p - px).max() < 1e-6


def test_mix_matches_the_targets():
    rng = np.random.default_rng(0)
    pose = {"C_patch_m": [0.0, 0.0, 1000.0], "yaw_deg": 40.0, "pitch_deg": 1.0, "roll_deg": -1.0, "grid_convergence_deg": 1.0}
    d = [perturb_mix(rng, pose, 10.0, MixConfig())[2] for _ in range(20000)]
    m = np.array([x["matched"] for x in d], bool)
    r = np.array([x["r_sigma"] for x in d])
    yaw = np.array([x["dyaw"] for x in d])
    tilt = np.abs([[x["dpitch"], x["droll"]] for x in d])
    s = np.array([x["alt_scale"] for x in d])
    assert abs(m.mean() - 0.5) < 0.02
    assert abs(np.median(r[m]) - 0.73) < 0.03 and abs(np.percentile(r[m], 95) - 1.74) < 0.06 and r[m].max() <= 6.08
    assert abs(yaw[m].std() - 1.65) < 0.08 and np.abs(yaw).max() <= 8.0 and tilt.max() <= 2.0
    assert r[~m].max() <= 5.0 and abs(np.median(r[~m]) - 5 * np.sqrt(0.5)) < 0.1
    assert np.all((s[~m] >= 0.95) & (s[~m] <= 1.05)) and np.all(np.abs(s[m] - 1) <= 0.08 + 1e-12)
    assert CF6DD8_ERR_SIGMA_Q[3] == (0.9, 1.46)


def test_dataset_item(tmp_path):
    from test_refine_data import _one_example

    from geoloc.refine.dataset import collate
    ds = PriorViewDataset(_one_example(tmp_path), augment=True)
    ds.set_epoch(2)
    a, b = ds[0], ds[0]
    assert np.allclose(a["C_init"].numpy(), b["C_init"].numpy()) and np.allclose(a["anchors"].numpy(), b["anchors"].numpy())
    ds.set_epoch(3)
    assert not np.allclose(ds[0]["C_init"].numpy(), a["C_init"].numpy())
    assert a["thermal"].shape == (1, 256, 320) and a["ref"].shape == (1, 256, 320) and a["anchors"].shape == (500, 3)
    assert a["anchors_ok"].all() and a["ref_valid"].float().mean() > 0.9
    R, C = a["R_init"].double().numpy(), a["C_init"].double().numpy()
    Kn = a["K_new"].double().numpy()
    Xc = (a["anchors"].double().numpy() - C) @ R
    p = np.c_[Xc[:, 0] / Xc[:, 2] * Kn[0, 0] + Kn[0, 2], Xc[:, 1] / Xc[:, 2] * Kn[1, 1] + Kn[1, 2]]
    assert np.abs(p - a["anchors_px"].double().numpy()).max() < 0.05          # float32 storage of patch metres
    rec = json.loads(ds._read("ds4_000007", "json"))
    assert np.allclose(a["C_true"].numpy(), rec["pose_true"]["C_patch_m"], atol=1e-3)
    st = PriorViewSettings(fixed_epoch=0)
    fx = PriorViewDataset(ds.root, settings=st, augment=False)
    fx.set_epoch(5)
    c5 = fx[0]["C_init"].numpy()
    fx.set_epoch(9)
    assert np.allclose(fx[0]["C_init"].numpy(), c5)                             # frozen draws
    bt = collate([a, b])
    assert bt["anchors"].shape == (2, 500, 3) and bt["init_draws"]["matched"].shape == (2,)


def test_map_valid_keeps_dark_ground_and_drops_outside_the_mosaic():
    f = np.full((200, 200), 80, np.uint8)
    f[:, :30] = 0                                                     # outside the mosaic: border-connected, 15 % of the patch
    f[100:104, 100:104] = 0                                           # dark ground read back as 0 from the JPEG
    f[0, 150] = 0                                                     # a dark pixel on the border, tiny
    v = map_valid(f)
    assert not v[:, :30].any() and v[100:104, 100:104].all() and v[0, 150] and v[:, 30:].all()
    assert map_valid(np.full((50, 50), 7, np.uint8)).all()
