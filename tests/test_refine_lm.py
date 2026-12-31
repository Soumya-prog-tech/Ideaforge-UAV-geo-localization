"""geoloc/refine/lm.py: rotations, hypothesis grid, Jacobians vs finite differences, LM update, oracle convergence, loss (CPU)."""

import math

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from geoloc.refine import geometry as G
from geoloc.refine import lm

K_NP = np.array([[202.4, 0.0, 159.5], [0.0, 202.4, 127.5], [0.0, 0.0, 1.0]])
W, H = 320, 256


def test_so3_exp_matches_scipy_including_small_angles():
    rng = np.random.default_rng(0)
    w = np.r_[rng.normal(0, 1, (20, 3)), rng.normal(0, 1e-6, (5, 3)), np.zeros((1, 3))]
    R = lm.so3_exp(torch.tensor(w)).numpy()
    assert np.abs(R - Rotation.from_rotvec(w).as_matrix()).max() < 1e-12


def test_pose_round_trip_and_grid():
    R_cw = torch.tensor(G.rotation(30.0, 0.0, 0.0, 0.0))[None]
    C = torch.tensor([[10.0, -5.0, 400.0]], dtype=torch.float64)
    R, t = lm.world_to_camera(R_cw, C)
    assert torch.allclose(lm.camera_centre(R, t), C)
    cfg = lm.SolverConfig()
    Rg, tg = lm.hypothesis_grid(R_cw, C, torch.tensor([12.0], dtype=torch.float64), cfg)
    assert Rg.shape == (1, 225, 3, 3)
    Cg = lm.camera_centre(Rg, tg)[0]
    off = (Cg[:, :2] - C[0, :2]) / 12.0
    assert torch.allclose(Cg[:, 2], C[0, 2].expand(225)) and set(np.round(off.flatten().numpy(), 9)) == {-2.0, -1.0, 0.0, 1.0, 2.0}
    top = lambda Rw: -Rw.transpose(-1, -2)[..., :, 1]                    # noqa: E731
    az = lambda v: torch.rad2deg(torch.atan2(v[..., 0], v[..., 1]))     # noqa: E731
    d = (az(top(Rg[0])) - az(top(R[0])) + 180) % 360 - 180
    assert set(np.round(d.numpy(), 6)) == set(cfg.grid_yaw_deg)          # heading offsets, clockwise > 0


def _scene(B=2, M=3, N=150, dt=torch.float64):
    K = torch.tensor(K_NP, dtype=dt).expand(B, 3, 3).clone()
    R_cw = torch.stack([torch.tensor(G.rotation(20.0 + 50 * b, 2.0, -1.0, 0.3), dtype=dt) for b in range(B)])
    C0 = torch.tensor([[5.0, -8.0, 500.0], [-20.0, 10.0, 450.0]], dtype=dt)[:B]
    cfg = lm.SolverConfig(grid_xy_sigma=(0.0, 1.0), grid_yaw_deg=(0.0, 2.0))
    Rh, th = lm.hypothesis_grid(R_cw, C0, torch.full((B,), 8.0, dtype=dt), cfg)
    rng = np.random.default_rng(0)
    xy = rng.uniform([20, 20], [W - 20, H - 20], (N, 2))
    ray = torch.tensor(np.c_[(xy[:, 0] - K_NP[0, 2]) / K_NP[0, 0], (xy[:, 1] - K_NP[1, 2]) / K_NP[1, 1], np.ones(N)], dtype=dt)
    d = (R_cw[:, None] @ ray[None, :, :, None])[..., 0]
    anchors = C0[:, None] + d * ((0.0 - C0[:, None, 2:3]) / d[..., 2:3])
    return K, Rh[:, :M], th[:, :M], anchors


def _apply(R, t, k, h):
    dl = torch.zeros(*R.shape[:2], 6, dtype=R.dtype)
    dl[..., k] = h
    dR = lm.so3_exp(dl[..., :3])
    return dR @ R, (dR @ t[..., None])[..., 0] + dl[..., 3:]


def test_pixel_jacobian_matches_finite_differences():
    K, R, t, X = _scene()

    def pix(R, t):
        Xc = (R[:, :, None] @ X[:, None, :, :, None])[..., 0] + t[:, :, None]
        return lm.project(K, Xc)[0], Xc

    _, Xc = pix(R, t)
    J = lm.pixel_jacobian(K, Xc)
    fd = torch.stack([(pix(*_apply(R, t, k, 1e-6))[0] - pix(*_apply(R, t, k, -1e-6))[0]) / 2e-6 for k in range(6)], -1)
    assert (J - fd).abs().max() < 1e-5 * fd.abs().max()


@pytest.mark.parametrize("name", ["tilt", "height"])
def test_prior_jacobians_match_finite_differences(name):
    K, R, t, _ = _scene()
    pri = {"R_meta": torch.stack([torch.tensor(G.rotation(21.0, 1.0, -0.2, 0.3)).T] * 2), "h": torch.tensor([510.0, 440.0], dtype=torch.float64)}
    cfg = lm.SolverConfig(tilt=lm.PriorConfig(enabled=name == "tilt", sigma=1.0, weight=1.0, gate=1e6),
                          height=lm.PriorConfig(enabled=name == "height", sigma=0.03, weight=1.0, gate=1e6))

    def r(R, t):
        if name == "tilt":
            return (-R[..., :, 2] + pri["R_meta"][:, None, :, 2]) / math.radians(1.0)
        h = pri["h"].reshape(-1, 1)
        return ((lm.camera_centre(R, t)[..., 2] - h) / (0.03 * h))[..., None]

    fd = torch.stack([(r(*_apply(R, t, k, 1e-6)) - r(*_apply(R, t, k, -1e-6))) / 2e-6 for k in range(6)], -1)
    pt = lm.prior_terms(R, t, pri, cfg)
    Hf = fd.transpose(-1, -2) @ fd
    gf = (fd.transpose(-1, -2) @ r(R, t)[..., None])[..., 0]
    assert (pt["H"] - Hf).abs().max() < 1e-5 * Hf.abs().max() and (pt["g"] - gf).abs().max() < 1e-5 * gf.abs().max()


def test_visual_system_matches_direct_assembly_and_finite_differences():
    K, R, t, X = _scene()
    B, M, N, C = R.shape[0], R.shape[1], X.shape[1], 6
    v, u = torch.meshgrid(torch.arange(H, dtype=torch.float64), torch.arange(W, dtype=torch.float64), indexing="ij")
    per = [(50, 70), (90, -60), (60, 200), (-80, 45), (120, 90), (70, -110)]
    Fq = torch.stack([torch.sin(2 * math.pi * (u / a + v / b) + c) for c, (a, b) in enumerate(per)])[None].expand(B, C, H, W).contiguous()
    f_r = torch.randn(B, N, C, generator=torch.Generator().manual_seed(0), dtype=torch.float64) * 0.3
    ones = torch.ones(B, N, dtype=torch.float64)
    cfg = lm.SolverConfig()
    vt = lm.visual_terms((Fq, torch.ones(B, 1, H, W, dtype=torch.float64)), 0, (f_r, ones), X, ones.bool(), K, R, t, cfg)
    Xc = (R[:, :, None] @ X[:, None, :, :, None])[..., 0] + t[:, :, None]
    p = lm.project(K, Xc)[0]
    s5 = lm.sample(Fq, p, True)
    Jf = torch.stack([(s5[..., 1, :] - s5[..., 2, :]) * 0.5, (s5[..., 3, :] - s5[..., 4, :]) * 0.5], -1)
    J = Jf @ lm.pixel_jacobian(K, Xc)
    r = s5[..., 0, :] - f_r[:, None]
    _, d = lm.barron((r * r).sum(-1), 0, cfg.robust_c)
    w = vt["valid"].double() * d
    Hd = torch.einsum("bmn,bmnci,bmncj->bmij", w, J, J)
    gd = torch.einsum("bmn,bmnci,bmnc->bmi", w, J, r)
    assert (vt["H"] - Hd).abs().max() < 1e-9 * Hd.abs().max() and (vt["g"] - gd).abs().max() < 1e-9 * gd.abs().max()

    def res(R, t):
        Xc = (R[:, :, None] @ X[:, None, :, :, None])[..., 0] + t[:, :, None]
        return lm.sample(Fq, lm.project(K, Xc)[0], False)[..., 0, :]

    hr, ht = 1.0 / K_NP[0, 0], 480.0 / K_NP[0, 0]                          # about 1 px of motion: the solver's +-1 px difference
    fd = torch.stack([(res(*_apply(R, t, k, hh)) - res(*_apply(R, t, k, -hh))) / (2 * hh) for k, hh in zip(range(6), [hr] * 3 + [ht] * 3)], -1)
    e = (J - fd).abs() / fd.abs().clamp(min=1e-2 * fd.abs().max())
    assert torch.median(e) < 0.02 and torch.quantile(e.flatten(), 0.95) < 0.15


def test_damping_init():
    cfg = lm.SolverConfig()
    assert torch.allclose(lm.damping_lambda(lm.damping_init(cfg), cfg), torch.full((6,), 0.01))


def test_lm_update_zero_gradient_and_failed_factorisation():
    _, R, t, _ = _scene()
    g = torch.zeros(*R.shape[:2], 6, dtype=R.dtype)
    Hm = torch.eye(6, dtype=R.dtype).expand(*R.shape[:2], 6, 6).clone()
    R2, t2, failed = lm.lm_update(R, t, g, Hm, torch.full((6,), 0.1, dtype=R.dtype), 1e-6)
    assert torch.allclose(R2, R) and torch.allclose(t2, t) and not failed.any()
    Hm[0, 0] = -10.0 * torch.eye(6, dtype=R.dtype)                          # negative definite: the factorisation fails
    R3, t3, failed = lm.lm_update(R, t, torch.ones_like(g), Hm, torch.full((6,), 0.1, dtype=R.dtype), 1e-6)
    assert failed[0, 0] and not failed[0, 1] and torch.allclose(R3[0, 0], R[0, 0]) and torch.isfinite(t3).all()


def test_reprojection_loss_is_zero_at_the_truth():
    K, R, t, X = _scene(M=1)
    mask = torch.ones(X.shape[:2], dtype=torch.bool)
    L = lm.reprojection_loss([(R, t)] * 3, R[:, 0], t[:, 0], X, mask, K, W, H)
    assert float(L["total"]) < 1e-12
    R1, t1 = _apply(R, t, 3, 2.0)
    L1 = lm.reprojection_loss([(R1, t1)] * 3, R[:, 0], t[:, 0], X, mask, K, W, H)
    assert float(L1["total"]) > 0.1


def test_oracle_features_recover_a_known_offset():
    """Identity features (the image itself, blurred per level) on a synthetic textured ground: from a 0.6 sigma / 2 deg offset prior the
    single-start solver (initial damping 0.01) gets the position within 0.05 sigma."""
    import cv2

    from geoloc.refine.prior_view import lift_anchors, prior_view
    rng = np.random.default_rng(0)
    S, alt, sigma = 640, 300.0, 10.0
    tex = sum(w * cv2.GaussianBlur(rng.normal(0, 1, (S, S)).astype(np.float32), (0, 0), s) for s, w in ((2, 0.6), (6, 1.0), (16, 1.6)))
    patch = (0.05 + 0.9 * (tex - tex.min()) / (tex.max() - tex.min())).astype(np.float32)
    gsd = 0.8 * alt / K_NP[0, 0]
    R_t, C_t = G.rotation(30.0, 1.5, -1.0, 0.0), np.array([0.0, 0.0, alt])
    q, _ = G.project_patch(patch, gsd, R_t, C_t, G.pinhole_rays(K_NP, W, H))
    R0, C0 = G.rotation(32.0, 1.5, -1.0, 0.0), np.array([0.6 * sigma, -0.3 * sigma, alt])
    pv = prior_view(patch, np.ones_like(patch, bool), gsd, R0, C0, K_NP, W, H)
    A, apx, aok = lift_anchors(rng, pv, gsd, S, 500, 2)

    def levels(img):
        out = []
        for lvl in range(3):
            s = 2 ** lvl
            b = cv2.GaussianBlur(img, (0, 0), float(s)) if s > 1 else img
            f = torch.as_tensor(np.ascontiguousarray(b[::s, ::s]))[None, None]
            out.append((f, torch.ones_like(f)))
        return out

    t = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32)[None]          # noqa: E731
    ref = lm.reference_terms(levels(pv["ref"]), t(apx))
    Rs, ts = lm.world_to_camera(t(R0), t(C0))
    out = lm.refine(levels(q.astype(np.float32)), ref, t(A), torch.as_tensor(aok)[None], t(K_NP), Rs[:, None], ts[:, None],
                    lm.SolverConfig(), lm.damping_init(lm.SolverConfig()))
    Rt, tt = lm.world_to_camera(t(R_t), t(C_t))
    e0 = lm.pose_errors(Rs, ts, Rt, tt, torch.tensor([sigma]))
    e = lm.pose_errors(out["R"], out["t"], Rt, tt, torch.tensor([sigma]))
    assert float(e0["pos_sigma"]) > 0.6 and float(e["pos_sigma"]) < 0.05 and float(e["rot_deg"]) < 0.1
