"""Batched Levenberg-Marquardt feature-metric pose solver (PyTorch, GPU), for inference over many hypotheses and for unrolled training.

    lv_q = [(F, c), ...]                    # query feature levels from geoloc.refine.net.RefineNet (level l at stride 2 ** l)
    ref = reference_terms(lv_r, anchors_px) # reference descriptors / confidences at the geo-anchors' reference pixels, per level
    R, t = hypothesis_grid(R_cw0, C0, sigma, cfg)                    # (B, M, 3, 3), (B, M, 3) world -> camera
    out = refine(lv_q, ref, anchors, mask, K, R, t, cfg, damping, priors)   # 3 levels, 2 / 3 / 4 iterations, best `keep` after level 2
    poses = unroll(lv_q, ref, anchors, mask, K, R, t, cfg, damping, priors) # training: one GN step per entry of cfg.schedule

Conventions
- World: the example's patch metres (E, N from the patch centre, z up; geoloc.refine.geometry). Camera axes x right, y down, z forward.
- Pose: world -> camera (R, t): X_c = R X + t. From a camera -> world rotation R_cw and centre C: R = R_cw^T, t = -R C.
- Update (PixLoc's left update in the camera frame): delta = (w, tau) (rotation first, as PiLoT), R <- exp(w) R, t <- exp(w) t + tau; so
  dX_c = -[X_c]x w + tau.
- Projection: u = fx X / Z + cx, v = fy Y / Z + cy (full-resolution pixels, integer = pixel centre); level l pixel = u / 2 ** l
  (geoloc.refine.net's mapping). Features are sampled bilinearly (grid_sample, align_corners=True); the feature gradient is the central
  difference over +-1 level pixel (PiLoT / PixLoc: interpolate_feature_map), divided by the stride for full-resolution pixels.
Residual and weights (PiLoT v2 eq. 1-2; main:pixloc/pixlib/geometry/costs.py DirectAbsoluteCost2.residual_jacobian_batch_quat):
  r_j = F_q(pi(K, R P_j + t)) - f_r,j                 f_r,j = the reference descriptor at anchor j's reference pixel (the reference is
                                                      rendered at the prior, so f_r is fixed per anchor; only the query side moves)
  w_j = valid_j * c_q(p_j) * c_r,j * rho'(|r_j|^2)    rho = Barron alpha 0 (Cauchy) with scale c (cfg.robust_c, PiLoT 0.1)
  g = sum_j w_j J_j^T r_j, H = sum_j w_j J_j^T J_j    J_j = J_f (C x 2) J_pix (2 x 6), via J_pix^T (J_f^T J_f) J_pix (no C x 6 tensor)
Priors (PiLoT v2 Sec. IV-D, supplement eq. 5-6: Hessian / gradient contributions added with weights; large residuals down-weighted):
  tilt    r = (g_c - g_meta) / sigma_tilt, g_c = R (0, 0, -1) the gravity direction in the camera; J = [-[g_c]x | 0] / sigma_tilt; yaw free
  height  r = (C_z - h_prior) / (sigma_frac h_prior), C = -R^T t; J = [0 | -R[:, 2]^T] / (sigma_frac h_prior)
  each with weight `weight` and the robust gate rho = Barron alpha 0 with scale `gate` on r^2 (so |r| > gate sigma is down-weighted).
Step (PixLoc optimizer_step): delta = -(H + diag(lambda * diag(H)).clamp(min eps))^-1 g, lambda = 10 ** (lo + sigmoid(p) (hi - lo)) per
  parameter (p: the learnable 6-vector `damping`, PixLoc's DampingNet "constant" with log range [-6, 5]; initial lambda
  10 ** cfg.damping_init_log10 = 0.01, damping_init); batched Cholesky on the GPU;
  a failed factorisation gives delta = 0 for that hypothesis.
Cost for ranking (cost-only pass, PiLoT v2 supplement Sec. IV-B): sum_j v_j c_q c_r rho(|r_j|^2) / sum_j v_j c_q c_r, plus the prior
  costs; a hypothesis whose visible fraction of anchors is below cfg.min_visible is "failed" (cost +inf).
All solver arithmetic is float32 with autocast off (features may come from an fp16 network).
"""

import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F


@dataclass
class PriorConfig:
    enabled: bool = False
    sigma: float = 1.0        # tilt: degrees; height: fraction of the prior height
    weight: float = 1.0
    gate: float = 3.0         # in units of sigma


@dataclass
class SolverConfig:
    iters: tuple = (4, 3, 2)                       # iterations at levels 0, 1, 2; run coarse to fine (level 2 first): 2, 3, 4
    schedule: tuple = (2, 2, 1, 1, 1, 0, 0, 0, 0)  # training unroll: one GN step per entry (PiLoT train config `scales`)
    robust_c: float = 0.1
    damping_range: tuple = (-6.0, 5.0)
    damping_init_log10: float = -2.0             # initial lambda (relative to diag H); PixLoc's sigmoid(0) = 10 ** -0.5 converged too slowly
    eps: float = 1e-6
    min_visible: float = 0.3
    keep: int = 32                                 # hypotheses kept after the coarse level
    grid_xy_sigma: tuple = (-2.0, -1.0, 0.0, 1.0, 2.0)
    grid_yaw_deg: tuple = (-8.0, -6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0, 8.0)
    z_min: float = 1.0
    detach_steps: bool = True                      # PiLoT detaches the pose between unrolled steps
    tilt: PriorConfig = field(default_factory=lambda: PriorConfig(sigma=1.0))
    height: PriorConfig = field(default_factory=lambda: PriorConfig(sigma=0.03))

    @staticmethod
    def from_dict(d: dict | None) -> "SolverConfig":
        d = dict(d or {})
        for k in ("tilt", "height"):
            if k in d and isinstance(d[k], dict):
                d[k] = PriorConfig(**d[k])
        for k in ("iters", "schedule", "damping_range", "grid_xy_sigma", "grid_yaw_deg"):
            if k in d:
                d[k] = tuple(d[k])
        return SolverConfig(**d)


# ---------------------------------------------------------------- rotations and poses

def skew(v: torch.Tensor) -> torch.Tensor:
    z = torch.zeros_like(v[..., 0])
    return torch.stack([torch.stack([z, -v[..., 2], v[..., 1]], -1), torch.stack([v[..., 2], z, -v[..., 0]], -1),
                        torch.stack([-v[..., 1], v[..., 0], z], -1)], -2)


def so3_exp(w: torch.Tensor) -> torch.Tensor:
    """Rodrigues, (..., 3) -> (..., 3, 3); Taylor terms below 1e-4 rad (differentiable at 0)."""
    th2 = (w * w).sum(-1, keepdim=True)[..., None]
    th = th2.clamp(min=1e-16).sqrt()
    small = th2 < 1e-8
    a = torch.where(small, 1.0 - th2 / 6.0, torch.sin(th) / th)
    b = torch.where(small, 0.5 - th2 / 24.0, (1.0 - torch.cos(th)) / th2.clamp(min=1e-16))
    W = skew(w)
    eye = torch.eye(3, dtype=w.dtype, device=w.device).expand(W.shape)
    return eye + a * W + b * (W @ W)


def world_to_camera(R_cw: torch.Tensor, C: torch.Tensor) -> tuple:
    R = R_cw.transpose(-1, -2)
    return R, -(R @ C[..., None])[..., 0]


def camera_centre(R: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    return -(R.transpose(-1, -2) @ t[..., None])[..., 0]


def rot_z(theta: torch.Tensor) -> torch.Tensor:
    """Counter-clockwise rotation about world z (ENU), (...,) rad -> (..., 3, 3)."""
    c, s = torch.cos(theta), torch.sin(theta)
    o, z = torch.ones_like(c), torch.zeros_like(c)
    return torch.stack([torch.stack([c, -s, z], -1), torch.stack([s, c, z], -1), torch.stack([z, z, o], -1)], -2)


def hypothesis_grid(R_cw: torch.Tensor, C: torch.Tensor, sigma: torch.Tensor, cfg: SolverConfig) -> tuple:
    """(B, M, 3, 3), (B, M, 3) world -> camera hypotheses around the start (R_cw (B, 3, 3) camera -> world, C (B, 3)):
    C + (dx, dy, 0) sigma for dx, dy in cfg.grid_xy_sigma, and the heading turned by psi in cfg.grid_yaw_deg about the world vertical
    through the camera (psi > 0 = clockwise seen from above, as scripts/analysis/pnp_heading_offset.py). M = len(xy) ** 2 * len(yaw)."""
    dev, dt = R_cw.device, R_cw.dtype
    xy = torch.tensor(cfg.grid_xy_sigma, device=dev, dtype=dt)
    yaw = torch.tensor(cfg.grid_yaw_deg, device=dev, dtype=dt) * (math.pi / 180.0)
    gy, gx, gp = torch.meshgrid(xy, xy, yaw, indexing="ij")
    dx, dy, psi = gx.reshape(-1), gy.reshape(-1), gp.reshape(-1)
    Rz = rot_z(-psi)                                                         # (M, 3, 3); clockwise heading = negative ENU angle
    R_cw_h = Rz[None] @ R_cw[:, None]
    off = torch.stack([dx, dy, torch.zeros_like(dx)], -1)[None] * sigma.reshape(-1, 1, 1)
    return world_to_camera(R_cw_h, C[:, None] + off)


# ---------------------------------------------------------------- robust loss

def barron(x: torch.Tensor, alpha: float, c: float) -> tuple:
    """Barron's loss of the SQUARED residual x for alpha in {0, 1, 2} with scale c: (rho, d rho / d x) (PixLoc scaled_barron)."""
    c2 = c * c
    if alpha == 0:
        return 2.0 * c2 * torch.log1p(0.5 * x / c2), 1.0 / (1.0 + 0.5 * x / c2)
    if alpha == 1:
        s = torch.sqrt(x / c2 + 1.0)
        return 2.0 * c2 * (s - 1.0), 1.0 / s
    if alpha == 2:
        return x, torch.ones_like(x)
    raise ValueError(alpha)


# ---------------------------------------------------------------- features

def sample(Fc: torch.Tensor, p: torch.Tensor, grads: bool) -> torch.Tensor:
    """Bilinear samples of Fc (B, C, H, W) at level pixels p (B, M, N, 2) -> (B, M, N, k, C), k = 5 with grads (p, +x, -x, +y, -y) else 1."""
    B, C, H, W = Fc.shape
    _, M, N, _ = p.shape
    if grads:
        d = torch.tensor([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]], dtype=p.dtype, device=p.device)
        q = p[..., None, :] + d                                               # (B, M, N, 5, 2)
    else:
        q = p[..., None, :]
    k = q.shape[-2]
    g = torch.stack([q[..., 0] / max(W - 1, 1) * 2 - 1, q[..., 1] / max(H - 1, 1) * 2 - 1], -1).reshape(B, M * N, k, 2)
    s = F.grid_sample(Fc, g, mode="bilinear", padding_mode="border", align_corners=True)   # (B, C, M * N, k)
    return s.permute(0, 2, 3, 1).reshape(B, M, N, k, C)


def reference_terms(levels_r: list, anchors_px: torch.Tensor) -> list:
    """Per level (f_r (B, N, C), c_r (B, N)): the reference descriptors / confidences at the anchors' reference pixels (B, N, 2)."""
    out = []
    for lvl, (Fr, Cr) in enumerate(levels_r):
        s = sample(torch.cat([Fr.float(), Cr.float()], 1), anchors_px.float()[:, None] / (2 ** lvl), grads=False)[:, 0, :, 0]
        out.append((s[..., :-1], s[..., -1]))
    return out


# ---------------------------------------------------------------- residuals, Jacobians, costs

def project(K: torch.Tensor, Xc: torch.Tensor) -> tuple:
    """K (B, 3, 3), Xc (B, M, N, 3) -> pixels (B, M, N, 2), depth (B, M, N)."""
    fx, fy = K[:, 0, 0].reshape(-1, 1, 1), K[:, 1, 1].reshape(-1, 1, 1)
    cx, cy = K[:, 0, 2].reshape(-1, 1, 1), K[:, 1, 2].reshape(-1, 1, 1)
    z = Xc[..., 2]
    zs = z.clamp(min=1e-6)
    return torch.stack([fx * Xc[..., 0] / zs + cx, fy * Xc[..., 1] / zs + cy], -1), z


def pixel_jacobian(K: torch.Tensor, Xc: torch.Tensor) -> torch.Tensor:
    """d pixel / d delta (B, M, N, 2, 6) for the left camera-frame update delta = (w, tau): J_proj @ [-[X_c]x | I]."""
    fx, fy = K[:, 0, 0].reshape(-1, 1, 1), K[:, 1, 1].reshape(-1, 1, 1)
    X, Y, Z = Xc.unbind(-1)
    Zs = Z.clamp(min=1e-6)
    zero = torch.zeros_like(X)
    Jp = torch.stack([torch.stack([fx / Zs, zero, -fx * X / Zs ** 2], -1), torch.stack([zero, fy / Zs, -fy * Y / Zs ** 2], -1)], -2)
    eye = torch.eye(3, dtype=Xc.dtype, device=Xc.device).expand(*Xc.shape[:-1], 3, 3)
    JX = torch.cat([-skew(Xc), eye], -1)                                      # (B, M, N, 3, 6)
    return Jp @ JX


def visual_terms(lv_q: tuple, level: int, ref: tuple, anchors: torch.Tensor, mask: torch.Tensor, K: torch.Tensor, R: torch.Tensor,
                 t: torch.Tensor, cfg: SolverConfig, need_system: bool = True) -> dict:
    """Visual residual terms of hypotheses (R (B, M, 3, 3), t (B, M, 3)) at one level: g (B, M, 6), H (B, M, 6, 6), cost (B, M),
    visible fraction (B, M)."""
    Fq, Cq = lv_q
    f_r, c_r = ref
    s = float(2 ** level)
    Xc = (R[:, :, None] @ anchors[:, None, :, :, None])[..., 0] + t[:, :, None]          # (B, M, N, 3)
    p, z = project(K, Xc)
    pl = p / s
    H_l, W_l = Fq.shape[-2:]
    valid = (z > cfg.z_min) & (pl[..., 0] >= 1) & (pl[..., 0] <= W_l - 2) & (pl[..., 1] >= 1) & (pl[..., 1] <= H_l - 2)
    valid = valid & mask[:, None]
    smp = sample(torch.cat([Fq, Cq], 1), pl, grads=need_system)                          # (B, M, N, k, C + 1)
    f, cq = smp[..., 0, :-1], smp[..., 0, -1]
    r = f - f_r[:, None]
    e2 = (r * r).sum(-1)
    rho, drho = barron(e2, 0, cfg.robust_c)
    v = valid.to(r.dtype)
    wc = v * cq * c_r[:, None]
    cost = (wc * rho).sum(-1) / wc.sum(-1).clamp(min=1e-9)
    vis = v.sum(-1) / mask.to(r.dtype).sum(-1).clamp(min=1.0)[:, None]
    out = {"cost": cost, "visible": vis, "valid": valid, "p": p}
    if need_system:
        Jf = torch.stack([(smp[..., 1, :-1] - smp[..., 2, :-1]) * 0.5, (smp[..., 3, :-1] - smp[..., 4, :-1]) * 0.5], -1) / s  # (B,M,N,C,2)
        A = Jf.transpose(-1, -2) @ Jf                                                      # (B, M, N, 2, 2)
        b = (Jf.transpose(-1, -2) @ r[..., None])[..., 0]                                  # (B, M, N, 2)
        Jp = pixel_jacobian(K, Xc)                                                         # (B, M, N, 2, 6)
        w = wc * drho
        out["H"] = torch.einsum("bmn,bmnia,bmnij,bmnjc->bmac", w, Jp, A, Jp)
        out["g"] = torch.einsum("bmn,bmnia,bmni->bma", w, Jp, b)
    return out


def prior_terms(R: torch.Tensor, t: torch.Tensor, priors: dict | None, cfg: SolverConfig) -> dict:
    """g, H, cost of the enabled priors. priors: {"R_meta": (B, 3, 3) world -> camera from the metadata attitude, "h": (B,) prior camera
    height in world z}."""
    B, M = R.shape[:2]
    g = R.new_zeros(B, M, 6)
    H = R.new_zeros(B, M, 6, 6)
    cost = R.new_zeros(B, M)
    if not priors:
        return {"g": g, "H": H, "cost": cost}
    if cfg.tilt.enabled and "R_meta" in priors:
        sg = math.radians(cfg.tilt.sigma)
        gc = -R[..., :, 2]
        gm = -priors["R_meta"][:, None, :, 2]
        r = (gc - gm) / sg
        J = torch.cat([-skew(gc), torch.zeros_like(R)], -1) / sg                         # (B, M, 3, 6)
        rho, d = barron((r * r).sum(-1), 0, cfg.tilt.gate)
        w = cfg.tilt.weight * d
        g = g + w[..., None] * (J.transpose(-1, -2) @ r[..., None])[..., 0]
        H = H + w[..., None, None] * (J.transpose(-1, -2) @ J)
        cost = cost + cfg.tilt.weight * rho
    if cfg.height.enabled and "h" in priors:
        h = priors["h"].reshape(-1, 1)
        sc = cfg.height.sigma * h.abs().clamp(min=1.0)
        Cz = camera_centre(R, t)[..., 2]
        r = (Cz - h) / sc
        J = torch.cat([torch.zeros_like(R[..., 0, :]), -R[..., :, 2]], -1) / sc[..., None]   # (B, M, 6)
        rho, d = barron(r * r, 0, cfg.height.gate)
        w = cfg.height.weight * d
        g = g + (w * r)[..., None] * J
        H = H + w[..., None, None] * (J[..., :, None] * J[..., None, :])
        cost = cost + cfg.height.weight * rho
    return {"g": g, "H": H, "cost": cost}


def damping_init(cfg: SolverConfig) -> torch.Tensor:
    """The 6-vector p with damping_lambda(p) = 10 ** cfg.damping_init_log10."""
    lo, hi = cfg.damping_range
    f = (cfg.damping_init_log10 - lo) / (hi - lo)
    return torch.full((6,), math.log(f / (1.0 - f)))


def damping_lambda(damping: torch.Tensor, cfg: SolverConfig) -> torch.Tensor:
    lo, hi = cfg.damping_range
    return 10.0 ** (lo + torch.sigmoid(damping) * (hi - lo))


def lm_update(R: torch.Tensor, t: torch.Tensor, g: torch.Tensor, H: torch.Tensor, lam: torch.Tensor, eps: float) -> tuple:
    """One damped step: (R', t', failed (B, M))."""
    diag = (H.diagonal(dim1=-2, dim2=-1) * lam).clamp(min=eps)
    Hd = H + torch.diag_embed(diag)
    L, info = torch.linalg.cholesky_ex(Hd)
    ok = info == 0
    eye = torch.eye(6, dtype=H.dtype, device=H.device)
    L = torch.where(ok[..., None, None], L, eye)                               # keep failed systems finite
    delta = -torch.cholesky_solve(g[..., None], L)[..., 0]
    ok = ok & torch.isfinite(delta).all(-1)                                  # NaN systems can factorise with info 0
    delta = torch.where(ok[..., None], delta, torch.zeros_like(delta))
    dR = so3_exp(delta[..., :3])
    R2 = dR @ R
    t2 = (dR @ t[..., None])[..., 0] + delta[..., 3:]
    return R2, t2, ~ok


def step(lv_q: list, ref: list, level: int, anchors, mask, K, R, t, cfg: SolverConfig, damping, priors) -> tuple:
    vt = visual_terms(lv_q[level], level, ref[level], anchors, mask, K, R, t, cfg)
    pt = prior_terms(R, t, priors, cfg)
    return lm_update(R, t, vt["g"] + pt["g"], vt["H"] + pt["H"], damping_lambda(damping, cfg), cfg.eps)


def total_cost(lv_q, ref, level, anchors, mask, K, R, t, cfg, priors) -> tuple:
    vt = visual_terms(lv_q[level], level, ref[level], anchors, mask, K, R, t, cfg, need_system=False)
    c = vt["cost"] + prior_terms(R, t, priors, cfg)["cost"]
    failed = vt["visible"] < cfg.min_visible
    return torch.where(failed, torch.full_like(c, float("inf")), c), vt["visible"]


def _cast(lv_q: list, ref: list, anchors, K, R, t, damping) -> tuple:
    lv = [(Fq.float(), Cq.float()) for Fq, Cq in lv_q]
    rf = [(f.float(), c.float()) for f, c in ref]
    return lv, rf, anchors.float(), K.float(), R.float(), t.float(), damping.float()


def refine(lv_q: list, ref: list, anchors, mask, K, R, t, cfg: SolverConfig, damping, priors: dict | None = None,
           timer=None) -> dict:
    """Inference over M hypotheses per example: levels 2, 1, 0 with cfg.iters[2], [1], [0] iterations; after level 2 keep the cfg.keep
    lowest-cost hypotheses; answer = the lowest final cost (level 0). Returns R, t (B, 3, 3), (B, 3) of the best, its index among the kept,
    the kept hypotheses' final R, t, costs (B, keep) and the indices of the kept into the input M. `timer(name)` (optional) is called after
    each level (for timing with CUDA syncs)."""
    with torch.autocast(device_type=R.device.type, enabled=False):
        lv_q, ref, anchors, K, R, t, damping = _cast(lv_q, ref, anchors, K, R, t, damping)
        B, M = R.shape[:2]
        kept = torch.arange(M, device=R.device).expand(B, M)
        for i, level in enumerate((2, 1, 0)):
            for _ in range(cfg.iters[level]):
                R, t, _ = step(lv_q, ref, level, anchors, mask, K, R, t, cfg, damping, priors)
            if i == 0 and R.shape[1] > cfg.keep:
                c, _ = total_cost(lv_q, ref, level, anchors, mask, K, R, t, cfg, priors)
                idx = torch.topk(-torch.nan_to_num(c, nan=float("inf")), cfg.keep, dim=1).indices
                R = torch.gather(R, 1, idx[..., None, None].expand(-1, -1, 3, 3))
                t = torch.gather(t, 1, idx[..., None].expand(-1, -1, 3))
                kept = torch.gather(kept, 1, idx)
            if timer is not None:
                timer(f"level{level}")
        c, vis = total_cost(lv_q, ref, 0, anchors, mask, K, R, t, cfg, priors)
        best = torch.argmin(torch.nan_to_num(c, nan=float("inf")), 1)
        bR = R[torch.arange(B), best]
        bt = t[torch.arange(B), best]
        if timer is not None:
            timer("final_cost")
    return {"R": bR, "t": bt, "best": best, "R_all": R, "t_all": t, "cost": c, "visible": vis, "kept": kept}


def unroll(lv_q: list, ref: list, anchors, mask, K, R, t, cfg: SolverConfig, damping, priors: dict | None = None) -> list:
    """Training: one GN step per entry of cfg.schedule (levels), starting from (R, t) (B, M, ...); returns the pose after every step
    [(R_1, t_1), ..., (R_S, t_S)]. The pose is detached between steps when cfg.detach_steps (PiLoT)."""
    out = []
    with torch.autocast(device_type=R.device.type, enabled=False):
        lv_q, ref, anchors, K, R, t, damping = _cast(lv_q, ref, anchors, K, R, t, damping)
        for level in cfg.schedule:
            if cfg.detach_steps:
                R, t = R.detach(), t.detach()
            R, t, _ = step(lv_q, ref, level, anchors, mask, K, R, t, cfg, damping, priors)
            out.append((R, t))
    return out


# ---------------------------------------------------------------- training loss and metrics

def reprojection_loss(poses: list, R_true, t_true, anchors, mask, K, width: int, height: int, success_thresh: float = 3.0) -> dict:
    """PiLoT's unrolled loss (train:models/PiLoT.py loss; v2 supplement eq. 7-8): per step i, e_i = mean over anchors visible at the
    true pose of Barron(alpha 1, c 2)(|p_i - p*|^2) / 4, clamped at 50; a sample counts at step i when e_i < success_thresh x (S - i)
    (all count at i = 0); loss_i = mean of e_i over counted samples; total = mean over steps. Poses (B, 1, ...) (the first hypothesis)."""
    with torch.autocast(device_type=R_true.device.type, enabled=False):
        Xs = (R_true[:, None] @ anchors[..., None])[..., 0] + t_true[:, None]
        ps, zs = project(K, Xs[:, None])
        ps, zs = ps[:, 0], zs[:, 0]
        vis = mask & (zs > 0) & (ps[..., 0] >= 0) & (ps[..., 0] <= width - 1) & (ps[..., 1] >= 0) & (ps[..., 1] <= height - 1)
        v = vis.float()
        S = len(poses)
        total, per = 0.0, []
        for i, (R, t) in enumerate(poses):
            X = (R[:, 0, None] @ anchors[..., None])[..., 0] + t[:, 0, None]
            p, _ = project(K, X[:, None])
            d2 = ((p[:, 0] - ps) ** 2).sum(-1)
            rho, _ = barron(d2, 1, 2.0)
            e = ((rho / 4.0) * v).sum(-1) / v.sum(-1).clamp(min=1.0)
            e = e.clamp(max=50.0)
            ok = (e < success_thresh * (S - i)) if i > 0 else torch.ones_like(e, dtype=torch.bool)
            li = (e * ok).sum() / ok.sum().clamp(min=1)
            per.append(li.detach())
            total = total + li / S
    return {"total": total, "per_step": torch.stack(per), "visible": v.sum(-1)}


def pose_errors(R, t, R_true, t_true, sigma) -> dict:
    """Horizontal position error (m, and / sigma), rotation angle (deg) and heading difference (deg, clockwise > 0) of world -> camera
    poses (B, 3, 3), (B, 3) vs the truth. Float64; angle = atan2(|antisymmetric part|, (trace - 1) / 2), well-conditioned near 0
    (arccos of the trace of float32-stored rotations reads about 0.02 deg for identical ones)."""
    R, t, R_true, t_true, sigma = (x.detach().double() if torch.is_tensor(x) else x for x in (R, t, R_true, t_true, sigma))
    C, Ct = camera_centre(R, t), camera_centre(R_true, t_true)
    dxy = (C[..., :2] - Ct[..., :2]).norm(dim=-1)
    dR = R @ R_true.transpose(-1, -2)
    v = torch.stack([dR[..., 2, 1] - dR[..., 1, 2], dR[..., 0, 2] - dR[..., 2, 0], dR[..., 1, 0] - dR[..., 0, 1]], -1) / 2   # sin(angle) axis
    ang = torch.rad2deg(torch.atan2(v.norm(dim=-1), (dR.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2))
    top = lambda Rw: Rw.transpose(-1, -2)[..., :, 1] * -1.0                                  # noqa: E731  camera -y in the world
    a, b = top(R), top(R_true)
    yaw = torch.rad2deg(torch.atan2(a[..., 0], a[..., 1]) - torch.atan2(b[..., 0], b[..., 1]))
    yaw = (yaw + 180.0) % 360.0 - 180.0
    return {"pos_m": dxy, "pos_sigma": dxy / sigma, "rot_deg": ang, "yaw_deg": yaw, "dz_m": C[..., 2] - Ct[..., 2]}
