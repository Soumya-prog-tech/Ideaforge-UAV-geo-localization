"""Fixed camera boresight R_bs from image <-> ground correspondences (a camera property, fitted on development data only).

Model (geoloc.geometry.attitude): R_cam2world = R_b2n @ R_bs @ R_mount. For a frame with the camera centre fixed at the GPS position
(E, N, h above the ground datum) and the metadata attitude, a ground point X = (E, N, z) projects to the pixel
    K [R_cam2world^T (X - C)] ; R_bs = Rz(yaw_bs) Ry(pitch_bs) Rx(roll_bs)   (angles in degrees, body axes)
and the three boresight angles are fitted jointly over all frames by minimising the pixel reprojection error with a Huber loss.
`free_scale=True` adds one free height scale per frame (h_i = h exp(s_i)), to separate a height / scale error from a tilt.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from geoloc.geometry.attitude import _NED_TO_ENU, R_MOUNT, body_to_ned, boresight_rotation


@dataclass
class FitFrame:
    """One frame: uv (N, 2) undistorted pixels (corner origin), X (N, 3) ground points relative to the camera's (E, N) with z above the
    datum (0 = flat take-off ground), h camera height above the datum, yaw / pitch / roll the metadata attitude (yaw in the grid frame)."""
    uv: np.ndarray
    X: np.ndarray
    h: float
    yaw: float
    pitch: float
    roll: float
    block: str = ""
    name: str = ""


def _stack(frames):
    uv = np.concatenate([f.uv for f in frames])
    X = np.concatenate([f.X for f in frames])
    idx = np.concatenate([np.full(len(f.uv), i) for i, f in enumerate(frames)])
    A = np.stack([_NED_TO_ENU @ body_to_ned(f.yaw, f.pitch, f.roll) for f in frames])         # (F, 3, 3)
    h = np.array([f.h for f in frames])
    return uv, X, idx, A, h


def _project(uv_unused, X, idx, A, h, B, K, scale=None):
    hh = h[idx] * (np.exp(scale[idx]) if scale is not None else 1.0)
    d = X - np.c_[np.zeros(len(X)), np.zeros(len(X)), hh]                          # X - C, camera at (0, 0, h)
    Rc2w = np.einsum("fij,jk->fik", A, B)[idx]                                        # (N, 3, 3)
    Xc = np.einsum("nij,ni->nj", Rc2w, d)                                              # R^T (X - C)
    return Xc[:, :2] / Xc[:, 2:3] * K[0, 0] + K[:2, 2]


def _solve_scales(X, uv, idx, A, h, B, K, F, s0, f_scale, iters=20):
    """Per-frame log height scale s_i minimising the Huber-weighted reprojection error for a fixed boresight (1-D Gauss-Newton, all frames
    at once). The projection is x/z of Xc = R^T X - h e^s R^T e3, so only the camera height changes."""
    Rc2w = np.einsum("fij,jk->fik", A, B)[idx]
    Rt_X = np.einsum("nij,ni->nj", Rc2w, X)                                     # R^T X
    Bz = Rc2w[:, 2, :]                                                           # R^T e3 = third row of R_c2w... (R^T e3)_j = R_c2w[2, j]
    s = s0.copy()
    for _ in range(iters):
        t = (h * np.exp(s))[idx]
        Xc = Rt_X - t[:, None] * Bz
        z = Xc[:, 2]
        uvp = Xc[:, :2] / z[:, None] * K[0, 0] + K[:2, 2]
        r = uvp - uv
        dxz = (-Bz[:, :2] * z[:, None] + Xc[:, :2] * Bz[:, 2:3]) / (z[:, None] ** 2)           # d(x/z)/dt
        J = K[0, 0] * dxz * t[:, None]                                                          # d uv / d s
        nr = np.hypot(r[:, 0], r[:, 1])
        w = np.where(nr <= f_scale, 1.0, f_scale / np.maximum(nr, 1e-12))                       # Huber IRLS weight
        num = np.bincount(idx, weights=w * np.sum(J * r, 1), minlength=F)
        den = np.bincount(idx, weights=w * np.sum(J * J, 1), minlength=F) + 1e-9
        s = np.clip(s - num / den, -0.5, 0.5)
    return s


def fit_boresight(frames, K: np.ndarray, free_scale: bool = False, f_scale: float = 1.0, x0=None) -> dict:
    """{'boresight': (roll, pitch, yaw) deg, 'rmse_px', 'median_px', 'n_frames', 'n_points', 'scale': per-frame log-scale or None, 'cost'}.

    free_scale: variable projection, the per-frame log height scales are re-solved inside every evaluation of the three angles."""
    uv, X, idx, A, h = _stack(frames)
    F = len(frames)
    state = {"s": np.zeros(F)}

    def res(x):
        B = boresight_rotation(x) @ R_MOUNT
        if free_scale:
            state["s"] = _solve_scales(X, uv, idx, A, h, B, K, F, state["s"], f_scale)
        return (_project(uv, X, idx, A, h, B, K, state["s"] if free_scale else None) - uv).ravel()

    x_init = np.zeros(3) if x0 is None else np.asarray(x0, float)
    sol = least_squares(res, x_init, loss="huber", f_scale=f_scale, diff_step=3e-3, x_scale=1.0)
    r = res(sol.x).reshape(-1, 2)
    return {"boresight": tuple(float(v) for v in sol.x), "rmse_px": float(np.sqrt(np.mean(np.sum(r ** 2, 1)))),
            "median_px": float(np.median(np.hypot(r[:, 0], r[:, 1]))), "n_frames": F, "n_points": len(uv),
            "scale": state["s"].copy() if free_scale else None, "cost": float(sol.cost)}
