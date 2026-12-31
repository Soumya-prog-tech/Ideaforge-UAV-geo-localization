"""PnP pose from a verified candidate's inliers (config `fine.position: pnp`): the camera centre as the answer instead of the
similarity extrapolated to the nadir anchor.

The anchor answer is the fitted similarity evaluated at the pixel below the camera, which sits h*tan(tilt) = 14-80 m from the image
centre: a tilt error of d degrees moves it by h*tan(d). PnP instead solves the camera pose from the inlier correspondences
(undistorted image pixel <-> map point (E, N, ground height)); the answer is the camera centre (E, N).

A planar scene makes tilt and translation nearly ambiguous, so the solve carries WEAK PRIORS (a small least squares, not a bare solvePnP):
    residuals = reprojection (pixels)  +  rotation / sigma_att (toward the metadata attitude incl. boresight, default 3 deg)
                                        +  (camera height - h0) / (sigma_h * h0)   (toward the metadata / DEM height, default 5 %)
Start points: the metadata pose at the anchor position, and (flat ground) the two IPPE solutions of cv2.solvePnPGeneric; the lowest
total cost wins. Fixed rejection rules, set now and not tuned, fall back to the anchor answer (logged as `status`):
inliers < 12, reprojection RMSE > 3 px, |attitude change| > 10 deg, |height change| > 20 %.

World frame of the solve: x east, y north, z up, origin at the anchor point on the ground, z measured from the take-off datum
(camera prior height = alt; a ground point at DEM height g has z = g - H_takeoff, 0 on flat ground).
"""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from geoloc.geometry.attitude import R_MOUNT

DEFAULTS = {"sigma_att_deg": 3.0, "sigma_h_frac": 0.05, "min_inliers": 12, "max_rmse_px": 3.0,
            "max_att_deg": 10.0, "max_h_frac": 0.20}


@dataclass
class PnPResult:
    status: str                  # ok | few_inliers | no_solution | rmse | attitude | height
    e: float = np.nan            # camera centre (UTM metres)
    n: float = np.nan
    h: float = np.nan            # camera height above the datum (m)
    rmse_px: float = np.nan
    datt_deg: float = np.nan     # rotation angle between the solved and the prior attitude
    dh_frac: float = np.nan      # (solved height - h0) / h0
    d_body: tuple = (np.nan, np.nan, np.nan)   # solved minus prior attitude as body-frame (roll, pitch, yaw) degrees
    n_inliers: int = 0


def _project(R, C, X, K):
    """Pixels of world points X (N, 3) for world->camera rotation R and camera centre C."""
    Xc = (X - C) @ R.T
    uv = Xc[:, :2] / Xc[:, 2:3]
    return uv * K[0, 0] + K[:2, 2]


def _residuals(x, X, uv, K, R0, C0, h0, h_ref, cfg):
    R = Rotation.from_rotvec(x[:3]).as_matrix() @ R0
    C = np.array([C0[0] + x[3], C0[1] + x[4], x[5]])
    r_img = (_project(R, C, X, K) - uv).ravel()
    r_att = x[:3] / np.radians(cfg["sigma_att_deg"])
    r_h = np.array([(x[5] - h0) / (cfg["sigma_h_frac"] * h_ref)])
    return np.concatenate([r_img, r_att, r_h])


def _ippe_starts(X, uv, K, R0):
    """Rotation-vector offsets (relative to R0) and camera centres of the IPPE solutions of a planar scene, or []."""
    if np.ptp(X[:, 2]) > 1e-6 or len(X) < 4:
        return []
    obj = np.c_[X[:, 0], X[:, 1], np.zeros(len(X))].astype(np.float64)
    try:
        n, rvecs, tvecs, _ = cv2.solvePnPGeneric(obj, uv.astype(np.float64), K, None, flags=cv2.SOLVEPNP_IPPE)
    except cv2.error:
        return []
    out = []
    for rv, tv in zip(rvecs, tvecs):
        R = cv2.Rodrigues(rv)[0]
        C = (-R.T @ tv.ravel())
        if C[2] <= 0:                                  # the camera must be above the ground
            continue
        out.append((Rotation.from_matrix(R @ R0.T).as_rotvec(), C))
    return out


def solve_pnp(uv: np.ndarray, X: np.ndarray, K: np.ndarray, R0: np.ndarray, anchor_en, h0: float, origin_en,
              cfg: dict | None = None, h_ref: float | None = None) -> PnPResult:
    """Camera pose from N correspondences.

    uv: (N, 2) undistorted image pixels (corner origin); X: (N, 3) world points, columns (E - origin_e, N - origin_n, z) with z the ground
    height above the datum; K: intrinsics of that image; R0: prior world -> camera rotation (ENU); anchor_en: (E, N) of the anchor answer
    (the start position); h0: prior camera height above the datum (the metadata altitude `alt`); h_ref: the height the 5 % prior and the 20 % rule
    are relative to (default h0; with a DEM the height above the ground there); origin_en: the (E, N) subtracted from X. Returns a PnPResult in UTM."""
    cfg = {**DEFAULTS, **(cfg or {})}
    h_ref = h0 if h_ref is None else float(h_ref)
    n = len(uv)
    if n < cfg["min_inliers"]:
        return PnPResult("few_inliers", n_inliers=n)
    C0 = np.array([anchor_en[0] - origin_en[0], anchor_en[1] - origin_en[1], h0])
    starts = [(np.zeros(3), C0)] + _ippe_starts(X, uv, K, R0)
    best = None
    for rv, C in starts:
        x0 = np.r_[rv, C[0] - C0[0], C[1] - C0[1], C[2]]
        try:
            sol = least_squares(_residuals, x0, args=(X, uv, K, R0, C0, h0, h_ref, cfg), method="lm")
        except (ValueError, np.linalg.LinAlgError):
            continue
        if best is None or sol.cost < best.cost:
            best = sol
    if best is None:
        return PnPResult("no_solution", n_inliers=n)
    x = best.x
    R = Rotation.from_rotvec(x[:3]).as_matrix() @ R0
    C = np.array([C0[0] + x[3], C0[1] + x[4], x[5]])
    rmse = float(np.sqrt(np.mean(np.sum((_project(R, C, X, K) - uv) ** 2, axis=1))))
    datt = float(np.degrees(np.linalg.norm(x[:3])))
    dh = float((x[5] - h0) / h_ref)
    # the attitude change as the small body-frame rotation R_bs' = R_bs @ D (same meaning as the Part 2 boresight):
    # camera-axes difference dC = R0 R^T (R_c2w_new = R_c2w_old dC), in body axes D = R_mount dC R_mount^T, angles (roll, pitch, yaw)
    D = R_MOUNT @ (R0 @ R.T) @ R_MOUNT.T
    d_body = tuple(float(v) for v in np.degrees(Rotation.from_matrix(D).as_rotvec()))
    status = "ok"
    if rmse > cfg["max_rmse_px"]:
        status = "rmse"
    elif datt > cfg["max_att_deg"]:
        status = "attitude"
    elif abs(dh) > cfg["max_h_frac"]:
        status = "height"
    return PnPResult(status, float(C[0] + origin_en[0]), float(C[1] + origin_en[1]), float(C[2]), rmse, datt, dh, d_body, n)


def correspondences(debug: dict, nv, transform) -> tuple[np.ndarray, np.ndarray]:
    """(image pixels (N, 2), map points (N, 2) E, N) of the INLIERS in `debug` (check_tile with debug=True).

    The query tile is the photo warped by nv.view.H after the INTER_AREA pre-downscale, so a tile pixel goes back to the original
    undistorted photo through the inverse homography and the pre-scale (a pure scale in the corner-origin convention). The map
    tile pixel goes to UTM through its Affine `transform`."""
    from geoloc.geometry.homography import apply_homography
    inl = np.asarray(debug["inliers"], bool)
    pq, pm = np.asarray(debug["pts_q"], float)[inl], np.asarray(debug["pts_m"], float)[inl]
    pre = apply_homography(np.linalg.inv(nv.view.H), pq)
    (w0, h0), (w1, h1) = nv.src_size, nv.pre_size
    img = pre / np.array([w1 / w0, h1 / h0])
    t = transform
    en = np.c_[t.a * pm[:, 0] + t.b * pm[:, 1] + t.c, t.d * pm[:, 0] + t.e * pm[:, 1] + t.f]
    return img, en


def apply_pnp(c, nv, row, camera_cfg: dict, epsg: int) -> None:
    """fine.position pnp on a checked candidate `c` (debug points present): replaces the refined centre by the PnP camera centre when the
    fixed rules accept it, otherwise keeps the anchor answer. Fills c.e_anchor / n_anchor and c.pnp (status and the fitted offsets)."""
    from geoloc.normalize import camera_pose
    geo = camera_cfg.get("_geometry") or {}
    cfg = {**DEFAULTS, **(geo["fine"].get("pnp") or {})}
    c.e_anchor, c.n_anchor = c.e_ref, c.n_ref
    if not c.verified or not c.debug or c.debug.get("inliers") is None:
        c.pnp = {"status": "unverified"}
        return
    img, en = correspondences(c.debug, nv, c.debug["map_transform"])
    K, R0, C0 = camera_pose(row, camera_cfg, epsg, nv.src_size, centre_en=(c.e, c.n))
    z = np.zeros(len(en))
    if geo.get("height") == "dem_agl":
        from geoloc.geometry.dem_height import load_dem, takeoff_height
        z = load_dem(geo.get("dem")).height(en[:, 0], en[:, 1]) - takeoff_height(row, geo)
        z = np.where(np.isfinite(z), z, 0.0)
    X = np.c_[en[:, 0] - c.e_ref, en[:, 1] - c.n_ref, z]
    # camera height prior above the datum = the metadata altitude (z of the points is the ground above the take-off datum); the 5 % is of the
    # height above the ground there (C0[2], = alt on flat ground)
    r = solve_pnp(img, X, K, R0, (c.e_ref, c.n_ref), float(row["agl"]), (c.e_ref, c.n_ref), cfg, h_ref=float(C0[2]))
    c.pnp = {"status": r.status, "rmse_px": r.rmse_px, "datt_deg": r.datt_deg, "dh_frac": r.dh_frac, "n": r.n_inliers,
             "d_roll": r.d_body[0], "d_pitch": r.d_body[1], "d_yaw": r.d_body[2], "e": r.e, "n_": r.n}
    if r.status == "ok":
        c.e_ref, c.n_ref = r.e, r.n
        c.shift_m = float(np.hypot(c.e_ref - c.e, c.n_ref - c.n))
