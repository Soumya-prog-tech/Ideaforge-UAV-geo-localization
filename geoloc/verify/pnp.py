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

Pixel convention (`fine.pnp.principal_point`): the inlier pixels reach the solve in the CORNER-ORIGIN convention (the matcher adds 0.5 to
OpenCV's pixel centres, geoloc.verify.matchers.Matcher.match; correspondences() inverts the corner-origin warp and pre-scale). The prepared
frame (cv2.undistort to row.lens_model's K_new, principal point (w - 1) / 2 in OpenCV's pixel-centre convention) has its optical axis at w / 2
in that convention, which is what camera_pose's K has: `legacy` (default). `prepared` puts the principal point at ((w - 1) / 2, (h - 1) / 2)
instead (K_new's numbers read in the corner-origin convention: half a pixel up-left of the axis). The trace: docs/analysis/geometry_selftest.md.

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
            "max_att_deg": 10.0, "max_h_frac": 0.20, "principal_point": "legacy",
            "estimate_f": False, "sigma_f_frac": 0.03}
# estimate_f (default off): the focal length becomes a 7th unknown, f = f_stated * (1 + s), with the prior s ~ N(0, sigma_f_frac). On a flat
# scene f and the height trade almost one for one; the tilt's perspective and the height prior separate them (docs/analysis/calib_residuals.md).
PRINCIPAL_POINTS = ("legacy", "prepared")


def pnp_intrinsics(K: np.ndarray, size, mode: str = "legacy") -> np.ndarray:
    """PnP's K for an image of size (w, h): `legacy` returns K (camera_pose's, principal point w / 2, h / 2); `prepared` moves the principal point
    to ((w - 1) / 2, (h - 1) / 2), the prepared frame's K_new (geoloc.serve.row.lens_model) taken as is."""
    if mode not in PRINCIPAL_POINTS:
        raise ValueError(f"fine.pnp.principal_point must be one of {PRINCIPAL_POINTS}, got {mode!r}")
    if mode == "legacy":
        return K
    w, h = size
    K = np.array(K, float, copy=True)
    K[0, 2], K[1, 2] = (w - 1) / 2, (h - 1) / 2
    return K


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
    R: object = None             # the solved world -> camera rotation (local ENU frame of the solve); None without a solution
    f_frac: float = 0.0          # solved f / stated f - 1 (fine.pnp.estimate_f; 0 when off)


def _project(R, C, X, K):
    """Pixels of world points X (N, 3) for world->camera rotation R and camera centre C."""
    Xc = (X - C) @ R.T
    uv = Xc[:, :2] / Xc[:, 2:3]
    return uv * K[0, 0] + K[:2, 2]


def _scaled_k(K, s: float) -> np.ndarray:
    """K with the focal length times (1 + s); the principal point unchanged."""
    if s == 0.0:
        return K
    K = np.array(K, float, copy=True)
    K[0, 0] *= 1.0 + s
    K[1, 1] *= 1.0 + s
    return K


def _residuals(x, X, uv, K, R0, C0, h0, h_ref, cfg):
    R = Rotation.from_rotvec(x[:3]).as_matrix() @ R0
    C = np.array([C0[0] + x[3], C0[1] + x[4], x[5]])
    s = x[6] if len(x) > 6 else 0.0
    r_img = (_project(R, C, X, _scaled_k(K, s)) - uv).ravel()
    r_att = x[:3] / np.radians(cfg["sigma_att_deg"])
    r_h = np.array([(x[5] - h0) / (cfg["sigma_h_frac"] * h_ref)])
    r_f = np.array([s / cfg["sigma_f_frac"]]) if len(x) > 6 else np.zeros(0)
    return np.concatenate([r_img, r_att, r_h, r_f])


def _ippe_starts(X, uv, K, R0):
    """Rotation-vector offsets (relative to R0) and camera centres of the IPPE solutions of a planar scene, or [].

    Never raises: a failed IPPE call gives no start, and a solution that is not finite (seen on exact planar points: the second solution can
    be NaN, and Rotation.from_matrix then raises LinAlgError) or whose conversion fails is dropped. The metadata start always remains."""
    if np.ptp(X[:, 2]) > 1e-6 or len(X) < 4:
        return []
    obj = np.c_[X[:, 0], X[:, 1], np.zeros(len(X))].astype(np.float64)
    try:
        _, rvecs, tvecs, _ = cv2.solvePnPGeneric(obj, uv.astype(np.float64), K, None, flags=cv2.SOLVEPNP_IPPE)
    except Exception:                                  # noqa: BLE001 - cv2.error or anything else: no IPPE start
        return []
    out = []
    for rv, tv in zip(rvecs or (), tvecs or ()):
        try:
            rv, tv = np.asarray(rv, float).ravel(), np.asarray(tv, float).ravel()
            if rv.size != 3 or tv.size != 3 or not (np.all(np.isfinite(rv)) and np.all(np.isfinite(tv))):
                continue
            R = cv2.Rodrigues(rv)[0]
            C = (-R.T @ tv)
            if not np.all(np.isfinite(C)) or C[2] <= 0:   # the camera must be above the ground
                continue
            d = Rotation.from_matrix(R @ R0.T).as_rotvec()
        except Exception:                              # noqa: BLE001 - drop this start only
            continue
        if np.all(np.isfinite(d)):
            out.append((d, C))
    return out


def solve_pnp(uv: np.ndarray, X: np.ndarray, K: np.ndarray, R0: np.ndarray, anchor_en, h0: float, origin_en,
              cfg: dict | None = None, h_ref: float | None = None) -> PnPResult:
    """Camera pose from N correspondences.

    uv: (N, 2) undistorted image pixels (corner origin); X: (N, 3) world points, columns (E - origin_e, N - origin_n, z) with z the ground
    height above the datum; K: intrinsics of that image; R0: prior world -> camera rotation (ENU); anchor_en: (E, N) of the anchor answer
    (the start position); h0: prior camera height above the datum (the metadata altitude `alt`); h_ref: the height the 5 % prior and the 20 % rule
    are relative to (default h0; with a DEM the height above the ground there); origin_en: the (E, N) subtracted from X. Returns a PnPResult in UTM.
    cfg estimate_f: also solve the focal length (prior sigma_f_frac around K's); the IPPE starts use K as stated, every start begins at s = 0."""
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
        if cfg["estimate_f"]:
            x0 = np.r_[x0, 0.0]
        try:
            sol = least_squares(_residuals, x0, args=(X, uv, K, R0, C0, h0, h_ref, cfg), method="lm")
        except (ValueError, np.linalg.LinAlgError):
            continue
        if best is None or sol.cost < best.cost:
            best = sol
    if best is None:
        return PnPResult("no_solution", n_inliers=n)
    return _result(best.x, X, uv, K, R0, C0, h0, h_ref, origin_en, cfg)


def _result(x, X, uv, K, R0, C0, h0, h_ref, origin_en, cfg) -> PnPResult:
    """The PnPResult of the solution vector x (rotation-vector offset from R0, centre offset from C0, height) on the correspondences (uv, X),
    with the fixed rules of solve_pnp."""
    n = len(uv)
    R = Rotation.from_rotvec(x[:3]).as_matrix() @ R0
    C = np.array([C0[0] + x[3], C0[1] + x[4], x[5]])
    s = float(x[6]) if cfg["estimate_f"] else 0.0
    rmse = float(np.sqrt(np.mean(np.sum((_project(R, C, X, _scaled_k(K, s)) - uv) ** 2, axis=1))))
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
    return PnPResult(status, float(C[0] + origin_en[0]), float(C[1] + origin_en[1]), float(C[2]), rmse, datt, dh, d_body, n, R, s)


# ---- fine.pnp.refine (default off): a weighted, robust re-solve of an accepted PnP pose (geoloc/verify/precision.py runs it) -----------------
REFINE_DEFAULTS = {"huber_px": 1.5,       # Huber scale (px): a point's weight is min(1, huber_px / its reprojection error), by IRLS
                   "rounds": 2,           # inlier re-selection rounds: keep the matches with reprojection error < reselect_px, re-solve
                   "reselect_px": 3.0,    # (px, undistorted photo pixels; = the solve's max_rmse_px rule)
                   "max_move_sigma": 0.5,  # keep the first solve if the refined camera centre moves more than this x the frame's sigma
                   "irls_iters": 5,       # weighted least-squares solves per round (the Huber weights are recomputed before each)
                   "weights": "conf"}     # conf: per-match weight = XoFTR confidence / its mean; none: equal weights
REFINE_WEIGHTS = ("conf", "none")


def refine_settings(cfg) -> dict | None:
    """fine.pnp.refine: absent / false / null = off (None); true = the defaults; a dict = the defaults with those keys replaced."""
    r = (cfg or {}).get("refine")
    if not r:
        return None
    r = {**REFINE_DEFAULTS, **(r if isinstance(r, dict) else {})}
    unknown = set(r) - set(REFINE_DEFAULTS)
    if unknown:
        raise ValueError(f"unknown fine.pnp.refine keys {sorted(unknown)}; valid: {sorted(REFINE_DEFAULTS)}")
    if r["weights"] not in REFINE_WEIGHTS:
        raise ValueError(f"fine.pnp.refine.weights must be one of {REFINE_WEIGHTS}, got {r['weights']!r}")
    if not (float(r["huber_px"]) > 0 and float(r["reselect_px"]) > 0 and int(r["rounds"]) >= 0 and int(r["irls_iters"]) >= 1):
        raise ValueError(f"fine.pnp.refine: huber_px, reselect_px > 0, rounds >= 0, irls_iters >= 1, got {r}")
    return r


def _residuals_w(x, X, uv, sw, K, R0, C0, h0, h_ref, cfg):
    """_residuals with the image residuals of point i multiplied by sw[i] (the square root of its weight); the priors unchanged."""
    R = Rotation.from_rotvec(x[:3]).as_matrix() @ R0
    C = np.array([C0[0] + x[3], C0[1] + x[4], x[5]])
    r_img = ((_project(R, C, X, K) - uv) * sw[:, None]).ravel()
    r_att = x[:3] / np.radians(cfg["sigma_att_deg"])
    r_h = np.array([(x[5] - h0) / (cfg["sigma_h_frac"] * h_ref)])
    return np.concatenate([r_img, r_att, r_h])


def _point_err(x, X, uv, K, R0, C0) -> np.ndarray:
    R = Rotation.from_rotvec(x[:3]).as_matrix() @ R0
    C = np.array([C0[0] + x[3], C0[1] + x[4], x[5]])
    return np.linalg.norm(_project(R, C, X, K) - uv, axis=1)


def _wrmse(err: np.ndarray, w: np.ndarray) -> float:
    return float(np.sqrt(np.sum(w * err ** 2) / max(np.sum(w), 1e-12)))


def refine_pnp(uv: np.ndarray, X: np.ndarray, conf, sel0: np.ndarray, K: np.ndarray, R0: np.ndarray, anchor_en, h0: float, origin_en,
               cfg: dict, h_ref: float, start: PnPResult, sigma_m: float, rcfg: dict) -> tuple[PnPResult, dict]:
    """Refine an accepted solve_pnp result `start` (status ok) on ALL the candidate's matches (uv, X: every match, sel0: the inliers it was
    solved on; the same frames and arguments as solve_pnp).

    Per round: `irls_iters` weighted least-squares solves (Levenberg-Marquardt, the attitude / height priors of solve_pnp unchanged) with point
    weight = w_conf * min(1, huber_px / reprojection error) (iteratively reweighted least squares = the Huber loss on the image residuals only);
    then, for `rounds` rounds, the selection is re-made from all matches (reprojection error < reselect_px) and solved again.
    Accepted only when: the fixed rules of solve_pnp pass, at least min_inliers points are selected, the camera centre moves at most
    max_move_sigma x sigma_m from `start`, and the conf-weighted reprojection RMSE over the final selection is not higher than start's.
    Returns (the refined result if accepted else `start`, info: accepted, why, refined e / n / rmse, n_sel, move_m, wrmse before / after)."""
    cfg = {**DEFAULTS, **(cfg or {})}
    C0 = np.array([anchor_en[0] - origin_en[0], anchor_en[1] - origin_en[1], h0])
    if start.R is None or start.status != "ok":
        return start, {"accepted": False, "why": "start not ok"}
    x = np.r_[Rotation.from_matrix(start.R @ R0.T).as_rotvec(), start.e - origin_en[0] - C0[0], start.n - origin_en[1] - C0[1], start.h]
    x_start = x.copy()
    n = len(uv)
    if conf is None or rcfg["weights"] == "none" or len(conf) != n:
        wc = np.ones(n)
    else:
        wc = np.clip(np.asarray(conf, float), 1e-3, None)
    sel = np.asarray(sel0, bool).copy()
    k = float(rcfg["huber_px"])
    for rnd in range(int(rcfg["rounds"]) + 1):
        if sel.sum() < cfg["min_inliers"]:
            return start, {"accepted": False, "why": f"selection {int(sel.sum())} < min_inliers"}
        w0 = wc[sel] / wc[sel].mean()
        for _ in range(int(rcfg["irls_iters"])):
            err = _point_err(x, X[sel], uv[sel], K, R0, C0)
            sw = np.sqrt(w0 * np.minimum(1.0, k / np.maximum(err, 1e-9)))
            try:
                x = least_squares(_residuals_w, x, args=(X[sel], uv[sel], sw, K, R0, C0, h0, h_ref, cfg), method="lm").x
            except (ValueError, np.linalg.LinAlgError):
                return start, {"accepted": False, "why": "solve failed"}
        if rnd < int(rcfg["rounds"]):
            sel = _point_err(x, X, uv, K, R0, C0) < float(rcfg["reselect_px"])
    if sel.sum() < cfg["min_inliers"]:
        return start, {"accepted": False, "why": f"selection {int(sel.sum())} < min_inliers"}
    r = _result(x, X[sel], uv[sel], K, R0, C0, h0, h_ref, origin_en, cfg)
    w = wc[sel]
    before = _wrmse(_point_err(x_start, X[sel], uv[sel], K, R0, C0), w)
    after = _wrmse(_point_err(x, X[sel], uv[sel], K, R0, C0), w)
    move = float(np.hypot(r.e - start.e, r.n - start.n))
    cap = float(rcfg["max_move_sigma"]) * float(sigma_m)
    info = {"e": r.e, "n": r.n, "rmse_px": r.rmse_px, "status": r.status, "n_sel": int(sel.sum()), "move_m": move,
            "wrmse_before": before, "wrmse_after": after}
    why = ("rule " + r.status if r.status != "ok" else "move > cap" if not move <= cap else
           "weighted error rose" if after > before else "")
    info.update({"accepted": not why, "why": why or "ok"})
    return (r if not why else start), info


def correspondences(debug: dict, nv, transform, which: str = "inliers") -> tuple[np.ndarray, np.ndarray]:
    """(image pixels (N, 2), map points (N, 2) E, N) of the INLIERS in `debug` (check_tile with debug=True); which="all": of every match.

    The query tile is the photo warped by nv.view.H after the INTER_AREA pre-downscale, so a tile pixel goes back to the original
    undistorted photo through the inverse homography and the pre-scale (a pure scale in the corner-origin convention). The map
    tile pixel goes to UTM through its Affine `transform`."""
    from geoloc.geometry.homography import apply_homography
    inl = np.asarray(debug["inliers"], bool) if which == "inliers" else np.ones(len(debug["pts_q"]), bool)
    pq, pm = np.asarray(debug["pts_q"], float)[inl], np.asarray(debug["pts_m"], float)[inl]
    pre = apply_homography(np.linalg.inv(nv.view.H), pq)
    (w0, h0), (w1, h1) = nv.src_size, nv.pre_size
    img = pre / np.array([w1 / w0, h1 / h0])
    t = transform
    en = np.c_[t.a * pm[:, 0] + t.b * pm[:, 1] + t.c, t.d * pm[:, 0] + t.e * pm[:, 1] + t.f]
    return img, en


def rotvec(R) -> list:
    """Rotation vector (radians, scipy convention) of a 3x3 rotation, [nan] * 3 for None."""
    if R is None:
        return [np.nan] * 3
    return [float(v) for v in Rotation.from_matrix(np.asarray(R, float)).as_rotvec()]


def pose_log(R, R0, K, src_size) -> dict:
    """Logging only: the full pose of a solve. rv = the solved world -> camera rotation, r0_rv = the prior's (camera_pose of the candidate's
    row: phi1 + the candidate's rotation, the row's tilt, the boresight), both as rotation vectors (radians) of world = ENU in the map's UTM
    grid, camera = x right, y down, z forward; with e, n, h (already logged) they give the pose. fx, fy, cx, cy: the K the solve used (corner-
    origin pixels of the photo at src_size = (width, height))."""
    K = np.asarray(K, float)
    return {"rv": rotvec(R), "r0_rv": rotvec(R0), "fx": float(K[0, 0]), "fy": float(K[1, 1]), "cx": float(K[0, 2]), "cy": float(K[1, 2]),
            "width": float(src_size[0]), "height": float(src_size[1])}


def apply_pnp(c, nv, row, camera_cfg: dict, epsg: int, keep: bool = False) -> None:
    """fine.position pnp on a checked candidate `c` (debug points present): replaces the refined centre by the PnP camera centre when the
    fixed rules accept it, otherwise keeps the anchor answer. Fills c.e_anchor / n_anchor and c.pnp (status and the fitted offsets).
    keep (geoloc/verify/precision.py on): also c.pnp_in = every match of the candidate in the solve's frames (uv, X, conf, the inlier mask)
    and the solve's arguments, for fine.pnp.refine; nothing else changes."""
    from geoloc.normalize import camera_pose
    geo = camera_cfg.get("_geometry") or {}
    cfg = {**DEFAULTS, **(geo["fine"].get("pnp") or {})}
    c.e_anchor, c.n_anchor = c.e_ref, c.n_ref
    if not c.verified or not c.debug or c.debug.get("inliers") is None:
        c.pnp = {"status": "unverified"}
        return
    img, en = correspondences(c.debug, nv, c.debug["map_transform"])
    K, R0, C0 = camera_pose(row, camera_cfg, epsg, nv.src_size, centre_en=(c.e, c.n))
    K = pnp_intrinsics(K, nv.src_size, cfg["principal_point"])
    z = np.zeros(len(en))
    if geo.get("height") == "dem_agl":
        from geoloc.geometry.dem_height import load_dem, takeoff_height
        z = load_dem(geo.get("dem")).height(en[:, 0], en[:, 1]) - takeoff_height(row, geo)
        z = np.where(np.isfinite(z), z, 0.0)
    X = np.c_[en[:, 0] - c.e_ref, en[:, 1] - c.n_ref, z]
    # camera height prior above the datum = the metadata altitude (z of the points is the ground above the take-off datum); the 5 % is of the
    # height above the ground there (C0[2], = alt on flat ground)
    origin = (c.e_ref, c.n_ref)
    h_ref = float(C0[2])
    if geo.get("height") == "dem_agl":                  # = C0[2] with dem_scope all; dem_scope pnp: camera_pose used the take-off height
        from geoloc.geometry.dem_height import height_above_ground
        h_ref = height_above_ground(row, geo, float(c.e), float(c.n))
    r = solve_pnp(img, X, K, R0, origin, float(row["agl"]), origin, cfg, h_ref=h_ref)
    if keep:
        img_a, en_a = correspondences(c.debug, nv, c.debug["map_transform"], which="all")
        z_a = np.zeros(len(en_a))
        if geo.get("height") == "dem_agl":
            z_a = load_dem(geo.get("dem")).height(en_a[:, 0], en_a[:, 1]) - takeoff_height(row, geo)
            z_a = np.where(np.isfinite(z_a), z_a, 0.0)
        conf = c.debug.get("conf")
        c.pnp_in = {"uv": img_a, "X": np.c_[en_a[:, 0] - origin[0], en_a[:, 1] - origin[1], z_a], "sel": np.asarray(c.debug["inliers"], bool),
                    "conf": None if conf is None else np.asarray(conf, float), "K": K, "R0": R0, "anchor": origin, "h0": float(row["agl"]),
                    "origin": origin, "cfg": cfg, "h_ref": h_ref, "start": r, "src_size": tuple(nv.src_size)}
    c.pnp = {"status": r.status, "rmse_px": r.rmse_px, "datt_deg": r.datt_deg, "dh_frac": r.dh_frac, "n": r.n_inliers,
             "d_roll": r.d_body[0], "d_pitch": r.d_body[1], "d_yaw": r.d_body[2], "e": r.e, "n_": r.n, "h": r.h,
             **pose_log(r.R, R0, K, nv.src_size)}
    if cfg["estimate_f"]:
        c.pnp["f_frac"] = r.f_frac
    if r.status == "ok":
        c.e_ref, c.n_ref = r.e, r.n
        c.shift_m = float(np.hypot(c.e_ref - c.e, c.n_ref - c.n))
