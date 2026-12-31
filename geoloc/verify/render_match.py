"""Render match: verify a candidate by drawing the MAP in the photo's own camera view (config `verify.render_match`).

The default fine stage (geoloc.verify.verify.check_candidate) warps the PHOTO top-down and north-up at the tile GSD and matches it against a
map tile. At high altitude this damages the photo: a 320 x 256 thermal frame at 1500 m has ~7.5 m ground pixels, a tilted frame is
stretched toward its far edge, and the resampling blurs the little texture there is. Render match turns the warp round:

  1. the photo stays as it is (the prepared fine frame: undistorted, the pipeline's pinhole K, CLAHE), never resampled;
  2. for every pixel of a virtual camera with the photo's pose (heading phi1 + the candidate's coarse rotation, tilt, height) placed above the
     candidate, the ray is intersected with flat ground and the map is sampled there -> a rendering of the map as this camera would see it
     from the candidate (same size, perspective, tilt and heading as the photo). The rendering is `pad` pixels larger than the photo on every
     side (the analogue of the canvas path's map margin), so a candidate a few hundred metres off still overlaps;
  3. the photo is matched against the rendering (same matcher, contrast and polarity rules as the canvas path) and a similarity
     photo px -> rendering px is fitted with MAGSAC++ (it should be close to a pure shift);
  4. position: the candidate's nadir point, seen in the photo, goes through the fitted transform into the rendering and back to the ground
     through the rendering's rays (the anchor answer). With fine.position pnp (shipped) the camera pose is then solved from the inliers
     (photo pixel <-> ground point of the matched rendering pixel) with the same weak-prior least squares as the canvas path
     (geoloc.verify.pnp.solve_pnp) and the same fixed rejection rules. With the precision chain on (geoloc/verify/precision.py) the check
     also keeps every match in the solve's frames with its XoFTR confidence (c.pnp_in, as the canvas path's apply_pnp(keep=True)), so
     fine.pnp.refine runs exactly as on a canvas check; recentre and the consensus passes of a check kept in render match run in render match.

The camera is the canvas path's: camera_pose with the prepared frame's camera entry, so serve.camera_f_scale (which scales the row the
camera entry is built from, geoloc.serve.locator.Locator.camera_row) applies to the rendering, the anchor answer and PnP alike.

Matching scale (`gsd`):
  native (default)  the photo is matched as it is, at its own nadir ground resolution; the map is read at that GSD (never finer than
                    `render_gsd_min_m`, default verify.gsd_m), so the rendering has the photo's level of detail.
  verify            the pair is matched at the canvas path's verify GSD (geoloc.verify.verify.verify_gsd, with verify.high_alt /
                    very_high_alt and their gsd_mode / max_upsample), the GSD the matcher is set up for: the photo is resized by
                    s = native GSD / verify GSD (area averaging when s < 1), the virtual camera's K is scaled by the same factor, the
                    rendering is drawn at that size and the map read at the verify GSD. The matches are mapped back to photo pixels
                    (u / s) before PnP, so the solve, c.pnp_in and the precision chain see the photo frame exactly as in native mode.
                    Both views then see the same scale, and their inlier counts (which grow with the matched area) are comparable in
                    mode best; in native mode render match matches at 1 / 0.7 = 1.43x the canvas resolution above very_high_alt
                    (2.04x the pixels) and at 1 / 1.5 of it under high_alt's adaptive rule (0.44x the pixels).
The ground is flat (z = 0 at the take-off datum, the camera at height agl), as in the canvas path.

Config (all optional, `verify.render_match`):
  mode            off | replace | fallback | best      (off: the shipped behaviour, bit for bit)
                    replace   every candidate is checked in render match only
                    fallback  the canvas path first; render match on the same candidates only when the canvas path verified none
                    best      both views per candidate, the better one is kept (verified first, then more inliers)
  min_agl_m       render match only for frames at least this high (default 0: every frame); lower frames use the canvas path
  max_pad_px      cap of the rendering's margin in pixels (default 96)
  min_inliers     inliers for a render-match candidate to verify (default verify.min_inliers)
  max_offnadir_deg  rays further than this from straight down are not rendered (default 75)
  render_gsd_min_m  the finest GSD the map is read at in gsd native (default verify.gsd_m)
  gsd             native | verify   (default native: the behaviour so far, bit for bit)
"""

import time

import cv2
import numpy as np

from geoloc.geometry.homography import apply_homography
from geoloc.normalize import camera_pose
from geoloc.verify import budget

DEFAULTS = {"mode": "off", "min_agl_m": 0.0, "max_pad_px": 96, "min_inliers": None, "max_offnadir_deg": 75.0, "render_gsd_min_m": None,
            "gsd": "native"}
MODES = ("off", "replace", "fallback", "best")
GSD_MODES = ("native", "verify")


def settings(vcfg: dict) -> dict:
    s = {**DEFAULTS, **(vcfg.get("render_match") or {})}
    if s["mode"] not in MODES:
        raise ValueError(f"verify.render_match.mode must be one of {MODES}, got {s['mode']!r}")
    if s["gsd"] not in GSD_MODES:
        raise ValueError(f"verify.render_match.gsd must be one of {GSD_MODES}, got {s['gsd']!r}")
    return s


def active(vcfg: dict, agl: float) -> str:
    """The render-match mode that applies to a frame at height `agl` (off below min_agl_m)."""
    s = settings(vcfg)
    return "off" if s["mode"] == "off" or float(agl) < float(s["min_agl_m"]) else s["mode"]


# ---- geometry --------------------------------------------------------------------------------------------------------------------------

def pixel_rays(K: np.ndarray, R: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """World (E, N, U) directions of the rays through the pixels (xs, ys) (corner-origin pixel coordinates, any shape): R.T K^-1 [x, y, 1]."""
    uv1 = np.stack([xs, ys, np.ones_like(xs)], -1).astype(np.float64)
    d_cam = uv1 @ np.linalg.inv(K).T
    return d_cam @ R                                     # (R.T @ d).T = d.T @ R


def ray_ground(C: np.ndarray, d: np.ndarray, max_offnadir_deg: float = 75.0):
    """(E, N, valid) where the rays d from the camera centre C = (E, N, height) meet the ground z = 0. valid: the ray points down at most
    max_offnadir_deg from the vertical."""
    dz = d[..., 2]
    cos_lim = np.cos(np.radians(max_offnadir_deg))
    norm = np.linalg.norm(d, axis=-1)
    valid = dz < -cos_lim * norm
    t = np.where(valid, -C[2] / np.where(valid, dz, -1.0), 0.0)
    return C[0] + t * d[..., 0], C[1] + t * d[..., 1], valid


def project(K: np.ndarray, R: np.ndarray, C: np.ndarray, en: np.ndarray) -> np.ndarray:
    """Corner-origin pixels of ground points en (N, 2) (z = 0)."""
    X = np.c_[en, np.zeros(len(en))] - C
    xc = X @ R.T
    return (xc[:, :2] / xc[:, 2:3]) * np.array([K[0, 0], K[1, 1]]) + K[:2, 2]


class Rendering:
    """The map drawn in the view of a camera (K, R, C), on a canvas `pad` pixels larger than the photo on every side.
    image (H + 2 pad, W + 2 pad) uint8, valid bool; ground(px) maps rendering pixels (corner origin) back to ground (E, N)."""

    def __init__(self, K, R, C, size, pad: int, prepared_map, gsd: float, max_offnadir_deg: float):
        w, h = size
        self.K, self.R, self.C, self.pad, self.gsd, self.max_off = K, R, C, int(pad), float(gsd), float(max_offnadir_deg)
        xs, ys = np.meshgrid(np.arange(-pad, w + pad) + 0.5, np.arange(-pad, h + pad) + 0.5)
        E, N, ok = ray_ground(C, pixel_rays(K, R, xs, ys), max_offnadir_deg)
        self.image = np.zeros(xs.shape, np.uint8)
        self.valid = np.zeros(xs.shape, bool)
        self.coverage = 0.0
        if not ok.any():
            return
        g = self.gsd
        left, right = float(E[ok].min()) - 2 * g, float(E[ok].max()) + 2 * g
        bottom, top = float(N[ok].min()) - 2 * g, float(N[ok].max()) + 2 * g
        with budget.stage("render_match_map_read"):
            win = prepared_map.read((left, bottom, right, top), g, resampling="average")
        gray = win.data[0] if win.data.shape[0] == 1 else cv2.cvtColor(np.moveaxis(win.data[:3], 0, -1), cv2.COLOR_RGB2GRAY)
        t = win.transform
        mx = ((E - t.c) / t.a - 0.5).astype(np.float32)
        my = ((N - t.f) / t.e - 0.5).astype(np.float32)
        with budget.stage("render_match_remap"):
            img = cv2.remap(np.ascontiguousarray(gray), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            cov = cv2.remap(win.valid.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        valid = ok & (cov > 0.99)
        img[~valid] = 0
        self.image, self.valid = img, valid
        self.coverage = float(valid[pad:pad + h, pad:pad + w].mean())

    def ground(self, px: np.ndarray):
        """(E, N, valid) of rendering pixels px (N, 2), corner origin."""
        px = np.asarray(px, float).reshape(-1, 2)
        d = pixel_rays(self.K, self.R, px[:, 0] - self.pad, px[:, 1] - self.pad)
        return ray_ground(self.C, d, 89.0)


def render_gsd(agl: float, K: np.ndarray, vcfg: dict, s: dict) -> float:
    """GSD (m/px) the map is read at: the photo's nadir ground pixel, never finer than render_gsd_min_m (default verify.gsd_m)."""
    floor = float(s["render_gsd_min_m"] if s["render_gsd_min_m"] is not None else vcfg.get("gsd_m", 1.2))
    return max(floor, float(agl) / float(K[0, 0]))


def match_scale(agl: float, K: np.ndarray, camera_cfg: dict, vcfg: dict, s: dict, gsd_scale: float = 1.0) -> tuple[float, float]:
    """(map GSD, photo scale s): gsd native -> (render_gsd x gsd_scale, 1); gsd verify -> (verify_gsd x gsd_scale, native GSD / that)."""
    if s["gsd"] == "native":
        return render_gsd(agl, K, vcfg, s) * float(gsd_scale), 1.0
    from geoloc.verify.verify import verify_gsd
    g = verify_gsd(agl, camera_cfg, vcfg) * float(gsd_scale)
    return g, (float(agl) / float(K[0, 0])) / g


def scaled_view(photo: np.ndarray, K: np.ndarray, sc: float) -> tuple:
    """(photo resized by sc, K for it, (sx, sy)): corner-origin pixels u' = sx u (cv2.resize's mapping), K' = diag(sx, sy, 1) K. sc 1:
    the inputs unchanged."""
    if sc == 1.0:
        return photo, K, (1.0, 1.0)
    h, w = photo.shape[:2]
    w2, h2 = max(1, int(round(w * sc))), max(1, int(round(h * sc)))
    sx, sy = w2 / w, h2 / h
    Kq = np.array(K, float, copy=True)
    Kq[0] *= sx
    Kq[1] *= sy
    out = cv2.resize(photo, (w2, h2), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_LINEAR)
    return out, Kq, (sx, sy)


# ---- one candidate ---------------------------------------------------------------------------------------------------------------------

def check_candidate_render_match(image, meta_row, camera_cfg, prepared_map, peak: dict, matcher, vcfg: dict, margin_m: float, debug: bool = False,
                       gsd_scale: float = 1.0):
    """CandidateCheck of one coarse peak in render match (see the module docstring). image: the prepared fine frame (2-D uint8 or 3-D).
    gsd_scale: the map is read at render_gsd x gsd_scale (a consensus pass's GSD jitter, geoloc.verify.precision; 1 = the check itself)."""
    from geoloc.verify.verify import (
        CandidateCheck,
        contrast_enhance,
        fit_transform,
        homography_checks,
        inlier_spread,
        invert_polarity,
        to_gray,
    )
    s = settings(vcfg)
    t0 = time.perf_counter()
    c = CandidateCheck(int(peak["rank"]), float(peak["e"]), float(peak["n"]), float(peak["score"]), float(peak["rotation_deg"]))
    c.view = "render_match"
    row = meta_row.copy()
    row["phi1"] = float(meta_row.phi1) + c.rotation_deg
    photo = to_gray(image)
    h, w = photo.shape[:2]
    K, R, C = camera_pose(row, camera_cfg, prepared_map.epsg, (w, h), centre_en=(c.e, c.n))
    agl = float(C[2])
    native = agl / float(K[0, 0])
    gsd, sc = match_scale(agl, K, camera_cfg, vcfg, s, gsd_scale)
    pq_px = max(native, 1e-6) if s["gsd"] == "native" else gsd         # metres per pixel of the matched photo (pad in its pixels)
    pad = int(min(int(s["max_pad_px"]), np.ceil(float(margin_m) / pq_px)))
    photo_m, Kq, (sx, sy) = scaled_view(photo, K, sc)                  # gsd native: photo, K unchanged
    hq, wq = photo_m.shape[:2]
    with budget.stage("render_match_render"):
        rd = Rendering(Kq, R, C, (wq, hq), pad, prepared_map, gsd, float(s["max_offnadir_deg"]))
    c.debug = {"coverage": rd.coverage, "pad": pad, "render_gsd": gsd, "match_scale": sc, "query_size": (wq, hq)} if debug else None
    if rd.coverage < 0.5:
        c.time_s = time.perf_counter() - t0
        return c
    q_valid = np.ones((hq, wq), bool)
    q = contrast_enhance(photo_m, q_valid, vcfg)          # exactly what the canvas path does to its query tile (verify.contrast)
    m = contrast_enhance(rd.image, rd.valid, vcfg)
    mode = vcfg.get("polarity", "normal")
    tries = [("normal", q)] + ([("inverted", invert_polarity(q, q_valid))] if mode in ("both", "adaptive") else [])
    if mode == "adaptive" and int(peak.get("polarity", 0) or 0) == 1:
        tries.reverse()
    min_inl = int(s["min_inliers"] if s["min_inliers"] is not None else vcfg["min_inliers"])
    best = None
    for pol, qg in tries:
        t1 = time.perf_counter()
        with budget.stage("render_match_match"):
            pq, pm, conf = matcher.match(qg, q_valid, m, rd.valid)
        r = {"pol": pol, "n_matches": len(pq), "pq": pq, "pm": pm, "conf": conf, "H": None, "inl": None, "n_inl": 0}
        if len(pq) >= max(4, int(vcfg["min_matches"])):
            H, inl = fit_transform(pq, pm, vcfg["ransac"], vcfg.get("model", "similarity"))
            if H is not None:
                r.update(H=H, inl=inl, n_inl=int(inl.sum()))
        r["parts"], r["plausible"] = homography_checks(r["H"], max(hq, wq), vcfg["plausible"]) if r["H"] is not None else ({}, False)
        r["verified"] = bool(r["plausible"] and r["n_inl"] >= min_inl)
        if budget.current is not None:
            budget.current.attempt(pol=pol, inliers=r["n_inl"], verified=r["verified"], seconds=time.perf_counter() - t1,
                                   q=(hq, wq), m=tuple(m.shape[:2]), matches=r["n_matches"])
        if best is None or (r["verified"], r["n_inl"]) > (best["verified"], best["n_inl"]):
            best = r
        if mode == "adaptive" and r["verified"]:
            break
    c.polarity, c.n_matches = best["pol"], best["n_matches"]
    if best["H"] is not None:
        H, inl, pq, pm = best["H"], best["inl"], best["pq"], best["pm"]
        c.H, c.n_inliers = H, best["n_inl"]
        c.inlier_ratio = c.n_inliers / max(c.n_matches, 1)
        c.inlier_spread = inlier_spread(pq[inl], (hq, wq))
        if c.n_inliers:
            c.reproj_px = float(np.median(np.linalg.norm(apply_homography(H, pq[inl]) - pm[inl], axis=1)))
        c.parts, c.plausible, c.verified = best["parts"], best["plausible"], best["verified"]
        # anchor answer: the candidate's nadir point as the photo sees it -> fitted transform -> rendering -> ground
        p0 = project(Kq, R, C, np.array([[c.e, c.n]]))
        E, N, ok = rd.ground(apply_homography(H, p0))
        if ok[0] and np.isfinite(E[0]) and np.isfinite(N[0]):
            c.e_ref, c.n_ref = float(E[0]), float(N[0])
            c.shift_m = float(np.hypot(c.e_ref - c.e, c.n_ref - c.n))
        if debug:
            c.debug.update({"pts_q": pq, "pts_m": pm, "inliers": inl, "query": photo_m, "render": rd.image, "render_valid": rd.valid})
        fine = (camera_cfg.get("_geometry") or {}).get("fine")
        if fine and fine.get("position") == "pnp":
            from geoloc.verify.precision import chain_active
            pq_photo = pq / np.array([sx, sy]) if sc != 1.0 else pq          # matched-photo pixels -> photo pixels (corner origin)
            _apply_pnp_render_match(c, K, R, rd, pq_photo, pm, best["conf"], inl, row, (w, h), fine, keep=chain_active(vcfg, fine.get("pnp")),
                                    geo=camera_cfg.get("_geometry"))
    c.time_s = time.perf_counter() - t0
    return c


def _apply_pnp_render_match(c, K, R, rd: Rendering, pq: np.ndarray, pm: np.ndarray, conf, inl: np.ndarray, row, size, fine: dict,
                  keep: bool = False, geo: dict | None = None) -> None:
    """fine.position pnp in render match. Every match is (photo pixel, ground point of the matched rendering pixel), so the camera pose is
    solved directly from the inliers (geoloc.verify.pnp.solve_pnp) with the canvas path's arguments (geoloc.verify.pnp.apply_pnp): K =
    pnp_intrinsics of the camera's K at the frame size, prior rotation R = camera_pose's (phi1 + the candidate's rotation, the row's tilt),
    origin and anchor = the anchor answer, height prior = the row's agl, h_ref = the camera's height above the ground (= agl, flat ground),
    the same rejection rules. The PnP camera centre replaces the anchor answer when the rules accept it.
    geometry.height dem_agl (geo): the rendering's z = 0 is then the ground under the candidate (camera_pose puts the camera at the height
    above the DEM there, rd.C[2]); a matched map point keeps its (E, N) (the map pixel the rendering sampled) and gets its DEM height above
    that level, z = DEM(E, N) - (H_takeoff + agl - rd.C[2]); the height prior is rd.C[2] in the same datum. Flat ground: unchanged.
    keep (precision chain on): c.pnp_in = every match with a valid ground point, its XoFTR confidence and the inlier mask, plus the
    solve's arguments, in the layout of apply_pnp(keep=True), for fine.pnp.refine."""
    from geoloc.verify.pnp import DEFAULTS, pnp_intrinsics, pose_log, solve_pnp
    c.e_anchor, c.n_anchor = c.e_ref, c.n_ref
    if not c.verified or not np.isfinite(c.e_ref):
        c.pnp = {"status": "unverified"}
        return
    cfg = {**DEFAULTS, **(fine.get("pnp") or {})}
    inl = np.asarray(inl, bool)
    E, N, ok = rd.ground(pm)
    ok = ok & np.isfinite(E) & np.isfinite(N)
    origin = (c.e_ref, c.n_ref)
    z = np.zeros(len(E))
    h0 = float(row["agl"])
    if (geo or {}).get("height") == "dem_agl":
        from geoloc.geometry.dem_height import load_dem, takeoff_height
        datum = takeoff_height(row, geo) + float(row["agl"]) - float(rd.C[2])        # absolute height of the rendering's z = 0
        z = np.where(ok, load_dem(geo.get("dem")).height(np.where(ok, E, 0.0), np.where(ok, N, 0.0)) - datum, 0.0)
        z = np.where(np.isfinite(z), z, 0.0)
        h0 = float(rd.C[2])
    X = np.c_[E - origin[0], N - origin[1], z]
    h_ref = float(rd.C[2])
    if (geo or {}).get("height") == "dem_agl" and geo.get("dem_scope", "all") != "all":
        # dem_scope pnp: the rendering's camera is at the take-off height (rd.C[2] = agl, datum = H_takeoff, h0 = agl above it); the 5 % height
        # prior is still of the height above the DEM, as with dem_scope all
        from geoloc.geometry.dem_height import height_above_ground
        h_ref = height_above_ground(row, geo, float(c.e), float(c.n))
    Kp = pnp_intrinsics(K, tuple(size), cfg["principal_point"])
    sel = inl & ok
    r = solve_pnp(pq[sel], X[sel], Kp, R, origin, h0, origin, cfg, h_ref=h_ref)
    if keep:
        c.pnp_in = {"uv": pq[ok], "X": X[ok], "sel": inl[ok], "conf": None if conf is None else np.asarray(conf, float)[ok], "K": Kp, "R0": R,
                    "anchor": origin, "h0": h0, "origin": origin, "cfg": cfg, "h_ref": h_ref, "start": r,
                    "src_size": tuple(size)}
    c.pnp = {"status": r.status, "rmse_px": r.rmse_px, "datt_deg": r.datt_deg, "dh_frac": r.dh_frac, "n": r.n_inliers,
             "d_roll": r.d_body[0], "d_pitch": r.d_body[1], "d_yaw": r.d_body[2], "e": r.e, "n_": r.n, "h": r.h,
             **pose_log(r.R, R, Kp, size)}
    if r.status == "ok":
        c.e_ref, c.n_ref = r.e, r.n
        c.shift_m = float(np.hypot(c.e_ref - c.e, c.n_ref - c.n))
