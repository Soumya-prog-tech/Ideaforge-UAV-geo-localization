"""Step 4: verify coarse candidates with point matches + MAGSAC++ and refine the centre.

    res = verify_candidates(image, meta_row, camera_cfg, prepared_map, peaks, matcher, vcfg)
    res.checks       # one CandidateCheck per verified candidate, in coarse rank order
    res.best         # index into res.checks of the chosen answer, or None (nothing verified)
    res.e, res.n     # final position: refined if a candidate verified, else coarse top-1
    res.signals      # inputs for step 5 (confidence)

Per image, the tile GSD and the map margin (`verify_gsd`, `verify_margin`; recorded as the
signals verify_gsd_m and verify_margin_m, not confidence features). Per candidate (coarse
rank order, config `verify`):
1. Normalise the photo (step 1) at the tile GSD with heading phi1 + the candidate's rotation
   and the camera above the candidate centre, so the query tile's georeference IS the candidate.
2. Read the map tile: the query's box plus the margin on every side, at the same GSD.
3. Match the two tiles (geoloc.verify.matchers) and fit a homography query px -> map px with
   MAGSAC++ (cv2.USAC_MAGSAC).
4. Sanity check: after normalisation the right homography is almost a pure shift. Rotation,
   scale, shear and perspective must stay within `plausible`.
5. Refine: push the query's image-centre point through H into the map tile -> UTM.
A candidate is **verified** when its homography is plausible and has >= `min_inliers`
inliers. Which verified candidate is the answer is `verify.rerank` (select_best): `inliers`
(most inliers, ties: better coarse rank; the default), `coarse` (the coarse top-1, refined only) or
`margin` (the coarse top-1 unless another verified candidate has >= `rerank_factor` x its inliers) or `std`
(uasthn: the verified candidate with the smallest CropTTA std).
With `early_exit_inliers` set, a candidate verified with at least that many inliers stops the
loop (saves the remaining matches).

Thermal options (all off or neutral by default; docs/MATCHERS.md, docs/BENCHMARK.md):
- `contrast: clahe` equalises both tiles (CLAHE on the valid pixels) before matching;
- `polarity: both` also matches the inverted query tile and keeps the better result (recorded in
  CandidateCheck.polarity);
- `model: homography | affine | similarity`: the transform fitted to the matches (MAGSAC++ in every
  case; a similarity is refitted by least squares on the MAGSAC++ affine inliers);
- `map_kind: gray | rgb`: the prepared map read for the map tile (rgb is converted to gray).

`matcher: uasthn` regresses the homography with UASTHN instead of matching points: each candidate goes
through geoloc.verify.uasthn.check_candidate_uasthn (same normalisation, plausibility and refinement;
verified = plausible and a small CropTTA std). `verify.second: {matcher: uasthn, ...}` keeps the point matcher
and runs UASTHN once more on the final answer as a second opinion (signals u_*, geoloc.verify.uasthn.second_opinion).

`verify.fallback: {matcher: minima_loftr, ...}` is a cascade: when the matcher verifies no candidate, the same
candidates are checked again with the fallback matcher (its config = verify with the `fallback` keys on top), and
its checks become the result. Images the first matcher verifies never pay for the second. Signal v_fallback: 1 when
the fallback ran (v_time_s then covers both passes).
"""

import math
import time
from dataclasses import dataclass, field, fields, replace

import cv2
import numpy as np

from geoloc.coarse.levels import nadir_footprint
from geoloc.geometry.crs import pixel_to_utm
from geoloc.geometry.homography import apply_homography, decompose_homography
from geoloc.normalize import normalize_image
from geoloc.verify import budget


@dataclass
class CandidateCheck:
    """Verification of one coarse candidate. e, n: coarse centre; e_ref, n_ref: refined centre
    (NaN without a homography). parts: rotation_deg, log_scale, anisotropy, shear, perspective
    of H (see `homography_checks`)."""
    rank: int
    e: float
    n: float
    score: float
    rotation_deg: float
    n_matches: int = 0
    n_inliers: int = 0
    inlier_ratio: float = 0.0
    reproj_px: float = float("nan")
    parts: dict = field(default_factory=dict)
    plausible: bool = False
    verified: bool = False
    e_ref: float = float("nan")
    n_ref: float = float("nan")
    shift_m: float = float("nan")
    time_s: float = 0.0
    polarity: str = "normal"       # normal | inverted: which query tile gave this result (polarity hedge)
    std_m: float = float("nan")    # uasthn: CropTTA corner spread in metres (geoloc.verify.uasthn); NaN for matchers
    side_m: float = float("nan")   # uasthn: side of the square thermal crop in metres
    H: np.ndarray | None = None
    debug: dict | None = None
    e_anchor: float = float("nan")  # fine.position pnp: the nadir-anchor answer that PnP replaced (or kept on a fallback)
    n_anchor: float = float("nan")
    inlier_spread: float = float("nan")   # convex-hull area of the inliers / the query tile's area (0 = a clump, 1 = the whole tile): a transferable gate feature
    pnp: dict | None = None         # fine.position pnp: status (ok | rejected rule | unverified) and the fitted offsets (geoloc.verify.pnp)
    pnp_in: dict | None = None      # the precision chain on (geoloc/verify/precision.py): every match and the solve's arguments (fine.pnp.refine)
    view: str = "canvas"            # canvas (photo warped top-down) | render_match (map drawn in the photo's view, geoloc.verify.render_match)


@dataclass
class VerifyResult:
    checks: list
    best: int | None
    e: float
    n: float
    signals: dict
    timings: dict = field(default_factory=dict)


def verify_gsd(agl: float, camera_cfg: dict, vcfg: dict, band_agl: float | None = None) -> float:
    """GSD (m/px) at which the query and map tiles of one image are matched.

    gsd_mode fixed (default): always `gsd_m`, whatever the altitude. The query tile is then
    ~310 px wide at 190 m AGL and ~1380 px at 840 m (camera A), while matchers behave most
    consistently at a roughly constant input size.

    gsd_mode adaptive: the largest (coarsest) of three terms
      1. gsd_min_m: the map raster's GSD (0.3 m). Finer than that the map tile is only
         interpolated: no new detail, more pixels.
      2. native GSD / max_upsample: never enlarge the photo by more than max_upsample. An
         upsampled photo is blurry next to the sharp map tile. Native GSD = nadir footprint
         width / image width px. Camera A (~4000 px wide) never needs this; it binds only for
         photos narrower than target_px / max_upsample (~427 px at 640 / 1.5), e.g. a small
         thermal core, or if target_px is raised.
      3. footprint width / target_px: the term that sets the size. The query tile is about
         target_px wide at every altitude (the nadir footprint width along the image x axis;
         the north-up tile box is larger when the heading is not a multiple of 90 deg).
    On UAV-VisLoc camera A, term 1 binds below ~195 m AGL and term 3 above.

    gsd_mode floor: max(gsd_m, native GSD / max_upsample). `gsd_m` (the fixed mode's value) as long as the photo
    is not enlarged by more than max_upsample, coarser above that. For the ideaforge thermal camera (f ~ 200 px)
    at gsd_m 1.2 and max_upsample 1.5 the switch is at ~360 m AGL: every lower frame is matched exactly as in
    fixed mode, a 2000 m frame (10 m/px) at 6.6 m/px instead of being enlarged 8x. The map is never needed
    finer than gsd_m, so the preprocess keeps the gsd_m serve map (with coarser overviews,
    map_prep.serve_overview_factors).

    verify.high_alt / verify.very_high_alt (absent = off): {above_m, <verify keys>}; at AGL >= above_m the keys given there
    replace the verify ones for this function, high_alt first, then very_high_alt (both apply above the second threshold).
    nano_t8k (origin/nano-t8k-best nano_t8k/code/geoloc/verify/verify.py lines 121-124, config.yaml verify.high_alt
    {above_m: 600, gsd_mode: adaptive} and verify.very_high_alt {above_m: 2000, max_upsample: 0.7}); ported unchanged.
    band_agl: the height that picks the high_alt / very_high_alt band (default `agl`); verify.scale_from_solve passes the metadata AGL here
    and the solved height as `agl`, so the bands stay those of the metadata and only the native GSD follows the solve."""
    band = float(agl) if band_agl is None else float(band_agl)
    for key in ("high_alt", "very_high_alt"):    # verify.high_alt / very_high_alt: above this AGL the keys given here replace the verify ones (e.g. gsd_mode adaptive)
        hi = vcfg.get(key)
        if hi and band >= float(hi["above_m"]):
            vcfg = {**vcfg, **{k: v for k, v in hi.items() if k != "above_m"}}
    mode = vcfg.get("gsd_mode", "fixed")
    if mode == "fixed":
        return float(vcfg["gsd_m"])
    if mode == "floor":
        return max(float(vcfg["gsd_m"]), nadir_footprint(agl, camera_cfg).native_gsd_m / float(vcfg["max_upsample"]))
    if mode != "adaptive":
        raise ValueError(f"verify.gsd_mode must be fixed, floor or adaptive, got {mode!r}")
    fp = nadir_footprint(agl, camera_cfg)
    return max(float(vcfg["gsd_min_m"]),
               fp.native_gsd_m / float(vcfg["max_upsample"]),
               fp.width_m / float(vcfg["target_px"]))


SFS_DEFAULTS = {"enabled": False, "max_dev": 0.2}


def scale_from_solve_settings(vcfg: dict) -> dict | None:
    """verify.scale_from_solve: true | {enabled, max_dev}; None when off (absent / false / enabled false)."""
    v = vcfg.get("scale_from_solve")
    if not v:
        return None
    s = {**SFS_DEFAULTS, "enabled": True, **(v if isinstance(v, dict) else {})}
    if not s["enabled"]:
        return None
    if not 0 < float(s["max_dev"]) < 1:
        raise ValueError(f"verify.scale_from_solve.max_dev must be in (0, 1), got {s['max_dev']!r}")
    return s


FRAME_F_DEFAULTS = {"enabled": False, "sigma_f_frac": 0.02, "min_inliers": 30, "min_spread": 0.15, "max_dev": 0.2}
FRAME_F_WHY = {"ok": 0, "no_inputs": 1, "few_inliers": 2, "spread": 3, "solve": 4, "height": 5, "redo_failed": 6}


def frame_f_settings(vcfg: dict) -> dict | None:
    """verify.frame_f {enabled, sigma_f_frac 0.02, min_inliers 30, min_spread 0.15, max_dev 0.2}; None when off (absent / enabled false)."""
    v = vcfg.get("frame_f")
    if not v or not v.get("enabled", True):
        return None
    s = {**FRAME_F_DEFAULTS, "enabled": True, **v}
    unknown = set(s) - set(FRAME_F_DEFAULTS)
    if unknown:
        raise ValueError(f"unknown verify.frame_f keys {sorted(unknown)}; valid: {sorted(FRAME_F_DEFAULTS)}")
    if not (float(s["sigma_f_frac"]) > 0 and int(s["min_inliers"]) >= 12 and 0 <= float(s["min_spread"]) < 0.5 and 0 < float(s["max_dev"]) < 1):
        raise ValueError(f"verify.frame_f: sigma_f_frac > 0, min_inliers >= 12, 0 <= min_spread < 0.5, 0 < max_dev < 1, got {s}")
    return s


def estimate_frame_f(pnp_in: dict | None, s: dict) -> tuple[float, float, dict]:
    """verify.frame_f: the frame's focal length from its own correspondences. pnp_in = a check's kept PnP inputs (apply_pnp / render match
    with keep: uv = undistorted photo pixels, X = ground points, sel = inliers, K, R0, anchor, h0, origin, cfg, h_ref, src_size). One more
    solve of the same weak-prior least squares with f as a 7th unknown, f = f_K (1 + s), prior s ~ N(0, sigma_f_frac); the principal point
    and the lens distortion stay at the stated values (the photo is already undistorted with them).
    Returns (s, h, signals): s = solved f / K's f - 1 and h = that solve's camera height, or (nan, nan) for the fallback to the stated f:
    fewer than min_inliers inliers, inliers not spread over the image (min of std(u) / width, std(v) / height < min_spread; a uniform spread
    gives 0.29), or the solve not ok. signals: v_ff_s, v_ff_h, v_ff_n, v_ff_spread, v_ff_why (FRAME_F_WHY)."""
    from geoloc.verify.pnp import DEFAULTS, solve_pnp
    nan = float("nan")
    sig = {"v_ff_s": nan, "v_ff_h": nan, "v_ff_n": 0.0, "v_ff_spread": nan, "v_ff_why": float(FRAME_F_WHY["no_inputs"])}
    if not pnp_in:
        return nan, nan, sig
    sel = np.asarray(pnp_in["sel"], bool)
    uv, X = np.asarray(pnp_in["uv"], float)[sel], np.asarray(pnp_in["X"], float)[sel]
    K = np.asarray(pnp_in["K"], float)
    w, h = pnp_in.get("src_size") or (2 * K[0, 2], 2 * K[1, 2])
    spread = float(min(np.std(uv[:, 0]) / float(w), np.std(uv[:, 1]) / float(h))) if len(uv) >= 2 else 0.0
    sig.update({"v_ff_n": float(len(uv)), "v_ff_spread": spread})
    if len(uv) < int(s["min_inliers"]):
        sig["v_ff_why"] = float(FRAME_F_WHY["few_inliers"])
        return nan, nan, sig
    if spread < float(s["min_spread"]):
        sig["v_ff_why"] = float(FRAME_F_WHY["spread"])
        return nan, nan, sig
    cfg = {**DEFAULTS, **(pnp_in.get("cfg") or {}), "estimate_f": True, "sigma_f_frac": float(s["sigma_f_frac"])}
    r = solve_pnp(uv, X, K, pnp_in["R0"], pnp_in["anchor"], float(pnp_in["h0"]), pnp_in["origin"], cfg, h_ref=pnp_in.get("h_ref"))
    if r.status != "ok" or not np.isfinite(r.f_frac):
        sig["v_ff_why"] = float(FRAME_F_WHY["solve"])
        return nan, nan, sig
    sig.update({"v_ff_s": float(r.f_frac), "v_ff_h": float(r.h), "v_ff_why": float(FRAME_F_WHY["ok"])})
    return float(r.f_frac), float(r.h), sig


def scaled_camera(camera_cfg: dict, s: float) -> dict:
    """The camera entry with the focal length times (1 + s): same size, principal point and distortion; hfov recomputed."""
    w = float(camera_cfg["width_px"])
    f = (w / 2) / math.tan(math.radians(float(camera_cfg["hfov_deg"])) / 2)
    return {**camera_cfg, "hfov_deg": float(2 * math.degrees(math.atan((w / 2) / (f * (1.0 + float(s))))))}


def solved_scale_row(meta_row, check, camera_cfg: dict, vcfg: dict, gsd: float, band_agl: float | None = None):
    """verify.scale_from_solve (default off): after the first PnP of the chosen check, the later stages (recentre, consensus, their render-match
    renders, their PnP height prior and the verify GSD) use the SOLVED camera height instead of the metadata AGL.
    Returns (row, gsd, signals): row = meta_row with agl = the solved height h (the camera height above the datum, the same frame as agl on
    flat ground); gsd = verify_gsd at h with the bands of the metadata AGL. Used only when the solve is ok, h is finite and
    |h / agl - 1| <= max_dev; otherwise (meta_row, gsd) unchanged. Altitude bands, gate thresholds and sigma stay with the metadata AGL:
    they are not read from this row (sigma_m is its own field)."""
    s = scale_from_solve_settings(vcfg)
    if s is None:
        return meta_row, gsd, {}
    agl = float(meta_row["agl"])
    band = agl if band_agl is None else float(band_agl)
    p = getattr(check, "pnp", None) or {}
    h = float(p.get("h", np.nan)) if p.get("status") == "ok" else np.nan
    ratio = h / agl if np.isfinite(h) and agl > 0 else np.nan
    sig = {"v_sfs_h": h, "v_sfs_ratio": ratio, "v_sfs_used": 0.0}
    if not (np.isfinite(ratio) and abs(ratio - 1.0) <= float(s["max_dev"])):
        return meta_row, gsd, sig
    if isinstance(meta_row, dict):
        row = {**meta_row, "agl": h}
    else:
        row = meta_row.copy()
        row["agl"] = h
    sig["v_sfs_used"] = 1.0
    return row, verify_gsd(h, camera_cfg, vcfg, band_agl=band), sig


def verify_margin(cell_m: float | None, vcfg: dict) -> float:
    """Map margin (m) around the query box: max(margin_min_m, margin_cells x coarse cell).

    A coarse peak is only as precise as its cell, so a candidate can be off by a few cells;
    the margin must cover that or the right place falls outside the map tile. cell_m: the
    coarse cell size used for this image (None: unknown, the floor). On UAV-VisLoc this is a
    no-op: cells are 8-32 m, 4 x 32 = 128 m < 150 m, so the margin is always the 150 m floor."""
    floor = float(vcfg["margin_min_m"])
    if cell_m is None:
        return floor
    return max(floor, float(vcfg["margin_cells"]) * float(cell_m))


def fit_homography(pq: np.ndarray, pm: np.ndarray, rcfg: dict):
    """(H, inlier mask) from query -> map points with MAGSAC++, or (None, None).

    Points share one pixel convention (corner origin), so H is in that convention too."""
    if len(pq) < 4:
        return None, None
    H, mask = cv2.findHomography(pq, pm, cv2.USAC_MAGSAC, float(rcfg["thresh_px"]),
                                 maxIters=int(rcfg["max_iters"]),
                                 confidence=float(rcfg["confidence"]))
    if H is None or not np.all(np.isfinite(H)):
        return None, None
    return H / H[2, 2], mask.ravel().astype(bool)


def _similarity_lsq(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """(3, 3) least-squares similarity (rotation, one scale, shift; no reflection) src -> dst (Umeyama)."""
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    U, S, Vt = np.linalg.svd(b.T @ a / len(src))
    D = np.diag([1.0, np.sign(np.linalg.det(U) * np.linalg.det(Vt))])
    R = U @ D @ Vt
    scale = float((S * np.diag(D)).sum() / max((a ** 2).sum() / len(src), 1e-12))
    T = np.eye(3)
    T[:2, :2] = scale * R
    T[:2, 2] = md - scale * R @ ms
    return T


def fit_transform(pq: np.ndarray, pm: np.ndarray, rcfg: dict, model: str = "homography"):
    """(3x3 transform, inlier mask) query -> map, or (None, None). MAGSAC++ in every model:

    homography: cv2.findHomography (fit_homography); affine: cv2.estimateAffine2D with USAC_MAGSAC;
    similarity: the MAGSAC++ affine inliers refitted by least squares to a rotation + one scale + shift
    (OpenCV's similarity estimator has no MAGSAC), inliers recounted with the same threshold.
    After step 1 the true transform is close to a shift, so a similarity has fewer free parameters
    and needs fewer inliers than a homography."""
    if model == "homography":
        return fit_homography(pq, pm, rcfg)
    if model not in ("affine", "similarity"):
        raise ValueError(f"verify.model must be homography, affine or similarity, got {model!r}")
    if len(pq) < 3:
        return None, None
    thr = float(rcfg["thresh_px"])
    A, mask = cv2.estimateAffine2D(pq, pm, method=cv2.USAC_MAGSAC, ransacReprojThreshold=thr,
                                   maxIters=int(rcfg["max_iters"]), confidence=float(rcfg["confidence"]))
    if A is None or not np.all(np.isfinite(A)):
        return None, None
    H, inl = np.vstack([A, [0.0, 0.0, 1.0]]), mask.ravel().astype(bool)
    if model == "similarity":
        if inl.sum() < 2:
            return None, None
        H = _similarity_lsq(pq[inl].astype(float), pm[inl].astype(float))
        inl = np.linalg.norm(apply_homography(H, pq) - pm, axis=1) <= thr
    return H, inl


def contrast_enhance(gray: np.ndarray, valid: np.ndarray, vcfg: dict) -> np.ndarray:
    """`verify.contrast`: none returns the tile; clahe applies CLAHE (clip `clahe.clip`, grid
    `clahe.tile`) with the invalid pixels filled by the tile's mean first, then set back to 0."""
    mode = vcfg.get("contrast", "none")
    if mode == "none":
        return gray
    if mode != "clahe":
        raise ValueError(f"verify.contrast must be none or clahe, got {mode!r}")
    c = {"clip": 2.0, "tile": 8, **(vcfg.get("clahe") or {})}
    g = gray.copy()
    if valid.any() and not valid.all():
        g[~valid] = int(round(float(gray[valid].mean())))
    out = cv2.createCLAHE(clipLimit=float(c["clip"]), tileGridSize=(int(c["tile"]),) * 2).apply(g)
    out[~valid] = 0
    return out


def invert_polarity(gray: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """255 - gray on the valid pixels (a thermal tile with the hot/cold polarity swapped), 0 elsewhere."""
    out = 255 - gray
    out[~valid] = 0
    return out


def homography_checks(H: np.ndarray, size_px: float, pcfg: dict) -> tuple[dict, bool]:
    """Distance of H from a pure shift, and whether it is within config `verify.plausible`.

    rotation_deg, log_scale = log(sqrt(sx * sy)), anisotropy = |log(sx / sy)|, shear (as a
    fraction), perspective = |v| * size_px (relative scale change across the tile)."""
    p = decompose_homography(H)
    sx, sy = abs(p.scale_x), abs(p.scale_y)
    parts = {"rotation_deg": p.rotation_deg,
             "log_scale": float(np.log(max(np.sqrt(sx * sy), 1e-9))),
             "anisotropy": float(abs(np.log(max(sx, 1e-9) / max(sy, 1e-9)))),
             "shear": p.shear / max(sx, 1e-9),
             "perspective": float(np.hypot(*p.perspective) * size_px)}
    ok = (not p.reflection
          and abs(parts["rotation_deg"]) <= pcfg["max_rotation_deg"]
          and abs(parts["log_scale"]) <= pcfg["max_log_scale"]
          and parts["anisotropy"] <= pcfg["max_anisotropy"]
          and abs(parts["shear"]) <= pcfg["max_shear"]
          and parts["perspective"] <= pcfg["max_perspective"])
    return parts, bool(ok)


def to_gray(img: np.ndarray) -> np.ndarray:
    """(H, W, 3) RGB, (1|3, H, W) bands or (H, W) -> (H, W) uint8 gray."""
    if img.ndim == 3 and img.shape[0] in (1, 3) and img.shape[-1] not in (1, 3):
        img = img[0] if img.shape[0] == 1 else np.moveaxis(img, 0, -1)
    if img.ndim == 3:
        img = img[..., 0] if img.shape[-1] == 1 else cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return np.ascontiguousarray(img)


def _match_fit(q_gray, q_valid, q_centre_px, m_gray, m_valid, m_transform, matcher, vcfg: dict,
               check: CandidateCheck, debug: bool) -> CandidateCheck:
    """Match, fit (verify.model), sanity check, refine for ONE query tile. Fills `check` in place."""
    pq, pm, conf = matcher.match(q_gray, q_valid, m_gray, m_valid)
    check.n_matches = len(pq)
    if debug:
        check.debug = {"pts_q": pq, "pts_m": pm, "conf": conf, "inliers": None}
    if len(pq) < max(4, int(vcfg["min_matches"])):
        return check
    H, inl = fit_transform(pq, pm, vcfg["ransac"], vcfg.get("model", "homography"))
    if H is None:
        return check
    check.H = H
    check.n_inliers = int(inl.sum())
    check.inlier_ratio = check.n_inliers / max(check.n_matches, 1)
    check.inlier_spread = inlier_spread(pq[inl], q_gray.shape)
    if check.n_inliers:
        err = np.linalg.norm(apply_homography(H, pq[inl]) - pm[inl], axis=1)
        check.reproj_px = float(np.median(err))
    check.parts, check.plausible = homography_checks(H, max(q_gray.shape), vcfg["plausible"])
    (x, y), = apply_homography(H, [q_centre_px])
    e, n = pixel_to_utm(x, y, m_transform)
    check.e_ref, check.n_ref = float(e), float(n)
    check.shift_m = float(np.hypot(check.e_ref - check.e, check.n_ref - check.n))
    check.verified = check.plausible and check.n_inliers >= int(vcfg["min_inliers"])
    if debug:
        check.debug["inliers"] = inl
    return check


def check_tile(q_gray, q_valid, q_centre_px, m_gray, m_valid, m_transform, matcher,
               vcfg: dict, check: CandidateCheck, debug: bool = False, first_polarity: int = 0) -> CandidateCheck:
    """Steps 3-5 on arrays: contrast, match, fit, sanity check, refine. Fills `check` in place.

    q_centre_px: query pixel (corner origin) of the image-centre point; m_transform: map tile pixel ->
    (E, N). verify.polarity both: the inverted query is matched too and the better result is kept
    (verified first, then more inliers; a tie keeps normal), `check.polarity` says which.
    verify.polarity adaptive: the polarity the coarse search found this place with (first_polarity: 0 normal, 1 inverted) is matched first; the
    other polarity only when that one did not verify (about half the matcher calls of `both`; the answer differs from `both` only when both
    polarities verify and the other one has more inliers)."""
    q_gray, m_gray = contrast_enhance(q_gray, q_valid, vcfg), contrast_enhance(m_gray, m_valid, vcfg)
    mode = vcfg.get("polarity", "normal")
    if mode not in ("normal", "both", "adaptive"):
        raise ValueError(f"verify.polarity must be normal, both or adaptive, got {mode!r}")
    tries = [("normal", q_gray)] + ([("inverted", invert_polarity(q_gray, q_valid))] if mode in ("both", "adaptive") else [])
    if mode == "adaptive" and int(first_polarity) == 1:
        tries.reverse()
    best = None
    for pol, qg in tries:
        c = replace(check, polarity=pol)
        t0 = time.perf_counter()
        _match_fit(qg, q_valid, q_centre_px, m_gray, m_valid, m_transform, matcher, vcfg, c, debug)
        if budget.current is not None:
            budget.current.attempt(pol=pol, inliers=c.n_inliers, verified=c.verified, seconds=time.perf_counter() - t0,
                                   q=tuple(qg.shape[:2]), m=tuple(m_gray.shape[:2]), matches=c.n_matches)
        if best is None or (c.verified, c.n_inliers) > (best.verified, best.n_inliers):
            best = c
        if mode == "adaptive" and c.verified:
            break
        if debug and len(tries) > 1:
            best.debug = {**(best.debug or {}), f"{pol}_inliers": c.n_inliers}
    for f in fields(CandidateCheck):
        setattr(check, f.name, getattr(best, f.name))
    return check


def check_candidate(image, meta_row, camera_cfg, prepared_map, peak: dict, matcher,
                    vcfg: dict, gsd: float, m: float, debug: bool = False) -> CandidateCheck:
    """Steps 1-5 for one coarse peak (dict with rank, e, n, score, rotation_deg); tiles at
    `gsd` m/px, map tile = query box + `m` metres on every side."""
    t0 = time.perf_counter()
    c = CandidateCheck(int(peak["rank"]), float(peak["e"]), float(peak["n"]),
                       float(peak["score"]), float(peak["rotation_deg"]))
    row = meta_row.copy()
    row["phi1"] = float(meta_row.phi1) + c.rotation_deg
    with budget.stage("v_normalize"):
        nv = normalize_image(image, row, camera_cfg, gsd, prepared_map.epsg, centre_en=(c.e, c.n))
        t = nv.transform
        w, h = nv.image.shape[1], nv.image.shape[0]
        left, top = t.c - m, t.f + m
        right, bottom = t.c + w * gsd + m, t.f - h * gsd - m
    with budget.stage("v_map_read"):
        win = prepared_map.read((left, bottom, right, top), gsd)
    fine = (camera_cfg.get("_geometry") or {}).get("fine")      # fine.position pnp (geoloc.geometry.attitude.with_geometry)
    pnp_on = bool(fine) and fine["position"] == "pnp"
    with budget.stage("v_match"):
        check_tile(to_gray(nv.image), nv.valid, nv.centre_px, to_gray(win.data), win.valid,
                   win.transform, matcher, vcfg, c, debug or pnp_on, first_polarity=int(peak.get("polarity", 0) or 0))
    if debug or pnp_on:
        c.debug.update({"map_transform": win.transform})
    if pnp_on:
        from geoloc.verify.pnp import apply_pnp
        from geoloc.verify.precision import chain_active
        with budget.stage("v_pnp"):
            apply_pnp(c, nv, row, camera_cfg, prepared_map.epsg, keep=chain_active(vcfg, fine.get("pnp")))
        if not debug:
            c.debug = None                                     # the points were only needed for the solve
    if debug:
        c.debug.update({"query": nv.image, "query_valid": nv.valid, "map": win.data,
                        "map_valid": win.valid, "query_centre_px": nv.centre_px,
                        "map_transform": win.transform})
        if c.debug.get("inliers") is not None:       # the inliers as (undistorted photo pixel, map E/N): the boresight fit and PnP input
            from geoloc.verify.pnp import correspondences
            c.debug["img_px"], c.debug["map_en"] = correspondences(c.debug, nv, win.transform)
    c.time_s = time.perf_counter() - t0
    return c


def select_best(checks: list, vcfg: dict | None = None) -> int | None:
    """Index of the chosen verified check, or None (nothing verified, or `coarse` and the top-1 is not).

    verify.rerank (checks are the candidates in coarse rank order; the top-1 is the lowest rank):
      inliers  the verified check with the most inliers (ties: better coarse rank); the default
      coarse   the coarse top-1 if it verified (it is only refined), else None
      margin   the coarse top-1 if it verified, unless another verified check has at least
               `verify.rerank_factor` (default 2) x its inliers: then the one with the most inliers
               among those; with an unverified top-1 any verified check qualifies (0 inliers)
      std      the verified check with the smallest std_m (uasthn; ties: better coarse rank)."""
    rule = (vcfg or {}).get("rerank", "inliers")
    if rule not in ("inliers", "coarse", "margin", "std"):
        raise ValueError(f"verify.rerank must be inliers, coarse, margin or std, got {rule!r}")
    ok = [i for i, c in enumerate(checks) if c.verified]
    if not ok:
        return None
    if rule == "std":
        return min(ok, key=lambda i: (checks[i].std_m, checks[i].rank))
    most = lambda idx: min(idx, key=lambda i: (-checks[i].n_inliers, checks[i].rank))      # noqa: E731
    if rule == "inliers":
        return most(ok)
    top = min(range(len(checks)), key=lambda i: checks[i].rank)
    if rule == "coarse":
        return top if checks[top].verified else None
    base = checks[top].n_inliers if checks[top].verified else 0
    need = float((vcfg or {}).get("rerank_factor", 2.0)) * base
    better = [i for i in ok if i != top and checks[i].n_inliers >= need]
    if checks[top].verified:
        return most(better) if better else top
    return most(ok)


def inlier_spread(pts: np.ndarray, tile_shape) -> float:
    """Convex-hull area of the inlier points (query tile pixels) divided by the tile's area; NaN for fewer than 3 points."""
    if len(pts) < 3:
        return float("nan")
    try:
        return float(cv2.contourArea(cv2.convexHull(np.asarray(pts, np.float32))) / float(tile_shape[0] * tile_shape[1]))
    except cv2.error:
        return float("nan")


def verify_signals(checks: list, best: int | None) -> dict:
    """Per-image signals for step 5 (NaN where undefined). v_* = verification."""
    nan = float("nan")
    sig = {"v_verified": float(best is not None), "v_n_checked": len(checks),
           "v_n_verified": sum(c.verified for c in checks)}
    if not checks:
        return sig
    regressed = any(np.isfinite(c.std_m) for c in checks)          # uasthn: no inliers, rank by std instead
    if best is not None:
        ref = checks[best]
    elif regressed:
        ref = min(checks, key=lambda c: (not c.plausible, np.nan_to_num(c.std_m, nan=np.inf), c.rank))
    else:
        ref = max(checks, key=lambda c: (c.n_inliers, -c.rank))
    others = [c for c in checks if c is not ref]
    in2 = max((c.n_inliers for c in others), default=0)
    agree = [np.hypot(c.e_ref - ref.e_ref, c.n_ref - ref.n_ref) for c in others if c.verified]
    sig.update({
        "v_rank": ref.rank, "v_inliers": ref.n_inliers, "v_matches": ref.n_matches,
        "v_inlier_ratio": ref.inlier_ratio, "v_reproj_px": ref.reproj_px,
        "v_rotation_deg": ref.parts.get("rotation_deg", nan),
        "v_log_scale": ref.parts.get("log_scale", nan),
        "v_anisotropy": ref.parts.get("anisotropy", nan),
        "v_shear": ref.parts.get("shear", nan),
        "v_perspective": ref.parts.get("perspective", nan),
        "v_plausible": float(ref.plausible), "v_shift_m": ref.shift_m,
        "v_inliers_2nd": in2, "v_inlier_margin": (ref.n_inliers - in2) / (ref.n_inliers + 1.0),
        "v_agree_m": float(min(agree)) if agree else nan,
        "v_time_s": float(sum(c.time_s for c in checks)),
    })
    ratios = sorted((c.inlier_ratio for c in checks), reverse=True)
    top = min(checks, key=lambda c: c.rank)
    sig.update({
        "v_ratio_best_second": (ratios[0] + 0.01) / (ratios[1] + 0.01) if len(ratios) > 1 else nan,
        "v_n_plausible": sum(c.plausible for c in checks),
        "v_reranked": float(best is not None and checks[best].rank != top.rank),
        "v_polarity": float(ref.polarity == "inverted"),
        "v_time_chosen_s": ref.time_s,
        "v_inlier_spread": ref.inlier_spread,
    })
    if ref.pnp is not None:               # fine.position pnp: how well the camera pose explains the matches (transferable gate features)
        pn = ref.pnp
        d = np.hypot(ref.e_ref - ref.e_anchor, ref.n_ref - ref.n_anchor) if np.isfinite(ref.e_anchor) else nan
        sig.update({"v_pnp_ok": float(pn.get("status") == "ok"), "v_pnp_rmse_px": pn.get("rmse_px", nan), "v_pnp_datt_deg": pn.get("datt_deg", nan),
                    "v_pnp_dh_frac": pn.get("dh_frac", nan), "v_pnp_anchor_dist_m": float(d)})
        # logging only (bench sig_* columns): not in any gate feature group (geoloc.confidence.features.GROUPS), so the gate never reads them.
        # The PnP fit as solved (also when the rules rejected it), the nadir-anchor answer it started from, all UTM metres of the map's zone
        sig.update({"v_pnp_d_roll_deg": pn.get("d_roll", nan), "v_pnp_d_pitch_deg": pn.get("d_pitch", nan), "v_pnp_d_yaw_deg": pn.get("d_yaw", nan),
                    "v_pnp_h_m": pn.get("h", nan), "v_pnp_e": pn.get("e", nan), "v_pnp_n": pn.get("n_", nan),
                    "v_anchor_e": ref.e_anchor, "v_anchor_n": ref.n_anchor})
        # logging only: the full pose of the solve (geoloc.verify.pnp.pose_log): absolute world -> camera rotation vector (radians), the
        # prior's, and the solve's K and photo size; cand_rotation_deg = the candidate's coarse heading offset (deg), the one in the prior's
        # heading (phi1 + it). It is not v_rotation_deg, the residual rotation of the tile homography.
        rv, rv0 = pn.get("rv", [nan] * 3), pn.get("r0_rv", [nan] * 3)
        sig.update({"v_pnp_cand_rotation_deg": float(ref.rotation_deg),"v_pnp_rv_x": rv[0], "v_pnp_rv_y": rv[1], "v_pnp_rv_z": rv[2],
                    "v_pnp_r0_rv_x": rv0[0], "v_pnp_r0_rv_y": rv0[1], "v_pnp_r0_rv_z": rv0[2],
                    **{f"v_pnp_{k}": pn.get(k, nan) for k in ("fx", "fy", "cx", "cy", "width", "height")}})
        if "f_frac" in pn:                 # fine.pnp.estimate_f only (logging): the solved focal length / the stated one - 1
            sig["v_pnp_f_frac"] = pn["f_frac"]
    if regressed:
        std2 = min((c.std_m for c in others if np.isfinite(c.std_m)), default=nan)
        sig.update({"v_std_m": ref.std_m, "v_std_2nd_m": std2, "v_std_ratio": (ref.std_m + 0.1) / (std2 + 0.1),
                    "v_side_m": ref.side_m, "v_n_checked_ok": sum(np.isfinite(c.std_m) for c in checks)})
    return sig


def _check_peaks(image, meta_row, camera_cfg, prepared_map, peaks: list, matcher, vcfg: dict, gsd: float,
                 margin: float, debug: bool = False, deadline: float | None = None, limit=None, view: str = "canvas") -> list:
    """CandidateCheck of the top `vcfg.top_k` peaks with one matcher, in coarse rank order (stops early with
    `early_exit_inliers`). Serve safety nets, both off (None) in the benchmark: `deadline` (time.monotonic() value): no further candidate
    is started after it; `limit` (geoloc.verify.budget.Budget): a further candidate is started only if its expected time still fits before
    the budget's deadline, and a HardTimeout during a candidate ends the loop with the candidates finished so far. The first candidate
    always runs. With a trace (serve), every candidate is recorded: engine, inliers, verified, seconds.
    view (verify.render_match, geoloc.verify.render_match): canvas = check_candidate (the shipped path); replace = check_candidate_render_match;
    best = both per candidate, the kept check is the larger (verified, n_inliers) (ties keep canvas), its time_s = both."""
    checks = []
    early = vcfg.get("early_exit_inliers")
    if getattr(matcher, "regresses", False):
        from geoloc.verify.uasthn import check_candidate_uasthn
        check = lambda peak: check_candidate_uasthn(image, meta_row, camera_cfg, prepared_map,  # noqa: E731
                                                    peak, matcher, vcfg, gsd, debug)
    elif view == "canvas":
        check = lambda peak: check_candidate(image, meta_row, camera_cfg, prepared_map, peak,  # noqa: E731
                                             matcher, vcfg, gsd, margin, debug)
    else:                                            # verify.render_match (geoloc.verify.render_match): replace | best
        from geoloc.verify.render_match import check_candidate_render_match

        def check(peak):
            rmc = check_candidate_render_match(image, meta_row, camera_cfg, prepared_map, peak, matcher, vcfg, margin, debug)
            if view != "best":
                return rmc
            cv = check_candidate(image, meta_row, camera_cfg, prepared_map, peak, matcher, vcfg, gsd, margin, debug)
            keep = rmc if (rmc.verified, rmc.n_inliers) > (cv.verified, cv.n_inliers) else cv
            keep.time_s = rmc.time_s + cv.time_s
            return keep
    stats = getattr(matcher, "engine_stats", None)
    now = time.perf_counter if limit is None else limit.clock
    for i, peak in enumerate(peaks[:int(vcfg["top_k"])]):
        if i and limit is not None and not limit.allow_next():
            if budget.current is not None:
                budget.current.flags["soft"] = 1
            break
        before = stats() if stats else None
        t0 = now()
        try:
            c = check(peak)
        except budget.HardTimeout:
            if limit is None:
                raise
            limit.hard_fired = True
            if budget.current is not None:
                budget.current.flags["hard"] = 1
            break
        dt = now() - t0
        checks.append(c)
        if limit is not None:
            limit.record(dt)
        if budget.current is not None:
            budget.current.candidate(engine=_engine_label(before, stats() if stats else None), inliers=c.n_inliers, verified=c.verified, seconds=dt)
        if early and c.verified and c.n_inliers >= int(early):
            if budget.current is not None:
                budget.current.flags["early_exit"] = len(checks)
            break
        if deadline is not None and time.monotonic() > deadline:
            break
    return checks


def _engine_label(before, after) -> str:
    """trt | trt+torch(n) (n parts or calls fell back to PyTorch during the candidate) | torch (no engine)."""
    if after is None:
        return "torch"
    fb = after.get("fallbacks", 0) - (before or {}).get("fallbacks", 0)
    return "trt" if not fb else f"trt+torch{fb}"


def verify_candidates(image, meta_row, camera_cfg, prepared_map, peaks: list, matcher,
                      vcfg: dict, cell_m: float | None = None,
                      debug: bool = False, deadline: float | None = None, limit=None) -> VerifyResult:
    """Steps 1-5 for the top `vcfg.top_k` coarse peaks; pick the answer.

    image: the photo (any decode size, see geoloc.normalize, but at least as fine as
    verify_gsd); peaks: coarse peaks (best first) with e, n in prepared_map's UTM zone;
    cell_m: the coarse cell size used for this image (sets the margin, `verify_margin`).
    Without a verified candidate the answer is the coarse top-1 (step 5 should then rarely
    trust it)."""
    t0 = time.perf_counter()
    gsd = verify_gsd(float(meta_row.agl), camera_cfg, vcfg)
    margin = verify_margin(cell_m, vcfg)
    from geoloc.verify.render_match import active
    render_match_mode = active(vcfg, float(meta_row.agl))          # verify.render_match: "off" (absent = off) keeps the shipped path exactly
    if render_match_mode == "off":
        checks = _check_peaks(image, meta_row, camera_cfg, prepared_map, peaks, matcher, vcfg, gsd, margin, debug, deadline, limit)
    else:
        first = render_match_mode if render_match_mode in ("replace", "best") else "canvas"
        checks = _check_peaks(image, meta_row, camera_cfg, prepared_map, peaks, matcher, vcfg, gsd, margin, debug, deadline, limit,
                              view=first)
    best = select_best(checks, vcfg)
    render_match_ran = False
    if render_match_mode == "fallback" and best is None and peaks:     # render match only where the canvas path verified nothing
        t_canvas = sum(c.time_s for c in checks)
        checks = _check_peaks(image, meta_row, camera_cfg, prepared_map, peaks, matcher, vcfg, gsd, margin, debug, deadline, limit,
                              view="replace")
        best, render_match_ran = select_best(checks, vcfg), True
        if checks:
            checks[0].time_s += t_canvas
    fb, ran, t_first = getattr(matcher, "fallback", None), False, sum(c.time_s for c in checks)
    if fb is not None and best is None and peaks:          # verify.fallback: the cascade's second matcher
        checks = _check_peaks(image, meta_row, camera_cfg, prepared_map, peaks, fb, matcher.fallback_cfg, gsd,
                              margin, debug, deadline)
        best, ran = select_best(checks, matcher.fallback_cfg), True
    rc_sig = {}
    fine_cfg = (camera_cfg.get("_geometry") or {}).get("fine") or {}
    from geoloc.verify.precision import chain_active, run_chain
    if best is not None and chain_active(vcfg, fine_cfg.get("pnp")):
        # the precision chain (geoloc/verify/precision.py): refine -> recentre -> consensus on the chosen candidate; the checks (gate inputs) unchanged.
        # Every extra pass checks in the kept check's view: render_match -> check_candidate_render_match (map read at its render GSD x the pass's scale g / gsd).
        # verify.scale_from_solve (default off): the passes use the first solve's height (chain_row, chain_gsd) instead of the metadata AGL.
        # verify.frame_f (default off): the frame's own f from the chosen check's inliers, then the chosen candidate's first check redone at
        # that f and the solve's height; the chain then runs from the redone check with that camera (the gate's checks are unchanged).
        b, cam_chain, row_base, gsd_base, ff_sig = checks[best], camera_cfg, meta_row, gsd, {}
        ff = frame_f_settings(vcfg)
        photo = getattr(b, "view", "canvas") == "render_match"
        if ff is not None:
            s_f, h_f, ff_sig = estimate_frame_f(getattr(b, "pnp_in", None), ff)
            ff_sig["v_ff_redo"] = 0.0
            agl0 = float(meta_row["agl"])
            if np.isfinite(s_f) and not abs(h_f / agl0 - 1.0) <= float(ff["max_dev"]):
                ff_sig["v_ff_why"], s_f = float(FRAME_F_WHY["height"]), float("nan")
            if np.isfinite(s_f):
                cam2 = scaled_camera(camera_cfg, s_f)
                row2 = {**meta_row, "agl": h_f} if isinstance(meta_row, dict) else meta_row.copy()
                if not isinstance(meta_row, dict):
                    row2["agl"] = h_f
                g2 = verify_gsd(h_f, cam2, vcfg, band_agl=agl0)
                pk = {"rank": b.rank, "e": b.e, "n": b.n, "score": b.score, "rotation_deg": b.rotation_deg,
                      "polarity": 1 if b.polarity == "inverted" else 0}
                try:
                    if photo:
                        from geoloc.verify.render_match import (
                            check_candidate_render_match,
                        )
                        c2 = check_candidate_render_match(image, row2, cam2, prepared_map, pk, matcher, vcfg, margin, debug)
                    else:
                        c2 = check_candidate(image, row2, cam2, prepared_map, pk, matcher, vcfg, g2, margin, debug)
                except budget.HardTimeout:
                    if limit is None:
                        raise
                    limit.hard_fired, c2 = True, None
                    if budget.current is not None:
                        budget.current.flags["hard"] = 1
                if c2 is not None and c2.verified and (c2.pnp or {}).get("status") == "ok":
                    b, cam_chain, row_base, gsd_base = c2, cam2, row2, g2
                    ff_sig.update({"v_ff_redo": 1.0, "v_ff_redo_inliers": float(c2.n_inliers), "v_ff_redo_h": float(c2.pnp.get("h", np.nan))})
                else:
                    ff_sig["v_ff_why"] = float(FRAME_F_WHY["redo_failed"])
        chain_row, chain_gsd, sfs_sig = solved_scale_row(row_base, b, cam_chain, vcfg, gsd_base, band_agl=float(meta_row["agl"]))
        if photo:
            from geoloc.verify.render_match import check_candidate_render_match

            def pass_fn(pk, g):
                return check_candidate_render_match(image, chain_row, cam_chain, prepared_map, pk, matcher, vcfg, margin, debug,
                                          gsd_scale=g / chain_gsd)
        else:
            def pass_fn(pk, g):
                return check_candidate(image, chain_row, cam_chain, prepared_map, pk, matcher, vcfg, g, margin, debug)
        e, n, rc_sig = run_chain(b, chain_row, pass_fn, vcfg, fine_cfg.get("pnp"), chain_gsd, limit, t0, log_view=render_match_mode != "off")
        rc_sig.update(sfs_sig)
        rc_sig.update(ff_sig)
        if vcfg.get("refiner"):                          # verify.refiner (absent = off): the pose refiner after the chain (geoloc/refine/stage.py)
            from geoloc.refine import stage as refiner_stage
            if refiner_stage.active(vcfg, float(meta_row.agl)):
                e, n, rf_sig = refiner_stage.apply(image, meta_row, camera_cfg, prepared_map, e, n, rc_sig, checks[best], pass_fn, gsd, vcfg, limit)
                rc_sig.update(rf_sig)
    elif best is not None:
        e, n = checks[best].e_ref, checks[best].n_ref
        # verify.recentre {max_shift_m} (absent = off): match once more with the tiles centred on the refined position; answer =
        # inlier-weighted mean of both when the second match verifies within max_shift_m. Ported unchanged from nano_t8k
        # (origin/nano-t8k-best nano_t8k/code/geoloc/verify/verify.py lines 545-561); rc_sig is logging only (not a gate feature).
        rc = vcfg.get("recentre")        # verify.recentre: match once more with the tiles centred on the refined position; answer = inlier-weighted mean of both
        if rc and np.isfinite(e) and (limit is None or limit.clock() + limit.expected() <= limit.deadline):
            b = checks[best]
            pk = {"rank": b.rank, "e": b.e_ref, "n": b.n_ref, "score": b.score, "rotation_deg": b.rotation_deg,
                  "polarity": 1 if b.polarity == "inverted" else 0}
            rc_sig = {"v_recentre": 0.0}
            try:
                c2 = check_candidate(image, meta_row, camera_cfg, prepared_map, pk, matcher, vcfg, gsd, margin, debug)
                rc_sig.update({"v_recentre_inliers": float(c2.n_inliers),
                               "v_recentre_shift_m": float(np.hypot(c2.e_ref - b.e_ref, c2.n_ref - b.n_ref))})
                if c2.verified and np.isfinite(c2.e_ref) and np.hypot(c2.e_ref - b.e_ref, c2.n_ref - b.n_ref) <= float(rc["max_shift_m"]):
                    w1, w2 = max(b.n_inliers, 1), max(c2.n_inliers, 1)
                    e = (w1 * b.e_ref + w2 * c2.e_ref) / (w1 + w2)
                    n = (w1 * b.n_ref + w2 * c2.n_ref) / (w1 + w2)
                    rc_sig["v_recentre"] = 1.0
            except budget.HardTimeout:
                if limit is None:
                    raise
                limit.hard_fired = True
                if budget.current is not None:
                    budget.current.flags["hard"] = 1
    elif peaks:
        e, n = float(peaks[0]["e"]), float(peaks[0]["n"])
    else:
        e = n = float("nan")
    signals = {**verify_signals(checks, best), "verify_gsd_m": gsd, "verify_margin_m": margin, **rc_sig}
    if render_match_mode != "off":                                 # logging only (the gate was trained on canvas runs and does not read these)
        ref = checks[best] if best is not None else (max(checks, key=lambda c: (c.n_inliers, -c.rank)) if checks else None)
        signals["v_render_match_mode"] = float({"replace": 1, "fallback": 2, "best": 3}[render_match_mode])
        signals["v_render_match_ran"] = float(render_match_ran or render_match_mode in ("replace", "best"))
        signals["v_render_match"] = float(ref is not None and ref.view == "render_match")
    if fb is not None:
        signals["v_fallback"] = float(ran)
        if ran:
            signals["v_time_s"] = signals.get("v_time_s", 0.0) + t_first
    if getattr(matcher, "second", None) is not None and peaks:
        from geoloc.verify.uasthn import second_opinion
        src = checks[best] if best is not None else CandidateCheck(
            int(peaks[0]["rank"]), e, n, float(peaks[0]["score"]), float(peaks[0]["rotation_deg"]))
        peak = {"rank": src.rank, "e": e, "n": n, "score": src.score, "rotation_deg": src.rotation_deg}
        signals.update(second_opinion(image, meta_row, camera_cfg, prepared_map, peak, matcher.second,
                                      matcher.second_cfg, gsd))
    return VerifyResult(checks, best, e, n, signals, {"verify_s": time.perf_counter() - t0})
