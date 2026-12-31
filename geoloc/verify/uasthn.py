"""Step 4 with UASTHN: deep homography regression + CropTTA uncertainty per coarse candidate (verify.matcher uasthn).

    reg = UasthnRegressor(vcfg)                         # make_matcher({"matcher": "uasthn", ...})
    check = check_candidate_uasthn(image, meta_row, camera_cfg, prepared_map, peak, reg, vcfg, gsd)

UASTHN (github.com/arplaboratory/UASTHN, network in uasthn_net.py) does not return point matches: it takes a square
thermal crop (resize_width px) and a satellite crop `window_factor` times wider (database_size px; 1536 / 512 = 3 in
the published model) and predicts where the thermal's four corners lie in the satellite crop. CropTTA runs it on
`crops` shifted crops of the thermal and reports the spread (std) of the corners: the paper's uncertainty.

Per candidate (coarse rank order):
1. Normalise the photo north-up at the tile GSD (`verify_gsd`) with heading phi1 + the peak's rotation and the camera
   above the candidate, as for the point matchers, so the query's georeference IS the candidate.
2. Query crop: the largest all-valid square centred on the image-centre point (the nadir point), resized to
   resize_width. Side s metres; below `min_side_m` the candidate is not checked.
3. Map crop: `window_factor` x s metres centred on the candidate, read at that width / database_size m/px from the
   prepared map (`verify.map_kind`, rgb for the published model; a gray map is repeated to 3 bands). Invalid map
   pixels are filled with the crop's mean colour; below `min_map_valid` valid the candidate is not checked.
4. UASTHN + CropTTA -> corners and std. The thermal -> map transform is expressed in metres (query square metres ->
   map window metres), so `homography_checks` (verify.plausible) reads it as for the matchers: after step 1 the right
   transform is a shift.
5. Refine: the square's centre (the image-centre point) through the transform -> UTM. std_m = mean corner std in
   metres (map window metres).
A candidate is **verified** when it is plausible and std_m <= `max_std_m`. n_matches / n_inliers stay 0; re-rank
with verify.rerank `std` (the verified candidate with the smallest std) or `coarse`.

Config `verify.uasthn` (defaults in DEFAULTS, so configs/default.yaml and every other experiment's verify cache key
stay unchanged): weights, config (the Hugging Face config.json), window_factor, min_side_m, min_map_valid, crops,
shift_px, crop_mode (grid | random), max_std_m, plausible (overrides `verify.plausible` keys for UASTHN only).
`verify.contrast` and `verify.polarity` apply to the thermal crop as for the matchers (polarity both: the inverted
crop runs in the same batch; plausible first, then smaller std).

Second opinion (`verify.second`, `second_opinion`): after a point matcher has picked the answer, UASTHN runs once,
centred on that answer; its shift from the answer (u_agree_m), std and plausibility become gate signals `u_*`. The
answer itself is not moved (at ~9 m sigma a sub-sigma refinement earns no points).
"""

import json
import time
from pathlib import Path

import cv2
import numpy as np

from geoloc.normalize import normalize_image
from geoloc.verify.verify import (CandidateCheck, contrast_enhance, homography_checks, invert_polarity,
                                  to_gray)


class UasthnRegressor:
    """The UASTHN model, loaded from LOCAL files (weights/uasthn/, from hf.co/xjh19972/UASTHN; see docs/MATCHERS.md).

    Has the matcher registry's constructor; `regresses = True` tells verify_candidates to call
    check_candidate_uasthn instead of matching points."""

    name = "uasthn"
    regresses = True
    DEFAULTS = {"weights": "weights/uasthn/model.safetensors", "config": "weights/uasthn/config.json",
                "window_factor": 3.0, "min_side_m": 40.0, "min_map_valid": 0.9, "crops": 5, "shift_px": 32,
                "crop_mode": "grid", "max_std_m": 8.0}

    def __init__(self, vcfg: dict, device: str | None = None):
        from geoloc.verify.matchers import MatcherUnavailable
        import torch
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.c = {**self.DEFAULTS, **(vcfg.get("uasthn") or {})}
        wpath, cpath = Path(self.c["weights"]), Path(self.c["config"])
        for p in (wpath, cpath):
            if not p.exists():
                raise MatcherUnavailable(f"uasthn: {p} not found (it is not downloaded at run time; "
                                         "see docs/MATCHERS.md for the source)")
        from geoloc.verify.uasthn_net import UASTHN
        mcfg = json.loads(cpath.read_text())
        self.net = UASTHN(mcfg.get("model_config", mcfg))
        self.net.load_state_dict(read_safetensors(wpath), strict=True)
        self.net = self.net.eval().to(self.device)
        self.rw, self.ds = self.net.resize_width, self.net.database_size

    def match(self, *args, **kwargs):
        raise TypeError("uasthn regresses a homography, it has no point matches: verify_candidates calls "
                        "geoloc.verify.uasthn.check_candidate_uasthn for it")

    def predict(self, sat: np.ndarray, thermals: list[np.ndarray]):
        """sat (ds, ds, 3) uint8 RGB; thermals: (rw, rw) uint8 gray crops (one batch).
        -> (corners (B, 4, 2), std (B,)) in satellite pixels at database_size scale (corner origin), order
        TL, TR, BL, BR; std = mean corner std across the CropTTA crops, same unit."""
        t = self.torch
        s = t.from_numpy(np.ascontiguousarray(sat)).permute(2, 0, 1).float().div(255.0)[None]
        q = t.from_numpy(np.stack(thermals)).float().div(255.0)[:, None].repeat(1, 3, 1, 1)
        s = s.repeat(len(thermals), 1, 1, 1).to(self.device)
        with t.inference_mode():
            four, std = self.net.forward_with_uncertainty(
                s, q.to(self.device), ue_num_crops=int(self.c["crops"]), ue_shift=int(self.c["shift_px"]),
                ue_shift_crops_types=self.c["crop_mode"])
        from geoloc.verify.uasthn_net import four_point_org
        pts = (four + four_point_org(self.rw, four.device)).cpu().numpy()    # (B, 2, 2, 2), resize_width px centres
        alpha = self.ds / self.rw
        corners = np.stack([pts[:, :, 0, 0], pts[:, :, 0, 1], pts[:, :, 1, 0], pts[:, :, 1, 1]], axis=1)
        return (corners + 0.5) * alpha, std.flatten(1).mean(1).cpu().numpy() * alpha


SAFETENSORS_DTYPES = {"F32": np.float32, "F16": np.float16, "I64": np.int64, "I32": np.int32}


def read_safetensors(path) -> dict:
    """{name: torch tensor} from a .safetensors file (8-byte little-endian header length, JSON header of dtype /
    shape / byte offsets, then the raw little-endian buffer). Read here so the `safetensors` package is not a
    dependency; only the dtypes above are supported."""
    import torch
    raw = Path(path).read_bytes()
    n = int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8:8 + n])
    buf = memoryview(raw)[8 + n:]
    out = {}
    for name, t in header.items():
        if name == "__metadata__":
            continue
        a, b = t["data_offsets"]
        arr = np.frombuffer(buf[a:b], dtype=np.dtype(SAFETENSORS_DTYPES[t["dtype"]]).newbyteorder("<"))
        out[name] = torch.from_numpy(arr.reshape(t["shape"]).copy())
    return out


def centred_valid_square(valid: np.ndarray, centre_px) -> int:
    """Largest half-size r (px) such that the square [cx - r, cx + r) x [cy - r, cy + r) around the corner-origin
    point centre_px lies on the image and is all valid; 0 if none."""
    cx, cy = int(round(centre_px[0])), int(round(centre_px[1]))
    h, w = valid.shape
    ii = np.pad(valid.astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    ok = lambda r: ii[cy + r, cx + r] - ii[cy - r, cx + r] - ii[cy + r, cx - r] + ii[cy - r, cx - r] == 4 * r * r  # noqa: E731
    lo, hi = 0, min(cx, cy, w - cx, h - cy)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if ok(mid) else (lo, mid - 1)
    return lo


def thermal_to_map_metres(corners_px: np.ndarray, side_m: float, rw: int, map_gsd: float) -> np.ndarray:
    """(3, 3) transform: query-square metres (corner origin, y down) -> map-window metres (corner origin, y down),
    from the predicted corners (4, 2) of the thermal crop's pixel centres 0 / rw - 1, in map window pixels."""
    k = side_m / rw
    src = np.float32([[0.5, 0.5], [rw - 0.5, 0.5], [0.5, rw - 0.5], [rw - 0.5, rw - 0.5]]) * k
    return cv2.getPerspectiveTransform(src, np.float32(corners_px) * map_gsd).astype(float)


def check_candidate_uasthn(image, meta_row, camera_cfg, prepared_map, peak: dict, reg: UasthnRegressor,
                           vcfg: dict, gsd: float, debug: bool = False) -> CandidateCheck:
    """Steps 1-5 above for one coarse peak (dict with rank, e, n, score, rotation_deg)."""
    t0 = time.perf_counter()
    c = CandidateCheck(int(peak["rank"]), float(peak["e"]), float(peak["n"]), float(peak["score"]),
                       float(peak["rotation_deg"]))
    u = reg.c
    row = meta_row.copy()
    row["phi1"] = float(meta_row.phi1) + c.rotation_deg
    nv = normalize_image(image, row, camera_cfg, gsd, prepared_map.epsg, centre_en=(c.e, c.n))
    r = centred_valid_square(nv.valid, nv.centre_px)
    side_m = 2 * r * gsd
    if side_m < float(u["min_side_m"]):
        c.time_s = time.perf_counter() - t0
        return c
    cx, cy = int(round(nv.centre_px[0])), int(round(nv.centre_px[1]))
    q = to_gray(nv.image)[cy - r:cy + r, cx - r:cx + r]
    q = contrast_enhance(q, np.ones_like(q, bool), vcfg)
    q = cv2.resize(q, (reg.rw, reg.rw), interpolation=cv2.INTER_AREA if 2 * r > reg.rw else cv2.INTER_LINEAR)
    mode = vcfg.get("polarity", "normal")
    if mode not in ("normal", "both"):
        raise ValueError(f"verify.polarity must be normal or both, got {mode!r}")
    tries = [("normal", q)] + ([("inverted", invert_polarity(q, np.ones_like(q, bool)))] if mode == "both" else [])

    # map window: window_factor x side, centred on the candidate (the query square's centre is the candidate)
    W = float(u["window_factor"]) * side_m
    mg = W / reg.ds
    win = prepared_map.read((c.e - W / 2, c.n - W / 2, c.e + W / 2, c.n + W / 2), mg)
    sat = win.data
    sat = np.repeat(sat, 3, axis=0) if sat.shape[0] == 1 else sat[:3]
    sat = np.moveaxis(sat, 0, -1)
    if sat.shape[:2] != (reg.ds, reg.ds):
        sat = cv2.resize(sat, (reg.ds, reg.ds), interpolation=cv2.INTER_LINEAR)
        valid = cv2.resize(win.valid.astype(np.uint8), (reg.ds, reg.ds), interpolation=cv2.INTER_NEAREST) > 0
    else:
        valid = win.valid
    if valid.mean() < float(u["min_map_valid"]):
        c.time_s = time.perf_counter() - t0
        return c
    if not valid.all():
        sat = sat.copy()
        sat[~valid] = sat[valid].mean(0).round().astype(np.uint8)

    corners, std = reg.predict(sat, [qq for _, qq in tries])
    pcfg = {**vcfg["plausible"], **(u.get("plausible") or {})}
    best = None
    for i, (pol, _) in enumerate(tries):
        H = thermal_to_map_metres(corners[i], side_m, reg.rw, mg)
        parts, plausible = homography_checks(H, side_m, pcfg)
        key = (plausible, -float(std[i]))
        if best is None or key > best[0]:
            best = (key, pol, H, parts, plausible, float(std[i]) * mg)
    _, c.polarity, c.H, c.parts, c.plausible, c.std_m = best
    hc = c.H @ np.array([side_m / 2, side_m / 2, 1.0])
    mx, my = hc[0] / hc[2], hc[1] / hc[2]
    left, top = win.transform.c, win.transform.f
    c.e_ref, c.n_ref = float(left + mx), float(top - my)
    c.shift_m = float(np.hypot(c.e_ref - c.e, c.n_ref - c.n))
    c.side_m = side_m
    c.verified = bool(c.plausible and c.std_m <= float(u["max_std_m"]))
    if debug:
        c.debug = {"query": q, "map": sat, "map_valid": valid, "corners_px": corners, "std_px": std,
                   "map_transform": win.transform, "side_m": side_m, "map_gsd_m": mg}
    c.time_s = time.perf_counter() - t0
    return c


def second_config(vcfg: dict) -> dict | None:
    """The verify config of the UASTHN second-opinion pass, or None without `verify.second`. Contrast, polarity and
    map kind default to none / normal / rgb (as in EXP-030), whatever the point matcher uses (second_opinion opens
    the rgb map itself); `verify.second` keys override."""
    s = vcfg.get("second")
    if not s:
        return None
    if s.get("matcher", "uasthn") != "uasthn":
        raise ValueError(f"verify.second.matcher must be uasthn, got {s.get('matcher')!r}")
    return {**vcfg, "contrast": "none", "polarity": "normal", "map_kind": "rgb",
            **{k: v for k, v in s.items() if k != "matcher"},
            "matcher": "uasthn"}


def second_opinion(image, meta_row, camera_cfg, prepared_map, peak: dict, reg: UasthnRegressor, scfg: dict,
                   gsd: float) -> dict:
    """UASTHN centred on the answer (peak: rank, e, n, score, rotation_deg of the chosen candidate, with e, n the
    answer) -> gate signals u_* (NaN where undefined). scfg: the verify config for the UASTHN pass."""
    t0 = time.perf_counter()
    kind = scfg.get("map_kind", "rgb")
    if getattr(prepared_map, "kind", kind) != kind:     # the point matcher reads the gray map; UASTHN wants rgb
        if getattr(reg, "_map", None) is None or reg._map.site_dir != prepared_map.site_dir:
            from geoloc.offline.map_store import PreparedMap
            reg._map = PreparedMap(prepared_map.site_dir, kind=kind, num_threads=prepared_map.num_threads)
        prepared_map = reg._map
    c = check_candidate_uasthn(image, meta_row, camera_cfg, prepared_map, peak, reg, scfg, gsd)
    ran = np.isfinite(c.std_m)
    return {"u_ran": float(ran), "u_verified": float(c.verified), "u_plausible": float(c.plausible) if ran else np.nan,
            "u_std_m": c.std_m, "u_agree_m": c.shift_m,
            "u_rotation_deg": c.parts.get("rotation_deg", np.nan), "u_log_scale": c.parts.get("log_scale", np.nan),
            "u_side_m": c.side_m, "u_time_s": time.perf_counter() - t0}
