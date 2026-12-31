"""Refiner examples in the PRIOR's view (PiLoT v2's TDOM/DSM crop, supplement Sec. II-B), at load time, from the refine data
(geoloc.refine.convert: 640 x 640 north-up PAN patch per example).

    ds = PriorViewDataset(root, split="train", settings=PriorViewSettings(), augment=True)
    ds.set_epoch(e)
    dl = DataLoader(ds, batch_size=8, num_workers=4, collate_fn=collate)        # geoloc.refine.dataset.collate

Per call:
1. Initial (prior) pose = the true pose perturbed by the MIX (perturb_mix): with probability p_matched "matched" to P′'s real errors,
   otherwise "wide":
     matched  horizontal offset r = sigma x Q(u), u ~ U(0, 1), Q = the inverse CDF of P′'s final error / sigma on run cf6dd8 (answered
              frames, n 467: p50 0.73, p75 1.05, p90 1.46, p95 1.74, p99 2.49, max 6.08; scripts/analysis/pnp_heading_offset.py),
              linear between those quantiles; direction uniform. Yaw ~ N(0, 1.65 deg) (SD of the PnP heading minus the coarse candidate's
              offset on cf6dd8, n 485), clipped to +-8; pitch, roll ~ N(0, 1 deg), clipped to +-2; height x (1 + N(0, 0.025)), clipped +-8 %.
     wide     r = k sigma sqrt(u) (uniform in a disc of radius k sigma, k 5); yaw U(-8, 8) deg; pitch, roll U(-2, 2) deg; height x U(0.95, 1.05).
2. Reference = the PAN patch warped into the prior's view (prior_view): the prepared frame's 4 corner rays at the prior pose meet the ground
   (z = ground height: 0 in the synthetic sets; with a DEM, a fixed-point ray / DEM search per corner, v2 supplement eq. 2); one homography
   maps those 4 patch points to the frame's corners (v2: "warped by one homography"); the patch, its valid mask and (if any) its DEM are
   warped with it to the frame's size. For flat ground this equals the exact projection of the ground plane (geometry.project_patch).
3. Geo-anchors (v2 supplement eq. 3): n_anchors reference pixels drawn uniformly from the valid reference (valid mask eroded by
   `erode` px), each lifted to 3D: (E, N) = the homography's inverse of the pixel (patch metres), z = the ground height there (0; with a
   DEM, the warped DEM at the pixel). If fewer valid pixels than n_anchors, the rest are masked (anchors_ok False).
4. Metadata priors for the solver's optional prior terms: R_meta = the true attitude with pitch, roll + N(0, meta_tilt_sd) (yaw
   unchanged: the tilt prior does not use it); h_prior = true camera height x (1 + N(0, meta_alt_sd)) + ground height.
Map validity: map_valid (zero regions touching the border, >= 0.5 % of the patch); RefineDataset's `map > 0` also drops dark ground.
Thermal frame and map photometry: as geoloc.refine.dataset.RefineDataset (pipeline fine frame; map: optional GSD coarsening, the
pipeline's tile contrast on the 640 patch, then the photometric augmentation on the warped reference).
Output keys: thermal, ref, ref_valid (1, H, W); anchors (N, 3) patch metres; anchors_px (N, 2) reference pixels; anchors_ok (N,);
K_new (3, 3); R_true, C_true, R_init, C_init (camera -> ENU rotation, centre in patch metres); R_meta (camera -> ENU), h_prior; H_patch_to_ref
(3, 3); sigma, gsd, alt, ground_z; key, dataset; init_draws {matched, r_sigma, dyaw, dpitch, droll, alt_scale}.
Draws: default_rng([seed, epoch, index]) as RefineDataset; set fixed_epoch to freeze them (overfitting checks).
"""

from dataclasses import dataclass, field

import cv2
import numpy as np

from geoloc.refine import geometry as G
from geoloc.refine.dataset import AugmentConfig, RefineDataset

CF6DD8_ERR_SIGMA_Q = ((0.0, 0.0), (0.5, 0.73), (0.75, 1.05), (0.9, 1.46), (0.95, 1.74), (0.99, 2.49), (1.0, 6.08))


@dataclass
class MixConfig:
    p_matched: float = 0.5
    matched_q: tuple = CF6DD8_ERR_SIGMA_Q
    matched_yaw_sd: float = 1.65
    matched_tilt_sd: float = 1.0
    matched_alt_sd: float = 0.025
    matched_yaw_clip: float = 8.0
    matched_tilt_clip: float = 2.0
    matched_alt_clip: float = 0.08
    wide_k: float = 5.0
    wide_yaw: float = 8.0
    wide_tilt: float = 2.0
    wide_alt: float = 0.05


@dataclass
class PriorViewSettings:
    mix: MixConfig = field(default_factory=MixConfig)
    augment: AugmentConfig = field(default_factory=AugmentConfig)
    serve_cfg: str = "configs/serve/r3.yaml"
    n_anchors: int = 500
    erode: int = 2
    meta_tilt_sd: float = 0.5
    meta_alt_sd: float = 0.01
    fixed_epoch: int | None = None

    @staticmethod
    def from_dict(d: dict | None) -> "PriorViewSettings":
        d = dict(d or {})
        if isinstance(d.get("mix"), dict):
            m = dict(d["mix"])
            if "matched_q" in m:
                m["matched_q"] = tuple(tuple(x) for x in m["matched_q"])
            d["mix"] = MixConfig(**m)
        if isinstance(d.get("augment"), dict):
            d["augment"] = AugmentConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in d["augment"].items()})
        return PriorViewSettings(**d)


def map_valid(full: np.ndarray, min_area: float = 0.005) -> np.ndarray:
    """Valid pixels of a stored PAN patch: everything except zero-valued regions that touch the patch border and cover >= min_area of it
    (outside the mosaic). `full > 0` alone also drops dark ground: the converter maps valid pixels to >= 1, but JPEG returns 0 for some of
    them (in patches fully inside the mosaic, 1.2 % of pixels on average, 521 / 1407 examples above 1 %; sample of 2000)."""
    z = (full == 0).astype(np.uint8)
    if not z.any():
        return np.ones(full.shape, bool)
    n, lab, st, _ = cv2.connectedComponentsWithStats(z, connectivity=8)
    edge = np.zeros(n, bool)
    for e in (lab[0], lab[-1], lab[:, 0], lab[:, -1]):
        edge[np.unique(e)] = True
    bad = edge & (st[:, cv2.CC_STAT_AREA] >= min_area * full.size)
    bad[0] = False                                                   # label 0 = the non-zero pixels
    return ~bad[lab]


def quantile_draw(u: float, table) -> float:
    q = np.array(table, float)
    return float(np.interp(u, q[:, 0], q[:, 1]))


def perturb_mix(rng, pose: dict, sigma: float, mc: MixConfig) -> tuple:
    """(R_init camera -> ENU, C_init patch metres, draws) of one call (module doc, step 1)."""
    matched = bool(rng.uniform() < mc.p_matched)
    a = rng.uniform(0, 2 * np.pi)
    if matched:
        r_s = quantile_draw(rng.uniform(), mc.matched_q)
        dy = float(np.clip(rng.normal(0, mc.matched_yaw_sd), -mc.matched_yaw_clip, mc.matched_yaw_clip))
        dp, dr = (float(np.clip(rng.normal(0, mc.matched_tilt_sd), -mc.matched_tilt_clip, mc.matched_tilt_clip)) for _ in range(2))
        s = 1.0 + float(np.clip(rng.normal(0, mc.matched_alt_sd), -mc.matched_alt_clip, mc.matched_alt_clip))
    else:
        r_s = mc.wide_k * float(np.sqrt(rng.uniform()))
        dy = float(rng.uniform(-mc.wide_yaw, mc.wide_yaw))
        dp, dr = float(rng.uniform(-mc.wide_tilt, mc.wide_tilt)), float(rng.uniform(-mc.wide_tilt, mc.wide_tilt))
        s = float(rng.uniform(1 - mc.wide_alt, 1 + mc.wide_alt))
    C = np.asarray(pose["C_patch_m"], float)
    r = r_s * sigma
    C_init = np.array([C[0] + r * np.cos(a), C[1] + r * np.sin(a), C[2] * s])
    R_init = G.rotation(pose["yaw_deg"] + dy, pose["pitch_deg"] + dp, pose["roll_deg"] + dr, pose["grid_convergence_deg"])
    return R_init, C_init, {"matched": float(matched), "r_sigma": r_s, "dyaw": dy, "dpitch": dp, "droll": dr, "alt_scale": s}


def homography_4pt(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """3 x 3 H (float64, H[2, 2] = 1) with dst ~ H src for 4 point pairs (4, 2)."""
    A, b = [], []
    for (x, y), (u, v) in zip(src, dst):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        b += [u, v]
    h = np.linalg.solve(np.array(A, float), np.array(b, float))
    return np.append(h, 1.0).reshape(3, 3)


def apply_h(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    p = np.c_[pts, np.ones(len(pts))] @ H.T
    return p[:, :2] / p[:, 2:3]


def bilinear(a: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Values of a (H, W) at pixel coordinates xy (N, 2), edge-clamped."""
    x = np.clip(xy[:, 0], 0, a.shape[1] - 1)
    y = np.clip(xy[:, 1], 0, a.shape[0] - 1)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1, y1 = np.minimum(x0 + 1, a.shape[1] - 1), np.minimum(y0 + 1, a.shape[0] - 1)
    fx, fy = x - x0, y - y0
    return (a[y0, x0] * (1 - fx) * (1 - fy) + a[y0, x1] * fx * (1 - fy) + a[y1, x0] * (1 - fx) * fy + a[y1, x1] * fx * fy)


def corner_ground(R: np.ndarray, C, rays: np.ndarray, gsd: float, size: int, ground_z: float = 0.0, dem: np.ndarray | None = None,
                  iters: int = 8) -> np.ndarray | None:
    """(4, 2) patch metres where the corner rays (4, 3) meet the ground (flat z = ground_z, or the DEM (size, size) of the patch by a
    fixed-point search z <- DEM(P(z))); None if a ray does not point down."""
    z = np.full(len(rays), float(ground_z))
    for _ in range(1 if dem is None else iters):
        P = np.empty((len(rays), 2))
        for i in range(len(rays)):
            p, ok = G.ground_points(R, C, rays[i:i + 1], float(z[i]))
            if not ok[0]:
                return None
            P[i] = p[0]
        if dem is None:
            break
        z = bilinear(dem, G.to_patch_px(P, gsd, size))
    return P


def prior_view(patch: np.ndarray, valid: np.ndarray, gsd: float, R: np.ndarray, C, K: np.ndarray, width: int, height: int,
               ground_z: float = 0.0, dem: np.ndarray | None = None) -> dict | None:
    """The patch warped into the view of the pose (R camera -> ENU, C patch metres) by the 4-corner footprint homography: {ref float32
    (h, w), valid bool (h, w), H (patch px -> frame px), dem (h, w) or None}; None if a corner ray misses the ground."""
    S = patch.shape[0]
    corners = np.array([[0.0, 0.0], [width - 1.0, 0.0], [width - 1.0, height - 1.0], [0.0, height - 1.0]])
    rays = np.c_[(corners[:, 0] - K[0, 2]) / K[0, 0], (corners[:, 1] - K[1, 2]) / K[1, 1], np.ones(4)]
    P = corner_ground(R, C, rays, gsd, S, ground_z, dem)
    if P is None:
        return None
    H = homography_4pt(G.to_patch_px(P, gsd, S), corners)
    warp = lambda a, interp: cv2.warpPerspective(a, H, (width, height), flags=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=0)  # noqa: E731
    ref = warp(patch.astype(np.float32), cv2.INTER_LINEAR)
    vm = warp(valid.astype(np.float32), cv2.INTER_LINEAR) > 0.999
    d = warp(dem.astype(np.float32), cv2.INTER_LINEAR) if dem is not None else None
    return {"ref": ref, "valid": vm, "H": H, "dem": d}


def lift_anchors(rng, pv: dict, gsd: float, size: int, n: int, erode: int, ground_z: float = 0.0) -> tuple:
    """(anchors (n, 3) patch metres, anchors_px (n, 2) reference pixels, ok (n,) bool): n valid reference pixels lifted to the ground."""
    v = pv["valid"]
    if erode > 0:
        v = cv2.erode(v.astype(np.uint8), np.ones((2 * erode + 1, 2 * erode + 1), np.uint8)) > 0
    ys, xs = np.nonzero(v)
    ok = np.zeros(n, bool)
    px = np.zeros((n, 2))
    if len(xs):
        pick = rng.choice(len(xs), size=min(n, len(xs)), replace=False)
        px[:len(pick)] = np.c_[xs[pick], ys[pick]]
        ok[:len(pick)] = True
    pp = apply_h(np.linalg.inv(pv["H"]), px)                                   # patch pixels
    c = (size - 1) / 2.0
    e, nn_ = (pp[:, 0] - c) * gsd, -(pp[:, 1] - c) * gsd
    z = np.full(n, float(ground_z)) if pv["dem"] is None else pv["dem"][px[:, 1].astype(int), px[:, 0].astype(int)].astype(float)
    return np.c_[e, nn_, z], px, ok


class PriorViewDataset(RefineDataset):
    """RefineDataset's shards and frame preparation, examples in the prior's view (module doc)."""

    def __init__(self, root, split: str | None = None, subset: str = "all", settings: PriorViewSettings | None = None,
                 augment: bool = True, seed: int = 0, keys: list | None = None):
        from geoloc.refine.dataset import LoaderSettings
        self.pv = settings or PriorViewSettings()
        super().__init__(root, split, subset, LoaderSettings(augment=self.pv.augment, serve_cfg=self.pv.serve_cfg), augment, seed)
        if keys is not None:
            self.examples = self.examples[self.examples.key.isin(set(keys))].reset_index(drop=True)

    def __getitem__(self, i: int) -> dict:
        import json

        import torch

        from geoloc.io.frame_prep import prepare_frame
        from geoloc.verify.verify import contrast_enhance
        key = self.examples.key.iloc[i]
        rec = json.loads(self._read(key, "json"))
        ep = self.epoch if self.pv.fixed_epoch is None else self.pv.fixed_epoch
        rng = np.random.default_rng([self.seed, ep, int(i)])
        a = self.pv.augment
        cam = rec["camera"]
        K, dist, K_new = np.array(cam["K"]), np.array(cam["dist"]), np.array(cam["K_new"])
        w, h = int(cam["width"]), int(cam["height"])
        raw = cv2.imdecode(np.frombuffer(self._read(key, "thermal.png"), np.uint8), cv2.IMREAD_UNCHANGED).astype(np.float32)
        if self.augment and rng.uniform() < a.polarity_p:
            raw = raw.max() + raw.min() - raw
        fr = prepare_frame(raw, K, dist, K_new, self.served["pct"], "clahe", self.served["clahe"]).astype(np.float32) / 255.0
        pose = rec["pose_true"]
        sigma = float(rec["sigma_m"])
        ground_z = float(rec.get("ground_height_m", 0.0))
        R_init, C_init, draws = perturb_mix(rng, pose, sigma, self.pv.mix)
        full = cv2.imdecode(np.frombuffer(self._read(key, "map.jpg"), np.uint8), cv2.IMREAD_GRAYSCALE)
        gsd, S = float(rec["patch"]["gsd_m"]), full.shape[0]
        valid = map_valid(full)
        if self.augment and gsd < a.coarsen_to_m[0] and rng.uniform() < a.coarsen_p:
            f = gsd / rng.uniform(*a.coarsen_to_m)
            small = cv2.resize(full, (max(8, int(round(S * f))),) * 2, interpolation=cv2.INTER_AREA)
            full = np.where(valid, cv2.resize(small, (S, S), interpolation=cv2.INTER_LINEAR), 0).astype(np.uint8)
        mp = contrast_enhance(full, valid, self.served["verify"]).astype(np.float32) / 255.0
        pv = prior_view(mp, valid, gsd, R_init, C_init, K_new, w, h, ground_z)
        if pv is None:                                                         # a corner ray above the horizon: no reference
            pv = {"ref": np.zeros((h, w), np.float32), "valid": np.zeros((h, w), bool), "H": np.eye(3), "dem": None}
        anchors, apx, aok = lift_anchors(rng, pv, gsd, S, self.pv.n_anchors, self.pv.erode, ground_z)
        ref, rvalid = pv["ref"], pv["valid"]
        if self.augment:
            fr = np.clip(fr, 0, 1) ** rng.uniform(*a.gamma)
            fr = fr + rng.normal(0, rng.uniform(*a.noise_std), fr.shape).astype(np.float32)
            if rng.uniform() < a.blur_p:
                fr = cv2.GaussianBlur(fr, (0, 0), rng.uniform(*a.blur_sigma))
            fr = np.clip(fr, 0, 1)
            ref = np.clip(rng.uniform(*a.map_contrast) * (np.clip(ref, 0, 1) ** rng.uniform(*a.map_gamma)) + rng.uniform(*a.map_offset), 0, 1)
        ref = np.where(rvalid, ref, 0.0).astype(np.float32)
        dp, dr = rng.normal(0, self.pv.meta_tilt_sd, 2)
        R_meta = G.rotation(pose["yaw_deg"], pose["pitch_deg"] + dp, pose["roll_deg"] + dr, pose["grid_convergence_deg"])
        Ct = np.asarray(pose["C_patch_m"], float)
        h_prior = (Ct[2] - ground_z) * (1.0 + rng.normal(0, self.pv.meta_alt_sd)) + ground_z
        t = lambda x: torch.as_tensor(np.asarray(x, np.float32))                           # noqa: E731
        return {"thermal": t(fr)[None], "ref": t(ref)[None], "ref_valid": torch.as_tensor(rvalid)[None],
                "anchors": t(anchors), "anchors_px": t(apx), "anchors_ok": torch.as_tensor(aok), "K_new": t(K_new),
                "R_true": t(pose["R_cam_to_enu"]), "C_true": t(Ct), "R_init": t(R_init), "C_init": t(C_init),
                "R_meta": t(R_meta), "h_prior": t(h_prior), "H_patch_to_ref": t(pv["H"]),
                "sigma": t(sigma), "gsd": t(gsd), "alt": t(rec["alt_m"]), "ground_z": t(ground_z),
                "init_draws": {k: t(v) for k, v in draws.items()}, "key": key, "dataset": int(rec["dataset"])}
