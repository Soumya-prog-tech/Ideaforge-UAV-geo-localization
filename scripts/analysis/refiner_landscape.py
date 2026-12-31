#!/usr/bin/env python
"""Phase 1 of the frozen-feature refiner: the feature-metric cost landscape around the TRUE pose, per feature source. No training.

    PYTHONPATH=. python scripts/analysis/refiner_landscape.py --name d1 \
        --run <folder with config.yaml (frame preparation, contrast)> --truth <per_image.parquet with lat_true, lon_true, sigma_m, alt> \
        --dataset configs/datasets/ideaforge_d1_ncf_g2.yaml [--data-root /home/soumya/INTER_IIT/interiit15.0] \
        [--sources all | name,name] [--limit N] [--out /media/soumya/Windows-SSD/geoloc/refiner_runs/landscape/<name>]
    PYTHONPATH=. python scripts/analysis/refiner_landscape.py --report <out> [<out> ...]      # tables from the saved metrics

Per frame (exactly what the refiner's LM cost sees, only the features change):
1. TRUE pose: camera centre directly above the label (lat_true / lon_true are the camera position, as the pipeline's PnP answer), at the
   metadata AGL over flat ground (z = 0, the take-off datum); rotation = the metadata attitude (geoloc.refine.geometry.rotation(yaw, pitch,
   roll, grid convergence)), or with --truth-rot pnp the run's PnP rotation and height.
2. START pose (seeded per frame): the true pose moved 2 sigma in a random direction, yaw +-2 deg, height +-1.5 % (uniform). The reference is
   rendered at the START pose, as in the refiner: the serve-map patch (geoloc.refine.stage.reference_patch), warped into the photo's view at
   the start pose (prior_view), 500 ground anchors lifted from it (lift_anchors, seed 0). Rendering at the start (not at the truth) matters for
   attention features: their sine position encoding would otherwise favour the rendering pose.
3. Features of the photo (the refiner's prepared frame) and of the rendered reference, per source (below), L2-normalised per pixel. The
   reference descriptor of an anchor = the reference feature at its reference pixel (lm.reference_terms); the cost of a photo pose = the
   refiner's level cost (lm.visual_terms: Cauchy, robust_c of the checkpoint's solver, weighted mean over visible anchors; confidence 1 for the
   frozen sources, the network's confidences for the current refiner); fewer than min_visible anchors in view = infinite.
4. Grid around the TRUE pose: camera centre dx, dy in -3 .. +3 sigma (step 0.25), yaw -4 .. +4 deg (step 1), height -3 / 0 / +3 %.
Metrics per frame and source (xy landscape = min over yaw and height):
   d_min_sigma     horizontal distance of the grid minimum from the truth (sigma); within 0.5 / 1 sigma
   basin_sigma     median over 8 directions of the distance from the grid minimum to where the xy landscape stops rising (the grid edge
                   censors it: 3 sigma is the most a basin can show)
   descent_ok      steepest descent on the xy landscape from the START cell ends within 1 sigma of the truth (a solver-free proxy of
                   "a local optimiser started there would get it")
   contrast_rel    (cost_start - cost_truth) / cost_start (> 0: the truth is cheaper than the start); contrast_z the same over the grid SD
   t_feat_ms       feature extraction of both images; t_grid_ms the 16,875 poses (laptop GPU, synchronised)
Sources (--sources): ref_l0 / ref_l2 (the current refiner, levels 0 and 2), xft_* (shipped XoFTR, fine-tuned on synthetic UAV-VisLoc),
xorig_* (original XoFTR 640), mxo_* (MINIMA-XoFTR), with _c8 (backbone 1/8 after the out-conv), _m4 (1/4), _f2 (1/2), _att (1/8 after the
coarse self / cross attention and the matching projection, the features XoFTR's coarse matching compares); mlo_c8 / mlo_f2 / mlo_att
(MINIMA-LoFTR via kornia: FPN 1/8, 1/2, post-attention 1/8); mind (MIND r 1, 8 channels, full resolution); raw (5 x 5 zero-mean patch, ZNCC).
Outputs (--out): metrics.parquet (frame x source), landscapes.npz (the xy landscapes of the plotted frames), plots/<source>/<frame>.png
(6 frames per source), report.md (per source and band).
"""

import argparse
import math
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))

XY = np.round(np.arange(-3.0, 3.0001, 0.25), 4)             # sigma
YAW = np.arange(-4.0, 4.0001, 1.0)                           # deg
DH = np.array([-0.03, 0.0, 0.03])                            # fraction of the height
BANDS = [("100-351", 0, 351), ("351-600", 351, 600), ("600-1200", 600, 1200), ("1200-2000", 1200, 2000), ("2000+", 2000, 1e9)]
XOFTR = {"xft": "data/models_ncf_gates_t8k/xoftr.ckpt", "xorig": "weights/xoftr/xoftr_640.safetensors",
         "mxo": "weights/minima/minima_xoftr.ckpt"}
MINIMA_LOFTR = "weights/minima/minima_loftr.ckpt"
ALL = ["ref_l0", "ref_l2"] + [f"{p}_{k}" for p in XOFTR for k in ("c8", "m4", "f2", "att")] + ["mlo_c8", "mlo_f2", "mlo_att", "mind", "raw"]


# ---------------------------------------------------------------- poses

def rot_z_deg(psi: float) -> np.ndarray:
    """Rotation about the world vertical by -psi (psi > 0 = heading clockwise seen from above; lm.hypothesis_grid's convention)."""
    a = -math.radians(psi)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def truth_pose(e: float, n: float, agl: float) -> np.ndarray:
    """Camera centre (E, N, z) of the true pose: directly above the labelled point. The labels are the camera position (the pipeline's
    answer is the PnP camera centre, geoloc.verify.pnp), not the image-centre ground point, which sits h tan(tilt) away (30-70 m here)."""
    return np.array([e, n, agl])


def start_offset(filename: str, seed: int = 0) -> tuple:
    """(dx, dy sigma, dyaw deg, dh fraction) of the frame's seeded start: 2 sigma in a random direction, yaw +-2 deg, height +-1.5 %."""
    rng = np.random.default_rng([seed, zlib.crc32(filename.encode())])
    a = rng.uniform(0, 2 * math.pi)
    return 2.0 * math.cos(a), 2.0 * math.sin(a), float(rng.uniform(-2, 2)), float(rng.uniform(-0.015, 0.015))


def grid_poses(R_cw: np.ndarray, C: np.ndarray, sigma: float) -> tuple:
    """World -> camera (R (M, 3, 3), t (M, 3)) of the grid around (R_cw, C), order (yaw, dh, y, x)."""
    Rs, Cs = [], []
    for psi in YAW:
        Rh = rot_z_deg(psi) @ R_cw
        for dh in DH:
            for dy in XY:
                for dx in XY:
                    Rs.append(Rh.T)
                    Cs.append([C[0] + dx * sigma, C[1] + dy * sigma, C[2] * (1 + dh)])
    R = np.stack(Rs)
    Cw = np.asarray(Cs)
    return R, -np.einsum("mij,mj->mi", R, Cw)


# ---------------------------------------------------------------- landscape metrics

def basin_radius(L: np.ndarray, iy: int, ix: int, step: float) -> float:
    """Median over the 8 grid directions of the distance (in grid units x step) from (iy, ix) to the last cell before L stops rising."""
    out = []
    for dy, dx in ((0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)):
        k, prev = 0, L[iy, ix]
        while True:
            y, x = iy + (k + 1) * dy, ix + (k + 1) * dx
            if not (0 <= y < L.shape[0] and 0 <= x < L.shape[1]) or not np.isfinite(L[y, x]) or L[y, x] < prev:
                break
            prev, k = L[y, x], k + 1
        out.append(k * step * math.hypot(dx, dy))
    return float(np.median(out))


def descend(L: np.ndarray, iy: int, ix: int) -> tuple:
    """Steepest descent over the 8 neighbours from (iy, ix) to a local minimum of L; returns its cell."""
    while True:
        best = (L[iy, ix], iy, ix)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                y, x = iy + dy, ix + dx
                if (dy or dx) and 0 <= y < L.shape[0] and 0 <= x < L.shape[1] and L[y, x] < best[0]:
                    best = (L[y, x], y, x)
        if best[1:] == (iy, ix):
            return iy, ix
        iy, ix = best[1:]


def metrics(L4: np.ndarray, c_start: float, start_xy: tuple) -> dict:
    """The per-frame numbers of one source from the full landscape L4 (yaw, dh, y, x) and the start pose's cost."""
    L = np.min(L4.reshape(-1, len(XY), len(XY)), axis=0)
    fin = np.isfinite(L4)
    i0 = len(XY) // 2
    c_truth = float(L4[list(YAW).index(0.0), list(DH).index(0.0), i0, i0])
    if not np.isfinite(L).any():
        return {"ok": False}
    iy, ix = np.unravel_index(np.nanargmin(np.where(np.isfinite(L), L, np.nan)), L.shape)
    d_min = math.hypot(XY[iy], XY[ix])
    sy = int(np.argmin(np.abs(XY - start_xy[1])))
    sx = int(np.argmin(np.abs(XY - start_xy[0])))
    Lf = np.where(np.isfinite(L), L, np.inf)
    dy_, dx_ = descend(Lf, sy, sx)
    sd = float(np.std(L4[fin])) if fin.sum() > 1 else float("nan")
    return {"ok": True, "d_min_sigma": d_min, "min_dx_sigma": float(XY[ix]), "min_dy_sigma": float(XY[iy]),
            "min_yaw_deg": float(YAW[np.unravel_index(np.nanargmin(np.where(fin, L4, np.nan)), L4.shape)[0]]), "basin_sigma": basin_radius(Lf, iy, ix, 0.25), "descent_ok": math.hypot(XY[dy_], XY[dx_]) <= 1.0,
            "descent_end_sigma": math.hypot(XY[dy_], XY[dx_]), "cost_truth": c_truth, "cost_start": c_start, "cost_min": float(L[iy, ix]),
            "contrast_rel": (c_start - c_truth) / c_start if c_start > 0 else float("nan"),
            "contrast_z": (c_start - c_truth) / sd if sd > 0 else float("nan"), "finite_frac": float(fin.mean())}


# ---------------------------------------------------------------- feature sources

def l2n(F):
    import torch
    return torch.nn.functional.normalize(F.float(), dim=1)


def zncc_features(img, k: int = 5):
    """(1, k*k, H, W) zero-mean, L2-normalised k x k patches of a (1, 1, H, W) image (raw intensity as a ZNCC descriptor)."""
    import torch.nn.functional as F
    p = F.unfold(F.pad(img, (k // 2,) * 4, mode="replicate"), k).reshape(1, k * k, *img.shape[-2:])
    return l2n(p - p.mean(1, keepdim=True))


class Sources:
    """Feature extractors, loaded once. extract(name, photo, ref, ref_valid) -> (Fq, Cq, Fr, Cr, stride) on the GPU."""

    def __init__(self, names: list, ckpt: str, data_root: Path, device: str):
        import torch

        from geoloc.refine import stage
        self.torch, self.dev, self.names = torch, device, names
        self.refiner = stage.load_model(ckpt, device) if any(n.startswith("ref_") for n in names) else None
        self.xoftr = {}
        for p, path in XOFTR.items():
            if any(n.startswith(p + "_") for n in names):
                self.xoftr[p] = self._xoftr(data_root / path)
        self.loftr = self._loftr(data_root / MINIMA_LOFTR) if any(n.startswith("mlo_") for n in names) else None
        self._cache = {}

    def _xoftr(self, path: Path):
        from geoloc.verify.xoftr_net import CONFIG, XoFTR
        m = XoFTR(CONFIG)
        if path.suffix == ".safetensors":
            from geoloc.verify.uasthn import read_safetensors
            sd = read_safetensors(path)
        else:
            sd = self.torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
        m.load_state_dict(sd, strict=True)
        return m.eval().to(self.dev)

    def _loftr(self, path: Path):
        from kornia.feature import LoFTR
        m = LoFTR(pretrained=None)
        sd = self.torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
        m.load_state_dict({k.removeprefix("matcher."): v for k, v in sd.items()})
        return m.eval().to(self.dev)

    @staticmethod
    def filled(img: np.ndarray, valid: np.ndarray) -> np.ndarray:
        out = img.copy()
        if valid.any() and not valid.all():
            out[~valid] = float(img[valid].mean())
        return out

    def prepare(self, photo: np.ndarray, ref: np.ndarray, ref_valid: np.ndarray):
        """Run every network once for this frame pair; extract() then reads the cached maps."""
        torch = self.torch
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a, np.float32))[None, None].to(self.dev)   # noqa: E731
        q, r_raw, r_fill = t(photo), t(np.where(ref_valid, ref, 0.0)), t(self.filled(ref, ref_valid))
        c = {}
        with torch.inference_mode():
            if self.refiner is not None:
                model, cfg = self.refiner[0], self.refiner[1]
                amp = bool(cfg["train"].get("amp", True)) and self.dev.startswith("cuda")
                with torch.autocast(device_type=q.device.type, dtype=torch.float16, enabled=amp):
                    lv = model.net(torch.cat([q, r_raw], 0))
                for lvl in (0, 2):
                    f, cf = lv[lvl]
                    c[f"ref_l{lvl}"] = (l2n(f[:1]), cf[:1].float(), l2n(f[1:]), cf[1:].float(), 2 ** lvl)
            for p, m in self.xoftr.items():
                x = torch.cat([q, r_fill], 0)
                x = (x - x.mean(dim=[2, 3], keepdim=True)) / (x.std(dim=[2, 3], keepdim=True) + 1e-6)
                fc, fm, ff = m.backbone(x)
                for k, f, s in (("c8", fc, 8), ("m4", fm, 4), ("f2", ff, 2)):
                    c[f"{p}_{k}"] = self._pair(f, s)
                H, W = fc.shape[-2:]
                a0 = m.pos_encoding(fc[:1]).flatten(2).transpose(1, 2)
                a1 = m.pos_encoding(fc[1:]).flatten(2).transpose(1, 2)
                a0, a1 = m.loftr_coarse(a0, a1)
                a0, a1 = m.coarse_matching.final_proj(a0), m.coarse_matching.final_proj(a1)
                att = torch.cat([a0, a1], 0).transpose(1, 2).reshape(2, -1, H, W)
                c[f"{p}_att"] = self._pair(att, 8)
            if self.loftr is not None:
                m = self.loftr
                fc, ff = m.backbone(torch.cat([q, r_fill], 0))
                c["mlo_c8"], c["mlo_f2"] = self._pair(fc, 8), self._pair(ff, 2)
                H, W = fc.shape[-2:]
                a0 = m.pos_encoding(fc[:1]).permute(0, 2, 3, 1).reshape(1, -1, fc.shape[1])
                a1 = m.pos_encoding(fc[1:]).permute(0, 2, 3, 1).reshape(1, -1, fc.shape[1])
                a0, a1 = m.loftr_coarse(a0, a1)
                c["mlo_att"] = self._pair(torch.cat([a0, a1], 0).transpose(1, 2).reshape(2, -1, H, W), 8)
            if "mind" in self.names:
                from geoloc.coarse.mind import mind_batch
                d, _ = mind_batch(np.stack([photo, ref]).astype(np.float32), np.stack([np.ones_like(ref_valid), ref_valid]), device=self.dev,
                                  as_numpy=False)
                c["mind"] = self._pair(d, 1)
            if "raw" in self.names:
                c["raw"] = (zncc_features(q), torch.ones_like(q), zncc_features(r_fill), torch.ones_like(q), 1)
        self._cache = c

    def _pair(self, f, stride: int):
        one = self.torch.ones_like(f[:1, :1], dtype=self.torch.float32)
        return l2n(f[:1]), one, l2n(f[1:]), one, stride

    def extract(self, name: str):
        return self._cache[name]


# ---------------------------------------------------------------- one frame

def landscape(src: tuple, anchors, apx, aok, K_new, R, t, Rs, ts, scfg, chunk: int = 512) -> tuple:
    """(costs of the M grid poses, cost of the start pose) for one source: lm.visual_terms at the source's stride."""
    import torch

    from geoloc.refine import lm
    Fq, Cq, Fr, Cr, stride = src
    level = int(round(math.log2(stride)))
    dev = Fq.device
    ap = torch.as_tensor(apx, dtype=torch.float32, device=dev)[None]
    s = lm.sample(torch.cat([Fr, Cr], 1), ap[:, None] / stride, grads=False)[:, 0, :, 0]
    ref = (s[..., :-1], s[..., -1])
    an = torch.as_tensor(anchors, dtype=torch.float32, device=dev)[None]
    ok = torch.as_tensor(aok, device=dev)[None]
    K = torch.as_tensor(K_new, dtype=torch.float32, device=dev)[None]
    lvq = (Fq, Cq)

    def cost(Rm, tm):
        Rt = torch.as_tensor(Rm, dtype=torch.float32, device=dev)[None]
        tt = torch.as_tensor(tm, dtype=torch.float32, device=dev)[None]
        vt = lm.visual_terms(lvq, level, ref, an, ok, K, Rt, tt, scfg, need_system=False)
        c = torch.where(vt["visible"] < scfg.min_visible, torch.full_like(vt["cost"], float("inf")), vt["cost"])
        return c[0].cpu().numpy()

    with torch.inference_mode():
        out = np.concatenate([cost(R[i:i + chunk], t[i:i + chunk]) for i in range(0, len(R), chunk)])
        c0 = float(cost(Rs[None], ts[None])[0])
    return out, c0


def one_frame(inp, srcs: Sources, scfg, r: pd.Series, mrow: dict, n_anchors: int, erode: int, epsg: int, names: list,
              truth_rot: str = "meta") -> tuple:
    """(records per source, {source: xy landscape}) of one frame; records carry status 'skip_*' when the frame cannot be set up."""
    import torch

    from geoloc.geometry.convergence import grid_convergence_deg
    from geoloc.geometry.crs import latlon_to_utm
    from geoloc.refine import geometry as G
    from geoloc.refine.prior_view import lift_anchors, prior_view
    base = {"filename": r.filename, "alt": float(r.alt), "sigma_m": float(r.sigma_m)}
    fr, K, dist, K_new = inp.frame(r.filename)
    h, w = fr.shape
    e_t, n_t, _ = latlon_to_utm(np.array([r.lat_true]), np.array([r.lon_true]), epsg=epsg)
    gamma = float(np.asarray(grid_convergence_deg(np.array([r.lat_true]), np.array([r.lon_true]), epsg)).ravel()[0])
    R_cw, agl = G.rotation(float(mrow["yaw"]), float(mrow["pitch"]), float(mrow["roll"]), gamma), float(r.alt)
    if truth_rot == "pnp":                          # the run's PnP rotation and height (after PnP refine), as refiner_diagnose's truth
        from geoloc.refine import stage
        sp = stage.start_pose(r, float(r.alt), "final", prefix="sig_")
        if sp is None or sp["rot_src"] == "meta":
            return [{**base, "status": "skip_no_pnp"}], {}
        R_cw, agl = sp["R_cw"], float(sp["h"])
    sigma = float(r.sigma_m)
    C_t = truth_pose(float(e_t[0]), float(n_t[0]), agl)
    dx, dy, dpsi, dh = start_offset(r.filename)
    R_s = rot_z_deg(dpsi) @ R_cw
    C_s = np.array([C_t[0] + dx * sigma, C_t[1] + dy * sigma, C_t[2] * (1 + dh)])
    pt = inp.patch(R_s, C_s[0], C_s[1], C_s[2], sigma, K, dist, K_new, w, h)
    if pt is None:
        return [{**base, "status": "skip_reference"}], {}
    ctr = np.array([pt["centre"][0], pt["centre"][1], 0.0])
    pv = prior_view(pt["img"], pt["valid"], pt["gsd"], R_s, C_s - ctr, K_new, w, h, 0.0)
    if pv is None or not pv["valid"].any():
        return [{**base, "status": "skip_reference"}], {}
    anchors, apx, aok = lift_anchors(np.random.default_rng(0), pv, pt["gsd"], pt["img"].shape[0], n_anchors, erode, 0.0)
    ref = np.where(pv["valid"], pv["ref"], 0.0).astype(np.float32)
    sync = torch.cuda.synchronize if srcs.dev.startswith("cuda") else (lambda: None)
    sync()
    t0 = time.perf_counter()
    srcs.prepare(fr, ref, pv["valid"])
    sync()
    t_feat = (time.perf_counter() - t0) * 1e3
    R, t = grid_poses(R_cw, C_t - ctr, sigma)
    Rs = R_s.T
    ts = -Rs @ (C_s - ctr)
    recs, land = [], {}
    for name in names:
        sync()
        t1 = time.perf_counter()
        costs, c0 = landscape(srcs.extract(name), anchors, apx, aok, K_new, R, t, Rs, ts, scfg)
        sync()
        L4 = costs.reshape(len(YAW), len(DH), len(XY), len(XY))
        m = metrics(L4, c0, (dx, dy))
        land[name] = np.min(L4.reshape(-1, len(XY), len(XY)), axis=0)
        recs.append({**base, "source": name, "status": "ok" if m.pop("ok") else "all_inf", **m, "start_dx": dx, "start_dy": dy,
                     "start_dyaw": dpsi, "start_dh": dh, "n_anchors_ok": int(aok.sum()), "t_feat_ms": t_feat,
                     "t_grid_ms": (time.perf_counter() - t1) * 1e3})
    return recs, land


# ---------------------------------------------------------------- report and plots

def band_of(alt: float) -> str:
    return next(b for b, lo, hi in BANDS if lo <= alt < hi)


def table(m: pd.DataFrame) -> pd.DataFrame:
    """Per source and band: n, % grid minimum within 0.5 / 1 sigma, median basin, % descent ok, median contrast, ms."""
    m = m[m.status == "ok"].copy()
    m["band"] = m.alt.map(band_of)
    rows = []
    for (src, band), g in list(m.groupby(["source", "band"])) + [((s, "all"), g) for s, g in m.groupby("source")]:
        rows.append({"source": src, "band": band, "n": len(g), "min_in_0.5s_%": 100 * (g.d_min_sigma <= 0.5).mean(),
                     "min_in_1s_%": 100 * (g.d_min_sigma <= 1.0).mean(), "basin_sigma_med": g.basin_sigma.median(),
                     "descent_ok_%": 100 * g.descent_ok.mean(), "truth_cheaper_%": 100 * (g.contrast_rel > 0).mean(),
                     "contrast_rel_med_%": 100 * g.contrast_rel.median(), "contrast_z_med": g.contrast_z.median(),
                     "feat_ms_med": g.t_feat_ms.median(), "grid_ms_med": g.t_grid_ms.median()})
    return pd.DataFrame(rows).sort_values(["band", "min_in_1s_%"], ascending=[True, False])


def md_table(d: pd.DataFrame) -> str:
    cols = list(d.columns)
    f = lambda v: f"{v:.2f}" if isinstance(v, float) else str(v)   # noqa: E731
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] + ["| " + " | ".join(f(v) for v in r) + " |" for r in d.itertuples(index=False)])


def plot(path: Path, L: np.ndarray, title: str, start: tuple) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.6, 4))
    Lp = np.where(np.isfinite(L), L, np.nan)
    im = ax.imshow(Lp, origin="lower", extent=(XY[0] - .125, XY[-1] + .125, XY[0] - .125, XY[-1] + .125), cmap="viridis")
    iy, ix = np.unravel_index(np.nanargmin(Lp), Lp.shape)
    ax.plot(0, 0, "w+", ms=14, mew=2, label="truth")
    ax.plot(*start, "rx", ms=10, mew=2, label="start")
    ax.plot(XY[ix], XY[iy], "o", mfc="none", mec="orange", ms=12, mew=2, label="grid min")
    ax.set_xlabel("dE (sigma)")
    ax.set_ylabel("dN (sigma)")
    ax.set_title(title, fontsize=8)
    ax.legend(fontsize=6, loc="upper right")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_frames(truth: pd.DataFrame, name: str) -> list:
    """6 frames to plot (seeded): 3 at 600-1200 and 3 at 1200-2000 m when the run has frames there (high), else 6 spread over all frames
    (d1). Chosen by the frames' AGL, not by --name (the queue's --name d1_e92ce3 fell through to the bands and plotted nothing)."""
    rng = np.random.default_rng(1)
    if not ((truth.alt >= 600) & (truth.alt < 2000)).any():
        return list(rng.choice(truth.filename.to_numpy(), 6, replace=False))
    out = []
    for lo, hi in ((600, 1200), (1200, 2000)):
        f = truth[(truth.alt >= lo) & (truth.alt < hi)].filename.to_numpy()
        out += list(rng.choice(f, min(3, len(f)), replace=False))
    return out


def report(outs: list) -> str:
    parts = []
    for o in outs:
        m = pd.read_parquet(Path(o) / "metrics.parquet")
        parts.append(f"## {Path(o).name} ({m.filename.nunique()} frames)\n\n{md_table(table(m).round(2))}\n")
    return "\n".join(parts)


# ---------------------------------------------------------------- main

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", nargs="+", type=Path)
    ap.add_argument("--name")
    ap.add_argument("--run", type=Path)
    ap.add_argument("--truth", type=Path)
    ap.add_argument("--dataset", type=Path)
    ap.add_argument("--data-root", type=Path, default=Path("/home/soumya/INTER_IIT/interiit15.0"))
    ap.add_argument("--ckpt", default="/media/soumya/Windows-SSD/geoloc/refiner_runs/clean30/best.pt")
    ap.add_argument("--sources", default="all")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--truth-rot", choices=("meta", "pnp"), default="meta",
                    help="rotation and height of the TRUE pose: metadata attitude + AGL, or the run's PnP solve (needs the pose log)")
    a = ap.parse_args(argv)
    if a.report:
        txt = report(a.report)
        print(txt)
        return 0
    from refine_real_eval import Inputs

    from geoloc.refine import stage
    names = ALL if a.sources == "all" else a.sources.split(",")
    bad = sorted(set(names) - set(ALL))
    if bad:
        raise SystemExit(f"unknown sources {bad}; known: {ALL}")
    out = a.out or Path("/media/soumya/Windows-SSD/geoloc/refiner_runs/landscape") / a.name
    out.mkdir(parents=True, exist_ok=True)
    inp = Inputs(a.run, a.dataset, a.data_root)
    truth = pd.read_parquet(a.truth)
    truth = truth.dropna(subset=["lat_true", "lon_true", "sigma_m", "alt"]).reset_index(drop=True)
    if a.limit:
        truth = truth.head(a.limit)
    srcs = Sources(names, a.ckpt, a.data_root, a.device)
    _, _, scfg, n_anchors, erode, _ = stage.cached_model(a.ckpt, a.device)
    to_plot = set(plot_frames(truth, a.name))
    recs, lands = [], {}
    t0 = time.perf_counter()
    for i, (_, r) in enumerate(truth.iterrows()):
        rr, land = one_frame(inp, srcs, scfg, r, inp.rows[r.filename], n_anchors, erode, inp.map.epsg, names,
                             a.truth_rot)
        recs += rr
        if r.filename in to_plot:
            for name, L in land.items():
                lands[f"{name}|{r.filename}"] = L
                rec = next(x for x in rr if x.get("source") == name)
                plot(out / "plots" / name / f"{Path(r.filename).stem}.png", L,
                     f"{name} {r.filename[:8]} {r.alt:.0f} m: min {rec['d_min_sigma']:.2f} s, basin {rec['basin_sigma']:.2f} s, "
                     f"contrast {100 * rec['contrast_rel']:.1f} %", (rec["start_dx"], rec["start_dy"]))
        if (i + 1) % 25 == 0 or i + 1 == len(truth):
            print(f"[{i + 1}/{len(truth)}] {(time.perf_counter() - t0) / (i + 1):.2f} s/frame", flush=True)
            pd.DataFrame(recs).to_parquet(out / "metrics.parquet")
    m = pd.DataFrame(recs)
    m.to_parquet(out / "metrics.parquet")
    np.savez_compressed(out / "landscapes.npz", **lands)
    (out / "meta.yaml").write_text(yaml.safe_dump({"run": str(a.run), "truth": str(a.truth), "dataset": str(a.dataset), "ckpt": a.ckpt,
                                                   "sources": names, "frames": int(truth.shape[0]), "xy_sigma": XY.tolist(),
                                                   "yaw_deg": YAW.tolist(), "dh": DH.tolist(), "wall_min": (time.perf_counter() - t0) / 60}))
    txt = report([out])
    (out / "report.md").write_text(txt)
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
