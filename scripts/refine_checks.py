"""Sanity checks of the pose refiner (geoloc/refine: net, lm, prior_view). GPU work: run only when no bench run is active.

    PYTHONPATH=. python scripts/refine_checks.py jacobian                 # (a) residual / prior Jacobians vs finite differences (CPU, fp64)
    PYTHONPATH=. python scripts/refine_checks.py oracle [--device cuda]   # (b) identity features on a synthetic pair recover known offsets
    PYTHONPATH=. python scripts/refine_checks.py speed [--device cuda]    # (d) solver time for 225 hypotheses, network time, Jetson estimate
    PYTHONPATH=. python scripts/refine_checks.py align [--n 16]           # (e) anchors at the TRUE pose on thermal vs prior-view PAN (montage)
    PYTHONPATH=. python scripts/refine_checks.py trainmem --config configs/refine/speed_clean1.yaml [--batches 8,16]   # training memory / step
    PYTHONPATH=. python scripts/refine_checks.py eval --config configs/refine/overfit100.yaml --overfit 100 --ckpt RUN/best.pt   # (c)

Every check prints its numbers and writes them as JSON to --out (default /media/soumya/Windows-SSD/geoloc/refiner_checks/<check>.json).

(a) A nadir-ish camera at 500 m over 200 ground anchors, 3 hypotheses x 2 examples, a smooth 8-channel feature map (sinusoids, periods
    >= 40 px), float64 on the CPU. Compared with central finite differences of the left update delta = (w, tau):
    - pixel Jacobian (lm.pixel_jacobian) vs differences of the projection (step 1e-6);
    - tilt and height prior residual Jacobians (lm.prior_terms' J) vs differences of their residuals (step 1e-6);
    - the full residual Jacobian J_f J_pix (J_f: central difference over +-1 level pixel, as the solver) vs differences of the sampled
      residual (grid_sample) with a small step (1e-6: the bilinear cell's slope) and with a step that moves the pixel about 1 px (the
      +-1 px difference the solver uses);
    - g and H from lm.visual_terms vs sum_j w_j J_j^T r_j / J_j^T J_j assembled directly from the per-anchor J.
    Reported: max and median relative errors (|a - b| / max(|b|, floor)).
(b) A synthetic textured ground (noise filtered at 2, 6, 16 px; 640 x 640 patch, GSD 0.8 x nadir GSD), the camera of the refine data
    (320 x 256, f 202.4 px) at 300 m, yaw 30, pitch 1.5, roll -1 deg. Query = the patch projected at the true pose
    (geometry.project_patch); reference = prior_view at the perturbed prior; anchors = lift_anchors (500). Oracle features: the image
    itself, Gaussian-blurred with sigma = stride and sampled every stride pixels per level (1 channel, not normalised), confidence 1. For
    each offset in OFFSETS: lm.refine from the single start and from the hypothesis grid; errors vs the truth (lm.pose_errors).
(d) Random L2-normalised 32-dim features at the frame size (320 x 256, 3 levels), 500 anchors, B = 1: lm.refine with M = 225 (grid,
    best 32 kept after level 2) and M = 1; CUDA-synchronised, 5 warm-up + 30 timed runs, median and p90 per level and total. Network:
    one forward of a query + reference pair (2 x 1 x 256 x 320), fp16 autocast, training-form blocks and re-parameterised.
    Jetson estimate: laptop time x the spec-sheet ratios RTX 4060 Laptop / Orin NX 16 GB: memory bandwidth 256 / 102.4 = 2.5; CUDA cores x
    max clock (3072 x 1.47-2.37 GHz) / (1024 x 0.918 GHz) = 4.8-7.7. A bound from specs, not a measurement.
(e) n val examples (refine data v1, fixed draws, no augmentation), spread over altitude (every len / n-th by alt). Per example: the
    geo-anchors projected at the TRUE pose into the prepared thermal frame (p*, visible ones); the homography H from their reference
    pixels (in the PAN warped into the PRIOR's view) to p* (least squares, all visible anchors; fit residual in px: the geometry is a
    plane, so it should be ~0); the PAN re-rendered at the true pose = the prior-view PAN warped by H; the shift between the thermal frame
    and that PAN at the true pose = phase correlation of gradient magnitudes (Hann window, both min-max normalised; the shift of the
    PAN relative to the thermal frame, px). Montage (montage_align.png): per example thermal with 40 anchors at p* | prior-view PAN with
    the same anchors at their reference pixels | PAN at the true pose with p*; same colour = same anchor.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
OUT = Path("/media/soumya/Windows-SSD/geoloc/refiner_checks")
CAM_K = np.array([[202.4, 0.0, 159.5], [0.0, 202.4, 127.5], [0.0, 0.0, 1.0]])
W, H = 320, 256
OFFSETS = [  # (dx sigma, dy sigma, dyaw deg, dpitch deg, droll deg, height scale)
    (0.5, 0.0, 0.0, 0.0, 0.0, 1.0), (1.0, 1.0, 0.0, 0.0, 0.0, 1.0), (2.0, 0.0, 0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 4.0, 0.0, 0.0, 1.0),
    (0.0, 0.0, 8.0, 0.0, 0.0, 1.0), (1.0, -1.0, 6.0, 0.0, 0.0, 1.0), (2.0, 2.0, 8.0, 0.0, 0.0, 1.0), (0.7, 0.3, 2.0, 1.0, -1.0, 1.03),
    (3.0, 0.0, 0.0, 0.0, 0.0, 1.0), (5.0, 0.0, 0.0, 0.0, 0.0, 1.0)]


def rel(a, b, floor):
    return (a - b).abs() / b.abs().clamp(min=floor)


def write(name: str, res: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    print("written", out / f"{name}.json")


# ---------------------------------------------------------------- (a)

def check_jacobian(out: Path) -> dict:
    import torch

    from geoloc.refine import geometry as G
    from geoloc.refine import lm
    torch.manual_seed(0)
    dt = torch.float64
    B, M, N, C = 2, 3, 200, 8
    K = torch.tensor(CAM_K, dtype=dt).expand(B, 3, 3).clone()
    R_cw = torch.stack([torch.tensor(G.rotation(30.0 + 40 * b, 2.0, -1.5, 0.5), dtype=dt) for b in range(B)])
    C0 = torch.tensor([[5.0, -8.0, 500.0], [-20.0, 10.0, 480.0]], dtype=dt)
    cfg = lm.SolverConfig(grid_xy_sigma=(0.0, 1.0), grid_yaw_deg=(0.0, 3.0))
    Rh, th = lm.hypothesis_grid(R_cw, C0, torch.tensor([10.0, 10.0], dtype=dt), cfg)
    Rh, th = Rh[:, :M], th[:, :M]
    rays = torch.tensor(np.c_[np.random.default_rng(0).uniform(20, W - 20, N), np.random.default_rng(1).uniform(20, H - 20, N)], dtype=dt)
    ray = torch.stack([(rays[:, 0] - CAM_K[0, 2]) / CAM_K[0, 0], (rays[:, 1] - CAM_K[1, 2]) / CAM_K[1, 1], torch.ones(N, dtype=dt)], -1)
    d = (R_cw[:, None] @ ray[None, :, :, None])[..., 0]
    anchors = C0[:, None] + d * ((0.0 - C0[:, None, 2:3]) / d[..., 2:3])          # ground points of the first pose's rays
    mask = torch.ones(B, N, dtype=torch.bool)
    v, u = torch.meshgrid(torch.arange(H, dtype=dt), torch.arange(W, dtype=dt), indexing="ij")
    g = torch.Generator().manual_seed(0)
    per = 40 + 60 * torch.rand(C, 2, generator=g, dtype=dt)
    ph = 2 * math.pi * torch.rand(C, generator=g, dtype=dt)
    Fq = torch.stack([torch.sin(2 * math.pi * (u / per[c, 0] + v / per[c, 1]) + ph[c]) for c in range(C)])[None].expand(B, C, H, W).contiguous()
    Cq = torch.ones(B, 1, H, W, dtype=dt)
    f_r = torch.randn(B, N, C, generator=g, dtype=dt) * 0.3
    c_r = torch.ones(B, N, dtype=dt)

    def apply(R, t, k, h):
        dl = torch.zeros(B, M, 6, dtype=dt)
        dl[..., k] = h
        dR = lm.so3_exp(dl[..., :3])
        return dR @ R, (dR @ t[..., None])[..., 0] + dl[..., 3:]

    def pix(R, t):
        Xc = (R[:, :, None] @ anchors[:, None, :, :, None])[..., 0] + t[:, :, None]
        return lm.project(K, Xc)[0], Xc

    p0, Xc0 = pix(Rh, th)
    Jp = lm.pixel_jacobian(K, Xc0)
    fd = torch.stack([(pix(*apply(Rh, th, k, 1e-6))[0] - pix(*apply(Rh, th, k, -1e-6))[0]) / 2e-6 for k in range(6)], -1)
    res = {"pixel_jacobian": {"max_rel": float(rel(Jp, fd, 1e-3).max()), "median_rel": float(rel(Jp, fd, 1e-3).median()),
                              "max_abs_px": float((Jp - fd).abs().max()), "n": int(Jp.numel())}}

    pri = {"R_meta": torch.stack([torch.tensor(G.rotation(31.0, 1.0, -0.5, 0.5), dtype=dt).T] * B), "h": torch.tensor([505.0, 470.0], dtype=dt)}
    for name in ("tilt", "height"):
        c2 = lm.SolverConfig(tilt=lm.PriorConfig(enabled=name == "tilt", sigma=1.0, weight=1.0, gate=1e6),
                             height=lm.PriorConfig(enabled=name == "height", sigma=0.03, weight=1.0, gate=1e6))

        def resid(R, t):
            if name == "tilt":
                return (-R[..., :, 2] + pri["R_meta"][:, None, :, 2]) / math.radians(1.0)
            h = pri["h"].reshape(-1, 1)
            return ((lm.camera_centre(R, t)[..., 2] - h) / (0.03 * h))[..., None]

        fdp = torch.stack([(resid(*apply(Rh, th, k, 1e-6)) - resid(*apply(Rh, th, k, -1e-6))) / 2e-6 for k in range(6)], -1)
        r0 = resid(Rh, th)
        pt = lm.prior_terms(Rh, th, pri, c2)                                    # gate 1e6: w = weight, so H = J^T J, g = J^T r
        Hf, gf = fdp.transpose(-1, -2) @ fdp, (fdp.transpose(-1, -2) @ r0[..., None])[..., 0]
        res[f"{name}_prior"] = {"H_max_rel": float(rel(pt["H"], Hf, 1e-3 * Hf.abs().max()).max()),
                                "g_max_rel": float(rel(pt["g"], gf, 1e-3 * gf.abs().max()).max())}

    def resid_vis(R, t):
        p, Xc = pix(R, t)
        s = lm.sample(Fq, p, grads=False)[..., 0, :]
        return s - f_r[:, None]

    s5 = lm.sample(Fq, p0, grads=True)
    Jf = torch.stack([(s5[..., 1, :] - s5[..., 2, :]) * 0.5, (s5[..., 3, :] - s5[..., 4, :]) * 0.5], -1)
    J = Jf @ Jp                                                                  # (B, M, N, C, 6)
    for label, hr, ht in (("small_step", 1e-6, 1e-6), ("about_1px_step", None, None)):
        if hr is None:
            # steps that move the pixels by about 1 px: rotation 1 / f rad, translation Z / f m
            hr = 1.0 / CAM_K[0, 0]
            ht = float(Xc0[..., 2].median()) / CAM_K[0, 0]
        fdv = torch.stack([(resid_vis(*apply(Rh, th, k, hh)) - resid_vis(*apply(Rh, th, k, -hh))) / (2 * hh)
                           for k, hh in zip(range(6), [hr] * 3 + [ht] * 3)], -1)
        e = rel(J, fdv, 1e-2 * fdv.abs().max())
        res[f"residual_jacobian_{label}"] = {"max_rel": float(e.max()), "median_rel": float(e.median()),
                                            "p95_rel": float(torch.quantile(e.flatten(), 0.95)), "n": int(e.numel())}
    vt = lm.visual_terms((Fq, Cq), 0, (f_r, c_r), anchors, mask, K, Rh, th, cfg)
    r = s5[..., 0, :] - f_r[:, None]
    e2 = (r * r).sum(-1)
    _, drho = lm.barron(e2, 0, cfg.robust_c)
    w = vt["valid"].to(dt) * drho
    Hd = torch.einsum("bmn,bmnci,bmncj->bmij", w, J, J)
    gd = torch.einsum("bmn,bmnci,bmnc->bmi", w, J, r)
    res["assembly"] = {"H_max_rel": float(rel(vt["H"], Hd, 1e-9 * Hd.abs().max()).max()),
                       "g_max_rel": float(rel(vt["g"], gd, 1e-9 * gd.abs().max()).max()), "visible": float(vt["visible"].mean())}
    write("jacobian", res, out)
    return res


# ---------------------------------------------------------------- (b)

def texture(size: int, seed: int = 0) -> np.ndarray:
    import cv2
    rng = np.random.default_rng(seed)
    t = sum(w * cv2.GaussianBlur(rng.normal(0, 1, (size, size)).astype(np.float32), (0, 0), s) for s, w in ((2, 0.6), (6, 1.0), (16, 1.6)))
    t = (t - t.min()) / (t.max() - t.min())
    return (0.05 + 0.9 * t).astype(np.float32)


def oracle_levels(img: np.ndarray, device) -> list:
    import cv2
    import torch
    out = []
    for lvl in range(3):
        s = 2 ** lvl
        b = cv2.GaussianBlur(img, (0, 0), float(s)) if s > 1 else img
        f = torch.as_tensor(np.ascontiguousarray(b[::s, ::s]), device=device)[None, None]
        out.append((f, torch.ones_like(f)))
    return out


def check_oracle(out: Path, device: str) -> dict:
    import torch

    from geoloc.refine import geometry as G
    from geoloc.refine import lm
    from geoloc.refine.convert import sigma_m
    from geoloc.refine.prior_view import lift_anchors, prior_view
    alt, f = 300.0, float(CAM_K[0, 0])
    sigma = sigma_m(alt, f)
    gsd = max(0.56, 0.8 * alt / f)
    S = 640
    patch = texture(S)
    valid = np.ones_like(patch, bool)
    R_t = G.rotation(30.0, 1.5, -1.0, 0.0)
    C_t = np.array([0.0, 0.0, alt])
    rays = G.pinhole_rays(CAM_K, W, H)
    q, qv = G.project_patch(patch, gsd, R_t, C_t, rays)
    cfg = lm.SolverConfig()
    dev = torch.device(device)
    lv_q = oracle_levels(q.astype(np.float32), dev)
    t = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=dev)[None]          # noqa: E731
    Rt, tt = lm.world_to_camera(t(R_t), t(C_t))
    rows = []
    for k, (dx, dy, dyaw, dp, dr, hs) in enumerate(OFFSETS):
        R0 = G.rotation(30.0 + dyaw, 1.5 + dp, -1.0 + dr, 0.0)
        C0 = np.array([dx * sigma, dy * sigma, alt * hs])
        pv = prior_view(patch, valid, gsd, R0, C0, CAM_K, W, H)
        anchors, apx, aok = lift_anchors(np.random.default_rng(k), pv, gsd, S, 500, 2)
        ref = lm.reference_terms(oracle_levels(pv["ref"], dev), t(apx))
        args = (lv_q, ref, t(anchors), torch.as_tensor(aok, device=dev)[None], t(CAM_K))
        Rs, ts = lm.world_to_camera(t(R0), t(C0))
        row = {"offset": {"dx_sigma": dx, "dy_sigma": dy, "dyaw": dyaw, "dpitch": dp, "droll": dr, "h_scale": hs},
               "init": {k2: float(v) for k2, v in lm.pose_errors(Rs, ts, Rt, tt, t(sigma)).items()}}
        one = lm.refine(*args, Rs[:, None], ts[:, None], cfg, lm.damping_init(cfg).to(dev))
        row["single"] = {k2: float(v) for k2, v in lm.pose_errors(one["R"], one["t"], Rt, tt, t(sigma)).items()}
        Rg, tg = lm.hypothesis_grid(t(R0), t(C0), t(sigma), cfg)
        gr = lm.refine(*args, Rg, tg, cfg, lm.damping_init(cfg).to(dev))
        row["grid"] = {k2: float(v) for k2, v in lm.pose_errors(gr["R"], gr["t"], Rt, tt, t(sigma)).items()}
        rows.append(row)
        print(f"offset {row['offset']}: init {row['init']['pos_m']:.2f} m / {row['init']['rot_deg']:.2f} deg -> single "
              f"{row['single']['pos_m']:.3f} m / {row['single']['rot_deg']:.3f} deg; grid {row['grid']['pos_m']:.3f} m / "
              f"{row['grid']['rot_deg']:.3f} deg", flush=True)
    res = {"alt_m": alt, "sigma_m": sigma, "gsd_m": gsd, "nadir_gsd_m": alt / f, "query_valid": float(qv.mean()), "rows": rows,
           "solver": {"iters": cfg.iters, "keep": cfg.keep, "robust_c": cfg.robust_c, "damping_lambda": 10 ** cfg.damping_init_log10}}
    write("oracle", res, out)
    return res


# ---------------------------------------------------------------- (d)

def check_speed(out: Path, device: str) -> dict:
    import torch
    import torch.nn.functional as F

    from geoloc.refine import geometry as G
    from geoloc.refine import lm
    from geoloc.refine.net import RefineNet, reparameterize
    dev = torch.device(device)
    torch.manual_seed(0)
    B, N = 1, 500
    lv = []
    for lvl in range(3):
        s = 2 ** lvl
        lv.append((F.normalize(torch.randn(B, 32, H // s, W // s, device=dev), dim=1), torch.rand(B, 1, H // s, W // s, device=dev)))
    ref = [(F.normalize(torch.randn(B, N, 32, device=dev), dim=-1), torch.rand(B, N, device=dev)) for _ in range(3)]
    alt = 500.0
    R_cw = torch.tensor(G.rotation(30.0, 1.0, -1.0, 0.0), dtype=torch.float32, device=dev)[None]
    C0 = torch.tensor([[0.0, 0.0, alt]], device=dev)
    xy = torch.rand(N, 2, device=dev) * torch.tensor([W - 20.0, H - 20.0], device=dev) + 10
    ray = torch.stack([(xy[:, 0] - CAM_K[0, 2]) / CAM_K[0, 0], (xy[:, 1] - CAM_K[1, 2]) / CAM_K[1, 1], torch.ones(N, device=dev)], -1)
    d = (R_cw[:, None] @ ray[None, :, :, None])[..., 0]
    anchors = C0[:, None] + d * ((0.0 - C0[:, None, 2:3]) / d[..., 2:3])
    mask = torch.ones(B, N, dtype=torch.bool, device=dev)
    K = torch.tensor(CAM_K, dtype=torch.float32, device=dev)[None]
    cfg = lm.SolverConfig()
    damping = lm.damping_init(cfg).to(dev)
    sync = (lambda: torch.cuda.synchronize()) if dev.type == "cuda" else (lambda: None)     # noqa: E731
    res = {"device": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu", "torch": torch.__version__, "N": N, "frame": [W, H]}
    for M_name in ("grid", "single"):
        if M_name == "grid":
            R, t = lm.hypothesis_grid(R_cw, C0, torch.tensor([10.0], device=dev), cfg)
        else:
            R, t = lm.world_to_camera(R_cw, C0)
            R, t = R[:, None], t[:, None]
        times = {"level2": [], "level1": [], "level0": [], "final_cost": [], "total": []}
        for it in range(35):
            stamps = []
            sync()
            t0 = time.perf_counter()

            def timer(name, stamps=stamps):
                sync()
                stamps.append((name, time.perf_counter()))

            lm.refine(lv, ref, anchors, mask, K, R, t, cfg, damping, None, timer=timer)
            sync()
            if it >= 5:
                prev = t0
                for name, ts in stamps:
                    times[name].append(1e3 * (ts - prev))
                    prev = ts
                times["total"].append(1e3 * (time.perf_counter() - t0))
        res[M_name] = {"M": int(R.shape[1]), **{k: {"median_ms": float(np.median(v)), "p90_ms": float(np.percentile(v, 90))}
                                                 for k, v in times.items()}}
    net = RefineNet().to(dev).eval()
    x = torch.rand(2, 1, H, W, device=dev)
    for label, m in (("net_training_form", net), ("net_reparameterized", reparameterize(net))):
        ts = []
        with torch.no_grad():
            for it in range(35):
                sync()
                t0 = time.perf_counter()
                with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                    m(x)
                sync()
                if it >= 5:
                    ts.append(1e3 * (time.perf_counter() - t0))
        res[label] = {"pair_median_ms": float(np.median(ts)), "pair_p90_ms": float(np.percentile(ts, 90))}
    tot = res["grid"]["total"]["median_ms"] + res["net_reparameterized"]["pair_median_ms"]
    res["jetson_estimate"] = {"basis": "laptop median x spec ratios (bandwidth 2.5; cores x clock 4.8-7.7); not measured",
                              "laptop_total_ms": tot, "orin_nx_ms_range": [2.5 * tot, 7.7 * tot]}
    write("speed", res, out)
    return res


# ---------------------------------------------------------------- (e)

def check_align(out: Path, n: int, root: str) -> dict:
    import cv2

    from geoloc.refine.prior_view import PriorViewDataset, PriorViewSettings
    ds = PriorViewDataset(root, split="val", settings=PriorViewSettings(fixed_epoch=0), augment=False, seed=0)
    order = ds.examples.sort_values("alt_m").index.to_numpy()
    pick = order[np.linspace(0, len(order) - 1, n).round().astype(int)]
    rows, tiles = [], []
    for i in pick:
        x = ds[int(i)]
        th = x["thermal"][0].numpy()
        ref = x["ref"][0].numpy()
        Kn = x["K_new"].double().numpy()
        R, C = x["R_true"].double().numpy(), x["C_true"].double().numpy()
        A, apx, ok = x["anchors"].double().numpy(), x["anchors_px"].double().numpy(), x["anchors_ok"].numpy()
        h, w = th.shape
        Xc = (A - C) @ R
        ps = np.c_[Xc[:, 0] / Xc[:, 2] * Kn[0, 0] + Kn[0, 2], Xc[:, 1] / Xc[:, 2] * Kn[1, 1] + Kn[1, 2]]
        vis = ok & (Xc[:, 2] > 0) & (ps[:, 0] >= 0) & (ps[:, 0] <= w - 1) & (ps[:, 1] >= 0) & (ps[:, 1] <= h - 1)
        Hm, _ = cv2.findHomography(apx[vis], ps[vis], 0)
        fit = np.linalg.norm(cv2.perspectiveTransform(apx[vis][:, None], Hm)[:, 0] - ps[vis], axis=1)
        pan_t = cv2.warpPerspective(ref, Hm, (w, h), flags=cv2.INTER_LINEAR)
        val_t = cv2.warpPerspective(x["ref_valid"][0].numpy().astype(np.float32), Hm, (w, h), flags=cv2.INTER_LINEAR) > 0.999
        gm = lambda a: cv2.magnitude(cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(a, cv2.CV_32F, 0, 1, ksize=3))   # noqa: E731
        ga, gb = gm(th.astype(np.float32)), gm(pan_t.astype(np.float32))
        nz = lambda a: (a - a[val_t].min()) / max(float(a[val_t].max() - a[val_t].min()), 1e-6) * val_t   # noqa: E731
        win = cv2.createHanningWindow((w, h), cv2.CV_32F)
        (sx, sy), resp = cv2.phaseCorrelate(nz(ga).astype(np.float32), nz(gb).astype(np.float32), win)
        d = x["init_draws"]
        rows.append({"key": x["key"], "alt_m": float(x["alt"]), "sigma_m": float(x["sigma"]), "gsd_m": float(x["gsd"]),
                     "matched": bool(d["matched"]), "init_r_sigma": float(d["r_sigma"]), "init_dyaw": float(d["dyaw"]),
                     "visible_anchors": int(vis.sum()), "h_fit_median_px": float(np.median(fit)), "h_fit_max_px": float(fit.max()),
                     "shift_dx_px": float(sx), "shift_dy_px": float(sy), "shift_px": float(np.hypot(sx, sy)), "phasecorr_response": float(resp),
                     "valid_true_view": float(val_t.mean())})
        sel = np.flatnonzero(vis)[np.linspace(0, vis.sum() - 1, min(40, int(vis.sum()))).round().astype(int)]
        cols = [tuple(int(c) for c in cv2.cvtColor(np.uint8([[[int(180 * k / len(sel)), 255, 255]]]), cv2.COLOR_HSV2BGR)[0, 0]) for k in range(len(sel))]
        u8 = lambda a: cv2.cvtColor(np.clip(a * 255, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)    # noqa: E731
        p1, p2, p3 = u8(th), u8(ref), u8(pan_t)
        for k, j in enumerate(sel):
            for img, pt in ((p1, ps[j]), (p2, apx[j]), (p3, ps[j])):
                c = (int(round(pt[0])), int(round(pt[1])))
                cv2.circle(img, c, 4, cols[k], 1, cv2.LINE_AA)
                cv2.drawMarker(img, c, cols[k], cv2.MARKER_CROSS, 5, 1)
        r = rows[-1]
        cv2.putText(p1, f"{r['alt_m']:.0f} m  {'matched' if r['matched'] else 'wide'} {r['init_r_sigma']:.1f}s {r['init_dyaw']:+.1f}d",
                    (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(p2, "PAN, prior view", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(p3, f"PAN at true pose  shift {r['shift_px']:.2f}px", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA)
        sep = np.full((h, 4, 3), 255, np.uint8)
        tiles.append(np.hstack([p1, sep, p2, sep, p3]))
    half = (len(tiles) + 1) // 2
    blank = np.zeros_like(tiles[0])
    colA = np.vstack([np.vstack([t, np.full((6, t.shape[1], 3), 255, np.uint8)]) for t in tiles[:half]])
    colB = np.vstack([np.vstack([t, np.full((6, t.shape[1], 3), 255, np.uint8)]) for t in (tiles[half:] + [blank] * (2 * half - len(tiles)))])
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "montage_align.png"), np.hstack([colA, np.full((colA.shape[0], 12, 3), 255, np.uint8), colB]))
    sh = np.array([r["shift_px"] for r in rows])
    res = {"n": len(rows), "h_fit_median_px_max": float(max(r["h_fit_median_px"] for r in rows)),
           "h_fit_max_px": float(max(r["h_fit_max_px"] for r in rows)), "shift_px_median": float(np.median(sh)),
           "shift_px_p90": float(np.percentile(sh, 90)), "shift_px_max": float(sh.max()),
           "shift_dx_median": float(np.median([r["shift_dx_px"] for r in rows])), "shift_dy_median": float(np.median([r["shift_dy_px"] for r in rows])),
           "montage": str(out / "montage_align.png"), "rows": rows}
    write("align", res, out)
    return res


# ---------------------------------------------------------------- (c) evaluation of a checkpoint

def check_eval(out: Path, device: str, config: str, ckpt: str, overfit: int | None, max_batches: int | None) -> dict:
    import torch

    from geoloc.refine import lm
    from geoloc.refine.train import Refiner, evaluate, load_config, make_loaders
    cfg = load_config(config)
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    model = Refiner(cfg.get("net"), bool(cfg["train"].get("learn_damping", True))).to(device)
    model.load_state_dict(ck["model"])
    _, _, _, vl = make_loaders(cfg, overfit)
    summ, rows = evaluate(model, vl, lm.SolverConfig.from_dict(cfg.get("solver")), device, bool(cfg["train"].get("amp", True)),
                          grid=True, max_batches=max_batches)
    res = {"ckpt": ckpt, "epoch": ck.get("epoch"), "step": ck.get("step"), "overfit": overfit, "summary": summ,
           "by_mix": {}}
    for m in (0.0, 1.0):
        from geoloc.refine.train import summarise
        res["by_mix"]["matched" if m else "wide"] = summarise([r for r in rows if r["matched"] == m])
    write(f"eval_{Path(ckpt).parent.name}_{Path(ckpt).stem}", res, out)
    return res


def check_trainmem(out: Path, device: str, config: str, batches: list, steps: int) -> dict:
    """Training memory and step time per batch size: `steps` real training steps (forward, unrolled solver, loss, backward, Adam, AMP)
    on batches of the config's train set, loaded before timing (so the time excludes data loading). Peak = torch.cuda.max_memory_allocated
    over the steps; total = the GPU's memory; an out-of-memory error is recorded as fits false."""
    import torch
    from geoloc.refine import lm
    from geoloc.refine.train import Refiner, load_config, make_loaders, to_device, train_step
    cfg = load_config(config)
    scfg = lm.SolverConfig.from_dict(cfg.get("solver"))
    amp = bool(cfg["train"].get("amp", True))
    res = {"config": config, "steps": steps, "gpu": torch.cuda.get_device_name(0),
           "gpu_total_gb": torch.cuda.get_device_properties(0).total_memory / 1e9, "by_batch": {}}
    for bs in batches:
        c = json.loads(json.dumps(cfg))
        c["train"]["batch_size"] = bs
        c["data"]["workers"] = 2
        _, _, tl, _ = make_loaders(c, None)
        it = iter(tl)
        data = [next(it) for _ in range(steps + 2)]
        del it, tl
        model = Refiner(c.get("net"), True, lm.damping_init(scfg)).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=1e-4)
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        times, r = [], {"fits": True}
        try:
            for k, batch in enumerate(data):
                b = to_device(batch, device)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                loss = train_step(model, b, scfg, amp)["loss"]["total"]
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                torch.cuda.synchronize()
                if k >= 2:                                                  # 2 warm-up steps
                    times.append(time.perf_counter() - t0)
        except torch.OutOfMemoryError as e:
            r = {"fits": False, "error": str(e).splitlines()[0]}
        r.update({"peak_gb": torch.cuda.max_memory_allocated() / 1e9, "peak_reserved_gb": torch.cuda.max_memory_reserved() / 1e9})
        if times:
            r.update({"step_s_median": float(np.median(times)), "examples_per_s_gpu": bs / float(np.median(times))})
        res["by_batch"][str(bs)] = r
        print(bs, json.dumps(r), flush=True)
        del model, opt, data
        torch.cuda.empty_cache()
    write("trainmem", res, out)
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("check", choices=["jacobian", "oracle", "speed", "align", "trainmem", "eval"])
    ap.add_argument("--batches", default="8,16", help="trainmem: batch sizes")
    ap.add_argument("--steps", type=int, default=20, help="trainmem: timed steps per batch size")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--root", default="/media/soumya/Windows-SSD/geoloc/refine_data/v1")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--config")
    ap.add_argument("--ckpt")
    ap.add_argument("--overfit", type=int)
    ap.add_argument("--max-batches", type=int)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if a.check == "jacobian":
        check_jacobian(out)
    elif a.check == "oracle":
        check_oracle(out, a.device)
    elif a.check == "speed":
        check_speed(out, a.device)
    elif a.check == "align":
        check_align(out, a.n, a.root)
    elif a.check == "trainmem":
        check_trainmem(out, a.device, a.config, [int(x) for x in a.batches.split(",")], a.steps)
    else:
        check_eval(out, a.device, a.config, a.ckpt, a.overfit, a.max_batches)
    return 0


if __name__ == "__main__":
    sys.exit(main())
