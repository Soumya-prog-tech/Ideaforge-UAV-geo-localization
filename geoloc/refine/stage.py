"""The pose refiner as a pipeline stage after the precision chain (verify.refiner; absent = off), and the pieces it shares with the offline
evaluation (scripts/analysis/refine_real_eval.py, scripts/analysis/refiner_select_eval.py).

    verify:
      refiner: {ckpt: /path/best.pt, max_agl_m: 600, cap_sigma: 3.0, selector: inliers, device: cuda}

On a frame whose metadata AGL is below max_agl_m and whose chain logged a pose (v_prec_ref_rv_*, v_prec_ref_h):
1. Start pose = the chain's final position (v_prec_final) with the rotation and height of its refined first solve (start_pose, "final").
2. Frame = the verify stage's fine frame (prepare_frame min-max + CLAHE: the refiner's training normalisation), back at the camera size
   when it was decoded smaller; camera = the prepared frame's ideal pinhole K_new (no distortion).
3. Reference = the serve map patch around the start footprint (reference_patch: 640 x 640, the converter's GSD rule, verify contrast).
4. Refine = the checkpoint's hypothesis grid (+-2 sigma x +-8 deg) and LM solver; fall back to the start when the final cost is above the
   start's or the move is above cap_sigma x sigma (decide).
5. Selector (selector inliers): the kept check's view matched again (XoFTR + MAGSAC++, the chain's pass function, at the verify GSD) once
   centred on the chain position and once on the refined position, everything else of the candidate fixed; the refined position is kept
   only when its check verifies with more inliers than the chain position's (ties keep the chain), as verify.recentre's keep_better.
   selector none: keep every refined position (no re-check).
Why only below max_agl_m: on the synthetic test (clean30 best.pt, epoch 10; docs in scripts/refine_eval.py), the refiner made a start
from a matched (P'-like) error worse on 6.2 % of 100-600 m examples (grid) but on 16.5-17.4 % in every band above 600 m.
Signals (logging only; the gates do not read them): v_rf_*.
"""

import time
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

DEFAULTS = {"ckpt": None, "max_agl_m": 600.0, "cap_sigma": 3.0, "selector": "inliers", "device": "cuda",
            "start_rot": "chain", "tilt_prior_deg": None}
SELECTORS = ("inliers", "none")
START_ROTS = ("chain", "meta")   # chain: the PnP rotation / height after PnP refine (v_prec_ref_*); meta: the PnP prior attitude (v_pnp_r0_rv,
                                # the metadata incl. boresight) at the metadata AGL. tilt_prior_deg: None = pitch / roll free in LM; a number
                                # = the solver's tilt prior toward the START rotation with that sigma (deg), yaw stays free (experiments only)
STATUSES = ("refined", "cost_worse", "move_cap", "failed", "no_reference", "no_pose")
NAN = float("nan")


def settings(vcfg: dict) -> dict | None:
    """verify.refiner merged over DEFAULTS; None when absent (off)."""
    rc = (vcfg or {}).get("refiner")
    if not rc:
        return None
    s = {**DEFAULTS, **rc}
    if not s["ckpt"]:
        raise ValueError("verify.refiner needs ckpt (the refiner checkpoint, e.g. refiner_runs/clean30/best.pt)")
    if s["selector"] not in SELECTORS:
        raise ValueError(f"verify.refiner.selector must be one of {SELECTORS}, got {s['selector']!r}")
    if s["start_rot"] not in START_ROTS:
        raise ValueError(f"verify.refiner.start_rot must be one of {START_ROTS}, got {s['start_rot']!r}")
    if s["tilt_prior_deg"] is not None and not float(s["tilt_prior_deg"]) > 0:
        raise ValueError("verify.refiner.tilt_prior_deg must be a positive number of degrees or null")
    return s


def active(vcfg: dict, agl: float) -> bool:
    s = settings(vcfg)
    return s is not None and float(agl) < float(s["max_agl_m"])


# ---------------------------------------------------------------- start pose

def meta_rotation(sp: dict, chain_sig: dict, agl: float) -> dict | None:
    """The start pose sp with the PnP prior attitude (v_pnp_r0_rv: the metadata incl. boresight) and the metadata AGL instead of the
    chain's PnP rotation / height; None when the prior attitude was not logged."""
    v = [chain_sig.get(f"v_pnp_r0_rv_{c}", NAN) for c in "xyz"]
    if not _fin(*v):
        return None
    R_wc = Rotation.from_rotvec(np.array(v, float)).as_matrix()
    return {**sp, "R_cw": R_wc.T, "h": float(agl), "rot_src": "meta", "h_src": "agl"}


def _fin(*v) -> bool:
    return all(v_ is not None and np.isfinite(float(v_)) for v_ in v)


def start_pose(r, agl: float, start: str = "final", prefix: str = "sig_") -> dict | None:
    """Start pose from a run's pose log: r is a per_image row (prefix "sig_") or the chain's signals dict (prefix ""). Returns
    {e, n, h, R_cw (camera -> world ENU), pos_src, rot_src, h_src}, None without a position or a rotation.
      final  position v_prec_final (else v_prec_ref, else E_ans / N_ans of a per_image row); rotation and height v_prec_ref_rv / _h
             (else v_pnp_rv / v_pnp_h_m; height else the metadata agl).
      first  position v_prec_raw (else v_pnp); rotation and height of the first PnP solve when accepted (v_pnp_ok 1), else the solve's
             prior attitude v_pnp_r0_rv and the metadata agl."""
    g = lambda k: r.get(k, NAN)                                                            # noqa: E731
    p = prefix
    if start == "final":
        pos = [("prec_final", p + "v_prec_final_"), ("prec_ref", p + "v_prec_ref_"), ("answer", None)]
        rots = [("prec_ref", p + "v_prec_ref_rv_"), ("pnp", p + "v_pnp_rv_")]
        hs = [("prec_ref", p + "v_prec_ref_h"), ("pnp", p + "v_pnp_h_m")]
    elif start == "first":
        pos = [("prec_raw", p + "v_prec_raw_"), ("pnp", p + "v_pnp_")]
        if _fin(g(p + "v_pnp_ok")) and float(g(p + "v_pnp_ok")) == 1.0:
            rots, hs = [("pnp", p + "v_pnp_rv_")], [("pnp", p + "v_pnp_h_m")]
        else:
            rots, hs = [("prior", p + "v_pnp_r0_rv_")], []
    else:
        raise ValueError(f"start must be first or final, got {start!r}")
    e = n = ps = None
    for src, pre in pos:
        ke, kn = ("E_ans", "N_ans") if pre is None else (pre + "e", pre + "n")
        if _fin(g(ke), g(kn)):
            e, n, ps = float(g(ke)), float(g(kn)), src
            break
    if e is None:
        return None
    rv = rs = None
    for src, pre in rots:
        v = [g(pre + c) for c in "xyz"]
        if _fin(*v):
            rv, rs = np.array(v, float), src
            break
    if rv is None:
        return None
    h, hsrc = float(agl), "agl"
    for src, k in hs:
        if _fin(g(k)):
            h, hsrc = float(g(k)), src
            break
    R_wc = Rotation.from_rotvec(rv).as_matrix()                                             # world -> camera (geoloc.verify.pnp.rotvec)
    return {"e": e, "n": n, "h": h, "R_cw": R_wc.T, "pos_src": ps, "rot_src": rs, "h_src": hsrc}


def heading_deg(R_cw: np.ndarray) -> float:
    """Heading of the image top (camera -y) in the world, degrees clockwise from grid north (lm.pose_errors' convention)."""
    top = -np.asarray(R_cw)[:, 1]
    return float(np.degrees(np.arctan2(top[0], top[1])))


# ---------------------------------------------------------------- reference patch and refiner

def reference_patch(prepared_map, contrast_cfg: dict, R_cw, e, n, h, sigma, K, dist, K_new, w, hgt, cc=None) -> dict | None:
    """The 640 x 640 north-up serve-map patch around the start pose's footprint, as geoloc.refine.convert cut training patches:
    {img float32 [0, 1], valid, gsd, centre (E, N), coarsened}; None when a border ray misses the ground or the window is empty.
    contrast_cfg: {"contrast", "clahe"} of the run's verify config (geoloc.verify.verify.contrast_enhance)."""
    from geoloc.refine import geometry as G
    from geoloc.refine.convert import ConvertConfig, patch_spec
    from geoloc.verify.verify import contrast_enhance
    cc = cc or ConvertConfig()
    rays = G.raw_border_rays({"K": K, "dist": dist, "width": w, "height": hgt})
    P, ok = G.ground_points(R_cw, (0.0, 0.0, h), rays, 0.0)
    if not ok.any():
        return None
    fp = P[ok] + [e, n]
    spec = patch_spec(fp, h, sigma, float(K_new[0, 0]), cc)
    gsd, S = spec["gsd_m"], cc.size
    ce, cn = spec["centre_e"], spec["centre_n"]
    half = S / 2.0 * gsd
    win = prepared_map.read((ce - half, cn - half, ce + half, cn + half), gsd, resampling="average")
    img = win.data[0]
    if img.shape != (S, S) or not win.valid.any():
        return None
    mp = contrast_enhance(img, win.valid, contrast_cfg).astype(np.float32) / 255.0
    return {"img": mp, "valid": win.valid, "gsd": gsd, "centre": (ce, cn), "coarsened": spec["coarsened"]}


def load_model(ckpt, device: str):
    """(model, config, SolverConfig, n_anchors, erode, epoch) of a training checkpoint (geoloc.refine.train.save)."""
    import torch

    from geoloc.refine import lm
    from geoloc.refine import train as T
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    cfg = ck["config"]
    scfg = lm.SolverConfig.from_dict(cfg.get("solver"))
    model = T.Refiner(cfg.get("net"), bool(cfg["train"].get("learn_damping", True)), lm.damping_init(scfg)).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    st = (cfg.get("data") or {}).get("settings") or {}
    return model, cfg, scfg, int(st.get("n_anchors", 500)), int(st.get("erode", 2)), int(ck.get("epoch", -1))


_MODELS: dict = {}


def cached_model(ckpt, device: str):
    """load_model once per (checkpoint, device) per process."""
    key = (str(Path(ckpt).resolve()), device)
    if key not in _MODELS:
        _MODELS[key] = load_model(ckpt, device)
    return _MODELS[key]


def refine_frame(model, scfg, amp: bool, device: str, fr, K_new, pt: dict, sp: dict, sigma: float, n_anchors: int, erode: int,
                 seed: int = 0, keep_maps: bool = False, tilt_prior_deg: float | None = None) -> dict:
    """Grid refinement from the start pose sp on the reference patch pt. Returns the start and refined camera centres (patch metres), the
    refined rotation, the start and final costs, the visible fractions; status no_reference / failed when it cannot run.
    keep_maps: also return the prior-view reference image and the network's finest-level confidence of both images (diagnosis)."""
    import torch

    from geoloc.refine import lm
    from geoloc.refine import train as T
    from geoloc.refine.prior_view import lift_anchors, prior_view
    with torch.no_grad():
        h, w = fr.shape
        gsd, S = pt["gsd"], pt["img"].shape[0]
        C0 = np.array([sp["e"] - pt["centre"][0], sp["n"] - pt["centre"][1], sp["h"]])
        pv = prior_view(pt["img"], pt["valid"], gsd, sp["R_cw"], C0, K_new, w, h, 0.0)
        if pv is None or not pv["valid"].any():
            return {"status": "no_reference"}
        anchors, apx, aok = lift_anchors(np.random.default_rng(seed), pv, gsd, S, n_anchors, erode, 0.0)
        ref = np.where(pv["valid"], pv["ref"], 0.0).astype(np.float32)
        t = lambda x: torch.as_tensor(np.asarray(x, np.float32), device=device)[None]   # noqa: E731
        b = {"thermal": t(fr)[:, None], "ref": t(ref)[:, None], "anchors_px": t(apx)}
        anchors_t, ok_t, K_t = t(anchors), torch.as_tensor(aok, device=device)[None], t(K_new)
        lv_q, ref_t = T.features(model, b, amp)
        Rcw, Cw, sg = t(sp["R_cw"]), t(C0), t(sigma)
        R0, t0 = lm.world_to_camera(Rcw, Cw)
        priors = None
        if tilt_prior_deg is not None:                                   # pitch / roll held toward the start rotation (yaw free)
            import dataclasses
            scfg = dataclasses.replace(scfg, tilt=lm.PriorConfig(enabled=True, sigma=float(tilt_prior_deg), weight=1.0, gate=3.0))
            priors = {"R_meta": R0.float()}
        with torch.autocast(device_type=Rcw.device.type, enabled=False):
            lv, rf, an, Kc, Rc, tc, _ = lm._cast(lv_q, ref_t, anchors_t, K_t, R0[:, None], t0[:, None], model.damping)
            c0, vis0 = lm.total_cost(lv, rf, 0, an, ok_t, Kc, Rc, tc, scfg, priors)
        Rg, tg = lm.hypothesis_grid(Rcw, Cw, sg, scfg)
        out = lm.refine(lv_q, ref_t, anchors_t, ok_t, K_t, Rg, tg, scfg, model.damping, priors)
        bi = int(out["best"][0])
        c1 = float(out["cost"][0, bi])
        maps = {}
        if keep_maps:
            maps = {"ref_view": ref, "ref_valid": pv["valid"], "anchors_px": apx[aok], "maps": _confidence_maps(model, b, amp)}
        if not np.isfinite(c1):
            return {"status": "failed", "cost_start": float(c0[0, 0]), "vis_start": float(vis0[0, 0]), **maps}
        C1 = lm.camera_centre(out["R"], out["t"])[0].double().cpu().numpy()
        R1_cw = out["R"][0].double().cpu().numpy().T
        return {"status": "ok", "C0": C0, "C1": C1, "R1_cw": R1_cw, "cost_start": float(c0[0, 0]), "cost_ref": c1,
                "vis_start": float(vis0[0, 0]), "vis_ref": float(out["visible"][0, bi]), "n_anchors_ok": int(aok.sum()), **maps}


def _confidence_maps(model, b: dict, amp: bool) -> dict:
    """Level 0 (full resolution) confidence of the photo and of the reference in the start view (diagnosis): {conf_photo, conf_ref}."""
    import torch
    with torch.no_grad(), torch.autocast(device_type=b["thermal"].device.type, dtype=torch.float16, enabled=amp):
        levels = model.net(torch.cat([b["thermal"], b["ref"]], 0))
    c = levels[0][1].float().cpu().numpy()[:, 0]
    return {"conf_photo": c[0], "conf_ref": c[1]}


def decide(res: dict, sigma: float, cap_sigma: float) -> str:
    """refined | cost_worse | move_cap, or the refine_frame status (failed, no_reference)."""
    if res["status"] != "ok":
        return res["status"]
    if res["cost_ref"] > res["cost_start"]:
        return "cost_worse"
    if np.hypot(*(res["C1"][:2] - res["C0"][:2])) > cap_sigma * sigma:
        return "move_cap"
    return "refined"


# ---------------------------------------------------------------- the pipeline stage

def fine_gray(image, width: int, height: int) -> np.ndarray:
    """The verify stage's fine frame as the refiner's input: gray float32 [0, 1] at the camera size (resized back when decoded smaller)."""
    g = np.asarray(image)
    if g.ndim == 3:
        g = cv2.cvtColor(g, cv2.COLOR_RGB2GRAY)
    g = g.astype(np.float32)
    if g.shape != (height, width):
        g = cv2.resize(g, (width, height), interpolation=cv2.INTER_LINEAR)
    return g / 255.0


def camera_k_new(camera_cfg: dict) -> tuple[np.ndarray, int, int]:
    """(K_new, width, height) of the prepared frame: the ideal pinhole of geoloc.serve.row.camera_cfg (centre (w - 1) / 2, f from hfov)."""
    w, h = int(camera_cfg["width_px"]), int(camera_cfg["height_px"])
    f = (w / 2.0) / np.tan(np.radians(float(camera_cfg["hfov_deg"])) / 2.0)
    return np.array([[f, 0, (w - 1) / 2.0], [0, f, (h - 1) / 2.0], [0, 0, 1.0]]), w, h


def run_refiner(image, meta_row, camera_cfg, prepared_map, sp: dict, contrast_cfg: dict, s: dict, keep_maps: bool = False) -> dict:
    """Steps 2-4 of the module doc from the start pose sp: {status, e_ref, n_ref, h_ref, move_m, cost_start, cost_ref, t_refiner_s, ...}."""
    import torch
    t0 = time.perf_counter()
    model, cfg, scfg, n_anchors, erode, _ = cached_model(s["ckpt"], s["device"])
    amp = bool(cfg["train"].get("amp", True)) and str(s["device"]).startswith("cuda")
    K_new, w, h = camera_k_new(camera_cfg)
    fr = fine_gray(image, w, h)
    sigma = float(meta_row["sigma_m"])
    rec = {"e_in": sp["e"], "n_in": sp["n"], "h_in": sp["h"]}
    pt = reference_patch(prepared_map, contrast_cfg, sp["R_cw"], sp["e"], sp["n"], sp["h"], sigma, K_new, np.zeros(5), K_new, w, h)
    if pt is None:
        res = {"status": "no_reference"}
    else:
        rec["patch_gsd_m"] = pt["gsd"]
        res = refine_frame(model, scfg, amp, s["device"], fr, K_new, pt, sp, sigma, n_anchors, erode, keep_maps=keep_maps,
                           tilt_prior_deg=s.get("tilt_prior_deg"))
        if res["status"] == "ok":
            e1, n1 = pt["centre"][0] + res["C1"][0], pt["centre"][1] + res["C1"][1]
            rec.update({"e_ref": float(e1), "n_ref": float(n1), "h_ref": float(res["C1"][2]), "move_m": float(np.hypot(e1 - sp["e"], n1 - sp["n"])),
                        "dheading_deg": float((heading_deg(res["R1_cw"]) - heading_deg(sp["R_cw"]) + 180) % 360 - 180),
                        "cost_ref": res["cost_ref"], "vis_ref": res["vis_ref"]})
        if "cost_start" in res:
            rec.update({"cost_start": res["cost_start"], "vis_start": res["vis_start"]})
        if keep_maps:
            rec.update({"patch": pt, "frame": fr, "K_new": K_new, "res": res})
    rec["status"] = decide(res, sigma, float(s["cap_sigma"]))
    if str(s["device"]).startswith("cuda"):
        torch.cuda.synchronize()
    rec["t_refiner_s"] = time.perf_counter() - t0
    return rec


def select(check_fn, base_peak: dict, gsd: float, e0: float, n0: float, e1: float, n1: float) -> dict:
    """Selector inliers (module doc step 5): {use_refined, inl_chain, inl_ref, ver_chain, ver_ref}. check_fn(peak, gsd) -> CandidateCheck
    or None (a hard timeout inside the check)."""
    c0 = check_fn({**base_peak, "e": e0, "n": n0}, gsd)
    c1 = check_fn({**base_peak, "e": e1, "n": n1}, gsd)
    i0 = float(c0.n_inliers) if c0 is not None else NAN
    i1 = float(c1.n_inliers) if c1 is not None else NAN
    v0 = bool(c0 is not None and c0.verified)
    v1 = bool(c1 is not None and c1.verified)
    use = v1 and (not v0 or i1 > i0)
    return {"use_refined": use, "inl_chain": i0, "inl_ref": i1, "ver_chain": v0, "ver_ref": v1}


def apply(image, meta_row, camera_cfg, prepared_map, e: float, n: float, chain_sig: dict, best_check, check_fn, gsd: float, vcfg: dict,
          limit=None) -> tuple[float, float, dict]:
    """The stage (module doc) on the chain's answer (e, n): returns (e, n, v_rf_* signals). check_fn(peak, gsd) = the chain's pass function
    in the kept check's view (geoloc.verify.verify.verify_candidates)."""
    from geoloc.verify import budget
    s = settings(vcfg)
    t0 = time.perf_counter()
    sig = {"v_rf_ran": 1.0, "v_rf_used": 0.0}
    sp = start_pose({**chain_sig, "v_prec_final_e": e, "v_prec_final_n": n}, float(meta_row["agl"]), "final", prefix="")
    if sp is not None and s["start_rot"] == "meta":
        sp = meta_rotation(sp, chain_sig, float(meta_row["agl"]))
    if sp is None or not (np.isfinite(e) and np.isfinite(n)):
        sig.update({"v_rf_status": "no_pose", "v_rf_t_s": time.perf_counter() - t0})
        return e, n, sig
    rec = run_refiner(image, meta_row, camera_cfg, prepared_map, sp, {"contrast": vcfg.get("contrast", "none"), "clahe": vcfg.get("clahe")}, s)
    sig.update({"v_rf_status": rec["status"], "v_rf_e": rec.get("e_ref", NAN), "v_rf_n": rec.get("n_ref", NAN),
                "v_rf_move_m": rec.get("move_m", NAN), "v_rf_cost_start": rec.get("cost_start", NAN), "v_rf_cost_ref": rec.get("cost_ref", NAN),
                "v_rf_dheading_deg": rec.get("dheading_deg", NAN), "v_rf_t_refiner_s": rec["t_refiner_s"]})
    out_e, out_n = e, n
    if rec["status"] == "refined":
        if s["selector"] == "none":
            out_e, out_n = rec["e_ref"], rec["n_ref"]
            sig["v_rf_used"] = 1.0
        elif limit is None or limit.clock() + limit.expected() <= limit.deadline:
            base_peak = {"rank": best_check.rank, "score": best_check.score, "rotation_deg": best_check.rotation_deg,
                         "polarity": 1 if best_check.polarity == "inverted" else 0}

            def guarded(pk, g):
                try:
                    return check_fn(pk, g)
                except budget.HardTimeout:
                    if limit is None:
                        raise
                    limit.hard_fired = True
                    if budget.current is not None:
                        budget.current.flags["hard"] = 1
                    return None
            t1 = time.perf_counter()
            with budget.stage("v_refiner_select"):
                sel = select(guarded, base_peak, gsd, e, n, rec["e_ref"], rec["n_ref"])
            sig.update({"v_rf_inl_chain": sel["inl_chain"], "v_rf_inl_ref": sel["inl_ref"], "v_rf_ver_chain": float(sel["ver_chain"]),
                        "v_rf_ver_ref": float(sel["ver_ref"]), "v_rf_t_select_s": time.perf_counter() - t1})
            if sel["use_refined"]:
                out_e, out_n = rec["e_ref"], rec["n_ref"]
                sig["v_rf_used"] = 1.0
    sig["v_rf_t_s"] = time.perf_counter() - t0
    return out_e, out_n, sig
