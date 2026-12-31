"""Precision of the final position (all default off): after the candidate is chosen, in this order
    first solve (fine.position pnp, unchanged)  ->  refine (fine.pnp.refine)  ->  recentre (verify.recentre)  ->  consensus (verify.consensus)
Each extra pass (recentre, every consensus pass) is a full check_candidate (normalise, map read, XoFTR, MAGSAC++ fit, PnP) followed by refine
when refine is on. Only the answered (E, N) changes: the candidate checks, and so every gate input, are those of the first verification.

refine     geoloc.verify.pnp.refine_pnp on the chosen candidate's matches (weighted by XoFTR confidence, Huber by IRLS, 2 re-selection rounds;
           kept only when the move is <= max_move_sigma x sigma and the weighted error does not rise).
recentre   verify.recentre {max_shift_m and / or max_shift_frac, rule}: one more check centred on the current position. The shift limit is the
           smaller of max_shift_m and max_shift_frac x the footprint radius (the nadir footprint's half diagonal: AGL x half diagonal px / f).
           rule mean (nano_t8k, the default): answer = the inlier-weighted mean of both positions when the pass verifies within the limit;
           rule keep_better: the pass's position replaces the current one when it verifies within the limit, has at least as many inliers
           (MAGSAC++ inliers of the tile fit) and its reprojection RMSE is not higher (the PnP RMSE after refine when both solves are PnP ok,
           else the tile fit's median reprojection error).
consensus  verify.consensus {passes: K, offset_frac 0.1, scales [0.95, 1.05], max_elapsed_s 18}: K - 1 more checks of the final candidate
           with the deterministic jitters JITTERS (centre offset +-offset_frac x footprint radius east / north, tile GSD x a scale), each
           with refine; answer = the coordinate-wise median of the K positions (the current one and every verified pass). A pass is not
           started when the frame's elapsed time is above max_elapsed_s (or the serve budget has no room).

Logging only (never a gate input; geoloc.confidence.features does not list them), per frame, so every combination can be scored offline:
  v_prec_raw_e/n             the first solve's position (what is answered with every option off)
  v_prec_ref_e/n, _ok, ...   after refine of the first solve (= raw when not accepted); v_prec_ref_rv_x/y/z, v_prec_ref_h: that pose's world
                             (ENU, map UTM grid) -> camera rotation vector (radians) and camera height above the datum (logging only)
  v_prec_rc_raw_e/n, v_prec_rc_ref_e/n, v_prec_rc_inliers, v_prec_rc_rmse_raw / _ref, v_prec_rc_verified, v_prec_rc_pnp_ok,
  v_prec_rc_shift_m, v_prec_rc_limit_m, v_prec_rc_used, v_prec_after_rc_e/n
  v_prec_cs<j>_raw_e/n, _ref_e/n, _inliers, _verified, _dx_m, _dy_m, _scale (pass j = 1..K-1), v_prec_cs_e/n (the median),
  v_consensus_spread_m (largest distance of a used position from the median), v_prec_cs_used, v_prec_cs_skipped
  v_prec_t_refine_s, v_prec_t_recentre_s, v_prec_t_consensus_s; v_prec_final_e/n (the answer)
  with verify.render_match on (run_chain(log_view=True)): v_prec_raw_view, v_prec_rc_view, v_prec_cs<j>_view = 1 render match, 0 canvas (the
  view each stage's check ran in; every extra pass runs in the kept check's view, geoloc.verify.verify.verify_candidates)
"""

import time

import numpy as np

from geoloc.verify import budget
from geoloc.verify.pnp import refine_pnp, refine_settings, rotvec

RECENTRE_RULES = ("mean", "keep_better")
CONSENSUS_DEFAULTS = {"passes": 3, "offset_frac": 0.1, "scales": [0.95, 1.05], "max_elapsed_s": 18.0}
# (east sign, north sign, scale index) of consensus pass 1, 2, ...: offsets alternate in direction, scales alternate down / up
JITTERS = [(1, 0, 1), (-1, 0, 0), (0, 1, 0), (0, -1, 1)]
NAN = float("nan")


def recentre_settings(vcfg: dict) -> dict | None:
    rc = vcfg.get("recentre")
    if not rc:
        return None
    rc = dict(rc)
    if "max_shift_m" not in rc and "max_shift_frac" not in rc:
        raise ValueError(f"verify.recentre needs max_shift_m and / or max_shift_frac, got {rc}")
    rc.setdefault("rule", "mean")
    if rc["rule"] not in RECENTRE_RULES:
        raise ValueError(f"verify.recentre.rule must be one of {RECENTRE_RULES}, got {rc['rule']!r}")
    unknown = set(rc) - {"max_shift_m", "max_shift_frac", "rule"}
    if unknown:
        raise ValueError(f"unknown verify.recentre keys {sorted(unknown)}")
    return rc


def consensus_settings(vcfg: dict) -> dict | None:
    cs = vcfg.get("consensus")
    if not cs:
        return None
    cs = {**CONSENSUS_DEFAULTS, **cs}
    unknown = set(cs) - set(CONSENSUS_DEFAULTS)
    if unknown:
        raise ValueError(f"unknown verify.consensus keys {sorted(unknown)}; valid: {sorted(CONSENSUS_DEFAULTS)}")
    k = cs["passes"]
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= 1 + len(JITTERS):
        raise ValueError(f"verify.consensus.passes must be an integer 1-{1 + len(JITTERS)}, got {k!r}")
    if len(cs["scales"]) != 2:
        raise ValueError(f"verify.consensus.scales must be [down, up], got {cs['scales']!r}")
    return cs


def jitters(passes: int, radius_m: float, offset_frac: float, scales) -> list:
    """[(dx_m, dy_m, gsd scale)] of the passes - 1 extra consensus passes (deterministic)."""
    d = float(offset_frac) * float(radius_m)
    return [(sx * d, sy * d, float(scales[si])) for sx, sy, si in JITTERS[:passes - 1]]


def chain_active(vcfg: dict, pnp_cfg: dict | None) -> bool:
    """True when the precision chain replaces the plain answer: refine or consensus on, or recentre with rule keep_better / max_shift_frac
    (verify.recentre {max_shift_m} alone keeps nano_t8k's code path in verify_candidates, unchanged)."""
    rc = recentre_settings(vcfg)
    return bool(refine_settings(pnp_cfg) or consensus_settings(vcfg)
                or (rc and (rc["rule"] != "mean" or "max_shift_frac" in rc)))


def footprint_radius_m(check, agl: float) -> float:
    """Half diagonal of the nadir footprint (m): AGL x hypot(w / 2, h / 2) / f, from the candidate's solve inputs; NaN without them."""
    p = getattr(check, "pnp_in", None)
    if not p:
        return NAN
    w, h = p["src_size"]
    return float(agl) * float(np.hypot(w / 2.0, h / 2.0)) / float(p["K"][0, 0])


def refined(check, sigma_m: float, rcfg: dict | None) -> tuple[float, float, dict]:
    """(e, n, info) of a check after refine: refine_pnp when refine is on and the check's PnP solve was accepted, else the check's own answer."""
    p = getattr(check, "pnp_in", None)
    base = {"accepted": False, "rmse_px": (check.pnp or {}).get("rmse_px", NAN), "pnp_ok": (check.pnp or {}).get("status") == "ok"}
    if base["pnp_ok"]:                                        # logging only: the pose behind this answer (= the first solve's)
        base.update({"rv": check.pnp.get("rv", [NAN] * 3), "h": check.pnp.get("h", NAN)})
    if not rcfg or not p or not base["pnp_ok"]:
        return check.e_ref, check.n_ref, base
    r, info = refine_pnp(p["uv"], p["X"], p["conf"], p["sel"], p["K"], p["R0"], p["anchor"], p["h0"], p["origin"], p["cfg"], p["h_ref"],
                         p["start"], sigma_m, rcfg)
    info["pnp_ok"] = True
    info["rv"], info["h"] = rotvec(r.R), float(r.h)          # logging only: the refined pose (= the first solve when not accepted)
    if not info.get("accepted"):
        info["rmse_px"] = base["rmse_px"]
    return r.e, r.n, info


def _rmse(check, info) -> tuple[str, float]:
    """(kind, value) of the reprojection error a keep_better comparison uses."""
    if info.get("pnp_ok"):
        return "pnp", float(info.get("rmse_px", NAN))
    return "tile", float(check.reproj_px)


def _elapsed(t_verify0: float) -> float:
    tr = budget.current
    return time.perf_counter() - (tr.t0 if tr is not None else t_verify0)


def _room(limit) -> bool:
    return limit is None or limit.clock() + limit.expected() <= limit.deadline


def _view(check) -> float:
    return float(getattr(check, "view", "canvas") == "render_match")


def run_chain(best_check, meta_row, check_fn, vcfg: dict, pnp_cfg: dict | None, gsd: float, limit=None,
              t_verify0: float | None = None, log_view: bool = False) -> tuple[float, float, dict]:
    """(e, n, signals) of the final position. check_fn(peak dict, gsd) -> CandidateCheck (check_candidate, or check_candidate_render_match for a check
    kept in render match, with everything else fixed). HardTimeout inside a pass: as nano_t8k's recentre (serve: flag it and keep the position
    so far; no limit: raise). log_view: add the view of every stage's check to the signals (verify.render_match on)."""
    t_verify0 = time.perf_counter() if t_verify0 is None else t_verify0
    rcfg, rc, cs = refine_settings(pnp_cfg), recentre_settings(vcfg), consensus_settings(vcfg)
    sigma = float(getattr(meta_row, "sigma_m", NAN) if not isinstance(meta_row, dict) else meta_row.get("sigma_m", NAN))
    agl = float(meta_row["agl"])
    b = best_check
    sig = {"v_prec_raw_e": b.e_ref, "v_prec_raw_n": b.n_ref, "v_prec_raw_inliers": float(b.n_inliers),
           "v_prec_raw_rmse_px": float((b.pnp or {}).get("rmse_px", NAN)), "v_prec_raw_pnp_ok": float((b.pnp or {}).get("status") == "ok")}
    if log_view:
        sig["v_prec_raw_view"] = _view(b)
    t = time.perf_counter()
    with budget.stage("v_refine"):
        e, n, info = refined(b, sigma, rcfg)
    sig.update({"v_prec_ref_e": e, "v_prec_ref_n": n, "v_prec_ref_ok": float(bool(info.get("accepted"))),
                "v_prec_ref_rmse_px": float(info.get("rmse_px", NAN)), "v_prec_ref_n_sel": float(info.get("n_sel", NAN)),
                "v_prec_ref_move_m": float(info.get("move_m", NAN)), "v_prec_t_refine_s": time.perf_counter() - t})
    rv = info.get("rv", [NAN] * 3)                          # logging only: rotation vector (radians, world ENU -> camera) and height
    sig.update({"v_prec_ref_rv_x": rv[0], "v_prec_ref_rv_y": rv[1], "v_prec_ref_rv_z": rv[2], "v_prec_ref_h": float(info.get("h", NAN))})
    cur_kind, cur_rmse = _rmse(b, info)
    cur_inl = b.n_inliers
    radius = footprint_radius_m(b, agl)
    base_peak = {"rank": b.rank, "score": b.score, "rotation_deg": b.rotation_deg, "polarity": 1 if b.polarity == "inverted" else 0}

    def guarded(peak, g):
        try:
            return check_fn(peak, g)
        except budget.HardTimeout:
            if limit is None:
                raise
            limit.hard_fired = True
            if budget.current is not None:
                budget.current.flags["hard"] = 1
            return None

    if rc and np.isfinite(e) and _room(limit):
        t = time.perf_counter()
        lim = float(rc.get("max_shift_m", np.inf))
        if "max_shift_frac" in rc:                      # no footprint radius (no PnP inputs): the fraction cannot be evaluated, nothing is kept
            lim = min(lim, float(rc["max_shift_frac"]) * radius) if np.isfinite(radius) else NAN
        sig.update({"v_prec_rc_limit_m": lim, "v_prec_rc_used": 0.0})
        with budget.stage("v_recentre"):
            c2 = guarded({**base_peak, "e": e, "n": n}, gsd)
            if c2 is not None:
                e2, n2, i2 = refined(c2, sigma, rcfg)
                shift = float(np.hypot(e2 - e, n2 - n))
                k2, r2 = _rmse(c2, i2)
                sig.update({"v_prec_rc_raw_e": c2.e_ref, "v_prec_rc_raw_n": c2.n_ref, "v_prec_rc_ref_e": e2, "v_prec_rc_ref_n": n2,
                            "v_prec_rc_inliers": float(c2.n_inliers), "v_prec_rc_verified": float(c2.verified),
                            "v_prec_rc_pnp_ok": float(bool(i2.get("pnp_ok"))), "v_prec_rc_rmse_raw": float((c2.pnp or {}).get("rmse_px", NAN)),
                            "v_prec_rc_rmse_ref": r2, "v_prec_rc_ref_ok": float(bool(i2.get("accepted"))), "v_prec_rc_shift_m": shift,
                            "v_prec_rc_tile_reproj_px": float(c2.reproj_px)})
                if log_view:
                    sig["v_prec_rc_view"] = _view(c2)
                ok = c2.verified and np.isfinite(e2) and shift <= lim
                if ok and rc["rule"] == "mean":
                    w1, w2 = max(cur_inl, 1), max(c2.n_inliers, 1)
                    e, n = (w1 * e + w2 * e2) / (w1 + w2), (w1 * n + w2 * n2) / (w1 + w2)
                    sig["v_prec_rc_used"] = 1.0
                elif ok and c2.n_inliers >= cur_inl and k2 == cur_kind and r2 <= cur_rmse:
                    e, n, cur_inl, cur_rmse = e2, n2, c2.n_inliers, r2
                    sig["v_prec_rc_used"] = 1.0
        sig["v_prec_t_recentre_s"] = time.perf_counter() - t
    sig.update({"v_prec_after_rc_e": e, "v_prec_after_rc_n": n})

    if cs and np.isfinite(e):
        t = time.perf_counter()
        pts, skipped = [(e, n)], 0
        with budget.stage("v_consensus"):
            for j, (dx, dy, s) in enumerate(jitters(cs["passes"], radius if np.isfinite(radius) else 0.0, cs["offset_frac"], cs["scales"]), 1):
                if _elapsed(t_verify0) > float(cs["max_elapsed_s"]) or not _room(limit):
                    skipped += 1
                    continue
                c3 = guarded({**base_peak, "e": e + dx, "n": n + dy}, gsd * s)
                if c3 is None:
                    skipped += 1
                    continue
                e3, n3, i3 = refined(c3, sigma, rcfg)
                sig.update({f"v_prec_cs{j}_raw_e": c3.e_ref, f"v_prec_cs{j}_raw_n": c3.n_ref, f"v_prec_cs{j}_ref_e": e3, f"v_prec_cs{j}_ref_n": n3,
                            f"v_prec_cs{j}_inliers": float(c3.n_inliers), f"v_prec_cs{j}_verified": float(c3.verified),
                            f"v_prec_cs{j}_dx_m": dx, f"v_prec_cs{j}_dy_m": dy, f"v_prec_cs{j}_scale": s})
                if log_view:
                    sig[f"v_prec_cs{j}_view"] = _view(c3)
                if c3.verified and np.isfinite(e3):
                    pts.append((e3, n3))
        P = np.array(pts, float)
        med = np.median(P, axis=0)
        e, n = float(med[0]), float(med[1])
        sig.update({"v_prec_cs_e": e, "v_prec_cs_n": n, "v_prec_cs_used": float(len(pts)), "v_prec_cs_skipped": float(skipped),
                    "v_consensus_spread_m": float(np.max(np.hypot(P[:, 0] - e, P[:, 1] - n))),
                    "v_prec_t_consensus_s": time.perf_counter() - t})
    sig.update({"v_prec_final_e": e, "v_prec_final_n": n, "v_prec_footprint_r_m": radius})
    return e, n, sig
