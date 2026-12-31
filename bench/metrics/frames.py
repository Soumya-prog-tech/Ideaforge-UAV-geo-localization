"""Per-frame table of a bench run: what the serve path answered, scored against the truth, and where the truth was among the candidates.

    df = frame_table(rows, records, results, k_sigma=8)       # one row per frame, in run order

Columns sig_* (written since phase 4; older bundles lack them) are the gate's input signals; frames that never reached the gate have NaN there.
Columns t_decode, t_coarse (without CFOG), t_cfog, t_verify (fine frame + verify), t_gate: the stage seconds of the serve path's own timer (the
STAGES line of run.log; written since bench ui, older bundles lack them and the app reads run.log instead). Informational only.
rows: the metadata.csv rows (strings, with lat_gtruth / lon_gtruth); records: {filename: {"ans", "seconds", "error"}} from the run;
results: {filename: (status, lat, lon, confidence)} parsed from the RESULT lines. A truth candidate is the highest-ranked candidate whose
coarse centre is within k_sigma sigma of the truth (distances in the map's UTM zone, Answer.info["epsg"]).
"""

import json
import math

import numpy as np
import pandas as pd

from bench.metrics import score as B
from geoloc.eval.score import geodesic_m
from geoloc.geometry.crs import latlon_to_utm

NAN = float("nan")


def _f(v) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return NAN
    return x if math.isfinite(x) else NAN


def signal_columns(info: dict) -> dict:
    """The gate's input signals of one frame (Answer.info["signals"]) as sig_<name> floats; {} when the frame never reached the gate
    (no coarse candidate, no verified position, deadline). Informational only: nothing in the row reads them."""
    return {f"sig_{k}": _f(v) for k, v in (info.get("signals") or {}).items()}


def stage_times(trace) -> dict:
    """Seconds per stage of one frame from its ImageTrace (geoloc.verify.budget): the numbers of its STAGES line."""
    st = dict(getattr(trace, "stages", None) or {})
    if not st:
        return {}
    get = lambda k: float(st.get(k, 0.0))                                                  # noqa: E731
    return {"t_decode": get("decode"), "t_coarse": get("coarse") - get("cfog"), "t_cfog": get("cfog"),
            "t_verify": get("verify") + get("fine_frame"), "t_gate": get("gate")}


FB_STAGES = ("encoder", "backbone", "coarse", "fine")


def fallback_columns(trace) -> dict:
    """TensorRT -> PyTorch fallbacks of one frame (geoloc.verify.budget.ImageTrace.fallback): fb_total and fb_<stage> call counts, and
    fb_detail = JSON [{"stage", "kind", "n", "detail"}] (kind: geoloc.verify.budget.FALLBACK_KINDS). NaN / "" for a frame without a trace."""
    if trace is None or not hasattr(trace, "fallback_list"):
        return {"fb_total": NAN, **{f"fb_{st}": NAN for st in FB_STAGES}, "fb_detail": ""}
    fl = trace.fallback_list()
    out = {f"fb_{st}": float(sum(f["n"] for f in fl if f["stage"] == st)) for st in FB_STAGES}
    return {"fb_total": float(sum(f["n"] for f in fl)), **out, "fb_detail": json.dumps(fl) if fl else ""}


def fallback_summary(df: pd.DataFrame, log_text: str = "", engines: str = "") -> list[str]:
    """The run log's TRT FALLBACK SUMMARY: every TensorRT call that ran on PyTorch, by stage and reason, with the frames. The known
    large-canvas encoder case (geoloc.verify.budget.EXPECTED_FALLBACKS) is marked expected; anything else is UNEXPECTED and every frame
    is listed (up to 50) so it can be fixed. log_text: run.log so far (start-up TRT FALLBACK lines; FRAME lines of frames without a trace,
    e.g. a hard timeout). engines: which stages use TensorRT, for the header."""
    from geoloc.verify.budget import EXPECTED_FALLBACKS
    groups: dict[tuple, dict] = {}
    for fn, det in zip(df.filename, df.get("fb_detail", pd.Series("", index=df.index))):
        for f in (json.loads(det) if isinstance(det, str) and det else []):
            g = groups.setdefault((f["stage"], f["kind"]), {"calls": 0, "frames": []})
            g["calls"] += int(f["n"])
            g["frames"].append((fn, int(f["n"]), f.get("detail", "")))
    lines = log_text.splitlines()
    startup = [ln.split("TRT FALLBACK ", 1)[1] for ln in lines if "TRT FALLBACK " in ln and "TRT FALLBACK FRAME" not in ln
               and "TRT FALLBACK SUMMARY" not in ln]
    counted = {str(fn) for g in groups.values() for fn, _, _ in g["frames"]}
    lined = {ln.split("TRT FALLBACK FRAME ", 1)[1].split(":", 1)[0] for ln in lines if "TRT FALLBACK FRAME " in ln}
    untraced = sorted((lined & {str(x) for x in df.filename}) - counted)        # a frame of the run (not the warm-up) with no trace
    calls = sum(g["calls"] for g in groups.values())
    frames = len({fn for g in groups.values() for fn, _, _ in g["frames"]})
    unexpected = [k for k in groups if k not in EXPECTED_FALLBACKS] + (["start-up"] if startup else [])
    head = (f"TRT FALLBACK SUMMARY ({engines or 'TensorRT'}): " +
            (f"{calls} call(s) on {frames} of {len(df)} frames ran on PyTorch" if calls else f"no call of the {len(df)} frames ran on PyTorch") +
            (f"; {len(startup)} start-up fallback(s)" if startup else "") +
            ("; UNEXPECTED fallbacks below: report them" if unexpected else ("; only the expected large-canvas encoder case" if calls else "")))
    out = [head]
    for ln in startup:
        out.append(f"  start-up: {ln}  [UNEXPECTED: every frame of that stage runs on PyTorch]")
    order = {st: i for i, st in enumerate(FB_STAGES)}
    for (st, kind), g in sorted(groups.items(), key=lambda kv: (order.get(kv[0][0], 9), kv[0][1])):
        exp = (st, kind) in EXPECTED_FALLBACKS
        out.append(f"  {st}: {kind}: {g['calls']} call(s) on {len(g['frames'])} frame(s)  [{'expected' if exp else 'UNEXPECTED: report it'}]")
        shown = g["frames"][:3] if exp else g["frames"][:50]
        out += [f"    {fn}: x{n}" + (f" ({d})" if d else "") for fn, n, d in shown]
        if len(g["frames"]) > len(shown):
            out.append(f"    ... {len(g['frames']) - len(shown)} more (per_image.parquet fb_detail)")
    if untraced:
        out.append(f"  frames with a TRT FALLBACK FRAME line but no trace (e.g. a hard timeout; see run.log): {', '.join(untraced[:20])}")
    return out


def truth_lists(info: dict, te: float, tn: float, radius_m: float) -> dict:
    """Where the truth is in the candidate lists of one frame (NaN = not in that list)."""
    near = lambda c: math.hypot(c["e"] - te, c["n"] - tn) <= radius_m                     # noqa: E731
    dino = info.get("dino_candidates") or []
    within = {c["rank"]: near(c) for c in dino}
    out = {"n_dino": len(dino),
           "dino_truth_rank": next((float(c["rank"]) for c in dino if within[c["rank"]]), NAN)}
    order = info.get("cfog_order") or []
    out["cfog_truth_rank"] = next((float(i) for i, r in enumerate(order, 1) if within.get(r)), NAN) if order else NAN
    checks = info.get("verify_checks") or []
    hit = [near(c) for c in checks]
    inl = [int(c["inliers"]) for c in checks]
    t = next((i for i, h in enumerate(hit) if h), None)
    m = int(np.argmax(inl)) if inl else None                         # first maximum = the better-ranked one (checks are in rank order)
    out.update({
        "candidates_tried": len(checks),
        "verify_saw_truth": t is not None,
        "verify_truth_rank": NAN if t is None else float(checks[t]["rank"]),
        "verify_truth_inliers": NAN if t is None else float(inl[t]),
        "verify_best_wrong_inliers": float(max([n for n, h in zip(inl, hit) if not h], default=NAN)),   # NaN: no wrong candidate was verified
        "verify_max_inliers": NAN if m is None else float(inl[m]),
        "verify_max_is_truth": None if m is None else bool(hit[m]),
        "verify_max_rank": NAN if m is None else float(checks[m]["rank"]),
    })
    return out


def frame_table(rows: list[dict], records: dict, results: dict, k_sigma: float) -> pd.DataFrame:
    out = []
    for r in rows:
        fn = r["filename"]
        rec = records.get(fn, {})
        ans = rec.get("ans")
        info = getattr(ans, "info", None) or {}
        status, rlat, rlon, rconf = results.get(fn, ("no_match", NAN, NAN, NAN))
        lat, lon = _f(getattr(ans, "lat", NAN)), _f(getattr(ans, "lon", NAN))   # kept on no_match too
        alt, f = _f(r["alt"]), float(B.focal_px(_f(r["cam_fx"]), _f(r["cam_fy"])))
        sig = float(B.sigma_m(alt, f))
        tlat, tlon = _f(r["lat_gtruth"]), _f(r["lon_gtruth"])
        tr = info.get("trace")
        flags = getattr(tr, "flags", {}) or {}
        d = {"filename": fn, "alt": alt, "f_px": f, "sigma_m": sig, "lat_true": tlat, "lon_true": tlon,
             "status": status, "lat": lat, "lon": lon, "confidence": _f(info.get("gate_confidence", getattr(ans, "confidence", NAN))),
             "reason": str(getattr(ans, "reason", "") or ""), "error": rec.get("error", ""), "seconds": _f(rec.get("seconds")),
             "soft_deadline": bool(flags.get("soft")), "hard_deadline": bool(flags.get("hard")) or "HardTimeout" in rec.get("error", ""),
             "cell_m": _f(info.get("cell_m")), "E": _f(info.get("E")), "P": json.dumps(info.get("P")) if info.get("P") is not None else "",
             "early_exit": bool(info.get("early_exit", False)), "cfog_order_ok": bool(info.get("cfog_order_ok", True)),
             "rerank_descriptor": str(info.get("rerank_descriptor") or ""),
             "dino_candidates": json.dumps(info.get("dino_candidates") or []), "cfog_order": json.dumps(info.get("cfog_order") or []),
             "verify_checks": json.dumps(info.get("verify_checks") or []), "verify_best": info.get("verify_best"),
             "result_lat": _f(rlat), "result_lon": _f(rlon), "result_confidence": _f(rconf)}
        d.update(signal_columns(info))
        d.update(stage_times(tr))
        d.update(fallback_columns(tr))
        if "epsg" in info and math.isfinite(tlat):
            te, tn, _ = latlon_to_utm(tlat, tlon, epsg=int(info["epsg"]))
            d.update(truth_lists(info, float(te), float(tn), k_sigma * sig))
        else:
            d.update(truth_lists({}, 0.0, 0.0, 0.0))
        out.append(d)
    df = pd.DataFrame(out)
    has_pos = np.isfinite(df.lat.to_numpy(float)) & np.isfinite(df.lon.to_numpy(float))
    err = np.where(has_pos, geodesic_m(df.lat_true, df.lon_true, df.lat.fillna(0), df.lon.fillna(0)), np.nan)
    answered = df.status.eq("match").to_numpy()
    s = B.score(err, df.sigma_m, answered)
    s_all = B.score(err, df.sigma_m, has_pos)                       # every position scored as if it had been answered
    df["has_position"], df["answered"], df["err_m"], df["err_sigma"] = has_pos, answered, err, s.err_sigma.to_numpy()
    df["band"], df["points"], df["points_if_answered"] = s.band.to_numpy(), s.points.to_numpy(float), s_all.points.to_numpy(float)
    return df

