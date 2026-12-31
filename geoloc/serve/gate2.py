"""nano_t8k's second answer gate and its two decide overrides, applied DURING a run (default off).

Copied from origin/nano-t8k-best-hardened 5dd5b03, nano_t8k/code/geoloc/serve/locator.py lines 205-234 (the same rule that
scripts/analysis/gate_replay.py replays offline):
  gate2.joblib = {"model": sklearn classifier, "features": [...], "t": float, "t_bands": [[above_m, t], ...] (optional, ascending)}
  X = the frame's gate signals reindexed to gate2["features"] (E = the base gate's expected score); p2 = predict_proba(X)[0, 1];
  t2 = gate2["t"], replaced by the t of every t_bands entry with AGL >= above_m; answer iff p2 >= t2 (this REPLACES E > min_expected_score).
  A gate2 error is logged and the base gate's answer stays (as t8k).
RESCUE rule (decide.gate2.rescue; absent = off, t8k's rule unchanged). A RESCUE is an answer gate2 gives where the base gate's E <= 0.
  rescue {rule: consensus, max_spread_sigma: 1.0, min_cs_used: 3}: keep a rescue only when the precision chain's consensus agrees on the
  position: v_consensus_spread_m < max_spread_sigma * sigma_m AND v_prec_cs_used >= min_cs_used (verify.consensus passes 3 = the original
  + 2 jittered re-checks, so 3 = both extra passes re-verified); otherwise no answer. docs/analysis/gate2_rescue_d1.md.
Then, with or without gate2 (t8k config.yaml `decide`):
  high_alt_min_conf {above_m, min_conf}: no answer at AGL >= above_m when p_pos (the base gate's P(points > 0)) < min_conf;
  min_candidates_checked n: no answer when the signal v_n_checked < n.
  require_verified true: no answer when no candidate verified (signal v_verified < 1); the position is then only the coarse top-1 centre.
Config: decide.gate2 {enabled: true[, rescue: {...}]} reads <models>/gate2.joblib (geoloc/serve/server.py); decide.high_alt_min_conf,
decide.min_candidates_checked, decide.require_verified. reason() writes the per-image reason string of the decision actually made.
"""

import math

import numpy as np
import pandas as pd

RESCUE_RULES = ("consensus",)
RESCUE_DEFAULTS = {"rule": "consensus", "max_spread_sigma": 1.0, "min_cs_used": 3}


def load(path):
    import joblib
    g = joblib.load(path)
    missing = {"model", "features", "t"} - set(g)
    if missing:
        raise ValueError(f"{path}: gate2 dict lacks {sorted(missing)}")
    return g


def threshold(g2: dict, agl: float) -> float:
    t2 = float(g2["t"])
    for lo, tb in (g2.get("t_bands") or []):
        if float(agl) >= float(lo):
            t2 = float(tb)
    return t2


def p2_of(g2: dict, sig: dict, E: float) -> float:
    X = pd.DataFrame([sig]).reindex(columns=g2["features"]).astype(float)
    if "E" in g2["features"]:
        X["E"] = float(E)
    return float(g2["model"].predict_proba(X)[0, 1])


def rescue_settings(dcfg: dict) -> dict | None:
    """decide.gate2.rescue merged over RESCUE_DEFAULTS; None when absent (off)."""
    r = ((dcfg or {}).get("gate2") or {}).get("rescue")
    if not r:
        return None
    s = {**RESCUE_DEFAULTS, **r}
    if s["rule"] not in RESCUE_RULES:
        raise ValueError(f"decide.gate2.rescue.rule must be one of {RESCUE_RULES}, got {s['rule']!r}")
    if not float(s["max_spread_sigma"]) > 0 or not float(s["min_cs_used"]) >= 1:
        raise ValueError("decide.gate2.rescue: max_spread_sigma must be > 0 and min_cs_used >= 1")
    return s


def _f(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return math.nan


def rescue_ok(sig: dict, r: dict) -> tuple[bool, str]:
    """(keep the rescue?, why) under rule r (rescue_settings); missing consensus signals -> not kept."""
    sigma, spread, used = _f(sig.get("sigma_m")), _f(sig.get("v_consensus_spread_m")), _f(sig.get("v_prec_cs_used"))
    if not all(map(math.isfinite, (sigma, spread, used))):
        return False, "consensus signals missing"
    lim = float(r["max_spread_sigma"]) * sigma
    ok = spread < lim and used >= float(r["min_cs_used"])
    return ok, (f"consensus spread {spread:.1f} m {'<' if spread < lim else '>='} {lim:.1f} m, "
                f"passes used {used:.0f} (need {float(r['min_cs_used']):.0f})")


def apply(ans: bool, sig: dict, E: float, p_pos: float, agl: float, dcfg: dict, g2: dict | None, log=print) -> tuple[bool, dict]:
    """(answer, info) after gate2 (when g2 is given), the rescue rule and the two overrides;
    info = {gate2_p2, gate2_t, gate2_rescue (kept | vetoed; rescues only), gate2_rescue_why, decide_override}."""
    info = {}
    if g2 is not None:
        try:
            p2, t2 = p2_of(g2, sig, E), threshold(g2, agl)
            ans = p2 >= t2
            info.update({"gate2_p2": p2, "gate2_t": t2})
        except Exception as e:                                          # noqa: BLE001 - never break an answer (t8k)
            log(f"gate2 failed: {type(e).__name__}: {str(e)[:120]}")
        else:
            if ans and float(E) <= 0:                                   # a rescue: gate2 answers where the base gate would not
                r = rescue_settings(dcfg)
                ok, why = rescue_ok(sig, r) if r else (True, "no rescue rule")
                info.update({"gate2_rescue": "kept" if ok else "vetoed", "gate2_rescue_why": why})
                ans = ok
    hc = (dcfg or {}).get("high_alt_min_conf")
    if hc and float(agl) >= float(hc["above_m"]) and float(p_pos) < float(hc["min_conf"]):
        ans, info["decide_override"] = False, f"AGL >= {float(hc['above_m']):g} m and p_pos < {float(hc['min_conf']):g}"
    return checked_overrides(ans, sig, dcfg, info), info


def checked_overrides(ans: bool, sig: dict, dcfg: dict, info: dict) -> bool:
    """decide.min_candidates_checked and decide.require_verified, after whichever gate decided (base, gate2 or Venn-Abers); writes
    info["decide_override"] when one of them turns an answer into no answer."""
    d = dcfg or {}
    mc = d.get("min_candidates_checked")
    if mc and float(sig.get("v_n_checked", 0) or 0) < float(mc):
        ans, info["decide_override"] = False, f"v_n_checked < {float(mc):g}"
    if d.get("require_verified") and not float(sig.get("v_verified", 0) or 0) >= 1:
        ans, info["decide_override"] = False, "no verified candidate (v_verified < 1)"
    return bool(ans)


def reason(ans: bool, E: float, info: dict) -> str:
    """The per-image reason string of the decision actually made: gate2's p2 rule (+ the rescue rule) when gate2 ran, else the base
    gate's E > 0; then the override that fired, if any."""
    if "gate2_p2" in info:
        p2, t2 = info["gate2_p2"], info["gate2_t"]
        parts = [f"gate2 p2={p2:.2f} {'>=' if p2 >= t2 else '<'} t={t2:.2f}, E={E:+.2f}"]
        if "gate2_rescue" in info:
            parts.append(f"rescue (E <= 0) {info['gate2_rescue']}: {info['gate2_rescue_why']}")
    else:
        parts = [f"E={E:+.2f} {'>' if E > 0 else '<='} 0"]
    if info.get("decide_override"):
        parts.append(f"override: {info['decide_override']}")
    return ("answer: " if ans else "no match: ") + "; ".join(parts)


def enabled(dcfg: dict) -> bool:
    return bool(((dcfg or {}).get("gate2") or {}).get("enabled"))


def active(dcfg: dict) -> bool:
    """True when any part (gate2 or an override) changes the base gate's answer rule."""
    d = dcfg or {}
    return (enabled(d) or bool(d.get("high_alt_min_conf")) or bool(d.get("min_candidates_checked"))
            or bool(d.get("require_verified")))


__all__ = ["load", "threshold", "p2_of", "rescue_settings", "rescue_ok", "apply", "checked_overrides", "reason", "enabled", "active", "np"]
