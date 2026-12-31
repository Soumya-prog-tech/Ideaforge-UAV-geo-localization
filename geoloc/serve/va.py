"""Venn-Abers answer gate (V5 or V7) applied DURING a run (geoloc/confidence/va_gate.py, docs/GATE_VA.md); default off.

Config decide.va_gate {enabled: true, file: gate_v5.joblib | gate_v7.joblib, rescue: {rule: consensus, max_spread_sigma: 1.0, min_cs_used: 3}}:
  <models>/<file> = a file written by scripts/gate_va/fit_gate_va.py; its `features` say which variant: "ag" (V5: the gate signals only)
  or "all" (V7: + statistics of the coarse candidate list + a-contrario significance; the list is the locator's dino_candidates, the
  same list a bench per_image row stores). Per frame with a verified position:
    X = va_gate.build_X of the frame's signals (+ candidates) (the same function the offline replay runs on a bench per_image table)
    q = P(> 8 sigma), m = E[points | <= 8 sigma], E_va = (1 - q) m - 20 q;  answer iff E_va > 0
  rescue (optional, same rule and defaults as decide.gate2.rescue, geoloc/serve/gate2.py): an answer where the base gate's E <= 0 is kept only
  when the precision chain's consensus agrees (spread < max_spread_sigma * sigma_m and v_prec_cs_used >= min_cs_used)
  then decide.min_candidates_checked (no answer when v_n_checked < n) and decide.require_verified (no answer when no candidate verified),
  the same overrides as without the gate (gate2.checked_overrides).
It REPLACES the base gate's E > 0, gate2 and high_alt_min_conf: enabling it together with decide.gate2 or decide.high_alt_min_conf is an
error (one answer rule per run). A gate error is logged and the base gate's answer stays (as gate2). A gate FILE that does not load stops
start-up, unless decide.va_gate.on_load_error is base_gate (then the base gate decides the whole run; load_or_fallback).
"""

import pandas as pd

from geoloc.confidence import va_gate as VG
from geoloc.serve import gate2 as G2
from geoloc.verify import budget

DEFAULT_FILE = "gate_v5.joblib"


def settings(dcfg: dict) -> dict | None:
    """decide.va_gate with defaults; None when absent / not enabled. Raises when combined with gate2 / high_alt_min_conf."""
    d = dcfg or {}
    va = d.get("va_gate") or {}
    if not va.get("enabled"):
        return None
    bad = set(va) - {"enabled", "file", "rescue", "on_load_error"}
    if bad:
        raise ValueError(f"decide.va_gate: unknown keys {sorted(bad)}")
    if G2.enabled(d) or d.get("high_alt_min_conf"):
        raise ValueError("decide.va_gate replaces gate2 and high_alt_min_conf: set decide.gate2.enabled false and drop decide.high_alt_min_conf")
    r = va.get("rescue")
    rescue = G2.rescue_settings({"gate2": {"rescue": r}}) if r else None
    on_err = va.get("on_load_error", "fail")
    if on_err not in ON_LOAD_ERROR:
        raise ValueError(f"decide.va_gate.on_load_error must be one of {ON_LOAD_ERROR}, got {on_err!r}")
    return {"file": va.get("file") or DEFAULT_FILE, "rescue": rescue, "on_load_error": on_err}


# decide.va_gate.on_load_error: what start-up does when the gate file is missing or does not load (e.g. another scikit-learn).
#   fail       start-up fails, so every frame is no_match (default: a bench run must never silently use another gate)
#   base_gate  log it loudly and decide with the base gate (gate.joblib, answer iff E > 0) plus decide.min_candidates_checked /
#              decide.require_verified: a weaker gate, but not a run of zeros
ON_LOAD_ERROR = ("fail", "base_gate")


def load_or_fallback(path, s: dict, log=print) -> dict | None:
    """The gate file at path, or None (= use the base gate) when it fails to load and s["on_load_error"] is base_gate."""
    try:
        return load(path)
    except Exception as e:                                              # noqa: BLE001 - every load problem is handled the same way
        if s.get("on_load_error", "fail") != "base_gate":
            raise
        log(f"VA GATE NOT LOADED, FALLING BACK TO THE BASE GATE (E > 0): {path}: {type(e).__name__}: {str(e)[:200]}")
        return None


FEATURES = ("ag", "all")                                                # V5, V7


def load(path) -> dict:
    """The fitted file (va_gate.load: refuses another scikit-learn major.minor); V5 ("ag") or V7 ("all")."""
    d = VG.load(path)
    if d.get("features") not in FEATURES:
        raise ValueError(f"{path}: features {d.get('features')!r}, expected one of {FEATURES} (V5 / V7)")
    return d


def features(sig: dict, which: str = "ag", candidates=None) -> pd.DataFrame:
    """One-row feature table of a frame's signals dict (+ its coarse candidate list for V7), built exactly as the offline replay builds it
    from a per_image row (sig_<name> + sigma_m + dino_candidates)."""
    row = {f"sig_{k}": v for k, v in sig.items()}
    row["sigma_m"] = float(sig["sigma_m"])
    if which == "all":
        row["dino_candidates"] = list(candidates or [])
    return VG.build_X(pd.DataFrame([row]), which)


def apply(ans: bool, sig: dict, E: float, d: dict, s: dict, dcfg: dict, log=print, candidates=None) -> tuple[bool, dict]:
    """(answer, info) under the gate of d (V5 / V7; V7 reads `candidates`, the locator's dino_candidates) (+ rescue) and
    min_candidates_checked; info = {va_q, va_m, va_E, va_rescue, va_rescue_why, decide_override}."""
    info = {}
    try:
        g = d["model"]
        with budget.stage("va_feat"):                     # stages: parts of the serve "va" stage (no-ops outside the serve path)
            X = features(sig, d["features"], candidates)
        with budget.stage("va_pred"):
            q, m = float(g.q(X)[0]), float(g.m(X)[0])
        Eva = (1 - q) * m + VG.POINTS[VG.WRONG] * q
        ans = Eva > 0
        info.update({"va_q": q, "va_m": m, "va_E": Eva})
    except Exception as e:                                              # noqa: BLE001 - never break an answer
        log(f"va_gate failed: {type(e).__name__}: {str(e)[:120]}")
    else:
        if ans and float(E) <= 0 and s.get("rescue"):                   # a rescue: the VA gate answers where the base gate would not
            ok, why = G2.rescue_ok(sig, s["rescue"])
            info.update({"va_rescue": "kept" if ok else "vetoed", "va_rescue_why": why})
            ans = ok
    return G2.checked_overrides(ans, sig, dcfg, info), info


def reason(ans: bool, E: float, info: dict) -> str:
    if "va_E" in info:
        parts = [f"va_gate E_va={info['va_E']:+.2f} {'>' if info['va_E'] > 0 else '<='} 0 (q={info['va_q']:.3f}, m={info['va_m']:.2f}), E={E:+.2f}"]
        if "va_rescue" in info:
            parts.append(f"rescue (E <= 0) {info['va_rescue']}: {info['va_rescue_why']}")
    else:
        parts = [f"E={E:+.2f} {'>' if E > 0 else '<='} 0 (va_gate failed)"]
    if info.get("decide_override"):
        parts.append(f"override: {info['decide_override']}")
    return ("answer: " if ans else "no match: ") + "; ".join(parts)
