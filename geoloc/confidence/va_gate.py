"""Venn-Abers answer gate (V5 / V7, docs/GATE_VA.md): answer iff E = (1 - q) m - 20 q > 0.

    q = P(error > 8 sigma)      5 HistGradientBoosting classifiers (5 stratified folds), each calibrated by inductive Venn-Abers on its
                                held-out fold, merged by the mean log-odds of the per-fold Venn-Abers probabilities (Vovk et al. 2015)
    m = E[points | <= 8 sigma]  one HistGradientBoosting regressor on the points of the frames that are not badly wrong (10 / 6 / 3 / 0)
    E = (1 - q) m - 20 q        expected points of answering with the official sigma bands; the frame is answered iff E > 0
plus main's safety rule: no answer without a position or when no candidate was checked (v_n_checked < 1).

Features (all self-normalised: sigma units, ratios, per-frame statistics):
    V5 ("ag")   coarse_v0 + verify_v0 (main's gate groups) + agreement of the precision chain's positions (consensus passes, recentre,
                refine, PnP vs anchor) in sigma units
    V7 ("all")  V5 + score statistics of the coarse candidate list (Weibull meta-recognition, separation, ratio spread, NQC,
                score-weighted spatial spread) + a-contrario significance of the chosen candidate's inliers
Every constant below is fixed a priori (none was tuned on any frame set). Hyperparameters = main's gate recipe.

    gate = VAGate("all").fit(X, band)           # X = build_X(per_image, "all"), band = sigma band index 0..4 (4 = > 8 sigma)
    E = gate.score(X); answer = decide(E, per_image)
"""
import json
import re

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import gammaln
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import StratifiedKFold

from geoloc.confidence.features import feature_frame

HGB = dict(max_depth=3, learning_rate=0.05, max_iter=300, min_samples_leaf=20, l2_regularization=1.0)   # main's gate recipe
BASE_GROUPS = ["coarse_v0", "verify_v0"]
POINTS = np.array([10, 6, 3, 0, -20], float)      # official sigma bands: <= 1, 1-2, 2-4, 4-8, > 8 sigma
WRONG = 4
VARIANTS = {"v5": "ag", "v7": "all"}

K_TOP = 20             # coarse candidates used by the score statistics
EVT_TAIL = 15          # non-match scores (ranks 2..16) fitted by the Weibull
P0_RADIUS_PX = 3.0     # a contrario: chance that a random match falls within 3 px of the model ...
IMG_AREA_PX = 640 * 512  # ... in a 640 x 512 frame


# ---- inputs -----------------------------------------------------------------------------------------------------------------------

def signals(per_image: pd.DataFrame) -> pd.DataFrame:
    """The gate's signals frame from a bench per_image table: sig_X -> X, plus sigma_m."""
    s = per_image[[c for c in per_image.columns if c.startswith("sig_")]].copy()
    s.columns = [c[4:] for c in s.columns]
    s["sigma_m"] = per_image["sigma_m"].to_numpy(float)
    return s


def _num(S, c):
    return pd.to_numeric(S[c], errors="coerce").to_numpy(float) if c in S else np.full(len(S), np.nan)


def _dist(ae, an, be, bn):
    return np.hypot(np.asarray(ae, float) - np.asarray(be, float), np.asarray(an, float) - np.asarray(bn, float))


def agreement(S: pd.DataFrame) -> pd.DataFrame:
    """Self-consistency of the answer (Slice-Loc / UASTHN idea): distances between the precision chain's positions, in sigma units."""
    sg = S["sigma_m"].to_numpy(float)
    g = lambda c: _num(S, c)  # noqa: E731
    out = {
        "ag_consensus_spread_sigma": g("v_consensus_spread_m") / sg,
        "ag_ref_move_sigma": g("v_prec_ref_move_m") / sg,
        "ag_rc_shift_sigma": g("v_prec_rc_shift_m") / sg,
        "ag_raw_final_sigma": _dist(g("v_prec_raw_e"), g("v_prec_raw_n"), g("v_prec_final_e"), g("v_prec_final_n")) / sg,
        "ag_cs_final_sigma": _dist(g("v_prec_cs_e"), g("v_prec_cs_n"), g("v_prec_final_e"), g("v_prec_final_n")) / sg,
        "ag_anchor_pnp_sigma": _dist(g("v_anchor_e"), g("v_anchor_n"), g("v_pnp_e"), g("v_pnp_n")) / sg,
        "ag_cs_used": g("v_prec_cs_used"),
        "ag_cs_skipped": g("v_prec_cs_skipped"),
        "ag_rc_verified": g("v_prec_rc_verified"),
    }
    cs = [_dist(g(f"v_prec_cs{j}_ref_e"), g(f"v_prec_cs{j}_ref_n"), g("v_prec_final_e"), g("v_prec_final_n")) / sg for j in (1, 2)]
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            # Row by row: the largest distance of the consensus passes that ran on THIS frame (NaN when none ran). It used to need every
            # pass column to have a value somewhere in the table, so one served frame (a one-row table) whose pass 2 was skipped got NaN
            # where the same frame inside the 2000-row fit table got pass 1's distance. Same values as before on any table where each
            # pass ran on at least one frame (every fit and replay table so far).
            out["ag_cs_pass_max_sigma"] = np.nanmax(np.vstack(cs), axis=0)
            inl = np.vstack([g(f"v_prec_cs{j}_inliers") for j in (1, 2)])
            out["ag_cs_inlier_min_ratio"] = np.nanmin(inl, axis=0) / np.maximum(g("v_inliers"), 1)
    return pd.DataFrame(out, index=S.index).replace([np.inf, -np.inf], np.nan)


def _cands(js):
    try:
        c = json.loads(js) if isinstance(js, str) else js
        return c if isinstance(c, list) else []
    except (ValueError, TypeError):
        return []


def score_stats(candidates, sigma_m) -> pd.DataFrame:
    """Statistics of the coarse candidate list (rank order; dicts with score, e, n, fused) per frame.

    ss_evt_cdf / ss_evt_logtail  Weibull fitted to the non-match scores (ranks 2..16), CDF / -log survival at the top score (Scheirer 2011)
    ss_sd   (s1 - mean(rest)) / std(rest)        ss_rs   mean(s2..s5) / s1        ss_nqc   std(top-K) / |mean(top-K)|
    ss_sue_sigma  spatial spread of the top-K places weighted by exp(-(s1 - s_k) / std), in sigma units (SUE, Zaffar 2024)
    ss_fused_gap  gap between the two best fused (DINOv2 + re-rank) scores;  ss_k  number of scores used"""
    rows = []
    for js, sigma in zip(candidates, np.asarray(sigma_m, float)):
        c = _cands(js)[:K_TOP]
        r = {k: np.nan for k in ("ss_evt_cdf", "ss_evt_logtail", "ss_sd", "ss_rs", "ss_nqc", "ss_sue_sigma", "ss_fused_gap", "ss_k")}
        s = np.array([x.get("score", np.nan) if isinstance(x, dict) else np.nan for x in c], float)
        s = s[np.isfinite(s)]
        r["ss_k"] = len(s)
        if len(s) >= 6:
            s1, rest = s[0], s[1:]
            sd_rest = rest.std()
            r["ss_sd"] = (s1 - rest.mean()) / sd_rest if sd_rest > 0 else np.nan
            r["ss_rs"] = float(np.mean(rest[:4] / s1)) if s1 > 0 else np.nan
            r["ss_nqc"] = s.std() / abs(s.mean()) if s.mean() != 0 else np.nan
            tail = rest[:EVT_TAIL]
            lo = tail.min() - 1e-6
            try:
                shape, _, scale = stats.weibull_min.fit(tail - lo, floc=0)
                r["ss_evt_cdf"] = float(stats.weibull_min.cdf(s1 - lo, shape, 0, scale))
                r["ss_evt_logtail"] = float(-stats.weibull_min.logsf(s1 - lo, shape, 0, scale))
            except Exception:  # noqa: BLE001 - degenerate tail: leave NaN
                pass
            e = np.array([x.get("e", np.nan) for x in c[:len(s)]], float)
            n = np.array([x.get("n", np.nan) for x in c[:len(s)]], float)
            tau = s.std() if s.std() > 0 else 1.0
            w = np.exp(-(s1 - s) / tau)
            w /= w.sum()
            me, mn = (w * e).sum(), (w * n).sum()
            r["ss_sue_sigma"] = float(np.sqrt((w * ((e - me) ** 2 + (n - mn) ** 2)).sum()) / sigma)
        f = np.array([x.get("fused", np.nan) if isinstance(x, dict) else np.nan for x in c], float)
        f = np.sort(f[np.isfinite(f)])[::-1]
        if len(f) >= 2:
            r["ss_fused_gap"] = f[0] - f[1]
        rows.append(r)
    return pd.DataFrame(rows)


def acontrario(S: pd.DataFrame) -> pd.DataFrame:
    """log10 NFA = log10(n_checked) + log10 C(n, 4) + log10 P(Bin(n - 4, p0) >= k - 4), k inliers of n matches (lower = more significant);
    ac_log_nfa_gap = the runner-up candidate's log NFA minus the chosen one's (same n: an approximation)."""
    k, n, nc, k2 = _num(S, "v_inliers"), _num(S, "v_matches"), _num(S, "v_n_checked"), _num(S, "v_inliers_2nd")
    p0 = np.pi * P0_RADIUS_PX ** 2 / IMG_AREA_PX

    def lnfa(k, n):
        out = np.full(len(k), np.nan)
        ok = np.isfinite(k) & np.isfinite(n) & (n >= 5) & (k >= 4)
        kk, nn = k[ok], n[ok]
        log_c = (gammaln(nn + 1) - gammaln(5) - gammaln(nn - 3)) / np.log(10)
        out[ok] = np.log10(np.maximum(nc[ok], 1)) + log_c + stats.binom.logsf(kk - 5, nn - 4, p0) / np.log(10)
        return out

    a, b = lnfa(k, n), lnfa(k2, n)
    return pd.DataFrame({"ac_log_nfa": a, "ac_log_nfa_gap": b - a}, index=S.index)


TIMING = re.compile(r"(^|_)time(_|$)|^t_|_t_\w*_s$|(^|_)seconds$")   # wall-clock features: v_time_chosen_s, v_time_s, v_prec_t_*_s, ...


def timing_columns(X: pd.DataFrame) -> list[str]:
    """The wall-clock (timing) columns of a feature table: hardware-dependent, so a gate fitted with --no-timing never reads them."""
    return [c for c in X.columns if TIMING.search(c)]


def build_X(per_image: pd.DataFrame, which: str) -> pd.DataFrame:
    """Feature table of a bench per_image table: 'ag' (V5) or 'all' (V7, also needs the dino_candidates column)."""
    S = signals(per_image)
    X = feature_frame(S, BASE_GROUPS).join(agreement(S))
    if which == "all":
        cand = per_image["dino_candidates"] if "dino_candidates" in per_image else [None] * len(per_image)
        ss = score_stats(cand, per_image["sigma_m"]).set_index(per_image.index)
        X = X.join(ss).join(acontrario(S))
    elif which != "ag":
        raise ValueError(f"features {which!r}: expected 'ag' (V5) or 'all' (V7)")
    return X


# ---- model ------------------------------------------------------------------------------------------------------------------------

def _ivap(s_cal, y_cal, s_test):
    """Inductive Venn-Abers merged to one probability: p = p1 / (1 - p0 + p1) (Vovk et al. 2015)."""
    p0, p1 = np.empty(len(s_test)), np.empty(len(s_test))
    for i, s in enumerate(s_test):
        for lab, arr in ((0, p0), (1, p1)):
            ir = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
            ir.fit(np.append(s_cal, s), np.append(y_cal, lab))
            arr[i] = ir.predict([s])[0]
    g1 = np.clip(p1, 1e-6, 1)
    g0 = np.clip(1 - p0, 1e-6, 1)
    return g1 / (g0 + g1)


class VAGate:
    def __init__(self, features: str = "all"):
        self.features = features
        self.cols: list[str] = []

    def fit(self, X: pd.DataFrame, band) -> "VAGate":
        band = np.asarray(band, int)
        y = (band == WRONG).astype(int)
        self.cols = list(X.columns)
        Xa = X.to_numpy(float)
        self.folds = []
        for tr, ca in StratifiedKFold(5, shuffle=True, random_state=0).split(Xa, y):
            m = HistGradientBoostingClassifier(**HGB, random_state=0).fit(Xa[tr], y[tr])
            self.folds.append((m, m.predict_proba(Xa[ca])[:, 1], y[ca]))
        ok = band < WRONG
        self.reg = HistGradientBoostingRegressor(**HGB, random_state=0).fit(Xa[ok], POINTS[band[ok]])
        return self

    def q(self, X: pd.DataFrame) -> np.ndarray:
        """P(> 8 sigma) per frame: mean log-odds of the 5 per-fold Venn-Abers probabilities."""
        Xa = X.reindex(columns=self.cols).to_numpy(float)
        p = np.clip(np.array([_ivap(s_cal, y_cal, m.predict_proba(Xa)[:, 1]) for m, s_cal, y_cal in self.folds]), 1e-6, 1 - 1e-6)
        lo = np.mean(np.log(p / (1 - p)), axis=0)
        return 1 / (1 + np.exp(-lo))

    def m(self, X: pd.DataFrame) -> np.ndarray:
        return np.clip(self.reg.predict(X.reindex(columns=self.cols).to_numpy(float)), 0, 10)

    def score(self, X: pd.DataFrame) -> np.ndarray:
        """E = (1 - q) m - 20 q: expected points of answering; answer iff > 0."""
        q = self.q(X)
        return (1 - q) * self.m(X) + POINTS[WRONG] * q


def decide(E, per_image: pd.DataFrame, require_verified: bool = False) -> np.ndarray:
    """Answer iff E > 0, the frame has a position and at least one candidate was checked (main's decide.min_candidates_checked: 1);
    with require_verified (decide.require_verified) also only when a candidate verified (v_verified >= 1)."""
    S = signals(per_image)
    nc = pd.to_numeric(S["v_n_checked"], errors="coerce").fillna(0).to_numpy(float) if "v_n_checked" in S else np.zeros(len(S))
    has_pos = per_image["has_position"].to_numpy(bool) if "has_position" in per_image else np.ones(len(S), bool)
    out = (np.asarray(E) > 0) & has_pos & (nc >= 1)
    if require_verified:
        out &= _num(S, "v_verified") >= 1
    return out


def load(path):
    """{model: VAGate, variant, features, ...} written by scripts/gate_va/fit_gate_va.py; refuses another scikit-learn major.minor."""
    import joblib
    import sklearn
    d = joblib.load(path)
    have, want = sklearn.__version__.split(".")[:2], str(d.get("scikit_learn", "")).split(".")[:2]
    if have != want:
        raise RuntimeError(f"{path} was fitted with scikit-learn {d.get('scikit_learn')}, this environment has {sklearn.__version__}")
    return d
