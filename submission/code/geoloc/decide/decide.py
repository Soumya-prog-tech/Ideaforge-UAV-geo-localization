"""Step 6: answer only when answering is expected to earn points.

    d = decide(P, groups, dcfg, scoring)        # P: (N, n_bands) from step 5
    pred = predictions_frame(names, lat, lon, d)   # the output CSV rows (geoloc.io.output)

Rule (docs/pipeline.md, step 6):
    E = sum_b points_b * P(band b)   e.g. 8 P(<100) + 4 P(100-250) + 2 P(250-500) - 4 P(beyond)
    (sigma mode, problem statement v2: 10 P(<=1s) + 6 P(1-2s) + 3 P(2-4s) + 0 P(4-8s) - 20 P(>8s))
    answer when E > decide.min_expected_score (0: answer exactly when it is expected to pay).
    Note: with only the two outcomes "<= 1 sigma" (+10) and "> 8 sigma" (-20), E > 0 means
    p(<= 1 sigma) > 2/3; with the metres table (+8 / -4) it was 1/3. The 4-8 sigma band costs
    nothing, so its probability only helps.
Availability floors (config scoring.min_answer_rate, {group: rate}): if a group answers less
than its floor, its unanswered images with the highest E are answered until the floor is met.
Every image gets a reason string, so each `no_match` is a logged per-image decision (rules).
The reported confidence is P(positive) = 1 - P(beyond the last bin): the probability that the
answer earns points.
"""

import numpy as np
import pandas as pd

from geoloc.confidence.features import band_points
from geoloc.io.output import COLUMNS


def expected_score(P: np.ndarray, scoring: dict) -> np.ndarray:
    """(N,) expected points of answering, from band probabilities (N, n_bands)."""
    return np.asarray(P, float) @ band_points(scoring)


def p_positive(P: np.ndarray) -> np.ndarray:
    """(N,) probability that the answer earns points: 1 - P(beyond the last bin)."""
    return 1.0 - np.asarray(P, float)[:, -1]


def verified_rule_probabilities(verified: np.ndarray, n_bands: int) -> np.ndarray:
    """Fallback without a trained model: verified -> P(first band) 0.9, else P(beyond) 1."""
    verified = np.asarray(verified, bool)
    P = np.zeros((len(verified), n_bands))
    P[verified, 0], P[verified, -1] = 0.9, 0.1
    P[~verified, -1] = 1.0
    return P


def decide(P: np.ndarray, groups, dcfg: dict, scoring: dict) -> pd.DataFrame:
    """Per image: expected_score, p_positive, group, answer, floor_applied, reason.

    groups: (N,) group labels matched against scoring.min_answer_rate (may be None)."""
    E = expected_score(P, scoring)
    pp = p_positive(P)
    th = float(dcfg["min_expected_score"])
    groups = np.asarray(groups if groups is not None else ["all"] * len(E), dtype=object)
    finite = np.isfinite(E)
    answer = finite & (E > th)
    floor = np.zeros(len(E), bool)
    reason = np.array([f"E={e:+.2f} > {th:+.2f}: answer" if a else
                       (f"E={e:+.2f} <= {th:+.2f}: no match" if f else "no confidence: no match")
                       for e, a, f in zip(E, answer, finite)], dtype=object)
    for g, rate in (scoring.get("min_answer_rate") or {}).items():
        idx = np.flatnonzero(groups == g)
        need = int(np.ceil(float(rate) * len(idx))) - int(answer[idx].sum())
        if need <= 0:
            continue
        cand = idx[~answer[idx] & finite[idx]]
        pick = cand[np.argsort(-E[cand], kind="stable")][:need]
        answer[pick] = floor[pick] = True
        for k, i in enumerate(pick, 1):
            reason[i] = (f"E={E[i]:+.2f} <= {th:+.2f}, answered for the availability floor "
                         f"{float(rate):.0%} of group {g} (#{k} by E)")
    return pd.DataFrame({"expected_score": E, "p_positive": pp, "group": groups,
                         "answer": answer, "floor_applied": floor, "reason": reason})


def predictions_frame(names, lat, lon, decisions: pd.DataFrame) -> pd.DataFrame:
    """Output rows: status matched / no_match, the position (kept on no_match rows as the
    would-be answer, which io.output allows), confidence = P(positive) in [0, 1]."""
    conf = decisions.p_positive.to_numpy(float)
    return pd.DataFrame({
        "name": list(names),
        "status": np.where(decisions.answer, "matched", "no_match"),
        "latitude": np.asarray(lat, float), "longitude": np.asarray(lon, float),
        "confidence": np.where(np.isfinite(conf), np.clip(conf, 0.0, 1.0), 0.0),
    })[COLUMNS]
