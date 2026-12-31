"""Fine matching (docs/FINE.md): planted shifts recovered by each available matcher, the transform models,
contrast and polarity options, the re-ranking rules, rescued / broken counting and the verify_v0 gate group.

Matchers whose weights or packages are missing are skipped with the reason (`pytest -rs` lists them)."""

import cv2
import numpy as np
import pandas as pd
import pytest
import yaml
from rasterio import Affine

from geoloc.confidence.features import feature_columns, feature_frame
from geoloc.eval.benchmark import load_config
from geoloc.geometry.crs import pixel_to_utm
from geoloc.verify import matchers as mt
from geoloc.verify.verify import (CandidateCheck, check_tile, contrast_enhance, fit_transform,
                                  invert_polarity, select_best, verify_signals)

GSD = 0.6
CFG = load_config("configs/default.yaml", dataset="thermal_uav")
VCFG = {**CFG["verify"], "mask_erode_px": 2, "min_matches": 8, "min_inliers": 15}


@pytest.fixture
def scoring():
    """The sigma scoring block of the shipped serve config (configs/serve/r3.yaml)."""
    return yaml.safe_load(open("configs/serve/r3.yaml"))["scoring"]


def scene(h=640, w=640, seed=0):
    """Blurred noise plus filled rectangles and discs: texture for SIFT and structure for the learned matchers."""
    rng = np.random.default_rng(seed)
    img = cv2.GaussianBlur(rng.uniform(0, 255, (h, w)).astype(np.float32), (0, 0), 3) * 0.5
    for _ in range(60):
        x, y = int(rng.integers(0, w - 60)), int(rng.integers(0, h - 60))
        v = float(rng.uniform(40, 220))
        if rng.random() < 0.5:
            cv2.rectangle(img, (x, y), (x + int(rng.integers(12, 55)), y + int(rng.integers(12, 55))), v, -1)
        else:
            cv2.circle(img, (x, y), int(rng.integers(6, 28)), v, -1)
    img = cv2.GaussianBlur(img, (0, 0), 1.2)
    return np.clip(img, 0, 255).astype(np.uint8)


def planted(shift_px=(7, -5)):
    """(query, valid, centre_px, map, map_valid, transform, true E/N of the query centre): the query is a
    crop of the map; the candidate is claimed at the map crop's position shifted by `shift_px`."""
    m = scene()
    tf = Affine(GSD, 0, 500_000.0, 0, -GSD, 3_300_000.0)
    x0, y0, w, h = 170, 190, 300, 240
    q = m[y0:y0 + h, x0:x0 + w].copy()
    true_e, true_n = pixel_to_utm(x0 + w / 2, y0 + h / 2, tf)
    return q, np.ones_like(q, bool), (w / 2, h / 2), m, np.ones_like(m, bool), tf, true_e, true_n


def _matcher_or_skip(name):
    try:
        return mt.make_matcher({**VCFG, "matcher": name}, device="cpu")
    except (mt.MatcherUnavailable, ImportError, OSError) as e:
        pytest.skip(f"{name} not available: {e}")


# ---- matchers ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["sift", "superpoint_lightglue", "loftr", "minima_loftr", "minima_xoftr", "xoftr"])
@pytest.mark.parametrize("model", ["similarity", "homography"])
def test_planted_shift_is_recovered_within_1_m(name, model):
    matcher = _matcher_or_skip(name)
    q, qv, centre, m, mv, tf, te, tn = planted()
    c = CandidateCheck(1, te + 30.0, tn - 20.0, 0.5, 0.0)          # a coarse peak 36 m off
    check_tile(q, qv, centre, m, mv, tf, matcher, {**VCFG, "model": model}, c)
    assert c.verified and c.plausible, (name, c.n_matches, c.n_inliers)
    assert np.hypot(c.e_ref - te, c.n_ref - tn) < 1.0, (name, np.hypot(c.e_ref - te, c.n_ref - tn))
    assert abs(c.shift_m - np.hypot(30.0, 20.0)) < 1.0


def test_unavailable_matchers_are_listed_with_a_reason():
    status = mt.matcher_status(VCFG)
    assert set(status) == set(mt.MATCHERS) | set(mt.UNAVAILABLE)
    for name, reason in mt.UNAVAILABLE.items():
        ok, why = status[name]
        assert not ok and reason in why
        with pytest.raises(mt.MatcherUnavailable, match=name):
            mt.make_matcher({**VCFG, "matcher": name})
    assert status["sift"][0]
    assert sorted(n for n, (ok, _) in status.items() if ok) == sorted(
        n for n, (ok, _) in status.items() if n not in mt.UNAVAILABLE and ok)
    unknown = {**VCFG, "matcher": "nope"}
    with pytest.raises(ValueError, match="unknown matcher"):
        mt.make_matcher(unknown)


def test_minima_loftr_needs_its_local_weights(tmp_path):
    with pytest.raises(mt.MatcherUnavailable, match="not found"):
        mt.make_matcher({**VCFG, "matcher": "minima_loftr",
                         "minima_loftr": {"weights": str(tmp_path / "missing.ckpt")}}, device="cpu")


# ---- transform models ---------------------------------------------------------------------------------

def _points(n=80, shift=(12.0, -7.0), outliers=20, seed=1):
    rng = np.random.default_rng(seed)
    pq = rng.uniform(0, 300, (n, 2))
    pm = pq + np.array(shift) + rng.normal(0, 0.3, (n, 2))
    pm[:outliers] = rng.uniform(0, 600, (outliers, 2))
    return pq.astype(np.float32), pm.astype(np.float32)


@pytest.mark.parametrize("model", ["homography", "affine", "similarity"])
def test_fit_transform_recovers_a_shift_with_outliers(model):
    pq, pm = _points()
    H, inl = fit_transform(pq, pm, VCFG["ransac"], model)
    assert H is not None and 55 <= inl.sum() <= 62 and not inl[:20].mean() > 0.2
    (x, y) = (H @ np.array([150.0, 100.0, 1.0]))[:2]
    assert abs(x - 162.0) < 1.0 and abs(y - 93.0) < 1.0
    if model == "similarity":
        assert np.allclose(H[2], [0, 0, 1]) and abs(np.linalg.det(H[:2, :2]) - 1) < 0.02
    assert fit_transform(pq[:2], pm[:2], VCFG["ransac"], model) == (None, None)


def test_fit_transform_rejects_an_unknown_model():
    pq, pm = _points()
    with pytest.raises(ValueError, match="verify.model"):
        fit_transform(pq, pm, VCFG["ransac"], "projective")


# ---- contrast and polarity ----------------------------------------------------------------------------

def test_contrast_enhance_clahe_keeps_the_invalid_pixels_black():
    g = scene(120, 160)
    g = (g * 0.2 + 90).astype(np.uint8)                                  # a low-contrast tile
    valid = np.ones_like(g, bool)
    valid[:, :20] = False
    g[~valid] = 0
    assert contrast_enhance(g, valid, {"contrast": "none"}) is g
    out = contrast_enhance(g, valid, {"contrast": "clahe", "clahe": {"clip": 3.0, "tile": 4}})
    assert (out[~valid] == 0).all() and out[valid].std() > 1.5 * g[valid].std()
    with pytest.raises(ValueError, match="verify.contrast"):
        contrast_enhance(g, valid, {"contrast": "gamma"})


def test_invert_polarity_flips_only_valid_pixels():
    g = np.array([[0, 100], [255, 50]], np.uint8)
    valid = np.array([[False, True], [True, True]])
    assert invert_polarity(g, valid).tolist() == [[0, 155], [0, 205]]


class InvertedOnlyMatcher(mt.Matcher):
    """Finds the planted correspondences only when the query is inverted (mean above 127)."""

    name = "fake"

    def __init__(self, shift_px):
        super().__init__({"mask_erode_px": 0})
        self.shift = np.array(shift_px, float)
        self.calls = []

    def match(self, q, qv, m, mv):
        self.calls.append(float(q[qv].mean()))
        rng = np.random.default_rng(0)
        pq = rng.uniform(40, 200, (60, 2))
        if q[qv].mean() > 127:
            return (pq.astype(np.float32), (pq + self.shift).astype(np.float32), np.ones(60, np.float32))
        return pq[:5].astype(np.float32), (pq[:5] + rng.uniform(0, 80, (5, 2))).astype(np.float32), np.ones(5, np.float32)


def test_polarity_both_keeps_the_better_result_and_records_it():
    q = np.full((200, 300), 60, np.uint8)                              # dark query: only the inverted tile is bright
    qv, m, mv = np.ones_like(q, bool), np.zeros((400, 500), np.uint8), np.ones((400, 500), bool)
    tf = Affine(GSD, 0, 500_000.0, 0, -GSD, 3_300_000.0)
    def run(polarity):
        mm, c = InvertedOnlyMatcher((100, 50)), CandidateCheck(1, 500_000.0 + 150 * GSD, 3_300_000.0 - 100 * GSD, 0.5, 0.0)
        check_tile(q, qv, (150, 100), m, mv, tf, mm, {**VCFG, "polarity": polarity, "model": "similarity"}, c)
        return c, mm
    c, mm = run("normal")
    assert not c.verified and c.polarity == "normal" and len(mm.calls) == 1
    c, mm = run("both")
    assert c.verified and c.polarity == "inverted" and len(mm.calls) == 2 and mm.calls[0] < 127 < mm.calls[1]
    assert abs(c.shift_m - np.hypot(100, 50) * GSD) < 0.5
    with pytest.raises(ValueError, match="verify.polarity"):
        run("sideways")


# ---- re-ranking rules ---------------------------------------------------------------------------------

def _ck(rank, inliers, verified=True, ratio=0.5, polarity="normal", plausible=True):
    c = CandidateCheck(rank, 0.0, 0.0, 0.5, 0.0)
    c.n_inliers, c.inlier_ratio, c.verified, c.plausible, c.polarity = inliers, ratio, verified, plausible, polarity
    c.n_matches = max(inliers, 1)
    return c


def test_rerank_rules_on_a_fake_candidate_table():
    checks = [_ck(1, 20), _ck(2, 30), _ck(3, 45), _ck(4, 80, verified=False)]
    assert select_best(checks, {"rerank": "inliers"}) == 2            # most inliers among the verified
    assert select_best(checks) == 2                                   # the default is inliers
    assert select_best(checks, {"rerank": "coarse"}) == 0             # the top-1, only refined
    assert select_best(checks, {"rerank": "margin", "rerank_factor": 2.0}) == 2    # 45 >= 2 x 20
    assert select_best(checks, {"rerank": "margin", "rerank_factor": 2.5}) == 0    # 45 < 50: stay with the top-1
    assert select_best(checks, {"rerank": "margin"}) == 2             # the default factor is 2
    # the top-1 did not verify: coarse gives nothing, margin and inliers take the best verified one
    weak = [_ck(1, 5, verified=False), _ck(2, 22), _ck(3, 30)]
    assert select_best(weak, {"rerank": "coarse"}) is None
    assert select_best(weak, {"rerank": "margin"}) == 2 == select_best(weak, {"rerank": "inliers"})
    # nothing verified: no choice under any rule; ties go to the better coarse rank
    none = [_ck(1, 3, verified=False), _ck(2, 4, verified=False)]
    assert all(select_best(none, {"rerank": r}) is None for r in ("inliers", "coarse", "margin"))
    assert select_best([_ck(1, 30), _ck(2, 30)], {"rerank": "inliers"}) == 0
    with pytest.raises(ValueError, match="verify.rerank"):
        select_best(checks, {"rerank": "best"})


def test_signals_for_the_gate_report_reranking_polarity_and_candidate_ratios():
    checks = [_ck(1, 20, ratio=0.30), _ck(2, 45, ratio=0.60, polarity="inverted"), _ck(3, 9, verified=False, ratio=0.10, plausible=False)]
    s = verify_signals(checks, 1)
    assert s["v_reranked"] == 1.0 and s["v_polarity"] == 1.0 and s["v_rank"] == 2 and s["v_n_plausible"] == 2
    assert s["v_ratio_best_second"] == pytest.approx((0.60 + 0.01) / (0.30 + 0.01))
    kept = verify_signals(checks, 0)
    assert kept["v_reranked"] == 0.0 and kept["v_polarity"] == 0.0
    assert verify_signals(checks, None)["v_reranked"] == 0.0           # nothing chosen: not re-ranked
    assert np.isnan(verify_signals([checks[0]], 0)["v_ratio_best_second"])      # one candidate: no second best


# ---- rescued / broken and the fine module -------------------------------------------------------------


# ---- the verify_v0 gate group ------------------------------------------------------------------------------

def test_verify_v0_group_is_new_and_leaves_the_old_groups_alone():
    from geoloc.confidence.features import GROUPS
    cols = feature_columns(["verify_v0"])
    for c in ("v_inliers", "v_inlier_ratio", "v_ratio_best_second", "v_reproj_px", "v_plausible", "v_shift_sigma",
              "v_reranked", "v_rank", "v_polarity", "v_time_chosen_s", "v_verified"):
        assert c in cols, c
    assert GROUPS["verify"][:3] == ["v_verified", "v_n_verified", "v_inliers"] and "v_reranked" not in GROUPS["verify"]
    sig = pd.DataFrame({"v_inliers": [30, 3], "v_shift_m": [8.0, 80.0], "sigma_m": [8.0, 8.0], "v_inlier_ratio": [0.6, 0.1]})
    X = feature_frame(sig, ["verify_v0"])
    assert X.v_shift_sigma.tolist() == [1.0, 10.0] and X.v_inliers.iloc[0] == pytest.approx(np.log1p(30))
    assert X.v_reranked.isna().all()                                    # an absent signal stays NaN
    with pytest.raises(ValueError, match="sigma_m"):
        feature_frame(sig.drop(columns="sigma_m"), ["verify_v0"])


# ---- notebook helpers (geoloc/viz/fine.py) --------------------------------------------------------------------

def test_pick_frames_finds_the_four_cases(scoring):
    from geoloc.viz.fine import pick_frames
    df = pd.DataFrame({"name": list("hgfedcba"),
                       "coarse_err_sigma": [0.5, 0.4, 9.0, 12.0, 9.0, 0.5, 20.0, 0.3],
                       "err_score": [0.6, 0.5, 0.7, 15.0, 30.0, 40.0, 25.0, 0.2],
                       "day_night": ["day", "day", "day", "night", "night", "day", "night", "day"],
                       "answer_oof": [True, True, True, False, True, True, False, True]})
    got = pick_frames(df, scoring)
    # sorted by name: a (0.3 -> 0.2) right, b (20 -> 25) night wrong + rejected, c (0.5 -> 40) broken, ...
    assert got == {"right": "a", "rescued": "f", "wrong_night": "b", "rejected": "b"}
    assert pick_frames(df.assign(err_score=0.5, coarse_err_sigma=0.5, answer_oof=True), scoring) == {
        "right": "a", "rescued": None, "wrong_night": None, "rejected": None}


def test_plot_matches_draws_a_debug_check_and_refuses_one_without_tiles():
    import matplotlib.pyplot as plt
    from geoloc.viz.fine import plot_matches
    q, qv, centre, m, mv, tf, te, tn = planted()
    c = CandidateCheck(1, te + 20.0, tn, 0.5, 0.0)
    check_tile(q, qv, centre, m, mv, tf, mt.make_matcher({**VCFG, "matcher": "sift"}), VCFG, c, debug=True)
    with pytest.raises(ValueError, match="debug=True"):
        plot_matches(c)
    c.debug.update({"query": q, "query_valid": qv, "map": m, "map_valid": mv, "query_centre_px": centre})
    fig = plot_matches(c, title="planted")
    assert "inliers" in fig.axes[0].get_title() and len(fig.axes[0].lines) > 10
    plt.close(fig)


def test_matcher_table_is_percent_and_one_line_per_run():
    from geoloc.viz.fine import matcher_table
    rows = pd.DataFrame({"exp_id": ["EXP-014", "EXP-016"], "matcher": ["superpoint_lightglue", "minima_loftr"],
                         "fine_hit1_1s_after": ["0.7312", "0.7871"], "fine_hit1_1s_coarse": ["0.7318", "0.7318"],
                         "rescued_n": ["12", "40"], "broken_n": ["9", "3"], "acc_score_decide": ["0.6012", "0.6544"],
                         "t_candidate_median_s": ["0.31", "0.12"]})
    t = matcher_table(rows, {"EXP-016": "MINIMA-LoFTR"})
    assert t.shape[0] == 2 and t.loc[1, "matcher"] == "MINIMA-LoFTR" and t.loc[0, "matcher"] == "superpoint_lightglue"
    assert t.loc[1, "answer ≤1σ"] == 78.7 and t.loc[1, "accuracy score (gate)"] == 65.4
    assert t.loc[0, "rescued"] == 12 and np.isnan(t.loc[0, "s per image"])           # absent columns are NaN


