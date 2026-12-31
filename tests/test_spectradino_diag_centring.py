"""T0 diagnostic (geoloc/train/spectradino/diag_centring.py): the statistics on constructed cases, the
stage function against the pipeline's own encode_canvases, the placement score, the split rule."""

import numpy as np
import pytest
import torch

from geoloc.coarse.query import center_cells, encode_canvases
from geoloc.coarse.stats import MapStats, StatsTransform
from geoloc.offline.features import PCA, IdentityPCA
from geoloc.train.spectradino import data as D
from geoloc.train.spectradino import diag_centring as T

RNG = np.random.default_rng(0)


def test_shared_share_is_one_for_identical_tokens_and_zero_for_centred():
    x = np.tile(RNG.normal(size=(1, 16)), (20, 1))
    assert T.shared_share(x) == pytest.approx(1.0)
    y = RNG.normal(size=(500, 16))
    assert T.shared_share(y - y.mean(0)) == pytest.approx(0.0, abs=1e-9)


def test_eff_dim_is_one_for_rank_one_and_large_for_isotropic():
    u = RNG.normal(size=16)
    assert T.eff_dim(RNG.normal(size=(200, 1)) * u) == pytest.approx(1.0, abs=1e-6)
    assert T.eff_dim(RNG.normal(size=(5000, 16))) > 14


def test_a_student_that_only_copies_the_shared_part_has_a_raw_truth_but_no_centred_truth():
    """The hypothesis in one picture: teacher = shared direction u plus a place-specific part, student = u only."""
    n, d = 40, 64
    u = np.zeros(d)
    u[0] = 1.0
    spec = np.zeros((n, d))
    spec[np.arange(n), np.arange(n) + 1] = 0.6            # token i has its own direction e_{i+1}
    t = u + spec
    s = np.tile(u, (n, 1))
    r = T.cosine_stats(s, t)
    assert r["truth_raw"] > 0.8                           # looks good on the raw cosine ...
    assert r["gap_same_raw"] == pytest.approx(0.0, abs=1e-6)   # ... but no better than a random patch
    assert r["truth_cen"] == pytest.approx(0.0, abs=1e-6)  # nothing left after centring
    assert r["gap_same_cen"] == pytest.approx(0.0, abs=1e-6)


def test_a_student_that_copies_the_teacher_has_truth_one_and_centring_widens_the_gap():
    n, d = 30, 64
    shared = 3 * RNG.normal(size=d)                       # a strong shared component: raw random cosines are high
    t = RNG.normal(size=(n, d)) + shared
    r = T.cosine_stats(t, t, partners=[RNG.normal(size=(25, d)) + shared])
    assert r["truth_raw"] == pytest.approx(1.0, abs=1e-5) and r["truth_cen"] == pytest.approx(1.0, abs=1e-5)
    assert 0.0 < r["gap_same_raw"] < r["gap_same_cen"]    # the shared part hides the gap until it is removed
    assert 0.0 < r["gap_diff_raw"] < r["gap_diff_cen"]
    assert r["rand_same_raw"] > 0.7 > abs(r["rand_same_cen"])


def test_random_control_is_the_exact_offdiagonal_mean():
    n, d = 12, 8
    s, t = RNG.normal(size=(n, d)), RNG.normal(size=(n, d))
    un = lambda x: x / np.linalg.norm(x, axis=1, keepdims=True)
    m = un(s) @ un(t).T
    r = T.cosine_stats(s, t)
    assert r["rand_same_raw"] == pytest.approx((m.sum() - np.trace(m)) / (n * (n - 1)), abs=1e-5)
    assert np.isnan(r["rand_diff_raw"])                   # no partners given


def test_stages_equal_the_pipelines_encode_canvases():
    """pipe / pipe_m1 must be what the benchmark's step 3 produces; raw384 is the no-projection pipeline."""
    R, n, p = 3, 5, 14
    canv = RNG.integers(0, 256, (R, n * p, n * p, 3), dtype=np.uint8)
    vpx = np.ones((R, n * p, n * p), bool)
    vpx[1, :, : 2 * p] = False                            # a rotated canvas with an empty strip
    base = RNG.normal(size=(R, n, n, 24)).astype(np.float32)
    enc = type("E", (), {"patch_px": p, "__call__": lambda self, tiles, masks=None, mask_mode="token": base[: len(tiles)]})()
    comps = np.linalg.qr(RNG.normal(size=(24, 8)))[0].T.astype(np.float32)
    pca = PCA(RNG.normal(size=24).astype(np.float32), comps, np.full(8, 1 / 8, np.float32), 100)
    st = MapStats(np.zeros(8), np.abs(RNG.normal(size=8)) + 0.5, np.eye(8), 10)
    m1 = StatsTransform({"stats": "m1", "center": "self"}, st)
    qcfg = {"fill": "pushpull", "min_valid_frac": 0.5, "center": "self", "erode_cells": 0}
    f_pipe, valid, _ = encode_canvases(canv, vpx, enc, pca, qcfg, None)
    f_m1, _, _ = encode_canvases(canv, vpx, enc, pca, qcfg, m1)
    f_raw, _, _ = encode_canvases(canv, vpx, enc, IdentityPCA(24), {**qcfg, "center": "none"}, None)
    got = T.stage_queries(base, valid, pca, m1)
    np.testing.assert_allclose(got["pipe"], f_pipe, atol=1e-6)
    np.testing.assert_allclose(got["pipe_m1"], f_m1, atol=1e-6)
    np.testing.assert_allclose(got["raw384"], f_raw, atol=1e-6)
    np.testing.assert_allclose(got["cen384"], center_cells(f_raw, valid), atol=1e-6)
    assert "pipe_m1" not in T.stage_queries(base, valid, pca, None)


def test_window_at_pads_outside_the_grid():
    feats = np.ones((6, 7, 4), np.float16)
    valid = np.ones((6, 7), bool)
    m, mv = T.window_at(feats, valid, -2, 5, 4)           # sticks out at the top and on the right
    assert mv.sum() == 2 * 2 and m[mv].min() == 1 and m[~mv].max() == 0
    m, mv = T.window_at(feats, valid, 1, 1, 3)
    assert mv.all()


def test_placement_score_is_the_masked_mean_cosine_of_the_best_allowed_rotation():
    n, d = 4, 6
    m = RNG.normal(size=(n, n, d)).astype(np.float32)
    m /= np.linalg.norm(m, axis=-1, keepdims=True)
    mv = np.ones((n, n), bool)
    q = np.stack([m, -m])                                 # rotation 0 matches, rotation 1 is the opposite
    qv = np.ones((2, n, n), bool)
    s, r = T.placement_score(q, qv, m, mv, 0.5)
    assert r == 0 and s == pytest.approx(1.0, abs=1e-5)
    # only a quarter of the query has map under it and 90 % overlap is required: no rotation is allowed
    mv2 = mv.copy()
    mv2[:, 1:] = False
    qv2 = qv.copy()
    qv2[1] = np.ones((n, n), bool)
    qv2[0, :, 1:] = True
    s2, r2 = T.placement_score(q, qv2, m, mv2, 0.9)
    assert r2 == -1 and np.isnan(s2)                      # no rotation reaches 90 % overlap


def test_split_rule_is_the_trainings_hash_rule():
    stems = [f"AVIID1_{i}" for i in range(3000)]
    sp = T.split_of(stems, 0.03, 0)
    assert sp == ["val" if D.is_val(s, 0.03, 0) else "train" for s in stems]
    assert 0.015 < sp.count("val") / len(sp) < 0.045
    assert sp == T.split_of(stems, 0.03, 0)                # deterministic
    assert sp != T.split_of(stems, 0.03, 1)                # the seed matters


def test_part1_image_has_every_column_the_report_reads():
    t = torch.randn(30, 16)
    row = T.part1_image(t, {"baseline": torch.randn(30, 16), "student": torch.randn(30, 16)}, [torch.randn(20, 16)])
    for enc in ("baseline", "student"):
        for m in T.P1_METRICS:
            assert np.isfinite(row[f"{enc}.{m}"])
    assert {"teacher.shared_share", "teacher.eff_dim"} <= set(row)


def test_jsonable_makes_strict_json():
    import json
    out = T.jsonable({"a": float("nan"), "b": np.float32(1.5), "c": [np.int64(2), float("inf")]})
    assert json.dumps(out, allow_nan=False) == '{"a": null, "b": 1.5, "c": [2, null]}'
