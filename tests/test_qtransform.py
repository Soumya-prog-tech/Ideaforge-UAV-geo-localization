"""Query-side transforms beyond M1 (geoloc/coarse/qtransform.py and their hooks in coarse.query.stats)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from geoloc.coarse import qtransform as qt
from geoloc.coarse.query import center_cells
from geoloc.coarse.stats import (MapStats, StatsTransform, apply_query_stats, bind_stats, settings,
                                 transform_files)

RNG = np.random.default_rng(0)
D = 16

# Two tests read the transforms fitted by scripts/t1_fit.py (outputs/ is git-ignored, so a fresh clone has none).
_FITTED = Path("outputs/query_transforms/dinov2/nce_place_384")
needs_fitted = pytest.mark.skipif(not _FITTED.is_dir(), reason=f"{_FITTED} is absent: the fitted query transforms are produced by scripts/t1_fit.py and are not in git")


def canvases(R=3, n=9):
    f = RNG.normal(size=(R, n, n, D)).astype(np.float32) * np.linspace(0.3, 2.0, D, dtype=np.float32)
    f /= np.linalg.norm(f, axis=-1, keepdims=True)
    v = np.ones((R, n, n), bool)
    if R > 1:
        v[1, :3] = False
    f[~v] = 0
    return center_cells(f, v), v


def map_stats():
    x = RNG.normal(size=(5000, D)) * np.linspace(0.5, 1.5, D)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    mu, cov = x.mean(0), np.cov(x.T, bias=True)
    return MapStats(mu, np.sqrt(np.diag(cov)), cov, len(x))


def tr(mode, **kw):
    return StatsTransform({"center": "self", "stats": mode, **kw}, map_stats())


def test_coral_with_full_shrinkage_is_m1():
    """s = 1 keeps only the variances: W = diag(sigma_map / sigma_q), exactly M1's per-dimension scaling."""
    f, v = canvases()
    st = map_stats()
    m1 = StatsTransform({"center": "self", "stats": "m1"}, st)
    co = StatsTransform({"center": "self", "stats": "coral_frame", "coral_shrink": 1.0}, st)
    np.testing.assert_allclose(apply_query_stats(f, v, co), apply_query_stats(f, v, m1), atol=2e-5)


def test_coral_without_shrinkage_matches_the_map_covariance_of_the_canvas():
    """After W the canvas's covariance (before re-normalisation) is the map's: W Cq W^T = Cm."""
    f, v = canvases(R=1, n=25)
    st = map_stats()
    cells = f[0][v[0]].astype(np.float64)
    W = qt.coral_matrix(qt.cov_of(cells), st.cov, 0.0, 1e-6)
    np.testing.assert_allclose(W @ qt.cov_of(cells) @ W.T, st.cov, atol=1e-8)


def test_apply_affine_renormalises_and_keeps_invalid_cells_zero():
    f, v = canvases()
    W = RNG.normal(size=(D, D))
    out = qt.apply_affine(f, v, W, RNG.normal(size=D))
    assert np.allclose(np.linalg.norm(out[v], axis=-1), 1, atol=1e-5) and not out[~v].any()
    ident = qt.apply_affine(f, v, np.eye(D))
    np.testing.assert_allclose(ident[v], f[v] / np.linalg.norm(f[v], axis=-1, keepdims=True), atol=1e-5)


def test_fitted_modes_are_served_by_the_frames_area(tmp_path):
    d = tmp_path / "ridge"
    qt.save_affine(d / "fold_0.npz", np.eye(D), np.zeros(D), {"fold": 0, "held_out": "cityA"})
    qt.save_affine(d / "fold_1.npz", 2 * np.eye(D), np.ones(D), {"fold": 1, "held_out": "cityB"})
    qt.save_affine(d / "all.npz", np.eye(D), np.zeros(D), {"fold": "all"})
    (d / "folds.json").write_text('{"cityA": 0, "cityB": 1}')
    t = tr("ridge", transform_dir=str(d))
    f, v = canvases()
    with pytest.raises(RuntimeError, match="bind"):
        apply_query_stats(f, v, t)
    a, b = bind_stats(t, pd.Series({"region_group": "cityA"})), bind_stats(t, pd.Series({"area": "cityB"}))
    assert not np.allclose(apply_query_stats(f, v, a), apply_query_stats(f, v, b))
    with pytest.raises(KeyError, match="no fitted fold"):
        bind_stats(t, pd.Series({"region_group": "cityZ"}))
    allt = bind_stats(tr("ridge", transform_dir=str(d), transform_fold="all"), pd.Series({"region_group": "cityZ"}))
    np.testing.assert_allclose(apply_query_stats(f, v, allt)[v], qt.apply_affine(f, v, np.eye(D))[v], atol=1e-6)
    assert {p.name for p in transform_files({"query": {"stats": "ridge", "center": "self", "transform_dir": str(d)}})} \
        == {"fold_0.npz", "fold_1.npz"}


def test_unchanged_modes_ignore_binding_and_settings_validate():
    t = tr("m1")
    assert bind_stats(t, pd.Series({"region_group": "x"})) is t and bind_stats(None, None) is None
    assert transform_files({"query": {"stats": "m1", "center": "self"}}) == []
    with pytest.raises(ValueError, match="coral_shrink"):
        settings({"center": "self", "stats": "coral_frame", "coral_shrink": 1.5})
    with pytest.raises(ValueError, match="transform_fold"):
        settings({"center": "self", "stats": "ridge", "transform_fold": "sub_flight"})


# ---- nce_place_384: the transform of the raw tokens, before the map's PCA -------------------------------

C384, P, NC = 24, 2, 4


class _Enc:
    """Stand-in for the encoder: fixed tokens (R, n, n, C) whatever the canvases are."""
    patch_px = P

    def __init__(self, tok):
        self.tok = tok

    def __call__(self, filled, masks=None, mask_mode=None):
        return self.tok[:len(filled)]


def _pre_setup(tmp_path, W, b):
    from geoloc.offline.features import fit_pca
    rng = np.random.default_rng(5)
    pca = fit_pca(rng.normal(size=(400, C384)) * np.linspace(3, 0.3, C384), D)
    tok = rng.normal(size=(2, NC, NC, C384)).astype(np.float32)
    canv = rng.integers(0, 255, size=(2, NC * P, NC * P, 3), dtype=np.uint8)
    vpx = np.ones((2, NC * P, NC * P), bool)
    vpx[1, :P] = False
    d = tmp_path / "nce_place_384"
    qt.save_affine(d / "all.npz", W, b, {"variant": "nce_place_384", "held_out": None})
    (d / "folds.json").write_text("{}")
    q = {"fill": "zero", "center": "self", "min_valid_frac": 0.5, "stats": "nce_place_384",
         "transform_dir": str(d), "transform_fold": "all"}
    ms = map_stats()                    # one MapStats for the transform and its M1 reference
    st = StatsTransform(q, ms).bind(pd.Series({"area": "a"}))
    return pca, tok, canv, vpx, q, st, ms


def test_apply_pre_identity_and_centred_shift(tmp_path):
    t = RNG.normal(size=(2, 3, 3, 5)).astype(np.float32)
    v = np.ones((2, 3, 3), bool)
    v[1, 0] = False
    np.testing.assert_allclose(qt.apply_pre(t, v, np.eye(5), np.zeros(5)), t, atol=1e-5)
    b = RNG.normal(size=5)
    np.testing.assert_allclose(qt.apply_pre(t, v, np.eye(5), b), t + b.astype(np.float32), atol=1e-5)


def test_nce_place_384_identity_equals_m1_through_encode_canvases(tmp_path):
    from geoloc.coarse.query import encode_canvases
    pca, tok, canv, vpx, q, st, ms = _pre_setup(tmp_path, np.eye(C384), np.zeros(C384))
    m1 = StatsTransform({**q, "stats": "m1"}, ms)
    a, va, _ = encode_canvases(canv, vpx, _Enc(tok), pca, q, st)
    b, vb, _ = encode_canvases(canv, vpx, _Enc(tok), pca, {**q, "stats": "m1"}, m1)
    assert (va == vb).all()
    np.testing.assert_allclose(a, b, atol=1e-5)


def test_nce_place_384_acts_before_the_pca(tmp_path):
    """With W != I the result is: transform the tokens, project, L2, centre, M1 - not a transform of the projected cells."""
    from geoloc.coarse.query import encode_canvases
    rng = np.random.default_rng(9)
    W = np.eye(C384) + 0.2 * rng.normal(size=(C384, C384))
    b = 0.1 * rng.normal(size=C384)
    pca, tok, canv, vpx, q, st, ms = _pre_setup(tmp_path, W, b)
    out, valid, _ = encode_canvases(canv, vpx, _Enc(tok), pca, q, st)
    t2 = qt.apply_pre(tok, valid, W, b)
    f = (t2 - pca.mean) @ pca.components.T
    f /= np.maximum(np.linalg.norm(f, axis=-1, keepdims=True), 1e-12)
    f[~valid] = 0
    ref = apply_query_stats(center_cells(f, valid), valid, StatsTransform({**q, "stats": "m1"}, ms))
    np.testing.assert_allclose(out, ref, atol=1e-5)
    assert np.all(out[~valid] == 0)


# ---- nce_place_384+coral_frame: the token transform, then CORAL instead of M1 -------------------------------

COMB = "nce_place_384+coral_frame"


def _comb_setup(tmp_path, W, b, shrink=0.1):
    pca, tok, canv, vpx, q, _, ms = _pre_setup(tmp_path, W, b)
    q = {**q, "stats": COMB, "coral_shrink": shrink}
    return pca, tok, canv, vpx, q, StatsTransform(q, ms).bind(pd.Series({"area": "a"})), ms


@needs_fitted
def test_combined_mode_is_registered_and_reads_the_nce_place_384_folder(tmp_path):
    assert COMB in qt.PRE_MODES and COMB in qt.FITTED_MODES and qt.fit_variant(COMB) == "nce_place_384"
    assert qt.post_mode(COMB) == "coral_frame" and qt.post_mode("nce_place_384") == "m1" and qt.post_mode("m1") == "m1"
    assert settings({"center": "self", "stats": COMB})["stats"] == COMB
    f = transform_files({"query": {"stats": COMB, "center": "self", "transform_fold": "all"}, "encoder": {"query": "dinov2"}})
    assert [p.parent.name for p in f] == ["nce_place_384"]          # auto dir: the encoder / nce_place_384 folder, not .../<combined name>


def test_combined_with_identity_w_equals_coral_frame_alone(tmp_path):
    from geoloc.coarse.query import encode_canvases
    pca, tok, canv, vpx, q, st, ms = _comb_setup(tmp_path, np.eye(C384), np.zeros(C384))
    coral = StatsTransform({**q, "stats": "coral_frame"}, ms)
    a, va, _ = encode_canvases(canv, vpx, _Enc(tok), pca, q, st)
    b, vb, _ = encode_canvases(canv, vpx, _Enc(tok), pca, {**q, "stats": "coral_frame"}, coral)
    assert (va == vb).all()
    np.testing.assert_allclose(a, b, atol=1e-5)


def test_combined_at_full_shrinkage_is_nce_place_384_the_m1_limit(tmp_path):
    from geoloc.coarse.query import encode_canvases
    rng = np.random.default_rng(11)
    W = np.eye(C384) + 0.2 * rng.normal(size=(C384, C384))
    b = 0.1 * rng.normal(size=C384)
    pca, tok, canv, vpx, q, st, ms = _comb_setup(tmp_path, W, b, shrink=1.0)
    nce = StatsTransform({**q, "stats": "nce_place_384"}, ms).bind(pd.Series({"area": "a"}))
    a, _, _ = encode_canvases(canv, vpx, _Enc(tok), pca, q, st)
    c, _, _ = encode_canvases(canv, vpx, _Enc(tok), pca, {**q, "stats": "nce_place_384"}, nce)
    np.testing.assert_allclose(a, c, atol=1e-5)


def test_combined_order_is_token_transform_then_pca_then_coral(tmp_path):
    from geoloc.coarse.query import encode_canvases
    rng = np.random.default_rng(12)
    W = np.eye(C384) + 0.2 * rng.normal(size=(C384, C384))
    b = 0.1 * rng.normal(size=C384)
    pca, tok, canv, vpx, q, st, ms = _comb_setup(tmp_path, W, b, shrink=0.1)
    out, valid, _ = encode_canvases(canv, vpx, _Enc(tok), pca, q, st)
    f = (qt.apply_pre(tok, valid, W, b) - pca.mean) @ pca.components.T
    f /= np.maximum(np.linalg.norm(f, axis=-1, keepdims=True), 1e-12)
    f[~valid] = 0
    ref = apply_query_stats(center_cells(f, valid), valid, StatsTransform({**q, "stats": "coral_frame"}, ms))
    np.testing.assert_allclose(out, ref, atol=1e-5)
    m1 = encode_canvases(canv, vpx, _Enc(tok), pca, {**q, "stats": "nce_place_384"},
                         StatsTransform({**q, "stats": "nce_place_384"}, ms).bind(pd.Series({"area": "a"})))[0]
    assert not np.allclose(out, m1, atol=1e-3)                       # shrink 0.1 is not the M1 limit
    assert np.all(out[~valid] == 0)


# ---- CropTTA with a pre-PCA transform: the same transform per crop ------------------------------------------

def _crop_masks(n=NC):
    m = np.zeros((3, n, n), bool)
    m[0, :3, :3] = True
    m[1, 1:, 1:] = True
    m[2, :, :2] = True
    return m


def test_croptta_identity_w_equals_m1_crop_by_crop(tmp_path):
    """nce_place_384 with W = I, b = 0 is M1 on every crop, frame by frame (recenter: crop)."""
    from geoloc.coarse import croptta as C
    from geoloc.coarse.query import tokens_to_cells
    pca, tok, canv, vpx, q, st, ms = _pre_setup(tmp_path, np.eye(C384), np.zeros(C384))
    m = _crop_masks()
    valid = np.ones((NC, NC), bool)
    raw = tokens_to_cells(tok[:1], valid[None], pca)[0]
    m1 = StatsTransform({**q, "stats": "m1"}, ms)
    got = C.crop_cells(raw, raw, m, "crop", st, tok[0], pca)
    ref = C.crop_cells(raw, raw, m, "crop", m1)
    np.testing.assert_allclose(got, ref, atol=1e-5)


def test_croptta_applies_the_transform_to_each_crops_tokens_with_its_own_mean(tmp_path):
    from geoloc.coarse import croptta as C
    from geoloc.coarse.query import tokens_to_cells
    rng = np.random.default_rng(13)
    W = np.eye(C384) + 0.2 * rng.normal(size=(C384, C384))
    b = 0.1 * rng.normal(size=C384)
    pca, tok, canv, vpx, q, st, ms = _pre_setup(tmp_path, W, b)
    m = _crop_masks()
    raw = tokens_to_cells(tok[:1], np.ones((1, NC, NC), bool), pca)[0]
    got = C.crop_cells(raw, raw, m, "crop", st, tok[0], pca)
    m1 = StatsTransform({**q, "stats": "m1"}, ms)
    for k in range(len(m)):
        t = qt.apply_pre(tok[:1], m[k][None], W, b)                     # this crop as a canvas of its own
        f = tokens_to_cells(t, m[k][None], pca)
        ref = apply_query_stats(center_cells(f, m[k][None]), m[k][None], m1)[0]
        np.testing.assert_allclose(got[k], ref, atol=1e-5)
    plain = C.crop_cells(raw, raw, m, "crop", m1)
    assert not np.allclose(got, plain, atol=1e-3)                       # W != I changes the crops
    with pytest.raises(ValueError, match="needs tokens"):
        C.crop_cells(raw, raw, m, "crop", st)


# ---- stats ensemble: z-normalised score maps of several members, averaged ----------------------------------------

def test_ensemble_settings_and_members(tmp_path):
    q = {"center": "self", "stats": "ensemble", "ensemble": ["coral_frame", "nce_place_384"], "coral_shrink": 0.1}
    assert settings(q)["ensemble"] == ["coral_frame", "nce_place_384"]
    for bad in (None, ["coral_frame"], ["coral_frame", "m2"], ["coral_frame", "ensemble"], ["coral_frame", "nope"]):
        with pytest.raises(ValueError):
            settings({**q, "ensemble": bad})
    d = tmp_path / "nce_place_384"
    qt.save_affine(d / "all.npz", np.eye(D), np.zeros(D), {"held_out": None})
    (d / "folds.json").write_text("{}")
    t = StatsTransform({**q, "transform_dir": str(d), "transform_fold": "all"}, map_stats())
    assert [m.mode for m in t.members] == ["coral_frame", "nce_place_384"] and t.members[0].s["coral_shrink"] == 0.1
    b = t.bind(pd.Series({"area": "a"}))
    assert b.members[1].AB is not None and t.members[1].AB is None and "ensemble" in b.describe()
    with pytest.raises(ValueError, match="build_query"):
        apply_query_stats(canvases()[0], canvases()[1], b)


def test_ensemble_scores_is_the_average_of_the_z_maps_and_keeps_masked_placements_masked():
    from geoloc.coarse.search import ensemble_scores
    rng = np.random.default_rng(3)
    a = rng.normal(0.3, 0.05, size=(4, 12, 15)).astype(np.float32)
    ok = rng.random(a.shape) > 0.2
    a1, a2 = np.where(ok, a, -np.inf), np.where(ok, 3.0 * a + 1.0, -np.inf)           # a2 an affine copy: the same z map
    member = np.repeat([0, 1], 4)
    out = ensemble_scores(np.concatenate([a1, a2]), member)
    assert out.shape == a.shape and (np.isneginf(out) == ~ok).all()
    z = lambda s: [(s[r][ok[r]] - s[r][ok[r]].mean()) / s[r][ok[r]].std() for r in range(4)]
    for r in range(4):                                                                   # z-scores identical -> the mean z is that z
        o = out[r][ok[r]]
        np.testing.assert_allclose((o - o.mean()) / o.std(), z(a1)[r], atol=1e-4)
    b = rng.normal(size=a.shape).astype(np.float32)                                      # two different maps: ranking = average of the z maps
    out2 = ensemble_scores(np.concatenate([np.where(ok, a, -np.inf), np.where(ok, b, -np.inf)]), member)
    for r in range(4):
        za, zb = ((x[r] - x[r][ok[r]].mean()) / x[r][ok[r]].std() for x in (a, b))
        exp = ((za + zb) / 2)[ok[r]]
        assert (np.argsort(np.argsort(out2[r][ok[r]])) == np.argsort(np.argsort(exp))).all()


def test_ensemble_search_with_two_identical_members_equals_the_single_member_search():
    from geoloc.coarse.query import QueryFeatures
    from geoloc.coarse.search import ensemble_scores
    R = 3
    q = QueryFeatures(np.zeros((2 * R, 3, 3, 4), np.float32), np.ones((2 * R, 3, 3), bool), np.tile([-2.0, 0.0, 2.0], 2),
                      np.zeros((2 * R, 6, 6, 3), np.uint8), np.ones((2 * R, 6, 6), bool), 8.0, 3, (1, 1, 1), {},
                      np.tile([0, 0, 1], 2).astype(np.int8), np.repeat([0, 1], R))
    b = q.base()
    assert len(b.features) == R and b.member is None and list(b.offsets_deg) == [-2, 0, 2] and list(b.polarity) == [0, 0, 1]
    assert b.base() is b
    s = np.random.default_rng(4).normal(size=(R, 5, 6)).astype(np.float32)
    np.testing.assert_allclose(ensemble_scores(np.concatenate([s, s]), q.member), s, atol=1e-5)


def test_transform_name_default_is_the_current_behaviour_and_picks_another_folder():
    """coarse.query.transform_name: absent / null = the mode's own folder (the Thermal-UAV fit); a name = outputs/query_transforms/<encoder>/<name>."""
    from geoloc.coarse.stats import transform_folder
    s0 = settings({"center": "self", "stats": "nce_place_384+coral_frame", "transform_fold": "all"})
    s1 = settings({"center": "self", "stats": "nce_place_384+coral_frame", "transform_fold": "all", "transform_name": None})
    assert s0 == s1 and s0["transform_name"] is None
    assert transform_folder(s0, "dinov2") == qt.variant_dir("dinov2", "nce_place_384")        # the Thermal-UAV fit, as before
    s2 = settings({"center": "self", "stats": "nce_place_384+coral_frame", "transform_fold": "all", "transform_name": "nce_place_384_syn_S1"})
    assert transform_folder(s2, "dinov2").name == "nce_place_384_syn_S1"
    assert transform_folder({**s2, "transform_dir": "/x/y"}, "dinov2") == "/x/y"            # an explicit directory still wins


# ---- nce_place_384_coral+coral_frame: the same chain, W trained through coral_frame --------------------------

COMB2 = "nce_place_384_coral+coral_frame"


@needs_fitted
def test_trained_through_coral_combined_mode_is_registered_and_reads_its_own_folder():
    assert COMB2 in qt.PRE_MODES and COMB2 in qt.FITTED_MODES and qt.fit_variant(COMB2) == "nce_place_384_coral"
    assert qt.post_mode(COMB2) == "coral_frame" and settings({"center": "self", "stats": COMB2})["stats"] == COMB2
    from geoloc.coarse.stats import transform_folder
    s2 = settings({"stats": COMB2, "center": "self", "transform_fold": "all"})
    assert transform_folder(s2, "dinov2").name == "nce_place_384_coral"          # (the folder exists only after the fit)
    f = transform_files({"query": {"stats": COMB, "center": "self", "transform_fold": "all"}, "encoder": {"query": "dinov2"}})
    assert [p.parent.name for p in f] == ["nce_place_384"]                  # the existing combined mode is unchanged


def test_trained_through_coral_mode_equals_the_existing_one_for_the_same_file(tmp_path):
    from geoloc.coarse.query import encode_canvases
    rng = np.random.default_rng(13)
    W = np.eye(C384) + 0.2 * rng.normal(size=(C384, C384))
    b = 0.1 * rng.normal(size=C384)
    pca, tok, canv, vpx, q, st, ms = _comb_setup(tmp_path, W, b)
    d2 = tmp_path / "nce_place_384_coral"
    qt.save_affine(d2 / "all.npz", W, b, {"variant": "nce_place_384_coral", "held_out": None})
    q2 = {**q, "stats": COMB2, "transform_dir": str(d2)}
    st2 = StatsTransform(q2, ms).bind(pd.Series({"area": "a"}))
    a, _, _ = encode_canvases(canv, vpx, _Enc(tok), pca, q, st)
    c, _, _ = encode_canvases(canv, vpx, _Enc(tok), pca, q2, st2)
    np.testing.assert_allclose(a, c, atol=1e-6)
