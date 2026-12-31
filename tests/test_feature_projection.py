"""features.projection: none: 384-d (here 16-d) tokens stored without PCA, in a store of their own
(synthetic map, stub encoder, no GPU)."""

import json

import numpy as np
import pytest

from geoloc.coarse.query import center_cells, encode_canvases
from geoloc.offline.features import (PCA, IdentityPCA, encode_level, load_feature_level, pca_dim_for,
                                     store_dir, store_for, write_feature_grids)
from tests.test_features import FCFG, P, LocalStub, SyntheticMap, _truth
from tests.test_feature_store import SourcedMap

NOPCA = {**FCFG, "projection": "none", "model": {"dim": 16}}
QUIET = {"log": lambda s: None}


def test_store_dir_of_a_none_projection_is_a_separate_store():
    assert str(store_dir("06", "rgb", "s", "none")) == "s/06__nopca"
    assert str(store_dir("thermal_uav_changsha", "gray", "s", "none")) == "s/thermal_uav_changsha__gray__nopca"
    assert str(store_dir("06", "rgb", "s", "pca")) == str(store_dir("06", root="s")) == "s/06"
    with pytest.raises(ValueError):
        store_dir("06", "rgb", "s", "svd")
    cfg = {"paths": {"map_store": "s"}, "features": {"map_kind": "rgb", "projection": "none"}}
    assert str(store_for(cfg, "06")) == "s/06__nopca"
    assert str(store_for({"paths": {"map_store": "s"}, "features": {}}, "06")) == "s/06"   # old configs


def test_stored_dims_follow_the_model_when_there_is_no_projection():
    assert pca_dim_for(NOPCA, 16) == 16
    assert pca_dim_for({**NOPCA, "projection": "pca", "pca_dim": 6}, 16) == 6


def test_identity_pca_changes_nothing_and_survives_the_manifest():
    p = IdentityPCA(16)
    x = np.random.default_rng(0).normal(size=(2, 3, 16)).astype(np.float32)
    assert p.project(x) is x
    q = PCA.from_dict(json.loads(json.dumps(p.to_dict())))
    assert isinstance(q, IdentityPCA) and q.components.shape == (16, 16)
    assert "components" not in p.to_dict() and p.to_dict()["explained_variance_ratio"]   # small manifest, readers keep working


def test_encoded_level_is_the_normalised_raw_token_grid():
    enc = LocalStub()
    res = encode_level(SyntheticMap(), enc, 16, NOPCA)
    assert isinstance(res.pca, IdentityPCA) and res.features.shape[2] == 16
    truth = _truth(res.grid, enc, res.pca)             # direct per-cell raw tokens, unit length
    m = res.valid
    cos = np.sum(res.features[m].astype(np.float32) * truth[m], axis=-1)
    assert cos.min() > 0.999
    assert np.allclose(np.linalg.norm(res.features[m].astype(np.float32), axis=-1), 1, atol=2e-3)
    assert not np.any(res.features[~m])


def test_write_and_load_a_none_store(tmp_path):
    man = write_feature_grids(SourcedMap(), LocalStub(), NOPCA, tmp_path, {"name": "stub"}, **QUIET)
    assert man["projection"] == "none"
    assert all(lv["dim"] == 16 and lv["pca"]["identity"] for lv in man["levels"])
    g = load_feature_level(tmp_path, 16)
    assert g.features.shape[2] == 16 and isinstance(g.pca, IdentityPCA)
    k = load_feature_level(tmp_path, 16, use_dim=4)                 # truncation still works
    assert k.features.shape[2] == 4 and k.pca.components.shape == (4, 16)


def test_a_store_is_never_shared_between_projections(tmp_path):
    write_feature_grids(SourcedMap(), LocalStub(), NOPCA, tmp_path, {"name": "stub"}, cell_sizes=[16], **QUIET)
    with pytest.raises(ValueError, match="projection"):
        write_feature_grids(SourcedMap(), LocalStub(), {**FCFG, "projection": "pca"}, tmp_path,
                            {"name": "stub"}, cell_sizes=[32], **QUIET)


def test_the_query_side_skips_the_projection_and_keeps_the_rest():
    class Stub:
        patch_px = P

        def __call__(self, tiles):
            b, h, w, _ = tiles.shape
            return np.random.default_rng(0).normal(size=(b, h // P, w // P, 16)).astype(np.float32)

    canv = np.full((2, 5 * P, 5 * P, 3), 120, np.uint8)
    valid = np.ones((2, 5 * P, 5 * P), bool)
    q = {"fill": "zero", "center": "none", "min_valid_frac": 0.5}
    f, ok, _ = encode_canvases(canv, valid, Stub(), IdentityPCA(16), q)
    raw = Stub()(canv)
    assert f.shape == (2, 5, 5, 16) and ok.all()
    assert np.allclose(f, raw / np.linalg.norm(raw, axis=-1, keepdims=True), atol=1e-6)
    c, _, _ = encode_canvases(canv, valid, Stub(), IdentityPCA(16), {**q, "center": "self"})
    assert np.allclose(c, center_cells(f, ok), atol=1e-6)            # centring: the same step, on the raw tokens
