"""T1 checks: PCA matching, projection, fold guards. No GPU, no cache."""

import json

import numpy as np
import pandas as pd
import pytest

from geoloc.coarse import qtransform as qt
from geoloc.eval import t1_pca as tp
from geoloc.offline.features import PCA, fit_pca


def rand_pca(seed, dim=8, c=24):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(500, c)) * np.linspace(3, 0.3, c)
    return fit_pca(x, dim)


def test_matched_components_identity_permutation_and_sign():
    p = rand_pca(0)
    m = tp.matched_components(p, p)
    assert m["median_abs_cos"] == pytest.approx(1.0, abs=1e-5) and m["reordered"] == 0 and m["sign_flipped"] == 0
    perm = np.array([1, 0, 2, 3, 4, 5, 6, 7])
    q = PCA(p.mean, p.components[perm] * np.array([-1, 1, 1, 1, 1, 1, 1, 1])[:, None], p.explained_variance_ratio, p.n_samples)
    m = tp.matched_components(p, q)
    assert m["median_abs_cos"] == pytest.approx(1.0, abs=1e-5) and m["reordered"] == 2 and m["sign_flipped"] == 1


def test_project_canvases_matches_the_pipeline_order():
    """project -> L2 -> zero the invalid cells -> self-centre -> L2, as encode_canvases does."""
    from geoloc.coarse.query import center_cells
    rng = np.random.default_rng(1)
    pca = rand_pca(2)
    tok = rng.normal(size=(2, 5, 5, 24)).astype(np.float32)
    valid = rng.random((2, 5, 5)) > 0.3
    tok[~valid] = 0
    f = (tok - pca.mean) @ pca.components.T
    f /= np.maximum(np.linalg.norm(f, axis=-1, keepdims=True), 1e-12)
    f[~valid] = 0
    assert np.allclose(tp.project_canvases(tok, valid, pca), center_cells(f, valid), atol=1e-5)


def test_fold_files_guard(tmp_path):
    d = tmp_path / "v"
    for area, k in (("a", 0), ("b", 1)):
        qt.save_affine(d / f"fold_{k}.npz", np.eye(4), np.zeros(4), {"held_out": area})
        (d / f"params_{k}.json").write_text(json.dumps({"held_out": area, "train_areas": [x for x in "abc" if x != area]}))
    qt.check_fold_files(d, {"a": 0, "b": 1})
    with pytest.raises(AssertionError):
        qt.check_fold_files(d, {"a": 1, "b": 0})              # fold 1 was fitted without b, not a
    (d / "params_0.json").write_text(json.dumps({"held_out": "a", "train_areas": ["a", "b"]}))
    with pytest.raises(AssertionError):
        qt.check_fold_files(d, {"a": 0})                       # the area is in its own training set
    ft = qt.FileTransforms(d, "area")
    ft.folds = {"a": 1}                                         # a wrong fold table: area a would read fold_1, fitted without b
    with pytest.raises(ValueError):
        ft.for_area("a")
    ft.folds = {"b": 1}
    ft.for_area("b")                                            # the right one is served
