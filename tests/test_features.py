"""O3 feature grids with a synthetic map and stub encoders (no network, no GPU)."""

import json

import numpy as np
import pytest
from rasterio import Affine

from geoloc.offline.features import (PCA, cell_valid_fraction, encode_level, fit_pca,
                                     grid_spec, load_feature_level, tile_starts,
                                     window_similarity, window_weights, write_feature_grids)
from geoloc.offline.map_store import MapWindow

P = 14  # patch size of the stub encoder, like the ViT
FCFG = {"tile_patches": 9, "stride_patches": 4, "window": "hann", "window_floor": 1e-3,
        "resampling": "bilinear", "min_valid_frac": 0.5, "pca_dim": 6, "pca_sample_tiles": 50,
        "pca_sample_cells": 5000, "batch_size": 4, "cell_sizes_m": [16, 32]}


class SyntheticMap:
    """PreparedMap stand-in: RGB = smooth analytic pattern of (E, N); a nodata hole."""
    epsg = 32650
    bounds = (500_003.0, 3_300_001.0, 501_603.0, 3_301_207.0)   # 1.6 x 1.2 km, off-grid
    hole = (500_800.0, 3_300_400.0, 501_000.0, 3_300_600.0)

    def read(self, bounds, gsd_m, resampling="bilinear"):
        left, bottom, right, top = bounds
        w, h = round((right - left) / gsd_m), round((top - bottom) / gsd_m)
        tf = Affine(gsd_m, 0, left, 0, -gsd_m, top)
        e = left + (np.arange(w) + 0.5) * gsd_m
        n = top - (np.arange(h) + 0.5) * gsd_m
        E, N = np.meshgrid(e, n)
        rgb = np.stack([np.sin(E / 37.0) + np.cos(N / 53.0), np.sin((E + N) / 71.0),
                        np.cos(E / 23.0 - N / 41.0)])
        data = ((rgb + 2) / 4 * 255).clip(0, 255).astype(np.uint8)
        b, hl = self.bounds, self.hole
        valid = (E > b[0]) & (E < b[2]) & (N > b[1]) & (N < b[3])
        valid &= ~((E > hl[0]) & (E < hl[2]) & (N > hl[1]) & (N < hl[3]))
        data[:, ~valid] = 0
        return MapWindow(data, tf, valid, gsd_m, self.epsg, -1)


class LocalStub:
    """Token of a patch = fixed random projection of its pixel statistics: no context, so
    any tiling must give the same stitched features. `edge_error` adds a perturbation that
    grows towards the tile edge (what a real ViT does with less context)."""
    patch_px = P

    def __init__(self, edge_error: float = 0.0, dim: int = 16):
        rng = np.random.default_rng(1)
        self.W = rng.normal(size=(6, dim)).astype(np.float32)
        self.Werr = rng.normal(size=(6, dim)).astype(np.float32)
        self.edge_error = edge_error

    def stats(self, tiles):
        b, h, w, _ = tiles.shape
        x = tiles.reshape(b, h // P, P, w // P, P, 3).astype(np.float32) / 255
        return np.concatenate([x.mean(axis=(2, 4)), (x ** 2).mean(axis=(2, 4))], axis=-1)

    def __call__(self, tiles):
        s = self.stats(tiles)
        tok = s @ self.W
        if self.edge_error:
            n = s.shape[1]
            d = np.minimum(np.arange(n), np.arange(n)[::-1])            # distance to edge
            edge = np.exp(-np.minimum.outer(d, d) / 1.5)[None, :, :, None]
            tok = tok + self.edge_error * edge * (s @ self.Werr)
        return tok


def _truth(grid, enc, pca):
    """Per-cell features computed directly (one patch per cell, no tiling)."""
    img = SyntheticMap().read((grid.transform.c, grid.transform.f - grid.rows * grid.cell_m,
                               grid.transform.c + grid.cols * grid.cell_m, grid.transform.f),
                              grid.cell_m / P)
    tok = LocalStub().stats(np.transpose(img.data, (1, 2, 0))[None])[0] @ enc.W
    f = pca.project(tok)
    return f / np.linalg.norm(f, axis=-1, keepdims=True)


def test_grid_spec_snaps_and_nests():
    g16, g32 = grid_spec(SyntheticMap.bounds, 16), grid_spec(SyntheticMap.bounds, 32)
    for g in (g16, g32):
        assert g.transform.c % g.cell_m == 0 and g.transform.f % g.cell_m == 0
        assert g.transform.c <= SyntheticMap.bounds[0] and g.transform.f >= SyntheticMap.bounds[3]
        assert g.transform.c + g.cols * g.cell_m >= SyntheticMap.bounds[2]
        assert g.transform.f - g.rows * g.cell_m <= SyntheticMap.bounds[1]
    # cell (row 2, col 3) centre in UTM
    e, n = g16.transform * (3.5, 2.5)
    assert (e, n) == (g16.transform.c + 56, g16.transform.f - 40)


@pytest.mark.parametrize("n, tile, stride, offset", [(50, 9, 4, 0), (50, 9, 4, 3), (7, 37, 18, 0),
                                                     (100, 37, 18, 9)])
def test_tile_starts_cover_every_cell_inside_a_tile(n, tile, stride, offset):
    s = tile_starts(n, tile, stride, offset)
    margin = (tile - stride) // 2
    inner = np.zeros(n, bool)
    for a in s:
        inner[max(a + margin, 0):max(min(a + tile - margin, n), 0)] = True
    assert inner.all() and np.all(np.diff(s) == stride)


def test_window_weights():
    w = window_weights(9)
    assert np.allclose(w, w.T) and np.allclose(w, w[::-1, ::-1])
    assert w[4, 4] == w.max() and w.min() >= 1e-3 and w[0, 0] < w[4, 0] < w[4, 4]
    assert np.all(window_weights(9, "uniform") == 1)
    v = np.zeros((28, 28), bool)
    v[:14, :7] = True
    assert cell_valid_fraction(v, 14).tolist() == [[0.5, 0.0], [0.0, 0.0]]


def test_pca_orthonormal_deterministic_and_projection():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2000, 10)) @ rng.normal(size=(10, 10)) + 5
    p = fit_pca(x, 4)
    assert np.allclose(p.components @ p.components.T, np.eye(4), atol=1e-5)
    assert np.all(np.diff(p.explained_variance_ratio) <= 0)
    y = p.project(x.astype(np.float32))
    assert np.allclose(y.mean(axis=0), 0, atol=1e-3)
    assert np.allclose(np.var(y, axis=0), np.sort(np.var(y, axis=0))[::-1])
    q = fit_pca(-x, 4)  # sign convention is fixed by the data, not by SVD internals
    assert np.allclose(np.abs(q.components), np.abs(p.components), atol=1e-5)
    assert np.allclose(PCA.from_dict(json.loads(json.dumps(p.to_dict()))).project(x[:3]),
                       p.project(x[:3]), atol=1e-4)


def test_stitched_grid_equals_direct_per_cell_features_for_any_tiling():
    enc = LocalStub()
    a = encode_level(SyntheticMap(), enc, 16, FCFG)
    b = encode_level(SyntheticMap(), enc, 16, FCFG, pca=a.pca, origin_offset=(2, 3))
    truth = _truth(a.grid, enc, a.pca)
    m = a.valid
    assert m.sum() > 0.8 * m.size and (a.valid == b.valid).all()
    for res in (a, b):
        cos = np.sum(res.features[m].astype(np.float32) * truth[m], axis=-1)
        assert cos.min() > 0.999
        assert np.allclose(np.linalg.norm(res.features[m].astype(np.float32), axis=-1), 1,
                           atol=2e-3)
    assert not a.features[~m].any()
    # the hole (200 x 200 m = 12.5 x 12.5 cells of 16 m) is invalid
    x, y = ~a.grid.transform * (500_900.0, 3_300_500.0)
    assert not a.valid[int(y), int(x)] and a.valid[int(y) + 10, int(x)]


def test_hann_weights_suppress_tile_edge_errors():
    truth_enc = LocalStub()
    noisy = LocalStub(edge_error=0.5)
    ref = encode_level(SyntheticMap(), truth_enc, 16, FCFG)
    errs = {}
    for win in ("uniform", "hann"):
        r = encode_level(SyntheticMap(), noisy, 16, FCFG, pca=ref.pca, window=win)
        m = r.valid & ref.valid
        cos = np.sum(r.features[m].astype(np.float32) * ref.features[m].astype(np.float32), -1)
        errs[win] = 1 - cos.mean()
    assert errs["hann"] < 0.5 * errs["uniform"], errs


def test_write_and_load_levels_and_self_match(tmp_path):
    enc = LocalStub()
    man = write_feature_grids(SyntheticMap(), enc, FCFG, tmp_path, {"name": "stub"}, log=lambda s: None)
    assert [lv["cell_m"] for lv in man["levels"]] == [16, 32]
    g = load_feature_level(tmp_path, 16)
    assert g.features.dtype == np.float16 and g.features.shape[2] == FCFG["pca_dim"]
    lv = man["levels"][0]
    assert Affine(*lv["transform"]) == g.transform and g.epsg == SyntheticMap.epsg
    assert np.asarray(g.pca.components).shape == (FCFG["pca_dim"], 16)
    # a window copied from the grid finds itself
    y, x = 20, 30
    q = np.asarray(g.features[y:y + 12, x:x + 12], np.float32)
    s = window_similarity(np.asarray(g.features), q, np.asarray(g.valid[y:y + 12, x:x + 12]),
                          device="cpu")
    assert np.unravel_index(np.argmax(s), s.shape) == (y, x)
    assert s[y, x] == pytest.approx(1.0, abs=2e-3)
