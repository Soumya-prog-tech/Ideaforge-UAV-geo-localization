"""Architecture eval harness (scripts/eval_arch/): plug-in contracts of the built-ins, the descriptor scoring protocol, rank metrics."""

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts/eval_arch"))
sys.path.insert(0, str(REPO / "scripts/analysis"))

import harness as H  # noqa: E402
import plugins as PL  # noqa: E402


def images(b=3, s=40, seed=0):
    rng = np.random.default_rng(seed)
    g = np.stack([np.kron(rng.integers(0, 255, (s // 4, s // 4)), np.ones((4, 4))) for _ in range(b)]).astype(np.float32)
    v = np.ones(g.shape, bool)
    v[:, :3] = False
    return g, v


def test_cfog_and_mind_plugins_are_the_pipeline_descriptors():
    from geoloc.coarse.cfog import cfog
    from geoloc.coarse.mind import mind_batch
    g, v = images()
    d, o = PL.CFOG().describe(g, v)
    for i in range(len(g)):
        di, oi = cfog(g[i], v[i], 9, 0.8)
        assert np.allclose(d[i], di) and np.array_equal(o[i], oi)
    md, mo = PL.MIND().describe(g, v)
    rd, ro = mind_batch(g, v, 1, 1.0)
    assert np.allclose(md, rd) and np.array_equal(mo, ro)
    assert (PL.CFOG.alpha, PL.MIND.alpha) == (2.0, 3.0)


def test_descriptor_contract_unit_norm():
    g, v = images()
    for plug in (PL.CFOG(), PL.MIND()):
        d, ok = plug.describe(g, v)
        assert d.shape[0] == len(g) and d.shape[2:] == g.shape[1:] and ok.shape == g.shape
        nrm = np.linalg.norm(d, axis=1)[ok]
        assert np.allclose(nrm, 1.0, atol=1e-3), plug.name


def test_best_score_over_rotations_is_max_of_per_rotation():
    """The harness protocol (best_score over all rotations at once) = the max of mind_rerank's per-rotation scores."""
    import mind_rerank as MR

    from geoloc.coarse.cfog_rerank import best_score
    g, v = images(b=5, s=24, seed=1)
    w, wv = images(b=1, s=32, seed=2)
    Q, Qo = PL.MIND().describe(g, v)
    W, Wo = PL.MIND().describe(w, wv)
    assert best_score(Q, Qo, W[0], Wo[0]) == np.nanmax(MR.per_rotation(Q, Qo, W[0], Wo[0], None))


def test_cfog_cells_extractor_shapes():
    rng = np.random.default_rng(3)
    p = PL.CFOGCells.patch_px
    img = rng.integers(0, 255, (2, 9 * p, 7 * p)).astype(np.uint8)
    val = np.ones(img.shape, bool)
    val[1, :, : 3 * p] = False
    f, ok = PL.CFOGCells().features(img, val, p)
    assert f.shape == (2, 9, 7, 36) and ok.shape == (2, 9, 7)
    assert np.allclose(np.linalg.norm(f[ok], axis=-1), 1.0, atol=1e-4)
    assert not ok[1, :, :2].any() and ok[0].all()


def test_plugin_loader():
    assert isinstance(PL.load("rerank", "mind"), PL.MIND)
    assert isinstance(PL.load("extractor", "cfog_cells"), PL.CFOGCells)
    assert isinstance(PL.load("rerank", "plugins:CFOG"), PL.CFOG)                     # module.path:ClassName


def test_ranks_from_footprint_radius():
    fr = pd.DataFrame({"filename": ["a", "b"], "te": [0.0, 0.0], "tn": [0.0, 0.0], "radius_m": [100.0, 100.0]})
    c = pd.DataFrame({"filename": ["a"] * 3 + ["b"] * 2, "rank": [1, 2, 3, 1, 2], "e": [500, 50, 0, 500, 400], "n": [0] * 5,
                      "score": [0.9, 0.5, 0.7, 0.9, 0.1]})
    r = H.ranks_from(c, fr, lambda g: g.score.to_numpy())
    assert r["a"] == 2.0 and math.isinf(r["b"])                                           # a: order 1, 3 (truth, 0 m), 2
    r2 = H.ranks_from(c, fr, lambda g: -g["rank"].to_numpy())
    assert r2["a"] == 2.0
    r3 = H.ranks_from(c, fr, lambda g: -g["rank"].to_numpy(), frac=0.25)                    # 25 m: only the 0 m candidate (rank 3)
    assert r3["a"] == 3.0 and math.isinf(r3["b"])
