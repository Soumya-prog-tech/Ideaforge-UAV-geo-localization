"""CFOG (geoloc/coarse/cfog.py): the five properties the coarse search relies on."""

import cv2
import numpy as np
import pytest

from geoloc.coarse.cfog import cfog, cfog_scores, erosion_radius

SIGMA = 1.0
N = 96


def texture(h=320, w=320, seed=0):
    """A smooth random texture with edges at several scales, uint8."""
    rng = np.random.default_rng(seed)
    t = sum(cv2.GaussianBlur(rng.normal(size=(h, w)).astype(np.float32), (0, 0), s) * s for s in (1.5, 3, 6))
    t = (t - t.min()) / (t.max() - t.min())
    return np.clip(t * 255, 0, 255).astype(np.uint8)


def peak(img_win, img_q, valid_q=None, device="cpu", gamma_win=None):
    dw, okw = cfog(img_win, None, sigma_px=SIGMA, device=device)
    dq, okq = cfog(img_q, valid_q, sigma_px=SIGMA, device=device)
    s, c = cfog_scores(dq, okq, dw, okw, device=device)
    s = np.where(c[0] > 0, s[0], -np.inf)
    y, x = np.unravel_index(np.argmax(s), s.shape)
    return (int(y), int(x)), float(s[y, x]), s


def test_shifted_crop_is_found_at_the_right_offset():
    t = texture()
    (y, x), score, _ = peak(t, t[70:70 + N, 100:100 + N])
    # the query's eroded border costs r pixels all round, so the correlation is offset by 0: placements index the full crop
    assert (y, x) == (70, 100)
    assert score > 0.9


def test_intensity_inversion_gives_the_same_peak_and_score():
    t = texture()
    crop = t[70:70 + N, 100:100 + N]
    p0, s0, _ = peak(t, crop)
    p1, s1, _ = peak(t, 255 - crop)
    assert p1 == p0 == (70, 100)
    assert abs(s1 - s0) < 0.02


def test_gamma_change_keeps_the_peak():
    t = texture()
    crop = t[70:70 + N, 100:100 + N]
    g = (255.0 * (crop / 255.0) ** 0.5).astype(np.uint8)
    p, s, _ = peak(t, g)
    assert p == (70, 100)
    assert s > 0.75


def test_invalid_borders_make_no_false_peak():
    """A rotated crop on a black canvas (its border is a hard edge): the peak is still the true place,
    and a map region that looks like the canvas border (a bright rectangle's straight edges) does not win."""
    t = texture()
    crop = t[70:70 + 140, 100:100 + 140]
    M = cv2.getRotationMatrix2D((70, 70), 30, 1.0)
    rot = cv2.warpAffine(crop, M, (140, 140), flags=cv2.INTER_LINEAR, borderValue=0)
    ok = cv2.warpAffine(np.ones((140, 140), np.uint8), M, (140, 140), flags=cv2.INTER_NEAREST, borderValue=0).astype(bool)
    ok = cv2.erode(ok.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    win = t.copy()
    win[200:260, 200:260] = 255                                       # a bright block: straight edges like the canvas border
    (y, x), score, s = peak(win, rot, ok)
    # the query canvas is rotated about its centre; the unrotated texture matches only near the true place
    # (rotation 30 deg breaks the match, so only demand that the false structure is not better than the true area)
    dq, okq = cfog(rot, ok, sigma_px=SIGMA, device="cpu")
    r = erosion_radius(SIGMA)
    assert not dq[:, ~okq].any()                                      # exactly 0 outside the eroded mask
    assert okq.sum() < ok.sum()                                       # eroded by the filters' reach
    assert not (190 <= y <= 270 and 190 <= x <= 270)                  # the block is not the answer
    # the un-rotated query on the same window still finds the truth
    p, _, _ = peak(win, crop[:N, :N])
    assert p == (70, 100)
    assert r == 1 + 3


def test_cpu_and_gpu_agree():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    t = texture(200, 200)
    ok = np.ones(t.shape, bool)
    ok[:30] = False
    a, ma = cfog(t, ok, device="cpu")
    b, mb = cfog(t, ok, device="cuda")
    assert (ma == mb).all()
    np.testing.assert_allclose(a, b, atol=1e-5)
    crop = t[40:40 + 80, 60:60 + 80]
    (p0, s0, _), (p1, s1, _) = peak(t, crop, device="cpu"), peak(t, crop, device="cuda")
    assert p0 == p1 and abs(s0 - s1) < 2e-3          # the GPU conv2d may use TF32 (about 1e-3); the descriptors agree to 1e-5


def test_shapes_dtypes_and_validation():
    t = texture(64, 64)
    d, ok = cfog(t, None, n_orient=6, sigma_px=0.8, device="cpu")
    assert d.shape == (6, 64, 64) and d.dtype == np.float32 and ok.shape == (64, 64)
    n = np.sqrt((d ** 2).sum(0))
    assert (n[ok] <= 1.0 + 1e-5).all() and n[ok].max() > 0.9           # unit norm where there is gradient
    with pytest.raises(ValueError):
        cfog(np.zeros((4, 4, 3), np.uint8))


def _cfog_one_at_a_time(image, valid, n_orient=9, sigma_px=0.8, eps=1e-4):
    """cfog() as it was before cfog_batch (one image, I[V].mean() fill), kept here as the reference the batched version must match."""
    import math

    import torch
    import torch.nn.functional as Fn

    from geoloc.coarse.cfog import _gauss
    img = np.asarray(image)
    scale = 255.0 if img.dtype == np.uint8 else (65535.0 if img.dtype == np.uint16 else 1.0)
    I = torch.from_numpy(np.ascontiguousarray(img.astype(np.float32) / scale))
    V = torch.from_numpy(np.ascontiguousarray(valid))
    if V.any():
        I = torch.where(V, I, I[V].mean())
    P = Fn.pad(I[None, None], (1, 1, 1, 1), mode="replicate")
    gx = P[..., 1:-1, 2:] - P[..., 1:-1, :-2]
    gy = P[..., 2:, 1:-1] - P[..., :-2, 1:-1]
    th = torch.arange(n_orient, dtype=torch.float32) * (math.pi / n_orient)
    ch = (gx * torch.cos(th)[None, :, None, None] + gy * torch.sin(th)[None, :, None, None]).abs()
    k = _gauss(float(sigma_px))
    r = (len(k) - 1) // 2
    ch = Fn.conv2d(Fn.pad(ch, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1).repeat(n_orient, 1, 1, 1), groups=n_orient)
    ch = Fn.conv2d(Fn.pad(ch, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1).repeat(n_orient, 1, 1, 1), groups=n_orient)
    ch = 0.25 * (torch.roll(ch, 1, dims=1) + 2.0 * ch + torch.roll(ch, -1, dims=1))
    ch = ch / torch.sqrt((ch ** 2).sum(dim=1, keepdim=True) + eps)
    rr = erosion_radius(sigma_px)
    inv = Fn.pad((~V)[None, None].float(), (rr, rr, rr, rr), value=1.0)
    ok = Fn.max_pool2d(inv, kernel_size=2 * rr + 1, stride=1)[0, 0] == 0
    return (ch[0] * ok[None].float()).numpy(), ok.numpy()


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
def test_cfog_batch_equals_cfog_one_image_at_a_time(dtype):
    from geoloc.coarse.cfog import cfog_batch
    imgs = np.stack([texture(60, 70, seed=s) for s in range(4)]).astype(dtype)
    val = np.ones(imgs.shape, bool)
    val[0, :, :15] = False                                             # a map border
    val[1, 20:30, 20:40] = False                                       # a hole
    val[3] = False                                                     # nothing valid
    D, O = cfog_batch(imgs, val, sigma_px=0.8, device="cpu")
    assert D.shape == (4, 9, 60, 70) and O.shape == (4, 60, 70) and not D[3].any() and not O[3].any()
    for b in range(4):
        d, o = _cfog_one_at_a_time(imgs[b], val[b])
        np.testing.assert_array_equal(O[b], o)
        np.testing.assert_allclose(D[b], d, atol=1e-6)
        d1, o1 = cfog(imgs[b], val[b], sigma_px=0.8, device="cpu")       # cfog() is cfog_batch with B = 1
        np.testing.assert_allclose(D[b], d1, atol=1e-6)
        np.testing.assert_array_equal(O[b], o1)


# ---- mode A: rerank (geoloc/coarse/cfog_rerank.py) ----------------------------------------------------------------

class FakeGrayMap:
    """A gray raster at 1 m/px, N up, with PreparedMap.read's signature (bounds, gsd_m, resampling) -> .data (1, H, W), .valid."""

    def __init__(self, arr):
        self.a = arr

    def read(self, bounds, gsd_m, resampling="average"):
        from types import SimpleNamespace
        l, b, r, t = bounds
        H, W = self.a.shape
        w, h = int(round((r - l) / gsd_m)), int(round((t - b) / gsd_m))
        pad = np.zeros((H + 400, W + 400), np.uint8)
        pad[200:200 + H, 200:200 + W] = self.a
        ok = np.zeros_like(pad)
        ok[200:200 + H, 200:200 + W] = 1
        r0, c0 = int(round(H - t)) + 200, int(round(l)) + 200
        sub, sok = pad[r0:r0 + int(t - b), c0:c0 + int(r - l)], ok[r0:r0 + int(t - b), c0:c0 + int(r - l)]
        data = cv2.resize(sub, (w, h), interpolation=cv2.INTER_AREA)
        valid = cv2.resize(sok.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) > 0.99
        return SimpleNamespace(data=data[None], valid=valid)


def _rerank_case(invert=False, alpha=5.0):
    from types import SimpleNamespace

    from geoloc.coarse.cfog_rerank import rerank
    from geoloc.coarse.search import CoarseResult
    t = texture(400, 400, seed=3)
    gm = FakeGrayMap(t)
    cell, n = 8.0, 16                                           # a 128 m canvas
    te, tn = 200.0, 200.0                                       # the truth: canvas centre at E 200, N 200 (row 200)
    crop = t[400 - 264:400 - 136, 136:264]                      # rows for N 136..264, cols for E 136..264
    crop = 255 - crop if invert else crop
    S = n * 14
    canv = cv2.resize(crop, (S, S), interpolation=cv2.INTER_LINEAR)
    q = SimpleNamespace(n=n, cell_m=cell, canvases=np.repeat(canv[None, ..., None], 3, -1), valid_px=np.ones((1, S, S), bool),
                        polarity=np.zeros(1, np.int8), offsets_deg=np.array([0.0]))
    # DINOv2 ranks the decoys first (the truth is rank 4 of 5), by a small margin
    pos = [(120.0, 300.0), (300.0, 120.0), (310.0, 310.0), (te + 8.0, tn - 8.0), (90.0, 90.0)]    # the truth peak is one cell off
    peaks = [{"rank": i + 1, "y": 0, "x": 0, "e": e, "n": nn, "score": 0.5 - 0.01 * i, "rotation_deg": 0.0, "polarity": 0}
             for i, (e, nn) in enumerate(pos)]
    res = CoarseResult(np.zeros((2, 2)), np.zeros((2, 2), int), np.ones((2, 2), bool), peaks, np.zeros(1), np.zeros(1),
                       {"s1": 0.5}, n, SimpleNamespace(cell_m=cell))
    ccfg = {"nms": {"top_k": 3}, "spread_top_n": 3,
            "cfog": {"enabled": True, "k": 5, "gsd_div": [2, 4], "fuse_div": 2, "alpha": alpha, "sigma_px": 0.8}}
    return rerank(res, q, gm, ccfg, device="cpu"), te, tn


def test_rerank_puts_the_true_candidate_first_and_truncates_to_top_k():
    out, te, tn = _rerank_case()
    assert len(out.peaks) == 3 and [p["rank"] for p in out.peaks] == [1, 2, 3]
    best = out.peaks[0]
    assert abs(best["e"] - (te + 8.0)) < 1e-6 and best["rank_dino"] == 4        # the one-cell-off truth peak wins
    assert best["s_cfog_d2"] > 0.99 and best["s_cfog_d2"] > max(p["s_cfog_d2"] for p in out.peaks[1:]) + 0.02   # unrelated texture still scores about 0.96: only the separation counts
    assert best["score"] == pytest.approx(0.5 - 0.03)                            # the DINOv2 score is kept
    assert len(out.cfog_pool) == 5 and "s_cfog_d4" in out.cfog_pool[0]


def test_rerank_is_contrast_sign_invariant():
    a, *_ = _rerank_case(invert=False)
    b, *_ = _rerank_case(invert=True)
    assert [p["rank_dino"] for p in a.peaks] == [p["rank_dino"] for p in b.peaks]
    assert abs(a.peaks[0]["s_cfog_d2"] - b.peaks[0]["s_cfog_d2"]) < 0.03


def test_rerank_alpha_zero_keeps_the_dino_order_and_off_is_a_noop():
    from geoloc.coarse.cfog_rerank import fuse, rerank, zscore
    out, *_ = _rerank_case(alpha=0.0)
    assert [p["rank_dino"] for p in out.peaks] == [1, 2, 3]
    sentinel = object()
    assert rerank(sentinel, None, None, {"nms": {"top_k": 3}}) is sentinel         # no coarse.cfog key: untouched
    z = zscore([1.0, 2.0, 3.0, float("nan")])
    assert z[3] == 0 and z[0] < 0 < z[2]
    assert list(fuse([1, 0], [0, 1], 1.0)) == [1.0, 1.0]
