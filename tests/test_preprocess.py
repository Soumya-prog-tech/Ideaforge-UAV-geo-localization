"""features.preprocess (geoloc/offline/preprocess.py), the gamma stretch and the store guard."""

import cv2
import numpy as np
import pytest

from geoloc.io import reference2 as r2
from geoloc.offline import preprocess as pp
from geoloc.offline.features import check_store_compatible


def image(h=112, w=140, seed=0):
    rng = np.random.default_rng(seed)
    g = cv2.GaussianBlur(rng.normal(size=(h, w)).astype(np.float32), (0, 0), 3)
    g = (g - g.min()) / (g.max() - g.min())
    return np.repeat((60 + 120 * g).astype(np.uint8)[..., None], 3, -1)


def test_settings_default_off_and_validation():
    assert pp.settings(None) is None and pp.settings({}) is None and pp.settings({"local_norm": "none"}) is None
    s = pp.settings({"local_norm": "clahe", "size_patches": 2})
    assert s["local_norm"] == "clahe" and s["size_patches"] == 2 and s["clahe_clip"] == 2.0
    assert pp.tag(s) == "clahe2" and pp.tag(None) == "none"
    with pytest.raises(ValueError):
        pp.settings({"local_norm": "bogus"})
    img = image()
    assert pp.apply(img, np.ones(img.shape[:2], bool), 14, None) is img          # off: the very same array


@pytest.mark.parametrize("mode", ["clahe", "meanstd"])
def test_invalid_pixels_keep_their_value_and_gray_stays_gray(mode):
    img = image()
    valid = np.ones(img.shape[:2], bool)
    valid[:30, :40] = False
    img[~valid] = 0
    out = pp.apply(img, valid, 14, pp.settings({"local_norm": mode}))
    assert out.dtype == np.uint8 and out.shape == img.shape
    assert (out[~valid] == img[~valid]).all()
    assert (np.abs(out[..., 0].astype(int) - out[..., 1]) <= 2).all()           # a gray image stays (almost exactly) gray
    assert (out[valid] != img[valid]).any()


def test_meanstd_is_invariant_to_a_brightness_and_contrast_change():
    L = image()[..., 0].astype(np.float32)
    v = np.ones(L.shape, bool)
    a = pp.meanstd(L, v, 7.0, 1.0, 48.0)
    b = pp.meanstd(0.6 * L + 40.0, v, 7.0, 1.0, 48.0)
    assert np.abs(a - b).mean() < 0.5
    flat = pp.meanstd(np.full((40, 40), 90.0, np.float32), np.ones((40, 40), bool), 7.0, 4.0, 48.0)
    assert np.allclose(flat, 128.0)


def test_meanstd_statistics_ignore_invalid_pixels():
    L = np.full((60, 60), 100.0, np.float32)
    v = np.ones((60, 60), bool)
    v[:, 30:] = False
    L[:, 30:] = 255.0                                                           # garbage under the mask
    out = pp.meanstd(L, v, 7.0, 4.0, 48.0)
    assert np.allclose(out[:, :25], 128.0, atol=1.0)                            # the valid half sees only its own (flat) statistics


def test_clahe_tile_grid_is_the_window_in_patches():
    img = image(112, 140)
    s1, s2 = pp.settings({"local_norm": "clahe", "size_patches": 1}), pp.settings({"local_norm": "clahe", "size_patches": 2})
    v = np.ones(img.shape[:2], bool)
    a, b = pp.apply(img, v, 14, s1), pp.apply(img, v, 14, s2)
    assert not np.array_equal(a, b)                                             # 14 px tiles vs 28 px tiles differ


def test_gamma_stretch():
    a = np.array([0, 300, 344, 420, 503, 700], np.uint16)
    lin = r2.stretch_value(a, 344, 503)
    assert list(lin) == list(r2.stretch_value(a, 344, 503, 1.0)) and lin[0] == 0 and lin[1] == 1 and lin[-1] == 255
    g = r2.stretch_value(a, 344, 503, 0.7)
    assert g[0] == 0 and g[1] == 1 and g[-1] == 255 and g[3] > lin[3]            # gamma < 1 brightens the mid-tones


def test_store_guard_knows_the_preprocess_setting():
    base = {"map_kind": "rgb", "projection": "pca"}
    check_store_compatible(base, dict(base))                                     # old store (no key) = no preprocess
    check_store_compatible({**base, "preprocess": {"local_norm": "clahe"}}, {**base, "preprocess": {"local_norm": "clahe"}})
    with pytest.raises(ValueError, match="preprocess"):
        check_store_compatible(base, {**base, "preprocess": {"local_norm": "clahe"}})
