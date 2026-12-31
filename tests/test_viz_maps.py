"""Unit tests for geoloc.viz.maps (synthetic GeoTIFFs, no dataset needed)."""

import os

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin

from geoloc.viz import maps
from geoloc.viz.maps import (heading_rose, km_extent, map_thumbnail, pick_examples, plot_tracks,
                             points_km, thumbnail_shape)

LEFT, TOP, GSD = 694_800.0, 3_130_700.0, 0.3


def _tif(path, w=400, h=300, count=3, dtype="uint8", nodata=None):
    a = (np.arange(w * h * count) % 251).reshape(count, h, w).astype(dtype)
    with rasterio.open(path, "w", driver="GTiff", width=w, height=h, count=count, dtype=dtype,
                       crs="EPSG:32649", transform=from_origin(LEFT, TOP, GSD, GSD),
                       nodata=nodata) as dst:
        dst.write(a)
    return path


def test_thumbnail_shape():
    assert thumbnail_shape(40961, 27770, 2048) == (1388, 2048)
    assert thumbnail_shape(400, 300, 2048) == (300, 400)            # never enlarged


def test_map_thumbnail_extent_and_size(tmp_path):
    rgb, ext = map_thumbnail(_tif(tmp_path / "m.tif"), max_px=100, cache_dir=None)
    assert rgb.shape == (75, 100, 3) and rgb.dtype == np.uint8
    assert ext == pytest.approx((LEFT, LEFT + 400 * GSD, TOP - 300 * GSD, TOP))
    assert km_extent(ext) == pytest.approx((0.0, 0.12, 0.0, 0.09))
    grey, _ = map_thumbnail(_tif(tmp_path / "g.tif", count=1, dtype="float32", nodata=0.0),
                            max_px=100, cache_dir=None)
    assert grey.shape == (75, 100, 3) and grey.dtype == np.uint8
    assert (grey[..., 0] == grey[..., 2]).all()                      # 1 band -> grey RGB


def test_map_thumbnail_cache(tmp_path, monkeypatch):
    tif, cache = _tif(tmp_path / "m.tif"), tmp_path / "thumbs"
    rgb, ext = map_thumbnail(tif, max_px=100, cache_dir=cache)
    assert len(list(cache.glob("*.npz"))) == 1

    def no_read(*a, **k):
        raise AssertionError("raster read although the thumbnail is cached")
    monkeypatch.setattr(maps.rasterio, "open", no_read)
    rgb2, ext2 = map_thumbnail(tif, max_px=100, cache_dir=cache)     # served from the cache
    assert np.array_equal(rgb, rgb2) and ext2 == pytest.approx(ext)
    monkeypatch.undo()
    map_thumbnail(tif, max_px=50, cache_dir=cache)                   # other size: new entry
    st = os.stat(tif)
    os.utime(tif, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))       # file changed: new entry
    map_thumbnail(tif, max_px=100, cache_dir=cache)
    assert len(list(cache.glob("*.npz"))) == 3


def test_points_km_and_plot_tracks(tmp_path):
    ext = (LEFT, LEFT + 1000.0, TOP - 2000.0, TOP)
    meta = pd.DataFrame({"e": [LEFT + 500.0, LEFT + 1000.0], "n": [TOP - 2000.0, TOP],
                         "split": ["dev", "test"]})
    x, y = points_km(meta, ext)
    assert x == pytest.approx([0.5, 1.0]) and y == pytest.approx([0.0, 2.0])
    with pytest.raises(ValueError):
        points_km(meta.drop(columns=["e", "n"]).assign(lat=28.2, lon=113.0), ext)
    fig, ax = plt.subplots()
    plot_tracks(ax, meta, np.zeros((4, 2, 3), np.uint8), ext, color_by="split",
                colors={"test": "red"})
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["dev (1)", "test (1)"]
    assert ax.get_aspect() == 1.0
    plt.close(fig)


def test_heading_rose_and_pick_examples():
    fig = plt.figure()
    ax = heading_rose(fig.add_subplot(projection="polar"), [0, 1, -1, 90, 359.5], bins=4)
    assert [p.get_height() for p in ax.patches] == [4, 1, 0, 0]   # -1 and 359.5 count as north
    plt.close(fig)
    meta = pd.DataFrame({"k": list("aaabb"), "i": range(5)})
    ex = pick_examples(meta, {"a": meta.k == "a", "b": meta.k == "b", "none": meta.k == "z"})
    assert ex.example.tolist() == ["a", "b"] and ex.i.tolist() == [1, 4]


def test_plot_tracks_draws_excluded_last():
    ext = (LEFT, LEFT + 1000.0, TOP - 1000.0, TOP)
    meta = pd.DataFrame({"e": [LEFT + 1.0] * 3, "n": [TOP - 1.0] * 3,
                         "split": ["excluded", "test", "dev"]})
    fig, ax = plt.subplots()
    plot_tracks(ax, meta, np.zeros((2, 2, 3), np.uint8), ext)
    assert [t.get_text() for t in ax.get_legend().get_texts()] == [
        "dev (1)", "test (1)", "excluded (1)"]
    assert [c.get_label() for c in ax.collections][-1] == "excluded (1)"   # drawn on top
    plt.close(fig)
