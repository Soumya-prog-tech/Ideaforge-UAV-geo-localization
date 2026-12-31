"""O1 map prep + reader on a tiny synthetic EPSG:4326 map (no dataset needed)."""

import json

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from geoloc.geometry.crs import latlon_to_utm, utm_to_pixel
from geoloc.offline.map_prep import build_mosaic_vrt, prepare_site
from geoloc.offline.map_store import PreparedMap

RES = 2.682209014892578e-06          # UAV-VisLoc pixel size (deg)
LON0, LAT0 = 120.10, 30.95           # top-left corner; UTM zone 51 (like sites 08/09)
W, H = 640, 480                      # ~154 m x 143 m
DOTS = [(100, 80), (320, 240), (550, 400), (40, 430)]   # (col, row) of 5x5 bright squares
CFG = dict(gsd_m=0.30, overview_factors=[2, 4, 8], resampling="lanczos",
           overview_resampling="average", valid_alpha_min=128, compress="deflate",
           block_px=128, window_px=200, warp_mem_mb=64)   # small windows: exercise windowing


def _pattern():
    """Smooth background (50-150, never 0) + bright dots, in all 3 bands with distinct scales."""
    yy, xx = np.mgrid[0:H, 0:W]
    base = (100 + 30 * np.sin(xx / 37.0) + 20 * np.cos(yy / 23.0)).astype(np.float32)
    for c, r in DOTS:
        base[r - 2:r + 3, c - 2:c + 3] = 250
    return np.stack([base, base * 0.8, base * 0.6]).astype(np.uint8)


def _write_src(path, arr, lon0=LON0, lat0=LAT0):
    with rasterio.open(path, "w", driver="GTiff", width=arr.shape[2], height=arr.shape[1],
                       count=3, dtype="uint8", crs="EPSG:4326",
                       transform=from_origin(lon0, lat0, RES, RES), photometric="RGB") as d:
        d.write(arr)


def _dot_latlon(c, r):
    """lat/lon of the centre of source pixel (col c, row r)."""
    return LAT0 - (r + 0.5) * RES, LON0 + (c + 0.5) * RES


def _centroid(img, x, y, r=6):
    x0, y0 = int(x) - r, int(y) - r
    win = img[y0:y0 + 2 * r + 1, x0:x0 + 2 * r + 1].astype(float)
    win = np.clip(win - (win.max() + np.median(win)) / 2, 0, None)  # dot only, above half max
    yy, xx = np.mgrid[y0:y0 + win.shape[0], x0:x0 + win.shape[1]]
    return np.sum(win * (xx + 0.5)) / win.sum(), np.sum(win * (yy + 0.5)) / win.sum()


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    d = tmp_path_factory.mktemp("map")
    _write_src(d / "src.tif", _pattern())
    manifest = prepare_site("99", [d / "src.tif"], d / "out", CFG, log=lambda *_: None)
    return d / "out", manifest


def test_square_pixels_and_utm_zone(prepared):
    out, m = prepared
    assert m["epsg"] == 32651
    with rasterio.open(out / "map_rgb.tif") as ds:
        assert ds.crs.to_epsg() == 32651 and ds.count == 3
        assert ds.transform.a == pytest.approx(0.30) and ds.transform.e == pytest.approx(-0.30)
        assert ds.transform.b == 0 and ds.transform.d == 0
        # target-aligned: origin is a whole multiple of the GSD
        assert ds.transform.c / 0.30 == pytest.approx(round(ds.transform.c / 0.30), abs=1e-6)
        assert ds.transform.f / 0.30 == pytest.approx(round(ds.transform.f / 0.30), abs=1e-6)
        assert ds.profile["tiled"] and ds.compression.name.lower() == "deflate"
    with rasterio.open(out / "map_gray.tif") as ds:
        assert ds.count == 1 and ds.crs.to_epsg() == 32651


def test_known_latlon_lands_on_pattern(prepared):
    out, m = prepared
    with rasterio.open(out / "map_gray.tif") as ds:
        img = ds.read(1)
        for c, r in DOTS:
            lat, lon = _dot_latlon(c, r)
            e, n, _ = latlon_to_utm(lat, lon, epsg=m["epsg"])
            x, y = utm_to_pixel(e, n, ds.transform)
            cx, cy = _centroid(img, x, y)
            assert np.hypot(cx - x, cy - y) < 1.0, (c, r, cx, cy, x, y)


def test_mask_marks_outside_source(prepared):
    out, _ = prepared
    with rasterio.open(out / "map_rgb.tif") as ds:
        mask = ds.read_masks(1)
        data = ds.read(1)
        assert mask[mask.shape[0] // 2, mask.shape[1] // 2] == 255
        # the lat/lon rectangle is rotated ~1.5 deg in UTM: some corner pixels are outside
        assert (mask == 0).any() and (data[mask == 0] == 0).all()
        assert (data[mask == 255] > 0).all()   # the pattern is never 0 inside


def test_overviews_and_gsds(prepared):
    out, m = prepared
    assert [o["factor"] for o in m["overviews"]] == [2, 4, 8]
    for o in m["overviews"]:
        assert o["gsd_m"][0] == pytest.approx(0.30 * o["factor"], rel=0.02)
    for name in ("map_rgb.tif", "map_gray.tif"):
        with rasterio.open(out / name) as ds:
            assert ds.overviews(1) == [2, 4, 8]
            with rasterio.open(out / name, overview_level=2) as ov:  # mask overviews too
                assert (ov.read_masks(1) == 0).any() and (ov.read_masks(1) == 255).any()
    saved = json.loads((out / "manifest.json").read_text())
    assert saved["epsg"] == 32651 and saved["gsd_m"] == pytest.approx(0.30)
    assert {"sources", "transform", "bounds_utm", "bounds_latlon", "created",
            "code_version"} <= set(saved)


def test_reader_full_resolution_window_matches_file(prepared):
    out, m = prepared
    pm = PreparedMap(out, kind="gray")
    with rasterio.open(out / "map_gray.tif") as ds:
        full, tf = ds.read(1), ds.transform
    # a window aligned with the base grid at the base GSD must be an exact copy
    c0, r0, c1, r1 = 50, 60, 250, 210
    left, top = tf * (c0, r0)
    right, bottom = tf * (c1, r1)
    w = pm.read((left, bottom, right, top), gsd_m=0.30, resampling="nearest")
    assert w.level == -1 and w.data.shape == (1, r1 - r0, c1 - c0)
    assert w.transform.c == pytest.approx(left) and w.transform.f == pytest.approx(top)
    assert np.array_equal(w.data[0], full[r0:r1, c0:c1]) and w.valid.all()


def test_reader_picks_overview_and_finds_dot(prepared):
    out, m = prepared
    pm = PreparedMap(out, kind="gray")
    assert pm.choose_level(0.2) == -1 and pm.choose_level(0.3) == -1
    assert pm.choose_level(1.0) == 0 and pm.choose_level(1.3) == 1 and pm.choose_level(50) == 2
    c, r = DOTS[1]
    lat, lon = _dot_latlon(c, r)
    e, n, _ = latlon_to_utm(lat, lon, epsg=m["epsg"])
    w = pm.read((e - 30, n - 30, e + 30, n + 30), gsd_m=0.5)  # 120 x 120 px, from the 0.6 m level
    assert w.level == -1 and w.data.shape == (1, 120, 120)
    cx, cy = _centroid(w.data[0], 60, 60)
    assert np.hypot(cx - 60, cy - 60) < 1.0
    w = pm.read((e - 60, n - 60, e + 60, n + 60), gsd_m=0.75)
    assert w.level == 0 and w.data.shape == (1, 160, 160)


def test_reader_outside_map_is_invalid(prepared):
    out, _ = prepared
    pm = PreparedMap(out, kind="rgb")
    left, bottom, right, top = pm.bounds
    w = pm.read((right - 20, bottom + 40, right + 20, bottom + 80), gsd_m=0.5)
    assert w.data.shape == (3, 80, 80)
    assert not w.valid[:, -10:].any() and w.valid[:, :10].any()
    assert (w.data[:, ~w.valid] == 0).all()


def test_mosaic_vrt_equals_original(tmp_path):
    arr = _pattern()
    _write_src(tmp_path / "full.tif", arr)
    tiles = []
    for i, (r0, r1) in enumerate([(0, 200), (200, H)]):
        for j, (c0, c1) in enumerate([(0, 300), (300, W)]):
            p = tmp_path / f"t{i}{j}.tif"
            _write_src(p, arr[:, r0:r1, c0:c1], LON0 + c0 * RES, LAT0 - r0 * RES)
            tiles.append(p)
    vrt = build_mosaic_vrt(tiles[::-1], tmp_path / "m.vrt")  # order must not matter
    with rasterio.open(vrt) as v, rasterio.open(tmp_path / "full.tif") as f:
        assert (v.width, v.height) == (W, H)
        assert np.allclose(list(v.transform), list(f.transform))
        assert np.array_equal(v.read(), arr)


@pytest.mark.parametrize("gsd", [0.6, 1.2, 1.47, 2.4])
def test_reader_mask_aligned_at_overview_levels(prepared, gsd):
    """Regression: valid pixels never black, and valid area matches full resolution.

    rasterio's boundless read_masks on an overview-level dataset returned a shifted mask
    (site 06 thumbnail: grey strip on one side, 'valid' black wedges on the others).
    """
    out, _ = prepared
    pm = PreparedMap(out, kind="rgb")
    full = pm.read(pm.bounds, gsd_m=0.30)
    w = pm.read(pm.bounds, gsd_m=gsd)
    assert w.level >= 0
    assert ((w.data > 0).any(axis=0) | ~w.valid).all()          # valid -> has data
    assert abs(w.valid.mean() - full.valid.mean()) < 0.03       # same footprint


# ---- src_nodata: black wedges inside the source's bounding box (Thermal-UAV ref.tif) --------

WEDGE = 150                          # all-black triangle in the top-left corner: col + row < 150
R0_PX = (200, 300)                   # (col, row) of a single pixel with only R = 0


def _nodata_src():
    a = _pattern()
    yy, xx = np.mgrid[0:H, 0:W]
    a[:, (xx + yy) < WEDGE] = 0
    a[0, R0_PX[1], R0_PX[0]] = 0
    return a


def _mask_at(path, epsg, c, r):
    """Mask value of the prepared file at the centre of source pixel (col c, row r)."""
    lat, lon = _dot_latlon(c, r)
    e, n, _ = latlon_to_utm(lat, lon, epsg=epsg)
    with rasterio.open(path) as ds:
        x, y = utm_to_pixel(e, n, ds.transform)
        return int(ds.read_masks(1)[int(y), int(x)])


@pytest.mark.parametrize("src_nodata", [0, None])
def test_src_nodata_masks_all_band_black_only(tmp_path, src_nodata):
    _write_src(tmp_path / "src.tif", _nodata_src())
    man = prepare_site("98", [tmp_path / "src.tif"], tmp_path / "out",
                       {**CFG, "src_nodata": src_nodata}, log=lambda *_: None)
    assert man["params"]["src_nodata"] == src_nodata
    out = tmp_path / "out"
    for f in ("map_rgb.tif", "map_gray.tif"):
        wedge = _mask_at(out / f, man["epsg"], 30, 30)
        assert wedge == (0 if src_nodata == 0 else 255), f         # null: today's behaviour
        assert _mask_at(out / f, man["epsg"], *R0_PX) == 255, f    # only R = 0: still valid
        assert _mask_at(out / f, man["epsg"], 400, 350) == 255, f  # normal area
        assert _mask_at(out / f, man["epsg"], 90, 90) == 255, f    # just outside the wedge
    with rasterio.open(out / "map_rgb.tif") as ds:                 # overview masks follow
        assert ds.read_masks(1, out_shape=(ds.height // 8, ds.width // 8))[2, 2] == \
            (0 if src_nodata == 0 else 255)


# ---- src_nodata "auto": declared nodata if any, else all-bands-0 -----------------------------

def test_resolve_src_nodata():
    from geoloc.offline.map_prep import resolve_src_nodata

    class Src:
        def __init__(self, nodata):
            self.nodata = nodata
    assert resolve_src_nodata(Src(None), None) is None and resolve_src_nodata(Src(5), None) is None
    assert resolve_src_nodata(Src(None), 0) == 0 and resolve_src_nodata(Src(None), "auto") == 0
    assert resolve_src_nodata(Src(7.0), "auto") == 7.0


@pytest.mark.parametrize("declared", [None, 7])
def test_src_nodata_auto(tmp_path, declared):
    """No declared nodata: the black wedge is masked (auto -> 0). Declared nodata 7: pixels
    that are 7 in all bands are masked, the black wedge stays valid (auto -> 7)."""
    a = _nodata_src()
    yy, xx = np.mgrid[0:H, 0:W]
    a[:, (W - xx + yy) < WEDGE] = 7                     # a top-right wedge of value 7
    with rasterio.open(tmp_path / "src.tif", "w", driver="GTiff", width=W, height=H, count=3,
                       dtype="uint8", crs="EPSG:4326", transform=from_origin(LON0, LAT0, RES, RES),
                       photometric="RGB", nodata=declared) as d:
        d.write(a)
    man = prepare_site("97", [tmp_path / "src.tif"], tmp_path / "out", {**CFG, "src_nodata": "auto"},
                       log=lambda *_: None)
    want = 0 if declared is None else 7
    assert man["params"]["src_nodata"] == want and man["params"]["src_nodata_setting"] == "auto"
    rgb = tmp_path / "out" / "map_rgb.tif"
    assert _mask_at(rgb, man["epsg"], 30, 30) == (0 if declared is None else 255)    # black
    assert _mask_at(rgb, man["epsg"], W - 30, 30) == (255 if declared is None else 0)  # 7s
    assert _mask_at(rgb, man["epsg"], 400, 350) == 255
