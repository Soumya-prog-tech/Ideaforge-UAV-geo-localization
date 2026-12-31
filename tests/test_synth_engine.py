"""Synthetic pair engine (geoloc/synth/render.py, sensor_stage.py, engine.py): geometry round trips, sensor stage, one sample end to end on a
fake map + DEM (CPU, generator none), shard round trip, the block split and its leak guard, and the real held-out sets."""

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from rasterio.transform import Affine

from geoloc.geometry.attitude import rotation_world_to_camera_official
from geoloc.geometry.crs import utm_to_latlon
from geoloc.geometry.dem_height import DemSurface
from geoloc.synth import engine as EN
from geoloc.synth import render as RD
from geoloc.synth import sensor_stage as SS

REPO = Path(__file__).resolve().parents[1]
EPSG = 32643
L, B, SIDE = 300000.0, 2100000.0, 12000.0          # fake map: 12 km square
CAM_ROW = {"cam_fx": 200.27, "cam_fy": 200.20, "cam_cx": 158.88, "cam_cy": 131.69, "cam_k1": -0.2570, "cam_k2": 0.0483,
           "cam_p1": 0.00012, "cam_p2": 0.00147, "cam_k3": 0.0}


def texture(E, N):
    return 128 + 60 * np.sin(E / 37.0) * np.cos(N / 23.0) + 40 * np.sin((E + N) / 61.0)


class FakeMap:
    """PreparedMap.read stand-in: the analytic texture point-sampled at pixel centres; valid inside the 12 km square."""

    def read(self, bounds, gsd_m, resampling="average"):
        left, bottom, right, top = bounds
        w, h = round((right - left) / gsd_m), round((top - bottom) / gsd_m)
        E = left + (np.arange(w) + 0.5) * gsd_m
        N = top - (np.arange(h) + 0.5) * gsd_m
        EE, NN = np.meshgrid(E, N)
        valid = (EE >= L) & (EE <= L + SIDE) & (NN >= B) & (NN <= B + SIDE)
        data = np.where(valid, np.clip(texture(EE, NN), 0, 255), 0).astype(np.uint8)[None]
        return SimpleNamespace(data=data, valid=valid)


def fake_dem(margin=9000.0, res=30.0):
    n = int((SIDE + 2 * margin) / res)
    E = L - margin + (np.arange(n) + 0.5) * res
    N = B + SIDE + margin - (np.arange(n) + 0.5) * res
    EE, NN = np.meshgrid(E, N)
    z = 100 + 0.01 * (EE - L) + 15 * np.sin((EE - L) / 900.0) * np.cos((NN - B) / 700.0)      # slope + hills
    return DemSurface(z, Affine(res, 0, L - margin, 0, -res, B + SIDE + margin))


def fake_context(heldout_en=((L + 9500.0, B + 9500.0),)):
    cfg = EN.EngineConfig(map="fake", map_dir=Path("."), dem_utm=Path("."), dem_tiles=[], epsg=EPSG, real_set="d1", alt_m=(100.0, 600.0),
                          prior_radius_m=2000.0, search_px=256, generator="none")
    ctx = EN.Context.__new__(EN.Context)
    ctx.cfg, ctx.bounds, ctx.native_gsd, ctx.gray, ctx.dem = cfg, (L, B, L + SIDE, B + SIDE), 1.0, FakeMap(), fake_dem()
    ctx.camera, ctx.gen, ctx.n_cameras = RD.Camera.from_row(CAM_ROW), None, 1
    ctx.attitudes = np.array([[-6.7, 0.3, 30.0], [3.0, -3.3, 200.0], [-15.0, 10.0, 95.0]])
    ctx.levels = np.array([[20500.0, 900.0], [19900.0, 600.0]])
    lat, lon = utm_to_latlon(np.array([e for e, _ in heldout_en]), np.array([n for _, n in heldout_en]), EPSG)
    ctx.heldout = pd.DataFrame({"lat_gtruth": lat, "lon_gtruth": lon, "alt": [300.0] * len(heldout_en)})
    ctx.set_blocks(EN.make_blocks(ctx))
    return ctx


@pytest.fixture(scope="module")
def ctx():
    return fake_context()


def attitudes():
    return [(0.0, 0.0, 0.0), (30.0, -8.0, 5.0), (200.0, 6.0, -19.0), (95.0, -15.0, 11.0)]


def test_rotation_is_the_official_one():
    for yaw, pitch, roll in attitudes():
        R = RD.cam_to_world(yaw, pitch, roll, 0.7)
        assert np.allclose(R.T, rotation_world_to_camera_official(yaw, pitch, roll, None, 0.7), atol=1e-12)


@pytest.mark.parametrize("att", attitudes())
@pytest.mark.parametrize("h", [100.0, 3000.0])
def test_cast_project_round_trip_on_dem(att, h):
    cam, dem = RD.Camera.from_row(CAM_ROW), fake_dem()
    R = RD.cam_to_world(*att, 0.4)
    G = (L + 6000.0, B + 6000.0)
    C = RD.place_camera(cam, R, G, h, dem)
    assert C[2] - dem.height(C[0], C[1]) == pytest.approx(h, abs=1e-6)                     # h above the DEM under the camera
    P0, ok0 = RD.cast(cam, R, C, np.array([cam.width / 2]), np.array([cam.height / 2]), dem)
    assert ok0[0] and math.hypot(P0[0, 0] - G[0], P0[0, 1] - G[1]) < 1e-3                  # the centre ray meets G
    u, v = RD.pixel_grid(cam.width, cam.height, 8)
    P, ok = RD.cast(cam, R, C, u, v, dem)
    assert ok.all()
    assert np.abs(P[:, 2] - dem.height(P[:, 0], P[:, 1])).max() <= RD.HEIGHT_TOL             # on the DEM
    uv = RD.project(cam, R, C, P)
    assert np.hypot(uv[:, 0] - u.ravel(), uv[:, 1] - v.ravel()).max() < 1e-6                 # exact inverse of the forward model


def test_sensor_stage_deterministic_and_polarity():
    x = (np.add.outer(np.arange(256), np.arange(320)) % 256).astype(np.uint8)
    a, pa = SS.apply(x, np.random.default_rng(1), np.array([[20000.0, 800.0]]), SS.SensorConfig(polarity_p=0.0))
    b, _ = SS.apply(x, np.random.default_rng(1), np.array([[20000.0, 800.0]]), SS.SensorConfig(polarity_p=0.0))
    c, pc = SS.apply(x, np.random.default_rng(1), np.array([[20000.0, 800.0]]), SS.SensorConfig(polarity_p=1.0))
    assert a.dtype == np.uint16 and np.array_equal(a, b)
    assert not pa["inverted"] and pc["inverted"]
    assert np.corrcoef(a.ravel(), x.ravel())[0, 1] > 0.9 and np.corrcoef(c.ravel(), x.ravel())[0, 1] < -0.9
    lo, hi = np.percentile(a, [1, 99])
    assert lo == pytest.approx(20000, abs=2) and (hi - lo) == pytest.approx(pa["level_span"], rel=0.01)


def test_blocks_split_and_forced_test(ctx):
    b = ctx.blocks
    assert len(b) == 144
    n = b.split.value_counts()
    assert (n["train"], n["val"], n["test"]) == (116, 14, 14)           # round(0.1 x 144) = 14 val, 14 test
    forced = b[b.forced_test]
    assert (forced.split == "test").all() and len(forced) >= 1
    assert ((forced.bx == int((L + 9500) // 1000)) & (forced.by == int((B + 9500) // 1000))).any()   # the held-out frame's block
    again = fake_context()
    assert again.blocks.equals(b)                                                            # seeded


def test_make_sample_end_to_end(ctx):
    s = EN.make_sample(ctx, "train", 3)
    m = s["meta"]
    cam = ctx.camera
    assert s["thermal"].shape == (cam.height, cam.width) and s["thermal"].dtype == np.uint16
    assert s["pan"].shape == (cam.height, cam.width) and m["frame_valid"] >= ctx.cfg.min_valid
    assert s["corr_px"].shape == (32, 40, 2) and s["corr_ok"].all()
    # stored correspondences reproject to the 1/8 grid
    p = m["pose"]
    R = RD.cam_to_world(p["yaw"], p["pitch"], p["roll"], p["grid_convergence_deg"])
    left, top = m["search"]["bounds"][0], m["search"]["bounds"][3]
    enz = s["corr_enz"].reshape(-1, 3).astype(np.float64)
    uv = RD.project(cam, R, p["C_enz"], np.stack([left + enz[:, 0], top - enz[:, 1], enz[:, 2]], -1))
    gu, gv = RD.pixel_grid(cam.width, cam.height, 8)
    assert np.hypot(uv[:, 0] - gu.ravel(), uv[:, 1] - gv.ravel()).max() < 0.05             # float32 storage of metre offsets
    # the rendered view agrees with the map at the correspondences (texture is analytic)
    E, N = left + enz[:, 0], top - enz[:, 1]
    pan8 = s["pan"][np.clip(np.round(gv).astype(int), 0, cam.height - 1), np.clip(np.round(gu).astype(int), 0, cam.width - 1)]
    assert np.corrcoef(pan8.ravel().astype(float), texture(E, N))[0, 1] > 0.9
    # leak guard: no forced-test ground in a train frame; forced-test blocks masked in its search crop
    assert not (ctx.block_code(E, N) == EN.FORCED).any()
    # determinism
    t = EN.make_sample(ctx, "train", 3)
    assert np.array_equal(t["thermal"], s["thermal"]) and np.array_equal(t["search"], s["search"]) and t["meta"]["pose"] == m["pose"]
    assert EN.make_sample(ctx, "train", 4)["meta"]["pose"] != m["pose"]


def test_search_crop_masks_forced_blocks(ctx):
    rng = np.random.default_rng(0)
    G = (L + 9500.0, B + 9500.0)
    sc = EN.search_crop(ctx, G, 300.0, rng, mask_forced=True)
    h, w = sc["valid"].shape
    b, g = sc["bounds"], sc["gsd"]
    E, N = np.meshgrid(b[0] + (np.arange(w) + 0.5) * g, b[3] - (np.arange(h) + 0.5) * g)
    forced = ctx.block_code(E, N) == EN.FORCED
    assert forced.any() and not sc["valid"][forced].any() and (sc["img"][forced] == 0).all() and sc["masked_forced_frac"] > 0


def test_shard_round_trip(ctx, tmp_path):
    w = EN.ShardWriter(tmp_path, "train-0000000", shard_size=2)
    samples = [EN.make_sample(ctx, "train", i) for i in range(3)]
    for s in samples:
        w.add(s)
    man = w.close()
    assert len(man) == 3 and sorted(p.name for p in tmp_path.glob("*.tar")) == ["train-0000000-00000.tar", "train-0000000-00001.tar"]
    back = [s for p in sorted(tmp_path.glob("*.tar")) for s in EN.read_shard(p)]
    for a, b in zip(samples, back):
        assert a["meta"] == b["meta"]
        for k in ("thermal", "pan", "search", "search_valid", "corr_px", "corr_enz", "corr_ok"):
            assert np.array_equal(a[k], b[k]), k


@pytest.mark.skipif(not (REPO / "data/high_altitude_kit/metadata.csv").exists() or not (REPO / "data/processed/ideaforge_meta.parquet").exists(),
                    reason="real metadata not present")
def test_real_heldout_sets():
    from geoloc.synth import heldout
    f = heldout.frames()
    assert f.groupby(["set", "split"]).size().to_dict() == {("d1", "dev"): 377, ("d1", "test"): 123, ("high", "dev"): 360, ("high", "test"): 140}
    assert heldout.high_blocks(f[f.set == "high"]).nunique() == 87
    assert f.pitch.between(-180, 180).all() and f.roll.between(-180, 180).all()


_POOL_CTX = None


def _pool_stage_a(i):
    return EN.stage_a(_POOL_CTX, "train", i)


def test_parallel_stages_equal_serial(ctx):
    """Forked stage-A workers + a batched generator call + stage B give the serial make_sample's sample (generator none)."""
    import multiprocessing as mp
    global _POOL_CTX
    _POOL_CTX = ctx
    idx = [5, 6, 7]
    with mp.get_context("fork").Pool(2) as pool:
        parts = pool.map(_pool_stage_a, idx)
    lws = EN.run_generator(ctx, [p["gen_in"] for p in parts], [p["meta"]["style"]["condition"] for p in parts])
    for i, p, lw in zip(idx, parts, lws):
        par, ser = EN.stage_b(ctx, p, lw), EN.make_sample(ctx, "train", i)
        assert par["meta"]["pose"] == ser["meta"]["pose"] and par["meta"]["sensor"] == ser["meta"]["sensor"]
        for k in ("thermal", "pan", "search", "search_valid", "corr_px", "corr_enz", "corr_ok"):
            assert np.array_equal(par[k], ser[k]), k


# ---------------------------------------------------------------- thermal_map source (fake rasters)

def thermal_texture(E, N):
    return 255 - texture(E, N)                                                              # an inverted look of the PAN texture


def write_raster(path, dtype="uint8", crs=EPSG, gsd=2.0, hole=True, scale=1.0, offset=0.0, tags=None):
    """The analytic thermal texture over the fake map (+ 500 m), pixel-centre sampled; a nodata hole of 1 km x 1 km at (L + 3 km, B + 3 km)."""
    import rasterio
    from rasterio.transform import from_origin
    left, top = L - 500.0, B + SIDE + 500.0
    n = int((SIDE + 1000.0) / gsd)
    E = left + (np.arange(n) + 0.5) * gsd
    N = top - (np.arange(n) + 0.5) * gsd
    EE, NN = np.meshgrid(E, N)
    v = np.clip(thermal_texture(EE, NN), 0, 255) * scale + offset
    hole_m = (EE > L + 3000) & (EE < L + 4000) & (NN > B + 3000) & (NN < B + 4000) if hole else np.zeros(EE.shape, bool)
    prof = {"driver": "GTiff", "width": n, "height": n, "count": 1, "crs": f"EPSG:{crs}", "transform": from_origin(left, top, gsd, gsd)}
    if dtype == "uint8":
        prof.update(dtype="uint8", nodata=0)
        a = np.where(hole_m, 0, np.clip(np.round(v), 1, 255)).astype(np.uint8)
    else:
        prof.update(dtype="float32", nodata=None)
        a = np.where(hole_m, np.nan, v).astype(np.float32)
    with rasterio.open(path, "w", **prof) as ds:
        ds.write(a, 1)
        ds.update_tags(**(tags or {}))
        ds.build_overviews([2, 4, 8])
    return path


def test_thermal_raster_read_matches_texture(tmp_path):
    from geoloc.synth.thermal_map import ThermalRaster
    tr = ThermalRaster(write_raster(tmp_path / "t.tif"), EPSG)
    assert tr.native_gsd == 2.0 and (tr.lo, tr.hi) == (0.0, 255.0)
    for gsd in (1.0, 2.0, 8.0):
        b = (L + 1000.0, B + 1000.0, L + 1600.0, B + 1500.0)
        w = tr.read(b, gsd)
        h, wd = w.valid.shape
        assert w.data.shape == (1, h, wd) and (h, wd) == (round(500 / gsd), round(600 / gsd)) and w.valid.all()
        E, N = np.meshgrid(b[0] + (np.arange(wd) + 0.5) * gsd, b[3] - (np.arange(h) + 0.5) * gsd)
        ref = np.clip(thermal_texture(E, N), 1, 255)
        assert np.corrcoef(w.data[0].ravel().astype(float), ref.ravel())[0, 1] > (0.99 if gsd <= 2 else 0.95)
        if gsd <= 2:
            assert np.median(np.abs(w.data[0] - ref)) < 3
    w = tr.read((L + 2900.0, B + 2900.0, L + 4100.0, B + 4100.0), 4.0)                       # the hole: invalid inside, valid outside
    E, N = np.meshgrid(L + 2900 + (np.arange(300) + 0.5) * 4, B + 4100 - (np.arange(300) + 0.5) * 4)
    inside = (E > L + 3010) & (E < L + 3990) & (N > B + 3010) & (N < B + 3990)
    outside = (E < L + 2990) | (E > L + 4010) | (N < B + 2990) | (N > B + 4010)
    assert not w.valid[inside].any() and w.valid[outside].all() and (w.data[0][~w.valid] == 0).all()
    off = tr.read((L - 20000.0, B - 20000.0, L - 19000.0, B - 19000.0), 10.0)                # outside the raster
    assert not off.valid.any()


def test_thermal_raster_scaling(tmp_path):
    from geoloc.synth.thermal_map import ThermalRaster
    b = (L + 1000.0, B + 1000.0, L + 1400.0, B + 1400.0)
    ref = ThermalRaster(write_raster(tmp_path / "u8.tif"), EPSG).read(b, 2.0).data[0].astype(float)
    f = write_raster(tmp_path / "f.tif", dtype="float32", scale=0.1, offset=290.0)            # "Kelvin-like" floats 290..315.5
    w = ThermalRaster(f, EPSG, scale=(290.0, 315.5)).read(b, 2.0)
    assert w.valid.all() and np.abs(w.data[0] - ref).max() <= 2
    tagged = write_raster(tmp_path / "ft.tif", dtype="float32", scale=0.1, offset=290.0, tags={"THERMAL_LO": 290.0, "THERMAL_HI": 315.5})
    assert (ThermalRaster(tagged, EPSG).lo, ThermalRaster(tagged, EPSG).hi) == (290.0, 315.5)
    auto = ThermalRaster(f, EPSG)                                                               # percentiles of a decimated read (NaN hole ignored)
    assert 290.0 <= auto.lo < auto.hi <= 315.5 and np.isfinite([auto.lo, auto.hi]).all()


def test_thermal_raster_other_crs(tmp_path):
    """A raster in another UTM zone is warped onto the map's grid."""
    import rasterio
    from rasterio.warp import Resampling, calculate_default_transform, reproject

    from geoloc.synth.thermal_map import ThermalRaster
    src = write_raster(tmp_path / "t.tif", hole=False)
    dst = tmp_path / "t44.tif"
    with rasterio.open(src) as ds:
        tf, w, h = calculate_default_transform(ds.crs, "EPSG:32644", ds.width, ds.height, *ds.bounds)
        prof = {**ds.profile, "crs": "EPSG:32644", "transform": tf, "width": w, "height": h}
        with rasterio.open(dst, "w", **prof) as out:
            reproject(rasterio.band(ds, 1), rasterio.band(out, 1), resampling=Resampling.bilinear)
    tr = ThermalRaster(dst, EPSG)
    b = (L + 5000.0, B + 5000.0, L + 5600.0, B + 5600.0)
    a, r = tr.read(b, 4.0), ThermalRaster(src, EPSG).read(b, 4.0)
    assert a.valid.all() and np.corrcoef(a.data[0].ravel().astype(float), r.data[0].ravel().astype(float))[0, 1] > 0.97


def test_engine_thermal_map_source(ctx, tmp_path):
    """generator thermal_map: the raster through the same rays; pose, search crop and correspondences equal the other sources' (paired)."""
    import dataclasses

    from geoloc.synth.thermal_map import ThermalRaster, describe
    path = write_raster(tmp_path / "t.tif", tags={"SOURCE_PAN": "fake", "CONDITION": "night"})
    tctx = EN.Context.__new__(EN.Context)
    tctx.__dict__.update(ctx.__dict__)
    tctx.cfg = dataclasses.replace(ctx.cfg, generator="thermal_map", thermal_map=path, thermal_map_condition="night")
    tctx._thermal = ThermalRaster(path, EPSG)
    for i in (3, 8):
        a, n = EN.stage_a(tctx, "train", i), EN.stage_a(ctx, "train", i)
        assert a["meta"]["pose"] == n["meta"]["pose"] and np.array_equal(a["search"], n["search"]) and np.array_equal(a["corr_px"], n["corr_px"])
        st = a["meta"]["style"]
        assert st["generator"] == "thermal_map" and st["condition"] == "night" and st["thermal_valid"] >= tctx.cfg.min_valid
        assert np.corrcoef(a["gen_in"].ravel().astype(float), n["gen_in"].ravel().astype(float))[0, 1] < -0.9   # inverted texture vs PAN
        s = EN.make_sample(tctx, "train", i)
        assert s["thermal"].dtype == np.uint16 and s["meta"]["style"]["thermal_map"] == "t.tif"
    d = describe(path)
    assert d["epsg"] == EPSG and d["tags"]["CONDITION"] == "night" and d["gsd"] == [2.0, 2.0] and d["overviews"] == [2, 4, 8]


def test_engine_config_thermal_map(tmp_path):
    y = tmp_path / "e.yaml"
    y.write_text("defaults: {generator: thermal_map, thermal_map_scale: [290, 315]}\nmaps:\n  m:\n    map_dir: x\n    dem_utm: d.tif\n"
                 "    dem_tiles: []\n    epsg: 32643\n    real_set: d1\n    thermal_map: data/t.tif\n")
    c = EN.EngineConfig.load(y, "m")
    assert c.thermal_map == EN.REPO / "data/t.tif" and c.thermal_map_scale == (290.0, 315.0)
    c2 = EN.EngineConfig.load(y, "m", thermal_map="/abs/other.tif", thermal_map_condition="night")
    assert c2.thermal_map == Path("/abs/other.tif") and c2.thermal_map_condition == "night"


def test_check_alignment_finds_shift(tmp_path):
    """A raster whose content is moved 24 m east / 16 m south of the PAN texture is measured as such; polarity reads as inverted."""
    import rasterio

    from geoloc.synth.thermal_map import ThermalRaster, check_alignment
    path = write_raster(tmp_path / "t.tif", hole=False)
    shifted = tmp_path / "s.tif"
    with rasterio.open(path) as ds:
        prof, a = ds.profile, ds.read(1)
        tf = ds.transform
    prof["transform"] = rasterio.Affine(tf.a, 0, tf.c + 24.0, 0, tf.e, tf.f - 16.0)
    with rasterio.open(shifted, "w", **prof) as out:
        out.write(a, 1)
    res = check_alignment(ThermalRaster(shifted, EPSG), FakeMap(), (L + 2000.0, B + 2000.0, L + 6000.0, B + 6000.0), gsd_m=4.0, tile_m=2000.0)
    s = res["summary"]
    assert s["tiles_checked"] == 4 and s["r_negative_share"] == 1.0
    assert abs(s["shift_e_m_median"] - 24.0) < 3 and abs(s["shift_n_m_median"] + 16.0) < 3
    res0 = check_alignment(ThermalRaster(path, EPSG), FakeMap(), (L + 2000.0, B + 2000.0, L + 6000.0, B + 6000.0), gsd_m=4.0)
    assert res0["summary"]["shift_m_median"] < 2 and res0["summary"]["thermal_valid_over_pan"] == 1.0


def test_whole_map_split_reaches_forced_blocks_unmasked(ctx):
    """split all: every block (forced-test ones included) can hold the frame, nothing is masked, a seed stream of its own."""
    assert len(ctx.by_split[EN.ALL]) == len(ctx.blocks)
    keys = {tuple(EN.make_sample(ctx, EN.ALL, i)["meta"]["block"]) for i in range(40)}
    forced = {(int(r.bx), int(r.by)) for r in ctx.blocks[ctx.blocks.forced_test].itertuples()}
    splits = {ctx.block_split[k] for k in keys}
    assert len(splits) >= 2                                                       # not confined to one split
    s = EN.make_sample(ctx, EN.ALL, 0)
    assert s["meta"]["split"] == EN.ALL and s["meta"]["seed"][1] == EN.SEED_ID[EN.ALL]
    assert s["meta"]["search"].get("masked_forced_frac", 0.0) == 0.0
    assert EN.make_sample(ctx, EN.ALL, 0)["meta"]["pose"] != EN.make_sample(ctx, "train", 0)["meta"]["pose"]
    rng = np.random.default_rng(0)
    sc = EN.search_crop(ctx, (L + 9500.0, B + 9500.0), 300.0, rng, mask_forced=False)
    assert sc["masked_forced_frac"] == 0.0 and forced                            # the forced block exists but is not masked


def test_parametric_tables():
    cfg = EN.EngineConfig(map="fake", map_dir=Path("."), dem_utm=Path("."), dem_tiles=[], epsg=EPSG, real_set="high", real_stats="parametric")
    att, lv = EN.parametric_tables(cfg)
    assert att.shape == (4096, 3) and lv.shape == (4096, 2)
    assert np.abs(att[:, :2]).max() <= 12.0 and 3.0 < att[:, 0].std() < 5.0 and 0 <= att[:, 2].min() and att[:, 2].max() < 360
    assert lv[:, 0].min() >= 1000 and lv[:, 0].max() <= 30000 and lv[:, 1].min() >= 300 and lv[:, 1].max() <= 3000
    a2, _ = EN.parametric_tables(cfg)
    assert np.array_equal(att, a2)                                                # seeded
    cfg.parametric = {"pitch_roll_clip_deg": 2.0}
    assert np.abs(EN.parametric_tables(cfg)[0][:, :2]).max() <= 2.0
    cfg.parametric = {"sigma": 1.0}
    with pytest.raises(ValueError):
        EN.parametric_tables(cfg)


def test_export_kit_perturbation():
    import importlib.util
    spec = importlib.util.spec_from_file_location("synth_engine_cli", REPO / "scripts/synth_engine.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    md = pd.DataFrame({"filename": [f"f{i}.png" for i in range(200)], "yaw": ["359.0000"] * 100 + ["10.0000"] * 100,
                       "alt": ["1000.00"] * 200})
    assert cli.perturb_metadata(md.copy(), None, None, 0) is None
    out = cli.perturb_metadata(md, (3.0, 6.0), (0.05, 0.10), 0)
    dh = (out.yaw_reported - out.yaw_true + 180) % 360 - 180
    assert dh.abs().between(3.0 - 1e-3, 6.0 + 1e-3).all() and (dh > 0).any() and (dh < 0).any()
    da = out.alt_reported / out.alt_true - 1
    assert da.abs().between(0.05 - 1e-4, 0.10 + 1e-4).all() and (da > 0).any() and (da < 0).any()
    assert ((md.yaw.astype(float) >= 0) & (md.yaw.astype(float) < 360)).all()
    assert np.allclose(md.alt.astype(float), out.alt_reported)


# ---- camera file mode (real_set None): per-frame camera from a camera file, no real frame read -------------------------------------

CAMS = {"width_px": 320, "height_px": 256, "sample": "interpolate",
        "cameras": {"a": CAM_ROW, "b": {**CAM_ROW, "cam_fx": 202.41, "cam_fy": 202.30, "cam_cx": 163.49, "cam_cy": 121.69, "cam_k1": -0.2776}}}


def test_frame_camera_interpolates_and_picks():
    a, b = CAMS["cameras"]["a"], CAMS["cameras"]["b"]
    c = EN.frame_camera(CAMS, np.random.default_rng([0, 0, 5, 2]))
    assert np.array_equal(c.K, EN.frame_camera(CAMS, np.random.default_rng([0, 0, 5, 2])).K)        # deterministic per rng
    t = (c.K[0, 0] - a["cam_fx"]) / (b["cam_fx"] - a["cam_fx"])
    assert 0 <= t <= 1 and math.isclose(c.K[0, 2], (1 - t) * a["cam_cx"] + t * b["cam_cx"], rel_tol=1e-9)   # one t for every parameter
    assert (c.width, c.height) == (320, 256)
    picked = {EN.frame_camera({**CAMS, "sample": "pick"}, np.random.default_rng(i)).K[0, 0] for i in range(40)}
    assert picked == {a["cam_fx"], b["cam_fx"]}
    with pytest.raises(ValueError):
        EN.frame_camera({**CAMS, "sample": "other"}, np.random.default_rng(0))


def test_camera_file_mode_sample(ctx):
    """camera_for: legacy mode = ctx.camera (unchanged samples); camera file mode = a per-frame camera, recorded in the sample's meta,
    the frame resized to it; the other rng streams are unchanged (same pose as legacy for the same index)."""
    assert ctx.camera_for("train", 3) is ctx.camera
    c2 = EN.Context.__new__(EN.Context)
    c2.__dict__.update(ctx.__dict__)
    c2.cfg = EN.EngineConfig(**{**ctx.cfg.__dict__, "real_set": None, "cameras": CAMS, "real_stats": "parametric"})
    s, legacy = EN.make_sample(c2, "train", 3), EN.make_sample(ctx, "train", 3)
    cam = c2.camera_for("train", 3)
    assert s["meta"]["camera"] == cam.as_dict() and s["meta"]["camera"] != legacy["meta"]["camera"]
    assert s["thermal"].shape == (cam.height, cam.width)
    assert s["meta"]["pose"]["yaw"] == legacy["meta"]["pose"]["yaw"]           # the pose stream does not depend on the camera draw


def test_camera_file_mode_needs_cameras_and_parametric():
    cfg = EN.EngineConfig(map="x", map_dir=Path("."), dem_utm=Path("."), dem_tiles=[], epsg=EPSG, real_set=None)
    c = EN.Context.__new__(EN.Context)
    with pytest.raises(ValueError, match="needs `cameras`"):
        EN.Context.__init__(c, cfg)
    with pytest.raises(ValueError, match="needs `cameras`"):
        EN.Context.__init__(c, EN.EngineConfig(**{**cfg.__dict__, "cameras": CAMS}))       # real_stats still "real"


def test_kit_row_matches_export_kit_columns():
    import importlib.util
    spec = importlib.util.spec_from_file_location("synth_engine_cli", REPO / "scripts/synth_engine.py")
    se = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(se)
    m = {"key": "fake_train_0000003", "split": "train", "map": "fake", "epsg": EPSG, "style": {"condition": "day"}, "sensor": {"inverted": False},
         "camera": {"K": [[200.0, 0, 160.0], [0, 201.0, 128.0], [0, 0, 1]], "dist": [-0.25, 0.05, 0.001, 0.002, 0.0]},
         "search": {"prior_en": [L + 5000.0, B + 5000.0]},
         "pose": {"lat": 19.0, "lon": 75.0, "G_lat": 19.001, "G_lon": 75.001, "h_agl": 500.0, "C_enz": [0, 0, 650.0],
                  "yaw": -10.0, "pitch": 2.0, "roll": -1.0}}
    g, c = se.kit_row(m, "ground"), se.kit_row(m, "camera")
    assert g["filename"] == "fake_train_0000003.png" and g["lat_gtruth"] == "19.00100000" and c["lat_gtruth"] == "19.00000000"
    assert g["alt_takeoff_pt_dem"] == "150.00" and g["yaw"] == "350.0000" and g["cam_k3"] == 0.0 and g["cam_p2"] == 0.002
    with pytest.raises(ValueError):
        se.kit_row(m, "other")
