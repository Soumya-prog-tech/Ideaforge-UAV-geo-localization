"""geoloc/refine: geometry, patch spec, perturbation, and a round trip converter -> loader on a tiny synthetic map (CPU, no downloads)."""

import json
import tarfile

import numpy as np
import pandas as pd
import pytest

from geoloc.refine import geometry as G
from geoloc.refine.convert import ConvertConfig, patch_spec
from geoloc.refine.dataset import PerturbConfig, perturb

CAM = {"width": 320, "height": 256, "K": [[202.4054565, 0, 163.4900665], [0, 202.302597, 121.6884155], [0, 0, 1]],
       "distortion_coeffs_k1_k2_p1_p2_k3": [-0.27758503, 0.064913362, 0.000859941, -0.000142806, 0.0],
       "map": {"pan_stretch_p2_p98_counts": [0.0, 255.0]}}


@pytest.fixture()
def cam(tmp_path):
    p = tmp_path / "camera.json"
    p.write_text(json.dumps(CAM))
    return G.camera_from_json(p)


def test_nadir_centre_ray_hits_below_the_camera(cam):
    R = G.rotation(0.0, 0.0, 0.0, 0.0)
    c = np.linalg.solve(cam["K_new"], [(cam["width"] - 1) / 2, (cam["height"] - 1) / 2, 1.0])
    P, ok = G.ground_points(R, [10.0, -5.0, 500.0], c[None])
    assert ok[0] and np.allclose(P[0], [10.0, -5.0], atol=1e-6)


def test_patch_pixels_and_projection_round_trip(cam):
    """A patch whose value encodes its own pixel column: projected at a pose, each frame pixel reads the column of its ground point."""
    size, gsd = 512, 2.0
    patch = np.tile(np.arange(size, dtype=np.float32), (size, 1))
    R = G.rotation(30.0, 3.0, -4.0, 1.1)
    C = np.array([15.0, -20.0, 300.0])
    rays = G.pinhole_rays(cam["K_new"], cam["width"], cam["height"])
    img, val = G.project_patch(patch, gsd, R, C, rays)
    P, _ = G.ground_points(R, C, rays)
    expect = G.to_patch_px(P, gsd, size)[..., 0]
    assert val.mean() > 0.9 and np.abs(img - expect)[val].max() < 1 / 32 + 1e-3        # cv2.remap interpolates in 1/32 px steps


def test_patch_spec_covers_footprint_and_perturbation(cam):
    cfg = ConvertConfig()
    R = G.rotation(10.0, 2.0, 15.0, 1.0)
    C = np.array([1000.0, 2000.0, 800.0])
    fp, ok = G.ground_points(R, C, G.raw_border_rays(cam))
    sigma = 12.0
    s = patch_spec(fp[ok], 800.0, sigma, 202.4, cfg)
    half = s["gsd_m"] * cfg.crop / 2                                       # the GSD rule is the 512 crop's
    reach = np.abs(fp[ok] - [s["centre_e"], s["centre_n"]]).max() + cfg.k_cut * sigma + 800 * np.tan(np.radians(2))
    assert half >= reach * 1.1 - 1e-6 and s["gsd_m"] >= max(0.56, 0.8 * 800 / 202.4)
    low = patch_spec(np.array([[0.0, 0.0], [1.0, 1.0]]), 100.0, 8.0, 202.4, cfg)
    assert not low["coarsened"] and low["gsd_m"] == pytest.approx(0.56)


def test_perturbation_bounds():
    pose = {"C_patch_m": [0.0, 0.0, 1000.0], "yaw_deg": 40.0, "pitch_deg": 3.0, "roll_deg": -2.0, "grid_convergence_deg": 1.1}
    pc = PerturbConfig()
    rng = np.random.default_rng(0)
    for _ in range(300):
        R, C, d = perturb(rng, pose, 20.0, pc, 5.0)
        assert np.hypot(C[0], C[1]) <= 100.0 + 1e-9 and 950 <= C[2] <= 1050
        assert abs(d["dyaw"]) <= 3 and abs(d["dpitch"]) <= 2 and abs(d["droll"]) <= 2
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-9)
    R0 = G.rotation(40.0, 3.0, -2.0, 1.1)
    _, C0, _ = perturb(np.random.default_rng(1), pose, 20.0, pc, 0.0)
    assert np.allclose(C0[:2], 0.0)
    assert np.allclose(G.rotation(40.0, 3.0, -2.0, 1.1), R0)


def test_convert_then_load_round_trip(tmp_path, cam):
    """A tiny map raster and one sample: the converter's record and the loader's tensors agree with the pose that produced them."""
    import cv2
    import rasterio
    from rasterio.transform import Affine

    from geoloc.geometry.crs import latlon_to_utm, utm_to_latlon
    from geoloc.refine.convert import convert_shard
    from geoloc.refine.dataset import RefineDataset, collate
    E0, N0 = 740000.0, 3000000.0
    tif = tmp_path / "pan.tif"
    rng = np.random.default_rng(0)
    with rasterio.open(tif, "w", driver="GTiff", width=4000, height=4000, count=1, dtype="uint16", crs="EPSG:32642",
                       transform=Affine(0.56, 0, E0 - 1120, 0, -0.56, N0 + 1120), tiled=True) as d:
        d.write(rng.integers(1, 255, (1, 4000, 4000), dtype=np.uint16))
    lat, lon = utm_to_latlon(np.array([E0]), np.array([N0]), 32642)
    meta = pd.DataFrame([{"idx": 7, "lat": float(lat[0]), "lon": float(lon[0]), "alt_m": 150.0, "yaw_deg": 20.0, "pitch_deg": 2.0,
                          "roll_deg": 358.0, "donor": 3}])
    src = tmp_path / "src.tar"
    with tarfile.open(src, "w") as t:
        ok, png = cv2.imencode(".png", rng.integers(20000, 21000, (256, 320), dtype=np.uint16))
        ti = tarfile.TarInfo("ir/000007.png")
        ti.size = len(png.tobytes())
        import io
        t.addfile(ti, io.BytesIO(png.tobytes()))
    (tmp_path / "camera.json").write_text(json.dumps(CAM))
    extras = {7: {"split": "train", "block": "b", "clean": True, "realism": "v2", "overlaps_real_high": False,
                  "overlaps_heldout_high": False, "stretch": (0.0, 255.0)}}
    out = tmp_path / "o" / "shards"
    out.mkdir(parents=True)
    r = convert_shard(src, 4, meta, out / "ds4_shard_00.tar", tmp_path / "camera.json", tif, extras)
    pd.DataFrame([{**i, "shard": "ds4_shard_00.tar"} for i in r["index"]]).to_parquet(tmp_path / "o" / "index.parquet")
    pd.DataFrame([{"key": "ds4_000007", "split": "train", "in_clean": True, "alt_m": 150.0}]).to_parquet(tmp_path / "o" / "examples.parquet")
    with tarfile.open(out / "ds4_shard_00.tar") as t:
        rec = json.loads(t.extractfile("ds4_000007.json").read())
        assert t.extractfile("ds4_000007.thermal.png").read() == png.tobytes()          # the frame is copied unchanged
    e, n, _ = latlon_to_utm(np.array([lat[0]]), np.array([lon[0]]), 32642)
    assert np.allclose(rec["pose_true"]["C_utm"][:2], [e[0], n[0]], atol=1e-6)
    c = np.array(rec["pose_true"]["C_utm"][:2]) - rec["patch"]["centre_en"]
    assert np.allclose(rec["pose_true"]["C_patch_m"][:2], c)
    ds = RefineDataset(tmp_path / "o", augment=True)
    ds.set_epoch(3)
    x1, x2 = ds[0], ds[0]
    assert np.allclose(x1["C_init"].numpy(), x2["C_init"].numpy())                     # same epoch and index -> same draw
    ds.set_epoch(4)
    assert not np.allclose(ds[0]["C_init"].numpy(), x1["C_init"].numpy())
    assert x1["thermal"].shape == (1, 256, 320) and x1["map"].shape == (1, 512, 512) and x1["rays"].shape == (256, 320, 3)
    S, gsd = rec["patch"]["size"], rec["patch"]["gsd_m"]
    x0, y0 = x1["crop_xy"].tolist()
    centre = np.array([(x0 + 255.5 - (S - 1) / 2) * gsd, -(y0 + 255.5 - (S - 1) / 2) * gsd, 0.0])
    assert S == 640 and np.allclose(x1["C_true"].numpy() + centre, rec["pose_true"]["C_patch_m"], atol=1e-3)
    assert np.allclose(x1["crop_origin_en"].numpy(), np.array(rec["patch"]["origin_en_top_left_corner"]) + [x0 * gsd, -y0 * gsd])
    b = collate([x1, x2])
    assert b["thermal"].shape == (2, 1, 256, 320) and b["key"] == ["ds4_000007"] * 2


def _one_example(tmp_path, alt=150.0):
    """A converted single-example root (tiny raster, one sample at `alt`)."""
    import io

    import cv2
    import rasterio
    from rasterio.transform import Affine

    from geoloc.geometry.crs import utm_to_latlon
    from geoloc.refine.convert import convert_shard
    E0, N0 = 740000.0, 3000000.0
    tif = tmp_path / "pan.tif"
    rng = np.random.default_rng(0)
    with rasterio.open(tif, "w", driver="GTiff", width=4000, height=4000, count=1, dtype="uint16", crs="EPSG:32642",
                       transform=Affine(0.56, 0, E0 - 1120, 0, -0.56, N0 + 1120), tiled=True) as d:
        d.write(rng.integers(1, 255, (1, 4000, 4000), dtype=np.uint16))
    lat, lon = utm_to_latlon(np.array([E0]), np.array([N0]), 32642)
    meta = pd.DataFrame([{"idx": 7, "lat": float(lat[0]), "lon": float(lon[0]), "alt_m": alt, "yaw_deg": 20.0, "pitch_deg": 2.0,
                          "roll_deg": 358.0, "donor": 3}])
    src = tmp_path / "src.tar"
    with tarfile.open(src, "w") as t:
        _, png = cv2.imencode(".png", rng.integers(20000, 21000, (256, 320), dtype=np.uint16))
        ti = tarfile.TarInfo("ir/000007.png")
        ti.size = len(png.tobytes())
        t.addfile(ti, io.BytesIO(png.tobytes()))
    (tmp_path / "camera.json").write_text(json.dumps(CAM))
    extras = {7: {"split": "train", "block": "b", "clean": True, "realism": "v2", "overlaps_real_high": False,
                  "overlaps_heldout_high": False, "stretch": (0.0, 255.0)}}
    root = tmp_path / "o"
    (root / "shards").mkdir(parents=True)
    r = convert_shard(src, 4, meta, root / "shards/ds4_shard_00.tar", tmp_path / "camera.json", tif, extras)
    pd.DataFrame([{**i, "shard": "ds4_shard_00.tar"} for i in r["index"]]).to_parquet(root / "index.parquet")
    pd.DataFrame([{"key": "ds4_000007", "split": "train", "in_clean": True, "alt_m": alt}]).to_parquet(root / "examples.parquet")
    return root


def test_true_camera_in_the_crop_is_spread_by_the_perturbation(tmp_path):
    """The crop is centred on the PERTURBED pose's footprint, so over many draws the true camera's position in the 512 crop moves with the
    draw (uniform disc of radius k sigma: per-axis SD = k sigma / 2) and follows it (correlation with minus the draw offset); every crop is
    centred, to the pixel, on the perturbed pose's footprint centre. The mean is not 0: with this lens (k1 -0.28, raw border rays out to about
    54 deg) a 2 deg pitch / roll moves the footprint's bounding-box centre about 27 m from the camera at 150 m (and about 13 m per degree of
    the tilt draw)."""
    from geoloc.refine import geometry as G
    from geoloc.refine.dataset import RefineDataset
    ds = RefineDataset(_one_example(tmp_path), augment=False)
    rec = json.loads(ds._read("ds4_000007", "json"))
    Ct = np.asarray(rec["pose_true"]["C_patch_m"], float)
    expect = Ct[:2] - G.footprint_centre(np.asarray(rec["pose_true"]["R_cam_to_enu"]), Ct, ds.border_rays(rec["camera"]))
    R = ds.k() * float(ds[0]["sigma"])
    C, D, clamped, err = [], [], 0, []
    for ep in range(400):
        ds.set_epoch(ep)
        x = ds[0]
        C.append(x["C_true"].numpy()[:2])
        D.append((x["C_init"] - x["C_true"]).numpy()[:2])
        clamped += bool(x["crop_clamped"])
        fc = G.footprint_centre(x["R_init"].numpy().astype(float), x["C_init"].numpy().astype(float), ds.border_rays(rec["camera"]))
        err.append(np.hypot(*fc) / float(x["gsd"]))                     # px from the crop centre
    C, D = np.array(C, float), np.array(D, float)
    assert clamped == 0
    sd = C.std(0)
    assert np.all(np.abs(sd / (R / 2) - 1) < 0.2), (sd, R)                 # spread like the perturbation, not fixed at the centre
    assert np.hypot(*(C.mean(0) - expect)) < 0.25 * R and np.hypot(*expect) > 0.5 * R      # mean = camera - its footprint centre
    assert max(err) <= 0.5 * np.sqrt(2) + 1e-3                             # the crop centre is the perturbed footprint centre (1 px grid)
    assert all(np.corrcoef(C[:, j], -D[:, j])[0, 1] > 0.8 for j in (0, 1))  # the true position moves with the draw
