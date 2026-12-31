"""Unit tests for the Thermal-UAV loader (synthetic data, no dataset needed)."""

import json
import subprocess

import numpy as np
import pandas as pd
import pytest
import rasterio
from pyproj import Transformer
from rasterio.transform import from_origin

from geoloc.io.thermal_uav import (agl_from_dsm, assign_split, build_meta, config_hash,
                                   dsm_ground, git_commit, grid_convergence_deg,
                                   heading_from_yaw, map_validity, parse_site, parse_sub_flight,
                                   read_stamp, stamp_warnings, write_table)

CAMERA = {"width_px": 1280, "height_px": 1024, "hfov_deg": 35.4, "model": "pinhole",
          "calibrated": True, "modality": "IR"}
DS_CFG = {
    "camera_id": "M4T_IR", "utm_epsg": 32649,
    "rules": {"geoid_n_m": -16.1, "ground_percentile": 20, "dsm_read_px": 64,
              "agl_source": "dsm_ground", "agl_disagree_m": 30, "not_nadir_tol_deg": 1.0,
              "map_valid_min_frac": 0.9},
    "exclusions": {"drop_site_prefixes": ["nudt_"]},
    "splits": {"map": {"train": "dev", "valid": "dev", "test": "test"},
               "test_adjacent": ["valid/city1_300_ortho_day"],
               "excluded_flights": ["train/village2_300_ortho_day&fog"]},
}
E0, N0, GSD, SIZE = 697_000.0, 3_126_000.0, 0.3, 2000        # synthetic DSM: 600 m square
BLACK_PX = 100                                     # ref.tif: black wedge, westmost 30 m
TO_LL = Transformer.from_crs("EPSG:32649", "EPSG:4326", always_xy=True)


def test_parse_site():
    assert parse_site("city2_300_ortho_day") == {"area": "city2", "day_night": "day", "fog": False}
    assert parse_site("village2_300_ortho_day&fog") == {
        "area": "village2", "day_night": "day", "fog": True}
    assert parse_site("village2_300_ortho_night&fog") == {
        "area": "village2", "day_night": "night", "fog": True}


def test_parse_sub_flight():
    f = "DJI_202602030733_028_train_changsha_city2_300_ortho_day_DJI_20260203073805_0001_T.JPG"
    assert parse_sub_flight(f) == "202602030733_028"
    with pytest.raises(ValueError):
        parse_sub_flight("IMG_0001.JPG")


def test_agl_from_dsm():
    # 313.9 m ellipsoidal, N = -16.1 m -> 330.0 m orthometric; ground at 30 m -> 300 m AGL
    assert np.isclose(agl_from_dsm(313.9, 30.0, -16.1), 300.0)


def test_grid_convergence_sign():
    """At 113 E (2 deg east of zone 49's central meridian, 111 E), 28.25 N, grid north is
    ~0.95 deg clockwise of true north: a drone pointing true north has phi1 ~ -0.95 deg."""
    conv = grid_convergence_deg(28.25, 113.0, 32649)
    assert conv == pytest.approx(np.degrees(np.radians(2.0) * np.sin(np.radians(28.25))), abs=0.01)
    assert heading_from_yaw(0.0, conv) == pytest.approx(-0.947, abs=0.01)
    assert heading_from_yaw(-179.5, conv) == pytest.approx(179.553, abs=0.01)   # wraps
    assert abs(grid_convergence_deg(28.25, 111.0, 32649)) < 1e-6           # on the meridian


def test_assign_split():
    orig = pd.Series(["train", "valid", "valid", "test", "train", "train"])
    site = pd.Series(["city2_300_ortho_day", "city1_300_ortho_day", "village5_300_ortho_day",
                      "city1_300_ortho_day", "village2_300_ortho_day&fog",
                      "village2_300_ortho_night&fog"])
    split, adj = assign_split(orig, site, DS_CFG["splits"])
    # test city1 is not excluded; only the day&fog flight is, not night&fog
    assert split.tolist() == ["dev", "excluded", "dev", "test", "excluded", "dev"]
    assert adj.tolist() == [False, True, False, False, False, False]   # flag only for adjacency


def _write_rasters(root):
    """DSM: ground 30 m west of E0 + 300 m, 'buildings' 80 m east of it, nodata (0) in the
    northernmost 30 m; ref.tif: same bounds, 3 bands, black (0, 0, 0) in the westmost 30 m and
    no nodata value (like the real ref.tif's wedges)."""
    d = root / "Reference_map" / "changsha"
    d.mkdir(parents=True)
    dsm = np.full((SIZE, SIZE), 30.0, np.float32)
    dsm[:, SIZE // 2:] = 80.0
    dsm[:100] = 0.0
    tf = from_origin(E0, N0 + SIZE * GSD, GSD, GSD)
    kw = dict(driver="GTiff", height=SIZE, width=SIZE, crs="EPSG:32649", transform=tf)
    with rasterio.open(d / "dsm.tif", "w", count=1, dtype="float32", nodata=0.0, **kw) as dst:
        dst.write(dsm, 1)
    ref = np.full((3, SIZE, SIZE), 128, np.uint8)
    ref[:, :, :BLACK_PX] = 0
    ref[0, 500:510, :BLACK_PX] = 7                 # one band non-zero -> valid, not black
    with rasterio.open(d / "ref.tif", "w", count=3, dtype="uint8", **kw) as dst:
        dst.write(ref)
    return d / "dsm.tif", d / "ref.tif"


def _record(split, site, i, e, n, abs_h=313.9, rel_h=300.0, **kw):
    lon, lat = TO_LL.transform(e, n)
    f = f"DJI_202602030733_028_{split}_changsha_{site}_DJI_20260203073805_{i:04d}_T.JPG"
    r = {"name": f"./Data/Thermal-UAV/{split}/changsha/{site}/Thermal/{f}", "lat": lat,
         "lon": lon, "abs_height": abs_h, "rel_height": rel_h, "pitch": -90.0, "yaw": 0.0,
         "roll": 180.0, "cam_size": 9.83, "focal_len": 12.0, "width": 1280.0, "height": 1024.0,
         "fov": 35.4, "TargetLatitude": lat, "TargetLongitude": lon}
    r.update(kw)
    return r


def _write_dataset(root, records, raw_csv_sites=()):
    (root / "metadata").mkdir(parents=True, exist_ok=True)
    for split in ("train", "valid", "test"):
        rs = [r for r in records if f"/{split}/" in r["name"]]
        json.dump(rs, open(root / "metadata" / f"{split}_Thermal.json", "w"))
        for site in {r["name"].split("/")[-3] for r in rs}:
            folder = root / "Thermal-UAV" / split / "changsha" / site
            (folder / "Thermal").mkdir(parents=True, exist_ok=True)
            names = [r["name"].split("/")[-1] for r in rs if f"/{site}/" in r["name"]]
            pd.DataFrame({"filename": names, "date": "2026-02-03T07:38:05"}).to_csv(
                folder / "Thermal_info.csv", index=False)
            if site in raw_csv_sites:
                (folder / "Thermal_info_raw.csv").write_text("filename\n")


def test_dsm_ground_percentile_ignores_nodata(tmp_path):
    dsm, _ = _write_rasters(tmp_path)
    mid_e = E0 + SIZE * GSD / 2
    # disc centred on the ground/building edge: 20th percentile = ground; centre value = building
    centre, ground = dsm_ground(dsm, [mid_e + 1.0], [N0 + 300.0], [95.0], 20)
    assert centre[0] == 80.0 and ground[0] == 30.0
    # disc reaching into the nodata strip: zeros are not ground
    _, g = dsm_ground(dsm, [E0 + 100.0], [N0 + SIZE * GSD - 5.0], [60.0], 0)
    assert g[0] == 30.0
    c, g = dsm_ground(dsm, [E0 - 5000.0], [N0], [50.0], 20)           # off the raster
    assert np.isnan(c[0]) and np.isnan(g[0])


def test_build_meta_splits_drops_and_flags(tmp_path):
    dsm, ref = _write_rasters(tmp_path)
    e, n = E0 + 150.0, N0 + 300.0                       # flat ground (30 m) around the centre
    recs = [_record("train", "city2_300_ortho_day", 0, e, n),
            _record("train", "city2_300_ortho_day", 1, e, n, rel_h=240.0),   # rooftop: disagree
            _record("train", "village2_300_ortho_day&fog", 2, e, n),          # edited folder
            _record("train", "nudt_300_ortho_day", 3, e, n),                  # dropped folder
            _record("valid", "city1_300_ortho_day", 4, e, n),                 # test adjacent
            _record("valid", "village5_300_ortho_night", 5, e, n, pitch=-80.0),
            _record("test", "city1_300_ortho_day", 6, e, n),
            _record("test", "village1_300_ortho_day", 7, E0 - 2000.0, n)]     # off the map
    del recs[7]["rel_height"]                                                  # missing metadata
    recs.append(_record("test", "village1_300_ortho_day", 8, E0 - 2000.0, n))  # off the map
    recs.append(_record("test", "village1_300_ortho_day", 9, E0 + 10.0, n))    # on the black wedge
    recs.append(_record("test", "village1_300_ortho_day", 10, E0 + 60.0, n))   # disc reaches it
    _write_dataset(tmp_path, recs, raw_csv_sites={"village2_300_ortho_day&fog"})
    meta, log = build_meta(tmp_path, dsm, ref, CAMERA, DS_CFG)

    by = meta.set_index(meta.filename.str[-10:-6].astype(int))
    assert set(by.index) == {0, 1, 2, 4, 5, 6, 8, 9, 10}
    assert by.split.to_dict() == {0: "dev", 1: "dev", 2: "excluded", 4: "excluded", 5: "dev",
                                  6: "test", 8: "test", 9: "test", 10: "test"}  # 2: excluded flight
    assert by.orig_split[4] == "valid" and by.area[2] == "village2" and by.fog[2]
    assert by.sub_flight[0] == "202602030733_028" and by.modality[0] == "IR"
    assert by["flags"].to_dict() == {                  # meta.flags is pandas' own attribute
        0: "", 1: "agl_disagree", 2: "edited_heights", 4: "test_adjacent", 5: "not_nadir",
        6: "", 8: "outside_map|map_edge|no_ground", 9: "outside_map|map_edge", 10: "map_edge"}
    assert by.map_valid_frac[0] == 1.0 and by.map_valid_frac[8] == 0.0
    assert 0.5 < by.map_valid_frac[10] < 0.9 and by.map_valid_frac[9] < by.map_valid_frac[10]
    assert np.isclose(by.ground_ref[10], 30.0)                  # disc partly off the DSM: ok
    assert np.isclose(by.ground_ref[0], 30.0) and np.isclose(by.agl_dsm[0], 300.0)
    assert by.agl[0] == by.agl_dsm[0] and by.agl_laser[1] == 240.0
    assert np.isclose(by.tilt_pitch_deg[5], 10.0) and by.tilt_roll_deg[5] == 0.0
    assert by.phi1[0] == pytest.approx(-by.grid_convergence_deg[0]) and by.phi2[0] == by.phi1[0]
    assert np.isclose(by.gsd_m[0], 2 * 300 * np.tan(np.radians(35.4 / 2)) / 1280)
    assert pd.notna(by.capture_time[0]) and by.path[0].startswith("Thermal-UAV/train/")
    dropped = log[log.action == "dropped"].set_index("reason").site.to_dict()
    assert dropped == {"excluded folder": "nudt_300_ortho_day",
                       "missing metadata": "village1_300_ortho_day"}

    meta_l, _ = build_meta(tmp_path, dsm, ref, CAMERA,
                           {**DS_CFG, "rules": {**DS_CFG["rules"], "agl_source": "laser"}})
    assert (meta_l.agl == meta_l.agl_laser).all()
    assert len(build_meta(tmp_path, dsm, ref, CAMERA, DS_CFG, limit=3)[0]) == 3


def test_build_meta_rejects_other_camera(tmp_path):
    dsm, ref = _write_rasters(tmp_path)
    _write_dataset(tmp_path, [_record("test", "city1_300_ortho_day", 0, E0 + 150, N0 + 300)])
    for bad in ({"hfov_deg": 45.0}, {"width_px": 640}, {"height_px": 512}):
        with pytest.raises(AssertionError):
            build_meta(tmp_path, dsm, ref, {**CAMERA, **bad}, DS_CFG)


def test_map_validity(tmp_path):
    _, ref = _write_rasters(tmp_path)
    y = N0 + 300.0
    edge = E0 + BLACK_PX * GSD                                        # black | valid boundary
    ok, frac = map_validity(ref, [E0 + 150, E0 + 10, edge, E0 - 500, E0 + 10],
                            [y, y, y, y, N0 + SIZE * GSD - 501 * GSD], [50, 50, 50, 50, 1])
    assert ok.tolist() == [True, False, True, False, True]           # last: band 1 = 7, not black
    assert frac[0] == 1.0 and frac[3] == 0.0
    assert frac[2] == pytest.approx(0.5, abs=0.05)                    # half the disc is black
    th = 2 * np.arccos(20 / 50)                    # centre 20 m west of the boundary, r = 50 m:
    assert frac[1] == pytest.approx((th - np.sin(th)) / (2 * np.pi), abs=0.03)   # valid segment


def test_stamp_roundtrip_and_warnings(tmp_path):
    p = tmp_path / "m.parquet"
    write_table(pd.DataFrame({"a": [1, 2]}), p, {"build_commit": "abc1234",
                                                 "build_config_hash": "f00"})
    assert read_stamp(p) == {"build_commit": "abc1234", "build_config_hash": "f00"}
    assert pd.read_parquet(p).a.tolist() == [1, 2]
    st = read_stamp(p)
    assert stamp_warnings(st, "abc1234", "f00") == []
    assert len(stamp_warnings(st, "def5678", "f00")) == 1
    assert len(stamp_warnings({**st, "build_commit": "abc1234-dirty"}, "abc1234", "bar")) == 2
    pd.DataFrame({"a": [1]}).to_parquet(tmp_path / "old.parquet")       # no stamp at all
    assert read_stamp(tmp_path / "old.parquet") == {"build_commit": None, "build_config_hash": None}
    assert config_hash({"b": 1, "a": [1, 2]}, {"x": 1}) == config_hash({"a": [1, 2], "b": 1}, {"x": 1})
    assert config_hash({"a": 1}, {}) != config_hash({"a": 2}, {})


def test_git_commit_dirty(tmp_path):
    assert git_commit(tmp_path) == "unknown"                             # not a repository
    git = ["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(git[:3] + ["init", "-q"], check=True)
    (tmp_path / "f.txt").write_text("1")
    subprocess.run(git + ["add", "f.txt"], check=True)
    subprocess.run(git + ["commit", "-qm", "c"], check=True)
    head = git_commit(tmp_path)
    assert len(head) >= 7 and not head.endswith("-dirty")
    (tmp_path / "new.txt").write_text("untracked")                       # untracked: still clean
    assert git_commit(tmp_path) == head
    (tmp_path / "f.txt").write_text("2")
    assert git_commit(tmp_path) == head + "-dirty"


def test_prepare_map_cli_masks_black_wedge(tmp_path):
    """prepare-map: O1 on the synthetic ref.tif with src_nodata 0 from the dataset config."""
    import yaml
    from geoloc.io.thermal_uav import main
    _write_rasters(tmp_path)
    cfg = {**DS_CFG, "map_site": "thermal_uav_test", "map_prep": {"src_nodata": 0},
           "paths": {"root": "data/thermal_uav", "cameras": "configs/cameras_thermal_uav.yaml",
                     "ref": "data/thermal_uav/Reference_map/changsha/ref.tif",
                     "map_dir": str(tmp_path / "unused")}}
    (tmp_path / "ds.yaml").write_text(yaml.safe_dump(cfg))
    man = main(["prepare-map", "--config", str(tmp_path / "ds.yaml"), "--root", str(tmp_path),
                "--out", str(tmp_path / "map")])
    assert man["site"] == "thermal_uav_test" and man["epsg"] == 32649
    assert man["params"]["src_nodata"] == 0 and man["params"]["gsd_m"] == 0.3   # default + override
    with rasterio.open(tmp_path / "map" / "map_gray.tif") as ds:
        mask, tf = ds.read_masks(1), ds.transform
    row = int((tf.f - (N0 + 300.0)) / -tf.e)
    assert mask[row, int((E0 + 10.0 - tf.c) / tf.a)] == 0                   # black wedge
    assert mask[row, int((E0 + 150.0 - tf.c) / tf.a)] == 255                # normal map
