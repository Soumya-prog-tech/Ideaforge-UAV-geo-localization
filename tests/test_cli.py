"""End-to-end entry point: input adapter, cache fingerprint, fallback rule (no models run)."""

import numpy as np
import pandas as pd
import pytest

from geoloc.cli import cli_map_prep, fingerprint, verified_rule_probabilities
from geoloc.io.queries import QueryError, meta_row, read_queries, write_queries

CAMERAS = {"A": {"width_px": 3976, "height_px": 2652, "hfov_deg": 52.5},
           "B": {"width_px": 3000, "height_px": 2000, "hfov_deg": None}}
CFG = {"map_prep": {"gsd_m": 0.3}, "features": {"cell_sizes_m": [16]}, "coarse": {"cell_m": 16}}


def queries(**extra):
    q = pd.DataFrame({"name": ["a.JPG", "b.JPG"], "prior_lat": [30.0, 30.1],
                      "prior_lon": [120.0, 120.1], "agl": [400.0, 550.0], "heading": [10.0, 200.0]})
    for k, v in extra.items():
        q[k] = v
    return q


def test_read_queries_with_camera_id(tmp_path):
    write_queries(queries(camera_id=["A", "A"]), tmp_path)
    q = read_queries(tmp_path, CAMERAS)
    assert q.camera[0]["hfov_deg"] == 52.5 and q.modality.tolist() == ["EO", "EO"]
    assert q.path[1] == tmp_path / "images" / "b.JPG"
    r = meta_row(q.iloc[1])
    assert (r.agl, r.phi1, r.lat, r.lon) == (550.0, 200.0, 30.1, 120.1)


def test_explicit_camera_columns_win(tmp_path):
    write_queries(queries(camera_id=["B", "B"], hfov_deg=60.0, width_px=1000, height_px=750),
                  tmp_path)
    q = read_queries(tmp_path, CAMERAS)
    assert q.camera[0] == {"width_px": 1000, "height_px": 750, "hfov_deg": 60.0,
                           "model": "pinhole", "calibrated": True}


@pytest.mark.parametrize("extra,msg", [({"camera_id": ["B", "B"]}, "not calibrated"),
                                       ({"camera_id": ["Z", "Z"]}, "no camera"),
                                       ({}, "no camera")])
def test_bad_cameras_are_rejected(tmp_path, extra, msg):
    write_queries(queries(**extra), tmp_path)
    with pytest.raises(QueryError, match=msg):
        read_queries(tmp_path, CAMERAS)


def test_missing_columns_and_duplicates(tmp_path):
    queries(camera_id="A").drop(columns=["heading"]).to_csv(tmp_path / "queries.csv", index=False)
    with pytest.raises(QueryError, match="missing columns"):
        read_queries(tmp_path, CAMERAS)
    q = queries(camera_id="A")
    q.loc[1, "name"] = "a.JPG"
    q.to_csv(tmp_path / "queries.csv", index=False)
    with pytest.raises(QueryError, match="duplicated"):
        read_queries(tmp_path, CAMERAS)
    with pytest.raises(QueryError, match="not found"):
        read_queries(tmp_path / "nope", CAMERAS)


def test_fingerprint_tracks_files_and_config(tmp_path):
    f = tmp_path / "map.tif"
    f.write_bytes(b"x" * 10)
    a = fingerprint([f], CFG)
    assert fingerprint([f], CFG) == a
    assert fingerprint([f], {**CFG, "coarse": {"cell_m": 8}}) != a
    # map_prep.src_nodata: null (the default) keeps the old key, a value changes it
    assert fingerprint([f], {**CFG, "map_prep": {"gsd_m": 0.3, "src_nodata": None}}) == a
    assert fingerprint([f], {**CFG, "map_prep": {"gsd_m": 0.3, "src_nodata": 0}}) != a
    f.write_bytes(b"x" * 11)
    assert fingerprint([f], CFG) != a


def test_verified_rule_probabilities():
    P = verified_rule_probabilities(np.array([True, False]), 4)
    assert P.tolist() == [[0.9, 0, 0, 0.1], [0, 0, 0, 1.0]]


def _old_fingerprint(files, cfg):
    """geoloc.cli.fingerprint before features.map_kind / cell_sizes_m null / cli.map_prep."""
    import hashlib
    import json
    h = hashlib.sha256()
    for p in files:
        st = p.stat()
        h.update(f"{p.name}:{st.st_size}:{int(st.st_mtime)};".encode())
    mp = {k: v for k, v in cfg["map_prep"].items() if not (k == "src_nodata" and v is None)}
    h.update(json.dumps([mp, cfg["features"], cfg["coarse"]["cell_m"]], sort_keys=True,
                        default=str).encode())
    return h.hexdigest()


def test_fingerprint_unchanged_for_uav_visloc_defaults(tmp_path):
    f = tmp_path / "map.tif"
    f.write_bytes(b"x" * 10)
    old = {"map_prep": {"gsd_m": 0.3}, "features": {"pca_dim": 128, "cell_sizes_m": [8, 16, 32]},
           "coarse": {"cell_m": 16, "levels_m": [8, 16, 32]}}
    new = {"map_prep": {"gsd_m": 0.3, "src_nodata": None},
           "features": {"pca_dim": 128, "cell_sizes_m": None, "map_kind": "rgb"},
           "coarse": {"cell_m": 16, "levels_m": [8, 16, 32], "use_dim": None}}
    assert fingerprint([f], new) == _old_fingerprint([f], old)
    # the CLI's own map_prep (src_nodata auto) and a gray map are part of the key
    auto = {**new, "cli": {"map_prep": {"src_nodata": "auto"}}}
    assert cli_map_prep(auto) == {"gsd_m": 0.3, "src_nodata": "auto"}
    assert fingerprint([f], auto) != fingerprint([f], new)
    assert fingerprint([f], {**new, "features": {**new["features"], "map_kind": "gray"}}) != \
        fingerprint([f], new)
