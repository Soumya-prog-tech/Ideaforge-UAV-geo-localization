"""Priors (geoloc/eval/priors.py): per-name seeding, centre columns, coverage by map name.
Table-order seeding (UAV-VisLoc, legacy) is checked for its behaviour, not pinned numbers."""

import numpy as np
import pandas as pd
import pytest
from pyproj import Geod

from geoloc.eval.benchmark import load_config
from geoloc.eval.datasets import map_names
from geoloc.eval.priors import make_priors, row_seeds, sample_offsets, sample_offsets_by_name
from synthetic import synthetic_meta, tiny_maps_root

COLS = ["prior_lat", "prior_lon", "prior_az_deg", "prior_dist_m"]


def test_row_seeds_are_stable_and_distinct():
    a = row_seeds(["x.JPG", "y.JPG"], 0)
    assert a == row_seeds(["x.JPG", "y.JPG"], 0) and a[0] != a[1]
    assert a[0][0] == 0 and row_seeds(["x.JPG"], 1)[0][1] == a[0][1]   # name part ignores seed
    assert row_seeds(["x.JPG"], 0)[0][1] == int.from_bytes(
        bytes.fromhex("ee1699befe5e5b1b"), "little")               # sha256("x.JPG")[:8]


def test_offsets_by_name_ignore_order_and_subset():
    names = [f"n{k:04d}" for k in range(4000)]
    az, d = sample_offsets_by_name(names, 5000.0, 3)
    az2, d2 = sample_offsets_by_name(names[::-1], 5000.0, 3)
    np.testing.assert_array_equal(az, az2[::-1])
    np.testing.assert_array_equal(d, d2[::-1])
    az3, d3 = sample_offsets_by_name(names[100:110], 5000.0, 3)
    np.testing.assert_array_equal(az[100:110], az3)
    assert (d <= 5000).all() and (az >= 0).all() and (az < 360).all()
    assert abs(d.mean() / 5000 - 2 / 3) < 0.02                   # uniform in area: 2/3 R
    assert not np.array_equal(sample_offsets_by_name(names, 5000.0, 4)[0], az)


def test_name_seeding_prior_of_a_frame_does_not_depend_on_the_table(tmp_path):
    meta = synthetic_meta()
    full = make_priors(meta, 60.0, 7, tmp_path, 2.0, seeding="name").set_index("name")
    part = make_priors(meta.iloc[[4, 0, 7]], 60.0, 7, tmp_path, 2.0,
                       seeding="name").set_index("name")
    pd.testing.assert_frame_equal(part[COLS], full.loc[part.index, COLS])
    table = make_priors(meta, 60.0, 7, tmp_path, 2.0).set_index("name")
    assert not np.allclose(table.loc[full.index, "prior_az_deg"], full.prior_az_deg)


def test_centre_columns_are_offset(tmp_path):
    meta = synthetic_meta().assign(glat=lambda d: d.lat + 0.001, glon=lambda d: d.lon - 0.001)
    p = make_priors(meta, 60.0, 7, tmp_path, 2.0, centre=("glat", "glon"), seeding="name")
    m = meta.set_index("filename").loc[p.name]
    _, _, dist = Geod(ellps="WGS84").inv(m.glon.values, m.glat.values, p.prior_lon, p.prior_lat)
    np.testing.assert_allclose(dist, p.prior_dist_m, atol=1e-3)
    q = make_priors(meta, 60.0, 7, tmp_path, 2.0, seeding="name")
    np.testing.assert_allclose(p.prior_dist_m, q.prior_dist_m)       # same draw, other centre
    assert not np.allclose(p.prior_lat, q.prior_lat)


def test_coverage_grouped_by_map_name(tmp_path):
    root = tiny_maps_root(tmp_path, site="the_map")
    meta = synthetic_meta()                                        # sites 99 / 98: no such maps
    by_site = make_priors(meta, 60.0, 7, root, 2.0, seeding="name")
    assert by_site.search_area_km2.isna().all()
    one = make_priors(meta, 60.0, 7, root, 2.0, seeding="name", map_names="the_map")
    series = make_priors(meta, 60.0, 7, root, 2.0, seeding="name",
                         map_names=pd.Series("the_map", index=meta.index))
    assert one.search_area_km2.notna().all() and (one.search_area_frac <= 1 + 1e-9).all()
    pd.testing.assert_frame_equal(one, series)
    assert list(one.site) == list(by_site.site)                    # output keeps the row's site


def test_uav_visloc_map_names_are_the_sites(tmp_path):
    """scripts/make_priors.py passes map_names(cfg, meta); for UAV-VisLoc that is the site, so
    the result equals the map_names=None default (coverage on site 99's map, NaN on 98)."""
    meta, cfg = synthetic_meta(), load_config("configs/default.yaml")
    root = tiny_maps_root(tmp_path)
    p = make_priors(meta, 60.0, 7, root, 2.0, map_names=map_names(cfg, meta))
    pd.testing.assert_frame_equal(p, make_priors(meta, 60.0, 7, root, 2.0))
    assert p[p.site == "99"].search_area_km2.notna().all()
    assert p[p.site == "98"].search_area_km2.isna().all()


def test_table_seeding_is_one_generator_in_filename_order(tmp_path):
    """UAV-VisLoc's seeding: draws in filename order from default_rng(seed), so the table's
    rows matter (dropping one moves the later priors), unlike seeding="name"."""
    meta = synthetic_meta()
    p = make_priors(meta, 60.0, 7, None, 2.0)
    az, dist = sample_offsets(len(meta), 60.0, np.random.default_rng(7))
    assert p.name.tolist() == sorted(meta.filename)
    np.testing.assert_array_equal(p.prior_az_deg, az)
    np.testing.assert_array_equal(p.prior_dist_m, dist)
    fewer = make_priors(meta[meta.filename != "f00.JPG"], 60.0, 7, None, 2.0).set_index("name")
    assert not np.allclose(fewer.prior_az_deg, p.set_index("name").loc[fewer.index, "prior_az_deg"])


def test_unknown_seeding_raises(tmp_path):
    with pytest.raises(ValueError, match="seeding"):
        make_priors(synthetic_meta(), 60.0, 7, tmp_path, 2.0, seeding="random")


def test_no_maps_root_gives_positions_only(tmp_path):
    meta = synthetic_meta()
    with_maps = make_priors(meta, 60.0, 7, tiny_maps_root(tmp_path), 2.0, seeding="name")
    pos = make_priors(meta, 60.0, 7, None, 2.0, seeding="name")
    pd.testing.assert_frame_equal(pos[["name", "site"] + COLS], with_maps[["name", "site"] + COLS])
    assert pos.search_area_km2.isna().all() and with_maps.search_area_km2.notna().any()
