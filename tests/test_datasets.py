"""Dataset profiles (geoloc/eval/datasets.py): Thermal-UAV (primary, the default) from its file,
UAV-VisLoc (legacy, built in) from default.yaml, dataset resolution, merge order, set selection
with extra flags, and the thermal data pins (skipped without the data)."""

from pathlib import Path

import pandas as pd
import pyarrow as pa
import pytest
import yaml

from geoloc.eval import datasets as ds
from geoloc.eval.benchmark import data_hash, load_config, select_set

DEFAULT = "configs/default.yaml"
THERMAL_FILE = Path("configs/datasets/thermal_uav.yaml")


def thermal():
    return load_config(DEFAULT, dataset="thermal_uav")


# ---- UAV-VisLoc (legacy): no dataset key, paths from default.yaml ---------------------------

def test_uav_visloc_helpers_resolve_its_paths():
    cfg = load_config(DEFAULT)
    assert "dataset" not in cfg and ds.profile(cfg) is None and ds.dataset_name(cfg) == "uav_visloc"
    assert ds.meta_path(cfg) == Path("data/processed/uav_visloc_meta.parquet")
    assert ds.priors_path(cfg) == Path("data/processed/priors_uav_visloc.parquet")
    assert ds.cameras_path(cfg) == "configs/cameras_uav_visloc.yaml"
    assert ds.sets(cfg) is cfg["benchmark"]["sets"]
    assert ds.extra_flags(cfg) == [] and ds.priors_options(cfg) == {}
    assert ds.reference_hash(cfg) == cfg["benchmark"]["data_hash"]
    assert ds.default_set(cfg) == "quick" and ds.baseline_exp(cfg) == "EXP-000"
    row = pd.Series({"site": "08", "filename": "08_0010.JPG"})
    assert ds.image_path(cfg, row) == Path("data/UAV_VisLoc/08/drone/08_0010.JPG")
    assert ds.map_name(cfg, row) == "08"
    df = pd.DataFrame({"site": ["01", "09"]}, index=[5, 2])
    assert ds.map_names(cfg, df).tolist() == ["01", "09"]
    assert ds.map_names(cfg, df).index.tolist() == [5, 2]


def test_uav_visloc_has_no_profile():
    """The built-in dataset: no `dataset` key, nothing merged."""
    cfg = load_config(DEFAULT)
    assert ds.apply_dataset(cfg, "uav_visloc") is cfg and ds.apply_dataset(cfg, None) is cfg
    assert load_config(DEFAULT, dataset="uav_visloc") == cfg


# ---- which dataset a run uses -----------------------------------------------------------------

def test_thermal_is_the_default_dataset(tmp_path):
    assert load_config(DEFAULT)["benchmark"]["default_dataset"] == "thermal_uav"
    assert ds.resolve_dataset(DEFAULT) == "thermal_uav"
    exp = tmp_path / "exp.yaml"
    exp.write_text("dataset: uav_visloc\ncoarse: {cell_m: 8}\n")
    other = tmp_path / "other.yaml"
    other.write_text("verify: {matcher: sift}\n")
    assert ds.resolve_dataset(DEFAULT, [exp, other]) == "uav_visloc"        # the experiment's
    assert ds.resolve_dataset(DEFAULT, [exp], cli="thermal_uav") == "thermal_uav"   # --dataset
    with pytest.raises(ValueError, match="unknown dataset"):
        ds.resolve_dataset(DEFAULT, cli="nope")
    base = tmp_path / "base.yaml"
    base.write_text("benchmark: {sets: {}}\n")
    assert ds.resolve_dataset(base) == "uav_visloc"                          # no default key


def test_experiment_dataset_key_selects_the_profile_and_is_not_merged(tmp_path):
    exp = tmp_path / "exp.yaml"
    exp.write_text("dataset: thermal_uav\ncoarse: {cell_m: 8}\n")
    cfg = load_config(DEFAULT, [exp])
    assert ds.dataset_name(cfg) == "thermal_uav" and isinstance(cfg["dataset"], dict)
    assert cfg["coarse"]["cell_m"] == 8 and cfg["coarse"]["levels_m"] == [4, 8, 16]
    legacy = load_config(DEFAULT, [exp], dataset="uav_visloc")                # --dataset wins
    assert "dataset" not in legacy and legacy["coarse"]["cell_m"] == 8


def test_default_set_and_baseline_per_dataset():
    cfg = thermal()
    assert ds.default_set(cfg) == "thermal_quick" and ds.baseline_exp(cfg) == "EXP-005"
    assert ds.default_set(cfg) in ds.sets(cfg)
    uav = load_config(DEFAULT)
    assert ds.default_set(uav) in ds.sets(uav)


# ---- Thermal-UAV profile ---------------------------------------------------------------------

def test_thermal_helpers_follow_the_profile():
    cfg = thermal()
    assert ds.dataset_name(cfg) == "thermal_uav"
    assert ds.meta_path(cfg) == Path("data/processed/thermal_uav_meta.parquet")
    assert ds.priors_path(cfg) == Path("data/processed/priors_thermal_uav.parquet")
    assert ds.cameras_path(cfg) == "configs/cameras_thermal_uav.yaml"
    assert ds.extra_flags(cfg) == ["outside_map", "map_edge", "no_ground", "edited_heights"]
    assert ds.priors_options(cfg) == {"centre": ("lat", "lon"), "seeding": "name"}
    assert ds.reference_hash(cfg) == "3011558571667760"         # a string, not a YAML int
    row = pd.Series({"site": "city2_300_ortho_day", "filename": "x_T.JPG",
                     "path": "Thermal-UAV/train/changsha/city2_300_ortho_day/Thermal/x_T.JPG"})
    assert ds.image_path(cfg, row) == Path("data/thermal_uav") / row.path
    assert ds.map_name(cfg, row) == "thermal_uav_changsha"
    df = pd.DataFrame({"site": ["a", "b"]}, index=[3, 1])
    assert ds.map_names(cfg, df).tolist() == ["thermal_uav_changsha"] * 2
    assert ds.map_names(cfg, df).index.tolist() == [3, 1]
    assert "config_overrides" not in cfg["dataset"]


def test_thermal_profile_agrees_with_the_loader_config():
    f = yaml.safe_load(THERMAL_FILE.read_text())
    b = f["benchmark"]
    assert b["meta"] == f["paths"]["out"] and b["image_root"] == f["paths"]["root"]
    assert b["cameras"] == f["paths"]["cameras"] and b["map_site"] == f["map_site"]
    assert Path(f["paths"]["map_dir"]).name == b["map_site"]


def test_thermal_overrides_are_data_facts_only():
    """Method choices (level_mode, rotation, map_kind, ...) belong to experiments. The scoring
    rule and the truth columns are the competition's, applied to this dataset (v2, sigma)."""
    overrides = ds.load_profile("thermal_uav")["config_overrides"]
    assert overrides == {"coarse": {"levels_m": [4, 8, 16]},
                         "benchmark": {"area_frac_edges": [0, 0.3, 0.6, 1.0]},
                         "scoring": {"mode": "sigma",
                                     "truth": {"lat": "gnss_lat", "lon": "gnss_lon"}}}
    cfg, base = thermal(), load_config(DEFAULT)
    assert cfg["coarse"]["levels_m"] == [4, 8, 16]
    assert {k: v for k, v in cfg.items() if k != "dataset"} == \
        {**base, "coarse": {**base["coarse"], "levels_m": [4, 8, 16]},
         "benchmark": {**base["benchmark"], "area_frac_edges": [0, 0.3, 0.6, 1.0]},
         "scoring": {**base["scoring"], "mode": "sigma",
                     "truth": {"lat": "gnss_lat", "lon": "gnss_lon"}}}


def test_thermal_sets_are_distinct_and_test_is_locked():
    s = ds.sets(thermal())
    assert set(s) == {"thermal_smoke", "thermal_smoke20", "thermal_quick", "thermal_dev_every3",
                      "thermal_test", "opt_mini"}
    base = load_config(DEFAULT)["benchmark"]
    assert not set(s) & (set(base["sets"]) | set(base.get("set_aliases") or {}))
    assert s["thermal_test"]["split"] == "test"
    assert all(d["split"] == "dev" for n, d in s.items() if n != "thermal_test")


def test_merge_order_default_profile_experiment_override(tmp_path, monkeypatch):
    (tmp_path / "default.yaml").write_text(yaml.safe_dump(
        {"coarse": {"levels_m": [8, 16, 32], "cell_m": 16, "level_mode": "fixed"}}))
    (tmp_path / "toy.yaml").write_text(yaml.safe_dump({"benchmark": {
        "map_site": "m", "config_overrides": {"coarse": {"levels_m": [4, 8], "cell_m": 8}}}}))
    (tmp_path / "exp.yaml").write_text(yaml.safe_dump({"coarse": {"cell_m": 4,
                                                                  "level_mode": "adaptive"}}))
    (tmp_path / "over.yaml").write_text(yaml.safe_dump({"coarse": {"level_mode": "fixed"}}))
    monkeypatch.setitem(ds.DATASETS, "toy", str(tmp_path / "toy.yaml"))
    cfg = load_config(tmp_path / "default.yaml", [tmp_path / "exp.yaml", tmp_path / "over.yaml"],
                      dataset="toy")
    # profile over default; the experiment over the profile; --override last
    assert cfg["coarse"] == {"levels_m": [4, 8], "cell_m": 4, "level_mode": "fixed"}
    assert cfg["dataset"] == {"name": "toy", "map_site": "m"}


def test_unknown_dataset_or_profile_key_raises(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="unknown dataset"):
        load_config(DEFAULT, dataset="nope")
    (tmp_path / "bad.yaml").write_text(yaml.safe_dump({"benchmark": {"map_sit": "typo"}}))
    monkeypatch.setitem(ds.DATASETS, "bad", str(tmp_path / "bad.yaml"))
    with pytest.raises(ValueError, match="unknown keys"):
        ds.load_profile("bad")


# ---- select_set: set_def, extra flags, Arrow strings ----------------------------------------

CFG = {"eval": {"exclude_flags": ["uncalibrated_camera"]},
       "benchmark": {"sets": {"all": {"split": "dev", "every": 1}}}}
FLAGS = ["", "map_edge", "outside_map|map_edge|no_ground", "agl_disagree", "uncalibrated_camera",
         "", "test_adjacent"]


def flag_meta(dtype=None) -> pd.DataFrame:
    m = pd.DataFrame({"site": ["s1"] * 4 + ["s2"] * 3, "split": ["dev"] * 6 + ["excluded"],
                      "filename": [f"f{k}.JPG" for k in range(7)], "flags": FLAGS})
    if dtype is not None:
        for c in m:
            m[c] = m[c].astype(dtype)
    return m


@pytest.mark.parametrize("dtype", [None, "string[pyarrow]", pd.ArrowDtype(pa.large_string())],
                         ids=["default", "string_pyarrow", "arrow_large_string"])
def test_select_set_extra_flags(dtype):
    m = flag_meta(dtype)
    assert select_set(m, CFG, "all").filename.tolist() == \
        ["f0.JPG", "f1.JPG", "f2.JPG", "f3.JPG", "f5.JPG"]
    rows = select_set(m, CFG, "all", extra_flags=["map_edge", "no_ground"])
    assert rows.filename.tolist() == ["f0.JPG", "f3.JPG", "f5.JPG"]     # agl_disagree stays
    assert select_set(m, CFG, "x", set_def={"split": "excluded", "every": 1}).filename.tolist() \
        == ["f6.JPG"]


def test_select_set_does_not_use_the_flags_attribute():
    """meta.flags is pandas' DataFrame.flags object; select_set must read the column."""
    m = flag_meta()
    assert not isinstance(m.flags, pd.Series)
    assert len(select_set(m, CFG, "all", extra_flags=["agl_disagree"])) == 4


# ---- real thermal table (skipped without it) -------------------------------------------------

THERMAL_META = Path("data/processed/thermal_uav_meta.parquet")


@pytest.mark.skipif(not THERMAL_META.exists(), reason="thermal meta table not built")
def test_thermal_set_sizes():
    cfg = thermal()
    meta = ds.load_meta(cfg)
    n = {name: select_set(meta, cfg, name, ds.sets(cfg)[name], ds.extra_flags(cfg))
         for name in ("thermal_smoke", "thermal_quick")}
    assert len(n["thermal_quick"]) == 466 and len(n["thermal_smoke"]) == 10
    smoke = n["thermal_smoke"]
    assert set(smoke.day_night) == {"day", "night"} and smoke.area.nunique() > 1
    assert not n["thermal_quick"].agl.isna().any()


THERMAL_PRIORS = Path("data/processed/priors_thermal_uav.parquet")


@pytest.mark.skipif(not (THERMAL_META.exists() and THERMAL_PRIORS.exists()),
                    reason="thermal meta / priors not built")
def test_thermal_data_hash_is_the_profile_reference():
    """The pinned reference (configs/datasets/thermal_uav.yaml): rebuild the priors or the meta
    table on purpose only, then update both."""
    cfg = thermal()
    assert data_hash(ds.load_meta(cfg), ds.load_priors(cfg)) == "3011558571667760"
    assert ds.reference_hash(cfg) == "3011558571667760"


UAV_META = Path("data/processed/uav_visloc_meta.parquet")


@pytest.mark.skipif(not UAV_META.exists(), reason="UAV-VisLoc meta table not built")
def test_uav_visloc_smoke_set_still_selects():
    """Legacy dataset: it still works (numbers are not protected)."""
    cfg = load_config(DEFAULT)
    meta = ds.load_meta(cfg)
    rows = select_set(meta, cfg, "smoke", ds.sets(cfg)["smoke"], ds.extra_flags(cfg))
    assert len(rows) == 10 and (rows["split"] == "dev").all() and rows.site.nunique() >= 3
    assert not rows["flags"].str.contains("uncalibrated_camera").any()
