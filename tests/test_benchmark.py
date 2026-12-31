"""Standard benchmark helpers (geoloc/eval/benchmark.py): no models, no data files."""

import shutil
import time

import numpy as np
import pandas as pd
import pytest
import yaml

from geoloc.eval.benchmark import (GpuMonitor, append_results, config_hash, data_hash,
                                   deep_merge, latency_stats, load_config, parse_smi_line,
                                   select_set)

CFG = {"eval": {"exclude_flags": ["uncalibrated_camera"]},
       "benchmark": {"sets": {"quick": {"split": "dev", "every": 3},
                              "one_site": {"split": "dev", "every": 1, "sites": ["02"]},
                              "tiny": {"split": "dev", "every": 1, "limit": 3}}}}


def meta():
    rows = []
    for site, split in (("01", "dev"), ("02", "dev"), ("03", "test")):
        for k in range(7):
            rows.append({"site": site, "split": split, "filename": f"{site}_{k:04d}.JPG",
                         "flags": "uncalibrated_camera" if (site, k) == ("02", 3) else ""})
    return pd.DataFrame(rows).sample(frac=1, random_state=0)       # unordered on purpose


def test_deep_merge_and_load_config(tmp_path):
    base = {"a": {"b": 1, "c": [1, 2]}, "d": 1}
    out = deep_merge(base, {"a": {"c": [3]}, "e": 2})
    assert out == {"a": {"b": 1, "c": [3]}, "d": 1, "e": 2}
    assert base["a"]["c"] == [1, 2]                                  # input untouched
    (tmp_path / "base.yaml").write_text(yaml.safe_dump(base))
    (tmp_path / "o1.yaml").write_text(yaml.safe_dump({"a": {"b": 5}}))
    (tmp_path / "o2.yaml").write_text(yaml.safe_dump({"a": {"b": 6}, "d": 9}))
    cfg = load_config(tmp_path / "base.yaml", [tmp_path / "o1.yaml", tmp_path / "o2.yaml"])
    assert cfg["a"]["b"] == 6 and cfg["d"] == 9 and cfg["a"]["c"] == [1, 2]


def test_config_hash_is_order_independent():
    assert config_hash({"a": 1, "b": [1, 2]}) == config_hash({"b": [1, 2], "a": 1})
    assert config_hash({"a": 1}) != config_hash({"a": 2})


def test_select_set_every_nth_per_site_in_filename_order():
    rows = select_set(meta(), CFG, "quick")
    assert rows.filename.tolist() == ["01_0000.JPG", "01_0003.JPG", "01_0006.JPG",
                                      "02_0000.JPG", "02_0004.JPG"]   # 02_0003 excluded first
    assert set(select_set(meta(), CFG, "one_site").site) == {"02"}
    tiny = select_set(meta(), CFG, "tiny")       # first, middle, last of the 13 kept rows
    assert tiny.filename.tolist() == ["01_0000.JPG", "01_0006.JPG", "02_0006.JPG"]


def test_latency_stats_drops_warmup():
    df = pd.DataFrame({"t": [10.0, 1.0, 2.0, 3.0, np.nan]})
    s = latency_stats(df, ["t", "missing"], warmup=1)["t"]
    assert s["n"] == 3 and s["median"] == 2.0 and s["mean"] == 2.0
    assert "missing" not in latency_stats(df, ["missing"])


def test_append_results_widens_header(tmp_path):
    p = tmp_path / "r" / "results.csv"
    append_results(p, {"name": "a", "x": 1})
    append_results(p, {"name": "b", "y": 2.5})
    r = pd.read_csv(p)
    assert r.name.tolist() == ["a", "b"] and r.x.tolist()[0] == 1 and r.y.tolist()[1] == 2.5


def test_parse_smi_line():
    assert parse_smi_line(" 45, 2345\n") == (45.0, 2345.0)
    assert parse_smi_line("[N/A], 100") is None and parse_smi_line("") is None


@pytest.mark.skipif(shutil.which("nvidia-smi") is None, reason="no nvidia-smi")
def test_gpu_monitor_samples():
    with GpuMonitor(100) as gm:
        time.sleep(1.0)
    s = gm.stats()
    assert s["gpu_samples"] >= 2 and s["gpu_mem_peak_mib"] > 0


def test_data_hash_ignores_row_order_and_float_noise():
    m = pd.DataFrame({"filename": ["b", "a"], "site": ["01", "01"], "split": ["dev"] * 2,
                      "flags": ["", ""], "camera_id": ["A"] * 2, "lat": [30.0, 31.0],
                      "lon": [120.0, 121.0], "agl": [400.0, 410.0], "phi1": [1.0, 2.0],
                      "texture_tag": ["low", "high"]})
    p = pd.DataFrame({"name": ["a", "b"], "prior_lat": [30.1, 31.1], "prior_lon": [120.1, 121.1]})
    h = data_hash(m, p)
    assert data_hash(m.iloc[::-1], p.iloc[::-1]) == h
    m2 = m.copy()
    m2.loc[0, "agl"] += 1e-6                                   # below the rounding
    assert data_hash(m2, p) == h
    m2.loc[0, "agl"] += 1.0                                    # a real change
    assert data_hash(m2, p) != h
