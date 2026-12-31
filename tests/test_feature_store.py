"""Feature-store infrastructure: map kind (gray), store paths, manifest merge, per-level PCA dim,
load-time dimension truncation (synthetic map, stub encoder, no GPU)."""

import json

import numpy as np
import pytest

from geoloc.offline.features import (encode_level, grid_spec, load_feature_level, pca_dim_for,
                                     read_cells, store_dir, store_for, truncate_pca,
                                     write_feature_grids)
from geoloc.offline.map_store import MapWindow
from tests.test_features import FCFG, P, LocalStub, SyntheticMap

QUIET = {"log": lambda s: None}


class GrayMap(SyntheticMap):
    """The synthetic map's luminance as 1 band, like PreparedMap(kind="gray")."""
    kind = "gray"

    def read(self, bounds, gsd_m, resampling="bilinear"):
        w = super().read(bounds, gsd_m, resampling)
        g = np.rint(w.data.astype(np.float32).mean(axis=0, keepdims=True)).astype(np.uint8)
        return MapWindow(g, w.transform, w.valid, w.gsd_m, w.epsg, w.level)


class SourcedMap(SyntheticMap):
    """SyntheticMap with a prepared-map manifest (code_version / params) and a kind."""
    kind = "rgb"

    def __init__(self, code="abc", params=None):
        self.manifest = {"code_version": code, "params": params or {"gsd_m": 0.3}}


class RecordingStub(LocalStub):
    """LocalStub that records the channel layout of every tile it is given."""
    def __init__(self):
        super().__init__()
        self.seen = []

    def __call__(self, tiles):
        self.seen.append((tiles.shape[-1], bool(np.all(tiles[..., :1] == tiles))))
        return super().__call__(tiles)


def test_store_dir():
    assert store_dir("06", root="s") == store_dir("06", "rgb", "s")
    assert str(store_dir("06", root="s")) == "s/06"                    # rgb: today's layout
    assert str(store_dir("thermal_uav_changsha", "gray", "s")) == "s/thermal_uav_changsha__gray"
    with pytest.raises(ValueError):
        store_dir("06", "ir", "s")
    cfg = {"paths": {"map_store": "s"}, "features": {"map_kind": "gray"}}
    assert str(store_for(cfg, "06")) == "s/06__gray"
    assert str(store_for({"paths": {"map_store": "s"}, "features": {}}, "06")) == "s/06"


def test_gray_map_is_given_to_the_encoder_as_3_identical_channels(tmp_path):
    g = grid_spec(GrayMap.bounds, 16)
    img, _ = read_cells(GrayMap(), g, 0, 0, 4, 4, P)
    assert img.shape[-1] == 3 and (img[..., 0] == img[..., 2]).all()
    enc = RecordingStub()
    man = write_feature_grids(GrayMap(), enc, {**FCFG, "map_kind": "gray"}, tmp_path,
                              {"name": "stub"}, cell_sizes=[16], **QUIET)
    assert enc.seen and all(c == 3 and same for c, same in enc.seen)
    assert man["map_kind"] == "gray" and man["levels"][0]["map_kind"] == "gray"
    assert json.loads((tmp_path / "manifest.json").read_text())["map_kind"] == "gray"
    with pytest.raises(ValueError):                    # config and map disagree
        write_feature_grids(GrayMap(), enc, {**FCFG, "map_kind": "rgb"}, tmp_path / "x",
                            {"name": "stub"}, cell_sizes=[16], **QUIET)


def test_manifest_merge_and_overwrite(tmp_path):
    enc, desc = LocalStub(), {"name": "stub", "weights_sha256": "w1"}
    write_feature_grids(SourcedMap(), enc, FCFG, tmp_path, desc, cell_sizes=[16], **QUIET)
    man = write_feature_grids(SourcedMap(), enc, FCFG, tmp_path, desc, cell_sizes=[32], **QUIET)
    assert [lv["cell_m"] for lv in man["levels"]] == [16, 32]          # merged, not replaced
    assert load_feature_level(tmp_path, 16).features.shape[2] == FCFG["pca_dim"]
    with pytest.raises(FileExistsError):
        write_feature_grids(SourcedMap(), enc, FCFG, tmp_path, desc, cell_sizes=[16], **QUIET)
    man = write_feature_grids(SourcedMap(), enc, {**FCFG, "pca_dim": 4}, tmp_path, desc,
                              cell_sizes=[16], overwrite=True, **QUIET)
    assert [(lv["cell_m"], lv["dim"]) for lv in man["levels"]] == [(16, 4), (32, 6)]
    assert load_feature_level(tmp_path, 16).features.shape[2] == 4    # only 16 m replaced


@pytest.mark.parametrize("change", ["map_kind", "weights", "map_code", "map_params"])
def test_manifest_merge_refuses_another_source(tmp_path, change):
    enc, desc = LocalStub(), {"name": "stub", "weights_sha256": "w1"}
    write_feature_grids(SourcedMap(), enc, FCFG, tmp_path, desc, cell_sizes=[16], **QUIET)
    pm, d = SourcedMap(), desc
    if change == "map_kind":
        pm = GrayMap()
    elif change == "weights":
        d = {**desc, "weights_sha256": "w2"}
    elif change == "map_code":
        pm = SourcedMap(code="def")
    else:
        pm = SourcedMap(params={"gsd_m": 0.3, "src_nodata": 0})
    with pytest.raises(ValueError, match="different source"):
        write_feature_grids(pm, enc, FCFG, tmp_path, d, cell_sizes=[32], overwrite=True, **QUIET)


def test_per_level_pca_dim(tmp_path):
    assert pca_dim_for({"pca_dim": 64}, 8) == 64
    assert pca_dim_for({"pca_dim": {4: 32, "8": 64}}, 8.0) == 64      # YAML keys: int or str
    with pytest.raises(KeyError):
        pca_dim_for({"pca_dim": {4: 32}}, 16)
    man = write_feature_grids(SyntheticMap(), LocalStub(), {**FCFG, "pca_dim": {16: 4, 32: 6}},
                              tmp_path, {"name": "stub"}, cell_sizes=[16, 32], **QUIET)
    assert [lv["dim"] for lv in man["levels"]] == [4, 6]
    assert load_feature_level(tmp_path, 32).pca.components.shape == (6, 16)


def test_use_dim_truncation_matches_k_component_projection(tmp_path):
    enc, k = LocalStub(), 3
    write_feature_grids(SyntheticMap(), enc, FCFG, tmp_path, {"name": "stub"}, cell_sizes=[16],
                        **QUIET)
    full = load_feature_level(tmp_path, 16)
    g = load_feature_level(tmp_path, 16, use_dim=k)
    assert g.features.shape[2] == k and g.meta["use_dim"] == k
    assert np.array_equal(g.pca.components, full.pca.components[:k])
    # the same tokens projected with the first k components, then L2-normalised
    direct = encode_level(SyntheticMap(), enc, 16, FCFG, pca=truncate_pca(full.pca, k)).features
    v = np.asarray(g.valid)
    a, b = np.asarray(g.features, np.float32)[v], np.asarray(direct, np.float32)[v]
    assert np.median(np.abs(a - b)) < 2e-3 and np.abs(a - b).max() < 3e-2   # fp16 storage
    assert np.allclose(np.linalg.norm(a, axis=1), 1.0, atol=2e-3)
    assert not np.asarray(g.features)[~v].any()                             # zeros stay zero
    # query side: a cell's own token, projected with the truncated PCA, matches the grid cell
    y, x = 20, 30
    img, _ = read_cells(SyntheticMap(), g_spec := grid_spec(SyntheticMap.bounds, 16), y, x, 1, 1, P)
    q = g.pca.project(enc(img[None])[0, 0, 0])
    q /= np.linalg.norm(q)
    assert float(q @ np.asarray(g.features[y, x], np.float32)) == pytest.approx(1.0, abs=5e-3)
    assert g_spec.rows == g.features.shape[0]
    # bounds and the no-op case
    with pytest.raises(ValueError):
        load_feature_level(tmp_path, 16, use_dim=7)
    assert load_feature_level(tmp_path, 16, use_dim=FCFG["pca_dim"]).features.shape[2] == 6


def test_missing_level_error_lists_encoded_levels(tmp_path):
    write_feature_grids(SyntheticMap(), LocalStub(), FCFG, tmp_path, {"name": "stub"},
                        cell_sizes=[16], **QUIET)
    with pytest.raises(KeyError, match=r"no 8 m level .*encoded: \[16.0\]"):
        load_feature_level(tmp_path, 8)
