"""coarse.encoder.query: the results label and the default behaviour."""

import pytest

from geoloc.eval.benchmark import load_config
from geoloc.train.spectradino import labels as Lb


@pytest.fixture
def make_cfg(tmp_path):
    for d in ("store/01", "maps/01"):
        (tmp_path / d).mkdir(parents=True)
        (tmp_path / d / "manifest.json").write_text("{}")

    def make(**enc):
        cfg = load_config("configs/default.yaml")
        cfg["paths"].update(map_store=str(tmp_path / "store"), maps=str(tmp_path / "maps"))
        if enc:
            cfg["coarse"]["encoder"] = enc
        return cfg
    return make


def test_results_label(make_cfg):
    assert Lb.encoder_label(make_cfg()) == "dinov2_vits14_reg"
    assert Lb.encoder_label(make_cfg(query="spectradino", query_ckpt="x")) == "dinov2_vits14_reg+spectradino_t"


def test_default_yaml_documents_the_switch():
    cfg = load_config("configs/default.yaml")
    assert cfg["coarse"]["encoder"] == {"query": "dinov2", "query_ckpt": None}


