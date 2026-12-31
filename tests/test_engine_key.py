"""The XoFTR engine key: scripts/export_xoftr_trt.py (builds) and the matcher (loads) name the plans from the verify config; each engine setting changes the key.
CPU only: the GPU name is patched in and the weights hash is replaced by the path string, so a different weights file shows up as a different key."""

import sys
from pathlib import Path

import pytest
import yaml

pytest.importorskip("tensorrt")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import export_xoftr_trt as E  # noqa: E402

from geoloc.accel import trt_xoftr as T  # noqa: E402
from geoloc.verify.matchers import MATCHERS  # noqa: E402

PROFILE, BASE, SERVE = "configs/serve/r3.yaml", "configs/default.yaml", "configs/serve/r3.yaml"

@pytest.fixture(autouse=True)
def _cpu_only_key(monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i=0: "Test GPU")
    monkeypatch.setattr(T, "weights_sha", lambda p: str(p))
    monkeypatch.chdir(ROOT)


def export_names(*sets, fp16=False, trt_profile=None):
    _, vcfg = E.resolve_verify(PROFILE, BASE, SERVE, sets, fp16, trt_profile)
    return {p: v.name for p, v in T.engine_paths(MATCHERS[vcfg["matcher"]].weights_file(vcfg), vcfg).items()}


def test_export_defaults_are_the_serve_settings():
    serve = yaml.safe_load(Path(SERVE).read_text())["verify"]
    _, vcfg = E.resolve_verify(PROFILE, BASE, SERVE)
    spec = T.engine_spec(vcfg)
    assert spec == {"fp16": serve["engine"] == "trt", "profile": serve["xoftr_trt"]["profile"], "tf32": serve["xoftr_trt"].get("tf32", True)}
    assert serve["engine"] == "trt_fp32" and spec["tf32"] is True


def test_the_weights_are_the_matchers_not_the_minima_default():
    """The bug this file guards: the engine key hashed the MINIMA xoftr weights (MinimaXoftrMatcher.DEFAULTS) instead of verify.xoftr.weights (F4)."""
    _, vcfg = E.resolve_verify(PROFILE, BASE, SERVE)
    w = MATCHERS[vcfg["matcher"]].weights_file(vcfg)
    assert vcfg["matcher"] == "xoftr" and w.name == "xoftr_ft_visloc_step4000.ckpt"
    assert w != MATCHERS["minima_xoftr"].weights_file({})
    _, other = E.resolve_verify(PROFILE, BASE, SERVE, weights="elsewhere/model.ckpt")           # --weights wins
    assert MATCHERS[other["matcher"]].weights_file(other).name == "model.ckpt"


def test_each_setting_that_changes_an_engine_changes_the_key():
    base = export_names()
    assert export_names("verify.engine=trt") != base and export_names(fp16=True) == export_names("verify.engine=trt")
    assert export_names("verify.xoftr_trt.tf32=false") != base
    assert export_names(trt_profile='{"hw": [96, 416, 1024]}')["backbone"] != base["backbone"]
    assert export_names("verify.xoftr_trt.profile={hw: [96, 416, 1024]}") == export_names(trt_profile='{"hw": [96, 416, 1024]}')


def test_export_refuses_a_key_that_is_not_an_engine_setting():
    with pytest.raises(SystemExit):
        E.resolve_verify(PROFILE, BASE, SERVE, ["verify.polarity=both"])
    mv, v = E.resolve_verify(PROFILE, BASE, SERVE)
    assert mv["engine"] == "torch" and v["engine"] == "trt_fp32"      # the matcher itself stays PyTorch (the reference of the equivalence check)


def test_load_matcher_builds_the_matcher_and_returns_the_weights_file():
    """The export's own path: the matcher instance sets an attribute of its own (weights_path), which must not shadow the classmethod."""
    mv, v = E.resolve_verify(PROFILE, BASE, SERVE)
    cls = MATCHERS[v["matcher"]]
    if not cls.weights_file(v).exists():
        pytest.skip("F4 weights not on this machine")
    m, path = E.load_matcher(mv, "cpu")
    assert m.engine == "torch" and path == cls.weights_file(v) == Path(m.weights_path)
