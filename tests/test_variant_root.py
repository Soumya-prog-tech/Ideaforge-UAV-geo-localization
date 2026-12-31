"""scripts/make_variant_root.py: --set changes, --add creates, neither invents or overwrites silently; a failed edit leaves no half-made root."""

import subprocess
import sys
from pathlib import Path

import pytest
import yaml

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "make_variant_root.py"
SRC = Path(__file__).resolve().parents[1] / "configs" / "serve" / "r3.yaml"


def run(*args):
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True)


def make_root(tmp_path):
    root = tmp_path / "root"
    (root / "code").mkdir(parents=True)
    (root / "code" / "config.yaml").write_text("# header\n" + SRC.read_text())
    (root / "models").mkdir()
    return root


def cfg(p):
    return yaml.safe_load((Path(p) / "config.yaml").read_text())


def test_add_creates_absent_key_and_set_changes_present_one(tmp_path):
    root = make_root(tmp_path)
    assert "tf32" not in cfg(root / "code")["verify"]["xoftr_trt"]                     # the shipped config has no tf32 key
    r = run("--root", str(root), "--name", "v", "--add", "verify.xoftr_trt.tf32=false", "--set", "verify.engine=trt")
    assert r.returncode == 0, r.stderr
    new = cfg(tmp_path / "root__v" / "code")
    assert new["verify"]["xoftr_trt"]["tf32"] is False and new["verify"]["engine"] == "trt"
    assert (tmp_path / "root__v" / "models").is_symlink()
    assert cfg(root / "code")["verify"]["engine"] != "trt"                              # the original is untouched
    assert "+verify.xoftr_trt.tf32=false" in (tmp_path / "root__v" / "VARIANT.txt").read_text()


def test_set_refuses_absent_key_add_refuses_present_key_and_no_half_made_root(tmp_path):
    root = make_root(tmp_path)
    r = run("--root", str(root), "--name", "bad", "--set", "verify.xoftr_trt.tf32=false")
    assert r.returncode != 0 and "no such key" in r.stderr
    assert not (tmp_path / "root__bad").exists()                                        # no folder a serve run could start on
    r = run("--root", str(root), "--name", "bad2", "--add", "verify.engine=trt")
    assert r.returncode != 0 and "already in config.yaml" in r.stderr
    assert not (tmp_path / "root__bad2").exists()
    r = run("--root", str(root), "--name", "bad3", "--add", "verify.nosuchsection.x=1")
    assert r.returncode != 0 and not (tmp_path / "root__bad3").exists()


def test_code_only_writes_just_the_code_folder(tmp_path):
    root = make_root(tmp_path)
    out = tmp_path / "team" / "code_fp16"
    r = run("--root", str(root), "--code-only", str(out), "--set", "verify.engine=trt")
    assert r.returncode == 0, r.stderr
    assert cfg(out)["verify"]["engine"] == "trt"
    assert not (tmp_path / "root__").exists() and sorted(p.name for p in out.iterdir()) == ["config.yaml"]


def test_name_required_without_code_only(tmp_path):
    assert run("--root", str(make_root(tmp_path))).returncode != 0


def test_added_tf32_reaches_the_engine_key():
    """The serve start-up reads verify.xoftr_trt.tf32 (default True): the key a variant adds is the key the engine code looks at."""
    import re
    src = (Path(__file__).resolve().parents[1] / "geoloc" / "serve" / "engine.py").read_text()
    assert re.search(r'xc\.get\("tf32", True\)', src)
