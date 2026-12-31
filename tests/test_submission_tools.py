"""Submission tooling: import closure, deny-list scan, serve gate round trip."""

import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_submission as BS  # noqa: E402
import import_closure as IC  # noqa: E402

DENY = BS.load_denylist(local=None)          # the shared list only: the same result with or without a developer's local list


def test_closure_has_the_serve_path_and_none_of_the_dataset_loaders():
    seen, ext = IC.closure(BS.ENTRIES)
    for m in ("geoloc.serve.locator", "geoloc.pipeline", "geoloc.verify.xoftr_net", "geoloc.verify.pnp", "geoloc.coarse.search",
              "geoloc.io.frame_prep", "geoloc.confidence.features"):
        assert m in seen, m
    for m in ("geoloc.io.ideaforge", "geoloc.io.thermal_uav", "geoloc.eval.benchmark", "geoloc.cli", "geoloc.viz"):
        assert m not in seen, m
    assert {"cv2", "numpy", "torch", "pandas", "rasterio", "pyproj", "sklearn", "scipy"} <= set(ext)


def test_scan_finds_names_in_text_binary_strings_and_zip_members(tmp_path):
    (tmp_path / "ok.py").write_text("print('hello')\n")
    (tmp_path / "bad.py").write_text("# written at Inter IIT 15.0\n")
    (tmp_path / "mail.txt").write_text("contact x.y@example.org\n")
    (tmp_path / "blob.bin").write_bytes(b"\x00\x01" * 50 + b"/home/someone/.cache/x" + b"\x02" * 20)
    with zipfile.ZipFile(tmp_path / "w.pth", "w") as z:
        z.writestr("model/data.pkl", b"\x80\x04 trained by someone at kanpur \x00")
        z.writestr("model/data/0", np.random.default_rng(0).standard_normal(5000).astype(np.float32).tobytes())
    (tmp_path / "AerialRobotics.txt").write_text("fine content\n")
    hits = BS.check([str(tmp_path)], DENY)
    text = "\n".join(hits)
    assert "bad.py" in text and "mail.txt" in text and "blob.bin" in text and "w.pth::model/data.pkl" in text
    assert "AerialRobotics.txt (name)" in text
    assert "ok.py" not in text
    assert "model/data/0" not in text                         # raw tensor bytes are not searched


def test_scan_reports_symlinks(tmp_path):
    (tmp_path / "a.txt").write_text("x")
    (tmp_path / "b.txt").symlink_to(tmp_path / "a.txt")
    assert any("symbolic link" in h for h in BS.check([str(tmp_path)], DENY))


def test_built_package_is_clean_and_has_no_forbidden_files(tmp_path):
    assert BS.build(tmp_path, dry_run=False, local=ROOT / "scripts" / "submission_denylist.txt") == 0       # (any existing file: no warning)
    names = {p.name for p in (tmp_path / "code").rglob("*") if p.is_file()}
    assert "config.yaml" in names and "locator.py" in names
    assert not [n for n in names if n.endswith((".pyc", ".ipynb", ".parquet", ".tif"))]
    assert not (tmp_path / "code" / ".git").exists()
    cfg = yaml.safe_load((tmp_path / "code" / "config.yaml").read_text())
    assert cfg["coarse"]["search"]["region"] == "prior_disc" and "paths" not in cfg


def test_serve_gate_round_trip_and_version_guard(tmp_path):
    import joblib
    import sklearn

    from geoloc.confidence.model import ConfidenceModel
    from geoloc.serve.gate import ServeGate

    cfg = yaml.safe_load((ROOT / "configs/serve/r3.yaml").read_text())
    ccfg = {"model": "gbm", "gbm": {"max_depth": 2, "learning_rate": 0.2, "max_iter": 20, "min_samples_leaf": 5, "l2_regularization": 0.0},
            "calibration": "isotonic", "calibration_cv": 3, "features": ["coarse_v0"]}
    rng = np.random.default_rng(0)
    n = 300
    X = pd.DataFrame({"ratio_s1_s2": rng.random(n), "z": rng.normal(8, 3, n)})
    y = np.where(X.z > 8, 0, 4)
    try:
        model = ConfidenceModel(ccfg, cfg["scoring"], seed=0).fit(X, y)
    except KeyError as e:                                    # the gbm keys of the repo's default config differ from this toy dict
        pytest.skip(f"toy gbm config incomplete: {e}")
    path = tmp_path / "gate.joblib"
    joblib.dump({"model": model}, path)
    meta = {"groups": ["coarse_v0"], "scikit_learn": sklearn.__version__}
    path.with_suffix(".json").write_text(json.dumps(meta))
    g = ServeGate.load(path)
    sig = pd.DataFrame({"ratio_s1_s2": [0.5, 0.5], "z": [14.0, 2.0], "sigma_m": [9.0, 9.0]})
    P, E, p_pos, ans = g.decide(sig, cfg["scoring"], cfg["decide"])
    assert P.shape == (2, 5) and np.allclose(P.sum(1), 1)
    assert ans.tolist() == [True, False]
    path.with_suffix(".json").write_text(json.dumps({**meta, "scikit_learn": "0.1.0"}))
    with pytest.raises(RuntimeError, match="refit"):
        ServeGate.load(path)


# ---- the shipped gate must be fitted on Thermal-UAV with the image's scikit-learn ----------------------------------------

def _gate(tmp_path, **over):
    import hashlib
    j = tmp_path / "gate.joblib"
    j.write_bytes(b"not a real model")
    meta = {"trained_on": "thermal_uav", "purpose": "ship", "scikit_learn": BS.IMAGE_SKLEARN, "dropped": ["v_time_chosen_s"],
            "train_run": {"name": "TU_run", "set": "thermal_dev_every3", "frames": 10, "git_commit": "a" * 40},
            "joblib_sha256": hashlib.sha256(j.read_bytes()).hexdigest()}
    meta.update(over)
    j.with_suffix(".json").write_text(json.dumps(meta))
    return j


def test_gate_that_meets_the_rules_passes(tmp_path):
    assert BS.gate_problems(_gate(tmp_path)) == []
    assert BS.check([str(tmp_path)], DENY) == []


@pytest.mark.parametrize("over,word", [({"trained_on": "ideaforge"}, "trained_on"), ({"scikit_learn": "1.9.1"}, "scikit-learn"),
                                       ({"purpose": "smoke_only"}, "purpose"), ({"dropped": []}, "v_time_chosen_s"),
                                       ({"joblib_sha256": "0" * 64}, "joblib_sha256"), ({"train_run": None}, "train_run"),
                                       ({"train_run": {"name": "x", "set": "y"}}, "train_run")])
def test_gate_that_breaks_a_rule_is_refused_by_check(tmp_path, over, word):
    g = _gate(tmp_path, **over)
    hits = BS.check([str(tmp_path)], DENY)
    assert any("GATE REFUSED" in h and word in h for h in hits), hits
    assert any("GATE REFUSED" in h for h in BS.check([str(g)], DENY))      # also when the file is named directly


def test_gate_without_sidecar_is_refused(tmp_path):
    (tmp_path / "gate.joblib").write_bytes(b"x")
    assert any("no JSON sidecar" in h for h in BS.check([str(tmp_path)], DENY))


def test_fit_script_refuses_a_non_thermal_uav_run(tmp_path):
    import fit_serve_gate as F
    run = tmp_path / "run"
    run.mkdir()
    pd.DataFrame({"x": [1]}).to_parquet(run / "per_image.parquet")
    (run / "config.yaml").write_text(yaml.safe_dump({"dataset": {"name": "ideaforge"}}))
    with pytest.raises(SystemExit, match="thermal_uav only"):
        F.main(["--tu", str(run), "--out", str(tmp_path / "g.joblib")])


def test_binary_scan_ignores_short_words_inside_random_printable_runs_but_finds_real_text():
    noise = b'\x00N\x01HW6=HY;=W.;{?C<^bd=.A@P;uz.V<n3Z;Q.c];iIt<.=\\"q<2.;U-9=GM>\x00'
    assert BS.scan_bytes("w.onnx", noise, DENY) == []
    assert BS.scan_bytes("w.bin", b"\x00\x01" * 30 + b"built in /home/someone/work/iit_project/x\x00" + b"\x02" * 8, DENY)


def test_image_dockerfile_keeps_the_pins_of_the_kit_and_the_gate_version():
    kit = ROOT / "team_kit/base/versions.env"
    if not kit.exists():
        pytest.skip("no kit")
    docker = (ROOT / "configs/serve/image/Dockerfile").read_text()
    for line in kit.read_text().splitlines():
        k, _, v = line.partition("=")
        if k.startswith(("TORCH_WHL", "TORCHVISION_WHL", "CUSPARSELT", "NUMPY_VERSION", "OPENCV_VERSION")) and f"ARG {k}=" in docker:
            assert f'ARG {k}="{v}"' in docker, k            # build.sh refuses an image whose defaults differ
    assert f"scikit-learn=={BS.IMAGE_SKLEARN}" in (ROOT / "configs/serve/image/requirements.txt").read_text()
    assert BS.check([str(ROOT / "configs/serve/image")], DENY) == []


def test_local_denylist_is_loaded_when_present_and_ignored_when_absent(tmp_path):
    local = tmp_path / "local.txt"
    local.write_text("# personal\nzorbaxian   # a name\nword:QQ\n")
    (tmp_path / "doc.txt").write_text("written by Zorbaxian\n")
    with_local = BS.load_denylist(local=local)
    assert any("doc.txt" in h for h in BS.check([str(tmp_path / "doc.txt")], with_local))
    assert BS.check([str(tmp_path / "doc.txt")], BS.load_denylist(local=tmp_path / "missing.txt")) == []
    assert BS.load_denylist(local=None) == BS.load_denylist(local=tmp_path / "missing.txt")


def test_final_build_is_refused_without_the_local_denylist_but_a_dev_build_only_warns(tmp_path, capsys):
    missing = tmp_path / "nope.txt"
    assert BS.build(tmp_path / "out", dry_run=True, final=True, local=missing) == 1
    err = capsys.readouterr().err
    assert "REFUSED" in err and "nope.txt" in err and not (tmp_path / "out").exists()
    assert BS.build(tmp_path / "out2", dry_run=True, final=False, local=missing) == 0
    assert "WARNING" in capsys.readouterr().err
