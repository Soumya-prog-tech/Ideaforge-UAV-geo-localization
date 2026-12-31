"""The Kaggle code bundle: complete (imports with nothing else on the path) and clean (no secrets)."""

import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_bundle_is_complete_and_clean(tmp_path):
    out = subprocess.run(["bash", "scripts/kaggle/build_code_bundle.sh"], cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    z = ROOT / "dist/kaggle_code/spectradino_code.zip"
    names = zipfile.ZipFile(z).namelist()
    assert "requirements.txt" in names and "VERSION" in names and "configs/spectradino_t.yaml" in names
    assert "geoloc/train/spectradino/train.py" in names
    low = " ".join(names).lower()
    assert not any(bad in low for bad in ("credentials", "kaggle.json", ".env", "token", "outputs/", "data/"))
    assert (ROOT / "dist/kaggle_code/dataset-metadata.json").exists()
    code = tmp_path / "code"
    zipfile.ZipFile(z).extractall(code)
    probe = ("import geoloc.train.spectradino.train as t, geoloc.train.spectradino.alignment, "
             "geoloc.train.spectradino.export; print(t.__file__)")
    r = subprocess.run([sys.executable, "-c", probe], cwd=tmp_path, env={"PYTHONPATH": str(code), "PATH": "/usr/bin"},
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-800:]
    assert str(code) in r.stdout                      # imported from the bundle, not from the repo
