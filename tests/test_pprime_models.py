"""scripts/pprime_models.py: the P'(high) models folder is built from checked files only, as symlinks, and never over real files."""

import hashlib
import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/pprime_models.py"


@pytest.fixture()
def pm(monkeypatch):
    spec = importlib.util.spec_from_file_location("pprime_models", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fake_inputs(tmp_path, pm, monkeypatch):
    """Tiny stand-in files; the pinned sha256 tables are pointed at them."""
    mid, dl = tmp_path / "mid", tmp_path / "dl"
    sha = lambda b: hashlib.sha256(b).hexdigest()                      # noqa: E731
    table = {}
    for p in pm.MIDTERM:
        (mid / p).parent.mkdir(parents=True, exist_ok=True)
        (mid / p).write_bytes(p.encode())
        table[p] = sha(p.encode())
    (mid / "models_manifest.json").write_text("{}")
    monkeypatch.setattr(pm, "MIDTERM", table)
    files = dict(pm.FILES)
    for p in pm.DOWNLOADED.values():
        (dl / p).parent.mkdir(parents=True, exist_ok=True)
        (dl / p).write_bytes(p.encode())
        files[p] = (sha(p.encode()), len(p))
    monkeypatch.setattr(pm, "FILES", files)
    return mid, dl


def test_the_folder_is_built_from_checked_symlinks(tmp_path, pm, monkeypatch):
    mid, dl = fake_inputs(tmp_path, pm, monkeypatch)
    out = tmp_path / "out"
    assert pm.main(["--midterm", str(mid), "--downloads", str(dl), "--out", str(out)]) == 0
    assert (out / "query_transform/all.npz").read_bytes() == b"query_transform/nce_coral_384_fused/all.npz"
    assert (out / "gate2.joblib").is_symlink() and (out / "torch").is_symlink() and (out / "xoftr.ckpt").is_symlink()
    assert pm.main(["--midterm", str(mid), "--downloads", str(dl), "--out", str(out)]) == 1          # exists: needs --force
    assert pm.main(["--midterm", str(mid), "--downloads", str(dl), "--out", str(out), "--force"]) == 0


def test_a_wrong_or_missing_file_stops_it(tmp_path, pm, monkeypatch):
    mid, dl = fake_inputs(tmp_path, pm, monkeypatch)
    (dl / "gates/gate2_t8k_synthetic/gate2.joblib").write_bytes(b"other")
    (mid / "xoftr.ckpt").unlink()
    errs = pm.problems(mid, dl)
    assert any("sha256 mismatch" in e and "gate2.joblib" in e for e in errs) and any("missing" in e and "xoftr.ckpt" in e for e in errs)
    assert pm.main(["--midterm", str(mid), "--downloads", str(dl), "--out", str(tmp_path / "out")]) == 1
    assert not (tmp_path / "out").exists()


def test_force_never_removes_real_files(tmp_path, pm, monkeypatch):
    mid, dl = fake_inputs(tmp_path, pm, monkeypatch)
    out = tmp_path / "out"
    out.mkdir()
    (out / "gate.joblib").write_bytes(b"a real file")
    assert pm.main(["--midterm", str(mid), "--downloads", str(dl), "--out", str(out), "--force"]) == 1
    assert (out / "gate.joblib").read_bytes() == b"a real file"


def test_the_pinned_download_entries_exist():
    import sys
    sys.path.insert(0, str(SCRIPT.parent))
    from download_models import FILES, OTHER
    spec = importlib.util.spec_from_file_location("pm2", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert set(mod.DOWNLOADED.values()) <= set(FILES)
    assert FILES["gates/base_gate_t8k/gate.joblib"][0].startswith("fb22b9b6") and FILES["gates/gate2_t8k_synthetic/gate2.joblib"][0].startswith("099c7469")
    assert FILES["query_transform/nce_coral_384_fused/all.npz"][0].startswith("2911a9d3") and set(OTHER) <= set(FILES)
