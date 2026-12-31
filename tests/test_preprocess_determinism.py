"""Preprocess repeatability (SPEC section 4): no clock value in a stored file, a pinned math thread count, and the comparison tool of scripts/preprocess_determinism.py."""

import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio import Affine

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("preprocess_determinism", ROOT / "scripts" / "preprocess_determinism.py")
PD = importlib.util.module_from_spec(spec)
spec.loader.exec_module(PD)

MAP_CFG = {"gsd_m": 0.3, "resampling": "bilinear", "overview_resampling": "average", "valid_alpha_min": 0.5, "compress": "deflate", "block_px": 256}


def tiny_tif(path):
    with rasterio.open(path, "w", driver="GTiff", dtype="uint8", count=1, height=64, width=64, crs="EPSG:32643", transform=Affine(0.3, 0, 500000.0, 0, -0.3, 3000000.0)) as d:
        d.write(np.full((1, 64, 64), 7, np.uint8))


def test_map_manifest_has_a_creation_time_only_when_asked(tmp_path):
    from geoloc.offline.map_prep import build_manifest
    tiny_tif(tmp_path / "a.tif")
    with_time = build_manifest("s", ["a.tif"], tmp_path / "a.tif", tmp_path / "a.tif", MAP_CFG)
    without = build_manifest("s", ["a.tif"], tmp_path / "a.tif", tmp_path / "a.tif", {**MAP_CFG, "record_times": False})
    assert "created" in with_time and "created" not in without
    assert {k: v for k, v in with_time.items() if k != "created"} == without                  # nothing else changes
    assert build_manifest("s", ["a.tif"], tmp_path / "a.tif", tmp_path / "a.tif", {**MAP_CFG, "record_times": False}) == without


def test_the_preprocess_turns_the_times_off_and_pins_the_threads():
    src = (ROOT / "geoloc" / "preprocess" / "run.py").read_text()
    assert 'mcfg["record_times"] = fcfg["record_times"] = False' in src
    assert "determinism.fix_threads(THREADS, log)" in src and "THREADS = 4" in src
    assert '"seconds": round(res.seconds, 1)' in (ROOT / "geoloc" / "offline" / "features.py").read_text()      # guarded by record_times, see below
    assert 'fcfg.get("record_times", True)' in (ROOT / "geoloc" / "offline" / "features.py").read_text()


def test_fix_threads_overrides_what_the_environment_says(monkeypatch):
    from geoloc.serve import determinism
    for k in determinism.THREAD_VARS:
        monkeypatch.setenv(k, "64")
    old = determinism._LIMITS
    try:
        out = determinism.fix_threads(3)
        assert out["threads"] == 3 and all(os.environ[k] == "3" for k in determinism.THREAD_VARS)
        logged = []
        determinism.fix_threads(3, logged.append)
        assert logged and "fixed to 3" in logged[0]
    finally:
        if determinism._LIMITS is not None:
            determinism._LIMITS.restore_original_limits()
        determinism._LIMITS = old



def test_one_thread_limits_blas_inside_the_block_only():
    from threadpoolctl import threadpool_info
    from geoloc.serve import determinism
    blas = lambda: [d["num_threads"] for d in threadpool_info() if d.get("user_api") == "blas"]      # noqa: E731
    before = blas()
    if not before:
        pytest.skip("no BLAS thread pool loaded")
    with determinism.one_thread():
        assert all(n == 1 for n in blas())
    assert blas() == before                                                                              # restored on exit


def test_the_locator_runs_both_gates_on_one_thread():
    src = (ROOT / "geoloc" / "serve" / "locator.py").read_text()
    assert 'with budget.stage("gate"), determinism.one_thread():' in src
    assert 'with budget.stage("va"), determinism.one_thread():' in src and src.count("determinism.one_thread()") == 2

def test_log_comparison_ignores_time_stamps_and_durations_only():
    a = "[10:00:01 +      4s] features done in 12 s, 3.5 s per level\n[10:00:02 +      5s] PREPROCESS OK"
    b = "[11:30:09 +     99s] features done in 80 s, 7.0 s per level\n[11:30:10 +    100s] PREPROCESS OK"
    assert PD.normalise_log(a) == PD.normalise_log(b)
    assert PD.normalise_log(a) != PD.normalise_log(b.replace("PREPROCESS OK", "PREPROCESS FAILED"))


def make_out(root: Path, feat, seconds=1.0, log_time="10:00:00") -> Path:
    (root / "features").mkdir(parents=True)
    np.save(root / "features" / "l008m_features.npy", feat)
    (root / "manifest.json").write_text(json.dumps({"a": 1}))
    (root / "preprocess.log").write_text(f"[{log_time} +      1s] done in {seconds:.0f} s\nPREPROCESS OK")
    return root


def test_compare_reports_identical_and_names_the_file_that_differs(tmp_path):
    f = np.arange(12, dtype=np.float16).reshape(3, 4)
    a, b = make_out(tmp_path / "a", f), make_out(tmp_path / "b", f.copy(), seconds=9, log_time="23:59:59")
    r = PD.compare([a, b])
    assert r["identical"] and r["files"] == 3                                                  # the log differs in bytes but not after normalising
    g = f.copy()
    g[1, 1] += np.float16(0.5)
    c = make_out(tmp_path / "c", g)
    r = PD.compare([a, c])
    bad = [x for x in r["rows"] if not x["same"]]
    assert not r["identical"] and [x["file"] for x in bad] == ["features/l008m_features.npy"] and "1 of 12 values differ" in bad[0]["why"]


def test_a_built_code_names_its_commit_without_git(tmp_path, monkeypatch):
    from geoloc import provenance
    stamp = tmp_path / "BUILD_INFO.json"
    stamp.write_text(json.dumps({"git_commit": "a" * 40, "dirty": False}))
    assert provenance.build_info(stamp) == {"git_commit": "a" * 40, "dirty": False}
    assert provenance.build_info(tmp_path / "missing.json") is None
    monkeypatch.setattr(provenance, "git_head", lambda repo=None, short=True: None)            # as in the container: no git
    monkeypatch.setattr(provenance, "build_info", lambda path=None: {"git_commit": "b" * 40, "dirty": True})
    assert provenance.git_version(short=False) == "b" * 40 + "-dirty" and provenance.git_version() == "b" * 7 + "-dirty"
    monkeypatch.setattr(provenance, "build_info", lambda path=None: None)
    assert provenance.git_version() == "unknown"


def test_build_stamp_is_written_for_the_built_code():
    import importlib
    spec = importlib.util.spec_from_file_location("build_submission_t", ROOT / "scripts" / "build_submission.py")
    bs = importlib.util.module_from_spec(spec)
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    spec.loader.exec_module(bs)
    info = bs.build_info_stamp(False)
    assert set(info) == {"git_commit", "dirty"} and (info["git_commit"] == "unknown" or len(info["git_commit"]) == 40)


def test_preprocess_models_are_hashed_by_relative_path_and_symlinks_are_followed(tmp_path):
    from geoloc.preprocess.provenance import model_files as hash_tree
    real = tmp_path / "real"
    (real / "sub").mkdir(parents=True)
    (real / "sub" / "w.bin").write_bytes(b"abc")
    m = tmp_path / "models"
    m.mkdir()
    (m / "a.txt").write_bytes(b"x")                                  # not under models/torch: the preprocess does not read it
    (m / "torch").symlink_to(real)
    h = hash_tree(m)
    import hashlib
    assert sorted(h) == ["torch/sub/w.bin"] and h["torch/sub/w.bin"] == hashlib.sha256(b"abc").hexdigest()
    assert hash_tree(m) == h


def test_serve_comparison_flags_status_changes_and_moved_positions():
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    import final_preprocess_check as C
    row = lambda s, la=19.0, lo=73.0: {"filename": "", "status": s, "lat": str(la), "lon": str(lo)}      # noqa: E731
    ref = {"a.png": row("match"), "b.png": row("match"), "c.png": row("no_match"), "ref_only.png": row("match")}
    same, ok = C.compare_results({"a.png": row("match"), "b.png": row("match", 19.00001), "c.png": row("no_match"), "new_only.png": row("match")}, ref, 5.0)
    assert ok and "frames compared 3" in same[0] and "over 5 m: 0" in same[2]                           # 1.1 m move is inside 5 m
    out, ok = C.compare_results({"a.png": row("match", 19.001), "b.png": row("no_match"), "c.png": row("no_match")}, ref, 5.0)
    assert not ok and "status changes 1" in out[1] and "over 5 m: 1" in out[2] and "a.png: 111" in out[3]
    assert abs(C.haversine_m((19.0, 73.0), (19.001, 73.0)) - 111.2) < 0.5


# ---- what the manifest depends on (geoloc/preprocess/provenance.py): an input of the preprocess makes it stale, serve-only changes do not

def _tree(tmp_path):
    """A code/ + models/ pair: two loaded modules, one serve-only module, torch/ weights and serve-only model files; code/ is put first on sys.path and geoloc.pre.a is imported."""
    import importlib
    import sys
    code, models = tmp_path / "code", tmp_path / "models"
    (code / "geoloc" / "pre").mkdir(parents=True)
    (code / "geoloc" / "serve").mkdir()
    (models / "torch" / "hub").mkdir(parents=True)
    (code / "geoloc" / "__init__.py").write_text("")
    (code / "geoloc" / "pre" / "__init__.py").write_text("")
    (code / "geoloc" / "pre" / "a.py").write_text("X = 1\n")
    (code / "geoloc" / "serve" / "__init__.py").write_text("")
    (code / "geoloc" / "serve" / "locator.py").write_text("Y = 1\n")
    (code / "preprocess").write_text("#!/usr/bin/env python3\n")
    (models / "torch" / "hub" / "w.pth").write_bytes(b"weights")
    (models / "gate.joblib").write_bytes(b"gate")
    sys.path.insert(0, str(code))
    for k in [k for k in sys.modules if k == "geoloc" or k.startswith("geoloc.")]:
        sys.modules.pop(k)
    importlib.import_module("geoloc.pre.a")                           # loaded by "the run"; geoloc.serve.locator is not
    return code, models


def test_manifest_depends_only_on_what_the_preprocess_reads(tmp_path):
    import sys
    from geoloc.preprocess import provenance as P
    saved = {k: v for k, v in sys.modules.items() if k == "geoloc" or k.startswith("geoloc.")}
    saved_path = list(sys.path)
    try:
        code, models = _tree(tmp_path)
        cfg = {"features": {"pca_dim": 128}, "map_prep": {"gsd_m": 0.3}, "preprocess": {"stretch_percentiles": [2, 98]}, "seed": 0,
               "coarse": {"level_mode": "fixed", "cell_m": 16.0, "search": {"a": 1}}, "verify": {"gsd_m": 0.6, "map_kind": "gray", "n_match": 5}, "confidence": {"x": 1}}
        assert P.loaded_code_files(code) == ["geoloc/__init__.py", "geoloc/pre/__init__.py", "geoloc/pre/a.py", "preprocess"]
        man = P.record(code, models, cfg, "c" * 40)
        assert P.stale(man, code, models, cfg) == [] and sorted(man["models"]["files"]) == ["torch/hub/w.pth"]
        # serve-only changes: another module, the gate, the query transform, an engine cache, serve-only config values
        (code / "geoloc" / "serve" / "locator.py").write_text("Y = 2\n")
        (models / "gate.joblib").write_bytes(b"other gate")
        (models / "query_transform").mkdir()
        (models / "query_transform" / "all.npz").write_bytes(b"W")
        (models / "x.plan").write_bytes(b"timing cache")
        cfg2 = {**cfg, "coarse": {**cfg["coarse"], "search": {"a": 2}}, "verify": {**cfg["verify"], "n_match": 9}, "confidence": {"x": 2}}
        assert P.stale(man, code, models, cfg2) == []
        # inputs of the preprocess
        (models / "torch" / "hub" / "w.pth").write_bytes(b"new weights")
        assert any("preprocess models differ" in w for w in P.stale(man, code, models, cfg))
        (models / "torch" / "hub" / "w.pth").write_bytes(b"weights")
        (code / "geoloc" / "pre" / "a.py").write_text("X = 2\n")
        assert P.stale(man, code, models, cfg) == ["code file geoloc/pre/a.py changed"]
        (code / "geoloc" / "pre" / "a.py").write_text("X = 1\n")
        for change in ({"features": {"pca_dim": 64}}, {"coarse": {**cfg["coarse"], "cell_m": 8.0}}, {"verify": {**cfg["verify"], "gsd_m": 0.3}}, {"seed": 1}):
            assert P.stale(man, code, models, {**cfg, **change}) == ["the config values the preprocess reads changed"]
    finally:
        for k in [k for k in sys.modules if k == "geoloc" or k.startswith("geoloc.")]:
            sys.modules.pop(k)
        sys.modules.update(saved)
        sys.path[:] = saved_path


def test_the_preprocess_does_not_load_the_serve_path():
    """The claim of provenance.py: importing what run() imports must not pull in the locator, the gate, the matchers or the engines."""
    import os
    import subprocess
    import sys
    code = ("import sys, geoloc.preprocess.run\n"
            "from geoloc.serve.server import Paths\nfrom geoloc.serve import determinism\nfrom geoloc.coarse.levels import levels_needed\n"
            "from geoloc.coarse import stats\nfrom geoloc.offline.features import Dinov2Encoder\nfrom geoloc.offline.map_store import PreparedMap\n"
            "from geoloc.preprocess import mosaic, scenes, provenance\nfrom geoloc.provenance import git_version\n"
            "print(' '.join(sorted(m for m in sys.modules if m.startswith('geoloc'))))")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    assert out.returncode == 0, out.stderr[-500:]
    loaded = set(out.stdout.split())
    for banned in ("geoloc.serve.locator", "geoloc.serve.gate", "geoloc.serve.engine", "geoloc.verify.matchers", "geoloc.accel.trt_dinov2", "geoloc.pipeline", "geoloc.confidence"):
        assert banned not in loaded, banned
    assert "geoloc.preprocess.run" in loaded and len(loaded) < 40
