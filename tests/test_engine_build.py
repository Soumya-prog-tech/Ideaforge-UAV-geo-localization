"""Engine builds at serve start-up (geoloc/serve/engine.py): every engine first, memory released and logged, one retry after a failed child; CPU only, no TensorRT needed."""

import inspect
import subprocess
from pathlib import Path

import pytest

from geoloc.serve import engine as E


class Recorder:
    def __init__(self):
        self.lines = []

    def __call__(self, msg):
        self.lines.append(msg)

    def text(self):
        return "\n".join(self.lines)


@pytest.fixture(autouse=True)
def no_pause(monkeypatch):
    monkeypatch.setattr(E, "RETRY_PAUSE_S", 0.0)


def test_mem_line_reads_meminfo_and_degrades():
    line = E.mem_line()
    assert line.startswith("MemAvailable") and ("MiB of" in line or line.endswith("n/a"))


def test_mem_line_without_proc_meminfo(monkeypatch):
    monkeypatch.setattr("builtins.open", lambda *a, **k: (_ for _ in ()).throw(OSError("no /proc")))
    assert E.mem_line() == "MemAvailable n/a"


def test_a_failed_build_is_retried_once_after_freeing_memory(monkeypatch):
    calls, freed = [], []
    def run_build(cmd, limit, log, what):
        calls.append(cmd)
        if len(calls) == 1:
            raise RuntimeError("engine build failed (exit -9)")
        return "done"
    monkeypatch.setattr(E, "run_build", run_build)
    monkeypatch.setattr(E, "release_memory", lambda: freed.append(1))
    log = Recorder()
    assert E.build_with_retry(["x"], 10, log, "encoder") == "done"
    assert len(calls) == 2 and len(freed) == 2                          # once before the first build, once before the retry
    t = log.text()
    assert "build starts; MemAvailable" in t and "first build failed" in t and "retry starts; MemAvailable" in t and "the retry worked" in t and "build done; MemAvailable" in t


def test_a_second_failure_is_raised(monkeypatch):
    n = []
    monkeypatch.setattr(E, "run_build", lambda *a: n.append(1) or (_ for _ in ()).throw(RuntimeError("again")))
    with pytest.raises(RuntimeError, match="again"):
        E.build_with_retry(["x"], 10, Recorder(), "matcher: fine")
    assert len(n) == 2


def test_a_timeout_is_not_retried(monkeypatch):
    n = []
    monkeypatch.setattr(E, "run_build", lambda *a: n.append(1) or (_ for _ in ()).throw(subprocess.TimeoutExpired("x", 1)))
    with pytest.raises(subprocess.TimeoutExpired):
        E.build_with_retry(["x"], 1, Recorder(), "encoder")
    assert len(n) == 1


def test_release_memory_runs_without_cuda():
    E.release_memory()


def test_encoder_plan_builds_through_the_retry(tmp_path, monkeypatch):
    import sys
    import types
    models = tmp_path / "models"
    models.mkdir()
    (models / "dinov2_blocks.onnx").write_bytes(b"onnx")
    monkeypatch.setenv("TMPDIR", str(tmp_path / "tmp"))
    monkeypatch.delenv("UAVLOC_TIMING_CACHE_OUT", raising=False)
    monkeypatch.setattr(E, "engine_key", lambda onnx, profile: "k123")
    built = []
    def run_build(cmd, limit, log, what):
        built.append(1)
        if len(built) == 1:
            raise RuntimeError("out of memory")
        Path(cmd[5]).write_bytes(b"plan")                                 # cmd = [python, -m, module, build, onnx, plan, ...]
    monkeypatch.setattr(E, "run_build", run_build)
    log = Recorder()
    cfg = {"features": {"engine": "trt", "model": {"dim": 384, "patch_px": 14}}, "serve": {}}
    plan = E.encoder_plan(cfg, models, log)
    assert plan is not None and plan.name == "dinov2_k123.plan" and plan.read_bytes() == b"plan" and len(built) == 2
    assert "the retry worked" in log.text() and "TensorRT unavailable" not in log.text()


def test_encoder_plan_is_none_for_a_torch_config(tmp_path):
    log = Recorder()
    assert E.encoder_plan({"features": {"engine": "torch", "model": {}}}, tmp_path, log) is None and "PyTorch fp16" in log.text()
    assert E.matcher_plans({"verify": {"engine": "torch"}}, tmp_path, log) is None


def test_start_up_builds_every_engine_before_anything_is_loaded():
    """The order in startup(): build_engines first; the PyTorch matcher, the PyTorch reference encoder and the Locator (feature store) only after."""
    from geoloc.serve import server
    src = inspect.getsource(server.startup)
    i_build = src.index("build_engines(")
    for later in ("prepare_encoder(cfg", "make_matcher({", "ServeGate.load(", "Locator(cfg"):
        assert i_build < src.index(later), later
    assert "plan=plans[\"encoder\"]" in src and "plans=plans[\"xoftr\"]" in src


def test_the_checked_pytorch_encoder_is_kept_as_the_fallback_for_long_canvases(tmp_path, monkeypatch):
    """prepare_encoder compares the engine with PyTorch fp16 at start-up; that PyTorch encoder then serves the calls outside the profile."""
    import geoloc.accel.trt_dinov2 as TD
    import geoloc.offline.features as F
    from geoloc.serve import engine

    class Trt:
        seq_range = (294, 9030)

        def __init__(self, mcfg, engine_path=None):
            self.fallback, self.fallback_fp16 = None, True

    class Torch:
        def __init__(self, mcfg, fp16=True):
            self.fp16 = fp16
    monkeypatch.setattr(TD, "Dinov2TrtEncoder", Trt)
    monkeypatch.setattr(F, "Dinov2Encoder", Torch)
    monkeypatch.setattr(engine, "_agree", lambda *a: 0.9999)
    logs = []
    cfg = {"features": {"engine": "trt", "fp16": False, "model": {"patch_px": 14}}, "serve": {}}
    enc = engine.prepare_encoder(cfg, tmp_path, logs.append, plan=tmp_path / "x.plan")
    assert isinstance(enc, Trt) and isinstance(enc.fallback, Torch) and enc.fallback_fp16 is False and enc.fallback.fp16 is False
    assert any("sequence lengths 294-9030" in m for m in logs)
