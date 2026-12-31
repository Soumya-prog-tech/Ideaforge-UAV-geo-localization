"""Engine-build honesty: strict mode, loud fallbacks, the child's full stderr, spawn-style builds, the executable-stack patch (no GPU needed)."""

import importlib.util
import os
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ---- executable-stack patch -----------------------------------------------------------------------------------------------------

def _elf(flags: int, extra_load=True) -> bytes:
    """A minimal 64-bit little-endian ELF image: header + program headers (a PT_LOAD and a PT_GNU_STACK with the given p_flags)."""
    phnum = 2 if extra_load else 1
    hdr = bytearray(64)
    hdr[:4], hdr[4], hdr[5] = b"\x7fELF", 2, 1
    struct.pack_into("<Q", hdr, 0x20, 64)
    struct.pack_into("<HH", hdr, 0x36, 56, phnum)
    ph = b""
    if extra_load:
        ph += struct.pack("<IIQQQQQQ", 1, 5, 0, 0, 0, 0, 0, 0x1000)
    ph += struct.pack("<IIQQQQQQ", 0x6474E551, flags, 0, 0, 0, 0, 0, 16)
    return bytes(hdr) + ph


def test_execstack_flag_is_cleared_on_a_new_file_keeping_an_orig_and_a_second_run_changes_nothing(tmp_path):
    ce = _load("clear_execstack")
    cache, lib = tmp_path / "cache.so.1", tmp_path / "libx.so.1"
    cache.write_bytes(_elf(7))
    os.link(cache, lib)                                          # like uv: the environment's file is a hard link into the cache
    assert ce.find_flagged(lib.read_bytes())
    assert ce.clear(lib) is True
    assert not ce.find_flagged(lib.read_bytes()) and ce.find_flagged(cache.read_bytes())      # the cached copy is NOT modified
    assert (tmp_path / "libx.so.1.orig").read_bytes() == _elf(7)
    mtime = lib.stat().st_mtime_ns
    assert ce.clear(lib) is False and lib.stat().st_mtime_ns == mtime and (tmp_path / "libx.so.1.orig").read_bytes() == _elf(7)


def test_execstack_leaves_other_files_alone(tmp_path):
    ce = _load("clear_execstack")
    ok, text, other = tmp_path / "a.so", tmp_path / "b.so", tmp_path / "c.so"
    ok.write_bytes(_elf(6))                                      # no PF_X: nothing to do
    text.write_text("not an elf")
    other.write_bytes(b"\x7fELF\x01\x01" + bytes(60))            # 32-bit ELF: not handled
    for f in (ok, text, other):
        before = f.read_bytes()
        assert ce.clear(f) is False and f.read_bytes() == before and not f.with_name(f.name + ".orig").exists()
    assert ce.clear(tmp_path / "a.so", dry_run=True) is False


def test_execstack_dry_run_reports_without_writing(tmp_path):
    ce = _load("clear_execstack")
    f = tmp_path / "libx.so.2"
    f.write_bytes(_elf(7))
    assert ce.clear(f, dry_run=True) is True and f.read_bytes() == _elf(7) and not f.with_name(f.name + ".orig").exists()


# ---- the build child -------------------------------------------------------------------------------------------------------------

def test_a_failed_build_child_shows_its_full_stderr(tmp_path):
    from geoloc.serve import engine
    logged = []
    code = "import sys; sys.stderr.write('E' * 2000 + 'THE-END'); sys.exit(3)"
    with pytest.raises(RuntimeError, match="exit 3"):
        engine.run_build([sys.executable, "-c", code], 30, logged.append, "matcher: backbone")
    text = "\n".join(logged)
    assert "E" * 2000 + "THE-END" in text and "status 3" in text                # the whole stderr, not its last 300 characters


def test_a_build_child_that_times_out_is_reported_with_its_output(tmp_path):
    import subprocess

    from geoloc.serve import engine
    logged = []
    code = "import sys, time; sys.stderr.write('half-way\\n'); sys.stderr.flush(); time.sleep(30)"
    with pytest.raises(subprocess.TimeoutExpired):
        engine.run_build([sys.executable, "-c", code], 1.5, logged.append, "encoder")
    assert "timed out" in logged[0]


def test_the_build_child_is_a_fresh_interpreter_not_a_fork(tmp_path):
    """spawn semantics: a new process that starts from `python -m ...` with the package on PYTHONPATH and shares no memory with this one."""
    from geoloc.serve import engine
    marker = "parent-only-state"
    globals()["_PARENT_STATE"] = marker
    logged = []
    code = "import os, sys; print(os.getppid(), __name__, '_PARENT_STATE' in dir(), os.environ['PYTHONPATH'].split(os.pathsep)[0])"
    r = engine.run_build([sys.executable, "-c", code], 30, logged.append, "probe")
    ppid, name, has_state, first = r.stdout.split()
    assert int(ppid) == os.getpid() and name == "__main__" and has_state == "False" and Path(first) == engine.CODE_ROOT


def test_builds_use_run_build_for_dinov2_and_for_every_xoftr_part():
    src = (ROOT / "geoloc/serve/engine.py").read_text()
    assert src.count("subprocess.run(") == 1 and src.count("run_build(cmd, limit") == 2        # one place starts children; DINOv2 and XoFTR both go through it


# ---- strict mode and loud fallbacks ----------------------------------------------------------------------------------------------

def _matcher():
    return SimpleNamespace(model=object(), engine="trt_fp32")


def _cfg():
    return {"verify": {"engine": "trt_fp32"}, "serve": {"xoftr_build_timeout_s": 5}}


def test_a_missing_onnx_falls_back_with_one_loud_line_per_part_and_the_serve_default_keeps_going(tmp_path, monkeypatch):
    from geoloc.serve import engine
    monkeypatch.delenv("UAVLOC_TRT_STRICT", raising=False)
    pytest.importorskip("numpy")
    logged = []
    m = engine.prepare_matcher(_cfg(), tmp_path, logged.append, _matcher())
    lines = [ln for ln in logged if ln.startswith("TRT FALLBACK")]
    assert [ln.split(":")[0] for ln in lines] == ["TRT FALLBACK matcher/backbone", "TRT FALLBACK matcher/coarse", "TRT FALLBACK matcher/fine"]
    assert m.model.engine_stats() == {"calls": 0, "fallbacks": 0, "by_part": {}} and not m.model.parts


def test_strict_mode_turns_the_same_failure_into_a_hard_error(tmp_path, monkeypatch):
    from geoloc.serve import engine
    monkeypatch.setenv("UAVLOC_TRT_STRICT", "1")
    with pytest.raises(FileNotFoundError):
        engine.prepare_matcher(_cfg(), tmp_path, lambda s: None, _matcher())


def test_strict_mode_makes_a_runtime_fallback_an_error_and_the_default_counts_it(monkeypatch):
    from geoloc.accel.trt_xoftr import XoftrTrt
    monkeypatch.delenv("UAVLOC_TRT_STRICT", raising=False)
    w = XoftrTrt(object(), {})
    w._fallback("fine", "outside the profile", (3, 4))
    assert w.engine_stats()["fallbacks"] == 1
    monkeypatch.setenv("UAVLOC_TRT_STRICT", "1")
    s = XoftrTrt(object(), {})
    with pytest.raises(RuntimeError, match="UAVLOC_TRT_STRICT"):
        s._fallback("fine", "outside the profile", (3, 4))
    assert XoftrTrt(object(), {}, strict=False).strict is False


def test_encoder_without_onnx_is_a_loud_fallback_only_when_tensorrt_was_asked_for(tmp_path, monkeypatch):
    from geoloc.serve import engine
    monkeypatch.setenv("UAVLOC_TRT_STRICT", "1")
    cfg = {"features": {"engine": "trt", "fp16": True, "model": {}}, "serve": {}}
    with pytest.raises(RuntimeError, match="UAVLOC_TRT_STRICT"):
        engine.prepare_encoder(cfg, tmp_path, lambda s: None)


# ---- the per-image count and the table -------------------------------------------------------------------------------------------

def test_stage_table_reads_the_fallback_count_of_every_image():
    st = _load("stage_table")
    text = ("[t] STAGES a.png total=3.0 coarse=1.0 cands=1 fb=0 rss=5000 | c1=trt/55/1/1.5\n"
            "[t] STAGES b.png total=4.0 coarse=1.0 cands=1 fb=2 rss=5000 | c1=trt+torch2/55/1/2.5\n"
            "[t] STAGES c.png total=2.0 coarse=1.0 cands=0\n")
    rows, _ = st.parse(text)
    rep = st.report(rows, [])
    assert "fb" not in rep["stages"]
    assert rep["trt_fallbacks"] == {"images_with_fb": 1, "total": 2, "images_reporting": 2}
    assert "2 in 1 of 2 images" in st.show(rep)
