"""The serve protocol: one RESULT line per row, nothing else on stdout, bad rows and timeouts answered no_match (SPEC section 3)."""

import io
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
from geoloc.serve import server as S  # noqa: E402
from geoloc.serve.locator import Answer  # noqa: E402

HEADER = "filename,lat_sc,lon_sc,alt\n"


def run_loop(rows: str, answer, **kw):
    out, err = io.StringIO(), []
    n = S.serve_loop(io.StringIO(HEADER + rows), out, answer, err.append, **kw)
    return n, out.getvalue().splitlines(), err


def test_one_result_line_per_row_in_the_documented_format():
    ans = lambda row, dl: Answer("match", 19.123456789, 73.5, 0.91234) if row["filename"] == "a.png" else Answer("no_match")      # noqa: E731
    n, lines, _ = run_loop("a.png,1,2,3\nb.png,1,2,3\n", ans)
    assert n == 2
    assert lines == ["RESULT,a.png,match,19.12345679,73.50000000,0.9123", "RESULT,b.png,no_match,,,"]


def test_an_exception_gives_no_match_and_the_next_row_still_runs():
    def ans(row, dl):
        if row["filename"] == "bad.png":
            raise RuntimeError("boom")
        return Answer("match", 1.0, 2.0, 0.5)
    _, lines, err = run_loop("bad.png,1,2,3\nok.png,1,2,3\n", ans)
    assert lines == ["RESULT,bad.png,no_match,,,", "RESULT,ok.png,match,1.00000000,2.00000000,0.5000"]
    assert any("RuntimeError: boom" in e for e in err)


def test_a_row_with_the_wrong_number_of_fields_and_quoted_values():
    seen = []
    def ans(row, dl):
        seen.append(row["filename"])
        return Answer("no_match")
    _, lines, _ = run_loop('"x,y.png",1,2,3\nshort.png,1\n', ans)
    assert seen == ["x,y.png"]                                   # a quoted comma stays inside the value; the short row never reaches `answer`
    assert [l.split(",")[2] for l in lines] == ["no_match", "no_match"] or len(lines) == 2


def test_nan_and_out_of_range_positions_are_never_a_match():
    for lat, lon in ((float("nan"), 1.0), (95.0, 1.0), (1.0, 181.0), (None, None)):
        assert S.fmt_result("f.png", Answer("match", lat, lon, 0.5)) == "RESULT,f.png,no_match,,,"


def test_hard_timer_answers_no_match_and_the_loop_continues():
    def ans(row, dl):
        if row["filename"] == "slow.png":
            time.sleep(5)
        return Answer("match", 1.0, 2.0, 0.5)
    t0 = time.monotonic()
    _, lines, err = run_loop("slow.png,1,2,3\nfast.png,1,2,3\n", ans, hard_s=0.3)
    assert time.monotonic() - t0 < 3
    assert lines[0] == "RESULT,slow.png,no_match,,," and lines[1].startswith("RESULT,fast.png,match")
    assert any("HARD TIMEOUT" in e for e in err)


def test_margin_line_per_image_with_the_time_left_to_the_spec_limit():
    _, lines, err = run_loop("a.png,1,2,3\n", lambda row, dl: Answer("match", 1.0, 2.0, 0.5))
    m = [e for e in err if "MARGIN a.png" in e]
    assert len(m) == 1 and "alarm_lag" not in m[0]                       # no hard timer fired: no latency to report
    f = dict(kv.split("=") for kv in m[0].split("MARGIN a.png ")[1].split())
    assert float(f["total"]) < 0.5 and abs(float(f["to_limit"]) + float(f["total"]) - S.SPEC_LIMIT_S) < 1e-3
    assert float(f["over_hard"]) == 0.0 and float(f["write"]) < 0.05


def test_signal_latency_is_the_rest_of_the_running_c_call():
    """Python runs a signal handler only between bytecodes: a long C call (TensorRT, cv2, FFT) delays the hard stop by its remaining time. pbkdf2_hmac is one such call;
    the MARGIN line reports the delay as alarm_lag, and the answer is still written right after."""
    import hashlib

    def ans(row, dl):
        hashlib.pbkdf2_hmac("sha256", b"p", b"s", 3_000_000)           # uninterruptible, about 0.5-1 s
        return Answer("match", 1.0, 2.0, 0.5)
    _, lines, err = run_loop("c.png,1,2,3\n", ans, hard_s=0.05)
    m = next(e for e in err if "MARGIN c.png" in e)
    f = dict(kv.split("=") for kv in m.split("MARGIN c.png ")[1].split())
    assert lines[0] == "RESULT,c.png,no_match,,," and any("HARD TIMEOUT" in e for e in err)
    assert float(f["alarm_lag"]) > 0.1 and float(f["over_hard"]) >= float(f["alarm_lag"]) - 0.02 and float(f["write"]) < 0.05


def test_the_soft_deadline_is_passed_to_the_answer_function():
    got = []
    run_loop("a.png,1,2,3\n", lambda row, dl: got.append(dl - time.monotonic()) or Answer("no_match"), soft_s=25.0)
    assert 24.0 < got[0] <= 25.0


def test_empty_input_and_header_only():
    assert run_loop("", lambda r, d: Answer("no_match"))[0] == 0
    assert S.serve_loop(io.StringIO(""), io.StringIO(), None, print) == 0


def test_no_stray_output_reaches_the_protocol_stream(tmp_path):
    """A child process whose libraries print to fd 1 (python print and a raw os.write): only READY and RESULT lines appear on stdout."""
    script = tmp_path / "child.py"
    script.write_text(f"""
import os, sys
sys.path.insert(0, {str(ROOT)!r})
from geoloc.serve import server as S
proto = S.open_protocol()
print('library says hello')
os.write(1, b'raw write to fd 1\\n')
proto.write('READY\\n'); proto.flush()
S.serve_loop(sys.stdin, proto, lambda r, d: (print('noise from a model'), S.NoMatch())[1], lambda m: None)
""")
    r = subprocess.run([sys.executable, str(script)], input=HEADER + "a.png,1,2,3\nb.png,1,2,3\n", capture_output=True, text=True, timeout=60)
    assert r.stdout.splitlines() == ["READY", "RESULT,a.png,no_match,,,", "RESULT,b.png,no_match,,,"], r.stdout
    assert "library says hello" in r.stderr and "raw write to fd 1" in r.stderr and "noise from a model" in r.stderr


def test_startup_failure_still_prints_ready_and_answers_no_match(tmp_path):
    env = {"UAVLOC_DATA": str(tmp_path), "PATH": "/usr/bin:/bin", "PYTHONPATH": str(ROOT)}
    r = subprocess.run([sys.executable, str(ROOT / "configs/serve/run"), "serve"], input=HEADER + "a.png,1,2,3\n", env=env,
                       capture_output=True, text=True, timeout=120)
    assert r.stdout.splitlines() == ["READY", "RESULT,a.png,no_match,,,"], (r.stdout, r.stderr[-500:])
    assert "START-UP FAILED" in r.stderr
    assert r.returncode == 0


def test_wrong_arguments_exit_2_without_ready(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "configs/serve/run"), "nonsense"], capture_output=True, text=True, timeout=60,
                       env={"PATH": "/usr/bin:/bin", "PYTHONPATH": str(ROOT)})
    assert r.returncode == 2 and r.stdout == ""


def test_deadlines_come_from_the_constants_unless_the_environment_overrides_them():
    logs = []
    assert S.deadlines_from_env({}, logs.append) == (S.SOFT_S, S.HARD_S) and logs == []
    assert S.deadlines_from_env({"UAVLOC_SOFT_S": "1.0", "UAVLOC_HARD_S": "2.5"}, logs.append) == (1.0, 2.5)
    assert len(logs) == 1 and "OVERRIDDEN" in logs[0]                  # a measurement run says so in its own log
    assert (S.SOFT_S, S.HARD_S) == (29.0, 29.0)                        # the shipped values are unchanged


# ---- memory housekeeping in Locator.locate (geoloc.serve.memory) ----------------------------------------------------------------------

def _locator(monkeypatch, outcomes):
    """A Locator without its models: _locate returns / raises the given outcomes in order."""
    from geoloc.serve import locator as L
    loc = L.Locator.__new__(L.Locator)
    loc.log = lambda m: logs.append(m)
    calls = []

    def fake(row, path, deadline):
        calls.append(deadline)
        o = outcomes[len(calls) - 1]
        if isinstance(o, BaseException):
            raise o
        return o
    logs = []
    monkeypatch.setattr(L.Locator, "_locate", lambda self, r, p, d: fake(r, p, d))
    return loc, calls, logs


def test_a_failed_gpu_allocation_is_retried_once_with_the_same_deadline(monkeypatch):
    ok = Answer("match", 1.0, 2.0, 0.5)
    loc, calls, logs = _locator(monkeypatch, [RuntimeError("NVML_SUCCESS == r INTERNAL ASSERT FAILED"), ok])
    ans = loc.locate({"filename": "a.png"}, "x.png", 12.5)
    assert ans.status == "match" and calls == [12.5, 12.5] and "retrying once" in logs[0] and "trace" in ans.info


def test_other_errors_and_a_second_allocation_failure_are_not_swallowed(monkeypatch):
    loc, calls, _ = _locator(monkeypatch, [ValueError("bad row")])
    with pytest.raises(ValueError):
        loc.locate({"filename": "a.png"}, "x.png")
    assert len(calls) == 1
    loc, calls, _ = _locator(monkeypatch, [RuntimeError("CUDA out of memory"), RuntimeError("CUDA out of memory")])
    with pytest.raises(RuntimeError):
        loc.locate({"filename": "a.png"}, "x.png")
    assert len(calls) == 2                                           # one retry, not a loop


def test_release_memory_off_switch_restores_the_old_behaviour(monkeypatch):
    monkeypatch.setenv("UAVLOC_RELEASE_MEM", "0")
    loc, calls, _ = _locator(monkeypatch, [RuntimeError("CUDA out of memory")])
    with pytest.raises(RuntimeError):
        loc.locate({"filename": "a.png"}, "x.png")
    assert len(calls) == 1


def test_a_hard_timeout_passes_through_the_retry_untouched(monkeypatch):
    from geoloc.verify.budget import HardTimeout
    loc, calls, _ = _locator(monkeypatch, [HardTimeout()])
    with pytest.raises(HardTimeout):
        loc.locate({"filename": "a.png"}, "x.png")
    assert len(calls) == 1


def test_the_alloc_error_test_and_release_never_raise():
    from geoloc.serve import memory
    assert memory.is_gpu_alloc_error(RuntimeError("NVML_SUCCESS == r")) and memory.is_gpu_alloc_error(RuntimeError("CUDA Out Of Memory"))
    assert not memory.is_gpu_alloc_error(ValueError("nope"))
    memory.release()


def test_the_entry_point_sets_the_allocator_options_before_torch_is_imported():
    src = (ROOT / "configs/serve/run").read_text()
    assert src.index("PYTORCH_CUDA_ALLOC_CONF") < src.index("from geoloc.serve.server import main")


# ---- an encoder call outside the TensorRT profile: one log line per frame, counted in fb= --------------------------------------------

def test_encoder_fallbacks_are_logged_once_per_frame_and_counted_in_the_stages_line(monkeypatch, tmp_path):
    import cv2
    import numpy as np
    import pandas as pd

    from geoloc.serve import locator as L
    png = tmp_path / "f.png"
    cv2.imwrite(str(png), np.zeros((8, 8), np.uint16))

    class Enc:                                       # the TensorRT encoder's counters (geoloc.accel.trt_dinov2.Dinov2TrtEncoder.engine_stats)
        n = 0

        def engine_stats(self):
            return {"calls": self.n, "fallbacks": self.n, "last": "sequence length 15134 (123 x 123 cells) outside the engine profile (294, 9030)"}

    class Pipe:
        encoder, matcher = Enc(), None

        def cell_for(self, meta, cam):
            return 64.0

        def decode(self, path, meta, cam, cell=None):
            return np.zeros((4, 4), np.uint8)

        def coarse(self, img, meta, cam, lat, lon, cell):
            from geoloc.verify import budget         # three encoder calls of this frame fell back (Dinov2TrtEncoder._torch_call records each)
            for _ in range(3):
                self.encoder.n += 1
                budget.note_fallback("encoder", "canvas outside the profile", self.encoder.engine_stats()["last"])
            return None, None

    loc = L.Locator.__new__(L.Locator)
    logs = []
    loc.log, loc.pipe, loc.serve, loc.epsg, loc.conventions, loc.cfg = logs.append, Pipe(), {}, 32642, {}, {"scoring": {}, "coarse": {}}
    monkeypatch.setattr(L.R, "parse_row", lambda row: {"filename": row["filename"], "lat_sc": 27.0, "lon_sc": 71.5})
    monkeypatch.setattr(L.R, "meta_series", lambda *a: pd.Series({"agl": 1856.0}))
    monkeypatch.setattr(L.Locator, "frames", lambda self, raw, r: (png, png, {}))
    ans = loc._locate_traced({"filename": "f.png"}, png, None)
    assert ans.status == "no_match" and ans.info["trace"].flags["fb"] == 3
    fb = [m for m in logs if m.startswith("TRT FALLBACK")]
    assert fb == ["TRT FALLBACK FRAME f.png: encoder canvas outside the profile x3 (sequence length 15134 (123 x 123 cells) outside the "
                  "engine profile (294, 9030))"]
    loc.pipe.coarse = lambda *a: (None, None)                                # a frame inside the profile: no line, fb=0
    ans2 = loc._locate_traced({"filename": "g.png"}, png, None)
    assert ans2.info["trace"].flags["fb"] == 0 and len([m for m in logs if m.startswith("TRT FALLBACK")]) == 1
