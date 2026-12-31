"""TensorRT -> PyTorch fallbacks are kept in the serve path and reported: per frame (trace -> TRT FALLBACK FRAME line, fb_* columns) and
per run (TRT FALLBACK SUMMARY). CPU only: no engine is built."""

import json

import pandas as pd

from bench.metrics.frames import fallback_columns, fallback_summary
from geoloc.accel import trt_xoftr as T
from geoloc.serve.locator import fallback_frame_line
from geoloc.verify import budget


def _bare_xoftr():
    m = T.XoftrTrt.__new__(T.XoftrTrt)
    m.strict, m.collect, m.records, m.fallbacks, m.log, m.max_log, m.n_calls = False, False, [], {}, None, 5, 0
    return m


def test_xoftr_fallback_is_recorded_on_the_frame_trace():
    m = _bare_xoftr()
    tr = budget.begin()
    try:
        m._fallback("coarse", "outside the profile", (1, 20000, 256))
        m._fallback("coarse", "outside the profile", (1, 20000, 256))
        m._fallback("fine", "engine error", (9, 1, 128), "RuntimeError: TensorRT execution failed")
    finally:
        budget.finish()
    fl = tr.fallback_list()
    assert [(f["stage"], f["kind"], f["n"]) for f in fl] == [("coarse", "outside the profile", 2), ("fine", "engine error", 1)]
    assert "20000" in fl[0]["detail"] and "TensorRT execution failed" in fl[1]["detail"]
    assert m.engine_stats()["fallbacks"] == 3                      # the existing counters still count
    line = fallback_frame_line("a.png", tr)
    assert line.startswith("TRT FALLBACK FRAME a.png: coarse outside the profile x2") and "fine engine error x1" in line


def test_no_trace_no_record():
    budget.current = None
    _bare_xoftr()._fallback("backbone", "no engine", (1, 1, 64, 64))      # outside an image (e.g. a check script): nothing breaks


def test_encoder_fallback_is_recorded():
    from geoloc.accel.trt_dinov2 import Dinov2TrtEncoder
    enc = Dinov2TrtEncoder.__new__(Dinov2TrtEncoder)
    enc.fallback, enc.fallbacks, enc.last_fallback = (lambda tiles: "torch features"), 0, ""
    tr = budget.begin()
    try:
        assert enc._torch_call(None, "sequence length 9221 (97 x 95 cells) outside the engine profile (6, 9030)") == "torch features"
    finally:
        budget.finish()
    assert tr.fallback_list() == [{"stage": "encoder", "kind": "canvas outside the profile", "n": 1,
                                   "detail": "sequence length 9221 (97 x 95 cells) outside the engine profile (6, 9030)"}]
    assert enc.fallbacks == 1


def _trace(*events):
    tr = budget.ImageTrace()
    for st, kind, detail in events:
        tr.fallback(st, kind, detail)
    return tr


def test_columns_and_summary_mark_expected_and_unexpected():
    traces = {"a.png": _trace(("encoder", "canvas outside the profile", "97 x 95 cells"), ("encoder", "canvas outside the profile", "x")),
              "b.png": _trace(("coarse", "outside the profile", "shape (1, 20000, 256)")),
              "c.png": _trace(),
              "d.png": None}                                       # no trace (hard timeout)
    df = pd.DataFrame([{"filename": k, **fallback_columns(v)} for k, v in traces.items()])
    assert df.set_index("filename").loc["a.png", "fb_encoder"] == 2 and df.set_index("filename").loc["c.png", "fb_total"] == 0
    assert json.loads(df.set_index("filename").loc["b.png", "fb_detail"])[0]["stage"] == "coarse"
    log = ("[10:00:00] TRT FALLBACK matcher/fine: engine dropped (RuntimeError: x); this part runs in PyTorch\n"
           "[10:01:00] TRT FALLBACK FRAME a.png: encoder canvas outside the profile x2\n"
           "[10:01:05] TRT FALLBACK FRAME d.png: backbone outside the profile x1\n"
           "[10:00:30] TRT FALLBACK FRAME warmup.png: encoder canvas outside the profile x1")
    out = fallback_summary(df, log, "encoder trt, XoFTR trt")
    text = "\n".join(out)
    assert out[0].startswith("TRT FALLBACK SUMMARY (encoder trt, XoFTR trt): 3 call(s) on 2 of 4 frames") and "UNEXPECTED" in out[0]
    assert "encoder: canvas outside the profile: 2 call(s) on 1 frame(s)  [expected]" in text
    assert "coarse: outside the profile: 1 call(s) on 1 frame(s)  [UNEXPECTED: report it]" in text and "b.png: x1 (shape (1, 20000, 256))" in text
    assert "start-up: matcher/fine: engine dropped" in text
    assert "no trace" in text and "d.png" in text and "warmup.png" not in text


def test_summary_only_expected_and_none():
    df = pd.DataFrame([{"filename": "a.png", **fallback_columns(_trace(("encoder", "canvas outside the profile", "")))}])
    assert fallback_summary(df)[0].endswith("only the expected large-canvas encoder case")
    df = pd.DataFrame([{"filename": "a.png", **fallback_columns(_trace())}])
    out = fallback_summary(df)
    assert out == ["TRT FALLBACK SUMMARY (TensorRT): no call of the 1 frames ran on PyTorch"]
