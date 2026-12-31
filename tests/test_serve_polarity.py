"""verify.polarity adaptive (coarse-preferred polarity first), the per-candidate trace with matcher calls, timing cache paths, stage_table extras."""

import numpy as np
import pytest

from geoloc.serve import engine
from geoloc.verify import budget, verify as V


def _fake_fit(results):
    """A _match_fit replacement: pops (inliers, verified) per call and records the polarity order through the tile's mean."""
    calls = []

    def fit(qg, q_valid, q_centre_px, m_gray, m_valid, m_transform, matcher, vcfg, check, debug):
        calls.append(int(qg.mean() > 127))                      # 0 = the normal tile (dark), 1 = the inverted one
        inl, ver = results[len(calls) - 1]
        check.n_inliers, check.verified, check.n_matches = inl, ver, inl + 5
        return check
    return fit, calls


def _run(monkeypatch, mode, first, results):
    fit, calls = _fake_fit(results)
    monkeypatch.setattr(V, "_match_fit", fit)
    q = np.full((40, 40), 10, np.uint8)
    valid = np.ones((40, 40), bool)
    c = V.CandidateCheck(1, 0.0, 0.0, 1.0, 0.0)
    V.check_tile(q, valid, (20, 20), np.zeros((60, 60), np.uint8), np.ones((60, 60), bool), None, None,
                 {"polarity": mode, "contrast": "none"}, c, first_polarity=first)
    return c, calls


def test_adaptive_stops_after_the_preferred_polarity_when_it_verifies(monkeypatch):
    c, calls = _run(monkeypatch, "adaptive", 0, [(40, True), (90, True)])
    assert calls == [0] and c.n_inliers == 40 and c.polarity == "normal"


def test_adaptive_starts_with_the_inverted_tile_when_coarse_found_the_place_inverted(monkeypatch):
    c, calls = _run(monkeypatch, "adaptive", 1, [(40, True), (90, True)])
    assert calls == [1] and c.polarity == "inverted"


def test_adaptive_tries_the_other_polarity_when_the_first_does_not_verify(monkeypatch):
    c, calls = _run(monkeypatch, "adaptive", 0, [(3, False), (55, True)])
    assert calls == [0, 1] and c.verified and c.n_inliers == 55 and c.polarity == "inverted"


def test_both_still_runs_both_and_keeps_the_better_one(monkeypatch):
    c, calls = _run(monkeypatch, "both", 1, [(40, True), (90, True)])
    assert calls == [0, 1] and c.n_inliers == 90                 # first_polarity is ignored by `both`


def test_unknown_mode_is_refused(monkeypatch):
    with pytest.raises(ValueError, match="adaptive"):
        _run(monkeypatch, "sometimes", 0, [(1, False)])


def test_trace_line_lists_every_matcher_call_and_the_tile_sizes(monkeypatch):
    tr = budget.begin()
    try:
        fit, _ = _fake_fit([(3, False), (55, True)])
        monkeypatch.setattr(V, "_match_fit", fit)
        c = V.CandidateCheck(1, 0.0, 0.0, 1.0, 0.0)
        V.check_tile(np.full((40, 48), 10, np.uint8), np.ones((40, 48), bool), (20, 20), np.zeros((60, 70), np.uint8), np.ones((60, 70), bool),
                     None, None, {"polarity": "adaptive", "contrast": "none"}, c)
        tr.candidate(engine="trt", inliers=55, verified=True, seconds=1.5)
    finally:
        tr = budget.finish()
    line = tr.render("a.png")
    assert "c1=trt/55/1/1.50/a=n:3:0:" in line and ",i:55:1:" in line and "/q=40x48/m=60x70" in line
    assert tr.flags.get("rss", 1) >= 0                           # memory flags are filled in at the end of an image


def test_stage_table_reads_the_extended_candidates_and_keeps_memory_out_of_the_stages():
    import importlib.util
    import pathlib
    spec = importlib.util.spec_from_file_location("stage_table", pathlib.Path(__file__).resolve().parents[1] / "scripts" / "stage_table.py")
    st = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(st)
    text = "[t] STAGES a.png total=3.000 coarse=1.000 cands=1 rss=5000 swap=12 avail=900 gpu=700 | c1=trt/55/1/1.50/a=n:3:0:0.50,i:55:1:1.00/q=40x48/m=60x70\n"
    rows, _ = st.parse(text)
    assert rows[0][2] == [("trt", 55, True, 1.5)]
    rep = st.report(rows, [])
    assert "rss" not in rep["stages"] and rep["memory_mib"]["swap"]["max"] == 12


def test_timing_cache_paths(tmp_path, monkeypatch):
    models, out = tmp_path / "models", tmp_path / "out"
    models.mkdir()
    monkeypatch.delenv("UAVLOC_TIMING_CACHE_OUT", raising=False)
    assert engine.timing_cache_paths(models, "c.cache") == (None, None)
    (models / "c.cache").write_bytes(b"x")
    assert engine.timing_cache_paths(models, "c.cache") == (models / "c.cache", None)
    monkeypatch.setenv("UAVLOC_TIMING_CACHE_OUT", str(out))
    assert engine.timing_cache_paths(models, "c.cache") == (models / "c.cache", out / "c.cache")
    out.mkdir()
    (out / "c.cache").write_bytes(b"y")                          # a build already wrote it: the next build continues from it
    assert engine.timing_cache_paths(models, "c.cache") == (out / "c.cache", out / "c.cache")
