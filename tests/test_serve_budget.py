"""Soft stop, hard stop and the per-image stage trace of the serve path (geoloc.verify.budget, verify._check_peaks)."""

import pytest

from geoloc.verify import budget, verify
from geoloc.verify.verify import CandidateCheck


class Clock:
    def __init__(self, t=0.0):
        self.t = t

    def __call__(self):
        return self.t


def test_expected_time_is_the_default_until_a_candidate_was_measured_then_the_p90_of_this_image():
    c = Clock()
    b = budget.Budget(deadline=29.0, per_candidate_s=2.5, clock=c)
    assert b.expected() == 2.5
    c.t = 26.0
    assert b.allow_next()                       # 26 + 2.5 <= 29
    c.t = 26.6
    assert not b.allow_next() and b.soft_fired  # 26.6 + 2.5 > 29
    b2 = budget.Budget(29.0, 2.5, clock=c)
    for s in (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 5.0):
        b2.record(s)
    assert 1.0 < b2.expected() < 5.0 + 1e-9     # the 90th percentile, not the mean and not the default


def _peaks(n):
    return [{"rank": i + 1, "e": 0.0, "n": 0.0, "score": 1.0, "rotation_deg": 0.0} for i in range(n)]


def _run(monkeypatch, lim, durations, clock, verified=None, early=None, raise_at=None, trace=True):
    calls = []

    def fake(image, meta, cam, pm, peak, matcher, vcfg, gsd, margin, debug):
        i = len(calls)
        calls.append(i)
        if raise_at is not None and i == raise_at:
            clock.t += 3.0
            raise budget.HardTimeout()
        clock.t += durations[i]
        v = (verified or [True] * 99)[i]
        return CandidateCheck(i + 1, 0.0, 0.0, 1.0, 0.0, n_inliers=60 if v else 5, verified=v)
    monkeypatch.setattr(verify, "check_candidate", fake)
    if trace:
        budget.begin()
    vcfg = {"top_k": 10, "early_exit_inliers": early}
    checks = verify._check_peaks(None, None, {}, None, _peaks(10), object(), vcfg, 1.2, 100.0, limit=lim)
    tr = budget.finish() if trace else None
    return checks, tr


def test_soft_stop_starts_no_candidate_that_would_end_past_the_deadline(monkeypatch):
    c = Clock()
    lim = budget.Budget(29.0, 2.5, clock=c)
    checks, tr = _run(monkeypatch, lim, [10.0] * 10, c)
    assert len(checks) == 2 and lim.soft_fired            # after 2 x 10 s: 20 + expected 10 > 29
    assert tr.flags.get("soft") == 1 and len(tr.cands) == 2
    assert "soft=1" in tr.render("a.png") and "cands=2" in tr.render("a.png")


def test_the_first_candidate_always_runs_even_past_the_deadline(monkeypatch):
    c = Clock(100.0)
    lim = budget.Budget(29.0, 2.5, clock=c)
    checks, _ = _run(monkeypatch, lim, [1.0] * 10, c)
    assert len(checks) == 1


def test_hard_timeout_inside_a_candidate_keeps_the_finished_ones(monkeypatch):
    c = Clock()
    lim = budget.Budget(1e9, 2.5, clock=c)
    checks, tr = _run(monkeypatch, lim, [1.0] * 10, c, raise_at=2)
    assert len(checks) == 2 and lim.hard_fired and tr.flags.get("hard") == 1


def test_hard_timeout_without_a_budget_propagates(monkeypatch):
    c = Clock()
    with pytest.raises(budget.HardTimeout):
        _run(monkeypatch, None, [1.0] * 10, c, raise_at=1)


def test_early_exit_is_recorded_and_the_benchmark_path_has_no_limit(monkeypatch):
    c = Clock()
    checks, tr = _run(monkeypatch, None, [1.0] * 10, c, verified=[False, True, True], early=50)
    assert len(checks) == 2 and tr.flags["early_exit"] == 2
    line = tr.render("f.png")
    assert line.startswith("STAGES f.png total=") and "c1=torch/5/0/" in line and "c2=torch/60/1/" in line


def test_stage_timer_is_a_no_op_without_a_trace_and_adds_up_with_one():
    with budget.stage("x"):
        pass
    t = budget.begin()
    with budget.stage("decode"):
        pass
    with budget.stage("decode"):
        pass
    assert set(t.stages) == {"decode"}
    assert budget.finish().stages["total"] >= t.stages["decode"]


def test_stage_table_parses_the_trace_lines_and_the_overhead(tmp_path):
    import sys
    sys.path.insert(0, "scripts")
    import stage_table as ST
    t1 = budget.ImageTrace()
    t1.stages.update({"total": 5.0, "coarse": 2.0, "cfog": 0.3, "verify": 2.5})
    t1.candidate(engine="trt", inliers=60, verified=True, seconds=2.4)
    t1.flags["early_exit"] = 1
    t2 = budget.ImageTrace()
    t2.stages.update({"total": 31.0, "coarse": 3.0, "verify": 27.0})
    t2.candidate(engine="trt+torch2", inliers=3, verified=False, seconds=13.0)
    t2.candidate(engine="trt", inliers=4, verified=False, seconds=13.0)
    t2.flags["hard"] = 1
    log = "[12:00:00] a.png match 5.20s \n[12:00:00] " + t1.render("a.png") + "\n[12:00:30] " + t2.render("b.png") + "\n[12:00:30] DEADLINE b.png soft=0 hard=1 after 31.00s\n"
    rows, dl = ST.parse(log)
    assert [r[0] for r in rows] == ["a.png", "b.png"] and len(dl) == 1 and rows[1][2][0] == ("trt+torch2", 3, False, 13.0)
    (tmp_path / "timing.csv").write_text("filename,seconds,note\na.png,5.4,\nb.png,31.5,\n")
    rep = ST.report(rows, dl, 25.0, str(tmp_path / "timing.csv"))
    assert rep["images"] == 2 and rep["stages"]["total"][2] == 31.0
    assert rep["over"][">25s"] == 1 and rep["over"][">29s"] == 1 and rep["over"]["hard_fired"] == 1 and rep["over"]["deadline_lines"] == 1
    assert rep["candidates"]["early_exit_images"] == 1 and rep["candidates"]["trt_with_torch_fallback"] == 1
    assert abs(rep["overhead_vs_harness_s"]["median"] - 0.45) < 1e-9 and abs(rep["overhead_vs_harness_s"]["max"] - 0.5) < 1e-9
    assert "p90" in ST.show(rep)
