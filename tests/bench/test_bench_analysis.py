"""bench.analysis: the numbers the app shows, without Streamlit. Causes add up, the flip matrix and the bootstrap, the funnel's two denominators,
the gate cut-off and the what-if, stage times, offsets, flights and attitude, the frame lists and candidates; run dd6fc0's numbers agree with
its results row when its bundle is on this machine. No GPU, no network."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bench.analysis import altitude as AL
from bench.analysis import bootstrap as BS
from bench.analysis import candidates as CA
from bench.analysis import causes as C
from bench.analysis import compare as CM
from bench.analysis import cutoff as CU
from bench.analysis import flights as FT
from bench.analysis import flips as FL
from bench.analysis import funnel as FN
from bench.analysis import gate as G
from bench.analysis import positions as PO
from bench.analysis import rows as RW
from bench.analysis import summary as SM
from bench.analysis import timing as TM
from bench.core import table as TB
from bench.metrics import score as SC
from tests.bench import ui_fixtures as FX

REPO = Path(__file__).resolve().parents[2]
DD6 = "20261123-1138-soumya_jhunjhunwala-final-dd6fc0"
HAVE_DD6 = (REPO / "outputs/runs" / DD6 / "per_image.parquet").is_file() and (REPO / "results/runs" / f"{DD6}.csv").is_file()
HIGH = "20261124-0646-soumya_jhunjhunwala-high_altitude-253766"
HAVE_HIGH = (REPO / "outputs/runs" / HIGH / "per_image.parquet").is_file() and (REPO / "results/runs" / f"{HIGH}.csv").is_file()
MODULES = sorted(p.stem for p in (REPO / "bench/analysis").glob("*.py") if p.stem != "__init__")


@pytest.fixture()
def synth(tmp_path):
    s = FX.make_runs(tmp_path)
    s["rows"] = TB.read_rows(sorted(s["runs"].glob("*.csv")))
    return s


def frames(n=60, seed=0, **kw) -> pd.DataFrame:
    df = C.enrich(FX.frames(n, seed, **kw))
    df["order"] = np.arange(len(df))
    return df


def _dd6():
    df = C.enrich(pd.read_parquet(REPO / "outputs/runs" / DD6 / "per_image.parquet"))
    df["order"] = np.arange(len(df))
    row = pd.read_csv(REPO / "results/runs" / f"{DD6}.csv").iloc[0]
    return df, row


def test_analysis_imports_no_streamlit_or_plotly():
    """The rule of bench/analysis/: maths only. Importing every module loads neither Streamlit nor Plotly."""
    code = ("import sys\n" + "".join(f"import bench.analysis.{m}\n" for m in MODULES) +
            "bad = [m for m in ('streamlit', 'plotly') if m in sys.modules]\nprint(','.join(bad))")
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()
    assert out == "" and len(MODULES) >= 14, out


def test_ui_modules_hold_no_maths_of_their_own():
    """bench/ui/ only loads, calls bench.analysis and draws: none of the functions that moved to bench/analysis/ is defined there again."""
    import ast
    ana = set()
    for m in MODULES:
        ana |= {n.name for n in ast.parse((REPO / f"bench/analysis/{m}.py").read_text()).body if isinstance(n, ast.FunctionDef)}
    for p in (REPO / "bench/ui").rglob("*.py"):
        defined = {n.name for n in ast.walk(ast.parse(p.read_text())) if isinstance(n, ast.FunctionDef)}
        # allowed: a chart (plots.py) or a page section with the name of the analysis result it draws
        assert not (defined & ana) - {"error_offsets", "slowest", "gate_curve", "reliability", "bridge", "best_so_far", "what_if"}, (p.name, defined & ana)


def test_every_frame_gets_one_cause_and_the_totals_add_up():
    df = C.enrich(FX.frames(60, 0))
    assert df.cause.notna().all() and set(df.cause) <= set(C.CAUSES)
    got, want = C.check_totals(df)
    assert got == want == 10 * len(df) - df.points.sum()
    bc = C.by_cause(df)
    assert bc.lost.sum() == want and abs(bc.share.sum() - 1) < 1e-9
    assert {"over_time", "wrong", "imprecise", "declined_good", "coarse_miss", "cfog_lost", "verify_wrong"} <= set(df.cause)
    # the order of the rules: over time wins over everything, an answered frame is never a declined cause
    assert df.loc[df.seconds > 30, "cause"].eq("over_time").all()
    assert not df.loc[df.answered & (df.seconds <= 30), "cause"].isin(["declined_good", "coarse_miss", "cfog_lost", "verify_wrong", "declined_other"]).any()
    assert df.loc[df.cause == "right", "lost"].eq(0).all()


def test_cause_rules_on_hand_made_frames():
    base = FX.frames(10, 0).iloc[[0]]
    one = lambda **kw: C.assign(base.assign(**kw)).iloc[0]                                      # noqa: E731
    assert one(seconds=31.0) == "over_time"
    assert one(answered=True, err_sigma=9.0) == "wrong"
    assert one(answered=True, err_sigma=np.nan, has_position=False) == "wrong"                  # answered without a position scores -20
    assert one(answered=True, err_sigma=3.0) == "imprecise"
    assert one(answered=True, err_sigma=0.5) == "right"
    dec = dict(answered=False, seconds=5.0)
    assert one(**dec, err_sigma=3.9, has_position=True) == "declined_good"
    assert one(**dec, err_sigma=50.0, dino_truth_rank=np.nan) == "coarse_miss"
    assert one(**dec, err_sigma=50.0, dino_truth_rank=51.0) == "coarse_miss"
    assert one(**dec, err_sigma=50.0, dino_truth_rank=5.0, cfog_truth_rank=11.0) == "cfog_lost"
    assert one(**dec, err_sigma=50.0, dino_truth_rank=5.0, cfog_truth_rank=2.0, verify_max_is_truth=False) == "verify_wrong"
    assert one(**dec, err_sigma=6.0, dino_truth_rank=5.0, cfog_truth_rank=2.0, verify_max_is_truth=True) == "declined_other"
    no_rerank = base.assign(answered=False, seconds=5.0, err_sigma=50.0, dino_truth_rank=12.0, cfog_truth_rank=np.nan, cfog_order="")
    assert C.assign(no_rerank).iloc[0] == "cfog_lost"                                            # without a re-rank, verify sees the DINOv2 order


@pytest.mark.skipif(not HAVE_DD6, reason="run dd6fc0's bundle is not on this machine")
def test_causes_add_up_on_run_dd6fc0():
    df = C.enrich(pd.read_parquet(REPO / "outputs/runs" / DD6 / "per_image.parquet"))
    got, want = C.check_totals(df)
    assert got == want == 838.0                                                                 # 10 x 500 - 4162
    bc = C.by_cause(df).set_index("cause")
    assert bc.loc["declined_good", "frames"] == 40                                              # the row's declined_would_score


def _pair():
    da, db = C.enrich(FX.frames(60, 0)), C.enrich(FX.frames(60, 1, shift=0.3))
    da["order"] = db["order"] = np.arange(60)
    da["verify_rank"], db["verify_rank"] = C.verify_rank(da), C.verify_rank(db)
    return da, db


def test_flip_matrix_and_bridge_account_for_every_frame_and_point():
    da, db = _pair()
    m = FL.pair(da, db)
    cnt, pts = FL.flip_matrix(m)
    assert cnt.to_numpy().sum() == 60 and list(cnt.index) == FL.COMPARE_CLASSES == list(cnt.columns)
    assert pts.to_numpy().sum() == db.points.sum() - da.points.sum()
    for a in FL.COMPARE_CLASSES:                                                                 # row totals = A's classes
        assert cnt.loc[a].sum() == (FL.compare_class(da) == a).sum()
    br = FL.bridge(m)
    assert br.points.sum() == db.points.sum() - da.points.sum() and (br.points != 0).all()
    m2 = FL.pair(da, db.iloc[::-1].reset_index(drop=True))                                       # joined on the filename, not the row order
    assert FL.flip_matrix(m2)[0].equals(cnt)


def test_bootstrap_intervals_contain_the_difference_and_detect_a_clear_gain():
    da, db = _pair()
    t = CM.compare_table(da, db, n_boot=300).set_index("metric")
    s = t.loc["Accuracy score"]
    assert s.lo <= s.delta <= s.hi
    same = CM.compare_table(da, da, n_boot=100).set_index("metric").loc["Accuracy score"]
    assert same.delta == 0 and same.lo == same.hi == 0 and BS.verdict(same.delta, same.lo, same.hi).startswith("no clear difference")
    better = da.assign(points=10.0, answered=True, err_sigma=0.2, outcome="scored")
    g = CM.compare_table(da, better, n_boot=300).set_index("metric").loc["Accuracy score"]
    assert g.lo > 0 and BS.verdict(g.delta, g.lo, g.hi).startswith("B is better")
    lo, hi = BS.bootstrap_ci(da.points, 500)
    assert lo <= SC.accuracy(da.points) <= hi


def test_check_pair_refuses_different_frames_and_warns_on_gpu_and_drafts(synth):
    rows = synth["rows"].set_index("run_id")
    fa, fs = FX.frames(60, 0), FX.frames(20, 2)
    ra, rs = rows.loc[synth["final"]["run_id"]].to_dict(), rows.loc[synth["smoke"]["run_id"]].to_dict()
    ra["run_id"], rs["run_id"] = synth["final"]["run_id"], synth["smoke"]["run_id"]
    checks = {n: (s, d) for n, s, d in CM.check_pair(ra, rs, fa, fs)}
    assert checks["Same frames"][0] == "fail" and "different frame sets" in checks["Same frames"][1]
    rb = dict(ra, gpu="Other GPU", uncommitted_changes="yes")
    checks = {n: s for n, s, _ in CM.check_pair(ra, rb, fa, fa)}
    assert checks == {"Same frames": "ok", "Same dataset": "ok", "Same GPU": "warn", "Neither is a draft": "warn"}


def test_config_diff_lists_changed_settings_and_provenance():
    ra = {"git_commit": "a1", "gpu": "g", "uncommitted_changes": "no"}
    d = CM.config_diff(ra, dict(ra, git_commit="b2"), {"verify": {"early_exit_inliers": 40, "top_k": 10}}, {"verify": {"early_exit_inliers": 30, "top_k": 10}})
    assert d.to_dict("records") == [{"setting": "verify.early_exit_inliers", "A": "40", "B": "30"}, {"setting": "git commit", "A": "a1", "B": "b2"}]


def test_stage_times_from_run_log():
    log = ("[11:39:46] STAGES a.png total=5.371 cfog=0.656 coarse=1.616 decode=0.016 fine_frame=0.001 gate=3.563 verify=0.170 cands=1 fb=0 | c1=trt\n"
           "[11:39:52] a.png no_match 5.95s\n[11:39:53] STAGES b.png total=1.0 cands=0 hard=1\n")
    t = TM.stage_times_from_log(log).set_index("filename")
    assert t.loc["a.png", "t_coarse"] == pytest.approx(1.616 - 0.656) and t.loc["a.png", "t_verify"] == pytest.approx(0.171)
    assert t.loc["a.png", "t_gate"] == 3.563 and np.isnan(t.loc["b.png", "t_gate"])
    df, src = TM.with_stage_times(pd.DataFrame({"filename": ["a.png", "c.png"]}), log)
    assert src == "run.log" and np.isnan(df.set_index("filename").loc["c.png", "t_cfog"])


def test_stage_times_in_the_frame_table_come_from_the_trace():
    from bench.metrics import frames as F

    class Tr:
        stages = {"decode": 0.1, "coarse": 2.0, "cfog": 0.5, "fine_frame": 0.01, "verify": 1.0, "gate": 0.3, "total": 4.0}
    assert F.stage_times(Tr()) == {"t_decode": 0.1, "t_coarse": 1.5, "t_cfog": 0.5, "t_verify": 1.01, "t_gate": 0.3}
    assert F.stage_times(None) == {}


def test_gate_curve_funnel_and_altitude_bins():
    df = C.enrich(FX.frames(60, 0))
    df["order"] = np.arange(60)
    cur = G.gate_curve(df)
    assert cur.answered_share.iloc[0] == 0 and cur.score.iloc[0] == 0 and cur.answered_share.is_monotonic_increasing
    p = G.gate_points(df)
    assert p["now"][1] == pytest.approx(SC.accuracy(df.points)) and p["perfect"][1] >= p["now"][1]
    f = FN.funnel(df)
    assert f.frames.iloc[0] == 60 and (np.diff(f.frames.iloc[:4]) <= 0).all()                    # nested steps
    bins = AL.fine_bin_of(df.alt)
    assert set(np.asarray(bins)) <= {f"{a}–{b}" for a, b in AL.FINE_BINS}
    assert list(AL.band_labels([300, 1000])) == ["Below 300 m", "300–1000 m", "1000 m and above"]
    assert len(G.reliability(df)) <= 10 and len(G.signal_table(df)) == 2


def test_pareto_and_best_so_far():
    t = pd.DataFrame({"run_id": list("abcd"), "experiment": list("abcd"), "date": ["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04"],
                      "accuracy_score": [0.80, 0.85, 0.70, 0.90], "median_s": [4.0, 5.0, 3.0, 9.0]})
    assert RW.pareto(t, "median_s").all()                                                         # each is the best for its time
    t.loc[2, "median_s"] = 6.0                                                                  # c: slower and worse than a and b
    assert list(RW.pareto(t, "median_s")) == [True, True, False, True]
    b = RW.best_so_far(t)
    assert list(b.step) == [True, True, False, True] and b.beat.iloc[3] == "b" and b.best.iloc[2] == 0.85


def test_most_inliers_labels_name_their_denominator():
    """Bug 1: one definition per label. The run funnel is % of all frames, the trends table shows the row's column (% of the frames where
    verify tried the truth); the two labels differ and say so."""
    df = C.enrich(FX.frames(60, 0))
    assert FN.MOST_ALL != FN.MOST_SAW and "all frames" in FN.MOST_ALL and "verify tried the truth" in FN.MOST_SAW
    f = FN.funnel(df).set_index("stage")
    assert FN.MOST_ALL in f.index and f.loc[FN.MOST_ALL, "pct"] == pytest.approx(100 * FN.most_inliers_truth(df).mean())
    assert dict(FN.FUNNEL_COLS)["verify_max_is_truth_pct"] == FN.MOST_SAW
    v = FN.verify_numbers(df)
    saw = df.verify_saw_truth.astype(bool)
    assert v["max_truth_of_saw_pct"] == pytest.approx(100 * df.verify_max_is_truth[saw].astype(bool).mean())
    assert v["max_truth_of_all_pct"] == pytest.approx(f.loc[FN.MOST_ALL, "pct"])


@pytest.mark.skipif(not HAVE_DD6, reason="run dd6fc0's bundle is not on this machine")
def test_run_dd6fc0_slowest_frame_is_the_hard_timeout():
    df, _ = _dd6()
    log = (REPO / "outputs/runs" / DD6 / "run.log").read_text()
    t, src = TM.with_stage_times(df, log)
    first = t.nlargest(1, "seconds").iloc[0]
    assert src == "run.log" and first.filename.startswith("1a12572caa3b48") and np.isnan(first[TM.T_COLS].astype(float)).all()


def test_frame_candidates_show_the_stored_cfog_score():
    """Each candidate's stored CFOG score (NaN for older runs), as the frame page shows it."""
    import json as J

    from geoloc.geometry.crs import latlon_to_utm
    r = C.enrich(FX.frames(10, 0)).iloc[0].copy()
    e, n, _ = latlon_to_utm(r.lat_true, r.lon_true, epsg=32643)
    r["dino_candidates"] = J.dumps([{"rank": 1, "e": float(e), "n": float(n), "score": 0.2, "cfog": 0.61, "fused": 1.2},
                                     {"rank": 2, "e": float(e) + 900, "n": float(n), "score": 0.1, "cfog": None, "fused": -0.4}])
    r["cfog_order"] = J.dumps([1, 2])
    t = CA.candidates(r, 32643, float(r.sigma_m))
    assert t.cfog_score.iloc[0] == 0.61 and np.isnan(t.cfog_score.iloc[1])
    old = r.copy()
    old["dino_candidates"] = J.dumps([{"rank": 1, "e": float(e), "n": float(n), "score": 0.2}])
    assert np.isnan(CA.candidates(old, 32643, float(r.sigma_m)).cfog_score.iloc[0])


def test_what_if_reproduces_the_gate_and_the_extremes():
    df = C.enrich(FX.frames(60, 0))
    none = CU.what_if(df, 2.0)
    assert none["answered"] == 0 and none["score"] == 0 and none["wrong"] == 0
    allp = CU.what_if(df, -1.0)
    assert allp["answered"] == int(df.has_position.sum()) and allp["score"] == pytest.approx(SC.accuracy(df.points_if_answered.where(df.has_position, 0)))
    inl = CU.what_if(df, 2.0, min_inliers=100)
    assert inl["answered"] == int((df.has_position & (df.verify_max_inliers >= 100)).sum())
    assert allp["delta"] == pytest.approx(allp["score"] - SC.accuracy(df.points))


def test_error_offsets_coarse_bins_margin_flights_and_attitude():
    df = C.enrich(FX.frames(60, 0))
    t, s = PO.error_offsets(df, 32643, [300, 1000])
    assert len(t) == int((df.answered & df.has_position).sum())
    assert s["mean_n"] == pytest.approx(1.1, abs=0.1) and abs(s["mean_e"]) < 0.2          # the synthetic answers sit 1e-5 deg north
    assert set(s["bands"]) <= set(AL.band_labels([300, 1000])) and s["n_wrong"] == int((t.err_sigma > 8).sum())
    rb = FN.coarse_rank_bins(df)
    assert list(rb.bin) == FN.RANK_BINS and rb.frames.sum() == 60 and rb.set_index("bin").frames["not found"] == int(df.dino_truth_rank.isna().sum())
    assert FN.coarse_margin(df).iloc[0] == pytest.approx(0.001)
    meta = {f: {"yaw": "100", "pitch": "352", "roll": "6"} for f in df.filename}
    at = FT.attitude(df, meta)
    assert at.tilt.iloc[0] == pytest.approx(np.degrees(np.arccos(np.cos(np.radians(-8)) * np.cos(np.radians(6)))), abs=1e-6)
    assert at.tilt_bin.iloc[0] == "5–10°" and at.sector.iloc[0] == "E"
    assert len(FT.attitude(df, {})) == 0


# ------------------------------------------------------------------------------------------------- moved out of the pages

def test_cutoff_is_where_expected_points_cross_zero():
    """The gate histogram's cut-off is computed from E, not the lowest answered confidence."""
    c = np.linspace(0.05, 0.99, 200)
    df = pd.DataFrame({"confidence": c, "E": 30 * c - 20})                         # all within-8-sigma mass at +10: E = 0 at c = 2/3
    cut, agree = CU.gate_cutoff(df)
    assert cut == pytest.approx(2 / 3, abs=0.005) and agree == 1.0 and CU.CONF_FLOOR == pytest.approx(2 / 3)
    noisy = df.assign(E=df.E + np.where(np.arange(200) % 17 == 0, 3.0, 0.0))
    assert abs(CU.gate_cutoff(noisy)[0] - 2 / 3) < 0.05 and CU.gate_cutoff(noisy)[1] < 1
    assert np.isnan(CU.gate_cutoff(df.assign(E=np.nan))[0]) and np.isnan(CU.gate_cutoff(df.drop(columns="E"))[0])


def test_slowest_frames_mark_the_ones_without_a_stage_breakdown():
    df = FX.frames(30, 0)
    df.loc[5, TM.T_COLS] = np.nan
    df.loc[5, "seconds"] = 29.1
    s = TM.slowest(df, 10)
    assert len(s) == 10 and s.seconds.is_monotonic_decreasing and s.set_index("filename").no_breakdown.to_dict()["f005.png"]
    assert int(s.no_breakdown.sum()) == 1 and s.set_index("filename").other["f005.png"] == 0
    full = s[~s.no_breakdown]
    assert np.allclose(full[TM.T_COLS].sum(axis=1) + full.other, full.seconds)      # stages + other = the frame's time


def test_frame_lists_put_failures_first_and_break_ties_by_confidence():
    df = frames()
    lst = C.frame_list(df, C.FAIL, "Points lost")
    assert (lst.lost > 0).all() and len(lst) == (df.lost > 0).sum() and lst.lost.is_monotonic_decreasing
    for _, g in lst.groupby("lost", sort=False):
        assert g.confidence.is_monotonic_decreasing
    assert len(C.frame_list(df, "all")) == 60 and set(C.frame_list(df, "coarse_miss").cause) == {"coarse_miss"}
    assert list(C.frame_list(df, "all", "Flight order").filename) == list(df.filename)
    f = C.failures(df)
    first = C.next_failure(df, -1)
    assert first.filename == f.iloc[0].filename                                     # the worst failure
    last = int(df.order.max())
    assert C.next_failure(df, last).filename == f.iloc[0].filename                 # past the end: back to the worst
    later = C.next_failure(df, 30)
    assert later.order > 30 and later.lost == f[f.order > 30].lost.max()
    assert C.next_failure(df.assign(lost=0.0), 0) is None


def test_lost_step_and_outcome_shares():
    df = frames()
    steps = {c: C.lost_step(df[df.cause == c].iloc[0]) for c in set(df.cause)}
    assert steps["coarse_miss"] == 1 and steps["cfog_lost"] == 2 and steps["verify_wrong"] == 3 and steps["declined_good"] == 4
    assert steps["over_time"] == 5 and steps.get("right") is None
    t, pct = C.outcome_shares(df.assign(_b=AL.fine_bin_of(df.alt)), "_b")
    assert int(t.to_numpy().sum()) == 60 and np.allclose(pct.sum(axis=1), 100)


def test_run_summary_matches_the_frames():
    df = frames()
    m = SM.run_summary(df)
    assert m["n"] == 60 and m["acc"] == pytest.approx(SC.accuracy(df.points)) and m["points"] == df.points.sum()
    assert m["n_ans"] + m["declined"] == 60 and m["wrong"] == int((df.outcome == "wrong").sum())
    assert m["perfect"] >= m["acc"] and m["gate_away"] == pytest.approx(m["perfect"] - m["acc"])
    assert m["declined_good"] == int((df.cause == "declined_good").sum()) and m["over_30"] == int((df.seconds > 30).sum())
    assert m["declined_good_points"] == df.loc[df.outcome == "declined_good", "points_if_answered"].sum()


def test_gate_helpers():
    assert G.p_earns(json.dumps([0.6, 0.2, 0.1, 0.05, 0.05])) == pytest.approx(0.9) and G.p_earns(None) is None and G.p_earns("x") is None
    assert G.auc([0.1, 0.9], [False, True]) == 1.0 and np.isnan(G.auc([0.1, 0.9], [True, True]))
    df = frames()
    sig = G.signals_of_frame(df.iloc[0], df)
    assert list(sig.signal) == ["inliers", "margin"] and (sig.p10 <= sig.p90).all() and sig.pct.between(0, 100).all()
    rel = G.reliability(df)
    assert rel.frames.sum() == int((np.isfinite(df.confidence) & df.has_position).sum())


def test_rows_helpers(synth):
    rows = synth["rows"]
    a = rows[rows.run_id == synth["final"]["run_id"]].iloc[0].to_dict()
    assert RW.default_b(rows, a)["run_id"] == synth["better"]["run_id"]             # the newest other run on A's frames, not the smoke run
    assert RW.default_b(rows, rows[rows.run_id == synth["smoke"]["run_id"]].iloc[0].to_dict()) is None
    assert RW.default_baseline(rows)["run_id"] == synth["final"]["run_id"]
    d = dict(zip(rows.run_id, RW.delta_vs_base(rows, a)))
    assert d[a["run_id"]] == "baseline" and d[synth["smoke"]["run_id"]] == "—" and d[synth["better"]["run_id"]].startswith(("+", "-"))
    sc, an = RW.band_scores(rows, ["low", "mid", "high"])
    assert list(sc.columns) == ["low", "mid", "high"] and sc.loc["better"].tolist() == [0.8, 0.7, 0.5]


def test_band_compare_and_flipped():
    da, db = frames(), frames(60, 1, shift=0.3)
    bt = CM.band_compare(da, db, [300, 1000])
    assert bt.frames.sum() == 60 and np.allclose(bt.delta.dropna(), (bt.score_b - bt.score_a).dropna())
    m = FL.pair(da, db)
    f = FL.flipped(m)
    assert (f.cls_a != f.cls_b).all() and f.delta.is_monotonic_increasing and FL.flipped(m, False).delta.is_monotonic_decreasing


def test_candidates_chosen_replay_ranks_and_crop_span():
    r = frames(10).iloc[0].copy()
    t = CA.candidates(r, 32643, float(r.sigma_m))
    assert len(t) == 50 and list(t.cfog_rank.head(3)) == [1, 2, 3] and t.dist_m.ge(0).all()
    assert CA.chosen_rank(r) == 1 and t.tags.iloc[0] == "truth · chosen"           # verify_best 0 -> its first check, rank 1
    assert CA.replay_ranks(r.copy(), t) == (1, 1)
    r2 = r.copy()
    r2["verify_best"] = np.nan
    assert CA.chosen_rank(r2) is None and CA.replay_ranks(r2, t)[0] == int(r2.verify_max_rank)
    far = float(t.head(10).dist_m.max()) * 1.15
    assert CA.crop_span(t.head(10), None, 5000.0, True) == pytest.approx(min(max(far, 400.0, 5000 * 1.05), 5000 * 2.2))
    assert CA.crop_span(t.head(1).assign(dist_m=10.0), None, 5000.0, False) == 400.0             # at least 400 m
    assert CA.crop_span(t.head(0), None, 5000.0, False) == 1500.0 and CA.crop_span(t.head(10), 1e6, 5000.0, False) == 5000 * 2.2


def test_altitude_sigma_helpers_follow_the_official_rule():
    a, s = AL.sigma_curve([150.0, 2000.0], [200.0, 200.0], n=5)
    assert np.allclose(s, SC.sigma_m(a, np.full(5, 200.0))) and np.allclose(AL.sigma_at_gsd(AL.gsd(a, 200.0)), s)
    assert AL.band_labels([300, 1000]) == ["Below 300 m", "300–1000 m", "1000 m and above"]
    assert list(AL.band_of([100, 300, 999, 1000], [300, 1000])) == ["Below 300 m", "300–1000 m", "300–1000 m", "1000 m and above"]


def test_positions_and_map_epsg():
    df = frames(10)
    assert PO.map_epsg({"epsg": 32644}, df) == 32644 and PO.map_epsg(None, df) == 32643 and PO.utm_epsg(-10.0, 73.0) == 32743
    u = PO.utm_positions(df.assign(lat=np.nan), 32643)
    assert u.oe.isna().all() and u.te.notna().all()


def test_verify_numbers_and_truth_vs_wrong():
    df = frames()
    v = FN.verify_numbers(df)
    assert v["coarse_top1_pct"] == pytest.approx(100 * (df.dino_truth_rank == 1).mean()) and v["early_exit_pct"] == pytest.approx(50.0)
    tw = FN.truth_vs_wrong(df)
    assert tw == {"n": 60, "above": 0, "no_wrong": 0}


@pytest.mark.skipif(not HAVE_DD6, reason="run dd6fc0's bundle is not on this machine")
def test_run_dd6fc0_funnel_causes_and_candidates_tried_agree_with_its_row():
    """98.9 % and 1.93 are the row's numbers over the 461 frames where verify tried the truth; 91.2 % and 2.49 are over all 500 frames."""
    df, row = _dd6()
    v = FN.verify_numbers(df)
    assert v["n_saw"] == 461 and round(v["max_truth_of_saw_pct"], 2) == row.verify_max_is_truth_pct == 98.92
    assert round(v["tried_saw_mean"], 2) == row.verify_candidates_tried_mean == 1.93 and round(v["tried_all_mean"], 2) == 2.49
    assert round(v["max_truth_of_all_pct"], 1) == 91.2
    f = FN.funnel(df).set_index("stage").pct
    assert round(f["Truth in coarse top 50"], 2) == row.coarse_top50_pct and round(f["Truth in CFOG top 10 (the list verify gets)"], 2) == row.cfog_top10_pct
    assert round(f["Answered"], 2) == row.answered_pct and round(f["Within 1σ (+10)"], 2) == row.within_1sigma_pct
    bc = C.by_cause(df).set_index("cause").frames
    assert bc["declined_good"] == row.declined_would_score and int(bc.get("wrong", 0)) == row.wrong_answers
    assert C.check_totals(df)[0] == 10 * row.frames - row.total_points
    m = SM.run_summary(df)
    assert m["acc"] == pytest.approx(row.accuracy_score) and m["declined_good"] == row.declined_would_score and m["wrong"] == row.wrong_answers


# ------------------------------------------------------------------------------------------------- review of 6793319

def _run(run_id):
    df = C.enrich(pd.read_parquet(REPO / "outputs/runs" / run_id / "per_image.parquet"))
    df["order"] = np.arange(len(df))
    return df, pd.read_csv(REPO / "results/runs" / f"{run_id}.csv").iloc[0]


def test_flights_use_a_capture_time_from_any_source():
    """Item 1: a time column, a timestamp in the file name or EXIF puts the frames in capture order, whatever metadata.csv's order."""
    df = frames(30)
    perm = np.random.default_rng(1).permutation(30)                                 # capture order differs from run order
    t0 = pd.Timestamp("2024-05-01 10:00:00")
    times = {f: t0 + pd.Timedelta(seconds=2 * int(k) + (600 if k >= 20 else 0)) for f, k in zip(df.filename, perm)}   # a 10-min pause
    df["lat_true"], df["lon_true"] = 19.1 + perm * 1e-4, 73.0                          # 11 m apart along the flight: no 3 km jump
    meta = {f: {"yaw": "0", "timestamp": str(times[f])} for f in df.filename}
    t, src = FT.capture_times(df, meta)
    assert "timestamp" in src and t.notna().all()
    fl = FT.flights(df, 32643, t, src)
    assert fl["by"] == "time" and fl["flight"].nunique() == 2 and set(fl["flight"].value_counts()) == {20, 10}
    order = df.loc[pd.DataFrame({"f": fl["flight"], "s": fl["step"]}).sort_values(["f", "s"]).index].filename
    assert [times[f] for f in order] == sorted(times.values())                        # flight then step = capture order
    named = df.assign(filename=[f"DJI_{(t0 + pd.Timedelta(seconds=int(k))):%Y%m%d%H%M%S}_{i:04d}.png" for i, k in enumerate(perm)])
    t2, src2 = FT.capture_times(named, {})
    assert "file names" in src2 and (t2 == pd.Series([t0 + pd.Timedelta(seconds=int(k)) for k in perm], index=df.index)).all()
    t3, src3 = FT.capture_times(df, {}, {f: f"{times[f]:%Y:%m:%d %H:%M:%S}" for f in df.filename})
    assert "EXIF" in src3 and (t3 == pd.Series([times[f] for f in df.filename], index=df.index)).all()
    none, why = FT.capture_times(df, {f: {"yaw": "0"} for f in df.filename})
    assert none is None and "no capture time" in why
    same = {f: {"timestamp": "2024-05-01 10:00:00"} for f in df.filename}           # one time for every frame is no order
    assert FT.capture_times(df, same)[0] is None


def test_flights_without_a_time_group_by_place_and_hide_short_groups():
    """Item 1: no time: groups of nearby frames along a nearest-neighbour path; a median group under 10 frames hides the chart."""
    lat0, lon0 = 19.1, 73.0
    line = pd.DataFrame({"filename": [f"a{i:02d}.png" for i in range(25)], "lat_true": lat0 + np.arange(25) * 9e-4,   # 25 frames 100 m apart
                         "lon_true": lon0, "lat": np.nan, "lon": np.nan})
    far = pd.DataFrame({"filename": [f"b{i:02d}.png" for i in range(12)], "lat_true": lat0 + 0.2, "lon_true": lon0 + np.arange(12) * 1e-3,
                        "lat": np.nan, "lon": np.nan})
    df = pd.concat([line, far]).sample(frac=1, random_state=0).reset_index(drop=True)   # shuffled: metadata order means nothing
    fl = FT.flights(df, 32643)
    assert fl["by"] == "space" and "place, not time" in fl["how"] and FT.too_short(fl) is None
    assert fl["flight"].value_counts().to_dict() == {0: 25, 1: 12}                      # 0 = the largest group
    path = df.loc[fl["step"][fl["flight"] == 0].sort_values().index].filename.tolist()
    assert path in (sorted(line.filename), sorted(line.filename)[::-1])                 # the path walks the line end to end
    pairs = pd.DataFrame({"filename": [f"p{i}.png" for i in range(40)], "lat_true": lat0 + (np.arange(40) // 2) * 0.05,
                          "lon_true": lon0 + (np.arange(40) % 2) * 1e-4, "lat": np.nan, "lon": np.nan})
    short = FT.flights(pairs, 32643)
    why = FT.too_short(short)
    assert short["flight"].nunique() == 20 and why.startswith("not drawn") and "median of 2 frame(s)" in why


def test_what_if_starts_at_the_gate_and_the_inliers_rule_only_adds():
    """Item 2: no argument = the gate's actual decisions (Δ = 0, the same answered count); a cut-off replaces them; inliers only add."""
    df = frames()
    df.loc[df.index[:6], "confidence"] = 0.95                                          # confident frames the gate declined: no threshold
    w = CU.what_if(df)                                                                  # reproduces this gate
    assert w["delta"] == 0 and w["answered"] == int(df.answered.sum()) and w["score"] == SC.accuracy(df.points)
    assert (w["answers"] == df.answered.to_numpy()).all()
    for base in (None, 0.9, 2.0):
        for n in (0, 100, 130, 10**6):
            a, b = CU.what_if(df, base), CU.what_if(df, base, n)
            assert (b["answers"] >= a["answers"]).all() and b["answered"] >= a["answered"]          # never removes an answer
    assert CU.what_if(df, None, 10**6)["answers"].tolist() == w["answers"].tolist()
    pos = df.has_position.to_numpy()
    assert CU.what_if(df, None, 0)["answered"] == int(pos.sum())                         # N = 0 answers every frame with a position


@pytest.mark.parametrize("run_id", [DD6, HIGH])
def test_what_if_at_its_defaults_equals_the_run_row(run_id):
    """Item 2 on the real runs: the what-if's starting rule gives the row's score, answered count and wrong answers (Δ = 0)."""
    if not (REPO / "outputs/runs" / run_id / "per_image.parquet").is_file():
        pytest.skip(f"run {run_id[-6:]}'s bundle is not on this machine")
    df, row = _run(run_id)
    w = CU.what_if(df)
    assert w["delta"] == 0 and w["score"] == pytest.approx(row.accuracy_score)
    assert w["answered"] == round(row.answered_pct * row.frames / 100) and w["wrong"] == row.wrong_answers
    cut, _ = CU.gate_cutoff(df)
    if run_id == HIGH:
        assert round(cut, 3) == 0.678


def test_baseline_is_the_datasets_latest_final_else_its_best_run(synth):
    """Item 3."""
    rows = synth["rows"]
    b, note = RW.baseline_for(rows, "synthetic", "all")
    assert b["run_id"] == synth["final"]["run_id"] and note == ""
    other = rows.assign(dataset=np.where(rows.experiment == "final", "synthetic", "other_ds"))
    b2, note2 = RW.baseline_for(other, "other_ds", "all")
    pool = RW.filter_rows(other, "other_ds", "all", drafts=True)
    assert b2["run_id"] == pool.sort_values("accuracy_score").iloc[-1].run_id and "no `final` run on other_ds" in note2 and "best run" in note2
    assert RW.baseline_for(rows, "nowhere", "all") == (None, "no full run on nowhere / all")


def test_offsets_per_band_patch_and_heading():
    """Item 6: mean and spread per group; a constant offset reads the same in every group, one that grows with altitude does not."""
    df = frames()
    t, s = PO.error_offsets(df, 32643, [300, 1000])
    ok = t.err_sigma <= 8
    b = PO.offset_breakdown(t, {"altitude band": t.band, "heading sector": pd.Series(np.where(np.arange(len(t)) % 2, "N", "S"), index=t.index)})
    assert set(b.by) == {"altitude band", "heading sector"}
    for by, g in b.groupby("by"):
        assert g.frames.sum() == int(ok.sum())                                          # every answer within 8 sigma counted once
    whole = (b.frames * b.mean_n)[b.by == "altitude band"].sum() / b.frames[b.by == "altitude band"].sum()
    assert whole == pytest.approx(s["mean_n"]) and (b.mean_n.round(1) == round(s["mean_n"], 1)).all()   # constant: same everywhere
    grow = t.assign(de=t.de + np.where(t.band == "1000 m and above", 30.0, 0.0))
    g = PO.offset_breakdown(grow, {"altitude band": grow.band}).set_index("group")
    assert g.mean_e["1000 m and above"] == pytest.approx(30 + t.de[ok & (t.band == "1000 m and above")].mean())
    assert PO.offset_breakdown(t.iloc[:0], {"altitude band": t.band.iloc[:0]}).empty
    scenes = [("patch_a", (0.0, 0.0, 10.0, 10.0)), ("patch_b", (5.0, 5.0, 20.0, 20.0))]       # a wins where both have data
    assert list(PO.patch_of([1, 7, 15, 30], [1, 7, 15, 30], scenes)) == ["patch_a", "patch_a", "patch_b", "outside"]


def test_no_position_frames_by_why():
    """Item 7: why a frame had no position: hard timeout, the serve error (numbers out), no coarse candidate."""
    df = frames(20)
    df["has_position"] = False
    df["error"] = ""
    df["hard_deadline"] = False
    df["n_dino"] = 50
    df.loc[0, "hard_deadline"] = True
    df.loc[1:3, "error"] = ["ValueError: sequence length 9414 is outside (294, 9030); rebuild", "ValueError: sequence length 15134 is outside (294, 9030); x",
                            "HardTimeout: "]
    df.loc[4:5, "n_dino"] = 0
    t = G.no_position(df).set_index("why").frames
    assert t["hard timeout (30 s)"] == 2 and t["error: ValueError: sequence length N is outside (N, N)"] == 2
    assert t["no coarse candidate"] == 2 and t["other"] == 14 and G.no_position(frames(10).assign(has_position=True)).empty


@pytest.mark.skipif(not HAVE_HIGH, reason="run 253766's bundle is not on this machine")
def test_run_253766_has_14_frames_without_a_position_and_answer_all_reaches_97_2():
    df, _ = _run(HIGH)
    t = G.no_position(df)
    assert int(t.frames.sum()) == 14 and round(100 * G.gate_points(df)["all"][0], 1) == 97.2


def test_gate_signals_missing_or_empty_are_the_same():
    """Item 5: columns without a value are no signals: the pages show their message instead of an empty table."""
    df = frames()
    assert G.signal_columns(df) == ["sig_inliers", "sig_margin"] and len(G.signal_table(df)) == 2
    empty = df.assign(sig_inliers=np.nan, sig_margin=np.nan)
    assert G.signal_columns(empty) == [] and G.signal_table(empty).empty and G.signals_of_frame(empty.iloc[0], empty).empty
    half = df.assign(sig_margin=np.nan)
    assert list(G.signal_table(half).signal) == ["sig_inliers"]
