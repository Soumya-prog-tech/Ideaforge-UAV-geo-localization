"""bench/: scoring at the band edges, the row schema and column order, run_id, experiments, the per-frame table, the serve loop wiring."""

import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from bench.core import experiment as X
from bench.metrics import frames as F
from bench.core import ids
from bench.metrics import row as R
from bench.metrics import score as B

ROOT = Path(__file__).resolve().parents[2]

SPEC_COLUMNS = """run_id, experiment, owner, date, git_commit, uncommitted_changes, config_hash, dataset, frames_set, frames, gpu, smoke,
accuracy_score, final_score_60, total_points, score_if_all_answered, score_perfect_rejection,
answered_pct, declined, points_per_answer, wrong_answers,
within_1sigma_pct, sigma_1_to_2_pct, sigma_2_to_4_pct, sigma_4_to_8_pct,
score_low, answered_low_pct, score_mid, answered_mid_pct, score_high, answered_high_pct,
coarse_truth_rank_median, coarse_top1_pct, coarse_top10_pct, coarse_top50_pct,
cfog_top1_pct, cfog_top10_pct,
verify_truth_inliers_median, verify_best_wrong_inliers_median, verify_max_inliers_median, verify_max_is_truth_pct, verify_max_rank_median, verify_candidates_tried_mean, early_exit_pct,
gate_auc, declined_would_score,
median_s, p90_s, max_s, over_30s, total_s, peak_gpu_mem_mb"""


# ---- scoring -----------------------------------------------------------------------------------------------------------------

def test_sigma_formula_and_the_altitude_floor():
    assert B.sigma_m(200.0, 200.0) == pytest.approx(np.hypot(8, 3 * 1.0))
    assert B.sigma_m(50.0, 200.0) == pytest.approx(B.sigma_m(100.0, 200.0))       # GSD = max(h, 100) / f
    assert B.focal_px(200.0, 202.0) == pytest.approx(201.0)


@pytest.mark.parametrize("k, points", [(0.0, 10), (1.0, 10), (1.0 + 1e-9, 6), (2.0, 6), (4.0, 3), (4.0 + 1e-9, 0), (8.0, 0), (8.0 + 1e-9, -20)])
def test_band_edges_take_the_better_band(k, points):
    s = B.score([k * 10.0], [10.0])
    assert s.points.iloc[0] == points


def test_no_match_scores_zero_and_accuracy_is_points_over_10n():
    s = B.score([5.0, 5.0, 500.0, np.nan], [10.0] * 4, answered=[True, False, True, False])
    assert s.points.tolist() == [10, 0, -20, 0] and s.band.tolist()[1] == "no_match"
    assert B.accuracy([10, 6, 3, 0]) == pytest.approx(19 / 40) and B.final_score_60([10, 10]) == pytest.approx(60)


def test_official_scoring_equals_the_serve_config():
    sig = yaml.safe_load((ROOT / "configs/serve/r3.yaml").read_text())["scoring"]["sigma"]
    for k, v in B.OFFICIAL["sigma"].items():
        assert sig[k] == v, k


# ---- row schema ----------------------------------------------------------------------------------------------------------------

def test_row_has_exactly_the_52_columns_in_order():
    want = [c.strip() for c in SPEC_COLUMNS.replace("\n", " ").split(",")]
    assert len(want) == 52 and R.NAMES == want
    assert all(doc and "\n" not in doc for _, doc in R.COLUMNS)


def test_every_column_is_documented_in_benchmark_md():
    text = (ROOT / "docs/BENCHMARK.md").read_text(encoding="utf-8")
    for c, doc in R.COLUMNS:
        assert f"| `{c}` | {doc} |" in text, c


def _table():
    """Three frames: answered within 1 sigma, declined with a position within 2 sigma, answered beyond 8 sigma."""
    base = {"alt": 200.0, "sigma_m": 10.0, "soft_deadline": False, "hard_deadline": False, "cfog_order": "[1, 2]", "early_exit": False,
            "confidence": 0.9, "seconds": 2.0}
    rows = [dict(base, answered=True, has_position=True, err_sigma=0.5, band="<=1s", points=10.0, points_if_answered=10.0,
                 dino_truth_rank=1.0, cfog_truth_rank=1.0, verify_saw_truth=True, verify_truth_inliers=80.0, verify_best_wrong_inliers=np.nan,
                 verify_max_inliers=80.0, verify_max_is_truth=True, verify_max_rank=1.0, candidates_tried=1, early_exit=True),
            dict(base, answered=False, has_position=True, err_sigma=1.5, band="no_match", points=0.0, points_if_answered=6.0, confidence=0.2,
                 dino_truth_rank=3.0, cfog_truth_rank=2.0, verify_saw_truth=True, verify_truth_inliers=20.0, verify_best_wrong_inliers=30.0,
                 verify_max_inliers=30.0, verify_max_is_truth=False, verify_max_rank=1.0, candidates_tried=3, alt=1200.0, seconds=31.0),
            dict(base, answered=True, has_position=True, err_sigma=20.0, band=">8s", points=-20.0, points_if_answered=-20.0, confidence=0.6,
                 dino_truth_rank=np.nan, cfog_truth_rank=np.nan, verify_saw_truth=False, verify_truth_inliers=np.nan,
                 verify_best_wrong_inliers=12.0, verify_max_inliers=12.0, verify_max_is_truth=False, verify_max_rank=1.0, candidates_tried=10,
                 alt=400.0, seconds=4.0)]
    return pd.DataFrame(rows)


def test_build_row_order_and_values():
    prov = {c: "x" for c in R.NAMES[:12]}
    row = R.build_row(prov, _table(), [300, 1000], 1234)
    assert list(row) == R.NAMES
    assert row["total_points"] == -10 and row["accuracy_score"] == 0.0                 # floored at 0
    assert row["score_if_all_answered"] == pytest.approx(0.0) and row["score_perfect_rejection"] == pytest.approx(round(16 / 30, 4))
    assert row["declined"] == 1 and row["wrong_answers"] == 1 and row["declined_would_score"] == 1
    assert row["within_1sigma_pct"] == pytest.approx(33.33) and row["answered_pct"] == pytest.approx(66.67)
    assert row["coarse_top1_pct"] == pytest.approx(33.33) and row["coarse_truth_rank_median"] == 2.0 and row["cfog_top10_pct"] == pytest.approx(66.67)
    assert row["verify_best_wrong_inliers_median"] == 30.0                              # frame 1 verified no wrong candidate: not a 0
    assert row["verify_truth_inliers_median"] == 50.0 and row["verify_max_is_truth_pct"] == 50.0 and row["verify_candidates_tried_mean"] == 2.0
    assert row["score_low"] == 1.0 and row["score_high"] == 0.0 and row["answered_high_pct"] == 0.0
    assert row["over_30s"] == 1 and row["max_s"] == 31.0 and row["peak_gpu_mem_mb"] == 1234
    assert row["gate_auc"] == 0.5                       # earns points: 0.9 and 0.2; does not: 0.6. One of the two pairs is ordered right
    assert R.auc([0.9, 0.7, 0.6], [True, True, False]) == 1.0


def test_auc_needs_both_classes():
    assert np.isnan(R.auc([0.1, 0.2], [True, True])) and R.auc([0.5, 0.5], [True, False]) == 0.5


def test_write_row_leaves_nan_empty(tmp_path):
    row = {c: float("nan") for c in R.NAMES}
    R.write_row(row, tmp_path / "r.csv")
    lines = (tmp_path / "r.csv").read_text().splitlines()
    assert lines[0] == ",".join(R.NAMES) and lines[1] == "," * 51


# ---- run_id --------------------------------------------------------------------------------------------------------------------

def test_run_id_format():
    rid = ids.make_run_id("Soumya Jhunjhunwala", "Final run!", when=0, suffix="00ab3f")
    assert ids.RUN_ID_RE.match(rid) and rid.endswith("-soumya_jhunjhunwala-final_run-00ab3f")
    assert re.fullmatch(r"\d{8}-\d{4}", rid[:13])
    assert ids.RUN_ID_RE.match(ids.make_run_id("x", "y"))                               # random suffix: 6 hex
    assert ids.slug("") == "unknown" and ids.slug("A-b c") == "a_b_c"


# ---- experiments ---------------------------------------------------------------------------------------------------------------

def test_final_experiment_has_exactly_the_fields_and_no_changes():
    exp = X.load_experiment(ROOT / "experiments/final.yaml")
    assert list(exp) == list(X.FIELDS) and exp["changes"] == {} and exp["dataset"] == "ideaforge_d1"
    cfg, applied = X.resolve_config(exp)
    assert applied == [] and cfg == yaml.safe_load((ROOT / "configs/serve/r3.yaml").read_text())


def test_experiment_fields_and_changes_are_checked(tmp_path):
    p = tmp_path / "e.yaml"
    p.write_text("name: a\nowner: b\ndataset: ideaforge_d1\nframes: dev\nchanges: {}\nnotes: x\n")
    with pytest.raises(X.ExperimentError, match="exactly the fields"):
        X.load_experiment(p)
    exp = {"name": "a", "owner": "b", "dataset": "ideaforge_d1", "frames": "dev", "changes": {"verify.early_exit_inliers": 30}}
    cfg, applied = X.resolve_config(exp)
    assert cfg["verify"]["early_exit_inliers"] == 30 and applied == [("verify.early_exit_inliers", 30)]
    for bad in ({"verify.early_exit_inlier": 30}, {"verify.early_exit_inliers": "thirty"}):
        with pytest.raises(X.ExperimentError):
            X.resolve_config({**exp, "changes": bad})


def test_dataset_file_and_frame_sets():
    ds = X.load_dataset("ideaforge_d1")
    assert ds["altitude_bands_m"] == [300, 1000] and ds["truth_candidate_sigma"] == 8
    assert {k: v["count"] for k, v in ds["frames"].items()} == {"dev": 377, "holdout": 123, "all": 500}
    if not (ds["metadata"].is_file() and ds["split_table"].is_file()):
        pytest.skip("ideaforge d1 data not on this machine")
    with pytest.raises(X.ExperimentError, match="confirm-holdout"):
        X.select_frames(ds, "holdout")
    _, dev = X.select_frames(ds, "dev")
    _, hold = X.select_frames(ds, "holdout", confirm_holdout=True)
    header, every = X.select_frames(ds, "all")
    assert "lat_gtruth" in header and len(dev) + len(hold) == len(every) == 500
    order = [r["filename"] for r in every]
    assert [r["filename"] for r in dev] == [f for f in order if f in {r["filename"] for r in dev}]   # metadata.csv order kept


# ---- per-frame table -----------------------------------------------------------------------------------------------------------

def test_truth_lists_find_the_highest_ranked_candidate_within_k_sigma():
    info = {"dino_candidates": [{"rank": 1, "e": 500.0, "n": 0.0}, {"rank": 2, "e": 50.0, "n": 0.0}, {"rank": 3, "e": 10.0, "n": 0.0}],
            "cfog_order": [3, 1, 2],
            "verify_checks": [{"rank": 1, "e": 10.0, "n": 0.0, "inliers": 25, "verified": True},
                              {"rank": 2, "e": 500.0, "n": 0.0, "inliers": 40, "verified": True}]}
    t = F.truth_lists(info, 0.0, 0.0, 80.0)
    assert t["dino_truth_rank"] == 2 and t["cfog_truth_rank"] == 1                    # rank 2 is the first DINOv2 one within 80 m
    assert t["verify_saw_truth"] and t["verify_truth_inliers"] == 25 and t["verify_best_wrong_inliers"] == 40
    assert t["verify_max_inliers"] == 40 and t["verify_max_is_truth"] is False and t["verify_max_rank"] == 2 and t["candidates_tried"] == 2
    empty = F.truth_lists({}, 0.0, 0.0, 80.0)
    assert np.isnan(empty["dino_truth_rank"]) and not empty["verify_saw_truth"] and np.isnan(empty["verify_best_wrong_inliers"])


META = {"filename": "a.png", "lat_sc": "19.1", "lon_sc": "73.1", "lat_gtruth": "19.1", "lon_gtruth": "73.1", "alt": "200", "yaw": "0",
        "pitch": "0", "roll": "0", "cam_fx": "200", "cam_fy": "200", "cam_cx": "160", "cam_cy": "128"}


def test_frame_table_keeps_the_position_of_a_declined_frame_and_scores_it_if_answered():
    from geoloc.geometry.crs import latlon_to_utm
    e, n, epsg = latlon_to_utm(19.1, 73.1)
    ans = SimpleNamespace(status="no_match", lat=19.1 + 10 / 111_000, lon=73.1, confidence=0.3, reason="E<0",
                          info={"epsg": int(epsg), "gate_confidence": 0.3, "dino_candidates": [{"rank": 1, "e": float(e), "n": float(n)}],
                                "cfog_order": [], "verify_checks": [], "early_exit": False})
    rows = [META, dict(META, filename="b.png")]
    df = F.frame_table(rows, {"a.png": {"ans": ans, "seconds": 3.0, "error": ""}, "b.png": {"seconds": 29.5, "error": "HardTimeout: "}},
                       {"a.png": ("no_match", np.nan, np.nan, np.nan), "b.png": ("no_match", np.nan, np.nan, np.nan)}, 8)
    a, b = df.iloc[0], df.iloc[1]
    assert not a.answered and a.has_position and a.points == 0 and a.points_if_answered == 6 and a.dino_truth_rank == 1
    assert not b.has_position and b.points_if_answered == 0 and b.hard_deadline and np.isnan(b.dino_truth_rank)


def test_signals_become_sig_columns_and_never_change_the_row():
    from bench.metrics import row as R
    from geoloc.geometry.crs import latlon_to_utm
    e, n, epsg = latlon_to_utm(19.1, 73.1)
    info = {"epsg": int(epsg), "gate_confidence": 0.9, "dino_candidates": [{"rank": 1, "e": float(e), "n": float(n), "score": 0.5}], "cfog_order": [],
            "verify_checks": [{"rank": 1, "e": float(e), "n": float(n), "inliers": 80, "verified": True}], "verify_best": 0, "early_exit": False}

    def table(signals):
        ans = SimpleNamespace(status="match", lat=19.1, lon=73.1, confidence=0.9, reason="", info={**info, **({"signals": signals} if signals else {})})
        return F.frame_table([META, dict(META, filename="b.png")], {"a.png": {"ans": ans, "seconds": 3.0, "error": ""}, "b.png": {"seconds": 1.0, "error": ""}},
                             {"a.png": ("match", 19.1, 73.1, 0.9), "b.png": ("no_match", np.nan, np.nan, np.nan)}, 8)
    plain, with_sig = table(None), table({"n_peaks": 10, "z_gap": 2.5})
    assert not [c for c in plain.columns if c.startswith("sig_")]
    assert with_sig.sig_n_peaks.iloc[0] == 10 and with_sig.sig_z_gap.iloc[0] == 2.5 and np.isnan(with_sig.sig_n_peaks.iloc[1])    # b never reached the gate
    prov = {c: "x" for c in R.NAMES[:12]}
    csv = lambda df: pd.DataFrame([R.build_row(prov, df, [300, 1000], 1)], columns=R.NAMES).to_csv(index=False)      # noqa: E731  (NaN != NaN as a dict value)
    assert csv(plain) == csv(with_sig)                                                  # the row, cell for cell
    info["dino_candidates"] = [dict(c, cfog=0.42, fused=1.3) for c in info["dino_candidates"]]        # stored CFOG scores (bench ui): same row
    with_cfog = table(None)
    assert csv(plain) == csv(with_cfog) and json.loads(with_cfog.dino_candidates.iloc[0])[0]["cfog"] == 0.42


# ---- serve wiring and the Locator's info ---------------------------------------------------------------------------------------

def test_serve_frames_runs_the_serve_loop_without_ground_truth(monkeypatch):
    from bench.core import runner
    from geoloc.serve import server
    seen = []

    def fake_startup(paths, log, cfg=None):
        assert cfg == {"x": 1}

        def answer(row, deadline):
            seen.append(row)
            if row["filename"] == "b.png":
                raise RuntimeError("bad image")
            return SimpleNamespace(status="match", lat=19.2, lon=73.2, confidence=0.9, reason="", info={})
        return answer
    monkeypatch.setattr(server, "startup", fake_startup)
    ds = {"models": "m", "preprocess": "p", "dataset": "d"}
    header = list(META)
    records, results = runner.serve_frames({"x": 1}, ds, header, [META, dict(META, filename="b.png")], lambda m: None)
    assert [r["filename"] for r in seen] == ["a.png", "b.png"] and not any(k.endswith("_gtruth") for k in seen[0])
    assert seen[0]["alt"] == "200"                                                       # the strings of metadata.csv, as served
    assert results["a.png"][0] == "match" and results["a.png"][1] == pytest.approx(19.2) and results["b.png"][0] == "no_match"
    assert "bad image" in records["b.png"]["error"] and records["a.png"]["seconds"] >= 0


def test_coarse_lists_rebuild_the_cfog_order_with_the_rerank_functions():
    from geoloc.coarse import cfog_rerank as C
    from geoloc.serve.locator import coarse_lists, verify_lists
    ccfg = {"cfog": {"enabled": True, "k": 4, "gsd_div": [2], "fuse_div": 2, "alpha": 2.0}, "nms": {"top_k": 2}}
    scores, s2 = [0.9, 0.8, 0.7, 0.6], [0.1, None, 0.9, 0.5]
    z = C.zscore(scores)
    pool = [{"rank_dino": i + 1, "e": float(i), "n": 0.0, "score": scores[i], "rotation_deg": 0.0, "z_dino": float(z[i]), "s_cfog_d2": s2[i]}
            for i in range(4)]
    fused = C.fuse(z, C.zscore([np.nan if v is None else v for v in s2]), 2.0)
    want = [int(i) + 1 for i in np.argsort(-fused, kind="stable")]
    res = SimpleNamespace(peaks=[{"rank_dino": r} for r in want[:2]], cfog_pool=pool)
    out = coarse_lists(res, ccfg)
    assert out["cfog_order"] == want and out["cfog_order_ok"] and [c["rank"] for c in out["dino_candidates"]] == [1, 2, 3, 4]
    cand = out["dino_candidates"]                                     # each candidate's CFOG score (None where CFOG gave none) and fused score
    assert [c["cfog"] for c in cand] == [0.1, None, 0.9, 0.5] and [c["fused"] for c in cand] == pytest.approx(list(fused))
    assert json.loads(json.dumps(cand)) == cand                       # valid JSON: no NaN
    plain =coarse_lists(SimpleNamespace(peaks=[{"e": 1.0, "n": 2.0, "score": 0.5}]), {"nms": {"top_k": 10}})
    assert plain["cfog_order"] == [] and plain["dino_candidates"] == [{"rank": 1, "e": 1.0, "n": 2.0, "score": 0.5}]
    assert coarse_lists(None, ccfg)["dino_candidates"] == []
    v = SimpleNamespace(checks=[SimpleNamespace(rank=1, e=1.0, n=2.0, n_inliers=12, verified=False),
                                SimpleNamespace(rank=2, e=3.0, n=4.0, n_inliers=45, verified=True)], best=1)
    lv = verify_lists(v)
    assert lv["candidates_tried"] == 2 and lv["verify_best"] == 1 and lv["verify_checks"][1] == {"rank": 2, "e": 3.0, "n": 4.0, "inliers": 45, "verified": True}
    assert json.dumps(lv) and lv["early_exit"] is False


def test_cli_reexecs_outside_the_serve_environment(monkeypatch):
    from bench import cli
    calls = {}
    monkeypatch.setattr(cli, "serve_env_ok", lambda want: (False, "no TensorRT"))
    monkeypatch.delenv("BENCH_REEXEC", raising=False)
    monkeypatch.setattr(cli, "reexec", lambda py, argv, why: calls.update(py=py, argv=argv, why=why) or (_ for _ in ()).throw(SystemExit(0)))
    monkeypatch.setenv("BENCH_PYTHON", "/x/python")
    with pytest.raises(SystemExit):
        cli.main(["run", "experiments/final.yaml", "--smoke"])
    assert calls == {"py": "/x/python", "argv": ["run", "experiments/final.yaml", "--smoke"], "why": "no TensorRT"}
    monkeypatch.setenv("BENCH_REEXEC", "1")
    with pytest.raises(SystemExit, match="cannot run the serve path either"):
        cli.main(["run", "experiments/final.yaml"])


def _prior_ds(tmp_path, rows, radius=5000.0):
    p = tmp_path / "metadata.csv"
    pd.DataFrame(rows, columns=["filename", "lat_sc", "lon_sc", "lat_gtruth", "lon_gtruth"]).to_csv(p, index=False)
    return {"name": "t", "metadata": p, "prior": {"radius_m": radius, "seed": 0}}


def test_check_prior_refuses_the_truth_as_search_centre_and_too_far_priors(tmp_path):
    X.check_prior({"name": "t", "metadata": tmp_path / "absent.csv"})                     # no prior block: nothing is checked
    X.check_prior(_prior_ds(tmp_path, [["a", 27.10, 71.47, 27.12, 71.47]]))               # 2.2 km: fine
    with pytest.raises(X.ExperimentError, match="= the truth"):
        X.check_prior(_prior_ds(tmp_path, [["a", 27.1, 71.47, 27.1, 71.47]]))
    with pytest.raises(X.ExperimentError, match="farther than 5000 m"):
        X.check_prior(_prior_ds(tmp_path, [["a", 27.00, 71.47, 27.10, 71.47]]))           # 11 km


def test_bench_config_writes_the_resolved_config_as_a_run_does(tmp_path, capsys):
    from bench import cli
    exp = tmp_path / "e.yaml"
    exp.write_text(yaml.safe_dump({"name": "e", "owner": "o", "dataset": "ideaforge_d1", "frames": "all",
                                   "changes": {"coarse.levels_m": [8, 16, 32, 64], "verify.gsd_mode": "floor",
                                               "map_prep.serve_overview_factors": [2, 4, 8, 16]}}))
    out = tmp_path / "cfg" / "config.yaml"
    assert cli.main(["config", str(exp), "--out", str(out)]) == 0
    cfg = yaml.safe_load(out.read_text())
    assert cfg["coarse"]["levels_m"] == [8, 16, 32, 64] and cfg["verify"]["gsd_mode"] == "floor"
    assert cfg["map_prep"]["serve_overview_factors"] == [2, 4, 8, 16]
    assert out.read_text() == X.config_text(X.resolve_config(X.load_experiment(exp))[0])
    assert "3 change(s)" in capsys.readouterr().out
