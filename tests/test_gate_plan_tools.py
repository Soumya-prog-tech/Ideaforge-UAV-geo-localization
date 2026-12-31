"""scripts/pick_early_exit.py and scripts/compare_e2e_runs.py on synthetic folders."""

import csv
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import compare_e2e_runs as C  # noqa: E402


def bench(root, run, score, wrong, vt):
    d = root / run / "thermal_quick"
    d.mkdir(parents=True)
    (d / "metrics.json").write_text(json.dumps({"modules": {"core": {"headline": {"final_score_decide": score, "final_score_decide_comp": score + 0.2, "answer_rate": 0.9,
                                                                               "wrong_n": wrong, "n_no_match": 5}}}}))
    pd.DataFrame({"v_time_s": [vt, vt * 1.2, vt * 2], "v_n_checked": [3, 4, 5]}).to_parquet(d / "per_image.parquet")


def e2e(root, name, points, secs, ok=True):
    d = root / f"e2e_{name}"
    d.mkdir(parents=True)
    files = [f"f{i}.png" for i in range(len(points))]
    (d / "score.json").write_text(json.dumps({"final_score_60": 6 * sum(points) / (10 * len(points)), "total_points": sum(points), "overall": {"median_error_m": 3.0, "p90_error_m": 6.0},
                                              "per_image": [{"filename": f, "alt": 100.0, "sigma_m": 8.0, "error_m": 3.0 if p > 0 else 900.0, "points": p} for f, p in zip(files, points)]}))
    (d / "summary.json").write_text(json.dumps({"answered": len(files) if ok else 0, "ready_s": 30.0, "start_up_failed": not ok, "trt": {"fallback_lines": 0, "images_with_fallback": 0}}))
    with open(d / "results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename", "status", "lat", "lon", "confidence"])
        for fn in files:
            w.writerow([fn, "match" if ok else "no_match", 19.0, 73.0, 1.0] if ok else [fn, "no_match", "", "", ""])
    with open(d / "timing.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename", "seconds", "note"])
        for fn in files:
            w.writerow([fn, secs, ""])
    (d / "serve.stderr.log").write_text("".join(f"[t] STAGES {fn} total=1 rss=3000 gpu=900\n" for fn in files) if ok else "START-UP FAILED\n")


def test_compare_decision_and_invalid_run(tmp_path):
    e2e(tmp_path, "fp32", [10] * 19 + [-20], 3.0)
    e2e(tmp_path, "adaptive", [10] * 19 + [-20], 2.0)                    # same score, same wrong, faster -> adopt
    e2e(tmp_path, "slowbad", [10] * 17 + [-20, -20, -20], 4.0)
    e2e(tmp_path, "dead", [0] * 20, 0.0, ok=False)
    a = ["--dir", str(tmp_path), "--ref", "fp32", "--faster-than-ref", "--max-loss", "0.3"]
    assert C.main(a + ["--runs", "fp32", "adaptive", "--candidate", "adaptive"]) == 0
    assert C.main(a + ["--runs", "fp32", "slowbad", "--candidate", "slowbad"]) == 1
    assert C.main(a + ["--runs", "fp32", "dead", "--candidate", "dead"]) == 2          # an invalid run gives no decision
    S = C.stats(C.load(tmp_path / "e2e_slowbad"))
    assert S["wrong"] == 3 and S["rss_mb"] == 3000


def test_deadline_margin_reads_a_run_folder_and_proposes_without_changing_anything(tmp_path):
    import csv
    import importlib
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    D = importlib.import_module("deadline_margin")
    run = tmp_path / "run"
    run.mkdir()
    rows, log = [], []
    for i in range(10):
        fn = f"f{i}.png"
        hard = i == 9
        own = 1.5 if hard else 3.0 + i * 0.1
        rows.append((fn, own + 0.004 if not hard else 1.5 + 0.4, ""))
        log.append(f"[00:00:0{i}] {fn} {'no_match' if hard else 'match'} {own:.2f}s" + (" HARD TIMEOUT after 1.5 s" if hard else ""))
        log.append(f"[00:00:0{i}] STAGES {fn} total={own:.3f} gate=0.030 fine_frame=0.001 cands=2 hard={int(hard)} | c1=trt/10/1/0.20/a=n:1 c2=trt/5/0/0.30/a=n:1")
        log.append(f"[00:00:0{i}] MARGIN {fn} total={own:.3f} to_limit={30 - own:.3f} over_hard={max(0.0, own - 1.5) if hard else 0.0:.3f} write=0.0003" + (" alarm_lag=0.400" if hard else ""))
    with open(run / "timing.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename", "seconds", "note"])
        w.writerows(rows)
    (run / "serve.stderr.log").write_text("\n".join(log) + "\n")
    o = D.analyse([D.load(run)], target=29.5, lag_s=None, safety=0.25)
    assert o["images"] == 10 and o["hard_timeouts"]["n"] == 1 and o["hard_timeouts"]["alarm_lag_s"]["max"] == 0.4
    assert 0.003 < o["overhead_s"]["p50"] < 0.006                       # the harness saw 4 ms more than the server did
    assert o["candidate_s"]["max"] == 0.30 and o["proposal"]["lag_source"].startswith("largest candidate")        # one timeout is too few alarm_lag samples: the conservative bound
    assert o["proposal"]["HARD_S"] == round(29.5 - o["overhead_s"]["p99"] - 0.30 - 0.25, 2)
    assert o["proposal"]["current"] == {"SOFT_S": 29.0, "HARD_S": 29.0} and o["proposal"]["SOFT_S"] < o["proposal"]["HARD_S"] < 29.5
    assert "proposal" in D.render(o)
