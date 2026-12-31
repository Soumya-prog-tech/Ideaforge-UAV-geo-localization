"""Synthetic bench runs for the bench ui tests: a results row and a bundle (per_image.parquet, config.yaml, run.log) with every column the
app reads. Seeded; no GPU, no data, no network."""

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from bench.metrics import score as B
from bench.metrics.columns import NAMES


def frames(n: int = 60, seed: int = 0, shift: float = 0.0) -> pd.DataFrame:
    """A per_image table with a mix of every cause; `shift` makes a second run on the same frames differ (some frames flip)."""
    rng = np.random.default_rng(seed)
    names = [f"f{i:03d}.png" for i in range(n)]
    alt = np.linspace(110, 2400, n)
    f_px = np.full(n, 200.0)
    sigma = B.sigma_m(alt, f_px)
    base = np.random.default_rng(0)                                # the frames' truth and difficulty: the same in every run
    lat = 19.1 + base.uniform(0, 0.05, n)
    lon = 73.0 + base.uniform(0, 0.05, n)
    kind = np.arange(n) % 10                                       # 0-4 right, 5 imprecise, 6 declined good, 7 coarse miss, 8 cfog, 9 verify
    if shift:
        flip = rng.random(n) < shift
        kind = np.where(flip, rng.integers(0, 10, n), kind)
    err_sigma = np.select([kind <= 4, kind == 5, kind == 6], [0.4, 1.5, 2.5], default=40.0)
    if n > 3:
        err_sigma[3] = 12.0                                        # one wrong answer
    answered = (kind <= 5) | (np.arange(n) == 3)
    has_pos = kind != 7
    err_m = np.where(has_pos, err_sigma * sigma, np.nan)
    s = B.score(err_m, sigma, answered)
    s_all = B.score(err_m, sigma, has_pos)
    dino = np.where(kind == 7, np.nan, np.where(kind == 8, 30.0, 1.0))
    cfog = np.where(kind == 7, np.nan, np.where(kind == 8, 20.0, 1.0))
    max_truth = (kind != 9) & (kind != 7) & (kind != 8)
    conf = np.clip(np.where(answered, 0.8, 0.2) + rng.normal(0, 0.1, n), 0.01, 0.99)
    secs = 3 + alt / 400 + rng.random(n)
    secs[n - 1] = 31.0                                             # one frame over the 30 s limit
    e0, n0 = 298000.0, 2115000.0
    dino_c = [json.dumps([{"rank": k, "e": e0 + 100 * k, "n": n0 + 50 * k, "score": 0.1 - 0.001 * k} for k in range(1, 51)]) for _ in range(n)]
    order = json.dumps(list(range(1, 51)))
    checks = json.dumps([{"rank": 1, "e": e0 + 100, "n": n0 + 50, "inliers": 120, "verified": True}, {"rank": 2, "e": e0, "n": n0, "inliers": 9,
                                                                                                         "verified": False}])
    df = pd.DataFrame({
        "filename": names, "alt": alt, "f_px": f_px, "sigma_m": sigma, "lat_true": lat, "lon_true": lon,
        "status": np.where(answered, "match", "no_match"), "lat": np.where(has_pos, lat + 1e-5, np.nan), "lon": np.where(has_pos, lon, np.nan),
        "confidence": conf, "reason": "", "error": "", "seconds": secs, "soft_deadline": False, "hard_deadline": False, "cell_m": 8.0,
        "E": np.where(answered, 5.0, -3.0), "P": json.dumps([0.6, 0.2, 0.1, 0.05, 0.05]), "early_exit": kind <= 4, "cfog_order_ok": True,
        "dino_candidates": dino_c, "cfog_order": order, "verify_checks": checks, "verify_best": np.where(answered, 0.0, np.nan),
        "result_lat": lat, "result_lon": lon, "result_confidence": conf, "n_dino": 50, "dino_truth_rank": dino, "cfog_truth_rank": cfog,
        "candidates_tried": 2, "verify_saw_truth": max_truth, "verify_truth_rank": 1.0, "verify_truth_inliers": 120.0,
        "verify_best_wrong_inliers": 9.0, "verify_max_inliers": np.where(max_truth, 120.0, 30.0),
        "verify_max_is_truth": [bool(v) for v in max_truth], "verify_max_rank": 1.0,
        "has_position": has_pos, "answered": answered, "err_m": err_m, "err_sigma": s.err_sigma.to_numpy(), "band": s.band.to_numpy(),
        "points": s.points.to_numpy(float), "points_if_answered": s_all.points.to_numpy(float),
        "sig_inliers": np.where(has_pos, rng.normal(100, 20, n), np.nan), "sig_margin": np.where(has_pos, rng.normal(50, 10, n), np.nan),
        "t_decode": 0.02, "t_coarse": 1.5, "t_cfog": 0.4, "t_verify": 0.8, "t_gate": 0.3,
    })
    return df


def write_run(runs_dir: Path, out_root: Path, run_id: str, df: pd.DataFrame, *, experiment: str, owner: str = "Ann Lee", smoke: str = "no",
              frames_set: str = "all", dataset: str = "synthetic", date: str = "2026-11-20T10:00", gpu: str = "GPU X", cfg: dict | None = None,
              dirty: str = "no") -> dict:
    pts = df.points.to_numpy(float)
    n = len(df)
    row = {c: "" for c in NAMES}
    row.update(run_id=run_id, experiment=experiment, owner=owner, date=date, git_commit="abc1234", uncommitted_changes=dirty, config_hash="h",
               dataset=dataset, frames_set=frames_set, frames=n, gpu=gpu, smoke=smoke, accuracy_score=round(max(pts.sum(), 0) / (10 * n), 4),
               final_score_60=0, total_points=pts.sum(), score_if_all_answered=0.5, score_perfect_rejection=0.9, answered_pct=100 * df.answered.mean(),
               declined=int((~df.answered).sum()), wrong_answers=int(((df.err_sigma > 8) & df.answered).sum()), within_1sigma_pct=50.0,
               sigma_1_to_2_pct=5, sigma_2_to_4_pct=0, sigma_4_to_8_pct=0, score_low=0.8, answered_low_pct=80, score_mid=0.7, answered_mid_pct=70,
               score_high=0.5, answered_high_pct=60, coarse_top1_pct=80, coarse_top10_pct=85, coarse_top50_pct=90, cfog_top1_pct=80, cfog_top10_pct=88,
               verify_max_is_truth_pct=85, gate_auc=0.9, declined_would_score=3, median_s=float(df.seconds.median()), p90_s=8, max_s=float(df.seconds.max()),
               over_30s=1, total_s=float(df.seconds.sum()), peak_gpu_mem_mb=3000)
    runs_dir.mkdir(parents=True, exist_ok=True)
    with open(runs_dir / f"{run_id}.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(NAMES)
        w.writerow([row[c] for c in NAMES])
    d = out_root / run_id
    d.mkdir(parents=True, exist_ok=True)
    df.to_parquet(d / "per_image.parquet", index=False)
    (d / "config.yaml").write_text(yaml.safe_dump(cfg or {"verify": {"top_k": 10, "early_exit_inliers": 40}, "prior": {"radius_m": 5000}}))
    (d / "run.log").write_text("".join(f"[00:00:00] STAGES {fn} total=4.0 cfog=0.4 coarse=1.9 decode=0.02 gate=0.3 verify=0.8 cands=2 | c1=x\n"
                                       for fn in df.filename))
    return row


def make_runs(tmp: Path) -> dict:
    """Four runs: final (baseline), better (same frames, some flipped), a smoke run of 20 frames, and an older final (final~1)."""
    runs, out = tmp / "results_runs", tmp / "outputs_runs"
    a = write_run(runs, out, "20261120-1000-ann_lee-final-aaa111", frames(60, 0), experiment="final", date="2026-11-20T10:00")
    b = write_run(runs, out, "20261121-1000-bo_chen-better-bbb222", frames(60, 1, shift=0.3), experiment="better", owner="Bo Chen",
                  date="2026-11-21T10:00", cfg={"verify": {"top_k": 10, "early_exit_inliers": 30}, "prior": {"radius_m": 5000}})
    s = write_run(runs, out, "20261122-1000-ann_lee-final-ccc333", frames(20, 2), experiment="final", smoke="yes", date="2026-11-22T10:00")
    o = write_run(runs, out, "20261119-1000-ann_lee-final-aaa444", frames(60, 3), experiment="final", date="2026-11-19T10:00")
    return {"runs": runs, "out": out, "final": a, "better": b, "smoke": s, "old": o}
