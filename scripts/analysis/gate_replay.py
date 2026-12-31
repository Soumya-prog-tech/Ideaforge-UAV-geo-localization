"""Offline gate replay on bench runs (read-only; the gate does not change any position).

    uv run python scripts/analysis/gate_replay.py --gate2 <gate2.joblib> --run main=<run id or folder> --run w8B=<run id or folder> [--out report.json]

Per run it scores two answer rules on the run's own candidate positions (per_image.parquet):
  main   the answers as logged (status == "match": E > 0 of the shipped gate).
  gate2  t8k's second gate, exactly as nano_t8k/code/geoloc/serve/locator.py applies it (origin/nano-t8k-best-hardened):
         X = the gate2 features of the frame (E = the base gate's expected score, every other feature = the logged signal `sig_<name>`),
         p2 = gate2.model.predict_proba(X)[:, 1]; threshold t = the t of the highest t_bands entry with lo <= AGL (else gate2["t"]);
         answer iff p2 >= t, then the two overrides of t8k's config.yaml `decide`:
           min_candidates_checked 1: no answer when sig_v_n_checked < 1;
           high_alt_min_conf {above_m: 2000, min_conf: 0.2}: no answer at AGL >= 2000 m when p_pos (the base gate's P(points > 0)) < 0.2.
         A frame with no position (no coarse candidate, no verified position) is never answered, as in the locator.
Points, wrong answers (> 8 sigma) and accuracy are the bench's own (bench.metrics.score); coarse / verify columns are bench.metrics.row.metrics.

--write-runs also writes every gate2 replay as a bench run, so that `bench ui` lists and compares it: outputs/runs/<run_id>/ (config.yaml = the
base run's, per_image.parquet = the base run's with status / answered / confidence / reason / band / points replaced by the gate2 rule's,
row.csv, run.log) and results/runs/<run_id>.csv. The experiment name is gate2_replay_<label>. NOT a real run: no frame is served again, positions, signals,
E, P and seconds are the base run's. Nothing is uploaded (no bench sync mark). `confidence` is gate2's p2.
"""

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from bench.core import experiment as X                                # noqa: E402
from bench.core import ids                                            # noqa: E402
from bench.metrics import row as R                                    # noqa: E402
from bench.metrics import score as B                                  # noqa: E402
from bench.metrics.row import metrics as bench_metrics               # noqa: E402
from geoloc.decide.decide import decide                               # noqa: E402

ALT_BANDS = [(0, 600), (600, 1000), (1000, 2000), (2000, 1e9)]
BAND_NAMES = ["0-600", "600-1000", "1000-2000", "2000+"]


def find_run(ref: str) -> Path:
    p = Path(ref)
    if p.is_dir():
        return p
    hits = sorted((REPO / "outputs/runs").glob(f"*{ref}*"))
    if len(hits) != 1:
        raise SystemExit(f"run {ref!r}: {len(hits)} matches in outputs/runs")
    return hits[0]


def base_gate_outputs(df: pd.DataFrame, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """(E, p_pos) recomputed from the logged P (the base gate's band probabilities); frames with no P give NaN."""
    ok = df.P.astype(str).str.len() > 2
    E = np.full(len(df), np.nan)
    pp = np.full(len(df), np.nan)
    if ok.any():
        P = np.array([json.loads(s) for s in df.P[ok]], float)
        d = decide(P, None, cfg["decide"], cfg["scoring"])
        E[ok.to_numpy()] = d.expected_score.to_numpy(float)
        pp[ok.to_numpy()] = d.p_positive.to_numpy(float)
    return E, pp


def gate2_answers(df: pd.DataFrame, g2: dict, p_pos: np.ndarray, min_checked=1, hi_above=2000.0, hi_conf=0.2):
    """(answer bool array, p2, t, reason strings) of gate2 plus the two overrides."""
    X = pd.DataFrame({f: (df["E"] if f == "E" else df.get("sig_" + f, np.nan)) for f in g2["features"]}).astype(float)
    p2 = g2["model"].predict_proba(X)[:, 1]
    t = np.full(len(df), float(g2["t"]))
    alt = df.alt.to_numpy(float)
    for lo, tb in (g2.get("t_bands") or []):
        t = np.where(alt >= float(lo), float(tb), t)
    pos = df.has_position.to_numpy(bool)
    none_checked = df.sig_v_n_checked.fillna(0).to_numpy(float) < min_checked
    hi_low = (alt >= hi_above) & (p_pos < hi_conf)
    ans = (p2 >= t) & pos & ~none_checked & ~hi_low
    why = np.where(~pos, "no position", np.where(none_checked, "gate2: no candidate checked",
                   np.where(p2 < t, "gate2 p2 < t", np.where(hi_low, f"gate2: AGL >= {hi_above:g} m and p_pos < {hi_conf:g}", "gate2 p2 >= t"))))
    return ans, p2, t, why


def score_rule(df: pd.DataFrame, ans: np.ndarray) -> dict:
    s = B.score(df.err_m.to_numpy(float), df.sigma_m.to_numpy(float), ans)
    pts = s.points.to_numpy(float)
    band = s.band.to_numpy(object)
    alt = df.alt.to_numpy(float)
    out = {"points": float(pts.sum()), "accuracy": float(B.accuracy(pts)), "answered": int(ans.sum()),
           "wrong": int(np.sum(ans & (band == ">8s"))), "declined": int((~ans).sum())}
    for name, (lo, hi) in zip(BAND_NAMES, ALT_BANDS):
        m = (alt >= lo) & (alt < hi)
        out[f"pts_{name}"] = float(pts[m].sum())
        out[f"n_{name}"] = int(m.sum())
        out[f"ans_{name}"] = int(ans[m].sum())
        out[f"wrong_{name}"] = int(np.sum(ans[m] & (band[m] == ">8s")))
    return out


def write_replay_run(base: Path, df: pd.DataFrame, ans: np.ndarray, p2, t2, why, label: str, g2_path: str, min_checked=1) -> str:
    """Write the gate2 replay of run `base` as a bench run (see the module docstring); returns its run id."""
    out_root, res_root = REPO / "outputs/runs", REPO / "results/runs"
    base_row = pd.read_csv(base / "row.csv").iloc[0].to_dict()
    now = time.time()
    run_id = ids.make_run_id(ids.git_owner(), f"gate2_replay_{label}", when=now)
    out = out_root / run_id
    out.mkdir(parents=True, exist_ok=False)
    shutil.copy(base / "config.yaml", out / "config.yaml")
    d = df.copy()
    pos = d.has_position.to_numpy(bool)
    s = B.score(d.err_m.to_numpy(float), d.sigma_m.to_numpy(float), ans)
    d["status"] = np.where(ans, "match", "no_match")
    d["answered"] = ans
    d["band"], d["points"] = s.band.to_numpy(), s.points.to_numpy(float)
    d["confidence"] = np.where(pos, p2, d.confidence)                       # gate2's score where it decided; the base run's where there was no position
    d["reason"] = np.where(pos, [f"{w}: p2={p:.3f}, t={t:.2f}" if w.startswith("gate2 p2") else w for w, p, t in zip(why, p2, t2)], d.reason)
    d.to_parquet(out / "per_image.parquet", index=False)
    g2sha = hashlib.sha256(Path(g2_path).read_bytes()).hexdigest()
    prov = {"run_id": run_id, "experiment": f"gate2_replay_{label}", "owner": ids.git_owner(), "date": time.strftime("%Y-%m-%dT%H:%M", time.localtime(now)),
            "git_commit": ids.git_commit(), "uncommitted_changes": "yes" if ids.uncommitted_changes() else "no", "config_hash": base_row["config_hash"],
            "dataset": base_row["dataset"], "frames_set": base_row["frames_set"], "frames": int(base_row["frames"]), "gpu": base_row["gpu"], "smoke": base_row["smoke"]}
    bands = X.load_dataset(base_row["dataset"])["altitude_bands_m"]
    row = R.build_row(prov, d, bands, base_row["peak_gpu_mem_mb"])
    R.write_row(row, out / "row.csv")
    res_root.mkdir(parents=True, exist_ok=True)
    R.write_row(row, res_root / f"{run_id}.csv")
    lines = [f"gate2 REPLAY {run_id}: not a served run. Base run {base.name}; every position, signal, E, P and time is the base run's.",
             f"gate2 {g2_path} sha256 {g2sha}; rule as nano_t8k/code/geoloc/serve/locator.py (origin/nano-t8k-best-hardened): answer iff p2 >= t(band of AGL), "
             f"no answer if v_n_checked < {min_checked}, no answer at AGL >= 2000 m if p_pos < 0.2 (p_pos recomputed from the logged P); no position -> no answer.",
             f"answered {int(ans.sum())} of {len(d)}; scripts/analysis/gate_replay.py --write-runs",
             f"accuracy {row['accuracy_score']} (final {row['final_score_60']}), answered {row['answered_pct']} %, wrong {row['wrong_answers']}, "
             f"within 1 sigma {row['within_1sigma_pct']} %, median {row['median_s']} s (the base run's), max {row['max_s']} s"]
    (out / "run.log").write_text("\n".join(f"[{time.strftime('%H:%M:%S', time.localtime(now))}] {x}" for x in lines) + "\n")
    return run_id


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate2", required=True)
    ap.add_argument("--run", action="append", required=True, help="label=run id or folder (repeat)")
    ap.add_argument("--out")
    ap.add_argument("--write-runs", action="store_true", help="also write each gate2 replay as a bench run (outputs/runs, results/runs)")
    a = ap.parse_args()
    g2 = joblib.load(a.gate2)
    res = {}
    for item in a.run:
        label, ref = item.split("=", 1)
        run = find_run(ref)
        df = pd.read_parquet(run / "per_image.parquet")
        cfg = yaml.safe_load((run / "config.yaml").read_text())
        E, p_pos = base_gate_outputs(df, cfg)
        okE = np.isfinite(E) & np.isfinite(df.E.to_numpy(float))
        logged = df.status.eq("match").to_numpy()
        ans2, p2, t2, why2 = gate2_answers(df, g2, p_pos)
        met = bench_metrics(df, [500, 1200])
        replay_id = write_replay_run(run, df, ans2, p2, t2, why2, label, a.gate2) if a.write_runs else None
        res[label] = {"run": run.name, "replay_run": replay_id, "frames": len(df),
                      "check_E_max_abs_diff_vs_logged": float(np.max(np.abs(E[okE] - df.E.to_numpy(float)[okE]))) if okE.any() else None,
                      "check_main_rule_E_gt_0_matches_logged": bool(np.array_equal((E > 0) & df.has_position.to_numpy(bool), logged)),
                      "main_as_logged": score_rule(df, logged), "gate2": score_rule(df, ans2),
                      "coarse_top1_pct": met["coarse_top1_pct"], "coarse_top10_pct": met["coarse_top10_pct"],
                      "coarse_top50_pct": met["coarse_top50_pct"], "verify_max_is_truth_pct": met["verify_max_is_truth_pct"],
                      "frames_with_position": int(df.has_position.sum()),
                      "gate2_declined_but_main_answered": int(np.sum(logged & ~ans2)), "gate2_answered_but_main_declined": int(np.sum(~logged & ans2)),
                      "p2_quantiles": [float(x) for x in np.nanquantile(p2, [0.05, 0.25, 0.5, 0.75, 0.95])]}
    txt = json.dumps(res, indent=1)
    print(txt)
    if a.out:
        Path(a.out).write_text(txt)


if __name__ == "__main__":
    main()
