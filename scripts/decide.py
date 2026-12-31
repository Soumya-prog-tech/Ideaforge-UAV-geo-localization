"""Step 6: turn out-of-fold confidence into answer / no_match decisions (dev split).

Usage:
    uv run python scripts/decide.py --confidence-run outputs/confidence/<run> \
        --verify-run outputs/verify/dev_every3_superpoint_lightglue
    uv run python scripts/evaluate.py --pred outputs/decide/<run>/predictions.csv --split dev \
        --names-from-pred

Uses the out-of-fold probabilities of scripts/train_confidence.py (oof.csv), so no image is
decided by a model that saw its region, and the positions answered by scripts/run_verify.py.
The truth (oof.csv error_m) is used only for the report.

Writes outputs/decide/<run>/:
  predictions.csv  the step-6 output (matched / no_match, confidence = P(positive))
  decisions.csv    per image: E[points], P(positive), group, answer, floor_applied, reason
  report.md        points / answer rate / wrong answers for this rule vs answering everything,
                   a threshold sweep and the oracle (answer exactly the images that earn points)
"""

import argparse
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from geoloc.decide.decide import decide, predictions_frame
from geoloc.eval.report import agl_band
from geoloc.eval.score import (band_edges, band_labels, no_match_points, points_for_error,
                               require_metres)
from geoloc.io.output import read_predictions, write_predictions


def group_labels(df: pd.DataFrame, cols) -> np.ndarray:
    return df[list(cols)].astype(str).agg("_".join, axis=1).to_numpy(object) if cols else \
        np.full(len(df), "all", dtype=object)


def policy_row(label: str, answer: np.ndarray, pts: np.ndarray, err: np.ndarray, last_edge: float,
               no_match_points: float) -> str:
    total = np.where(answer, pts, no_match_points).sum()
    wrong = int((answer & (err >= last_edge)).sum())
    return (f"| {label} | {answer.mean():.1%} | {total:+.0f} | {total / len(pts):+.2f} | "
            f"{wrong} |")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--confidence-run", required=True, help="outputs/confidence/<run> (oof.csv)")
    ap.add_argument("--verify-run", required=True, help="outputs/verify/<run> (predictions.csv)")
    ap.add_argument("--run-name")
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    dcfg, scoring = cfg["decide"], cfg["scoring"]
    require_metres(scoring, "scripts/decide.py (UAV-VisLoc CSV flow)")
    cdir, vdir = Path(args.confidence_run), Path(args.verify_run)
    oof = pd.read_csv(cdir / "oof.csv", dtype={"name": str, "site": str})
    ans = read_predictions(vdir / "predictions.csv")[["name", "latitude", "longitude"]]
    meta = pd.read_parquet(Path(cfg["paths"]["processed"]) / "uav_visloc_meta.parquet")
    meta = meta.rename(columns={"filename": "name"})
    meta["agl_band"] = agl_band(meta.agl, cfg["altitude_bands"])
    df = oof.merge(ans, on="name", how="inner").merge(
        meta[["name", "agl_band", "texture_tag"]], on="name", how="left")
    P = df[[f"p_{lab}" for lab in band_labels(scoring)]].to_numpy(float)
    groups = group_labels(df, dcfg["group_by"])

    d = decide(P, groups, dcfg, scoring)
    pred = predictions_frame(df.name, df.latitude, df.longitude, d)
    run_name = args.run_name or cdir.name
    out_dir = Path(dcfg["out_dir"]) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    write_predictions(pred, out_dir / "predictions.csv")
    log = pd.concat([df[["name", "site", "agl_band", "texture_tag"]], d], axis=1)
    log.to_csv(out_dir / "decisions.csv", index=False)

    err = df.error_m.to_numpy(float)
    pts, _ = points_for_error(np.nan_to_num(err, nan=np.inf), scoring)
    last, nm = float(band_edges(scoring)[-1]), no_match_points(scoring)
    E = d.expected_score.to_numpy(float)
    head = ["| policy | answer rate | total points | points / image | wrong answers |",
            "|---|---|---|---|---|"]
    md = [f"# Decide: {run_name}", "",
          f"- **confidence run**: {cdir} (out-of-fold probabilities)",
          f"- **verify run**: {vdir}", f"- **images**: {len(df)}",
          f"- **rule**: answer when E[points] > {dcfg['min_expected_score']:+g}; floors "
          f"{scoring.get('min_answer_rate') or 'none'} by {dcfg['group_by']}",
          f"- **created**: {dt.datetime.now().isoformat(timespec='seconds')}", "",
          f"'wrong' = answered with an error ≥ {last:g} m (negative points).", "",
          "## This rule vs alternatives", ""] + head + [
          policy_row("**this rule**", d.answer.to_numpy(bool), pts, err, last, nm),
          policy_row("answer everything", np.ones(len(df), bool), pts, err, last, nm),
          policy_row("never answer", np.zeros(len(df), bool), pts, err, last, nm),
          policy_row("oracle (answer iff it earns points)", pts > nm, pts, err, last, nm)]
    md += ["", "## Threshold sweep (no floors)", ""] + head
    for th in dcfg["sweep"]:
        md.append(policy_row(f"E > {th:+g}", E > th, pts, err, last, nm))
    md += ["", "## By group", "", "| group | n | answer rate | points / image | wrong answers |",
           "|---|---|---|---|---|"]
    answer = d.answer.to_numpy(bool)
    for col in ("agl_band", "texture_tag", "site"):
        for g in sorted(df[col].dropna().unique()):
            m = (df[col] == g).to_numpy()
            a = answer[m]
            md.append(f"| {col}={g} | {m.sum()} | {a.mean():.1%} | "
                      f"{np.where(a, pts[m], nm).mean():+.2f} | "
                      f"{int((a & (err[m] >= last)).sum())} |")
    (out_dir / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"\nwrote {out_dir}/{{predictions,decisions}}.csv and report.md")


if __name__ == "__main__":
    main()
