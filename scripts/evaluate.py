"""Score a prediction CSV against UAV-VisLoc ground truth and write a grouped report.

Usage:
    uv run python scripts/evaluate.py --pred outputs/baselines/prior.csv --split dev
    uv run python scripts/evaluate.py --pred run.csv --candidates cands.csv --split dev
    uv run python scripts/evaluate.py --pred run.csv --split test --confirm-test   # locked set
    uv run python scripts/evaluate.py --pred sub.csv --split dev --names-from-pred # a subsample

Writes outputs/eval/<run_name>/{report.md, metrics.json, per_image.csv, cdf_*.png}.
Images flagged with any of eval.exclude_flags (camera B: uncalibrated) are left out unless
--include-flagged. The prediction file may cover more images than the evaluated split.
--names-from-pred evaluates only the split's images that appear in the prediction file (e.g. a
run on every 3rd frame); otherwise every image of the split must be present.
"""

import argparse
import datetime as dt
from pathlib import Path

import pandas as pd
import yaml

from geoloc.eval.report import agl_band, large_map_sites, write_report
from geoloc.eval.score import recall_at_k, require_metres, score_rows
from geoloc.io.output import read_predictions, validate_predictions


def load_truth(cfg: dict, split: str, include_flagged: bool) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """(evaluated rows, all metadata rows, number excluded by flags) for the split."""
    meta = pd.read_parquet(Path(cfg["paths"]["processed"]) / "uav_visloc_meta.parquet")
    meta = meta.rename(columns={"filename": "name"})
    meta["agl_band"] = agl_band(meta.agl, cfg["altitude_bands"])
    rows = meta if split == "all" else meta[meta.split == split]
    n_excluded = 0
    if not include_flagged:
        excl = pd.Series(False, index=rows.index)
        for f in cfg["eval"]["exclude_flags"]:
            excl |= rows["flags"].str.split("|").apply(lambda fl, f=f: f in fl)
        n_excluded = int(excl.sum())
        rows = rows[~excl]
    return rows, meta, n_excluded


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--candidates")
    ap.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    ap.add_argument("--confirm-test", action="store_true", help="required for test / all")
    ap.add_argument("--include-flagged", action="store_true")
    ap.add_argument("--names-from-pred", action="store_true",
                    help="evaluate only the split's images present in --pred (a subsample)")
    ap.add_argument("--run-name")
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    if args.split in ("test", "all") and not args.confirm_test:
        ap.error("the test split is locked: pass --confirm-test only for final reports")

    cfg = yaml.safe_load(open(args.config))
    require_metres(cfg["scoring"], "scripts/evaluate.py (UAV-VisLoc report)")
    splits = yaml.safe_load(open(cfg["uav_visloc"]["splits"]))
    truth, meta, n_excl = load_truth(cfg, args.split, args.include_flagged)

    pred = read_predictions(args.pred)
    n_split = len(truth)
    if args.names_from_pred:
        truth = truth[truth.name.isin(pred.name)]
    validate_predictions(pred, expected_names=truth.name, allowed_names=meta.name)
    pred = pred[pred.name.isin(truth.name)]

    group_cols = ["split", "site", "region_group", "camera_id", "texture_tag", "agl", "agl_band"]
    rows = score_rows(pred, truth[["name", "lat", "lon"] + group_cols], cfg["scoring"])

    recall = None
    if args.candidates:
        cands = pd.read_csv(args.candidates, dtype={"name": str})
        recall = recall_at_k(cands, truth, cfg["eval"]["recall_k"], cfg["eval"]["recall_d_m"])

    run_name = args.run_name or f"{Path(args.pred).stem}_{args.split}"
    header = {
        "run_name": run_name,
        "predictions": args.pred,
        "candidates": args.candidates or "–",
        "split": args.split,
        "images evaluated": len(rows) if not args.names_from_pred
        else f"{len(rows)} of {n_split} (--names-from-pred)",
        "excluded by flags": f"{n_excl} ({', '.join(cfg['eval']['exclude_flags'])})"
        if not args.include_flagged else "none (--include-flagged)",
        "scoring": ", ".join(f"<{b['max_error_m']} m: {b['points']:+d}"
                             for b in cfg["scoring"]["bins"])
        + f", beyond: {cfg['scoring']['beyond_points']:+d}, no_match: "
          f"{cfg['scoring']['no_match_points']:+d} (edges half-open)",
        "created": dt.datetime.now().isoformat(timespec="seconds"),
    }
    out_dir = Path(cfg["eval"]["out_dir"]) / run_name
    write_report(out_dir, rows, header, cfg["eval"]["group_by"], large_map_sites(splits),
                 cfg["scoring"], recall)
    print(f"wrote {out_dir}/report.md")


if __name__ == "__main__":
    main()
