"""Step 5: train the confidence model on a verification run (dev split).

Usage:
    uv run python scripts/train_confidence.py --verify-run outputs/verify/dev_every3_superpoint_lightglue
    uv run python scripts/train_confidence.py --verify-run ... --model logreg --run-name lr

Labels are the error band of each image's answer (truth needed, so dev only). Probabilities
are first computed out of fold: each region group (config confidence.cv_group) is predicted by
a model trained on the others, so the numbers in the report, and the file step 6 is tuned on,
never come from a model that saw that area. Then one model is fitted on everything and saved.

Writes outputs/confidence/<run>/:
  model.pkl   the final model (set confidence.model_path to use it in the pipeline)
  oof.csv     name, site, region group, error, band, out-of-fold p_<band> columns (step 6 input)
  report.md   per-fold and pooled metrics, reliability table, feature list
Test-split images are refused unless --confirm-test.
"""

import argparse
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from geoloc.confidence.features import error_bands, feature_columns, feature_frame
from geoloc.eval.score import require_metres
from geoloc.confidence.model import ConfidenceModel, calibration_metrics, cross_val_proba
from geoloc.eval.score import band_labels


def fmt(v):
    return "–" if pd.isna(v) else f"{v:.3f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--verify-run", required=True, help="outputs/verify/<run> directory")
    ap.add_argument("--model", choices=["gbm", "logreg"], help="override confidence.model")
    ap.add_argument("--run-name")
    ap.add_argument("--confirm-test", action="store_true")
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    ccfg, scoring = cfg["confidence"], cfg["scoring"]
    require_metres(scoring, "scripts/train_confidence.py (UAV-VisLoc CSV flow)")
    if args.model:
        ccfg["model"] = args.model
    vdir = Path(args.verify_run)
    sig = pd.read_csv(vdir / "signals.csv", dtype={"name": str, "site": str})
    meta = pd.read_parquet(Path(cfg["paths"]["processed"]) / "uav_visloc_meta.parquet")
    meta = meta.rename(columns={"filename": "name"})
    extra = [c for c in ("split", "region_group", "texture_score", "agl") if c not in sig]
    sig = sig.merge(meta[["name"] + extra], on="name", how="left")
    if (sig.split == "test").any() and not args.confirm_test:
        ap.error("the run contains locked test-split images: pass --confirm-test")

    X = feature_frame(sig, ccfg["features"])
    y = error_bands(sig.gt_err_m, scoring)
    groups = sig[ccfg["cv_group"]].to_numpy()
    labels = band_labels(scoring)
    print(f"{len(sig)} images, {X.shape[1]} features, groups {sorted(set(groups))}, "
          f"bands {dict(zip(labels, np.bincount(y, minlength=len(labels)).tolist()))}")

    P = cross_val_proba(X, y, groups, ccfg, scoring, seed=cfg["seed"])
    pooled, rel = calibration_metrics(P, y, scoring, ccfg["reliability_bins"])
    per_group = {g: calibration_metrics(P[groups == g], y[groups == g], scoring,
                                        ccfg["reliability_bins"])[0] for g in np.unique(groups)}
    final = ConfidenceModel(ccfg, scoring, seed=cfg["seed"]).fit(X, y)
    final.train_names = sig.name.astype(str).tolist()   # lets the benchmark flag in-sample use

    run_name = args.run_name or f"{vdir.name}_{ccfg['model']}"
    out_dir = Path(ccfg["out_dir"]) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    final.save(out_dir / "model.pkl")
    oof = sig[["name", "site", "region_group"]].copy()
    oof["error_m"] = sig.gt_err_m
    oof["band"] = np.array(labels, dtype=object)[y]
    for j, lab in enumerate(labels):
        oof[f"p_{lab}"] = P[:, j]
    oof.to_csv(out_dir / "oof.csv", index=False)

    md = [f"# Confidence model: {run_name}", "",
          f"- **verify run**: {vdir}", f"- **model**: {ccfg['model']} "
          f"(calibration of the final model: {final.calibrated})",
          f"- **images**: {len(sig)}; **features**: {X.shape[1]} ({', '.join(ccfg['features'])})",
          f"- **folds**: leave one `{ccfg['cv_group']}` out",
          f"- **created**: {dt.datetime.now().isoformat(timespec='seconds')}", "",
          "'positive' = the answer earns points (error below the last bin edge); "
          "P(positive) = 1 − P(beyond). All numbers below are out of fold.", "",
          "## Metrics", "",
          "| held-out group | n | positive rate | log loss | Brier P(positive) | AUC P(positive) | mean E[points] |",
          "|---|---|---|---|---|---|---|"]
    for g, m in list(per_group.items()) + [("pooled", pooled)]:
        md.append(f"| {g} | {m['n']} | {m['positive_rate']:.1%} | {fmt(m['log_loss'])} | "
                  f"{fmt(m['brier_positive'])} | {fmt(m['auc_positive'])} | "
                  f"{m['expected_points_mean']:+.2f} |")
    md += ["", "## Reliability of P(positive)", "", "| predicted | n | mean predicted | observed |",
           "|---|---|---|---|"]
    md += [f"| {r.bin} | {r.n} | {fmt(r.mean_predicted)} | {fmt(r.observed)} |"
           for r in rel.itertuples()]
    md += ["", "## Features", "", ", ".join(f"`{c}`" for c in feature_columns(ccfg["features"]))]
    (out_dir / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"\nwrote {out_dir}/{{model.pkl,oof.csv,report.md}}")


if __name__ == "__main__":
    main()
