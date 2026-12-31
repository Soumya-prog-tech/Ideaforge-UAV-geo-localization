"""Build data/processed/uav_visloc_meta.parquet: one clean row per usable UAV-VisLoc image.

Usage:
    uv run python scripts/build_uav_visloc_meta.py     # ~2 min (texture pass over all JPEGs)

Writes:
    data/processed/uav_visloc_meta.parquet   the table (key: filename)
    outputs/audit/dropped_rows.csv           every dropped or flagged row, with the reason
and prints a short report (AGL per site, images per split, texture tags per site).
"""

from pathlib import Path

import pandas as pd
import yaml
from tqdm import tqdm

from geoloc.io.dem import DEM
from geoloc.io.uav_visloc import build_meta, texture_score, texture_tags


def main():
    cfg = yaml.safe_load(open("configs/default.yaml"))
    ucfg = cfg["uav_visloc"]
    cameras = yaml.safe_load(open(ucfg["cameras"]))["cameras"]
    splits = yaml.safe_load(open(ucfg["splits"]))
    root = Path(cfg["paths"]["uav_visloc"])

    meta, log = build_meta(root, DEM(cfg["paths"]["dem"]), cameras, splits, ucfg)

    tex = ucfg["texture"]
    scores = []
    for site, fname, cam_id in tqdm(meta[["site", "filename", "camera_id"]].itertuples(index=False),
                                    total=len(meta), desc="texture"):
        score, full_w = texture_score(root / site / "drone" / fname, tex["width_px"])
        # cheap check that the site->camera mapping matches the actual image size
        assert abs(full_w - cameras[cam_id]["width_px"]) < 8, (fname, full_w, cam_id)
        scores.append(score)
    meta["texture_score"] = scores
    meta["texture_tag"], lo, hi = texture_tags(meta.texture_score, *tex["quantiles"])

    out = Path(cfg["paths"]["processed"]) / "uav_visloc_meta.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    meta.to_parquet(out, index=False)
    log_path = Path(cfg["paths"]["outputs"]) / "audit" / "dropped_rows.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log.to_csv(log_path, index=False)
    print(f"wrote {out} ({len(meta)} rows) and {log_path} ({len(log)} rows)")

    report(meta, log, lo, hi)


def report(meta: pd.DataFrame, log: pd.DataFrame, lo: float, hi: float):
    print("\nDropped / flagged:")
    print(log.groupby(["action", "reason", "site"]).size().to_string())

    print("\nAGL per site (m, per-image DEM):")
    print(meta.groupby("site").agg(
        n=("agl", "size"), ground_med=("ground_elev", "median"),
        ground_min=("ground_elev", "min"), ground_max=("ground_elev", "max"),
        agl_p5=("agl", lambda x: x.quantile(0.05)), agl_med=("agl", "median"),
        agl_p95=("agl", lambda x: x.quantile(0.95)), gsd_med=("gsd_m", "median"),
    ).round(2).to_string())

    calibrated = ~meta["flags"].str.contains("uncalibrated_camera")
    print("\nImages per split (all kept / calibrated camera only):")
    print(pd.DataFrame({"all": meta.groupby("split").size(),
                        "calibrated": meta[calibrated].groupby("split").size()}).to_string())
    print(meta.groupby(["split", "region_group"]).size().to_string())

    print(f"\nTexture tags per site (thresholds: low < {lo:.4f} <= medium < {hi:.4f} <= high):")
    ct = pd.crosstab(meta.site, meta.texture_tag)[["low", "medium", "high"]]
    print(ct.join((ct.div(ct.sum(axis=1), axis=0) * 100).round(0).add_suffix("_%")).to_string())


if __name__ == "__main__":
    main()
