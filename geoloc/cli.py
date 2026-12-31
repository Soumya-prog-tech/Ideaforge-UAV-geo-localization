"""Single entry point: python -m geoloc.cli <reference_data_folder> <input_folder> <output_path>

    reference_data_folder  satellite GeoTIFF(s) of the region (*.tif / *.tiff, top level)
    input_folder           queries.csv + images/ (format: geoloc/io/queries.py)
    output_path            prediction CSV: name, status, latitude, longitude, confidence

Offline part (cached under --work-dir, redone only when the reference files change):
    O1 map prep (geoloc.offline.map_prep) with map_prep + the cli.map_prep overrides
    (src_nodata auto: the file's nodata, else all-black pixels) -> O3 feature grids (DINOv2 +
    PCA, from the features.map_kind map) at the levels the run can use: coarse.cell_m, or every
    coarse.levels_m in adaptive mode (geoloc.coarse.levels)
Online part, per image (geoloc.pipeline): decode -> steps 1-3 coarse -> step 4 verify ->
signals. Then step 5 (confidence.model_path, or --confidence-model) and step 6 (decide) over
all images, so availability floors can be applied. Without a confidence model the fallback
rule answers exactly the verified images (logged as such).

A failure on one image is a logged no_match for that image, never a crash. Next to the output,
<output_path>.decisions.csv records every image's decision, its reason, E[points], the signals
and the timings (the rules require a per-image reason for each no_match).
"""

import argparse
import hashlib
import json
import shutil
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from geoloc.coarse.levels import levels_needed
from geoloc.decide.decide import verified_rule_probabilities  # noqa: F401 (used below, re-exported)

TIFF_SUFFIXES = {".tif", ".tiff"}


def reference_files(folder: Path) -> list[Path]:
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in TIFF_SUFFIXES)
    if not files:
        raise SystemExit(f"no GeoTIFF (*.tif) in {folder}")
    return files


def cli_map_prep(cfg: dict) -> dict:
    """O1 parameters of the CLI: map_prep with cli.map_prep merged over it."""
    return {**cfg["map_prep"], **((cfg.get("cli") or {}).get("map_prep") or {})}


def fingerprint(files: list[Path], cfg: dict) -> str:
    """Changes when a reference file or the offline config changes.

    Keys added later keep the old fingerprint while at their old behaviour: src_nodata null,
    features.map_kind rgb, and features.cell_sizes_m null (resolved to coarse.levels_m, the
    list it used to repeat). The CLI's own map_prep (cli.map_prep, e.g. src_nodata auto) is part
    of the key."""
    h = hashlib.sha256()
    for p in files:
        st = p.stat()
        h.update(f"{p.name}:{st.st_size}:{int(st.st_mtime)};".encode())
    mp = {k: v for k, v in cli_map_prep(cfg).items()
          if not (k == "src_nodata" and v is None)}               # unset nodata keeps the old key
    feats = {k: v for k, v in cfg["features"].items() if not (k == "map_kind" and v == "rgb")}
    if feats.get("cell_sizes_m", "unset") is None:
        feats["cell_sizes_m"] = cfg["coarse"].get("levels_m")
    key = [mp, feats, cfg["coarse"]["cell_m"]]
    if cfg["coarse"].get("level_mode", "fixed") != "fixed":    # fixed mode keeps its old key
        key.append({"level_mode": cfg["coarse"]["level_mode"], "levels": levels_needed(cfg["coarse"])})
    h.update(json.dumps(key, sort_keys=True, default=str).encode())
    return h.hexdigest()


def prepare_offline(ref: Path, work: Path, cfg: dict, encoder, log=print):
    """O1 + O3 for the reference folder, reusing the cache when the fingerprint matches.
    Returns (map_dir, store_dir)."""
    from geoloc.coarse.levels import encoding_levels
    from geoloc.offline.features import store_dir as store_dir_for
    from geoloc.offline.features import write_feature_grids
    from geoloc.offline.map_prep import prepare_site
    from geoloc.offline.map_store import PreparedMap

    files = reference_files(ref)
    fp = fingerprint(files, cfg)
    kind = cfg["features"].get("map_kind", "rgb")
    map_dir, stamp = work / "map", work / "fingerprint.txt"
    store_dir = store_dir_for("store", kind, root=work)    # work/store (rgb) or work/store__gray
    if stamp.exists() and stamp.read_text() == fp and (store_dir / "manifest.json").exists():
        log(f"[offline] cached map and features in {work}")
        return map_dir, store_dir
    t0 = time.time()
    stamp.unlink(missing_ok=True)
    shutil.rmtree(store_dir, ignore_errors=True)       # stale features of an older map
    prepare_site(ref.name, files, map_dir, cli_map_prep(cfg), log=log)
    log(f"[offline] map prepared in {time.time() - t0:.0f} s; encoding ({kind} map) ...")
    levels = levels_needed(cfg["coarse"])
    listed = encoding_levels(cfg, warn=log)
    missing = [c for c in levels if c not in listed]
    if missing:
        log(f"[offline] note: the run needs {missing} m, not in the encoding list {listed}")
    write_feature_grids(PreparedMap(map_dir, kind=kind,
                                    num_threads=cfg["features"]["read_threads"]),
                        encoder, cfg["features"], store_dir, encoder.describe(cfg["features"]["model"]),
                        cell_sizes=levels, seed=cfg["seed"], log=log)
    stamp.write_text(fp)
    log(f"[offline] done in {time.time() - t0:.0f} s -> {work}")
    return map_dir, store_dir


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("reference_data_folder")
    ap.add_argument("input_folder")
    ap.add_argument("output_path")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--work-dir", help="cache for the prepared map and features "
                                       "(default: outputs/cli/<reference folder name>)")
    ap.add_argument("--confidence-model", help="override config confidence.model_path")
    ap.add_argument("--limit", type=int, help="only the first N queries (smoke test)")
    args = ap.parse_args(argv)

    from geoloc.confidence.features import band_points, feature_frame
    from geoloc.confidence.model import ConfidenceModel
    from geoloc.decide.decide import decide, predictions_frame
    from geoloc.eval.report import agl_band
    from geoloc.io.output import write_predictions
    from geoloc.io.queries import meta_row, read_queries
    from geoloc.offline.features import Dinov2Encoder, load_feature_level
    from geoloc.offline.map_store import PreparedMap
    from geoloc.pipeline import Pipeline
    from geoloc.verify.matchers import make_matcher

    t_start = time.time()
    cfg = yaml.safe_load(open(args.config))
    ref, out = Path(args.reference_data_folder), Path(args.output_path)
    work = Path(args.work_dir or Path(cfg["paths"]["outputs"]) / "cli" / ref.resolve().name)
    cameras = yaml.safe_load(open(cfg["uav_visloc"]["cameras"]))["cameras"]
    queries = read_queries(args.input_folder, cameras)
    if args.limit:
        queries = queries.head(args.limit)
    print(f"{len(queries)} queries from {args.input_folder}; reference {ref}; cache {work}")

    encoder = Dinov2Encoder(cfg["features"]["model"], fp16=cfg["features"]["fp16"])
    map_dir, store_dir = prepare_offline(ref, work, cfg, encoder)
    if cfg["features"].get("engine", "torch") != "torch":   # offline stays on PyTorch (feature store)
        from geoloc.accel.trt_dinov2 import make_online_encoder
        encoder = make_online_encoder(cfg)
    use_dim = cfg["coarse"].get("use_dim")
    pipe = Pipeline(cfg, {c: load_feature_level(store_dir, c, use_dim=use_dim)
                          for c in levels_needed(cfg["coarse"])},
                    PreparedMap(map_dir, kind=cfg["verify"]["map_kind"]), encoder,
                    make_matcher(cfg["verify"]))
    t_online = time.time()

    rows = []
    for i, q in queries.iterrows():
        rec = {"name": q["name"], "modality": q.modality, "agl": float(q.agl)}
        try:
            res = pipe.locate(q.path, meta_row(q), q.camera, float(q.prior_lat), float(q.prior_lon))
            rec.update({"latitude": res["latitude"], "longitude": res["longitude"],
                        "n_candidates": res["n_candidates"], "error": "",
                        **res["signals"], **res["timings"]})
        except Exception as e:  # one bad image must not stop the run
            rec.update({"latitude": np.nan, "longitude": np.nan, "n_candidates": 0,
                        "error": f"{type(e).__name__}: {e}"})
            traceback.print_exc()
        rows.append(rec)
        print(f"[{i + 1}/{len(queries)}] {q['name']}: "
              + (f"error {rec['error']}" if rec["error"] else
                 f"{rec.get('v_n_verified', 0)} verified, {rec.get('v_inliers', 0)} inliers, "
                 f"{rec.get('total_s', 0):.2f} s"), flush=True)
    df = pd.DataFrame(rows)

    scoring, ccfg, dcfg = cfg["scoring"], cfg["confidence"], cfg["decide"]
    model_path = args.confidence_model or ccfg.get("model_path")
    has_pos = df.latitude.notna().to_numpy()
    if model_path:
        model = ConfidenceModel.load(model_path)
        P = model.predict_proba(feature_frame(df, ccfg["features"]))
        source = f"confidence model {model_path}"
    else:
        P = verified_rule_probabilities(df.get("v_verified", pd.Series(0, index=df.index))
                                        .fillna(0).to_numpy(bool), len(band_points(scoring)))
        source = "no confidence model: fallback rule answers exactly the verified images"
    P[~has_pos] = np.nan                                  # no position -> never answered
    df["agl_band"] = agl_band(df.agl, cfg["altitude_bands"])
    groups = df[dcfg["group_by"]].astype(str).agg("_".join, axis=1).to_numpy(object) \
        if dcfg["group_by"] else None
    d = decide(P, groups, dcfg, scoring)
    err = df.error.astype(bool).to_numpy()
    d.loc[~has_pos & ~err, "reason"] = "no coarse candidate (prior window off the map): no match"
    d.loc[err, "reason"] = "error: " + df.error[err]
    pred = predictions_frame(df.name, df.latitude, df.longitude, d)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_predictions(pred, out)
    log = pd.concat([pred[["name", "status"]], d,
                     df.drop(columns=["name", "latitude", "longitude"])], axis=1)
    log.insert(2, "decision_source", source)
    log.to_csv(f"{out}.decisions.csv", index=False)

    n_ans = int(d.answer.sum())
    online = time.time() - t_online
    print(f"\n{n_ans}/{len(df)} answered ({source}); online {online:.0f} s "
          f"({online / max(len(df), 1):.2f} s/image), total {time.time() - t_start:.0f} s")
    print(f"wrote {out} and {out}.decisions.csv")


if __name__ == "__main__":
    main()
