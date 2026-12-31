"""Replay one frame of a run on this machine's GPU, for the frame page (bench ui): the coarse heat map, and verify on two candidates.

    python -m bench.core.replay RUN_ID FRAME [--verify]          # the app starts this in its own process (GPU memory is freed afterwards)

The run's resolved config (config.yaml of its bundle) and its dataset's local data (images, metadata, preprocess, models) are used: the serve
path starts in this process exactly as bench run starts it, the frame goes through decode and coarse as Locator._locate does
(geoloc.eval.coarse_replay draws the same thing in notebooks), and with --verify the chosen and the truth candidates are matched again (XoFTR +
MAGSAC++, geoloc.verify.verify.check_candidate with debug=True) to get the matches. Results are cached and never uploaded:

    outputs/runs/<run_id>/frames/<frame>/coarse.npz    heat (max over rotations), its UTM extent, peaks, truth, prior, search radius, cell
    outputs/runs/<run_id>/frames/<frame>/verify.npz    per candidate (chosen, truth): query and map tiles, matched points, inlier mask
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]


def frame_dir(run_dir: Path, name: str) -> Path:
    return Path(run_dir) / "frames" / name


def _locator(answer):
    from geoloc.serve.locator import Locator
    for c in answer.__closure__ or ():
        if isinstance(c.cell_contents, Locator):
            return c.cell_contents
    raise RuntimeError("the serve start-up did not expose its Locator")


def start(cfg: dict, ds: dict, log=lambda *_: None):
    from geoloc.serve import server
    paths = server.Paths(root=REPO)
    paths.models, paths.preprocess, paths.dataset = str(ds["models"]), str(ds["preprocess"]), str(ds["dataset"])
    return _locator(server.startup(paths, log, cfg=cfg)), paths


def coarse(loc, paths, row: dict):
    """(meta, cam, cell, raw, p_fine, q, res) of one metadata row, as Locator._locate computes them."""
    import cv2

    from geoloc.serve import row as R
    raw = cv2.imread(str(Path(paths.dataset) / "images" / row["filename"]), cv2.IMREAD_UNCHANGED)
    r = R.parse_row(row)
    meta = R.meta_series(r, loc.epsg, loc.conventions, loc.cfg["scoring"])
    p_coarse, p_fine, cam = loc.frames(raw, r)
    pipe = loc.pipe
    cell = pipe.cell_for(meta, cam)
    img = pipe.decode(p_coarse, meta, cam, cell)
    q, res = pipe.coarse(img, meta, cam, r["lat_sc"], r["lon_sc"], cell)
    return meta, cam, cell, r, p_fine, q, res


def save_coarse(out: Path, loc, row: dict, r: dict, cell: float, q, res) -> None:
    from geoloc.coarse.window import placement_centres
    from geoloc.geometry.crs import latlon_to_utm
    te, tn, _ = latlon_to_utm(float(row["lat_gtruth"]), float(row["lon_gtruth"]), epsg=loc.epsg)
    pe, pn, _ = latlon_to_utm(float(r["lat_sc"]), float(r["lon_sc"]), epsg=loc.epsg)
    hp, wp = res.heat.shape
    e0, n0 = placement_centres(res.window, 0, 0, res.query_cells)
    e1, n1 = placement_centres(res.window, hp - 1, wp - 1, res.query_cells)
    peaks = np.array([[p["rank"], p["e"], p["n"], p["score"], p.get("rotation_deg", 0.0), p.get("polarity", 0) or 0] for p in res.peaks], float)
    np.savez_compressed(out / "coarse.npz", heat=np.where(np.isfinite(res.heat), res.heat, np.nan).astype(np.float32),
                        extent=np.array([float(e0), float(e1), float(n1), float(n0)]), peaks=peaks.reshape(-1, 6),
                        truth=np.array([te, tn], float), prior=np.array([pe, pn], float),
                        radius=float(loc.cfg["prior"]["radius_m"]), cell=float(cell), epsg=int(loc.epsg))


def save_verify(out: Path, loc, meta, cam, cell, p_fine, res, ranks: dict) -> dict:
    """Verify the candidates `ranks` ({"chosen": dino rank, "truth": dino rank}) again with debug output."""
    from geoloc.verify.verify import check_candidate, to_gray, verify_gsd, verify_margin
    pipe, vcfg = loc.pipe, loc.cfg["verify"]
    fine = pipe.decode(p_fine, meta, cam)
    gsd, margin = verify_gsd(float(meta.agl), cam, vcfg), verify_margin(cell, vcfg)
    by_rank = {int(p["rank"]): p for p in res.peaks}
    arrays, summary = {}, {}
    for role, rank in ranks.items():
        if rank is None or int(rank) not in by_rank:
            summary[role] = {"rank": rank, "missing": "this candidate is not among the replayed coarse peaks"}
            continue
        c = check_candidate(fine, meta, cam, pipe.map, by_rank[int(rank)], pipe.matcher, vcfg, gsd, margin, debug=True)
        d = c.debug or {}
        inl = d.get("inliers")
        pq, pm = np.asarray(d.get("pts_q", np.zeros((0, 2))), float), np.asarray(d.get("pts_m", np.zeros((0, 2))), float)
        arrays.update({f"{role}_query": to_gray(d["query"]), f"{role}_map": to_gray(d["map"]), f"{role}_pq": pq, f"{role}_pm": pm,
                       f"{role}_inl": np.zeros(len(pq), bool) if inl is None else np.asarray(inl, bool)})
        summary[role] = {"rank": int(rank), "inliers": int(c.n_inliers or 0), "matches": int(c.n_matches or 0), "verified": bool(c.verified),
                         "polarity": c.polarity, "seconds": round(float(c.time_s), 2)}
    np.savez_compressed(out / "verify.npz", summary=json.dumps(summary), gsd=gsd, **arrays)
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_id")
    ap.add_argument("frame")
    ap.add_argument("--verify", action="store_true", help="also re-run verify on the chosen and the truth candidates")
    ap.add_argument("--chosen", type=int, help="DINOv2 rank of the chosen candidate")
    ap.add_argument("--truth", type=int, help="DINOv2 rank of the truth candidate")
    a = ap.parse_args(argv)
    from geoloc.serve import determinism
    determinism.prepare_environment()
    import yaml

    from bench.core import experiment as X
    from bench.core import refs, table
    from bench.sharing import hub
    t0 = time.time()
    runs_dir = Path(os.environ.get("BENCH_UI_RUNS", table.RUNS))            # the app's folders (bench/ui/data.py), passed on by its environment
    out_root = Path(os.environ.get("BENCH_UI_OUT", refs.OUT_ROOT))
    try:
        dataset = refs.resolve(a.run_id, table.load_rows(runs_dir), out_root=out_root)["dataset"]
    except refs.RefError:
        raise SystemExit(f"replay: no row for {a.run_id}") from None
    run_dir = hub.download_run(a.run_id, out_root, files=("per_image.parquet", "config.yaml"))
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    ds = X.load_dataset(dataset)
    meta_rows = {r["filename"]: r for r in X.read_metadata(ds)[1]}
    if a.frame not in meta_rows:
        raise SystemExit(f"replay: {a.frame} is not in {ds['metadata']}")
    out = frame_dir(run_dir, a.frame)
    out.mkdir(parents=True, exist_ok=True)
    loc, paths = start(cfg, ds, log=lambda m: print(m, file=sys.stderr))
    meta, cam, cell, r, p_fine, q, res = coarse(loc, paths, meta_rows[a.frame])
    if res is None:
        raise SystemExit("replay: the prior box misses the map")
    save_coarse(out, loc, meta_rows[a.frame], r, cell, q, res)
    summary = {}
    if a.verify:
        summary = save_verify(out, loc, meta, cam, cell, p_fine, res,
                              {"chosen": a.chosen, "truth": a.truth if a.truth is not None and not math.isnan(a.truth) else None})
    print(json.dumps({"ok": True, "seconds": round(time.time() - t0, 1), "verify": summary}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
