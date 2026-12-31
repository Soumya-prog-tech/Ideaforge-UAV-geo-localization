"""Render match vs the shipped canvas verification on the same frames, the same coarse candidates and the same gate.

    python scripts/render_match_compare.py --exp experiments/<exp>.yaml --out outputs/render_match_compare/<name> [--variants variants.json] [--limit N]

The serve path is started once exactly as `bench run` starts it (bench.core.replay.start: the experiment's resolved config, the dataset's
models / preprocess / images). Per frame (every row of the dataset's metadata.csv; the split column of its split table is recorded):
  1. decode + coarse search ONCE (bench.core.replay.coarse = Locator._locate's first half);
  2. for every variant: verify the SAME coarse peaks with that variant's `verify` changes (geoloc.verify.verify.verify_candidates), then the
     shipped gate (answer iff E[points] > 0), exactly as Locator._locate does;
  3. one JSON line per (frame, variant): position, error, sigma, points if answered, the gate's decision, verified, timings, key signals,
     and coarse diagnostics (is a coarse peak within 2 sigma / 100 m of the truth, its rank).
So any difference between variants is the verification alone. Results append to <out>/rows.jsonl; a restarted run skips finished frames.

Variants (JSON {name: {verify key: value}}; nested dicts are merged): default = canvas (shipped) + render match replace / fallback / best /
replace above 800 m.
"""

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

DEFAULT_VARIANTS = {
    "canvas": {},
    "render_match_replace": {"render_match": {"mode": "replace"}},
    "render_match_fallback": {"render_match": {"mode": "fallback"}},
    "render_match_best": {"render_match": {"mode": "best"}},
    "render_match_replace_800": {"render_match": {"mode": "replace", "min_agl_m": 800}},
}
SIG_KEEP = ["v_inliers", "v_matches", "v_inlier_ratio", "v_rank", "v_n_verified", "v_n_checked", "v_inliers_2nd", "v_shift_m",
            "v_render_match", "v_render_match_ran", "v_pnp_ok", "v_rotation_deg", "v_log_scale", "verify_gsd_m", "verify_margin_m"]


def merge(base: dict, ch: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in ch.items():
        out[k] = merge(out.get(k) or {}, v) if isinstance(v, dict) else v
    return out


def points(k: float, scfg: dict) -> int:
    s = scfg["sigma"]
    for b in s["bands"]:
        if k <= float(b["max_sigma"]):
            return int(b["points"])
    return int(s["beyond_points"])


def num(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--variants", help="JSON file {name: {verify changes}} (default: canvas + 4 render-match variants)")
    ap.add_argument("--limit", type=int, default=0, help="first N frames only (smoke)")
    ap.add_argument("--only", help="comma-separated filenames")
    a = ap.parse_args(argv)

    from geoloc.serve import determinism
    determinism.prepare_environment()
    from bench.core import experiment as X
    from bench.core import replay
    from geoloc.geometry.crs import latlon_to_utm
    from geoloc.verify.verify import verify_candidates

    exp = X.load_experiment(a.exp)
    cfg, _ = X.resolve_config(exp)
    ds = X.load_dataset(exp["dataset"])
    variants = json.loads(Path(a.variants).read_text()) if a.variants else DEFAULT_VARIANTS
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "variants.json").write_text(json.dumps(variants, indent=1))
    (out / "config.yaml").write_text(X.config_text(cfg))
    rows_path = out / "rows.jsonl"
    done = set()
    if rows_path.exists():
        for ln in rows_path.read_text().splitlines():
            try:
                done.add(json.loads(ln)["filename"])
            except (ValueError, KeyError):
                pass
    _, rows = X.read_metadata(ds)
    split = pd.read_parquet(ds["split_table"], columns=["filename", "split"]).set_index("filename")["split"].to_dict()
    if a.only:
        keep = set(a.only.split(","))
        rows = [r for r in rows if r["filename"] in keep]
    if a.limit:
        rows = rows[:a.limit]
    todo = [r for r in rows if r["filename"] not in done]
    log = lambda m: print(m, file=sys.stderr, flush=True)                       # noqa: E731
    log(f"render_match_compare: {len(rows)} frames, {len(done)} already done, {len(todo)} to run; variants {list(variants)}")
    loc, paths = replay.start(cfg, ds, log=log)
    pipe, scfg = loc.pipe, cfg["scoring"]
    vcfgs = {n: merge(cfg["verify"], ch) for n, ch in variants.items()}
    t_start = time.time()
    with open(rows_path, "a") as fo:
        for i, row in enumerate(todo):
            name = row["filename"]
            determinism.reseed()
            t0 = time.perf_counter()
            try:
                meta, cam, cell, r, p_fine, q, res = replay.coarse(loc, paths, row)
            except Exception as e:                                                # noqa: BLE001
                log(f"{name}: coarse failed: {type(e).__name__}: {e}")
                continue
            t_coarse = time.perf_counter() - t0
            te, tn, _ = latlon_to_utm(float(row["lat_gtruth"]), float(row["lon_gtruth"]), epsg=loc.epsg)
            sigma = float(meta.sigma_m)
            peaks = [] if res is None else res.peaks
            d_peaks = [float(np.hypot(p["e"] - te, p["n"] - tn)) for p in peaks]
            base = {"filename": name, "split": split.get(name, ""), "alt": float(row["alt"]), "pitch": float(row["pitch"]),
                    "roll": float(row["roll"]), "sigma_m": sigma, "cell_m": float(cell), "t_coarse_s": t_coarse, "n_peaks": len(peaks),
                    "peak_min_dist_m": min(d_peaks) if d_peaks else None,
                    "peak_truth_rank": next((k + 1 for k, d in enumerate(d_peaks) if d <= max(2 * sigma, 100.0)), None)}
            fine = pipe.decode(p_fine, meta, cam) if peaks else None
            line = []
            for vname, vcfg in vcfgs.items():
                rec = {**base, "variant": vname}
                if not peaks:
                    rec.update(status="no_match", reason="no coarse candidate", verified=False, pts_if_answered=0, answered=False, points=0)
                    line.append(rec)
                    continue
                determinism.reseed()
                t1 = time.perf_counter()
                try:
                    v = verify_candidates(fine, meta, cam, pipe.map, peaks, pipe.matcher, vcfg, cell)
                except Exception as e:                                            # noqa: BLE001
                    rec.update(status="no_match", reason=f"verify error {type(e).__name__}: {e}", verified=False, pts_if_answered=0,
                               answered=False, points=0)
                    line.append(rec)
                    continue
                t_ver = time.perf_counter() - t1
                rec["t_verify_s"] = t_ver
                rec["verified"] = v.best is not None
                if not (np.isfinite(v.e) and np.isfinite(v.n)):
                    rec.update(status="no_match", reason="no verified position", pts_if_answered=0, answered=False, points=0)
                    line.append(rec)
                    continue
                err = float(np.hypot(v.e - te, v.n - tn))
                k = err / sigma
                sig = {"n_peaks": len(peaks), **res.signals, **v.signals, "sigma_m": sigma}
                P, E, p_pos, ans = loc.gate.decide(pd.DataFrame([sig]), scfg, cfg["decide"])
                pa = points(k, scfg)
                rec.update(status="match" if bool(ans[0]) else "no_match", err_m=err, err_sigma=k, pts_if_answered=pa,
                           answered=bool(ans[0]), points=pa if bool(ans[0]) else 0, E=float(E[0]), p_pos=float(p_pos[0]),
                           chosen_rank=None if v.best is None else int(v.checks[v.best].rank),
                           chosen_view=None if v.best is None else v.checks[v.best].view,
                           pnp_status=None if v.best is None or v.checks[v.best].pnp is None else v.checks[v.best].pnp.get("status"),
                           **{s: num(v.signals.get(s)) for s in SIG_KEEP})
                line.append(rec)
            for rec in line:
                fo.write(json.dumps(rec) + "\n")
            fo.flush()
            el = time.time() - t_start
            short = " ".join(f"{x['variant']}={x.get('points', 0):+d}{'' if x.get('answered') else '(n)'}" for x in line)
            log(f"[{i + 1}/{len(todo)}] {name} alt={float(row['alt']):.0f} coarse={t_coarse:.1f}s | {short} | "
                f"elapsed {el / 60:.1f} min, eta {el / (i + 1) * (len(todo) - i - 1) / 60:.0f} min")
    log("render_match_compare: done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
