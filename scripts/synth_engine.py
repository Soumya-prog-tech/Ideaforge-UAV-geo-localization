"""CLI of the synthetic thermal <-> PAN pair engine (geoloc/synth/engine.py; docs/analysis/synth_engine.md).

    PY="env PYTHONPATH=$PWD ../interiit15.0/.venv/bin/python"
    $PY scripts/synth_engine.py weights                                   # generator weights from the private HF repo (existing login)
    $PY scripts/synth_engine.py blocks   --map high --out OUT             # the geographic split (blocks.parquet + preview)
    $PY scripts/synth_engine.py generate --map high --split train --n 1000 --out OUT [--start 0] [--generator r7|none]
    $PY scripts/synth_engine.py check    --out OUT [--montage 16]         # reprojection residuals + montage + throughput / disk
The generator runs on the GPU when torch sees one (CUDA_VISIBLE_DEVICES= forces the CPU). Several generate processes with different
--start (or --split) can run at once: each writes its own shards, manifest and run json.
OUT: a folder on the Windows SSD, e.g. /media/soumya/Windows-SSD/geoloc/synth/<name>. generate appends shards
<map>-<split>-<start>-NNNNN.tar, a manifest_<map>-<split>-<start>.parquet and run_<map>-<split>-<start>.json (config, code commit, timings, bytes).
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

CFG = REPO / "configs/synth/engine.yaml"


def commit() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "geoloc", "scripts", "configs"], cwd=REPO, capture_output=True,
                               text=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except OSError:
        return "unknown"


def cmd_weights(a) -> int:
    import yaml
    from huggingface_hub import hf_hub_download

    from geoloc.synth.lwir_gen.generator import HF_FILE, HF_REPO, HF_REVISION
    dst = REPO / yaml.safe_load(CFG.read_text())["defaults"]["generator_weights"]
    p = hf_hub_download(HF_REPO, HF_FILE, revision=HF_REVISION, local_dir=str(dst.parent))
    print(f"{p} ({Path(p).stat().st_size} bytes, {HF_REPO} @ {HF_REVISION[:8]})")
    return 0


def context(a, blocks=None):
    from geoloc.synth.engine import Context, EngineConfig
    over = {"generator": getattr(a, "generator", None), "seed": getattr(a, "seed", None),
            "search_jpeg_quality": getattr(a, "search_jpeg_quality", None),
            "alt_m": (a.alt_min, a.alt_max) if getattr(a, "alt_min", None) is not None else None,
            "thermal_map": getattr(a, "thermal_map", None), "thermal_map_condition": getattr(a, "thermal_map_condition", None),
            "real_stats": getattr(a, "real_stats", None)}
    return Context(EngineConfig.load(CFG, a.map, **over), blocks)


def cmd_blocks(a) -> int:
    import cv2
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ctx = context(a)
    b = ctx.blocks
    b.to_parquet(out / f"blocks_{a.map}.parquet")
    counts = b.split.value_counts().to_dict()
    print(f"{a.map}: {len(b)} blocks of {ctx.cfg.block_m:g} m; {counts}; forced test (near real held-out frames) {int(b.forced_test.sum())}; "
          f"real held-out frames {len(ctx.heldout)}; cameras in the real set {ctx.n_cameras}")
    bx0, by1 = b.bx.min(), b.by.max()
    img = np.zeros((by1 - b.by.min() + 1, b.bx.max() - bx0 + 1, 3), np.uint8)
    col = {"train": (90, 160, 90), "val": (200, 160, 60), "test": (60, 60, 220)}
    for r in b.itertuples():
        img[by1 - r.by, r.bx - bx0] = (0, 0, 255) if r.forced_test else col[r.split]
    cv2.imwrite(str(out / f"blocks_{a.map}.png"), cv2.resize(img, None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST))
    return 0


_CTX = None


def _stage_a(job):
    """Pool worker: stage A of (split, index) on the Context inherited by fork."""
    from geoloc.synth.engine import stage_a
    return stage_a(_CTX, *job)


def wait_for_bench(poll_s: float = 60.0) -> None:
    """Pause while a bench run is active (a python process whose command line runs the bench module)."""
    import subprocess
    pat = "[-]m bench " + "run"
    while True:
        out = subprocess.run(["pgrep", "-af", "--", pat], capture_output=True, text=True).stdout
        if not [ln for ln in out.splitlines() if "python" in ln and "bash -c" not in ln]:
            return
        print(f"bench run active; waiting {poll_s:.0f} s", flush=True)
        time.sleep(poll_s)


class GpuLog:
    """nvidia-smi sampling (utilisation %, memory MiB) every interval_ms into a CSV; summary() = mean / median / p10 / p90."""

    def __init__(self, path: Path, interval_ms: int = 500):
        import subprocess
        self.path = path
        self.f = open(path, "w")
        self.p = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,utilization.gpu,memory.used", "--format=csv,noheader,nounits",
                                   f"-lms={interval_ms}"], stdout=self.f, stderr=subprocess.DEVNULL)

    def close(self) -> dict:
        self.p.terminate()
        self.p.wait()
        self.f.close()
        d = pd.read_csv(self.path, header=None, names=["t", "util", "mem"])
        if d.empty:
            return {}
        u = d.util.astype(float)
        return {"samples": len(d), "util_mean": float(u.mean()), "util_median": float(u.median()), "util_p10": float(u.quantile(0.1)),
                "util_p90": float(u.quantile(0.9)), "mem_mib_max": float(d.mem.max())}


def cmd_generate(a) -> int:
    """Stage A (pose, render, search crop, correspondences) in --workers forked CPU processes, in index order; the generator in this
    process on batches of --batch; stage B (sensor) and the shard writer here. --workers 0 = all serial in this process."""
    import multiprocessing as mp

    import cv2

    from geoloc.synth.engine import ShardWriter, run_generator, stage_a, stage_b
    global _CTX
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    bp = out / f"blocks_{a.map}.parquet"
    ctx = context(a, pd.read_parquet(bp) if bp.exists() else None)
    if not bp.exists():
        ctx.blocks.to_parquet(bp)
    tag = f"{a.map}-{a.split}-{a.start:07d}"
    if a.wait_for_bench:
        wait_for_bench()
    w = ShardWriter(out, tag, a.shard_size, ctx.cfg.search_jpeg_quality)
    jobs = [(a.split, i) for i in range(a.start, a.start + a.n)]
    _CTX = ctx                                         # workers inherit it (fork) before the generator touches CUDA
    pool = None
    if a.workers > 0:
        cv2.setNumThreads(1)
        pool = mp.get_context("fork").Pool(a.workers, initializer=cv2.setNumThreads, initargs=(1,))
        it = pool.imap(_stage_a, jobs, chunksize=2)
    else:
        it = (stage_a(ctx, *j) for j in jobs)
    gpu = GpuLog(out / f"gpu_{tag}.csv") if a.gpu_log else None
    t0, done, gen_s, wait_s = time.time(), 0, 0.0, 0.0
    batch = []

    def flush():
        nonlocal gen_s
        t = time.perf_counter()
        lws = run_generator(ctx, [b["gen_in"] for b in batch], [b["meta"]["style"]["condition"] for b in batch])
        dt = time.perf_counter() - t
        gen_s += dt
        for b, lw in zip(batch, lws):
            w.add(stage_b(ctx, b, lw, dt / len(batch)))
        batch.clear()

    while True:
        t = time.perf_counter()
        b = next(it, None)
        wait_s += time.perf_counter() - t
        if b is None:
            break
        batch.append(b)
        done += 1
        if len(batch) == a.batch:
            flush()
        if done % 100 == 0:
            el = time.time() - t0
            print(f"{done}/{a.n} {el:.0f} s ({3600 * done / el:.0f} samples/h)", flush=True)
    if batch:
        flush()
    if pool is not None:
        pool.close()
        pool.join()
    man = w.close()
    el = time.time() - t0
    gpu_info = gpu.close() if gpu else {}
    man.to_parquet(out / f"manifest_{tag}.parquet")
    shards = sorted(out.glob(f"{tag}-*.tar"))
    nbytes = sum(p.stat().st_size for p in shards)
    info = {"map": a.map, "split": a.split, "start": a.start, "n": a.n, "workers": a.workers, "batch": a.batch, "seconds": el,
            "samples_per_hour": 3600 * a.n / el, "generator_seconds": gen_s, "main_wait_for_workers_seconds": wait_s, "gpu": gpu_info,
            "bytes": nbytes, "bytes_per_100k": nbytes / a.n * 1e5, "shards": [p.name for p in shards], "commit": commit(),
            "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(ctx.cfg).items() if k != "dem_tiles"},
            "levels_n_real_dev_frames": len(ctx.levels) if ctx.cfg.real_stats == "real" else 0, "real_stats": ctx.cfg.real_stats, "camera": ctx.camera.as_dict(),
            "median_stage_s": {c: float(man[c].median()) for c in man.columns if c.startswith("t_")}}
    (out / f"run_{tag}.json").write_text(json.dumps(info, indent=1, default=str))
    print(json.dumps({k: info[k] for k in ("n", "workers", "batch", "seconds", "samples_per_hour", "generator_seconds",
                                           "main_wait_for_workers_seconds", "gpu", "bytes_per_100k", "median_stage_s")}, indent=1))
    return 0


def perturb_metadata(md: pd.DataFrame, heading_deg, alt_frac, seed: int):
    """In place: the REPORTED yaw += s * U(heading_deg) and alt *= 1 + s * U(alt_frac) (s = a random sign each), as the organiser's metadata
    may be off; the truth (lat/lon_gtruth, the render) is unchanged. Returns the per-frame table (true, reported) or None when both are off.
    Not in metadata.csv: the harness sends every non-_gtruth column to the pipeline."""
    if not heading_deg and not alt_frac:
        return None
    rng = np.random.default_rng([int(seed), 7])
    n = len(md)
    out = pd.DataFrame({"filename": md.filename, "yaw_true": md.yaw.astype(float), "alt_true": md.alt.astype(float)})
    dh = rng.choice([-1.0, 1.0], n) * rng.uniform(*heading_deg, n) if heading_deg else np.zeros(n)
    da = rng.choice([-1.0, 1.0], n) * rng.uniform(*alt_frac, n) if alt_frac else np.zeros(n)
    md["yaw"] = [f"{v:.4f}" for v in (out.yaw_true + dh) % 360.0]
    md["alt"] = [f"{v:.2f}" for v in out.alt_true * (1.0 + da)]
    return out.assign(yaw_reported=md.yaw.astype(float), alt_reported=md.alt.astype(float), d_heading_deg=dh, d_alt_frac=da)


def kit_row(m: dict, truth: str = "ground") -> dict:
    """One sample's metadata.csv row in the organiser's schema (cmd_export_kit; also the preprocessing pipeline's kits). truth: ground
    (lat/lon_gtruth = the image-centre ground point G) | camera (the camera position). Columns starting with _ are bookkeeping."""
    from geoloc.geometry.crs import utm_to_latlon
    if truth not in ("ground", "camera"):
        raise ValueError(f"truth must be ground | camera, got {truth!r}")
    tl, tn = ("lat", "lon") if truth == "camera" else ("G_lat", "G_lon")
    p, K, dist = m["pose"], m["camera"]["K"], m["camera"]["dist"]
    plat, plon = utm_to_latlon(m["search"]["prior_en"][0], m["search"]["prior_en"][1], m["epsg"])
    z_cam_ground = p["C_enz"][2] - p["h_agl"]
    return {"filename": f"{m['key']}.png", "lat_sc": f"{float(plat):.8f}", "lon_sc": f"{float(plon):.8f}",
            "lat_gtruth": f"{p[tl]:.8f}", "lon_gtruth": f"{p[tn]:.8f}", "alt": f"{p['h_agl']:.2f}",
            "alt_takeoff_pt_dem": f"{z_cam_ground:.2f}", "yaw": f"{p['yaw'] % 360:.4f}", "pitch": f"{p['pitch'] % 360:.4f}",
            "roll": f"{p['roll'] % 360:.4f}", "cam_fx": K[0][0], "cam_fy": K[1][1], "cam_cx": K[0][2], "cam_cy": K[1][2],
            "cam_k1": dist[0], "cam_k2": dist[1], "cam_k3": dist[4] if len(dist) > 4 else 0.0, "cam_p1": dist[2],
            "cam_p2": dist[3], "_split": m["split"], "_condition": m["style"]["condition"],
            "_inverted": m["sensor"]["inverted"], "_map": m["map"]}


def cmd_export_kit(a) -> int:
    """Synthetic shards -> a kit the pipeline / eval harness reads: images/<key>.png (the uint16 thermal frame) and metadata.csv in the
    organiser's schema; lat_sc, lon_sc = the sample's search prior (uniform in the prior disc), lat_gtruth, lon_gtruth = the image-centre
    ground point G (--truth ground, default) or the camera position (--truth camera: the convention of the organiser labels and of the
    pipeline's answer, the PnP camera centre; use it to score / train on the kit); alt = h_agl and alt_takeoff_pt_dem = the DEM under the camera (so alt + takeoff - DEM(ground) is right in both the flat
    and the DEM height model of geoloc.geometry.dem_height); pitch / roll wrapped to [0, 360) like the organiser's metadata. Also a split
    table (every frame dev) and the dataset yaml (preprocess / models of --like)."""
    import cv2
    import yaml

    from geoloc.synth.engine import read_shard
    kit = Path(a.out)
    (kit / "images").mkdir(parents=True, exist_ok=True)
    truth = getattr(a, "truth", "ground")
    tl = "lat" if truth == "camera" else "G_lat"
    rows = []
    for d in a.shards:
        for sh in sorted(Path(d).glob("*.tar")):
            for s in read_shard(sh):
                m = s["meta"]
                if a.split and m["split"] not in a.split:
                    continue
                row = kit_row(m, truth)
                cv2.imwrite(str(kit / "images" / row["filename"]), s["thermal"])
                rows.append(row)
    md = pd.DataFrame(rows).sort_values("filename").reset_index(drop=True)
    pert = perturb_metadata(md, a.perturb_heading_deg, a.perturb_alt_frac, a.perturb_seed)
    if pert is not None:
        pert.to_csv(kit / "perturbation.csv", index=False)
    md.drop(columns=[c for c in md.columns if c.startswith("_")]).to_csv(kit / "metadata.csv", index=False)
    info = md[["filename", "_split", "_condition", "_inverted", "_map", "alt"]].rename(columns=lambda c: c.lstrip("_"))
    info.assign(split="dev", engine_split=info["split"]).to_parquet(kit / "split.parquet")
    like = yaml.safe_load((REPO / a.like).read_text())
    n = len(md)
    ds = {"name": a.name, "dataset": str(kit), "metadata": str(kit / "metadata.csv"), "prior": {"radius_m": 5000, "seed": 0},
          "preprocess": like["preprocess"], "models": like["models"], "split_table": str(kit / "split.parquet"),
          "frames": {"dev": {"split": "dev", "count": n}, "all": {"count": n}},
          "altitude_bands_m": like.get("altitude_bands_m"), "truth_candidate_sigma": like.get("truth_candidate_sigma", 8)}
    head = (f"# Synthetic eval kit (scripts/synth_engine.py export-kit, commit {commit()}): {n} samples of {sorted(md._split.unique())} blocks from\n"
            f"# {', '.join(str(x) for x in a.shards)}. lat_sc/lon_sc = the engine's search prior; preprocess / models as {a.like};\n"
            f"# lat/lon_gtruth = the {'camera position' if tl == 'lat' else 'image-centre ground point'}.\n")
    out_yaml = REPO / "configs/datasets" / f"{a.name}.yaml"
    out_yaml.write_text(head + yaml.safe_dump(ds, sort_keys=False))
    print(f"{kit}: {n} frames; {out_yaml}")
    print(info.groupby(["map", "split", "condition"]).size().to_string())
    return 0


def cmd_thermal_check(a) -> int:
    """Raster checks of a thermal map against the map's PAN (single process): self-description (tags = provenance), CRS / GSD / bounds vs
    the PAN manifest, coverage, per-tile polarity r and gradient phase-correlation shift, value statistics, a side-by-side preview."""
    import cv2

    from geoloc.offline.map_store import PreparedMap
    from geoloc.synth.engine import EngineConfig
    from geoloc.synth.thermal_map import ThermalRaster, check_alignment, describe
    cfg = EngineConfig.load(CFG, a.map)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    man = json.loads((cfg.map_dir / "manifest.json").read_text())
    b = man["bounds_utm"]
    bounds = (b["left"], b["bottom"], b["right"], b["top"])
    info = {"describe": describe(a.thermal_map), "pan_map": {"dir": str(cfg.map_dir), "epsg": man["epsg"], "gsd_m": man["gsd_m"], "bounds": bounds}}
    tr = ThermalRaster(a.thermal_map, cfg.epsg, tuple(a.scale) if a.scale else None)
    info["reader"] = {"lo": tr.lo, "hi": tr.hi, "native_gsd_in_map_crs": tr.native_gsd, "src_epsg": tr.src_epsg}
    gray = PreparedMap(cfg.map_dir, kind="gray")
    res = check_alignment(tr, gray, bounds, a.gsd, a.tile)
    res["tiles"].to_parquet(out / "tiles.parquet")
    info["alignment"] = res["summary"]
    g = max(a.preview_gsd, (bounds[2] - bounds[0]) / 2000)
    pt, pp = tr.read(bounds, g), gray.read(bounds, g, resampling="average")
    prev = np.concatenate([np.where(pp.valid, pp.data[0], 0), np.full((pp.valid.shape[0], 8), 255, np.uint8), np.where(pt.valid, pt.data[0], 0)], 1)
    cv2.imwrite(str(out / "preview_pan_vs_thermal.jpg"), prev, [cv2.IMWRITE_JPEG_QUALITY, 85])
    info["preview"] = {"gsd_m": g, "path": str(out / "preview_pan_vs_thermal.jpg")}
    (out / "thermal_check.json").write_text(json.dumps(info, indent=1, default=str))
    print(json.dumps({k: info[k] for k in ("reader", "alignment")}, indent=1, default=str))
    print(json.dumps({k: info["describe"][k] for k in ("crs", "gsd", "width", "height", "dtypes", "nodata", "overviews", "tags", "band_tags",
                                                       "descriptions")}, indent=1, default=str))
    return 0


def to_u8(a: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(a, [1, 99])
    return np.clip((a.astype(np.float32) - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)


def cmd_check(a) -> int:
    import cv2

    from geoloc.synth import render as RD
    from geoloc.synth.engine import read_shard
    out = Path(a.out)
    shards = sorted(out.glob("*.tar"))
    res, n, tiles = [], 0, []
    for sh in shards:
        for s in read_shard(sh):
            m = s["meta"]
            p = m["pose"]
            cam = RD.Camera(np.array(m["camera"]["K"]), np.array(m["camera"]["dist"]), m["camera"]["width"], m["camera"]["height"])
            R = RD.cam_to_world(p["yaw"], p["pitch"], p["roll"], p["grid_convergence_deg"])
            left, top, g = m["search"]["bounds"][0], m["search"]["bounds"][3], m["search"]["gsd_m"]
            ok = s["corr_ok"]
            enz = s["corr_enz"][ok].astype(np.float64)
            E, N, Z = left + enz[:, 0], top - enz[:, 1], enz[:, 2]
            gu, gv = RD.pixel_grid(cam.width, cam.height, 8)
            uv = RD.project(cam, R, p["C_enz"], np.stack([E, N, Z], -1))
            d_frame = np.hypot(uv[:, 0] - gu[ok], uv[:, 1] - gv[ok])
            px = s["corr_px"][ok]
            d_map = np.hypot(px[:, 0] - (enz[:, 0] / g - 0.5), px[:, 1] - (enz[:, 1] / g - 0.5))
            res.append({"key": m["key"], "n_ok": int(ok.sum()), "frame_px_max": float(d_frame.max()), "frame_px_median": float(np.median(d_frame)),
                        "map_px_max": float(d_map.max()), "h_agl": p["h_agl"]})
            if len(tiles) < a.montage:
                th, pan = to_u8(s["thermal"]), s["pan"]
                ov = cv2.merge([pan, th, pan])                                  # magenta = PAN view, green = thermal
                gx = (s["corr_px"][..., 0]).astype(np.float32)
                gy = (s["corr_px"][..., 1]).astype(np.float32)
                back = cv2.remap(s["search"], cv2.resize(gx, (cam.width, cam.height)), cv2.resize(gy, (cam.width, cam.height)), cv2.INTER_LINEAR)
                row = np.concatenate([cv2.cvtColor(th, cv2.COLOR_GRAY2BGR), cv2.cvtColor(pan, cv2.COLOR_GRAY2BGR),
                                      cv2.cvtColor(back, cv2.COLOR_GRAY2BGR), ov], axis=1)
                cv2.putText(row, f"{m['key']} h {p['h_agl']:.0f} m {m['style']['condition']}{' inv' if m['sensor']['inverted'] else ''}",
                            (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
                tiles.append(row)
            n += 1
            if a.n and n >= a.n:
                break
        if a.n and n >= a.n:
            break
    r = pd.DataFrame(res)
    r.to_parquet(out / "check_residuals.parquet")
    if tiles:
        cols = 2
        rows = [np.concatenate(tiles[i:i + cols] + [np.zeros_like(tiles[0])] * (cols - len(tiles[i:i + cols])), axis=1)
                for i in range(0, len(tiles), cols)]
        cv2.imwrite(str(out / "montage.jpg"), np.concatenate(rows, axis=0), [cv2.IMWRITE_JPEG_QUALITY, 85])
    runs = [json.loads(p.read_text()) for p in sorted(out.glob("run_*.json"))]
    print(f"samples {len(r)}; correspondence points {int(r.n_ok.sum())}; reprojection (frame px): median of medians "
          f"{r.frame_px_median.median():.2e}, max {r.frame_px_max.max():.2e}; map px max {r.map_px_max.max():.2e}")
    for u in runs:
        print(f"  {u['map']} {u['split']} start {u['start']}: {u['n']} samples in {u['seconds']:.0f} s = {u['samples_per_hour']:.0f} samples/h; "
              f"{u['bytes'] / 1e6:.1f} MB -> {u['bytes_per_100k'] / 1e9:.1f} GB per 100k; median stage s {u['median_stage_s']}")
    print(f"montage: {out / 'montage.jpg'} (thermal | rendered PAN view | search crop warped by the correspondences | overlay)")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("weights")
    p = sub.add_parser("blocks")
    p.add_argument("--map", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("generate")
    p.add_argument("--map", required=True)
    p.add_argument("--split", choices=["train", "val", "test", "all"], required=True,
                   help="all = the whole map (every block, no forced-test redraws / masking: a gate or model fitted on the map itself)")
    p.add_argument("--real-stats", choices=["real", "parametric"],
                   help="attitudes + sensor levels: real dev frames of both sets (config default) or parametric draws (no real frame read)")
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--shard-size", type=int, default=1000)
    p.add_argument("--generator", choices=["r7", "thermal_map", "none"])
    p.add_argument("--thermal-map", help="thermal raster for --generator thermal_map (overrides the config's maps.<map>.thermal_map)")
    p.add_argument("--thermal-map-condition", choices=["day", "night"], help="the raster's style, recorded per sample")
    p.add_argument("--seed", type=int)
    p.add_argument("--search-jpeg-quality", type=int, help="0 = PNG (config default); e.g. 90 = JPEG")
    p.add_argument("--alt-min", type=float, help="AGL range override (log-uniform), e.g. one altitude band of an eval set; with --alt-max")
    p.add_argument("--alt-max", type=float)
    p.add_argument("--workers", type=int, default=0, help="CPU processes for stage A (0 = serial in this process)")
    p.add_argument("--batch", type=int, default=16, help="generator batch size")
    p.add_argument("--gpu-log", action="store_true", help="sample nvidia-smi utilisation into gpu_<tag>.csv and the run json")
    p.add_argument("--wait-for-bench", action="store_true", help="wait until no bench run is active before starting")
    p = sub.add_parser("export-kit")
    p.add_argument("--shards", nargs="+", required=True)
    p.add_argument("--out", required=True, help="kit folder (on the SSD)")
    p.add_argument("--name", required=True, help="dataset name, e.g. syn_eval_high (configs/datasets/<name>.yaml is written)")
    p.add_argument("--like", required=True, help="real dataset yaml whose preprocess / models to use, e.g. configs/datasets/ideaforge_high_w8b.yaml")
    p.add_argument("--split", nargs="*", help="keep only these engine splits (default all)")
    p.add_argument("--truth", choices=("ground", "camera"), default="ground",
                   help="lat/lon_gtruth: the image-centre ground point (default) or the camera position (the organiser-label convention)")
    p.add_argument("--perturb-heading-deg", type=float, nargs=2, metavar=("LO", "HI"),
                   help="reported yaw off by +-U(LO, HI) deg (random sign); the truth is unchanged; per frame in <out>/perturbation.csv")
    p.add_argument("--perturb-alt-frac", type=float, nargs=2, metavar=("LO", "HI"), help="reported alt x (1 +- U(LO, HI)), e.g. 0.05 0.10")
    p.add_argument("--perturb-seed", type=int, default=0)
    p = sub.add_parser("thermal-check")
    p.add_argument("--map", required=True)
    p.add_argument("--thermal-map", required=True)
    p.add_argument("--out", required=True, help="report folder (on the SSD)")
    p.add_argument("--gsd", type=float, default=8.0, help="check GSD (m)")
    p.add_argument("--tile", type=float, default=2000.0, help="tile side (m)")
    p.add_argument("--preview-gsd", type=float, default=32.0)
    p.add_argument("--scale", type=float, nargs=2, help="raster values lo hi -> 0..255 (non-uint8 rasters)")
    p = sub.add_parser("check")
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=0)
    p.add_argument("--montage", type=int, default=16)
    a = ap.parse_args(argv)
    return {"weights": cmd_weights, "blocks": cmd_blocks, "generate": cmd_generate, "export-kit": cmd_export_kit, "thermal-check": cmd_thermal_check, "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
