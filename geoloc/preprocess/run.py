"""`code/preprocess`: the released map -> everything `code/run serve` reads from /data/preprocess (SPEC section 4; submission plan stage S4).

    /data/map/**/*.tif      every GeoTIFF is a scene: 1-band uint16 (the final Cartosat-3 pan map, 11 bit), or 8-bit gray / RGB
    /data/models/           DINOv2 weights (torch hub layout, TORCH_HOME=/data/models/torch)
    /data/code/config.yaml  the frozen pipeline config (features, coarse levels, verify GSD, preprocess)

writes

    /data/preprocess/features/         O3/O4: DINOv2 + PCA feature grid at every cell size the coarse search uses (8 and 16 m), .npy memmaps
    /data/preprocess/features.stats/   the map statistics (mean, sigma, covariance per level) the query transform needs (CORAL)
    /data/preprocess/map/              the gray map the verify stage reads (the verify GSD level of the 0.30 m UTM mosaic, a small COG)
    /data/preprocess/manifest.json     what was built from what (deterministic: no times, no work paths)
    /data/preprocess/preprocess.log    the log (a failure is always explained here, then the exit status is 1)

Steps: 1 inspect the scenes, 2 per-scene valid-pixel percentile stretch to 8 bit, 3 mosaic on one UTM grid (first scene, the one with the most valid area, wins in an overlap) and
build the 0.30 m COG with overviews (scratch folder /data/preprocess/.work, removed at the end), 4 encode the features, 5 map statistics,
6 the small serve map, 7 manifest and self-check.

Automatic and repeatable: no arguments, no network, constant seeds (the PCA sample, torch), deterministic algorithms. Same inputs give the same
arrays (checked by tests/test_preprocess.py on a small synthetic map). Environment (all optional): UAVLOC_DATA replaces /data (tests on a
development machine), PREPROCESS_RESUME=1 continues an interrupted run (skips stages whose output and fingerprint match; the default is a
clean start), PREPROCESS_KEEP_WORK=1 keeps the scratch folder.
"""

import hashlib
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

DEFAULTS = {"stretch_percentiles": [2, 98]}
THREADS = 4                       # math threads (BLAS / torch CPU), a constant on purpose: a reduction's rounding depends on the thread count
OUTPUTS = ("features", "features.stats", "map", "manifest.json", ".work")


class Log:
    """Every line goes to preprocess.log and to stderr, flushed at once (a killed run still has its log)."""

    def __init__(self, path: Path, append: bool = False):
        self.path = path
        self.f = open(path, "a" if append else "w", buffering=1, encoding="utf-8")
        self.t0 = time.time()

    def __call__(self, msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')} +{time.time() - self.t0:7.0f}s] {msg}"
        self.f.write(line + "\n")
        sys.stderr.write(line + "\n")
        sys.stderr.flush()


def dir_bytes(p: Path) -> int:
    return sum(f.stat().st_size for f in Path(p).rglob("*") if f.is_file())


def fingerprint(scenes, cfg_text: str) -> str:
    """What a stage's output depends on: the scene files (names, sizes) and the frozen config."""
    h = hashlib.sha256(cfg_text.encode())
    for s in scenes:
        h.update(f"{s.path.name}:{s.path.stat().st_size}".encode())
    return h.hexdigest()[:16]


def environment_report(log, pre: Path) -> None:
    import numpy
    import rasterio
    import torch
    free = shutil.disk_usage(pre).free / 2**30
    log(f"python {sys.version.split()[0]} | numpy {numpy.__version__} | torch {torch.__version__} | rasterio {rasterio.__version__} (GDAL {rasterio.__gdal_version__})")
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        log(f"GPU {p.name}, {p.total_memory / 2**30:.0f} GiB; free disk where the output goes: {free:.0f} GiB")
    else:
        log(f"NO GPU: the encoder runs on the CPU (very slow); free disk: {free:.0f} GiB")


def run(paths, log, resume: bool = False) -> dict:
    t_all = time.time()
    pre, work = Path(paths.preprocess), Path(paths.preprocess) / ".work"
    from geoloc.serve import determinism
    determinism.prepare_environment()
    determinism.fix_threads(THREADS, log)
    os.environ.setdefault("TORCH_HOME", os.path.join(paths.models, "torch"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import yaml

    from geoloc.coarse.levels import levels_needed
    from geoloc.coarse import stats as map_stats
    from geoloc.coarse.stats import load_map_stats
    from geoloc.offline.features import Dinov2Encoder, available_levels, load_feature_level, write_feature_grids
    from geoloc.offline.map_store import PreparedMap
    from geoloc.preprocess import mosaic, scenes as S

    from geoloc.provenance import git_version
    code_commit = git_version(short=False)                     # full commit; a built code/ names it in BUILD_INFO.json (no git in the container)
    from geoloc.preprocess import provenance as prov
    model_hashes = prov.model_files(paths.models)                # only what this program reads (models/torch): see geoloc/preprocess/provenance.py
    log(f"code {code_commit}; preprocess models (models/torch): {len(model_hashes)} files, list sha256 {prov.list_sha256(model_hashes)[:16]}")
    cfg_path = Path(paths.code) / "config.yaml"
    cfg_text = cfg_path.read_text()
    cfg = yaml.safe_load(cfg_text)
    pcfg = {**DEFAULTS, **(cfg.get("preprocess") or {})}
    fcfg = dict(cfg["features"])
    mcfg = dict(cfg["map_prep"])
    mcfg["src_nodata"] = None
    mcfg["record_times"] = fcfg["record_times"] = False      # no clock value in a stored file: same inputs, same bytes (times stay in preprocess.log)
    levels = levels_needed(cfg["coarse"])
    use_dim = cfg["coarse"].get("use_dim")
    patch_px = int(fcfg["model"]["patch_px"])
    vcfg = cfg["verify"]
    serve_gsd = float(vcfg["gsd_m"]) if vcfg.get("gsd_mode", "fixed") in ("fixed", "floor") else None     # floor: never finer than gsd_m
    max_gsd = max([c / patch_px for c in levels] + [serve_gsd or mcfg["gsd_m"]])
    environment_report(log, pre)

    # 1. scenes
    files = S.find_scenes(paths.map)
    if not files:
        raise FileNotFoundError(f"no GeoTIFF (*.tif, *.tiff) under {paths.map}")
    scenes = [S.inspect(f) for f in files]
    for s in scenes:
        log(f"scene {s.path.name}: {s.width} x {s.height} px, {s.count} band(s) {s.dtype}, EPSG:{s.epsg}, {s.res[0]:.3f} m, nodata {s.nodata}, {s.path.stat().st_size / 2**30:.2f} GiB")
    fp = fingerprint(scenes, cfg_text)
    marker = work / "stage_map.json"
    full_dir = work / "map_full"

    # 2+3. stretch, mosaic, 0.30 m COG
    if resume and marker.exists() and json.loads(marker.read_text()).get("fp") == fp and (full_dir / "manifest.json").exists():
        log("map stage: found finished output with the same fingerprint (PREPROCESS_RESUME): skipped")
        done = {d["file"]: d for d in json.loads(marker.read_text())["scenes"]}
        for s in scenes:
            st = done[s.path.name]
            s.lo, s.hi, s.n_valid, s.valid_px = st["stretch_lo"], st["stretch_hi"], st["n_valid_px"], st["valid_px"]
        scenes = S.order_scenes(scenes)
        log("mosaic order (largest valid area first): " + ", ".join(f"{s.path.name} ({s.valid_area_m2 / 1e6:.2f} km2)" for s in scenes))
    else:
        t = time.time()
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        for i, s in enumerate(scenes):
            S.stretch_scene(s, work, i, tuple(pcfg["stretch_percentiles"]), log)
        log(f"stretch done in {time.time() - t:.0f} s")
        scenes = S.order_scenes(scenes)
        log("mosaic order (largest valid area first): " + ", ".join(f"{s.path.name} ({s.valid_area_m2 / 1e6:.2f} km2)" for s in scenes))
        t = time.time()
        mosaic.build_full_map(scenes, full_dir, work, mcfg, max_gsd, site="map", log=log)
        for s in scenes:
            if s.stretched is not None:
                s.stretched.unlink(missing_ok=True)
        marker.write_text(json.dumps({"fp": fp, "scenes": [s.describe() for s in scenes]}))
        log(f"mosaic + COG done in {time.time() - t:.0f} s, {dir_bytes(full_dir) / 2**30:.2f} GiB")
    full = json.loads((full_dir / "manifest.json").read_text())
    log(f"map: EPSG:{full['epsg']}, {full['width']} x {full['height']} px at {full['gsd_m']} m, overviews {[o['factor'] for o in full['overviews']]}")

    # 4. features
    feats = pre / "features"
    t = time.time()
    import torch
    determinism.configure_torch(log)
    enc = Dinov2Encoder(fcfg["model"], fp16=fcfg["fp16"])
    desc = enc.describe(fcfg["model"])
    log(f"encoder {desc['name']} on {desc['device']} fp16={desc['fp16']} weights {str(desc['weights_sha256'])[:12]}")
    pm = PreparedMap(full_dir, kind=fcfg.get("map_kind", "rgb"), num_threads=fcfg["read_threads"])
    todo = [c for c in levels if not (resume and c in available_levels(feats))]
    if todo:
        torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
        write_feature_grids(pm, enc, fcfg, feats, desc, cell_sizes=todo, seed=int(cfg.get("seed", 0)), log=log, overwrite=resume)
    log(f"features done in {time.time() - t:.0f} s" + (f", peak VRAM {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB" if torch.cuda.is_available() else ""))
    del enc

    # 5. map statistics, exactly as the Locator will load them
    t = time.time()
    map_stats._STATS.clear()                                  # the per-process cache must not stand in for the file that serve will read
    for c in levels:
        st = load_map_stats(load_feature_level(feats, c, use_dim=use_dim))
        log(f"map statistics {c:g} m: {st.n_cells} cells, {st.mu.shape[0]} dims -> {st.file}")
    log(f"statistics done in {time.time() - t:.0f} s")

    # 6. the map the verify stage reads
    t = time.time()
    serve_dir = pre / "map"
    shutil.rmtree(serve_dir, ignore_errors=True)
    if serve_gsd is None:
        shutil.copytree(full_dir, serve_dir)
        sm = full
    else:
        sm = mosaic.derive_serve_map(full_dir, serve_dir, serve_gsd, mcfg, log)
    log(f"serve map: {sm['width']} x {sm['height']} px at {sm['gsd_m']:.4f} m, {dir_bytes(serve_dir) / 2**20:.0f} MiB, {time.time() - t:.0f} s")

    # 7. manifest + self-check
    check = PreparedMap(serve_dir, kind=vcfg.get("map_kind", "gray"))
    b = check.bounds
    w = check.read(((b[0] + b[2]) / 2 - 300, (b[1] + b[3]) / 2 - 300, (b[0] + b[2]) / 2 + 300, (b[1] + b[3]) / 2 + 300), float(sm["gsd_m"]))
    man = {"format": 1, "scenes": [s.describe() for s in scenes], "overlap_rule": "first scene (largest valid area first, ties by relative path) wins where it has data",
           "stretch_percentiles": pcfg["stretch_percentiles"], "map": {"epsg": full["epsg"], "gsd_m": full["gsd_m"], "width": full["width"], "height": full["height"],
                                                                    "bounds_utm": full["bounds_utm"], "bands_in": full.get("bands_in")},
           "serve_map": {"gsd_m": sm["gsd_m"], "width": sm["width"], "height": sm["height"]},
           "features": {"levels_m": levels, "pca_dim": fcfg["pca_dim"], "model": desc["name"], "weights_sha256": desc["weights_sha256"],
                        "seed": int(cfg.get("seed", 0)), "map_kind": fcfg.get("map_kind", "rgb")},
           "config_sha256": hashlib.sha256(cfg_text.encode()).hexdigest(),       # the whole file, information only: staleness uses config.sha256 below
           **prov.record(paths.code, paths.models, cfg, code_commit, model_hashes)}
    (pre / "manifest.json").write_text(json.dumps(man, indent=1, sort_keys=True))
    if os.environ.get("PREPROCESS_KEEP_WORK") != "1":
        shutil.rmtree(work, ignore_errors=True)
    log(f"self-check: serve map window valid {float(w.valid.mean()):.0%}; output {dir_bytes(pre) / 2**30:.2f} GiB "
        f"(features {dir_bytes(feats) / 2**30:.2f}, map {dir_bytes(serve_dir) / 2**30:.2f}); total {time.time() - t_all:.0f} s")
    log("PREPROCESS OK")
    return man


def main(argv=None) -> int:
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = str(THREADS)                             # before numpy / torch are imported (run() pins the loaded libraries as well)
    from geoloc.serve.server import Paths
    paths = Paths()
    pre = Path(paths.preprocess)
    resume = os.environ.get("PREPROCESS_RESUME") == "1"
    if pre.is_symlink() and not pre.exists():
        sys.stderr.write(f"PREPROCESS FAILED before the log could be opened: {pre} is a symlink to {os.readlink(pre)}, which does not exist "
                         "(is the drive it is on mounted?)\n")
        return 1
    try:
        pre.mkdir(parents=True, exist_ok=True)
        if not resume:
            for name in OUTPUTS:                                 # a clean start: only the outputs of this program are removed
                p = pre / name
                shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)
        log = Log(pre / "preprocess.log", append=resume)
    except Exception as e:                                       # noqa: BLE001 - nowhere to write a log
        sys.stderr.write(f"PREPROCESS FAILED before the log could be opened: {type(e).__name__}: {e}\n")
        return 1
    try:
        log(f"preprocess start: map {paths.map}, models {paths.models}, output {paths.preprocess}, resume={resume}")
        run(paths, log, resume)
        return 0
    except BaseException as e:                                   # noqa: BLE001 - every failure ends in the log
        log(f"PREPROCESS FAILED: {type(e).__name__}: {e}\n{traceback.format_exc()}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
