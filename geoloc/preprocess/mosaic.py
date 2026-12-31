"""All scenes -> ONE map: UTM, square 0.30 m pixels, a Cloud-Optimized GeoTIFF with the overviews the pipeline reads; then the small map for serve.

Same recipe as O1 (geoloc.offline.map_prep: Lanczos warp window by window, validity from the warper's alpha band, deflate COG, average
overviews), generalised to several scenes:

  * the target grid covers the union of the scenes in ONE UTM zone (the zone of the centre of the union), aligned to whole multiples of
    the pixel size, so the same scenes always give the same grid;
  * a scene is warped window by window onto that grid; where scenes overlap, the FIRST scene of the list (run.py orders it: most valid ground area first, ties by
    relative path) wins wherever it has data, the next scene only fills what is still empty. A fixed rule, nothing depends on the order of anything else. There is no blending
    and no registration: two neighbouring scenes can be a few metres apart (the reference-2 scenes are 2.8 m), so a seam can show that
    jump;
  * 1-band maps stay 1 band (the gray map IS the map); 3-band maps get a gray copy (Rec.601, as O1).

`derive_serve_map` then keeps the one overview level the verify stage reads (config verify.gsd_m, 1.2 m = 16x fewer pixels than the 0.30 m
map) as a small COG of its own: PreparedMap.read at that GSD returns exactly the values it returned from the overview of the big file.
"""

import json
import math
from pathlib import Path

import numpy as np
import rasterio
from rasterio import Affine
from rasterio.enums import Resampling
from rasterio.shutil import copy as rio_copy
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds
from rasterio.windows import Window

from geoloc.geometry.crs import utm_epsg
from geoloc.offline.map_prep import LUMA, build_manifest, build_overviews, windows

FULL = "map_gray.tif"


def union_grid(scenes, gsd_m: float):
    """(epsg, transform, width, height, utm_bounds_per_scene) of the target grid covering all scenes."""
    ll = [transform_bounds(s.crs_wkt, "EPSG:4326", *s.bounds, densify_pts=101) for s in scenes]
    west, south = min(b[0] for b in ll), min(b[1] for b in ll)
    east, north = max(b[2] for b in ll), max(b[3] for b in ll)
    epsg = utm_epsg((west + east) / 2, (south + north) / 2)
    per = [transform_bounds(s.crs_wkt, f"EPSG:{epsg}", *s.bounds, densify_pts=101) for s in scenes]
    left, bottom = math.floor(min(b[0] for b in per) / gsd_m) * gsd_m, math.floor(min(b[1] for b in per) / gsd_m) * gsd_m
    right, top = math.ceil(max(b[2] for b in per) / gsd_m) * gsd_m, math.ceil(max(b[3] for b in per) / gsd_m) * gsd_m
    return epsg, Affine(gsd_m, 0.0, left, 0.0, -gsd_m, top), round((right - left) / gsd_m), round((top - bottom) / gsd_m), per


def _profile(epsg, transform, width, height, count, cfg):
    return dict(driver="GTiff", dtype="uint8", count=count, width=width, height=height, crs=f"EPSG:{epsg}", transform=transform, tiled=True,
                blockxsize=cfg["block_px"], blockysize=cfg["block_px"], compress="deflate", predictor=2, BIGTIFF="IF_SAFER", interleave="pixel",
                photometric="RGB" if count == 3 else "MINISBLACK")


def warp_scenes(scenes, tmp_path, epsg, transform, width, height, per_bounds, count_out: int, cfg: dict, log=print) -> None:
    """Warp every scene onto the grid, window by window, into one tiled GeoTIFF (+ mask). First scene with data wins."""
    extras = {"NUM_THREADS": "ALL_CPUS", "UNIFIED_SRC_NODATA": "YES"}
    srcs, vrts = [], []
    try:
        for s in scenes:
            src = rasterio.open(s.source_8bit)
            srcs.append(src)
            nodata = 0 if s.needs_stretch else s.nodata_value
            vrts.append(WarpedVRT(src, crs=f"EPSG:{epsg}", transform=transform, width=width, height=height,
                                  resampling=Resampling[cfg["resampling"]], add_alpha=True, warp_mem_limit=cfg["warp_mem_mb"],
                                  warp_extras=extras, src_nodata=nodata))
        n_win = -(-width // cfg["window_px"]) * -(-height // cfg["window_px"])
        with rasterio.open(tmp_path, "w", **_profile(epsg, transform, width, height, count_out, cfg)) as dst:
            for i, win in enumerate(windows(width, height, cfg["window_px"])):
                x0 = transform.c + win.col_off * transform.a
                y1 = transform.f + win.row_off * transform.e
                x1, y0 = x0 + win.width * transform.a, y1 + win.height * transform.e
                out = np.zeros((count_out, int(win.height), int(win.width)), np.uint8)
                have = np.zeros((int(win.height), int(win.width)), bool)
                for s, v, b in zip(scenes, vrts, per_bounds):
                    if b[2] <= x0 or b[0] >= x1 or b[3] <= y0 or b[1] >= y1 or have.all():
                        continue
                    n_use = min(s.count, 3)
                    data = v.read(indexes=list(range(1, n_use + 1)) + [v.count], window=win)
                    ok = (data[-1] >= cfg["valid_alpha_min"]) & ~have
                    if not ok.any():
                        continue
                    px = data[:n_use]
                    px = np.repeat(px, 3, axis=0) if (n_use == 1 and count_out == 3) else px
                    out[:, ok] = px[:, ok]
                    have |= ok
                dst.write(out, window=win)
                dst.write_mask(have.astype(np.uint8) * 255, window=win)
                if i % 40 == 0:
                    log(f"  warp: window {i + 1}/{n_win}")
    finally:
        for o in vrts + srcs:
            o.close()


def write_gray(rgb_path, gray_path, cfg) -> None:
    """Gray (Rec.601, as O1) copy of a 3-band temp, same grid and mask."""
    with rasterio.open(rgb_path) as src:
        with rasterio.open(gray_path, "w", **_profile(src.crs.to_epsg(), src.transform, src.width, src.height, 1, cfg)) as dst:
            for win in windows(src.width, src.height, cfg["window_px"]):
                rgb = src.read(window=win).astype(np.float32)
                dst.write(np.clip(np.rint(LUMA[0] * rgb[0] + LUMA[1] * rgb[1] + LUMA[2] * rgb[2]), 0, 255).astype(np.uint8), 1, window=win)
                dst.write_mask(src.read_masks(1, window=win), window=win)


def to_cog(tmp_path, cog_path, cfg, overviews: str = "FORCE_USE_EXISTING") -> None:
    opts = dict(COMPRESS="DEFLATE", PREDICTOR="YES", BLOCKSIZE=cfg["block_px"], OVERVIEWS=overviews, BIGTIFF="IF_SAFER", NUM_THREADS="ALL_CPUS")
    rio_copy(tmp_path, cog_path, driver="COG", **opts)


def overview_factors(cfg: dict, max_gsd_m: float) -> list[int]:
    """The configured overview factors that are needed: a level coarser than max_gsd_m is never read by the pipeline."""
    return [int(f) for f in cfg["overview_factors"] if f * cfg["gsd_m"] <= max_gsd_m * (1 + 1e-6)]


def build_full_map(scenes, out_dir, work_dir, cfg: dict, max_gsd_m: float, site: str = "map", log=print) -> dict:
    """The 0.30 m UTM COG of all scenes in out_dir/map_gray.tif (+ manifest.json in the O1 format); returns the manifest."""
    from geoloc.preprocess.scenes import out_band_count
    out_dir, work_dir = Path(out_dir), Path(work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    count = out_band_count(scenes)
    epsg, transform, width, height, per = union_grid(scenes, cfg["gsd_m"])
    log(f"target grid: EPSG:{epsg}, {width} x {height} px at {cfg['gsd_m']} m ({width * height / 1e9:.1f} Gpx), {count} band(s), "
        f"{len(scenes)} scene(s): {[s.path.name for s in scenes]}")
    tmp_main, tmp_gray = work_dir / "tmp_main.tif", work_dir / "tmp_gray.tif"
    cog_gray = out_dir / FULL
    cog_rgb = out_dir / "map_rgb.tif" if count == 3 else cog_gray       # a 1-band map is its own gray map and its own "rgb" map (repeated 3x on read)
    try:
        with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True, GDAL_NUM_THREADS="ALL_CPUS"):
            log("warping and mosaicking ...")
            warp_scenes(scenes, tmp_main, epsg, transform, width, height, per, count, cfg, log)
            jobs = [(tmp_main, cog_gray)]
            if count == 3:
                log("gray copy ...")
                write_gray(tmp_main, tmp_gray, cfg)
                jobs = [(tmp_main, cog_rgb), (tmp_gray, cog_gray)]
            factors = overview_factors(cfg, max_gsd_m)
            for tmp, cog in jobs:
                log(f"overviews {factors} + COG -> {cog.name} ...")
                build_overviews(tmp, factors, cfg["overview_resampling"])
                to_cog(tmp, cog, cfg)
                tmp.unlink()
    finally:
        for p in (tmp_main, tmp_gray):
            p.unlink(missing_ok=True)
    man = build_manifest(site, [s.path.name for s in scenes], cog_rgb, cog_gray, {**cfg, "src_nodata": None})
    man["bands_in"] = count
    (out_dir / "manifest.json").write_text(json.dumps(man, indent=2))
    return man


def derive_serve_map(full_dir, out_dir, gsd_m: float, cfg: dict, log=print) -> dict:
    """Keep only the overview level at gsd_m (the verify stage's GSD) as a small COG; the full map is then not needed at serve time.
    If the pyramid has no such level the whole map is copied as it is.
    cfg["serve_overview_factors"] (optional, default none): internal overviews of that COG at these factors of gsd_m (e.g.
    [2, 4, 8, 16] = 2.4-19.2 m at 1.2 m), for readers that need it coarser: CFOG at cell / 2 with 32-64 m cells, verify in
    gsd_mode floor at high altitude. Without them such a read averages every 1.2 m pixel of a several-km window."""
    from geoloc.offline.map_store import PreparedMap
    full_dir, out_dir = Path(full_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pm = PreparedMap(full_dir, kind="gray")
    level = next((idx for idx, g in pm.levels if g <= gsd_m * (1 + 1e-6) and g >= gsd_m * 0.99 and idx >= 0), None)
    if level is None:
        log(f"no overview at {gsd_m} m in the pyramid {[round(g, 3) for _, g in pm.levels]}: the full map is kept for serve")
        for f in (FULL, "manifest.json"):
            (out_dir / f).write_bytes((full_dir / f).read_bytes())
        return json.loads((out_dir / "manifest.json").read_text())
    tmp, cog = out_dir / "tmp_serve.tif", out_dir / FULL
    try:
        with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True, GDAL_NUM_THREADS="ALL_CPUS"):
            with rasterio.open(pm.path, overview_level=level) as src:
                with rasterio.open(tmp, "w", **_profile(src.crs.to_epsg(), src.transform, src.width, src.height, 1, cfg)) as dst:
                    for win in windows(src.width, src.height, cfg["window_px"]):
                        dst.write(src.read(1, window=win), 1, window=win)
                        dst.write_mask(src.read_masks(1, window=win), window=win)
            factors = [int(f) for f in (cfg.get("serve_overview_factors") or [])]
            if factors:
                log(f"serve map overviews {factors} ({[round(f * gsd_m, 2) for f in factors]} m) ...")
                build_overviews(tmp, factors, cfg["overview_resampling"])
            to_cog(tmp, cog, cfg, overviews="FORCE_USE_EXISTING" if factors else "NONE")
    finally:
        tmp.unlink(missing_ok=True)
    man = build_manifest(pm.manifest["site"], pm.manifest["sources"], cog, cog, {**cfg, "src_nodata": None})
    man["files"] = {"rgb": FULL, "gray": FULL}
    man["derived_from"] = {"level_gsd_m": dict(pm.levels)[level], "full_gsd_m": pm.manifest["gsd_m"], "full_size_px": [pm.manifest["width"], pm.manifest["height"]]}
    (out_dir / "manifest.json").write_text(json.dumps(man, indent=2))
    return man
