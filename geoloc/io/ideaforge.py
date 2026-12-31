"""ideaforge d1 loader: 500 thermal frames + one Pleiades Neo satellite tile -> the benchmark's meta table.

    uv run python -m geoloc.io.ideaforge prepare-images      # 16-bit PNGs -> undistorted 8-bit PNGs
    uv run python -m geoloc.io.ideaforge prepare-sat         # 6-band uint16 tile -> 8-bit RGB GeoTIFF
    uv run python -m geoloc.io.ideaforge prepare-map         # O1 on that RGB tile -> UTM COGs + manifest
    uv run python -m geoloc.io.ideaforge build               # meta table (parquet) + log (csv)
    uv run python scripts/make_priors.py --dataset ideaforge
    uv run python scripts/encode_map.py --site ideaforge_small_sat --cells 4 8 16

Config: configs/datasets/ideaforge.yaml; camera: configs/cameras_ideaforge.yaml; notebook this follows:
d1_sat_analysis.ipynb (sections 4-7).

Layout under the dataset root (data/d1):  images/<hash>.png (320 x 256, uint16 raw counts, about 20-22k)
and images/metadata.csv (one row per frame: lat/lon_sc = lat/lon_gtruth, alt, yaw, pitch, roll, intrinsics).
The reference is data/small_sat_area/PNEO3_acq20260114_*.tif: 6 bands uint16, 0.3 m, EPSG:32643, no-data 0.

Facts given by ideaforge (not guessed): lat/lon_gtruth is the DRONE position (the scored truth, like the UAV
GPS position of Thermal-UAV) and `alt` is the height above ground (AGL).

Conventions taken from the notebook and CHECKED by scripts/check_ideaforge_conventions.py (config `conventions`):
- heading: the image top points along true azimuth yaw + 180 deg; phi1 = wrap(that - grid convergence), as
  Thermal-UAV does for its DJI yaw.
- tilt: the metadata pitch / roll are wrapped to [-180, 180). In geoloc.geometry.pose terms (pitch > 0 tilts the
  optical axis towards the image top) tilt_pitch_deg = -pitch, tilt_roll_deg = +roll.
- satellite bands 1, 2, 3 are R, G, B (band 4 is near-infrared).

Prepared data (under paths.prepared): the frames as the pipeline reads them, undistorted with the metadata's
Brown model, principal point re-centred, f = (fx + fy) / 2, then to 8 bit (the raw counts occupy ~3 % of the
16-bit range) by config images.method: images/ = a 1-99 % percentile stretch (EXP-060..062), images_clahe/ = a
min..max linear map followed by CLAHE (clip 2, 8 x 8 tiles; from EXP-063). sat_rgb8.tif = the tile as 8-bit RGB
(bands 1-3, one 2-98 % stretch per band over the whole tile; 0 stays no-data, valid pixels are 1..255).

Table columns = geoloc.io.thermal_uav.COLUMNS (same contract) + `alt_band` + texture_score / texture_tag.
The frames have no flight id, capture time, day/night or fog information. Frames close together are correlated
(hovers, repeated passes), so the groupings are spatial blocks of the drone position (UTM): `sub_flight` = 250 m
blocks (the block of the paired bootstraps), `region_group` = 500 m blocks (the gate's leave-one-group-out folds,
as the areas of Thermal-UAV). Split: the frames of the blocks in config `splits.test_groups` (4 of 14, 123 frames,
chosen by scripts/make_ideaforge_split.py from position and altitude only) are `test`: held out, never tuned on,
locked (scripts/benchmark.py needs --confirm-test); the other 377 are `dev`. day_night is "unknown", fog False, capture_time NaT. Heights other than agl are NaN.
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import rasterio
import yaml
from rasterio.enums import Resampling
from rasterio.windows import Window

from geoloc.io.frame_prep import prepare_frame     # noqa: F401  (the serve path imports it from there)
from geoloc.io.thermal_uav import (COLUMNS, _to_crs, config_hash, git_commit, grid_convergence_deg,
                                   log_path_for, map_prep_config, map_validity, read_stamp,
                                   stamp_warnings, wrap_deg, write_table)
from geoloc.io.uav_visloc import footprint

LOG_COLUMNS = ["site", "filename", "lat", "lon", "action", "reason"]
ALT_EDGES = [0, 125, 150, 200, 300, 1e9]
ALT_LABELS = ["<=125", "125-150", "150-200", "200-300", ">300"]


def read_metadata(root: str | Path) -> pd.DataFrame:
    m = pd.read_csv(Path(root) / "images" / "metadata.csv")
    if m.filename.duplicated().any():
        raise ValueError("metadata.csv: duplicated filenames")
    return m


def raw_camera(camera_cfg: dict, meta: pd.DataFrame | None = None):
    """(K, dist, K_new): the metadata's intrinsics (OpenCV pixel centres), the Brown coefficients
    (k1, k2, p1, p2, k3) and the ideal camera the prepared images have (centred, f = (fx + fy) / 2).
    The camera config's `raw` block is checked against the metadata when given."""
    r = camera_cfg["raw"]
    if meta is not None:
        for key in ("fx", "fy", "cx", "cy"):
            assert meta[f"cam_{key}"].nunique() == 1 and np.isclose(meta[f"cam_{key}"].iloc[0], r[key]), key
        for key in ("k1", "k2", "k3", "p1", "p2"):
            assert meta[f"cam_{key}"].nunique() == 1 and np.isclose(meta[f"cam_{key}"].iloc[0], r["dist"][key]), key
    K = np.array([[r["fx"], 0, r["cx"]], [0, r["fy"], r["cy"]], [0, 0, 1.0]])
    d = r["dist"]
    dist = np.array([d["k1"], d["k2"], d["p1"], d["p2"], d["k3"]])
    f = (r["fx"] + r["fy"]) / 2
    w, h = camera_cfg["width_px"], camera_cfg["height_px"]
    K_new = np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1.0]])
    return K, dist, K_new


def image_folder(ds_cfg: dict) -> str:
    """Folder (under paths.prepared) of the prepared frames: images/ for the percentile stretch (the first
    version, EXP-060..062), images_<method>/ otherwise, so both versions can exist side by side."""
    method = (ds_cfg.get("images") or {}).get("method", "percentile")
    return "images" if method == "percentile" else f"images_{method}"


def prepare_images(ds_cfg: dict, camera_cfg: dict, limit: int | None = None, split: str | None = None,
                   method: str | None = None) -> int:
    """Undistort + 8-bit conversion of the raw frames into <prepared>/<image_folder>. split: only the frames of that split
    of the built meta table (`dev`: the held-out frames are not even read); method: overrides images.method."""
    paths = ds_cfg["paths"]
    if method:
        ds_cfg = {**ds_cfg, "images": {**ds_cfg["images"], "method": method}}
    meta = read_metadata(paths["root"])
    if split:
        keep = pd.read_parquet(ds_cfg["benchmark"]["meta"]).query("split == @split").filename
        meta = meta[meta.filename.isin(set(keep))].reset_index(drop=True)
    K, dist, K_new = raw_camera(camera_cfg, meta)
    icfg = ds_cfg["images"]
    out = Path(paths["prepared"]) / image_folder(ds_cfg)
    out.mkdir(parents=True, exist_ok=True)
    pct = tuple(icfg.get("stretch_percentiles", (1, 99)))
    n = 0
    for fn in meta.filename[:limit]:
        raw = cv2.imread(str(Path(paths["root"]) / "images" / fn), cv2.IMREAD_UNCHANGED)
        if raw is None or raw.dtype != np.uint16:
            raise ValueError(f"{fn}: expected a 16-bit PNG")
        cv2.imwrite(str(out / fn), prepare_frame(raw, K, dist, K_new, pct, icfg.get("method", "percentile"), icfg.get("clahe")))
        n += 1
    return n


def band_limits(src, bands, pct, overview: int = 16) -> list[tuple[float, float]]:
    """Per-band (lo, hi) percentiles over the valid pixels of a 1/overview decimated read."""
    a = src.read(bands, out_shape=(len(bands), src.height // overview, src.width // overview),
                 resampling=Resampling.average).astype(np.float32)
    valid = (a > 0).any(0)
    return [tuple(np.percentile(a[i][valid], pct)) for i in range(len(bands))]


def prepare_satellite(ds_cfg: dict, window_px: int = 2048, log=print) -> Path:
    """The 6-band uint16 tile -> 8-bit RGB GeoTIFF (same grid), no-data = all bands 0 -> 0."""
    paths, sat_cfg = ds_cfg["paths"], ds_cfg["satellite"]
    bands, pct = list(sat_cfg["rgb_bands"]), tuple(sat_cfg["stretch_percentiles"])
    out = Path(paths["prepared"]) / "sat_rgb8.tif"
    out.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(paths["sat"]) as src:
        lims = band_limits(src, bands, pct)
        log(f"bands {bands} stretch limits {[tuple(round(float(v)) for v in l) for l in lims]}")
        prof = dict(driver="GTiff", dtype="uint8", count=3, width=src.width, height=src.height,
                    crs=src.crs, transform=src.transform, tiled=True, blockxsize=512, blockysize=512,
                    compress="deflate", predictor=2, BIGTIFF="IF_SAFER", photometric="RGB")
        with rasterio.open(out, "w", **prof) as dst:
            for row in range(0, src.height, window_px):
                for col in range(0, src.width, window_px):
                    win = Window(col, row, min(window_px, src.width - col), min(window_px, src.height - row))
                    a = src.read(bands, window=win).astype(np.float32)
                    valid = (a > 0).any(0)
                    rgb = np.stack([np.clip(1 + 254 * (a[i] - lo) / (hi - lo), 1, 255)
                                    for i, (lo, hi) in enumerate(lims)])
                    dst.write(np.where(valid, rgb, 0).astype(np.uint8), window=win)
    return out


def prepare_map(ds_cfg: dict, default_config="configs/default.yaml") -> dict:
    """O1 on the 8-bit RGB tile (source no-data: bands all 0); the manifest is also in <map_dir>/manifest.json."""
    from geoloc.offline.map_prep import prepare_site
    paths = ds_cfg["paths"]
    rgb8 = Path(paths["prepared"]) / "sat_rgb8.tif"
    cfg = map_prep_config(ds_cfg, default_config)
    t0 = time.perf_counter()
    man = prepare_site(ds_cfg["map_site"], [rgb8], Path(paths["map_dir"]), cfg)
    print(f"done in {time.perf_counter() - t0:.0f} s: {man['width']} x {man['height']} px, EPSG:{man['epsg']}")
    return man


def texture_of(path, width: int = 512) -> float:
    """Mean gradient magnitude of the frame resized to `width` px and lightly blurred (the same measure as
    geoloc.io.uav_visloc.texture_score, on the prepared 8-bit frame)."""
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    g = cv2.resize(g, (width, round(g.shape[0] * width / g.shape[1])), interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(g.astype(np.float32) / 255.0, (3, 3), 0)
    return float(np.mean(np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))))


def build_meta(ds_cfg: dict, camera_cfg: dict, limit: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The meta table (COLUMNS + alt_band, texture_score, texture_tag) and the log of flagged rows."""
    paths, conv, rules = ds_cfg["paths"], ds_cfg["conventions"], ds_cfg["rules"]
    raw = read_metadata(paths["root"]).sort_values("filename").reset_index(drop=True)
    if limit:
        raw = raw.iloc[np.linspace(0, len(raw) - 1, limit).round().astype(int)].reset_index(drop=True)
    df = pd.DataFrame({"filename": raw.filename})
    site = ds_cfg["site"]
    df["site"], df["area"], df["region_group"] = site, site, site    # region_group: 500 m blocks, set below
    df["split"], df["orig_split"] = "dev", "dev"
    df["path"] = image_folder(ds_cfg) + "/" + df.filename
    df["camera_id"], df["modality"] = ds_cfg["camera_id"], camera_cfg.get("modality", "IR")
    df["day_night"], df["fog"], df["capture_time"] = "unknown", False, pd.NaT
    # truth: the drone position (given by ideaforge); lat/lon = gnss as the scored truth
    df["gnss_lat"], df["gnss_lon"] = raw.lat_gtruth, raw.lon_gtruth
    df["lat"], df["lon"] = df.gnss_lat, df.gnss_lon
    # heights: alt is AGL; the others are not given
    for c in ("abs_height", "height_asl", "rel_height", "agl_laser", "ground_dsm_centre", "ground_ref",
              "ground_elev", "agl_dsm"):
        df[c] = np.nan
    df["agl"] = raw.alt
    # attitude and heading
    df["yaw_dji"], df["pitch_dji"], df["roll_dji"] = raw.yaw, raw.pitch, raw.roll
    df["tilt_pitch_deg"] = float(conv["pitch_sign"]) * wrap_deg(raw.pitch)
    df["tilt_roll_deg"] = float(conv["roll_sign"]) * wrap_deg(raw.roll)
    df["grid_convergence_deg"] = grid_convergence_deg(df.lat, df.lon, int(ds_cfg["utm_epsg"]))
    df["phi1"] = wrap_deg(raw.yaw + float(conv["heading_offset_deg"]) - df.grid_convergence_deg)
    df["phi2"] = df.phi1
    # geometry: nadir footprint (the rectified view); gsd = agl / f
    df["footprint_w_m"], df["footprint_h_m"], df["gsd_m"] = footprint(df.agl.to_numpy(), camera_cfg)
    rgb8 = Path(paths["prepared"]) / "sat_rgb8.tif"
    with rasterio.open(rgb8) as s:
        crs = s.crs
    e, n = _to_crs(df.lat, df.lon, crs)
    half_w = df.agl.to_numpy() * np.tan(np.radians(camera_cfg["hfov_deg"]) / 2)
    centre_ok, df["map_valid_frac"] = map_validity(rgb8, e, n, half_w, int(rules.get("read_px", 64)))
    masks = {"outside_map": pd.Series(~centre_ok, index=df.index),
             "map_edge": df.map_valid_frac < float(rules["map_valid_min_frac"])}
    flags, log = [[] for _ in range(len(df))], []
    for name, mask in masks.items():
        for i in np.flatnonzero(mask.to_numpy(bool)):
            flags[i].append(name)
        log.append(df[mask][["site", "filename", "lat", "lon"]].assign(action="flagged", reason=name))
    df["flags"] = ["|".join(f) for f in flags]
    # extras
    df["sub_flight"] = [f"blk_{int(a // 250)}_{int(b // 250)}" for a, b in zip(e, n)]
    df["region_group"] = [f"rg_{int(a // 500)}_{int(b // 500)}" for a, b in zip(e, n)]
    held_out = set(ds_cfg["splits"]["test_groups"])          # whole blocks: near-duplicates never straddle the split
    df["split"] = np.where(df.region_group.isin(held_out), "test", "dev")
    df["orig_split"] = df.split
    df["alt_band"] = pd.cut(df.agl, ALT_EDGES, labels=ALT_LABELS).astype(str)
    tex = np.array([texture_of(Path(paths["prepared"]) / p) for p in df.path])
    q = ds_cfg["texture"]["quantiles"]
    lo, hi = np.quantile(tex, q)
    df["texture_score"] = tex
    df["texture_tag"] = np.where(tex < lo, "low", np.where(tex < hi, "medium", "high"))
    meta = df[COLUMNS + ["alt_band", "texture_score", "texture_tag"]].copy()
    assert meta.filename.is_unique
    log_df = (pd.concat(log, ignore_index=True) if log else pd.DataFrame()).reindex(columns=LOG_COLUMNS)
    return meta, log_df


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m geoloc.io.ideaforge", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["prepare-images", "prepare-sat", "prepare-map", "build", "summarize"])
    ap.add_argument("--config", default="configs/datasets/ideaforge.yaml")
    ap.add_argument("--default-config", default="configs/default.yaml")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--split", help="prepare-images: only the frames of this split of the built meta table (dev: the held-out frames are not read)")
    ap.add_argument("--method", choices=["percentile", "clahe"], help="prepare-images: overrides images.method (the folder follows: images / images_clahe)")
    args = ap.parse_args(argv)
    ds_cfg = yaml.safe_load(open(args.config))
    camera = yaml.safe_load(open(ds_cfg["paths"]["cameras"]))["cameras"][ds_cfg["camera_id"]]
    t0 = time.perf_counter()
    if args.cmd == "prepare-images":
        n = prepare_images(ds_cfg, camera, args.limit, args.split, args.method)
        method_cfg = {**ds_cfg, "images": {**ds_cfg["images"], **({"method": args.method} if args.method else {})}}
        print(f"{n} frames -> {Path(ds_cfg['paths']['prepared']) / image_folder(method_cfg)} in {time.perf_counter() - t0:.0f} s")
    elif args.cmd == "prepare-sat":
        out = prepare_satellite(ds_cfg)
        print(f"{out} ({out.stat().st_size / 1e6:.0f} MB) in {time.perf_counter() - t0:.0f} s")
    elif args.cmd == "prepare-map":
        prepare_map(ds_cfg, args.default_config)
    elif args.cmd == "summarize":
        out = Path(ds_cfg["paths"]["out"])
        print(read_stamp(out), *stamp_warnings(read_stamp(out), git_commit(), config_hash(ds_cfg, camera)), sep="\n")
    else:
        stamp = {"build_commit": git_commit(), "build_config_hash": config_hash(ds_cfg, camera)}
        meta, log = build_meta(ds_cfg, camera, args.limit)
        out = Path(ds_cfg["paths"]["out"])
        out.parent.mkdir(parents=True, exist_ok=True)
        write_table(meta, out, stamp)
        log.assign(**stamp).to_csv(log_path_for(out), index=False)
        print(f"wrote {out} ({len(meta)} rows) and {log_path_for(out)} ({len(log)} flagged) in "
              f"{time.perf_counter() - t0:.0f} s")
        print(meta[["agl", "tilt_pitch_deg", "tilt_roll_deg", "phi1", "map_valid_frac"]].describe().round(2).to_string())
        print("flags:", meta["flags"].replace("", "none").value_counts().to_dict())


if __name__ == "__main__":
    main()
