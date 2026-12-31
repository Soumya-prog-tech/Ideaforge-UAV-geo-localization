"""Thermal-UAV loader (SCC-Loc, hf.co/datasets/FloralHercules/Thermal-UAV): metadata -> one table.

    meta, log = build_meta(root, dsm_path, ref_path, camera_cfg, ds_cfg)   # one row per frame
    uv run python -m geoloc.io.thermal_uav build --root data/thermal_uav \
        --out data/processed/thermal_uav_meta.parquet [--limit N]

Real thermal frames (DJI Matrice 4T, nadir, ~300 m, day and night, Changsha) and one EO reference
map (Reference_map/changsha/ref.tif) with a DSM (dsm.tif), both 0.3 m in UTM 49N. The table has
the same contract as uav_visloc_meta.parquet (site, region_group, split, filename, camera_id,
lat, lon, height_asl, ground_elev, agl, phi1, phi2, footprint_w_m, footprint_h_m, gsd_m, flags,
texture_score, texture_tag) plus the thermal-specific columns below. Config:
configs/datasets/thermal_uav.yaml; camera: configs/cameras_thermal_uav.yaml.

Layout under the dataset root (the extracted NUDT.zip):
    metadata/{train,valid,test}_Thermal.json              one record per frame
    Thermal-UAV/<split>/changsha/<site>/Thermal/<name>_T.JPG
    Thermal-UAV/<split>/changsha/<site>/Thermal_info.csv  same values + capture time
    Reference_map/changsha/{ref.tif, dsm.tif}

Identity. `site` = the scenario folder (city2_300_ortho_day); `area` = its first part (city2),
also `region_group`; `orig_split` = the dataset's split (train/valid/test); `split` = test for
orig_split test, dev for train and valid, except folders listed as test_adjacent (`excluded`).
Folders listed in splits.excluded_flights (untrustworthy data) are `excluded` too.
A folder holds several DJI flights: `sub_flight` = <datetime>_<flight no.> parsed from the DJI
file name (DJI_202602030733_028_..._T.JPG -> 202602030733_028).

Truth. lat, lon = TargetLatitude/Longitude (the image-centre ground point); gnss_lat, gnss_lon =
the drone (JSON lat/lon). For these nadir frames they differ by < 1 m (max 4 m).

Heights (all metres):
- abs_height: JSON, WGS84 ellipsoidal. Constant within a DJI flight (std ~0.02 m).
- height_asl: orthometric drone height = abs_height - geoid_n_m (EGM2008 N = -16.1 m here).
- rel_height: JSON. NOT height above take-off: it varies by up to ~120 m within a flight while
  abs_height is constant, and follows the DSM, so it is the laser range to the surface under
  the image centre (a rooftop over buildings).
- agl_laser = rel_height.
- ground_dsm_centre: the DSM (orthometric, nodata 0) at the image-centre point. Called a surface
  model, but buildings are mostly missing from it (5.29 m native, resampled to 0.3 m): where the
  laser hits a roof ~65 m up, the DSM at the centre is only ~0.4 m above ground_ref.
- ground_ref: robust ground level = the ground_percentile (20) percentile of valid DSM values
  in a disc of radius half the footprint width (first pass from agl_laser) around the centre.
  A low percentile finds the streets and fields between buildings, so it is the ground plane
  the normalisation homography assumes. Also `ground_elev` (UAV-VisLoc's name).
- agl_dsm = height_asl - ground_ref.
- agl = agl_dsm (rules.agl_source dsm_ground, default) or agl_laser (laser).

Attitude. yaw_dji, pitch_dji, roll_dji are the raw gimbal angles (pitch -90 = nadir, roll 180
for every frame): never pass them to geoloc.geometry.pose. tilt_pitch_deg = pitch_dji + 90 and
tilt_roll_deg = 0 are in our convention (tilt from nadir). yaw is from TRUE north; the pipeline
works in the UTM grid, whose north differs by the grid convergence (+0.95 deg at 113 E, 28.25 N
in zone 49), so phi1 = wrap(yaw_dji - grid_convergence_deg), in [-180, 180). phi2 = phi1.

Geometry. footprint_w_m, footprint_h_m, gsd_m as geoloc.io.uav_visloc.footprint, from agl at the
JPEG size (1280 px). map_valid_frac = share of valid map pixels (ref.tif not black: it has black
wedges inside its bounding box and no nodata value) in the footprint disc (first-pass radius, as
for ground_ref; pixels off the raster count as invalid).

Flags ('|'-joined): outside_map (centre outside ref.tif's bounds, or on a black (0, 0, 0) pixel),
map_edge (map_valid_frac < rules.map_valid_min_frac), not_nadir (|pitch_dji + 90| > tol),
edited_heights (the folder has a Thermal_info_raw.csv: its heights and targets were changed
after capture), agl_disagree (|agl_dsm - agl_laser| > agl_disagree_m: buildings under the
centre, or a bad height), no_ground (no valid DSM in the footprint disc: agl, footprint and
gsd_m are NaN), test_adjacent (config splits.test_adjacent).
Drops (logged): folders with an excluded prefix (nudt_*, one frame each) and frames with missing
metadata.

Map. `prepare-map` runs O1 (geoloc.offline.map_prep.prepare_site) on ref.tif with the default
map_prep config plus the dataset config's map_prep overrides (src_nodata 0: the black wedges
become invalid in the prepared map's mask):
    uv run python -m geoloc.io.thermal_uav prepare-map --root data/thermal_uav \
        --out data/processed/maps/thermal_uav_changsha

Stale-table guard. The parquet's metadata and every _log.csv row carry build_commit (git short
hash, "-dirty" if tracked code changed; notebooks do not count) and build_config_hash (dataset + camera config);
`summarize` prints both and warns when they differ from the current HEAD / config:
    uv run python -m geoloc.io.thermal_uav summarize [--meta data/processed/thermal_uav_meta.parquet]
"""

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import rasterio
import yaml
from pyproj import Proj, Transformer
from rasterio.enums import Resampling
from rasterio.windows import Window, from_bounds

from geoloc.geometry.convergence import grid_convergence_deg, wrap_deg     # noqa: F401  (moved: the serve path needs them without pandas)
from geoloc.io.uav_visloc import footprint, texture_score, texture_tags
from geoloc.provenance import git_version

SPLITS = ("train", "valid", "test")
RAW_KEYS = ["lat", "lon", "abs_height", "rel_height", "pitch", "yaw", "roll", "width", "height",
            "fov", "TargetLatitude", "TargetLongitude"]
SUB_FLIGHT = re.compile(r"^DJI_(\d{12})_(\d{3})_")
COLUMNS = [
    # identity
    "site", "area", "region_group", "split", "orig_split", "sub_flight", "filename", "path",
    "camera_id", "modality", "day_night", "fog", "capture_time",
    # truth
    "lat", "lon", "gnss_lat", "gnss_lon",
    # heights
    "abs_height", "height_asl", "rel_height", "agl_laser", "ground_dsm_centre", "ground_ref",
    "ground_elev", "agl_dsm", "agl",
    # attitude and heading
    "yaw_dji", "pitch_dji", "roll_dji", "tilt_pitch_deg", "tilt_roll_deg",
    "grid_convergence_deg", "phi1", "phi2",
    # geometry, flags
    "footprint_w_m", "footprint_h_m", "gsd_m", "map_valid_frac", "flags"]
LOG_COLUMNS = ["orig_split", "site", "filename", "lat", "lon", "action", "reason"]
STAMP_KEYS = ("build_commit", "build_config_hash")


def parse_site(site: str) -> dict:
    """'village2_300_ortho_night&fog' -> {area: village2, day_night: night, fog: True}."""
    area, _height, _mode, cond = site.split("_", 3)
    return {"area": area, "day_night": cond.split("&")[0], "fog": "fog" in cond.split("&")[1:]}


def parse_sub_flight(filename: str) -> str:
    """DJI flight of a frame: 'DJI_202602030733_028_train_..._T.JPG' -> '202602030733_028'
    (the flight's start time to the minute and DJI's flight number)."""
    m = SUB_FLIGHT.match(filename)
    if m is None:
        raise ValueError(f"not a DJI file name: {filename!r}")
    return f"{m.group(1)}_{m.group(2)}"


def read_metadata(root: str | Path) -> pd.DataFrame:
    """Every frame of the three metadata JSONs (raw keys) + capture_time from its folder's
    Thermal_info.csv, with orig_split, site, filename, path (relative to root) and raw_csv
    (the folder also has a Thermal_info_raw.csv). Missing keys become NaN."""
    root = Path(root)
    frames = []
    for split in SPLITS:
        f = root / "metadata" / f"{split}_Thermal.json"
        if f.exists():
            frames.append(pd.DataFrame(json.load(open(f))).assign(orig_split=split))
    if not frames:
        raise FileNotFoundError(f"no metadata/*_Thermal.json under {root}")
    df = pd.concat(frames, ignore_index=True).reindex(columns=["name", "orig_split"] + RAW_KEYS)
    parts = df.name.str.split("/")                 # ./Data/Thermal-UAV/<split>/changsha/<site>/...
    df["site"], df["filename"] = parts.str[-3], parts.str[-1]
    df["path"] = parts.str[2:].str.join("/")
    times, raw = [], {}
    for (split, site), _ in df.groupby(["orig_split", "site"]):
        folder = root / "Thermal-UAV" / split / "changsha" / site
        raw[(split, site)] = (folder / "Thermal_info_raw.csv").exists()
        csv = folder / "Thermal_info.csv"
        if csv.exists():
            times.append(pd.read_csv(csv, usecols=["filename", "date"])
                         .assign(orig_split=split, site=site))
    t = pd.concat(times, ignore_index=True) if times else \
        pd.DataFrame(columns=["filename", "date", "orig_split", "site"])
    df = df.merge(t.rename(columns={"date": "capture_time"}), how="left",
                  on=["orig_split", "site", "filename"])
    df["capture_time"] = pd.to_datetime(df.capture_time)
    df["raw_csv"] = [raw[k] for k in zip(df.orig_split, df.site)]
    return df


def image_path(root: str | Path, row) -> Path:
    return Path(root) / row.path


def heading_from_yaw(yaw_dji, convergence_deg) -> np.ndarray:
    """phi1 (image-top direction, clockwise from UTM grid north) from the DJI yaw (true north)."""
    return wrap_deg(np.asarray(yaw_dji, float) - np.asarray(convergence_deg, float))


def agl_from_dsm(abs_height, ground_m, geoid_n_m: float) -> np.ndarray:
    """Height above the ground: (abs_height - N) - ground. abs_height is WGS84 ellipsoidal, the
    DSM orthometric (EGM2008), N the geoid undulation (-16.1 m at Changsha)."""
    return np.asarray(abs_height, float) - geoid_n_m - np.asarray(ground_m, float)


def _read_disc(src, x: float, y: float, r: float, read_px: int, fill, bands=1):
    """Decimated nearest read of the square around a disc: (values (B, h, w), in-disc mask).

    The square is read to about read_px x read_px: the files are untiled (one strip per row),
    so only the sampled rows are read, and point samples keep rooftops and streets apart. Parts
    off the raster come back as `fill` (a boundless read, only when needed)."""
    win = from_bounds(x - r, y - r, x + r, y + r, transform=src.transform) \
        .round_offsets().round_lengths()
    full = Window(0, 0, src.width, src.height)
    h, w = max(1, min(read_px, int(win.height))), max(1, min(read_px, int(win.width)))
    inside_raster = (win.col_off >= 0 and win.row_off >= 0 and win.col_off + win.width <= full.width
                     and win.row_off + win.height <= full.height)
    a = src.read(bands, window=win, out_shape=(np.size(bands), h, w) if np.ndim(bands) else (h, w),
                 resampling=Resampling.nearest, boundless=not inside_raster, fill_value=fill)
    a = a.reshape(-1, h, w)
    tf = src.window_transform(win)                    # read pixel (c, r) covers win/w x win/h
    cols, rows = np.meshgrid((np.arange(w) + 0.5) * win.width / w,
                             (np.arange(h) + 0.5) * win.height / h)
    px = tf.c + tf.a * cols + tf.b * rows
    py = tf.f + tf.d * cols + tf.e * rows
    return a, np.hypot(px - x, py - y) <= r


def _off_raster(src, x: float, y: float, r: float) -> bool:
    b = src.bounds
    return x + r < b.left or x - r > b.right or y + r < b.bottom or y - r > b.top


def dsm_ground(dsm_path, e, n, radius_m, percentile: float, read_px: int = 64):
    """(value at the point, percentile of valid values in the disc) per point, NaN where the DSM
    has no data. e, n in the DSM's CRS; nodata (0 here) and non-finite values are invalid."""
    e, n, radius_m = (np.atleast_1d(np.asarray(x, float)) for x in (e, n, radius_m))
    centre = np.full(len(e), np.nan)
    ground = np.full(len(e), np.nan)
    with rasterio.open(dsm_path) as src:
        nodata = src.nodata
        fill = nodata if nodata is not None else np.nan
        vals = np.array([v[0] for v in src.sample(zip(e, n))], float)
        ok = np.isfinite(vals) & ((vals != nodata) if nodata is not None else True)
        centre[ok] = vals[ok]
        for i, (x, y, r) in enumerate(zip(e, n, radius_m)):
            if _off_raster(src, x, y, r):
                continue
            a, disc = _read_disc(src, x, y, r, read_px, fill)
            a = a[0]
            valid = disc & np.isfinite(a) & ((a != nodata) if nodata is not None else True)
            if valid.any():
                ground[i] = float(np.percentile(a[valid], percentile))
    return centre, ground


def map_validity(ref_path, e, n, radius_m, read_px: int = 64):
    """(centre pixel valid, valid fraction of the disc) per point on the reference map. A pixel
    is invalid when all its bands are 0 (black, ref.tif has no nodata value) or it is off the
    raster. e, n in the map's CRS."""
    e, n, radius_m = (np.atleast_1d(np.asarray(x, float)) for x in (e, n, radius_m))
    centre_ok = np.zeros(len(e), bool)
    frac = np.zeros(len(e))
    with rasterio.open(ref_path) as src:
        bands = list(range(1, min(src.count, 3) + 1))
        b = src.bounds
        inb = (e >= b.left) & (e <= b.right) & (n >= b.bottom) & (n <= b.top)
        if inb.any():
            vals = np.array(list(src.sample(zip(e[inb], n[inb]), indexes=bands)))
            centre_ok[inb] = (vals != 0).any(axis=1)
        for i, (x, y, r) in enumerate(zip(e, n, radius_m)):
            if not np.isfinite(r) or _off_raster(src, x, y, r):
                continue
            a, disc = _read_disc(src, x, y, r, read_px, 0, bands)
            frac[i] = float(((a != 0).any(axis=0) & disc).sum() / max(disc.sum(), 1))
    return centre_ok, frac


def assign_split(orig_split: pd.Series, site: pd.Series, splits_cfg: dict):
    """(split, test_adjacent mask): splits_cfg.map[orig_split], and `excluded` for the
    orig_split/site pairs listed in splits_cfg.test_adjacent or splits_cfg.excluded_flights."""
    key = orig_split.str.cat(site, sep="/")
    adj = key.isin(set(splits_cfg.get("test_adjacent") or []))
    bad = key.isin(set(splits_cfg.get("excluded_flights") or []))
    split = orig_split.map(splits_cfg["map"])
    if split.isna().any():
        raise ValueError(f"orig_split values without a split: {sorted(set(orig_split[split.isna()]))}")
    return split.where(~(adj | bad), "excluded"), adj


def spread_subset(df: pd.DataFrame, limit: int | None) -> pd.DataFrame:
    """At most `limit` rows evenly spaced over df (in its order), so a subset covers every folder."""
    if not limit or limit >= len(df):
        return df
    idx = np.unique(np.linspace(0, len(df) - 1, limit).round().astype(int))
    return df.iloc[idx]


def _to_crs(lat, lon, crs) -> tuple[np.ndarray, np.ndarray]:
    e, n = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(
        np.asarray(lon, float), np.asarray(lat, float))
    return np.asarray(e, float), np.asarray(n, float)


def build_meta(root: str | Path, dsm_path, ref_path, camera_cfg: dict, ds_cfg: dict,
               limit: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clean metadata table (columns COLUMNS, docstring of this module) + log of dropped and
    flagged rows. limit: only that many frames, evenly spread over all folders (after the drops).
    The table's attrs["timings"] holds the DSM step's time."""
    rules, cam_id = ds_cfg["rules"], ds_cfg["camera_id"]
    raw = read_metadata(root)
    for col, want in (("width", camera_cfg["width_px"]), ("height", camera_cfg["height_px"]),
                      ("fov", camera_cfg["hfov_deg"])):
        v = pd.to_numeric(raw[col], errors="coerce").dropna()
        assert np.allclose(v, want), f"metadata {col} {sorted(set(v))[:5]} != camera config {want}"

    log = []
    prefixes = tuple(ds_cfg.get("exclusions", {}).get("drop_site_prefixes") or [])
    drop = raw.site.str.startswith(prefixes) if prefixes else pd.Series(False, index=raw.index)
    log.append(raw[drop].assign(action="dropped", reason="excluded folder"))
    raw = raw[~drop]
    missing = raw[RAW_KEYS].isna().any(axis=1)
    log.append(raw[missing].assign(action="dropped", reason="missing metadata"))
    raw = raw[~missing].sort_values(["orig_split", "site", "filename"])
    df = spread_subset(raw, limit).reset_index(drop=True)

    # identity
    df = pd.concat([df, pd.DataFrame([parse_site(s) for s in df.site])], axis=1)
    df["region_group"] = df.area
    df["sub_flight"] = [parse_sub_flight(f) for f in df.filename]
    df["camera_id"], df["modality"] = cam_id, camera_cfg.get("modality", "IR")
    df["split"], adjacent = assign_split(df.orig_split, df.site, ds_cfg["splits"])
    # truth
    df["gnss_lat"], df["gnss_lon"] = df.lat, df.lon
    df["lat"], df["lon"] = df.TargetLatitude, df.TargetLongitude
    # heights
    df["height_asl"] = df.abs_height - float(rules["geoid_n_m"])
    df["agl_laser"] = df.rel_height
    half_w0 = df.agl_laser * np.tan(np.radians(camera_cfg["hfov_deg"]) / 2)  # first pass
    with rasterio.open(dsm_path) as src:
        dsm_crs = src.crs
    e, n = _to_crs(df.lat, df.lon, dsm_crs)
    t0 = time.perf_counter()
    df["ground_dsm_centre"], df["ground_ref"] = dsm_ground(
        dsm_path, e, n, half_w0.to_numpy(), float(rules["ground_percentile"]),
        int(rules.get("dsm_read_px", 64)))
    t_dsm = time.perf_counter() - t0
    df["ground_elev"] = df.ground_ref
    df["agl_dsm"] = agl_from_dsm(df.abs_height, df.ground_ref, float(rules["geoid_n_m"]))
    source = rules.get("agl_source", "dsm_ground")
    if source not in ("dsm_ground", "laser"):
        raise ValueError(f"rules.agl_source must be dsm_ground or laser, got {source!r}")
    df["agl"] = df.agl_dsm if source == "dsm_ground" else df.agl_laser
    # attitude and heading
    df["yaw_dji"], df["pitch_dji"], df["roll_dji"] = df.yaw, df.pitch, df.roll
    df["tilt_pitch_deg"], df["tilt_roll_deg"] = df.pitch_dji + 90.0, 0.0
    df["grid_convergence_deg"] = grid_convergence_deg(df.lat, df.lon, int(ds_cfg["utm_epsg"]))
    df["phi1"] = heading_from_yaw(df.yaw_dji, df.grid_convergence_deg)
    df["phi2"] = df.phi1
    # geometry
    df["footprint_w_m"], df["footprint_h_m"], df["gsd_m"] = footprint(df.agl.to_numpy(), camera_cfg)

    with rasterio.open(ref_path) as src:
        ref_crs = src.crs
    re_, rn = _to_crs(df.lat, df.lon, ref_crs)
    centre_ok, df["map_valid_frac"] = map_validity(ref_path, re_, rn, half_w0.to_numpy(),
                                                   int(rules.get("dsm_read_px", 64)))

    # flags
    masks = {
        "outside_map": pd.Series(~centre_ok, index=df.index),
        "map_edge": df.map_valid_frac < float(rules["map_valid_min_frac"]),
        "not_nadir": (df.pitch_dji + 90.0).abs() > float(rules["not_nadir_tol_deg"]),
        "edited_heights": df.raw_csv.astype(bool),
        "agl_disagree": (df.agl_dsm - df.agl_laser).abs() > float(rules["agl_disagree_m"]),
        "no_ground": df.ground_ref.isna(),
        "test_adjacent": adjacent,
    }
    flags = [[] for _ in range(len(df))]
    for name, mask in masks.items():
        mask = mask.fillna(False).to_numpy(bool)
        for i in np.flatnonzero(mask):
            flags[i].append(name)
        log.append(df[mask].assign(action="flagged", reason=name))
    df["flags"] = ["|".join(f) for f in flags]

    meta = df[COLUMNS].copy()
    assert meta.filename.is_unique, "filename must be a unique key"
    meta.attrs["timings"] = {"dsm_s": t_dsm, "dsm_frames": len(meta)}
    log_df = pd.concat(log, ignore_index=True).reindex(columns=LOG_COLUMNS)
    return meta, log_df


def add_texture(meta: pd.DataFrame, root, tcfg: dict) -> pd.DataFrame:
    """texture_score / texture_tag as for UAV-VisLoc (geoloc.io.uav_visloc.texture_score: the
    JPEG decoded at 1/8, here 160 px wide, resized to width_px), tags over these frames."""
    meta = meta.copy()
    meta["texture_score"] = [texture_score(image_path(root, r), int(tcfg["width_px"]))[0]
                             for r in meta.itertuples()]
    meta["texture_tag"], _, _ = texture_tags(meta.texture_score, *tcfg["quantiles"])
    return meta


def map_prep_config(ds_cfg: dict, default_config="configs/default.yaml") -> dict:
    """O1 parameters: configs/default.yaml map_prep, overridden by ds_cfg["map_prep"]."""
    base = yaml.safe_load(open(default_config))["map_prep"]
    return {**base, **(ds_cfg.get("map_prep") or {})}


def git_commit(repo=".") -> str:
    """Short HEAD hash, + "-dirty" if tracked code differs from it (geoloc.provenance: untracked
    files and notebooks are ignored); "unknown" outside git."""
    return git_version(repo, short=True)


def config_hash(ds_cfg: dict, camera_cfg: dict) -> str:
    """12-hex hash of the dataset and camera configs (key order does not matter)."""
    blob = json.dumps({"dataset": ds_cfg, "camera": camera_cfg}, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def write_table(meta: pd.DataFrame, path, stamp: dict):
    """Parquet with the stamp (build_commit, build_config_hash) in its schema metadata."""
    t = pa.Table.from_pandas(meta, preserve_index=False)
    t = t.replace_schema_metadata({**(t.schema.metadata or {}),
                                   **{k.encode(): str(v).encode() for k, v in stamp.items()}})
    pq.write_table(t, path)


def read_stamp(path) -> dict:
    """{build_commit, build_config_hash} from a table written by write_table (None if absent)."""
    md = pq.read_schema(path).metadata or {}
    return {k: (md[k.encode()].decode() if k.encode() in md else None) for k in STAMP_KEYS}


def stamp_warnings(stamp: dict, head: str, cfg_hash: str | None = None) -> list[str]:
    """Why a table may be stale: built from another (or a dirty) commit, or another config."""
    out = []
    if stamp.get("build_commit") != head:
        out.append(f"WARNING: table built at {stamp.get('build_commit')}, HEAD is {head}: "
                   "rebuild if the loader or its config changed")
    if cfg_hash is not None and stamp.get("build_config_hash") != cfg_hash:
        out.append(f"WARNING: table config hash {stamp.get('build_config_hash')} != current "
                   f"config {cfg_hash}: rebuild")
    return out


def _report(meta: pd.DataFrame, log: pd.DataFrame):
    print("\nDropped / flagged:")
    print(log.groupby(["action", "reason"]).size().to_string())
    print("\nFrames per split / area:")
    print(meta.groupby(["split", "area"]).size().to_string())
    print("\nHeights per area (median, m):")
    print(meta.assign(d=(meta.agl_dsm - meta.agl_laser).abs()).groupby("area").agg(
        n=("agl", "size"), agl_dsm=("agl_dsm", "median"), agl_laser=("agl_laser", "median"),
        abs_diff=("d", "median"), ground_ref=("ground_ref", "median")).round(1).to_string())


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m geoloc.io.thermal_uav", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="build the meta table (parquet) and the drop/flag log (csv)")
    b.add_argument("--config", default="configs/datasets/thermal_uav.yaml")
    b.add_argument("--root", help="dataset root (default: config paths.root)")
    b.add_argument("--out", help="output parquet (default: config paths.out)")
    b.add_argument("--limit", type=int, help="only N frames, evenly spread over all folders")
    b.add_argument("--no-texture", action="store_true", help="skip texture_score (reads JPEGs)")
    s = sub.add_parser("summarize", help="build stamp (+ staleness warnings) and counts of a table")
    s.add_argument("--config", default="configs/datasets/thermal_uav.yaml")
    s.add_argument("--meta", help="the parquet (default: config paths.out)")
    m = sub.add_parser("prepare-map", help="O1 on ref.tif -> UTM COGs + mask + manifest")
    m.add_argument("--config", default="configs/datasets/thermal_uav.yaml")
    m.add_argument("--default-config", default="configs/default.yaml",
                   help="where the base map_prep parameters come from")
    m.add_argument("--root", help="dataset root (default: config paths.root); ref.tif is found "
                                  "at the same place relative to it as paths.ref")
    m.add_argument("--out", help="output folder (default: config paths.map_dir)")
    args = ap.parse_args(argv)

    ds_cfg = yaml.safe_load(open(args.config))
    paths = ds_cfg["paths"]
    camera = yaml.safe_load(open(paths["cameras"]))["cameras"][ds_cfg["camera_id"]]
    if args.cmd == "summarize":
        return summarize(Path(args.meta or paths["out"]), config_hash(ds_cfg, camera))
    if args.cmd == "prepare-map":
        return prepare_map(ds_cfg, args.root, args.out, args.default_config)
    root, out = Path(args.root or paths["root"]), Path(args.out or paths["out"])
    stamp = {"build_commit": git_commit(), "build_config_hash": config_hash(ds_cfg, camera)}
    t0 = time.perf_counter()
    meta, log = build_meta(root, paths["dsm"], paths["ref"], camera, ds_cfg, args.limit)
    timings = dict(meta.attrs["timings"])
    t1 = time.perf_counter()
    if not args.no_texture:
        meta = add_texture(meta, root, ds_cfg["texture"])
    t2 = time.perf_counter()
    out.parent.mkdir(parents=True, exist_ok=True)
    write_table(meta, out, stamp)
    log_path = log_path_for(out)
    log.assign(**stamp).to_csv(log_path, index=False)
    per = timings["dsm_s"] / max(timings["dsm_frames"], 1)
    print(f"wrote {out} ({len(meta)} rows) and {log_path} ({len(log)} rows)")
    print(f"time: build {t1 - t0:.1f} s (DSM step {timings['dsm_s']:.1f} s = {per * 1e3:.1f} ms/frame), "
          f"texture {t2 - t1:.1f} s; build {stamp['build_commit']}, config {stamp['build_config_hash']}")
    _report(meta, log)


def prepare_map(ds_cfg: dict, root=None, out=None, default_config="configs/default.yaml") -> dict:
    """O1 for the dataset's reference map; returns the manifest (also in <out>/manifest.json)."""
    from geoloc.offline.map_prep import prepare_site
    paths = ds_cfg["paths"]
    ref = Path(paths["ref"])
    if root is not None:
        ref = Path(root) / ref.relative_to(paths["root"])
    out = Path(out or paths["map_dir"])
    cfg = map_prep_config(ds_cfg, default_config)
    print(f"O1 {ref} -> {out} (site {ds_cfg['map_site']}, gsd {cfg['gsd_m']} m, "
          f"src_nodata {cfg.get('src_nodata')})")
    t0 = time.perf_counter()
    man = prepare_site(ds_cfg["map_site"], [ref], out, cfg)
    print(f"done in {time.perf_counter() - t0:.0f} s: {man['width']} x {man['height']} px, "
          f"EPSG:{man['epsg']}, {len(man['overviews'])} overviews")
    return man


def log_path_for(meta_path) -> Path:
    p = Path(meta_path)
    return p.with_name(p.stem + "_log.csv")


def summarize(meta_path, cfg_hash: str | None = None):
    """Print the table's build stamp (warn if stale vs HEAD / the config) and its counts."""
    stamp = read_stamp(meta_path)
    print(f"{meta_path}: build_commit {stamp['build_commit']}, "
          f"build_config_hash {stamp['build_config_hash']}")
    for w in stamp_warnings(stamp, git_commit(), cfg_hash):
        print(w)
    meta = pd.read_parquet(meta_path)
    lp = log_path_for(meta_path)
    log = pd.read_csv(lp) if lp.exists() else pd.DataFrame(columns=["action", "reason"])
    print(f"{len(meta)} frames; splits {meta.split.value_counts().to_dict()}; "
          f"day_night {meta.day_night.value_counts().to_dict()}")
    _report(meta, log)


if __name__ == "__main__":
    main()
