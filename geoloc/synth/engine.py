"""Synthetic thermal <-> PAN pair engine: poses over a satellite map with a geographic split, ray-cast frames through the real camera over
the DEM, pseudo-LWIR generator + sensor stage, the PAN-like search-area crop and dense correspondences, written to tar shards.
CLI: scripts/synth_engine.py; config: configs/synth/engine.yaml; design and numbers: docs/analysis/synth_engine.md.

Per sample (key = <map>_<split>_<index>):
  thermal.png     (H, W) uint16: generator (day / night condition) on the rendered PAN view, then the sensor stage (geoloc.synth.sensor_stage)
  pan.png         (H, W) uint8: the map rendered through the same camera (the "rendered map view"; 0 where invalid)
  search.png      (S, S') uint8 (search.jpg when search_jpeg_quality > 0): PAN-like single-band crop of the search area
                  (prior disc + footprint), randomised gamma / contrast
  search_valid.png  its valid mask (255 = map data)
  corr.npz        frame -> map at 1/8 resolution: grid u = 8 i + 3.5, v = 8 j + 3.5 (OpenCV pixel centres; 32 x 40 for 256 x 320):
                  px (32, 40, 2) float32 search-crop pixel (col, row; OpenCV pixel centres), enz (32, 40, 3) float32 ground point
                  (E - crop left, crop top - N, Z) m, ok (32, 40) bool
  json            pose (camera centre E/N/Z, yaw / pitch / roll deg, grid convergence, image-centre ground point G, h_agl), camera
                  (K, dist, size), sensor and style parameters, search crop (bounds, gsd, shape, prior), split and block, seed, timings
Seeds: sample i of split s uses numpy default_rng([seed, SPLIT_ID[s], i]) for the CPU stage (pose, render, condition, search crop,
correspondences; stage_a) and default_rng([seed, SPLIT_ID[s], i, 1]) for the sensor stage (stage_b), so serial and parallel generation give
the same samples; deterministic given the seed apart from GPU non-determinism inside the generator (and its batch size).

Geographic split: 1 km blocks of the UTM grid over the map (a block counts when >= 50 % of it has map data), 80 / 10 / 10 train / val /
test by a seeded permutation; the blocks within the nadir footprint radius of a real held-out frame (geoloc.synth.heldout) are forced
into test first. A sample's block is the block of its image-centre ground point; its footprint can reach into neighbouring blocks of
other splits (the fraction of its correspondence points outside own-split blocks is stored as `foreign_frac`).
Leak guard for the real eval: a train / val frame whose rendered footprint touches a forced-test block is redrawn (so no train / val
frame shows the ground of a real held-out frame), and forced-test blocks are masked (0, invalid) in train / val search crops.
Random (non-forced) test blocks can appear in a train / val footprint or crop; their share is in foreign_frac.
"""

import io
import json
import math
import tarfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from geoloc.synth import render as RD
from geoloc.synth import sensor_stage as SS

REPO = Path(__file__).resolve().parents[2]
SPLIT_ID = {"train": 0, "val": 1, "test": 2}
ALL = "all"                            # whole-map mode: every block, no forced-test redraws or masking (e.g. a gate fitted on the map itself)
SEED_ID = {**SPLIT_ID, ALL: 4}          # the rng stream id of a split (4: not a block code)
PARAMETRIC = {"pitch_roll_sigma_deg": 4.0, "pitch_roll_clip_deg": 12.0, "level_p1": (1000.0, 30000.0), "level_span": (300.0, 3000.0),
              "table_n": 4096}           # real_stats: parametric (no real frame is read; serve stretches each frame to its own range)
FORCED = 3                             # block code of a forced-test block
CORR_STEP = 8


# ---------------------------------------------------------------- config, map, DEM

@dataclass
class EngineConfig:
    map: str
    map_dir: Path
    dem_utm: Path
    dem_tiles: list
    epsg: int
    real_set: str | None               # heldout set name of this map's real frames (camera + forced-test blocks); None: no real frame
                                       # is read (needs `cameras` and real_stats parametric; no forced-test block)
    seed: int = 0
    block_m: float = 1000.0
    fracs: tuple = (0.8, 0.1, 0.1)
    alt_m: tuple = (100.0, 3000.0)     # log-uniform AGL (camera above the DEM under it)
    prior_radius_m: float = 5000.0
    search_px: int = 1024              # longer side of the stored search crop
    supersample: int = 2
    min_valid: float = 0.98            # frame pixels with map data
    day_p: float = 0.6
    attitude_jitter_deg: tuple = (0.5, 0.5, 5.0)      # pitch, roll, yaw noise added to a drawn real attitude
    search_gamma: tuple = (0.7, 1.4)
    search_contrast: tuple = (0.85, 1.15)
    search_offset: tuple = (-0.05, 0.05)
    search_jpeg_quality: int = 0       # 0: search crop as lossless PNG; 1-100: JPEG at this quality (smaller shards)
    generator: str = "r7"              # r7 | thermal_map | none (none: the PAN view itself as the 8-bit thermal, for CPU tests)
    generator_weights: str = "data/models_lwir_gen/rgb2lwir_r7_fp32.pt"
    generator_input_mean: float = 93.0   # PAN view scaled (gain, clipped) to this mean before the generator; PSEUDO_IR_PROJECT_LOG 5.24: "mean 93
                                         # like training" for its PAN conversion. 0 = off
    sensor: dict = field(default_factory=dict)
    real_stats: str = "real"           # real: attitudes + sensor levels from the dev frames of both real sets | parametric: PARAMETRIC draws
    parametric: dict = field(default_factory=dict)   # overrides of PARAMETRIC
    # generator thermal_map: a pre-generated thermal raster of this map (geoloc/synth/thermal_map.py), sampled through the same ray cast
    thermal_map: Path | None = None
    thermal_map_condition: str = "day"   # the raster's generator condition (recorded in each sample's style; no per-sample draw is used)
    thermal_map_scale: tuple | None = None   # (lo, hi) raster values -> 0..255; None: uint8 as is / tags THERMAL_LO, THERMAL_HI / percentiles
    # camera file mode (real_set None): {width_px, height_px, sample: interpolate | pick, cameras: {name: {cam_fx, ..., cam_k3}}}
    # (preprocessing/assets/camera.yaml); each frame draws its camera from rng [seed, split, index, 2] (the other streams unchanged)
    cameras: dict | None = None

    @classmethod
    def load(cls, path, map_name: str, **over) -> "EngineConfig":
        y = yaml.safe_load(Path(path).read_text())
        m = y["maps"][map_name]
        kw = {**y.get("defaults", {}), **{k: v for k, v in m.items() if k not in ("map_dir", "dem_utm", "dem_tiles", "thermal_map")}}
        if m.get("thermal_map") or over.get("thermal_map"):
            kw["thermal_map"] = REPO / str(over.pop("thermal_map", None) or m["thermal_map"])
        kw.update({k: v for k, v in over.items() if v is not None})
        for k in ("fracs", "alt_m", "attitude_jitter_deg", "search_gamma", "search_contrast", "search_offset", "thermal_map_scale"):
            if kw.get(k) is not None:
                kw[k] = tuple(kw[k])
        return cls(map=map_name, map_dir=(REPO / m["map_dir"]).resolve(), dem_utm=REPO / m["dem_utm"],
                   dem_tiles=[REPO / t for t in m["dem_tiles"]], **kw)


def build_dem(cfg: EngineConfig, bounds: tuple, res_m: float = 30.0, margin_m: float = 5000.0) -> Path:
    """The DEM in the map's UTM zone over the map bounds + margin (bilinear from the Copernicus GLO-30 tiles), written once."""
    if cfg.dem_utm.exists():
        return cfg.dem_utm
    import rasterio
    from rasterio.merge import merge
    from rasterio.transform import from_origin
    from rasterio.warp import Resampling, reproject
    srcs = [rasterio.open(t) for t in cfg.dem_tiles]
    mosaic, tf = merge(srcs)
    left, bottom, right, top = bounds[0] - margin_m, bounds[1] - margin_m, bounds[2] + margin_m, bounds[3] + margin_m
    w, h = int(math.ceil((right - left) / res_m)), int(math.ceil((top - bottom) / res_m))
    dst_tf = from_origin(left, top, res_m, res_m)
    dst = np.full((h, w), np.nan, np.float32)
    reproject(mosaic[0].astype(np.float32), dst, src_transform=tf, src_crs=srcs[0].crs, src_nodata=srcs[0].nodata,
              dst_transform=dst_tf, dst_crs=f"EPSG:{cfg.epsg}", dst_nodata=np.nan, resampling=Resampling.bilinear)
    cfg.dem_utm.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(cfg.dem_utm, "w", driver="GTiff", width=w, height=h, count=1, dtype="float32", crs=f"EPSG:{cfg.epsg}",
                       transform=dst_tf, nodata=np.nan, compress="deflate") as out:
        out.write(dst, 1)
    for s in srcs:
        s.close()
    return cfg.dem_utm


class Context:
    """The map, DEM, camera, real attitudes and levels, and the blocks of one engine config."""

    def __init__(self, cfg: EngineConfig, blocks: pd.DataFrame | None = None):
        from geoloc.geometry.dem_height import DemSurface
        from geoloc.offline.map_store import PreparedMap
        from geoloc.synth import heldout
        if cfg.real_set is None and (not cfg.cameras or cfg.real_stats != "parametric"):
            raise ValueError("real_set None needs `cameras` (a camera file) and real_stats parametric")
        self.cfg = cfg
        self.manifest = json.loads((cfg.map_dir / "manifest.json").read_text())
        if int(self.manifest["epsg"]) != cfg.epsg:
            raise ValueError(f"map {cfg.map_dir}: EPSG {self.manifest['epsg']} != config {cfg.epsg}")
        b = self.manifest["bounds_utm"]
        self.bounds = (b["left"], b["bottom"], b["right"], b["top"])
        self.native_gsd = float(self.manifest["gsd_m"])
        self.gray = PreparedMap(cfg.map_dir, kind="gray")
        self.dem = DemSurface.from_file(build_dem(cfg, self.bounds))
        if cfg.real_set is None:                                             # camera file mode: no real frame is read
            self.camera = camera_at(cfg.cameras, 0.5)                          # the reference camera (split, footprints)
            self.n_cameras = len(cfg.cameras["cameras"])
            self.attitudes, self.levels = parametric_tables(cfg)
            self.heldout = pd.DataFrame({"lat_gtruth": [], "lon_gtruth": [], "alt": []})
            self.gen = None
            self.set_blocks(blocks if blocks is not None else make_blocks(self))
            return
        real = heldout.frames()
        own = real[real.set == cfg.real_set]
        self.camera = RD.Camera.from_row(own.iloc[0])
        cams = own[["cam_fx", "cam_fy", "cam_cx", "cam_cy", "cam_k1", "cam_k2", "cam_p1", "cam_p2", "cam_k3"]].drop_duplicates()
        self.n_cameras = len(cams)
        if cfg.real_stats == "parametric":
            self.attitudes, self.levels = parametric_tables(cfg)
        elif cfg.real_stats == "real":
            dev = real[real.split == "dev"]                                     # attitudes and levels: dev frames of both sets only
            self.attitudes = dev[["pitch", "roll", "yaw"]].to_numpy(float)
            self.levels = SS.real_levels([REPO / i / f for i, f in zip(dev["images"], dev["filename"])])
        else:
            raise ValueError(f"real_stats must be real | parametric, got {cfg.real_stats!r}")
        self.heldout = own[own.split == "test"]
        self.gen = None
        self.set_blocks(blocks if blocks is not None else make_blocks(self))

    def camera_for(self, split: str, index: int) -> RD.Camera:
        """The camera of sample (split, index): ctx.camera, or in camera file mode a draw from rng [seed, split, index, 2]."""
        if self.cfg.cameras is None:
            return self.camera
        return frame_camera(self.cfg.cameras, np.random.default_rng([self.cfg.seed, SEED_ID[split], index, 2]))

    def set_blocks(self, blocks: pd.DataFrame) -> None:
        """The block table (make_blocks) and its lookups."""
        self.blocks = blocks
        self.by_split = {s: self.blocks[self.blocks.split == s].reset_index(drop=True) for s in SPLIT_ID}
        self.by_split[ALL] = self.blocks.reset_index(drop=True)
        self.block_split = {(int(r.bx), int(r.by)): r.split for r in self.blocks.itertuples()}
        b = self.blocks
        self.bx0, self.by0 = int(b.bx.min()), int(b.by.min())
        self.code = np.full((int(b.by.max()) - self.by0 + 1, int(b.bx.max()) - self.bx0 + 1), -1, np.int8)
        codes = np.where(b.forced_test, FORCED, b.split.map(SPLIT_ID)).astype(np.int8)
        self.code[b.by.to_numpy() - self.by0, b.bx.to_numpy() - self.bx0] = codes

    def block_code(self, E: np.ndarray, N: np.ndarray) -> np.ndarray:
        """Per ground point: 0 train, 1 val, 2 test, 3 forced test (near a real held-out frame), -1 no block (outside / < 50 % map)."""
        bx = np.floor(np.asarray(E) / self.cfg.block_m).astype(np.int64) - self.bx0
        by = np.floor(np.asarray(N) / self.cfg.block_m).astype(np.int64) - self.by0
        h, w = self.code.shape
        inside = (bx >= 0) & (bx < w) & (by >= 0) & (by < h)
        out = np.full(bx.shape, -1, np.int8)
        out[inside] = self.code[by[inside], bx[inside]]
        return out

    def thermal(self):
        """The thermal raster of generator thermal_map (opened lazily; each read opens the file, so forked workers are safe)."""
        if getattr(self, "_thermal", None) is None:
            from geoloc.synth.thermal_map import ThermalRaster
            if self.cfg.thermal_map is None:
                raise ValueError(f"map {self.cfg.map}: generator thermal_map needs `thermal_map:` in the engine config")
            self._thermal = ThermalRaster(self.cfg.thermal_map, self.cfg.epsg, self.cfg.thermal_map_scale)
        return self._thermal

    def generator(self):
        if self.gen is None and self.cfg.generator == "r7":
            from geoloc.synth.lwir_gen import RGB2LWIR
            self.gen = RGB2LWIR(weights=str(REPO / self.cfg.generator_weights), source="nudt")
        return self.gen


CAM_KEYS = ("cam_fx", "cam_fy", "cam_cx", "cam_cy", "cam_k1", "cam_k2", "cam_p1", "cam_p2", "cam_k3")


def camera_at(cams: dict, t: float) -> RD.Camera:
    """The camera at t in [0, 1] between the first two cameras of a camera file (every parameter (1 - t) a + t b; one camera: itself)."""
    c = list(cams["cameras"].values())
    a, b = c[0], c[1] if len(c) > 1 else c[0]
    params = {k: (1.0 - t) * float(a[k]) + t * float(b[k]) for k in CAM_KEYS}
    return RD.Camera.from_row(pd.Series(params), cams["width_px"], cams["height_px"])


def frame_camera(cams: dict, rng: np.random.Generator) -> RD.Camera:
    """One frame's camera from a camera file: sample interpolate (t ~ U(0, 1), all parameters together) or pick (one listed camera)."""
    mode = cams.get("sample", "interpolate")
    if mode == "interpolate":
        return camera_at(cams, float(rng.random()))
    if mode == "pick":
        c = list(cams["cameras"].values())[int(rng.integers(len(cams["cameras"])))]
        return RD.Camera.from_row(pd.Series({k: float(c[k]) for k in CAM_KEYS}), cams["width_px"], cams["height_px"])
    raise ValueError(f"camera file sample must be interpolate | pick, got {mode!r}")


# ---------------------------------------------------------------- geographic split

def footprint_radius_m(alt: float, cam: RD.Camera) -> float:
    """Nadir footprint half-diagonal (pinhole, flat ground)."""
    return 0.5 * math.hypot(cam.width * alt / cam.K[0, 0], cam.height * alt / cam.K[1, 1])


def make_blocks(ctx: Context) -> pd.DataFrame:
    cfg = ctx.cfg
    left, bottom, right, top = ctx.bounds
    g = 50.0
    w = ctx.gray.read(ctx.bounds, gsd_m=g, resampling="average")
    bx0, bx1 = int(math.floor(left / cfg.block_m)), int(math.floor(right / cfg.block_m))
    by0, by1 = int(math.floor(bottom / cfg.block_m)), int(math.floor(top / cfg.block_m))
    rows = []
    for bx in range(bx0, bx1 + 1):
        for by in range(by0, by1 + 1):
            e0, n0 = bx * cfg.block_m, by * cfg.block_m
            c0, c1 = int((e0 - left) / g), int((e0 + cfg.block_m - left) / g)
            r0, r1 = int((top - n0 - cfg.block_m) / g), int((top - n0) / g)
            sub = w.valid[max(r0, 0):max(r1, 0), max(c0, 0):max(c1, 0)]
            frac = float(sub.sum()) / ((cfg.block_m / g) ** 2)
            if frac >= 0.5:
                rows.append({"bx": bx, "by": by, "e0": e0, "n0": n0, "valid_frac": round(frac, 3)})
    b = pd.DataFrame(rows)
    from geoloc.geometry.crs import latlon_to_utm
    if len(ctx.heldout):
        he, hn, _ = latlon_to_utm(ctx.heldout.lat_gtruth.to_numpy(float), ctx.heldout.lon_gtruth.to_numpy(float), epsg=cfg.epsg)
        rad = np.array([footprint_radius_m(a, ctx.camera) for a in ctx.heldout.alt])
    else:                                                               # no real frame: no forced-test block
        he = hn = rad = np.zeros(0)
    cx, cy = b.e0.to_numpy() + cfg.block_m / 2, b.n0.to_numpy() + cfg.block_m / 2
    near = np.zeros(len(b), bool)
    half = cfg.block_m / 2
    for e, n, r in zip(he, hn, rad):                                    # block (square) within r of the frame's truth
        dx = np.maximum(np.abs(cx - e) - half, 0)
        dy = np.maximum(np.abs(cy - n) - half, 0)
        near |= np.hypot(dx, dy) <= r
    b["forced_test"] = near
    n_all = len(b)
    n_test, n_val = max(int(near.sum()), round(cfg.fracs[2] * n_all)), round(cfg.fracs[1] * n_all)
    rest = np.flatnonzero(~near)[np.random.default_rng(cfg.seed).permutation(int((~near).sum()))]
    split = np.array(["train"] * n_all, dtype=object)
    split[near] = "test"
    k = n_test - int(near.sum())
    split[rest[:k]] = "test"
    split[rest[k:k + n_val]] = "val"
    b["split"] = split
    return b


# ---------------------------------------------------------------- one sample

def parametric_tables(cfg: "EngineConfig") -> tuple[np.ndarray, np.ndarray]:
    """(attitudes (n, 3) pitch / roll / yaw deg, levels (n, 2) p1 / span counts) drawn from PARAMETRIC (+ cfg.parametric) with rng [seed, 99]:
    pitch, roll ~ N(0, sigma) clipped to +-clip, yaw ~ U(0, 360); p1, span ~ U(range). No real frame is read."""
    p = {**PARAMETRIC, **(cfg.parametric or {})}
    bad = set(p) - set(PARAMETRIC)
    if bad:
        raise ValueError(f"parametric: unknown keys {sorted(bad)}")
    rng = np.random.default_rng([cfg.seed, 99])
    n, s, c = int(p["table_n"]), float(p["pitch_roll_sigma_deg"]), float(p["pitch_roll_clip_deg"])
    pr = np.clip(rng.normal(0.0, s, (n, 2)), -c, c)
    att = np.c_[pr, rng.uniform(0.0, 360.0, n)]
    lv = np.c_[rng.uniform(*p["level_p1"], n), rng.uniform(*p["level_span"], n)]
    return att, lv


def draw_pose(ctx: Context, split: str, rng: np.random.Generator) -> dict:
    cfg = ctx.cfg
    blk = ctx.by_split[split].iloc[int(rng.integers(len(ctx.by_split[split])))]
    G = (float(blk.e0 + rng.uniform(0, cfg.block_m)), float(blk.n0 + rng.uniform(0, cfg.block_m)))
    h = float(math.exp(rng.uniform(math.log(cfg.alt_m[0]), math.log(cfg.alt_m[1]))))
    pitch, roll, yaw = ctx.attitudes[int(rng.integers(len(ctx.attitudes)))]
    j = cfg.attitude_jitter_deg
    pitch, roll = pitch + rng.normal(0, j[0]), roll + rng.normal(0, j[1])
    yaw = (yaw + rng.normal(0, j[2])) % 360.0
    return {"G": G, "h_agl": h, "pitch": float(pitch), "roll": float(roll), "yaw": float(yaw), "block": (int(blk.bx), int(blk.by))}


def search_crop(ctx: Context, G, fp_m: float, rng: np.random.Generator, mask_forced: bool = False) -> dict:
    cfg = ctx.cfg
    r, t = cfg.prior_radius_m * math.sqrt(rng.random()), rng.uniform(0, 2 * math.pi)
    prior = (G[0] + r * math.cos(t), G[1] + r * math.sin(t))
    half = cfg.prior_radius_m + fp_m
    L, B, R_, T = ctx.bounds
    b = (max(prior[0] - half, L), max(prior[1] - half, B), min(prior[0] + half, R_), min(prior[1] + half, T))
    gsd = max(ctx.native_gsd, max(b[2] - b[0], b[3] - b[1]) / cfg.search_px)
    w = ctx.gray.read(b, gsd_m=gsd, resampling="average")
    x = w.data[0].astype(np.float32) / 255.0
    gm, c, o = rng.uniform(*cfg.search_gamma), rng.uniform(*cfg.search_contrast), rng.uniform(*cfg.search_offset)
    if w.valid.any():
        lo, hi = np.percentile(x[w.valid], [0.5, 99.5])
        x = np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1) ** gm * c + o
    valid = w.valid.copy()
    masked = 0.0
    if mask_forced:
        hh, ww = valid.shape
        E = b[0] + (np.arange(ww) + 0.5) * gsd
        N = b[3] - (np.arange(hh) + 0.5) * gsd
        forced = ctx.block_code(*np.meshgrid(E, N)) == FORCED
        masked = float((forced & valid).mean())
        valid &= ~forced
    img = np.where(valid, np.clip(x * 255 + 0.5, 0, 255), 0).astype(np.uint8)
    return {"img": img, "valid": valid, "masked_forced_frac": masked, "bounds": b, "gsd": gsd, "prior": prior, "gamma": gm, "contrast": c, "offset": o,
            "clipped": b != (prior[0] - half, prior[1] - half, prior[0] + half, prior[1] + half)}


def stage_a(ctx: Context, split: str, index: int, max_tries: int = 50) -> dict:
    """CPU part of one sample: pose, render, condition, generator input, search crop, correspondences. Poses whose frame lacks map / DEM
    data are redrawn (tries counted). Uses rng [seed, split, index]; stage_b uses its own stream [seed, split, index, 1], so the parallel
    and serial paths give the same sample."""
    from geoloc.geometry.convergence import grid_convergence_deg
    from geoloc.geometry.crs import utm_to_latlon
    cfg, cam = ctx.cfg, ctx.camera_for(split, index)
    rng = np.random.default_rng([cfg.seed, SEED_ID[split], index])
    t0 = time.perf_counter()
    leak_redraws = 0
    for tries in range(1, max_tries + 1):
        pose = draw_pose(ctx, split, rng)
        G = pose["G"]
        lat, lon = utm_to_latlon(G[0], G[1], cfg.epsg)
        gamma = float(grid_convergence_deg(lat, lon, cfg.epsg))
        R = RD.cam_to_world(pose["yaw"], pose["pitch"], pose["roll"], gamma)
        try:
            C = RD.place_camera(cam, R, G, pose["h_agl"], ctx.dem)
        except ValueError:
            continue
        if not np.isfinite(C).all():
            continue
        sub, sval, P, rgsd = RD.render(cam, R, C, ctx.dem, ctx.gray, cfg.supersample, ctx.native_gsd)
        pan, pval = RD.downsample(sub, sval, cfg.supersample)
        if pval.mean() < cfg.min_valid:
            continue
        if split not in ("test", ALL) and (ctx.block_code(P[sval.ravel(), 0], P[sval.ravel(), 1]) == FORCED).any():
            leak_redraws += 1
            continue
        if cfg.generator == "thermal_map":                      # the thermal raster through the same rays (no rng used)
            th = ctx.thermal()
            tsub, tval = RD.sample_map(th, P[:, 0].reshape(sub.shape), P[:, 1].reshape(sub.shape), sval, max(rgsd, th.native_gsd))
            if RD.downsample(tsub, tval, cfg.supersample)[1].mean() < cfg.min_valid:
                continue
        break
    else:
        raise RuntimeError(f"{split} {index}: no valid pose in {max_tries} tries")
    t1 = time.perf_counter()
    cond = "day" if rng.random() < cfg.day_p else "night"           # drawn for every source: samples stay paired across sources
    fill = np.where(sval, sub, int(np.median(sub[sval]))).astype(np.uint8)
    gain = 1.0
    extra = {}
    if cfg.generator == "thermal_map":
        cond = cfg.thermal_map_condition
        gen_in = np.where(tval, tsub, int(np.median(tsub[tval]))).astype(np.uint8)
        extra = {"thermal_map": cfg.thermal_map.name, "thermal_valid": float(RD.downsample(tsub, tval, cfg.supersample)[1].mean())}
    elif cfg.generator == "r7":
        x = fill.astype(np.float32)
        if cfg.generator_input_mean:
            gain = float(cfg.generator_input_mean / max(x.mean(), 1.0))
            x = np.clip(x * gain + 0.5, 0, 255)
        gen_in = x.astype(np.uint8)
    elif cfg.generator == "none":
        gen_in = fill
    else:
        raise ValueError(f"unknown generator {cfg.generator!r}")
    t2 = time.perf_counter()
    fp = float(np.max(np.hypot(P[sval.ravel(), 0] - G[0], P[sval.ravel(), 1] - G[1])))
    sc = search_crop(ctx, G, fp, rng, mask_forced=split not in ("test", ALL))
    gu, gv, gr = RD.grid_rays(cam, CORR_STEP)
    Q, qok = RD.cast(cam, R, C, gu, gv, ctx.dem, gr)
    left, top = sc["bounds"][0], sc["bounds"][3]
    px = np.stack([(Q[:, 0] - left) / sc["gsd"] - 0.5, (top - Q[:, 1]) / sc["gsd"] - 0.5], -1)
    enz = np.stack([Q[:, 0] - left, top - Q[:, 1], Q[:, 2]], -1)
    codes = ctx.block_code(Q[qok, 0], Q[qok, 1])
    own = (codes >= 0) if split == ALL else (codes == SPLIT_ID[split]) | ((codes == FORCED) & (split == "test"))
    foreign = float(1.0 - own.mean()) if len(codes) else float("nan")
    t3 = time.perf_counter()
    clat, clon = utm_to_latlon(C[0], C[1], cfg.epsg)
    meta = {"key": f"{cfg.map}_{split}_{index:07d}", "split": split, "index": index, "seed": [cfg.seed, SEED_ID[split], index], "map": cfg.map,
            "epsg": cfg.epsg, "block": list(pose["block"]), "foreign_frac": foreign, "tries": tries, "leak_redraws": leak_redraws,
            "pose": {"C_enz": C.tolist(), "lat": float(clat), "lon": float(clon), "yaw": pose["yaw"], "pitch": pose["pitch"],
                     "roll": pose["roll"], "grid_convergence_deg": gamma, "h_agl": pose["h_agl"],
                     "G_en": list(G), "G_lat": float(lat), "G_lon": float(lon),
                     "G_z": float(ctx.dem.height(np.array([G[0]]), np.array([G[1]]))[0])},
            "camera": cam.as_dict(), "render_gsd_m": rgsd, "frame_valid": float(pval.mean()), "footprint_radius_m": fp,
            "style": {"condition": cond, "generator": cfg.generator, "input_gain": gain, **extra},
            "search": {"bounds": list(sc["bounds"]), "gsd_m": sc["gsd"], "shape": list(sc["img"].shape), "prior_en": list(sc["prior"]),
                       "gamma": sc["gamma"], "contrast": sc["contrast"], "offset": sc["offset"], "clipped": bool(sc["clipped"]),
                       "valid_frac": float(sc["valid"].mean()), "masked_forced_frac": sc["masked_forced_frac"],
                       "band_weights": "single-band source (PAN)"},
            "timings_s": {"render": t1 - t0, "search_corr": t3 - t2}}
    return {"meta": meta, "gen_in": gen_in, "pan": np.where(pval, pan, 0).astype(np.uint8), "search": sc["img"],
            "search_valid": sc["valid"], "corr_px": px.reshape(gu.shape + (2,)).astype(np.float32),
            "corr_enz": enz.reshape(gu.shape + (3,)).astype(np.float32), "corr_ok": qok.reshape(gu.shape)}


def run_generator(ctx: Context, gen_ins: list, conds: list) -> list:
    """Generator on a batch of stage-A inputs (each H x W uint8 PAN view at the render resolution) -> uint8 LWIR at the same size.
    One forward pass for the batch: RGB2LWIR.__call__'s steps (resize to the working size, [-1, 1], condition vector, empty S2 planes)."""
    cfg = ctx.cfg
    if cfg.generator in ("none", "thermal_map"):
        return list(gen_ins)
    import torch

    from geoloc.synth.lwir_gen.generator import N_S2, condition_vector
    gen = ctx.generator()
    h0, w0 = gen_ins[0].shape
    w = gen.work_width // 32 * 32
    h = max(32, int(round(h0 * w / w0 / 32)) * 32)
    xs = [cv2.resize(x, (w, h), interpolation=cv2.INTER_AREA if w < w0 else cv2.INTER_LINEAR) if (w, h) != (w0, h0) else x for x in gen_ins]
    t = torch.from_numpy(np.stack(xs)).float().to(gen.device)[:, None].expand(-1, 3, -1, -1) / 127.5 - 1
    c = torch.from_numpy(np.stack([condition_vector(k, None, None, "nudt") for k in conds])).to(gen.device)
    st = torch.zeros(len(xs), N_S2, h, w, device=gen.device)
    with torch.no_grad():
        y = gen.G(t, c, st)[:, 0].float().cpu().numpy()
    y = np.clip((y + 1) * 127.5 + 0.5, 0, 255).astype(np.uint8)
    return [cv2.resize(v, (w0, h0), interpolation=cv2.INTER_CUBIC) if (w, h) != (w0, h0) else v for v in y]


def stage_b(ctx: Context, a: dict, lw: np.ndarray, gen_s: float = float("nan")) -> dict:
    """Finish a stage-A sample with the generator output lw: resize to the camera, sensor stage (rng [seed, split, index, 1])."""
    cfg, m = ctx.cfg, a["meta"]
    t0 = time.perf_counter()
    lw8 = cv2.resize(lw, (int(m["camera"]["width"]), int(m["camera"]["height"])), interpolation=cv2.INTER_AREA)   # this frame's camera
    thermal, sp = SS.apply(lw8, np.random.default_rng(m["seed"] + [1]), ctx.levels, SS.SensorConfig(**cfg.sensor))
    meta = {**m, "sensor": sp, "timings_s": {**m["timings_s"], "generator": gen_s, "sensor": time.perf_counter() - t0}}
    return {"meta": meta, "thermal": thermal, **{k: v for k, v in a.items() if k not in ("meta", "gen_in")}}


def make_sample(ctx: Context, split: str, index: int, max_tries: int = 50) -> dict:
    """One sample (images + metadata), serially: stage_a, the generator on a batch of 1, stage_b."""
    a = stage_a(ctx, split, index, max_tries)
    t0 = time.perf_counter()
    lw = run_generator(ctx, [a["gen_in"]], [a["meta"]["style"]["condition"]])[0]
    return stage_b(ctx, a, lw, time.perf_counter() - t0)


# ---------------------------------------------------------------- shards

def _png(a: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", a)
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return buf.tobytes()


def encode(s: dict, jpeg_quality: int = 0) -> dict:
    """The tar members of one sample: {suffix: bytes}. jpeg_quality > 0 stores the search crop as search.jpg."""
    z = io.BytesIO()
    np.savez_compressed(z, px=s["corr_px"], enz=s["corr_enz"], ok=s["corr_ok"])
    if jpeg_quality:
        ok, buf = cv2.imencode(".jpg", s["search"], [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)])
        search = ("search.jpg", buf.tobytes())
    else:
        search = ("search.png", _png(s["search"]))
    return {"thermal.png": _png(s["thermal"]), "pan.png": _png(s["pan"]), search[0]: search[1],
            "search_valid.png": _png(s["search_valid"].astype(np.uint8) * 255), "corr.npz": z.getvalue(),
            "json": json.dumps(s["meta"], separators=(",", ":")).encode()}


def decode(members: dict) -> dict:
    """Inverse of encode: {suffix: bytes} -> the sample's arrays + meta."""
    img = lambda b, f=cv2.IMREAD_UNCHANGED: cv2.imdecode(np.frombuffer(b, np.uint8), f)    # noqa: E731
    z = np.load(io.BytesIO(members["corr.npz"]))
    return {"meta": json.loads(members["json"]), "thermal": img(members["thermal.png"]), "pan": img(members["pan.png"]),
            "search": img(members["search.png"] if "search.png" in members else members["search.jpg"]), "search_valid": img(members["search_valid.png"]) > 0,
            "corr_px": z["px"], "corr_enz": z["enz"], "corr_ok": z["ok"]}


def read_shard(path):
    """Yield decoded samples of one tar shard, in order."""
    with tarfile.open(path) as tf:
        cur, members = None, {}
        for m in tf.getmembers():
            key, _, suffix = m.name.partition(".")
            if cur is not None and key != cur:
                yield decode(members)
                members = {}
            cur = key
            members[suffix] = tf.extractfile(m).read()
        if members:
            yield decode(members)


class ShardWriter:
    def __init__(self, out: Path, prefix: str, shard_size: int, jpeg_quality: int = 0):
        self.out, self.prefix, self.size, self.jpeg_quality = Path(out), prefix, int(shard_size), int(jpeg_quality)
        self.out.mkdir(parents=True, exist_ok=True)
        self.tf, self.n, self.shard, self.rows = None, 0, -1, []

    def add(self, s: dict) -> None:
        if self.tf is None or self.n % self.size == 0:
            self.close_shard()
            self.shard += 1
            self.path = self.out / f"{self.prefix}-{self.shard:05d}.tar"
            self.tf = tarfile.open(self.path, "w")
        key = s["meta"]["key"]
        for suffix, data in encode(s, self.jpeg_quality).items():
            ti = tarfile.TarInfo(f"{key}.{suffix}")
            ti.size, ti.mtime = len(data), 0
            self.tf.addfile(ti, io.BytesIO(data))
        m = s["meta"]
        self.rows.append({"key": key, "shard": self.path.name, "split": m["split"], "index": m["index"], "block_x": m["block"][0],
                          "block_y": m["block"][1], "h_agl": m["pose"]["h_agl"], "yaw": m["pose"]["yaw"], "pitch": m["pose"]["pitch"],
                          "roll": m["pose"]["roll"], "G_e": m["pose"]["G_en"][0], "G_n": m["pose"]["G_en"][1],
                          "condition": m["style"]["condition"], "inverted": m["sensor"]["inverted"], "foreign_frac": m["foreign_frac"],
                          "tries": m["tries"], "leak_redraws": m["leak_redraws"], **{f"t_{k}": v for k, v in m["timings_s"].items()}})
        self.n += 1

    def close_shard(self) -> None:
        if self.tf is not None:
            self.tf.close()
            self.tf = None

    def close(self) -> pd.DataFrame:
        self.close_shard()
        return pd.DataFrame(self.rows)
