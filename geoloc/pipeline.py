"""Online steps 1-4 for one image, plus the step-5 signals: what geoloc.cli runs per query.

    p = Pipeline(cfg, grid, prepared_map, encoder, matcher)
    out = p.locate(image_path, meta_row, camera, prior_lat, prior_lon)
    out["latitude"], out["longitude"], out["signals"], out["timings"]

locate() = cell_for() -> decode() -> texture -> coarse() -> verify(); the benchmark
(benchmarks/stages.py) calls the same methods so it measures this code path (its coarse and
verify are cached apart). The coarse feature level is chosen per image by
geoloc.coarse.levels.choose_cell (config coarse.level_mode; fixed = always coarse.cell_m).

The image is decoded once, at the resolution verification needs (the finer of the two
GSDs; the verify GSD may depend on the altitude, geoloc.verify.verify.verify_gsd); coarse
search downsamples it itself (geoloc.normalize pre-downscale). Verification gets the image's
coarse cell size, which sets its map margin (verify_margin). Signals =
coarse signals + verification signals (v_*) + context (agl, texture_score, query_cells), the
same names as the training data of scripts/train_confidence.py.
"""

import time

import numpy as np

from geoloc.coarse.levels import choose_cell
from geoloc.coarse.search import coarse_locate, high_alt_nms
from geoloc.geometry.camera import intrinsics_from_config
from geoloc.geometry.crs import latlon_to_utm, utm_to_latlon
from geoloc.io.uav_visloc import decode_reduction, read_drone_image, texture_score
from geoloc.verify.verify import verify_candidates, verify_gsd


class Pipeline:
    def __init__(self, cfg: dict, grid, prepared_map, encoder, matcher):
        """grid: the map's FeatureGrid at coarse.cell_m, or {cell_m: FeatureGrid} with every
        level the config can choose (adaptive mode: coarse.levels_m); prepared_map: PreparedMap
        read by verification (verify.map_kind). A step's inputs may be None if it is not used."""
        self.cfg, self.map = cfg, prepared_map
        self.grids = {float(c): g for c, g in grid.items()} if isinstance(grid, dict) else \
            ({float(grid.cell_m): grid} if grid is not None else {})
        self.encoder, self.matcher = encoder, matcher
        self.cfog_map = None     # the gray PreparedMap of coarse.cfog (set by the benchmark's coarse stage); None = no CFOG
        self.ccfg, self.vcfg = cfg["coarse"], cfg["verify"]
        self.radius = float(cfg["prior"]["radius_m"])
        self.texture_width = int(cfg["uav_visloc"]["texture"]["width_px"])
        if self.ccfg.get("high_alt_nms"):                    # validated now, not at the first high frame
            high_alt_nms(self.ccfg, 0.0)
        self.patch_px = encoder.patch_px if encoder is not None else \
            int(cfg["features"]["model"]["patch_px"])

    @property
    def grid(self):
        """The grid of the configured cell_m (fixed mode), e.g. for its UTM zone."""
        return self.grids.get(float(self.ccfg["cell_m"])) or next(iter(self.grids.values()), None)

    def cell_for(self, meta_row, camera: dict) -> float:
        """Coarse cell size (m) for this image (geoloc.coarse.levels.choose_cell)."""
        return choose_cell(float(meta_row.agl), camera, self.ccfg, self.patch_px)

    def out_gsd(self, cell_m: float, meta_row, camera: dict) -> float:
        """Decode GSD: the finer of verification's (per image) and the coarse query's
        (cell / patch)."""
        return min(verify_gsd(float(meta_row.agl), camera, self.vcfg),
                   float(cell_m) / self.patch_px)

    def decode(self, image_path, meta_row, camera: dict, cell_m: float | None = None) -> np.ndarray:
        cell = self.cell_for(meta_row, camera) if cell_m is None else cell_m
        native_gsd = float(meta_row.agl) / intrinsics_from_config(camera)[0, 0]
        return read_drone_image(image_path, decode_reduction(native_gsd, self.out_gsd(cell, meta_row, camera)))

    def coarse(self, img, meta_row, camera: dict, prior_lat: float, prior_lon: float,
               cell_m: float | None = None):
        """Steps 1-3 at this image's level: (query, CoarseResult or None)."""
        cell = self.cell_for(meta_row, camera) if cell_m is None else float(cell_m)
        if cell not in self.grids:
            how = (f"level_mode adaptive chose {cell:g} m for AGL {float(meta_row.agl):.0f} m "
                   f"from levels_m {self.ccfg.get('levels_m')}"
                   if self.ccfg.get("level_mode", "fixed") == "adaptive"
                   else f"coarse.cell_m is {cell:g} m")
            raise KeyError(f"no feature grid at {cell:g} m: {how}; loaded levels "
                           f"{sorted(self.grids) or 'none'}. Encode it (scripts/encode_map.py "
                           f"--cells {cell:g}) and load every level the config can choose "
                           "(geoloc.coarse.levels.levels_needed)")
        grid = self.grids[cell]
        ccfg = self.ccfg if cell == float(self.ccfg["cell_m"]) else {**self.ccfg, "cell_m": cell}
        pre = (self.cfg.get("features") or {}).get("preprocess")
        if pre:                                              # features.preprocess: the query gets the map's local normalisation (default off)
            ccfg = {**ccfg, "query": {**ccfg["query"], "preprocess": pre}}
        if self.ccfg.get("high_alt_nms"):                   # coarse.high_alt_nms: smaller NMS radius + wider re-rank pool at high AGL (default off)
            ccfg = high_alt_nms(ccfg, float(meta_row.agl))
        pe, pn, _ = latlon_to_utm(prior_lat, prior_lon, epsg=grid.epsg)
        q, res = coarse_locate(img, meta_row, camera, grid, (float(pe), float(pn)),
                               ccfg, self.encoder, self.radius)
        if (ccfg.get("cfog") or {}).get("enabled"):          # coarse.cfog mode A: CFOG rerank on the gray map (default off)
            from geoloc.coarse.cfog_rerank import rerank
            res = rerank(res, q, self.cfog_map, ccfg, image=img, meta_row=meta_row, camera_cfg=camera)
        return q, res

    def verify(self, img, meta_row, camera: dict, peaks: list, cell_m: float | None = None,
               deadline: float | None = None, limit=None):
        """Step 4 on coarse peaks (e, n in the map's UTM zone) found at cell_m (default: this
        image's level): VerifyResult. deadline: time.monotonic() value after which no further candidate is
        started (the serve watchdog; None in the benchmark); limit: the serve's geoloc.verify.budget.Budget (None in the benchmark)."""
        cell = self.cell_for(meta_row, camera) if cell_m is None else float(cell_m)
        return verify_candidates(img, meta_row, camera, self.map, peaks, self.matcher, self.vcfg,
                                 cell, deadline=deadline, limit=limit)

    def locate(self, image_path, meta_row, camera: dict, prior_lat: float,
               prior_lon: float) -> dict:
        """Answer position (lat/lon, NaN if no candidate), signals and timings of one image."""
        t0 = time.perf_counter()
        cell = self.cell_for(meta_row, camera)
        img = self.decode(image_path, meta_row, camera, cell)
        tex, _ = texture_score(image_path, self.texture_width)
        t1 = time.perf_counter()
        q, res = self.coarse(img, meta_row, camera, prior_lat, prior_lon, cell)
        t2 = time.perf_counter()
        signals = {"agl": float(meta_row.agl), "texture_score": tex, "query_cells": q.n,
                   "cell_m": cell}
        timings = {"decode_s": t1 - t0, "coarse_s": t2 - t1}
        if res is None or not res.peaks:
            timings["total_s"] = time.perf_counter() - t0
            return {"latitude": np.nan, "longitude": np.nan, "signals": signals,
                    "timings": timings, "n_candidates": 0}
        v = self.verify(img, meta_row, camera, res.peaks, cell)
        lat, lon = utm_to_latlon(v.e, v.n, self.grids[cell].epsg)
        signals.update(res.signals)
        signals.update(v.signals)
        timings.update({"verify_s": v.timings["verify_s"], **{f"coarse_{k}": t
                                                             for k, t in res.timings.items()},
                        "total_s": time.perf_counter() - t0})
        return {"latitude": float(lat), "longitude": float(lon), "signals": signals,
                "timings": timings, "n_candidates": len(res.peaks)}
