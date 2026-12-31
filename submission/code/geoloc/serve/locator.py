"""Locator: the whole per-image path of the shipped pipeline, in process (submission plan stage S2).

    loc = Locator(cfg, store_dir=..., map_dir=..., encoder=..., matcher=..., gate=ServeGate.load(...))
    ans = loc.locate(row, "/data/dataset/images/<file>.png")        # row: the kit's metadata row as a dict of strings
    ans.status, ans.lat, ans.lon, ans.confidence, ans.info

This is `geoloc.pipeline.Pipeline` (decode -> coarse -> verify) driven by one metadata row instead of the benchmark tables, so
the answers are the benchmark's answers. Differences from the benchmark, all deliberate:
  * the two 8-bit frames (1-99 % stretch for coarse, min-max + CLAHE for the fine stage) are computed from the raw 16-bit frame
    of THIS image and written to a scratch folder, then read back through the very same decode as before (bit-for-bit the
    same resampling as the pre-baked PNGs of the benchmark);
  * the camera and lens come from the row, the heading from yaw and the grid convergence at the search centre, and the true
    position is NaN (geoloc.serve.row);
  * the search region and the prior come from `lat_sc, lon_sc` (config coarse.search.region: prior_disc in the shipped config);
  * the gate is the saved Thermal-UAV gate (geoloc.serve.gate), the decision is the same rule: answer iff E[points] > 0.
Nothing is kept between images except loaded models, the memory-mapped map store and a scratch folder that is overwritten.
"""

import json
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from geoloc.coarse.levels import levels_needed
from geoloc.coarse.stats import encoder_of, grid_transform
from geoloc.geometry.attitude import with_geometry
from geoloc.geometry.crs import utm_to_latlon
from geoloc.io.frame_prep import prepare_frame
from geoloc.offline.features import load_feature_level
from geoloc.offline.map_store import PreparedMap
from geoloc.pipeline import Pipeline
from geoloc.serve import row as R
from geoloc.verify import budget


@dataclass
class Answer:
    status: str                      # "match" | "no_match"
    lat: float = float("nan")        # the position found, also kept on no_match when there is one (never scored)
    lon: float = float("nan")
    confidence: float = float("nan")  # P(answer earns points), informational
    reason: str = ""
    info: dict = field(default_factory=dict)


class Locator:
    def __init__(self, cfg: dict, *, store_dir, map_dir, encoder, matcher, gate, scratch=None, log=print):
        self.cfg, self.gate, self.log = cfg, gate, log
        self.serve = cfg["serve"]
        self.conventions = self.serve["conventions"]
        vcfg = cfg["verify"]
        use_dim = cfg["coarse"].get("use_dim")
        levels = levels_needed(cfg["coarse"])
        grids = {c: load_feature_level(store_dir, c, use_dim=use_dim) for c in levels}       # memory-mapped
        have = json.loads((Path(store_dir) / "manifest.json").read_text()).get("preprocess")     # map pre-processing of the features (experimental)
        if have or cfg["features"].get("preprocess"):
            raise ValueError(f"features.preprocess (store: {have}, config: {cfg['features'].get('preprocess')}) is not part of the shipped pipeline")
        self.pipe = Pipeline(cfg, grids, PreparedMap(Path(map_dir), kind=vcfg["map_kind"]), encoder, matcher)
        if (cfg["coarse"].get("cfog") or {}).get("enabled"):      # CFOG rerank reads the gray map: the same small map the verify stage reads
            self.pipe.cfog_map = PreparedMap(Path(map_dir), kind="gray")
        for g in grids.values():                       # loads the map statistics + the fitted transform now, not at the first image
            grid_transform(g, cfg["coarse"]["query"], log=log, encoder=encoder_of(cfg["coarse"]))
        self.epsg = int(next(iter(grids.values())).epsg)
        self._tmp = tempfile.TemporaryDirectory(prefix="frames_", dir=scratch)
        self.scratch = Path(self._tmp.name)

    # ---- frames -------------------------------------------------------------------------------------------------------
    def frames(self, raw: np.ndarray, r: dict) -> tuple[Path, Path, dict]:
        """Write the coarse frame (percentile stretch) and the fine frame (min-max + CLAHE) of this image; return the paths and
        the camera entry of the prepared frame (with the run's geometry switches)."""
        h, w = raw.shape[:2]
        K, dist, K_new = R.lens_model(r, w, h)
        pct = tuple(self.serve.get("stretch_percentiles", (1, 99)))
        p_coarse, p_fine = self.scratch / "coarse.png", self.scratch / "fine.png"
        cv2.imwrite(str(p_coarse), prepare_frame(raw, K, dist, K_new, pct, "percentile"))
        cv2.imwrite(str(p_fine), prepare_frame(raw, K, dist, K_new, pct, "clahe", self.serve.get("clahe")))
        cam = with_geometry({"CAM": R.camera_cfg(r, w, h)}, self.cfg)["CAM"]
        return p_coarse, p_fine, cam

    # ---- one image ----------------------------------------------------------------------------------------------------
    def locate(self, row: dict, image_path, deadline: float | None = None) -> Answer:
        """deadline: a time.monotonic() value (the serve watchdog's soft limit). With it, a further candidate is started only if its expected
        time (running 90th percentile of this image's candidates; serve.per_candidate_s before the first) still ends before it; a HardTimeout
        in the verification ends it with the candidates finished so far. It never changes an answer that finishes before it, and the
        benchmark equivalence runs pass None. Every image leaves a per-stage trace (ans.info["trace"], one line, geoloc.verify.budget)."""
        trace = budget.begin()
        try:
            ans = self._locate(row, image_path, deadline)
        finally:
            tr = budget.finish()
        ans.info["trace"] = tr
        return ans

    def _locate(self, row: dict, image_path, deadline: float | None) -> Answer:
        t0 = time.perf_counter()
        limit = None if deadline is None else budget.Budget(deadline, float(self.serve.get("per_candidate_s", 2.5)))
        stats0 = getattr(self.pipe.matcher, "engine_stats", None)
        if stats0 and stats0():
            budget.current.flags["fb"] = 0                                    # every STAGES line of a TensorRT run carries the fallback count
        with budget.stage("decode"):
            r = R.parse_row(row)
            raw = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
            if raw is None or raw.dtype != np.uint16 or raw.ndim != 2:
                raise ValueError(f"{image_path}: expected a 16-bit grayscale PNG")
            meta = R.meta_series(r, self.epsg, self.conventions, self.cfg["scoring"])
            p_coarse, p_fine, cam = self.frames(raw, r)
            pipe = self.pipe
            cell = pipe.cell_for(meta, cam)
            img = pipe.decode(p_coarse, meta, cam, cell)
        with budget.stage("coarse"):
            q, res = pipe.coarse(img, meta, cam, r["lat_sc"], r["lon_sc"], cell)
        t1 = time.perf_counter()
        info = {"cell_m": cell, "t_coarse_s": t1 - t0, "n_peaks": 0 if res is None else len(res.peaks)}
        if res is not None and "cfog_s" in res.timings:
            info["t_cfog_s"] = float(res.timings["cfog_s"])
            budget.current.add("cfog", info["t_cfog_s"])                  # part of "coarse", shown separately
        if res is None or not res.peaks:
            return Answer("no_match", reason="no coarse candidate", info=info)
        if deadline is not None and time.monotonic() > deadline:
            budget.current.flags["soft"] = 1
            return Answer("no_match", reason="deadline before verification", info=info)
        with budget.stage("fine_frame"):
            fine = pipe.decode(p_fine, meta, cam)
        stats = getattr(pipe.matcher, "engine_stats", None)
        fb0 = (stats() or {}).get("fallbacks", 0) if stats else 0
        try:
            with budget.stage("verify"):
                v = pipe.verify(fine, meta, cam, res.peaks, cell, deadline=None, limit=limit)
        finally:
            if stats and stats():
                budget.current.flags["fb"] = stats()["fallbacks"] - fb0     # PyTorch fallbacks of the TensorRT parts during THIS image
        info["t_verify_s"] = time.perf_counter() - t1
        if not (np.isfinite(v.e) and np.isfinite(v.n)):
            return Answer("no_match", reason="no verified position", info=info)
        lat, lon = utm_to_latlon(v.e, v.n, self.epsg)
        sig = {"n_peaks": len(res.peaks), **res.signals, **v.signals, "sigma_m": float(meta.sigma_m)}
        with budget.stage("gate"):
            P, E, p_pos, ans = self.gate.decide(pd.DataFrame([sig]), self.cfg["scoring"], self.cfg["decide"])
        info.update({"signals": sig, "P": P[0].tolist(), "E": float(E[0])})
        if bool(ans[0]):
            return Answer("match", float(lat), float(lon), float(p_pos[0]), f"E={E[0]:+.2f} > 0", info)
        return Answer("no_match", float(lat), float(lon), float(p_pos[0]), f"E={E[0]:+.2f} <= 0", info)
