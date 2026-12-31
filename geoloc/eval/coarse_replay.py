"""Replay the coarse search of chosen frames of a benchmark run, exactly as the run did it
(notebooks/04_coarse_search_explained.ipynb). The run folder keeps only signals and peaks
(per_image.parquet, candidates.parquet); the heat map is recomputed here from the run's own
config.yaml, so the pictures match the run.

    run = load_run(latest_run(ROOT / "outputs/benchmark", "thermal_quick"))
    picks = pick_frames(run.images)                      # name, reason
    rp = Replay(run.cfg, root=ROOT)                      # encoder, grids, cameras, meta, priors
    fr = rp.frame(name)                                  # query, CoarseResult, truth diagnostics
    fr_whole = rp.frame(name, region="whole_map")
    fr.matches_run(run.candidates)                       # top-1 equals the run's (within 1 m)

All paths in the run's config are resolved from `root` (the repo), as notebooks require.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from geoloc.eval import datasets as ds

PAIR_AREAS = ("city2", "village2")   # areas flown both by day and by night (Thermal-UAV dev)
# the city2 night frame of notebooks 04 / 05 (truth rank 392 in the prior-disc run)
CITY2_NIGHT = "DJI_202602012334_020_train_changsha_city2_300_ortho_night_DJI_20260201235020_0020_T.JPG"


@dataclass
class Run:
    dir: Path
    cfg: dict
    images: pd.DataFrame
    candidates: pd.DataFrame
    provenance: dict


def latest_run(out_root, set_name: str = "thermal_quick") -> Path:
    """The most recently written <out_root>/<run>/<set_name>/ folder with a per_image.parquet."""
    runs = [p.parent for p in Path(out_root).glob(f"*/{set_name}/per_image.parquet")]
    if not runs:
        raise FileNotFoundError(f"no {set_name} run under {out_root}: this reads run folders of the old "
                                f"benchmark (git tag pre-bench-refactor); bench/ writes outputs/runs/ instead")
    return max(runs, key=lambda d: (d / "per_image.parquet").stat().st_mtime)


def load_run(run_dir) -> Run:
    d = Path(run_dir)
    cfg = yaml.safe_load((d / "config.yaml").read_text())
    prov = json.loads((d / "metrics.json").read_text()).get("provenance", {}) \
        if (d / "metrics.json").exists() else {}
    return Run(d, cfg, pd.read_parquet(d / "per_image.parquet"),
               pd.read_parquet(d / "candidates.parquet"), prov)


def _middle(df: pd.DataFrame) -> pd.Series | None:
    """The middle row (by name) of df, or None (deterministic, not the extreme case)."""
    if not len(df):
        return None
    df = df.sort_values("name")
    return df.iloc[len(df) // 2]


def pick_centering_frames(images: pd.DataFrame, water_top1: set | None = None,
                          named: str = CITY2_NIGHT) -> pd.DataFrame:
    """Fixed frames for the centring notebook (columns name, case): the named frame, 2 top-1
    successes, 2 deep misses (the two middle frames, by name, of those with truth rank > 100),
    and 1 lake-decoy frame (a wrong top-1 on water: names in water_top1). Deterministic."""
    df = images.sort_values("name")
    df = df[df.name != named]                     # the named frame is its own case
    rank = df.gt_peak_rank

    def middle(m, k):
        """k frames at evenly spaced interior positions (not the extremes) of the matches."""
        sub = df[m.fillna(False).to_numpy(bool) & ~df.name.isin([o["name"] for o in out])]
        if len(sub) <= k:
            return list(sub.name)
        idx = sorted({int(round((j + 1) * (len(sub) - 1) / (k + 1))) for j in range(k)})
        return list(sub.iloc[idx].name)
    out = [{"name": named, "case": "city2 night"}] if named in set(images.name) else []
    lake = df.name.isin(water_top1 or set()) & (df.coarse_err_m >= 100)
    for case, m, k in (("success", (rank == 1) & (df.coarse_err_m < 100), 2),
                       ("lake decoy", lake, 1), ("deep miss", rank > 100, 2)):
        out += [{"name": n, "case": case} for n in middle(m, k)]   # no frame twice
    order = {"city2 night": 0, "success": 1, "deep miss": 2, "lake decoy": 3}
    return pd.DataFrame(out).sort_values("case", key=lambda c: c.map(order), kind="stable") \
        .reset_index(drop=True)


def pick_frames(images: pd.DataFrame, areas=PAIR_AREAS) -> pd.DataFrame:
    """One frame per case (columns name, reason, case): a top-1 success, a truth ranked 2-10,
    a truth ranked > 10 with gt_truth_z > 2, a blind frame (gt_truth_z <= 0), and a day/night
    pair from the same area (the night frame nearest the day frame's truth). Needs the
    truth-rank columns (geoloc.eval.diagnostics) and day_night / area; missing cases are
    skipped."""
    df = images
    need = {"gt_peak_rank", "gt_truth_z", "coarse_err_m"}
    if not need <= set(df):
        raise ValueError(f"run has no truth-rank columns {sorted(need - set(df))}: re-run the "
                         "benchmark with this code")
    rank, z = df.gt_peak_rank, df.gt_truth_z
    cases = [("success", "top-1 success (truth rank 1, top-1 < 100 m)",
              (rank == 1) & (df.coarse_err_m < 100)),
             ("rank2_10", "truth ranked 2-10 among distinct places", rank.between(2, 10)),
             ("rank_gt10_z2", "truth ranked > 10 but z > 2 (stands out, still beaten)",
              (rank > 10) & (z > 2)),
             ("blind", "blind: the truth scores at or below the average (z <= 0)", z <= 0)]
    out = []
    for case, reason, m in cases:
        r = _middle(df[m.fillna(False).to_numpy(bool)])
        if r is not None:
            out.append({"name": r["name"], "reason": reason, "case": case})
    if {"day_night", "area"} <= set(df):
        for area in areas:
            day = df[(df.area == area) & (df.day_night == "day")]
            night = df[(df.area == area) & (df.day_night == "night")]
            d = _middle(day)
            if d is None or not len(night):
                continue
            dist = np.hypot(night.lat - d["lat"], (night.lon - d["lon"]) * np.cos(np.radians(d["lat"])))
            nt = night.loc[dist.idxmin()]
            out += [{"name": d["name"], "reason": f"day/night pair in {area}: day", "case": "pair_day"},
                    {"name": nt["name"], "reason": f"day/night pair in {area}: night", "case": "pair_night"}]
            break
    return pd.DataFrame(out, columns=["name", "reason", "case"])


@dataclass
class Frame:
    """One replayed frame. scores: (R, Hp, Wp) per-rotation scores, -inf where not allowed;
    truth_yx / prior_en / truth_en in the result's window; nms_radius_cells as the search."""
    name: str
    row: pd.Series
    camera: dict
    cell_m: float
    raw: np.ndarray
    q: object
    res: object
    scores: np.ndarray
    diag: dict
    truth_en: tuple
    prior_en: tuple
    truth_yx: tuple
    nms_radius_cells: float
    radius_m: float
    region: str

    def matches_run(self, candidates: pd.DataFrame, tol_m: float = 1.0) -> bool:
        """The replayed top-1 lies within tol_m of the run's top-1 (same code, same config)."""
        from geoloc.geometry.crs import latlon_to_utm
        c = candidates[(candidates.name == self.name) & (candidates["rank"] == 1)]
        if not len(c) or not self.res.peaks:
            return not len(c) and not self.res.peaks
        e, n, _ = latlon_to_utm(float(c.latitude.iloc[0]), float(c.longitude.iloc[0]),
                                epsg=self.res.window.epsg)
        p = self.res.peaks[0]
        return bool(np.hypot(p["e"] - float(e), p["n"] - float(n)) <= tol_m)


class Replay:
    """The run's coarse step for single frames: encoder, feature grids (per level), cameras,
    meta and priors, all from the run's config with paths resolved from root."""

    def __init__(self, cfg: dict, root=Path("."), device: str | None = None):
        from geoloc.train.spectradino.encoder import make_query_encoder

        self.cfg, self.root, self.device = cfg, Path(root), device
        self.meta = pd.read_parquet(self._abs(ds.meta_path(cfg))).set_index("filename",
                                                                             drop=False)
        self.priors = pd.read_parquet(self._abs(ds.priors_path(cfg))).set_index("name")
        self.cams = yaml.safe_load(open(self._abs(ds.cameras_path(cfg))))["cameras"]
        self.encoder = make_query_encoder(cfg)
        self._grids = {}

    def _abs(self, p) -> Path:
        p = Path(p)
        return p if p.is_absolute() else self.root / p

    def grid(self, map_name: str, cell_m: float):
        from geoloc.offline.features import load_feature_level, store_for
        key = (map_name, float(cell_m))
        if key not in self._grids:
            self._grids[key] = load_feature_level(self._abs(store_for(self.cfg, map_name)),
                                                  float(cell_m),
                                                  use_dim=self.cfg["coarse"].get("use_dim"))
        return self._grids[key]

    def prepared_map(self, kind: str = "rgb"):
        from geoloc.offline.map_store import PreparedMap
        m = ds.map_name(self.cfg, self.meta.iloc[0])
        return PreparedMap(self._abs(Path(self.cfg["paths"]["maps"]) / m), kind=kind)

    def frame(self, name: str, region: str | None = None, overrides: dict | None = None) -> Frame:
        """Steps 1-3 of one frame as in the run (region: override coarse.search.region)."""
        from geoloc.coarse.search import correlate_tiled, nms_radius_cells
        from geoloc.coarse.window import allowed_mask, placement_of_centre
        from geoloc.eval.diagnostics import truth_diagnostics
        from geoloc.geometry.crs import latlon_to_utm
        from geoloc.io.uav_visloc import read_drone_image
        from geoloc.pipeline import Pipeline

        from geoloc.eval.benchmark import deep_merge
        cfg = deep_merge(self.cfg, overrides or {})        # e.g. {"coarse": {"query": {"center": "self"}}}
        if region is not None:
            cfg["coarse"]["search"]["region"] = region
        row = self.meta.loc[name]
        cam = self.cams[row["camera_id"]]
        path = self._abs(ds.image_path(cfg, row))
        probe = Pipeline(cfg, {}, None, self.encoder, None)
        cell = probe.cell_for(row, cam)
        grid = self.grid(ds.map_name(cfg, row), cell)
        pipe = Pipeline(cfg, {cell: grid}, None, self.encoder, None)
        img = pipe.decode(path, row, cam, cell)
        pr = self.priors.loc[name]
        q, res = pipe.coarse(img, row, cam, float(pr.prior_lat), float(pr.prior_lon), cell)
        if res is None:
            raise ValueError(f"{name}: the prior box misses the map")
        te, tn, _ = latlon_to_utm(float(row["lat"]), float(row["lon"]), epsg=grid.epsg)
        pe, pn, _ = latlon_to_utm(float(pr.prior_lat), float(pr.prior_lon), epsg=grid.epsg)
        ccfg = {**cfg["coarse"], "cell_m": cell}
        diag = truth_diagnostics(res, q, (float(te), float(tn)), ccfg)
        sc, ct = correlate_tiled(res.window.features, res.window.valid, q.features, q.valid,
                                 self.device, ccfg["search"]["fp16"],
                                 ccfg["search"].get("max_window_cells"),
                                 ccfg["search"].get("backend", "conv"))
        ok = allowed_mask(res.window, ct, q.valid.sum(axis=(1, 2)), q.n,
                          float(cfg["prior"]["radius_m"]), ccfg["window"]["min_map_overlap"])
        y, x = placement_of_centre(res.window, float(te), float(tn), q.n)
        return Frame(name, row, cam, cell, read_drone_image(path), q, res,
                     np.where(ok, sc, -np.inf).astype(np.float32), diag, (float(te), float(tn)),
                     (float(pe), float(pn)), (int(round(float(y))), int(round(float(x)))),
                     float(nms_radius_cells(q, ccfg, cell)), float(cfg["prior"]["radius_m"]),
                     ccfg["search"].get("region", "prior_disc"))
