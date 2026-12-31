"""T1 offline evaluator: scores coarse placements for cached query cells under any transform, exactly as the
pipeline's step 3 does (all rotations, the whole-map window, min_map_overlap, NMS, truth_diagnostics), on the
frames and folds of geoloc/eval/t1.py. No encoder, no image: the cells come from the cache.

    env = Env("spectradino")                                       # map levels, spectra, M1 statistics, config
    rows = evaluate(env, cache, {"m1": fn_m1, "ridge": fn_ridge})   # fn(feats, valid, frame_row) -> cells
    table = summarise(rows)                                         # R@1, R@10, rank, z, margin, ...

The correlation is geoloc.coarse.fastcorr (the map's spectra on the GPU); everything after it is the pipeline's
search_from_scores / truth_diagnostics, so with the same cells the numbers are the benchmark's (a sanity check
against EXP-043 and EXP-046+stats=m1 is in the report). Extra metrics, because truth cosine is not the target:
margin = the truth placement's score minus the best placement more than 100 m from the truth (> 0: the truth is
the best distinct place), heat_std = std of the score over allowed placements, eff_dim = effective dimension of
the transformed cells at the GT rotation.
"""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from geoloc.coarse.fastcorr import TiledMap
from geoloc.coarse.query import QueryFeatures
from geoloc.coarse.search import search_from_scores
from geoloc.eval.diagnostics import truth_diagnostics
from geoloc.eval.t1_common import eff_dim, m1_transform

HIT_M = 100.0
FN_COLUMNS = ["name", "area", "site", "sub_flight", "cell_m", "n", "prior_e", "prior_n"]   # what a query transform may read: the frame, its level and its PRIOR, never the truth
RUNS = {"dinov2": "outputs/benchmark/EXP-043/thermal_quick", "spectradino": "outputs/benchmark/EXP-046+stats=m1/thermal_quick"}
MAP_SITE = "thermal_uav_changsha"


class Level:
    """One feature level of the map: grid, spectra (built on first use) and the M1 statistics."""

    def __init__(self, cfg: dict, cell: float, device):
        from geoloc.offline.features import load_feature_level, store_for
        self.cell, self.device = float(cell), device
        self.grid = load_feature_level(store_for(cfg, MAP_SITE), cell, use_dim=cfg["coarse"].get("use_dim"))
        self._tm = None
        self.m1 = m1_transform(self.grid, cfg["coarse"]["query"])        # reads the statistics file, never writes

    @property
    def tm(self) -> TiledMap:
        if self._tm is None:
            self._tm = TiledMap(self.grid, device=self.device)
        return self._tm


class Env:
    """Everything the evaluator needs for one encoder (the config is that encoder's finished M1 run)."""

    def __init__(self, encoder: str, device: str | None = None, run: str | None = None):
        self.encoder = encoder
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.cfg = yaml.safe_load((Path(run or RUNS[encoder]) / "config.yaml").read_text())
        self.ccfg = self.cfg["coarse"]
        self.min_overlap = float(self.ccfg["window"]["min_map_overlap"])
        self.radius_m = float(self.cfg["prior"]["radius_m"])
        self._levels = {}

    def level(self, cell: float) -> Level:
        c = float(cell)
        if c not in self._levels:
            for k in [k for k in self._levels if k != c]:         # one level's spectra on the device at a time
                self._levels.pop(k)._tm = None
            self._levels[c] = Level(self.cfg, c, self.device)
        return self._levels[c]


# ---- metrics of one search result ---------------------------------------------------------------------

def competitor_max(heat: np.ndarray, y: int, x: int, cell_m: float, hit_m: float = HIT_M) -> float:
    """The best score over allowed placements more than hit_m (metres) from the placement (y, x)."""
    r = hit_m / cell_m
    h = heat.copy()
    k = int(np.ceil(r))
    y0, y1, x0, x1 = max(0, y - k), min(h.shape[0], y + k + 1), max(0, x - k), min(h.shape[1], x + k + 1)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    h[y0:y1, x0:x1][(yy - y) ** 2 + (xx - x) ** 2 <= r * r] = -np.inf
    m = h.max()
    return float(m) if np.isfinite(m) else float("nan")


def result_metrics(res, q, truth_en, ccfg: dict, y: int, x: int, cells: np.ndarray, valid: np.ndarray) -> dict:
    """The per-frame row for one transform: benchmark diagnostics plus margin, heat_std, eff_dim."""
    d = truth_diagnostics(res, q, truth_en, ccfg)
    dist = [np.hypot(p["e"] - truth_en[0], p["n"] - truth_en[1]) for p in res.peaks]
    ok = bool(d["gt_truth_allowed"])
    score = d["gt_truth_score"]
    comp = competitor_max(res.heat, y, x, res.window.cell_m) if ok else float("nan")
    rot = int(np.argmin(np.abs(res.offsets_deg - d["gt_truth_rotation_deg"]))) if ok else len(res.offsets_deg) // 2
    return {"allowed": ok, "r1": float(bool(dist) and dist[0] < HIT_M), "r10": float(any(v < HIT_M for v in dist)),
            "rank": d["gt_peak_rank"], "hit_rank": d["gt_hit_rank"], "truth": score, "z": d["gt_truth_z"],
            "comp": comp, "margin": score - comp if ok else float("nan"), "heat_std": res.signals["heat_std"],
            "eff_dim": eff_dim(cells[rot][valid[rot]]), "top1_err_m": dist[0] if dist else float("nan")}


# ---- evaluation ---------------------------------------------------------------------------------------

def evaluate_frame(env: Env, cache, i: int, fns: dict, pool: ThreadPoolExecutor | None = None) -> list:
    """Rows (one per variant name in fns) for cached frame i. fns[name](feats, valid, frame_row) -> cells."""
    r = cache.index.iloc[i]
    feats, valid = cache.frame(i)
    lv, n, R = env.level(r.cell_m), int(r.n), len(feats)
    names = list(fns)
    view = r[FN_COLUMNS]                      # a transform sees the frame's identity and level, never its truth or prior
    Q = [np.asarray(fns[v](feats, valid, view), np.float32) for v in names]
    qa = torch.from_numpy(np.concatenate(Q)).to(env.device)
    qv = torch.from_numpy(np.tile(valid, (len(names), 1, 1))).to(env.device)
    with torch.inference_mode():
        sc, cn = lv.tm.window_scores(qa, qv, n)
    sc, cn = sc.cpu().numpy(), cn.cpu().numpy()
    win = lv.tm.window(n)
    offsets, foot = np.asarray(json.loads(r.offsets), float), tuple(json.loads(r.foot))
    truth_en = (float(r.truth_e), float(r.truth_n))

    def one(k):
        q = QueryFeatures(Q[k], valid, offsets, np.zeros(0), np.zeros(0), float(r.cell_m), n, foot)
        res = search_from_scores(sc[k * R:(k + 1) * R], cn[k * R:(k + 1) * R], win, q, env.ccfg, env.radius_m, 0.0, 0.0)
        return {"variant": names[k], "i": i, "name": r["name"], "area": r.area, "site": r.site,
                "sub_flight": r.sub_flight, "cell_m": float(r.cell_m), "n": n,
                **result_metrics(res, q, truth_en, env.ccfg, int(r.y), int(r.x), Q[k], valid)}
    return list(pool.map(one, range(len(names)))) if pool else [one(k) for k in range(len(names))]


def evaluate(env: Env, cache, fns: dict, frames=None, log=print, workers: int = 6) -> pd.DataFrame:
    """Evaluate every variant on `frames` (cache row numbers, default all), grouped by feature level."""
    frames = np.arange(len(cache)) if frames is None else np.asarray(frames)
    order = sorted(frames, key=lambda i: (cache.index.cell_m.iloc[i], i))
    rows, t0 = [], time.time()
    with ThreadPoolExecutor(workers) as pool:
        for k, i in enumerate(order):
            rows += evaluate_frame(env, cache, int(i), fns, pool)
            if (k + 1) % 200 == 0:
                log(f"[t1 eval {env.encoder}] {k + 1}/{len(order)}  {(time.time() - t0) / (k + 1):.2f} s/frame")
    return pd.DataFrame(rows)


# ---- tables -------------------------------------------------------------------------------------------

def summarise(rows: pd.DataFrame, by: str = "variant") -> pd.DataFrame:
    """One row per group: frames, R@1, R@10, median rank, truth score, z, margin (median, share > 0), heat_std, eff_dim."""
    g = rows.groupby(by, sort=False)
    out = pd.DataFrame({
        "frames": g.size(), "r1": g.r1.mean(), "r10": g.r10.mean(), "rank_med": g["rank"].median(),
        "truth_med": g.truth.median(), "z_med": g.z.median(), "margin_med": g.margin.median(),
        "margin_pos": g.margin.apply(lambda s: float((s.dropna() > 0).mean())),
        "heat_std_med": g.heat_std.median(), "eff_dim_med": g.eff_dim.median()})
    return out


def paired_r1(rows: pd.DataFrame, variant: str, base: str = "m1", n_boot: int = 2000, seed: int = 0,
              block: str | None = None) -> dict:
    """Delta R@1 (variant - base) with a paired bootstrap 95 % CI. Resamples frames, or the groups of column
    `block` (e.g. sub_flight) when given."""
    a = rows[rows.variant == variant].set_index("name")
    b = rows[rows.variant == base].set_index("name")
    j = a.r1.to_frame("a").join(b.r1.to_frame("b"), how="inner")
    d = (j.a - j.b).to_numpy()
    rng = np.random.default_rng(seed)
    if block:
        grp = a.loc[j.index, block].astype(str).to_numpy()
        keys = np.unique(grp)
        idx = {k: np.flatnonzero(grp == k) for k in keys}
        boots = [np.concatenate([idx[k] for k in rng.choice(keys, len(keys))]) for _ in range(n_boot)]
        m = np.array([d[b_].mean() for b_ in boots])
    else:
        m = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(axis=1)
    return {"delta": float(d.mean()), "lo": float(np.percentile(m, 2.5)), "hi": float(np.percentile(m, 97.5)), "n": int(len(d))}
