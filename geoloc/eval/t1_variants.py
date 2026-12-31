"""The query transforms as frame functions for the T1 evaluator (scripts/t1_eval.py, scripts/t1_checks.py).

    fns = build_fns(env, ["none", "m1", "coral_frame", "ridge", "nce_place"], Path("outputs/query_transforms"))

Each fn(feats, valid, row) -> cells sees only the columns in t1_eval.FN_COLUMNS (+ the prior, never the truth) and, for a
fitted variant, is served by the fold file of the row's own area, which build_fns first asserts was fitted without it.
"""

import json
from pathlib import Path

import numpy as np
import torch

from geoloc.coarse import qtransform as qt
from geoloc.coarse.stats import MapStats, StatsTransform, apply_query_stats, compute_map_stats
from geoloc.eval.t1_fit import stats_fn

FILE_VARIANTS = ("coral_pool", "ridge", "nce_cell", "nce_place", "nce_place_ext")


def fold_s(env, root: Path, folds: dict, variant: str = "coral_frame") -> dict:
    """{area: shrinkage chosen by the inner CV of the fold that left the area out}."""
    d = qt.variant_dir(env.encoder, variant, root)
    qt.check_fold_files(d, folds)
    return {a: float(json.loads((d / f"params_{k}.json").read_text())["hp"]["s"]) for a, k in folds.items()}


class _ByShrinkage:
    """coral_frame functions cached by shrinkage."""

    def __init__(self, env, make=stats_fn):
        self.env, self.make, self._c = env, make, {}

    def __call__(self, s: float):
        if s not in self._c:
            self._c[s] = self.make(self.env, s)
        return self._c[s]


def wholemap_fn(env, s: float):
    """coral_frame with C_map = the covariance of ALL valid cells of the level, computed here from the features (not read
    from the statistics file): what is used when no prior is supplied and the search is the whole map."""
    cache = {}

    def fn(feats, valid, r):
        c = float(r.cell_m)
        if c not in cache:
            lv = env.level(c)
            st = compute_map_stats(lv.grid.features, lv.grid.valid)
            cache[c] = StatsTransform({**env.ccfg["query"], "stats": "coral_frame", "center": "self", "coral_shrink": float(s)}, st)
        return apply_query_stats(feats, valid, cache[c])
    return fn


class PriorWindowCov:
    """C_map from the map cells inside the PRIOR-centred search window (the prior disc plus the canvas extent), per frame.
    Never centred on the truth. The level's features stay on the device."""

    def __init__(self, env, radius_m: float):
        self.env, self.radius_m, self._lv = env, radius_m, {}

    def cov(self, row) -> np.ndarray:
        c = float(row.cell_m)
        if c not in self._lv:
            lv = self.env.level(c)
            g = lv.grid
            rows, cols = np.asarray(g.valid).shape
            e = g.transform.c + (np.arange(cols) + 0.5) * c
            n = g.transform.f - (np.arange(rows) + 0.5) * c
            self._lv = {c: (torch.from_numpy(np.asarray(g.features)).to(self.env.device), torch.from_numpy(np.asarray(g.valid)).to(self.env.device),
                            torch.from_numpy(e).to(self.env.device), torch.from_numpy(n).to(self.env.device))}
        F, V, e, n = self._lv[c]
        reach = self.radius_m + float(row.n) * c                   # the disc of prior placements plus the canvas
        m = (((n[:, None] - float(row.prior_n)) ** 2 + (e[None, :] - float(row.prior_e)) ** 2) <= reach ** 2) & V
        x = F[m].float()
        x = x - x.mean(0)
        return (x.T @ x / len(x)).double().cpu().numpy()


def prior_window_fn(env, s: float, radius_m: float):
    pw = PriorWindowCov(env, radius_m)

    def fn(feats, valid, r):
        st = MapStats(np.zeros(1), np.ones(1), pw.cov(r), 0)
        t = StatsTransform({**env.ccfg["query"], "stats": "coral_frame", "center": "self", "coral_shrink": float(s)}, st)
        return apply_query_stats(feats, valid, t)
    return fn


def build_fns(env, variants, root: Path, folds: dict) -> dict:
    """{name: fn}. Names: none, m1, coral_frame (s per fold), coral_frame_s<s> (fixed s; 1.0 = m1), coral_frame_wholemap,
    coral_frame_prior, coral_pool, ridge, nce_cell, nce_place, nce_place_ext, coral_nce_place."""
    fns = {}
    for v in variants:
        if v == "none":
            fns[v] = lambda f, va, r: f
        elif v == "m1":
            fns[v] = lambda f, va, r: apply_query_stats(f, va, env.level(r.cell_m).m1)
        elif v.startswith("coral_frame_s"):
            fns[v] = stats_fn(env, float(v.split("_s")[1]))
        elif v in ("coral_frame", "coral_frame_wholemap", "coral_frame_prior"):
            sv = fold_s(env, root, folds)
            maker = {"coral_frame": stats_fn, "coral_frame_wholemap": wholemap_fn,
                     "coral_frame_prior": lambda e, s: prior_window_fn(e, s, float(e.cfg["prior"]["radius_m"]))}[v]
            by = _ByShrinkage(env, maker)
            fns[v] = lambda f, va, r, sv=sv, by=by: by(sv[str(r.area)])(f, va, r)
        elif v == "coral_nce_place":
            sv = fold_s(env, root, folds)
            d = qt.variant_dir(env.encoder, v, root)
            qt.check_fold_files(d, folds)
            ft, by = qt.FileTransforms(d, "area"), _ByShrinkage(env)
            fns[v] = lambda f, va, r, sv=sv, by=by, ft=ft: qt.apply_affine(by(sv[str(r.area)])(f, va, r), va, *ft.for_area(r.area))
        else:
            d = qt.variant_dir(env.encoder, v, root)
            qt.check_fold_files(d, folds)
            ft = qt.FileTransforms(d, "area")
            fns[v] = lambda f, va, r, ft=ft: qt.apply_affine(f, va, *ft.for_area(r.area))
    return fns
