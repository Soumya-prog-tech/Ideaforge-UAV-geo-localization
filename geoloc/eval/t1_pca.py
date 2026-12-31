"""T1 checks: does a transform fitted in one map-PCA basis work in another? (outputs/diagnostics/t1_checks_dinov2.md)

A competition region gets its own map PCA (384 -> 128, fitted on that map's tokens), so a W fitted on the dev map's
basis would be applied in a basis it never saw. This module simulates that on Thermal-UAV: for a held-out area a NEW
PCA is fitted on that area's map cells only, exactly as the map-prep code does (geoloc.offline.features:
sample_tokens_for_pca + fit_pca, same sample sizes, same seed), the whole map and the area's queries are projected with
it, and the Tungsten fitted on the other areas (in the old basis) is applied and scored by the usual evaluator.

What it needs that the stores do not keep, both written under outputs/t1_checks/ (the map store is never touched):
  map_raw/l<cell>m_raw.npy   the map's blended 384-d tokens BEFORE the PCA and the L2 normalisation (float16). The
                             stores keep only L2-normalised features, and the projection (x - mean) P needs the norm.
  q_raw/                     every cached query cell's 384-d token (pre-PCA), in the layout of the T1 cache.
Both are validated against what the pipeline stored: projecting them with the store's own PCA reproduces the stored
128-d features (cosine, reported by the scripts).
"""

import dataclasses
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from geoloc.coarse.query import center_cells
from geoloc.coarse.stats import StatsTransform
from geoloc.eval.t1 import D_CELLS, Cache
from geoloc.eval.t1_eval import MAP_SITE, Env, Level
from geoloc.offline.features import (PCA, cell_valid_fraction, fit_pca, grid_spec, pca_dim_for, read_cells,
                                     sample_tokens_for_pca, tile_starts, window_weights)

D_TOK = 384
ROOT = Path("outputs/t1_checks")
MAP_DIR = Path("data/processed/maps") / MAP_SITE


# ---- unit helpers -------------------------------------------------------------------------------------

def unit(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.where(n > 1e-12, x / np.maximum(n, 1e-12), 0.0)


def project_unit(tokens: np.ndarray, pca: PCA) -> np.ndarray:
    """(x - mean) P^T, L2-normalised: what the pipeline stores for a map cell and uses for a query cell."""
    return unit((np.asarray(tokens, np.float32) - pca.mean) @ pca.components.T)


def matched_components(a: PCA, b: PCA) -> dict:
    """Hungarian matching of the components of two PCAs on |cos|: median |cos| of the matched pairs, how many matched
    pairs sit at a different rank, how many have the opposite sign."""
    from scipy.optimize import linear_sum_assignment
    c = a.components @ b.components.T                                   # (D, D): orthonormal rows, so a cosine
    r, k = linear_sum_assignment(-np.abs(c))
    m = np.abs(c[r, k])
    return {"median_abs_cos": float(np.median(m)), "mean_abs_cos": float(m.mean()), "reordered": int((r != k).sum()),
            "sign_flipped": int((c[r, k] < 0).sum()), "same_rank_abs_cos_median": float(np.median(np.abs(np.diag(c)))),
            "top10_median_abs_cos": float(np.median(m[:10])), "pairs": int(len(r)),
            "subspace_overlap": float(np.sum(c ** 2) / a.components.shape[0])}


# ---- raw (pre-PCA) tokens of the map ------------------------------------------------------------------

def encode_raw_level(pm, encoder, cell_m: float, fcfg: dict, valid: np.ndarray, log=print) -> np.ndarray:
    """The map's blended tokens of one level before projection and normalisation: sum_w w tok / sum_w w per cell, the
    encode_level loop (same tiles, strips, blending window) without the PCA. (rows, cols, 384) float16, 0 where invalid."""
    T, S, p = int(fcfg["tile_patches"]), int(fcfg["stride_patches"]), encoder.patch_px
    grid = grid_spec(pm.bounds, cell_m)
    assert (grid.rows, grid.cols) == valid.shape, ((grid.rows, grid.cols), valid.shape)
    rs, cs = tile_starts(grid.rows, T, S), tile_starts(grid.cols, T, S)
    w = window_weights(T, fcfg["window"], fcfg["window_floor"])
    pad = 2 * T
    acc = np.zeros((grid.rows + 2 * pad, grid.cols + 2 * pad, D_TOK), np.float32)
    ws = np.zeros(acc.shape[:2], np.float32)
    c0, ncb = cs[0], cs[-1] + T - cs[0]
    t0, n_enc = time.time(), 0
    for k, r in enumerate(rs):
        strip, vpx = read_cells(pm, grid, r, c0, T, ncb, p, fcfg["resampling"])
        frac = cell_valid_fraction(vpx, p)
        todo = [c for c in cs if frac[:, c - c0:c - c0 + T].max() >= fcfg["min_valid_frac"]]
        for i in range(0, len(todo), fcfg["batch_size"]):
            batch = todo[i:i + fcfg["batch_size"]]
            tiles = np.stack([strip[:, (c - c0) * p:(c - c0 + T) * p] for c in batch])
            tok = np.asarray(encoder(tiles), np.float32)
            for c, f in zip(batch, tok):
                acc[r + pad:r + pad + T, c + pad:c + pad + T] += w[..., None] * f
                ws[r + pad:r + pad + T, c + pad:c + pad + T] += w
            n_enc += len(batch)
        if (k + 1) % 10 == 0:
            log(f"[t1 pca] {cell_m:g} m raw map: strip {k + 1}/{len(rs)}, {n_enc} tiles, {time.time() - t0:.0f} s")
    raw = acc[pad:-pad, pad:-pad] / np.maximum(ws[pad:-pad, pad:-pad], 1e-12)[..., None]
    return np.where(valid[..., None], raw, 0.0).astype(np.float16)


def check_raw_level(raw: np.ndarray, grid, n: int = 200_000, seed: int = 0) -> dict:
    """Cosine between the stored 128-d features and the raw tokens projected with the store's own PCA (valid cells)."""
    ry, rx = np.nonzero(np.asarray(grid.valid))
    sel = np.sort(np.random.default_rng(seed).choice(len(ry), min(n, len(ry)), replace=False))
    a = np.asarray(grid.features[ry[sel], rx[sel]], np.float32)
    b = project_unit(raw[ry[sel], rx[sel]], grid.pca)
    c = (a * b).sum(-1)
    return {"cells": int(len(sel)), "cos_min": float(c.min()), "cos_p1": float(np.percentile(c, 1)), "cos_median": float(np.median(c))}


# ---- raw tokens of the queries -------------------------------------------------------------------------

class Capture:
    """A stand-in for the level PCA: records the encoder's tokens and passes them on unchanged."""

    def __init__(self):
        self.tokens = None

    def project(self, tokens):
        self.tokens = np.asarray(tokens, np.float32)
        return self.tokens


def build_raw_queries(run_dir, cache: Cache, out_dir, root=Path("."), device=None, limit=None, log=print) -> Path:
    """Encode the cached frames again with the same path (Pipeline.decode + build_query, the run's own config) and keep
    the 384-d tokens of every valid cell, in the layout of the T1 cache (raw.bin next to the cache's offsets)."""
    from geoloc.coarse.query import build_query
    from geoloc.eval import datasets as ds
    from geoloc.eval.benchmark import deep_merge
    from geoloc.eval.coarse_replay import Replay, load_run
    from geoloc.geometry.crs import latlon_to_utm
    from geoloc.pipeline import Pipeline

    run = load_run(run_dir)
    cfg = deep_merge(run.cfg, {"coarse": {"query": {"stats": "none", "center": "self"}}})
    rp = Replay(cfg, root, device)
    probe = Pipeline(cfg, {}, None, rp.encoder, None)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    idx = cache.index if not limit else cache.index.iloc[np.unique(np.linspace(0, len(cache) - 1, limit).round().astype(int))]
    t0 = time.time()
    done = []
    with open(out / "raw.bin", "wb") as f:
        for k, (i, r) in enumerate(idx.iterrows()):
            row, cam = rp.meta.loc[r["name"]], rp.cams[rp.meta.loc[r["name"]]["camera_id"]]
            cell = probe.cell_for(row, cam)
            assert abs(cell - r.cell_m) < 1e-9, (r["name"], cell, r.cell_m)
            grid = rp.grid(ds.map_name(cfg, row), cell)
            img = probe.decode(rp._abs(ds.image_path(cfg, row)), row, cam, cell)
            pe, pn, _ = latlon_to_utm(float(rp.priors.loc[r["name"]].prior_lat), float(rp.priors.loc[r["name"]].prior_lon), epsg=grid.epsg)
            cap = Capture()
            q = build_query(img, row, cam, {**cfg["coarse"], "cell_m": cell}, cap, rp.encoder, grid.epsg, (float(pe), float(pn)), None)
            _, valid = cache.frame(int(i))
            assert (q.valid == valid).all(), r["name"]               # the same canvases and cells as the cache
            f.write(np.ascontiguousarray(cap.tokens[q.valid].astype(np.float16)).tobytes())
            done.append(int(i))
            if (k + 1) % 200 == 0:
                log(f"[t1 pca] raw queries {k + 1}/{len(idx)}  {(time.time() - t0) / (k + 1):.2f} s/frame")
    (out / "meta.json").write_text(json.dumps({"frames": done, "dim": D_TOK, "run": str(run_dir)}))
    return out


class RawCache:
    """The raw tokens of the cached frames. frame(i) -> (tokens (R, n, n, 384) float32, 0 at invalid; valid)."""

    def __init__(self, root, cache: Cache):
        self.root, self.cache, self.index = Path(root), cache, cache.index
        self.frames = json.loads((self.root / "meta.json").read_text())["frames"]
        self._pos = {i: k for k, i in enumerate(self.frames)}
        self.tok = np.memmap(self.root / "raw.bin", np.float16, "r").reshape(-1, D_TOK)
        n = cache.index.nvalid.to_numpy()[self.frames]
        self._off = dict(zip(self.frames, np.concatenate([[0], np.cumsum(n)[:-1]])))

    def frame(self, i: int):
        r = self.index.iloc[i]
        _, valid = self.cache.frame(i)
        out = np.zeros(valid.shape + (D_TOK,), np.float32)
        o = int(self._off[i])
        out[valid] = self.tok[o:o + int(r.nvalid)]
        return out, valid


def project_canvases(tokens: np.ndarray, valid: np.ndarray, pca: PCA) -> np.ndarray:
    """What encode_canvases does after the encoder: project, L2, zero the invalid cells, self-centre. (R, n, n, 128)."""
    f = np.zeros(tokens.shape[:3] + (pca.components.shape[0],), np.float32)
    f[valid] = project_unit(tokens[valid], pca)
    return center_cells(f, valid)


class ProjectedCache:
    """A cache (frame / index) whose cells are the raw tokens projected with a per-level PCA: the queries of a new map."""

    def __init__(self, raw: RawCache, pcas: dict):
        self.raw, self.pcas, self.index = raw, pcas, raw.index

    def __len__(self):
        return len(self.index)

    def frame(self, i: int):
        tok, valid = self.raw.frame(i)
        return project_canvases(tok, valid, self.pcas[float(self.index.iloc[i].cell_m)]), valid


# ---- a map in a new basis -------------------------------------------------------------------------------

def fold_bounds(index: pd.DataFrame, area: str, map_bounds, pad_m: float = 800.0):
    """The area's map region: the box around its ground-truth positions, padded by pad_m, inside the map."""
    d = index[index.area == area]
    l, b, r, t = d.truth_e.min() - pad_m, d.truth_n.min() - pad_m, d.truth_e.max() + pad_m, d.truth_n.max() + pad_m
    return (max(l, map_bounds[0]), max(b, map_bounds[1]), min(r, map_bounds[2]), min(t, map_bounds[3]))


def fit_region_pca(pm, encoder, fcfg: dict, bounds, cell_m: float, seed: int = 0) -> PCA:
    """map-prep's PCA fit (encode_level), on the tiles of `bounds` only: same tile sampling, sample sizes and seed."""
    grid = grid_spec(bounds, cell_m)
    rng = np.random.default_rng(seed)
    return fit_pca(sample_tokens_for_pca(pm, encoder, grid, fcfg, rng), pca_dim_for(fcfg, cell_m))


def reproject_map(raw: np.ndarray, valid: np.ndarray, pca: PCA, device, chunk_rows: int = 128) -> np.ndarray:
    """(rows, cols, 128) float16 features of the whole map in the basis of `pca` (L2-normalised, 0 where invalid)."""
    mean = torch.from_numpy(pca.mean).to(device)
    C = torch.from_numpy(pca.components).to(device)
    out = np.zeros(raw.shape[:2] + (C.shape[0],), np.float16)
    for a in range(0, raw.shape[0], chunk_rows):
        x = torch.from_numpy(np.asarray(raw[a:a + chunk_rows], np.float32)).to(device)
        f = torch.nn.functional.normalize((x - mean) @ C.T, dim=-1, eps=1e-12)
        f = torch.where(torch.from_numpy(np.asarray(valid[a:a + chunk_rows])).to(device)[..., None], f, torch.zeros_like(f))
        out[a:a + chunk_rows] = f.half().cpu().numpy()
    return out


class NewBasisLevel(Level):
    """One level of the map re-expressed in another PCA basis: same cells, valid mask and geometry, other features and
    therefore other map statistics (M1 sigma, CORAL covariance) computed from them, exactly as for a fresh map."""

    def __init__(self, base: Level, features: np.ndarray, qcfg: dict, device):
        from geoloc.coarse.stats import compute_map_stats
        self.cell, self.device, self._tm = base.cell, device, None
        self.grid = dataclasses.replace(base.grid, features=features)
        self.m1 = StatsTransform({**qcfg, "stats": "m1", "center": "self"}, compute_map_stats(features, base.grid.valid))


class EnvPCA(Env):
    """An Env whose levels are the map in a new basis. new_features: {cell_m: features}."""

    def __init__(self, base: Env, new_features: dict):
        self.__dict__.update(base.__dict__)
        self._base, self._new, self._levels = base, new_features, {}

    def level(self, cell: float):
        c = float(cell)
        if c not in self._levels:
            for k in [k for k in self._levels if k != c]:
                self._levels.pop(k)._tm = None
            self._levels[c] = NewBasisLevel(self._base.level(c), self._new[c], self.ccfg["query"], self.device)
        return self._levels[c]
