"""T1 fitting of the query transforms (geoloc/coarse/qtransform.py) with leave-one-area-out folds.

    data = TrainData(env, cache)                     # GT-canvas cells and their GT map cells, per frame
    W, b, info = fit_ridge(data, train_frames, lam)  # ... and the other fit_* below
    run_fold(env, cache, data, enc, k, variants)     # inner CV -> hyperparameters -> final fit -> fold_<k>.npz

Training pairs. For every frame with an allowed GT placement: the query cells of the canvas at the GT rotation
(pipeline space, self-centred: exactly what coarse.query.stats receives) and the map cells under them at the GT
placement (the cell the cell should match). Frames count equally (cells are weighted 1 / cells of the frame).

Variants (all produce W (128 x 128) and b (128); the application is unit(W cell + b), qtransform.apply_affine):
  coral_pool   W = C_map^(1/2) C_q^(-1/2), both shrunk toward their diagonal by s; C_q pooled over the training frames.
  ridge        W x_i + b -> m_i, penalty lam |W - I|^2 (closed form, b unpenalised).
  nce_cell     InfoNCE per query cell: positive = its GT map cell, negatives = random map cells + the cells at the
               top-K competitor placements (found under the identity transform, GPU max-pool NMS); tau 0.07.
  nce_place    cross-entropy of the GT placement against all allowed placements of the whole-map window at the GT
               rotation (differentiable fastcorr correlation, the pipeline's score), placements within 1 cell of the
               GT excluded from the negatives.
(coral_frame needs no fit; only its shrinkage s is chosen, by the same inner CV.)

Hyperparameters are chosen by inner cross-validation over the TRAINING areas only (never the held-out area, never
sub_flights): the criterion is soft_r1 = mean sigmoid(margin / (0.5 heat_std)) on held-out inner frames, a smooth
version of "the truth placement beats the best competitor > 100 m away". The final fit uses all training areas.
"""

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from geoloc.coarse import qtransform as qt
from geoloc.eval.t1_eval import FN_COLUMNS, HIT_M
from geoloc.eval.t1_common import window_at

TRAIN_CELL = 8.0             # fitting uses the 8 m frames (97 %); the transforms are applied to every level
SIGMOID_SCALE = 0.5          # soft_r1 = mean sigmoid(margin / (SIGMOID_SCALE heat_std))


# ---- training pairs -----------------------------------------------------------------------------------

class TrainData:
    """GT-canvas cells X and their GT map cells M of every usable 8 m frame (float16, frame-ordered)."""

    def __init__(self, env, cache, log=print):
        idx = cache.index
        self.frames = [i for i in range(len(idx)) if bool(idx.gt_allowed.iloc[i]) and float(idx.cell_m.iloc[i]) == TRAIN_CELL]
        self.area = np.array([idx.area.iloc[i] for i in self.frames])
        lv = env.level(TRAIN_CELL)
        xs, ms, abs_, off = [], [], [], [0]
        for i in self.frames:
            r = idx.iloc[i]
            feats, valid = cache.frame(i)
            k, n = int(r.gt_rot), int(r.n)
            m, mv = window_at(lv.grid.features, lv.grid.valid, int(r.gy), int(r.gx), n)
            both = valid[k] & mv
            xs.append(feats[k][both].astype(np.float16))
            ms.append(m[both].astype(np.float16))
            abs_.append(np.argwhere(both).astype(np.int8))
            off.append(off[-1] + int(both.sum()))
        self.X, self.M, self.ab, self.off = np.concatenate(xs), np.concatenate(ms), np.concatenate(abs_), np.array(off)
        self._gram = {}
        self.hard = {}                     # frame position -> mined hard negatives (fit_nce_cell), kept on the CPU
        self.pool = None                   # random map cells (fit_nce_cell)
        log(f"[t1 fit] training pairs: {len(self.frames)} frames, {len(self.X)} cells")

    def sel(self, frame_pos) -> tuple:
        """(X, M, frame weights per cell) of the frames at positions `frame_pos` (float32)."""
        xs, ms, ws = [], [], []
        for p in frame_pos:
            a, b = self.off[p], self.off[p + 1]
            xs.append(self.X[a:b]), ms.append(self.M[a:b]), ws.append(np.full(b - a, 1.0 / max(b - a, 1)))
        return np.concatenate(xs).astype(np.float32), np.concatenate(ms).astype(np.float32), np.concatenate(ws).astype(np.float32)

    def gram(self, area: str):
        """Frame-weighted sufficient statistics of one area for the ridge: (A, B, frames) with
        A = sum_f mean_cells [x 1]^T [x 1] and B = sum_f mean_cells [x 1]^T (m - x)  (float64, (D+1) x (D+1), (D+1) x D)."""
        if area not in self._gram:
            pos = self.positions([area])
            X, M, w = self.sel(pos)
            Xa = np.concatenate([X, np.ones((len(X), 1), np.float32)], axis=1).astype(np.float64)
            Xw = Xa * w[:, None]
            self._gram[area] = (Xw.T @ Xa, Xw.T @ (M - X).astype(np.float64), len(pos))
        return self._gram[area]

    def positions(self, areas) -> np.ndarray:
        """Frame positions whose area is in `areas`."""
        return np.flatnonzero(np.isin(self.area, list(areas)))


# ---- closed-form fits ---------------------------------------------------------------------------------

def fit_coral_pool(data: TrainData, pos, cov_map: np.ndarray, s: float, eps: float):
    """W from the pooled query covariance (mean of the frames' covariances) and the map covariance."""
    Cq = np.mean([qt.cov_of(data.X[data.off[p]:data.off[p + 1]].astype(np.float64)) for p in pos], axis=0)
    return qt.coral_matrix(Cq, cov_map, s, eps), np.zeros(cov_map.shape[0]), {"s": s}


def fit_ridge(data: TrainData, areas, lam_rel: float):
    """min sum_f mean_cells |dW x + b - (m - x)|^2 + lam |dW|^2 over dW = W - I and b (b unpenalised), from the
    areas' sufficient statistics; lam = lam_rel x the mean variance of a query dimension (trace of the Gram / D)."""
    st = [data.gram(a) for a in areas]
    n = sum(t[2] for t in st)
    A, B = sum(t[0] for t in st) / n, sum(t[1] for t in st) / n
    D = B.shape[1]
    lam = lam_rel * float(np.trace(A[:D, :D]) / D)
    A = A.copy()
    A[:D, :D] += lam * np.eye(D)
    sol = np.linalg.solve(A, B)                                                         # (D + 1, D)
    return np.eye(D) + sol[:D].T, sol[D], {"lam_rel": lam_rel, "lam": lam}


# ---- GPU pieces for the learned fits -------------------------------------------------------------------

def _dev(env):
    return env.device


def _unit_t(x):
    return F.normalize(x, dim=-1, eps=1e-12)


def canvas_of(cache, i: int):
    """(cells (n, n, 128) float32 at the GT rotation with 0 at invalid, valid (n, n))."""
    feats, valid = cache.frame(i)
    k = int(cache.index.gt_rot.iloc[i])
    return feats[k], valid[k]


def local_maxima(heat: torch.Tensor, radius: int, k: int, exclude_yx=None, exclude_r: int = 0):
    """Up to k (y, x) local maxima of heat (max-pool NMS, finite values only), best first; those within exclude_r
    cells of exclude_yx are dropped. An approximation of the pipeline's greedy NMS, for mining negatives."""
    h = torch.where(torch.isfinite(heat), heat, torch.full_like(heat, -1e9))
    pooled = F.max_pool2d(h[None, None], 2 * radius + 1, stride=1, padding=radius)[0, 0]
    cand = torch.nonzero((h == pooled) & (h > -1e8))
    if exclude_yx is not None and len(cand):
        d = (cand[:, 0] - exclude_yx[0]) ** 2 + (cand[:, 1] - exclude_yx[1]) ** 2
        cand = cand[d > exclude_r ** 2]
    if not len(cand):
        return cand
    return cand[torch.argsort(h[cand[:, 0], cand[:, 1]], descending=True)[:k]]


def score_map(env, cache, i: int, q: torch.Tensor, qv: torch.Tensor):
    """(R, Hw, Ww) masked-mean-cosine scores and the allowed mask (>= min_map_overlap) of frame i's window."""
    r = cache.index.iloc[i]
    lv = env.level(r.cell_m)
    sc, cn = lv.tm.window_scores(q, qv, int(r.n))
    need = (env.min_overlap * qv.sum(dim=(1, 2)).float()).clamp(min=1.0)
    return sc, cn >= need[:, None, None] - 1e-6


def quick_frame(env, cache, i: int, fn) -> dict:
    """truth score, best competitor > HIT_M from the truth, heat std of frame i under fn (all rotations, GPU)."""
    r = cache.index.iloc[i]
    feats, valid = cache.frame(i)
    q = torch.from_numpy(np.asarray(fn(feats, valid, r[FN_COLUMNS]), np.float32)).to(env.device)
    qv = torch.from_numpy(valid).to(env.device)
    with torch.inference_mode():
        sc, ok = score_map(env, cache, i, q, qv)
        heat = torch.where(ok, sc, torch.full_like(sc, -float("inf"))).amax(dim=0)
        y, x = int(r.y), int(r.x)
        truth = float(heat[y, x])
        if not np.isfinite(truth):
            return {"ok": False}
        fin = heat[torch.isfinite(heat)]
        rr = HIT_M / float(r.cell_m)
        k = int(np.ceil(rr))
        y0, y1, x0, x1 = max(0, y - k), min(heat.shape[0], y + k + 1), max(0, x - k), min(heat.shape[1], x + k + 1)
        h = heat.clone()
        yy, xx = torch.meshgrid(torch.arange(y0, y1, device=h.device), torch.arange(x0, x1, device=h.device), indexing="ij")
        h[y0:y1, x0:x1][(yy - y) ** 2 + (xx - x) ** 2 <= rr * rr] = -float("inf")
        comp = float(h.max())
        return {"ok": True, "truth": truth, "comp": comp, "std": float(fin.std()), "margin": truth - comp}


def soft_r1(env, cache, frames, fn) -> dict:
    """The inner-CV criterion on `frames` (cache rows): mean sigmoid(margin / (0.5 std)), plus % margin > 0."""
    vals, pos = [], []
    for i in frames:
        d = quick_frame(env, cache, int(i), fn)
        if d["ok"] and np.isfinite(d["comp"]):
            vals.append(1.0 / (1.0 + np.exp(-d["margin"] / (SIGMOID_SCALE * d["std"]))))
            pos.append(d["margin"] > 0)
    return {"soft_r1": float(np.mean(vals)) if vals else float("nan"), "margin_pos": float(np.mean(pos)) if pos else float("nan"),
            "n": len(vals)}


def affine_fn(W, b, pre=None):
    """The fitted transform as a frame function; pre: a frame function applied first (coral_frame for coral_nce_place)."""
    if pre is None:
        return lambda feats, valid, r: qt.apply_affine(feats, valid, W, b)
    return lambda feats, valid, r: qt.apply_affine(pre(feats, valid, r), valid, W, b)


# ---- learned fits -------------------------------------------------------------------------------------

def _params(D, dev):
    dW = torch.zeros(D, D, device=dev, requires_grad=True)
    b = torch.zeros(D, device=dev, requires_grad=True)
    return dW, b


def _wb(dW, b):
    return torch.eye(dW.shape[0], device=dW.device) + dW, b


def mine_hard(env, cache, data: TrainData, p: int, k_hard: int):
    """Hard negatives of training frame position p, memoised on `data`: the map cells under the query's cells at
    the top-k competitor placements of the identity transform (CPU float16 (k, m, D) and validity (k, m))."""
    if p not in data.hard:
        lv = env.level(TRAIN_CELL)
        i = data.frames[p]
        r = cache.index.iloc[i]
        cells, valid = canvas_of(cache, i)
        with torch.inference_mode():
            sc, ok = score_map(env, cache, i, torch.from_numpy(cells[None]).to(env.device), torch.from_numpy(valid[None]).to(env.device))
            heat = torch.where(ok[0], sc[0], torch.full_like(sc[0], -float("inf")))
            foot = json.loads(r.foot)
            rad = max(int(round(env.ccfg["nms"]["radius_frac"] * np.sqrt(foot[0] * foot[1]) / r.cell_m)), 1)
            peaks = local_maxima(heat, radius=rad, k=k_hard, exclude_yx=(int(r.y), int(r.x)),
                                 exclude_r=int(np.ceil(HIT_M / r.cell_m))).cpu().numpy()
        r_lo, _, c_lo, _ = lv.tm.geometry(int(r.n))
        a, b = data.ab[data.off[p]:data.off[p + 1]].astype(int).T
        blk = np.zeros((len(peaks), len(a), cells.shape[-1]), np.float16)
        bv = np.zeros((len(peaks), len(a)), bool)
        for j, (py, px) in enumerate(peaks):
            m, mv = window_at(lv.grid.features, lv.grid.valid, int(py) + r_lo, int(px) + c_lo, int(r.n))
            blk[j], bv[j] = m[a, b], mv[a, b]
        data.hard[p] = (torch.from_numpy(blk), torch.from_numpy(bv))
    return data.hard[p]


def fit_nce_cell(env, cache, data: TrainData, pos, l2: float, steps: int, seed: int, tau: float = 0.07, lr: float = 1e-3,
                 k_hard: int = 20, n_pool: int = 4096, n_frames: int = 150, batch: int = 16, log_every: int = 25):
    """InfoNCE per query cell (module doc): for every cell of a frame the positive is its GT map cell, the negatives
    are n_pool random map cells and the map cells under the same query offset at the top-k_hard competitor
    placements (mined once under the identity transform, shared by all fits). Returns W, b, info (loss curve)."""
    dev, rng = env.device, np.random.default_rng(seed)
    grid = env.level(TRAIN_CELL).grid
    use = rng.choice(pos, size=min(n_frames, len(pos)), replace=False)
    items = []
    for p in use:
        X, M, _ = data.sel([p])
        Hn, Hv = mine_hard(env, cache, data, int(p), k_hard)
        items.append((torch.from_numpy(X).to(dev), torch.from_numpy(M).to(dev), Hn.to(dev), Hv.to(dev)))
    if data.pool is None:                                    # random map cells anywhere, drawn once
        ry, rx = np.nonzero(np.asarray(grid.valid))
        sel = np.sort(np.random.default_rng(0).choice(len(ry), 100_000, replace=False))
        data.pool = torch.from_numpy(np.asarray(grid.features[ry[sel], rx[sel]], np.float32))
    pool = data.pool.to(dev)
    dW, b = _params(pool.shape[1], dev)
    opt = torch.optim.Adam([dW, b], lr=lr)
    curve = []
    for step in range(steps):
        pick = rng.choice(len(use), size=min(batch, len(use)), replace=False)
        loss = 0.0
        for f in pick:
            X, M, Hn, Hv = items[f]
            W, bb = _wb(dW, b)
            q = _unit_t(X @ W.T + bb)
            neg = pool[torch.randint(len(pool), (n_pool,), device=dev)]
            lg = [(q * M).sum(-1, keepdim=True), q @ neg.T]
            if len(Hn):
                lg.append(torch.einsum("md,kmd->mk", q, Hn.float()).masked_fill(~Hv.T, -1e4))
            loss = loss + F.cross_entropy(torch.cat(lg, dim=1) / tau, torch.zeros(len(q), dtype=torch.long, device=dev))
        loss = loss / len(pick)
        reg = l2 * (dW.pow(2).sum() + b.pow(2).sum())
        opt.zero_grad()
        (loss + reg).backward()
        opt.step()
        if step % log_every == 0 or step == steps - 1:
            curve.append((step, float(loss), float(reg)))
    W, bb = _wb(dW.detach(), b.detach())
    return W.cpu().numpy().astype(np.float64), bb.cpu().numpy().astype(np.float64), {
        "l2": l2, "steps": steps, "tau": tau, "k_hard": k_hard, "frames": int(len(use)), "curve": curve}


def fit_nce_place(env, cache, data: TrainData, pos, tau: float, l2: float, steps: int, seed: int, lr: float = 1e-3,
                  log_every: int = 25, pre=None):
    """Cross-entropy of the GT placement against all allowed placements at the GT rotation (module doc)."""
    dev, rng = env.device, np.random.default_rng(seed)
    dW, b = _params(128, dev)
    opt = torch.optim.Adam([dW, b], lr=lr)
    curve = []
    order = rng.choice(pos, size=steps, replace=len(pos) < steps)
    for step, p in enumerate(order):
        i = data.frames[p]
        r = cache.index.iloc[i]
        cells, valid = canvas_of(cache, i)
        if pre is not None:                                       # a fixed first transform (no gradient through it)
            cells = pre(cells[None], valid[None], r[FN_COLUMNS])[0]
        x = torch.from_numpy(cells).to(dev)
        v = torch.from_numpy(valid).to(dev)
        W, bb = _wb(dW, b)
        q = torch.where(v[..., None], _unit_t(x @ W.T + bb), torch.zeros_like(x))[None]
        sc, ok = score_map(env, cache, i, q, v[None])
        s, okm = sc[0], ok[0]
        y, x_ = int(r.y), int(r.x)
        if not bool(okm[y, x_]):
            continue
        near = torch.zeros_like(okm)
        near[max(0, y - 1):y + 2, max(0, x_ - 1):x_ + 2] = True
        use = okm & ~near
        use[y, x_] = True
        loss = torch.logsumexp(s[use] / tau, dim=0) - s[y, x_] / tau
        reg = l2 * (dW.pow(2).sum() + b.pow(2).sum())
        opt.zero_grad()
        (loss + reg).backward()
        opt.step()
        if step % log_every == 0 or step == steps - 1:
            curve.append((step, float(loss), float(reg)))
    W, bb = _wb(dW.detach(), b.detach())
    return W.cpu().numpy().astype(np.float64), bb.cpu().numpy().astype(np.float64), {
        "tau": tau, "l2": l2, "steps": steps, "curve": curve}


def place_loss(env, cache, data: TrainData, pos, W, b, tau: float, pre=None) -> float:
    """The nce_place loss of a fitted transform on frames `pos` (held-out reporting)."""
    losses = []
    with torch.inference_mode():
        for p in pos:
            i = data.frames[p]
            r = cache.index.iloc[i]
            cells, valid = canvas_of(cache, i)
            c = cells[None] if pre is None else pre(cells[None], valid[None], r[FN_COLUMNS])
            q = qt.apply_affine(c, valid[None], W, b)
            sc, ok = score_map(env, cache, i, torch.from_numpy(q).to(env.device), torch.from_numpy(valid[None]).to(env.device))
            s, okm, y, x_ = sc[0], ok[0], int(r.y), int(r.x)
            if not bool(okm[y, x_]):
                continue
            near = torch.zeros_like(okm)
            near[max(0, y - 1):y + 2, max(0, x_ - 1):x_ + 2] = True
            use = okm & ~near
            use[y, x_] = True
            losses.append(float(torch.logsumexp(s[use] / tau, 0) - s[y, x_] / tau))
    return float(np.mean(losses)) if losses else float("nan")


# ---- inner cross-validation and the per-fold driver ----------------------------------------------------

S_GRID = (0.0, 0.03, 0.1, 0.3, 0.5, 0.7, 0.85, 0.95, 1.0)           # CORAL shrinkage; 1.0 is M1
LAM_GRID = (1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)                 # ridge, relative to the mean query-dimension variance
TAU_GRID = (0.01, 0.03)                                  # nce_place temperature
TAU_GRID_EXT = (0.0025, 0.005, 0.01, 0.03)               # nce_place_ext / coral_nce_place: the grid extended downward
L2_GRID = (1e-3, 1e-1)                                   # nce_cell penalty toward the identity
VARIANTS = ("coral_frame", "coral_pool", "ridge", "nce_cell", "nce_place", "nce_place_ext", "coral_nce_place")
LEARNED = ("nce_cell", "nce_place", "nce_place_ext", "coral_nce_place")


def stats_fn(env, s: float):
    """coral_frame at shrinkage s as the pipeline applies it (geoloc.coarse.stats.apply_query_stats)."""
    from geoloc.coarse.stats import StatsTransform, apply_query_stats
    cache_t = {}

    def fn(feats, valid, r):
        c = float(r.cell_m)
        if c not in cache_t:
            lv = env.level(c)
            cache_t[c] = StatsTransform({**env.ccfg["query"], "stats": "coral_frame", "center": "self",
                                         "coral_shrink": float(s)}, lv.m1.stats)
        return apply_query_stats(feats, valid, cache_t[c])
    return fn


def _sample(frames, k: int, seed: int):
    frames = np.asarray(frames)
    if len(frames) <= k:
        return frames
    return np.sort(np.random.default_rng(seed).choice(frames, k, replace=False))


def inner_groups(areas, n_groups: int | None) -> list:
    """Groups of training areas for the inner CV: one area each (None) or n_groups round-robin."""
    areas = sorted(areas)
    if not n_groups or n_groups >= len(areas):
        return [[a] for a in areas]
    return [areas[g::n_groups] for g in range(n_groups)]


def fit_variant(env, cache, data: TrainData, variant: str, areas, hp: dict, seed: int, steps: dict, cov_map, pre=None):
    """(W, b, info) of `variant` fitted on the frames of `areas` with hyperparameters hp."""
    pos = data.positions(areas)
    if variant == "coral_pool":
        return fit_coral_pool(data, pos, cov_map, hp["s"], env.level(TRAIN_CELL).m1.eps)
    if variant == "ridge":
        return fit_ridge(data, areas, hp["lam_rel"])
    if variant == "nce_cell":
        return fit_nce_cell(env, cache, data, pos, hp["l2"], steps["nce_cell"], seed)
    if variant in ("nce_place", "nce_place_ext", "coral_nce_place"):
        return fit_nce_place(env, cache, data, pos, hp["tau"], steps["l2_place"], steps["nce_place"], seed,
                             pre=pre if variant == "coral_nce_place" else None)
    raise ValueError(variant)


def grid_of(variant: str) -> list:
    return {"coral_frame": [{"s": s} for s in S_GRID], "coral_pool": [{"s": s} for s in S_GRID],
            "ridge": [{"lam_rel": v} for v in LAM_GRID], "nce_cell": [{"l2": v} for v in L2_GRID],
            "nce_place": [{"tau": v} for v in TAU_GRID], "nce_place_ext": [{"tau": v} for v in TAU_GRID_EXT],
            "coral_nce_place": [{"tau": v} for v in TAU_GRID_EXT]}[variant]


def select_hp(env, cache, data: TrainData, variant: str, train_areas, seed: int, steps: dict, n_eval: int, cov_map,
              log=print, pre=None, reuse=None):
    """Pick the hyperparameters of `variant` by inner CV over `train_areas` only. Returns (best hp, table)."""
    learned = variant in LEARNED
    groups = inner_groups(train_areas, 3 if learned else None)
    table = []
    for hp in grid_of(variant):
        t0, scores = time.time(), []
        old = next((e for e in (reuse or []) if all(abs(float(e[k]) - float(v)) < 1e-12 for k, v in hp.items())), None)
        if old is not None:                                    # same inner folds, frames and seeds as an earlier run
            table.append({**hp, "soft_r1": old["soft_r1"], "per_group": old["per_group"], "reused": True})
            log(f"[t1 fit]   inner CV {variant} {hp}: soft_r1 {old['soft_r1']:.4f} (reused from the earlier run)")
            continue
        if variant == "coral_frame":                         # nothing to fit: score the training frames themselves
            frames = _sample([data.frames[p] for p in data.positions(train_areas)], n_eval * 3, seed)
            scores.append(soft_r1(env, cache, frames, stats_fn(env, hp["s"]))["soft_r1"])
        else:
            for g in groups:
                rest = [a for a in train_areas if a not in g]
                W, b, _ = fit_variant(env, cache, data, variant, rest, hp, seed, steps, cov_map, pre)
                frames = _sample([data.frames[p] for p in data.positions(g)], n_eval, seed)
                scores.append(soft_r1(env, cache, frames, affine_fn(W, b, pre))["soft_r1"])
        table.append({**hp, "soft_r1": float(np.nanmean(scores)), "per_group": [float(v) for v in scores]})
        log(f"[t1 fit]   inner CV {variant} {hp}: soft_r1 {table[-1]['soft_r1']:.4f} ({time.time() - t0:.0f} s)")
    best = max(table, key=lambda t: t["soft_r1"])
    return {k: best[k] for k in grid_of(variant)[0]}, table


def run_fold(env, cache, data: TrainData, variants, held_out, out_root: Path, fold_id, areas_all, seed: int,
             steps: dict, n_eval: int, log=print):
    """Fit `variants` on all areas except `held_out` (None: all areas -> all.npz) and save them.
    Returns {variant: params dict}."""
    train_areas = [a for a in areas_all if a != held_out]
    cov_map = env.level(TRAIN_CELL).m1.stats.cov
    done = {}
    for v in variants:
        t0 = time.time()
        pdir = qt.variant_dir(env.encoder, v, out_root)
        tag = fold_id if held_out is not None else "all"
        if (pdir / f"params_{tag}.json").exists() and (v == "coral_frame" or (pdir / (f"fold_{fold_id}.npz" if held_out is not None else "all.npz")).exists()):
            log(f"[t1 fit] fold {fold_id} ({held_out}) {v}: already fitted, skipped")
            done[v] = json.loads((pdir / f"params_{tag}.json").read_text())
            continue
        pre = reuse = None
        if v == "coral_nce_place":                     # coral_frame first, with the shrinkage this fold's inner CV chose
            cp = json.loads((qt.variant_dir(env.encoder, "coral_frame", out_root) / f"params_{tag}.json").read_text())
            pre = stats_fn(env, float(cp["hp"]["s"]))
        if v == "nce_place_ext":                       # tau 0.01 / 0.03 were already scored on the same inner folds
            old = qt.variant_dir(env.encoder, "nce_place", out_root) / f"params_{tag}.json"
            reuse = json.loads(old.read_text())["inner_cv"] if old.exists() else None
        hp, table = select_hp(env, cache, data, v, train_areas, seed, steps, n_eval, cov_map, log, pre, reuse)
        rec = {"hp": hp, "inner_cv": table, "train_areas": train_areas, "held_out": held_out,
               "l2": steps["l2_place"] if v in ("nce_place", "nce_place_ext", "coral_nce_place") else None,
               "pre_coral_s": float(cp["hp"]["s"]) if pre is not None else None}
        if v != "coral_frame":
            W, b, info = fit_variant(env, cache, data, v, train_areas, hp, seed, steps, cov_map, pre)
            rec["fit"] = info
            if held_out is not None:                              # held-out loss on the fold's own area, for the log
                hp_pos = data.positions([held_out])
                sub = _sample(hp_pos, n_eval, seed)
                rec["val_place_ce"] = place_loss(env, cache, data, sub, W, b, 0.03, pre)
                rec["val_place_ce_identity"] = place_loss(env, cache, data, sub, np.eye(W.shape[0]), np.zeros(W.shape[0]), 0.03, pre)
                if v == "ridge":
                    X, M, w = data.sel(hp_pos)
                    rec["val_mse"] = float(np.sum((w / w.sum())[:, None] * ((X @ W.T + b) - M) ** 2))
                    rec["val_mse_identity"] = float(np.sum((w / w.sum())[:, None] * (X - M) ** 2))
            qt.save_affine(qt.variant_dir(env.encoder, v, out_root) / (f"fold_{fold_id}.npz" if held_out is not None else "all.npz"),
                           W, b, {"variant": v, "hp": hp, "held_out": held_out, "encoder": env.encoder, "seed": seed,
                                  "pre_coral_s": rec["pre_coral_s"]})
        done[v] = rec
        pdir = qt.variant_dir(env.encoder, v, out_root)
        pdir.mkdir(parents=True, exist_ok=True)
        (pdir / f"params_{fold_id if held_out is not None else 'all'}.json").write_text(json.dumps(rec, indent=1, default=str))
        log(f"[t1 fit] fold {fold_id} ({held_out}) {v}: hp {hp}  "
            + (f"train {rec['fit'].get('curve', [[0, float('nan')]])[-1][1]:.4f}  " if "fit" in rec and rec["fit"].get("curve") else "")
            + (f"val place CE {rec.get('val_place_ce', float('nan')):.4f} (identity {rec.get('val_place_ce_identity', float('nan')):.4f})  "
               if held_out is not None and v != "coral_frame" else "")
            + f"[{time.time() - t0:.0f} s]")
    return done
