"""nce_place_384: the nce_place idea with a 384x384 transform applied BEFORE the map's own PCA.

nce_place fits W (128x128) in the basis of one PCA, so it does not carry over to a map whose PCA differs
(docs: outputs/diagnostics/t1_checks_dinov2.md, check 1c). Here the transform acts on the encoder's raw 384-d
tokens, which do not depend on any map, and everything after it is what a fresh map does with its own PCA:

    tokens x (n, n, 384)  ->  x' = mu + W (x - mu) + b          mu = mean of the canvas's valid tokens
                          ->  project with the map's PCA, L2    (W = I, b = 0: the pipeline's own query cells)
                          ->  self-centre (subtract the canvas mean, L2)
                          ->  M1 re-scaling with the map's sigma, L2   (what coarse.query.stats=m1 does)
                          ->  masked-mean-cosine scoring

W = I, b = 0 reproduces m1 exactly (tests/test_t1_w384.py). W is fitted like nce_place (cross-entropy of the GT
placement against all allowed placements, differentiable FFT correlation) with a penalty toward the identity.
"""

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from geoloc.coarse import qtransform as qt
from geoloc.eval.t1_fit import TRAIN_CELL, _sample, inner_groups, score_map, soft_r1

VARIANT = "nce_place_384"
VARIANT_CORAL = "nce_place_384_coral"
CHAINS = {VARIANT: "m1", VARIANT_CORAL: "coral"}     # which chain a variant's W is trained (and meant to be deployed) in
CORAL_SHRINK = 0.1               # coarse.query.coral_shrink of the deployed Q4 (configs/profiles/ideaforge_f4.yaml)
TAU = 0.01                       # nce_place's inner CV chose the grid's lowest 0.01 in every fit (also with 0.0025 and 0.005 in the grid)
L2_GRID = (1e-3, 1e-2)           # penalty toward the identity, chosen by the inner CV
EPS = 1e-12


def _unit(x):
    return F.normalize(x, dim=-1, eps=EPS)


def pipeline_t(tok, valid, W, b, mean, comp, sigma, eps):
    """(R, n, n, 384) raw tokens and (R, n, n) bool valid -> (R, n, n, D) query cells (module doc). Differentiable
    in W, b; invalid cells are 0."""
    v = valid[..., None].to(tok.dtype)
    cnt = v.sum(dim=(1, 2), keepdim=True).clamp_min(1.0)
    mu = (tok * v).sum(dim=(1, 2), keepdim=True) / cnt
    x = mu + (tok - mu) @ W.T + b
    z = _unit((x - mean) @ comp.T) * v
    zm = (z * v).sum(dim=(1, 2), keepdim=True) / cnt
    c = _unit(z - zm) * v
    cm = (c * v).sum(dim=(1, 2), keepdim=True) / cnt
    sd = ((((c - cm) ** 2) * v).sum(dim=(1, 2), keepdim=True) / cnt).sqrt()
    return _unit(c * (sigma / sd.clamp_min(eps))) * v


def variant_folder(variant: str, seed: int) -> str:
    """Output folder name of a fit: the variant itself for seed 0 (the files the pipeline reads), `<variant>_s<seed>` otherwise."""
    return variant if int(seed) == 0 else f"{variant}_s{int(seed)}"


def _centred(tok, valid, W, b, mean, comp):
    """The first half of pipeline_t: raw tokens -> x' = mu + W (x - mu) + b -> map PCA, L2 -> self-centre, L2. Returns (c, v, cnt)."""
    v = valid[..., None].to(tok.dtype)
    cnt = v.sum(dim=(1, 2), keepdim=True).clamp_min(1.0)
    mu = (tok * v).sum(dim=(1, 2), keepdim=True) / cnt
    x = mu + (tok - mu) @ W.T + b
    z = _unit((x - mean) @ comp.T) * v
    zm = (z * v).sum(dim=(1, 2), keepdim=True) / cnt
    return _unit(z - zm) * v, v, cnt


def coral_cells(c, v, cnt, cm_half, shrink: float, eps: float):
    """coral_frame on self-centred unit cells, differentiable (float64 inside): A = S(C_map)^(1/2) S(C_q)^(-1/2) with S(C) = (1 - s) C + s diag(C),
    C_q the population covariance of the canvas's valid cells (eigenvalues floored at eps^2, as qtransform.coral_matrix), q = unit(c A^T), 0 where invalid.
    c (R, n, n, D), v (R, n, n, 1), cnt (R, 1, 1, 1); cm_half = S(C_map)^(1/2) (D, D) float64."""
    cd, vd, nd = c.double(), v.double(), cnt.double()
    x = (cd - (cd * vd).sum(dim=(1, 2), keepdim=True) / nd) * vd
    C = torch.einsum("rijd,rije->rde", x, x) / nd.view(-1, 1, 1)
    Cs = (1.0 - shrink) * C + shrink * torch.diag_embed(torch.diagonal(C, dim1=-2, dim2=-1))
    e, V = torch.linalg.eigh((Cs + Cs.transpose(-1, -2)) / 2)
    Aq = (V * e.clamp_min(eps * eps).rsqrt().unsqueeze(-2)) @ V.transpose(-1, -2)
    A = cm_half @ Aq                                                     # (R, D, D)
    return (_unit(torch.einsum("rijd,red->rije", cd, A)) * vd).to(c.dtype)


def pipeline_t_coral(tok, valid, W, b, mean, comp, cm_half, shrink: float, eps: float):
    """The deployed Q4 chain (nce_place_384+coral_frame) for (R, n, n, 384) raw tokens: W, b on the tokens, map PCA, self-centre, then
    coral_frame (not M1). Differentiable in W, b; invalid cells are 0. pipeline_t is the same up to the self-centring and then ends in M1."""
    c, v, cnt = _centred(tok, valid, W, b, mean, comp)
    return coral_cells(c, v, cnt, cm_half, shrink, eps)


class Basis:
    """What the pipeline needs of one level of one map: its PCA, its M1 sigma and the CORAL half-covariance S(C_map)^(1/2), as tensors on the device."""

    def __init__(self, pca, m1, device, shrink: float = CORAL_SHRINK):
        self.mean = torch.from_numpy(np.asarray(pca.mean, np.float32)).to(device)
        self.comp = torch.from_numpy(np.asarray(pca.components, np.float32)).to(device)
        self.sigma = torch.from_numpy(np.asarray(m1.stats.sigma, np.float32)).to(device)
        self.eps = float(m1.eps)
        self.shrink = float(shrink)
        self.cm_half = torch.from_numpy(qt.sym_pow(qt.shrink(np.asarray(m1.stats.cov, np.float64), self.shrink), 0.5, 0.0)).to(device)

    def apply(self, tok, valid, W, b, chain: str = "m1"):
        """The query cells of `chain` ("m1": pipeline_t, "coral": pipeline_t_coral) for raw tokens."""
        if chain == "coral":
            return pipeline_t_coral(tok, valid, W, b, self.mean, self.comp, self.cm_half, self.shrink, self.eps)
        return pipeline_t(tok, valid, W, b, self.mean, self.comp, self.sigma, self.eps)


class W384Cache:
    """A cache whose frames are the query cells produced by the 384-d transform of the frame's area.
    raw: t1_pca.RawCache; pcas {cell_m: PCA}; env: the Env (or EnvPCA) whose levels give the M1 sigma; weights:
    area -> (W, b), or None for the identity (= m1). The evaluator then scores it with the identity frame function."""

    def __init__(self, raw, pcas: dict, env, weights, device=None, chain: str = "m1"):
        self.raw, self.pcas, self.env, self.weights, self.index = raw, pcas, env, weights, raw.index
        self.device, self.chain = device or env.device, chain
        self._basis = {}

    def __len__(self):
        return len(self.index)

    def basis(self, cell: float) -> Basis:
        c = float(cell)
        if c not in self._basis:
            self._basis = {c: Basis(self.pcas[c], self.env.level(c).m1, self.device)}   # one level at a time
        return self._basis[c]

    def frame(self, i: int):
        r = self.index.iloc[i]
        tok, valid = self.raw.frame(i)
        wb = self.weights(str(r.area)) if callable(self.weights) else self.weights
        D = tok.shape[-1]
        W, b = (np.eye(D), np.zeros(D)) if wb is None else wb
        bs = self.basis(r.cell_m)
        with torch.inference_mode():
            out = bs.apply(torch.from_numpy(tok).to(self.device), torch.from_numpy(valid).to(self.device),
                           torch.from_numpy(np.asarray(W, np.float32)).to(self.device),
                           torch.from_numpy(np.asarray(b, np.float32)).to(self.device), self.chain)
        return out.cpu().numpy(), valid


class TokenCache:
    """The raw tokens of the cached frames as a cache (frame(i) -> (tokens, valid)), for evaluating several chains at once with
    `chain_fn` transforms in t1_eval.evaluate (one token load and one batched window scoring for all of them)."""

    def __init__(self, raw):
        self.raw, self.index = raw, raw.index

    def __len__(self):
        return len(self.index)

    def frame(self, i: int):
        return self.raw.frame(i)


def chain_fn(env, pcas: dict, weights, chain: str):
    """t1_eval transform fn(tokens, valid, frame_row) -> query cells for the weights of the frame's area (None: identity) and chain."""
    bases = {}

    def fn(tok, valid, r):
        c = float(r.cell_m)
        if c not in bases:
            bases.clear()                                                  # one level at a time
            bases[c] = Basis(pcas[c], env.level(c).m1, env.device)
        wb = weights(str(r.area)) if callable(weights) else weights
        D = tok.shape[-1]
        W, b = (np.eye(D), np.zeros(D)) if wb is None else wb
        with torch.inference_mode():
            out = bases[c].apply(torch.from_numpy(tok).to(env.device), torch.from_numpy(valid).to(env.device),
                                 torch.from_numpy(np.asarray(W, np.float32)).to(env.device),
                                 torch.from_numpy(np.asarray(b, np.float32)).to(env.device), chain)
        return out.cpu().numpy()
    return fn


def fit_w384(env, cache, raw, basis: Basis, frames, tau: float, l2: float, steps: int, seed: int, lr: float = 1e-3,
             log_every: int = 25, chain: str = "m1", log=print):
    """(W, b, info): the nce_place loss through the chain ("m1": pipeline_t, "coral": pipeline_t_coral) at the GT rotation of the 8 m `frames`
    (cache rows). A step whose loss or gradient is not finite is skipped (counted in info["skipped"]); the max / median gradient norm is kept."""
    dev, rng = env.device, np.random.default_rng(seed)
    D = basis.comp.shape[1]
    dW = torch.zeros(D, D, device=dev, requires_grad=True)
    b = torch.zeros(D, device=dev, requires_grad=True)
    opt = torch.optim.Adam([dW, b], lr=lr)
    eye = torch.eye(D, device=dev)
    curve, skipped, gnorm = [], 0, []
    order = rng.choice(np.asarray(frames), size=steps, replace=len(frames) < steps)
    for step, i in enumerate(order):
        i = int(i)
        r = cache.index.iloc[i]
        tok, valid = raw.frame(i)
        k = int(r.gt_rot)
        t, v = torch.from_numpy(tok[k:k + 1]).to(dev), torch.from_numpy(valid[k:k + 1]).to(dev)
        q = basis.apply(t, v, eye + dW, b, chain)
        sc, ok = score_map(env, cache, i, q, v)
        s, okm = sc[0], ok[0]
        y, x = int(r.y), int(r.x)
        if not bool(okm[y, x]):
            continue
        near = torch.zeros_like(okm)
        near[max(0, y - 1):y + 2, max(0, x - 1):x + 2] = True
        use = okm & ~near
        use[y, x] = True
        loss = torch.logsumexp(s[use] / tau, dim=0) - s[y, x] / tau
        reg = l2 * (dW.pow(2).sum() + b.pow(2).sum())
        opt.zero_grad()
        if not bool(torch.isfinite(loss + reg)):
            skipped += 1
            log(f"[t1 w384] step {step}: non-finite loss, skipped")
            continue
        (loss + reg).backward()
        g = torch.cat([dW.grad.flatten(), b.grad.flatten()])
        if not bool(torch.isfinite(g).all()):
            skipped += 1
            opt.zero_grad()
            log(f"[t1 w384] step {step}: non-finite gradient, skipped")
            continue
        gnorm.append(float(g.norm()))
        opt.step()
        if step % log_every == 0 or step == steps - 1:
            curve.append((step, float(loss), float(reg)))
    return (eye + dW).detach().cpu().numpy().astype(np.float64), b.detach().cpu().numpy().astype(np.float64), {
        "tau": tau, "l2": l2, "steps": steps, "curve": curve, "chain": chain, "skipped": skipped,
        "grad_norm_max": max(gnorm) if gnorm else float("nan"), "grad_norm_med": float(np.median(gnorm)) if gnorm else float("nan")}


def frames_of(cache, areas):
    """Cache rows of the usable 8 m frames of `areas` (the frames every fit uses)."""
    idx = cache.index
    m = idx.gt_allowed.astype(bool) & (idx.cell_m.astype(float) == TRAIN_CELL) & idx.area.astype(str).isin([str(a) for a in areas])
    return np.flatnonzero(m.to_numpy())


def run_fold(env, cache, raw, pca8, held_out, out_root: Path, fold_id, areas_all, seed: int, steps: int, n_eval: int, log=print,
             variant: str = VARIANT):
    """Fit `variant` (nce_place_384: trained through M1; nce_place_384_coral: through coral_frame 0.1) on all areas but `held_out` (None: all
    areas -> all.npz); l2 by an inner CV over three groups of the training areas, scored through the same chain. Saves fold_<k>.npz /
    all.npz and params_<k>.json in the variant's folder (seed > 0: <variant>_s<seed>), next to the other variants."""
    t0 = time.time()
    chain = CHAINS[variant]
    train_areas = [a for a in areas_all if a != held_out]
    tag = fold_id if held_out is not None else "all"
    pdir = qt.variant_dir(env.encoder, variant_folder(variant, seed), out_root)
    npz = pdir / (f"fold_{fold_id}.npz" if held_out is not None else "all.npz")
    if (pdir / f"params_{tag}.json").exists() and npz.exists():
        log(f"[t1 w384] fold {fold_id} ({held_out}): already fitted, skipped")
        return
    basis = Basis(pca8, env.level(TRAIN_CELL).m1, env.device)
    groups = inner_groups(train_areas, 3)
    table, skipped_inner = [], 0
    for l2 in L2_GRID:
        scores, t1 = [], time.time()
        for g in groups:
            rest = [a for a in train_areas if a not in g]
            W, b, inf = fit_w384(env, cache, raw, basis, frames_of(cache, rest), TAU, l2, steps, seed, chain=chain, log=log)
            skipped_inner += inf["skipped"]
            frames = _sample(frames_of(cache, g), n_eval, seed)
            wc = W384Cache(raw, {TRAIN_CELL: pca8}, env, (W, b), chain=chain)
            scores.append(soft_r1(env, wc, frames, lambda f, va, r: f)["soft_r1"])
        table.append({"l2": l2, "soft_r1": float(np.nanmean(scores)), "per_group": [float(s) for s in scores]})
        log(f"[t1 w384]   inner CV l2 {l2}: soft_r1 {table[-1]['soft_r1']:.4f} ({time.time() - t1:.0f} s)")
    best = max(table, key=lambda t: t["soft_r1"])["l2"]
    W, b, info = fit_w384(env, cache, raw, basis, frames_of(cache, train_areas), TAU, best, steps, seed, chain=chain, log=log)
    qt.save_affine(npz, W, b, {"variant": variant, "hp": {"tau": TAU, "l2": best}, "held_out": held_out, "encoder": env.encoder, "seed": seed})
    rec = {"variant": variant, "chain": chain, "seed": seed, "hp": {"tau": TAU, "l2": best}, "inner_cv": table, "train_areas": train_areas, "held_out": held_out,
           "fit": info, "skipped_inner": skipped_inner, "dW_fro": float(np.linalg.norm(W - np.eye(W.shape[0]))), "b_norm": float(np.linalg.norm(b))}
    pdir.mkdir(parents=True, exist_ok=True)
    (pdir / f"params_{tag}.json").write_text(json.dumps(rec, indent=1, default=str))
    log(f"[t1 w384] fold {fold_id} ({held_out}): l2 {best}  train CE {info['curve'][-1][1]:.4f}  skipped {info['skipped']}+{skipped_inner}  [{time.time() - t0:.0f} s]")
