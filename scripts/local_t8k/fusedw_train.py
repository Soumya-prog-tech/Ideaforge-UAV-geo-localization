"""Fine-tune the coarse query transform Tungsten (nce_place_384, deployed through coral_frame) against the FUSED coarse score.

    UAVLOC_DATA=~/interiit_local/root python train.py prep            # union windows, mined negatives (W0, no gradients)
    UAVLOC_DATA=~/interiit_local/root python train.py select          # small grid, chosen on held-out DEV region groups only
    UAVLOC_DATA=~/interiit_local/root python train.py final --lam L --l2 R [--steps S]   # fit on all dev, score dev + test once, save W

Per frame (cache from build_cache.py, W0 = the deployed w8B):
  cells   Q(W) = pipeline_t_coral(tokens; W, b)      the deployed query cells (checked: cosine 1.0 with W0)
  score   s(p) = max over the R canvases (rotations x polarity, as polarity_merge: max) of the masked mean cosine at placement p,
          only canvases with >= min_map_overlap map under the query (the pipeline's allowed mask)
  fused   over the frame's K=40 coarse pool: f_i = z(s)_i + alpha z_cfog_i  (z over the pool; z_cfog fixed: CFOG does not depend on W)
          L_fused = logsumexp(f / tf) - logsumexp(f[pos] / tf),  pos = pool candidates within POS_M of the truth
  place   L_place = logsumexp(s / tau) - logsumexp(s[pos] / tau) over {3x3 cells at the truth} + mined negatives,
          negatives within the NMS radius of the truth excluded (one place, as the pipeline's NMS merges them)
  total   L_fused + lam L_place + l2 (|W - W0|^2 + |b - b0|^2)
Negatives (prep, W0, no gradients): full score map over the prior disc by FFT (all canvases), top 300 local maxima + 200 random allowed.
"""
import argparse
import glob
import json
import os
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml

ROOT = Path(os.environ["UAVLOC_DATA"])
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(HERE))
import fusedw_chain as T  # noqa: E402
from geoloc.coarse import qtransform as qt  # noqa: E402
from geoloc.coarse.stats import load_map_stats  # noqa: E402
from geoloc.coarse.window import placement_of_centre, read_window  # noqa: E402
from geoloc.offline.features import load_feature_level  # noqa: E402

DEV = torch.device("cuda")
POS_M = 60.0          # a pool candidate within this of the truth counts as the right place (well inside verify's map margin, >= 150 m)
N_HARD, N_RAND = 300, 200
CFG = yaml.safe_load(open(ROOT / "code" / "config.yaml"))
CC = CFG["coarse"]
SHRINK, EPS = float(CC["query"]["coral_shrink"]), float(CC["query"]["stats_eps"])
ALPHA, RADIUS = float(CC["cfog"]["alpha"]), float(CFG["prior"]["radius_m"])
MIN_OV, NMS_FRAC = float(CC["window"]["min_map_overlap"]), float(CC["nms"]["radius_frac"])
META = pd.read_parquet(Path.home() / "interiit15.0/data/processed/ideaforge_meta.parquet").set_index("filename")


def frames():
    out = []
    for f in sorted(glob.glob(str(HERE / "cache" / "*.npz"))):
        fn = Path(f).name[:-4]
        z = np.load(f)
        out.append(dict(path=f, fn=fn, cell=float(z["cell_m"]), n=int(z["n"]), split=META.loc[fn, "split"], rg=META.loc[fn, "region_group"],
                        prior=z["prior_en"], truth=z["truth_en"], fp=z["footprint_m"]))
    return out


class Level:
    """One feature level: a single window covering every frame's prior disc, on the GPU; the PCA and CORAL basis as tensors."""

    def __init__(self, cell, frs):
        self.cell = cell
        g = load_feature_level(ROOT / "preprocess" / "features", cell)
        st = load_map_stats(g)
        pri = np.array([f["prior"] for f in frs])
        c = pri.mean(0)
        rbig = float(np.max(np.hypot(*(pri - c).T))) + RADIUS
        self.nmax = max(f["n"] for f in frs)
        self.win = read_window(g, (float(c[0]), float(c[1])), rbig, self.nmax, float(CC["window"]["margin_m"]))
        self.F = torch.from_numpy(np.ascontiguousarray(self.win.features)).to(DEV)        # (H, W, D) fp16
        self.V = torch.from_numpy(np.ascontiguousarray(self.win.valid)).to(DEV)
        self.mean = torch.from_numpy(np.asarray(g.pca.mean, np.float32)).to(DEV)
        self.comp = torch.from_numpy(np.asarray(g.pca.components, np.float32)).to(DEV)
        self.cm_half = torch.from_numpy(qt.sym_pow(qt.shrink(np.asarray(st.cov, np.float64), SHRINK), 0.5, 0.0)).to(DEV)
        H, W, D = self.F.shape
        print(f"level {cell:g} m: {len(frs)} frames, window {H} x {W} x {D} ({self.F.numel() * 2 / 2**30:.2f} GiB on GPU)", flush=True)

    def cells(self, tok, valid, W, b):
        return T.pipeline_t_coral(tok, valid, W, b, self.mean, self.comp, self.cm_half, SHRINK, EPS)

    def place(self, e, n_, n):
        y, x = placement_of_centre(self.win, np.asarray(e, float), np.asarray(n_, float), n)
        return np.rint(y).astype(int), np.rint(x).astype(int)


def scores(L: Level, Q, qv, P, chunk=96):
    """(k,) max-over-canvases masked mean cosine at placements P (k, 2) top-left; -inf where no canvas is allowed. Differentiable in Q."""
    R, n = Q.shape[0], Q.shape[1]
    ar = torch.arange(n, device=DEV)
    need = MIN_OV * qv.flatten(1).sum(1).float()                                   # (R,)
    out = []
    H, W_ = L.V.shape
    Pt = torch.as_tensor(P, device=DEV)
    Pt = torch.stack([Pt[:, 0].clamp(0, H - n), Pt[:, 1].clamp(0, W_ - n)], 1)
    for i in range(0, len(Pt), chunk):
        p = Pt[i:i + chunk]
        iy = (p[:, 0, None] + ar)[:, :, None]
        ix = (p[:, 1, None] + ar)[:, None, :]
        M = L.F[iy, ix].float()                                                      # (k, n, n, D)
        Mv = L.V[iy, ix].float()
        num = torch.einsum("kijd,rijd->kr", M, Q)
        cnt = torch.einsum("kij,rij->kr", Mv, qv.float())
        s = num / cnt.clamp_min(1.0)
        s = torch.where(cnt >= need[None] - 1e-6, s, torch.full_like(s, -float("inf")))
        out.append(s.max(1).values)
    return torch.cat(out)


@torch.no_grad()
def mine(L: Level, f, Q, qv):
    """Hard + random negative placements over the prior disc under the current Q (FFT, all canvases)."""
    n, cell = f["n"], L.cell
    py, px = L.place(f["prior"][0], f["prior"][1], n)
    rc = int(np.ceil(RADIUS / cell)) + 1
    H, W, D = L.F.shape
    y0, x0 = max(0, py - rc), max(0, px - rc)
    y1, x1 = min(H - n, py + rc), min(W - n, px + rc)
    Mc = L.F[y0:y1 + n, x0:x1 + n]                                                   # (h, w, D) fp16 view; float per channel chunk
    Vc = L.V[y0:y1 + n, x0:x1 + n].float()
    h, w = Mc.shape[:2]
    oh, ow = y1 - y0 + 1, x1 - x0 + 1
    S = torch.zeros(Q.shape[0], oh, ow, device=DEV)
    for d0 in range(0, D, 16):
        Fm = torch.fft.rfft2(Mc[:, :, d0:d0 + 16].float().permute(2, 0, 1))
        for r in range(Q.shape[0]):
            Fq = torch.fft.rfft2(Q[r, :, :, d0:d0 + 16].permute(2, 0, 1), s=(h, w))
            S[r] += torch.fft.irfft2((Fm * Fq.conj()).sum(0), s=(h, w))[:oh, :ow]
        del Fm, Fq
    Fv = torch.fft.rfft2(Vc)
    C = torch.stack([torch.fft.irfft2(Fv * torch.fft.rfft2(qv[r].float(), s=(h, w)).conj(), s=(h, w))[:oh, :ow] for r in range(Q.shape[0])])
    need = MIN_OV * qv.flatten(1).sum(1).float()
    ok = C >= need[:, None, None] - 0.5
    S = torch.where(ok, S / C.clamp_min(1.0), torch.full_like(S, -float("inf")))
    heat = S.max(0).values
    ys, xs = torch.meshgrid(torch.arange(oh, device=DEV), torch.arange(ow, device=DEV), indexing="ij")
    tr = L.win.grid_transform
    # centre of placement (y, x) in UTM: cell (col0 + x + n/2, row0 + y + n/2) through the grid transform (affine, north-up)
    E = tr.c + tr.a * (L.win.col0 + x0 + xs + n / 2)
    N = tr.f + tr.e * (L.win.row0 + y0 + ys + n / 2)
    disc = (E - float(f["prior"][0])) ** 2 + (N - float(f["prior"][1])) ** 2 <= RADIUS ** 2
    heat = torch.where(disc, heat, torch.full_like(heat, -float("inf")))
    mx = F.max_pool2d(heat[None, None], 5, 1, 2)[0, 0]
    loc = (heat == mx) & torch.isfinite(heat)
    vals = heat[loc]
    yy, xx = torch.nonzero(loc, as_tuple=True)
    top = torch.argsort(vals, descending=True)[:N_HARD]
    hard = torch.stack([yy[top] + y0, xx[top] + x0], 1)
    fy, fx = torch.nonzero(torch.isfinite(heat), as_tuple=True)
    g = torch.Generator(device="cpu").manual_seed(zlib.crc32(f["fn"].encode()))
    pick = torch.randperm(len(fy), generator=g)[:N_RAND].to(DEV)
    rnd = torch.stack([fy[pick] + y0, fx[pick] + x0], 1)
    return torch.cat([hard, rnd]).cpu().numpy()


def load(f):
    z = np.load(f["path"])
    tok = torch.from_numpy(z["tokens"].astype(np.float32)).to(DEV)
    qv = torch.from_numpy(z["valid"]).to(DEV)
    return z, tok, qv


def prep():
    frs = frames()
    levels = sorted({f["cell"] for f in frs})
    W0, b0, _ = qt.load_affine(ROOT / "models" / "query_transform" / "all.npz")
    W0t, b0t = torch.from_numpy(W0.astype(np.float32)).to(DEV), torch.from_numpy(b0.astype(np.float32)).to(DEV)
    out = {}
    for c in levels:
        fl = [f for f in frs if f["cell"] == c]
        L = Level(c, fl)
        sp = []
        t0 = time.time()
        for k, f in enumerate(fl):
            z, tok, qv = load(f)
            with torch.no_grad():
                Q = L.cells(tok, qv, W0t, b0t)
            n = f["n"]
            ty, tx = L.place(f["truth"][0], f["truth"][1], n)
            negs = mine(L, f, Q, qv)
            rn = NMS_FRAC * np.sqrt(f["fp"][0] * f["fp"][1]) / c
            far = np.hypot(negs[:, 0] - ty, negs[:, 1] - tx) > rn
            pos = np.array([(ty + dy, tx + dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
            py, px = L.place(z["pool_e"], z["pool_n"], n)
            pool = np.stack([py, px], 1)
            dpool = np.hypot(z["pool_e"] - f["truth"][0], z["pool_n"] - f["truth"][1])
            with torch.no_grad():
                sp_pool = scores(L, Q, qv, pool).cpu().numpy()
            sp.append(float(pd.Series(sp_pool).corr(pd.Series(-np.arange(len(sp_pool))), method="spearman")))
            out[f["fn"]] = dict(cell=c, pos=pos, neg=negs[far], pool=pool, pool_pos=dpool <= POS_M, zc=z["pool_zcfog"])
            if (k + 1) % 50 == 0:
                print(f"  {k + 1}/{len(fl)} prepared, {(time.time() - t0) / (k + 1):.2f} s/frame", flush=True)
        print(f"level {c:g}: W0 pool score vs pool DINOv2 order, spearman median {np.median(sp):.3f} (1.0 = the deployed order)", flush=True)
        del L
        torch.cuda.empty_cache()
    np.save(HERE / "prep.npy", out, allow_pickle=True)
    print("prep done:", len(out), "frames")


def frame_terms(L, f, P, W, b, tau, tf):
    z, tok, qv = load(f)
    Q = L.cells(tok, qv, W, b)
    allp = np.concatenate([P["pos"], P["neg"]])
    s = scores(L, Q, qv, allp)
    npos = len(P["pos"])
    fin = torch.isfinite(s)
    lp = None
    if bool(fin[:npos].any()):
        sa = torch.where(fin, s, torch.full_like(s, -1e4))
        lp = torch.logsumexp(sa / tau, 0) - torch.logsumexp(sa[:npos] / tau, 0)
    spool = scores(L, Q, qv, P["pool"])
    ok = torch.isfinite(spool)
    sp = torch.where(ok, spool, spool[ok].min() if bool(ok.any()) else torch.zeros_like(spool))
    zd = (sp - sp.mean()) / sp.std().clamp_min(1e-6)
    fu = zd + ALPHA * torch.as_tensor(P["zc"], device=DEV, dtype=zd.dtype)
    lf = None
    pp = torch.as_tensor(P["pool_pos"], device=DEV)
    if bool(pp.any()):
        lf = torch.logsumexp(fu / tf, 0) - torch.logsumexp(fu[pp] / tf, 0)
    return lp, lf, s, npos, fu, pp


@torch.no_grad()
def evaluate(levels, frs, prep_d, W, b):
    """Fixed-pool metrics: fused top-1 is the right place; right place in the fused top 15 (verify's list); truth beats every mined competitor."""
    rows = []
    for f in frs:
        P = prep_d[f["fn"]]
        L = levels[P["cell"]]
        _, _, s, npos, fu, pp = frame_terms(L, f, P, W, b, 0.01, 1.0)
        order = torch.argsort(fu, descending=True)
        top1 = bool(pp[order[0]]) if bool(pp.any()) else False
        top15 = bool(pp[order[:15]].any()) if bool(pp.any()) else False
        pos_best = float(s[:npos].max())
        beats = bool(pos_best > float(s[npos:].max())) if len(s) > npos else True
        rows.append(dict(fn=f["fn"], split=f["split"], rg=f["rg"], has_pos=bool(pp.any()), fused_top1=top1, fused_top15=top15, beats_all=beats))
    return pd.DataFrame(rows)


def fit(levels, frs, prep_d, lam, l2, steps, tau=0.01, tf=0.5, lr=5e-4, seed=0, log_every=200):
    W0, b0, _ = qt.load_affine(ROOT / "models" / "query_transform" / "all.npz")
    W0t, b0t = torch.from_numpy(W0.astype(np.float32)).to(DEV), torch.from_numpy(b0.astype(np.float32)).to(DEV)
    dW = torch.zeros_like(W0t, requires_grad=True)
    db = torch.zeros_like(b0t, requires_grad=True)
    opt = torch.optim.Adam([dW, db], lr=lr)
    rng = np.random.default_rng(seed)
    order = rng.choice(len(frs), size=steps, replace=True)
    hist = []
    for st, i in enumerate(order):
        f = frs[int(i)]
        P = prep_d[f["fn"]]
        lp, lf, *_ = frame_terms(levels[P["cell"]], f, P, W0t + dW, b0t + db, tau, tf)
        terms = [t for t in (lf, None if lp is None else lam * lp) if t is not None]
        if not terms:
            continue
        loss = sum(terms) + l2 * (dW.pow(2).sum() + db.pow(2).sum())
        if not bool(torch.isfinite(loss)):
            continue
        opt.zero_grad()
        loss.backward()
        opt.step()
        hist.append(float(loss))
        if (st + 1) % log_every == 0:
            print(f"    step {st + 1}/{steps} loss {np.mean(hist[-log_every:]):.4f} |dW| {float(dW.norm()):.3f}", flush=True)
    return (W0t + dW).detach(), (b0t + db).detach()


def summary(df, name):
    r = {"set": name, "frames": len(df), "pos_in_pool": round(df.has_pos.mean(), 4), "fused_top1": round(df.fused_top1.mean(), 4),
         "fused_top15": round(df.fused_top15.mean(), 4), "truth_beats_all_mined": round(df.beats_all.mean(), 4)}
    print("   ", json.dumps(r), flush=True)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "select", "final"])
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--l2", type=float, default=1e-2)
    ap.add_argument("--steps", type=int, default=1200)
    a = ap.parse_args()
    if a.cmd == "prep":
        return prep()
    prep_d = np.load(HERE / "prep.npy", allow_pickle=True).item()
    frs = [f for f in frames() if f["fn"] in prep_d]
    levels = {c: Level(c, [f for f in frs if f["cell"] == c]) for c in sorted({f["cell"] for f in frs})}
    W0, b0, meta0 = qt.load_affine(ROOT / "models" / "query_transform" / "all.npz")
    W0t, b0t = torch.from_numpy(W0.astype(np.float32)).to(DEV), torch.from_numpy(b0.astype(np.float32)).to(DEV)
    dev = [f for f in frs if f["split"] == "dev"]
    if a.cmd == "select":
        rgs = sorted({f["rg"] for f in dev})
        val_rg = set(rgs[::3])                                               # every third dev region group held out (never the test split)
        tr = [f for f in dev if f["rg"] not in val_rg]
        va = [f for f in dev if f["rg"] in val_rg]
        print(f"select: train {len(tr)} frames ({len(rgs) - len(val_rg)} region groups), validate {len(va)} ({len(val_rg)})", flush=True)
        res = [dict(summary(evaluate(levels, va, prep_d, W0t, b0t), "val W0 (deployed w8B)"), lam=None, l2=None)]
        for lam in (0.3, 1.0):
            for l2 in (1e-3, 1e-2):
                print(f"  lam {lam} l2 {l2}", flush=True)
                W, b = fit(levels, tr, prep_d, lam, l2, a.steps)
                res.append(dict(summary(evaluate(levels, va, prep_d, W, b), f"val lam {lam} l2 {l2}"), lam=lam, l2=l2))
        pd.DataFrame(res).to_csv(HERE / "select.csv", index=False)
        return
    te = [f for f in frs if f["split"] == "test"]
    print(f"final: fit on all {len(dev)} dev frames, lam {a.lam} l2 {a.l2} steps {a.steps}", flush=True)
    W, b = fit(levels, dev, prep_d, a.lam, a.l2, a.steps)
    out = []
    for nm, (w_, b_) in {"W0 (w8B)": (W0t, b0t), "fused-trained": (W, b)}.items():
        for sname, fs in (("dev", dev), ("TEST", te)):
            out.append(summary(evaluate(levels, fs, prep_d, w_, b_), f"{sname} {nm}"))
    pd.DataFrame(out).to_csv(HERE / "final_metrics.csv", index=False)
    meta = {**meta0, "name": "nce_place_384_fused_cfog", "base": meta0.get("variant", "w8B"), "trained": "fused coarse score (z_dino + alpha z_cfog) + placement NCE",
            "alpha": ALPHA, "lam": a.lam, "l2": a.l2, "steps": a.steps, "pos_m": POS_M, "train_frames": "ideaforge d1 dev split (377)"}
    qt.save_affine(HERE / "W_fused" / "all.npz", W.cpu().numpy(), b.cpu().numpy(), meta)
    print("saved", HERE / "W_fused" / "all.npz")


if __name__ == "__main__":
    main()
