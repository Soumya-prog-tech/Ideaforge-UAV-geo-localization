"""nce_place_384 refitted on SYNTHETIC frames of the ideaforge reference map (competition rehearsal; scripts/syn_nce.py is the CLI).

Data: data/synthetic/reference_gen1 = MAOW-ir/synthetic-uav-lwir (README there): 20000 pseudo-thermal 320 x 256 16-bit raw frames rendered over the reference
map with the REAL camera (intrinsics + distortion) and the problem statement's attitude convention. They are laid out like data/d1 and loaded by the unchanged real
loader (geoloc.io.ideaforge, configs/datasets/ideaforge_syn.yaml): undistortion, percentile stretch, phi1 = yaw + 180 - grid convergence, tilt signs, so nothing is
applied twice or differently from the real frames. Altitude is kept to 100-351 m (the real dev range).

What this module adds on top of the T1 code (geoloc/eval/t1*.py, written for Thermal-UAV):
- SynEnv: the Env of t1_eval on the IDEAFORGE map (levels 8 and 16 m, their PCAs and M1 statistics), config from the finished F4 run.
- a raw-token cache of synthetic frames at the GT rotation (the real query path: normalise_rotations -> encode_canvases(return_tokens)), with the GT placement;
- fit_to(): the nce_place_384 fit (placement-level cross-entropy through pipeline_t) with a penalty toward ANY starting transform (identity for S1, the
  Thermal-UAV W for S2) and checkpoints at several step counts; one W for both levels;
- evaluate(): R@1 / top-10 within 8 sigma, rank, truth z, margin, heat_std, eff_dim of the cached frames under a transform (+ optional coral_frame after it).
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from geoloc.coarse import qtransform as qt
from geoloc.eval import t1_w384 as w
from geoloc.eval.t1_eval import Env, Level, competitor_max, eff_dim
from geoloc.eval.t1_fit import score_map

SITE = "ideaforge_small_sat"
F4_RUN = "outputs/benchmark/EXP-060+F4_fft_trt_nocroptta/ideaforge_dev"
D_TOK = 384
PREPARED = Path("data/processed/ideaforge_syn")   # the real loader's output for the synthetic frames (images/<name>.png)
REAL_F_PX = 200.2396            # the real prepared camera (sigma is computed with it, as on the real frames)


class SynLevel(Level):
    """One level of the ideaforge map (t1_eval.Level reads the Thermal-UAV site)."""

    def __init__(self, cfg: dict, cell: float, device):
        from geoloc.eval.t1_common import m1_transform
        from geoloc.offline.features import load_feature_level, store_for
        self.cell, self.device = float(cell), device
        self.grid = load_feature_level(store_for(cfg, SITE), cell, use_dim=cfg["coarse"].get("use_dim"))
        self._tm = None
        self.m1 = m1_transform(self.grid, cfg["coarse"]["query"])

    @property
    def tm(self):
        """The spectra of the level, tiled for queries up to 128 cells (the synthetic canvases reach n = 123; TiledMap's default is 35)."""
        from geoloc.coarse.fastcorr import TiledMap
        if self._tm is None:
            self._tm = TiledMap(self.grid, nmax=128, tile=256, device=self.device)
        return self._tm


class SynEnv(Env):
    def __init__(self, device: str | None = None, run: str = F4_RUN):
        super().__init__("dinov2", device, run)

    def level(self, cell: float) -> SynLevel:
        c = float(cell)
        if c not in self._levels:
            for k in [k for k in self._levels if k != c]:
                self._levels.pop(k)._tm = None
            self._levels[c] = SynLevel(self.cfg, c, self.device)
        return self._levels[c]


# ---- the raw-token cache -----------------------------------------------------------------------------------

class SynRaw:
    """frame(i) -> (tokens (1, n, n, 384) float32 at the GT rotation, 0 at invalid; valid (1, n, n)); index: one row per frame."""

    def __init__(self, root):
        self.root = Path(root)
        self.index = pd.read_parquet(self.root / "index.parquet").reset_index(drop=True)
        self.tok = np.memmap(self.root / "raw.bin", np.float16, "r").reshape(-1, D_TOK)
        self.valid_bin = np.memmap(self.root / "valid.bin", np.uint8, "r")

    def __len__(self):
        return len(self.index)

    def frame(self, i: int):
        r = self.index.iloc[i]
        n = int(r.n)
        valid = np.asarray(self.valid_bin[r.valid_off:r.valid_off + n * n], bool).reshape(1, n, n)
        out = np.zeros((1, n, n, D_TOK), np.float32)
        out[valid] = self.tok[r.cell_off:r.cell_off + int(r.nvalid)]
        return out, valid


def build_cache(rows: pd.DataFrame, out_dir, env: SynEnv, budget_s: float | None = None, log=print, prepared=None) -> Path:
    """Encode `rows` (meta rows of the synthetic set) through the REAL query path at the GT rotation and write raw.bin / valid.bin / index.jsonl.
    Resumable (finished names are skipped); index.parquet is rewritten at the end."""
    from geoloc.accel.trt_dinov2 import make_online_encoder
    from geoloc.coarse.levels import choose_cell
    from geoloc.coarse.query import canvas_cells, encode_canvases, footprint_size_m, normalise_rotations
    from geoloc.coarse.window import SearchWindow, placement_of_centre, window_cells
    from geoloc.eval.score import sigma_m
    from geoloc.eval.t1_common import allowed_rotations, window_at
    from geoloc.geometry.camera import intrinsics_from_config
    from geoloc.geometry.crs import latlon_to_utm
    from geoloc.io.uav_visloc import decode_reduction, read_drone_image

    cfg, ccfg = env.cfg, env.cfg["coarse"]
    cams = yaml.safe_load(open("configs/cameras_ideaforge.yaml"))["cameras"]
    cam = cams["IDEAFORGE_IR"]
    enc = make_online_encoder({**cfg, "features": {**cfg["features"], "engine": "torch"}})      # torch: a synthetic canvas can exceed the TRT profile (n <= 95)
    p = enc.patch_px
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    jl = out / "index.jsonl"
    prev = [json.loads(ln) for ln in jl.read_text().splitlines()] if jl.exists() else []
    done = {r["name"] for r in prev}
    for fname, size in (("raw.bin", sum(r["nvalid"] for r in prev) * D_TOK * 2), ("valid.bin", sum(r["n"] * r["n"] for r in prev))):
        if (out / fname).exists():
            with open(out / fname, "r+b") as f:
                f.truncate(size)
    f_px = float(intrinsics_from_config(cam)[0, 0])
    t0, k = time.time(), 0
    with open(out / "raw.bin", "ab") as fr, open(out / "valid.bin", "ab") as fv, open(jl, "a") as fj:
        for _, r in rows.iterrows():
            if r.filename in done:
                continue
            if budget_s and time.time() - t0 > budget_s:
                log("budget reached; rerun the same command to continue")
                break
            cell = float(choose_cell(float(r.agl), cam, ccfg, p))
            lv = env.level(cell)
            grid = lv.grid
            te, tn, _ = latlon_to_utm(float(r.lat), float(r.lon), epsg=grid.epsg)
            img = read_drone_image(Path(prepared or PREPARED) / r.path, decode_reduction(float(r.agl) / f_px, cell / p))
            _, _, diag = footprint_size_m(r, cam, grid.epsg, (float(te), float(tn)))
            n = canvas_cells(diag, cell)
            canv, vpx = normalise_rotations(img, r, cam, cell / p, grid.epsg, [0.0], n * p, (float(te), float(tn)))
            _, valid, _, tok = encode_canvases(canv, vpx, enc, grid.pca, ccfg["query"], None, return_tokens=True)
            rr, rh, cl, ch = window_cells(grid.transform, *grid.valid.shape, grid.cell_m, (0.0, 0.0), 0.0, n, 0.0, "whole_map")
            win = SearchWindow(np.zeros((0, 0, 0), np.float16), np.zeros((0, 0), bool), rr, cl, grid.transform, float(grid.cell_m), grid.epsg,
                               (0.0, 0.0), "whole_map")
            yf, xf = placement_of_centre(win, float(te), float(tn), n)
            y, x = int(round(float(yf))), int(round(float(xf)))
            gy, gx = y + rr, x + cl
            m, mv = window_at(grid.features, grid.valid, gy, gx, n)
            allowed = bool(allowed_rotations(valid, mv, float(ccfg["window"]["min_map_overlap"]))[0])
            fr.write(np.ascontiguousarray(tok[valid].astype(np.float16)).tobytes())
            fv.write(np.ascontiguousarray(valid.astype(np.uint8)).tobytes())
            sg = float(sigma_m(float(r.agl), REAL_F_PX, env.cfg["scoring"]))
            fj.write(json.dumps({"name": r.filename, "area": str(r.area), "site": str(r.site), "sub_flight": str(r.sub_flight), "split": str(r.split),
                                 "cell_m": cell, "n": int(n), "R": 1, "offsets": "[0.0]", "foot": "[0,0,0]", "truth_e": float(te), "truth_n": float(tn),
                                 "prior_e": float(te), "prior_n": float(tn), "gy": int(gy), "gx": int(gx), "y": y, "x": x, "gt_allowed": allowed,
                                 "gt_rot": 0, "nvalid": int(valid.sum()), "agl": float(r.agl), "sigma_m": sg, "epsg": int(grid.epsg)}) + "\n")
            k += 1
            if k % 100 == 0:
                for f in (fr, fv, fj):
                    f.flush()
                log(f"[syn cache] {k} new frames, {(time.time() - t0) / k:.2f} s/frame")
    df = pd.DataFrame([json.loads(ln) for ln in jl.read_text().splitlines()])
    df["cell_off"] = np.concatenate([[0], np.cumsum(df.nvalid.to_numpy())[:-1]]).astype(np.int64)
    df["valid_off"] = np.concatenate([[0], np.cumsum((df.n * df.n).to_numpy())[:-1]]).astype(np.int64)
    df.to_parquet(out / "index.parquet")
    log(f"[syn cache] {len(df)} frames in {out} ({(out / 'raw.bin').stat().st_size / 1e9:.2f} GB)")
    return out


# ---- the transforms ------------------------------------------------------------------------------------------

def level_pcas(env: SynEnv) -> dict:
    return {c: env.level(c).grid.pca for c in (8.0, 16.0)}


def cells_of(env: SynEnv, tok: np.ndarray, valid: np.ndarray, cell: float, W, b, coral: float | None = None) -> np.ndarray:
    """Query cells of cached tokens under the transform (W, b) acting before the PCA, exactly as the pipeline does (apply_pre, project, L2, self-centre)
    and then M1 (coral None) or coral_frame at shrink `coral` (the Q4 tail). W None: the identity."""
    from geoloc.coarse.query import apply_query_stats, center_cells, tokens_to_cells
    from geoloc.coarse.stats import StatsTransform
    lv = env.level(cell)
    x = tok if W is None else qt.apply_pre(tok, valid, np.asarray(W), np.asarray(b))
    f = center_cells(tokens_to_cells(x, valid, lv.grid.pca, None), valid)
    if coral is None:
        return apply_query_stats(f, valid, lv.m1)
    st = StatsTransform({"center": "self", "stats": "coral_frame", "coral_shrink": float(coral), "stats_eps": float(env.cfg["coarse"]["query"].get("stats_eps", 1e-3))},
                        lv.m1.stats)
    return apply_query_stats(f, valid, st)


def shared_share(env: SynEnv, tok, valid, r, W, b) -> float:
    """Share of the query cells that points in ONE direction before self-centring: |mean cell|^2 of the unit cells after the map's PCA (1 = every cell the same;
    a thermal photo's 'tint' that the self-centring removes)."""
    from geoloc.coarse.query import tokens_to_cells
    if tok is None:
        return float("nan")
    x = tok if W is None else qt.apply_pre(tok, valid, np.asarray(W), np.asarray(b))
    f = tokens_to_cells(x, valid, env.level(float(r.cell_m)).grid.pca, None)[0][valid[0]]
    m = f.mean(0)
    return float(m @ m)


def _metrics(env: SynEnv, r, heat: np.ndarray, peaks, q_cells: np.ndarray, valid: np.ndarray, truth_en, tok=None, W=None, b=None) -> dict:
    sig = float(r.sigma_m)
    d = np.array([np.hypot(p["e"] - truth_en[0], p["n"] - truth_en[1]) for p in peaks]) if peaks else np.array([np.inf])
    y, x = int(r.y), int(r.x)
    ok = bool(np.isfinite(heat[y, x]))
    truth = float(heat[y, x]) if ok else float("nan")
    fin = heat[np.isfinite(heat)]
    comp = competitor_max(heat, y, x, float(r.cell_m)) if ok else float("nan")
    hit = np.flatnonzero(d <= 8 * sig)
    return {"shared": shared_share(env, tok, valid, r, W, b), "r1_8s": float(d[0] <= 8 * sig), "r10_8s": float(d[:10].min() <= 8 * sig), "hit_rank": float(hit[0] + 1) if len(hit) else float("nan"), "r1_100": float(d[0] < 100.0), "top1_err_m": float(d[0]),
            "truth": truth, "z": float((truth - fin.mean()) / max(fin.std(), 1e-9)) if ok else float("nan"), "margin": truth - comp if ok else float("nan"),
            "heat_std": float(fin.std()), "eff_dim": eff_dim(q_cells[0][valid[0]]), "sigma_m": sig}


def evaluate(env: SynEnv, raw: SynRaw, variants: dict, frames=None, log=print) -> pd.DataFrame:
    """One row per (variant, frame). variants: {name: (W, b, coral)}; W None = identity. The search is the pipeline's step 3 (GT rotation only)."""
    from geoloc.coarse.query import QueryFeatures
    from geoloc.coarse.search import search_from_scores
    frames = np.arange(len(raw)) if frames is None else np.asarray(frames)
    order = sorted(frames, key=lambda i: (raw.index.cell_m.iloc[i], i))
    rows, t0 = [], time.time()
    for k, i in enumerate(order):
        r = raw.index.iloc[int(i)]
        tok, valid = raw.frame(int(i))
        lv, n = env.level(r.cell_m), int(r.n)
        win = lv.tm.window(n)
        for name, (W, b, coral) in variants.items():
            q = cells_of(env, tok, valid, float(r.cell_m), W, b, coral)
            with torch.inference_mode():
                sc, cn = lv.tm.window_scores(torch.from_numpy(q).to(env.device), torch.from_numpy(valid).to(env.device), n)
            sc, cn = sc.cpu().numpy(), cn.cpu().numpy()
            qf = QueryFeatures(q, valid, np.zeros(1), np.zeros(0), np.zeros(0), float(r.cell_m), n, (0.0, 0.0, 0.0))
            res = search_from_scores(sc, cn, win, qf, env.ccfg, env.radius_m, 0.0, 0.0)
            rows.append({"variant": name, "i": int(i), "name": r["name"], "sub_flight": r.sub_flight, "cell_m": float(r.cell_m), "agl": float(r.agl),
                         **_metrics(env, r, res.heat, res.peaks, q, valid, (float(r.truth_e), float(r.truth_n)), tok, W, b)})
        if (k + 1) % 100 == 0:
            log(f"[syn eval] {k + 1}/{len(order)} frames, {(time.time() - t0) / (k + 1):.2f} s/frame")
    return pd.DataFrame(rows)


# ---- the fit -------------------------------------------------------------------------------------------------

def fit_to(env: SynEnv, raw: SynRaw, frames, W0: np.ndarray, b0: np.ndarray, tau: float, l2: float, checkpoints, seed: int = 0, lr: float = 1e-3,
           log_every: int = 25) -> dict:
    """nce_place_384 (t1_w384.fit_w384) from the start (W0, b0) with the penalty l2 * (||W - W0||^2 + ||b - b0||^2), over frames of both levels
    (the Basis of each frame's own level), one W. Returns {step: (W, b)} at the `checkpoints` (the frame order is fixed by the seed and the LAST
    checkpoint, so every checkpoint is a prefix of the same run) and the loss curve."""
    dev, rng = env.device, np.random.default_rng(seed)
    pcas = level_pcas(env)
    bases = {c: w.Basis(pcas[c], env.level(c).m1, dev) for c in pcas}
    D = D_TOK
    dW = torch.zeros(D, D, device=dev, requires_grad=True)
    db = torch.zeros(D, device=dev, requires_grad=True)
    opt = torch.optim.Adam([dW, db], lr=lr)
    W0t, b0t = torch.from_numpy(np.asarray(W0, np.float32)).to(dev), torch.from_numpy(np.asarray(b0, np.float32)).to(dev)
    steps = max(checkpoints)
    order = rng.choice(np.asarray(frames), size=steps, replace=len(frames) < steps)
    out, curve = {}, []
    for step, i in enumerate(order, start=1):
        r = raw.index.iloc[int(i)]
        tok, valid = raw.frame(int(i))
        bs = bases[float(r.cell_m)]
        t, v = torch.from_numpy(tok).to(dev), torch.from_numpy(valid).to(dev)
        q = w.pipeline_t(t, v, W0t + dW, b0t + db, bs.mean, bs.comp, bs.sigma, bs.eps)
        sc, ok = score_map(env, raw, int(i), q, v)
        s, okm = sc[0], ok[0]
        y, x = int(r.y), int(r.x)
        if bool(okm[y, x]):
            near = torch.zeros_like(okm)
            near[max(0, y - 1):y + 2, max(0, x - 1):x + 2] = True
            use = okm & ~near
            use[y, x] = True
            loss = torch.logsumexp(s[use] / tau, dim=0) - s[y, x] / tau
            reg = l2 * (dW.pow(2).sum() + db.pow(2).sum())
            opt.zero_grad()
            (loss + reg).backward()
            opt.step()
            if step % log_every == 0 or step == steps:
                curve.append((step, float(loss), float(reg)))
        if step in checkpoints:
            out[step] = ((W0t + dW).detach().cpu().numpy().astype(np.float64), (b0t + db).detach().cpu().numpy().astype(np.float64))
    return {"checkpoints": out, "curve": curve, "tau": tau, "l2": l2}


def val_loss(env: SynEnv, raw: SynRaw, frames, W, b, tau: float) -> float:
    """Mean nce_place loss (the fitted objective, same tau) of the transform on cached frames: the train / SYN-VAL loss of a setting."""
    bases = {c: w.Basis(p, env.level(c).m1, env.device) for c, p in level_pcas(env).items()}
    Wt, bt = (torch.from_numpy(np.asarray(a, np.float32)).to(env.device) for a in (W, b))
    out = []
    with torch.inference_mode():
        for i in sorted(frames, key=lambda i: (raw.index.cell_m.iloc[i], i)):
            r = raw.index.iloc[int(i)]
            tok, valid = raw.frame(int(i))
            bs = bases[float(r.cell_m)]
            t, v = torch.from_numpy(tok).to(env.device), torch.from_numpy(valid).to(env.device)
            q = w.pipeline_t(t, v, Wt, bt, bs.mean, bs.comp, bs.sigma, bs.eps)
            sc, ok = score_map(env, raw, int(i), q, v)
            s, okm, y, x = sc[0], ok[0], int(r.y), int(r.x)
            if not bool(okm[y, x]):
                continue
            near = torch.zeros_like(okm)
            near[max(0, y - 1):y + 2, max(0, x - 1):x + 2] = True
            use = okm & ~near
            use[y, x] = True
            out.append(float(torch.logsumexp(s[use] / tau, 0) - s[y, x] / tau))
    return float(np.mean(out)) if out else float("nan")
