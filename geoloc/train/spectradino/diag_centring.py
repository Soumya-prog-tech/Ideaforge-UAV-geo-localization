"""T0 diagnostic for SpectraDINO-T: does the student copy the shared part of DINOv2's tokens?

    uv run python -m geoloc.train.spectradino.diag_centring --part all --out outputs/diagnostics/t0_centring

Hypothesis. DINOv2 patch tokens of one image share a large common component (the image mean). The
v1 training loss (1 - cos on raw tokens, plus InfoNCE) can be satisfied by copying that component;
the pipeline then centres the query (coarse.query.center: self) and throws it away, so what is left
is only the place-specific part, which the student may have learned less well than the baseline.
Nothing is trained here, nothing in the map stores or the pipeline is written or changed.

Tokens are L2-normalised first (as in the loss and in the pipeline), then "centred" means: subtract
the image's own mean token and take the cosine (the cosine renormalises). Medians and IQR over images.

Part 1, IR-500K pairs (pixel-aligned IR / RGB, same file names), preprocessed like the training
validation (geoloc/train/spectradino/data.py, PairDataset(train=False): a centred 14-multiple crop,
no augmentation). Teacher = frozen DINOv2 on the RGB. Encoders on the IR image:
  baseline  DINOv2 on the grey IR replicated to 3 channels (the student at step 0)
  student   the merged SpectraDINO-T file, grey in [0, 1] as in training
Per image and encoder (all valid patches, same grid positions):
  truth_*      mean_i cos(s_i, t_i)
  rand_same_*  s_i against a random other patch t_j (j != i) of the same image. Exact expectation:
               the mean over the whole n x n similarity matrix without its diagonal, no sampling
  rand_diff_*  s_i against a random patch of another image (the --partners images processed just
               before; the order is a seeded shuffle), also the exact mean over that image's patches
  gap_*        truth - random, same / diff
  with the suffixes  raw     both sides as they are
                     cen     both sides centred (the hypothesis test)
                     cens    only the student centred (what the pipeline does: the map is not)
  shared_share  ||mean||^2 / mean_i ||x_i||^2 of the tokens as the encoder returns them
  shared_share_unit  the same on the unit-length tokens
  eff_dim       participation ratio (sum ev)^2 / sum ev^2 of the covariance of the centred unit tokens
The training / validation split is rebuilt from the checkpoint's own config (val_frac, seed) with the
hash rule of data.py; whether a diag pair was in the 70k pairs actually trained on can not be known here.

Part 2, Thermal-UAV frames of a benchmark set, encoded exactly as the pipeline's step 3 does it
(Replay: same decode, canvases, fill, rotations, encoder, map PCA, self-centring, M1). Stages of the
query cells:
  raw384    unit tokens, no PCA, no centring        (map side: the 384-d store, features.projection none)
  cen384    the same, self-centred
  pipe      PCA -> L2 -> self-centred                (map side: the stored PCA features)
  pipe_m1   pipe, then coarse.query.stats m1
Score of a placement = the pipeline's: masked mean cosine, max over the allowed rotations (a rotation is
allowed when the cells valid in both reach window.min_map_overlap of the query's valid cells). So
truth (at the ground-truth placement) is the benchmark's gt_truth_score, rand_place the mean score of
--n-random random allowed placements (heat_mean's analogue), rand_cell the cosine of a query cell with a
random valid map cell = q . mean(map) (exact), gap_* = truth - random. The 384-d stages exist only for
frames whose cell size (8, 16 m) has a 384-d store. Sanity check: `pipe` against gt_truth_score of the
finished runs (feat_cos_truth_med).
"""

import argparse
import hashlib
import json
import time
import zlib
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml

from geoloc.coarse.query import (MASKED_FILLS, canvas_cells, center_cells, fill_empty, footprint_size_m,
                                 normalise_rotations, query_cell_valid, rotation_offsets)
from geoloc.coarse.stats import StatsTransform, _key, apply_query_stats, compute_map_stats, stats_path
from geoloc.geometry.crs import latlon_to_utm, utm_to_pixel
from geoloc.train.spectradino import data as D

EPS = 1e-12
STAGES = ("raw384", "cen384", "pipe", "pipe_m1")
SPACE = {"raw384": "384", "cen384": "384", "pipe": "128", "pipe_m1": "128"}
MIN_DIST_CELLS = 5            # random placements keep this far (cells) from the truth
SANITY_TOL = 0.005            # |median(pipe truth) - run's median gt_truth_score| above this is reported as a mismatch
NAN = float("nan")


# ---- token statistics (numpy arrays or torch tensors, rows = tokens) ---------------------------

def shared_share(x) -> float:
    """||mean||^2 / mean_i ||x_i||^2: the share of the tokens' energy that lies in their common mean."""
    x = torch.as_tensor(x).float()
    return float(x.mean(0).pow(2).sum() / x.pow(2).sum(1).mean().clamp_min(EPS))


def eff_dim(x) -> float:
    """Participation ratio of the covariance eigenvalues (how many directions carry the variance)."""
    x = torch.as_tensor(x).detach().cpu().double()
    if len(x) < 2:
        return NAN
    ev = torch.linalg.eigvalsh(torch.cov(x.T)).clamp_min(0)
    return float(ev.sum() ** 2 / ev.pow(2).sum().clamp_min(EPS))


def token_stats(x) -> dict:
    """shared_share, shared_share_unit, eff_dim of one image's tokens x (n, D)."""
    x = torch.as_tensor(x).float()
    u = F.normalize(x, dim=-1)
    return {"shared_share": shared_share(x), "shared_share_unit": shared_share(u),
            "eff_dim": eff_dim(u - u.mean(0))}


def _cos(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return F.normalize(a, dim=-1) @ F.normalize(b, dim=-1).T


def cosine_stats(s, t, partners=()) -> dict:
    """truth / random cosines of one image (module doc). s, t (n, D): encoder and teacher tokens at the
    same n valid patches; partners: teacher tokens (m, D) of other images."""
    s, t = F.normalize(torch.as_tensor(s).float(), dim=-1), F.normalize(torch.as_tensor(t).float(), dim=-1)
    sc, tc = s - s.mean(0), t - t.mean(0)
    n = len(s)
    parts = [F.normalize(torch.as_tensor(p).float().to(s.device), dim=-1) for p in partners]
    variants = {"raw": (s, t, lambda p: p), "cen": (sc, tc, lambda p: p - p.mean(0)), "cens": (sc, t, lambda p: p)}
    out = {}
    for tag, (a, b, prep) in variants.items():
        m = _cos(a, b)
        truth = float(m.diagonal().mean())
        same = float((m.sum() - m.diagonal().sum()) / (n * (n - 1))) if n > 1 else NAN
        diff = [float(_cos(a, prep(p)).mean()) for p in parts]
        diff = float(np.mean(diff)) if diff else NAN
        out.update({f"truth_{tag}": truth, f"rand_same_{tag}": same, f"rand_diff_{tag}": diff,
                    f"gap_same_{tag}": truth - same, f"gap_diff_{tag}": truth - diff})
    return out


def summarise(df: pd.DataFrame, cols) -> dict:
    """{column: {median, q25, q75, n}} over the finite values of each column."""
    out = {}
    for c in cols:
        v = df[c].to_numpy(float)
        v = v[np.isfinite(v)]
        out[c] = ({"median": float(np.median(v)), "q25": float(np.percentile(v, 25)),
                   "q75": float(np.percentile(v, 75)), "n": int(len(v))} if len(v) else
                  {"median": NAN, "q25": NAN, "q75": NAN, "n": 0})
    return out


def paired_delta(df: pd.DataFrame, a: str, b: str) -> dict:
    """Median of the per-image difference a - b (same images)."""
    d = (df[a] - df[b]).to_numpy(float)
    d = d[np.isfinite(d)]
    return {"median": float(np.median(d)) if len(d) else NAN, "n": int(len(d))}


def file_sha(path, n: int = 16) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:n]


# ---- part 1: IR-500K pairs ---------------------------------------------------------------------

P1_METRICS = [f"{k}_{v}" for k in ("truth", "rand_same", "rand_diff", "gap_same", "gap_diff")
              for v in ("raw", "cen", "cens")] + ["shared_share", "shared_share_unit", "eff_dim"]


def split_of(stems, val_frac: float, seed: int) -> list:
    """'train' / 'val' per stem by the training's hash rule (data.is_val)."""
    return ["val" if D.is_val(s, val_frac, seed) else "train" for s in stems]


def part1_image(t, ir_tokens: dict, partners) -> dict:
    """The flat metric dict of one image: ir_tokens {'baseline': (n, D), 'student': (n, D)}, t the teacher
    tokens (n, D), partners a list of other images' teacher tokens."""
    row = {f"teacher.{k}": v for k, v in token_stats(t).items()}
    for enc, s in ir_tokens.items():
        row.update({f"{enc}.{k}": v for k, v in {**cosine_stats(s, t, partners), **token_stats(s)}.items()})
    return row


def run_part1(a, ckpt: Path, log) -> dict:
    from geoloc.train.spectradino.encoder import SpectraDinoEncoder
    from geoloc.train.spectradino.model import Teacher, teacher_weights_sha256

    dev = a.device
    blob = torch.load(ckpt, map_location="cpu", weights_only=False)
    meta, mcfg = blob["meta"], blob["model"]
    tcfg = meta.get("config", {})
    val_frac, seed = float(tcfg.get("data", {}).get("val_frac", 0.03)), int(tcfg.get("seed", 0))
    dc = yaml.safe_load(Path(a.train_cfg).read_text())["data"]
    dc = {**dc, "teacher_context": "crop"}           # validation always compares the same crop
    if meta.get("teacher_map_kind", "rgb") != "rgb":
        raise ValueError(f"the checkpoint was trained against a {meta['teacher_map_kind']} teacher, not rgb")
    index = D.build_index(a.pairs)
    index["split"] = split_of(index["stem"], val_frac, seed)
    if a.limit and a.limit < len(index):
        index = index.iloc[np.unique(np.linspace(0, len(index) - 1, a.limit).round().astype(int))].reset_index(drop=True)
    log(f"[part1] {len(index)} pairs ({(index.split == 'val').sum()} in the validation split) "
        f"from {a.pairs}; crop {a.crop}; student step {meta.get('step')}")
    ds = D.PairDataset(index, a.pairs, dc, train=False)
    teacher = Teacher(mcfg, dev)
    student = SpectraDinoEncoder(ckpt, dev)
    t_match = teacher_weights_sha256(mcfg) == meta.get("teacher_weights_sha256")
    order = np.random.default_rng(a.seed).permutation(len(index))
    keys = [(int(i), *D.fit_crop(int(index.w[i]), int(index.h[i]), a.crop)) for i in order]
    loader = torch.utils.data.DataLoader(ds, batch_size=None, sampler=keys, num_workers=a.workers,
                                         worker_init_fn=D.worker_init)
    pool, rows, t0 = deque(maxlen=a.partners), [], time.time()
    with torch.inference_mode():
        for k, item in enumerate(loader):
            i = keys[k][0]
            pv = item["patch_valid"].to(dev)
            if int(pv.sum()) < 2:
                continue
            rgb = item["rgb"][None].to(dev).float() / 255.0
            ir = item["ir"][None].to(dev)
            t = teacher(rgb)["patches"][0][pv]
            base = teacher((ir.float() / 255.0).expand(-1, 3, -1, -1))["patches"][0][pv]
            tiles = ir[0, 0].cpu().numpy()[None, :, :, None].repeat(3, axis=-1)
            stu = torch.from_numpy(student(tiles))[0].to(dev)[pv]
            row = {"stem": index.stem[i], "source": index.source[i], "split": index.split[i],
                   "n_patches": int(pv.sum()), **part1_image(t, {"baseline": base, "student": stu}, list(pool))}
            rows.append(row)
            pool.append(F.normalize(t.float(), dim=-1))
            if (k + 1) % 200 == 0:
                log(f"[part1] {k + 1}/{len(keys)}  {(time.time() - t0) / (k + 1):.3f} s/pair")
    df = pd.DataFrame(rows)
    cols = [f"{e}.{m}" for e in ("baseline", "student") for m in P1_METRICS] + \
           [f"teacher.{m}" for m in ("shared_share", "shared_share_unit", "eff_dim")]
    aerial = df.source.isin(D.AERIAL)       # the nadir views, the ones the task is about
    groups = {"all": df, "train": df[df.split == "train"], "val": df[df.split == "val"],
              "aerial": df[aerial], "aerial_train": df[aerial & (df.split == "train")],
              "aerial_val": df[aerial & (df.split == "val")]}
    res = {"n_pairs": int(len(df)), "seconds": time.time() - t0, "crop": a.crop, "partners": a.partners,
           "split_rule": f"md5('{seed}:'+stem) / 2^32 < {val_frac} (data.is_val, from the checkpoint's config)",
           "student_step": meta.get("step"), "teacher_weights_match_training": bool(t_match),
           "by_source": {str(s): int(n) for s, n in df.source.value_counts().items()}, "groups": {}}
    for g, sub in groups.items():
        entry = {"n": int(len(sub)), "stats": summarise(sub, cols), "delta_student_minus_baseline": {}}
        if len(sub):
            for m in P1_METRICS:
                entry["delta_student_minus_baseline"][m] = paired_delta(sub, f"student.{m}", f"baseline.{m}")
        res["groups"][g] = entry
    df.to_csv(f"{a.out}_part1_images.csv", index=False)
    return res


# ---- part 2: Thermal-UAV frames through the pipeline's encode path -------------------------------

def unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), EPS)


def stage_queries(tokens: np.ndarray, valid: np.ndarray, pca, m1) -> dict:
    """The query cells of every stage from the encoder's tokens (R, n, n, 384) and the cell validity
    (R, n, n). Same operations, in the same order, as geoloc.coarse.query.encode_canvases (a test checks
    pipe / pipe_m1 against it). m1: StatsTransform or None."""
    v = np.asarray(valid, bool)
    raw = unit(np.asarray(tokens, np.float32))
    raw[~v] = 0.0
    f = unit(np.asarray(pca.project(tokens), np.float32))
    f[~v] = 0.0
    pipe = center_cells(f, v)
    out = {"raw384": raw, "cen384": center_cells(raw, v), "pipe": pipe}
    if m1 is not None:
        out["pipe_m1"] = apply_query_stats(pipe, v, m1)
    return out


def window_at(feats, valid, y: int, x: int, n: int):
    """(n, n, D) float32 features and (n, n) validity of the n x n cells with top-left (y, x), zero /
    invalid where the block leaves the grid (as read_window pads)."""
    rows, cols = valid.shape
    m = np.zeros((n, n, feats.shape[2]), np.float32)
    mv = np.zeros((n, n), bool)
    a0, a1, b0, b1 = max(y, 0), min(y + n, rows), max(x, 0), min(x + n, cols)
    if a1 > a0 and b1 > b0:
        m[a0 - y:a1 - y, b0 - x:b1 - x] = feats[a0:a1, b0:b1]
        mv[a0 - y:a1 - y, b0 - x:b1 - x] = valid[a0:a1, b0:b1]
    return m, mv


def allowed_rotations(qv: np.ndarray, mv: np.ndarray, min_overlap: float) -> np.ndarray:
    """(R,) bool: cells valid in both reach min_overlap x the query's valid cells (coarse.window.allowed_mask)."""
    cnt = (qv & mv[None]).sum(axis=(1, 2))
    return cnt >= np.maximum(min_overlap * qv.sum(axis=(1, 2)), 1.0) - 1e-6


def placement_score(q: np.ndarray, qv: np.ndarray, m: np.ndarray, mv: np.ndarray, min_overlap: float):
    """(score, rotation index) of one placement: masked mean cosine, best allowed rotation; (nan, -1)
    when no rotation is allowed. q (R, n, n, D), qv (R, n, n), m (n, n, D), mv (n, n)."""
    both = qv & mv[None]
    cnt = both.sum(axis=(1, 2))
    s = np.where(both, np.einsum("rijd,ijd->rij", q, m, optimize=True), 0.0).sum(axis=(1, 2)) / np.maximum(cnt, 1)
    ok = allowed_rotations(qv, mv, min_overlap)
    if not ok.any():
        return NAN, -1
    s = np.where(ok, s, -np.inf)
    r = int(np.argmax(s))
    return float(s[r]), r


def map_mean(grid, chunk_rows: int = 128) -> np.ndarray:
    """Mean of the valid map cells (D,), in row bands (a memmap is never loaded whole)."""
    s, n = np.zeros(grid.features.shape[2]), 0
    for a in range(0, grid.valid.shape[0], chunk_rows):
        v = np.asarray(grid.valid[a:a + chunk_rows], bool)
        if v.any():
            s += np.asarray(grid.features[a:a + chunk_rows], np.float64)[v].sum(axis=0)
            n += int(v.sum())
    return s / max(n, 1)


def m1_transform(grid, qcfg: dict):
    """The M1 transform of a grid from its existing statistics file; never writes one (if the file is
    missing or stale the statistics are computed in memory)."""
    q = {**qcfg, "stats": "m1", "center": "self"}
    p = stats_path(grid)
    if p is not None and p.exists():
        z = np.load(p)
        if str(z["key"]) == _key(grid):
            from geoloc.coarse.stats import MapStats
            return StatsTransform(q, MapStats(z["mu"], z["sigma"], z["cov"], int(z["n_cells"]), str(p)))
    return StatsTransform(q, compute_map_stats(grid.features, grid.valid))


class Part2:
    """Both encoders on the same frames, sharing the geometry, the canvases and the placements."""

    def __init__(self, cfg_dino: dict, cfg_student: dict, root: Path, n_random: int, seed: int, device: str):
        from geoloc.eval.benchmark import deep_merge
        from geoloc.eval.coarse_replay import Replay
        from geoloc.pipeline import Pipeline

        self.rp = {"dino": Replay(cfg_dino, root, device), "student": Replay(cfg_student, root, device)}
        self.cfg, self.n_random, self.seed = cfg_student, n_random, seed
        self.cfg_nopca = deep_merge(cfg_student, {"features": {"projection": "none"}})
        self.probe = Pipeline(cfg_student, {}, None, self.rp["student"].encoder, None)
        self._g384, self._mu, self._m1 = {}, {}, {}

    def grid384(self, map_name: str, cell: float):
        """The 384-d (projection none) level or None when that store has no such level."""
        from geoloc.offline.features import load_feature_level, store_for
        key = (map_name, cell)
        if key not in self._g384:
            rp = self.rp["student"]
            try:
                self._g384[key] = load_feature_level(rp._abs(store_for(self.cfg_nopca, map_name)), cell)
            except (KeyError, FileNotFoundError):
                self._g384[key] = None
        return self._g384[key]

    def mean_of(self, tag, grid):
        if tag not in self._mu:
            self._mu[tag] = map_mean(grid)
        return self._mu[tag]

    def m1_of(self, tag, grid):
        if tag not in self._m1:
            self._m1[tag] = m1_transform(grid, self.cfg["coarse"]["query"])
        return self._m1[tag]

    def frame(self, name: str) -> dict | None:
        """The flat metric dict of one frame, or None when the truth placement is not allowed."""
        from geoloc.eval import datasets as ds
        rs = self.rp["student"]
        ccfg, qcfg = self.cfg["coarse"], self.cfg["coarse"]["query"]
        if qcfg["fill"] in MASKED_FILLS:
            raise ValueError("this diagnostic supports pixel fills only (coarse.query.fill)")
        row, cam = rs.meta.loc[name], rs.cams[rs.meta.loc[name]["camera_id"]]
        cell = self.probe.cell_for(row, cam)
        mname = ds.map_name(self.cfg, row)
        grid, g384 = rs.grid(mname, cell), self.grid384(mname, cell)
        img = self.probe.decode(rs._abs(ds.image_path(self.cfg, row)), row, cam, cell)
        pr = rs.priors.loc[name]
        prior_en = tuple(float(v) for v in latlon_to_utm(float(pr.prior_lat), float(pr.prior_lon), epsg=grid.epsg)[:2])
        te, tn, _ = latlon_to_utm(float(row["lat"]), float(row["lon"]), epsg=grid.epsg)
        p = self.rp["student"].encoder.patch_px
        n = canvas_cells(footprint_size_m(row, cam, grid.epsg, prior_en)[2], cell)
        canv, vpx = normalise_rotations(img, row, cam, cell / p, grid.epsg, rotation_offsets(ccfg["rotation"]),
                                        n * p, prior_en)
        filled = np.stack([fill_empty(c, v, qcfg["fill"]) for c, v in zip(canv, vpx)])
        valid = np.stack([query_cell_valid(v, p, qcfg["min_valid_frac"], qcfg.get("erode_cells", 0)) for v in vpx])
        m1 = self.m1_of((mname, cell), grid)
        Q = {enc: stage_queries(self.rp[enc].encoder(filled), valid, grid.pca, m1) for enc in self.rp}
        spaces = {"128": grid} | ({"384": g384} if g384 is not None else {})
        mu = {sp: self.mean_of((mname, cell, sp), g) for sp, g in spaces.items()}
        minov = float(ccfg["window"]["min_map_overlap"])
        # placements: the truth (as Replay.frame rounds it) and random allowed ones away from it
        col, rw = utm_to_pixel(te, tn, grid.transform)
        ty, tx = int(round(float(rw) - n / 2)), int(round(float(col) - n / 2))
        mt = {sp: window_at(g.features, g.valid, ty, tx, n) for sp, g in spaces.items()}
        if not allowed_rotations(valid, mt["128"][1], minov).any():
            return None
        rng = np.random.default_rng((self.seed + zlib.crc32(name.encode())) % 2 ** 32)
        rows_, cols_ = grid.valid.shape
        cand = np.stack([rng.integers(-(n // 2), rows_ - n // 2 + 1, 12 * self.n_random),
                         rng.integers(-(n // 2), cols_ - n // 2 + 1, 12 * self.n_random)], axis=1)
        cand = cand[np.hypot(cand[:, 0] - ty, cand[:, 1] - tx) >= MIN_DIST_CELLS]
        rand = {(enc, st): [] for enc in Q for st in Q[enc]}
        got = 0
        for y, x in cand:
            if got >= self.n_random:
                break
            mr = {sp: window_at(g.features, g.valid, int(y), int(x), n) for sp, g in spaces.items()}
            if not allowed_rotations(valid, mr["128"][1], minov).any():
                continue
            got += 1
            for enc in Q:
                for st, q in Q[enc].items():
                    if SPACE[st] in mr:
                        rand[(enc, st)].append(placement_score(q, valid, *mr[SPACE[st]], minov)[0])
        out = {"name": name, "cell_m": float(cell), "n_cells": int(n), "has_384": g384 is not None,
               "n_random": got}
        for enc in Q:
            for st, q in Q[enc].items():
                sp = SPACE[st]
                if sp not in mt:
                    continue
                truth, r = placement_score(q, valid, *mt[sp], minov)
                if r < 0:
                    continue
                cells = q[r][valid[r]]
                rp_ = float(np.nanmean(rand[(enc, st)])) if rand[(enc, st)] else NAN
                rc = float((cells @ mu[sp]).mean())
                out.update({f"{enc}.{st}.truth": truth, f"{enc}.{st}.rand_place": rp_,
                            f"{enc}.{st}.gap_place": truth - rp_, f"{enc}.{st}.rand_cell": rc,
                            f"{enc}.{st}.gap_cell": truth - rc, f"{enc}.{st}.q_shared": shared_share(cells),
                            f"{enc}.{st}.q_eff_dim": eff_dim(cells)})
        for sp, (m, mv) in mt.items():
            cells = m[mv]
            if len(cells):
                out.update({f"map{sp}.shared_under_truth": shared_share(cells), f"map{sp}.eff_dim_under_truth": eff_dim(cells),
                            f"map{sp}.shared_global": float(np.sum(mu[sp] ** 2))})
        return out


P2_METRICS = ("truth", "rand_place", "gap_place", "rand_cell", "gap_cell", "q_shared", "q_eff_dim")


def sanity_check(df: pd.DataFrame, enc: str, stage: str, run_dir) -> dict:
    """Our `stage` truth cosine against gt_truth_score of a finished run, frame by frame and as medians."""
    ref = pd.read_parquet(Path(run_dir) / "per_image.parquet").set_index("name").gt_truth_score
    mine = df.set_index("name")[f"{enc}.{stage}.truth"]
    j = pd.concat([mine, ref], axis=1, join="inner", keys=["mine", "run"]).dropna()
    d = (j["mine"] - j["run"]).abs()
    run_med = float(ref.dropna().median())
    return {"run": str(run_dir), "n_common": int(len(j)), "mine_median": float(j["mine"].median()) if len(j) else NAN,
            "run_median_same_frames": float(j["run"].median()) if len(j) else NAN,
            "run_feat_cos_truth_med": run_med,
            "median_abs_diff": float(d.median()) if len(d) else NAN, "max_abs_diff": float(d.max()) if len(d) else NAN,
            "within_tol": float((d <= SANITY_TOL).mean()) if len(d) else NAN,
            "ok": bool(len(j) and abs(j["mine"].median() - j["run"].median()) <= SANITY_TOL)}


def run_part2(a, log) -> dict:
    from geoloc.eval import datasets as ds
    from geoloc.eval.benchmark import select_set
    from geoloc.eval.coarse_replay import load_run

    runs = {"dino": load_run(a.dino_run), "student": load_run(a.student_run)}
    p2 = Part2(runs["dino"].cfg, runs["student"].cfg, Path("."), a.n_random, a.seed, a.device)
    rs = p2.rp["student"]
    sets = ds.sets(rs.cfg)
    rows = select_set(rs.meta.reset_index(drop=True), rs.cfg, a.set, sets[a.set], ds.extra_flags(rs.cfg))
    names = list(rows["filename"])
    if a.limit_frames and a.limit_frames < len(names):
        names = [names[i] for i in np.unique(np.linspace(0, len(names) - 1, a.limit_frames).round().astype(int))]
    log(f"[part2] {len(names)} frames of {a.set}; student {runs['student'].dir}; dino {runs['dino'].dir}")
    out, skipped, t0 = [], 0, time.time()
    for k, nm in enumerate(names):
        r = p2.frame(nm)
        if r is None:
            skipped += 1
        else:
            out.append(r)
        if (k + 1) % 50 == 0:
            log(f"[part2] {k + 1}/{len(names)}  {(time.time() - t0) / (k + 1):.2f} s/frame")
    df = pd.DataFrame(out)
    df.to_csv(f"{a.out}_part2_frames.csv", index=False)
    cols = [f"{e}.{s}.{m}" for e in ("dino", "student") for s in STAGES for m in P2_METRICS] + \
           [c for c in df.columns if c.startswith("map")]
    cols = [c for c in cols if c in df]
    quick = None
    if a.quick_run:
        quick = set(pd.read_parquet(Path(a.quick_run) / "per_image.parquet").name)
    groups = {"all": df, "common (frames with a 384-d map)": df[df.has_384]}
    if quick:
        groups["thermal_quick frames"] = df[df.name.isin(quick)]
    res = {"set": a.set, "frames_requested": len(names), "frames_scored": int(len(df)), "skipped_truth_not_allowed": skipped,
           "seconds": time.time() - t0, "n_random": a.n_random, "dino_run": str(a.dino_run), "student_run": str(a.student_run),
           "cell_sizes": {str(c): int(n) for c, n in df.cell_m.value_counts().items()} if len(df) else {},
           "groups": {g: {"n": int(len(s)), "stats": summarise(s, cols)} for g, s in groups.items()}, "sanity": {}}
    for label, enc, stage, run in (("dinov2 pipe vs " + Path(a.dino_run).parent.name, "dino", "pipe", a.dino_run),
                                   ("student pipe vs " + Path(a.student_run).parent.name, "student", "pipe", a.student_run),
                                   ("student pipe_m1 vs " + Path(a.m1_run).parent.name if a.m1_run else None, "student", "pipe_m1", a.m1_run)):
        if label and run and f"{enc}.{stage}.truth" in df:
            res["sanity"][label] = sanity_check(df, enc, stage, run)
    return res


# ---- report ------------------------------------------------------------------------------------

def jsonable(x):
    """NaN / inf -> None, numpy scalars -> python (so the JSON is strict)."""
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    return x


def f4(x, spec: str = ".4f") -> str:
    """A number for a table; '-' for a missing one (NaN is stored as null in the JSON)."""
    return "-" if x is None or not np.isfinite(x) else format(x, spec)


def fmt_iqr(s: dict, nd: int = 3) -> str:
    if not s or s.get("n", 0) == 0 or s["median"] is None or not np.isfinite(s["median"]):
        return "-"
    return f"{s['median']:.{nd}f} [{s['q25']:.{nd}f}, {s['q75']:.{nd}f}]"


P1_ROWS = [("truth_raw", "truth cos, raw"), ("truth_cen", "truth cos, both centred"), ("truth_cens", "truth cos, student centred only"),
           ("rand_same_raw", "random patch same image, raw"), ("rand_same_cen", "random patch same image, both centred"),
           ("rand_diff_raw", "random patch other image, raw"), ("rand_diff_cen", "random patch other image, both centred"),
           ("gap_same_raw", "GAP same image, raw"), ("gap_same_cen", "GAP same image, both centred"),
           ("gap_same_cens", "GAP same image, student centred only"),
           ("gap_diff_raw", "GAP other image, raw"), ("gap_diff_cen", "GAP other image, both centred"),
           ("gap_diff_cens", "GAP other image, student centred only"),
           ("shared_share", "shared share (raw tokens)"), ("shared_share_unit", "shared share (unit tokens)"),
           ("eff_dim", "effective dim of centred tokens")]


def md_part1(r: dict) -> str:
    L = ["## Part 1: IR-500K pairs (student vs DINOv2-on-grey, teacher = DINOv2 on RGB)", "",
         f"{r['n_pairs']} pairs, crop {r['crop']} px, student step {r['student_step']}, "
         f"{r['partners']} partner image(s) for the other-image control, {r['seconds']:.0f} s. "
         f"Teacher weights equal the training's: {r['teacher_weights_match_training']}. "
         f"Split rule: {r['split_rule']}. Sources: {r['by_source']}.", "",
         "Median [IQR] over images. `s - b` = median of the per-image difference student - baseline. Source `other` = "
         "stems that do not start with a training source name (kaist..., M...). With both sides centred the random "
         "same-image cosine is about 0 by construction (the centred tokens sum to zero), so there the gap is the truth cosine.", ""]
    for g, title in (("all", "all pairs"), ("train", "in the training split"), ("val", "in the validation split"),
                     ("aerial", "aerial sources only (visdrone, DUTUAV, AVIID)"),
                     ("aerial_train", "aerial, in the training split"), ("aerial_val", "aerial, in the validation split")):
        e = r["groups"].get(g)
        if e is None:
            continue
        L += [f"### {title} (n = {e['n']})", ""]
        if e["n"] == 0:
            L += ["_no pairs_", ""]
            continue
        L += ["| metric | baseline (DINOv2 on IR) | student | s - b | teacher (RGB) |", "|---|---|---|---|---|"]
        for key, label in P1_ROWS:
            st = e["stats"]
            d = e["delta_student_minus_baseline"].get(key)
            dd = f"{d['median']:+.3f}" if d and d["median"] is not None else "-"
            L.append(f"| {label} | {fmt_iqr(st.get('baseline.' + key))} | {fmt_iqr(st.get('student.' + key))} | {dd} | "
                     f"{fmt_iqr(st.get('teacher.' + key))} |")
        L.append("")
    return "\n".join(L)


STAGE_LABEL = {"raw384": "raw 384-d", "cen384": "centred 384-d", "pipe": "pipeline (PCA+L2+centred)", "pipe_m1": "pipeline + m1"}


def md_part2(r: dict) -> str:
    L = ["## Part 2: Thermal-UAV frames, pipeline encode path", "",
         f"Set {r['set']}: {r['frames_scored']} frames scored of {r['frames_requested']} "
         f"({r['skipped_truth_not_allowed']} skipped: truth placement not allowed), {r['n_random']} random placements per frame, "
         f"{r['seconds']:.0f} s. Cell sizes (m): {r['cell_sizes']}. dinov2 = {r['dino_run']}, student = {r['student_run']}.", "",
         "Median [IQR] over frames. truth = score at the ground-truth placement (best allowed rotation); rand place = mean "
         "score of random allowed placements; rand cell = query cell vs a random valid map cell (q . mean map); gap = truth - random.", ""]
    for g, e in r["groups"].items():
        L += [f"### {g} (n = {e['n']})", "",
              "| encoder | stage | truth | rand place | gap place | rand cell | gap cell | query shared share | query eff dim |",
              "|---|---|---|---|---|---|---|---|---|"]
        for enc, en in (("dino", "DINOv2"), ("student", "SpectraDINO-T")):
            for st in STAGES:
                s = e["stats"]
                if f"{enc}.{st}.truth" not in s:
                    continue
                L.append(f"| {en} | {STAGE_LABEL[st]} | " + " | ".join(fmt_iqr(s[f"{enc}.{st}.{m}"]) for m in P2_METRICS) + " |")
        mp = [(sp, e["stats"].get(f"map{sp}.shared_under_truth"), e["stats"].get(f"map{sp}.eff_dim_under_truth"),
               e["stats"].get(f"map{sp}.shared_global")) for sp in ("384", "128")]
        L += ["", "Map side (cells under the truth placement; global = ||mean of all valid map cells||^2):", "",
              "| map space | shared share under truth | eff dim under truth | global shared share |", "|---|---|---|---|"]
        L += [f"| {sp}-d | {fmt_iqr(a)} | {fmt_iqr(b)} | {fmt_iqr(c)} |" for sp, a, b, c in mp if a]
        L.append("")
    L += ["### Sanity check against the finished runs (`gt_truth_score`, the source of feat_cos_truth_med)", "",
          "| check | frames in common | ours (median) | run (median, same frames) | run feat_cos_truth_med | median abs diff | max abs diff | within 0.005 | ok |",
          "|---|---|---|---|---|---|---|---|---|"]
    for label, s in r["sanity"].items():
        L.append(f"| {label} | {s['n_common']} | {f4(s['mine_median'])} | {f4(s['run_median_same_frames'])} | "
                 f"{f4(s['run_feat_cos_truth_med'])} | {f4(s['median_abs_diff'])} | {f4(s['max_abs_diff'])} | "
                 f"{f4(s['within_tol'], '.0%')} | {'yes' if s['ok'] else 'NO: MISMATCH'} |")
    L.append("")
    return "\n".join(L)


def write_report(res: dict, out: Path) -> None:
    head = ["# T0: is the student's gain a copy of the shared component?", "",
            f"Checkpoint `{res['checkpoint']['path']}` (sha256 {res['checkpoint']['sha256']}, step {res['checkpoint']['step']}). "
            "Generated by `geoloc/train/spectradino/diag_centring.py`; nothing trained, no store or pipeline code changed.", ""]
    body = [md_part1(res["part1"]) if "part1" in res else "", md_part2(res["part2"]) if "part2" in res else ""]
    Path(f"{out}.md").write_text("\n".join(head + body), encoding="utf-8")
    Path(f"{out}.json").write_text(json.dumps(jsonable(res), indent=1, allow_nan=False), encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=("1", "2", "all"), default="all")
    ap.add_argument("--out", default="outputs/diagnostics/t0_centring", help="stem of the .md / .json (and the per-item CSVs)")
    ap.add_argument("--ckpt", default=None, help="default: coarse.encoder.query_ckpt of --student-run (what EXP-046 used)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    g1 = ap.add_argument_group("part 1")
    g1.add_argument("--pairs", default="data/ir500k_diag", help="folder with ir/ and rgb/ (same file names)")
    g1.add_argument("--train-cfg", default="configs/spectradino_t.yaml", help="for its data: block (augmentation off, validation path)")
    g1.add_argument("--crop", type=int, default=336, help="student / teacher crop, a multiple of 14")
    g1.add_argument("--partners", type=int, default=2, help="other images used for the other-image control")
    g1.add_argument("--limit", type=int, default=None, help="use this many pairs, evenly spaced (smoke test)")
    g1.add_argument("--workers", type=int, default=4)
    g2 = ap.add_argument_group("part 2")
    g2.add_argument("--set", default="thermal_dev_every3")
    g2.add_argument("--dino-run", default="outputs/benchmark/EXP-006+fft/thermal_quick", help="finished run: its config is the DINOv2 pipeline")
    g2.add_argument("--student-run", default="outputs/benchmark/EXP-046/thermal_quick", help="finished run: its config is the student pipeline")
    g2.add_argument("--m1-run", default="outputs/benchmark/EXP-046+stats=m1/thermal_quick", help="sanity reference of the pipe_m1 stage ('' to skip)")
    g2.add_argument("--quick-run", default="outputs/benchmark/EXP-046/thermal_quick", help="its frames form the 'thermal_quick frames' group ('' to skip)")
    g2.add_argument("--n-random", type=int, default=100)
    g2.add_argument("--limit-frames", type=int, default=None, help="use this many frames, evenly spaced (smoke test)")
    a = ap.parse_args(argv)

    def log(s):
        print(s, flush=True)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    from geoloc.eval.coarse_replay import load_run
    ckpt = Path(a.ckpt or load_run(a.student_run).cfg["coarse"]["encoder"]["query_ckpt"])
    blob = torch.load(ckpt, map_location="cpu", weights_only=False)
    res = json.loads(Path(f"{out}.json").read_text()) if Path(f"{out}.json").exists() else {}
    res["checkpoint"] = {"path": str(ckpt), "sha256": file_sha(ckpt), "step": blob["meta"].get("step")}
    del blob
    if a.part in ("1", "all"):
        res["part1"] = run_part1(a, ckpt, log)
    if a.part in ("2", "all"):
        res["part2"] = run_part2(a, log)
    write_report(res, out)
    log(f"wrote {out}.md  {out}.json")


if __name__ == "__main__":
    main()
