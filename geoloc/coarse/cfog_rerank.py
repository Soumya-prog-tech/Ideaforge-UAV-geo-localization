"""Coarse search, CFOG mode A (rerank): the top-K DINOv2 peaks re-scored with CFOG on the gray map (default off).

    coarse.cfog: {enabled: true, mode: rerank, k: 50, gsd_div: [4], shift_cells: 1, rot_neighbours: 1,
                  alpha: 0.5, n_orient: 9, sigma_px: 0.8, fuse_div: 4}
    res = rerank(res, q, gray_map, ccfg)        # CoarseResult with the peaks reordered; no-op when not enabled

Why. DINOv2 + W is trained on thermal-vs-RGB pairs; a panchromatic map (NIR in the band, vegetation bright) flips contrast
polarity for some scenes. CFOG (geoloc.coarse.cfog) is invariant to the sign of contrast, needs no training and works on the
gray map we already have. The DINOv2 search stays the proposer (K = 50 NMS peaks instead of nms.top_k = 10); CFOG re-scores each.

For every candidate (placement centre e, n; chosen rotation r):
  - query: the canvas of r and of its +-rot_neighbours rotations (the polarity-0 canvases: CFOG does not need the inverted
    ones), gray, area-resampled to g = cell_m / d metres per pixel (d in gsd_div), CFOG with its valid mask;
  - map: the gray map around (e, n), (n + 2 shift_cells) cells wide, read at g with area averaging, CFOG;
  - s_cfog(d) = the best masked mean dot product (geoloc.coarse.cfog.cfog_scores) over the rotations and the (2 shift_cells d + 1)^2
    shifts, i.e. the search is +-shift_cells cells around the DINOv2 placement.
Fused score = z_dino + alpha z_cfog(d = fuse_div), each z-scored over the frame's K candidates (a candidate CFOG could not score,
because the map under it is missing, gets z_cfog = 0). The first nms.top_k of the fused order replace res.peaks; a peak keeps its DINOv2
`score` (what the confidence features expect) and gains rank_dino, z_dino, z_cfog, fused and s_cfog_d<d>. Every candidate's
numbers are in res.cfog_pool (and per_image.cfog_pool as JSON, geoloc/coarse/cfog_rerank.pool_json) so alpha and the GSD can be
chosen offline, out of fold (scripts/cfog_cv.py). The heat map and the heat-based truth diagnostics (gt_peak_rank, gt_truth_z)
are the DINOv2 ones, unchanged.

Descriptor (coarse.rerank, default cfog): coarse.rerank.descriptor mind scores the same windows with the same search using MIND
(geoloc.coarse.mind; Heinrich et al. 2012) instead of CFOG, with coarse.rerank.mind {alpha (default 3.0), radius (1), sigma (1.0)}; the
fusion then uses the MIND alpha (coarse.cfog.alpha is CFOG's). Everything else (k, gsd_div, fuse_div, shift_cells, rot_neighbours) is shared. Both descriptors are computed batched (score_pool): each
map window is read once per divisor and shared by the descriptors, all K windows go through the descriptor in one pass, the query canvases
the pool needs in another, and the placement search of all candidates runs in batched FFTs on the device (pool_best_scores; the
per-candidate candidate_score / best_score are the reference it is tested against). The
names stay those of CFOG (s_cfog_d<d>, the gate signals cfog_top1_s / cfog_top1_fused / cfog_top1_rank_dino, timings cfog_s, the
per_image cfog / cfog_order columns); res.rerank_descriptor and the per_image column rerank_descriptor say which descriptor produced them.

Three-way fusion (coarse.rerank.descriptor cfog+mind): both descriptors score every pool candidate (same windows and search), and
    fused = z_dino + alpha_cfog z_cfog + alpha_mind z_mind      (each z over the frame's pool, a missing score -> z 0)
with alpha_cfog = coarse.cfog.alpha and alpha_mind = coarse.rerank.mind.alpha. Each pool row / peak keeps s_cfog_d<d> (CFOG), s_mind_d<d>
(MIND), z_cfog, z_mind and fused, so both alphas can be swept offline from one run (the pool does not depend on them). The gate signal
cfog_top1_s is the top candidate's MIND score here (as in mind mode, which the shipped gates were fitted on); cfog_top1_cfog_s is its CFOG score.

Scale and score (coarse.rerank.input_scale, coarse.rerank.score; the defaults keep the scores of rudra_v1):
  input_scale legacy | unit: the query gray reaches the descriptors as float 0-255 (legacy) or 0-1 (unit). The map is uint8, which cfog /
    mind_batch scale to 0-1, so only unit gives CFOG's eps (1e-4 on the squared norm) the same meaning on both sides; under legacy it is
    255^2 times weaker on the query and flat, noisy query pixels get full unit weight. MIND is a ratio and barely changes.
  cfog_score cos | zncc (absent = score): the score of CFOG alone, MIND keeps `score`.
  score cos | zncc: cos = the masked mean of <q, w> (the DINOv2 placement score); every CFOG / MIND channel is >= 0, so two unrelated pixels
    already score about 0.8-0.9 and that baseline depends on the terrain of the window. zncc = the zero-mean normalised cross-correlation
    over the overlap (one mean per channel, pool_best_scores), in [-1, 1], comparable across the pool's windows. Both descriptors use it.

Render match (coarse.rerank.render_match {enabled (false), min_agl_m (0), max_offnadir_deg (75)}; score_pool_render_match): at AGL >= min_agl_m
both descriptors compare the photo itself with the gray map drawn in the photo's view from each candidate (camera above the candidate's
centre, heading phi1 + its rotation, the frame's tilt; as geoloc.verify.render_match draws a candidate), instead of the top-down canvas
against a top-down window. The photo is resized so its nadir ground pixel is cell_m / d, turned in-plane for the neighbouring rotation
steps; the shift margin, half-overlap rule, score and fusion are the canvas path's. The signal cfog_render_match (1 / 0) says which path
scored the frame. After PR #56, which did this for MIND only.
"""

import dataclasses
import json
import time

import cv2
import numpy as np

from geoloc.coarse.cfog import cfog, cfog_scores

DEFAULTS = {"enabled": False, "mode": "rerank", "k": 50, "gsd_div": [4], "fuse_div": 4, "shift_cells": 1,
            "rot_neighbours": 1, "alpha": 0.5, "n_orient": 9, "sigma_px": 0.8}
MODES = ("rerank",)
DESCRIPTORS = ("cfog", "mind", "cfog+mind")
MIND_DEFAULTS = {"alpha": 3.0, "radius": 1, "sigma": 1.0}
INPUT_SCALES = ("legacy", "unit")      # coarse.rerank.input_scale: legacy = the query gray in 0-255 (the map in 0-1); unit = both in 0-1
SCORES = ("cos", "zncc")               # coarse.rerank.score: masked mean cosine | masked zero-mean normalised cross-correlation
RERANK_KEYS = ("descriptor", "mind", "input_scale", "score", "cfog_score", "render_match")
RM_DEFAULTS = {"enabled": False, "min_agl_m": 0.0, "max_offnadir_deg": 75.0}   # coarse.rerank.render_match (score_pool_render_match)
RERANK_FFT_BYTES = 256 << 20           # spectrum products of one chunk of candidates in pool_best_scores
ZNCC_MIN_VAR = 1e-6                    # zncc: skip a placement whose sqrt(var_q var_w) per overlap pixel is below this (a flat side)


def settings(ccfg: dict) -> dict:
    """coarse.cfog with the defaults filled in, validated."""
    s = {**DEFAULTS, **(ccfg.get("cfog") or {})}
    if s["mode"] not in MODES:
        raise ValueError(f"coarse.cfog.mode must be one of {MODES}, got {s['mode']!r}")
    s["gsd_div"] = [int(d) for d in np.atleast_1d(s["gsd_div"])]
    if int(s["fuse_div"]) not in s["gsd_div"]:
        raise ValueError(f"coarse.cfog.fuse_div {s['fuse_div']} must be one of gsd_div {s['gsd_div']}")
    rr = ccfg.get("rerank") or {}
    unknown = set(rr) - set(RERANK_KEYS)
    if unknown:
        raise ValueError(f"unknown coarse.rerank keys {sorted(unknown)}; valid: {', '.join(RERANK_KEYS)}")
    desc = rr.get("descriptor") or "cfog"
    if desc not in DESCRIPTORS:
        raise ValueError(f"coarse.rerank.descriptor must be one of {DESCRIPTORS}, got {desc!r}")
    s["input_scale"] = rr.get("input_scale") or "legacy"
    if s["input_scale"] not in INPUT_SCALES:
        raise ValueError(f"coarse.rerank.input_scale must be one of {INPUT_SCALES}, got {s['input_scale']!r}")
    s["score"] = rr.get("score") or "cos"
    if s["score"] not in SCORES:
        raise ValueError(f"coarse.rerank.score must be one of {SCORES}, got {s['score']!r}")
    s["cfog_score"] = rr.get("cfog_score") or s["score"]                  # coarse.rerank.cfog_score: CFOG's score alone (absent = score)
    if s["cfog_score"] not in SCORES:
        raise ValueError(f"coarse.rerank.cfog_score must be one of {SCORES}, got {s['cfog_score']!r}")
    m = {**MIND_DEFAULTS, **(rr.get("mind") or {})}
    if set(m) != set(MIND_DEFAULTS):
        raise ValueError(f"unknown coarse.rerank.mind keys {sorted(set(m) - set(MIND_DEFAULTS))}; valid: {sorted(MIND_DEFAULTS)}")
    if isinstance(m["radius"], bool) or not isinstance(m["radius"], int) or m["radius"] < 1 or float(m["sigma"]) < 0:
        raise ValueError(f"coarse.rerank.mind needs an integer radius >= 1 and sigma >= 0, got {m}")
    pv = {**RM_DEFAULTS, **(rr.get("render_match") or {})}
    if set(pv) != set(RM_DEFAULTS):
        raise ValueError(f"unknown coarse.rerank.render_match keys {sorted(set(pv) - set(RM_DEFAULTS))}; valid: {sorted(RM_DEFAULTS)}")
    if not isinstance(pv["enabled"], bool) or float(pv["min_agl_m"]) < 0 or not 0 < float(pv["max_offnadir_deg"]) < 90:
        raise ValueError(f"coarse.rerank.render_match needs enabled true/false, min_agl_m >= 0 and 0 < max_offnadir_deg < 90, got {pv}")
    s["render_match"] = pv
    s["descriptor"], s["mind"], s["alpha_cfog"] = desc, m, s["alpha"]
    if desc == "mind":
        s["alpha"] = float(m["alpha"])                                   # the fusion's alpha is the descriptor's own
    s["alphas"] = ({"cfog": float(s["alpha_cfog"]), "mind": float(m["alpha"])} if desc == "cfog+mind"
                   else {("mind" if desc == "mind" else "cfog"): float(s["alpha"])})
    return s


def descriptors(s: dict) -> list:
    """The descriptors that score the pool: ['cfog'], ['mind'] or ['cfog', 'mind']."""
    return list(s["alphas"])


def fuse_all(z_dino, z: dict, alphas: dict) -> np.ndarray:
    """z_dino + sum over descriptors of alpha_desc z_desc (the two-way fuse when one descriptor)."""
    out = np.asarray(z_dino, float).copy()
    for k, a in alphas.items():
        out = out + float(a) * np.asarray(z[k], float)
    return out


def enabled(ccfg: dict) -> bool:
    return bool((ccfg.get("cfog") or {}).get("enabled", False))


def pool_size(ccfg: dict) -> int:
    """NMS peaks the search must produce: nms.top_k, or the CFOG pool K when mode A is on."""
    k = int(ccfg["nms"]["top_k"])
    return max(k, int(settings(ccfg)["k"])) if enabled(ccfg) else k


def _gray(canvas: np.ndarray) -> np.ndarray:
    return canvas.mean(axis=-1).astype(np.float32) if canvas.ndim == 3 else canvas.astype(np.float32)


def query_scale(s: dict) -> float:
    """What the query gray is divided by: 1 (legacy: float 0-255, which cfog / mind_batch take as they are) or 255 (unit: 0-1, the scale
    cfog / mind_batch give the uint8 map, so eps means the same on both sides)."""
    return 255.0 if s.get("input_scale", "legacy") == "unit" else 1.0


def query_cfog(q, ci: int, d: int, s: dict, device=None):
    """(desc, ok) of canvas ci at cell_m / d m/px. The canvas has n * 14 px per side at cell_m / 14; the result n * d px."""
    t = q.n * d
    g = cv2.resize(_gray(q.canvases[ci]), (t, t), interpolation=cv2.INTER_AREA) / query_scale(s)
    v = cv2.resize(q.valid_px[ci].astype(np.float32), (t, t), interpolation=cv2.INTER_AREA) > 0.999
    return cfog(g, v, s["n_orient"], s["sigma_px"], device=device)


def map_cfog(gray_map, e: float, n: float, q, d: int, s: dict, device=None):
    """(desc, ok) of the gray map around (e, n): (q.n + 2 shift_cells) cells wide, at cell_m / d m/px."""
    half = (q.n / 2.0 + s["shift_cells"]) * q.cell_m
    w = gray_map.read((e - half, n - half, e + half, n + half), gsd_m=q.cell_m / d, resampling="average")
    return cfog(w.data[0], w.valid, s["n_orient"], s["sigma_px"], device=device)


def rotation_set(q, rotation_deg: float, s: dict) -> list:
    """Canvas indices a candidate is scored with: the polarity-0 canvas nearest its DINOv2 rotation and +-rot_neighbours."""
    pol0 = np.flatnonzero(q.polarity == 0)
    j = int(np.argmin(np.abs(q.offsets_deg[pol0] - rotation_deg)))
    return [int(pol0[i]) for i in range(max(0, j - s["rot_neighbours"]), min(len(pol0), j + s["rot_neighbours"] + 1))]


def best_score(Q: np.ndarray, O: np.ndarray, md: np.ndarray, mo: np.ndarray, device=None) -> float:
    """Best masked mean dot product of the query descriptors Q (R, C, h, w) / masks O over the window descriptor md / mo, over the
    rotations and shifts with at least half of the query's valid pixels over valid map (NaN if none)."""
    sc, ct = cfog_scores(Q, O, md, mo, device, backend="fft")         # all rotations in one FFT pass (the conv2d path is 10-20x slower here)
    sc = np.where(ct > 0.5 * O.sum(axis=(1, 2))[:, None, None], sc, -np.inf)
    best = float(sc.max())
    return best if np.isfinite(best) else float("nan")


def candidate_score(gray_map, peak: dict, q, s: dict, d: int, qcache: dict, device=None) -> float:
    """s_cfog of one candidate at divisor d (NaN if the map under it is missing). Per-candidate reference of score_pool (not on the
    serve path)."""
    use = rotation_set(q, peak["rotation_deg"], s)
    md, mo = map_cfog(gray_map, peak["e"], peak["n"], q, d, s, device)
    if not mo.any():
        return float("nan")
    for ci in use:
        if (ci, d) not in qcache:
            qcache[(ci, d)] = query_cfog(q, ci, d, s, device)
    Q = np.stack([qcache[(ci, d)][0] for ci in use])
    O = np.stack([qcache[(ci, d)][1] for ci in use])
    return best_score(Q, O, md, mo, device)


def query_inputs(q, cis, d: int, scale: float = 1.0):
    """(gray (B, t, t) float32, valid (B, t, t) bool) of the canvases cis at cell_m / d m/px, as query_cfog resamples them; the gray
    divided by scale (query_scale)."""
    t = q.n * d
    g = np.stack([cv2.resize(_gray(q.canvases[ci]), (t, t), interpolation=cv2.INTER_AREA) for ci in cis])
    if scale != 1.0:
        g = g / np.float32(scale)
    v = np.stack([cv2.resize(q.valid_px[ci].astype(np.float32), (t, t), interpolation=cv2.INTER_AREA) > 0.999 for ci in cis])
    return g, v


def map_inputs(gray_map, pool: list, q, d: int, s: dict):
    """(gray (K, T, T) uint8, valid (K, T, T) bool) of the gray map around every pool candidate, as map_cfog reads them."""
    half = (q.n / 2.0 + s["shift_cells"]) * q.cell_m
    ws = [gray_map.read((p["e"] - half, p["n"] - half, p["e"] + half, p["n"] + half), gsd_m=q.cell_m / d, resampling="average")
          for p in pool]
    return np.stack([w.data[0] for w in ws]), np.stack([w.valid for w in ws])


def batch_descriptors(desc: str, images, valids, s: dict, device=None):
    """(desc (B, C, H, W), ok (B, H, W)) torch tensors on the device: CFOG or MIND of B same-size gray images in one pass."""
    if desc == "mind":
        from geoloc.coarse.mind import mind_batch
        return mind_batch(images, valids, s["mind"]["radius"], s["mind"]["sigma"], device, as_numpy=False)
    from geoloc.coarse.cfog import cfog_batch
    return cfog_batch(images, valids, s["n_orient"], s["sigma_px"], device=device, as_numpy=False)


def pool_best_scores(Wd, Wo, Qd, Qo, uses: list, device=None, score: str = "cos") -> np.ndarray:
    """best_score of every window b over its query canvases uses[b] (indices into Qd), all windows in batched FFTs on the device.

    Wd (K, C, H, W) / Wo (K, H, W): window descriptors (0 outside the mask) and masks; Qd (Nq, C, h, w) / Qo (Nq, h, w): query canvases,
    h <= H, w <= W (torch tensors or numpy). Per placement, over the N pixels valid in both (N rounded, as in correlate_fft):
      score cos  (= best_score, geoloc.coarse.search.correlate_fft, which for these sizes is one tile): sum <q, w> / N;
      score zncc: the zero-mean normalised cross-correlation of the two descriptor stacks, one mean per channel over the overlap,
                  (Sqw - sum_c Sq_c Sw_c / N) / sqrt((Sqq - sum_c Sq_c^2 / N) (Sww - sum_c Sw_c^2 / N)), in [-1, 1]; a placement whose
                  query or window part has (almost) no variance (product of the two below ZNCC_MIN_VAR per pixel) is skipped.
    Placements with at most half of the query's valid pixels over valid map are skipped; best over the shifts and the canvases. NaN where
    the window has no valid pixel or no placement qualifies. Windows go in chunks so one chunk's spectrum products stay within
    RERANK_FFT_BYTES."""
    import torch

    from geoloc.coarse.cfog import _device
    from geoloc.coarse.search import _smooth_up
    if score not in SCORES:
        raise ValueError(f"score must be one of {SCORES}, got {score!r}")
    zncc = score == "zncc"
    dev = _device(device)
    K = len(uses)
    out = np.full(K, np.nan)
    with torch.inference_mode():
        Wd, Wo, Qd, Qo = (torch.as_tensor(x, device=dev) for x in (Wd, Wo, Qd, Qo))
        C, H, W = Wd.shape[1:]
        h, w = Qd.shape[-2:]
        Hp, Wp = H - h + 1, W - w + 1
        Sh, Sw = _smooth_up(H), _smooth_up(W)
        Swf = Sw // 2 + 1
        Qv = Qo.float()
        Qz = Qd.float() * Qv[:, None]                                        # 0 where the query is invalid
        Qf = torch.fft.rfft2(Qz, s=(Sh, Sw)).conj()                          # (Nq, C, Sh, Swf)
        Qm = torch.fft.rfft2(Qv, s=(Sh, Sw)).conj()                          # (Nq, Sh, Swf)
        if zncc:
            Q2 = torch.fft.rfft2((Qz ** 2).sum(dim=1), s=(Sh, Sw)).conj()    # (Nq, Sh, Swf): sum_c q_c^2
        need = 0.5 * Qv.sum(dim=(1, 2))                                      # (Nq,) half of each canvas's valid pixels
        has_map = Wo.flatten(1).any(dim=1).cpu().numpy()
        per = max(len(u) for u in uses) if uses else 1
        step = max(1, int(RERANK_FFT_BYTES // (8 * per * C * Sh * Swf * (4 if zncc else 1))))   # windows per chunk
        best = torch.full((K,), float("-inf"), device=dev)
        for k0 in range(0, K, step):
            ks = [b for b in range(k0, min(K, k0 + step)) if has_map[b]]
            pairs = [(b, j) for b in ks for j in uses[b]]
            if not pairs:
                continue
            loc = {b: i for i, b in enumerate(ks)}
            Wk = Wd[ks].float()
            Wf = torch.fft.rfft2(Wk, s=(Sh, Sw))                              # (k, C, Sh, Swf)
            Mf = torch.fft.rfft2(Wo[ks].float(), s=(Sh, Sw))                  # (k, Sh, Swf)
            pb = torch.tensor([loc[b] for b, _ in pairs], device=dev)
            pj = torch.tensor([j for _, j in pairs], device=dev)

            def corr(spec):
                return torch.fft.irfft2(spec, s=(Sh, Sw))[..., :Hp, :Wp]

            num = corr((Wf[pb] * Qf[pj]).sum(dim=1))                          # sum <q, w> over the overlap
            cnt = torch.round(corr(Mf[pb] * Qm[pj]))
            if zncc:
                Sq = corr(Mf[pb][:, None] * Qf[pj])                           # (P, C, Hp, Wp): sum of q_c over the overlap
                Sw_ = corr(Wf[pb] * Qm[pj][:, None])                          # (P, C, Hp, Wp): sum of w_c over the overlap
                Sqq = corr(Mf[pb] * Q2[pj])
                Sww = corr(torch.fft.rfft2((Wk ** 2).sum(dim=1), s=(Sh, Sw))[pb] * Qm[pj])
                n = cnt.clamp(min=1)
                cov = num - (Sq * Sw_).sum(dim=1) / n
                vq = (Sqq - (Sq ** 2).sum(dim=1) / n).clamp(min=0)
                vw = (Sww - (Sw_ ** 2).sum(dim=1) / n).clamp(min=0)
                den = torch.sqrt(vq * vw)
                ok = (cnt > 0) & (den > ZNCC_MIN_VAR * n)
                sc = torch.where(ok, cov / den.clamp(min=1e-30), torch.full_like(num, float("-inf")))
            else:
                sc = torch.where(cnt > 0, num / cnt.clamp(min=1), torch.zeros_like(num))
            sc = torch.where(cnt > need[pj][:, None, None], sc, torch.full_like(sc, float("-inf")))
            gb = torch.tensor([b for b, _ in pairs], device=dev)
            best.scatter_reduce_(0, gb, sc.flatten(1).amax(dim=1), reduce="amax")
        b = best.cpu().numpy().astype(float)
    ok = np.isfinite(b)
    out[ok] = b[ok]
    return out


def descriptor_scores(desc: str, inputs, pool: list, q, s: dict, d: int, device=None) -> np.ndarray:
    """Score of every pool candidate at divisor d with descriptor desc (cfog | mind), NaN where the map under it is missing: the windows
    and search of candidate_score, with the map windows already read (inputs = map_inputs(...)) and everything batched."""
    mg, mv = inputs
    Wd, Wo = batch_descriptors(desc, mg, mv, s, device)
    uses = [rotation_set(q, p["rotation_deg"], s) for p in pool]
    need = sorted({ci for u in uses for ci in u})
    Qd, Qo = batch_descriptors(desc, *query_inputs(q, need, d, query_scale(s)), s, device)
    at = {ci: i for i, ci in enumerate(need)}
    score = s.get("cfog_score") if desc == "cfog" else None
    return pool_best_scores(Wd, Wo, Qd, Qo, [[at[ci] for ci in u] for u in uses], device, score or s.get("score", "cos"))


def mind_scores(gray_map, pool: list, q, s: dict, d: int, device=None) -> np.ndarray:
    """MIND score of every pool candidate at divisor d (NaN where the map under it is missing): the windows and search of candidate_score,
    the descriptors batched (geoloc.coarse.mind.mind_batch)."""
    return descriptor_scores("mind", map_inputs(gray_map, pool, q, d, s), pool, q, s, d, device)


def score_pool(gray_map, pool: list, q, s: dict, device=None) -> dict:
    """{descriptor: {d: scores (K,)}} for the descriptors of s and every divisor in gsd_div. Each map window is read once per divisor and
    shared by the descriptors (cfog+mind used to read it twice); per-candidate equivalent: candidate_score / best_score."""
    inputs = {d: map_inputs(gray_map, pool, q, d, s) for d in s["gsd_div"]}
    return {desc: {d: descriptor_scores(desc, inputs[d], pool, q, s, d, device) for d in s["gsd_div"]} for desc in descriptors(s)}


# ---- render match (coarse.rerank.render_match) ---------------------------------------------------------------------------------------------

def render_match_on(s: dict, agl: float) -> bool:
    """True when coarse.rerank.render_match is enabled and the frame is at or above its min_agl_m."""
    pv = s.get("render_match") or RM_DEFAULTS
    return bool(pv["enabled"]) and float(agl) >= float(pv["min_agl_m"])


def render_size(image: np.ndarray, meta_row, camera_cfg: dict, gsd_m: float) -> tuple[int, int]:
    """(w, h) the photo is resized to so its nadir ground pixel (AGL / f) is gsd_m, the map pixel of the canvas path at this divisor."""
    from geoloc.geometry.camera import intrinsics_from_config
    h0, w0 = image.shape[:2]
    f0 = float(intrinsics_from_config(camera_cfg)[0, 0]) * w0 / float(camera_cfg["width_px"])
    sc = (float(meta_row.agl) / f0) / float(gsd_m)
    return max(8, round(w0 * sc)), max(8, round(h0 * sc))


def draw_view(K, R, C, size: tuple[int, int], pad: int, gray_map, gsd_m: float, max_offnadir_deg: float):
    """(gray (h + 2 pad, w + 2 pad) uint8, valid bool): the gray map as the camera (K, R, C) sees it, on a canvas pad pixels larger than
    the photo on every side, the map read at gsd_m with area averaging. Same drawing as geoloc.verify.render_match.Rendering, without its
    budget stages (those time the verification's render match)."""
    from geoloc.verify.render_match import pixel_rays, ray_ground
    w, h = size
    xs, ys = np.meshgrid(np.arange(-pad, w + pad) + 0.5, np.arange(-pad, h + pad) + 0.5)
    E, N, ok = ray_ground(C, pixel_rays(K, R, xs, ys), max_offnadir_deg)
    img, valid = np.zeros(xs.shape, np.uint8), np.zeros(xs.shape, bool)
    if not ok.any():
        return img, valid
    g = float(gsd_m)
    box = (float(E[ok].min()) - 2 * g, float(N[ok].min()) - 2 * g, float(E[ok].max()) + 2 * g, float(N[ok].max()) + 2 * g)
    win = gray_map.read(box, gsd_m=g, resampling="average")
    t = win.transform
    mx = ((E - t.c) / t.a - 0.5).astype(np.float32)
    my = ((N - t.f) / t.e - 0.5).astype(np.float32)
    img = cv2.remap(np.ascontiguousarray(win.data[0]), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    cov = cv2.remap(win.valid.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    valid = ok & (cov > 0.99)
    img[~valid] = 0
    return img, valid


def render_map_inputs(gray_map, pool: list, size: tuple[int, int], pad: int, gsd_m: float, meta_row, camera_cfg: dict, s: dict):
    """(gray (K, h + 2 pad, w + 2 pad) uint8, valid) of the map drawn in the photo's view at every pool candidate: the camera above the
    candidate's centre (e, n), heading phi1 + its rotation_deg (as render match draws a candidate), the frame's own tilt."""
    from geoloc.normalize import camera_pose
    mg, mv = [], []
    for p in pool:
        row = meta_row.copy()
        row["phi1"] = float(meta_row.phi1) + float(p["rotation_deg"])
        K, R, C = camera_pose(row, camera_cfg, gray_map.epsg, size, centre_en=(float(p["e"]), float(p["n"])))
        g, v = draw_view(K, R, C, size, pad, gray_map, gsd_m, float(s["render_match"]["max_offnadir_deg"]))
        mg.append(g)
        mv.append(v)
    return np.stack(mg), np.stack(mv)


def render_query_inputs(image: np.ndarray, rel_degs, size: tuple[int, int], scale: float = 1.0):
    """(gray (R, h, w) float32, valid (R, h, w) bool): the photo, gray (channel mean, as the canvases), resized to size = (w, h), turned
    in-plane by each angle in rel_degs (cv2 convention, > 0 counter-clockwise), divided by scale (query_scale). Corners turned in from
    outside the photo are invalid. score_pool_render_match passes the candidate's rotation minus the canvas offset: the map is drawn at
    heading phi1 + rotation, and the hypothesis of canvas offset o is the photo seen from phi1 + o, which looks like the drawing turned by
    rotation - o (checked on 40 real Pokhran frames: a truth drawn at +12 deg matched the photo turned by +12 deg on 36, by 0 on 4)."""
    w, h = size
    g0 = cv2.resize(_gray(image), (w, h), interpolation=cv2.INTER_AREA)
    grays, valids = [], []
    for deg in rel_degs:
        if abs(float(deg)) < 1e-9:
            g, v = g0, np.ones((h, w), bool)
        else:
            M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), float(deg), 1.0)
            g = cv2.warpAffine(g0, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
            v = cv2.warpAffine(np.ones((h, w), np.float32), M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0.0) > 0.999
        grays.append(g)
        valids.append(v)
    g = np.stack(grays).astype(np.float32)
    return (g / np.float32(scale) if scale != 1.0 else g), np.stack(valids)


def score_pool_render_match(gray_map, pool: list, q, s: dict, image: np.ndarray, meta_row, camera_cfg: dict, device=None) -> dict:
    """score_pool in the photo's own view (coarse.rerank.render_match): instead of the top-down canvas against a top-down map window, the
    map is drawn as the camera would see it from each candidate (render_map_inputs, shift margin shift_cells x d pixels) and compared with the
    photo itself (render_query_inputs) at the candidate's heading and its +-rot_neighbours steps, with the same descriptors, search, half-overlap
    rule and score as the canvas path. Per divisor d the photo is resized so its nadir ground pixel is cell_m / d (render_size) and the map read
    at that GSD. {descriptor: {d: scores (K,)}}."""
    out = {desc: {} for desc in descriptors(s)}
    uses = [rotation_set(q, p["rotation_deg"], s) for p in pool]
    rel = [[round(float(p["rotation_deg"]) - float(q.offsets_deg[ci]), 6) for ci in u] for p, u in zip(pool, uses)]
    degs = sorted({r for rr in rel for r in rr})
    at = {r: i for i, r in enumerate(degs)}
    idx = [[at[r] for r in rr] for rr in rel]
    for d in s["gsd_div"]:
        gsd = q.cell_m / float(d)
        size = render_size(image, meta_row, camera_cfg, gsd)
        pad = max(1, round(s["shift_cells"] * d))
        mg, mv = render_map_inputs(gray_map, pool, size, pad, gsd, meta_row, camera_cfg, s)
        qg, qv = render_query_inputs(image, degs, size, query_scale(s))
        for desc, by_div in out.items():
            Wd, Wo = batch_descriptors(desc, mg, mv, s, device)
            Qd, Qo = batch_descriptors(desc, qg, qv, s, device)
            by_div[d] = pool_best_scores(Wd, Wo, Qd, Qo, idx, device, s.get("score", "cos"))
    return out


def zscore(x: np.ndarray) -> np.ndarray:
    """(x - mean) / std over the finite entries; NaN entries -> 0; all-equal -> 0."""
    x = np.asarray(x, float)
    fin = np.isfinite(x)
    out = np.zeros_like(x)
    if fin.sum() > 1 and x[fin].std() > 0:
        out[fin] = (x[fin] - x[fin].mean()) / x[fin].std()
    return out


def fuse(z_dino: np.ndarray, z_cfog: np.ndarray, alpha: float) -> np.ndarray:
    return np.asarray(z_dino, float) + float(alpha) * np.asarray(z_cfog, float)


def rerank(res, q, gray_map, ccfg: dict, device=None, *, image=None, meta_row=None, camera_cfg=None):
    """res with the K pool peaks re-scored and the first nms.top_k of the fused order as its peaks. No-op (res) when mode A is off,
    there is no gray map or no peak. image / meta_row / camera_cfg (the coarse frame and its camera): needed by coarse.rerank.render_match;
    without them the canvas path is used."""
    if not enabled(ccfg) or res is None or not res.peaks or gray_map is None:
        return res
    from geoloc.coarse.search import coarse_signals
    s = settings(ccfg)
    t0 = time.perf_counter()
    pool = res.peaks[:int(s["k"])]
    fd = int(s["fuse_div"])

    pv = image is not None and meta_row is not None and camera_cfg is not None and render_match_on(s, float(meta_row.agl))
    scores = (score_pool_render_match(gray_map, pool, q, s, image, meta_row, camera_cfg, device) if pv
              else score_pool(gray_map, pool, q, s, device))           # descriptor -> {d: scores}
    three = s["descriptor"] == "cfog+mind"
    main = "mind" if s["descriptor"] == "mind" else "cfog"              # the descriptor stored under the legacy s_cfog_d<d> names (2-way)
    z_dino = zscore([p["score"] for p in pool])
    z = {desc: zscore(scores[desc][fd]) for desc in scores}
    fused = fuse_all(z_dino, z, s["alphas"])
    order = np.argsort(-fused, kind="stable")
    num = lambda v: None if not np.isfinite(v) else float(v)

    def score_cols(i, store=num):
        if three:
            return {**{f"s_cfog_d{d}": store(scores["cfog"][d][i]) for d in s["gsd_div"]},
                    **{f"s_mind_d{d}": store(scores["mind"][d][i]) for d in s["gsd_div"]}}
        return {f"s_cfog_d{d}": store(scores[main][d][i]) for d in s["gsd_div"]}

    pool_rows = [{"rank_dino": i + 1, "e": p["e"], "n": p["n"], "score": p["score"], "rotation_deg": p["rotation_deg"],
                  "z_dino": float(z_dino[i]), **score_cols(i)} for i, p in enumerate(pool)]
    top_k = int(ccfg["nms"]["top_k"])
    peaks = []
    for new_rank, i in enumerate(order[:top_k], 1):
        p = dict(pool[i])
        zz = {"z_cfog": float(z["cfog"][i]), "z_mind": float(z["mind"][i])} if three else {"z_cfog": float(z[main][i])}
        p.update({"rank": new_rank, "rank_dino": i + 1, "z_dino": float(z_dino[i]), **zz, "fused": float(fused[i]),
                  **score_cols(i, float)})
        peaks.append(p)
    signals = {**res.signals, **coarse_signals(res.heat, res.allowed, peaks, res.curve, ccfg["spread_top_n"], res.window.cell_m)}
    top = peaks[0]
    signals.update({"cfog_top1_rank_dino": float(top["rank_dino"]), "cfog_top1_fused": float(top["fused"]),
                    "cfog_top1_s": float(top[f"s_mind_d{fd}" if three else f"s_cfog_d{fd}"])})
    if three:
        signals["cfog_top1_cfog_s"] = float(top[f"s_cfog_d{fd}"])
    if s["render_match"]["enabled"]:
        signals["cfog_render_match"] = 1.0 if pv else 0.0                  # which path scored this frame (per_image sig_cfog_render_match)
    timings = {**res.timings, "cfog_s": time.perf_counter() - t0}
    out = dataclasses.replace(res, peaks=peaks, signals=signals, timings=timings)
    out.cfog_pool = pool_rows
    out.rerank_descriptor = s["descriptor"]
    return out


def pool_json(res) -> str:
    """The pool numbers of a reranked result as JSON (the per_image.cfog_pool column); '' without a pool."""
    rows = getattr(res, "cfog_pool", None)
    return json.dumps(rows, separators=(",", ":")) if rows else ""
