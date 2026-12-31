"""Step 3: masked cosine correlation of the query over the window, max over rotations, NMS.

    res = coarse_search(win, q, ccfg, radius_m=5000)
    res.peaks          # rank, y, x, e, n, score, rotation_deg (best first, NMS-separated)
    res.signals        # s1, s2, ratio, z, spread, best rotation, rotation sharpness, ...

Score of rotation r at placement (y, x) (geoloc.coarse.window explains placements):

    score = sum_ij qv[i,j] mv[y+i,x+j] <q[i,j], F[y+i,x+j]>  /  sum_ij qv[i,j] mv[y+i,x+j]

i.e. the mean cosine over the cells valid in BOTH the query and the map. Map features are 0
where invalid and query features are 0 where invalid, so the numerator is one conv2d of the
window with the R query grids as kernels; the denominator (the count) is a second conv2d of
the map mask with the query masks. Placements outside the search region (the prior disc, or
the whole map: coarse.search.region) or with too little map under the query are not allowed
(score -inf). The heatmap is the max over rotations; the argmax rotation is kept per placement.
A window larger than coarse.search.max_window_cells is correlated in tiles that overlap by one
canvas, so every placement sees exactly the same cells (correlate_tiled).

coarse.search.backend picks how the correlation is computed: "conv" (direct conv2d, the
reference) or "fft" (correlate_fft: the same two correlations in the frequency domain, summed over
the feature channels there, so only R inverse FFTs per tile). Same scores to float32 rounding.

Polarity hedge (coarse.query.polarity: both): the query also has the inverted photo's canvases
(q.polarity), and coarse.search.polarity_merge picks how the two score stacks become one list:
  max    the best canvas per placement over both polarities (default)
  zmax   the same, but each polarity's scores are z-scored over the allowed placements first, so the
         polarity with generally higher cosines cannot win everywhere (peak scores stay raw cosines)
  union  NMS per polarity, then the two lists interleaved round by round (within a round by score),
         skipping peaks within the NMS radius of one already taken: neither polarity crowds out the other
Each peak records the polarity that found it; signals best_polarity, s1_normal, s1_inverted, pol_gap.
"""

import dataclasses
import time
from dataclasses import dataclass, field

import numpy as np

from geoloc.coarse.window import SearchWindow, allowed_mask, placement_centres

BACKENDS = ("conv", "fft")
FFT_QUERY_BYTES = 256 << 20   # cached query spectra (R x D x tile x tile/2 complex64) per call
FFT_CHUNK_BYTES = 64 << 20    # temporary of one channel chunk's spectrum product


def _check_backend(backend: str) -> None:
    if backend not in BACKENDS:
        raise ValueError(f"unknown coarse.search.backend {backend!r}, expected one of {BACKENDS}")


def correlate(win_feat: np.ndarray, win_valid: np.ndarray, q_feat: np.ndarray,
              q_valid: np.ndarray, device: str | None = None, fp16: bool = False,
              backend: str = "conv"):
    """(scores, counts), both (R, H - n + 1, W - n + 1) float32.

    win_feat (H, W, D), win_valid (H, W); q_feat (R, n, n, D), q_valid (R, n, n).
    scores = masked mean cosine (0 where the count is 0); counts = cells valid in both.
    backend "fft": correlate_fft (always float32, fp16 is ignored; tiles by its own budget).
    """
    import torch
    _check_backend(backend)
    if backend == "fft":
        return correlate_fft(win_feat, win_valid, q_feat, q_valid, device)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dt = torch.float16 if fp16 and device != "cpu" else torch.float32
    with torch.inference_mode():
        F = torch.from_numpy(np.ascontiguousarray(win_feat)).to(device).to(dt)
        F = F.permute(2, 0, 1)[None]                                     # (1, D, H, W)
        qv = torch.from_numpy(np.ascontiguousarray(q_valid)).to(device)
        Q = torch.from_numpy(np.ascontiguousarray(q_feat)).to(device).to(dt)
        Q = (Q * qv[..., None].to(dt)).permute(0, 3, 1, 2)               # (R, D, n, n)
        num = torch.nn.functional.conv2d(F, Q)[0].float()
        M = torch.from_numpy(np.ascontiguousarray(win_valid)).to(device).float()[None, None]
        cnt = torch.nn.functional.conv2d(M, qv.float()[:, None])[0]
        cnt = torch.round(cnt)
        score = torch.where(cnt > 0, num / cnt.clamp(min=1), torch.zeros_like(num))
        return score.cpu().numpy(), cnt.cpu().numpy()


def _smooth_up(k: int) -> int:
    """Smallest 7-smooth integer >= k (sizes the FFT libraries transform without a slow path)."""
    while True:
        m = k
        for p in (2, 3, 5, 7):
            while m % p == 0:
                m //= p
        if m == 1:
            return k
        k += 1


def _smooth_down(k: int) -> int:
    while k > 1 and _smooth_up(k) != k:
        k -= 1
    return k


def correlate_fft(win_feat: np.ndarray, win_valid: np.ndarray, q_feat: np.ndarray,
                  q_valid: np.ndarray, device: str | None = None, max_cells: int | None = None):
    """correlate() in the frequency domain: same arguments and outputs, float32.

    corr[y, x] = sum_ij Q[i, j] F[y + i, x + j] is irfft2(rfft2(F) * conj(rfft2(Q))), read at
    the first H - n + 1 x W - n + 1 offsets. The circular wrap never reaches those (a placement
    only reads rows y..y+n-1 < H), so the window is only zero-padded up to a 7-smooth FFT size.
    The channel sum is done on the spectra, so a tile needs R inverse FFTs, not R x D.

    Memory is bounded by tiling the window into tiles that overlap by n - 1 cells, all of one
    FFT size, so the query spectra are computed once. Tile edge = the largest 7-smooth size whose
    query spectra (R x D x edge x edge/2 complex64) fit FFT_QUERY_BYTES (at least 2n), capped by
    sqrt(max_cells). Valid counts are the same correlation of the masks, rounded to integers as
    in the conv2d backend."""
    import torch
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    H, W, D = win_feat.shape
    R, n = q_valid.shape[0], q_valid.shape[1]
    Hp, Wp = H - n + 1, W - n + 1
    cap = _smooth_down(max(int(np.sqrt(FFT_QUERY_BYTES / (4.0 * R * D))), 2 * n))
    if max_cells:
        cap = min(cap, int(np.floor(np.sqrt(max_cells))))
    if cap < n:
        raise ValueError(f"coarse.search.max_window_cells {max_cells} is too small for a "
                         f"{n}-cell canvas (needs at least {n * n})")
    th, tw = min(cap, H), min(cap, W)                       # input tile edges (>= n)
    step_h, step_w = th - n + 1, tw - n + 1                 # outputs per tile
    Sh, Sw = _smooth_up(th), _smooth_up(tw)                 # FFT size, shared by every tile
    Swf = Sw // 2 + 1
    dc = max(1, min(D, FFT_CHUNK_BYTES // (8 * R * Sh * Swf)))   # channels per product chunk
    scores = np.zeros((R, Hp, Wp), np.float32)
    counts = np.zeros((R, Hp, Wp), np.float32)
    with torch.inference_mode():
        qv = torch.from_numpy(np.ascontiguousarray(q_valid)).to(device)
        Q = torch.from_numpy(np.ascontiguousarray(q_feat)).to(device).float()
        Q = (Q * qv[..., None]).permute(0, 3, 1, 2)         # (R, D, n, n), 0 where invalid
        Qf = torch.empty((R, D, Sh, Swf), dtype=torch.complex64, device=device)
        for d0 in range(0, D, 16):
            Qf[:, d0:d0 + 16] = torch.fft.rfft2(Q[:, d0:d0 + 16], s=(Sh, Sw)).conj()
        Qm = torch.fft.rfft2(qv.float(), s=(Sh, Sw)).conj()  # (R, Sh, Swf)
        for y0 in range(0, Hp, step_h):
            oh = min(step_h, Hp - y0)
            for x0 in range(0, Wp, step_w):
                ow = min(step_w, Wp - x0)
                ys, xs = slice(y0, y0 + oh + n - 1), slice(x0, x0 + ow + n - 1)
                F = torch.from_numpy(np.ascontiguousarray(win_feat[ys, xs])).to(device)
                F = F.permute(2, 0, 1)                      # (D, h, w), stored dtype
                M = torch.from_numpy(np.ascontiguousarray(win_valid[ys, xs])).to(device).float()
                acc = torch.zeros((R, Sh, Swf), dtype=torch.complex64, device=device)
                for d0 in range(0, D, dc):
                    Ff = torch.fft.rfft2(F[d0:d0 + dc].float(), s=(Sh, Sw))   # (dc, Sh, Swf)
                    acc += (Ff[None] * Qf[:, d0:d0 + dc]).sum(dim=1)
                num = torch.fft.irfft2(acc, s=(Sh, Sw))[:, :oh, :ow]
                cnt = torch.fft.irfft2(torch.fft.rfft2(M, s=(Sh, Sw))[None] * Qm,
                                       s=(Sh, Sw))[:, :oh, :ow]
                cnt = torch.round(cnt)
                score = torch.where(cnt > 0, num / cnt.clamp(min=1), torch.zeros_like(num))
                scores[:, y0:y0 + oh, x0:x0 + ow] = score.cpu().numpy()
                counts[:, y0:y0 + oh, x0:x0 + ow] = cnt.cpu().numpy()
    return scores, counts


def correlate_tiled(win_feat: np.ndarray, win_valid: np.ndarray, q_feat: np.ndarray,
                    q_valid: np.ndarray, device: str | None = None, fp16: bool = False,
                    max_cells: int | None = None, backend: str = "conv"):
    """correlate() with bounded memory: a window of more than max_cells cells is cut into
    square input tiles of at most max_cells cells that overlap by n - 1 cells (one canvas), so
    each output placement is computed from exactly the cells it covers; outputs are stitched.
    backend "fft": correlate_fft, which tiles by its own memory budget and also by max_cells."""
    H, W = win_valid.shape
    R, n = q_valid.shape[0], q_valid.shape[1]
    _check_backend(backend)
    if backend == "fft":
        return correlate_fft(win_feat, win_valid, q_feat, q_valid, device, max_cells)
    if not max_cells or H * W <= max_cells:
        return correlate(win_feat, win_valid, q_feat, q_valid, device, fp16)
    step = int(np.floor(np.sqrt(max_cells))) - (n - 1)
    if step < 1:
        raise ValueError(f"coarse.search.max_window_cells {max_cells} is too small for a "
                         f"{n}-cell canvas (needs at least {n * n})")
    Hp, Wp = H - n + 1, W - n + 1
    scores = np.zeros((R, Hp, Wp), np.float32)
    counts = np.zeros((R, Hp, Wp), np.float32)
    for y0 in range(0, Hp, step):
        y1 = min(y0 + step, Hp)
        for x0 in range(0, Wp, step):
            x1 = min(x0 + step, Wp)
            sc, ct = correlate(win_feat[y0:y1 + n - 1, x0:x1 + n - 1],
                               win_valid[y0:y1 + n - 1, x0:x1 + n - 1], q_feat, q_valid,
                               device, fp16)
            scores[:, y0:y1, x0:x1], counts[:, y0:y1, x0:x1] = sc, ct
    return scores, counts


def nms_radius_cells(q, ccfg: dict, cell_m: float) -> float:
    """NMS radius in cells: coarse.nms.radius_frac x sqrt(footprint width x height) / cell."""
    return ccfg["nms"]["radius_frac"] * np.sqrt(q.footprint_m[0] * q.footprint_m[1]) / cell_m


HIGH_ALT_NMS_KEYS = ("above_m", "radius_frac", "k")


def high_alt_nms(ccfg: dict, agl: float) -> dict:
    """The coarse config for an image at this AGL. coarse.high_alt_nms {above_m, radius_frac, k} (absent / null = off): at AGL >= above_m
    the NMS radius is radius_frac (instead of nms.radius_frac) and the re-rank pool (coarse.cfog.k) is k candidates. nms.top_k (the
    fused peaks the coarse signals use and verify gets) is unchanged. Without the re-rank only the NMS radius applies. Port of the high_alt_nms hook of Vendetta675's nano_t8k MIND study
    (docs/LOCAL_T8K_MIND.md: there top_k was set to k as well)."""
    h = ccfg.get("high_alt_nms")
    if not h:
        return ccfg
    if set(h) != set(HIGH_ALT_NMS_KEYS):
        raise ValueError(f"coarse.high_alt_nms needs exactly the keys {HIGH_ALT_NMS_KEYS}, got {sorted(h)}")
    k = h["k"]
    if isinstance(k, bool) or not isinstance(k, int) or k < int(ccfg["nms"]["top_k"]) or not 0 < float(h["radius_frac"]):
        raise ValueError(f"coarse.high_alt_nms: k must be an integer >= coarse.nms.top_k and radius_frac > 0, got {h}")
    if float(agl) < float(h["above_m"]):
        return ccfg
    if not (ccfg.get("cfog") or {}).get("enabled"):          # no re-rank (the abl_none ablation): only the NMS radius applies; k is the re-rank's pool
        return {**ccfg, "nms": {**ccfg["nms"], "radius_frac": float(h["radius_frac"])}}
    return {**ccfg, "nms": {**ccfg["nms"], "radius_frac": float(h["radius_frac"])}, "cfog": {**ccfg["cfog"], "k": int(k)}}


def nms_peaks(heat: np.ndarray, radius_cells: float, k: int) -> list[tuple[int, int]]:
    """Up to k placements (y, x), best first; each later one is more than radius_cells from
    every earlier one. heat: -inf where not allowed."""
    h = heat.copy()
    r = int(np.floor(radius_cells))
    dy, dx = np.mgrid[-r:r + 1, -r:r + 1]
    disc = dy ** 2 + dx ** 2 <= radius_cells ** 2
    out = []
    for _ in range(k):
        idx = int(np.argmax(h))
        y, x = np.unravel_index(idx, h.shape)
        if not np.isfinite(h[y, x]):
            break
        out.append((int(y), int(x)))
        y0, y1, x0, x1 = max(0, y - r), min(h.shape[0], y + r + 1), max(0, x - r), \
            min(h.shape[1], x + r + 1)
        d = disc[y0 - y + r:y1 - y + r, x0 - x + r:x1 - x + r]
        h[y0:y1, x0:x1][d] = -np.inf
    return out


def nms_peaks_blocked(heat: np.ndarray, radius_cells: float, k: int,
                      stop_below: float | None = None, block: int = 64) -> list[tuple[int, int]]:
    """nms_peaks (same peaks, same order, same tie-breaking) for many peaks on a large heat map:
    the maximum is kept per block of block x block placements and only the blocks a
    suppression touches are rescanned. stop_below: stop at the first peak scoring below it."""
    h = heat.astype(np.float32, copy=True)
    H, W = h.shape
    r = int(np.floor(radius_cells))
    dy, dx = np.mgrid[-r:r + 1, -r:r + 1]
    disc = dy ** 2 + dx ** 2 <= radius_cells ** 2
    bh, bw = -(-H // block), -(-W // block)
    bmax = np.full((bh, bw), -np.inf, np.float32)
    barg = np.zeros((bh, bw), np.int64)

    def refresh(i, j):
        sub = h[i * block:(i + 1) * block, j * block:(j + 1) * block]
        a = int(np.argmax(sub))
        yy, xx = divmod(a, sub.shape[1])
        bmax[i, j] = sub[yy, xx]
        barg[i, j] = (i * block + yy) * W + j * block + xx

    for i in range(bh):
        for j in range(bw):
            refresh(i, j)
    out = []
    for _ in range(k):
        m = bmax.max()
        if not np.isfinite(m) or (stop_below is not None and m < stop_below):
            break
        y, x = divmod(int(barg[bmax == m].min()), W)     # first in C order, as np.argmax
        out.append((int(y), int(x)))
        y0, y1, x0, x1 = max(0, y - r), min(H, y + r + 1), max(0, x - r), min(W, x + r + 1)
        h[y0:y1, x0:x1][disc[y0 - y + r:y1 - y + r, x0 - x + r:x1 - x + r]] = -np.inf
        for i in range(y0 // block, (y1 - 1) // block + 1):
            for j in range(x0 // block, (x1 - 1) // block + 1):
                refresh(i, j)
    return out


def rotation_curve(scores: np.ndarray, peak, radius_cells: float) -> np.ndarray:
    """(R,) best allowed score per rotation within radius_cells of the peak placement.

    Taken over a small disc, not at the single cell, because the best placement moves by a
    cell or so as the heading changes. NaN for a rotation with no allowed placement there.
    """
    y, x = peak
    r = int(np.floor(radius_cells))
    y0, y1 = max(0, y - r), min(scores.shape[1], y + r + 1)
    x0, x1 = max(0, x - r), min(scores.shape[2], x + r + 1)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    d = (yy - y) ** 2 + (xx - x) ** 2 <= radius_cells ** 2
    sub = np.where(d[None], scores[:, y0:y1, x0:x1], -np.inf).reshape(len(scores), -1)
    best = sub.max(axis=1)
    return np.where(np.isfinite(best), best, np.nan)


def weighted_spread_m(e: np.ndarray, n: np.ndarray, s: np.ndarray) -> float:
    """Score-weighted RMS distance (m) of peaks from their score-weighted centroid.

    Weights = max(score, 0) (uniform if all are <= 0). 0 for a single peak.
    """
    if len(e) < 2:
        return 0.0
    w = np.maximum(s, 0.0)
    w = w / w.sum() if w.sum() > 0 else np.full(len(s), 1 / len(s))
    ce, cn = np.sum(w * e), np.sum(w * n)
    return float(np.sqrt(np.sum(w * ((e - ce) ** 2 + (n - cn) ** 2))))


@dataclass
class CoarseResult:
    """heat: (Hp, Wp) max-over-rotation score, -inf where not allowed; rot_idx: argmax rotation;
    allowed: (Hp, Wp) any rotation allowed; peaks: list of dicts (rank, y, x, e, n, score,
    rotation_deg); curve: (R,) score vs rotation at the top peak; signals: dict."""
    heat: np.ndarray
    rot_idx: np.ndarray
    allowed: np.ndarray
    peaks: list
    curve: np.ndarray
    offsets_deg: np.ndarray
    signals: dict
    query_cells: int
    window: SearchWindow
    timings: dict = field(default_factory=dict)


def coarse_signals(heat: np.ndarray, allowed: np.ndarray, peaks: list, curve: np.ndarray,
                   spread_n: int, cell_m: float) -> dict:
    """Per-image signals for the confidence step (NaN where undefined)."""
    nan = float("nan")
    vals = heat[allowed]
    s = np.array([p["score"] for p in peaks])
    s1 = float(s[0]) if len(s) else nan
    s2 = float(s[1]) if len(s) > 1 else nan
    sd = float(vals.std()) if vals.size > 1 else nan
    top = peaks[:spread_n]
    best_rot = peaks[0]["rotation_deg"] if peaks else nan
    finite = curve[np.isfinite(curve)] if len(curve) else curve
    return {
        "s1": s1, "s2": s2,
        "ratio_s1_s2": s1 / s2 if len(s) > 1 and s2 > 0 else nan,
        "diff_s1_s2": s1 - s2 if len(s) > 1 else nan,
        "z": (s1 - float(vals.mean())) / sd if vals.size > 1 and sd > 0 else nan,
        "heat_mean": float(vals.mean()) if vals.size else nan,
        "heat_std": sd,
        "spread_top_m": weighted_spread_m(np.array([p["e"] for p in top]),
                                          np.array([p["n"] for p in top]),
                                          np.array([p["score"] for p in top])) if top else nan,
        "best_rotation_deg": best_rot,
        "rotation_sharpness": float(finite.max() - np.median(finite)) if finite.size else nan,
        "n_peaks": len(peaks),
        "allowed_km2": float(allowed.sum() * cell_m ** 2 / 1e6),
    }


POLARITY_MERGES = ("max", "zmax", "union")


def _zscored(scores: np.ndarray, pol: np.ndarray) -> np.ndarray:
    """Per polarity, (score - mean) / std over its finite (allowed) entries; -inf stays -inf."""
    out = np.full_like(scores, -np.inf)
    for p in np.unique(pol):
        s = scores[pol == p]
        fin = s[np.isfinite(s)]
        if fin.size > 1 and fin.std() > 0:
            out[pol == p] = np.where(np.isfinite(s), (s - fin.mean()) / fin.std(), -np.inf)
    return out


def ensemble_scores(scores: np.ndarray, member: np.ndarray) -> np.ndarray:
    """Stats ensemble: scores (M R, Hp, Wp), member-major (QueryFeatures.member), masked placements -inf. Each row (one
    member at one rotation / polarity) is z-normalised over its finite placements, the M z-maps are averaged, and the mean
    is mapped back with the members' mean mean and mean std, so a score keeps a cosine-like scale for the signals
    (a positive affine map: the ranking is that of the averaged z). Returns (R, Hp, Wp) float32; -inf stays -inf."""
    member = np.asarray(member)
    M = int(member.max()) + 1
    R = len(scores) // M
    z, mu, sd = [], [], []
    for m in range(M):
        s = scores[m * R:(m + 1) * R]
        fin = np.isfinite(s)
        n = np.maximum(fin.sum(axis=(1, 2)), 1)
        mean = np.where(fin, s, 0.0).sum(axis=(1, 2)) / n
        var = np.where(fin, (s - mean[:, None, None]) ** 2, 0.0).sum(axis=(1, 2)) / n
        std = np.sqrt(np.maximum(var, 1e-12))
        z.append(np.where(fin, (s - mean[:, None, None]) / std[:, None, None], -np.inf))
        mu.append(mean)
        sd.append(std)
    zbar = np.mean(z, axis=0)                                           # -inf wherever any member is -inf
    out = zbar * np.mean(sd, axis=0)[:, None, None] + np.mean(mu, axis=0)[:, None, None]
    return np.where(np.isfinite(zbar), out, -np.inf).astype(np.float32)


def _union_peaks(scores: np.ndarray, pol: np.ndarray, radius_cells: float, k: int) -> list:
    """[(y, x, canvas index)]: NMS per polarity, interleaved round by round (by score within a round),
    a peak within radius_cells of an earlier one skipped, at most k."""
    lists = []
    for p in np.unique(pol):
        rows = np.flatnonzero(pol == p)
        idx = np.argmax(scores[rows], axis=0)
        heat = np.take_along_axis(scores[rows], idx[None], axis=0)[0]
        lists.append([(y, x, int(rows[idx[y, x]]), float(heat[y, x])) for y, x in nms_peaks(heat, radius_cells, k)])
    out = []
    for rnd in range(k):
        for y, x, ci, _ in sorted((lst[rnd] for lst in lists if rnd < len(lst)), key=lambda t: -t[3]):
            if len(out) < k and all((y - a) ** 2 + (x - b) ** 2 > radius_cells ** 2 for a, b, _ in out):
                out.append((y, x, ci))
    return out


def coarse_search(win: SearchWindow, q, ccfg: dict, radius_m: float,
                  device: str | None = None) -> CoarseResult:
    """Steps 3b-3e for one image: correlate all rotations, mask, max over rotations, NMS,
    signals. q: geoloc.coarse.query.QueryFeatures; ccfg: config `coarse`."""
    t0 = time.perf_counter()
    scores, counts = correlate_tiled(win.features, win.valid, q.features, q.valid, device,
                                     ccfg["search"]["fp16"],
                                     ccfg["search"].get("max_window_cells"),
                                     ccfg["search"].get("backend", "conv"))
    t1 = time.perf_counter()
    return search_from_scores(scores, counts, win, q, ccfg, radius_m, t0, t1)


def _nms_k(ccfg: dict) -> int:
    """Peaks to produce: coarse.nms.top_k, or the CFOG pool K when coarse.cfog (mode A) is enabled (geoloc.coarse.cfog_rerank)."""
    if not (ccfg.get("cfog") or {}).get("enabled"):
        return ccfg["nms"]["top_k"]
    from geoloc.coarse.cfog_rerank import pool_size
    return pool_size(ccfg)


def search_from_scores(scores: np.ndarray, counts: np.ndarray, win: SearchWindow, q, ccfg: dict,
                       radius_m: float, t0: float, t1: float) -> CoarseResult:
    """Steps 3c-3e of coarse_search from the correlation output (scores, counts: (R, Hp, Wp)):
    mask, max over rotations, NMS, signals. Split out so an offline evaluator that correlates
    differently (geoloc.coarse.fastcorr) ends in exactly the same code. t0, t1: perf_counter
    stamps before / after the correlation (for the timings)."""
    ok = allowed_mask(win, counts, q.valid.sum(axis=(1, 2)), q.n, radius_m,
                      ccfg["window"]["min_map_overlap"])
    scores = np.where(ok, scores, -np.inf).astype(np.float32)
    if getattr(q, "member", None) is not None:                    # coarse.query.stats ensemble
        scores = ensemble_scores(scores, q.member)
        ok, q = ok[:len(scores)], q.base()
    pol = getattr(q, "polarity", None)
    pol = np.zeros(len(scores), int) if pol is None else np.asarray(pol, int)
    hedged = pol.min() != pol.max()
    merge = ccfg["search"].get("polarity_merge", "max")
    if merge not in POLARITY_MERGES:
        raise ValueError(f"unknown coarse.search.polarity_merge {merge!r}, expected one of {POLARITY_MERGES}")
    rank_scores = _zscored(scores, pol) if hedged and merge == "zmax" else scores
    rot_idx = np.argmax(rank_scores, axis=0)
    heat = np.take_along_axis(scores, rot_idx[None], axis=0)[0]      # raw cosine of the chosen canvas
    allowed = ok.any(axis=0)

    radius_cells = nms_radius_cells(q, ccfg, win.cell_m)
    k = _nms_k(ccfg)
    if hedged and merge == "union":
        yxc = _union_peaks(scores, pol, radius_cells, k)
    else:
        rank_heat = heat if rank_scores is scores else np.take_along_axis(rank_scores, rot_idx[None], axis=0)[0]
        yxc = [(y, x, int(rot_idx[y, x])) for y, x in nms_peaks(rank_heat, radius_cells, k)]
    yx = [(y, x) for y, x, _ in yxc]
    peaks = []
    for rank, (y, x, ci) in enumerate(yxc, 1):
        e, n = placement_centres(win, y, x, q.n)
        peaks.append({"rank": rank, "y": y, "x": x, "e": float(e), "n": float(n),
                      "score": float(scores[ci, y, x]),
                      "rotation_deg": float(q.offsets_deg[ci]), "polarity": int(pol[ci])})
    if yxc:
        top_rows = pol == pol[yxc[0][2]]                          # the curve of the winning polarity
        curve = rotation_curve(scores[top_rows], yx[0], radius_cells)
    else:
        curve = np.full(int((pol == 0).sum()) or len(q.offsets_deg), np.nan)
    sig = coarse_signals(heat, allowed, peaks, curve, ccfg["spread_top_n"], win.cell_m)
    if hedged:
        best = [float(scores[pol == p].max()) for p in (0, 1)]
        sig.update({"best_polarity": float(peaks[0]["polarity"]) if peaks else np.nan,
                    "s1_normal": best[0], "s1_inverted": best[1], "pol_gap": best[1] - best[0]})
    t2 = time.perf_counter()
    return CoarseResult(heat, rot_idx, allowed, peaks, curve, q.offsets_deg, sig, q.n, win,
                        {"correlate_s": t1 - t0, "peaks_s": t2 - t1})


_WHOLE_MAP = {}   # (id of the grid's features, n, stats tag) -> the last whole-map window (same for every image)


def search_window(grid, prior_en, radius_m: float, query_cells: int, ccfg: dict):
    """read_window for the configured region (coarse.search.region). A whole-map window does
    not depend on the prior, so the last one is reused (with this image's prior recorded)."""
    from geoloc.coarse.stats import encoder_of, grid_transform, whiten_window
    from geoloc.coarse.window import read_window

    t = grid_transform(grid, ccfg.get("query") or {}, encoder=encoder_of(ccfg))   # None: coarse.query.stats none
    region = ccfg["search"].get("region", "prior_disc")
    if region != "whole_map":
        return whiten_window(read_window(grid, prior_en, radius_m, query_cells,
                                         ccfg["window"]["margin_m"], region), t)
    key = (id(grid.features), int(query_cells), t.tag if t else None)
    if key not in _WHOLE_MAP:
        _WHOLE_MAP.clear()
        _WHOLE_MAP[key] = whiten_window(read_window(grid, prior_en, radius_m, query_cells,
                                                    ccfg["window"]["margin_m"], region), t)
    win = _WHOLE_MAP[key]
    return dataclasses.replace(win, prior_en=(float(prior_en[0]), float(prior_en[1])))


def coarse_locate(image: np.ndarray, meta_row, camera_cfg: dict, grid, prior_en, ccfg: dict,
                  encoder, radius_m: float, device: str | None = None):
    """Steps 2-3 for one image: query grids (all rotations), map window, search.

    prior_en: the prior (E, N) in the grid's UTM zone; it is also where the camera is placed
    for normalisation (never the truth). Returns (QueryFeatures, CoarseResult | None); None
    when the prior box misses the grid (prior_disc). Timings of every stage are in
    result.timings. coarse.search.region whole_map searches the whole grid.
    """
    from geoloc.coarse.query import build_query
    from geoloc.coarse.stats import encoder_of, grid_transform

    q = build_query(image, meta_row, camera_cfg, ccfg, grid.pca, encoder, grid.epsg, prior_en,
                    grid_transform(grid, ccfg.get("query") or {}, encoder=encoder_of(ccfg)))
    t0 = time.perf_counter()
    win = search_window(grid, prior_en, radius_m, q.n, ccfg)
    t1 = time.perf_counter()
    if win is None:
        return q, None
    res = coarse_search(win, q, ccfg, radius_m, device)
    res.timings = {**q.timings, "window_s": t1 - t0, **res.timings}
    return q, res
