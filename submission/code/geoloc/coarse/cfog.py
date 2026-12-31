"""CFOG: dense oriented-gradient channels, folded to 0-180 deg, matched by correlation (no training).

    desc, ok = cfog(gray, valid, n_orient=9, sigma_px=0.8)       # (n_orient, H, W) float32, (H, W) bool
    scores, counts = cfog_scores(q_desc, q_ok, w_desc, w_ok)     # masked mean per-pixel dot product, every placement

Ye, Shan, Bruzzone, Shen, "Fast and Robust Matching for Multimodal Remote Sensing Image Registration",
IEEE TGRS 2019 (reference code: github.com/yeyuanxin110/CFOG, MATLAB).

What it computes (per pixel):
    1. gradients with the [-1, 0, 1] filter (gx, gy; replicate padding at the array edge);
    2. for each orientation theta_k = k pi / n_orient (k = 0 .. n_orient - 1): |gx cos theta_k + gy sin theta_k|.
       The absolute value folds the orientation to 0-180 deg: a contrast reversal (an inverted photo, a
       vegetation / water pixel that is bright in one band and dark in the other) gives the SAME channels;
    3. Gaussian smoothing in space (sigma_px), then the [1, 2, 1] / 4 filter across the orientation axis,
       circular (0 deg and 180 deg are the same orientation);
    4. L2 normalisation across the channels at every pixel (a small eps keeps flat pixels from being blown up).
Matching = the same masked mean-cosine placement score as the DINOv2 grids (geoloc.coarse.search.correlate):
sum over the cells valid in both of <q, w> / their count, so scores are comparable across placements.

Validity: the descriptor is 0 where the input is invalid, and the valid mask is eroded by the reach of the
gradient + Gaussian (1 + ceil(3 sigma) px; the array edge counts as invalid), so the artificial edge of a
rotated canvas or of the map border never contributes. Invalid pixels are filled with the valid mean before
the gradients so a hard border does not leak a large gradient into valid pixels through the filters.

Deviations from the reference (the reference descriptor's source is P-code / MEX in the repository, so only its
interface and defaults could be read: nOrient 9, sigma 0.8, L2 normalisation in the C version; the filters below
are the ones the paper describes):
  - the exact kernel size, border padding and epsilon of the reference are not visible; here: radius ceil(3 sigma)
    Gaussian, replicate padding, eps 1e-4 on the squared norm for an image in [0, 1];
  - the reference takes a whole image; this module adds the validity mask and its erosion (needed for rotated
    query canvases and the map border);
  - integer images are scaled to [0, 1] first (so eps has a fixed meaning); the reference uses single precision on
    the raw values.
"""

import math

import numpy as np

EPS = 1e-4


def erosion_radius(sigma_px: float) -> int:
    """Pixels a valid pixel must be away from an invalid one: 1 (the [-1, 0, 1] gradient) + the Gaussian reach."""
    return 1 + int(math.ceil(3.0 * float(sigma_px)))


def _device(device):
    import torch
    return device or ("cuda" if torch.cuda.is_available() else "cpu")


def _gauss(sigma: float):
    import torch
    r = int(math.ceil(3.0 * sigma))
    x = torch.arange(-r, r + 1, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def cfog(image: np.ndarray, valid: np.ndarray | None = None, n_orient: int = 9, sigma_px: float = 0.8,
         eps: float = EPS, device: str | None = None):
    """CFOG descriptor of a gray image. image (H, W), any numeric dtype (uint8 / uint16 scaled to [0, 1]);
    valid (H, W) bool (None: all valid). Returns (desc (n_orient, H, W) float32, ok (H, W) bool) with ok the eroded
    valid mask; desc is exactly 0 where ok is False."""
    import torch
    import torch.nn.functional as Fn

    img = np.asarray(image)
    if img.ndim != 2:
        raise ValueError(f"cfog needs a gray image (H, W), got shape {img.shape}")
    scale = 255.0 if img.dtype == np.uint8 else (65535.0 if img.dtype == np.uint16 else 1.0)
    v = np.ones(img.shape, bool) if valid is None else np.asarray(valid, bool)
    if v.shape != img.shape:
        raise ValueError(f"valid {v.shape} does not match the image {img.shape}")
    dev = _device(device)
    with torch.inference_mode():
        I = torch.from_numpy(np.ascontiguousarray(img.astype(np.float32) / scale)).to(dev)
        V = torch.from_numpy(np.ascontiguousarray(v)).to(dev)
        if V.any():
            I = torch.where(V, I, I[V].mean())                       # no hard border for the gradient filter
        P = Fn.pad(I[None, None], (1, 1, 1, 1), mode="replicate")
        gx = P[..., 1:-1, 2:] - P[..., 1:-1, :-2]                    # [-1, 0, 1] along x
        gy = P[..., 2:, 1:-1] - P[..., :-2, 1:-1]                    # [-1, 0, 1] along y
        th = torch.arange(n_orient, dtype=torch.float32, device=dev) * (math.pi / n_orient)
        ch = (gx * torch.cos(th)[None, :, None, None] + gy * torch.sin(th)[None, :, None, None]).abs()   # (1, n, H, W)
        if sigma_px > 0:
            k = _gauss(float(sigma_px)).to(dev)
            r = (len(k) - 1) // 2
            ch = Fn.conv2d(Fn.pad(ch, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1).repeat(n_orient, 1, 1, 1), groups=n_orient)
            ch = Fn.conv2d(Fn.pad(ch, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1).repeat(n_orient, 1, 1, 1), groups=n_orient)
        if n_orient > 1:                                             # [1, 2, 1] / 4 across orientation, circular
            ch = 0.25 * (torch.roll(ch, 1, dims=1) + 2.0 * ch + torch.roll(ch, -1, dims=1))
        ch = ch / torch.sqrt((ch ** 2).sum(dim=1, keepdim=True) + eps)
        rr = erosion_radius(sigma_px)
        inv = Fn.pad((~V)[None, None].float(), (rr, rr, rr, rr), value=1.0)      # outside the array = invalid
        ok = Fn.max_pool2d(inv, kernel_size=2 * rr + 1, stride=1)[0, 0] == 0
        ch = ch[0] * ok[None].float()
        return ch.cpu().numpy(), ok.cpu().numpy()


def cfog_scores(q_desc: np.ndarray, q_ok: np.ndarray, w_desc: np.ndarray, w_ok: np.ndarray,
                device: str | None = None, backend: str = "conv"):
    """Placement scores of one or several query descriptors over a window descriptor.

    q_desc (n_orient, h, w) or (R, n_orient, h, w); q_ok the matching (h, w) / (R, h, w) masks; w_desc (n_orient, H, W),
    w_ok (H, W). Returns (scores, counts), (R, H - h + 1, W - w + 1) float32: scores = sum over the pixels valid in
    both of <q, w> / their count (0 where the count is 0), the DINOv2 placement score on pixels. backend: conv | fft
    (geoloc.coarse.search.correlate)."""
    from geoloc.coarse.search import correlate
    q = np.asarray(q_desc, np.float32)
    qo = np.asarray(q_ok, bool)
    if q.ndim == 3:
        q, qo = q[None], qo[None]
    qf = np.ascontiguousarray(q.transpose(0, 2, 3, 1))               # (R, h, w, D)
    wf = np.ascontiguousarray(np.asarray(w_desc, np.float32).transpose(1, 2, 0))
    return correlate(wf, np.asarray(w_ok, bool), qf, qo, _device(device), backend=backend)
