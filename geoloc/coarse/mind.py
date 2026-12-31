"""MIND: Modality Independent Neighbourhood Descriptor (Heinrich et al., Medical Image Analysis 2012), with the conventions of
geoloc.coarse.cfog.cfog so geoloc.coarse.cfog.cfog_scores scores it exactly like CFOG (an alternative re-rank descriptor,
geoloc/coarse/cfog_rerank.py, coarse.rerank.descriptor: mind).

    desc, ok = mind(gray, valid, radius=1, sigma=1.0)                 # (8, H, W) float32, (H, W) bool
    desc, ok = mind_batch(grays, valids, radius=1, sigma=1.0)         # B same-size images in one pass: (B, 8, H, W), (B, H, W)

Per pixel, for the 8 offsets r of the neighbourhood at `radius` px:
    D_r = G_sigma * (I - I(x + r))^2          (Gaussian patch distance, replicate padding)
    V = mean_r D_r, clamped below at 0.001 x its image mean (+ 1e-10)
    MIND_r = exp(-D_r / V), divided by max_r MIND_r, then L2-normalised across the 8 channels (cosine scoring).
Like CFOG: the image is scaled to [0, 1] (uint8 / 255, uint16 / 65535), invalid pixels are filled with the valid mean first, the valid mask
is eroded by the reach radius + ceil(3 sigma) (the array edge counts as invalid) and the descriptor is 0 outside it. MIND compares a
pixel with its neighbours, so it does not depend on the sign of the contrast either.

Ported from Vendetta675's local nano_t8k study (origin/nano-t8k-best 1c0a69d, scripts/local_t8k/mind/mind_desc.py `mind` / `mind_batch`,
docs/LOCAL_T8K_MIND.md); tests/test_mind_rerank.py checks both functions against that file (kept unchanged at its upstream path).
"""

import math

import numpy as np

EPS = 1e-4


def erosion_radius(radius: int, sigma: float) -> int:
    """Pixels a valid pixel must be away from an invalid one: the offset + the Gaussian reach."""
    return int(radius) + int(math.ceil(3.0 * float(sigma)))


def _scale(dtype) -> float:
    return 255.0 if dtype == np.uint8 else (65535.0 if dtype == np.uint16 else 1.0)


def _gauss(sigma: float, dev):
    import torch
    r = int(math.ceil(3.0 * sigma))
    x = torch.arange(-r, r + 1, dtype=torch.float32, device=dev)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum(), r


def _blur(ch, sigma: float):
    import torch.nn.functional as Fn
    if sigma <= 0:
        return ch
    k, r = _gauss(sigma, ch.device)
    c = ch.shape[1]
    ch = Fn.conv2d(Fn.pad(ch, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    return Fn.conv2d(Fn.pad(ch, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)


def _mind_torch(I, V, radius: int, sigma: float):
    """I (B, 1, H, W) float in [0, 1] already mean-filled, V (B, H, W) bool -> (desc (B, 8, H, W), ok (B, H, W)) torch tensors."""
    import torch
    import torch.nn.functional as Fn
    rho = int(radius)
    H, W = I.shape[-2:]
    P = Fn.pad(I, (rho, rho, rho, rho), mode="replicate")
    offs = [(dy, dx) for dy in (-rho, 0, rho) for dx in (-rho, 0, rho) if (dy, dx) != (0, 0)]
    D = torch.cat([(I - P[..., rho + dy:rho + dy + H, rho + dx:rho + dx + W]) ** 2 for dy, dx in offs], dim=1)
    D = _blur(D, sigma)
    Vv = D.mean(dim=1, keepdim=True)
    Vv = torch.maximum(Vv, 0.001 * Vv.mean(dim=(1, 2, 3), keepdim=True) + 1e-10)
    M = torch.exp(-D / Vv)
    M = M / (M.max(dim=1, keepdim=True).values + 1e-8)
    M = M / torch.sqrt((M ** 2).sum(dim=1, keepdim=True) + EPS)
    rr = erosion_radius(rho, sigma)
    inv = Fn.pad((~V)[:, None].float(), (rr, rr, rr, rr), value=1.0)              # outside the array = invalid
    ok = Fn.max_pool2d(inv, kernel_size=2 * rr + 1, stride=1)[:, 0] == 0
    return M * ok[:, None].float(), ok


def _device(device):
    import torch
    return device or ("cuda" if torch.cuda.is_available() else "cpu")


def mind_batch(images, valids, radius: int = 1, sigma: float = 1.0, device: str | None = None, as_numpy: bool = True):
    """MIND of B same-size gray images in one pass. images (B, H, W) any numeric dtype (uint8 / uint16 scaled to [0, 1], floats taken
    as they are); valids (B, H, W) bool. Returns (desc (B, 8, H, W) float32, ok (B, H, W) bool), numpy (as_numpy) or torch on the device."""
    import torch
    arr = np.asarray(images)
    if arr.ndim != 3:
        raise ValueError(f"mind_batch needs (B, H, W) images, got shape {arr.shape}")
    v = np.asarray(valids, bool)
    if v.shape != arr.shape:
        raise ValueError(f"valids {v.shape} do not match the images {arr.shape}")
    dev = _device(device)
    with torch.inference_mode():
        I = torch.from_numpy(np.ascontiguousarray(arr.astype(np.float32) / _scale(arr.dtype))).to(dev)
        V = torch.from_numpy(np.ascontiguousarray(v)).to(dev)
        nv = V.sum(dim=(1, 2))
        mean = (I * V).sum(dim=(1, 2)) / nv.clamp(min=1)
        I = torch.where(V | (nv == 0)[:, None, None], I, mean[:, None, None])[:, None]   # no hard border for the differences
        desc, ok = _mind_torch(I, V, radius, sigma)
        if as_numpy:
            return desc.cpu().numpy(), ok.cpu().numpy()
        return desc, ok


def mind(image, valid=None, radius: int = 1, sigma: float = 1.0, device: str | None = None):
    """MIND of one gray image (H, W); valid (H, W) bool (None: all valid). Returns (desc (8, H, W) float32, ok (H, W) bool) like
    geoloc.coarse.cfog.cfog: desc is exactly 0 where ok is False."""
    img = np.asarray(image)
    if img.ndim != 2:
        raise ValueError(f"mind needs a gray image (H, W), got shape {img.shape}")
    v = np.ones(img.shape, bool) if valid is None else np.asarray(valid, bool)
    d, o = mind_batch(img[None], v[None], radius, sigma, device)
    return d[0], o[0]
