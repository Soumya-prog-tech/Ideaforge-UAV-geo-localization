"""Dense multimodal descriptors with the conventions of geoloc.coarse.cfog.cfog (image scaled to [0, 1], invalid pixels filled with the
valid mean before filtering, per-pixel L2 normalisation, valid mask eroded by the filter reach, descriptor 0 outside it), so they can be
scored by geoloc.coarse.cfog.cfog_scores exactly like CFOG.

sfoc  Steerable Filters of first- and second-Order Channels (Ye et al., the CFOG authors' successor): oriented first derivative
      |cos t gx + sin t gy| and oriented second derivative |cos^2 t gxx + 2 cos t sin t gxy + sin^2 t gyy| of the Gaussian-smoothed image
      (derivative scale sigma_d), n_orient each; each family scaled to unit mean energy, spatial Gaussian (sigma_px) and circular [1,2,1]/4
      across orientation per family, concatenated (2 n_orient channels), L2 per pixel.
mind  Modality Independent Neighbourhood Descriptor (Heinrich et al. 2012): for offsets r in the 8-neighbourhood at radius rho,
      D_r = G_sigma_p * (I - I(x + r))^2, V = mean_r D_r, MIND_r = exp(-D_r / V), divided by max_r; then L2 per pixel (cosine scoring).
"""
import math

import numpy as np
import torch
import torch.nn.functional as Fn

EPS = 1e-4
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def _gauss(sigma):
    r = int(math.ceil(3.0 * sigma))
    x = torch.arange(-r, r + 1, dtype=torch.float32, device=DEV)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum(), r


def _blur(ch, sigma):
    if sigma <= 0:
        return ch
    k, r = _gauss(sigma)
    c = ch.shape[1]
    ch = Fn.conv2d(Fn.pad(ch, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    return Fn.conv2d(Fn.pad(ch, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)


def _prep(image, valid):
    img = np.asarray(image, np.float32)
    scale = 255.0 if np.asarray(image).dtype == np.uint8 else (65535.0 if np.asarray(image).dtype == np.uint16 else 1.0)
    v = np.ones(img.shape, bool) if valid is None else np.asarray(valid, bool)
    I = torch.from_numpy(np.ascontiguousarray(img / scale)).to(DEV)
    V = torch.from_numpy(np.ascontiguousarray(v)).to(DEV)
    if V.any():
        I = torch.where(V, I, I[V].mean())
    return I[None, None], V


def _finish(ch, V, rr):
    ch = ch / torch.sqrt((ch ** 2).sum(dim=1, keepdim=True) + EPS)
    inv = Fn.pad((~V)[None, None].float(), (rr, rr, rr, rr), value=1.0)
    ok = Fn.max_pool2d(inv, kernel_size=2 * rr + 1, stride=1)[0, 0] == 0
    return (ch[0] * ok[None].float()).cpu().numpy(), ok.cpu().numpy()


def _orient_smooth(ch):
    return 0.25 * (torch.roll(ch, 1, dims=1) + 2.0 * ch + torch.roll(ch, -1, dims=1))


@torch.inference_mode()
def sfoc(image, valid=None, n_orient=9, sigma_px=1.45, sigma_d=1.0, w2=1.0):
    I, V = _prep(image, valid)
    S = _blur(I, sigma_d)
    P = Fn.pad(S, (1, 1, 1, 1), mode="replicate")
    gx = 0.5 * (P[..., 1:-1, 2:] - P[..., 1:-1, :-2])
    gy = 0.5 * (P[..., 2:, 1:-1] - P[..., :-2, 1:-1])
    gxx = P[..., 1:-1, 2:] - 2 * S + P[..., 1:-1, :-2]
    gyy = P[..., 2:, 1:-1] - 2 * S + P[..., :-2, 1:-1]
    gxy = 0.25 * (P[..., 2:, 2:] - P[..., 2:, :-2] - P[..., :-2, 2:] + P[..., :-2, :-2])
    th = torch.arange(n_orient, dtype=torch.float32, device=DEV) * (math.pi / n_orient)
    c, s = torch.cos(th)[None, :, None, None], torch.sin(th)[None, :, None, None]
    f1 = (gx * c + gy * s).abs()
    f2 = (gxx * c * c + 2 * gxy * c * s + gyy * s * s).abs()
    vm = V[None, None].expand_as(f1)
    f1 = f1 / (f1[vm].mean() + 1e-8)
    f2 = w2 * f2 / (f2[vm].mean() + 1e-8)
    f1, f2 = _orient_smooth(_blur(f1, sigma_px)), _orient_smooth(_blur(f2, sigma_px))
    rr = 2 + int(math.ceil(3 * sigma_d)) + int(math.ceil(3 * sigma_px))
    return _finish(torch.cat([f1, f2], dim=1), V, rr)


@torch.inference_mode()
def mind(image, valid=None, rho=1, sigma_p=1.0):
    I, V = _prep(image, valid)
    offs = [(dy, dx) for dy in (-rho, 0, rho) for dx in (-rho, 0, rho) if (dy, dx) != (0, 0)]
    P = Fn.pad(I, (rho, rho, rho, rho), mode="replicate")
    H, W = I.shape[-2:]
    D = torch.cat([_blur((I - P[..., rho + dy:rho + dy + H, rho + dx:rho + dx + W]) ** 2, sigma_p) for dy, dx in offs], dim=1)
    Vv = D.mean(dim=1, keepdim=True)
    Vv = torch.clamp(Vv, min=0.001 * float(Vv.mean()) + 1e-10)
    M = torch.exp(-D / Vv)
    M = M / (M.max(dim=1, keepdim=True).values + 1e-8)
    rr = rho + int(math.ceil(3 * sigma_p))
    return _finish(M, V, rr)


@torch.inference_mode()
def cfog_osmooth(image, valid=None, n_orient=12, sigma_px=1.45, osig_deg=20.0):
    """geoloc.coarse.cfog.cfog with a wider orientation smoothing: a circular Gaussian of osig_deg degrees across the orientation bins
    (the repo uses [1, 2, 1] / 4 of one bin whatever n_orient is), so finer bins keep roughly the same rotation tolerance."""
    I, V = _prep(image, valid)
    P = Fn.pad(I, (1, 1, 1, 1), mode="replicate")
    gx = P[..., 1:-1, 2:] - P[..., 1:-1, :-2]
    gy = P[..., 2:, 1:-1] - P[..., :-2, 1:-1]
    th = torch.arange(n_orient, dtype=torch.float32, device=DEV) * (math.pi / n_orient)
    ch = (gx * torch.cos(th)[None, :, None, None] + gy * torch.sin(th)[None, :, None, None]).abs()
    ch = _blur(ch, sigma_px)
    binw = 180.0 / n_orient
    K = max(1, int(math.ceil(3 * osig_deg / binw)))
    w = torch.tensor([math.exp(-0.5 * (k * binw / osig_deg) ** 2) for k in range(-K, K + 1)], device=DEV)
    w = w / w.sum()
    ch = sum(w[i] * torch.roll(ch, k, dims=1) for i, k in enumerate(range(-K, K + 1)))
    return _finish(ch, V, 1 + int(math.ceil(3 * sigma_px)))


@torch.inference_mode()
def mind_batch(images, valids, rho=1, sigma_p=1.0, device=None):
    """mind() for B same-size images in one GPU pass (identical per image). images (B, H, W) float32 in [0, 1], valids (B, H, W) bool.
    Returns torch tensors (desc (B, 8, H, W), ok (B, H, W) bool) on the device."""
    dev = device or DEV
    I = torch.as_tensor(images, dtype=torch.float32).to(dev)
    V = torch.as_tensor(valids, dtype=torch.bool).to(dev)
    nv = V.sum(dim=(1, 2))
    mean = (I * V).sum(dim=(1, 2)) / nv.clamp(min=1)
    I = torch.where(V | (nv == 0)[:, None, None], I, mean[:, None, None])[:, None]
    H, W = I.shape[-2:]
    P = Fn.pad(I, (rho, rho, rho, rho), mode="replicate")
    offs = [(dy, dx) for dy in (-rho, 0, rho) for dx in (-rho, 0, rho) if (dy, dx) != (0, 0)]
    D = torch.cat([(I - P[..., rho + dy:rho + dy + H, rho + dx:rho + dx + W]) ** 2 for dy, dx in offs], dim=1)
    D = _blur(D, sigma_p)
    Vv = D.mean(dim=1, keepdim=True)
    Vv = torch.maximum(Vv, 0.001 * Vv.mean(dim=(1, 2, 3), keepdim=True) + 1e-10)
    M = torch.exp(-D / Vv)
    M = M / (M.max(dim=1, keepdim=True).values + 1e-8)
    M = M / torch.sqrt((M ** 2).sum(dim=1, keepdim=True) + EPS)
    rr = rho + int(math.ceil(3 * sigma_p))
    inv = Fn.pad((~V)[:, None].float(), (rr, rr, rr, rr), value=1.0)
    ok = Fn.max_pool2d(inv, kernel_size=2 * rr + 1, stride=1)[:, 0] == 0
    return M * ok[:, None].float(), ok
