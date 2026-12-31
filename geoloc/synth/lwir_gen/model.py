"""
RGB -> pseudo-LWIR generator network (inference only).

UNet (5 down / 5 up, InstanceNorm, 3 residual blocks at /32) with a frozen DINOv2 ViT-B/14 semantic encoder fused
at the bottleneck and the first decoder stage. Input to the first conv:
  RGB (3) + Sentinel-2 material channels (4: NIR, NDVI, NDWI, available-flag; zeros when not given)
  + condition vector (13, see `condition_vector`).
Layer names match the training code, so training checkpoints load directly.
DINOv2 is not stored in the checkpoint; it is fetched once from torch hub (facebookresearch/dinov2).
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SOURCES = ("nudt", "caltech", "visdrone", "aviid", "dutuav")
N_COND = 8 + len(SOURCES)          # 13
N_S2 = 4
DINO_DIM = 768


def condition_vector(condition="day", hour=None, month=None, source=None):
    """[night, fog, sin/cos/has hour, sin/cos/has month, one-hot source domain]."""
    v = np.zeros(N_COND, np.float32)
    v[0], v[1] = "night" in condition, "fog" in condition
    if hour is not None:
        v[2], v[3], v[4] = math.sin(2 * math.pi * hour / 24), math.cos(2 * math.pi * hour / 24), 1
    if month is not None:
        v[5], v[6], v[7] = math.sin(2 * math.pi * (month - 1) / 12), math.cos(2 * math.pi * (month - 1) / 12), 1
    if source in SOURCES:
        v[8 + SOURCES.index(source)] = 1
    return v


def _block(cin, cout, down=True):
    if down:
        conv = nn.Conv2d(cin, cout, 4, 2, 1, bias=False)
    else:
        conv = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                             nn.Conv2d(cin, cout, 3, 1, 1, bias=False))
    return nn.Sequential(conv, nn.InstanceNorm2d(cout, affine=True), nn.LeakyReLU(0.2, True) if down else nn.ReLU(True))


class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.InstanceNorm2d(c, affine=True), nn.ReLU(True),
                               nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.InstanceNorm2d(c, affine=True))

    def forward(self, x):
        return F.relu(x + self.f(x))


def load_vitb14():
    """DINOv2 ViT-B/14: from the hub code bundled under $TORCH_HOME/hub/facebookresearch_dinov2_main (source="local": no GitHub call,
    the weights from $TORCH_HOME/hub/checkpoints; offline images), else torch hub's GitHub source as before."""
    from pathlib import Path
    local = Path(torch.hub.get_dir()) / "facebookresearch_dinov2_main"
    if (local / "hubconf.py").is_file():
        return torch.hub.load(str(local), "dinov2_vitb14", source="local")
    return torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14", trust_repo=True)


class FrozenDINOv2:
    """Not an nn.Module on purpose: never trained, never saved. Loaded lazily from torch hub."""

    def __init__(self):
        self.model = None
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, rgb):
        if self.model is None:
            self.model = load_vitb14().eval()
            for p in self.model.parameters():
                p.requires_grad_(False)
        if next(self.model.parameters()).device != rgb.device:
            self.model.to(rgb.device)
        b, _, h, w = rgb.shape
        x = ((rgb.float() + 1) / 2 - self.mean.to(rgb.device)) / self.std.to(rgb.device)
        hh, ww = max(14, h // 14 * 14), max(14, w // 14 * 14)
        x = F.interpolate(x, (hh, ww), mode="bilinear", align_corners=False)
        tok = self.model.forward_features(x)["x_norm_patchtokens"]  # (b, n, 768)
        return tok.transpose(1, 2).reshape(b, DINO_DIM, hh // 14, ww // 14).float()


class LWIRGenerator(nn.Module):
    def __init__(self, base=64, dino_proj=256):
        super().__init__()
        ch = [base, base * 2, base * 4, base * 8, base * 8]        # /2 /4 /8 /16 /32
        self.inc = nn.Sequential(nn.Conv2d(3 + N_S2 + N_COND, base, 3, 1, 1), nn.LeakyReLU(0.2, True))
        self.downs = nn.ModuleList()
        c = base
        for co in ch:
            self.downs.append(_block(c, co, down=True))
            c = co
        self.mid = nn.Sequential(ResBlock(c), ResBlock(c), ResBlock(c))
        self.ups = nn.ModuleList()
        skips = [base] + ch[:-1]                                   # resolutions /1 ... /16
        for co, sk in zip(reversed(skips), reversed(skips)):
            self.ups.append(_block(c, co, down=False))
            self.ups.append(nn.Sequential(nn.Conv2d(co + sk, co, 3, 1, 1, bias=False),
                                          nn.InstanceNorm2d(co, affine=True), nn.ReLU(True)))
            c = co
        self.out = nn.Conv2d(c, 1, 3, 1, 1)
        c_mid = base * 8
        self.dino = FrozenDINOv2()
        self.proj = nn.Sequential(nn.Conv2d(DINO_DIM, dino_proj, 1), nn.ReLU(True))
        self.fuse_mid = nn.Sequential(nn.Conv2d(c_mid + dino_proj, c_mid, 1, bias=False),
                                      nn.InstanceNorm2d(c_mid, affine=True), nn.ReLU(True))
        self.fuse_up = nn.Sequential(nn.Conv2d(c_mid + dino_proj, c_mid, 1, bias=False),
                                     nn.InstanceNorm2d(c_mid, affine=True), nn.ReLU(True))

    def forward(self, rgb, cond, s2=None):
        """rgb (b,3,h,w) in [-1,1], h and w multiples of 32; cond (b,13); s2 (b,4,h,w) or None. Returns (b,1,h,w) in [-1,1]."""
        b, _, h, w = rgb.shape
        if s2 is None:
            s2 = torch.zeros(b, N_S2, h, w, device=rgb.device, dtype=rgb.dtype)
        sem = self.proj(self.dino(rgb))
        x = self.inc(torch.cat([rgb, s2, cond[:, :, None, None].expand(b, N_COND, h, w)], 1))
        feats = [x]
        for d in self.downs:
            x = d(x)
            feats.append(x)
        x = feats.pop()
        x = self.fuse_mid(torch.cat([x, F.interpolate(sem, x.shape[-2:], mode="bilinear", align_corners=False)], 1))
        x = self.mid(x)
        for i in range(0, len(self.ups), 2):
            x = self.ups[i](x)
            if i == 0:  # first decoder stage (/16)
                x = self.fuse_up(torch.cat([x, F.interpolate(sem, x.shape[-2:], mode="bilinear", align_corners=False)], 1))
            x = self.ups[i + 1](torch.cat([x, feats.pop()], 1))
        return torch.tanh(self.out(x))
