"""Feature network of the pose refiner: MobileOne-S0 encoder (first 3 stages) + U-Net decoder [128, 64, 32], per level a 32-dim
L2-normalised descriptor and a 1-channel confidence (sigmoid). Trained from scratch; no external weights.

    net = RefineNet(in_ch=1)                      # thermal and PAN are single-channel; one network for both (shared weights)
    levels = net(x)                               # x (B, 1, H, W), H and W multiples of 8
    # levels[l] = (F (B, 32, H / s, W / s), conf (B, 1, H / s, W / s)) with stride s = 2 ** l: level 0 = full resolution, 2 = 1/4
    fused = reparameterize(net)                   # eval-mode copy with every MobileOne block folded into one conv (for ONNX / TensorRT)

Sources (written here, no code copied):
- MobileOne: Vasu et al., "MobileOne: An Improved One millisecond Mobile Backbone", CVPR 2023 (arXiv 2206.04040). Block (Fig. 3): a
  depthwise k x k stage then a pointwise 1 x 1 stage; each is the sum of `branches` conv-BN branches, a 1 x 1 conv-BN "scale" branch (k > 1
  only) and a BN identity branch (when shapes allow), then ReLU. At inference the branches fold into one conv with bias (Sec. 3.1).
  S0 (Table 7): width multipliers (0.75, 1.0, 1.0, 2.0), blocks per stage (2, 8, 10, 1), 4 conv branches (trivial over-parameterisation k
  = 4); the stem is one 3 x 3 stride-2 block with a single branch, 3 -> min(64, 64 x 0.75) = 48 channels. The first three stages used here
  (stem, stage 1, stage 2) give strides 2, 4, 8 with 48, 48, 128 channels: the same as PiLoT's segmentation_models_pytorch
  `mobileone_s0` with encoder_depth 3 (train:configs/train/train_Aero_seq_pilot_fusion_crop_512.yaml).
- Decoder: the U-Net decoder layout of segmentation_models_pytorch (UnetDecoder / DecoderBlock: nearest x2 upsampling, concatenation with
  the skip, two 3 x 3 conv-BN-ReLU) with decoder_channels [128, 64, 32], as PiLoT's BackboneUnet (train:models/backbone_unet_fusion.py);
  heads as PiLoT: 3 x 3 conv to 32 dims, 1 x 1 conv + sigmoid for the confidence; descriptors L2-normalised over channels.
Pixel mapping: a stride-s level pixel i is centred on full-resolution pixel s * i (3 x 3 stride-2 convs with padding 1); the solver maps
full-resolution pixel p to level pixel p / s (geoloc.refine.lm). Query and reference go through the same network and the same mapping.
"""

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

S0 = {"widths": (0.75, 1.0, 1.0, 2.0), "blocks": (2, 8, 10, 1), "branches": 4}


def conv_bn(cin: int, cout: int, k: int, stride: int, padding: int, groups: int = 1) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, k, stride, padding, groups=groups, bias=False), nn.BatchNorm2d(cout))


def _fuse(kernel: torch.Tensor, bn: nn.BatchNorm2d) -> tuple:
    """Kernel and bias of conv(kernel) followed by BN (eval statistics)."""
    std = (bn.running_var + bn.eps).sqrt()
    g = bn.weight / std
    return kernel * g.reshape(-1, 1, 1, 1), bn.bias - bn.running_mean * g


class MobileOneBlock(nn.Module):
    """One re-parameterisable conv: sum of `branches` k x k conv-BN, a 1 x 1 conv-BN (k > 1) and a BN identity (cin == cout, stride 1),
    then ReLU. reparameterize() folds all branches into one conv with bias (eval-mode statistics)."""

    def __init__(self, cin: int, cout: int, k: int, stride: int, padding: int, groups: int = 1, branches: int = 1):
        super().__init__()
        self.cin, self.cout, self.k, self.stride, self.padding, self.groups = cin, cout, k, stride, padding, groups
        self.skip = nn.BatchNorm2d(cin) if cout == cin and stride == 1 else None
        self.scale = conv_bn(cin, cout, 1, stride, 0, groups) if k > 1 else None
        self.convs = nn.ModuleList([conv_bn(cin, cout, k, stride, padding, groups) for _ in range(branches)])
        self.fused = None
        self.act = nn.ReLU(inplace=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fused is not None:
            return self.act(self.fused(x))
        out = self.skip(x) if self.skip is not None else 0.0
        if self.scale is not None:
            out = out + self.scale(x)
        for c in self.convs:
            out = out + c(x)
        return self.act(out)

    @torch.no_grad()
    def reparameterize(self) -> None:
        k, b = 0.0, 0.0
        for c in self.convs:
            kk, bb = _fuse(c[0].weight, c[1])
            k, b = k + kk, b + bb
        if self.scale is not None:
            kk, bb = _fuse(self.scale[0].weight, self.scale[1])
            p = self.k // 2
            k, b = k + F.pad(kk, [p, p, p, p]), b + bb
        if self.skip is not None:
            per = self.cin // self.groups
            ident = torch.zeros(self.cin, per, self.k, self.k, dtype=self.convs[0][0].weight.dtype, device=self.convs[0][0].weight.device)
            for i in range(self.cin):
                ident[i, i % per, self.k // 2, self.k // 2] = 1.0
            kk, bb = _fuse(ident, self.skip)
            k, b = k + kk, b + bb
        conv = nn.Conv2d(self.cin, self.cout, self.k, self.stride, self.padding, groups=self.groups, bias=True).to(k.device, k.dtype)
        conv.weight.copy_(k)
        conv.bias.copy_(b)
        self.fused = conv
        self.skip, self.scale, self.convs = None, None, nn.ModuleList()


class MobileOneS0Encoder(nn.Module):
    """Stem + stages 1 and 2 of MobileOne-S0: features at strides 2, 4, 8 (48, 48, 128 channels)."""

    def __init__(self, in_ch: int = 1, cfg: dict = S0):
        super().__init__()
        w, n, br = cfg["widths"], cfg["blocks"], cfg["branches"]
        c0 = min(64, int(64 * w[0]))
        self.stem = MobileOneBlock(in_ch, c0, 3, 2, 1, branches=1)
        self.stage1, c1 = self._stage(c0, int(64 * w[0]), n[0], br)
        self.stage2, c2 = self._stage(c1, int(128 * w[1]), n[1], br)
        self.out_channels = (c0, c1, c2)

    @staticmethod
    def _stage(cin: int, cout: int, blocks: int, br: int) -> tuple:
        layers = []
        for i in range(blocks):
            s = 2 if i == 0 else 1
            layers += [MobileOneBlock(cin, cin, 3, s, 1, groups=cin, branches=br),       # depthwise
                       MobileOneBlock(cin, cout, 1, 1, 0, branches=br)]                  # pointwise
            cin = cout
        return nn.Sequential(*layers), cout

    def forward(self, x: torch.Tensor) -> list:
        f1 = self.stem(x)
        f2 = self.stage1(f1)
        f3 = self.stage2(f2)
        return [f1, f2, f3]


class DecoderBlock(nn.Module):
    def __init__(self, cin: int, cskip: int, cout: int):
        super().__init__()
        self.conv1 = nn.Sequential(nn.Conv2d(cin + cskip, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU())
        self.conv2 = nn.Sequential(nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU())

    def forward(self, x: torch.Tensor, skip: torch.Tensor | None) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        if skip is not None:
            x = torch.cat([x, skip], 1)
        return self.conv2(self.conv1(x))


class RefineNet(nn.Module):
    """Encoder + U-Net decoder + per-level heads. forward(x) -> [(F_0, c_0), (F_1, c_1), (F_2, c_2)], level l at stride 2 ** l."""

    def __init__(self, in_ch: int = 1, decoder: tuple = (128, 64, 32), dim: int = 32):
        super().__init__()
        self.encoder = MobileOneS0Encoder(in_ch)
        e1, e2, e3 = self.encoder.out_channels
        d1, d2, d3 = decoder
        self.dec = nn.ModuleList([DecoderBlock(e3, e2, d1), DecoderBlock(d1, e1, d2), DecoderBlock(d2, 0, d3)])
        # decoder outputs: d1 at stride 4 (level 2), d2 at stride 2 (level 1), d3 at stride 1 (level 0)
        self.desc = nn.ModuleList([nn.Conv2d(c, dim, 3, 1, 1) for c in (d3, d2, d1)])
        self.conf = nn.ModuleList([nn.Conv2d(c, 1, 1) for c in (d3, d2, d1)])
        self.dim = dim

    def forward(self, x: torch.Tensor) -> list:
        f1, f2, f3 = self.encoder(x)
        y2 = self.dec[0](f3, f2)          # stride 4
        y1 = self.dec[1](y2, f1)          # stride 2
        y0 = self.dec[2](y1, None)        # stride 1
        out = []
        for lvl, y in enumerate((y0, y1, y2)):
            d = F.normalize(self.desc[lvl](y), dim=1)
            c = torch.sigmoid(self.conf[lvl](y))
            out.append((d, c))
        return out


def reparameterize(net: nn.Module) -> nn.Module:
    """Eval-mode deep copy with every MobileOneBlock folded (same outputs up to float rounding)."""
    m = copy.deepcopy(net).eval()
    for mod in m.modules():
        if isinstance(mod, MobileOneBlock):
            mod.reparameterize()
    return m
