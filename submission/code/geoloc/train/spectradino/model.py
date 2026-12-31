"""SpectraDINO-T model: the frozen DINOv2 teacher (the map's encoder) and the LWIR student.

Idea credit: PR #20 (`spectradino` branch, teammate's fork), after "SpectraDINO" (arXiv 2605.02258):
distil a frozen RGB DINOv2 into a thermal student. No code from that PR is reused; this is a
smaller version built for our map-feature space.

Teacher = exactly the encoder that built the stored map features (geoloc.offline.features.
Dinov2Encoder): `dinov2_vits14_reg`, final-layer patch tokens (x_norm_patchtokens, CLS and the 4
registers dropped), ImageNet mean/std, fp16 on CUDA.

Student = a copy of the same ViT-S/14-reg with
  * a 1-channel patch embedding ("LWIR stem"). It takes the grey image scaled to [0, 1] and has the
    teacher's ImageNet normalisation folded into its weights (see `fold_patch_embed`), so at step 0
    student(grey) equals teacher(grey replicated to 3 channels) up to float error (the baseline);
  * LoRA (own implementation, no peft) on qkv + MLP (fc1, fc2) of every block; optionally the last
    N blocks fully trainable.
`merge_and_export` folds LoRA into the weights and saves a plain ViT state dict, so inference (and
ONNX / TensorRT later) needs no LoRA code.
"""

import copy
import hashlib
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)   # same as geoloc.offline.features (a test checks it)
IMAGENET_STD = (0.229, 0.224, 0.225)
LUMA = (0.299, 0.587, 0.114)            # Rec.601, as geoloc.offline.map_prep (gray map store)
MERGED_FORMAT = "spectradino_t_merged_v1"
DEFAULT_TARGETS = ("qkv", "fc1", "fc2")


# ---- loading the DINOv2 backbone (same source as Dinov2Encoder) ------------------------------

def _hub_local(model_cfg: dict) -> Path:
    return Path(torch.hub.get_dir()) / (model_cfg["repo"].replace("/", "_") + "_main")


def load_dinov2(model_cfg: dict, pretrained: bool = True) -> nn.Module:
    """The DINOv2 ViT of `features.model` (repo, name), from the local hub cache if present
    (works offline), else from GitHub. pretrained=False builds the architecture only."""
    local = _hub_local(model_cfg)
    kw = {} if pretrained else {"pretrained": False}
    if local.exists():
        return torch.hub.load(str(local), model_cfg["name"], source="local", **kw)
    return torch.hub.load(model_cfg["repo"], model_cfg["name"], trust_repo=True, **kw)


def teacher_weights_file(model_cfg: dict) -> Path | None:
    """The checkpoint file the hub loaded (same lookup as Dinov2Encoder), or None."""
    name = model_cfg["name"]
    pat = f"{name.replace('_reg', '')}_reg*" if "_reg" in name else f"{name}_*"
    found = sorted((Path(torch.hub.get_dir()) / "checkpoints").glob(pat))
    return found[0] if found else None


def teacher_weights_sha256(model_cfg: dict) -> str | None:
    f = teacher_weights_file(model_cfg)
    return hashlib.sha256(f.read_bytes()).hexdigest() if f else None


# ---- teacher ---------------------------------------------------------------------------------

def to_gray3(rgb: torch.Tensor) -> torch.Tensor:
    """(B, 3, H, W) -> luminance replicated to 3 channels (what a gray map store feeds the encoder)."""
    w = torch.tensor(LUMA, dtype=rgb.dtype, device=rgb.device).view(1, 3, 1, 1)
    return (rgb * w).sum(1, keepdim=True).expand(-1, 3, -1, -1)


class Teacher(nn.Module):
    """Frozen DINOv2 as the map side uses it. Input (B, 3, H, W) float in [0, 1] (RGB)."""

    def __init__(self, model_cfg: dict, device=None, fp16: bool = True):
        super().__init__()
        device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.vit = load_dinov2(model_cfg).to(device).eval()
        for p in self.vit.parameters():
            p.requires_grad_(False)
        self.fp16 = bool(fp16 and device.type == "cuda")
        if self.fp16:
            self.vit = self.vit.half()
        self.patch_px = int(model_cfg["patch_px"])
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1))

    @torch.no_grad()
    def forward(self, rgb01: torch.Tensor) -> dict:
        x = (rgb01.float() - self.mean) / self.std
        x = x.half() if self.fp16 else x
        out = self.vit.forward_features(x)
        b, _, h, w = x.shape
        p = out["x_norm_patchtokens"].float().reshape(b, h // self.patch_px, w // self.patch_px, -1)
        return {"patches": p, "cls": out["x_norm_clstoken"].float()}

    def train(self, mode: bool = True):   # always eval
        return super().train(False)


# ---- LoRA ------------------------------------------------------------------------------------

class LoRALinear(nn.Module):
    """y = base(x) + scale * (x A^T) B^T, with A (r, in) random, B (out, r) zero (starts as the base)."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        self.base, self.rank, self.scale = base, int(rank), float(alpha) / int(rank)
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(self.drop(x), self.lora_a), self.lora_b) * self.scale

    def merged(self) -> nn.Linear:
        lin = nn.Linear(self.base.in_features, self.base.out_features, self.base.bias is not None)
        w = self.base.weight.detach() + self.scale * (self.lora_b.detach() @ self.lora_a.detach())
        lin.weight = nn.Parameter(w.clone(), requires_grad=False)
        if self.base.bias is not None:
            lin.bias = nn.Parameter(self.base.bias.detach().clone(), requires_grad=False)
        return lin


def add_lora(vit: nn.Module, rank: int, alpha: float, dropout: float = 0.0,
             targets=DEFAULT_TARGETS) -> int:
    """Wrap the Linear layers of every block whose attribute name is in `targets`
    (qkv = attention input, fc1/fc2 = the MLP). Returns how many were wrapped."""
    n = 0
    for blk in vit.blocks:
        for parent in (blk.attn, blk.mlp):
            for name in targets:
                lin = getattr(parent, name, None)
                if isinstance(lin, nn.Linear):
                    setattr(parent, name, LoRALinear(lin, rank, alpha, dropout))
                    n += 1
    return n


def merge_lora(module: nn.Module) -> nn.Module:
    """In place: replace every LoRALinear by a plain Linear with the LoRA folded into its weight."""
    for name, child in list(module.named_children()):
        if isinstance(child, LoRALinear):
            setattr(module, name, child.merged())
        else:
            merge_lora(child)
    return module


# ---- the 1-channel stem ----------------------------------------------------------------------

def fold_patch_embed(conv3: nn.Conv2d, mean=IMAGENET_MEAN, std=IMAGENET_STD) -> nn.Conv2d:
    """1-channel patch embedding equivalent to `conv3` applied to normalised grey x 3.

    The teacher computes conv3((g - m_c) / s_c per channel c). The patch conv has no padding and
    stride = kernel, so this is linear in g: weights W' = sum_c W_c / s_c and bias
    b' = b - sum_c (m_c / s_c) * sum(W_c). The result takes g in [0, 1] directly (ImageNet
    normalisation is inside), which is the summed-RGB-weights initialisation, exact.
    """
    w = conv3.weight.detach().double()                        # (D, 3, p, p)
    m = torch.tensor(mean, dtype=torch.double, device=w.device)
    s = torch.tensor(std, dtype=torch.double, device=w.device)
    w1 = (w / s.view(1, 3, 1, 1)).sum(1, keepdim=True)        # (D, 1, p, p)
    b = conv3.bias.detach().double() - (w.sum((2, 3)) * (m / s)).sum(1)
    conv1 = nn.Conv2d(1, w.shape[0], conv3.kernel_size, conv3.stride, conv3.padding)
    conv1.weight = nn.Parameter(w1.float().clone())
    conv1.bias = nn.Parameter(b.float().clone())
    return conv1


# ---- student ---------------------------------------------------------------------------------

class SpectraDinoStudent(nn.Module):
    """LWIR student. forward(x (B, 1, H, W) grey in [0, 1]) -> {"patches": (B, H/14, W/14, 384), "cls"}."""

    def __init__(self, model_cfg: dict, rank: int = 16, alpha: float = 16, dropout: float = 0.0,
                 targets=DEFAULT_TARGETS, unfreeze_last: int = 0):
        super().__init__()
        self.model_cfg = dict(model_cfg)
        self.patch_px = int(model_cfg["patch_px"])
        self.vit = load_dinov2(model_cfg)
        for p in self.vit.parameters():
            p.requires_grad_(False)
        self.vit.patch_embed.proj = fold_patch_embed(self.vit.patch_embed.proj)   # trainable
        n_blocks = len(self.vit.blocks)
        for blk in self.vit.blocks[n_blocks - int(unfreeze_last):] if unfreeze_last else []:
            for p in blk.parameters():
                p.requires_grad_(True)
        self.lora_cfg = {"rank": int(rank), "alpha": float(alpha), "dropout": float(dropout),
                         "targets": list(targets), "unfreeze_last": int(unfreeze_last)}
        add_lora(self.vit, rank, alpha, dropout, targets)   # new LoRA params are trainable

    def forward(self, x: torch.Tensor) -> dict:
        out = self.vit.forward_features(x)
        b, _, h, w = x.shape
        p = out["x_norm_patchtokens"].reshape(b, h // self.patch_px, w // self.patch_px, -1)
        return {"patches": p, "cls": out["x_norm_clstoken"]}

    def trainable_state(self) -> dict:
        """Only what training changes: stem, LoRA and any unfrozen blocks (for checkpoints)."""
        names = {n for n, p in self.named_parameters() if p.requires_grad}
        return {k: v.detach().cpu() for k, v in self.state_dict().items() if k in names}

    def load_trainable(self, state: dict) -> None:
        missing, unexpected = self.load_state_dict(state, strict=False)
        have = set(state)
        need = {n for n, p in self.named_parameters() if p.requires_grad}
        if need - have or unexpected:
            raise ValueError(f"checkpoint does not match the student: missing {sorted(need - have)[:3]}, "
                             f"unexpected {sorted(unexpected)[:3]}")

    def count_params(self) -> tuple[int, int]:
        tot = sum(p.numel() for p in self.parameters())
        return sum(p.numel() for p in self.parameters() if p.requires_grad), tot


# ---- merged export / load --------------------------------------------------------------------

def merged_vit(student: SpectraDinoStudent) -> nn.Module:
    """A copy of the student's ViT with LoRA folded into the weights (a plain 1-channel ViT)."""
    return merge_lora(copy.deepcopy(student.vit)).eval()


def merge_and_export(student: SpectraDinoStudent, path, meta: dict | None = None) -> Path:
    """Merge LoRA into the weights and save a plain ViT state dict (+ 1-channel stem, already
    inside it). load_merged(path) rebuilds the model without any LoRA code."""
    vit = merged_vit(student)
    sd = {k: v.detach().cpu().float() for k, v in vit.state_dict().items()}
    blob = {"format": MERGED_FORMAT,
            "model": {**student.model_cfg, "in_chans": 1, "input": "grey in [0, 1], ImageNet "
                      "normalisation folded into patch_embed.proj"},
            "lora": student.lora_cfg, "state_dict": sd, "meta": dict(meta or {})}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(blob, path)
    return path


def load_merged(path, device=None, fp16: bool = False) -> tuple[nn.Module, dict]:
    """(plain 1-channel ViT in eval mode, the saved blob without the weights). The architecture
    is built without downloading any teacher weights."""
    blob = torch.load(path, map_location="cpu", weights_only=False)
    if blob.get("format") != MERGED_FORMAT:
        raise ValueError(f"{path} is not a merged SpectraDINO-T file (format {blob.get('format')!r})")
    vit = load_dinov2(blob["model"], pretrained=False)
    vit.patch_embed.proj = nn.Conv2d(1, vit.embed_dim, vit.patch_embed.patch_size,
                                     vit.patch_embed.patch_size)
    vit.load_state_dict(blob["state_dict"])
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    vit = vit.to(device).eval()
    for p in vit.parameters():
        p.requires_grad_(False)
    if fp16 and device.type == "cuda":
        vit = vit.half()
    return vit, {k: v for k, v in blob.items() if k != "state_dict"}
