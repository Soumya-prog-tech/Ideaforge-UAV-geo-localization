"""SpectraDINO-T losses. All on L2-normalised patch tokens in the teacher's 384-d space (before
PCA); patches that are not real photo (rotation padding) are excluded everywhere.

    L = L_cos + lambda_nce * L_nce + lambda_cls * L_cls (+ lambda_ccos * L_ccos, default 0)

L_cos   1 - cosine(student patch, teacher patch at the same place).
L_nce   patch-level InfoNCE: positive = the teacher patch at the same place; negatives = every
        other valid teacher patch of the same image plus `n_neg` random valid teacher patches of
        the other images in the batch. Keeps patches distinguishable (a student that only has to
        be "close" collapses towards a blur: EXP-025 showed distinctiveness matters).
L_cls   cosine on the global token. Only with teacher_context "crop": with "full" the teacher's
        global token describes the whole window, not the crop, so it is skipped.
L_ccos  option: 1 - cosine(centre(student), teacher). `centre` is the pipeline's query self-centring
        (geoloc.coarse.query.center_cells): per image subtract the mean of the valid unit vectors,
        re-normalise. The map side is not centred in the pipeline, so the teacher stays raw.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def l2n(x: torch.Tensor) -> torch.Tensor:
    return F.normalize(x, dim=-1)


def masked_mean(x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    v = valid.to(x.dtype)
    return (x * v).sum() / v.sum().clamp_min(1.0)


def center_tokens(f: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Torch twin of geoloc.coarse.query.center_cells (a test checks they agree).

    f (B, N, D) unit vectors, valid (B, N) bool. Per image: subtract the mean of its valid vectors,
    re-normalise each valid one (a vector equal to the mean stays 0); invalid stay 0.
    """
    v = valid.to(f.dtype).unsqueeze(-1)
    mean = (f * v).sum(1, keepdim=True) / v.sum(1, keepdim=True).clamp_min(1.0)
    c = (f - mean) * v
    n = c.norm(dim=-1, keepdim=True)
    return torch.where(n > 1e-12, c / n.clamp_min(1e-12), torch.zeros_like(c))


def cosine_loss(s: torch.Tensor, t: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """s, t (B, N, D) unit vectors, valid (B, N)."""
    return masked_mean(1.0 - (s * t).sum(-1), valid)


def patch_infonce(s: torch.Tensor, t: torch.Tensor, valid: torch.Tensor, scale, n_neg: int = 256,
                  generator: torch.Generator | None = None) -> torch.Tensor:
    """Patch-level InfoNCE (see module doc). s, t (B, N, D) unit vectors, valid (B, N) bool,
    scale = 1 / temperature (float or scalar tensor)."""
    B, N, D = s.shape
    if not bool(valid.any()):
        return s.sum() * 0.0
    inside = torch.einsum("bnd,bmd->bnm", s, t) * scale                # (B, N, N)
    inside = inside.masked_fill(~valid[:, None, :], float("-inf"))     # no invalid teacher patches
    cols = [inside]
    if n_neg > 0 and B > 1:
        flat_valid = valid.reshape(-1).nonzero(as_tuple=True)[0]
        pick = flat_valid[torch.randint(len(flat_valid), (n_neg,), device=s.device, generator=generator)]
        pool = t.reshape(B * N, D)[pick]                               # (M, D) teacher negatives
        outside = torch.einsum("bnd,md->bnm", s, pool) * scale
        same = (pick // N)[None, :] == torch.arange(B, device=s.device)[:, None]   # (B, M)
        cols.append(outside.masked_fill(same[:, None, :], float("-inf")))
    logits = torch.cat(cols, dim=2)[valid]                             # (n_valid, N + M)
    target = torch.arange(N, device=s.device).expand(B, N)[valid]
    return F.cross_entropy(logits, target)


class PatchLosses(nn.Module):
    """Combines the terms; returns the total and a dict of detached terms for logging."""

    def __init__(self, nce_weight: float = 0.5, cls_weight: float = 0.1, ccos_weight: float = 0.0,
                 tau: float = 0.07, learnable_tau: bool = False, n_neg: int = 256):
        super().__init__()
        self.nce_weight, self.cls_weight, self.ccos_weight = nce_weight, cls_weight, ccos_weight
        self.n_neg = n_neg
        log_scale = torch.tensor(math.log(1.0 / tau))
        if learnable_tau:
            self.log_scale = nn.Parameter(log_scale)
        else:
            self.register_buffer("log_scale", log_scale)

    @property
    def scale(self) -> torch.Tensor:
        return self.log_scale.clamp(max=math.log(100.0)).exp()

    def forward(self, s_patches, t_patches, valid, s_cls=None, t_cls=None, generator=None):
        """s_patches, t_patches (B, h, w, D); valid (B, h, w) bool; cls (B, D) or None."""
        B, h, w, D = s_patches.shape
        s = l2n(s_patches.float().reshape(B, h * w, D))
        t = l2n(t_patches.float().reshape(B, h * w, D))
        v = valid.reshape(B, h * w)
        terms = {"cos": cosine_loss(s, t, v)}
        total = terms["cos"]
        if self.nce_weight > 0:
            terms["nce"] = patch_infonce(s, t, v, self.scale, self.n_neg, generator)
            total = total + self.nce_weight * terms["nce"]
        if self.cls_weight > 0 and s_cls is not None and t_cls is not None:
            terms["cls"] = (1.0 - (l2n(s_cls.float()) * l2n(t_cls.float())).sum(-1)).mean()
            total = total + self.cls_weight * terms["cls"]
        if self.ccos_weight > 0:
            terms["ccos"] = cosine_loss(center_tokens(s, v), t, v)
            total = total + self.ccos_weight * terms["ccos"]
        terms = {k: float(x.detach()) for k, x in terms.items()}
        terms["total"] = float(total.detach())
        return total, terms
