"""Validation metrics for the LWIR student: patch re-identification.

For every valid IR patch, find the most similar teacher RGB patch *in the same image* and ask
whether it is the patch at the same place (top-1) or within one patch of it. This is the property
the coarse search needs: a thermal patch must look most like the map patch under it.

Two variants: raw student features, and "centred" ones (each image's own mean subtracted, as the
pipeline's query self-centring does it; geoloc.coarse.query.center_cells). The teacher side is
never centred (the map is not). Computed in the 384-d teacher space (no PCA: the PCA belongs to a
particular map).
"""

import torch

from geoloc.train.spectradino.losses import center_tokens, l2n


@torch.no_grad()
def reid_counts(s: torch.Tensor, t: torch.Tensor, valid: torch.Tensor, centred: bool = False) -> dict:
    """One image. s, t (h, w, D) tokens; valid (h, w) bool.
    Returns {"n": valid patches, "top1": exact hits, "within1": hits within Chebyshev distance 1}."""
    h, w, D = s.shape
    v = valid.reshape(1, h * w)
    sf = l2n(s.float().reshape(1, h * w, D))
    tf = l2n(t.float().reshape(h * w, D))
    if centred:
        sf = center_tokens(sf, v)
    idx = v[0].nonzero(as_tuple=True)[0]
    if len(idx) == 0:
        return {"n": 0, "top1": 0, "within1": 0}
    sim = sf[0][idx] @ tf[idx].T                               # (n, n): valid patches only
    pred = idx[sim.argmax(1)]
    py, px = torch.div(pred, w, rounding_mode="floor"), pred % w
    ty, tx = torch.div(idx, w, rounding_mode="floor"), idx % w
    cheb = torch.maximum((py - ty).abs(), (px - tx).abs())
    return {"n": int(len(idx)), "top1": int((cheb == 0).sum()), "within1": int((cheb <= 1).sum())}


def add_counts(acc: dict, c: dict) -> dict:
    for k, v in c.items():
        acc[k] = acc.get(k, 0) + v
    return acc


def rates(c: dict) -> dict:
    n = max(c.get("n", 0), 1)
    return {"top1": c.get("top1", 0) / n, "within1": c.get("within1", 0) / n, "n_patches": c.get("n", 0)}
