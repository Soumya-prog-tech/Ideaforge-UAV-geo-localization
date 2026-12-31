"""Verbatim copy of the differentiable deployed chain from geoloc/eval/t1_w384.py (branch pranesh, a6d24cb):
_unit, _centred, coral_cells, pipeline_t_coral. Copied because the bundled nano_t8k code has no geoloc.eval training modules."""
import torch
import torch.nn.functional as F

EPS = 1e-12


def _unit(x):
    return F.normalize(x, dim=-1, eps=EPS)



def _centred(tok, valid, W, b, mean, comp):
    """The first half of pipeline_t: raw tokens -> x' = mu + W (x - mu) + b -> map PCA, L2 -> self-centre, L2. Returns (c, v, cnt)."""
    v = valid[..., None].to(tok.dtype)
    cnt = v.sum(dim=(1, 2), keepdim=True).clamp_min(1.0)
    mu = (tok * v).sum(dim=(1, 2), keepdim=True) / cnt
    x = mu + (tok - mu) @ W.T + b
    z = _unit((x - mean) @ comp.T) * v
    zm = (z * v).sum(dim=(1, 2), keepdim=True) / cnt
    return _unit(z - zm) * v, v, cnt


def coral_cells(c, v, cnt, cm_half, shrink: float, eps: float):
    """coral_frame on self-centred unit cells, differentiable (float64 inside): A = S(C_map)^(1/2) S(C_q)^(-1/2) with S(C) = (1 - s) C + s diag(C),
    C_q the population covariance of the canvas's valid cells (eigenvalues floored at eps^2, as qtransform.coral_matrix), q = unit(c A^T), 0 where invalid.
    c (R, n, n, D), v (R, n, n, 1), cnt (R, 1, 1, 1); cm_half = S(C_map)^(1/2) (D, D) float64."""
    cd, vd, nd = c.double(), v.double(), cnt.double()
    x = (cd - (cd * vd).sum(dim=(1, 2), keepdim=True) / nd) * vd
    C = torch.einsum("rijd,rije->rde", x, x) / nd.view(-1, 1, 1)
    Cs = (1.0 - shrink) * C + shrink * torch.diag_embed(torch.diagonal(C, dim1=-2, dim2=-1))
    e, V = torch.linalg.eigh((Cs + Cs.transpose(-1, -2)) / 2)
    Aq = (V * e.clamp_min(eps * eps).rsqrt().unsqueeze(-2)) @ V.transpose(-1, -2)
    A = cm_half @ Aq                                                     # (R, D, D)
    return (_unit(torch.einsum("rijd,red->rije", cd, A)) * vd).to(c.dtype)


def pipeline_t_coral(tok, valid, W, b, mean, comp, cm_half, shrink: float, eps: float):
    """The deployed Q4 chain (nce_place_384+coral_frame) for (R, n, n, 384) raw tokens: W, b on the tokens, map PCA, self-centre, then
    coral_frame (not M1). Differentiable in W, b; invalid cells are 0. pipeline_t is the same up to the self-centring and then ends in M1."""
    c, v, cnt = _centred(tok, valid, W, b, mean, comp)
    return coral_cells(c, v, cnt, cm_half, shrink, eps)
