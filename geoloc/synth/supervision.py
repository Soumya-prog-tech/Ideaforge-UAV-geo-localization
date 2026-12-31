"""Ground-truth matches for training XoFTR from a known homography (replaces upstream's depth + pose warping).

Ported from github.com/OnderT/XoFTR (e9635d8) src/xoftr/utils/supervision.py (Apache-2.0): `spvs_coarse` and
`spvs_fine`, with `warp_kpts` replaced by a homography warp. The pair is a planar scene, so there is no occlusion and no
depth check; the validity of the query pixels (the rotated tile has empty corners) and the image bounds replace it.

    batch = {"image0": (N, 1, H0, W0), "image1": (N, 1, H1, W1), "valid0": (N, H0, W0) bool, "H_0to1": (N, 3, 3)}
    spvs_coarse(batch)              # -> spv_b_ids / spv_i_ids / spv_j_ids (+ spv_has_gt): the ground-truth coarse matches
    ... network forward (coarse matching samples + pads the matches) ...
    spvs_fine(batch)                # -> conf_matrix_f_gt (M, W_f^2, W_f^2) for the matches the network passed on

Coordinates: the network's keypoints are cell index * scale (the matcher adds 0.5 to get corner-origin pixels, as H is
given in), so a keypoint k warps as H (k + 0.5) - 0.5 (`warp_points`).
"""

import torch

RESOLUTION = (8, 2)          # coarse and fine strides (CONFIG["resolution"])
W_F = 5                      # fine window (CONFIG["fine_window_size"])


def warp_points(H: torch.Tensor, pts: torch.Tensor) -> torch.Tensor:
    """pts (B, K, 2) keypoint coordinates, H (B, 3, 3) corner-origin pixels -> warped keypoint coordinates."""
    p = pts.to(H.dtype) + 0.5
    q = torch.einsum("bij,bkj->bki", H[:, :, :2], p) + H[:, None, :, 2]
    return q[..., :2] / q[..., 2:3].clamp_min(1e-9) - 0.5


def _inverse(H: torch.Tensor) -> torch.Tensor:
    return torch.linalg.inv(H.double()).to(H.dtype)


def _cell_grid(h: int, w: int, scale: int, device) -> torch.Tensor:
    """(h*w, 2) keypoint coordinates (x, y) = cell index * scale, row-major cells."""
    ys, xs = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
    return torch.stack([xs, ys], -1).reshape(-1, 2).float() * scale


def _in_bounds(pts: torch.Tensor, h: int, w: int) -> torch.Tensor:
    return (pts[..., 0] >= 0) & (pts[..., 0] <= w - 1) & (pts[..., 1] >= 0) & (pts[..., 1] <= h - 1)


def _pixel_valid(valid: torch.Tensor, pts: torch.Tensor) -> torch.Tensor:
    """valid (N, H, W) bool at the (rounded, clipped) keypoints pts (N, K, 2)."""
    n, h, w = valid.shape
    x = pts[..., 0].round().long().clamp(0, w - 1)
    y = pts[..., 1].round().long().clamp(0, h - 1)
    return valid[torch.arange(n, device=valid.device)[:, None], y, x]


@torch.no_grad()
def cell_valid(valid0: torch.Tensor, scale: int = RESOLUTION[0]) -> torch.Tensor:
    """(N, h0*w0) bool: the query cell's centre pixel (4 px in from the cell's corner) is a photo pixel."""
    n, h, w = valid0.shape
    return valid0[:, scale // 2:h // scale * scale:scale, scale // 2:w // scale * scale:scale].reshape(n, -1)


@torch.no_grad()
def spvs_coarse(data: dict) -> None:
    """Ground-truth coarse matches: every valid query cell to the reference cell its centre lands in, and every
    reference cell to the valid query cell it lands in (upstream takes the union of both directions)."""
    scale = RESOLUTION[0]
    device = data["image0"].device
    n, _, h0i, w0i = data["image0"].shape
    h1i, w1i = data["image1"].shape[2:]
    h0, w0, h1, w1 = h0i // scale, w0i // scale, h1i // scale, w1i // scale
    H = data["H_0to1"]
    ok0 = cell_valid(data["valid0"], scale)                                   # (N, h0*w0)
    g0 = _cell_grid(h0, w0, scale, device)[None].expand(n, -1, -1)
    g1 = _cell_grid(h1, w1, scale, device)[None].expand(n, -1, -1)
    # 0 -> 1: the cell's keypoint warped into image 1, rounded to the nearest reference cell
    c1 = (warp_points(H, g0) / scale).round().long()                          # (N, h0*w0, 2) cell (x, y)
    ok = ok0 & (c1[..., 0] >= 0) & (c1[..., 0] < w1) & (c1[..., 1] >= 0) & (c1[..., 1] < h1)
    b_a, i_a = ok.nonzero(as_tuple=True)
    j_a = c1[b_a, i_a, 1] * w1 + c1[b_a, i_a, 0]
    # 1 -> 0: the reference cell's keypoint warped into image 0, onto a valid query cell
    c0 = (warp_points(_inverse(H), g1) / scale).round().long()                # (N, h1*w1, 2)
    inside = (c0[..., 0] >= 0) & (c0[..., 0] < w0) & (c0[..., 1] >= 0) & (c0[..., 1] < h0)
    i_b_all = (c0[..., 1].clamp(0, h0 - 1) * w0 + c0[..., 0].clamp(0, w0 - 1))
    ok1 = inside & ok0.gather(1, i_b_all)
    b_b, j_b = ok1.nonzero(as_tuple=True)
    i_b = i_b_all[b_b, j_b]
    b, i, j = torch.cat([b_a, b_b]), torch.cat([i_a, i_b]), torch.cat([j_a, j_b])
    if len(b):                                                                # the union, once per match
        lin = torch.unique((b * (h0 * w0) + i) * (h1 * w1) + j)
        j = lin % (h1 * w1)
        i = (lin // (h1 * w1)) % (h0 * w0)
        b = lin // (h1 * w1) // (h0 * w0)
    has_gt = len(b) > 0
    if not has_gt:                                                            # as upstream: a dummy, its loss is zero
        b = i = j = torch.zeros(1, dtype=torch.long, device=device)
    data.update({"spv_b_ids": b, "spv_i_ids": i, "spv_j_ids": j,
                 "spv_has_gt": torch.full((len(b),), has_gt, dtype=torch.bool, device=device)})


@torch.no_grad()
def spvs_fine(data: dict) -> None:
    """conf_matrix_f_gt (M, W_f^2, W_f^2) for the M coarse matches in data["b_ids"/"i_ids"/"j_ids"]: window element a of
    image 0 matches element c of image 1 when each is the nearest to the other's warp (mutual), and the image-0 pixel
    is a photo pixel."""
    s_c, s_f = RESOLUTION
    k = s_c // s_f                                                            # fine cells per coarse cell
    device = data["image0"].device
    h1i, w1i = data["image1"].shape[2:]
    h0i, w0i = data["image0"].shape[2:]
    w0c, w1c = data["hw0_c"][1], data["hw1_c"][1]
    b, i, j = data["b_ids"], data["i_ids"], data["j_ids"]
    m = len(b)
    if m == 0:
        data["conf_matrix_f_gt"] = torch.zeros(1, W_F * W_F, W_F * W_F, device=device)
        return
    off = torch.stack(torch.meshgrid(torch.arange(W_F), torch.arange(W_F), indexing="ij")[::-1], -1) \
        .reshape(-1, 2).to(device).float() - W_F // 2                         # (W_f^2, 2) window offsets (x, y)
    f0 = torch.stack([i % w0c, torch.div(i, w0c, rounding_mode="trunc")], 1).float() * k       # window centre, fine cells
    f1 = torch.stack([j % w1c, torch.div(j, w1c, rounding_mode="trunc")], 1).float() * k
    p0 = (f0[:, None] + off[None]) * s_f                                      # (M, W_f^2, 2) keypoints, image 0
    p1 = (f1[:, None] + off[None]) * s_f
    H = data["H_0to1"][b]
    w0 = warp_points(H, p0) / s_f - (f1[:, None] - W_F // 2)                  # image 0 points in window 1 coordinates
    w1 = warp_points(_inverse(H), p1) / s_f - (f0[:, None] - W_F // 2)
    r0, r1 = w0.round().long(), w1.round().long()
    in0 = (r0[..., 0] >= 0) & (r0[..., 0] < W_F) & (r0[..., 1] >= 0) & (r0[..., 1] < W_F)
    in1 = (r1[..., 0] >= 0) & (r1[..., 0] < W_F) & (r1[..., 1] >= 0) & (r1[..., 1] < W_F)
    near1 = r0[..., 1].clamp(0, W_F - 1) * W_F + r0[..., 0].clamp(0, W_F - 1)                 # window-1 element for a
    near0 = r1[..., 1].clamp(0, W_F - 1) * W_F + r1[..., 0].clamp(0, W_F - 1)                 # window-0 element for c
    loop = near0.gather(1, near1)                                              # a -> c -> a
    photo = _pixel_valid(data["valid0"][b], p0) & _in_bounds(p0, h0i, w0i) & _in_bounds(warp_points(H, p0), h1i, w1i)
    ok = in0 & photo & (loop == torch.arange(W_F * W_F, device=device)[None]) & in1.gather(1, near1)
    gt = torch.zeros(m, W_F * W_F, W_F * W_F, device=device)
    mi, a = ok.nonzero(as_tuple=True)
    gt[mi, a, near1[mi, a]] = 1.0
    data["conf_matrix_f_gt"] = gt
