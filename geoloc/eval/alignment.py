"""Alignment score between a normalised UAV image and the map (a sanity check, not matching).

Both images are reduced to a score field, the central part of the UAV footprint is slid over the
map within a shift window, and the peak gives the best shift. Two fields (`kind`):
    grad_mag  gradient magnitude, NCC (cv2 TM_CCOEFF_NORMED). Edges survive season/colour changes
              better than raw intensity, and a magnitude ignores contrast polarity.
    orient2   doubled-angle gradient orientation z = g^2 / |g| (g = gx + i gy): magnitude |g|,
              angle 2 theta, so a contrast flip (theta + 180) gives the same z. Score =
              Re sum(z_uav conj z_map) / (|z_uav| |z_map window|) = sum |g_u||g_m| cos 2(theta_u -
              theta_m) / norms; two TM_CCORR calls + an integral-image window norm. Thermal vs
              RGB flips polarity between materials and between day and night.
Default arguments reproduce the original grad_mag behaviour exactly (UAV-VisLoc script and
benchmark module). geoloc.eval.orientation runs whole variant sets on any dataset.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from geoloc.normalize import NormalisedImage, normalize_image

# Heading-convention variants for the convention test: name -> (heading from phi1, flip LR).
# Only "correct" is the pipeline's convention; the others are plausible mistakes.
CONVENTION_VARIANTS = {
    "correct": (lambda p: p, False),
    "heading+180": (lambda p: p + 180.0, False),
    "mirrored(-phi1)": (lambda p: -p, False),
    "heading+90": (lambda p: p + 90.0, False),
    "flipped_lr": (lambda p: p, True),
}


SCORE_KINDS = ("grad_mag", "orient2")


def gradients(img: np.ndarray, blur_sigma_px: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Sobel (gx, gy), float32, of a (lightly blurred) grayscale version of img in [0, 1]."""
    if img.ndim == 2:
        g = img
    elif img.ndim == 3 and img.shape[2] == 1:
        g = img[:, :, 0]
    elif img.ndim == 3 and img.shape[2] == 3:
        g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    elif img.ndim == 3 and img.shape[2] == 4:
        g = cv2.cvtColor(img, cv2.COLOR_RGBA2GRAY)
    else:
        g = np.squeeze(img)
    g = g.astype(np.float32) / 255.0
    if blur_sigma_px > 0:
        g = cv2.GaussianBlur(g, (0, 0), blur_sigma_px)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return gx, gy


def gradient_magnitude(img: np.ndarray, blur_sigma_px: float = 1.0) -> np.ndarray:
    """Sobel gradient magnitude of a (lightly blurred) grayscale version of img, float32."""
    return np.hypot(*gradients(img, blur_sigma_px))


def orientation_field(img: np.ndarray, blur_sigma_px: float = 1.0, eps: float = 1e-6) -> np.ndarray:
    """(H, W, 2) float32 doubled-angle field ((gx^2 - gy^2), 2 gx gy) / (|g| + eps): length |g|,
    angle twice the gradient's, identical for img and its contrast negative."""
    gx, gy = gradients(img, blur_sigma_px)
    m = np.hypot(gx, gy) + eps
    return np.stack([(gx * gx - gy * gy) / m, 2.0 * gx * gy / m], axis=-1).astype(np.float32)


def score_field(img: np.ndarray, valid: np.ndarray, kind: str = "grad_mag",
                blur_sigma_px: float = 1.0) -> np.ndarray:
    """The field a `kind` score compares, zero outside `valid`: (H, W) or (H, W, 2)."""
    if kind == "grad_mag":
        return gradient_magnitude(img, blur_sigma_px) * valid
    if kind == "orient2":
        return orientation_field(img, blur_sigma_px) * valid[..., None]
    raise ValueError(f"unknown score kind {kind!r}, expected one of {SCORE_KINDS}")


def inscribed_square(valid: np.ndarray, centre_px) -> int:
    """Half-size (px) of the largest square centred at centre_px that is fully valid."""
    cx, cy = int(round(centre_px[0])), int(round(centre_px[1]))
    lo, hi = 0, min(cx, cy, valid.shape[1] - cx, valid.shape[0] - cy)
    while lo < hi:  # binary search: valid squares are nested
        mid = (lo + hi + 1) // 2
        if valid[cy - mid:cy + mid, cx - mid:cx + mid].all():
            lo = mid
        else:
            hi = mid - 1
    return lo


def ncc_shift_map(uav_grad: np.ndarray, uav_valid: np.ndarray, centre_px,
                  map_grad: np.ndarray, margin_px: int):
    """NCC of the UAV template at every shift in [-margin_px, +margin_px]^2.

    map_grad must be the UAV output grid enlarged by margin_px on every side (so the
    zero-shift position of the template is at the centre of the search range).
    Returns (r, half): r[margin_px + dy, margin_px + dx] is the NCC when the UAV content is
    matched to the map shifted by (dx, dy) output pixels (x right, y down); half is the
    template half-size. Returns (None, half) if the template is too small or flat.
    """
    half = inscribed_square(uav_valid, centre_px)
    if half < 8:
        return None, half
    cx, cy = int(round(centre_px[0])), int(round(centre_px[1]))
    tmpl = uav_grad[cy - half:cy + half, cx - half:cx + half]
    x0, y0 = cx - half, cy - half  # template position in the UAV grid
    search = map_grad[y0:y0 + 2 * half + 2 * margin_px, x0:x0 + 2 * half + 2 * margin_px]
    if tmpl.std() < 1e-6 or search.std() < 1e-6:
        return None, half
    return cv2.matchTemplate(search, tmpl, cv2.TM_CCOEFF_NORMED), half


def orient2_shift_map(uav_f: np.ndarray, uav_valid: np.ndarray, centre_px, map_f: np.ndarray,
                      margin_px: int):
    """orient2 score at every shift in [-margin_px, +margin_px]^2 (same layout as ncc_shift_map).

    uav_f, map_f: (H, W, 2) orientation fields. r = (ccorr of channel 0 + ccorr of channel 1) /
    (|template| * |map window|), in [-1, 1]; the window norms come from an integral image."""
    half = inscribed_square(uav_valid, centre_px)
    if half < 8:
        return None, half
    cx, cy = int(round(centre_px[0])), int(round(centre_px[1]))
    tmpl = uav_f[cy - half:cy + half, cx - half:cx + half]
    x0, y0 = cx - half, cy - half
    search = map_f[y0:y0 + 2 * half + 2 * margin_px, x0:x0 + 2 * half + 2 * margin_px]
    t_norm = float(np.sqrt(np.sum(tmpl.astype(np.float64) ** 2)))
    if t_norm < 1e-6 or not np.any(search):
        return None, half
    num = sum(cv2.matchTemplate(np.ascontiguousarray(search[..., k]),
                                np.ascontiguousarray(tmpl[..., k]), cv2.TM_CCORR)
              for k in range(2))
    ii = cv2.integral(np.sum(search.astype(np.float64) ** 2, axis=-1))   # (S+1, S+1)
    n = 2 * half
    win = ii[n:, n:] - ii[:-n, n:] - ii[n:, :-n] + ii[:-n, :-n]
    r = num / (t_norm * np.sqrt(np.clip(win, 0, None)) + 1e-12)
    return r.astype(np.float32), half


def shift_scores(uav_f, uav_valid, centre_px, map_f, margin_px: int, kind: str = "grad_mag"):
    """(score per shift, template half-size) for `kind` (see ncc_shift_map / orient2_shift_map)."""
    if kind == "grad_mag":
        return ncc_shift_map(uav_f, uav_valid, centre_px, map_f, margin_px)
    if kind == "orient2":
        return orient2_shift_map(uav_f, uav_valid, centre_px, map_f, margin_px)
    raise ValueError(f"unknown score kind {kind!r}, expected one of {SCORE_KINDS}")


def best_shift_ncc(uav_grad: np.ndarray, uav_valid: np.ndarray, centre_px,
                   map_grad: np.ndarray, margin_px: int) -> tuple[float, int, int]:
    """Slide the UAV template over the map within +-margin_px (see ncc_shift_map).

    Returns (peak NCC, dx, dy): the UAV content best matches the map shifted by
    (dx, dy) output pixels (x right, y down).
    """
    r, _ = ncc_shift_map(uav_grad, uav_valid, centre_px, map_grad, margin_px)
    if r is None:
        return float("nan"), 0, 0
    iy, ix = np.unravel_index(int(np.argmax(r)), r.shape)
    return float(r[iy, ix]), int(ix - margin_px), int(iy - margin_px)


@dataclass
class Alignment:
    """A normalised image compared with the map on the same grid.

    map_rgb / map_valid: the map on the UAV output grid (no margin) -> for visual comparison.
    uav_grad / map_grad: the score fields (gradient magnitude for kind grad_mag, the (H, W, 2)
    orientation field for orient2); map_grad covers the grid + margin_px per side.
    ncc_map: score per shift (see shift_scores), None if not computable.
    ncc, dx, dy: peak score (NCC for grad_mag) and its shift in output pixels (x right, y down).
    """
    map_rgb: np.ndarray
    map_valid: np.ndarray
    uav_grad: np.ndarray
    map_grad: np.ndarray
    ncc_map: np.ndarray | None
    margin_px: int
    ncc: float
    dx: int
    dy: int


def read_map_for(nv: NormalisedImage, prepared_map, margin_m: float):
    """(map (H + 2m, W + 2m, bands) uint8, valid, m): the map on nv's grid + m = margin_m / gsd
    pixels on every side, read from a PreparedMap at nv's GSD."""
    gsd = nv.gsd_m
    m = round(margin_m / gsd)
    tf = nv.transform
    h, w = nv.valid.shape
    left, top = tf.c - m * gsd, tf.f + m * gsd
    win = prepared_map.read((left, top - (h + 2 * m) * gsd, left + (w + 2 * m) * gsd, top),
                            gsd_m=gsd)
    return np.transpose(win.data, (1, 2, 0)), win.valid, m


def align_arrays(nv: NormalisedImage, map_rgb: np.ndarray, map_valid: np.ndarray, m: int,
                 kind: str = "grad_mag", blur_sigma_px=(1.0, 1.0)) -> Alignment:
    """Shift search of nv against a map already read with read_map_for. blur_sigma_px:
    (UAV, map) Gaussian sigma in output pixels before the gradients."""
    h, w = nv.valid.shape
    map_f = score_field(map_rgb, map_valid, kind, blur_sigma_px[1])
    uav_f = score_field(nv.image, nv.valid, kind, blur_sigma_px[0])
    r, _ = shift_scores(uav_f, nv.valid, nv.centre_px, map_f, m, kind)
    if r is None:
        ncc, dx, dy = float("nan"), 0, 0
    else:
        iy, ix = np.unravel_index(int(np.argmax(r)), r.shape)
        ncc, dx, dy = float(r[iy, ix]), int(ix - m), int(iy - m)
    return Alignment(map_rgb[m:m + h, m:m + w], map_valid[m:m + h, m:m + w], uav_f, map_f, r, m,
                     ncc, dx, dy)


def align_with_map(nv: NormalisedImage, prepared_map, margin_m: float, kind: str = "grad_mag",
                   blur_sigma_px=(1.0, 1.0)) -> Alignment:
    """Read the map on nv's grid (+- margin_m) from a PreparedMap and run the shift search."""
    map_rgb, map_valid, m = read_map_for(nv, prepared_map, margin_m)
    return align_arrays(nv, map_rgb, map_valid, m, kind, blur_sigma_px)


def heading_sweep_curve(image: np.ndarray, meta_row, camera_cfg: dict, gsd_m: float,
                        prepared_map, margin_m: float, offsets, kind: str = "grad_mag",
                        blur_sigma_px=(1.0, 1.0)) -> list[dict]:
    """Normalise with heading phi1 + offset for each offset and align with the map.

    Returns one dict per offset: offset_deg, ncc (the `kind` score), dx, dy (output pixels).
    image may be a reduced decode (normalize_image rescales K).
    """
    out = []
    for off in offsets:
        rv = meta_row.copy()
        rv["phi1"] = meta_row.phi1 + off
        nv = normalize_image(image, rv, camera_cfg, gsd_m, prepared_map.epsg)
        a = align_with_map(nv, prepared_map, margin_m, kind, blur_sigma_px)
        out.append({"offset_deg": float(off), "ncc": a.ncc, "dx": a.dx, "dy": a.dy})
    return out
