"""Local normalisation of the image the encoder sees, the SAME on map tiles and on thermal query canvases (default off).

    features.preprocess: {local_norm: none | clahe | meanstd, size_patches: 1, clahe_clip: 2.0, meanstd_floor: 4.0, meanstd_scale: 48.0}
    out = apply(img_uint8_HW3, valid_HW, patch_px, settings(fcfg.get("preprocess")))

Why. The map is DINOv2-encoded as panchromatic / RGB reflectance, the query as a thermal photo; their local contrast (and the
polarity of some classes: vegetation is bright in the pan band, cool in daytime LWIR) differ. Removing the local mean and equalising
the local contrast, with the same window on both sides, makes the two images look more alike to the encoder. No training.

The window is a size in METRES: `size_patches` x the footprint of one DINOv2 patch at the level. One patch is one map cell, so the
window is size_patches x cell_m metres, = size_patches x patch_px pixels at the encoder's resolution (cell / 14 m/px) at every level.
  clahe     CLAHE (clip clahe_clip) on the L channel (Lab) with a tile grid of that size (the grid starts at the array corner; strips and
            canvases start on a cell boundary, so the tiles are patch-aligned and the result does not depend on how the map was cut);
  meanstd   (L - mu) / max(std, floor) with a Gaussian window (sigma = size / 2 pixels), then 128 + scale x that, clipped to 0-255.
Invalid pixels (outside the photo or the map) take no part in the statistics (meanstd: normalised convolution, exact; clahe: they are
filled with the valid mean first, so they bias the histograms of border tiles a little) and keep their input value. The colour
(a, b) channels are untouched, so a gray image stays gray.
The store manifest records the setting (`preprocess`); a benchmark whose features.preprocess differs from the store's refuses to run.
"""

import cv2
import numpy as np

MODES = ("none", "clahe", "meanstd")
DEFAULTS = {"local_norm": "none", "size_patches": 1, "clahe_clip": 2.0, "meanstd_floor": 4.0, "meanstd_scale": 48.0}


def settings(p) -> dict | None:
    """features.preprocess with the defaults filled in and validated; None when it does nothing (absent, or local_norm none)."""
    if not p:
        return None
    s = {**DEFAULTS, **p}
    if s["local_norm"] not in MODES:
        raise ValueError(f"features.preprocess.local_norm must be one of {MODES}, got {s['local_norm']!r}")
    if float(s["size_patches"]) <= 0:
        raise ValueError("features.preprocess.size_patches must be positive")
    return None if s["local_norm"] == "none" else s


def tag(s: dict | None) -> str:
    """A short name of a setting for logs and stores ('none' for no preprocessing)."""
    return "none" if s is None else f"{s['local_norm']}{s['size_patches']:g}"


def _gauss(x: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(x, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)


def meanstd(L: np.ndarray, valid: np.ndarray, sigma_px: float, floor: float, scale: float) -> np.ndarray:
    """Local mean / std normalisation of a float32 channel over the valid pixels (normalised convolution)."""
    w = valid.astype(np.float32)
    ws = np.maximum(_gauss(w, sigma_px), 1e-6)
    mu = _gauss(L * w, sigma_px) / ws
    var = np.maximum(_gauss(L * L * w, sigma_px) / ws - mu * mu, 0.0)
    out = 128.0 + scale * (L - mu) / np.maximum(np.sqrt(var), floor)
    return np.clip(out, 0.0, 255.0)


def apply(img: np.ndarray, valid: np.ndarray, patch_px: int, s: dict | None) -> np.ndarray:
    """img (H, W, 3) uint8 RGB, valid (H, W) bool -> the locally normalised uint8 image (invalid pixels unchanged). s from settings()."""
    if s is None:
        return img
    lab = cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_RGB2LAB)
    L = lab[..., 0]
    size_px = float(s["size_patches"]) * patch_px
    v = np.asarray(valid, bool)
    if not v.any():
        return img
    if s["local_norm"] == "clahe":
        Lf = np.where(v, L, np.uint8(round(float(L[v].mean()))))
        h, w = L.shape
        clahe = cv2.createCLAHE(clipLimit=float(s["clahe_clip"]),
                                tileGridSize=(max(1, int(round(w / size_px))), max(1, int(round(h / size_px)))))
        new = clahe.apply(Lf)
    else:
        new = np.rint(meanstd(L.astype(np.float32), v, size_px / 2.0, float(s["meanstd_floor"]), float(s["meanstd_scale"]))).astype(np.uint8)
    lab[..., 0] = np.where(v, new, L)
    out = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    out[~v] = img[~v]
    return out
