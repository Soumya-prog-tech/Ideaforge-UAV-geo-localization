"""Sensor stage of the synthetic engine: an 8-bit pseudo-LWIR view -> a 16-bit frame like the real payload's (geoloc/synth engine).

Every parameter is drawn per sample from `rng` and returned, so a sample can be reproduced and filtered:
  polarity   white-hot (as the generator outputs) or inverted (black-hot), P(inverted) = polarity_p
  blur       Gaussian optics blur, sigma px ~ U(blur_px)
  vignette   radial quadratic gain, amplitude ~ U(vignette)  (> 0: brighter centre)
  lowfreq    smooth non-uniformity: a random 4 x 5 grid upsampled (bicubic), amplitude ~ U(lowfreq)
  columns    column fixed-pattern offsets N(0, s), s ~ U(col_stripes); rows N(0, s / 2)
  noise      temporal Gaussian noise, sigma ~ U(noise) (fraction of the frame's range)
  level      the frame's counts: count = p1 + span x x, with (p1, span) one real frame's 1st percentile and p99 - p1
             (drawn from `levels`, the dev frames of the real sets; never the held-out frames) times U(span_jitter); x is the frame
             scaled to its own 1-99 % range, not clipped, so the tails extend beyond p1 and p99 as in the real frames
The day / night style is the generator's condition (geoloc.synth.lwir_gen), not part of this stage.
"""

from dataclasses import asdict, dataclass

import cv2
import numpy as np


@dataclass
class SensorConfig:
    polarity_p: float = 0.5
    blur_px: tuple = (0.3, 1.2)
    vignette: tuple = (-0.06, 0.06)
    lowfreq: tuple = (0.0, 0.05)
    col_stripes: tuple = (0.0, 0.012)
    noise: tuple = (0.002, 0.012)
    span_jitter: tuple = (0.8, 1.25)


def apply(lwir8: np.ndarray, rng: np.random.Generator, levels: np.ndarray, cfg: SensorConfig | None = None) -> tuple:
    """lwir8 (H, W) uint8 (white = hot) -> (uint16 frame, params dict). levels: (n, 2) array of real (p1, span) counts."""
    cfg = cfg or SensorConfig()
    u = lambda r: float(rng.uniform(*r))                                       # noqa: E731
    h, w = lwir8.shape
    x = lwir8.astype(np.float32) / 255.0
    p = {"inverted": bool(rng.random() < cfg.polarity_p), "blur_px": u(cfg.blur_px), "vignette": u(cfg.vignette),
         "lowfreq": u(cfg.lowfreq), "col_stripes": u(cfg.col_stripes), "noise": u(cfg.noise)}
    if p["inverted"]:
        x = 1.0 - x
    x = cv2.GaussianBlur(x, (0, 0), p["blur_px"])
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r2 = ((xx - (w - 1) / 2) / (w / 2)) ** 2 + ((yy - (h - 1) / 2) / (h / 2)) ** 2
    x = x * (1.0 + p["vignette"] * (1.0 - r2 / 2.0))
    grid = rng.normal(0, 1, (4, 5)).astype(np.float32)
    x = x + p["lowfreq"] * cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC)
    x = x + rng.normal(0, p["col_stripes"], (1, w)).astype(np.float32) + rng.normal(0, p["col_stripes"] / 2, (h, 1)).astype(np.float32)
    x = x + rng.normal(0, p["noise"], (h, w)).astype(np.float32)
    lo, hi = np.percentile(x, [1, 99])
    x = (x - lo) / max(hi - lo, 1e-6)                                         # the frame's own 1-99 % range -> 0-1
    p1, span = levels[int(rng.integers(len(levels)))]
    span = span * u(cfg.span_jitter)
    p.update({"level_p1": float(p1), "level_span": float(span)})
    out = np.clip(np.rint(p1 + span * x), 0, 65535).astype(np.uint16)
    return out, p


def config_dict(cfg: SensorConfig | None = None) -> dict:
    return asdict(cfg or SensorConfig())


def real_levels(paths) -> np.ndarray:
    """(n, 2) (p1, p99 - p1) counts of real 16-bit frames (the dev frames: never the held-out ones)."""
    out = []
    for p in paths:
        a = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if a is None:
            continue
        lo, hi = np.percentile(a, [1, 99])
        out.append((float(lo), float(hi - lo)))
    return np.array(out, float)
