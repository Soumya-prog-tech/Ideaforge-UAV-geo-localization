"""One raw 16-bit thermal frame -> the 8-bit undistorted frames the pipeline reads (pure numpy + OpenCV).

Moved out of geoloc.io.ideaforge unchanged so the serve path can import it without pandas / rasterio:
every statistic (min, max, percentiles, CLAHE tiles) comes from the one frame, never from other frames.
"""

import cv2
import numpy as np


def prepare_frame(raw: np.ndarray, K, dist, K_new, pct=(1, 99), method: str = "percentile",
                  clahe: dict | None = None) -> np.ndarray:
    """One raw uint16 frame -> undistorted uint8 (H, W).

    method percentile: linear stretch of the pct percentiles to 0..255 (clips the extremes).
    method clahe: linear min..max to 8 bit (nothing clipped), then CLAHE (clip `clahe.clip`, tileGridSize
    `clahe.tile` per side; the fine stage's own CLAHE settings) for local contrast."""
    und = cv2.undistort(raw.astype(np.float32), K, dist, None, K_new)
    if method == "percentile":
        lo, hi = np.percentile(und, pct)
        return np.clip(255.0 * (und - lo) / max(float(hi - lo), 1.0), 0, 255).astype(np.uint8)
    if method != "clahe":
        raise ValueError(f"images.method must be percentile or clahe, got {method!r}")
    c = {"clip": 2.0, "tile": 8, **(clahe or {})}
    lo, hi = float(und.min()), float(und.max())
    x = np.clip(np.rint(255.0 * (und - lo) / max(hi - lo, 1.0)), 0, 255).astype(np.uint8)
    return cv2.createCLAHE(clipLimit=float(c["clip"]), tileGridSize=(int(c["tile"]),) * 2).apply(x)
