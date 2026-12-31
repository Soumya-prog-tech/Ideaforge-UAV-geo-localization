"""Alignment check of IR-500K pairs: are the RGB and IR images registered?

For a few random pairs per source: save a checkerboard (RGB grey and IR in alternating tiles) and an
edge overlay (RGB edges in red on the IR image) to <out>/<source>/, and measure the residual shift
between the two gradient-magnitude images by phase correlation. A source whose median shift is a few
pixels is misregistered, which would teach the student patches that do not belong together.
"""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from geoloc.train.spectradino import data as D


def _grad_mag(g: np.ndarray) -> np.ndarray:
    g = cv2.GaussianBlur(g.astype(np.float32), (0, 0), 1.2)
    m = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    return m - m.mean()


def residual_shift(rgb: np.ndarray, ir: np.ndarray) -> tuple[float, float, float]:
    """(dx, dy, response): shift in px that moves the RGB gradient image onto the IR one, and the
    phase-correlation peak height (0..1; low = the two images do not share structure)."""
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    a, b = _grad_mag(grey), _grad_mag(ir)
    win = cv2.createHanningWindow((a.shape[1], a.shape[0]), cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(a, b, win)
    return float(dx), float(dy), float(resp)


def checkerboard(rgb: np.ndarray, ir: np.ndarray, tile: int = 32) -> np.ndarray:
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    yy, xx = np.indices(grey.shape)
    pick = ((yy // tile) + (xx // tile)) % 2 == 0
    return np.where(pick, grey, ir).astype(np.uint8)


def edge_overlay(rgb: np.ndarray, ir: np.ndarray) -> np.ndarray:
    edges = cv2.Canny(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), 60, 140) > 0
    out = np.repeat(ir[..., None], 3, axis=2).copy()
    out[edges] = (255, 0, 0)
    return out


def check_alignment(root, out_dir, n_per_source: int = 20, seed: int = 0, flag_px: float = 3.0,
                    max_side: int = 640) -> pd.DataFrame:
    """Writes the overlays and alignment_summary.csv under out_dir; returns the per-source summary
    (images, median/p90 |shift| in px, median response, flagged)."""
    root, out_dir = Path(root), Path(out_dir)
    df = D.build_index(root)
    ds = D.PairDataset(df, root, {}, train=False)
    rng = np.random.default_rng(seed)
    rows = []
    for src, g in df.groupby("source"):
        (out_dir / src).mkdir(parents=True, exist_ok=True)
        for i in rng.choice(g.index.to_numpy(), size=min(n_per_source, len(g)), replace=False):
            rgb, ir = ds.read(int(i))
            s = max_side / max(rgb.shape[:2])
            if s < 1:
                rgb = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                ir = cv2.resize(ir, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_AREA)
            dx, dy, resp = residual_shift(rgb, ir)
            stem = df["stem"][int(i)]
            cv2.imwrite(str(out_dir / src / f"{stem}_checker.png"), checkerboard(rgb, ir))
            cv2.imwrite(str(out_dir / src / f"{stem}_edges.png"), edge_overlay(rgb, ir)[:, :, ::-1])
            rows.append({"source": src, "stem": stem, "dx": dx, "dy": dy, "shift": float(np.hypot(dx, dy)), "response": resp})
    per = pd.DataFrame(rows)
    per.to_csv(out_dir / "alignment_pairs.csv", index=False)
    g = per.groupby("source")
    summ = pd.DataFrame({"images": g.size(), "median_shift_px": g["shift"].median(),
                         "p90_shift_px": g["shift"].quantile(0.9), "median_response": g["response"].median()})
    summ["flagged"] = summ["median_shift_px"] > flag_px
    summ.to_csv(out_dir / "alignment_summary.csv")
    return summ
