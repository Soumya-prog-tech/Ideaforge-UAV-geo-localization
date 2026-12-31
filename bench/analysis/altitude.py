"""Altitude bands and bins: the dataset's scoring bands (altitude_bands_m of its file), the finer bins of the run page, and the sigma curves.

    band_of(alt, band_edges(ds))   # "Below 300 m", "300–1000 m", "1000 m and above" (ordered categories)
    fine_bin_of(alt)               # 100–300 ... 2000–3000
    sigma_curve(alt, f_px)         # 1 sigma against altitude (the official rule, bench.metrics.score)
"""

import numpy as np
import pandas as pd

from bench.metrics import score as B

FINE_BINS = [(100, 300), (300, 600), (600, 1000), (1000, 1500), (1500, 2000), (2000, 3000)]


def band_edges(ds: dict | None) -> list[float]:
    return [float(x) for x in (ds or {}).get("altitude_bands_m", [300, 1000])]


def band_labels(edges: list[float]) -> list[str]:
    e = [int(x) for x in edges]
    return [f"Below {e[0]} m"] + [f"{a}–{b} m" for a, b in zip(e, e[1:])] + [f"{e[-1]} m and above"]


def band_of(alt, edges) -> pd.Categorical:
    labels = band_labels(edges)
    idx = np.searchsorted(np.asarray(edges, float), np.asarray(alt, float), side="right")
    return pd.Categorical([labels[i] for i in idx], categories=labels, ordered=True)


def fine_bin_of(alt) -> pd.Categorical:
    labels = [f"{a}–{b}" for a, b in FINE_BINS]
    a = np.clip(np.asarray(alt, float), FINE_BINS[0][0], FINE_BINS[-1][1] - 1e-6)
    idx = np.searchsorted([b for _, b in FINE_BINS], a, side="right")
    return pd.Categorical([labels[min(i, len(labels) - 1)] for i in idx], categories=labels, ordered=True)


def gsd(alt, f_px) -> np.ndarray:
    """Ground sampling distance (m / px) as the scoring uses it: max(alt, 100) / f."""
    return np.maximum(np.asarray(alt, float), 100) / np.asarray(f_px, float)


def sigma_at_gsd(g) -> np.ndarray:
    """1 sigma (m) at a GSD (m / px): sqrt(floor^2 + (mult x GSD)^2) with the official floor (8 m) and multiplier (3)."""
    o = B.OFFICIAL["sigma"]
    return np.sqrt(o["floor_m"] ** 2 + (o["gsd_mult"] * np.asarray(g, float)) ** 2)


def sigma_curve(alt, f_px, n: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """(altitudes, 1 sigma in metres) over the altitude range of `alt` at the median focal length: the curves behind the error-vs-altitude plot."""
    alt = np.asarray(alt, float)
    a = np.linspace(max(np.nanmin(alt), 50), np.nanmax(alt), n)
    return a, B.sigma_m(a, np.full(n, float(np.nanmedian(f_px))))
