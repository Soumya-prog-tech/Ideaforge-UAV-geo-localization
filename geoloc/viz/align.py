"""Figures for the orientation / alignment check (geoloc.eval.orientation).

    img = panels(vis["nv"], vis["map_rgb"], vis["map_valid"])          # UAV | map | 50 % blend
    chk = checkerboard(vis["map_rgb"], vis["nv"].image, tile_px=50, valid=both)
    variant_grid(res[res.name == name])                                # scores of the 8 variants

`vis` is check_frame's visuals dict (the reference variant, normally rot0). The arrays are what
scripts/check_normalisation.py writes as <name>_panels.jpg / <name>_checker.jpg.
"""

import matplotlib.pyplot as plt
import numpy as np


def _rgb(a: np.ndarray) -> np.ndarray:
    """(H, W) or (H, W, 1) -> (H, W, 3); 3 bands unchanged."""
    if a.ndim == 2:
        a = a[..., None]
    return np.repeat(a, 3, axis=-1) if a.shape[-1] == 1 else a


def checkerboard(a: np.ndarray, b: np.ndarray, tile_px: int, valid=None) -> np.ndarray:
    """Alternating tiles: a on even tiles, b on odd tiles; 0 outside `valid` if given."""
    yy, xx = np.mgrid[0:a.shape[0], 0:a.shape[1]]
    odd = ((yy // tile_px + xx // tile_px) % 2).astype(bool)
    out = a.copy()
    out[odd] = b[odd]
    if valid is not None:
        out[~valid] = 0
    return out


def panels(nv, map_rgb: np.ndarray, map_valid: np.ndarray) -> np.ndarray:
    """UAV | map | 50 % blend (where both are valid), side by side, uint8 (H, 3W, 3)."""
    uav, mp = _rgb(nv.image), _rgb(map_rgb)
    both = nv.valid & map_valid
    blend = np.where(both[..., None], (0.5 * uav + 0.5 * mp).astype(np.uint8), 0)
    return np.hstack([uav, mp, blend])


def checker(vis: dict, tile_m: float = 30.0) -> np.ndarray:
    """Map / UAV checkerboard of check_frame visuals, tiles of tile_m metres, 0 off either."""
    nv, mp = vis["nv"], _rgb(vis["map_rgb"])
    return checkerboard(mp, _rgb(nv.image), max(4, round(tile_m / vis["gsd_m"])),
                        valid=nv.valid & vis["map_valid"])


def variant_grid(frame_rows, ax=None, reference: str = "rot0"):
    """Bar chart of every variant's peak score for one frame, one bar group per kind; the
    reference variant is hatched and each kind's winner outlined. Returns ax."""
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 3))
    variants = list(dict.fromkeys(frame_rows.variant))
    kinds = list(dict.fromkeys(frame_rows.kind))
    width = 0.8 / max(len(kinds), 1)
    x = np.arange(len(variants))
    for j, kind in enumerate(kinds):
        k = frame_rows[frame_rows.kind == kind].set_index("variant").reindex(variants)
        peaks = k.peak.to_numpy(float)
        bars = ax.bar(x + (j - (len(kinds) - 1) / 2) * width, np.nan_to_num(peaks), width,
                      label=kind, color=f"C{j}", alpha=0.85)
        if np.isfinite(peaks).any():
            bars[int(np.nanargmax(peaks))].set_edgecolor("black")
            bars[int(np.nanargmax(peaks))].set_linewidth(2)
        if reference in variants:
            bars[variants.index(reference)].set_hatch("//")
    ax.set_xticks(x, variants, rotation=45, ha="right", fontsize="small")
    ax.set_ylabel("peak score")
    ax.legend(fontsize="small")
    name = frame_rows["name"].iloc[0] if "name" in frame_rows else ""
    ax.set_title(str(name)[-40:], fontsize="small")
    return ax
