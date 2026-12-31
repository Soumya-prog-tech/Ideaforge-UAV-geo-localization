"""Which feature level (map cell size) the coarse search uses for one image.

    fp = nadir_footprint(agl, camera_cfg)            # width, height, diagonal, native GSD (m)
    cell = choose_cell(agl, camera_cfg, ccfg)        # 16.0 in fixed mode; 8/16/32 in adaptive

Why. The coarse search compares an n x n-cell query canvas (side = footprint diagonal,
geoloc.coarse.query.canvas_cells) with the map grid, one ViT patch per cell. What the matching
"sees" is n, not the cell size: few cells give little structure to correlate and many
look-alike places; many cells mean each cell is a few metres of ground, finer than what makes
the map distinctive, and a bigger correlation per placement. With a fixed 16 m cell, n follows
the altitude (dev UAV-VisLoc, 190-552 m AGL: n ~ 17-41). Adaptive mode keeps n near
`target_cells` by choosing, per image, among the levels the map was already encoded at (O4,
`levels_m`).

Rule (config `coarse`):
    level_mode: fixed      -> always `cell_m` (the behaviour before this module)
    level_mode: adaptive   ->
      1. nadir footprint from AGL and the camera model (pinhole, square pixels);
      2. drop levels whose encoder input GSD (cell / patch_px) is finer than
         min_input_gsd_ratio x the photo's native GSD: the query would be upsampled, its tokens
         blurrier than the map's. If no level is left, use the coarsest;
      3. among the rest, the level whose n is closest to target_cells in log terms
         (|log(n / target)|; on a tie the coarser, cheaper level).
The footprint here is the nadir one; the canvas uses the full camera model, which is the same
for the nadir pose the pipeline assumes.
"""

import math
import warnings
from dataclasses import dataclass

from geoloc.coarse.query import canvas_cells
from geoloc.geometry.camera import intrinsics_from_config


@dataclass(frozen=True)
class Footprint:
    width_m: float       # along the image x axis
    height_m: float      # along the image y axis
    diag_m: float
    native_gsd_m: float  # ground metres per photo pixel at full resolution

    @property
    def area_km2(self) -> float:
        return self.width_m * self.height_m / 1e6


def nadir_footprint(agl: float, camera_cfg: dict) -> Footprint:
    """Ground footprint of a nadir photo at `agl` metres (pinhole from the config HFOV)."""
    f = float(intrinsics_from_config(camera_cfg)[0, 0])
    gsd = float(agl) / f
    w, h = camera_cfg["width_px"] * gsd, camera_cfg["height_px"] * gsd
    return Footprint(w, h, math.hypot(w, h), gsd)


def level_table(agl: float, camera_cfg: dict, ccfg: dict, patch_px: int = 14) -> list[dict]:
    """Per candidate level: cell_m, n, input GSD, allowed (upsampling guard), log distance."""
    fp = nadir_footprint(agl, camera_cfg)
    min_gsd = float(ccfg.get("min_input_gsd_ratio", 0.7)) * fp.native_gsd_m
    target = float(ccfg.get("target_cells", 24))
    out = []
    for c in sorted(float(x) for x in ccfg.get("levels_m", [ccfg["cell_m"]])):
        n = canvas_cells(fp.diag_m, c)
        out.append({"cell_m": c, "n": n, "input_gsd_m": c / patch_px,
                    "allowed": c / patch_px >= min_gsd * (1 - 1e-9),
                    "log_dist": abs(math.log(n / target))})
    return out


def choose_cell(agl: float, camera_cfg: dict, ccfg: dict, patch_px: int = 14) -> float:
    """The coarse cell size (m) for one image; `cell_m` unless level_mode is adaptive."""
    mode = ccfg.get("level_mode", "fixed")
    if mode == "fixed":
        return float(ccfg["cell_m"])
    if mode != "adaptive":
        raise ValueError(f"coarse.level_mode must be fixed or adaptive, got {mode!r}")
    rows = level_table(agl, camera_cfg, ccfg, patch_px)
    ok = [r for r in rows if r["allowed"]]
    if not ok:
        return rows[-1]["cell_m"]
    return min(ok, key=lambda r: (r["log_dist"], -r["cell_m"]))["cell_m"]


def encoding_levels(cfg: dict, warn=None) -> list[float]:
    """Levels to encode (O3/O4): coarse.levels_m, unless features.cell_sizes_m is set as an
    explicit override. If both are set and differ, warn and use features.cell_sizes_m."""
    warn = warn or (lambda msg: warnings.warn(msg, stacklevel=2))
    override, levels = cfg["features"].get("cell_sizes_m"), cfg["coarse"].get("levels_m")
    if override is not None:
        if levels is not None and sorted(map(float, override)) != sorted(map(float, levels)):
            warn(f"features.cell_sizes_m {list(override)} differs from coarse.levels_m "
                 f"{list(levels)}: encoding features.cell_sizes_m (the explicit override)")
        return sorted(float(c) for c in override)
    if levels is None:
        raise ValueError("no levels to encode: set coarse.levels_m (or features.cell_sizes_m)")
    return sorted(float(c) for c in levels)


def levels_needed(ccfg: dict) -> list[float]:
    """Cell sizes the map must be encoded at for this config (offline O3/O4)."""
    if ccfg.get("level_mode", "fixed") == "adaptive":
        return sorted(float(x) for x in ccfg["levels_m"])
    return [float(ccfg["cell_m"])]
