"""Step 2: the part of a site's feature grid the coarse search may look at.

    win = read_window(grid, prior_en, radius_m=5000, query_cells=q.n, margin_m=100)
    E, N = placement_centres(win, ys, xs, q.n)         # placement -> image-centre point
    ok = allowed_mask(win, counts, q.valid.sum((1, 2)), radius_m, min_map_overlap)

Placements. The query canvas is n x n cells (n odd) with the image-centre point in the middle
of its centre cell. Placement (y, x) puts the canvas's top-left cell on window cell (y, x),
so the centre point lands on the centre of window cell (y + n // 2, x + n // 2).

Extent (config coarse.search.region, docs/COARSE.md "Search region"):
- prior_disc (default): every centre the search may return lies within prior +- (radius +
  margin) AND on the grid, and placements are allowed only inside the prior disc.
- whole_map: the centre box is the whole grid and every placement with enough map under the
  query is allowed; the prior is ignored by the search (kept in the window for the record).
In both, the window is the centre box grown by half a canvas on each side, so the canvas fits
at every such centre. Where this reaches past the grid it is padded with invalid (zero) cells:
a photo near the map edge can still be placed with part of it hanging off the map.
"""

from dataclasses import dataclass

import numpy as np
from rasterio import Affine

from geoloc.geometry.crs import pixel_to_utm, utm_to_pixel

REGIONS = ("prior_disc", "whole_map")


@dataclass
class SearchWindow:
    """features: (H, W, D) float16, unit vectors, 0 where invalid or outside the grid;
    valid: (H, W) bool; row0, col0: grid cell of the window's top-left (may be < 0);
    grid_transform: grid cell (col, row) -> (E, N); prior_en: the prior (E, N);
    region: prior_disc | whole_map (REGIONS)."""
    features: np.ndarray
    valid: np.ndarray
    row0: int
    col0: int
    grid_transform: Affine
    cell_m: float
    epsg: int
    prior_en: tuple[float, float]
    region: str = "prior_disc"

    @property
    def transform(self) -> Affine:
        """Window cell (col, row) corner-origin -> (E, N)."""
        return self.grid_transform @ Affine.translation(self.col0, self.row0)


def window_cells(grid_transform: Affine, rows: int, cols: int, cell_m: float, prior_en,
                 radius_m: float, query_cells: int, margin_m: float, region: str = "prior_disc"):
    """(row_lo, row_hi, col_lo, col_hi) of the window in grid cells (half-open, may extend
    past the grid), or None if the prior box does not touch the grid (prior_disc only)."""
    if region not in REGIONS:
        raise ValueError(f"coarse.search.region must be one of {REGIONS}, got {region!r}")
    tf = grid_transform
    e, n = prior_en
    r = radius_m + margin_m
    # centre range, clipped to the grid extent (whole_map: the grid extent itself)
    if region == "whole_map":
        e0, e1, n0, n1 = tf.c, tf.c + cols * cell_m, tf.f - rows * cell_m, tf.f
    else:
        e0, e1 = max(e - r, tf.c), min(e + r, tf.c + cols * cell_m)
        n0, n1 = max(n - r, tf.f - rows * cell_m), min(n + r, tf.f)
    if e0 >= e1 or n0 >= n1:
        return None
    half = query_cells / 2
    col_lo = int(np.floor((e0 - tf.c) / cell_m - half))
    col_hi = int(np.ceil((e1 - tf.c) / cell_m + half))
    row_lo = int(np.floor((tf.f - n1) / cell_m - half))
    row_hi = int(np.ceil((tf.f - n0) / cell_m + half))
    return row_lo, row_hi, col_lo, col_hi


def read_window(grid, prior_en, radius_m: float, query_cells: int,
                margin_m: float, region: str = "prior_disc") -> SearchWindow | None:
    """Window of a FeatureGrid (memmap or array), zero-padded past the grid: around the prior
    (prior_disc) or the whole grid (whole_map). Only the part inside the grid is read from
    disk. None if the prior box misses the grid (prior_disc only)."""
    rows, cols = grid.valid.shape
    box = window_cells(grid.transform, rows, cols, grid.cell_m, prior_en, radius_m,
                       query_cells, margin_m, region)
    if box is None:
        return None
    r_lo, r_hi, c_lo, c_hi = box
    H, W, D = r_hi - r_lo, c_hi - c_lo, grid.features.shape[2]
    feat = np.zeros((H, W, D), np.float16)
    valid = np.zeros((H, W), bool)
    a0, a1 = max(r_lo, 0), min(r_hi, rows)
    b0, b1 = max(c_lo, 0), min(c_hi, cols)
    if a1 > a0 and b1 > b0:
        feat[a0 - r_lo:a1 - r_lo, b0 - c_lo:b1 - c_lo] = grid.features[a0:a1, b0:b1]
        valid[a0 - r_lo:a1 - r_lo, b0 - c_lo:b1 - c_lo] = grid.valid[a0:a1, b0:b1]
    return SearchWindow(feat, valid, r_lo, c_lo, grid.transform, float(grid.cell_m), grid.epsg,
                        (float(prior_en[0]), float(prior_en[1])), region)


def placement_centres(win: SearchWindow, ys, xs, query_cells: int):
    """UTM (E, N) of the image-centre point for placements (ys, xs) (arrays or scalars)."""
    ys, xs = np.broadcast_arrays(np.asarray(ys, float), np.asarray(xs, float))
    return pixel_to_utm(win.col0 + xs + query_cells / 2, win.row0 + ys + query_cells / 2,
                        win.grid_transform)


def placement_of_centre(win: SearchWindow, e, n, query_cells: int):
    """Inverse of placement_centres, continuous: (y, x) whose centre is (e, n)."""
    col, row = utm_to_pixel(e, n, win.grid_transform)
    return row - win.row0 - query_cells / 2, col - win.col0 - query_cells / 2


def prior_disc_mask(win: SearchWindow, out_shape, query_cells: int, radius_m: float) -> np.ndarray:
    """(Hp, Wp) bool: placements whose centre point is within radius_m of the prior."""
    ys, xs = np.mgrid[0:out_shape[0], 0:out_shape[1]]
    e, n = placement_centres(win, ys, xs, query_cells)
    return (e - win.prior_en[0]) ** 2 + (n - win.prior_en[1]) ** 2 <= radius_m ** 2


def allowed_mask(win: SearchWindow, counts: np.ndarray, n_query_valid, query_cells: int,
                 radius_m: float, min_map_overlap: float) -> np.ndarray:
    """(R, Hp, Wp) bool: enough map under the query AND (prior_disc) the centre within the
    prior disc; whole_map: every placement with enough map.

    counts[r, y, x]: cells valid in both the query (rotation r) and the map at (y, x);
    n_query_valid[r]: valid query cells of rotation r. Enough = counts >= min_map_overlap x
    n_query_valid (and at least one cell).
    """
    need = np.maximum(min_map_overlap * np.asarray(n_query_valid, float), 1.0)
    ok = counts >= need[:, None, None] - 1e-6
    if win.region == "whole_map":
        return ok
    return prior_disc_mask(win, counts.shape[1:], query_cells, radius_m)[None] & ok
