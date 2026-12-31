"""Reader for O1-prepared maps: a window by UTM bounds at any requested GSD.

    m = PreparedMap("data/processed/maps/06", kind="gray")
    w = m.read((e0, n0, e1, n1), gsd_m=1.2)     # w.data, w.transform, w.valid

The window is read from the nearest overview at or finer than the requested GSD (so we
never upsample a coarse level), then resampled to exactly that GSD on a grid whose
top-left corner is (e0, n1). Areas outside the map come back with valid = False.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from rasterio import Affine
from rasterio.enums import Resampling
from rasterio.warp import reproject
from rasterio.windows import Window, from_bounds

MARGIN_PX = 4  # extra source pixels read around the window, for the resampling kernel


@dataclass
class MapWindow:
    """data: (bands, H, W) uint8; transform: output pixel (x, y) -> (E, N); valid: (H, W) bool."""
    data: np.ndarray
    transform: Affine
    valid: np.ndarray
    gsd_m: float
    epsg: int
    level: int  # -1 = full resolution, else overview index


def _read_padded(ds, win: Window) -> tuple[np.ndarray, np.ndarray]:
    """Read data + mask for an integer window that may extend past the image; pad with 0.

    Deliberately not `boundless=True`: on a dataset opened with `overview_level`, rasterio's
    boundless `read_masks` returns a misaligned mask (the data is right, the mask is not).
    """
    data = np.zeros((ds.count, int(win.height), int(win.width)), np.uint8)
    mask = np.zeros((int(win.height), int(win.width)), np.uint8)
    c0, r0 = max(int(win.col_off), 0), max(int(win.row_off), 0)
    c1 = min(int(win.col_off + win.width), ds.width)
    r1 = min(int(win.row_off + win.height), ds.height)
    if c1 > c0 and r1 > r0:
        inner = Window(c0, r0, c1 - c0, r1 - r0)
        ys, xs = slice(r0 - int(win.row_off), r1 - int(win.row_off)), \
            slice(c0 - int(win.col_off), c1 - int(win.col_off))
        data[:, ys, xs] = ds.read(window=inner)
        mask[ys, xs] = ds.read_masks(1, window=inner)
    return data, mask


class PreparedMap:
    """One prepared site: manifest + the RGB or gray COG."""

    def __init__(self, site_dir: str | Path, kind: str = "rgb", num_threads: int = 1):
        """num_threads: GDAL warper threads for read() (results are identical; faster for
        large windows, e.g. when encoding whole maps)."""
        self.site_dir = Path(site_dir)
        self.kind = kind
        self.num_threads = num_threads
        self.manifest = json.loads((self.site_dir / "manifest.json").read_text())
        self.path = self.site_dir / self.manifest["files"][kind]
        self.epsg = self.manifest["epsg"]
        # (overview index, gsd); index -1 is the full-resolution image
        self.levels = [(-1, self.manifest["gsd_m"])] + [
            (o["index"], o["gsd_m"][0]) for o in self.manifest["overviews"]]

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        b = self.manifest["bounds_utm"]
        return b["left"], b["bottom"], b["right"], b["top"]

    def choose_level(self, gsd_m: float) -> int:
        """Coarsest level whose GSD is at or finer than gsd_m (full resolution if none)."""
        best = -1
        for idx, g in self.levels:
            if g <= gsd_m * (1 + 1e-6):
                best = idx
        return best

    def _open(self, level: int):
        return rasterio.open(self.path) if level < 0 else rasterio.open(self.path,
                                                                        overview_level=level)

    def read(self, bounds_utm, gsd_m: float, resampling: str = "bilinear") -> MapWindow:
        """Window (left, bottom, right, top) in UTM metres, resampled to exactly gsd_m.

        Output size = round(extent / gsd_m); the grid starts at (left, top). Pixels are valid
        only where the map has data for (almost) the whole resampling footprint.
        """
        left, bottom, right, top = bounds_utm
        width, height = round((right - left) / gsd_m), round((top - bottom) / gsd_m)
        dst_tf = Affine(gsd_m, 0.0, left, 0.0, -gsd_m, top)
        level = self.choose_level(gsd_m)
        with self._open(level) as ds:
            # source window around the request, a few pixels larger for the kernel
            w = from_bounds(left, bottom, right, top, transform=ds.transform)
            col0, row0 = int(np.floor(w.col_off)) - MARGIN_PX, int(np.floor(w.row_off)) - MARGIN_PX
            col1 = int(np.ceil(w.col_off + w.width)) + MARGIN_PX
            row1 = int(np.ceil(w.row_off + w.height)) + MARGIN_PX
            win = Window(col0, row0, col1 - col0, row1 - row0)
            src, src_mask = _read_padded(ds, win)
            src_tf = ds.window_transform(win)
            crs = ds.crs
        kernel = Resampling[resampling]
        data = np.zeros((src.shape[0], height, width), np.uint8)
        reproject(src, data, src_transform=src_tf, src_crs=crs, dst_transform=dst_tf,
                  dst_crs=crs, resampling=kernel, num_threads=self.num_threads)
        cover = np.zeros((height, width), np.float32)
        reproject((src_mask > 0).astype(np.float32), cover, src_transform=src_tf, src_crs=crs,
                  dst_transform=dst_tf, dst_crs=crs, resampling=kernel,
                  num_threads=self.num_threads)
        valid = cover > 0.99
        data[:, ~valid] = 0
        return MapWindow(data, dst_tf, valid, gsd_m, self.epsg, level)
