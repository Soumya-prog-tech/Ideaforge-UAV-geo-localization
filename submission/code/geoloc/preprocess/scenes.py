"""The scenes of /data/map and their stretch to 8 bit.

A scene is one GeoTIFF. The organisers' final map is Cartosat-3 panchromatic: 1 band, uint16 with 11-bit values, nodata 0, about 0.28 m.
The development maps are 8-bit RGB. This module accepts both (and, less carefully, other integer / float types):

    scenes = [inspect(p) for p in find_scenes("/data/map")]
    for i, s in enumerate(scenes): stretch_scene(s, work_dir, i, pct=(2, 98))     # uint16 etc. -> an 8-bit GeoTIFF on the same grid, nodata 0

Stretch rule (the one the pan-map experiments used, docs/experiments/reference2_maps.md): ONE pair of limits per scene (lo, hi) = the
`pct` percentiles of the scene's VALID pixels (nodata excluded; all bands together), valid pixels map linearly onto 1..255 with the
limits clipped, nodata stays 0. Every scene gets its own pair, so scenes of one pass that differ in brightness (7 % in the overlap of
the two reference-2 scenes) end up on the same scale before they are mosaicked. A uint8 scene is used as it is.
For uint16 the percentiles come from an exact 65536-bin histogram (one pass over the file); for other types from a fixed decimated
sample (every k-th pixel), still deterministic.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window

SUFFIXES = (".tif", ".tiff")
STRIP_ROWS = 1024
SAMPLE_PX = 4096                 # long side of the decimated sample used for types without an exact histogram


@dataclass
class Scene:
    path: Path
    count: int
    dtype: str
    nodata: float | None
    epsg: int | None
    crs_wkt: str
    width: int
    height: int
    bounds: tuple
    res: tuple
    lo: float | None = None             # stretch limits (None: not stretched)
    hi: float | None = None
    n_valid: int | None = None          # valid pixels seen by the histogram / sample
    valid_px: int | None = None         # pixels of band 1 that are not nodata, whole file (decides the mosaic order)
    stretched: Path | None = None       # the 8-bit GeoTIFF written by stretch_scene
    notes: list = field(default_factory=list)

    @property
    def needs_stretch(self) -> bool:
        return self.dtype != "uint8"

    @property
    def nodata_value(self) -> float:
        """The value that marks "no data": the declared nodata, else 0."""
        return 0.0 if self.nodata is None else float(self.nodata)

    @property
    def valid_area_m2(self) -> float:
        return float(self.valid_px or 0) * self.res[0] * self.res[1]

    @property
    def source_8bit(self) -> Path:
        return self.stretched if self.stretched is not None else self.path

    def describe(self) -> dict:
        """Deterministic facts for the manifest (no times, no absolute work paths)."""
        return {"file": self.path.name, "bytes": self.path.stat().st_size, "count": self.count, "dtype": self.dtype, "nodata": self.nodata,
                "epsg": self.epsg, "width": self.width, "height": self.height, "res": [round(r, 9) for r in self.res],
                "bounds": [round(b, 6) for b in self.bounds], "stretch_lo": self.lo, "stretch_hi": self.hi, "n_valid_px": self.n_valid,
                "valid_px": self.valid_px, "valid_km2": round(self.valid_area_m2 / 1e6, 3)}


def find_scenes(map_dir) -> list[Path]:
    """Every .tif / .tiff under map_dir, in sorted order of the relative path (the order decides who wins in an overlap)."""
    root = Path(map_dir)
    files = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in SUFFIXES]
    return sorted(files, key=lambda p: p.relative_to(root).as_posix())


def inspect(path) -> Scene:
    """Header facts of one GeoTIFF (no pixels are read). Raises ValueError for a file that cannot be a map (no georeference)."""
    with rasterio.open(path) as r:
        if r.crs is None:
            raise ValueError(f"{path}: no coordinate reference system (not a georeferenced GeoTIFF)")
        if r.count not in (1, 3, 4) and r.count < 1:
            raise ValueError(f"{path}: {r.count} bands")
        return Scene(Path(path), r.count, r.dtypes[0], r.nodata, r.crs.to_epsg(), r.crs.to_wkt(), r.width, r.height, tuple(r.bounds),
                     (abs(r.transform.a), abs(r.transform.e)))


def out_band_count(scenes: list[Scene]) -> int:
    """Bands of the mosaic: 3 when any scene has 3 or more bands (a 1-band scene is repeated three times), else 1. A 2-band scene is refused."""
    counts = {s.count for s in scenes}
    if 2 in counts:
        raise ValueError(f"a 2-band scene cannot be mapped to gray or RGB ({[s.path.name for s in scenes if s.count == 2]})")
    return 3 if max(counts) >= 3 else 1


# ---- stretch -----------------------------------------------------------------------------------------------------------------

def histogram_limits(hist: np.ndarray, pct=(2, 98), nodata: int = 0) -> tuple[float, float]:
    """Exact (lo, hi) percentiles of the valid pixels from a 65536-bin histogram."""
    h = np.asarray(hist, np.int64).copy()
    if 0 <= nodata < len(h):
        h[nodata] = 0
    cum = np.cumsum(h)
    if cum[-1] == 0:
        raise ValueError("the scene has no valid pixel")
    return tuple(float(np.searchsorted(cum, p / 100 * cum[-1])) for p in pct)


def scan_uint16(path, nodata: int, log=None) -> np.ndarray:
    """One pass over the file in row strips: the histogram of all values of all bands."""
    hist = np.zeros(65536, np.int64)
    with rasterio.open(path) as r:
        for r0 in range(0, r.height, STRIP_ROWS):
            a = r.read(window=Window(0, r0, r.width, min(STRIP_ROWS, r.height - r0)))
            hist += np.bincount(a.ravel(), minlength=65536)
            if log and (r0 // STRIP_ROWS) % 20 == 0:
                log(f"  {Path(path).name}: histogram, row {r0}/{r.height}")
    return hist


def sample_limits(path, nodata: float, pct) -> tuple[float, float, int]:
    """(lo, hi, n_valid) from a decimated read, for a type without an exact histogram."""
    with rasterio.open(path) as r:
        k = max(1, int(np.ceil(max(r.width, r.height) / SAMPLE_PX)))
        a = r.read(out_shape=(r.count, -(-r.height // k), -(-r.width // k)), resampling=rasterio.enums.Resampling.nearest).astype(np.float64)
    ok = np.isfinite(a) & (a != nodata)
    if not ok.any():
        raise ValueError(f"{path}: no valid pixel in the sample")
    lo, hi = np.percentile(a[ok], pct)
    return float(lo), float(hi), int(ok.sum())


def count_valid_px(path, nodata: float) -> int:
    """Pixels of band 1 whose value is not nodata (one pass in row strips)."""
    n = 0
    with rasterio.open(path) as r:
        for r0 in range(0, r.height, STRIP_ROWS):
            a = r.read(1, window=Window(0, r0, r.width, min(STRIP_ROWS, r.height - r0)))
            n += int(np.count_nonzero(a != nodata))
    return n


def order_scenes(scenes: list) -> list:
    """The mosaic order: the scene with the most valid ground area first, ties by relative path (so the order is fixed by the data alone).
    The first scene wins wherever it has data; the others only fill what is still empty."""
    return sorted(scenes, key=lambda s: (-s.valid_area_m2, s.path.as_posix()))


def stretch_value(a: np.ndarray, lo: float, hi: float, nodata: float = 0.0) -> np.ndarray:
    """Counts -> uint8: valid pixels (!= nodata) onto 1..255 with the limits clipped, nodata -> 0."""
    v = np.clip(1.0 + 254.0 * (a.astype(np.float32) - np.float32(lo)) / np.float32(hi - lo), 1, 255)
    return np.where((a != nodata) & np.isfinite(a), v, 0).astype(np.uint8)


def stretch_scene(s: Scene, work_dir, index: int = 0, pct=(2, 98), log=print) -> Scene:
    """Fill s.lo / s.hi and, for a non-8-bit scene, write the 8-bit GeoTIFF (same grid and bands, nodata 0) to work_dir."""
    if not s.needs_stretch:
        s.notes.append("8-bit: used as it is")
        s.valid_px = count_valid_px(s.path, s.nodata_value)
        return s
    if s.dtype == "uint16":
        hist = scan_uint16(s.path, int(s.nodata_value), log)
        s.lo, s.hi = histogram_limits(hist, pct, int(s.nodata_value))
        s.n_valid = int(hist.sum() - hist[int(s.nodata_value)])
        s.valid_px = s.n_valid // s.count
    else:
        s.lo, s.hi, s.n_valid = sample_limits(s.path, s.nodata_value, pct)
        s.notes.append(f"{s.dtype}: limits from a decimated sample")
        s.valid_px = count_valid_px(s.path, s.nodata_value)
    if not s.hi > s.lo:
        s.hi = s.lo + 1.0
    log(f"{s.path.name}: {s.dtype}, {s.count} band(s), valid {s.n_valid / 1e6:.0f} Mpx, stretch {pct[0]}-{pct[1]} % -> {s.lo:.0f}..{s.hi:.0f}")
    out = Path(work_dir) / f"scene_{index:02d}_8bit.tif"
    out.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(s.path) as src:
        prof = dict(driver="GTiff", dtype="uint8", count=src.count, width=src.width, height=src.height, crs=src.crs, transform=src.transform,
                    tiled=True, blockxsize=512, blockysize=512, compress="deflate", predictor=2, BIGTIFF="IF_SAFER", nodata=0)
        with rasterio.open(out, "w", **prof) as dst:
            for r0 in range(0, src.height, 2048):
                for c0 in range(0, src.width, 2048):
                    w = Window(c0, r0, min(2048, src.width - c0), min(2048, src.height - r0))
                    dst.write(stretch_value(src.read(window=w), s.lo, s.hi, s.nodata_value), window=w)
                if (r0 // 2048) % 8 == 0:
                    log(f"  {s.path.name}: stretched rows up to {min(r0 + 2048, src.height)}/{src.height}")
    s.stretched = out
    return s
