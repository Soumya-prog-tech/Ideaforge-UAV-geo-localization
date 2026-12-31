"""Second appearance source of the synthetic engine: a pre-generated thermal map (the generator run once over a whole PAN map, as a
georeferenced raster), sampled through the same camera / DEM ray cast as the PAN view instead of running the generator per sample.

ThermalRaster has the read interface of geoloc.offline.map_store.PreparedMap that geoloc.synth.render.sample_map uses:
    read((left, bottom, right, top) UTM m, gsd_m, resampling) -> .data (1, h, w) uint8, .valid (h, w) bool
on the grid that starts at (left, top) with exactly gsd_m pixels. The raster may be in another CRS (warped on the fly) and of any dtype:
uint8 is used as is; other dtypes are mapped linearly lo..hi -> 0..255 (clipped), with (lo, hi) from the config, else from the raster's
own tags THERMAL_LO / THERMAL_HI, else the 0.5 / 99.5 percentiles of a decimated read of the whole raster (computed once). Nodata, NaN and
masked pixels are invalid; a pixel of the output is valid only when its whole resampling footprint is (as PreparedMap: coverage > 0.99).

describe(path) collects what the raster says about itself (tags of the dataset and band, description, CRS, GSD, dtype, size, overviews):
the provenance record (source PAN map, GSD, day / night style, generator checkpoint) comes from there and from the uploader's notes.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np

DECIMATE_PX = 2048            # longer side of the decimated read for the automatic lo / hi
COVER_MIN = 0.99
MARGIN_PX = 4               # extra source pixels around a request (resampling kernel)


class ThermalRaster:
    def __init__(self, path, epsg: int, scale: tuple | None = None, band: int = 1):
        import rasterio
        self.path, self.epsg, self.band = Path(path), int(epsg), int(band)
        with rasterio.open(self.path) as ds:
            self.dtype = np.dtype(ds.dtypes[self.band - 1])
            self.src_epsg = ds.crs.to_epsg() if ds.crs else None
            self.native_gsd = float(abs(ds.transform.a)) if self.src_epsg == self.epsg else None
            tags = ds.tags()
        if scale is not None:
            self.lo, self.hi = float(scale[0]), float(scale[1])
        elif self.dtype == np.uint8:
            self.lo, self.hi = 0.0, 255.0
        elif "THERMAL_LO" in tags and "THERMAL_HI" in tags:
            self.lo, self.hi = float(tags["THERMAL_LO"]), float(tags["THERMAL_HI"])
        else:
            self.lo, self.hi = self._auto_scale()
        if self.native_gsd is None:
            self.native_gsd = self._gsd_in_target()

    def _auto_scale(self) -> tuple:
        import rasterio
        with rasterio.open(self.path) as ds:
            f = max(ds.width, ds.height) / DECIMATE_PX
            shape = (max(1, int(ds.height / max(f, 1))), max(1, int(ds.width / max(f, 1))))
            a = ds.read(self.band, out_shape=shape, masked=True).astype(np.float64)
        v = a.compressed()
        v = v[np.isfinite(v)]
        if not len(v):
            raise ValueError(f"{self.path}: no valid pixel")
        lo, hi = np.percentile(v, [0.5, 99.5])
        return float(lo), float(max(hi, lo + 1e-6))

    def _gsd_in_target(self) -> float:
        import rasterio
        from rasterio.warp import calculate_default_transform
        with rasterio.open(self.path) as ds:
            tf, _, _ = calculate_default_transform(ds.crs, f"EPSG:{self.epsg}", ds.width, ds.height, *ds.bounds)
        return float(abs(tf.a))

    def to_u8(self, a: np.ndarray) -> np.ndarray:
        """Linear lo..hi -> 0..255, rounded and clipped (identity for uint8 with lo, hi = 0, 255)."""
        x = (a.astype(np.float32) - self.lo) * (255.0 / (self.hi - self.lo))
        return np.clip(x + 0.5, 0, 255).astype(np.uint8)

    def read(self, bounds_utm, gsd_m: float, resampling: str = "average"):
        """Only the source window under the request is read (decimated, through the overviews when they exist, to about gsd_m / 2),
        then warped onto the output grid. Invalid source pixels do not leak into valid ones: data x mask and mask are warped alike and
        divided (a coverage-normalised average)."""
        import rasterio
        from rasterio.enums import Resampling
        from rasterio.transform import Affine
        from rasterio.warp import reproject, transform_bounds
        from rasterio.windows import Window, from_bounds
        left, bottom, right, top = bounds_utm
        width, height = max(1, round((right - left) / gsd_m)), max(1, round((top - bottom) / gsd_m))
        dst_tf = Affine(gsd_m, 0.0, left, 0.0, -gsd_m, top)
        dst_crs = f"EPSG:{self.epsg}"
        kernel = Resampling[resampling]
        empty = SimpleNamespace(data=np.zeros((1, height, width), np.uint8), valid=np.zeros((height, width), bool), gsd_m=gsd_m, epsg=self.epsg)
        with rasterio.open(self.path) as ds:
            sb = (left, bottom, right, top) if self.src_epsg == self.epsg else transform_bounds(dst_crs, ds.crs, left, bottom, right, top)
            w = from_bounds(*sb, transform=ds.transform)
            c0, r0 = max(0, int(np.floor(w.col_off)) - MARGIN_PX), max(0, int(np.floor(w.row_off)) - MARGIN_PX)
            c1 = min(ds.width, int(np.ceil(w.col_off + w.width)) + MARGIN_PX)
            r1 = min(ds.height, int(np.ceil(w.row_off + w.height)) + MARGIN_PX)
            if c1 <= c0 or r1 <= r0:
                return empty
            win = Window(c0, r0, c1 - c0, r1 - r0)
            f = max(1, int(gsd_m / (2 * self.native_gsd)))                      # decimation: source pixels <= half an output pixel
            ow, oh = max(1, (c1 - c0) // f), max(1, (r1 - r0) // f)
            a = ds.read(self.band, window=win, out_shape=(oh, ow), masked=True, resampling=Resampling.average)
            src_tf = ds.window_transform(win) @ Affine.scale((c1 - c0) / ow, (r1 - r0) / oh)
            src_crs = ds.crs
        x = np.ma.filled(a.astype(np.float32), np.nan)
        m = (~np.ma.getmaskarray(a) & np.isfinite(x)).astype(np.float32)
        x = np.where(m > 0, x, 0).astype(np.float32)
        num, cover = np.zeros((height, width), np.float32), np.zeros((height, width), np.float32)
        for src, dst in ((x * m, num), (m, cover)):
            reproject(src, dst, src_transform=src_tf, src_crs=src_crs, dst_transform=dst_tf, dst_crs=dst_crs, resampling=kernel,
                      src_nodata=None, dst_nodata=None)
        valid = cover > COVER_MIN
        vals = num / np.maximum(cover, 1e-6)
        out = np.where(valid, self.to_u8(vals), 0).astype(np.uint8)
        return SimpleNamespace(data=out[None], valid=valid, gsd_m=gsd_m, epsg=self.epsg)


def describe(path) -> dict:
    """Self-description of a thermal raster: dataset / band tags, descriptions, CRS, GSD, dtype, size, nodata, overviews, file size."""
    import rasterio
    p = Path(path)
    with rasterio.open(p) as ds:
        return {"path": str(p), "bytes": p.stat().st_size, "driver": ds.driver, "crs": str(ds.crs), "epsg": ds.crs.to_epsg() if ds.crs else None,
                "gsd": [float(abs(ds.transform.a)), float(abs(ds.transform.e))], "width": ds.width, "height": ds.height,
                "count": ds.count, "dtypes": list(ds.dtypes), "nodata": ds.nodata, "bounds": list(ds.bounds),
                "overviews": ds.overviews(1), "tags": ds.tags(), "band_tags": [ds.tags(i) for i in range(1, ds.count + 1)],
                "descriptions": list(ds.descriptions), "image_structure": ds.tags(ns="IMAGE_STRUCTURE")}


def _grad(a: np.ndarray, valid: np.ndarray) -> np.ndarray:
    import cv2
    x = cv2.GaussianBlur(a.astype(np.float32), (0, 0), 1.0)
    g = np.hypot(cv2.Sobel(x, cv2.CV_32F, 1, 0), cv2.Sobel(x, cv2.CV_32F, 0, 1))
    g = np.where(valid, g, 0)
    return (g - g[valid].mean()) * valid if valid.any() else g


def check_alignment(thermal, gray, bounds: tuple, gsd_m: float = 8.0, tile_m: float = 2000.0, min_valid: float = 0.9,
                    min_response: float = 0.1) -> dict:
    """Raster checks of a thermal map against the PAN map it should come from, on tile_m tiles over `bounds` at gsd_m (both read with the
    same reader interface): per tile the valid shares, the Pearson r of the two images (sign = polarity look), and the shift between
    them by phase correlation of gradient magnitudes (polarity-blind), in metres (+E, +N = thermal content lies E / N of the PAN's).
    Shift statistics use tiles with phase-correlation response >= min_response (fake-raster tests: matched content 0.51-0.54,
    unrelated content 0.010-0.025). Returns a summary and the per-tile rows."""
    import cv2
    left, bottom, right, top = bounds
    rows = []
    for y0 in np.arange(bottom, top - tile_m + 1e-6, tile_m):
        for x0 in np.arange(left, right - tile_m + 1e-6, tile_m):
            b = (float(x0), float(y0), float(x0 + tile_m), float(y0 + tile_m))
            t, p = thermal.read(b, gsd_m, "average"), gray.read(b, gsd_m, resampling="average")
            pd_ = p.data[0] if p.data.shape[0] == 1 else p.data.mean(axis=0)
            both = t.valid & p.valid
            row = {"e0": b[0], "n0": b[1], "thermal_valid": float(t.valid.mean()), "pan_valid": float(p.valid.mean()), "both": float(both.mean())}
            if both.mean() >= min_valid:
                ta, pa = t.data[0].astype(np.float64)[both], pd_.astype(np.float64)[both]
                row["r"] = float(np.corrcoef(ta, pa)[0, 1]) if ta.std() > 0 and pa.std() > 0 else float("nan")
                win = cv2.createHanningWindow(both.shape[::-1], cv2.CV_32F)
                (dx, dy), resp = cv2.phaseCorrelate(_grad(pd_, both) * win, _grad(t.data[0], both) * win)
                row.update({"shift_e_m": float(dx * gsd_m), "shift_n_m": float(-dy * gsd_m), "shift_response": float(resp)})
                row["thermal_mean"], row["thermal_std"] = float(ta.mean()), float(ta.std())
            rows.append(row)
    import pandas as pd
    d = pd.DataFrame(rows)
    ok = d[d.shift_response >= min_response].dropna(subset=["shift_e_m"]) if "shift_e_m" in d else d.iloc[0:0]
    s = np.hypot(ok.shift_e_m, ok.shift_n_m) if len(ok) else np.array([])
    summ = {"tiles": len(d), "tiles_compared": int(d.r.notna().sum()) if "r" in d else 0, "tiles_checked": len(ok), "gsd_m": gsd_m,
            "tile_m": tile_m, "min_response": min_response,
            "response_median": float(d.shift_response.median()) if "shift_response" in d else None,
            "thermal_valid_over_pan": float((d.thermal_valid * d.pan_valid).sum() / max(d.pan_valid.sum(), 1e-9)),
            "shift_m_median": float(np.median(s)) if len(s) else None, "shift_m_p90": float(np.percentile(s, 90)) if len(s) else None,
            "shift_e_m_median": float(ok.shift_e_m.median()) if len(ok) else None, "shift_n_m_median": float(ok.shift_n_m.median()) if len(ok) else None,
            "r_median": float(ok.r.median()) if len(ok) else None, "r_negative_share": float((ok.r < 0).mean()) if len(ok) else None}
    return {"summary": summ, "tiles": d}
