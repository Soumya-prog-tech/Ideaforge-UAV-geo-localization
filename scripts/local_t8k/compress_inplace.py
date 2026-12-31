"""Losslessly re-store one GeoTIFF as deflate + predictor 2 + 256 px tiles, verified pixel by pixel over the WHOLE image, then swap it in.

    python compress_inplace.py <path/to/BAND.tif>

Writes <name>.deflate.tif next to it, compares every pixel in 4096-row bands, and only then replaces the original (os.replace).
On any difference the original is kept and the compressed copy removed.
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window

src = Path(sys.argv[1])
dst = src.with_suffix(".deflate.tif")
t0 = time.time()
with rasterio.open(src) as s:
    prof = {**s.profile, "driver": "GTiff", "compress": "deflate", "predictor": 2, "tiled": True, "blockxsize": 256, "blockysize": 256, "BIGTIFF": "YES"}
    step = 4096
    with rasterio.open(dst, "w", **prof) as d:
        for r0 in range(0, s.height, step):
            w = Window(0, r0, s.width, min(step, s.height - r0))
            d.write(s.read(window=w), window=w)
    print(f"written in {time.time() - t0:.0f} s; verifying every pixel", flush=True)
    with rasterio.open(dst) as d:
        assert (d.width, d.height, d.count, d.crs, d.transform, d.nodata) == (s.width, s.height, s.count, s.crs, s.transform, s.nodata), "georeference differs"
        for r0 in range(0, s.height, step):
            w = Window(0, r0, s.width, min(step, s.height - r0))
            if not np.array_equal(s.read(window=w), d.read(window=w)):
                dst.unlink()
                sys.exit(f"DIFFERENCE in rows {r0}..{r0 + step}: original kept, compressed copy removed")
a, b = src.stat().st_size, dst.stat().st_size
os.replace(dst, src)
print(f"OK: {src} {a / 2**30:.1f} GiB -> {b / 2**30:.1f} GiB, identical pixels, {time.time() - t0:.0f} s", flush=True)
