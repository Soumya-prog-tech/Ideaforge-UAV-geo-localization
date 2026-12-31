"""Unzip each new Cartosat patch and store its BAND.tif deflate-compressed + tiled (like data/reference-3), one at a time.

    python compress_patches.py <out_dir> <zip> [<zip> ...]

Per zip: BAND.tif -> <out_dir>/<id>/BAND.tif (deflate, predictor 2, 256 px tiles, BIGTIFF); sidecars copied as they are; the raw
unzipped tif is deleted right after, so the peak extra disk is about one raw patch (~11 GB). Pixel values are unchanged (lossless).
"""
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window

out = Path(sys.argv[1])
for z in map(Path, sys.argv[2:]):
    pid = z.stem.split("-")[0]
    dst = out / pid
    if (dst / "BAND.tif").exists() and (dst / ".done").exists():
        print(pid, "already done", flush=True)
        continue
    dst.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tmp = dst / "raw"
    tmp.mkdir(exist_ok=True)
    with zipfile.ZipFile(z) as zf:
        for name in zf.namelist():
            if name.endswith("/"):
                continue
            target = tmp if name.endswith("BAND.tif") else dst
            with zf.open(name) as src, open(target / Path(name).name, "wb") as f:
                shutil.copyfileobj(src, f, 64 << 20)
    raw = tmp / "BAND.tif"
    with rasterio.open(raw) as s:
        prof = {**s.profile, "driver": "GTiff", "compress": "deflate", "predictor": 2, "tiled": True, "blockxsize": 256, "blockysize": 256,
                "BIGTIFF": "YES"}
        with rasterio.open(dst / "BAND.tif", "w", **prof) as d:
            step = 4096
            for r0 in range(0, s.height, step):
                w = Window(0, r0, s.width, min(step, s.height - r0))
                d.write(s.read(window=w), window=w)
        # lossless check on a few windows
        with rasterio.open(dst / "BAND.tif") as d:
            for r0 in (0, s.height // 2, s.height - 512):
                w = Window(s.width // 3, r0, 512, 512)
                assert np.array_equal(s.read(window=w), d.read(window=w)), f"{pid}: compressed copy differs"
    sizes = (raw.stat().st_size, (dst / "BAND.tif").stat().st_size)
    raw.unlink()
    tmp.rmdir()
    (dst / ".done").write_text("ok")
    print(f"{pid}: {sizes[0] / 2**30:.1f} GiB -> {sizes[1] / 2**30:.1f} GiB in {time.time() - t0:.0f} s", flush=True)
print("all done", flush=True)
