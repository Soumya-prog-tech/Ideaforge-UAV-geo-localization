"""One synthetic frame through the whole path before READY (CUDA context, kernel loading), at the middle of the feature grid."""

import tempfile
from pathlib import Path

import cv2
import numpy as np

from geoloc.geometry.crs import utm_to_latlon


def warm_up(loc, log) -> None:
    g = next(iter(loc.pipe.grids.values()))
    e, n = g.transform * (g.features.shape[1] / 2, g.features.shape[0] / 2)
    lat, lon = utm_to_latlon(float(e), float(n), int(g.epsg))
    yy, xx = np.mgrid[0:256, 0:320]
    frame = (20000 + 6000 * np.sin(xx / 17.0) * np.cos(yy / 23.0) + 3000 * np.sin((xx + yy) / 7.0)).astype(np.uint16)
    row = {"filename": "warmup.png", "lat_sc": repr(float(lat)), "lon_sc": repr(float(lon)), "alt": "150", "yaw": "0", "pitch": "0", "roll": "0",
           "cam_fx": "200.27", "cam_fy": "200.20", "cam_cx": "158.88", "cam_cy": "131.69", "cam_k1": "-0.2570", "cam_k2": "0.0483",
           "cam_k3": "0", "cam_p1": "0.0001", "cam_p2": "0.0015"}
    with tempfile.TemporaryDirectory(prefix="warm_") as d:
        cv2.imwrite(str(Path(d) / "warmup.png"), frame)
        ans = loc.locate(row, Path(d) / "warmup.png")
    log(f"warm-up done ({ans.status})")
