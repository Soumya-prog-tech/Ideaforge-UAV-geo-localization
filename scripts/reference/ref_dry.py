"""Dry run of the map-prep target grid and WarpedVRT read on the reference map, no store written (prints only).

Run from the repo root: PYTHONPATH=. python scripts/reference/ref_dry.py
"""
import rasterio, numpy as np, yaml
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
from rasterio.windows import Window
from geoloc.offline import map_prep as mp
cfg=yaml.safe_load(open("configs/default.yaml"))["map_prep"]; cfg["src_nodata"]=0
p="data/reference/small_sat_area/PNEO3_acq20260114_dela3b31007.tif"
with rasterio.open(p) as s:
    epsg,tf,w,h=mp.target_grid(s,cfg["gsd_m"]); print("target grid",epsg,w,h,tf.a,tf.c,tf.f, "src epsg", s.crs.to_epsg(), "same grid as src?", abs(tf.c-s.bounds.left)<1e-6 or (tf.c, s.bounds.left))
    print("src_nodata resolved:", mp.resolve_src_nodata(s,"auto"))
    with WarpedVRT(s,crs=f"EPSG:{epsg}",transform=tf,width=w,height=h,resampling=Resampling[cfg["resampling"]],add_alpha=True,src_nodata=0,warp_extras={"UNIFIED_SRC_NODATA":"YES"}) as vrt:
        d=vrt.read(window=Window(w//3,h//2,512,512)); print("vrt read shape",d.shape,d.dtype,"| per band max",d.reshape(d.shape[0],-1).max(1))
        print("loader takes data[3] as alpha, but here data[3] is band 4 (NIR); true alpha is data[6]; data[:3] = bands 1-3 (R,G,B in this file)")
        valid=d[3]>=cfg["valid_alpha_min"]; print("valid frac under the loader's reading (NIR >= 128):",valid.mean().round(3),"; with true alpha (data[6]):",(d[6]>=128).mean().round(3))
        print("max uint16 would be cast into uint8 tmp raster: values >255 =", float((d[:3]>255).mean()))
print("build_mosaic_vrt dtype map has uint16:", "uint16" in mp.GDAL_TYPES)
