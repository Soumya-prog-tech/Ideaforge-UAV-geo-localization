"""Reference map: band layout, decimated read (writes outputs/reference/work/map_dec16.npy), band statistics, query footprint vs map bounds (prints).

Run from the repo root: PYTHONPATH=. python scripts/reference/ref_map.py
"""
import rasterio, numpy as np, pandas as pd, json, time
from pyproj import Transformer
p="data/reference/small_sat_area/PNEO3_acq20260114_dela3b31007.tif"
out={}
with rasterio.open(p) as ds:
    print("descr", ds.descriptions)
    try: print("colorinterp", ds.colorinterp)
    except Exception as e: print("colorinterp error (pyrx sidecar)", str(e)[:80])
    print("tags", ds.tags(), {k: ds.tags(ns=k) for k in ds.tag_namespaces()})
    t0=time.time(); f=16
    a=ds.read(out_shape=(6, ds.height//f, ds.width//f), resampling=rasterio.enums.Resampling.average)
    print("decimated read", a.shape, round(time.time()-t0,1),"s")
    import os; os.makedirs("outputs/reference/work", exist_ok=True)
    np.save(f"outputs/reference/work/map_dec16.npy", a)
    for b in range(6):
        x=a[b][a[b]>0]; print("band",b+1,"min/p1/p50/p99/max",x.min(),*np.percentile(x,[1,50,99]).round(0),x.max(),"zero frac",round(float((a[b]==0).mean()),4))
    # full-res small window stats
    w=rasterio.windows.Window(ds.width//2-512,ds.height//2-512,1024,1024); c=ds.read(window=w); print("centre tile",c.shape,c.dtype,c.reshape(6,-1).mean(1).round(0))
    print("band corr (decimated):\n", np.corrcoef(a.reshape(6,-1)[:, (a[0]>0).ravel()]).round(2))
    T=Transformer.from_crs(4326, ds.crs, always_xy=True)
    m=pd.read_csv("data/reference/images/metadata.csv")
    e,n=T.transform(m.lon_gtruth.values, m.lat_gtruth.values)
    b=ds.bounds
    inside=(e>b.left)&(e<b.right)&(n>b.bottom)&(n<b.top)
    print("queries inside map:", inside.sum(), "/", len(m))
    print("E range",e.min(),e.max(),"N range",n.min(),n.max())
    print("dist to edge min (m)", np.min(np.minimum.reduce([e-b.left,b.right-e,n-b.bottom,b.top-n])))
    print("extent of queries km", (e.max()-e.min())/1000,(n.max()-n.min())/1000)
