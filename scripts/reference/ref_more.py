"""Flight-group heuristics, prior check and mismatch numbers; run after ref_fig. Writes outputs/reference/summary.json.

Run from the repo root: PYTHONPATH=. python scripts/reference/ref_more.py
"""
import numpy as np, pandas as pd, json
from pyproj import Transformer
from scipy.cluster.hierarchy import fcluster, linkage
m=pd.read_parquet("outputs/reference/work/ref_meta_stats.parquet")
S=json.load(open("outputs/reference/work/ref_S.json"))
T=Transformer.from_crs(4326,32643,always_xy=True); e,n=T.transform(m.lon_gtruth.values,m.lat_gtruth.values)
# flight groups: altitude band x spatial clusters (no timestamps; heuristic)
alt_band=np.where(m.alt<130,"low (100-130 m)",np.where(m.alt<260,"mid (130-260 m)","high (260-351 m)"))
print(pd.Series(alt_band).value_counts().to_dict())
print(m.groupby(alt_band).agg(n=("alt","size"),alt_med=("alt","median"),p50_med=("raw_p50","median"),span_med=("span","median")).round(0))
# priors: absent
print("sc==gt:", (m.lat_sc==m.lat_gtruth).all(), (m.lon_sc==m.lon_gtruth).all())
# step length between consecutive frames sorted by...? file order is hashed -> use nearest-neighbour distance
from scipy.spatial import cKDTree
pts=np.c_[e,n]; d,_=cKDTree(pts).query(pts,k=2); nn=d[:,1]; print("NN spacing m: p5/50/95", np.percentile(nn,[5,50,95]).round(1))
# alt-wise: bins of alt: number of distinct plateau values
print("alt plateau counts (rounded 10 m):", pd.Series((m.alt/10).round()*10).value_counts().sort_index().to_dict())
# tilt
unw=lambda a: ((a+180)%360)-180; p=np.radians(unw(m.pitch)); r=np.radians(unw(m.roll)); tilt=np.degrees(np.arccos(np.clip(np.cos(p)*np.cos(r),-1,1)))
print("tilt (if pitch/roll are offsets from nadir) deg p50/p90/max", np.percentile(tilt,[50,90,100]).round(1))
# GSD, sigma
gsd=m.alt/m.cam_fx; sig=np.sqrt(8**2+(3*gsd)**2)
# heading
print("yaw: p5/50/95", np.percentile(m.yaw,[5,50,95]).round(0), "circular mean/R:", np.degrees(np.arctan2(np.sin(np.radians(m.yaw)).mean(),np.cos(np.radians(m.yaw)).mean()))%360, np.hypot(np.sin(np.radians(m.yaw)).mean(),np.cos(np.radians(m.yaw)).mean()).round(2))
# map area
valid_frac=S["map_valid_frac_decimated"]; area=22096*13840*0.3**2/1e6; print("map bbox area km2",area,"valid frac",valid_frac,"valid km2",area*valid_frac)
# prep estimate (results_full DINOv2 rows: preprocess_s_100km=17622 s, storage_gb_100km=51.08 per 100x100 km = 10,000 km2)
s_km2=17622.2061/10000; gb_km2=51.0813/10000
print("prep s", area*s_km2, "valid area", area*valid_frac*s_km2, "storage MB", area*gb_km2*1000, area*valid_frac*gb_km2*1000)
# prior disc vs map
import math
print("5 km prior disc area km2", math.pi*25, " > map bbox", area)
# distance of queries to nodata: skip. distance to bbox edge computed earlier 622 m
# sigma / footprint tables to JSON
S.update({"n_frames":int(len(m)),"gt_present":True,"prior_present":False,"lat_sc_equals_gt":True,
 "alt_m":{"min":float(m.alt.min()),"p50":float(m.alt.median()),"max":float(m.alt.max()),"bands":pd.Series(alt_band).value_counts().to_dict()},
 "gsd_m_per_px":{"min":float(gsd.min()),"p50":float(gsd.median()),"p95":float(gsd.quantile(.95)),"max":float(gsd.max())},
 "sigma_m":{"min":float(sig.min()),"p50":float(sig.median()),"max":float(sig.max())},
 "tilt_deg":{"p50":float(np.median(tilt)),"p90":float(np.percentile(tilt,90)),"max":float(tilt.max())},
 "pitch_unwrapped_deg":{"min":float(unw(m.pitch).min()),"p50":float(unw(m.pitch).median()),"max":float(unw(m.pitch).max())},
 "roll_unwrapped_deg":{"min":float(unw(m.roll).min()),"p50":float(unw(m.roll).median()),"max":float(unw(m.roll).max())},
 "yaw_deg":{"min":float(m.yaw.min()),"max":float(m.yaw.max()),"hist8":np.histogram(m.yaw,bins=8,range=(0,360))[0].tolist()},
 "query_extent_km":[float((e.max()-e.min())/1000),float((n.max()-n.min())/1000)],"queries_inside_map":500,"min_dist_to_map_bbox_edge_m":621.95,
 "nn_spacing_m":{"p5":float(np.percentile(nn,5)),"p50":float(np.percentile(nn,50)),"p95":float(np.percentile(nn,95))},
 "map":{"file":"small_sat_area/PNEO3_acq20260114_dela3b31007.tif","driver":"GTiff (packbits, tiled 512, no internal overviews; ERDAS .aux/.pyrx sidecars)","epsg":32643,"gsd_m":0.3,"size_px":[22096,13840],"size_km":[6.629,4.152],"bbox_km2":float(area),"valid_frac":float(valid_frac),"valid_km2":float(area*valid_frac),"bands":6,"dtype":"uint16","nodata":0,"band_order_inferred":["R","G","B","NIR","RedEdge","DeepBlue"]},
 "map_prep_estimate":{"basis":"results_full.csv DINOv2 rows: preprocess_s_100km 17622 s and storage_gb_100km 51.08 GB per 100x100 km (=10,000 km2); the mapprep_* columns are empty","prep_s_bbox":float(area*s_km2),"prep_s_valid":float(area*valid_frac*s_km2),"storage_mb_bbox":float(area*gb_km2*1000),"storage_mb_valid":float(area*valid_frac*gb_km2*1000)}})
json.dump(S,open("outputs/reference/summary.json","w"),indent=1,default=float)
