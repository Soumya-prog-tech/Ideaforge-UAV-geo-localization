"""Reference figures and per-frame raw statistics; run after ref_map. Writes outputs/reference/{map_overview,queries_contact,query_hists,ref_vs_thermaluav}.png and outputs/reference/work/{ref_S.json,ref_meta_stats.parquet}.

Run from the repo root: PYTHONPATH=. python scripts/reference/ref_fig.py
"""
import numpy as np, pandas as pd, json, cv2, rasterio, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image
from pyproj import Transformer
SP="outputs/reference/work"
R="data/reference/images/"; O="outputs/reference/"
import os; os.makedirs("outputs/reference/work", exist_ok=True)
m=pd.read_csv(R+"metadata.csv"); S={}
img=lambda f: np.array(Image.open(R+f)).astype(np.float64)
# ---- per-frame raw statistics over all 500
st=[]
for f in m.filename:
    a=img(f); p=np.percentile(a,[1,50,99]); st.append([a.min(),p[0],p[1],p[2],a.max(),a.std()])
st=np.array(st); m["raw_min"],m["raw_p1"],m["raw_p50"],m["raw_p99"],m["raw_max"],m["raw_std"]=st.T
m["span"]=m.raw_p99-m.raw_p1
print(m[["raw_min","raw_p1","raw_p50","raw_p99","raw_max","span"]].describe(percentiles=[.05,.5,.95]).round(0).T.to_string())
S["raw_value_range_all500"]={c:[float(m[c].min()),float(m[c].median()),float(m[c].max())] for c in ["raw_min","raw_p1","raw_p50","raw_p99","raw_max","span"]}
print("median hist", np.histogram(m.raw_p50, bins=10)); print("corr alt vs median", np.corrcoef(m.alt, m.raw_p50)[0,1].round(3), "alt vs span", np.corrcoef(m.alt,m.span)[0,1].round(3))
print("quantiles of median", np.percentile(m.raw_p50,[0,10,25,50,75,90,100]))
# duplicates / lowest bits
a=img(m.filename[0]).astype(int); print("distinct vals frame0", len(np.unique(a)), "gcd", np.gcd.reduce(np.unique(a)))
# ---- distortion / effective FOV
K=np.array([[m.cam_fx[0],0,m.cam_cx[0]],[0,m.cam_fy[0],m.cam_cy[0]],[0,0,1]]); D=np.array([m.cam_k1[0],m.cam_k2[0],m.cam_p1[0],m.cam_p2[0],m.cam_k3[0]])
pts=np.array([[0,128],[320,128],[160,0],[160,256],[0,0],[320,256]],np.float64).reshape(-1,1,2)
u=cv2.undistortPoints(pts,K,D).reshape(-1,2); print("undistorted normalized x,y of edge-mids/corners:\n", u.round(3))
print("effective HFOV deg", np.degrees(np.arctan(-u[0,0]))+np.degrees(np.arctan(u[1,0])), "VFOV", np.degrees(np.arctan(-u[2,1]))+np.degrees(np.arctan(u[3,1])))
hf=np.degrees(np.arctan(-u[0,0]))+np.degrees(np.arctan(u[1,0])); vf=np.degrees(np.arctan(-u[2,1]))+np.degrees(np.arctan(u[3,1]))
S["camera"]={"fx":float(K[0,0]),"fy":float(K[1,1]),"cx":float(K[0,2]),"cy":float(K[1,2]),"dist_k1_k2_p1_p2_k3":[float(x) for x in D],"hfov_pinhole_deg":float(2*np.degrees(np.arctan(160/K[0,0]))),"vfov_pinhole_deg":float(2*np.degrees(np.arctan(128/K[1,1]))),"hfov_undistorted_edge_mid_deg":float(hf),"vfov_undistorted_edge_mid_deg":float(vf),"corner_undistorted_xy":u[4:].tolist()}
# nadir ground footprint of the undistorted image (flat ground, zero tilt)
x_l,x_r,y_t,y_b=-u[0,0],u[1,0],-u[2,1],u[3,1]
fw_eff=m.alt*(x_l+x_r); fh_eff=m.alt*(y_t+y_b); fw_pin=320*m.alt/K[0,0]; fh_pin=256*m.alt/K[1,1]
S["footprint_m"]={"naive_pinhole_w_med_min_max":[float(fw_pin.median()),float(fw_pin.min()),float(fw_pin.max())],"naive_h":[float(fh_pin.median()),float(fh_pin.min()),float(fh_pin.max())],
 "undistorted_w":[float(fw_eff.median()),float(fw_eff.min()),float(fw_eff.max())],"undistorted_h":[float(fh_eff.median()),float(fh_eff.min()),float(fh_eff.max())]}
print("footprint undistorted w/h med", fw_eff.median().round(0), fh_eff.median().round(0), "range w", fw_eff.min().round(0), fw_eff.max().round(0))
# ---- map overview with quicklooks
a=np.load(SP+"/map_dec16.npy").astype(np.float32); ds=rasterio.open("data/reference/small_sat_area/PNEO3_acq20260114_dela3b31007.tif"); b=ds.bounds
valid=a[0]>0
def st_(x,lo=2,hi=98):
    v=x[valid]; l,h=np.percentile(v,[lo,hi]); return np.clip((x-l)/(h-l),0,1)
# order test: NDVI with (NIR=b4, R=b1) versus (NIR=b6,R=b4)
nd1=(a[3]-a[0])/(a[3]+a[0]+1e-6); nd2=(a[5]-a[3])/(a[5]+a[3]+1e-6); ndw=(a[1]-a[3])/(a[1]+a[3]+1e-6)
for nm,nd in [("(b4-b1)/(b4+b1) NIR=b4,R=b1",nd1),("(b6-b4)/(b6+b4) NIR=b6,R=b4",nd2)]:
    v=nd[valid]; print("NDVI",nm,"p5/50/95",np.percentile(v,[5,50,95]).round(2),"frac>0.3",round(float((v>0.3).mean()),3))
S["band_order_test"]={"ndvi_b4_b1_frac_gt_0.3":float((nd1[valid]>0.3).mean()),"ndvi_b6_b4_frac_gt_0.3":float((nd2[valid]>0.3).mean()),"corr":np.corrcoef(a.reshape(6,-1)[:,valid.ravel()]).round(3).tolist()}
rgb=np.dstack([st_(a[0]),st_(a[1]),st_(a[2])]); fc=np.dstack([st_(a[3]),st_(a[0]),st_(a[1])])
rgb[~valid]=0.12; fc[~valid]=0.12
T=Transformer.from_crs(4326,ds.crs,always_xy=True); e,n=T.transform(m.lon_gtruth.values,m.lat_gtruth.values)
col=(e-b.left)/(0.3*16); row=(b.top-n)/(0.3*16)
fig,ax=plt.subplots(1,2,figsize=(18,6.2))
for A,im,t in zip(ax,[rgb,fc],["RGB (bands 1,2,3)","NIR false colour (bands 4,1,2)"]):
    A.imshow(im); sc=A.scatter(col,row,c=m.alt,s=5,cmap="viridis"); A.set_title(f"{t}: map {a.shape[2]*16*0.3/1000:.1f} x {a.shape[1]*16*0.3/1000:.1f} km, 500 query positions (colour = alt m)"); A.set_axis_off()
plt.colorbar(sc,ax=ax[1],fraction=0.03,label="alt (m)"); plt.tight_layout(); plt.savefig(O+"map_overview.png",dpi=110); plt.close()
S["map_valid_frac_decimated"]=float(valid.mean())
# ---- contact sheet: 24 frames spread over altitude (sorted) , per-frame p1-p99
order=np.argsort(m.alt.values); pick=order[np.linspace(0,499,24).round().astype(int)]
fig,axs=plt.subplots(4,6,figsize=(18,12))
for A,i in zip(axs.ravel(),pick):
    x=img(m.filename[i]); l,h=np.percentile(x,[1,99]); A.imshow(np.clip((x-l)/(h-l),0,1),cmap="gray"); A.set_title(f"alt {m.alt[i]:.0f} m  yaw {m.yaw[i]:.0f}  p50 {np.median(x):.0f}",fontsize=9); A.axis("off")
plt.suptitle("Reference queries (320x256 raw 16-bit), sorted by altitude, per-frame p1-p99 stretch"); plt.tight_layout(); plt.savefig(O+"queries_contact.png",dpi=90); plt.close()
sel=pick[[0,5,10,14,19,23]]
fig,axs=plt.subplots(2,3,figsize=(15,7))
for A,i in zip(axs.ravel(),sel):
    x=img(m.filename[i]); A.hist(x.ravel(),bins=200); A.set_title(f"alt {m.alt[i]:.0f} m  min {x.min():.0f} max {x.max():.0f}  distinct {len(np.unique(x))}",fontsize=9); A.set_xlabel("raw 16-bit value")
plt.tight_layout(); plt.savefig(O+"query_hists.png",dpi=90); plt.close()
# ---- ref vs Thermal-UAV
t=pd.read_parquet("data/processed/thermal_uav_meta.parquet"); t=t[t.split=="dev"]
rng=np.random.default_rng(1); ti=list(t[t.day_night=="day"].sample(3,random_state=1).index)+list(t[t.day_night=="night"].sample(3,random_state=1).index)
ri=pick[[1,6,11,12,18,22]]
fig,axs=plt.subplots(2,6,figsize=(21,7.2))
for j,i in enumerate(ri):
    x=img(m.filename[i]); l,h=np.percentile(x,[1,99]); axs[0,j].imshow(np.clip((x-l)/(h-l),0,1),cmap="gray",aspect="equal"); axs[0,j].set_title(f"REF 320x256 16-bit  alt {m.alt[i]:.0f} m",fontsize=9); axs[0,j].axis("off")
tt=[]
for j,i in enumerate(ti):
    r=t.loc[i]; x=np.array(Image.open("data/thermal_uav/"+r["path"]).convert("L")).astype(float); l,h=np.percentile(x,[1,99])
    axs[1,j].imshow(np.clip((x-l)/(h-l+1e-9),0,1),cmap="gray",aspect="equal"); axs[1,j].set_title(f"Thermal-UAV 1280x1024 8-bit  {r.day_night}  agl {r.agl:.0f} m",fontsize=9); axs[1,j].axis("off")
plt.tight_layout(); plt.savefig(O+"ref_vs_thermaluav.png",dpi=80); plt.close()
S["thermal_uav"]={"n_dev":int(len(t)),"agl_med_min_max":[float(t.agl.median()),float(t.agl.min()),float(t.agl.max())],"gsd_m_med":float(t.gsd_m.median()),"footprint_w_med":float(t.footprint_w_m.median()),"footprint_h_med":float(t.footprint_h_m.median()),"day_night":t.day_night.value_counts().to_dict()}
print(S["thermal_uav"])
json.dump(S,open(SP+"/ref_S.json","w"),indent=1,default=float)
m.to_parquet(SP+"/ref_meta_stats.parquet")
