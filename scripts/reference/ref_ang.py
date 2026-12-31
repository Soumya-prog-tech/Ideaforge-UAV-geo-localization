"""Reference attitude, GSD, footprint and sigma_v statistics from metadata.csv (prints only).

Run from the repo root: PYTHONPATH=. python scripts/reference/ref_ang.py
"""
import numpy as np, pandas as pd
m=pd.read_csv("data/reference/images/metadata.csv")
unw=lambda a: ((a+180)%360)-180
m["pitch_u"]=unw(m.pitch); m["roll_u"]=unw(m.roll)
print(m[["alt","yaw","pitch_u","roll_u"]].describe(percentiles=[.01,.05,.5,.95,.99]).T.round(2).to_string())
print("alt unique-ish:", np.sort(m.alt.unique())[:10], m.alt.nunique())
print("alt hist", np.histogram(m.alt, bins=[100,125,150,200,250,300,351])[0])
fx=m.cam_fx.iloc[0]; fy=m.cam_fy.iloc[0]
gsd=m.alt/fx; print("GSD (alt/fx) m/px: ", gsd.describe(percentiles=[.05,.5,.95]).round(3).to_dict())
fw=320*gsd; fh=256*gsd; print("footprint w x h m:", fw.min().round(0), fw.median().round(0), fw.max().round(0), "|", fh.min().round(0), fh.median().round(0), fh.max().round(0))
sig=np.sqrt(8**2+(3*gsd)**2); print("sigma m", sig.describe(percentiles=[.05,.5,.95]).round(2).to_dict())
print("HFOV deg (pinhole, undistorted)", 2*np.degrees(np.arctan(160/fx)), "VFOV", 2*np.degrees(np.arctan(128/fy)), "principal pt offset", 158.88-160, 131.69-128)
print("tilt from nadir deg: median", np.median(np.hypot(m.pitch_u+90*0, m.roll_u)))
print("pitch near 0 means? frac |pitch_u|<20:", (m.pitch_u.abs()<20).mean(), " frac pitch<-80:", (m.pitch_u<-80).mean())
print(np.histogram(m.pitch_u, bins=[-180,-100,-45,-20,-12,-8,-4,0,4,20,45,180])); print(np.histogram(m.roll_u, bins=[-180,-20,-8,-4,-1,1,4,8,20,180]))
print("alt vs time ordering? alt autocorr in file order:", np.corrcoef(m.alt[:-1], m.alt[1:])[0,1].round(3))
print("yaw hist (8 bins)", np.histogram(m.yaw, bins=8, range=(0,360))[0])
# consecutive-frame position steps (file order = hash order?) 
print((m.lat_sc==m.lat_gtruth).all(), (m.lon_sc==m.lon_gtruth).all())
