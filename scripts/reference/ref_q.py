"""Inventory of the reference queries: metadata table, PNG modes, dtype and value statistics (prints only).

Run from the repo root: PYTHONPATH=. python scripts/reference/ref_q.py
"""
import pandas as pd, numpy as np, glob, json
from PIL import Image
R="data/reference/images/"
m=pd.read_csv(R+"metadata.csv"); print(m.shape); print(m.describe().T.to_string())
print(m.filename.nunique(), (m.filename.map(lambda f: __import__('os').path.exists(R+f))).sum())
# png info
rng=np.random.default_rng(0); sel=rng.choice(len(m),200,replace=False)
modes={}; stats=[]
for i in sel:
    im=Image.open(R+m.filename[i]); a=np.array(im)
    modes[(im.mode,a.dtype.str,a.shape)]=modes.get((im.mode,a.dtype.str,a.shape),0)+1
    stats.append([a.min(),np.percentile(a,1),np.percentile(a,50),np.percentile(a,99),a.max(),len(np.unique(a))])
print(modes); s=np.array(stats); print("min/p1/p50/p99/max/nunique: mean", s.mean(0).round(1), "min", s.min(0), "max", s.max(0))
im=Image.open(R+m.filename[0]); print(im.info, im.size, im.mode)
