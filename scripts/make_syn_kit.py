"""A benzene-ir pokhran generated dataset (3 or 4) -> the kit format, for bench (configs/datasets/pp_syn*.yaml).

    python scripts/make_syn_kit.py --src <hf download of the dataset> --prefix syn4 --out data/syn4_kit --meta-out data/processed/syn4_meta.parquet --n 4000 --shards 4
    python scripts/make_syn_kit.py --src <dataset-3> --prefix syn3 --out data/syn3_kit --meta-out data/processed/syn3_meta.parquet --n 4000 --sample 2000 --sample-seed 1 --shards 4

Picks --n samples (seeded, the source's own altitude mix), writes images/<name>.png (the 16-bit ir frame, unchanged) and
metadata.csv in the organiser's columns. The truth is the sample's pose (lat, lon). The search centre is the truth moved by a
uniform draw in a 5 km disc (geoloc.eval.priors, seed 0, per file name), as for the real sets. Role per sample: 2 km UTM blocks,
hashed: 15 % of the blocks are `val`, the rest `train`. Also writes the split table (filename, alt, split, block).
--shards N: also <out minus _kit>_p<k>_kit for k < N (rows k::N of the kit, or of a --sample of it), images linked, with their split tables:
the gate data runs run one shard per box.
"""
import argparse
import hashlib
import io
import json
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer

from geoloc.eval.priors import offset_points, sample_offsets_by_name

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--out", default="data/syn4_kit")
ap.add_argument("--meta-out", default="data/processed/syn4_meta.parquet")
ap.add_argument("--n", type=int, default=4000)
ap.add_argument("--prefix", default="syn4")
ap.add_argument("--shards", type=int, default=0)
ap.add_argument("--sample", type=int, default=0, help="shard a seeded sample of this many kit rows instead of all of them")
ap.add_argument("--sample-seed", type=int, default=1)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--val-frac", type=float, default=0.15)
ap.add_argument("--radius-m", type=float, default=4980.0)
a = ap.parse_args()

src, out = Path(a.src).expanduser(), Path(a.out)
cam = json.loads((src / "camera.json").read_text())
K, dist = np.array(cam["K"]), cam["distortion_coeffs_k1_k2_p1_p2_k3"]
d = pd.read_csv(src / "metadata.csv")
pick = d.sample(n=min(a.n, len(d)), random_state=a.seed).sort_index()

e, n = Transformer.from_crs(4326, 32642, always_xy=True).transform(pick.lon.to_numpy(), pick.lat.to_numpy())
block = [f"E{int(x // 2000)}_N{int(y // 2000)}" for x, y in zip(e, n)]
val = [int(hashlib.sha256(b.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < a.val_frac for b in block]

names = [f"{a.prefix}_{Path(p).stem}.png" for p in pick.image_ir]
az, dd = sample_offsets_by_name(names, a.radius_m, 0)
slat, slon = offset_points(pick.lat.to_numpy(), pick.lon.to_numpy(), az, dd)
meta = pd.DataFrame({
    "filename": names, "lat_sc": slat, "lon_sc": slon, "lat_gtruth": pick.lat.to_numpy(), "lon_gtruth": pick.lon.to_numpy(),
    "alt": pick.alt_m.to_numpy(), "alt_takeoff_pt_dem": 0.0, "yaw": pick.yaw_deg.to_numpy(), "pitch": pick.pitch_deg.to_numpy(),
    "roll": pick.roll_deg.to_numpy(), "cam_fx": K[0, 0], "cam_fy": K[1, 1], "cam_cx": K[0, 2], "cam_cy": K[1, 2],
    "cam_k1": dist[0], "cam_k2": dist[1], "cam_k3": dist[4], "cam_p1": dist[2], "cam_p2": dist[3]})

img_dir = out / "images"
img_dir.mkdir(parents=True, exist_ok=True)
want = {p: nm for p, nm in zip(pick.image_ir, names)}
for shard in sorted((src / "shards").glob("*.tar")):
    with tarfile.open(shard) as t:
        for m in t:
            if m.name in want:
                (img_dir / want[m.name]).write_bytes(t.extractfile(m).read())
missing = [nm for nm in names if not (img_dir / nm).exists()]
if missing:
    raise SystemExit(f"{len(missing)} images not found in the shards, e.g. {missing[:3]}")
meta.to_csv(img_dir / "metadata.csv", index=False)
meta.to_csv(out / "metadata.csv", index=False)
Path(a.meta_out).parent.mkdir(parents=True, exist_ok=True)
pd.DataFrame({"filename": names, "alt": meta.alt, "split": np.where(val, "val", "train"), "block": block}).to_parquet(a.meta_out, index=False)
print(f"{len(meta)} frames -> {out} (train {len(val) - sum(val)}, val {sum(val)}; alt median {meta.alt.median():.0f} m, "
      f">=2000 m {np.mean(meta.alt >= 2000):.2f}; search centre distance median {np.median(dd):.0f} m)")

if a.shards:
    import os
    st = pd.read_parquet(a.meta_out)
    rows = meta.sample(a.sample, random_state=a.sample_seed).sort_index() if a.sample else meta
    stem = str(out).removesuffix("_kit")
    for k in range(a.shards):
        part = rows.iloc[k::a.shards]
        d = Path(f"{stem}_p{k}_kit")
        d.mkdir(parents=True, exist_ok=True)
        if not (d / "images").exists():
            os.symlink(os.path.relpath(out / "images", d), d / "images")
        part.to_csv(d / "metadata.csv", index=False)
        sp = Path(a.meta_out).with_name(Path(a.meta_out).name.replace("_meta", f"_p{k}_meta"))
        st[st.filename.isin(part.filename)].to_parquet(sp, index=False)
        print(f"shard {k}: {len(part)} frames -> {d}, split table {sp}")
