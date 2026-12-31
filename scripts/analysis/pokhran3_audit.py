"""Leakage audit of benzene-ir/ideaforge-pokhran-generated-dataset-3 (Pokhran-3) against our real high-altitude frames.

Answers, from the dataset's own metadata.csv / camera.json and the real repo benzene-ir/pokhran-uav-geoloc (no images, no GPU):
  1. how the `donor` index maps to real frames (which ordering of the 500 real frames makes altitude / pitch / roll agree with the
     card's sampling rule: donor altitude x lognormal(0.08), pitch +-1, roll +-2);
  2. whether sample POSITIONS come from the donors (distance sample -> its donor's truth);
  3. distance from each sample to the nearest real high frame (all 500 and the 140 held-out), and how many samples' footprints
     cover a held-out frame's truth point.

Downloads (pinned revisions, the existing hf login; nothing is printed about it) go to --cache on the SSD.
    python scripts/analysis/pokhran3_audit.py --cache /media/soumya/Windows-SSD/geoloc/audit_pokhran3
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.path import Path as MPath
from scipy.spatial import cKDTree

from geoloc.geometry.crs import latlon_to_utm
from geoloc.synth import heldout

SYN = ("benzene-ir/ideaforge-pokhran-generated-dataset-3", "201a8aa3b0cf6887d032f0110d49fd9517d35423")
REAL = ("benzene-ir/pokhran-uav-geoloc", "5c5b7a9577abad3b5a2abfef4172054561ae726e")
EPSG = 32642
CORNERS = ("tl", "tr", "br", "bl")


def fetch(repo, rev, name, out):
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(repo, name, repo_type="dataset", revision=rev, local_dir=out))


def wrap(a):
    return (np.asarray(a, float) + 180) % 360 - 180


def pct(x, qs=(10, 50, 90)):
    return {f"p{q}": float(np.percentile(x, q)) for q in qs}


def donor_order(P, R):
    """Agreement of each candidate ordering of the real frames with the card's sampling rule."""
    d = P.donor.to_numpy()
    orders = {"file order": np.arange(len(R)), "sorted filename": np.argsort(R.filename.to_numpy()),
              "sorted alt": np.argsort(R.alt.to_numpy(), kind="stable")}
    out = {}
    for name, o in orders.items():
        Q = R.iloc[o].reset_index(drop=True)
        r = P.alt_m.to_numpy() / Q.alt.to_numpy()[d]
        out[name] = {"alt_ratio_0.8_1.25": float(np.mean((r > 0.8) & (r < 1.25))),
                     "pitch_within_1": float(np.mean(np.abs(wrap(P.pitch_deg - Q.pitch.to_numpy()[d])) <= 1.0001)),
                     "roll_within_2": float(np.mean(np.abs(wrap(P.roll_deg - Q.roll.to_numpy()[d])) <= 2.0001))}
    return out, orders


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True)
    a = ap.parse_args()
    P = pd.read_csv(fetch(*SYN, "metadata.csv", a.cache))
    cam = json.loads(fetch(*SYN, "camera.json", a.cache).read_text())
    R = pd.read_csv(fetch(*REAL, "metadata.csv", a.cache / "real"))
    f = heldout.frames()
    split = f[f.set == "high"].set_index("filename").split
    res = {"n_samples": len(P), "card_sampling": cam.get("sampling")}

    res["donor_order"], orders = donor_order(P, R)
    best = max(res["donor_order"], key=lambda k: res["donor_order"][k]["alt_ratio_0.8_1.25"])
    res["donor_order_used"] = best
    Q = R.iloc[orders[best]].reset_index(drop=True)
    Q["split"] = Q.filename.map(split)
    d = P.donor.to_numpy()

    e, n, _ = latlon_to_utm(P.lat.to_numpy(), P.lon.to_numpy(), epsg=EPSG)
    te, tn, _ = latlon_to_utm(Q.lat_gtruth.to_numpy(), Q.lon_gtruth.to_numpy(), epsg=EPSG)
    test = (Q.split == "test").to_numpy()
    res["sample_to_own_donor_m"] = pct(np.hypot(e - te[d], n - tn[d]))
    dn, idx = cKDTree(np.c_[te, tn]).query(np.c_[e, n])
    res["sample_to_nearest_real_m"] = pct(dn) | {"nearest_is_donor": float(np.mean(idx == d)), "share_lt_100m": float(np.mean(dn < 100))}
    dt, _ = cKDTree(np.c_[te[test], tn[test]]).query(np.c_[e, n])
    res["sample_to_nearest_heldout_m"] = pct(dt) | {"share_lt_500m": float(np.mean(dt < 500)), "share_lt_1km": float(np.mean(dt < 1000))}
    res["donor_is_heldout_share"] = float(np.mean(test[d]))
    rng = np.random.default_rng(0)
    u = np.c_[rng.uniform(e.min(), e.max(), len(P)), rng.uniform(n.min(), n.max(), len(P))]
    res["uniform_in_sample_bbox_to_nearest_real_m"] = pct(cKDTree(np.c_[te, tn]).query(u)[0])

    cs = np.stack([np.c_[latlon_to_utm(P[f"c_{c}_lat"].to_numpy(), P[f"c_{c}_lon"].to_numpy(), epsg=EPSG)[:2]] for c in CORNERS], 1)
    for name, m in (("heldout", test), ("dev", ~test)):
        pts = np.c_[te[m], tn[m]]
        cover = np.zeros(len(pts), int)
        hits = 0
        for i in range(len(P)):
            inside = MPath(cs[i]).contains_points(pts)
            cover += inside
            hits += bool(inside.any())
        res[f"footprints_over_{name}_truth"] = {"frames": int(m.sum()), "frames_covered": int((cover > 0).sum()),
                                                "samples_per_frame_median": float(np.median(cover)), "max": int(cover.max()),
                                                "samples_covering_any": hits}
    print(json.dumps(res, indent=1))
    (a.cache / "audit.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
