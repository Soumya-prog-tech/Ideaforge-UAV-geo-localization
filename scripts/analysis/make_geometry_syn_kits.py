"""Part 2 of docs/analysis/geometry_selftest.md: two synthetic frame sets in the kit format, for bench (read-only on the pipeline).

    PYTHONPATH= .venv/bin/python scripts/analysis/make_geometry_syn_kits.py select     # metadata only: choose the frames, print the strata
    PYTHONPATH= .venv/bin/python scripts/analysis/make_geometry_syn_kits.py build      # download the needed shards (SSD), write the kits

Sets (Hugging Face, the existing login, pinned revisions):
  syn_pokhran3    500 frames of benzene-ir/ideaforge-pokhran-generated-dataset-3, stratified by tilt (0-5, 5-10, 10-15, 15-20, 20+ deg) x altitude
                  (100-300, 300-600, 600-1000, 1000-1500, 1500-2000, 2000-3000 m): equal share per cell, a short cell gives its rest to the others.
                  Matched against the Pokhran preprocess (data/high_altitude_run/preprocess). ir/ = 16-bit counts, used as they are.
  syn_mumbai_z19  300 Mumbai z19 frames (MAOW-ir/mumbai-variable-altitude-dataset-0.3m-px-dataset-2; no distortion, nadir), stratified by the same
                  altitude bins. Matched against the d1 Cartosat map. ir/ is 8-bit: written as 16-bit (value x 257; the serve path stretches
                  each frame's percentiles, so the scale does not matter).
Only frames whose image-centre ground point and four image corners (metadata c_* columns) fall on valid map pixels (map_gray != 0) are eligible.
Selection is seeded (SEED); the search centre = truth + a uniform draw in a 5 km disc (geoloc.eval.priors.sample_offsets_by_name, seed 0),
as scripts/make_high_altitude_kit.py does. Kit metadata.csv columns = the organiser's (data/high_altitude_kit/metadata.csv).
Writes: data/<set>_kit/{images/*.png, metadata.csv}, data/processed/<set>_meta.parquet (filename, alt, alt_bin, tilt, tilt_bin, region_group,
prior_az_deg, prior_dist_m, split = dev, source index). Shards go to SHARDS (the Windows SSD; / has little space).
"""

import argparse
import sys
import tarfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from geoloc.eval.priors import offset_points, sample_offsets_by_name  # noqa: E402

SEED = 0
SHARDS = Path("/media/soumya/Windows-SSD/geoloc/hf_shards")
TILT_EDGES = [0, 5, 10, 15, 20, 90]
TILT_LABELS = ["0-5", "5-10", "10-15", "15-20", "20+"]
ALT_EDGES = [100, 300, 600, 1000, 1500, 2000, 3001]
ALT_LABELS = ["100-300", "300-600", "600-1000", "1000-1500", "1500-2000", "2000-3000"]
SETS = {
    "syn_pokhran3": {"repo": "benzene-ir/ideaforge-pokhran-generated-dataset-3", "rev": "201a8aa3b0cf6887d032f0110d49fd9517d35423",
                     "n": 500, "by": ["tilt_bin", "alt_bin"], "epsg": 32642, "ir_col": "image_ir", "per_shard": 1000,
                     "shard": lambda i: f"shards/shard_{i // 1000:02d}.tar",
                     "map": "data/high_altitude_run/preprocess/map/map_gray.tif",
                     "camera": {"cam_fx": 202.4054565, "cam_fy": 202.302597, "cam_cx": 163.4900665, "cam_cy": 121.6884155, "cam_k1": -0.27758503,
                                "cam_k2": 0.064913362, "cam_k3": 0.0, "cam_p1": 0.000859941, "cam_p2": -0.000142806}},
    "syn_mumbai_z19": {"repo": "MAOW-ir/mumbai-variable-altitude-dataset-0.3m-px-dataset-2", "rev": "44cc376982f9b621b7e52e3ec1e739af9280d95e",
                       "n": 300, "by": ["alt_bin"], "epsg": 32643, "ir_col": "image_ir", "per_shard": 1000,
                       "shard": lambda i: f"shard-{i // 1000:05d}.tar",
                       "map": "../artifacts/serve_worktree_leftovers/submission/runs/pan_final/preprocess/map/map_gray.tif",
                       # camera.json: K = [[154.510, 0, 160], [0, 154.510, 128]], no distortion
                       "camera": {"cam_fx": 154.51020396913182, "cam_fy": 154.51020396913182, "cam_cx": 160.0, "cam_cy": 128.0, "cam_k1": 0.0,
                                  "cam_k2": 0.0, "cam_k3": 0.0, "cam_p1": 0.0, "cam_p2": 0.0}},
}


def local_dir(name: str) -> Path:
    """Plain files, no cache symlinks (the SSD is NTFS): SHARDS/<repo name>."""
    return SHARDS / SETS[name]["repo"].split("/")[1]


def metadata(name: str) -> pd.DataFrame:
    from huggingface_hub import hf_hub_download
    s = SETS[name]
    p = hf_hub_download(s["repo"], "metadata.csv", repo_type="dataset", revision=s["rev"], local_dir=str(local_dir(name)))
    m = pd.read_csv(p)
    m["idx"] = np.arange(len(m))
    p_, r_ = np.radians(m.pitch_deg), np.radians(m.roll_deg)
    m["tilt"] = np.degrees(np.arccos(np.clip(np.cos(p_) * np.cos(r_), -1, 1)))
    m["tilt_bin"] = pd.cut(m.tilt, TILT_EDGES, labels=TILT_LABELS, right=False).astype(str)
    m["alt_bin"] = pd.cut(m.alt_m, ALT_EDGES, labels=ALT_LABELS, right=False).astype(str)
    return m


def on_map(m: pd.DataFrame, map_path: str) -> np.ndarray:
    """True where the drone-nadir point, the four corners and their centroid are on valid (non-zero) pixels of the map (read at 1/64)."""
    import rasterio
    from pyproj import Transformer
    from rasterio.enums import Resampling
    with rasterio.open(REPO / map_path) as src:
        f = 64
        a = src.read(1, out_shape=(src.height // f, src.width // f), resampling=Resampling.nearest)
        tr = Transformer.from_crs(4326, src.crs, always_xy=True)
        T = src.transform * src.transform.scale(src.width / a.shape[1], src.height / a.shape[0])
        inv = ~T
        ok = np.ones(len(m), bool)
        lats = [m.lat] + [m[f"c_{c}_lat"] for c in ("tl", "tr", "br", "bl")]
        lons = [m.lon] + [m[f"c_{c}_lon"] for c in ("tl", "tr", "br", "bl")]
        lats.append(sum(lats[1:]) / 4)
        lons.append(sum(lons[1:]) / 4)
        for la, lo in zip(lats, lons):
            x, y = tr.transform(lo.to_numpy(), la.to_numpy())
            col, row = inv * (x, y)
            col, row = np.floor(col).astype(int), np.floor(row).astype(int)
            inside = (col >= 0) & (row >= 0) & (col < a.shape[1]) & (row < a.shape[0])
            v = np.zeros(len(m), bool)
            v[inside] = a[row[inside], col[inside]] != 0
            ok &= v
    return ok


def stratified(m: pd.DataFrame, by: list, n: int, rng) -> pd.DataFrame:
    """n rows, equal share per cell of `by`; a cell short of its share gives the rest to the other cells (repeat until n)."""
    cells = {k: g.sample(frac=1.0, random_state=int(rng.integers(1 << 31))) for k, g in m.groupby(by)}
    take = {k: 0 for k in cells}
    left = n
    while left > 0:
        open_ = [k for k in cells if take[k] < len(cells[k])]
        if not open_:
            raise SystemExit(f"only {n - left} eligible frames, {n} wanted")
        share = max(left // len(open_), 1)
        for k in open_:
            add = min(share, len(cells[k]) - take[k], left)
            take[k] += add
            left -= add
            if left == 0:
                break
    return pd.concat([cells[k].iloc[:take[k]] for k in cells]).sort_values("idx")


def select(name: str) -> pd.DataFrame:
    s = SETS[name]
    m = metadata(name)
    ok = on_map(m, s["map"])
    rng = np.random.default_rng(SEED)
    sel = stratified(m[ok], s["by"], s["n"], rng)
    print(f"{name}: {len(m)} frames, {int(ok.sum())} on the map, {len(sel)} selected; shards {sorted({s['shard'](i) for i in sel.idx})}")
    print(pd.crosstab(sel.alt_bin, sel.tilt_bin if "tilt_bin" in s["by"] else sel.condition, margins=True).to_string())
    print("eligible per cell:\n" + pd.crosstab(m[ok].alt_bin, m[ok].tilt_bin).to_string())
    return sel


def fetch_images(name: str, sel: pd.DataFrame, out_dir: Path) -> None:
    from huggingface_hub import hf_hub_download
    s = SETS[name]
    out_dir.mkdir(parents=True, exist_ok=True)
    want = {}
    for i, path in zip(sel.idx, sel[s["ir_col"]]):
        want.setdefault(s["shard"](i), {})[str(path)] = i
    for shard, members in sorted(want.items()):
        p = hf_hub_download(s["repo"], shard, repo_type="dataset", revision=s["rev"], local_dir=str(local_dir(name)))
        found = 0
        with tarfile.open(p) as tf:
            for ti in tf:
                key = next((k for k in members if ti.name == k or ti.name.endswith("/" + k)), None)
                if key is None:
                    continue
                buf = np.frombuffer(tf.extractfile(ti).read(), np.uint8)
                img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
                if img.ndim == 3:
                    raise SystemExit(f"{shard}:{ti.name}: expected a 1-channel image, got shape {img.shape}")
                if img.dtype == np.uint8:
                    img = img.astype(np.uint16) * 257
                if img.dtype != np.uint16:
                    raise SystemExit(f"{shard}:{ti.name}: dtype {img.dtype}")
                cv2.imwrite(str(out_dir / fname(name, members[key])), img)
                found += 1
        if found != len(members):
            raise SystemExit(f"{shard}: found {found} of {len(members)} selected members (layout differs from the assumed {s['per_shard']} per shard)")
        print(f"{shard}: {found} frames")


def fname(name: str, i: int) -> str:
    return f"{name}_{int(i):06d}.png"


def build(name: str) -> None:
    s = SETS[name]
    sel = select(name)
    kit = REPO / f"data/{name}_kit"
    fetch_images(name, sel, kit / "images")
    files = [fname(name, i) for i in sel.idx]
    az, dist = sample_offsets_by_name(files, 5000.0, 0)
    lat_sc, lon_sc = offset_points(sel.lat.to_numpy(float), sel.lon.to_numpy(float), az, dist)
    md = pd.DataFrame({"filename": files, "lat_sc": [f"{v:.8f}" for v in lat_sc], "lon_sc": [f"{v:.8f}" for v in lon_sc],
                       "lat_gtruth": [f"{v:.8f}" for v in sel.lat], "lon_gtruth": [f"{v:.8f}" for v in sel.lon],
                       "alt": [f"{v:.2f}" for v in sel.alt_m], "alt_takeoff_pt_dem": "0",          # flat ground (the renderers)
                       "yaw": [f"{v:.4f}" for v in sel.yaw_deg], "pitch": [f"{v:.4f}" for v in sel.pitch_deg % 360],
                       "roll": [f"{v:.4f}" for v in sel.roll_deg % 360], **{k: repr(v) for k, v in s["camera"].items()}})
    md = md[["filename", "lat_sc", "lon_sc", "lat_gtruth", "lon_gtruth", "alt", "alt_takeoff_pt_dem", "yaw", "pitch", "roll", "cam_fx", "cam_fy",
             "cam_cx", "cam_cy", "cam_k1", "cam_k2", "cam_k3", "cam_p1", "cam_p2"]]
    md.to_csv(kit / "metadata.csv", index=False)
    from pyproj import Transformer
    e, n = Transformer.from_crs(4326, s["epsg"], always_xy=True).transform(sel.lon.to_numpy(float), sel.lat.to_numpy(float))
    meta = pd.DataFrame({"filename": files, "alt": sel.alt_m.to_numpy(float), "alt_bin": sel.alt_bin.to_numpy(), "tilt": sel.tilt.to_numpy(float),
                         "tilt_bin": sel.tilt_bin.to_numpy(), "region_group": [f"E{int(a // 500)}_N{int(b // 500)}" for a, b in zip(e, n)],
                         "prior_az_deg": az, "prior_dist_m": dist, "split": "dev", "source_idx": sel.idx.to_numpy(), "source_repo": s["repo"],
                         "source_rev": s["rev"]})
    (REPO / "data/processed").mkdir(parents=True, exist_ok=True)
    meta.to_parquet(REPO / f"data/processed/{name}_meta.parquet", index=False)
    print(f"{name}: {len(md)} frames -> {kit}/metadata.csv, data/processed/{name}_meta.parquet")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["select", "build"])
    ap.add_argument("--set", choices=list(SETS), action="append")
    a = ap.parse_args(argv)
    for name in a.set or list(SETS):
        (select if a.what == "select" else build)(name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
