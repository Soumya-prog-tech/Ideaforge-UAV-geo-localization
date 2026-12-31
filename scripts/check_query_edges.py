"""Edge artefact check for query encoding (Stage 6a, step 0). Dev sites only.

Usage (after scripts/encode_map.py for the sites):
    uv run python scripts/check_query_edges.py                    # dev camera-A sites, 10 each
    uv run python scripts/check_query_edges.py --site 01 06 --n 5

Question: a query canvas is the rotated photo on a square with empty corners. Does the empty
area, and how it is filled, spoil the features of photo cells near the photo edge? And how
far in does the damage reach?

For each image (taken from the Stage 4 heading-sweep summaries, so the heading used is
phi1 + the measured offset):
  - the canvas is placed on the true position, snapped to the stored grid's cells, so canvas
    cell (i, j) is grid cell (r0 + i, c0 + j);
  - two sources: `photo` (the normalised UAV photo) and `map` (map pixels inside the same
    footprint shape, i.e. the domain gap removed so only the edge effect is left);
  - fills of the empty area: zero, mean, pushpull, and for `map` also `context` (the real map
    around the footprint: no edge at all, the ceiling);
  - each canvas is encoded and projected with the site's PCA exactly like a query, and every
    valid query cell is compared (cosine) with the stored grid cell at the same place.
Cosine is reported by distance of the cell centre to the photo edge (in cells). If the fill
does not matter, the curves are flat and equal; a drop near the edge means artefacts, and the
first distance where a fill reaches its interior level is the erosion that would remove them.
Writes outputs/coarse/edge_check_<cell>m.csv.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from geoloc.coarse.query import (MASKED_FILLS, PIXEL_FILLS, canvas_cells, fill_empty,
                                 footprint_size_m, query_cell_valid)
from geoloc.geometry.camera import intrinsics_from_config
from geoloc.geometry.crs import latlon_to_utm
from geoloc.io.uav_visloc import decode_reduction, drone_image_path, read_drone_image
from geoloc.normalize import normalize_image
from geoloc.offline.features import Dinov2Encoder, load_feature_level, read_cells, store_for
from geoloc.offline.map_store import PreparedMap

BINS = [0, 1, 2, 3, 5, 100]
FILLS = ["zero", "mean", "pushpull", "attnmask"]


def sweep_offsets(norm_dir: Path) -> pd.DataFrame:
    """name -> sweep_offset_deg from every Stage 4 summary that has the sweep."""
    out = []
    for p in sorted(norm_dir.glob("summary_*.csv")):
        d = pd.read_csv(p, dtype={"site": str})
        if "sweep_offset_deg" in d:
            out.append(d[["name", "site", "sweep_offset_deg"]])
    if not out:
        return pd.DataFrame(columns=["name", "site", "sweep_offset_deg"])
    return pd.concat(out).drop_duplicates("name").reset_index(drop=True)


def edge_distance_cells(valid_px: np.ndarray, n: int, p: int) -> np.ndarray:
    """(n, n): distance (in cells) from each cell centre to the nearest non-photo pixel."""
    d = cv2.distanceTransform(np.pad(valid_px, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    c = (np.arange(n) * p + p // 2)
    return d[np.ix_(c, c)] / p


def check_image(row, sweep_off, cam, grid, pm, enc, cell, qcfg, root):
    p = enc.patch_px
    tf = grid.transform
    e, nn, _ = latlon_to_utm(row.lat, row.lon, epsg=grid.epsg)
    col, rr = int((e - tf.c) // cell), int((tf.f - nn) // cell)
    _, _, diag = footprint_size_m(row, cam, grid.epsg)
    n = canvas_cells(diag, cell)
    r0, c0 = rr - n // 2, col - n // 2
    rows, cols = grid.valid.shape
    if r0 < 0 or c0 < 0 or r0 + n > rows or c0 + n > cols:
        return None                                   # keep the check away from map edges
    ce, cn = tf @ (col + 0.5, rr + 0.5)
    rv = row.copy()
    rv["phi1"] = row.phi1 + sweep_off
    native_gsd = row.agl / intrinsics_from_config(cam)[0, 0]
    img = read_drone_image(drone_image_path(root, row.site, row.filename),
                           decode_reduction(native_gsd, cell / p))
    nv = normalize_image(img, rv, cam, cell / p, grid.epsg, centre_en=(ce, cn),
                         size=(n * p, n * p))
    vpx = nv.valid
    map_img, map_vpx = read_cells(pm, grid, r0, c0, n, n, p, "average")
    map_in = np.where(vpx[..., None], map_img, 0).astype(np.uint8)
    empty = ~query_cell_valid(vpx, p, qcfg["min_valid_frac"])
    labels, toks = [], []
    for src, im in (("photo", nv.image), ("map", map_in)):
        pix = [f for f in FILLS if f in PIXEL_FILLS]
        toks.append(enc(np.stack([fill_empty(im, vpx, f) for f in pix])))
        labels += [(src, f) for f in pix]
        for f, mode in MASKED_FILLS.items():
            toks.append(enc(fill_empty(im, vpx, "mean")[None], masks=empty[None], mask_mode=mode))
            labels.append((src, f))
    toks.append(enc(map_img[None]))
    labels.append(("map", "context"))
    q = grid.pca.project(np.concatenate(toks))
    q /= np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    G = np.asarray(grid.features[r0:r0 + n, c0:c0 + n], np.float32)
    gv = np.asarray(grid.valid[r0:r0 + n, c0:c0 + n])
    ok = query_cell_valid(vpx, p, qcfg["min_valid_frac"]) & gv & \
        (query_cell_valid(map_vpx, p, 0.99))
    dist = edge_distance_cells(vpx, n, p)
    # baseline: the same query cells against the map one canvas away (N, S, E, W), i.e. the
    # cosine a WRONG placement gets. cos - cos_off is what the search can use.
    offs = []
    for dy, dx in ((-n, 0), (n, 0), (0, -n), (0, n)):
        a, b = r0 + dy, c0 + dx
        if 0 <= a and a + n <= rows and 0 <= b and b + n <= cols:
            offs.append((np.asarray(grid.features[a:a + n, b:b + n], np.float32),
                         np.asarray(grid.valid[a:a + n, b:b + n])))
    out = []
    for (src, f), qq in zip(labels, q):
        cos = np.sum(qq * G, axis=-1)
        num, cnt = np.zeros((n, n)), np.zeros((n, n))
        for Go, gvo in offs:
            num += np.where(gvo, np.sum(qq * Go, axis=-1), 0)
            cnt += gvo
        cos_off = np.where(cnt > 0, num / np.maximum(cnt, 1), np.nan)
        out.append(pd.DataFrame({"name": row.filename, "site": row.site, "source": src,
                                 "fill": f, "edge_dist": dist[ok], "cos": cos[ok],
                                 "cos_off": cos_off[ok]}))
    return pd.concat(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--site", nargs="+", help="default: dev camera-A sites with a feature store")
    ap.add_argument("--n", type=int, default=10, help="images per site")
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    ccfg = cfg["coarse"]
    cell = float(ccfg["cell_m"])
    cameras = yaml.safe_load(open(cfg["uav_visloc"]["cameras"]))["cameras"]
    meta = pd.read_parquet(Path(cfg["paths"]["processed"]) / "uav_visloc_meta.parquet")
    store = Path(cfg["paths"]["map_store"])
    out_dir = Path(cfg["paths"]["outputs"]) / "coarse"
    sw = sweep_offsets(Path(cfg["paths"]["outputs"]) / "normalisation")
    dev_a = meta[(meta.split == "dev") & (meta.camera_id == "A")]
    sites = args.site or sorted(s for s in dev_a.site.unique()
                                if (store_for(cfg, s) / "manifest.json").exists())
    if meta[meta.site.isin(sites)].split.eq("test").any():
        raise SystemExit("dev sites only: this check must not look at the locked test split")

    enc = Dinov2Encoder(cfg["features"]["model"], fp16=cfg["features"]["fp16"])
    root = Path(cfg["paths"]["uav_visloc"])
    parts = []
    for s in sites:
        grid = load_feature_level(store_for(cfg, s), cell, use_dim=cfg["coarse"].get("use_dim"))
        pm = PreparedMap(Path(cfg["paths"]["maps"]) / s, kind="rgb")
        cam = cameras[dev_a[dev_a.site == s].camera_id.iloc[0]]
        rows = dev_a[dev_a.site == s].merge(sw[["name", "sweep_offset_deg"]],
                                            left_on="filename", right_on="name", how="inner")
        if rows.empty:
            print(f"site {s}: no heading-sweep images, skipped")
            continue
        idx = np.unique(np.linspace(0, len(rows) - 1, args.n).round().astype(int))
        done = 0
        for _, r in rows.iloc[idx].iterrows():
            d = check_image(r, float(r.sweep_offset_deg), cam, grid, pm, enc, cell,
                            ccfg["query"], root)
            if d is not None:
                parts.append(d)
                done += 1
        print(f"site {s}: {done} images")
    df = pd.concat(parts, ignore_index=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"edge_check_{int(cell)}m.csv"
    df.to_csv(path, index=False)

    df["edge_bin"] = pd.cut(df.edge_dist, BINS, right=False)
    print(f"\n{df.name.nunique()} images, {cell:g} m cells. Median cosine (query cell vs stored "
          "map cell at the same place) by distance of the cell centre to the photo edge (cells):")
    df["margin"] = df.cos - df.cos_off
    for src in ("map", "photo"):
        d = df[df.source == src]
        t = d.pivot_table(index="fill", columns="edge_bin", values="cos", aggfunc="median",
                          observed=True)
        t["all cells"] = d.groupby("fill").cos.median()
        print(f"\nsource = {src}")
        print(t.round(3).to_string())
    print("\nSeparation, photo source: median of cos(true place) - cos(one canvas away), per "
          "cell. 0 = the cell cannot tell right from wrong:")
    d = df[(df.source == "photo") & df.margin.notna()]
    t = d.pivot_table(index="fill", columns="edge_bin", values="margin", aggfunc="median",
                      observed=True)
    t["all cells"] = d.groupby("fill").margin.median()
    print(t.round(3).to_string())
    cnt = df[(df.source == "photo") & (df.fill == "zero")].groupby("edge_bin", observed=True).size()
    print("\ncells per bin (photo source):", dict(zip(map(str, cnt.index), cnt.values)))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
