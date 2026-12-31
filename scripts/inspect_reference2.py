"""Inspect the two Cartosat-3 panchromatic maps in data/reference-2 and check whether the old ideaforge frames were taken over them.

    uv run python scripts/inspect_reference2.py scan        # one pass over each 11.7 GB map: histogram + decimated copy  (a few min)
    uv run python scripts/inspect_reference2.py analyse     # inventory, overlap, frame coverage, georeferencing shifts, 6 content crops
    uv run python scripts/inspect_reference2.py report      # outputs/diagnostics/reference2_maps.md + figures
    uv run python scripts/inspect_reference2.py all

Read-only on all data (maps, frames, configs). Writes only under outputs/diagnostics/ (reference2/: caches, tables, figures;
reference2_maps.md). The frames' images are used for the 6 DEV frames of the content check only; for the locked test frames only
their metadata positions are read (coverage), never their images.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import yaml
from pyproj import Transformer

from geoloc.io import reference2 as r2
from geoloc.offline.map_prep import LUMA
from geoloc.viz.priors import footprint_corners

ROOT = Path("data/reference-2")
MAPS = {"268234921": "A (scene 119, south)", "268234931": "B (scene 54, north)"}
OLD_TIF = Path("data/small_sat_area/PNEO3_acq20260114_dela3b31007.tif")
OLD_MAP_DIR = Path("outputs/map_store/ideaforge_small_sat")
OLD_PREP_DIR = Path("data/processed/maps/ideaforge_small_sat")
DS_CFG = Path("configs/datasets/ideaforge.yaml")
OUT = Path("outputs/diagnostics/reference2")
MD = Path("outputs/diagnostics/reference2_maps.md")
FACTOR = 16
GSD = 0.3
WIN_M = 300.0
CRS = "EPSG:32643"


def log(msg):
    print(f"[reference2] {msg}", flush=True)


# ---- scan --------------------------------------------------------------------------------------------------------------------

def cmd_scan(a):
    OUT.mkdir(parents=True, exist_ok=True)
    for pid in MAPS:
        dest = OUT / f"scan_{pid}.npz"
        if dest.exists() and not a.force:
            log(f"{pid}: scan exists, skipped")
            continue
        t0 = time.time()
        hist, thumb, nod = r2.scan_map(ROOT / pid / "BAND.tif", FACTOR, log=log)
        np.savez_compressed(dest, hist=hist, thumb=thumb)
        log(f"{pid}: scanned in {time.time() - t0:.0f} s, nodata pixels {nod}")


def load_scan(pid):
    z = np.load(OUT / f"scan_{pid}.npz")
    return z["hist"], z["thumb"]


# ---- helpers ------------------------------------------------------------------------------------------------------------------

class MapGrid:
    """One new map: header, decimated mask, and lookups in UTM."""

    def __init__(self, pid):
        self.pid = pid
        self.path = ROOT / pid / "BAND.tif"
        self.info = r2.raster_info(self.path)
        self.meta = r2.parse_meta_txt(ROOT / pid / "BAND_META.txt")
        self.hist, self.thumb = load_scan(pid)
        self.valid = self.thumb != 0
        t = self.info["transform"]
        self.e0, self.n0 = t[2], t[5]
        self.step = FACTOR * abs(t[0])
        self.bounds = self.info["bounds"]                     # left, bottom, right, top

    def rect(self):
        l, b, r, t = self.bounds
        return (l, b, r, t)

    def valid_at(self, e, n):
        """Mask value at UTM points (arrays); False outside the map."""
        j = np.floor((np.asarray(e) - self.e0) / self.step).astype(int)
        i = np.floor((self.n0 - np.asarray(n)) / self.step).astype(int)
        ok = (i >= 0) & (i < self.valid.shape[0]) & (j >= 0) & (j < self.valid.shape[1])
        out = np.zeros(np.shape(e), bool)
        out[ok] = self.valid[i[ok], j[ok]]
        return out

    def valid_area_km2(self):
        return float(self.valid.sum() * self.step ** 2 / 1e6)


def old_tile():
    """Old Pléiades tile: header, bounds, a decimated validity mask (any of bands 1-3 non-zero) and its grey reader."""
    with rasterio.open(OLD_TIF) as r:
        info = {"bounds": tuple(r.bounds), "size": (r.width, r.height), "bands": r.count, "dtype": r.dtypes[0],
                "gsd": abs(r.transform.a), "nodata": r.nodata}
        rows, cols = r.height // FACTOR, r.width // FACTOR
        from rasterio.windows import Window
        a = r.read([1, 2, 3], window=Window(0, 0, cols * FACTOR, rows * FACTOR), out_shape=(3, rows, cols))
    info["valid"] = (a > 0).any(0)
    info["step"] = FACTOR * info["gsd"]
    return info


def old_grey(bounds, gsd=GSD):
    """The old tile as grey (the project's luminance weights on the raw 16-bit counts) on a UTM window."""
    return r2.grey_window_m(OLD_TIF, bounds, gsd, LUMA)


def area_in_rect(grid: MapGrid, rect) -> float:
    """km2 of valid pixels of a map inside a UTM rectangle (decimated mask)."""
    e0, n0, e1, n1 = rect
    es = np.arange(e0 + grid.step / 2, e1, grid.step)
    ns = np.arange(n0 + grid.step / 2, n1, grid.step)
    E, N = np.meshgrid(es, ns)
    return float(grid.valid_at(E, N).sum() * grid.step ** 2 / 1e6)


# ---- analyse -----------------------------------------------------------------------------------------------------------------

def latlon_corners(bounds):
    t = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True)
    l, b, r, tp = bounds
    return {k: tuple(round(v, 5) for v in t.transform(e, n)[::-1]) for k, (e, n) in
            {"UL": (l, tp), "UR": (r, tp), "LL": (l, b), "LR": (r, b)}.items()}


def inventory(grids):
    rows = {}
    for pid, g in grids.items():
        st = r2.histogram_stats(g.hist)
        i, m = g.info, g.meta
        l, b, r, t = g.bounds
        files = {f.name: f.stat().st_size for f in sorted((ROOT / pid).iterdir())}
        rows[pid] = {
            "name": MAPS[pid], "path": str(g.path), "files": files, "sensor": m.get("SatID"), "band": m.get("Sensor"), "date_of_pass": m.get("DateOfPass"),
            "scene_centre_time": m.get("SceneCentreTime"), "processing_level": m.get("ProcessingLevel"), "geo_accuracy": m.get("GeoAccuracyLevel"),
            "dem": f"{m.get('DEMSource')} (mean elevation {m.get('MeanElevation')} m, correction {m.get('DEMCorrection')})",
            "resampling": m.get("ResampCode"), "bits_declared": m.get("BitsPerPixel"), "sun_azimuth": m.get("SunAzimuthAtCenter"),
            "sun_elevation": m.get("SunElevationAtCenter"), "roll_deg": m.get("SceneCenterRoll"), "pitch_deg": m.get("SceneCenterPitch"),
            "yaw_deg": m.get("SceneCenterYaw"), "heading_deg": m.get("ImageHeadingAngle"), "software": m.get("SoftwareVersionId"),
            "crs": i["crs"], "pixel_m": i["pixel_m"], "size": (i["width"], i["height"]), "bands": i["count"], "dtype": i["dtype"],
            "nodata": i["nodata"], "overviews": i["overviews"], "block": i["block"], "compression": i["compression"], "interleave": i["interleave"],
            "rpcs": i["rpcs"], "gcps": i["gcps"], "bounds_utm": (l, b, r, t), "bounds_latlon": latlon_corners(g.bounds),
            "bounds_area_km2": (r - l) * (t - b) / 1e6, "valid_area_km2": g.valid_area_km2(),
            "valid_share": 1 - st["nodata_share"], "stats": st,
        }
    return rows


def pair_overlap(grids, n_shift=10):
    """The two maps against each other: bounds overlap, valid overlap, radiometry in the overlap, shift (phase correlation)."""
    (pa, ga), (pb, gb) = list(grids.items())
    rect = r2.rect_overlap(ga.rect(), gb.rect())
    out = {"bounds_overlap": rect}
    if rect is None:
        return out
    out["bounds_overlap_km2"] = (rect[2] - rect[0]) * (rect[3] - rect[1]) / 1e6
    es = np.arange(rect[0] + ga.step / 2, rect[2], ga.step)
    ns = np.arange(rect[1] + ga.step / 2, rect[3], ga.step)
    E, N = np.meshgrid(es, ns)
    both = ga.valid_at(E, N) & gb.valid_at(E, N)
    out["valid_overlap_km2"] = float(both.sum() * ga.step ** 2 / 1e6)
    out["valid_overlap_bbox"] = ([float(E[both].min()), float(N[both].min()), float(E[both].max()), float(N[both].max())] if both.any() else None)
    # radiometry: sample the same ground points in both
    idx = np.flatnonzero(both.ravel())
    pick = idx[np.linspace(0, len(idx) - 1, min(20000, len(idx))).astype(int)] if len(idx) else idx
    sa, sb = [], []
    for g, s in ((ga, sa), (gb, sb)):
        pass
    if len(pick):
        e, n = E.ravel()[pick], N.ravel()[pick]
        ia = ((ga.n0 - n) / ga.step).astype(int), ((e - ga.e0) / ga.step).astype(int)
        ib = ((gb.n0 - n) / gb.step).astype(int), ((e - gb.e0) / gb.step).astype(int)
        va, vb = ga.thumb[ia].astype(float), gb.thumb[ib].astype(float)
        out["radiometry"] = {"mean_A": float(va.mean()), "mean_B": float(vb.mean()), "median_A": float(np.median(va)), "median_B": float(np.median(vb)),
                             "p99_A": float(np.percentile(va, 99)), "p99_B": float(np.percentile(vb, 99)),
                             "corr_decimated": float(np.corrcoef(va, vb)[0, 1])}
    # shift between the two maps in their overlap (native 0.28 m): points whose whole 300 m window lies on valid pixels of both
    if both.any():
        import cv2
        k = int(np.ceil(WIN_M / 2 / ga.step)) * 2 + 1
        core = cv2.erode(both.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
        ii, jj = np.nonzero(core)
        sel = np.linspace(0, len(ii) - 1, 40).astype(int) if len(ii) else []
        # spread: order the candidates along the band, take every 4th
        order = np.lexsort((ii, jj))
        rows = []
        for t in order[np.linspace(0, len(order) - 1, 40).astype(int)] if len(order) else []:
            e, n = float(E[ii[t], jj[t]]), float(N[ii[t], jj[t]])
            w = r2.window_around(e, n, WIN_M)
            a, b = r2.read_window_m(ga.path, w, 0.28), r2.read_window_m(gb.path, w, 0.28)
            if r2.valid_fraction(a) < 0.98 or r2.valid_fraction(b) < 0.98:
                continue
            dx, dy, resp = r2.phase_shift_m(a, b, 0.28)
            rows.append({"e": e, "n": n, "dx_m": dx, "dy_m": dy, "response": resp})
        pick = np.linspace(0, len(rows) - 1, min(n_shift, len(rows))).round().astype(int) if rows else []
        out["shift_AB"] = [rows[i] for i in pick]
    return out


def frames_table():
    m = pd.read_parquet("data/processed/ideaforge_meta.parquet")
    cols = ["filename", "path", "split", "sub_flight", "region_group", "gnss_lat", "gnss_lon", "phi1", "footprint_w_m", "footprint_h_m", "agl"]
    m = m[cols].copy()
    e, n = Transformer.from_crs("EPSG:4326", CRS, always_xy=True).transform(m.gnss_lon.to_numpy(), m.gnss_lat.to_numpy())
    m["e"], m["n"] = e, n
    return m


def coverage(frames, grids, old):
    """Per frame and map: position inside the map (on valid pixels) and the footprint's valid share."""
    out = frames[["filename", "split", "e", "n", "phi1", "footprint_w_m", "footprint_h_m"]].copy()
    corners = [footprint_corners(r.e, r.n, r.footprint_w_m, r.footprint_h_m, r.phi1) for r in frames.itertuples()]
    for pid, g in list(grids.items()) + [("old", None)]:
        if g is not None:
            inside = g.valid_at(frames.e.to_numpy(), frames.n.to_numpy())
            share = [r2.polygon_valid_share(c, g.valid, (g.e0, g.n0), g.step) for c in corners]
        else:                                                    # the old tile
            e0, n1 = old["bounds"][0], old["bounds"][3]
            v = old["valid"]
            j = np.floor((frames.e.to_numpy() - e0) / old["step"]).astype(int)
            i = np.floor((n1 - frames.n.to_numpy()) / old["step"]).astype(int)
            ok = (i >= 0) & (i < v.shape[0]) & (j >= 0) & (j < v.shape[1])
            inside = np.zeros(len(frames), bool)
            inside[ok] = v[i[ok], j[ok]]
            share = [r2.polygon_valid_share(c, v, (e0, n1), old["step"]) for c in corners]
        out[f"in_{pid}"] = inside
        out[f"share_{pid}"] = share
    return out


def shifts_old_new(grids, old, n_points=20, n_null=20):
    """Phase correlation of each new map against the old tile, 300 x 300 m windows at 0.3 m, plus a null (displaced) distribution."""
    rows, nulls = [], []
    for pid, g in grids.items():
        rect = r2.rect_overlap(g.rect(), tuple(old["bounds"]))
        if rect is None:
            continue
        cand = r2.grid_points(rect, 8, 6, 200.0)
        ok = []
        for e, n in cand:
            w = r2.window_around(e, n, WIN_M)
            if not (g.valid_at(*[np.array([x]) for x in (e, n)])[0]):
                continue
            new = r2.read_window_m(g.path, w, GSD)
            gry = old_grey(w)
            if r2.valid_fraction(new) >= 0.98 and r2.valid_fraction(gry) >= 0.98:
                ok.append((e, n, new, gry))
        log(f"{pid}: {len(ok)} of {len(cand)} candidate windows valid in both maps")
        sel = np.linspace(0, len(ok) - 1, min(n_points, len(ok))).round().astype(int) if ok else []
        for k in sel:
            e, n, new, gry = ok[k]
            dx, dy, resp = r2.phase_shift_m(gry, new, GSD)
            rows.append({"map": pid, "e": e, "n": n, "dx_m": dx, "dy_m": dy, "response": resp})
        # null: the old window against a new-map window 1.5 km east or west of it (no common content)
        for k in sel[:n_null]:
            e, n, _, gry = ok[k]
            for de in (1500.0, -1500.0):
                w = r2.window_around(e + de, n, WIN_M)
                if not g.valid_at(np.array([e + de]), np.array([n]))[0]:
                    continue
                new = r2.read_window_m(g.path, w, GSD)
                if r2.valid_fraction(new) >= 0.98:
                    nulls.append({"map": pid, "response": r2.phase_shift_m(gry, new, GSD)[2]})
                    break
    return pd.DataFrame(rows), pd.DataFrame(nulls)


def pick_dev_frames(cov, k=6):
    """k dev frames spread over the part of the coverage fully on valid pixels: farthest-point sampling in (E, N)."""
    c = cov[(cov.split == "dev") & (cov[[f"share_{p}" for p in MAPS]].max(axis=1) >= 0.999)].reset_index(drop=True)
    xy = c[["e", "n"]].to_numpy()
    chosen = [int(np.argmin(((xy - xy.mean(0)) ** 2).sum(1)))]
    for _ in range(k - 1):
        d = np.min(((xy[:, None] - xy[chosen][None]) ** 2).sum(2), axis=1)
        chosen.append(int(np.argmax(d)))
    return c.iloc[chosen].filename.tolist()


def store_estimates(grids):
    """Map-store size and encoding time of the new maps at 8 and 16 m from the old map's own numbers (per km2 of valid map)."""
    man = json.loads((OLD_MAP_DIR / "manifest.json").read_text())
    old_valid_km2 = None
    rows = []
    for lv in man["levels"]:
        c = lv["cell_m"]
        if c not in (8.0, 16.0):
            continue
        km2 = lv["n_valid"] * c * c / 1e6
        old_valid_km2 = km2 if c == 8.0 else old_valid_km2
        feat = OLD_MAP_DIR / f"l{int(c):03d}m_features.npy"
        size_mb = feat.stat().st_size / 1e6 if feat.exists() else float("nan")
        rows.append({"cell_m": c, "old_valid_km2": km2, "old_seconds": lv["seconds"], "old_mb": size_mb})
    new_km2 = sum(g.valid_area_km2() for g in grids.values())
    est = []
    for r in rows:
        f = new_km2 / r["old_valid_km2"]
        est.append({"cell_m": r["cell_m"], "old_valid_km2": r["old_valid_km2"], "old_s": r["old_seconds"], "old_MB": r["old_mb"],
                    "new_valid_km2_both": new_km2, "factor": f, "est_s_both": r["old_seconds"] * f, "est_GB_both": r["old_mb"] * f / 1e3})
    prep = sum(p.stat().st_size for p in OLD_PREP_DIR.glob("map_*.tif")) / 1e6 if OLD_PREP_DIR.exists() else float("nan")
    return {"levels": est, "old_prepared_cog_MB": prep, "old_bounds_km2": None}


def cmd_analyse(a):
    grids = {pid: MapGrid(pid) for pid in MAPS}
    t0 = time.time()
    inv = inventory(grids)
    log(f"inventory done ({time.time() - t0:.0f} s)")
    pair = pair_overlap(grids)
    log("pair overlap done")
    old = old_tile()
    ob = old["bounds"]
    old_info = {**{k: v for k, v in old.items() if k not in ("valid",)}, "bounds_area_km2": (ob[2] - ob[0]) * (ob[3] - ob[1]) / 1e6,
                "valid_area_km2": float(old["valid"].sum() * old["step"] ** 2 / 1e6),
                "overlap": {pid: {"bounds_km2": (lambda r: 0.0 if r is None else (r[2] - r[0]) * (r[3] - r[1]) / 1e6)(r2.rect_overlap(g.rect(), tuple(ob))),
                                  "valid_km2": area_in_rect(g, tuple(ob))} for pid, g in grids.items()}}
    frames = frames_table()
    cov = coverage(frames, grids, old)
    cov.to_csv(OUT / "coverage.csv", index=False)
    log("coverage done")
    sh, nulls = shifts_old_new(grids, old)
    sh.to_csv(OUT / "shifts_old_new.csv", index=False)
    nulls.to_csv(OUT / "shifts_null.csv", index=False)
    log("shifts done")
    chosen = pick_dev_frames(cov)
    old_info["path"] = str(OLD_TIF)
    res = {"inventory": inv, "pair": pair, "old": old_info, "chosen_frames": chosen, "store": store_estimates(grids),
           "n_frames": {s: int((frames.split == s).sum()) for s in ("dev", "test")}}
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=str))
    log(f"analyse done ({time.time() - t0:.0f} s)")


# ---- report ------------------------------------------------------------------------------------------------------------------

def cmd_report(a):
    from geoloc.viz import reference2 as v
    res, cov, sh, nulls = v.load_results(OUT)
    v.make_all_figures(OUT, res, cov, sh, nulls)
    MD.write_text(v.markdown_report(res, cov, sh, nulls))
    log(f"wrote {MD}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["scan", "analyse", "report", "all"])
    ap.add_argument("--force", action="store_true", help="scan: redo existing scans")
    a = ap.parse_args()
    for c, f in (("scan", cmd_scan), ("analyse", cmd_analyse), ("report", cmd_report)):
        if a.cmd in (c, "all"):
            f(a)


if __name__ == "__main__":
    main()
