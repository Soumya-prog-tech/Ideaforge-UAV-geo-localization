"""Data audit of the synthetic Pokhran sets for a PixLoc-style refinement network (benzene-ir/ideaforge-pokhran-generated-dataset-3 / -4,
benzene-ir/pokhran-thermal-maps-7-scenes). Read-only on the downloads; outputs under --work (the SSD).

    $PY scripts/analysis/pixloc_data_audit.py inventory  --work $W
    $PY scripts/analysis/pixloc_data_audit.py geometry   --work $W [--n 100] [--variants all]
    $PY scripts/analysis/pixloc_data_audit.py coverage   --work $W
    $PY scripts/analysis/pixloc_data_audit.py dists      --work $W
    $PY scripts/analysis/pixloc_data_audit.py loadtime   --work $W [--n 300]
    $PY scripts/analysis/pixloc_data_audit.py lists      --work $W          (after coverage: lists/clean.csv, lists/all.csv)

Layout of $W/dl: ds3/, ds4/ (README.md, camera.json, metadata.csv, shards/shard_XX.tar, maps/*.tif), scenes7/*_lwir_day.tif.

geometry: for --n random samples per dataset (seeded) from the downloaded shards, render the dataset's PAN mosaic with OUR projection code
(geoloc.synth.render: exact undistortion, geoloc.geometry.attitude.camera_to_world) at the metadata pose, through camera.json, over THEIR
ground model (flat ground at h = 0; the WGS84 ellipsoid drops by d^2 / 2R = 0.5 m at 2.5 km, ignored), and compare with pan/*.png;
the thermal maps (the 7-scenes file whose valid area covers the rendered view, and the dataset's own *_lwir_day.tif) with ir/*.png.
Metrics (as scripts/analysis/pk_geometry_xcheck.py): gradient NCC (Pearson r of Sobel magnitudes after a Gaussian sigma 1, pixels valid in
both, eroded 5 px) and the phase-correlation shift (dx, dy) px of THEIR view relative to ours (Hanning window on the gradient images).
Pose variants (the first is the stated convention; the others locate a mismatch):
  cam_conv     camera at UTM(lat, lon), z = alt_m above the flat ground, yaw from north, grid convergence applied (our convention)
  cam_noconv   the same with grid convergence 0 (yaw taken as a UTM grid bearing)
  centre_conv  (lat, lon) = the image-centre ground point (camera placed so its centre ray meets it), convergence applied
  yaw180       cam_conv with yaw + 180 (control: must score clearly lower)
"""

import argparse
import json
import sys
import tarfile
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

EPSG = 32642
SEED = 0
BANDS = [(100, 600), (600, 1200), (1200, 2000), (2000, 3100)]
BAND_NAMES = ["100-600", "600-1200", "1200-2000", "2000-3000"]
DS = {3: "pan_mosaic_056", 4: "pan_mosaic2_056"}
SCENES = ("268453231", "2684532111", "2684532121", "2684532131", "2684532171", "2684532221", "268703331")


def band_of(alt):
    alt = np.asarray(alt, float)
    out = np.full(alt.shape, "", object)
    for (lo, hi), nm in zip(BANDS, BAND_NAMES):
        out[(alt >= lo) & (alt < hi)] = nm
    return out


def wrap(a):
    return (np.asarray(a, float) + 180.0) % 360.0 - 180.0


# ---- maps ---------------------------------------------------------------------------------------------------------------------------

class Window:
    def __init__(self, data, valid):
        self.data, self.valid = data, valid


class TifMap:
    """A GeoTIFF read like geoloc.offline.map_store.PreparedMap.read (what geoloc.synth.render.sample_map needs): the window
    (left, bottom, right, top) resampled to gsd_m, as uint8 after an optional linear stretch (lo, hi) -> (0, 255); valid = not nodata."""

    def __init__(self, path, stretch=None):
        import rasterio
        self.ds = rasterio.open(path)
        self.path, self.stretch = Path(path), stretch
        self.nodata = self.ds.nodata

    def read(self, bounds, gsd_m, resampling="average"):
        from rasterio.enums import Resampling
        from rasterio.windows import from_bounds
        left, bottom, right, top = bounds
        w = int(round((right - left) / gsd_m))
        h = int(round((top - bottom) / gsd_m))
        win = from_bounds(left, bottom, right, top, self.ds.transform)
        a = self.ds.read(1, window=win, out_shape=(h, w), boundless=True, fill_value=0,
                         resampling=getattr(Resampling, resampling)).astype(np.float32)
        valid = a != (self.nodata if self.nodata is not None else 0)
        if self.stretch is not None:
            lo, hi = self.stretch
            a = (a - lo) / (hi - lo) * 255.0
        return Window(np.clip(a, 0, 255)[None], valid)

    def valid_at(self, E, N) -> np.ndarray:
        """Whether the map has data at points (E, N) (nearest native pixel)."""
        r, c = self.ds.index(np.asarray(E), np.asarray(N))
        r, c = np.asarray(r), np.asarray(c)
        inside = (r >= 0) & (c >= 0) & (r < self.ds.height) & (c < self.ds.width)
        out = np.zeros(len(r), bool)
        for i in np.flatnonzero(inside):
            v = self.ds.read(1, window=((int(r[i]), int(r[i]) + 1), (int(c[i]), int(c[i]) + 1)))
            out[i] = v[0, 0] != (self.nodata if self.nodata is not None else 0)
        return out


# ---- comparison (as pk_geometry_xcheck.py) --------------------------------------------------------------------------------------------

def grad(img):
    x = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 1.0)
    return np.hypot(cv2.Sobel(x, cv2.CV_32F, 1, 0), cv2.Sobel(x, cv2.CV_32F, 0, 1))


def compare(ours, ov, theirs, tv):
    both = cv2.erode((ov & tv).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if both.sum() < 500:
        return {"grad_ncc": np.nan, "shift_dx_px": np.nan, "shift_dy_px": np.nan, "shift_px": np.nan, "response": np.nan,
                "valid_frac": float(both.mean())}
    go, gt = grad(ours), grad(theirs)
    r = float(np.corrcoef(go[both], gt[both])[0, 1])
    win = cv2.createHanningWindow(ours.shape[::-1], cv2.CV_32F)
    a = np.where(both, go - go[both].mean(), 0).astype(np.float32) * win
    b = np.where(both, gt - gt[both].mean(), 0).astype(np.float32) * win
    (dx, dy), resp = cv2.phaseCorrelate(a, b)
    return {"grad_ncc": r, "shift_dx_px": float(dx), "shift_dy_px": float(dy), "shift_px": float(np.hypot(dx, dy)),
            "response": float(resp), "valid_frac": float(both.mean())}


# ---- data ------------------------------------------------------------------------------------------------------------------------------

def meta(W: Path, n: int) -> pd.DataFrame:
    d = pd.read_csv(W / f"dl/ds{n}/metadata.csv")
    d["idx"] = d.image_ir.str.extract(r"(\d+)").astype(int)[0]
    d["dataset"] = n
    return d


def shards(W: Path, n: int) -> dict:
    return {int(p.stem.split("_")[1]): p for p in sorted((W / f"dl/ds{n}/shards").glob("shard_*.tar"))}


def read_pair(tar_path: Path, idx: int) -> tuple:
    with tarfile.open(tar_path) as t:
        ir = cv2.imdecode(np.frombuffer(t.extractfile(f"ir/{idx:06d}.png").read(), np.uint8), cv2.IMREAD_UNCHANGED)
        pan = cv2.imdecode(np.frombuffer(t.extractfile(f"pan/{idx:06d}.png").read(), np.uint8), cv2.IMREAD_UNCHANGED)
    return ir, pan


def camera(W: Path, n: int):
    from geoloc.synth import render as RD
    cj = json.loads((W / f"dl/ds{n}/camera.json").read_text())
    return RD.Camera(np.array(cj["K"], float), np.array(cj["distortion_coeffs_k1_k2_p1_p2_k3"], float), cj["width"], cj["height"]), cj


def flat(E, N, z0=0.0):
    from rasterio.transform import Affine

    from geoloc.geometry.dem_height import DemSurface
    return DemSurface(np.full((3, 3), z0, np.float32), Affine(40000.0, 0, E - 60000.0, 0, -40000.0, N + 60000.0))


def pose(r, variant: str, cam):
    """(R, C) of one variant (see the module doc), flat ground z = 0."""
    from geoloc.geometry.convergence import grid_convergence_deg
    from geoloc.geometry.crs import latlon_to_utm
    from geoloc.synth import render as RD
    E, N, _ = latlon_to_utm(np.array([r.lat]), np.array([r.lon]), EPSG)
    E, N = float(E[0]), float(N[0])
    gamma = float(grid_convergence_deg(float(r.lat), float(r.lon), EPSG))
    yaw, pitch, roll = float(r.yaw_deg), float(wrap(r.pitch_deg)), float(wrap(r.roll_deg))
    if variant == "cam_noconv":
        gamma = 0.0
    if variant == "yaw180":
        yaw += 180.0
    R = RD.cam_to_world(yaw, pitch, roll, gamma)
    surf = flat(E, N)
    if variant == "centre_conv":
        C = RD.place_camera(cam, R, (E, N), float(r.alt_m), surf)
    else:
        C = np.array([E, N, float(r.alt_m)])
    return R, C, surf, (E, N)


def render_view(cam, R, C, surf, tmap, native=0.56):
    from geoloc.synth import render as RD
    sub, sval, P, rgsd = RD.render(cam, R, C, surf, tmap, 2, native)
    img, val = RD.downsample(sub, sval, 2)
    return img, val, P, rgsd


# ---- commands --------------------------------------------------------------------------------------------------------------------------

def cmd_inventory(a):
    import rasterio
    W = Path(a.work)
    out = {"downloads": json.loads((W / "download_log.json").read_text()) if (W / "download_log.json").exists() else None}
    for n in (3, 4):
        d = meta(W, n)
        cam = json.loads((W / f"dl/ds{n}/camera.json").read_text())
        utm = __import__("geoloc.geometry.crs", fromlist=["latlon_to_utm"]).latlon_to_utm(d.lat.to_numpy(), d.lon.to_numpy(), EPSG)
        out[f"ds{n}"] = {"rows": len(d), "columns": list(d.columns[:-2]), "idx_contiguous": bool((d.idx.to_numpy() == np.arange(len(d))).all()),
                         "map_xy_minus_utm_latlon_m": {"max_abs_dx": float(np.abs(d.map_x - utm[0]).max()), "max_abs_dy": float(np.abs(d.map_y - utm[1]).max())},
                         "pitch_range": [float(d.pitch_deg.min()), float(d.pitch_deg.max())], "roll_range": [float(d.roll_deg.min()), float(d.roll_deg.max())],
                         "yaw_range": [float(d.yaw_deg.min()), float(d.yaw_deg.max())], "alt_range": [float(d.alt_m.min()), float(d.alt_m.max())],
                         "condition": d.condition.value_counts().to_dict(), "level_factor": d.level_factor.value_counts().sort_index().to_dict(),
                         "camera": {k: cam[k] for k in ("width", "height", "K", "distortion_coeffs_k1_k2_p1_p2_k3", "mount", "attitude", "map", "sampling")},
                         "shards_local": {k: str(p.name) for k, p in shards(W, n).items()}}
    maps = {}
    for p in sorted(list((W / "dl").glob("ds*/maps/*.tif")) + list((W / "dl/scenes7").glob("*.tif"))):
        with rasterio.open(p) as s:
            t = s.transform
            maps[str(p.relative_to(W / "dl"))] = {"bytes": p.stat().st_size, "crs": str(s.crs), "dtype": s.dtypes[0], "bands": s.count,
                                                  "width": s.width, "height": s.height, "gsd_m": [t.a, -t.e], "origin": [t.c, t.f],
                                                  "bounds": list(s.bounds), "nodata": s.nodata, "tiled": bool(s.profile.get("tiled")),
                                                  "block": list(s.block_shapes[0]), "compress": s.profile.get("compress"),
                                                  "overviews": s.overviews(1),
                                                  "origin_mod_gsd_m": [round(t.c % t.a, 4), round(t.f % (-t.e), 4)]}
    out["maps"] = maps
    (W / "inventory.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, indent=1, default=str))


def cmd_geometry(a):
    W = Path(a.work)
    rng = np.random.default_rng(SEED)
    variants = ["cam_conv", "cam_noconv", "centre_conv", "yaw180"] if a.variants == "all" else a.variants.split(",")
    scenes = {s: TifMap(W / f"dl/scenes7/{s}_lwir_day.tif") for s in SCENES if (W / f"dl/scenes7/{s}_lwir_day.tif").exists()}
    rows, tiles = [], []
    for n in (3, 4):
        d = meta(W, n)
        sh = shards(W, n)
        cand = d[(d.idx // 1000).isin(sh)].reset_index(drop=True)
        pick = cand.iloc[np.sort(rng.choice(len(cand), size=min(a.n, len(cand)), replace=False))]
        cam, cj = camera(W, n)
        pan_map = TifMap(W / f"dl/ds{n}/maps/{DS[n]}.tif", tuple(cj["map"]["pan_stretch_p2_p98_counts"]))
        own_ir = W / f"dl/ds{n}/maps/{DS[n]}_lwir_day.tif"
        own_ir = TifMap(own_ir) if own_ir.exists() else None
        for r in pick.itertuples():
            ir, pan = read_pair(sh[r.idx // 1000], r.idx)
            irf = ir.astype(np.float32)
            base = {"dataset": n, "idx": r.idx, "alt_m": r.alt_m, "band": band_of([r.alt_m])[0], "level_factor": r.level_factor}
            for v in variants:
                t0 = time.perf_counter()
                R, C, surf, (E, N) = pose(r, v, cam)
                img, val, P, rgsd = render_view(cam, R, C, surf, pan_map)
                rows.append({**base, "variant": v, "target": "pan", "render_gsd_m": rgsd, "seconds": time.perf_counter() - t0,
                             **compare(img, val, pan, pan > 0)})
                if v == "cam_conv" and len(tiles) < 24:
                    tiles.append(np.hstack([pan, np.where(val, img, 0).astype(np.uint8)]))
                if v != variants[0]:
                    continue
                # thermal: the 7-scenes file whose valid area covers the view (most valid pixels), and the dataset's own pseudo-LWIR map
                ok = np.isfinite(P[:, 0])
                best, bv = None, -1
                for s, m in scenes.items():
                    b = m.ds.bounds
                    inside = ok & (P[:, 0] > b.left) & (P[:, 0] < b.right) & (P[:, 1] > b.bottom) & (P[:, 1] < b.top)
                    if inside.mean() < 0.5:
                        continue
                    im2, v2, _, _ = render_view(cam, R, C, surf, m)
                    if v2.mean() > bv:
                        best, bv, bi = s, v2.mean(), (im2, v2)
                if best is not None:
                    rows.append({**base, "variant": v, "target": "ir_vs_scenes7", "scene": best, "scene_valid_frac": bv,
                                 **compare(bi[0], bi[1], irf, np.ones_like(bi[1]))})
                if own_ir is not None:
                    im3, v3, _, _ = render_view(cam, R, C, surf, own_ir)
                    rows.append({**base, "variant": v, "target": "ir_vs_own_lwir", **compare(im3, v3, irf, np.ones_like(v3))})
                    rows.append({**base, "variant": v, "target": "own_lwir_vs_scenes7",
                                 **(compare(im3, v3, bi[0].astype(np.float32), bi[1]) if best is not None else {})})
    D = pd.DataFrame(rows)
    out = W / "geometry"
    out.mkdir(exist_ok=True)
    D.to_csv(out / "geometry.csv", index=False)
    if tiles:
        cv2.imwrite(str(out / "theirs_ours_pan.png"), np.vstack(tiles))
    q = lambda s: pd.Series({"n": s.size, "median": s.median(), "p90": s.quantile(0.9), "max": s.max()})      # noqa: E731
    pd.set_option("display.width", 250)
    for (tg, v), g in D.groupby(["target", "variant"]):
        print(f"\n== {tg} / {v}")
        t = pd.concat({"shift_px": g.groupby("band").shift_px.apply(q).unstack(), "grad_ncc": g.groupby("band").grad_ncc.apply(q).unstack()}, axis=1)
        allrow = pd.concat({"shift_px": q(g.shift_px), "grad_ncc": q(g.grad_ncc)}).to_frame("all").T
        print(pd.concat([t, allrow]).round(3).to_string())
        print("   median dx, dy px:", round(g.shift_dx_px.median(), 3), round(g.shift_dy_px.median(), 3))


def footprint_real(r, cam):
    """Ground polygon (E, N) of a real frame: its edge pixels cast to flat ground, camera placed so the image centre meets the truth."""
    from geoloc.geometry.crs import latlon_to_utm
    from geoloc.synth import render as RD
    E, N, _ = latlon_to_utm(np.array([r.lat_gtruth]), np.array([r.lon_gtruth]), EPSG)
    R = RD.cam_to_world(float(r.yaw), float(r.pitch), float(r.roll),
                        float(__import__("geoloc.geometry.convergence", fromlist=["x"]).grid_convergence_deg(float(r.lat_gtruth), float(r.lon_gtruth), EPSG)))
    surf = flat(float(E[0]), float(N[0]))
    C = RD.place_camera(cam, R, (float(E[0]), float(N[0])), float(r.alt), surf)
    w, h = cam.width, cam.height
    k = 16
    u = np.r_[np.linspace(0, w - 1, k), np.full(k, w - 1), np.linspace(w - 1, 0, k), np.zeros(k)]
    v = np.r_[np.zeros(k), np.linspace(0, h - 1, k), np.full(k, h - 1), np.linspace(h - 1, 0, k)]
    P, ok = RD.cast(cam, R, C, u, v, surf)
    return P[ok, :2]


def cmd_coverage(a):
    from geoloc.geometry.crs import latlon_to_utm
    from geoloc.synth import heldout
    W = Path(a.work)
    d = pd.concat([meta(W, 3), meta(W, 4)], ignore_index=True)
    corners = []
    for c in ("tl", "tr", "br", "bl"):
        e, n, _ = latlon_to_utm(d[f"c_{c}_lat"].to_numpy(), d[f"c_{c}_lon"].to_numpy(), EPSG)
        corners.append(np.c_[e, n])
    C = np.stack(corners, 1)                                         # (n, 4, 2)
    cen = C.mean(1)
    d["centre_e"], d["centre_n"] = cen[:, 0], cen[:, 1]
    d["block"] = [f"{int(x)}_{int(y)}" for x, y in zip(np.floor(cen[:, 0] / 1000), np.floor(cen[:, 1] / 1000))]
    blocks = np.array(sorted(set(d.block)))
    perm = np.random.default_rng(SEED).permutation(len(blocks))
    n_tr, n_va = int(round(0.8 * len(blocks))), int(round(0.1 * len(blocks)))
    split = {blocks[j]: ("train" if k < n_tr else "val" if k < n_tr + n_va else "test") for k, j in enumerate(perm)}
    d["split"] = d.block.map(split)
    d["band"] = band_of(d.alt_m)
    d["area_km2"] = [cv2.contourArea(p.astype(np.float32)) / 1e6 for p in C]
    # real high frames
    real = heldout.frames()
    real = real[real.set == "high"].reset_index(drop=True)
    cam, _ = camera(W, 3)
    rpolys = [cv2.convexHull(footprint_real(r, cam).astype(np.float32)).reshape(-1, 2) for r in real.itertuples()]
    held = (real.split == "test").to_numpy()
    rb = np.array([[p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()] for p in rpolys])
    sb = np.c_[C[..., 0].min(1), C[..., 1].min(1), C[..., 0].max(1), C[..., 1].max(1)]
    any_real, any_held = np.zeros(len(d), bool), np.zeros(len(d), bool)
    for i in range(len(d)):                     # convex footprints: bounding-box prefilter, then the convex intersection area (> 0)
        cand = np.flatnonzero((rb[:, 0] < sb[i, 2]) & (rb[:, 2] > sb[i, 0]) & (rb[:, 1] < sb[i, 3]) & (rb[:, 3] > sb[i, 1]))
        q = cv2.convexHull(C[i].astype(np.float32)).reshape(-1, 2)
        hits = [j for j in cand if cv2.intersectConvexConvex(q, rpolys[j])[0] > 0]
        any_real[i] = bool(hits)
        any_held[i] = bool(held[hits].any()) if hits else False
    d["overlaps_real_high"], d["overlaps_heldout_high"] = any_real, any_held
    out = W / "coverage"
    out.mkdir(exist_ok=True)
    d[["dataset", "idx", "alt_m", "band", "centre_e", "centre_n", "area_km2", "block", "split", "overlaps_real_high", "overlaps_heldout_high"]].to_parquet(out / "samples.parquet")
    pd.DataFrame({"block": blocks, "split": [split[b] for b in blocks]}).to_csv(out / "blocks.csv", index=False)
    pd.set_option("display.width", 250)
    print(f"samples {len(d)}; blocks {len(blocks)}: " + str(pd.Series(split).value_counts().to_dict()))
    print("real high frames", len(real), "held-out", int(held.sum()))
    print(pd.crosstab([d.dataset, d.split], d.band, margins=True).to_string())
    print("\nfootprint overlaps (samples):")
    print(d.groupby(["dataset", "split"])[["overlaps_real_high", "overlaps_heldout_high"]].sum().to_string())
    print(d.groupby(["band"])[["overlaps_real_high", "overlaps_heldout_high"]].sum().to_string())
    print("footprint area km2 per band (median):", d.groupby("band").area_km2.median().round(3).to_dict())
    # coverage image of footprints vs real
    e0, e1 = C[..., 0].min(), C[..., 0].max()
    n0, n1 = C[..., 1].min(), C[..., 1].max()
    s = 50.0
    img = np.zeros((int((n1 - n0) / s) + 1, int((e1 - e0) / s) + 1, 3), np.uint8)
    for p, ds_ in zip(C, d.dataset):
        pts = np.c_[(p[:, 0] - e0) / s, (n1 - p[:, 1]) / s].astype(np.int32)
        cv2.polylines(img, [pts], True, (0, 90, 0) if ds_ == 3 else (90, 0, 0), 1)
    for p, h in zip(rpolys, held):
        pts = np.c_[(p[:, 0] - e0) / s, (n1 - p[:, 1]) / s].astype(np.int32)
        cv2.polylines(img, [pts], True, (0, 0, 255) if h else (0, 200, 255), 2)
    cv2.imwrite(str(out / "footprints.png"), img)
    (out / "summary.json").write_text(json.dumps({"blocks": int(len(blocks)), "split_blocks": pd.Series(split).value_counts().to_dict(),
                                                  "samples_split_band": pd.crosstab(d.split, d.band).to_dict(),
                                                  "overlap_real": int(any_real.sum()), "overlap_heldout": int(any_held.sum())}, indent=1, default=str))


def cmd_dists(a):
    W = Path(a.work)
    rows = []
    for n in (3, 4):
        d = meta(W, n)
        p, r = wrap(d.pitch_deg), wrap(d.roll_deg)
        row = {"dataset": n, "n": len(d), "realism": "v1 (obscure 1.0)" if n == 3 else "v2 (obscure 1.5)"}
        for nm, v in (("alt_m", d.alt_m), ("pitch", p), ("roll", r)):
            q = np.percentile(v, [0, 5, 50, 95, 100])
            row.update({f"{nm}_{k}": x for k, x in zip(("min", "p5", "med", "p95", "max"), q)})
        for b, nm in zip(BANDS, BAND_NAMES):
            row[f"alt_{nm}_pct"] = 100 * float(((d.alt_m >= b[0]) & (d.alt_m < b[1])).mean())
        h, _ = np.histogram(d.yaw_deg % 360, bins=12, range=(0, 360))
        row["yaw_12bin_min_max_pct"] = f"{100 * h.min() / len(d):.1f}-{100 * h.max() / len(d):.1f}"
        row["tilt_med"] = float(np.median(np.hypot(p, r)))
        for c in ("style_noise", "style_blur", "style_sd", "style_lam", "level_factor"):
            row[f"{c}_med"] = float(d[c].median())
        row["donors_distinct"] = int(d.donor.nunique())
        rows.append(row)
    T = pd.DataFrame(rows).set_index("dataset").T
    (W / "dists.csv").write_text(T.to_csv())
    pd.set_option("display.width", 250)
    print(T.to_string())


def cmd_loadtime(a):
    """Per training example from local disk: frame (ir png from the tar, random access by member offset; and from an extracted png),
    map patch (the dataset's thermal map, the footprint's bounding box + 25 % margin, read at the sample's render GSD), pose (metadata row)."""
    W = Path(a.work)
    rng = np.random.default_rng(SEED)
    res = []
    for n in (3, 4):
        d = meta(W, n).set_index("idx")
        sh = shards(W, n)
        idx = {}
        for k, p in sh.items():                                       # member offsets (index once, as a loader would)
            with tarfile.open(p) as t:
                for m in t.getmembers():
                    idx[m.name, k] = (m.offset_data, m.size)
        tm = TifMap(W / f"dl/ds{n}/maps/{DS[n]}_lwir_day.tif")
        keys = [i for i in d.index if i // 1000 in sh]
        from geoloc.geometry.crs import latlon_to_utm
        for i in rng.choice(keys, size=min(a.n, len(keys)), replace=False):
            r = d.loc[i]
            t0 = time.perf_counter()
            off, size = idx[f"ir/{i:06d}.png", i // 1000]
            with open(sh[i // 1000], "rb") as f:
                f.seek(off)
                buf = f.read(size)
            _ir = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_UNCHANGED)   # decoded, as a loader would
            t1 = time.perf_counter()
            ce, cn, _ = latlon_to_utm(np.array([r[f"c_{c}_lat"] for c in ("tl", "tr", "br", "bl")]),
                                      np.array([r[f"c_{c}_lon"] for c in ("tl", "tr", "br", "bl")]), EPSG)
            w, e, s_, nn = ce.min(), ce.max(), cn.min(), cn.max()
            mx, my = 0.25 * (e - w), 0.25 * (nn - s_)
            g = float(r.gsd_m_px)
            patch = tm.read((w - mx, s_ - my, e + mx, nn + my), g, "average")
            t2 = time.perf_counter()
            pose_ = (r.lat, r.lon, r.alt_m, r.yaw_deg, wrap(r.pitch_deg), wrap(r.roll_deg))
            t3 = time.perf_counter()
            res.append({"dataset": n, "idx": int(i), "alt_m": r.alt_m, "band": band_of([r.alt_m])[0], "frame_ms": 1e3 * (t1 - t0),
                        "map_patch_ms": 1e3 * (t2 - t1), "pose_ms": 1e3 * (t3 - t2), "total_ms": 1e3 * (t3 - t0),
                        "patch_px": patch.data.shape[1] * patch.data.shape[2], "patch_side_px": max(patch.data.shape[1:]),
                        "ir_png_bytes": size, "pan_png_bytes": idx[f"pan/{i:06d}.png", i // 1000][1],
                        "patch_png_bytes": len(cv2.imencode(".png", patch.data[0].astype(np.uint8))[1])})
            _ = pose_
    D = pd.DataFrame(res)
    D.to_csv(W / "loadtime.csv", index=False)
    pd.set_option("display.width", 250)
    agg = D.groupby("band")[["frame_ms", "map_patch_ms", "total_ms", "patch_side_px", "ir_png_bytes", "pan_png_bytes", "patch_png_bytes"]].median()
    print(agg.round(1).to_string())
    print("all: median / p90 total ms", round(D.total_ms.median(), 1), round(D.total_ms.quantile(0.9), 1),
          "| frame ms", round(D.frame_ms.median(), 2), "| map patch ms", round(D.map_patch_ms.median(), 1), round(D.map_patch_ms.quantile(0.9), 1))
    print("bytes per sample (median): ir", int(D.ir_png_bytes.median()), "pan", int(D.pan_png_bytes.median()), "precut thermal patch png", int(D.patch_png_bytes.median()))


def cmd_lists(a):
    """Training sample lists from coverage/samples.parquet (run `coverage` first): clean = every ds4 sample + the ds3 samples whose footprint
    overlaps no real high frame (any of the 500); all = every sample. Split = the 1 km block split of `coverage`. The only real test sets stay
    the 140 held-out high frames and the d1 frames (d1 lies in another UTM zone, EPSG:32643, outside both synthetic maps)."""
    W = Path(a.work)
    d = pd.read_parquet(W / "coverage/samples.parquet")
    d["shard"] = d.idx // 1000
    d["image_ir"] = [f"ir/{i:06d}.png" for i in d.idx]
    d["image_pan"] = [f"pan/{i:06d}.png" for i in d.idx]
    d["repo"] = d.dataset.map(lambda n: f"benzene-ir/ideaforge-pokhran-generated-dataset-{n}")
    cols = ["repo", "dataset", "shard", "idx", "image_ir", "image_pan", "split", "block", "alt_m", "band", "overlaps_real_high", "overlaps_heldout_high"]
    out = W / "lists"
    out.mkdir(exist_ok=True)
    lists = {"all": d, "clean": d[(d.dataset == 4) | ~d.overlaps_real_high]}
    pd.set_option("display.width", 250)
    for name, x in lists.items():
        x[cols].to_csv(out / f"{name}.csv", index=False)
        print(f"\n== {name}: {len(x)} samples (ds3 {int((x.dataset == 3).sum())}, ds4 {int((x.dataset == 4).sum())})")
        print(pd.crosstab(x.split, x.band, margins=True)[BAND_NAMES + ["All"]].to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["inventory", "geometry", "coverage", "dists", "loadtime", "lists"])
    ap.add_argument("--work", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--variants", default="all")
    a = ap.parse_args()
    {"inventory": cmd_inventory, "geometry": cmd_geometry, "coverage": cmd_coverage, "dists": cmd_dists, "loadtime": cmd_loadtime, "lists": cmd_lists}[a.cmd](a)


if __name__ == "__main__":
    main()
