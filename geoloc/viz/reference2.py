"""Figures and the markdown report of the reference-2 map inspection (scripts/inspect_reference2.py, notebooks/10_reference2_maps.ipynb).

    thumbs = load_thumbs(out_dir, ids)                    # id -> (decimated uint16, UTM extent (l, r, b, t), cell size m)
    fig = fig_overview(thumbs, res, cov)                  # 1. both maps, the old tile outline, frame positions
    fig = fig_histograms(res)                             # 2. pixel-value histograms
    fig = fig_crops(res, shifts)                          # 3. four crops, new pan | old Pleiades grey
    fig = fig_shift_arrows(res, shifts, nulls)            # 4. per-point shift arrows over the overlap
    fig = fig_frames(res, cov)                            # 5. dev thermal frames | pan crop north-up | pan in the frame's orientation

Everything is read from the files scripts/inspect_reference2.py wrote (outputs/diagnostics/reference2/); the crops and frame views
re-read small windows of the maps. Axes are UTM 43N kilometres (E, N), the old tile outline is red.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Polygon, Rectangle

from geoloc.io import reference2 as r2
from geoloc.viz.priors import footprint_corners

MAP_COLOR = {"268234921": "#1f77b4", "268234931": "#ff7f0e"}
DISPLAY_PX = 1200


def map_color(pid: str) -> str:
    return MAP_COLOR.get(pid, "#2ca02c")


def load_thumbs(out_dir, ids, factor: int = 16) -> dict:
    """id -> (thumb, extent (left, right, bottom, top) in UTM metres, cell size m), from the scan caches."""
    out = {}
    for pid in ids:
        z = np.load(Path(out_dir) / f"scan_{pid}.npz")
        out[pid] = z["thumb"]
    return out


def thumb_extent(res: dict, pid: str, shape, factor: int = 16):
    l, b, r, t = res["inventory"][pid]["bounds_utm"]
    px = res["inventory"][pid]["pixel_m"][0]
    step = factor * px
    return (l, l + shape[1] * step, t - shape[0] * step, t), step


def block_mean(a: np.ndarray, k: int) -> np.ndarray:
    """k x k block mean over the non-zero pixels of a decimated map (0 where a block has none): a smoother thumbnail than every k-th pixel."""
    h, w = (a.shape[0] // k) * k, (a.shape[1] // k) * k
    b = a[:h, :w].astype(np.float32).reshape(h // k, k, w // k, k)
    n = (b > 0).sum(axis=(1, 3))
    return np.where(n > 0, b.sum(axis=(1, 3)) / np.maximum(n, 1), 0.0)


def stretch(a: np.ndarray, lo: float | None = None, hi: float | None = None) -> np.ndarray:
    """0..1 grey with a 1-99 % stretch of the non-zero pixels (limits can be given); zeros stay 0."""
    v = a[a > 0]
    if lo is None:
        lo, hi = (np.percentile(v, [1, 99]) if v.size else (0, 1))
    return np.where(a > 0, np.clip((a - lo) / max(hi - lo, 1e-9), 0, 1), 0.0)


def fig_overview(thumbs: dict, res: dict, cov: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(9, 8))
    for pid, th in thumbs.items():
        k = max(1, int(np.ceil(max(th.shape) / DISPLAY_PX)))
        small = block_mean(th, k)
        ext, step = thumb_extent(res, pid, th.shape)
        ax.imshow(np.ma.masked_equal(stretch(small), 0), extent=np.array(ext) / 1e3, cmap="gray", vmin=0, vmax=1, interpolation="nearest",
                  alpha=0.9)
        l, b, r, t = res["inventory"][pid]["bounds_utm"]
        ax.add_patch(Rectangle((l / 1e3, b / 1e3), (r - l) / 1e3, (t - b) / 1e3, fill=False, ec=map_color(pid), lw=1.2,
                               label=res["inventory"][pid]["name"]))
    ob = res["old"]["bounds"]
    ax.add_patch(Rectangle((ob[0] / 1e3, ob[1] / 1e3), (ob[2] - ob[0]) / 1e3, (ob[3] - ob[1]) / 1e3, fill=False, ec="red", lw=1.5,
                           label="old Pléiades tile"))
    dev, test = cov[cov.split == "dev"], cov[cov.split == "test"]
    ax.scatter(test.e / 1e3, test.n / 1e3, s=4, c="0.55", marker="s", linewidths=0, label=f"test frames ({len(test)}, position only)")
    ax.scatter(dev.e / 1e3, dev.n / 1e3, s=5, c="yellow", edgecolors="k", linewidths=0.2, label=f"dev frames ({len(dev)})")
    ax.set_aspect("equal")
    ax.set_xlabel("E (km, UTM 43N)")
    ax.set_ylabel("N (km)")
    ax.legend(loc="upper left", fontsize="x-small")
    ax.set_title("Cartosat-3 maps A and B, the old tile and the 500 frames")
    fig.tight_layout()
    return fig


def fig_histograms(res: dict):
    fig, ax = plt.subplots(figsize=(8, 4))
    for pid, inv in res["inventory"].items():
        hist = np.load(Path(res["_out"]) / f"scan_{pid}.npz")["hist"].astype(float)
        hist[0] = 0
        x = np.arange(0, 2400)
        ax.plot(x, hist[: len(x)] / hist.sum(), color=map_color(pid), lw=1, label=f"{inv['name']}  (max {inv['stats']['max']})")
        for p, v in inv["stats"]["percentiles"].items():
            ax.axvline(v, color=map_color(pid), lw=0.4, ls=":")
    ax.axvline(2047, color="k", lw=0.8, ls="--", label="11-bit limit 2047")
    ax.set_yscale("log")
    ax.set_xlabel("pixel value (digital number)")
    ax.set_ylabel("share of valid pixels per level")
    ax.legend(fontsize="small")
    ax.set_title("Pixel values (exact, all pixels; dotted lines = 0.1 / 1 / 50 / 99 / 99.9 %)")
    fig.tight_layout()
    return fig


def load_results(out_dir):
    """(res, coverage, shifts old->new, null responses) written by scripts/inspect_reference2.py analyse; res["_out"] = out_dir."""
    import json
    d = Path(out_dir)
    res = json.loads((d / "results.json").read_text())
    root = next(q for q in [d.resolve(), *d.resolve().parents] if (q / "pyproject.toml").exists())      # paths in results.json are repo-relative
    res["_out"], res["_root"] = str(d), str(root)
    for inv in res["inventory"].values():
        inv["path"] = str(root / inv["path"])
    res["old"]["path"] = str(root / res["old"]["path"])
    return res, pd.read_csv(d / "coverage.csv"), pd.read_csv(d / "shifts_old_new.csv"), pd.read_csv(d / "shifts_null.csv")


def trust_threshold(nulls: pd.DataFrame) -> float:
    """Peak level above which a shift is trusted: the null's mean + 6 standard deviations (the null = the same old window against
    a new-map window 1.5 km away, which share no content)."""
    return float(nulls.response.mean() + 6 * nulls.response.std())


def reliable(shifts: pd.DataFrame, nulls: pd.DataFrame) -> pd.Series:
    """A shift is trusted when its phase-correlation peak is above trust_threshold(nulls)."""
    return shifts.response > trust_threshold(nulls)


def fit_gradient(sh: pd.DataFrame) -> dict:
    """Least-squares plane d = a + b E + c N of dx and dy over the given points (b, c in metres per km): a drift or rotation of the
    new map against the old one would show as a non-zero slope."""
    if len(sh) < 4:
        return {}
    X = np.column_stack([np.ones(len(sh)), (sh.e - sh.e.mean()) / 1e3, (sh.n - sh.n.mean()) / 1e3])
    out = {}
    for k in ("dx_m", "dy_m"):
        c = np.linalg.lstsq(X, sh[k].to_numpy(), rcond=None)[0]
        out[k] = {"mean": float(c[0]), "per_km_E": float(c[1]), "per_km_N": float(c[2])}
    return out


def _crop_pair(res, row, size_m=300.0, gsd=0.3):
    w = r2.window_around(row.e, row.n, size_m)
    new = r2.read_window_m(res["inventory"][str(int(row.map))]["path"], w, gsd)
    old = r2.grey_window_m(res["old"]["path"], w, gsd)
    return new, old, w


def fig_crops(res: dict, shifts: pd.DataFrame, nulls: pd.DataFrame, n: int = 4):
    """n crops (300 x 300 m, 0.3 m) at trusted shift points spread over the overlap: the new pan map | the old Pléiades grey."""
    ok = shifts[reliable(shifts, nulls)].sort_values(["e", "n"]).reset_index(drop=True)
    pick = ok.iloc[np.linspace(0, len(ok) - 1, n).round().astype(int)] if len(ok) else ok
    fig, axes = plt.subplots(len(pick), 2, figsize=(7.4, 3.6 * len(pick)), squeeze=False)
    for ax2, row in zip(axes, pick.itertuples()):
        new, old, w = _crop_pair(res, row)
        for ax, a, t in zip(ax2, (new, old), ("Cartosat-3 pan (2025-02-08)", "Pléiades Neo grey (2026-01-14)")):
            ax.imshow(stretch(a), cmap="gray", vmin=0, vmax=1, extent=((w[0] - row.e) , (w[2] - row.e), (w[1] - row.n), (w[3] - row.n)))
            ax.set_title(t, fontsize=8)
            ax.tick_params(labelsize=6)
        ax2[0].set_ylabel(f"E {row.e / 1e3:.2f} N {row.n / 1e3:.2f} km\nshift {row.dx_m:+.1f}, {row.dy_m:+.1f} m", fontsize=7)
    fig.suptitle("Same 300 m window in both maps (north up; axes in m from the window centre)", fontsize=9)
    fig.tight_layout()
    return fig


def fig_shift_arrows(res: dict, shifts: pd.DataFrame, nulls: pd.DataFrame, scale: float = 60.0):
    """Shift of the new map relative to the old one at every point: trusted points as arrows (drawn `scale` times longer than
    the shift, in metres on the ground), untrusted ones as grey crosses; the old tile outline in red."""
    ok = reliable(shifts, nulls)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ob = res["old"]["bounds"]
    ax.add_patch(Rectangle((ob[0], ob[1]), ob[2] - ob[0], ob[3] - ob[1], fill=False, ec="red", lw=1.2, label="old Pléiades tile"))
    ax.plot(shifts.e[~ok], shifts.n[~ok], "x", color="0.6", ms=6, label=f"peak not above the null ({int((~ok).sum())} points)")
    t = shifts[ok]
    q = ax.quiver(t.e, t.n, t.dx_m * scale, t.dy_m * scale, t.response, angles="xy", scale_units="xy", scale=1, cmap="viridis", width=0.004)
    ax.quiverkey(q, 0.9, 0.06, 5 * scale, "5 m shift", labelpos="N", coordinates="axes", fontproperties={"size": 8})
    fig.colorbar(q, ax=ax, label="phase-correlation peak", shrink=0.8)
    ax.set_aspect("equal")
    ax.set_xlabel("E (m, UTM 43N)")
    ax.set_ylabel("N (m)")
    ax.legend(loc="lower left", fontsize="small")
    ax.set_title(f"New pan map minus old tile: arrows x{scale:.0f}  (median {t.dx_m.median():+.1f} E, {t.dy_m.median():+.1f} N m)", fontsize=10)
    fig.tight_layout()
    return fig


def fig_frames(res: dict, cov: pd.DataFrame, root=None):
    """The chosen dev frames: prepared thermal frame | pan crop north-up with the footprint | the pan in the frame's orientation."""
    import cv2
    base = Path(res.get("_root", "."))
    root = Path(root) if root else base / "data/processed/ideaforge"
    names = res["chosen_frames"]
    pid = "268234931"
    path = res["inventory"][pid]["path"]
    fig, axes = plt.subplots(len(names), 3, figsize=(10, 3.3 * len(names)), squeeze=False)
    meta = pd.read_parquet(base / "data/processed/ideaforge_meta.parquet").set_index("filename")
    for ax3, name in zip(axes, names):
        c = cov[cov.filename == name].iloc[0]
        m = meta.loc[name]
        assert m.split == "dev", f"{name} is not a dev frame"
        img = cv2.imread(str(root / m.path), cv2.IMREAD_GRAYSCALE)
        crop, b, rot = r2.frame_view(path, c.e, c.n, c.footprint_w_m, c.footprint_h_m, c.phi1)
        ax3[0].imshow(img, cmap="gray")
        ax3[0].set_title(f"thermal frame (AGL {m.agl:.0f} m)", fontsize=8)
        ax3[1].imshow(stretch(crop), cmap="gray", vmin=0, vmax=1, extent=(b[0] - c.e, b[2] - c.e, b[1] - c.n, b[3] - c.n))
        poly = footprint_corners(0.0, 0.0, c.footprint_w_m, c.footprint_h_m, c.phi1)
        ax3[1].add_patch(Polygon(poly, fill=False, ec="red", lw=1))
        ax3[1].plot([0], [0], "r+")
        ax3[1].set_title(f"pan, north up (heading {c.phi1:.0f}°)", fontsize=8)
        ax3[2].imshow(stretch(rot), cmap="gray", vmin=0, vmax=1)
        ax3[2].set_title("pan, frame orientation", fontsize=8)
        for a in ax3:
            a.tick_params(labelsize=6)
    fig.tight_layout()
    return fig


def make_all_figures(out_dir, res, cov, shifts, nulls):
    out = Path(out_dir)
    thumbs = load_thumbs(out, list(res["inventory"]))
    res["_out"] = str(out)
    for name, fig in (("fig1_overview", fig_overview(thumbs, res, cov)), ("fig2_histograms", fig_histograms(res)),
                      ("fig3_crops", fig_crops(res, shifts, nulls)), ("fig4_shift_arrows", fig_shift_arrows(res, shifts, nulls)),
                      ("fig5_frames", fig_frames(res, cov))):
        fig.savefig(out / f"{name}.png", dpi=110)
        plt.close(fig)


# ---- markdown ---------------------------------------------------------------------------------------------------------------

def _md(df: pd.DataFrame, fmt="{:.2f}") -> str:
    cols = [df.index.name or ""] + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for i, r in df.astype(object).iterrows():
        lines.append("| " + " | ".join([str(i)] + [fmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r]) + " |")
    return "\n".join(lines)


def coverage_table(cov: pd.DataFrame, res: dict) -> pd.DataFrame:
    rows = {}
    for split in ("dev", "test"):
        d = cov[cov.split == split]
        for key, label in [(p, res["inventory"][p]["name"]) for p in res["inventory"]] + [("old", "old Pléiades tile")]:
            sh = d[f"share_{key}"]
            rows[(split, label)] = {"frames": len(d), "position inside (valid pixel)": int(d[f"in_{key}"].sum()),
                                    "footprint 100 % valid": int((sh >= 0.999).sum()), "footprint >= 90 % valid": int((sh >= 0.9).sum()),
                                    "mean valid share": round(float(sh.mean()), 4), "min valid share": round(float(sh.min()), 4)}
    df = pd.DataFrame(rows).T
    df.index = [f"{a}: {b}" for a, b in df.index]
    for c in ("frames", "position inside (valid pixel)", "footprint 100 % valid", "footprint >= 90 % valid"):
        df[c] = df[c].astype(int)
    return df


def shift_stats(sh: pd.DataFrame) -> dict:
    if not len(sh):
        return {}
    d = np.hypot(sh.dx_m, sh.dy_m)
    return {"n": int(len(sh)), "median dx (E)": float(sh.dx_m.median()), "median dy (N)": float(sh.dy_m.median()), "median |d|": float(d.median()),
            "max |d|": float(d.max()), "std dx": float(sh.dx_m.std()), "std dy": float(sh.dy_m.std()), "mean response": float(sh.response.mean())}


def markdown_report(res: dict, cov: pd.DataFrame, sh: pd.DataFrame, nulls: pd.DataFrame) -> str:
    inv = res["inventory"]
    ids = list(inv)
    a, b = inv[ids[0]], inv[ids[1]]
    pair = res["pair"]
    ok = reliable(sh, nulls)
    thr = trust_threshold(nulls)
    L = ["# Reference-2 maps: two Cartosat-3 panchromatic scenes (read-only inspection)", "",
         "Written by `scripts/inspect_reference2.py` (figures in `outputs/diagnostics/reference2/`). Nothing in data/, configs/ or the pipeline was changed.", ""]
    L += ["## 1. Inventory", ""]
    rows = {
        "product id": ids,
        "sensor / band": [f"{i['sensor']} {i['band']}" for i in inv.values()],
        "scene / pass date": [f"{i['date_of_pass']}, centre {i['scene_centre_time'].split(' ')[1][:8]} UTC" for i in inv.values()],
        "processing level": [f"{i['processing_level']}, geo accuracy {i['geo_accuracy']}, {i['dem']}, resampling {i['resampling']}" for i in inv.values()],
        "RPCs / GCPs in the file": [f"{i['rpcs']} / {i['gcps']}" for i in inv.values()],
        "sun az / el (deg)": [f"{i['sun_azimuth']:.1f} / {i['sun_elevation']:.1f}" for i in inv.values()],
        "off-nadir roll (deg)": [f"{i['roll_deg']:.2f}" for i in inv.values()],
        "CRS": [i["crs"] for i in inv.values()],
        "pixel size (m)": [f"{i['pixel_m'][0]:.3f} x {i['pixel_m'][1]:.3f}" for i in inv.values()],
        "size (px)": [f"{i['size'][0]} x {i['size'][1]}" for i in inv.values()],
        "bands / dtype / nodata": [f"{i['bands']} / {i['dtype']} / {i['nodata']}" for i in inv.values()],
        "tiling / compression / overviews": [f"{i['block'][0]}x{i['block'][1]}, {i['compression']}, {i['overviews'] or 'none'}" for i in inv.values()],
        "file size (GB)": [f"{i['files']['BAND.tif'] / 1e9:.2f}" for i in inv.values()],
        "sidecars": [", ".join(k for k in i["files"] if k != "BAND.tif") for i in inv.values()],
        "UTM extent E (km)": [f"{i['bounds_utm'][0] / 1e3:.2f} - {i['bounds_utm'][2] / 1e3:.2f}" for i in inv.values()],
        "UTM extent N (km)": [f"{i['bounds_utm'][1] / 1e3:.2f} - {i['bounds_utm'][3] / 1e3:.2f}" for i in inv.values()],
        "lat/lon of UL / LR corner": [f"{i['bounds_latlon']['UL']} / {i['bounds_latlon']['LR']}" for i in inv.values()],
        "bounds area (km2)": [f"{i['bounds_area_km2']:.1f}" for i in inv.values()],
        "valid area (km2) / share of the bounds": [f"{i['valid_area_km2']:.1f} / {i['valid_share'] * 100:.1f} %" for i in inv.values()],
    }
    df = pd.DataFrame(rows, index=["A (" + ids[0] + ")", "B (" + ids[1] + ")"]).T
    L += [_md(df), "", "Valid share = non-zero pixels (exact, all pixels); the valid area is the decimated mask (every 16th pixel, 4.5 m). "
          "The scenes are tilted parallelograms inside their bounds (strip heading about 191.5 deg), so about 30 % of each file is nodata wedges.", ""]
    L += ["### Pixel values (exact, over every valid pixel)", ""]
    prow = {}
    for i in inv.values():
        s = i["stats"]
        prow[i["name"]] = {"min": s["min"], "max": s["max"], "p0.1": s["percentiles"]["0.1"], "p1": s["percentiles"]["1"], "p50": s["percentiles"]["50"],
                           "p99": s["percentiles"]["99"], "p99.9": s["percentiles"]["99.9"], "mean": round(s["mean"], 1),
                           "bits needed for max": s["bits_needed"], "distinct levels": s["distinct_levels"],
                           "pixels >= 2047": int(round(s["share_ge_2047"] * s["valid"])), "share at the max value": f"{s['share_at_max']:.1e}",
                           "zero (nodata) share": f"{s['nodata_share'] * 100:.2f} %"}
    L += [_md(pd.DataFrame(prow).T), "",
          "Declared 11 bit (BitsPerPixel=11) in a 16-bit container, but nothing comes near the top: 99.9 % of the valid pixels are below "
          f"{max(i['stats']['percentiles']['99.9'] for i in inv.values())}, the maximum is {max(i['stats']['max'] for i in inv.values())}, "
          "nothing is saturated (no pixel at 2047, none above it).", ""]
    L += ["## 2. The two maps against each other", ""]
    ov = pair["bounds_overlap"]
    L += [f"- Same product strip (strip 9, segment 29619), scene 119 and scene 54, imaged 1.3 s apart on the same pass ({a['date_of_pass']}): neighbouring scenes, not two dates.",
          f"- Bounds overlap: E {ov[0] / 1e3:.2f}-{ov[2] / 1e3:.2f} km, N {ov[1] / 1e3:.2f}-{ov[3] / 1e3:.2f} km = {pair['bounds_overlap_km2']:.1f} km2; "
          f"both valid in {pair['valid_overlap_km2']:.1f} km2 (the tilted parallelograms overlap only in a band).",
          f"- Radiometry in the common valid area (decimated samples): mean {pair['radiometry']['mean_A']:.0f} (A) vs {pair['radiometry']['mean_B']:.0f} (B), "
          f"median {pair['radiometry']['median_A']:.0f} vs {pair['radiometry']['median_B']:.0f}, p99 {pair['radiometry']['p99_A']:.0f} vs {pair['radiometry']['p99_B']:.0f}; "
          f"B is {100 * (pair['radiometry']['mean_B'] / pair['radiometry']['mean_A'] - 1):.1f} % brighter in the same ground; correlation of the decimated values {pair['radiometry']['corr_decimated']:.2f}."]
    ab = pd.DataFrame(pair.get("shift_AB", []))
    if len(ab):
        L += [f"- Georeferencing between the two scenes (phase correlation, 300 m windows at 0.28 m, {len(ab)} points over the overlap): "
              f"B relative to A is **{ab.dx_m.median():+.2f} m east, {ab.dy_m.median():+.2f} m north** (|d| {np.hypot(ab.dx_m, ab.dy_m).median():.2f} m, "
              f"max {np.hypot(ab.dx_m, ab.dy_m).max():.2f} m, std {ab.dx_m.std():.2f} / {ab.dy_m.std():.2f} m, peaks {ab.response.min():.2f}-{ab.response.max():.2f}). "
              "A constant offset between two neighbouring scenes of the same pass: each scene is georeferenced on its own."]
    L += ["", "![overview](reference2/fig1_overview.png)", "![histograms](reference2/fig2_histograms.png)", ""]
    L += ["## 3. Were the old frames taken over these maps?", "", "Metadata positions only for the 123 locked test frames (no image, no result). Test and dev are reported separately.", ""]
    L += [_md(coverage_table(cov, res), "{}"), ""]
    o = res["old"]
    L += [f"- Old Pléiades tile: E {o['bounds'][0] / 1e3:.2f}-{o['bounds'][2] / 1e3:.2f} km, N {o['bounds'][1] / 1e3:.2f}-{o['bounds'][3] / 1e3:.2f} km, "
          f"{o['bounds_area_km2']:.1f} km2 ({o['valid_area_km2']:.1f} km2 valid at 4.8 m), {o['gsd']} m, {o['bands']} bands {o['dtype']}.",
          f"- Overlap of the tile's bounds with map A: {o['overlap'][ids[0]]['bounds_km2']:.2f} km2 of bounds, **{o['overlap'][ids[0]]['valid_km2']:.2f} km2 of valid A pixels**; "
          f"with map B: {o['overlap'][ids[1]]['bounds_km2']:.2f} km2 of bounds (= the whole tile), {o['overlap'][ids[1]]['valid_km2']:.2f} km2 valid B pixels."]
    L += ["", f"### Georeferencing of B against the old tile (300 m windows at 0.3 m, phase correlation after a band-pass)", ""]
    L += [f"Null distribution (the old window against a B window 1.5 km away, {len(nulls)} pairs): peaks {nulls.response.min():.3f}-{nulls.response.max():.3f}, mean {nulls.response.mean():.3f}. "
          f"A point is trusted when its peak is above {thr:.3f} (null mean + 6 std). Sign: a feature at (E, N) in the old tile is at (E + dx, N + dy) in B.", ""]
    st_all, st_ok = shift_stats(sh), shift_stats(sh[ok])
    tab = pd.DataFrame({"trusted points": st_ok, "all points": st_all})
    L += [_md(tab.astype(object).apply(lambda c: [f"{v:.0f}" if k == "n" else f"{v:.2f}" for k, v in c.items()]), "{}"), ""]
    g = fit_gradient(sh[ok])
    if g:
        L += [f"Trend over the trusted points (m per km): dx {g['dx_m']['per_km_E']:+.2f} /km E, {g['dx_m']['per_km_N']:+.2f} /km N; "
              f"dy {g['dy_m']['per_km_E']:+.2f} /km E, {g['dy_m']['per_km_N']:+.2f} /km N: "
              "a pure translation if these are near 0.", ""]
    t = sh[ok].copy()
    t["e_km"], t["n_km"] = t.e / 1e3, t.n / 1e3
    L += [_md(t[["e_km", "n_km", "dx_m", "dy_m", "response"]].round(2).reset_index(drop=True)), "",
          "![shift arrows](reference2/fig4_shift_arrows.png)", "![crops](reference2/fig3_crops.png)", "",
          "### Content match (6 dev frames, visual check)", "", "Frames: " + ", ".join(res["chosen_frames"]), "", "![frames](reference2/fig5_frames.png)", ""]
    L += implications(res, sh[ok])
    return "\n".join(L)


def implications(res: dict, ok: pd.DataFrame) -> list:
    """Section 4 of the report: what the maps mean for O1 / O3 (prepare-map, encode_map). Numbers come from the results."""
    inv = res["inventory"]
    A, B = (inv[k] for k in inv)
    store = {int(r["cell_m"]): r for r in res["store"]["levels"]}
    per_b = {c: (r["est_s_both"] / 2, r["est_GB_both"] / 2) for c, r in store.items()}
    bounds_km2 = B["bounds_area_km2"]
    cog_gb = res["store"]["old_prepared_cog_MB"] / res["old"]["bounds_area_km2"] * bounds_km2 / 1e3
    dx, dy = float(ok.dx_m.median()), float(ok.dy_m.median())
    return [
        "## 4. Implications for the pipeline (written down, not acted on)", "",
        "**What O1 / O3 need for a 1-band 11-bit map**",
        f"- `geoloc.offline.map_prep.prepare_site` works on 3-band 8-bit sources (`write_gray` takes bands 0-2 with the Rec.601 weights; all sources must have "
        "the same band count), and `geoloc.io.ideaforge.prepare_satellite` is written for 3 bands of a 6-band tile (`band_limits` per band, 2-98 %). "
        "A 1-band uint16 map therefore needs one new step before O1: a stretch to 8 bit (valid pixels 1..255, nodata 0 as for the old tile), then either "
        "the same value in 3 bands (no change in map_prep; the luminance is then the value itself) or a 1-band branch in map_prep. `features.map_kind: gray` "
        "(the luminance fed to DINOv2 as 3 identical channels) is the natural kind; the rgb kind would be the same picture.",
        f"- A new stretch is needed. The values use about 8 of the 11 bits: p1-p99 = {A['stats']['percentiles']['1']}-{A['stats']['percentiles']['99']} (A) and "
        f"{B['stats']['percentiles']['1']}-{B['stats']['percentiles']['99']} (B) out of 0-2047 (max {A['stats']['max']} / {B['stats']['max']}). "
        "The old tile used one 2-98 % stretch per band over the whole tile; the same rule on the exact histogram of the one band gives the limits. "
        "One shared pair of limits for both scenes keeps their relative brightness (B is about 7 % brighter in the overlap); limits per scene would hide that.",
        f"- Nodata is 0 and valid pixels start at 1 (min {B['stats']['min']}), as for the old tile, so `src_nodata: auto` works unchanged. "
        f"The scenes are tilted parallelograms: {B['stats']['nodata_share'] * 100:.1f} % of each file is nodata.",
        "", "**GSD 0.28 m against 0.3 m**",
        "- `features.py` resamples the prepared map to `cell_m / patch_px` per pixel (0.57 m at 8 m cells, 1.14 m at 16 m), so at the 8 and 16 m levels "
        "the 0.28 vs 0.3 m difference is invisible; only a 4 m level (0.29 m per pixel) would see it. `map_prep.gsd_m` is a free setting: 0.3 keeps parity with the old map and "
        "the existing configs; 0.28 would keep the native grid.", "",
        "**Size and time (scaled from the old map's own store, per km2 of valid map; estimates, not measured)**",
        f"- Map store per scene (valid area {B['valid_area_km2']:.0f} km2, {B['valid_area_km2'] / res['old']['valid_area_km2']:.0f} x the old tile): 8 m level about "
        f"{per_b[8][1]:.1f} GB and {per_b[8][0] / 60:.0f} min of encoding; 16 m level about {per_b[16][1]:.2f} GB and {per_b[16][0] / 60:.0f} min "
        f"(the old tile: 33 s and 11 s). Two scenes: double. The old map's 4 m level is not scaled here.",
        f"- O1 reads {B['files']['BAND.tif'] / 1e9:.1f} GB per scene (uncompressed, 256 px tiles, no overviews: windowed reads are fast, a 2048 x 2048 window took 0.02 s). "
        f"The prepared RGB + gray COGs of the old tile were {res['store']['old_prepared_cog_MB']:.0f} MB for {res['old']['bounds_area_km2']:.1f} km2 of bounds, "
        f"so about {cog_gb:.0f} GB per scene by the same ratio (plus temporary 8-bit files of similar size).", "",
        "**Things that look like problems**",
        f"- Georeferencing against the old tile: scene B's content sits {dx:+.1f} m east, {dy:+.1f} m north of the old tile's (so {abs(dx):.1f} m west and {dy:.1f} m north; a pure translation, trend under 0.2 m per km, "
        f"{len(ok)} trusted points with std {ok.dx_m.std():.1f} / {ok.dy_m.std():.1f} m): {np.hypot(dx, dy):.1f} m, i.e. about half of the 8-10 m sigma. "
        "Which of the two is closer to the truth the frames' GNSS positions cannot say from this analysis; both are plausible 'orthorectified without GCPs' products. "
        "Anything calibrated on the old map (sigma bands, the gate) sees a systematic 5 m offset if the truth stays in the same frame.",
        f"- The two scenes disagree by {np.hypot(res['pair']['shift_AB'][0]['dx_m'], res['pair']['shift_AB'][0]['dy_m']):.1f} m with each other in their overlap (B relative to A "
        f"{np.median([r['dx_m'] for r in res['pair']['shift_AB']]):+.1f} E, {np.median([r['dy_m'] for r in res['pair']['shift_AB']]):+.1f} N m) and in brightness: "
        "do not mosaic them naively (a seam in the middle of the map); scene B alone covers all 500 frames and the whole old tile, scene A covers none of them.",
        "- Date gap: 2025-02-08 against the old tile's 2026-01-14 (340 days: about a year apart, the same season); some buildings differ (first crop of figure 3). "
        "The sun is at 39.7 deg elevation, azimuth 130 deg, with a 2.8 deg off-nadir roll; the old tile's sun angles are not in its tags.",
        "- No cloud or haze is visible in the overview or the crops, and no nodata holes inside the scenes were seen besides the wedges; "
        "an automatic check for holes (zero runs inside the valid area) was not done.",
    ]
