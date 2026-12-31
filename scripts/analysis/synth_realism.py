"""Realism of synthetic thermal samples against REAL DEV frames (never the held-out ones), per set and altitude band, separately for the
synthetic day and night styles.

Every frame (real or synthetic) is first normalised as the pipeline's coarse step does it (geoloc.io.frame_prep.prepare_frame:
undistort to the centred pinhole of geoloc.serve.row.lens_model, linear 1-99 percentile stretch to 8 bit). Then, per frame:
  intensity     pooled histogram of the 8-bit frame (p10 / p50 / p90 and the 1-D Wasserstein distance W1 to the real band, in grey levels)
  gradient      Sobel magnitude (3 x 3) per pixel: p50 / p90 per frame, W1 of the pooled distribution to the real band
  spectrum      radially averaged power spectrum (mean removed, Hann window), share of power in 5 octave bands of spatial frequency
                (1/64-1/32, ..., 1/4-1/2 cycles / px) and the log-log slope over 1/64-1/4
  polarity      Pearson r between the raw (distorted) frame and the PAN view of the same ground through the same camera, both area-reduced
                to 40 x 32 over valid pixels; "inverted look" = r < 0 (also reported for |r| >= 0.2 only). Synthetic: the sample's own
                pan.png. Real dev frames: the PAN map rendered at the metadata pose (geoloc.synth.render; ground point = truth,
                h_agl = alt + alt_takeoff_pt_dem - DEM(truth), the convention of geoloc.geometry.dem_height).
Montages (4 x 4 = 8 pairs per style: real dev | synthetic at the nearest log-altitude and tilt of the same set), day and night.

    python scripts/analysis/synth_realism.py --shards /media/soumya/Windows-SSD/geoloc/synth/smoke1k \
        --out /media/soumya/Windows-SSD/geoloc/synth/realism [--doc docs/analysis/synth_engine.md]
"""

import argparse
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts/analysis"))
from mind_rerank import BANDS, band_of  # noqa: E402

from geoloc.io.frame_prep import prepare_frame  # noqa: E402
from geoloc.serve.row import lens_model  # noqa: E402

OCTAVES = [(1 / 64, 1 / 32), (1 / 32, 1 / 16), (1 / 16, 1 / 8), (1 / 8, 1 / 4), (1 / 4, 0.5)]
LOWRES = (40, 32)
HIST_BINS = np.arange(257)
GRAD_BINS = np.linspace(0, 400, 201)
MARK = "<!-- synth-realism -->"


def tilt_deg(pitch, roll):
    p, r = np.radians(np.asarray(pitch, float)), np.radians(np.asarray(roll, float))
    return np.degrees(np.arccos(np.clip(np.cos(p) * np.cos(r), -1, 1)))


def wrap180(a):
    return (np.asarray(a, float) + 180) % 360 - 180


def cam_row(K, dist) -> dict:
    return {"cam_fx": K[0][0], "cam_fy": K[1][1], "cam_cx": K[0][2], "cam_cy": K[1][2], "cam_k1": dist[0], "cam_k2": dist[1],
            "cam_p1": dist[2], "cam_p2": dist[3], "cam_k3": dist[4] if len(dist) > 4 else 0.0}


def prepared(raw: np.ndarray, row: dict) -> np.ndarray:
    h, w = raw.shape[:2]
    K, dist, K_new = lens_model(row, w, h)
    return prepare_frame(raw, K, dist, K_new, (1, 99), "percentile")


def spectrum_stats(img: np.ndarray) -> dict:
    x = img.astype(np.float64)
    x = (x - x.mean()) * np.outer(np.hanning(x.shape[0]), np.hanning(x.shape[1]))
    P = np.abs(np.fft.fftshift(np.fft.fft2(x))) ** 2
    fy = np.fft.fftshift(np.fft.fftfreq(x.shape[0]))
    fx = np.fft.fftshift(np.fft.fftfreq(x.shape[1]))
    f = np.hypot(*np.meshgrid(fx, fy))
    tot = P[(f >= OCTAVES[0][0]) & (f <= 0.5)].sum()
    out = {f"spec_oct{i}": float(P[(f >= a) & (f < b)].sum() / max(tot, 1e-12)) for i, (a, b) in enumerate(OCTAVES)}
    edges = np.geomspace(1 / 64, 1 / 4, 13)
    fc, pm = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (f >= a) & (f < b)
        if m.any():
            fc.append(math.sqrt(a * b))
            pm.append(P[m].mean())
    out["spec_slope"] = float(np.polyfit(np.log(fc), np.log(np.maximum(pm, 1e-12)), 1)[0])
    return out


def polarity_r(raw: np.ndarray, pan: np.ndarray, valid: np.ndarray) -> float:
    v = cv2.resize(valid.astype(np.float32), LOWRES, interpolation=cv2.INTER_AREA)
    a = cv2.resize(raw.astype(np.float32) * valid, LOWRES, interpolation=cv2.INTER_AREA) / np.maximum(v, 1e-6)
    b = cv2.resize(pan.astype(np.float32) * valid, LOWRES, interpolation=cv2.INTER_AREA) / np.maximum(v, 1e-6)
    m = v > 0.9
    if m.sum() < 50 or a[m].std() == 0 or b[m].std() == 0:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def frame_stats(img8: np.ndarray) -> tuple[dict, np.ndarray, np.ndarray]:
    gx = cv2.Sobel(img8.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img8.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    g = np.hypot(gx, gy)[2:-2, 2:-2]
    s = {"int_mean": float(img8.mean()), "int_std": float(img8.std()), "grad_p50": float(np.median(g)), "grad_p90": float(np.percentile(g, 90))}
    s.update(spectrum_stats(img8))
    return s, np.histogram(img8, HIST_BINS)[0], np.histogram(np.clip(g, 0, 399.9), GRAD_BINS)[0]


# ---------------------------------------------------------------- sources

def real_frames(limit_per_set: int = 0):
    """Real DEV frames of both sets: (row dict, set, raw path)."""
    from geoloc.synth import heldout
    f = heldout.frames(REPO)
    f = f[f.split == "dev"]
    for s, g in f.groupby("set"):
        g = g.sort_values("filename")
        if limit_per_set:
            g = g.iloc[np.linspace(0, len(g) - 1, limit_per_set).astype(int)]
        for r in g.to_dict("records"):
            yield r, s, REPO / r["images"] / r["filename"]


def real_pan(ctx, r: dict):
    """The PAN map rendered at a real frame's metadata pose (distorted camera of the row, render resolution = frame)."""
    from geoloc.geometry.convergence import grid_convergence_deg
    from geoloc.geometry.crs import latlon_to_utm
    from geoloc.synth import render as RD
    cam = RD.Camera.from_row(r)
    e, n, _ = latlon_to_utm(np.array([r["lat_gtruth"]]), np.array([r["lon_gtruth"]]), epsg=ctx.cfg.epsg)
    G = (float(e[0]), float(n[0]))
    zg = float(ctx.dem.height(np.array([G[0]]), np.array([G[1]]))[0])
    h = float(r["alt"]) + float(r.get("alt_takeoff_pt_dem", 0.0) or 0.0) - zg
    gamma = float(grid_convergence_deg(r["lat_gtruth"], r["lon_gtruth"], ctx.cfg.epsg))
    R = RD.cam_to_world(float(r["yaw"]), float(wrap180(r["pitch"])), float(wrap180(r["roll"])), gamma)
    C = RD.place_camera(cam, R, G, max(h, 10.0), ctx.dem)
    img, valid, _, _ = RD.render(cam, R, C, ctx.dem, ctx.gray, 1, ctx.native_gsd)
    return img, valid, h


def synthetic(shard_dirs):
    from geoloc.synth.engine import read_shard
    for d in shard_dirs:
        for p in sorted(Path(d).glob("*.tar")):
            yield from read_shard(p)


# ---------------------------------------------------------------- main

def collect(a):
    from geoloc.synth.engine import Context, EngineConfig
    rows, hists, grads, thumbs = [], {}, {}, {}

    def add(key, img8, raw, pan, valid, meta):
        s, hi, gr = frame_stats(img8)
        s.update(meta)
        s["polarity_r"] = polarity_r(raw, pan, valid)
        rows.append(s)
        k = (s["set"], s["band"], s["source"])
        hists[k] = hists.get(k, 0) + hi
        grads[k] = grads.get(k, 0) + gr
        thumbs[key] = img8

    syn_sets = set()
    for smp in synthetic(a.shards):
        m = smp["meta"]
        set_ = m["map"]
        syn_sets.add(set_)
        row = cam_row(m["camera"]["K"], m["camera"]["dist"])
        p = m["pose"]
        add(("syn", m["key"]), prepared(smp["thermal"], row), smp["thermal"], smp["pan"], smp["pan"] > 0,
            {"set": set_, "band": band_of(p["h_agl"], BANDS[set_]), "source": f"syn-{m['style']['condition']}", "key": m["key"],
             "alt": p["h_agl"], "tilt": float(tilt_deg(p["pitch"], p["roll"])), "inverted_true": bool(m["sensor"]["inverted"])})
    ctxs = {}
    for r, set_, path in real_frames(a.limit_real):
        if set_ not in syn_sets and not a.all_real:
            continue
        if set_ not in ctxs:
            ctxs[set_] = Context(EngineConfig.load(REPO / "configs/synth/engine.yaml", set_, generator="none"))
        raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        try:
            pan, valid, h = real_pan(ctxs[set_], r)
        except ValueError:
            pan, valid, h = np.zeros(raw.shape, np.uint8), np.zeros(raw.shape, bool), float("nan")
        add(("real", r["filename"]), prepared(raw, r), raw, pan, valid,
            {"set": set_, "band": band_of(float(r["alt"]), BANDS[set_]), "source": "real-dev", "key": r["filename"],
             "alt": float(r["alt"]), "tilt": float(tilt_deg(wrap180(r["pitch"]), wrap180(r["roll"]))), "inverted_true": None,
             "pan_valid": float(valid.mean()), "h_agl_render": h})
    return pd.DataFrame(rows), hists, grads, thumbs


def w1(h_a, h_b, centres) -> float:
    if np.sum(h_a) == 0 or np.sum(h_b) == 0:
        return float("nan")
    ca, cb = np.cumsum(h_a) / np.sum(h_a), np.cumsum(h_b) / np.sum(h_b)
    return float(np.sum(np.abs(ca - cb)[:-1] * np.diff(centres)))


def hist_q(h, centres, q) -> float:
    c = np.cumsum(h) / max(np.sum(h), 1)
    return float(centres[min(np.searchsorted(c, q), len(centres) - 1)])


def table(df, hists, grads) -> pd.DataFrame:
    ic, gc = HIST_BINS[:-1] + 0.5, (GRAD_BINS[:-1] + GRAD_BINS[1:]) / 2
    out = []
    for (s, b, src), g in df.groupby(["set", "band", "source"]):
        k, kr = (s, b, src), (s, b, "real-dev")
        r = g.polarity_r.dropna()
        strong = r[r.abs() >= 0.2]
        row = {"set": s, "band": b, "source": src, "n": len(g),
               "int_p10": hist_q(hists[k], ic, 0.1), "int_p50": hist_q(hists[k], ic, 0.5), "int_p90": hist_q(hists[k], ic, 0.9),
               "int_W1_vs_real": w1(hists[k], hists.get(kr, 0), ic) if src != "real-dev" else float("nan"),
               "grad_p50_med": float(g.grad_p50.median()), "grad_p90_med": float(g.grad_p90.median()),
               "grad_W1_vs_real": w1(grads[k], grads.get(kr, 0), gc) if src != "real-dev" else float("nan"),
               **{f"oct{i}": float(g[f"spec_oct{i}"].mean()) for i in range(len(OCTAVES))},
               "spec_slope_med": float(g.spec_slope.median()),
               "pol_n": len(r), "pol_r_med": float(r.median()) if len(r) else float("nan"),
               "inverted_look": float((r < 0).mean()) if len(r) else float("nan"),
               "pol_n_strong": len(strong), "inverted_look_strong": float((strong < 0).mean()) if len(strong) else float("nan"),
               "inverted_true": float(g.inverted_true.astype(float).mean()) if src != "real-dev" else float("nan")}
        out.append(row)
    out = pd.DataFrame(out)
    out["_lo"] = out.band.str.extract(r"^(\d+)", expand=False).astype(float)
    return out.sort_values(["set", "_lo", "source"]).drop(columns="_lo").reset_index(drop=True)


def montage(df, thumbs, style: str, path: Path) -> int:
    """8 pairs (real dev | synthetic of `style`) at matched log-altitude and tilt, same set; 4 x 4 tiles."""
    real = df[df.source == "real-dev"]
    syn = df[df.source == f"syn-{style}"]
    if real.empty or syn.empty:
        return 0
    pairs, used = [], set()
    pick = real.sort_values("alt").iloc[np.linspace(0, len(real) - 1, min(8, len(real))).astype(int)]
    for _, r in pick.iterrows():
        c = syn[(syn.set == r.set) & ~syn.key.isin(used)]
        if c.empty:
            continue
        d = np.hypot(np.log(c.alt / r.alt) / 0.2, (c.tilt - r.tilt) / 5.0)
        s = c.iloc[int(np.argmin(d.to_numpy()))]
        used.add(s.key)
        pairs.append((r, s))
    tiles = []
    for r, s in pairs:
        for x, lab in ((r, "real"), (s, style)):
            t = cv2.cvtColor(thumbs[("real" if lab == "real" else "syn", x.key)], cv2.COLOR_GRAY2BGR)
            cv2.putText(t, f"{lab} {x.set} {x.alt:.0f} m tilt {x.tilt:.0f}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
            tiles.append(t)
    while len(tiles) < 16:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.concatenate([np.concatenate(tiles[i * 4:(i + 1) * 4], axis=1) for i in range(4)], axis=0)
    cv2.imwrite(str(path), grid, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return len(pairs)


def md(t: pd.DataFrame) -> str:
    cols = ["set", "band", "source", "n", "int_p10", "int_p50", "int_p90", "int_W1_vs_real", "grad_p50_med", "grad_p90_med", "grad_W1_vs_real",
            *[f"oct{i}" for i in range(len(OCTAVES))], "spec_slope_med", "pol_n", "pol_r_med", "inverted_look", "pol_n_strong",
            "inverted_look_strong", "inverted_true"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in t[cols].iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, float):
                cells.append("–" if not math.isfinite(v) else (f"{100 * v:.1f} %" if c.startswith(("inverted", "oct")) else f"{v:.2f}"))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shards", nargs="+", required=True, help="folders of synthetic shards")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit-real", type=int, default=0, help="real dev frames per set (0 = all: 360 high, 377 d1)")
    ap.add_argument("--all-real", action="store_true", help="also sets with no synthetic sample")
    ap.add_argument("--doc", type=Path, help="replace the block between the synth-realism markers of this doc")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    df, hists, grads, thumbs = collect(a)
    df.to_parquet(a.out / "frames.parquet")
    t = table(df, hists, grads)
    t.to_parquet(a.out / "realism.parquet")
    n_m = {s: montage(df, thumbs, s, a.out / f"montage_{s}.jpg") for s in ("day", "night")}
    text = (f"Synthetic: {', '.join(str(s) for s in a.shards)}; real dev frames per set: {df[df.source == 'real-dev'].groupby('set').size().to_dict()}. "
            f"Spectrum octaves oct0..oct4 = 1/64-1/32 ... 1/4-1/2 cycles/px (share of power). Montages: {n_m} pairs "
            f"(`{a.out}/montage_day.jpg`, `montage_night.jpg`).\n\n" + md(t) + "\n")
    (a.out / "realism.md").write_text(text)
    print(text)
    if a.doc:
        d = a.doc.read_text()
        if MARK in d and MARK.replace("<!-- ", "<!-- /") in d:
            i, j = d.index(MARK) + len(MARK), d.index(MARK.replace("<!-- ", "<!-- /"))
            a.doc.write_text(d[:i] + "\n" + text + d[j:])


if __name__ == "__main__":
    main()
