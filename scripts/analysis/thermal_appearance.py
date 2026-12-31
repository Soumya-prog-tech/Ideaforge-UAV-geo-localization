#!/usr/bin/env python
"""Synthetic vs real thermal appearance by altitude band (CPU): the refiner's training frames (refine data v1, TEST split, clean subset:
ds3 = realism v1, ds4 = realism v2) against the 500 real ideaforge_high frames (all dev).

    PYTHONPATH=. python scripts/analysis/thermal_appearance.py [--n-syn 120] [--syn-max-alt 2100] \
        [--out /media/soumya/Windows-SSD/geoloc/refiner_runs/clean30/appearance]

Per frame, on two versions of the image:
  raw       the 16-bit counts as stored (distorted 320 x 256 frame)
  prepared  the refiner's input: geoloc.io.frame_prep.prepare_frame (undistort to K_new, min-max, CLAHE of configs/serve/r3.yaml), / 255.
            Real frames with the run's camera (cam_fx, cam_fy x serve.camera_f_scale 0.985, as refine_real_eval); synthetic with the
            example's own camera (refine data json: camera.json, no scale), exactly as PriorViewDataset (augmentation off).
Statistics:
  contrast    p95 - p5 of the raw counts (counts); also the prepared frame's p95 - p5 (grey / 255)
  sharpness   at the band's COMMON GSD (the coarsest nadir GSD of the band: band top / f; 2000+ uses --syn-max-alt): the frame area-resampled
              from its nadir GSD (alt / f) to the common GSD, intensities divided by the frame's own p5-p95 range (raw) or as they are
              (prepared); mean squared Sobel gradient (gradient energy) and the variance of the 3 x 3 Laplacian
  noise       Immerkaer's estimate (1996, the 3 x 3 second-difference mask; texture raises it: an upper bound) at the native resolution:
              raw counts, raw / (p95 - p5) (relative), prepared grey / 255
  histogram   of the raw counts scaled to the frame's p5 = 0, p95 = 1: skewness, excess kurtosis, median position (p50 - p5) / (p95 - p5),
              tail mass (fraction of pixels below p5 - 0.25 or above p95 + 0.25 range)
Reported as the median (and p25 - p75) over frames per band and set. Synthetic in 2000+: only alt <= --syn-max-alt (the real maximum
is 2017 m; the synthetic sets go to 3000 m), a second row 2000-3000 shows all of them.
Also: the realism style fields of the source metadata (ds3, ds4: style_L / a / h / sd / noise / blur / lam, every sample) per band and their
Spearman correlation with the altitude; and contact sheets (4 real + 2 v1 + 2 v2 per band, prepared frames at the band's common GSD,
centre crops of equal size, the synthetic picked at the nearest altitude to each real one) - contact_sheet.png.
Writes stats_frames.csv, table.csv, style.csv, contact_sheet.png, report.md in --out.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

DATA_ROOT = Path("/home/soumya/INTER_IIT/interiit15.0")
REFINE = Path("/media/soumya/Windows-SSD/geoloc/refine_data/v1")
AUDIT = Path("/media/soumya/Windows-SSD/geoloc/pixloc_audit/dl")
BANDS = ((100, 600), (600, 1200), (1200, 2000), (2000, 3100))
F_NADIR = (202.405457 + 202.302597) / 2
F_SCALE = 0.985
STYLE = ("style_L", "style_a", "style_h", "style_sd", "style_noise", "style_blur", "style_lam")


def band_name(alt: float) -> str:
    for lo, hi in BANDS:
        if lo <= alt < hi:
            return f"{lo}-{hi if hi < 3000 else ''}".rstrip("-") + ("+" if hi >= 3000 else "")
    return "out"


def common_gsd(band: str, syn_max_alt: float) -> float:
    top = {"100-600": 600.0, "600-1200": 1200.0, "1200-2000": 2000.0, "2000+": syn_max_alt}[band]
    return top / F_NADIR


def served() -> dict:
    from geoloc.refine.dataset import served_settings
    return served_settings("configs/serve/r3.yaml")


def immerkaer(img: np.ndarray) -> float:
    M = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float64)
    c = cv2.filter2D(img.astype(np.float64), -1, M, borderType=cv2.BORDER_REFLECT)[1:-1, 1:-1]
    h, w = img.shape
    return float(np.sqrt(np.pi / 2) * np.abs(c).sum() / (6.0 * (w - 2) * (h - 2)))


def resample(img: np.ndarray, gsd: float, target: float) -> np.ndarray:
    s = gsd / target
    if abs(s - 1) < 1e-3:
        return img
    h, w = img.shape
    return cv2.resize(img, (max(8, int(round(w * s))), max(8, int(round(h * s)))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)


def sharp(img: np.ndarray) -> tuple[float, float]:
    gx, gy = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3), cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
    return float(np.mean(gx[1:-1, 1:-1] ** 2 + gy[1:-1, 1:-1] ** 2)), float(cv2.Laplacian(img.astype(np.float64), cv2.CV_64F, ksize=1)[1:-1, 1:-1].var())


def stats(raw: np.ndarray, prep: np.ndarray, alt: float, g_common: float) -> dict:
    raw = raw.astype(np.float64)
    p5, p50, p95 = np.percentile(raw, [5, 50, 95])
    rng = max(p95 - p5, 1e-6)
    z = (raw - p5) / rng
    mu, sd = z.mean(), z.std()
    gsd = alt / F_NADIR
    rs, ps = resample(z.astype(np.float32), gsd, g_common), resample(prep.astype(np.float32), gsd, g_common)
    ge_r, lv_r = sharp(rs)
    ge_p, lv_p = sharp(ps)
    q5, q95 = np.percentile(prep, [5, 95])
    nr = immerkaer(raw)
    return {"contrast_counts": p95 - p5, "contrast_prep": float(q95 - q5), "grad_energy_raw": ge_r, "lap_var_raw": lv_r,
            "grad_energy_prep": ge_p, "lap_var_prep": lv_p, "noise_counts": nr, "noise_rel": nr / rng, "noise_prep": immerkaer(prep),
            "skew": float(((z - mu) ** 3).mean() / sd ** 3), "kurt": float(((z - mu) ** 4).mean() / sd ** 4 - 3),
            "median_pos": (p50 - p5) / rng, "tail_mass": float(((z < -0.25) | (z > 1.25)).mean()), "mean_counts": float(raw.mean()),
            "nadir_gsd_m": gsd, "common_gsd_m": g_common, "resampled_w": rs.shape[1]}


# ---------------------------------------------------------------- the two sets

def real_frames(sv: dict):
    from geoloc.io.frame_prep import prepare_frame
    from geoloc.serve import row as R
    meta = pd.read_csv(DATA_ROOT / "data/high_altitude_kit/metadata.csv", dtype={"filename": str})
    for r in meta.to_dict("records"):
        raw = cv2.imread(str(DATA_ROOT / "data/high_altitude_kit/images" / r["filename"]), cv2.IMREAD_UNCHANGED)
        rr = R.scale_focal(R.parse_row({k: ("" if isinstance(v, float) and np.isnan(v) else v) for k, v in r.items()}), F_SCALE)
        h, w = raw.shape
        K, dist, K_new = R.lens_model(rr, w, h)
        prep = prepare_frame(raw.astype(np.float32), K, dist, K_new, sv["pct"], "clahe", sv["clahe"]).astype(np.float32) / 255.0
        yield {"set": "real", "key": r["filename"], "alt": float(r["alt"])}, raw, prep


def syn_examples(n: int, syn_max_alt: float, seed: int = 0) -> pd.DataFrame:
    e = pd.read_parquet(REFINE / "examples.parquet")
    e = e[(e.split == "test") & e.in_clean].copy()
    e["bandn"] = e.alt_m.map(band_name)
    out = []
    for (_, b), g in e.groupby(["dataset", "bandn"]):
        out.append(g.sample(n=min(n, len(g)), random_state=seed))
        if b == "2000+":                                    # plus a matched-altitude sample for the main table
            gm = g[g.alt_m <= syn_max_alt]
            out.append(gm.sample(n=min(n, len(gm)), random_state=seed + 1))
    return pd.concat(out).drop_duplicates("key")


def syn_frames(ex: pd.DataFrame, sv: dict):
    from geoloc.io.frame_prep import prepare_frame
    idx = pd.read_parquet(REFINE / "index.parquet").set_index(["key", "part"])

    def read(key, part):
        r = idx.loc[(key, part)]
        with open(REFINE / "shards" / r["shard"], "rb") as f:
            f.seek(int(r["offset"]))
            return f.read(int(r["size"]))
    for x in ex.itertuples():
        rec = json.loads(read(x.key, "json"))
        cam = rec["camera"]
        raw = cv2.imdecode(np.frombuffer(read(x.key, "thermal.png"), np.uint8), cv2.IMREAD_UNCHANGED)
        prep = prepare_frame(raw.astype(np.float32), np.array(cam["K"]), np.array(cam["dist"]), np.array(cam["K_new"]), sv["pct"], "clahe",
                             sv["clahe"]).astype(np.float32) / 255.0
        yield {"set": f"syn_v{1 if x.dataset == 3 else 2}", "key": x.key, "alt": float(x.alt_m), "patch_gsd_m": float(x.gsd_m),
               "f_K_new": float(cam["K_new"][0][0])}, raw, prep


# ---------------------------------------------------------------- tables

METRICS = ("contrast_counts", "contrast_prep", "grad_energy_raw", "lap_var_raw", "grad_energy_prep", "lap_var_prep", "noise_counts",
           "noise_rel", "noise_prep", "skew", "kurt", "median_pos", "tail_mass", "mean_counts")


def table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (band, st), g in df.groupby(["band_row", "set"]):
        r = {"band": band, "set": st, "n": len(g), "alt_p50": float(g.alt.median())}
        for m in METRICS:
            q = g[m].quantile([0.25, 0.5, 0.75]).to_numpy()
            r.update({f"{m}_p50": q[1], f"{m}_p25": q[0], f"{m}_p75": q[2]})
        rows.append(r)
    order = {"100-600": 0, "600-1200": 1, "1200-2000": 2, "2000+": 3, "2000-3000 (syn all)": 4}
    so = {"real": 0, "syn_v1": 1, "syn_v2": 2}
    t = pd.DataFrame(rows)
    return t.sort_values(["band", "set"], key=lambda c: c.map(order) if c.name == "band" else c.map(so)).reset_index(drop=True)


def style_table() -> pd.DataFrame:
    from scipy.stats import spearmanr
    rows = []
    for n in (3, 4):
        m = pd.read_csv(AUDIT / f"ds{n}" / "metadata.csv")
        m["band"] = m.alt_m.map(band_name)
        for f in STYLE:
            if f not in m:
                continue
            r = {"set": f"syn_v{1 if n == 3 else 2}", "field": f, "spearman_alt": float(spearmanr(m.alt_m, m[f]).correlation)}
            for b, g in m.groupby("band"):
                r[f"p50_{b}"] = float(g[f].median())
            rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- contact sheet

def contact_sheet(path: Path, picks: dict, g_of: dict, tile: int = 200) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    bands = [b for b in ("100-600", "600-1200", "1200-2000", "2000+") if b in picks]
    fig, axs = plt.subplots(len(bands), 8, figsize=(24, 3.3 * len(bands)))
    axs = np.atleast_2d(axs)
    for i, b in enumerate(bands):
        ims = [resample(p, a / F_NADIR, g_of[b]) for _, _, a, p in picks[b]]
        hh, ww = min(x.shape[0] for x in ims), min(x.shape[1] for x in ims)
        for j, ((st, key, a, _), im) in enumerate(zip(picks[b], ims)):
            y0, x0 = (im.shape[0] - hh) // 2, (im.shape[1] - ww) // 2
            c = im[y0:y0 + hh, x0:x0 + ww]
            axs[i, j].imshow(c, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            axs[i, j].set_title(f"{st} {a:.0f} m ({a / F_NADIR:.2f} m/px)", fontsize=9)
            axs[i, j].axis("off")
        axs[i, 0].text(-0.08, 0.5, f"{b}\n{g_of[b]:.2f} m/px\n{ww} x {hh} px", transform=axs[i, 0].transAxes, ha="right", va="center", fontsize=10)
    fig.suptitle("Prepared frames (refiner input: undistort, min-max, CLAHE) at each band's common GSD, equal centre crops; "
                 "4 real | 2 synthetic v1 (ds3) | 2 synthetic v2 (ds4) at the nearest altitude", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=70)
    plt.close(fig)


def pick_contact(real: dict, syn: dict, df: pd.DataFrame) -> dict:
    """Per band: 4 real frames at the 12.5 / 37.5 / 62.5 / 87.5 % altitude quantiles; for the first two real ones the nearest-altitude v1,
    for the last two the nearest v2 (the 2000+ row uses the altitude-matched synthetic only)."""
    picks = {}
    for b in ("100-600", "600-1200", "1200-2000", "2000+"):
        r = df[(df.band_row == b) & (df.set == "real")].sort_values("alt")
        if len(r) < 4:
            continue
        sel = [r.iloc[int(q * (len(r) - 1))] for q in (0.125, 0.375, 0.625, 0.875)]
        row = [("real", x.key, x.alt, real[x.key]) for x in sel]
        for k, x in enumerate(sel):
            st = "syn_v1" if k < 2 else "syn_v2"
            s = df[(df.band_row == b) & (df.set == st)]
            if len(s):
                y = s.iloc[int(np.argmin(np.abs(s.alt.to_numpy() - x.alt)))]
                row.append((st, y.key, y.alt, syn[y.key]))
        picks[b] = row
    return picks


# ---------------------------------------------------------------- report

def fmt(t: pd.DataFrame, m: str, nd: int = 3) -> dict:
    return {(r.band, r.set): f"{r[m + '_p50']:.{nd}g} [{r[m + '_p25']:.{nd}g}, {r[m + '_p75']:.{nd}g}]" for _, r in t.iterrows()}


def report(t: pd.DataFrame, st: pd.DataFrame, g_of: dict, syn_max_alt: float) -> str:
    L = ["# Thermal appearance: real high frames vs refiner training frames (refine data v1 test, clean)", "",
         "Median [p25, p75] over frames. real = 500 ideaforge_high frames (all dev); syn_v1 = ds3 (realism v1, obscure 1.0), syn_v2 = ds4 "
         f"(realism v2, obscure 1.5), up to 120 test examples per band and set (seed 0); synthetic 2000+ = alt <= {syn_max_alt:.0f} m "
         "(real max 2017 m). Common GSD per band (sharpness): " + ", ".join(f"{b} {g:.2f} m" for b, g in g_of.items()) + ".", ""]
    metrics = [("contrast_counts", "contrast p5-p95, raw counts"), ("contrast_prep", "contrast p5-p95, prepared (0-1)"),
               ("grad_energy_raw", "gradient energy, raw / own range, common GSD"), ("lap_var_raw", "Laplacian var, raw / own range, common GSD"),
               ("grad_energy_prep", "gradient energy, prepared, common GSD"), ("lap_var_prep", "Laplacian var, prepared, common GSD"),
               ("noise_counts", "noise (Immerkaer), raw counts"), ("noise_rel", "noise / (p95 - p5), raw"), ("noise_prep", "noise, prepared (0-1)"),
               ("skew", "histogram skewness"), ("kurt", "histogram excess kurtosis"), ("median_pos", "median position in p5-p95"),
               ("tail_mass", "tail mass beyond p5/p95 +- 0.25 range")]
    bands = list(dict.fromkeys(t.band))
    sets = ("real", "syn_v1", "syn_v2")
    for b in bands:
        tb = t[t.band == b]
        ns = {r.set: f"{r.n} (alt p50 {r.alt_p50:.0f})" for _, r in tb.iterrows()}
        L += [f"## {b}", "", "| metric | " + " | ".join(f"{s} n {ns.get(s, 0)}" for s in sets) + " | v2 / real |", "|---|---|---|---|---|"]
        for m, name in metrics:
            f = fmt(tb, m)
            v = tb.set_index("set")[m + "_p50"]
            ratio = f"{v['syn_v2'] / v['real']:.2f}" if {"real", "syn_v2"} <= set(v.index) and v["real"] != 0 else ""
            L.append(f"| {name} | " + " | ".join(f.get((b, s), "") for s in sets) + f" | {ratio} |")
        L.append("")
    L += ["## Realism style fields of the source metadata (every sample; median per band, Spearman with altitude)", "",
          "| set | field | Spearman alt | " + " | ".join(c[4:] for c in st.columns if c.startswith("p50_")) + " |",
          "|---|---|---|" + "---|" * sum(c.startswith("p50_") for c in st.columns)]
    for _, r in st.iterrows():
        L.append(f"| {r.set} | {r.field} | {r.spearman_alt:+.3f} | " + " | ".join(f"{r[c]:.3g}" for c in st.columns if c.startswith("p50_")) + " |")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-syn", type=int, default=120)
    ap.add_argument("--syn-max-alt", type=float, default=2100.0)
    ap.add_argument("--out", type=Path, default=Path("/media/soumya/Windows-SSD/geoloc/refiner_runs/clean30/appearance"))
    a = ap.parse_args(argv)
    cv2.setNumThreads(1)
    a.out.mkdir(parents=True, exist_ok=True)
    sv = served()
    g_of = {b: common_gsd(b, a.syn_max_alt) for b in ("100-600", "600-1200", "1200-2000", "2000+")}
    recs, real, syn = [], {}, {}
    for meta, raw, prep in real_frames(sv):
        b = band_name(meta["alt"])
        recs.append({**meta, "band_row": b, **stats(raw, prep, meta["alt"], g_of[b])})
        real[meta["key"]] = prep
    ex = syn_examples(a.n_syn, a.syn_max_alt)
    for meta, raw, prep in syn_frames(ex, sv):
        b = band_name(meta["alt"])
        if b == "2000+":
            recs.append({**meta, "band_row": "2000-3000 (syn all)", **stats(raw, prep, meta["alt"], g_of[b])})
            if meta["alt"] > a.syn_max_alt:
                continue
        recs.append({**meta, "band_row": b, **stats(raw, prep, meta["alt"], g_of[b])})
        syn[meta["key"]] = prep
    df = pd.DataFrame(recs)
    df.to_csv(a.out / "stats_frames.csv", index=False)
    t = table(df)
    t.to_csv(a.out / "table.csv", index=False)
    st = style_table()
    st.to_csv(a.out / "style.csv", index=False)
    contact_sheet(a.out / "contact_sheet.png", pick_contact(real, syn, df), g_of)
    md = report(t, st, g_of, a.syn_max_alt)
    (a.out / "report.md").write_text(md)
    print(md)
    print(f"written: {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
