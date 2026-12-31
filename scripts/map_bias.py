"""Is the pipeline's answer systematically offset from the GPS truth on the OLD map (Pléiades, ideaforge_small_sat)?

    uv run python scripts/map_bias.py [--runs EXP-060+F4_fft_trt_nocroptta ...] [--out outputs/diagnostics/map_bias.md]

Reads existing benchmark run folders only (outputs/benchmark/<run>/ideaforge_dev/per_image.parquet; never a test set, no new
run). Per run and per source (the final answered position `answer_lat/lon`; the coarse top-1 peak `coarse_lat/lon`):

    dE = answer_E - truth_E, dN = answer_N - truth_N      metres, UTM 43N (EPSG:32643); truth = the scored truth columns
                                                          (lat/lon = the drone's gnss lat/lon, checked equal to the meta table)
    frames used: those within 2 sigma of the truth (the benchmark's err_sigma / coarse_err_sigma <= 2), so that wrong answers
                 do not dominate; the count is reported.
    mean / median of dE and dN with a 95 % bootstrap CI resampling sub_flight (10 000 resamples), and the std.
    The same by altitude band (alt_band) and by heading quadrant (phi1 mod 360 in 90-degree bins), the latter also in the
    camera frame (right, up): a map offset is the same in every band and heading, a camera / attitude bias is constant in
    the camera frame, i.e. it rotates with the heading on the ground.
    A figure: (dE, dN) scatter per run and source, the mean marked, a circle at the median sigma, and an arrow for the offset of the
    new Cartosat-3 scene B against the old map (-4.1, +2.6) for scale.

Writes outputs/diagnostics/map_bias.md and map_bias.png next to it.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from pyproj import Transformer

RUNS = ["EXP-060+F4_fft_trt_nocroptta", "EXP-060+F4_fft_trt_nocroptta_att_R3", "EXP-060+F4_fft_trt_nocroptta_S1coral"]
SOURCES = {"answer": ("answer_lat", "answer_lon", "err_sigma"), "coarse top-1": ("coarse_lat", "coarse_lon", "coarse_err_sigma")}
META = Path("data/processed/ideaforge_meta.parquet")
BENCH = Path("outputs/benchmark")
B_VS_OLD = (-4.1, 2.6)                      # scene B minus the old map (outputs/diagnostics/reference2_maps.md), E / N metres
CRS = "EPSG:32643"
K_SIGMA = 2.0
N_BOOT = 10_000
LOW_BANDS = ["<=125", "125-150"]


def load_run(run: str, bench=BENCH, meta=META) -> pd.DataFrame:
    """One row per frame: name, sigma_m, alt_band, sub_flight, phi1, truth E/N and, per source, the signed errors dE, dN and err in sigma.
    The truth is meta.gnss_lat/lon; the run's own lat/lon columns must equal it."""
    p = pd.read_parquet(Path(bench) / run / "ideaforge_dev" / "per_image.parquet")
    m = pd.read_parquet(meta).set_index("filename")
    g = m.loc[p.name]
    assert (p.lat.to_numpy() == g.gnss_lat.to_numpy()).all() and (p.lon.to_numpy() == g.gnss_lon.to_numpy()).all(), \
        f"{run}: the run's truth columns differ from the meta table's gnss lat/lon"
    assert (g.split.to_numpy() == "dev").all(), f"{run}: not a dev-only run"
    to = Transformer.from_crs("EPSG:4326", CRS, always_xy=True)
    te, tn = to.transform(g.gnss_lon.to_numpy(), g.gnss_lat.to_numpy())
    out = pd.DataFrame({"name": p.name.to_numpy(), "sigma_m": p.sigma_m.to_numpy(), "alt_band": p.alt_band.to_numpy(),
                        "sub_flight": p.sub_flight.to_numpy(), "phi1": g.phi1.to_numpy()})
    for key, (la, lo, es) in SOURCES.items():
        e, n = to.transform(p[lo].to_numpy(), p[la].to_numpy())
        out[f"{key}|dE"], out[f"{key}|dN"] = e - te, n - tn
        out[f"{key}|sig"] = p[es].to_numpy()
    return out


def selected(df: pd.DataFrame, source: str, k: float = K_SIGMA) -> pd.DataFrame:
    """The frames whose position of `source` is within k sigma of the truth, with columns dE, dN, sigma_m, alt_band, sub_flight, phi1."""
    d = df[df[f"{source}|sig"] <= k]
    return pd.DataFrame({"dE": d[f"{source}|dE"], "dN": d[f"{source}|dN"], "sigma_m": d.sigma_m, "alt_band": d.alt_band,
                         "sub_flight": d.sub_flight, "phi1": d.phi1})


def heading_quadrant(phi1) -> pd.Series:
    """phi1 (0 = north, clockwise; the direction of the image top) mod 360 in 90-degree bins: '0-90' = top towards north-east, ..."""
    q = (np.asarray(phi1, float) % 360 // 90).astype(int)
    return pd.Series(np.array(["0-90", "90-180", "180-270", "270-360"])[q])


def to_camera(dE, dN, phi1):
    """Ground offset (E, N) -> (right, up) of an image whose top points to heading phi1 (clockwise from north):
    right = (cos a, -sin a), up = (sin a, cos a), the convention of geoloc.viz.priors.footprint_corners."""
    a = np.radians(np.asarray(phi1, float))
    dE, dN = np.asarray(dE, float), np.asarray(dN, float)
    return dE * np.cos(a) - dN * np.sin(a), dE * np.sin(a) + dN * np.cos(a)


def boot_ci(values: np.ndarray, groups: np.ndarray, stat=np.mean, n_boot: int = N_BOOT, seed: int = 0) -> tuple[float, float]:
    """95 % CI of stat(values) resampling whole groups (sub_flights) with replacement."""
    keys, inv = np.unique(groups, return_inverse=True)
    idx = [np.flatnonzero(inv == i) for i in range(len(keys))]
    rng = np.random.default_rng(seed)
    out = np.array([stat(values[np.concatenate([idx[k] for k in rng.integers(0, len(keys), len(keys))])]) for _ in range(n_boot)])
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def pooled_row(s: pd.DataFrame, n_boot: int = N_BOOT) -> dict:
    row = {"n": len(s)}
    for c in ("dE", "dN"):
        v, g = s[c].to_numpy(), s.sub_flight.to_numpy()
        for stat, name in ((np.mean, "mean"), (np.median, "median")):
            lo, hi = boot_ci(v, g, stat, n_boot)
            row[f"{name} {c}"], row[f"{name} {c} CI"] = float(stat(v)), f"[{lo:+.2f}, {hi:+.2f}]"
        row[f"std {c}"] = float(v.std(ddof=1))
    return row


def split_table(s: pd.DataFrame, by: pd.Series, order: list) -> pd.DataFrame:
    """n, mean and median dE / dN, std, and the mean in the camera frame (right, up) per group of `by`."""
    right, up = to_camera(s.dE, s.dN, s.phi1)
    d = s.assign(by=by.to_numpy(), right=right, up=up)
    rows = {}
    for k in order:
        g = d[d.by == k]
        if len(g):
            rows[k] = {"n": len(g), "mean dE": g.dE.mean(), "mean dN": g.dN.mean(), "median dE": g.dE.median(), "median dN": g.dN.median(),
                       "std dE": g.dE.std(ddof=1) if len(g) > 1 else np.nan, "std dN": g.dN.std(ddof=1) if len(g) > 1 else np.nan,
                       "mean right": g.right.mean(), "mean up": g.up.mean()}
    return pd.DataFrame(rows).T


def md_table(df: pd.DataFrame, fmt="{:+.2f}", int_cols=("n",)) -> str:
    cols = [df.index.name or ""] + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for i, r in df.astype(object).iterrows():
        cells = [str(int(v)) if c in int_cols else (fmt.format(v) if isinstance(v, (float, np.floating)) else str(v)) for c, v in r.items()]
        lines.append("| " + " | ".join([str(i)] + cells) + " |")
    return "\n".join(lines)


def make_figure(sel: dict, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    runs = list(next(iter(sel.values())))
    fig, axes = plt.subplots(len(sel), len(runs), figsize=(4.2 * len(runs), 4.2 * len(sel)), squeeze=False, sharex=True, sharey=True)
    for r, (source, per_run) in enumerate(sel.items()):
        for c, run in enumerate(runs):
            ax, s = axes[r, c], per_run[run]
            ax.scatter(s.dE, s.dN, s=6, c="tab:blue", alpha=0.5, linewidths=0)
            ax.add_patch(plt.Circle((0, 0), float(s.sigma_m.median()), fill=False, ec="0.4", ls="--", lw=1))
            ax.plot(s.dE.mean(), s.dN.mean(), "r+", ms=14, mew=2, label=f"mean ({s.dE.mean():+.1f}, {s.dN.mean():+.1f})")
            ax.plot(s.dE.median(), s.dN.median(), "kx", ms=9, mew=1.5, label=f"median ({s.dE.median():+.1f}, {s.dN.median():+.1f})")
            ax.annotate("", xy=B_VS_OLD, xytext=(0, 0), arrowprops=dict(arrowstyle="->", color="tab:orange", lw=2))
            ax.axhline(0, color="0.8", lw=0.6)
            ax.axvline(0, color="0.8", lw=0.6)
            ax.set_aspect("equal")
            ax.set_title(f"{run.replace('EXP-060+F4_fft_trt_nocroptta', '…')} · {source} (n={len(s)})", fontsize=8)
            ax.legend(loc="lower right", fontsize=7)
            if c == 0:
                ax.set_ylabel("dN = answer − truth (m)")
            if r == len(sel) - 1:
                ax.set_xlabel("dE (m)")
    lim = 2.1 * max(float(s.sigma_m.median()) for per_run in sel.values() for s in per_run.values())
    axes[0, 0].set_xlim(-lim, lim)
    axes[0, 0].set_ylim(-lim, lim)
    fig.suptitle("Signed error vs GPS truth, frames within 2σ (dashed = median σ, orange arrow = scene B minus old map: −4.1 E, +2.6 N)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=RUNS)
    ap.add_argument("--out", default="outputs/diagnostics/map_bias.md")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    a = ap.parse_args()
    runs = {r: load_run(r) for r in a.runs}
    sel = {src: {r: selected(df, src) for r, df in runs.items()} for src in SOURCES}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    make_figure(sel, out.with_suffix(".png"))
    L = ["# Map bias on the old map (Pléiades): signed error against the GPS truth", "",
         "Existing runs on `ideaforge_dev` (377 frames; no test frame, no new run). dE = answer_E − truth_E, dN = answer_N − truth_N in metres (UTM 43N, "
         f"recomputed from lat/lon, within 0.5 m of the benchmark's err_m). Frames within {K_SIGMA:g}σ of the truth only (σ = the benchmark's sigma_m, "
         f"median {next(iter(runs.values())).sigma_m.median():.1f} m). CIs: 95 %, {a.n_boot} bootstrap resamples of sub_flight (25 blocks of 250 m). "
         "Scene B minus old map (reference-2): −4.1 E, +2.6 N.", "", "![bias](map_bias.png)", ""]
    for src, per_run in sel.items():
        L += [f"## {src}: pooled", ""]
        tab = pd.DataFrame({r: pooled_row(s, a.n_boot) for r, s in per_run.items()}).T
        tab.index = [r.replace("EXP-060+F4_fft_trt_nocroptta", "…") for r in tab.index]
        tab.insert(1, "of", len(next(iter(runs.values()))))
        L += [md_table(tab, "{:+.2f}", int_cols=("n", "of")), ""]
    low = {r: s[s.alt_band.isin(LOW_BANDS)] for r, s in sel["answer"].items()}
    tab = pd.DataFrame({r.replace("EXP-060+F4_fft_trt_nocroptta", "…"): pooled_row(s, a.n_boot) for r, s in low.items()}).T
    L += [f"## answer: pooled, altitude <= 150 m only (bands {', '.join(LOW_BANDS)}: least sensitive to a tilt / attitude error, whose ground effect grows with height)", "",
          md_table(tab, "{:+.2f}"), ""]
    for src, per_run in sel.items():
        for r, s in per_run.items():
            short = r.replace("EXP-060+F4_fft_trt_nocroptta", "…")
            bands = sorted(s.alt_band.unique(), key=lambda b: float(str(b).split("-")[0].strip("<>= ").split()[0]) if str(b)[0].isdigit() else -1)
            L += [f"## {src} · {short}: by altitude band", "", md_table(split_table(s, s.alt_band, bands)), "",
                  f"## {src} · {short}: by heading quadrant (phi1 mod 360; 'right/up' = the same mean in the camera frame)", "",
                  md_table(split_table(s, heading_quadrant(s.phi1), ["0-90", "90-180", "180-270", "270-360"])), ""]
    out.write_text("\n".join(L))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
