"""Part 2 of docs/analysis/geometry_selftest.md: the PnP error of synthetic frame sets beside the real one. Read-only.

    PYTHONPATH= .venv/bin/python scripts/analysis/geometry_synthetic.py --run real=d975c3 --run pokhran3=<id> --run mumbai_z19=<id> \
        [--doc docs/analysis/geometry_selftest.md] [--section part2] [--min-heading-alt 600]

Frames of a run (as docs/analysis/heading_tilt.md 2c): a position (has_position), PnP ok (sig_v_pnp_ok = 1, finite PnP e / n), final error <= 8 sigma.
The answer gate does not enter this selection. Error = PnP camera position - truth (UTM of the map, east / north, metres); anchor error = the
anchor answer (sig_v_anchor_e / n) - truth. u = unit vector nadir -> image-centre ground point from the metadata yaw / pitch / roll (official
attitude model, grid convergence at the truth), D = h tan(tilt) = |optical_axis_ground_offset| (h = alt). k: fit error·u = a + k·D (all frames)
and the median of (error·u) / D over frames with D >= 10 m. Within 1 sigma: bench's (answered and <= 1 sigma, of all frames; shipped gate) and
the gate-free one (a position <= 1 sigma, of all frames). Heading table: frames at alt >= --min-heading-alt, by the metadata yaw in 45 deg
sectors; the PnP error also in the camera's image axes (right / down, horizontal parts of the camera x / y axes of the metadata attitude),
in metres and in nadir pixels (metres * f / h): a principal-point offset of the solve shows as a constant image-axis error in pixels.
Every number carries its n; a cell with n < 10 is marked with a dagger.
"""

import argparse
import logging
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.getLogger("streamlit").setLevel(logging.ERROR)                         # bench.ui.data caches without a streamlit runtime
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench.analysis import altitude as AL  # noqa: E402
from bench.analysis import positions as PO  # noqa: E402
from bench.ui import data as D  # noqa: E402
from geoloc.geometry.attitude import optical_axis_ground_offset, rotation_world_to_camera_official  # noqa: E402
from geoloc.geometry.convergence import grid_convergence_deg  # noqa: E402
from geometry_selftest import md, ols, put_section  # noqa: E402

MIN_N = 10
MIN_D_M = 10.0
TILT_EDGES = [0, 5, 10, 15, 20, 90]
TILT_LABELS = ["0–5", "5–10", "10–15", "15–20", "20+"]


def nm(n) -> str:
    return f"{int(n)}†" if n < MIN_N else str(int(n))


def f(x, d=3, sign=True) -> str:
    return "—" if x is None or not np.isfinite(x) else (f"{x:+.{d}f}" if sign else f"{x:.{d}f}")


def load(label: str, ref: str) -> dict:
    rows = D.load_rows()
    row = D.resolve(ref, rows)
    if row is None:
        raise SystemExit(f"{ref!r}: {D.resolve_error(ref, rows)}")
    run = D.load_run(row["run_id"])
    df, ds = run["df"].copy(), D.load_dataset(row["dataset"])
    meta = D.metadata_rows(row["dataset"])
    epsg = PO.map_epsg(ds, df)
    u = PO.utm_positions(df, epsg)
    df["te"], df["tn"] = u.te.to_numpy(), u.tn.to_numpy()
    gamma = grid_convergence_deg(df.lat_true.to_numpy(float), df.lon_true.to_numpy(float), epsg)
    ux, uy, Dm, ax, yaw, fpx = [], [], [], [], [], []
    for fn, h, g in zip(df.filename, df.alt, gamma):
        m = meta[fn]
        yaw.append(float(m["yaw"]) % 360.0)
        fpx.append((float(m["cam_fx"]) + float(m["cam_fy"])) / 2)
        try:
            Rw = rotation_world_to_camera_official(float(m["yaw"]), float(m["pitch"]), float(m["roll"]), None, float(g))
            o = optical_axis_ground_offset(Rw, float(h))
            d = float(np.hypot(*o))
            ux.append(o[0] / d if d > 1e-9 else np.nan)
            uy.append(o[1] / d if d > 1e-9 else np.nan)
            Dm.append(d)
            ax.append(np.r_[Rw[0, :2] / np.hypot(*Rw[0, :2]), Rw[1, :2] / np.hypot(*Rw[1, :2])])    # image right, image down (E, N)
        except ValueError:
            ux.append(np.nan); uy.append(np.nan); Dm.append(np.nan); ax.append(np.full(4, np.nan))
    df["ux"], df["uy"], df["D"], df["yaw_meta"], df["f_px"] = ux, uy, Dm, yaw, fpx
    ax = np.array(ax)
    df["rx"], df["ry"], df["dx"], df["dy"] = ax.T
    df["tilt"] = np.degrees(np.arctan2(df.D, df.alt))
    df["tilt_bin"] = pd.cut(df.tilt, TILT_EDGES, labels=TILT_LABELS, right=False).astype(str)
    df["alt_bin"] = np.asarray(AL.fine_bin_of(df.alt)).astype(str)
    for w, (ce, cn) in (("p", ("sig_v_pnp_e", "sig_v_pnp_n")), ("a", ("sig_v_anchor_e", "sig_v_anchor_n"))):
        df[f"ex_{w}"], df[f"en_{w}"] = df[ce] - df.te, df[cn] - df.tn
        df[f"eu_{w}"] = df[f"ex_{w}"] * df.ux + df[f"en_{w}"] * df.uy
        df[f"er_{w}"] = df[f"ex_{w}"] * df.rx + df[f"en_{w}"] * df.ry           # along the image right
        df[f"ed_{w}"] = df[f"ex_{w}"] * df.dx + df[f"en_{w}"] * df.dy           # along the image down
    pos = df.has_position.astype(bool)
    df["sel"] = pos & (df.sig_v_pnp_ok == 1) & np.isfinite(df.sig_v_pnp_e) & np.isfinite(df.sig_v_pnp_n) & (df.err_sigma <= 8)
    return {"label": label, "row": row, "df": df, "s": df[df.sel].copy(), "epsg": epsg, "n": len(df), "dataset": row["dataset"]}


def fit_str(s: pd.DataFrame, w: str) -> tuple:
    m = s[f"eu_{w}"].notna() & s.D.notna()
    if m.sum() < 3:
        return "—", "—", "—", m.sum()
    k, sk, a, sa, r2, n = ols(s[f"eu_{w}"][m].to_numpy(float), s.D[m].to_numpy(float))
    return f"{k:+.4f} ± {sk:.4f}", f"{a:+.2f} ± {sa:.2f}", f"{r2:.3f}", n


def kmed(s: pd.DataFrame, w: str) -> str:
    x = (s[f"eu_{w}"] / s.D)[s.D >= MIN_D_M].dropna()
    return f"{x.median():+.3f} (n={nm(len(x))})" if len(x) else "—"


def overview(R: list) -> str:
    rows = []
    for r in R:
        df, s = r["df"], r["s"]
        n = r["n"]
        b1 = (df.band == "<=1s").sum()
        g1 = (df.has_position.astype(bool) & (df.err_sigma <= 1)).sum()
        se = lambda x: x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan  # noqa: E731
        rows.append([r["label"], r["row"]["run_id"].split("-")[-1], r["dataset"], n, int(df.has_position.sum()), nm(len(s)),
                     f"{100 * b1 / n:.1f} % ({b1})", f"{100 * g1 / n:.1f} % ({g1})",
                     f"{f(s.ex_p.mean(), 2)} ± {f(se(s.ex_p), 2, False)}", f"{f(s.en_p.mean(), 2)} ± {f(se(s.en_p), 2, False)}",
                     f(np.hypot(s.ex_p.mean(), s.en_p.mean()), 2, False), f(np.hypot(s.ex_p, s.en_p).median(), 2, False)])
    return md(pd.DataFrame(rows, columns=["set", "run", "dataset", "frames", "with a position", "n (PnP ok, ≤ 8σ)", "within 1σ (bench: answered)",
                                          "within 1σ (any position)", "mean error E (m) ± SE", "mean error N (m) ± SE", "abs mean (m)",
                                          "median abs error (m)"]))


def fits(R: list) -> str:
    rows = []
    for r in R:
        for w, nmw in (("p", "PnP"), ("a", "anchor")):
            k, a, r2, n = fit_str(r["s"], w)
            rows.append([r["label"], nmw, nm(n), k, a, r2, kmed(r["s"], w)])
    return md(pd.DataFrame(rows, columns=["set", "error", "n", "k ± SE", "a (m) ± SE", "R²", f"median (error·u)/D, D ≥ {MIN_D_M:.0f} m"]))


def per_bin(R: list, col: str, labels: list) -> str:
    rows = []
    for b in labels:
        row = [b]
        for r in R:
            s = r["s"][r["s"][col] == b]
            k, _, r2, n = fit_str(s, "p")
            row += [nm(len(s)), k, kmed(s, "p")]
        rows.append(row)
    cols = [col.replace("_", " ")]
    for r in R:
        cols += [f"n {r['label']}", f"k fit {r['label']}", f"median k {r['label']}"]
    return md(pd.DataFrame(rows, columns=cols))


def alt_table(R: list) -> str:
    labels = [f"{a}–{b}" for a, b in AL.FINE_BINS]
    rows = []
    for b in labels:
        row = [b]
        for r in R:
            df, s = r["df"], r["s"]
            s = s[s.alt_bin == b]
            d = df[df.alt_bin == b]
            g1 = (d.has_position.astype(bool) & (d.err_sigma <= 1)).sum()
            row += [nm(len(s)), f(s.sig_v_pnp_dh_frac.median(), 3), f(s.sig_v_log_scale.median(), 3),
                    f"{100 * g1 / len(d):.1f} % (of {nm(len(d))})" if len(d) else "—"]
        rows.append(row)
    cols = ["altitude (m)"]
    for r in R:
        cols += [f"n {r['label']}", f"median dh_frac {r['label']}", f"median log_scale {r['label']}", f"within 1σ (any position) {r['label']}"]
    return md(pd.DataFrame(rows, columns=cols))


def tilt_within(R: list) -> str:
    rows = []
    for b in TILT_LABELS:
        row = [b]
        for r in R:
            d = r["df"][r["df"].tilt_bin == b]
            g1 = (d.has_position.astype(bool) & (d.err_sigma <= 1)).sum()
            s = r["s"][r["s"].tilt_bin == b]
            row += [f"{100 * g1 / len(d):.1f} % (of {nm(len(d))})" if len(d) else "—", f(np.hypot(s.ex_p, s.en_p).mean(), 2, False) + f" (n={nm(len(s))})"]
        rows.append(row)
    cols = ["tilt (°)"]
    for r in R:
        cols += [f"within 1σ (any position) {r['label']}", f"mean abs PnP error (m) {r['label']}"]
    return md(pd.DataFrame(rows, columns=cols))


SECTORS = [f"{a}–{a + 45}" for a in range(0, 360, 45)]


def heading_table(R: list, min_alt: float) -> str:
    rows = []
    for r in R:
        s = r["s"][r["s"].alt >= min_alt].copy()
        s["sector"] = pd.cut(s.yaw_meta, np.arange(0, 361, 45), labels=SECTORS, right=False).astype(str)
        for b in SECTORS + ["all"]:
            x = s if b == "all" else s[s.sector == b]
            if not len(x):
                rows.append([r["label"], b, "0†"] + ["—"] * 7)
                continue
            pr, pd_ = x.er_p * x.f_px / x.alt, x.ed_p * x.f_px / x.alt
            rows.append([r["label"], b, nm(len(x)), f(x.ex_p.mean(), 2), f(x.en_p.mean(), 2), f(np.hypot(x.ex_p, x.en_p).mean(), 2, False),
                         f(np.hypot(x.ex_p, x.en_p).median(), 2, False), f(x.er_p.mean(), 2), f(x.ed_p.mean(), 2),
                         f"{f(pr.mean(), 3)} / {f(pd_.mean(), 3)} (SE {f(pr.std(ddof=1) / np.sqrt(len(x)), 3, False)} / {f(pd_.std(ddof=1) / np.sqrt(len(x)), 3, False)})"
                         if len(x) > 1 else "—"])
    return md(pd.DataFrame(rows, columns=["set", "yaw sector (°)", "n", "mean error E (m)", "mean error N (m)", "mean abs error (m)",
                                          "median abs error (m)", "mean error image right (m)", "mean error image down (m)",
                                          "mean error right / down (nadir px)"]))


def report(R: list, min_heading_alt: float = 600.0) -> str:
    out = ["**2a. Overview and mean error vector (shift)**", "", overview(R), "",
           "**2b. Fit error · u = a + k · D** (metres; frames PnP ok, ≤ 8σ)", "", fits(R), "",
           "**2b. k of the PnP error per tilt bin**", "", per_bin(R, "tilt_bin", TILT_LABELS), "",
           "**2b. Within 1σ and mean |PnP error| per tilt bin**", "", tilt_within(R), "",
           "**2c. Median sig_v_pnp_dh_frac and sig_v_log_scale per altitude bin**", "", alt_table(R), "",
           f"**2d. PnP error per heading sector, alt ≥ {min_heading_alt:.0f} m** (frames PnP ok, ≤ 8σ)", "", heading_table(R, min_heading_alt), ""]
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, help="label=run id (repeat); the real reference first")
    ap.add_argument("--doc", default=None)
    ap.add_argument("--section", default="part2", help="the doc section (<!-- SECTION:start/end -->) to write")
    ap.add_argument("--min-heading-alt", type=float, default=600.0)
    a = ap.parse_args(argv)
    R = [load(*x.split("=", 1)) for x in a.run]
    body = report(R, a.min_heading_alt)
    if a.doc:
        put_section(Path(a.doc), a.section, body)
    print(body)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
