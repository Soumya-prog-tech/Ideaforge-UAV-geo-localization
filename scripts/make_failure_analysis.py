"""Failure analysis for the mid-term (guidelines: "where and why the system fails or declines") -> failure_analysis.md + failure_analysis.pdf.

    .venv/bin/python scripts/make_failure_analysis.py [--out-dir submission/midterm/evidence] [--evidence FROZEN_RUN_DIR] [--no-examples]

CPU only (the example panels recompute the coarse search of ~12 frames on the CPU, about 3 minutes; --no-examples skips them). Reproducible from the run folders,
no randomness: every example is chosen by a fixed rule. Never reads the 123 held-out frames (the pan dev set `ideaforge_dev` and the Thermal-UAV dev frames only).

Inputs (all defaults are the final-settings runs; change them with the options):
  --bench        outputs/benchmark/serve_pan_N30_mixs0/ideaforge_dev   pan map (scene B), new Tungsten, CFOG rerank, early exit 30, polarity both (an earlier serve run; the final settings are early exit 40, polarity adaptive): per-frame signals and truth
  --bench-colour outputs/benchmark/serve_old_N30/ideaforge_dev          the same dev frames on the colour map (secondary column)
  --tu           outputs/benchmark/TU_ee30/thermal_dev_every3            Thermal-UAV dev frames, 2765 (day / night / night + fog)
  --serve        submission/runs/pan/e2e_final                           the laptop serve run (results.csv, score.json, dataset_subset.csv): the answers the container gave
  --gate         submission/models/gate.joblib                           the shipped Thermal-UAV gate. The benchmark's own answer_oof is a gate fitted on the pan frames themselves (leave-one-group-out),
                                                                          NOT what ships; here the shipped gate is applied to the benchmark signals (it reproduces the fp32 serve run: 326 answers)
  --evidence     (optional) the folder of the frozen `evaluate.py --submission` run (results.csv + score.json): section 1 and the per-frame agreement check
                 are filled from it; without it they carry the marker  [EVIDENCE RUN PENDING]

Definitions (same everywhere): sigma = the scoring unit of the harness (metres per image); points +10 / +6 / +3 / 0 / -20 at <=1 / 2 / 4 / 8 sigma / beyond.
  outcome  correct       answered and points > 0
           wrong         answered and points = -20 (error beyond 8 sigma); "answered, 0 points" (4-8 sigma) is counted with correct only if it exists (it does not on the dev set)
           coarse_miss   declined; no candidate of the coarse top 10 within 100 m of the truth
           unverified    declined; the top-1 answer would have been right but no candidate passed the geometric verification
           gate_caution  declined although a verified candidate would have scored points
           wrong_candidate declined; the truth is in the top 10 but the answer the pipeline would give is wrong
  flat / water proxy (from the MAP, not from the frame): in the map window of the frame's footprint around the TRUTH (square, side sqrt(footprint area)), at 2.4 m per pixel,
           flat = local standard deviation (5 x 5 px = 12 m) below FLAT_STD grey levels of the stretched 8-bit map; water proxy = flat and darker than the map's own
           DARK_PCT-th grey percentile. They are proxies: a single-band pan map has no water label.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

BANDS = [("0-300 m", 0, 300), ("300-1000 m", 300, 1000), ("1000-2000 m", 1000, 2000), (">=2000 m", 2000, 1e9)]
FLAT_STD = 2.5                    # grey levels (8-bit stretched map)
DARK_PCT = 20                     # percentile of the map's grey values
FLAT_BINS = [(0.0, 0.05), (0.05, 0.20), (0.20, 1.01)]
FLAT_LABELS = ["<5 %", "5-20 %", ">=20 %"]
MAP_GSD_READ = 2.4                # m per pixel of the window read (overview 8 of the 0.3 m map)
OUTCOMES = ["correct", "gate_caution", "unverified", "wrong_candidate", "coarse_miss", "wrong"]
LABEL = {"correct": "correct", "gate_caution": "declined: gate caution", "unverified": "declined: unverified",
         "wrong_candidate": "declined: wrong candidate", "coarse_miss": "declined: coarse miss", "wrong": "WRONG answer"}
COLOUR = {"correct": "#1b9e77", "gate_caution": "#e6ab02", "unverified": "#7570b3", "wrong_candidate": "#a6761d", "coarse_miss": "#666666", "wrong": "#d95f02"}
PENDING = "[EVIDENCE RUN PENDING: filled by `scripts/make_failure_analysis.py --evidence <frozen run folder>` once the Nano run exists]"


def harness_band(alt: float) -> str:
    for name, lo, hi in BANDS:
        if lo <= alt < hi:
            return name
    return BANDS[-1][0]


# ---- data ---------------------------------------------------------------------------------------------------------------------------------

def load_run(path: Path) -> tuple[pd.DataFrame, dict]:
    import yaml
    return pd.read_parquet(path / "per_image.parquet"), yaml.safe_load((path / "config.yaml").read_text())


def apply_shipped_gate(d: pd.DataFrame, cfg: dict, gate_path: Path) -> pd.DataFrame:
    """Adds E_ship, p_ship (P(points > 0)) and ans_ship: the shipped gate on the run's own signals. Falls back to the run's out-of-fold gate (and says so) when the
    gate cannot be loaded (scikit-learn version)."""
    d = d.copy()
    try:
        from geoloc.serve.gate import ServeGate
        g = ServeGate.load(gate_path)
        P, E, p_pos, ans = g.decide(d, cfg["scoring"], cfg["decide"])
        d["E_ship"], d["p_ship"], d["ans_ship"], d.attrs["gate"] = E, p_pos, ans, "shipped gate"
    except Exception as e:                                                    # noqa: BLE001
        d["E_ship"], d["p_ship"], d["ans_ship"], d.attrs["gate"] = d.E_oof, np.nan, d.answer_oof.astype(bool), f"out-of-fold gate of the run ({type(e).__name__})"
    return d


def classify(d: pd.DataFrame, ans_col: str = "ans_ship") -> pd.DataFrame:
    """The outcome of every frame (see the module docstring)."""
    d = d.copy()
    ans = d[ans_col].astype(bool)
    pts = d.points_if_answered
    in10 = d.top10_err_m < 100
    out = np.full(len(d), "", dtype=object)
    out[(ans & (pts > 0)).to_numpy()] = "correct"
    out[(ans & (pts <= -20)).to_numpy()] = "wrong"
    out[(ans & (pts == 0)).to_numpy()] = "correct"
    dec = ~ans
    out[(dec & (pts > 0) & d.v_verified.astype(bool)).to_numpy()] = "gate_caution"
    out[(dec & (pts > 0) & ~d.v_verified.astype(bool)).to_numpy()] = "unverified"
    out[(dec & (pts <= 0) & ~in10).to_numpy()] = "coarse_miss"
    out[(dec & (pts <= 0) & in10).to_numpy()] = "wrong_candidate"
    d["outcome"] = out
    d["correct"] = out == "correct"
    return d


def add_map_stats(d: pd.DataFrame, map_path: Path, epsg: int) -> pd.DataFrame:
    """flat_frac and dark_flat_frac of the map window of the footprint around the truth (module docstring). NaN where the window leaves the map."""
    import cv2
    import rasterio
    from rasterio.windows import from_bounds

    from geoloc.geometry.crs import latlon_to_utm
    d = d.copy()
    flat, dark_flat, valid = [], [], []
    with rasterio.open(map_path) as r:
        ov = r.overviews(1)
        f = 64 if 64 in ov else max(ov)
        small = r.read(1, out_shape=(r.height // f, r.width // f))
        thr_dark = float(np.percentile(small[small > 0], DARK_PCT))
        for _, row in d.iterrows():
            e, n, _ = latlon_to_utm(float(row.true_lat), float(row.true_lon), epsg=epsg)
            half = 0.5 * math.sqrt(float(row.footprint_area_km2)) * 1000.0
            win = from_bounds(e - half, n - half, e + half, n + half, r.transform)
            w = int(round(2 * half / MAP_GSD_READ))
            a = r.read(1, window=win, out_shape=(w, w), boundless=True, fill_value=0).astype(np.float32)
            ok = a > 0
            if ok.mean() < 0.5:
                flat.append(np.nan), dark_flat.append(np.nan), valid.append(ok.mean())
                continue
            m1, m2 = cv2.blur(a, (5, 5)), cv2.blur(a * a, (5, 5))
            sd = np.sqrt(np.maximum(m2 - m1 * m1, 0))
            fl = (sd < FLAT_STD) & ok
            flat.append(float(fl.sum() / ok.sum()))
            dark_flat.append(float((fl & (m1 < thr_dark)).sum() / ok.sum()))
            valid.append(float(ok.mean()))
    d["flat_frac"], d["dark_flat_frac"], d["map_valid"] = flat, dark_flat, valid
    d.attrs["dark_threshold"] = thr_dark
    return d


def table_by(d: pd.DataFrame, col: str, order: list | None = None, ans_col: str = "ans_ship") -> pd.DataFrame:
    """Per group: n, answered, answer rate, wrong, points share of the maximum, coarse top-1 / top-10 within 100 m."""
    rows = []
    keys = order if order is not None else sorted(d[col].dropna().unique(), key=str)
    for k in keys:
        g = d[d[col] == k]
        if not len(g):
            rows.append({"group": k, "n": 0})
            continue
        a = g[ans_col].astype(bool)
        pts = np.where(a, g.points_if_answered, 0)
        rows.append({"group": k, "n": len(g), "answered": int(a.sum()), "answer_rate": float(a.mean()), "wrong": int((a & (g.points_if_answered <= -20)).sum()),
                     "points_share": float(pts.sum() / (10 * len(g))), "coarse_top1": float((g.coarse_err_m < 100).mean()), "coarse_top10": float((g.top10_err_m < 100).mean())})
    return pd.DataFrame(rows)


def md_table(t: pd.DataFrame, cols: list[tuple[str, str]]) -> str:
    def cell(v):
        if isinstance(v, float):
            return "-" if not np.isfinite(v) else f"{v:.3f}" if abs(v) < 1.5 else f"{v:.1f}"
        return str(v)
    head = "| " + " | ".join(h for _, h in cols) + " |\n|" + "|".join("---" for _ in cols) + "|\n"
    def one(r, k):
        if k not in r or pd.isna(r[k]):
            return "-"
        return f"{r[k]:.1%}" if k in PCT else str(int(r[k])) if k in INT else cell(r[k])
    return head + "".join("| " + " | ".join(one(r, k) for k, _ in cols) + " |\n" for r in t.to_dict("records"))


PCT = {"answer_rate", "points_share", "coarse_top1", "coarse_top10"}
INT = {"n", "answered", "declined", "wrong", "points"}
GROUP_COLS = [("group", "group"), ("n", "n"), ("answered", "answered"), ("answer_rate", "answer rate"), ("wrong", "wrong"), ("points_share", "points / max"),
              ("coarse_top1", "coarse top-1 <100 m"), ("coarse_top10", "truth in top 10")]


# ---- Thermal-UAV ---------------------------------------------------------------------------------------------------------------------------

def tu_table(tu: pd.DataFrame) -> pd.DataFrame:
    tu = tu.copy()
    tu["cond"] = np.where(tu.fog.astype(bool), "night + fog", tu.day_night)
    rows = []
    for k in ("day", "night", "night + fog"):
        g = tu[tu.cond == k]
        a = g.answer_oof.astype(bool)
        rows.append({"group": k, "n": len(g), "answered": int(a.sum()), "answer_rate": float(a.mean()), "wrong": int((a & (g.points_if_answered <= -20)).sum()),
                     "points_share": float(g.points_oof.sum() / (10 * len(g))), "coarse_top1": float((g.coarse_err_m < 100).mean()), "coarse_top10": float((g.top10_err_m < 100).mean())})
    return pd.DataFrame(rows)


# ---- serve / evidence runs ------------------------------------------------------------------------------------------------------------------

def harness_outcome_table(results_csv: Path, score_json: Path) -> pd.DataFrame:
    """answered / declined / wrong by the harness altitude bands from a harness results.csv + score.json."""
    res = pd.read_csv(results_csv).set_index("filename")
    per = pd.DataFrame(json.loads(score_json.read_text())["per_image"]).set_index("filename")
    j = per.join(res[["status"]], how="left")
    j["band"] = j.alt.map(harness_band)
    rows = []
    for name, _, _ in BANDS:
        g = j[j.band == name]
        a = g.status == "match"
        rows.append({"group": name, "n": len(g), "answered": int(a.sum()), "declined": int((~a).sum()), "wrong": int((a & (g.points <= -20)).sum()),
                     "points": int(g.points.sum()), "answer_rate": float(a.mean()) if len(g) else np.nan,
                     "points_share": float(g.points.sum() / (10 * len(g))) if len(g) else np.nan})
    return pd.DataFrame(rows)


def agreement(a_csv: Path, b_csv: Path, max_m: float = 5.0) -> list[str]:
    import final_preprocess_check as C
    lines, ok = C.compare_results(C.read_results(a_csv), C.read_results(b_csv), max_m)
    return lines + ["same answers" if ok else "ANSWERS DIFFER"]


# ---- examples ------------------------------------------------------------------------------------------------------------------------------

def pick_examples(d: pd.DataFrame, k: dict) -> pd.DataFrame:
    """Per outcome type, k[type] frames by a fixed rule: sort the frames of the type by shipped expected score E (then name) and take the frames at the quantiles
    1/(k+1) ... k/(k+1) of that order, i.e. the median-confidence frame (k=1), or the 1/3 and 2/3 frames (k=2), or 1/4, 2/4, 3/4 (k=3). No hand picking."""
    out = []
    for typ, n in k.items():
        g = d[d.outcome == typ].sort_values(["E_ship", "name"]).reset_index(drop=True)
        if not len(g):
            continue
        idx = sorted({min(len(g) - 1, int(round((j + 1) * (len(g) + 1) / (n + 1))) - 1) for j in range(min(n, len(g)))})
        for i in idx:
            out.append(g.iloc[i])
    return pd.DataFrame(out)


def example_panels(rows: pd.DataFrame, run_dir: Path, plt, log):
    """One figure row per example: normalised frame | map window with truth + 10 candidates | coarse score map | numbers. CPU replay of the run's coarse step."""
    import rasterio
    from rasterio.windows import from_bounds

    from geoloc.eval.coarse_replay import Replay, load_run as load_replay
    from geoloc.geometry.crs import latlon_to_utm
    run = load_replay(run_dir)
    cfg = run.cfg
    cfg["features"]["engine"], cfg["features"]["fp16"] = "torch", False         # CPU: PyTorch fp32 instead of TensorRT fp16 (the top-1 can move by a cell)
    rp = Replay(cfg, root=ROOT)
    map_gray = ROOT / "data/processed/maps/ideaforge_pan_b/map_gray.tif"
    figs = []
    for typ, g in rows.groupby("outcome", sort=False):
        fig, axes = plt.subplots(len(g), 4, figsize=(8.27, 1.95 * len(g) + 0.5), squeeze=False)
        for i, (_, r) in enumerate(g.iterrows()):
            log(f"  replay {typ} {r['name'][:8]}")
            ax = axes[i]
            fr = rp.frame(r["name"])
            win = fr.res.window
            tf = win.transform
            inv = ~tf
            cands = run.candidates[run.candidates.name == r["name"]].sort_values("rank")
            te, tn = fr.truth_en
            # 1 normalised frame
            base = getattr(fr.q, "base", None)
            img = np.asarray(base if isinstance(base, np.ndarray) and base.ndim >= 2 else fr.raw)
            ax[0].imshow(img if img.ndim == 2 else img[..., :3], cmap="gray")
            ax[0].set_title(f"{r['name'][:8]}  AGL {r.agl:.0f} m  tex {r.texture_tag}", fontsize=6.5)
            # 2 map window around the truth (3 x footprint side, >= 500 m)
            half = max(1.5 * math.sqrt(float(r.footprint_area_km2)) * 1000.0, 250.0)
            with rasterio.open(map_gray) as m:
                w = int(round(2 * half / 2.4))
                a = m.read(1, window=from_bounds(te - half, tn - half, te + half, tn + half, m.transform), out_shape=(w, w), boundless=True, fill_value=0)
            ax[1].imshow(a, cmap="gray", extent=(-half, half, -half, half), vmin=np.percentile(a[a > 0], 1) if (a > 0).any() else 0, vmax=np.percentile(a, 99))
            fp = 0.5 * math.sqrt(float(r.footprint_area_km2)) * 1000.0
            ax[1].add_patch(plt.Rectangle((-fp, -fp), 2 * fp, 2 * fp, fill=False, ec="#1b9e77", lw=0.8))
            ax[1].plot(0, 0, marker="*", ms=8, color="#d95f02", mec="white", mew=0.4)
            for _, c in cands.iterrows():
                ce, cn, _ = latlon_to_utm(float(c.latitude), float(c.longitude), epsg=win.epsg)
                if abs(ce - te) < half and abs(cn - tn) < half:
                    ax[1].text(ce - te, cn - tn, str(int(c["rank"])), color="#ffdd00" if c["rank"] > 1 else "#ff3333", fontsize=6, ha="center", va="center", weight="bold")
            ax[1].set_xlim(-half, half), ax[1].set_ylim(-half, half)
            ax[1].set_title(f"map around the truth ({2 * half:.0f} m)", fontsize=6.5)
            # 3 coarse score map (DINOv2 score before the CFOG rerank), truth and the 10 candidates
            heat = np.asarray(fr.res.heat, dtype=np.float32)
            hy, hx = heat.shape
            ty, tx = fr.truth_yx
            span = int(1500 / fr.cell_m)
            y0, y1, x0, x1 = max(0, ty - span), min(hy, ty + span), max(0, tx - span), min(hx, tx + span)
            sub = np.where(np.isfinite(heat[y0:y1, x0:x1]), heat[y0:y1, x0:x1], np.nan)
            ax[2].imshow(sub, cmap="magma", extent=(x0, x1, y1, y0))
            ax[2].plot(tx, ty, marker="*", ms=8, color="#7fe0d0", mec="white", mew=0.4)
            for _, c in cands.iterrows():
                ce, cn, _ = latlon_to_utm(float(c.latitude), float(c.longitude), epsg=win.epsg)
                cx, cy = inv * (ce, cn)
                if x0 <= cx < x1 and y0 <= cy < y1:
                    ax[2].text(cx, cy, str(int(c["rank"])), color="white", fontsize=6, ha="center", va="center", weight="bold")
            ax[2].set_title("coarse score (DINOv2), +-1.5 km", fontsize=6.5)
            # 4 numbers
            ax[3].axis("off")
            txt = (f"outcome: {LABEL[r.outcome]}\nshipped gate: E {r.E_ship:+.1f}, P(correct) {r.p_ship:.2f}\ntruth rank (distinct places): {int(r.gt_hit_rank) if np.isfinite(r.gt_hit_rank) else '>745'}\n"
                   f"verified: {bool(r.v_verified)}  inliers {int(r.v_inliers) if np.isfinite(r.v_inliers) else 0}\ncoarse top-1 error {r.coarse_err_m:.0f} m\nanswer error {r.err_m:.0f} m\n"
                   f"map flat {r.flat_frac:.0%}  dark-flat {r.dark_flat_frac:.0%}\nz(truth) {r.gt_truth_z:.1f}")
            ax[3].text(0, 1, txt, va="top", ha="left", fontsize=6.3, family="monospace")
            for a_ in ax[:3]:
                a_.set_xticks([]), a_.set_yticks([])
        fig.suptitle(f"{LABEL[typ]}: frames at fixed quantiles of the shipped-gate expected score within the type", fontsize=8, y=0.995)
        fig.tight_layout(rect=(0, 0, 1, 0.975))
        figs.append((typ, fig))
    return figs


# ---- figures -------------------------------------------------------------------------------------------------------------------------------

def stacked(ax, t: pd.DataFrame, title: str, xlabel_n: bool = True):
    labels = [f"{g}\n(n={n})" for g, n in zip(t.group, t.n)]
    bottom = np.zeros(len(t))
    for o in OUTCOMES:
        v = np.array([x.get(o, 0) for x in t.counts])
        ax.bar(labels, v, bottom=bottom, color=COLOUR[o], label=LABEL[o], width=0.7)
        bottom += v
    ax.set_title(title, fontsize=8)
    ax.tick_params(labelsize=6.5)
    ax.set_ylabel("frames", fontsize=7)


def counts_by(d: pd.DataFrame, col: str, order: list) -> pd.DataFrame:
    rows = []
    for k in order:
        g = d[d[col] == k]
        rows.append({"group": k, "n": len(g), "counts": g.outcome.value_counts().to_dict()})
    return pd.DataFrame(rows)


def figures(R: dict, plt):
    F = {}
    d, dc = R["pan"], R["colour"]
    # 1 outcomes by harness altitude band + by finer AGL band
    fig, ax = plt.subplots(1, 2, figsize=(8.27, 3.0), gridspec_kw={"width_ratios": [1.3, 1.7]})
    stacked(ax[0], counts_by(d, "hband", [b[0] for b in BANDS]), "by harness altitude band (pan map)")
    stacked(ax[1], counts_by(d, "alt_band", ["<=125", "125-150", "150-200", "200-300", ">300"]), "by AGL band (pan map)")
    ax[1].legend(fontsize=6, loc="upper right")
    ax[0].text(0.5, 0.97, "no dev frame >= 1000 m", transform=ax[0].transAxes, ha="center", va="top", fontsize=6.5, style="italic")
    fig.tight_layout()
    F["bands"] = fig
    # 2 truth rank histogram by altitude + gate probability
    fig, ax = plt.subplots(1, 2, figsize=(8.27, 3.0))
    edges = ["1", "2", "3-5", "6-10", "11-100", ">100", "none"]
    rk = d.gt_hit_rank.fillna(10**6)
    cat = pd.cut(rk, [0, 1, 2, 5, 10, 100, 10**5, 10**7], labels=edges)
    grp = {"<=150 m": d.agl <= 150, "150-300 m": (d.agl > 150) & (d.agl <= 300), ">300 m": d.agl > 300}
    w = 0.27
    for i, (k, m) in enumerate(grp.items()):
        h = cat[m].value_counts().reindex(edges).fillna(0).to_numpy()
        ax[0].bar(np.arange(len(edges)) + (i - 1) * w, h / max(m.sum(), 1) * 100, width=w, label=f"{k} (n={int(m.sum())})")
    ax[0].set_xticks(range(len(edges)), edges, fontsize=6.5)
    ax[0].set_ylabel("% of frames", fontsize=7)
    ax[0].set_title("rank of the truth in the coarse list (distinct places)", fontsize=8)
    ax[0].legend(fontsize=6)
    ok = d.correct | (d.points_if_answered > 0)
    bins = np.linspace(-20, 10, 31)
    for m, lab, c, a in ((d.ans_ship & (d.points_if_answered > 0), "answered, correct", "#1b9e77", 0.9), (d.ans_ship & (d.points_if_answered <= 0), "answered, WRONG", "#d95f02", 0.9),
                         (~d.ans_ship & (d.points_if_answered > 0), "withheld, would be correct", "#e6ab02", 0.8), (~d.ans_ship & (d.points_if_answered <= 0), "withheld, would be wrong", "#666666", 0.8)):
        ax[1].hist(d.E_ship[m], bins=bins, histtype="stepfilled", alpha=a, color=c, label=f"{lab} ({int(m.sum())})")
    ax[1].axvline(0, color="k", lw=0.8, ls="--")
    ax[1].set_yscale("symlog")
    ax[1].set_xlabel("expected score E of the shipped gate (answer iff E > 0)", fontsize=7)
    ax[1].set_title("gate: expected score vs what the answer would have been", fontsize=8)
    ax[1].legend(fontsize=5.8)
    fig.tight_layout()
    F["rank_gate"] = fig
    # 3 conditions: texture, flat bins (pan), water proxy; colour texture
    fig, ax = plt.subplots(1, 3, figsize=(8.27, 3.0))
    stacked(ax[0], counts_by(d, "texture_tag", ["low", "medium", "high"]), "texture tag (pan)")
    stacked(ax[1], counts_by(d, "flat_bin", FLAT_LABELS), "flat share of the map window (pan)")
    stacked(ax[2], counts_by(d, "water_bin", ["no water proxy", "water proxy >= 20 %"]), "dark + flat (water proxy)")
    fig.tight_layout()
    F["conditions"] = fig
    # 4 Thermal-UAV
    t = R["tu_table"]
    fig, ax = plt.subplots(1, 3, figsize=(8.27, 2.4))
    for a, col, ttl in ((ax[0], "points_share", "points / maximum"), (ax[1], "answer_rate", "answer rate"), (ax[2], "coarse_top10", "truth in coarse top 10")):
        a.bar(t.group, t[col] * 100, color=["#e6ab02", "#386cb0", "#7570b3"])
        for x, (v, n) in enumerate(zip(t[col] * 100, t.n)):
            a.text(x, v + 1, f"{v:.0f} %", ha="center", fontsize=6.5)
        a.set_ylim(0, 112)
        a.set_title(ttl, fontsize=8)
        a.tick_params(labelsize=6.5)
        a.set_xticks(range(len(t)), [f"{g}\n(n={n}, wrong {w_})" for g, n, w_ in zip(t.group, t.n, t.wrong)], fontsize=6)
    fig.suptitle("Thermal-UAV dev frames (2765): the in-domain gate of the run, 300 m flights", fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    F["tu"] = fig
    # 5 polarity
    fig, ax = plt.subplots(1, 1, figsize=(4.1, 2.4))
    names, vals = [], []
    for lab, dd in (("pan", d), ("colour", dc)):
        for pol in ("normal", "inverted"):
            names.append(f"{lab}\n{pol}")
            vals.append(float(((dd.best_polarity == 1) if pol == "inverted" else (dd.best_polarity == 0)).mean() * 100))
    ax.bar(names, vals, color=["#386cb0", "#fdb462"] * 2)
    for x, v in enumerate(vals):
        ax.text(x, v + 1, f"{v:.0f} %", ha="center", fontsize=6.5)
    ax.set_ylim(0, 105)
    ax.set_title("polarity with the best coarse score (share of frames)", fontsize=8)
    ax.tick_params(labelsize=6.5)
    fig.tight_layout()
    F["polarity"] = fig
    return F


# ---- text ----------------------------------------------------------------------------------------------------------------------------------

def cause_of(r) -> str:
    """The rule-based cause printed in the failure table (first matching rule; it names a data feature, it does not claim a mechanism we did not test)."""
    if r.outcome == "wrong":
        rk = int(r.gt_hit_rank) if np.isfinite(r.gt_hit_rank) else None
        return (f"answered a wrong place {r.err_m:.0f} m off ({int(r.v_inliers)} inliers, {'verified' if r.v_verified else 'not verified'}); the truth was coarse candidate {rk}" if rk else
                f"answered a wrong place {r.err_m:.0f} m off")
    if r.outcome == "gate_caution":
        return f"correct candidate verified ({int(r.v_inliers)} inliers) but P(correct) {r.p_ship:.2f}: E {r.E_ship:+.1f} <= 0"
    if r.outcome == "unverified":
        return f"top-1 right, no candidate verified (best {int(r.v_inliers) if np.isfinite(r.v_inliers) else 0} inliers)"
    if r.outcome == "wrong_candidate":
        return "truth in top 10, verification/choice took another place"
    if r.outcome == "coarse_miss":
        if r.flat_frac >= 0.20:
            return f"flat / featureless ground ({r.flat_frac:.0%} of the window)"
        if r.texture_tag == "low":
            return "low texture"
        if "gt_truth_allowed" in r and r.gt_truth_allowed is False:
            return "truth placement clipped (map edge / prior disc)"
        if np.isfinite(r.gt_truth_z) and r.gt_truth_z < 0:
            return f"truth scores below the window average (z {r.gt_truth_z:.1f}): appearance gap"
        return f"look-alike beat the truth (z {r.gt_truth_z:.1f})"
    return ""


def build_text(R: dict, evidence: dict | None, example_note: str) -> str:
    d, dc, tu = R["pan"], R["colour"], R["tu_table"]
    n = len(d)
    oc = d.outcome.value_counts()
    occ = dc.outcome.value_counts()
    L = []
    A = L.append
    A("# Failure analysis (mid-term evidence)\n")
    A(f"Generated by `scripts/make_failure_analysis.py` from the run folders (no hand-picked numbers). Pan map, final settings: `{R['paths']['bench']}` ({n} dev frames, never the 123 held-out frames); "
      f"decisions by **{d.attrs['gate']}** (answer iff expected score E > 0; the run's own out-of-fold gate is a different, in-domain gate and is not what ships). "
      f"Serve record: `{R['paths']['serve']}` (laptop container run; it was made with the previous query transform Tungsten, so a handful of frames differ from the final-W numbers below: section 1). "
      "Scoring: +10 / +6 / +3 / 0 at <=1 / 2 / 4 / 8 sigma, -20 beyond, no_match 0 (sigma about 8.6 m on these frames). *Share of the maximum* = points / (10 x frames).\n")
    A("## 1. Outcome of the evidence run (harness altitude bands)\n")
    A("**Evidence run (frozen `--submission`, Orin Nano in NX-15W simulation mode):**\n")
    if evidence and evidence.get("table") is not None:
        A(md_table(evidence["table"], [("group", "band"), ("n", "n"), ("answered", "answered"), ("declined", "declined"), ("wrong", "wrong"), ("points", "points"), ("answer_rate", "answer rate"), ("points_share", "points / max")]))
        A("\nPer-frame agreement with the laptop serve run (positions within 5 m, same status):\n")
        A("```\n" + "\n".join(evidence["agreement"]) + "\n```\n")
    else:
        A(PENDING + "\n")
    A("**Laptop serve run (container, TensorRT, previous W):**\n")
    A(md_table(R["serve_table"], [("group", "band"), ("n", "n"), ("answered", "answered"), ("declined", "declined"), ("wrong", "wrong"), ("points", "points"), ("answer_rate", "answer rate"), ("points_share", "points / max")]))
    A("\n**Final-settings model (benchmark signals + shipped gate), same bands:**\n")
    A(md_table(R["band_table"], GROUP_COLS))
    A("\nThe dev set has no frame at or above 1000 m (AGL 100-350 m): the two upper bands are **not tested on our data**. See section 3 for what the pipeline does about height.\n")
    A("## 2. Per-frame taxonomy\n")
    A("| outcome | pan map | colour map (secondary) | meaning |\n|---|---|---|---|")
    mean = {"correct": "answered, points > 0", "gate_caution": "declined although a verified candidate was within 4 sigma", "unverified": "declined; coarse top-1 was right but nothing passed verification",
            "wrong_candidate": "declined; truth in the top 10 but the answer would be wrong", "coarse_miss": "declined; truth not in the coarse top 10", "wrong": "answered, error beyond 8 sigma (-20)"}
    for o in OUTCOMES:
        A(f"| {LABEL[o]} | {int(oc.get(o, 0))} ({oc.get(o, 0) / n:.1%}) | {int(occ.get(o, 0))} ({occ.get(o, 0) / len(dc):.1%}) | {mean[o]} |")
    A(f"\nShare of the maximum: pan {R['share_pan']:.1%}, colour {R['share_colour']:.1%}. Wrong answers: pan {int(oc.get('wrong', 0))}, colour {int(occ.get('wrong', 0))}. "
      f"Gate rule check: of the {int(d.ans_ship.sum())} answers on the pan map {int((d.ans_ship & (d.points_if_answered > 0)).sum())} earn points; "
      f"of the {int((~d.ans_ship).sum())} declined frames {int((~d.ans_ship & (d.points_if_answered > 0)).sum())} would have earned points (answers given up) and {int((~d.ans_ship & (d.points_if_answered <= 0)).sum())} would have been wrong (-20 avoided: {int((~d.ans_ship & (d.points_if_answered <= 0)).sum()) * 20} points).\n")
    A("## 3. Conditions\n")
    A("**Altitude.** Harness bands: section 1. Finer AGL bands (pan, final settings):\n")
    A(md_table(R["agl_table"], GROUP_COLS))
    low = R["agl_table"][R["agl_table"].group == "<=125"].iloc[0]
    A(f"\n<=125 m AGL: {int(low.n)} frames, answer rate {low.answer_rate:.1%}, wrong {int(low.wrong)}, coarse top-1 {low.coarse_top1:.1%} (the footprint is "
      f"about {math.sqrt(float(d[d.alt_band == '<=125'].footprint_area_km2.mean())) * 1000:.0f} m wide, so the coarse query covers the fewest map cells). Of the {R['miss_n']} coarse misses, {R['miss_low']} are at <= 125 m AGL. "
      "The pipeline picks the map level per frame from the altitude (adaptive: 8 or 16 m cells, about 48 query cells). **Not tested: >= 1000 m** (the dev flights stop at 350 m AGL). Expectation, not measured: "
      "the frame then covers a large area at a ground resolution close to or coarser than the map's, so fewer matches and more declines.\n")
    A("**Texture tag** (from the frame, not the map):\n")
    A(md_table(R["texture_table"], GROUP_COLS))
    A(f"\n**Open water and featureless ground (measured on the map).** Thresholds: flat = local std below {FLAT_STD} grey levels over 12 m; water proxy = flat and darker than the map's {DARK_PCT}th percentile "
      f"(grey < {d.attrs.get('dark_threshold', float('nan')):.0f}). Share of the footprint window around the truth:\n")
    A(md_table(R["flat_table"], GROUP_COLS))
    A("\n" + md_table(R["water_table"], GROUP_COLS))
    A(f"\nResult: the dev windows are not flat. The largest flat share of any window is {R['flat_max']:.1%} (median {R['flat_med']:.2%}); {int(R['flat_n'])} frames have >= 20 %, {int(R['water_n'])} have a water-proxy share >= 20 %. "
      "**Open water and featureless ground are not tested on our data**. The same holds for the frame itself (share of near-flat pixels in the frame, bins below). "
      "What addresses it: the gate declines on weak evidence. Expectation, not measured: a flat patch gives a weak coarse peak and few inliers; the `texture low` rows above are the nearest measurement, not a measurement on water.\n")
    A("Frame-based flat share (`img_flat_frac`), pan:\n")
    A(md_table(R["frameflat_table"], GROUP_COLS))
    A("**Night, fog/haze, day (Thermal-UAV dev frames, 300 m flights; the in-domain gate of that run, not the shipped one):**\n")
    A(md_table(tu, GROUP_COLS))
    A("\nThe ideaForge pan frames are single-time daylight/thermal captures: **night and fog are tested on Thermal-UAV only**; the pan map set has no night frame.\n")
    A(f"**Polarity inversion.** The coarse search scores both polarities. The inverted polarity had the best coarse score on {R['pol_pan']:.0%} of the pan frames and {R['pol_colour']:.0%} of the colour-map frames, "
      f"and the candidate that verification chose was an inverted one on {R['polv_pan']:.0%} (pan) vs {R['polv_colour']:.0%} (colour): the inversion wins more often against the single-band pan map. "
      "(Not tested: a thermal frame whose contrast flips within one flight, as at a thermal crossover; the Thermal-UAV day/night table above is the nearest evidence.)\n")
    A("**Cloud in the map and seasonal change: not tested on our data.** We have one date per map (a single colour map and a single pan map), so there is no date gap to measure. "
      "What in the pipeline addresses it: the per-map CORAL statistics (mean / covariance of the map's own features) take out a global appearance offset, the polarity search and the CFOG rerank (gradient structure, not grey level) "
      "depend less on grey levels, and the gate declines when the evidence is weak. Expectation, not measured: cloud over part of the map window behaves like a featureless patch (the flat-share rows above are the nearest measurement), and a cloud-covered map tile ends in a decline rather than in a confident wrong answer.\n")
    A("**Patch seams.** The mosaic is built from two scenes (A and B) with the larger-valid-area scene first in an overlap. Scene A covers no dev frame, so seams are **not tested**. What addresses them: the grey stretch is done per scene (2-98 % of valid pixels) before the mosaic, so the scenes have comparable grey levels where they meet.\n")
    A("## 4. Top failure examples (ids only)\n")
    ft = R["fail_table"]
    A(md_table(ft, [("id", "frame id"), ("agl", "AGL m"), ("tex", "texture"), ("rank", "truth rank"), ("verified", "verified"), ("inliers", "inliers"), ("P", "gate P"), ("outcome", "outcome"), ("cause", "cause")]))
    A(f"\n{example_note}\n")
    A("## 5. Mitigations and next steps\n")
    for line in R["mitigations"]:
        A(f"- {line}")
    A("")
    return "\n".join(L)


MITIGATIONS = [
    "Proposed, not yet implemented or measured. Coarse misses are the largest declined group and most of them are at the lowest altitudes: verify more than the top 10 places when the time budget allows "
    "(early exit already ends easy frames after 1-2 candidates), and search more rotations on frames whose first search found no clear peak.",
    "Gate caution (verified, correct, withheld): the shipped gate is fitted on Thermal-UAV only. With ideaForge-like labelled data (the organiser dev set, when available) re-fit or re-calibrate it; "
    "the cost of the caution is visible in section 2 (frames given up) against the wrong answers it avoids.",
    "Featureless ground and water are not in our dev data. A per-window distinctiveness measure (the flat share used here, or the spread of the map features) could be computed in preprocess and let the system decline such frames before the search.",
    "Altitude >= 1000 m is not tested: calibrate the map level choice and the gate on a high-altitude flight when one is available, until then expect more declines.",
    "Night / fog: tested on Thermal-UAV only (table above); adding EO-to-thermal translated training data is the planned route for the final evaluation. Seasonal change and cloud need a second-date map pair, which we do not have.",
    "Evidence: rerun this script with `--evidence <frozen run>` after the Nano run; the per-frame agreement check against the laptop serve run then fills section 1.",
]


# ---- PDF -----------------------------------------------------------------------------------------------------------------------------------

def render_pdf(path: Path, R: dict, F: dict, examples: list, evidence: dict | None, plt, md_text: str):
    from matplotlib.backends.backend_pdf import PdfPages
    A4 = (8.27, 11.69)

    def text_page(pdf, title: str, paragraphs: list[str], tables: list | None = None, mono: bool = False, figs: list | None = None):
        fig = plt.figure(figsize=A4)
        fig.text(0.07, 0.96, title, fontsize=12, weight="bold", va="top")
        y = 0.925
        for p in paragraphs:
            lines = textwrap.wrap(p, 112) or [""]
            for ln in lines:
                fig.text(0.07, y, ln, fontsize=7.6, va="top", family="monospace" if mono else "DejaVu Sans")
                y -= 0.0158
            y -= 0.008
        for tbl in tables or []:
            y = draw_table(fig, tbl, y)
        if figs:
            pdf_fig_stack(fig, figs, plt, top=y)
        pdf.savefig(fig)
        plt.close(fig)

    def draw_table(fig, tbl: tuple, y: float) -> float:
        header, rows, widths = tbl
        x0 = 0.07
        fig.text(x0, y, "  ".join(h.ljust(w) for h, w in zip(header, widths)), fontsize=6.6, family="monospace", weight="bold", va="top")
        y -= 0.0145
        for r in rows:
            fig.text(x0, y, "  ".join(str(c)[:w].ljust(w) for c, w in zip(r, widths)), fontsize=6.6, family="monospace", va="top")
            y -= 0.0135
        return y - 0.012

    def fmt_group_rows(t: pd.DataFrame):
        rows = []
        for r in t.to_dict("records"):
            if r.get("n", 0) == 0:
                rows.append([r["group"], 0, "-", "-", "-", "-", "-", "-"])
                continue
            rows.append([r["group"], int(r["n"]), int(r["answered"]), f"{r['answer_rate']:.0%}", int(r["wrong"]), f"{r['points_share']:.1%}", f"{r['coarse_top1']:.0%}", f"{r['coarse_top10']:.0%}"])
        return (["group", "n", "answered", "answer", "wrong", "pts/max", "top-1", "top-10"], rows, [22, 5, 9, 7, 6, 8, 7, 7])

    d = R["pan"]
    oc = d.outcome.value_counts()
    with PdfPages(path) as pdf:
        intro = [f"Pan map, the serve run used here (new Tungsten, CFOG rerank, early exit 30, polarity both; the frozen settings are early exit 40, polarity adaptive), {len(d)} dev frames, decisions by the {d.attrs['gate']}. Share of the maximum = points / (10 x frames). "
                 "Frames and map crops below are from the competition data and appear here with the organisers' permission.",
                 "Outcome of every frame: " + ", ".join(f"{LABEL[o]} {int(oc.get(o, 0))}" for o in OUTCOMES) + f". Share of the maximum: pan {R['share_pan']:.1%}, colour map {R['share_colour']:.1%}.",
                 "1. Evidence run (frozen --submission, harness altitude bands): " + (PENDING if not evidence else "see the table below; per-frame agreement with the laptop run: " + evidence["agreement"][-1]) + ""]
        tables = []
        if evidence:
            tables.append((["band", "n", "answered", "declined", "wrong", "points"], [[r["group"], r["n"], r["answered"], r["declined"], r["wrong"], r["points"]] for r in evidence["table"].to_dict("records")], [14, 6, 9, 9, 6, 8]))
        tables.append((["band (serve run, old W)", "n", "answered", "declined", "wrong", "points"], [[r["group"], r["n"], r["answered"], r["declined"], r["wrong"], r["points"]] for r in R["serve_table"].to_dict("records")], [22, 6, 9, 9, 6, 8]))
        tables.append(fmt_group_rows(R["band_table"].assign(group=lambda x: x.group + " (final)")))
        text_page(pdf, "Failure analysis: where and why the system fails or declines", intro + [
            "Reading the figures: stacked bars = every frame is in exactly one outcome. 'Declined: coarse miss' = the truth is not in the top 10 of the coarse search (the verification never sees the right place); "
            "'unverified' = the top-1 was right but no candidate passed the geometric verification; 'gate caution' = a verified, right candidate withheld because the expected score was <= 0; "
            "'WRONG answer' = an answer more than 8 sigma off (-20). The dev set has no frame at or above 1000 m."], tables, figs=[F["bands"]])
        fig = plt.figure(figsize=A4)
        fig.text(0.07, 0.97, "Coarse rank of the truth, gate, texture / flat / water", fontsize=11, weight="bold", va="top")
        pdf_fig_stack(fig, [F["rank_gate"], F["conditions"]], plt)
        pdf.savefig(fig)
        plt.close(fig)
        tables = [fmt_group_rows(R["texture_table"]), fmt_group_rows(R["flat_table"]), fmt_group_rows(R["water_table"]), fmt_group_rows(R["tu_table"])]
        fig = plt.figure(figsize=A4)
        fig.text(0.07, 0.97, "Conditions: night / fog / day, polarity, texture, flat and water map windows", fontsize=11, weight="bold", va="top")
        pdf_fig_stack(fig, [F["tu"], F["polarity"]], plt, top=0.945)
        y = 0.50
        for cap, tbl in zip(("texture tag (pan)", "flat share of the map window (pan)", "dark + flat water proxy (pan)", "Thermal-UAV day / night / night+fog"), tables):
            fig.text(0.07, y, cap, fontsize=7.6, weight="bold", va="top")
            y = draw_table(fig, tbl, y - 0.016)
        for ln in textwrap.wrap("Not tested on our data (single-date maps, no high-altitude / no seam / no cloud frames): cloud in the map, seasonal change, patch seams (scene A covers no dev frame), altitude >= 1000 m. "
                                "In the pipeline: CORAL statistics + polarity search + CFOG rerank (appearance), the gate (declines weak evidence), adaptive map level (altitude). "
                                f"Flat/featureless windows: none in the dev set (largest flat share of a window {R['flat_max']:.1%}).", 112):
            fig.text(0.07, y, ln, fontsize=7.4, va="top")
            y -= 0.0155
        pdf.savefig(fig)
        plt.close(fig)
        for typ, f_ in examples:
            pdf.savefig(f_)
            plt.close(f_)
        ft = R["fail_table"]
        rows = []
        for r in ft.to_dict("records"):
            parts = textwrap.wrap(r["cause"], 44) or [""]
            rows.append([r["id"], f"{r['agl']:.0f}", r["tex"], r["rank"], "y" if r["verified"] else "n", r["inliers"], f"{r['P']:.2f}", LABEL.get(r["outcome"], r["outcome"]).replace("declined: ", "dec: "), parts[0]])
            rows += [["", "", "", "", "", "", "", "", p_] for p_ in parts[1:]]
        mit = ["Mitigations / next steps:"] + ["- " + m for m in R["mitigations"]]
        fig = plt.figure(figsize=A4)
        fig.text(0.07, 0.97, "Top failures (ids only) and next steps", fontsize=11, weight="bold", va="top")
        y = draw_table(fig, (["frame", "AGL", "tex", "rank", "ver", "inl", "P", "outcome", "cause"], rows, [8, 4, 6, 5, 3, 4, 5, 21, 44]), 0.945)
        for p in mit:
            for ln in textwrap.wrap(p, 112):
                fig.text(0.07, y, ln, fontsize=7.4, va="top")
                y -= 0.0152
            y -= 0.006
        pdf.savefig(fig)
        plt.close(fig)


def pdf_fig_stack(page, figs: list, plt, top: float = 0.945, height: float = 0.30):
    """Draw already built matplotlib figures one under the other on a page (rendered to an image so no artist is shared between figures)."""
    import io

    from PIL import Image
    y = top
    for f_ in figs:
        buf = io.BytesIO()
        f_.savefig(buf, format="png", dpi=170)
        im = Image.open(buf)
        w = 0.88 * f_.get_figwidth() / 8.27
        h = w * im.height / im.width * (8.27 / 11.69)
        ax = page.add_axes([0.06, y - h, w, h])
        ax.imshow(im)
        ax.axis("off")
        y -= h + 0.01


# ---- main ----------------------------------------------------------------------------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", default="outputs/benchmark/serve_pan_N30_mixs0/ideaforge_dev")
    ap.add_argument("--bench-colour", default="outputs/benchmark/serve_old_N30/ideaforge_dev")
    ap.add_argument("--tu", default="outputs/benchmark/TU_ee30/thermal_dev_every3")
    ap.add_argument("--serve", default="submission/runs/pan/e2e_final")
    ap.add_argument("--gate", default="submission/models/gate.joblib")
    ap.add_argument("--map-gray", default="data/processed/maps/ideaforge_pan_b/map_gray.tif")
    ap.add_argument("--map-epsg", type=int, default=32643)
    ap.add_argument("--evidence")
    ap.add_argument("--out-dir", default="submission/midterm/evidence")
    ap.add_argument("--no-examples", action="store_true")
    a = ap.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    log = lambda s: print(s, flush=True)                                      # noqa: E731
    bench, tu_dir, serve = ROOT / a.bench, ROOT / a.tu, ROOT / a.serve

    d, cfg = load_run(bench)
    d = classify(apply_shipped_gate(d, cfg, ROOT / a.gate))
    d = add_map_stats(d, ROOT / a.map_gray, a.map_epsg)
    alt = pd.read_csv(serve / "dataset_subset.csv").set_index("filename").alt
    d["hband"] = d.name.map(alt).fillna(d.agl).map(harness_band)
    d["flat_bin"] = pd.cut(d.flat_frac, [b[0] for b in FLAT_BINS] + [FLAT_BINS[-1][1]], labels=FLAT_LABELS, right=False).astype(object)
    d["fflat_bin"] = pd.cut(d.img_flat_frac, [0, 0.01, 0.03, 1.0], labels=["<1 %", "1-3 %", ">=3 %"], right=False).astype(object)
    d["water_bin"] = np.where(d.dark_flat_frac >= 0.20, "water proxy >= 20 %", "no water proxy")
    dc, cfg_c = load_run(ROOT / a.bench_colour)
    dc = classify(apply_shipped_gate(dc, cfg_c, ROOT / a.gate))
    tu, _ = load_run(tu_dir)
    log(f"pan: {len(d)} frames, {d.attrs['gate']}; outcomes {d.outcome.value_counts().to_dict()}")

    fail = d[d.outcome.isin(["wrong", "gate_caution", "unverified", "wrong_candidate", "coarse_miss"])].copy()
    fail["rank_o"] = fail.outcome.map({o: i for i, o in enumerate(["wrong", "coarse_miss", "gate_caution", "unverified", "wrong_candidate"])})
    fail = fail.sort_values(["rank_o", "E_ship", "name"], ascending=[True, False, True])
    shown = pd.concat([fail[fail.outcome == o].head(8 if o != "wrong" else 99) for o in ("wrong", "coarse_miss", "gate_caution", "unverified", "wrong_candidate")])
    ft = pd.DataFrame([{"id": r["name"][:8], "agl": r.agl, "tex": r.texture_tag, "rank": (int(r.gt_hit_rank) if np.isfinite(r.gt_hit_rank) else ">745"), "verified": bool(r.v_verified),
                        "inliers": int(r.v_inliers) if np.isfinite(r.v_inliers) else 0, "P": r.p_ship, "outcome": r.outcome, "cause": cause_of(r)} for _, r in shown.iterrows()])
    flat_hi = d[d.flat_frac >= 0.20]
    R = {"paths": {"bench": a.bench, "serve": a.serve}, "pan": d, "colour": dc, "fail_table": ft,
         "serve_table": harness_outcome_table(serve / "results.csv", serve / "score.json"),
         "band_table": table_by(d, "hband", [b[0] for b in BANDS]), "agl_table": table_by(d, "alt_band", ["<=125", "125-150", "150-200", "200-300", ">300"]),
         "texture_table": table_by(d, "texture_tag", ["low", "medium", "high"]), "flat_table": table_by(d, "flat_bin", FLAT_LABELS),
         "water_table": table_by(d, "water_bin", ["no water proxy", "water proxy >= 20 %"]), "tu_table": tu_table(tu),
         "share_pan": float(np.where(d.ans_ship, d.points_if_answered, 0).sum() / (10 * len(d))), "share_colour": float(np.where(dc.ans_ship, dc.points_if_answered, 0).sum() / (10 * len(dc))),
         "flat_n": len(flat_hi), "flat_declined": int((~flat_hi.ans_ship).sum()), "flat_wrong": int((flat_hi.ans_ship & (flat_hi.points_if_answered <= -20)).sum()),
         "flat_max": float(d.flat_frac.max()), "flat_med": float(d.flat_frac.median()), "water_n": int((d.dark_flat_frac >= 0.20).sum()),
         "miss_n": int((d.outcome == "coarse_miss").sum()), "miss_low": int(((d.outcome == "coarse_miss") & (d.alt_band == "<=125")).sum()),
         "pol_pan": float((d.best_polarity == 1).mean()), "pol_colour": float((dc.best_polarity == 1).mean()),
         "polv_pan": float((d.v_polarity == 1).mean()), "polv_colour": float((dc.v_polarity == 1).mean()), "frameflat_table": table_by(d, "fflat_bin", ["<1 %", "1-3 %", ">=3 %"]), "mitigations": MITIGATIONS}
    R["band_table"]["group"] = R["band_table"]["group"].astype(str)
    evidence = None
    if a.evidence:
        ev = Path(a.evidence)
        evidence = {"table": harness_outcome_table(ev / "results.csv", ev / "score.json"), "agreement": agreement(ev / "results.csv", serve / "results.csv")}
    F = figures(R, plt)
    note = ""
    examples = []
    if not a.no_examples:
        k = {"coarse_miss": 3, "unverified": 2, "gate_caution": 3, "wrong": 2, "wrong_candidate": 2}
        rows = pick_examples(d, k)
        examples = example_panels(rows, bench, plt, log)
        note = ("Example panels (PDF): chosen by a fixed rule, not by hand: within each outcome type the frames are sorted by the shipped gate's expected score E and the frames at the 1/(k+1)..k/(k+1) "
                "quantiles of that order are shown (k = 3 coarse miss, 2 unverified, 3 gate caution, 2 wrong, 2 wrong candidate). Each row: normalised frame | map around the truth (green box = footprint, star = truth, "
                "numbers = the run's 10 final candidates) | DINOv2 coarse score map before the CFOG rerank, recomputed on the CPU in PyTorch fp32 (so its peaks can sit a cell away from the TensorRT run's) | numbers of the run. ")
        note += "Chosen frames: " + ", ".join(f"{r['name'][:8]} ({r.outcome})" for _, r in rows.iterrows()) + "."
    else:
        note = "Example panels were skipped (--no-examples)."
    md = build_text(R, evidence, note)
    (out / "failure_analysis.md").write_text(md)
    render_pdf(out / "failure_analysis.pdf", R, F, examples, evidence, plt, md)
    log(f"wrote {out / 'failure_analysis.md'} and {out / 'failure_analysis.pdf'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
