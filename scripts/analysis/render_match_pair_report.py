"""Paired report of two bench runs on the same frames: run A (P'(high), pprime_f985_high) vs run B (P'(high) + render match,
pprime_f985_render_match_best_high), on several frame sets, per altitude band.

    PYTHONPATH=. python scripts/analysis/render_match_pair_report.py --a outputs/runs/<run A> --b outputs/runs/<run B> \
        --meta data/processed/high_altitude_meta.parquet [--split render_match_split.csv] [--out outputs/render_match_pair]

Frame sets (each frame scored as in its run; nothing is chosen on a set):
  all      every frame of both runs (the runs must cover the same frames)
  heldout  the standard high-altitude held-out set: 30 of the 87 blocks of 500 m (the meta table's region_group), the first 30 of
           numpy.random.default_rng(0).permutation(sorted blocks) = 140 frames. RECONSTRUCTED: the original list (nano_t8k's
           scripts/local_t8k/high_alt_split.csv, docs/LOCAL_T8K_FUSEDW_GATES.md "30 of 87 500 m blocks (140 frames) ... seed 0") was never
           committed; this is the one recipe of the ones tried that gives 140 frames.
  render_match_dev / render_match_test   the render-match notebook's split (PR #39, the PR #39 testing notebook (docs/RENAMES.md): 332 dev / 168 test) when --split
                     is given (a CSV filename, split).

Per set and band (scripts/analysis/precision_offline.BANDS: 100-600, 600-1200, 1200-2000, 2000+, and all), for A and B:
  points (gate2 in the run: each run's own answers), perfect gate (sum over frames with a position of max(points_if_answered, 0)), answered,
  wrong (answered with points < 0), within 1 sigma (% of frames with a position, err_sigma <= 1), verify time t_verify median / p95 / max (s);
  paired: frames gained / lost (points B - A > 0 / < 0, count and points), net; for B the view of the kept check (sig_v_render_match: photo /
  canvas) over frames with a verified best candidate (verify_best set) and over answered frames.
Writes <out>/pair_<set>.csv and <out>/report.md; prints the markdown. The truth is used only to score.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from geoloc.eval.renamed_columns import (
    upgrade,  # old runs' column names (docs/RENAMES.md)
)

HELDOUT_SEED, HELDOUT_BLOCKS = 0, 30


def heldout_blocks(region_group: pd.Series) -> set:
    """The 30 held-out 500 m blocks (see the module docstring)."""
    blocks = sorted(pd.unique(region_group))
    return set(np.random.default_rng(HELDOUT_SEED).permutation(blocks)[:HELDOUT_BLOCKS])


def load_run(run: Path) -> pd.DataFrame:
    return upgrade(pd.read_parquet(Path(run) / "per_image.parquet")).set_index("filename")


def bands(alt: pd.Series) -> pd.Series:
    from precision_offline import BAND_NAMES, BANDS
    out = pd.Series(index=alt.index, dtype=object)
    for name, (lo, hi) in zip(BAND_NAMES, BANDS):
        out[(alt >= lo) & (alt < hi)] = name
    return out


def one(df: pd.DataFrame) -> dict:
    pos = df.has_position.astype(bool)
    ans = df.answered.astype(bool)
    t = pd.to_numeric(df.t_verify, errors="coerce").dropna()
    return {"points": float(df.points.sum()), "perfect_gate": float(np.maximum(df.points_if_answered[pos], 0).sum()),
            "answered": int(ans.sum()), "wrong": int((ans & (df.points < 0)).sum()),
            "within_1sigma_pct": float(100 * (df.err_sigma[pos] <= 1).mean()) if pos.any() else float("nan"),
            "t_verify_med_s": float(t.median()) if len(t) else float("nan"),
            "t_verify_p95_s": float(t.quantile(0.95)) if len(t) else float("nan"), "t_verify_max_s": float(t.max()) if len(t) else float("nan")}


def views(df: pd.DataFrame) -> dict:
    """The kept check's view in run B (sig_v_render_match; absent when render match is off)."""
    v = pd.to_numeric(df.get("sig_v_render_match", pd.Series(np.nan, index=df.index)), errors="coerce")
    best = df.verify_best.notna()
    ans = df.answered.astype(bool)
    return {"kept_photo": int((best & (v == 1)).sum()), "kept_canvas": int((best & (v == 0)).sum()),
            "answered_photo": int((ans & (v == 1)).sum()), "answered_canvas": int((ans & (v == 0)).sum())}


def pair_table(A: pd.DataFrame, B: pd.DataFrame) -> pd.DataFrame:
    """One row per band (+ all) of the paired comparison of A and B (same index)."""
    rows = []
    band = bands(A.alt)
    for name, idx in [("all", A.index)] + [(b, band.index[band == b]) for b in pd.unique(band.dropna())]:
        a, b = A.loc[idx], B.loc[idx]
        d = b.points - a.points
        r = {"band": name, "n": len(idx)}
        r.update({f"{k}_a": v for k, v in one(a).items()})
        r.update({f"{k}_b": v for k, v in one(b).items()})
        r.update({"gained": int((d > 0).sum()), "gained_pts": float(d[d > 0].sum()), "lost": int((d < 0).sum()),
                  "lost_pts": float(d[d < 0].sum()), "net": float(d.sum())})
        r.update({f"{k}_b": v for k, v in views(b).items()})
        rows.append(r)
    order = {"all": 0, "100-600": 1, "600-1200": 2, "1200-2000": 3, "2000+": 4}
    return pd.DataFrame(rows).sort_values("band", key=lambda s: s.map(order)).reset_index(drop=True)


def frame_sets(index: pd.Index, meta: pd.DataFrame, split: pd.DataFrame | None) -> dict:
    sets = {"all": index}
    rg = meta.set_index("filename").region_group.reindex(index)
    hb = heldout_blocks(meta.region_group)
    sets["heldout"] = index[rg.isin(hb).to_numpy()]
    if split is not None:
        s = split.set_index("filename").split.reindex(index)
        for k in sorted(pd.unique(s.dropna())):
            sets[f"render_match_{k}"] = index[(s == k).to_numpy()]
    return sets


def markdown(name: str, t: pd.DataFrame) -> str:
    def f(v, nd=0):
        return "" if pd.isna(v) else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))
    lines = [f"### {name} (n {int(t.n.iloc[0])})", "",
             ("| band | n | points A / B | perfect gate A / B | answered A / B | wrong A / B | within 1σ % A / B | gained / lost (pts) | net "
              "| B kept photo / canvas (answered) | t_verify med / p95 / max s A | B |"),
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in t.iterrows():
        lines.append(f"| {r.band} | {r.n} | {f(r.points_a)} / {f(r.points_b)} | {f(r.perfect_gate_a)} / {f(r.perfect_gate_b)} | "
                     f"{r.answered_a} / {r.answered_b} | {r.wrong_a} / {r.wrong_b} | {f(r.within_1sigma_pct_a, 1)} / {f(r.within_1sigma_pct_b, 1)} | "
                     f"{r.gained} (+{f(r.gained_pts)}) / {r.lost} ({f(r.lost_pts)}) | {f(r.net)} | "
                     f"{r.kept_photo_b} / {r.kept_canvas_b} ({r.answered_photo_b} / {r.answered_canvas_b}) | "
                     f"{f(r.t_verify_med_s_a, 2)} / {f(r.t_verify_p95_s_a, 2)} / {f(r.t_verify_max_s_a, 2)} | "
                     f"{f(r.t_verify_med_s_b, 2)} / {f(r.t_verify_p95_s_b, 2)} / {f(r.t_verify_max_s_b, 2)} |")
    return "\n".join(lines)


def report(a: Path, b: Path, meta: pd.DataFrame, split: pd.DataFrame | None, out: Path | None) -> str:
    A, B = load_run(a), load_run(b)
    if set(A.index) != set(B.index):
        raise SystemExit(f"the runs cover different frames: {len(set(A.index) ^ set(B.index))} differ")
    B = B.loc[A.index]
    parts = [f"# Paired report: A = {Path(a).name}, B = {Path(b).name}", "",
             "Points with each run's own gate (gate2 in the run). Kaggle runs compare only with each other."]
    for name, idx in frame_sets(A.index, meta, split).items():
        t = pair_table(A.loc[idx], B.loc[idx])
        parts += ["", markdown(name, t)]
        if out:
            out.mkdir(parents=True, exist_ok=True)
            t.to_csv(out / f"pair_{name}.csv", index=False)
    md = "\n".join(parts) + "\n"
    if out:
        (out / "report.md").write_text(md)
    return md


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True, type=Path, help="run A (P'(high))")
    ap.add_argument("--b", required=True, type=Path, help="run B (P'(high) + render match)")
    ap.add_argument("--meta", required=True, type=Path, help="the meta table with region_group (scripts/make_high_altitude_kit.py)")
    ap.add_argument("--split", type=Path, help="CSV filename, split (the render-match notebook's dev / test)")
    ap.add_argument("--out", type=Path)
    x = ap.parse_args(argv)
    split = pd.read_csv(x.split, comment="#") if x.split else None
    print(report(x.a, x.b, pd.read_parquet(x.meta), split, x.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
