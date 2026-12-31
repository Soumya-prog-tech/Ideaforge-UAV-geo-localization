"""Write outputs/diagnostics/t1_query_transform.md from the T1 evaluation rows and fit parameters.

    uv run python scripts/t1_report.py
"""

import json
from pathlib import Path

import pandas as pd

from geoloc.coarse import qtransform as qt
from geoloc.eval.t1 import fold_table
from geoloc.eval.t1_eval import paired_r1, summarise

ENCODERS = ("dinov2", "spectradino")
ORDER = ["none", "m1", "coral_frame_s1.0", "coral_frame", "coral_pool", "ridge", "nce_cell", "nce_place"]
REF = {"dinov2": {"none": 0.7747, "m1": 0.8047}, "spectradino": {"none": 0.6116, "m1": 0.7597}}   # results_full.csv
REF_NAMES = {"dinov2": ("EXP-006", "EXP-043"), "spectradino": ("EXP-046", "EXP-046+stats=m1")}
QUICK = "outputs/benchmark/EXP-043/thermal_quick/per_image.parquet"


def md(df: pd.DataFrame, fmt: dict | None = None) -> str:
    fmt = fmt or {}
    cols = [df.index.name or ""] + list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for k, r in df.iterrows():
        out.append("| " + " | ".join([str(k)] + [(fmt.get(c, "{:.4g}").format(v) if isinstance(v, float) else str(v))
                                                  for c, v in r.items()]) + " |")
    return "\n".join(out)


def overall(rows: pd.DataFrame, variants) -> pd.DataFrame:
    s = summarise(rows).loc[variants]
    d, lo, hi, blo, bhi = [], [], [], [], []
    for v in variants:
        if v in ("m1", "none") and v == "m1":
            d.append(0.0), lo.append(0.0), hi.append(0.0), blo.append(0.0), bhi.append(0.0)
            continue
        a, b = paired_r1(rows, v), paired_r1(rows, v, block="sub_flight")
        d.append(a["delta"]), lo.append(a["lo"]), hi.append(a["hi"]), blo.append(b["lo"]), bhi.append(b["hi"])
    s.insert(1, "R@1 vs m1 (pt)", [f"{100 * x:+.1f}" for x in d])
    s.insert(2, "95% CI frames", [f"[{100 * a:+.1f}, {100 * b:+.1f}]" for a, b in zip(lo, hi)])
    s.insert(3, "95% CI sub_flights", [f"[{100 * a:+.1f}, {100 * b:+.1f}]" for a, b in zip(blo, bhi)])
    s["r1"], s["r10"], s["margin_pos"] = 100 * s.r1, 100 * s.r10, 100 * s.margin_pos
    return s.rename(columns={"r1": "R@1 %", "r10": "R@10 %", "margin_pos": "margin>0 %"})


def per_area(rows: pd.DataFrame, variants, col: str, scale: float = 100.0) -> pd.DataFrame:
    t = rows[rows.variant.isin(variants)].copy()
    if col == "margin_pos":
        t["x"] = (t.margin > 0).astype(float)
    else:
        t["x"] = t[col]
    p = t.pivot_table(index="area", columns="variant", values="x", aggfunc="mean")[variants] * scale
    p.insert(0, "frames", rows[rows.variant == "m1"].groupby("area").size())
    p.loc["all"] = [len(rows[rows.variant == "m1"])] + [100 * rows[rows.variant == v].r1.mean() if col == "r1" else
                                                         100 * (rows[rows.variant == v].margin > 0).mean() for v in variants]
    return p


def hyper(enc: str, root: Path) -> str:
    out = []
    for v in ("coral_frame", "coral_pool", "ridge", "nce_cell", "nce_place"):
        d = qt.variant_dir(enc, v, root)
        rec = {}
        for f in sorted(d.glob("params_*.json")):
            j = json.loads(f.read_text())
            k = f.stem.split("_")[1]
            rec[k] = (json.dumps(j["hp"]), j.get("val_place_ce"), j.get("val_place_ce_identity"),
                      (j.get("fit", {}).get("curve") or [[0, None]])[-1][1])
        if rec:
            out.append(f"**{v}**\n\n| fold | hyperparameters | train loss (last) | held-out placement CE | identity CE |\n|---|---|---|---|---|")
            for k, (hp, ce, ce0, tr) in sorted(rec.items(), key=lambda t: (t[0] == "all", t[0] if t[0] == "all" else int(t[0]))):
                f4 = lambda x: "-" if x is None else f"{x:.3f}"
                out.append(f"| {k} | {hp} | {f4(tr)} | {f4(ce)} | {f4(ce0)} |")
            out.append("")
    return "\n".join(out)


def main():
    ev, tr = Path("outputs/t1_eval"), Path(qt.ROOT)
    rows = {e: pd.read_parquet(ev / e / "rows.parquet") for e in ENCODERS if (ev / e / "rows.parquet").exists()}
    quick = set(pd.read_parquet(QUICK).name)
    any_rows = next(iter(rows.values()))
    folds = fold_table(any_rows.area)
    meta = any_rows[any_rows.variant == "m1"].groupby("area").agg(frames=("name", "size"), sites=("site", lambda s: ", ".join(sorted(set(x.replace("_300_ortho", "") for x in s)))),
                                                                  sub_flights=("sub_flight", "nunique"))
    meta.insert(0, "fold", [folds[a] for a in meta.index])
    L = ["# T1: learned query-side transform in the coarse stage", "",
         "Offline evaluation on `thermal_dev_every3` (2765 frames, Thermal-UAV, no locked test set), every frame scored with the "
         "transform fitted **without its own area**. Pipeline scoring reproduced exactly (all allowed rotations, whole-map window, "
         "min_map_overlap, NMS); see `docs/experiments/T1_query_transform.md` for the method.", "",
         "## Folds (leave one area out, the gate's `region_group`)", "", md(meta.sort_values("fold")), "",
         "Fold k is fitted on the other nine areas; a frame is served by its own area's fold. Hyperparameters of every variant are "
         "chosen by an inner CV over the nine training areas only (supervised: leave-one-area-out; nce_*: three area groups).", "",
         "## Sanity: the evaluator reproduces the benchmark", "",
         "R@1 (top-1 peak < 100 m) on the 466 `thermal_quick` frames, evaluator vs `results_full.csv`:", "",
         "| encoder | variant | evaluator | benchmark run | benchmark |", "|---|---|---|---|---|"]
    for e, r in rows.items():
        q = r[r.name.isin(quick)]
        for v, name in zip(("none", "m1"), REF_NAMES[e]):
            L.append(f"| {e} | {v} | {100 * q[q.variant == v].r1.mean():.2f} | {name} | {100 * REF[e][v]:.2f} |")
    L += ["", "`coral_frame_s1.0` (CORAL at full shrinkage) equals `m1` frame by frame (R@1 delta 0.0, CI [0, 0]) for both encoders."]
    for e, r in rows.items():
        v = [x for x in ORDER if x in set(r.variant)]
        L += ["", f"## {e}: overall (2765 held-out frames)", "",
              "margin = truth score minus the best placement more than 100 m from the truth (margin>0 = the truth is the best distinct place). "
              "heat_std = std of the score over allowed placements; eff_dim = effective dimension of the transformed query cells; "
              "z = (truth - mean) / std.", "",
              md(overall(r, v), {"frames": "{:.0f}"}), "",
              f"### {e}: R@1 % per held-out area", "", md(per_area(r, v, "r1"), {"frames": "{:.0f}"}), "",
              f"### {e}: share of frames with margin > 0 (%) per held-out area", "", md(per_area(r, v, "margin_pos"), {"frames": "{:.0f}"}), "",
              f"### {e}: thermal_quick subset (466 frames), R@1 / R@10 %", ""]
        q = r[r.name.isin(quick)]
        t = pd.DataFrame({"R@1 %": 100 * q.groupby("variant", sort=False).r1.mean(), "R@10 %": 100 * q.groupby("variant", sort=False).r10.mean(),
                          "margin>0 %": q.groupby("variant", sort=False).margin.apply(lambda s: 100 * float((s.dropna() > 0).mean()))}).loc[v]
        t.index.name = "variant"
        L += [md(t, {"R@1 %": "{:.2f}", "R@10 %": "{:.2f}", "margin>0 %": "{:.2f}"}), ""]
    for e in rows:
        L += [f"## {e}: fitted hyperparameters and losses per fold", "", hyper(e, tr)]
    out = Path("outputs/diagnostics/t1_query_transform.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
