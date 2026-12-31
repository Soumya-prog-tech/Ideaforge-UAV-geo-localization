"""Tables of the coral-in-training experiment (docs/experiments/T1_nce384_coral_train.md). Reads finished outputs, never fits or runs a model.

    python scripts/coral_train_report.py e1                      # E1: LOAO R@1 per variant / seed / area, paired CI new Q4 - Q4, seed spread
    python scripts/coral_train_report.py e2                      # E2: the fresh-PCA simulation
    python scripts/coral_train_report.py e3 --a <run dir> --b <run dir> [--group area|region_group|sub_flight] [--n-boot 2000]   # E3: coarse columns of two benchmark runs, paired CI
    python scripts/coral_train_report.py weights                 # skipped steps, ||W - I||, singular values, per fit
    python scripts/coral_train_report.py rule --e3-tu A B --e3-if A B     # the decision rule (reported, not applied)

Everything is written to outputs/diagnostics/coral_train/ as .json and .md (own markdown writer: tabulate is not installed).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("outputs/diagnostics/coral_train")
ROWS = Path("outputs/t1_eval/dinov2/rows_coral_train.parquet")
SIM = Path("outputs/t1_checks/newpca")
QT = Path("outputs/query_transforms/dinov2")
Q4, NEW = "Q4", "newQ4"


def md_table(df: pd.DataFrame, fmt: str = "{:.3f}") -> str:
    cols = [df.index.name or ""] + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for i, r in df.iterrows():
        lines.append("| " + " | ".join([str(i)] + [fmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r]) + " |")
    return "\n".join(lines)


def paired_ci(a: np.ndarray, b: np.ndarray, groups: np.ndarray, n_boot: int = 2000, seed: int = 0) -> dict:
    """Mean of (b - a) over the frames with a 95 % CI from resampling whole groups (areas / region groups) with replacement."""
    d = np.asarray(b, float) - np.asarray(a, float)
    keys = np.unique(groups)
    idx = {k: np.flatnonzero(groups == k) for k in keys}
    rng = np.random.default_rng(seed)
    m = np.array([d[np.concatenate([idx[k] for k in rng.choice(keys, len(keys))])].mean() for _ in range(n_boot)])
    return {"delta": float(d.mean()), "lo": float(np.percentile(m, 2.5)), "hi": float(np.percentile(m, 97.5)), "n": int(len(d)), "groups": int(len(keys))}


# ---- E1 / E2 ---------------------------------------------------------------------------------------------

def r1_tables(rows: pd.DataFrame) -> dict:
    """R@1 (percent) per variant overall and per area; the paired CI new Q4 - Q4 per seed; the seed spread."""
    rows = rows.copy()
    rows["r1"] = rows.r1 * 100
    overall = rows.groupby("variant", sort=False).r1.mean()
    per_area = rows.pivot_table(index="area", columns="variant", values="r1", aggfunc="mean")[list(overall.index)]
    out = {"overall": overall.round(2).to_dict(), "per_area": per_area.round(1).to_dict(orient="index"), "paired": {}, "spread": {}}
    seeds = sorted({int(v.split("@s")[1]) for v in overall.index if "@s" in v})
    for s in seeds:
        a = rows[rows.variant == f"{Q4}@s{s}"].set_index("name")
        b = rows[rows.variant == f"{NEW}@s{s}"].set_index("name")
        j = a.r1.to_frame("a").join(b.r1.to_frame("b"), how="inner").join(a.area.rename("area"))
        out["paired"][f"{NEW}@s{s} - {Q4}@s{s}"] = paired_ci(j.a.to_numpy(), j.b.to_numpy(), j.area.astype(str).to_numpy())
    # new Q4 minus Q4 with both seeds averaged inside each frame (one number for the decision rule)
    if len(seeds) > 1:
        a = rows[rows.variant.str.startswith(Q4 + "@")].groupby("name").r1.mean()
        b = rows[rows.variant.str.startswith(NEW + "@")].groupby("name").r1.mean()
        ar = rows.drop_duplicates("name").set_index("name").area
        j = pd.concat([a.rename("a"), b.rename("b"), ar], axis=1).dropna()
        out["paired"][f"{NEW} - {Q4} (seeds averaged)"] = paired_ci(j.a.to_numpy(), j.b.to_numpy(), j.area.astype(str).to_numpy())
        for base in ("nce_place_384", Q4, NEW):
            v = [overall[f"{base}@s{s}"] for s in seeds if f"{base}@s{s}" in overall.index]
            out["spread"][base] = {"by_seed": [round(x, 2) for x in v], "abs_diff": round(float(max(v) - min(v)), 2)}
    return out


def cmd_e1(a) -> int:
    rows = pd.read_parquet(a.rows)
    t = r1_tables(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "e1.json").write_text(json.dumps(t, indent=1))
    ov = pd.DataFrame({"R@1 %": t["overall"]})
    ov.index.name = "variant"
    pa = pd.DataFrame(t["per_area"]).T
    pa.index.name = "area"
    pr = pd.DataFrame(t["paired"]).T
    pr.index.name = "pair"
    sp = pd.DataFrame(t["spread"]).T
    sp.index.name = "variant"
    md = ["## E1 overall (2765 frames, LOAO)", md_table(ov, "{:.2f}"), "", "## E1 per area (R@1 %)", md_table(pa, "{:.1f}"), "",
          "## E1 paired, resampling areas (percentage points)", md_table(pr, "{:.2f}"), "", "## seed spread", md_table(sp, "{}")]
    (OUT / "e1.md").write_text("\n".join(md))
    print("\n".join(md))
    return 0


def cmd_e2(a) -> int:
    files = sorted(SIM.glob("rows_fold*_coral_train.parquet"))
    if not files:
        print("no E2 rows yet: scripts/t1_w384.py sim --coral-train")
        return 1
    rows = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    rows["r1"] = rows.r1 * 100
    ov = rows.groupby("variant", sort=False).r1.agg(["mean", "size"])
    ov.columns = ["R@1 %", "frames"]
    ov.index.name = "variant"
    pa = rows.pivot_table(index="area", columns="variant", values="r1", aggfunc="mean")
    pa.index.name = "area"
    A = rows[rows.variant == f"{Q4}@s0"].set_index("name")
    B = rows[rows.variant == f"{NEW}@s0"].set_index("name")
    j = A.r1.to_frame("a").join(B.r1.to_frame("b"), how="inner").join(A.area.rename("area"))
    ci = paired_ci(j.a.to_numpy(), j.b.to_numpy(), j.area.astype(str).to_numpy())
    md = ["## E2 fresh PCA per held-out area (R@1 %)", md_table(ov, "{:.2f}"), "", md_table(pa, "{:.1f}"), "",
          f"newQ4 - Q4 (seed 0), areas resampled: {ci['delta']:+.2f} pts [{ci['lo']:+.2f}, {ci['hi']:+.2f}] over {ci['n']} frames, {ci['groups']} areas"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "e2.md").write_text("\n".join(md))
    (OUT / "e2.json").write_text(json.dumps({"overall": ov["R@1 %"].round(2).to_dict(), "paired": ci}, indent=1))
    print("\n".join(md))
    return 0


# ---- E3 --------------------------------------------------------------------------------------------------

def coarse_frame_table(run: Path) -> pd.DataFrame:
    """Per-frame coarse indicators of a benchmark run dir: top-1 within 1 / 8 sigma, a candidate within 8 sigma (top 10), truth rank <= 10, truth z."""
    p = pd.read_parquet(Path(run) / "per_image.parquet").set_index("name")
    return pd.DataFrame({
        "hit1_1s": (p.coarse_err_sigma <= 1).astype(float), "hit1_8s": (p.coarse_err_sigma <= 8).astype(float),
        "hit10_8s": (p.top10_err_sigma <= 8).astype(float), "rank_le10": (p.gt_peak_rank <= 10).astype(float),
        "z": p.gt_truth_z, "area": p.get("area", p.region_group).astype(str), "region_group": p.region_group.astype(str),
        "sub_flight": p.get("sub_flight", p.region_group).astype(str)})


def config_diff(a: Path, b: Path, sections=("coarse", "features", "prior", "window")) -> dict:
    """Leaf keys of the coarse-relevant config sections that differ between two runs (the two runs may differ only in coarse.query.stats)."""
    import yaml
    A, B = (yaml.safe_load((Path(x) / "config.yaml").read_text()) for x in (a, b))

    def flat(d, p=""):
        out = {}
        for k, x in d.items():
            out.update(flat(x, p + k + ".") if isinstance(x, dict) else {p + k: x})
        return out
    out = {}
    for sec in sections:
        fa, fb = flat(A.get(sec) or {}, sec + "."), flat(B.get(sec) or {}, sec + ".")
        for k in sorted(set(fa) | set(fb)):
            if fa.get(k) != fb.get(k):
                out[k] = [fa.get(k), fb.get(k)]
    return out


def compare_runs(a: Path, b: Path, group: str, n_boot: int = 2000) -> dict:
    A, B = coarse_frame_table(a), coarse_frame_table(b)
    j = A.join(B, lsuffix="_a", rsuffix="_b", how="inner")
    out = {"frames": int(len(j)), "a": str(a), "b": str(b), "config_diff": config_diff(a, b), "metrics": {}}
    g = j[f"{group}_a"].to_numpy()
    for m in ("hit1_1s", "hit1_8s", "hit10_8s", "rank_le10"):
        out["metrics"][m] = {"a": float(j[f"{m}_a"].mean()), "b": float(j[f"{m}_b"].mean()),
                             **{k: v for k, v in paired_ci(j[f"{m}_a"], j[f"{m}_b"], g, n_boot).items() if k in ("delta", "lo", "hi")}}
    out["metrics"]["z_median"] = {"a": float(j.z_a.median()), "b": float(j.z_b.median()), "delta": float(j.z_b.median() - j.z_a.median())}
    out["metrics"]["z_mean_paired"] = paired_ci(j.z_a.fillna(0), j.z_b.fillna(0), g, n_boot)
    return out


def cmd_e3(a) -> int:
    res = compare_runs(Path(a.a), Path(a.b), a.group, a.n_boot)
    df = pd.DataFrame({k: {c: v.get(c, np.nan) for c in ("a", "b", "delta", "lo", "hi")} for k, v in res["metrics"].items() if "a" in v}).T
    df.index.name = "metric"
    md = [f"## E3 {a.name}: a = {a.a}", f"b = {a.b}; {res['frames']} frames; CI resamples {a.group}s ({a.n_boot} resamples)", f"coarse-config differences a -> b: {res['config_diff']}", "", md_table(df, "{:.4f}")]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"e3_{a.name}.json").write_text(json.dumps(res, indent=1))
    (OUT / f"e3_{a.name}.md").write_text("\n".join(md))
    print("\n".join(md))
    return 0


# ---- weights ---------------------------------------------------------------------------------------------

def cmd_weights(a) -> int:
    rows = []
    for d in sorted(QT.glob("nce_place_384*")):
        if not (d / "all.npz").exists() or d.name.endswith(("S1", "S2")) or "syn_ref" in d.name:
            continue
        for f in sorted(d.glob("params_*.json")):
            j = json.loads(f.read_text())
            fit = j.get("fit", {})
            tag = f.stem.split("_", 1)[1]
            z = np.load(d / ("all.npz" if tag == "all" else f"fold_{tag}.npz"))
            W = z["W"].astype(np.float64)
            sv = np.linalg.svd(W, compute_uv=False)
            rows.append({"folder": d.name, "fit": tag, "l2": j["hp"]["l2"], "skipped": fit.get("skipped", np.nan) + j.get("skipped_inner", 0) if "skipped" in fit else np.nan,
                         "steps": fit.get("steps"), "dW_fro": float(np.linalg.norm(W - np.eye(len(W)))), "b_norm": float(np.linalg.norm(z["b"])),
                         "sv_min": float(sv.min()), "sv_max": float(sv.max()), "grad_med": fit.get("grad_norm_med", np.nan), "grad_max": fit.get("grad_norm_max", np.nan),
                         "train_ce": fit["curve"][-1][1] if fit.get("curve") else np.nan})
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "weights.csv", index=False)
    summ = df.groupby("folder").agg(fits=("fit", "size"), skipped=("skipped", "sum"), dW_fro=("dW_fro", "mean"), sv_min=("sv_min", "min"), sv_max=("sv_max", "max"),
                                    grad_max=("grad_max", "max"))
    summ.index.name = "folder"
    (OUT / "weights.md").write_text(md_table(summ, "{:.4g}"))
    print(md_table(summ, "{:.4g}"))
    return 0


# ---- the decision rule -----------------------------------------------------------------------------------

def cmd_rule(a) -> int:
    e1 = json.loads((OUT / "e1.json").read_text())
    key = [k for k in e1["paired"] if "seeds averaged" in k] or list(e1["paired"])
    p = e1["paired"][key[0]]
    spread = max(v["abs_diff"] for k, v in e1["spread"].items() if k in (Q4, NEW)) if e1["spread"] else float("nan")
    out = {"E1_delta_pts": p["delta"] * 100 if abs(p["delta"]) < 1 else p["delta"], "E1_ci_lo": p["lo"], "E1_ci_hi": p["hi"]}
    d, lo = p["delta"], p["lo"]
    c1 = lo > 0
    c2 = None
    for tag in ("if",):
        f = OUT / f"e3_{tag}.json"
        if f.exists():
            m = json.loads(f.read_text())["metrics"]
            c2 = (m["hit1_8s"]["delta"] >= 0) and (m["hit10_8s"]["delta"] >= 0)
            out["E3_if"] = {"hit1_8s_delta": m["hit1_8s"]["delta"], "hit10_8s_delta": m["hit10_8s"]["delta"]}
    c3 = abs(d) > spread / 100 if spread == spread else None
    out.update({"cond1_E1_ci_above_0": bool(c1), "cond2_E3_ideaforge_not_lower": None if c2 is None else bool(c2), "cond3_larger_than_seed_spread": None if c3 is None else bool(c3),
                "seed_spread_pts": spread})
    out["wins"] = bool(c1 and c2 and c3) if None not in (c2, c3) else None
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "rule.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["e1", "e2", "e3", "weights", "rule"])
    ap.add_argument("--rows", default=str(ROWS))
    ap.add_argument("--a")
    ap.add_argument("--b")
    ap.add_argument("--group", default="area", choices=["area", "region_group", "sub_flight"])
    ap.add_argument("--n-boot", type=int, default=2000, help="e3: bootstrap resamples (default 2000)")
    ap.add_argument("--name", default="run")
    a = ap.parse_args()
    return {"e1": cmd_e1, "e2": cmd_e2, "e3": cmd_e3, "weights": cmd_weights, "rule": cmd_rule}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
