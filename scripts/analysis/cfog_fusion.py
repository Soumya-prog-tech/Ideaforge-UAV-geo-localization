"""Offline study of the CFOG fusion rule on the saved candidate pools (docs/analysis/cfog_fusion.md). CPU, read-only; no pipeline change.

    PYTHONPATH= /home/soumya/INTER_IIT/interiit15.0/.venv/bin/python scripts/analysis/cfog_fusion.py \
        --root /home/soumya/INTER_IIT/interiit15.0 \
        --run high=d975c3:configs/datasets/ideaforge_high.yaml --run high_rep=e1620b:configs/datasets/ideaforge_high.yaml \
        --run d1=ecb016:configs/datasets/ideaforge_d1.yaml --run d1_rep=75f215:configs/datasets/ideaforge_d1.yaml \
        --run syn=3b2da4:configs/datasets/syn_pokhran3.yaml --doc docs/analysis/cfog_fusion.md

Data per frame (per_image.parquet of the run): the DINOv2 pool (`dino_candidates`: rank, e, n, score, raw CFOG score `cfog`), the
fused order the run used (`cfog_order`), the verify checks (`verify_checks`: e, n, inliers, verified), sigma_m and alt.
Truth candidate = the bench definition (bench/metrics/frames.py): a candidate whose centre is within truth_candidate_sigma (8) x sigma_m of
the truth; the truth's position in a list = the first such candidate in it. Hit = a truth candidate in the list sent to verify.

Rules (each returns the list of pool candidates sent to verify, in verify order):
  a  z-fusion as served: z_dino + alpha z_cfog (alpha = the run's coarse.cfog.alpha, 2.0), z over the frame's pool
     (geoloc.coarse.cfog_rerank.zscore: a candidate CFOG could not score gets 0), stable sort, top 10
  b  the same, top 15
  c  fused top-m union DINOv2 top-N with m the largest that keeps the union at <= T (T = 10, 12; N = 3, 5, fixed in advance),
     verified in fused order
  d  rank fusion 1 / (10 + rank_dino) + alpha / (10 + rank_cfog), alpha = 1 (a priori), rank_cfog = rank of the raw CFOG score in the pool
     (unscored candidates after the scored ones), stable, top 10
  e  margin-dependent alpha: z_dino + alpha(dz) z_cfog, alpha(dz) = a_max / (1 + exp(-b (t - dz))), dz = z_dino(rank 1) - z_dino(rank 2),
     top 10. (a_max, b, t) on the grid A_MAX x B x T, fitted on one set and scored on the others only: d1 -> high, high -> d1, synthetic
     Pokhran-3 -> both. Fit objective: verify-list hits, then top-1, then the smaller a_max, b, t.
Candidates verify would check: the rule's list walked with the serve's early exit (stop at the first candidate verified with >=
EARLY_EXIT inliers), with each candidate's inliers / verified from the run's verify_checks (matched by centre). A candidate the run never
checked is unknown: the lower bound stops there, the upper bound goes on; both are reported, with the frames where they agree.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

EARLY_EXIT = 40
A_MAX = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0)
B = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
T = tuple(round(0.1 * i, 1) for i in range(31))          # 0.0 .. 3.0
RANK_K = 10.0
LIST_N = 10


def md(t: pd.DataFrame) -> str:
    cols = [str(c) for c in t.columns]
    rows = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    rows += ["| " + " | ".join(str(v) for v in r) + " |" for r in t.itertuples(index=False)]
    return "\n".join(rows)


def put_section(doc: Path, key: str, body: str) -> None:
    """Replace the text between <!-- KEY:start --> and <!-- KEY:end --> in doc (append the block if missing)."""
    a, b = f"<!-- {key}:start -->", f"<!-- {key}:end -->"
    text = doc.read_text() if doc.exists() else ""
    block = f"{a}\n{body}\n{b}"
    text = text[:text.index(a)] + block + text[text.index(b) + len(b):] if (a in text and b in text) else text.rstrip() + "\n\n" + block + "\n"
    doc.write_text(text)


# ---------------------------------------------------------------- frames

def zscore(x) -> np.ndarray:
    from geoloc.coarse.cfog_rerank import zscore as z
    return z(np.asarray(x, float))


class Pool:
    """One frame's DINOv2 pool (in DINOv2 rank order) with the truth marks and the run's verify checks."""

    def __init__(self, name, alt, cands, truth_ok, checks, served_order):
        self.name, self.alt = name, float(alt)
        self.score = np.array([c["score"] for c in cands], float)
        self.cfog = np.array([np.nan if c.get("cfog") is None else c["cfog"] for c in cands], float)
        self.en = np.array([[c["e"], c["n"]] for c in cands], float).reshape(-1, 2)
        self.truth = np.asarray(truth_ok, bool)
        self.checks = checks                                   # {(e, n): (inliers, verified)}
        self.served = served_order                             # the run's fused order (pool indices) or None
        self.z_dino = zscore(self.score) if len(cands) else np.zeros(0)
        self.z_cfog = zscore(self.cfog) if len(cands) else np.zeros(0)
        self.dz = float(self.z_dino[0] - self.z_dino[1]) if len(cands) > 1 else math.inf

    def __len__(self):
        return len(self.score)


def load(root: Path, ref: str, ds_yaml: str) -> tuple[list, dict]:
    """The pools of one run and its settings (alpha, k_sigma, epsg)."""
    from geoloc.geometry.crs import latlon_to_utm
    hits = sorted((root / "outputs/runs").glob(f"*{ref}"))
    if len(hits) != 1:
        raise SystemExit(f"run {ref}: {len(hits)} folders match")
    cfg = yaml.safe_load((hits[0] / "config.yaml").read_text())
    ds = yaml.safe_load((root / ds_yaml).read_text())
    man = json.loads(((root / ds["preprocess"]).resolve() / "map/manifest.json").read_text())
    epsg, k_sigma = int(man["epsg"]), float(ds.get("truth_candidate_sigma", 8))
    meta = pd.read_csv(root / ds["metadata"]).set_index("filename")
    df = pd.read_parquet(hits[0] / "per_image.parquet")
    pools = []
    for _, r in df.iterrows():
        cands = json.loads(r["dino_candidates"]) if isinstance(r["dino_candidates"], str) and r["dino_candidates"] else []
        cands = sorted(cands, key=lambda c: int(c["rank"]))
        m = meta.loc[r["filename"]]
        te, tn, _ = latlon_to_utm(float(m["lat_gtruth"]), float(m["lon_gtruth"]), epsg=epsg)
        rad = k_sigma * float(r["sigma_m"])
        ok = [math.hypot(c["e"] - float(te), c["n"] - float(tn)) <= rad for c in cands]
        checks = {}
        for c in (json.loads(r["verify_checks"]) if isinstance(r.get("verify_checks"), str) and r["verify_checks"] else []):
            checks[(float(c["e"]), float(c["n"]))] = (int(c["inliers"]), bool(c["verified"]))
        order = r.get("cfog_order")
        order = json.loads(order) if isinstance(order, str) and order else (list(order) if order is not None and len(order) else None)
        pools.append(Pool(r["filename"], r["alt"], cands, ok, checks, None if order is None else [int(i) - 1 for i in order]))
    return pools, {"alpha": float(cfg["coarse"]["cfog"]["alpha"]), "k_sigma": k_sigma, "epsg": epsg, "run": hits[0].name,
                   "dino_truth_rank": df.dino_truth_rank.to_numpy(float), "cfog_truth_rank": df.cfog_truth_rank.to_numpy(float)}


# ---------------------------------------------------------------- rules

def fused_order(p: Pool, alpha: float) -> np.ndarray:
    return np.argsort(-(p.z_dino + alpha * p.z_cfog), kind="stable")


def rule_z(p: Pool, alpha: float, n: int = LIST_N) -> list:
    return list(fused_order(p, alpha)[:n])


def rule_union(p: Pool, alpha: float, total: int, n_dino: int) -> list:
    """Fused top-m union DINOv2 top-N, m the largest with |union| <= total, in fused order."""
    order = list(fused_order(p, alpha))
    dino = set(range(min(n_dino, len(p))))
    chosen = set()
    for i in order:
        if len(chosen | {i} | dino) > total:
            break
        chosen.add(i)
    keep = chosen | dino
    return [i for i in order if i in keep]


def cfog_ranks(p: Pool) -> np.ndarray:
    """1-based rank of each candidate's raw CFOG score in the pool (unscored after scored; ties by DINOv2 rank)."""
    key = np.where(np.isfinite(p.cfog), -p.cfog, np.inf)
    order = np.argsort(key, kind="stable")
    r = np.empty(len(p), int)
    r[order] = np.arange(1, len(p) + 1)
    return r


def rule_rank(p: Pool, alpha: float = 1.0, n: int = LIST_N) -> list:
    rd = np.arange(1, len(p) + 1)
    s = 1.0 / (RANK_K + rd) + alpha / (RANK_K + cfog_ranks(p))
    return list(np.argsort(-s, kind="stable")[:n])


def margin_alpha(dz: float, a_max: float, b: float, t: float) -> float:
    if not math.isfinite(dz):
        return 0.0
    return a_max / (1.0 + math.exp(-b * (t - dz)))


def rule_margin(p: Pool, a_max: float, b: float, t: float, n: int = LIST_N) -> list:
    return list(fused_order(p, margin_alpha(p.dz, a_max, b, t))[:n])


# ---------------------------------------------------------------- scoring

def position(p: Pool, lst: list) -> float:
    """1-based position of the first truth candidate in lst (NaN = none)."""
    return next((float(k) for k, i in enumerate(lst, 1) if p.truth[i]), math.nan)


def checks_needed(p: Pool, lst: list) -> tuple[int, int]:
    """(lower, upper) number of candidates verify checks on lst with the early exit, from the run's saved checks."""
    lo = hi = 0
    lo_done = False
    for i in lst:
        c = p.checks.get((float(p.en[i, 0]), float(p.en[i, 1])))
        if not lo_done:
            lo += 1
        hi += 1
        if c is None:
            lo_done = True                    # unknown: the lower bound assumes it would have stopped the loop
            continue
        if c[1] and c[0] >= EARLY_EXIT:
            break
    return lo, hi


def evaluate(pools: list, lists: list) -> dict:
    pos = np.array([position(p, lst) for p, lst in zip(pools, lists)])
    ch = np.array([checks_needed(p, lst) for p, lst in zip(pools, lists)]).reshape(-1, 2)
    return {"pos": pos, "hit": np.isfinite(pos), "top1": pos == 1, "checks_lo": ch[:, 0], "checks_hi": ch[:, 1]}


def fit_margin(pools: list) -> tuple:
    """(a_max, b, t) on the grid maximising hits, then top-1; ties -> the smaller a_max, b, t."""
    best, arg = None, None
    for a in A_MAX:
        for b in B:
            for t in T:
                pos = np.array([position(p, rule_margin(p, a, b, t)) for p in pools])
                key = (int(np.isfinite(pos).sum()), int((pos == 1).sum()))
                if best is None or key > best:
                    best, arg = key, (a, b, t)
                if a == 0.0:
                    break                     # alpha = 0 for every b, t
            if a == 0.0:
                break
    return arg, best


# ---------------------------------------------------------------- report

def ceiling(label: str, pools: list, alpha: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Frames with the truth in the DINOv2 pool but not in the served list, and the reverse (brought in from DINOv2 rank > 10)."""
    miss, brought = [], []
    for p in pools:
        if not len(p):
            continue
        order = fused_order(p, alpha)
        dr = position(p, list(range(len(p))))
        fr = position(p, list(order))
        cr = position(p, list(np.argsort(cfog_ranks(p), kind="stable")))
        row = {"set": label, "frame": short(p.name, 12), "alt (m)": round(p.alt), "DINOv2 rank": dr, "fused rank": fr, "raw CFOG rank": cr,
               "dz = z1 - z2": f"{p.dz:.2f}"}
        if math.isfinite(dr) and not fr <= LIST_N:
            miss.append(row)
        if math.isfinite(dr) and dr > LIST_N and fr <= LIST_N:
            brought.append(row)
    return pd.DataFrame(miss), pd.DataFrame(brought)


def short(name: str, n: int = 8) -> str:
    """A short frame id: the first n characters of the stem, or its number for the synthetic frames (syn_pokhran3_000123 -> s000123)."""
    stem = Path(name).stem
    return "s" + stem.rsplit("_", 1)[-1] if stem.startswith("syn_") else stem[:n]


def summary_row(label: str, rule: str, ev: dict, base: dict, pools: list) -> dict:
    n = len(pools)
    g = np.flatnonzero(ev["hit"] & ~base["hit"])
    lo = np.flatnonzero(~ev["hit"] & base["hit"])
    agree = ev["checks_lo"] == ev["checks_hi"]
    mpos = ev["pos"][ev["hit"]]
    return {"set": label, "rule": rule, "n": n, "in verify list": f"{int(ev['hit'].sum())} ({100 * ev['hit'].mean():.1f} %)",
            "top-1": f"{int(ev['top1'].sum())} ({100 * ev['top1'].mean():.1f} %)",
            "mean position (hits)": f"{mpos.mean():.2f}" if len(mpos) else "-",
            "checks: mean lower / upper": f"{ev['checks_lo'].mean():.2f} / {ev['checks_hi'].mean():.2f}",
            "frames with exact checks": int(agree.sum()),
            "gained vs a": ", ".join(f"{short(pools[i].name)} ({round(pools[i].alt)} m)" for i in g) or "-",
            "lost vs a": ", ".join(f"{short(pools[i].name)} ({round(pools[i].alt)} m)" for i in lo) or "-"}


def fixed_rules(alpha: float) -> dict:
    return {"a  z-fusion, top 10": lambda p: rule_z(p, alpha, 10),
            "b  z-fusion, top 15": lambda p: rule_z(p, alpha, 15),
            "c  fused ∪ DINOv2 top-3, total 10": lambda p: rule_union(p, alpha, 10, 3),
            "c  fused ∪ DINOv2 top-5, total 10": lambda p: rule_union(p, alpha, 10, 5),
            "c  fused ∪ DINOv2 top-3, total 12": lambda p: rule_union(p, alpha, 12, 3),
            "c  fused ∪ DINOv2 top-5, total 12": lambda p: rule_union(p, alpha, 12, 5),
            "d  rank fusion, alpha 1, top 10": lambda p: rule_rank(p, 1.0, 10)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(REPO))
    ap.add_argument("--run", action="append", required=True, help="label=run:dataset.yaml; labels: high*, d1*, syn* (the site of a set)")
    ap.add_argument("--doc", default=None)
    a = ap.parse_args(argv)
    root = Path(a.root)
    sets = {}
    for spec in a.run:
        label, rest = spec.split("=", 1)
        ref, ds = rest.split(":")
        sets[label] = load(root, ref, ds)
    site = lambda lab: lab.split("_")[0]
    out = []
    # served order and the bench's truth ranks are reproduced from the saved numbers
    chk = []
    for lab, (pools, s) in sets.items():
        same = [p.served is not None and list(fused_order(p, s["alpha"])[:len(p.served)]) == p.served[:len(p)] for p in pools if len(p)]
        dr = np.array([position(p, list(range(len(p)))) for p in pools])
        fr = np.array([position(p, rule_z(p, s["alpha"], len(p))) for p in pools])
        eq = lambda x, y: int(np.sum((x == y) | (np.isnan(x) & np.isnan(y))))
        chk.append({"set": lab, "run": s["run"][-6:], "frames": len(pools), "frames with a pool": sum(len(p) > 0 for p in pools),
                    "alpha": s["alpha"], "served order reproduced": f"{sum(same)} / {len(same)}",
                    "DINOv2 truth rank = bench": f"{eq(dr, s['dino_truth_rank'])} / {len(pools)}",
                    "fused truth rank = bench": f"{eq(fr, s['cfog_truth_rank'])} / {len(pools)}"})
    out += ["### Check: the saved numbers reproduce the run\n", md(pd.DataFrame(chk)), ""]
    # 0. ceiling
    for lab, (pools, s) in sets.items():
        miss, brought = ceiling(lab, pools, s["alpha"])
        n_pool = sum(np.isfinite(position(p, list(range(len(p))))) for p in pools)
        out += [f"### 0. Ceiling, {lab} ({s['run'][-6:]}): truth in the DINOv2 pool {n_pool} of {len(pools)}; not in the verify list "
                f"(fused top 10) {len(miss)}; brought into the top 10 from DINOv2 rank > 10: {len(brought)}\n",
                md(miss) if len(miss) else "(none)", "", "Brought in:\n", md(brought) if len(brought) else "(none)", ""]
    # 1-2. fixed rules
    rows = []
    for lab, (pools, s) in sets.items():
        base = evaluate(pools, [rule_z(p, s["alpha"], 10) for p in pools])
        for name, f in fixed_rules(s["alpha"]).items():
            rows.append(summary_row(lab, name, evaluate(pools, [f(p) for p in pools]), base, pools))
    # e. margin alpha, fitted on one site, scored on the others
    fits = []
    fit_on = {lab: sets[lab][0] for lab in sets if not lab.endswith("_rep")}
    for flab, fpools in fit_on.items():
        (am, b, t), key = fit_margin(fpools)
        fits.append({"fitted on": flab, "frames": len(fpools), "a_max": am, "b": b, "t": t, "fit-set hits / top-1": f"{key[0]} / {key[1]}"})
        for lab, (pools, s) in sets.items():
            if site(lab) == site(flab):
                continue
            base = evaluate(pools, [rule_z(p, s["alpha"], 10) for p in pools])
            ev = evaluate(pools, [rule_margin(p, am, b, t) for p in pools])
            rows.append(summary_row(lab, f"e  margin alpha (fit {flab}: {am}, {b}, {t})", ev, base, pools))
    rows = pd.DataFrame(rows).sort_values(["set", "rule"], kind="stable")
    out += ["### e. Fitted (a_max, b, t)\n", md(pd.DataFrame(fits)), "",
            "### 1-2. Rules\n", md(rows.drop(columns=["gained vs a", "lost vs a"])), "",
            "Frames gained / lost against (a) (first 8 characters of the file name, or the synthetic frame number; AGL):\n",
            md(rows[["set", "rule", "gained vs a", "lost vs a"]]), ""]
    text = "\n".join(out)
    print(text)
    if a.doc:
        put_section(Path(a.doc), "cfog_fusion", text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
