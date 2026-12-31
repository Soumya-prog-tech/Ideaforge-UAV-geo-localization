"""Per-frame CFOG fusion weight:  fused_i = z_dino_i + alpha(frame) * z_cfog_i,  alpha(frame) = exp(w0 + w . phi(frame)).

phi uses ONLY the frame's own pool evidence (no altitude): CFOG margin (top-1 minus top-2 of z_cfog), CFOG spread (std of raw s_cfog),
fraction of candidates CFOG could score, DINOv2 margin (top-1 minus top-2 of z_dino), the coarse z signal, and the rank agreement of
z_dino and z_cfog over the pool. Standardised with the training frames' mean / std.

    python fit_alpha.py                     # CV on high-altitude dev (5 folds by block) to choose l2, final fit, held-out report

Training frames: high-altitude DEV only (360 frames, 100-2017 m). Not d1 dev: the fused Tungsten was trained on it, so its DINOv2 scores there are
optimistic. Held out (never seen by W or alpha): high-altitude TEST blocks (140) and d1 TEST (123).
Right place: a candidate within max(60 m, 2 cells) of the truth. Metrics: fused top-1 is the right place; the right place within the top 15
(verify's list); per altitude band. Compared with the fixed alpha 2.4976 (nano_t8k) and alpha 0 (DINOv2 only).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
A0 = 2.4976215523760366
FEATS = ["cfog_margin", "cfog_spread", "cfog_frac", "dino_margin", "coarse_z", "agree"]
TAU = 0.5


def zscore(x):
    x = np.asarray(x, float)
    out = np.zeros_like(x)
    f = np.isfinite(x)
    if f.sum() > 1 and x[f].std() > 0:
        out[f] = (x[f] - x[f].mean()) / x[f].std()
    return out


def frames(path, dataset):
    out = []
    for line in open(path):
        r = json.loads(line)
        p = r["pool"]
        if not p:
            out.append(dict(fn=r["filename"], dataset=dataset, agl=r["agl"], empty=True))
            continue
        sc = np.array([x["score"] for x in p], float)
        sf = np.array([np.nan if x["s_cfog"] is None else x["s_cfog"] for x in p], float)
        zd, zc = zscore(sc), zscore(sf)
        d = np.array([x["dist_m"] for x in p], float)
        pos = d <= max(60.0, 2 * r["cell_m"])
        top = lambda z: float(np.sort(z)[-1] - np.sort(z)[-2]) if len(z) > 1 else 0.0  # noqa: E731
        fin = np.isfinite(sf)
        agree = float(pd.Series(zd).corr(pd.Series(zc), method="spearman")) if fin.sum() > 2 else 0.0
        phi = dict(cfog_margin=top(zc), cfog_spread=float(np.nanstd(sf)) if fin.any() else 0.0, cfog_frac=float(fin.mean()),
                   dino_margin=top(zd), coarse_z=float(r["signals"].get("z") or 0.0), agree=0.0 if not np.isfinite(agree) else agree)
        out.append(dict(fn=r["filename"], dataset=dataset, agl=r["agl"], empty=False, zd=zd, zc=zc, pos=pos, **phi))
    return out


def split_labels(frs):
    d1 = pd.read_parquet(Path.home() / "interiit15.0/data/processed/ideaforge_meta.parquet").set_index("filename")
    ha = pd.read_csv(HERE / "high_alt_split.csv").set_index("filename")
    for f in frs:
        if f["dataset"] == "d1":
            f["split"], f["group"] = d1.loc[f["fn"], "split"], d1.loc[f["fn"], "region_group"]
        else:
            f["split"], f["group"] = ha.loc[f["fn"], "split"], ha.loc[f["fn"], "block"]
    return frs


def alpha_of(f, w, mu, sd):
    if w is None:
        return A0
    phi = (np.array([f[k] for k in FEATS]) - mu) / sd
    return float(np.exp(w[0] + phi @ w[1:]))


def fit(train, l2, steps=400):
    tr = [f for f in train if not f["empty"] and f["pos"].any()]
    X = np.array([[f[k] for k in FEATS] for f in tr])
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xs = torch.tensor((X - mu) / sd, dtype=torch.float64)
    w = torch.zeros(len(FEATS) + 1, dtype=torch.float64)
    w.data[0] = np.log(A0)
    w.requires_grad_(True)
    opt = torch.optim.LBFGS([w], max_iter=steps, line_search_fn="strong_wolfe")
    ZD = [torch.tensor(f["zd"]) for f in tr]
    ZC = [torch.tensor(f["zc"]) for f in tr]
    PP = [torch.tensor(f["pos"]) for f in tr]

    def closure():
        opt.zero_grad()
        a = torch.exp(w[0] + Xs @ w[1:])
        loss = 0.0
        for i in range(len(tr)):
            fu = (ZD[i] + a[i] * ZC[i]) / TAU
            loss = loss + torch.logsumexp(fu, 0) - torch.logsumexp(fu[PP[i]], 0)
        loss = loss / len(tr) + l2 * (w[1:] ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return w.detach().numpy(), mu, sd


def evaluate(fs, w=None, mu=None, sd=None, fixed=None):
    rows = []
    for f in fs:
        if f["empty"]:
            rows.append(dict(fn=f["fn"], dataset=f["dataset"], agl=f["agl"], top1=False, top15=False, has_pos=False, alpha=np.nan))
            continue
        a = fixed if fixed is not None else alpha_of(f, w, mu, sd)
        fu = f["zd"] + a * f["zc"]
        o = np.argsort(-fu, kind="stable")
        rows.append(dict(fn=f["fn"], dataset=f["dataset"], agl=f["agl"], top1=bool(f["pos"][o[0]]), top15=bool(f["pos"][o[:15]].any()),
                         has_pos=bool(f["pos"].any()), alpha=a))
    return pd.DataFrame(rows)


def report(df, name):
    if df.empty:
        print(f"  {name:28s} (no held-out frames cached yet)")
        return pd.DataFrame()
    df = df.assign(band=pd.cut(df.agl, [0, 500, 1200, 3000], right=False, labels=["<500", "500-1200", ">=1200"]))
    g = df.groupby(["dataset", "band"], observed=True).agg(n=("top1", "size"), top1=("top1", "mean"), top15=("top15", "mean"))
    g = (g.assign(top1=(100 * g.top1).round(1), top15=(100 * g.top15).round(1)))
    tot = dict(n=len(df), top1=round(100 * df.top1.mean(), 1), top15=round(100 * df.top15.mean(), 1))
    print(f"  {name:28s} ALL n={tot['n']} top1 {tot['top1']} % top15 {tot['top15']} %")
    return g


def main():
    frs = split_labels(frames(HERE / "pool_high.jsonl", "high") + (frames(HERE / "pool_d1.jsonl", "d1") if (HERE / "pool_d1.jsonl").exists() else []))
    dev = [f for f in frs if f["dataset"] == "high" and f["split"] == "dev"]
    test = [f for f in frs if f["split"] == "test"]
    print(f"frames: high dev {len(dev)} (train), held-out test {len(test)} "
          f"(high {sum(f['dataset'] == 'high' for f in test)}, d1 {sum(f['dataset'] == 'd1' for f in test)})")
    groups = sorted({f["group"] for f in dev})
    rng = np.random.default_rng(0)
    fold = dict(zip(groups, rng.permutation(len(groups)) % 5))
    cv = {}
    for l2 in (1e-3, 1e-2, 1e-1):
        res = []
        for k in range(5):
            tr = [f for f in dev if fold[f["group"]] != k]
            va = [f for f in dev if fold[f["group"]] == k]
            w, mu, sd = fit(tr, l2)
            res.append(evaluate(va, w, mu, sd))
        r = pd.concat(res)
        cv[l2] = (r.top1.mean(), r.top15.mean())
        print(f"CV l2 {l2}: top1 {100 * r.top1.mean():.1f} %  top15 {100 * r.top15.mean():.1f} %")
    base = pd.concat([evaluate(dev, fixed=A0)])
    print(f"CV reference fixed alpha {A0:.4f}: top1 {100 * base.top1.mean():.1f} %  top15 {100 * base.top15.mean():.1f} %")
    l2 = max(cv, key=lambda k: (cv[k][0], cv[k][1], k))
    w, mu, sd = fit(dev, l2)
    print(f"chosen l2 {l2}; weights: w0 {w[0]:+.3f} (alpha at average evidence {np.exp(w[0]):.2f}); " +
          ", ".join(f"{k} {v:+.3f}" for k, v in zip(FEATS, w[1:])))
    print("HELD-OUT TEST (never seen by W or alpha):")
    out = {}
    for name, kw in (("DINOv2 only (alpha 0)", dict(fixed=0.0)), (f"fixed alpha {A0:.2f}", dict(fixed=A0)),
                     ("per-frame alpha", dict(w=w, mu=mu, sd=sd))):
        df = evaluate(test, **kw)
        out[name] = report(df, name)
        df.to_csv(HERE / f"test_{name.split()[0].lower()}_{name.split()[-1].strip('()')}.csv", index=False)
    tab = pd.concat({k: v for k, v in out.items()}, axis=1)
    print(tab.to_string())
    a = evaluate(test, w, mu, sd).alpha
    print(f"per-frame alpha on test: median {a.median():.2f}, 10-90 % {a.quantile(.1):.2f} .. {a.quantile(.9):.2f}")
    json.dump({"features": FEATS, "w": w.tolist(), "mu": mu.tolist(), "sd": sd.tolist(), "tau": TAU, "l2": l2, "alpha_fixed": A0,
               "trained_on": "high-altitude dev blocks (360 frames), fused Tungsten pools"}, open(HERE / "alpha_model.json", "w"), indent=1)
    print("saved", HERE / "alpha_model.json")


if __name__ == "__main__":
    main()
