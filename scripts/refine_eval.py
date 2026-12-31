#!/usr/bin/env python
"""Evaluate a refiner checkpoint on the synthetic TEST split (refine data v1, clean subset: 3 128 examples), single start and grid.

    PYTHONPATH=. python scripts/refine_eval.py --ckpt /media/soumya/Windows-SSD/geoloc/refiner_runs/clean30/best.pt \
        [--split test] [--subset clean] [--limit N] [--out <ckpt dir>/eval_test]

Examples are made exactly as the per-epoch validation (geoloc.refine.train.make_loaders' val set): PriorViewDataset of the checkpoint's
config, no augmentation, draws frozen (fixed_epoch 0), seed = train.seed + 2 (validation used + 1), the same start mix (half "matched" to
P'(high)'s real errors on cf6dd8, half "wide": geoloc.refine.prior_view.perturb_mix). Each example: the start (init), lm.refine from the
start alone (single), and from the hypothesis grid (+-2 sigma x +-8 deg, 225 seeds, best 32 kept after level 2).
Per method, per altitude band (train.ALT_BANDS: 100-600, 600-1200, 1200-2000, 2000+) x start kind (matched / wide / all):
  n, median horizontal error / sigma (p50) and p90, % within 1 sigma and 2 sigma, median rotation error (deg), failures = the refined
  horizontal error is larger than the start's (the refiner made it worse), and failures by more than 1 sigma.
Writes rows.jsonl (one per example), summary.csv, report.md (also printed). GPU; about 2 min per 1 000 examples on the RTX 4060.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from geoloc.refine import lm  # noqa: E402
from geoloc.refine import train as T  # noqa: E402

METHODS = ("init", "single", "grid")


def load_model(ckpt: Path, device: str) -> tuple:
    """(model in eval mode, config dict, SolverConfig) of a training checkpoint (geoloc.refine.train.save)."""
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    cfg = ck["config"]
    scfg = lm.SolverConfig.from_dict(cfg.get("solver"))
    model = T.Refiner(cfg.get("net"), bool(cfg["train"].get("learn_damping", True)), lm.damping_init(scfg)).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, cfg, scfg, int(ck.get("epoch", -1))


def make_loader(cfg: dict, split: str, subset: str, limit: int | None, workers: int):
    from torch.utils.data import DataLoader

    from geoloc.refine.dataset import collate
    from geoloc.refine.prior_view import PriorViewDataset, PriorViewSettings
    d, tr = cfg["data"], cfg["train"]
    st = PriorViewSettings.from_dict(d.get("settings"))
    st.fixed_epoch = 0
    ds = PriorViewDataset(d["root"], split, subset, st, augment=False, seed=int(tr.get("seed", 0)) + 2)
    if limit:
        ds.examples = ds.examples.sample(n=min(limit, len(ds.examples)), random_state=0).reset_index(drop=True)
    return ds, DataLoader(ds, batch_size=int(tr.get("val_batch_size", 4)), shuffle=False, num_workers=workers, collate_fn=collate,
                          pin_memory=True)


def summary_table(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per (band, start kind, method): the statistics of the module doc."""
    out = []
    bands = [(T.band_name(lo, hi), (rows.alt >= lo) & (rows.alt < hi)) for lo, hi in T.ALT_BANDS] + [("all", np.ones(len(rows), bool))]
    kinds = [("matched", rows.matched == 1.0), ("wide", rows.matched == 0.0), ("all", np.ones(len(rows), bool))]
    for bname, bm in bands:
        for kname, km in kinds:
            sub = rows[np.asarray(bm) & np.asarray(km)]
            if not len(sub):
                continue
            e0 = sub["init_pos_sigma"].to_numpy()
            for m in METHODS:
                e = sub[f"{m}_pos_sigma"].to_numpy()
                r = {"band": bname, "start": kname, "method": m, "n": len(sub),
                     "p50_sigma": float(np.median(e)), "p90_sigma": float(np.percentile(e, 90)),
                     "within_1sigma_pct": float(100 * np.mean(e <= 1.0)), "within_2sigma_pct": float(100 * np.mean(e <= 2.0)),
                     "rot_p50_deg": float(np.median(sub[f"{m}_rot_deg"]))}
                if m != "init":
                    r["fail_n"] = int(np.sum(e > e0))
                    r["fail_pct"] = float(100 * np.mean(e > e0))
                    r["fail_1sigma_n"] = int(np.sum(e > e0 + 1.0))
                out.append(r)
    return pd.DataFrame(out)


def markdown(t: pd.DataFrame, title: str) -> str:
    lines = [f"# {title}", "",
             "Error = horizontal camera-centre error / sigma. Failure = refined error > start error (n, %); fail+1σ = worse by more than 1 sigma.",
             "", "| band | start | n | start p50 / in 1σ % / in 2σ % | single p50 / p90 / in 1σ % / in 2σ % / fail (%) / fail+1σ "
             "| grid p50 / p90 / in 1σ % / in 2σ % / fail (%) / fail+1σ |", "|---|---|---|---|---|---|"]
    for (b, k), g in t.groupby(["band", "start"], sort=False):
        g = g.set_index("method")
        i, s, r = g.loc["init"], g.loc["single"], g.loc["grid"]

        def cell(x):
            return (f"{x.p50_sigma:.3f} / {x.p90_sigma:.2f} / {x.within_1sigma_pct:.1f} / {x.within_2sigma_pct:.1f} / "
                    f"{int(x.fail_n)} ({x.fail_pct:.1f}) / {int(x.fail_1sigma_n)}")
        lines.append(f"| {b} | {k} | {int(i.n)} | {i.p50_sigma:.3f} / {i.within_1sigma_pct:.1f} / {i.within_2sigma_pct:.1f} | {cell(s)} | {cell(r)} |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--split", default="test")
    ap.add_argument("--subset", default="clean")
    ap.add_argument("--limit", type=int, help="a random sample of this many examples (smoke)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--no-grid", action="store_true")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    out = a.out or a.ckpt.parent / f"eval_{a.split}_{a.ckpt.stem}"
    out.mkdir(parents=True, exist_ok=True)
    model, cfg, scfg, epoch = load_model(a.ckpt, a.device)
    ds, dl = make_loader(cfg, a.split, a.subset, a.limit, a.workers)
    amp = bool(cfg["train"].get("amp", True)) and a.device.startswith("cuda")
    t0 = time.time()
    _, rows = T.evaluate(model, dl, scfg, a.device, amp, grid=not a.no_grid)
    wall = time.time() - t0
    with open(out / "rows.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    df = pd.DataFrame(rows)
    t = summary_table(df)
    t.to_csv(out / "summary.csv", index=False)
    title = (f"Refiner {a.ckpt} (epoch {epoch}) on refine data v1 {a.split} / {a.subset}: n {len(df)}, "
             f"{wall / 60:.1f} min ({1000 * wall / max(len(df), 1):.0f} ms per example incl. loading)")
    md = markdown(t, title)
    (out / "report.md").write_text(md)
    print(md)
    print(f"written: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
