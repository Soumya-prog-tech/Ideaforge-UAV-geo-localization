"""Region fine-tune of XoFTR on SYNTHETIC frames of the reference map, WITHOUT replay of the original VisLoc pairs (they are not on this machine).

    export PYTHONPATH=.:scripts OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
    python scripts/train_region_xoftr.py --out outputs/region_xoftr/run1                      # ~1500 steps, see --help
    python scripts/train_region_xoftr.py --out outputs/region_xoftr/smoke --steps 20 --val-every 10 --val-n 20

Starts from weights/xoftr/xoftr_ft_visloc_step4000.ckpt. Because there is no replay, the run is made conservative: a low learning rate (1e-5), few steps (1500), the BACKBONE frozen
(--freeze; its 4.2 M parameters stay the VisLoc ones), BatchNorm statistics frozen, and an optional L2-SP pull toward the starting weights (--l2sp). Training pairs: geoloc/synth/region_pairs.py
(SYN-TRAIN frames: candidate offset +-1 coarse cell, heading +-4 deg, polarity hedge, CLAHE at the verify GSD, exact GT homography). The loss is the original one (geoloc/synth/loss.py).

Checkpoint selection uses SYN-VAL ONLY (never real dev), by a rule fixed here: the SYN-VAL score = verified-and-right rate - verified-and-wrong rate, on the whole verification tiles with the pipeline's own
fit and thresholds (verify.model similarity, MAGSAC thresh 3 px, plausibility limits, min_inliers); right = refined centre within 3 px of the truth, wrong = more than 12 px. Ties: lower median refined error.
Logged per validation: verified rate, right, wrong, median centre error (px / m), median inliers, wall-clock. Saves <out>/ckpt/step<N>.ckpt, <out>/best.ckpt and <out>/manifest.json (data, seed, git hash, base SHA-256).
"""

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from rasterio import Affine
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_matcher import atomic_save, freeze_bn, load_weights, lr_at, to_device       # noqa: E402

from geoloc.offline.map_store import PreparedMap                                       # noqa: E402
from geoloc.synth.loss import XoFTRLoss                                                # noqa: E402
from geoloc.synth.region_pairs import RegionPairs, build_pair                          # noqa: E402
from geoloc.synth.pairs import seeded_rng                                              # noqa: E402
from geoloc.synth.supervision import spvs_coarse, spvs_fine                            # noqa: E402
from geoloc.verify.matchers import make_matcher                                        # noqa: E402
from geoloc.verify.verify import CandidateCheck, _match_fit                            # noqa: E402
from geoloc.verify.xoftr_net import CONFIG, XoFTR                                      # noqa: E402

BASE = "weights/xoftr/xoftr_ft_visloc_step4000.ckpt"
RUN_CFG = "outputs/benchmark/EXP-060+F4_fft_trt_nocroptta_S1coral/ideaforge_dev/config.yaml"      # only its coarse / verify sections are read
RIGHT_PX, WRONG_PX = 3.0, 12.0
VAL_KW = {"rot_deg": 8.0, "offset_cells": 2.0, "augment": True}        # SYN-VAL is made HARDER than training (double heading error and offset, thermal augmentation): the plain pairs saturate (the base scores 1.000)


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def git_hash() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def validate(model: nn.Module, matcher, val_ds: RegionPairs, items: list, vcfg: dict, gsd: float) -> dict:
    """The pipeline's fine step on fixed SYN-VAL pairs (whole tiles): verified / right / wrong rates, median centre error, median inliers."""
    matcher.model.load_state_dict(model.state_dict())
    matcher.model.eval()
    ident = Affine(1.0, 0.0, 0.0, 0.0, 1.0, 0.0)                    # tile pixels are the "map" coordinates: refined centre = pixel position
    rows = []
    for i in items:
        row = val_ds.meta.iloc[i]
        import cv2
        img = cv2.imread(str(val_ds.dir / row["filename"]))[:, :, ::-1].copy()
        p = build_pair(row, img, val_ds.cam, val_ds.pmap, val_ds.vcfg, seeded_rng(row["filename"], "val"), val_ds.cfg["coarse"], val_ds.gsd, **{**val_ds.kw, "full": True})
        ck = CandidateCheck(1, 0.0, 0.0, 1.0, 0.0)
        # the matcher takes the CLAHE'd tiles: contrast is already applied inside build_pair, so `_match_fit` is called directly (check_tile would enhance twice)
        _match_fit(p["q"], p["valid"], p["centre_px"], p["ref"], p["ref_valid"], ident, matcher, vcfg, ck, False)
        truth = p["H"] @ np.array([p["centre_px"][0], p["centre_px"][1], 1.0])
        truth = truth[:2] / truth[2]
        err = float(np.hypot(ck.e_ref - truth[0], ck.n_ref - truth[1])) if np.isfinite(ck.e_ref) else float("nan")
        rows.append({"verified": bool(ck.verified), "err_px": err, "inliers": int(ck.n_inliers)})
    d = pd.DataFrame(rows)
    ver = d.verified.to_numpy(bool)
    right, wrong = ver & (d.err_px <= RIGHT_PX), ver & (d.err_px > WRONG_PX)
    return {"verified": float(ver.mean()), "right": float(right.mean()), "wrong": float(wrong.mean()), "score": float(right.mean() - wrong.mean()),
            "med_err_px": float(np.nanmedian(d.err_px[ver])) if ver.any() else float("nan"), "med_err_m": float(np.nanmedian(d.err_px[ver]) * gsd) if ver.any() else float("nan"),
            "med_inliers": float(d.inliers.median()), "n": len(d)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", default=BASE)
    ap.add_argument("--meta", default="data/processed/ideaforge_syn_meta.parquet")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--freeze", nargs="*", default=["backbone"], help="top-level modules kept at the starting weights (backbone, loftr_coarse, coarse_matching, fine_process, fine_matching)")
    ap.add_argument("--l2sp", type=float, default=0.0, help="weight of an L2 pull toward the starting weights (0 = off)")
    ap.add_argument("--val-every", type=int, default=250)
    ap.add_argument("--val-n", type=int, default=300)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-dir", default="weights/xoftr_region_ref", help="the selected checkpoint + manifest are copied here at the end ('' = do not)")
    ap.add_argument("--coarse-percent", type=float, default=0.2)
    ap.add_argument("--coarse-thr", type=float, default=0.2)
    a = ap.parse_args(argv)
    out = Path(a.out)
    (out / "ckpt").mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    cfg = yaml.safe_load(open(RUN_CFG))
    cam = yaml.safe_load(open("configs/cameras_ideaforge.yaml"))["cameras"]["IDEAFORGE_IR"]
    pmap = PreparedMap(Path("data/processed/maps/ideaforge_small_sat"), kind=cfg["verify"]["map_kind"])
    meta = pd.read_parquet(a.meta)
    train_m, val_m = meta[meta.split == "train"], meta[meta.split == "dev"]               # SYN-TRAIN / SYN-VAL (the 250 m block split)
    val_items = list(range(0, len(val_m), max(1, len(val_m) // a.val_n)))[:a.val_n]
    train_ds = RegionPairs(train_m, cfg, pmap, cam)
    val_ds = RegionPairs(val_m, cfg, pmap, cam, **VAL_KW)
    vcfg = {**cfg["verify"], "contrast": "clahe", "polarity": "normal"}
    mcfg = {**cfg["verify"], "matcher": "xoftr", "xoftr": {"weights": a.init}}
    matcher = make_matcher(mcfg, device=device)
    net_cfg = {**CONFIG, "match_coarse": {**CONFIG["match_coarse"], "train_coarse_percent": a.coarse_percent}}
    model = XoFTR(net_cfg).to(device)
    load_weights(model, a.init)
    start = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.set_supervised(True, coarse_thr=a.coarse_thr)
    for name, mod in model.named_children():
        if name in a.freeze:
            for p in mod.parameters():
                p.requires_grad = False
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable {sum(p.numel() for p in params):,} of {sum(p.numel() for p in model.parameters()):,} parameters; frozen: {a.freeze}", flush=True)
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_fn = XoFTRLoss()
    (out / "manifest.json").write_text(json.dumps({"base_checkpoint": a.init, "base_sha256": sha256(a.init), "git": git_hash(), "seed": a.seed, "meta": a.meta,
                                                   "train_frames": len(train_m), "val_frames": len(val_m), "val_items": len(val_items), "args": vars(a),
                                                   "selection": "SYN-VAL only: verified-right rate - verified-wrong rate on whole tiles (pipeline fit and thresholds); ties: lower median refined error"}, indent=1))
    model.train()
    freeze_bn(model)
    best = {"score": -9.0, "med": 1e9, "step": 0}
    t0 = time.time()

    def log_row(path, row):
        new = not path.exists()
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)

    def run_val(step):
        t = time.time()
        r = validate(model, matcher, val_ds, val_items, vcfg, float(cfg["verify"]["gsd_m"]))
        r = {"step": step, "elapsed_min": round((time.time() - t0) / 60, 2), "val_s": round(time.time() - t, 1), **r}
        log_row(out / "val.csv", r)
        atomic_save({"state_dict": model.state_dict()}, out / "ckpt" / f"step{step}.ckpt")
        better = r["score"] > best["score"] + 1e-9 or (abs(r["score"] - best["score"]) <= 1e-9 and r["med_err_px"] < best["med"])
        if better:
            best.update({"score": r["score"], "med": r["med_err_px"], "step": step})
            atomic_save({"state_dict": model.state_dict()}, out / "best.ckpt")
        print(f"[SYN-VAL] step {step}: verified {r['verified']:.3f} right {r['right']:.3f} wrong {r['wrong']:.3f} score {r['score']:.3f} med err {r['med_err_px']:.2f}px "
              f"(best {best['score']:.3f} @ {best['step']})", flush=True)
        model.train()
        freeze_bn(model)

    run_val(0)                                                       # the starting point
    step, epoch, acc, n_acc = 0, 0, {}, 0
    while step < a.steps:
        train_ds.set_epoch(epoch)
        g = torch.Generator()
        g.manual_seed(a.seed * 100003 + epoch)
        idx = torch.randperm(len(train_m), generator=g).tolist()
        n = a.bs * a.accum * 200                                     # 200 optimiser steps per "epoch" of draws
        batches = [[(idx[(i + k) % len(idx)], epoch * n + i + k) for k in range(a.bs)] for i in range(0, n, a.bs)]
        loader = DataLoader(train_ds, batch_sampler=batches, num_workers=a.workers)
        for bi, batch in enumerate(loader, start=1):
            batch = to_device(batch, device)
            spvs_coarse(batch)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                model(batch)
            spvs_fine(batch)
            losses = loss_fn(batch)
            loss = losses["loss"]
            if a.l2sp > 0:
                loss = loss + a.l2sp * sum(((p - start[k].to(p.device)) ** 2).sum() for k, p in model.named_parameters() if p.requires_grad)
            if torch.isfinite(loss):
                scaler.scale(loss / a.accum).backward()
            for k in ("loss", "loss_c", "loss_f", "loss_sub"):
                acc[k] = acc.get(k, 0.0) + float(losses[k])
            n_acc += 1
            if bi % a.accum:
                continue
            for gp in opt.param_groups:
                gp["lr"] = a.lr * lr_at(step, a.steps, a.warmup)
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 25 == 0:
                row = {"step": step, "lr": opt.param_groups[0]["lr"], **{k: round(v / n_acc, 5) for k, v in acc.items()}, "elapsed_min": round((time.time() - t0) / 60, 2)}
                log_row(out / "log.csv", row)
                print(" ".join(f"{k}={v}" for k, v in row.items()), flush=True)
                acc, n_acc = {}, 0
            if a.val_every and step % a.val_every == 0 and step < a.steps:
                run_val(step)
            if step >= a.steps:
                break
        epoch += 1
    run_val(step)
    (out / "DONE.json").write_text(json.dumps({"steps": step, "best": best, "train_minutes": round((time.time() - t0) / 60, 1)}))
    if a.save_dir:
        import shutil
        d = Path(a.save_dir)
        d.mkdir(parents=True, exist_ok=True)
        shutil.copy(out / "best.ckpt", d / "xoftr_region_ref_best.ckpt")
        man = json.loads((out / "manifest.json").read_text())
        man.update({"selected_step": best["step"], "selected_syn_val_score": best["score"], "selected_sha256": sha256(d / "xoftr_region_ref_best.ckpt"),
                    "train_minutes": round((time.time() - t0) / 60, 1), "note": "region-only fine-tune, no replay of the VisLoc pairs; licence of the base fine-tune unsettled: do not redistribute"})
        (d / "manifest.json").write_text(json.dumps(man, indent=1))
    print(f"done: {step} steps in {(time.time() - t0) / 60:.1f} min; best SYN-VAL score {best['score']:.3f} at step {best['step']}", flush=True)


if __name__ == "__main__":
    main()
