"""Fine-tune XoFTR on the synthetic thermal <-> satellite pairs (docs/SYNTH_FINETUNE.md, configs/splits_visloc_synthetic.yaml).

Usage:
    uv run python scripts/train_matcher.py --out outputs/synth_ft/run1 --epochs 3 --lr 3e-5 --bs 8
    uv run python scripts/train_matcher.py --out outputs/synth_ft/overfit --overfit 64 --steps 300 --quick-every 100
    ... --resume            # continue from <out>/last.pt (same seed: the same batches, exactly)

Starts from the original XoFTR weights (--init, default weights/xoftr/xoftr_640.safetensors), trains the `train` role of
the locked split with the loss of geoloc/synth/loss.py, and every --quick-every steps scores the current weights on a
fixed random subset (--quick-n pairs, day and night) of the `val` role with the fine stage's own evaluation
(geoloc/synth/evaluate.py): homography-corner AUC@5 px. Checkpoints for selection are written as
<out>/ckpt/step<N>.ckpt ({"state_dict": ...}, usable as `verify.xoftr.weights` or `eval_synth_pairs.py --xoftr-weights`);
<out>/best.ckpt is the best quick-validation mean AUC@5 (day, night). <out>/last.pt holds everything needed to resume.

Training choices (all flags): AdamW (weight decay 0.01), linear warm-up then cosine decay to 10 %, fp16 autocast with a
GradScaler (--amp none for fp32), gradient clipping 1.0, BatchNorm statistics frozen (--no-freeze-bn to train them: with
batch 8 and a new domain the running statistics are safer fixed), coarse matches sampled at --coarse-percent of the
candidates and padded with ground-truth matches (upstream's recipe), the coarse matcher's threshold 0.2.
Checkpoint selection uses `val` only; Thermal-UAV is never read here.
"""

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from geoloc.eval.benchmark import load_config  # noqa: E402
from geoloc.synth.evaluate import eval_pair, matcher_cfg  # noqa: E402
from geoloc.synth.loss import XoFTRLoss  # noqa: E402
from geoloc.synth.pairs import KINDS, load_split, normalise_pair, pose_auc, read_sample  # noqa: E402
from geoloc.synth.supervision import spvs_coarse, spvs_fine  # noqa: E402
from geoloc.synth.train_data import TrainPairs, epoch_batches  # noqa: E402
from geoloc.verify.matchers import make_matcher  # noqa: E402
from geoloc.verify.uasthn import read_safetensors  # noqa: E402
from geoloc.verify.xoftr_net import CONFIG, XoFTR  # noqa: E402

DEFAULT_INIT = "weights/xoftr/xoftr_640.safetensors"


def load_weights(model: nn.Module, path: str) -> None:
    """A .safetensors file, or a torch file holding {"state_dict"} / {"model"} / a bare state dict."""
    if str(path).endswith(".safetensors"):
        state = read_safetensors(Path(path))
    else:
        state = torch.load(path, map_location="cpu", weights_only=False)
        state = state.get("state_dict", state.get("model", state)) if isinstance(state, dict) else state
    model.load_state_dict(state, strict=True)


def freeze_bn(model: nn.Module) -> None:
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.eval()


def lr_at(step: int, total: int, warmup: int, floor: float = 0.1) -> float:
    """Multiplier of the base learning rate: linear warm-up, then cosine decay to `floor`."""
    if step < warmup:
        return (step + 1) / warmup
    x = min(1.0, (step - warmup) / max(1, total - warmup))
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * x))


def atomic_save(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def validate(model: nn.Module, matcher, rows: pd.DataFrame, vcfg: dict, px: float = 3.0) -> dict:
    """Score `model`'s weights with the fine stage's evaluation on `rows`, day and night."""
    matcher.model.load_state_dict(model.state_dict())
    matcher.model.eval()
    out, errs = {}, {}
    for th in KINDS:
        e, vr = [], []
        for _, row in rows.iterrows():
            p = normalise_pair(read_sample(row, th), 4.0, 0.05)
            r = eval_pair(matcher, p, vcfg, px, float(row["ref_gsd_m"]))
            e.append(r["corner_err_px"])
            vr.append(r["verified"] and r["centre_err_px"] <= px)
        a = pose_auc(e)
        out.update({f"auc3_{th}": a["auc@3px"], f"auc5_{th}": a["auc@5px"], f"auc10_{th}": a["auc@10px"],
                    f"verified_right_{th}": float(np.mean(vr))})
        errs[th] = e
    out["auc5_mean"] = (out["auc5_day"] + out["auc5_night"]) / 2
    return out


def to_device(batch: dict, device) -> dict:
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="configs/splits_visloc_synthetic.yaml")
    ap.add_argument("--root", default=None, help="dataset root (default: the split file's)")
    ap.add_argument("--weights-dir", default=None, help="folder with the default weights files (a Kaggle input)")
    ap.add_argument("--init", default=None, help=f"start weights (default {DEFAULT_INIT})")
    ap.add_argument("--epochs", type=float, default=3.0, help="passes over the train role (one pass = its sample count)")
    ap.add_argument("--steps", type=int, default=None, help="total optimiser steps (overrides --epochs)")
    ap.add_argument("--bs", type=int, default=8, help="pairs per forward / backward (micro-batch)")
    ap.add_argument("--accum", type=int, default=1, help="micro-batches per optimiser step (effective batch bs * accum)")
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--amp", choices=["fp16", "none"], default="fp16")
    ap.add_argument("--coarse-percent", type=float, default=0.2)
    ap.add_argument("--coarse-thr", type=float, default=0.2)
    ap.add_argument("--no-freeze-bn", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--query-size", type=int, default=384)
    ap.add_argument("--rot-err", type=float, default=8.0)
    ap.add_argument("--scale-err", type=float, default=0.10)
    ap.add_argument("--quick-every", type=int, default=2000)
    ap.add_argument("--quick-n", type=int, default=300)
    ap.add_argument("--ckpt-min", type=float, default=30.0, help="minutes between resumable checkpoints")
    ap.add_argument("--max-minutes", type=float, default=None, help="stop cleanly (resumable) after this long")
    ap.add_argument("--overfit", type=int, default=None, help="sanity run: train on N fixed samples, no augmentation")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--log-every", type=int, default=50)
    args = ap.parse_args(argv)

    out = Path(args.out)
    (out / "ckpt").mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    (out / "args.json").write_text(json.dumps(vars(args), indent=1))

    vcfg = load_config("configs/default.yaml", dataset="thermal_uav")["verify"]
    vcfg = {**vcfg, "contrast": "clahe", "polarity": "normal"}
    train_df = load_split(args.split, "train", args.root)
    val_df = load_split(args.split, "val", args.root)
    if args.overfit:
        train_df = train_df.head(args.overfit).reset_index(drop=True)
        quick = train_df.head(min(32, len(train_df)))
        ds_kw = {"rot_err_deg": 0.0, "scale_err": 0.0, "p_invert": 0.0, "augment": False, "thermal": ("day",)}
    else:
        quick = val_df.sample(min(args.quick_n, len(val_df)), random_state=0)
        ds_kw = {"rot_err_deg": args.rot_err, "scale_err": args.scale_err}
    (out / "quickval_ids.txt").write_text("\n".join(quick["id"]))
    ds = TrainPairs(train_df, vcfg, query_size=args.query_size, **ds_kw)

    cfg = {**CONFIG, "match_coarse": {**CONFIG["match_coarse"], "train_coarse_percent": args.coarse_percent}}
    model = XoFTR(cfg).to(device)
    load_weights(model, args.init or str(Path(args.weights_dir or ".") / Path(DEFAULT_INIT).name
                                         if args.weights_dir else DEFAULT_INIT))
    model.set_supervised(True, coarse_thr=args.coarse_thr)
    loss_fn = XoFTRLoss()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    use_amp = args.amp == "fp16" and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    per_epoch = len(train_df) // (args.bs * args.accum)                 # optimiser steps per pass over the train role
    total = args.steps or int(round(args.epochs * per_epoch))
    matcher = make_matcher(matcher_cfg(vcfg, "xoftr", args.weights_dir), device=device)

    step = epoch = batch_in_epoch = 0
    best = {"auc5_mean": -1.0, "step": 0}
    last = out / "last.pt"
    if args.resume and last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        step, epoch, batch_in_epoch, best = ck["step"], ck["epoch"], ck["batch_in_epoch"], ck["best"]
        print(f"resumed from {last}: step {step}, epoch {epoch}, batch {batch_in_epoch}", flush=True)
    model.train()
    if not args.no_freeze_bn:
        freeze_bn(model)

    def save_last():
        atomic_save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                     "step": step, "epoch": epoch, "batch_in_epoch": batch_in_epoch, "best": best,
                     "args": vars(args)}, last)

    def log_row(path: Path, row: dict):
        new = not path.exists()
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)

    def quick_val():
        t = time.perf_counter()
        was_training = model.training
        r = validate(model, matcher, quick, vcfg)
        r = {"step": step, "epoch": epoch, "val_s": round(time.perf_counter() - t, 1), **r}
        log_row(out / "quickval.csv", r)
        atomic_save({"state_dict": model.state_dict()}, out / "ckpt" / f"step{step}.ckpt")
        if r["auc5_mean"] > best["auc5_mean"]:
            best.update({"auc5_mean": r["auc5_mean"], "step": step})
            atomic_save({"state_dict": model.state_dict()}, out / "best.ckpt")
        print(f"[quick-val] step {step}: AUC@5 day {r['auc5_day']:.3f} night {r['auc5_night']:.3f} "
              f"mean {r['auc5_mean']:.3f} (best {best['auc5_mean']:.3f} @ {best['step']})", flush=True)
        model.train(was_training)
        if not args.no_freeze_bn:
            freeze_bn(model)

    print(f"train {len(train_df)} samples, {per_epoch} steps/epoch, {total} steps, batch {args.bs} x {args.accum}, "
          f"lr {args.lr}, amp {args.amp}, device {device}", flush=True)
    if step == 0 and args.quick_every:
        quick_val()                                              # the starting point (step 0)
    t_start, t_ckpt, t_log, acc, n_acc = time.time(), time.time(), time.time(), {}, 0
    stopped = False
    while step < total and not stopped:
        ds.set_epoch(epoch)
        batches = epoch_batches(train_df, args.seed, epoch, args.bs, start=batch_in_epoch)
        loader = DataLoader(ds, batch_sampler=batches, num_workers=args.workers, pin_memory=device == "cuda",
                            prefetch_factor=2 if args.workers else None)
        for batch in loader:
            batch = to_device(batch, device)
            spvs_coarse(batch)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                model(batch)
            spvs_fine(batch)
            losses = loss_fn(batch)
            if torch.isfinite(losses["loss"]):
                scaler.scale(losses["loss"] / args.accum).backward()
            else:
                print(f"step {step}: non-finite loss, micro-batch skipped", flush=True)
            batch_in_epoch += 1
            for k in ("loss", "loss_c", "loss_f", "loss_sub"):
                acc[k] = acc.get(k, 0.0) + float(losses[k])
            n_acc += 1
            if batch_in_epoch % args.accum:
                continue                                            # keep accumulating gradients
            for g in opt.param_groups:
                g["lr"] = args.lr * lr_at(step, total, args.warmup)
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % args.log_every == 0:
                row = {"step": step, "epoch": epoch, "lr": opt.param_groups[0]["lr"],
                       **{k: round(v / n_acc, 5) for k, v in acc.items()},
                       "n_gt_coarse": int(batch["spv_has_gt"].sum()), "n_fine_windows": len(batch["conf_matrix_f_gt"]),
                       "s_per_step": round((time.time() - t_log) / (n_acc / args.accum), 3),
                       "gpu_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2) if device == "cuda" else 0}
                log_row(out / "log.csv", row)
                print(" ".join(f"{k}={v}" for k, v in row.items()), flush=True)
                acc, n_acc, t_log = {}, 0, time.time()
            if args.quick_every and step % args.quick_every == 0 and step < total:
                quick_val()
            if time.time() - t_ckpt > args.ckpt_min * 60:
                save_last()
                t_ckpt = time.time()
            if args.max_minutes and (time.time() - t_start) / 60 > args.max_minutes:
                stopped = True
                break
            if step >= total:
                break
        if not stopped and step < total:                            # the pass is over: the next one, fresh gradients
            epoch += 1
            batch_in_epoch = 0
            opt.zero_grad(set_to_none=True)
    save_last()
    if stopped:
        (out / "STOPPED").write_text(f"stopped at step {step} of {total} (--max-minutes); rerun with --resume\n")
        print(f"stopped at step {step}/{total}; resumable", flush=True)
        return
    if args.quick_every:
        quick_val()
    (out / "DONE").write_text(json.dumps({"step": step, "best": best}))
    print(f"done: {step} steps, best quick-val AUC@5 mean {best['auc5_mean']:.3f} at step {best['step']}", flush=True)


if __name__ == "__main__":
    main()
