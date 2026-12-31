"""Train SpectraDINO-T on IR-500K pairs (built for a 12 h Kaggle session, works on one GPU or CPU).

    python -m geoloc.train.spectradino.train --config configs/spectradino_t.yaml \
        --set data.root=/kaggle/input/ir500k train.max_steps=30000 \
        --resume auto --hf-repo user/spectradino-t-ckpt --time-budget-h 11.5
    torchrun --nproc_per_node=2 -m geoloc.train.spectradino.train --config ...   # 2 x T4 (DDP)

One YAML config; `--set a.b=value` overrides (values parsed as YAML). Run folder (run.dir):
  checkpoints/ckpt_step########.pt   student weights that train (stem + LoRA [+ unfrozen blocks]),
                                     optimiser, scaler, step, RNG states, config, git hash; last 2 kept
  train_log.csv, val_metrics.csv      losses; patch re-ID per source/crop, raw and centred, student and
                                     the untrained baseline (grey image through the frozen teacher)
  student_merged.pt                   LoRA merged into a plain 1-channel ViT (geoloc.train.spectradino.encoder)
Resume: `--resume auto` takes the newest checkpoint among the run folder and the HF repo
(HF_TOKEN env var; on Kaggle from Kaggle Secrets). Every checkpoint is uploaded when --hf-repo is set.
The run stops cleanly before --time-budget-h with a final checkpoint.
"""

import argparse
import copy
import csv
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from geoloc.train.spectradino import data as D
from geoloc.train.spectradino import hubsync
from geoloc.train.spectradino.losses import PatchLosses
from geoloc.train.spectradino.metrics import add_counts, rates, reid_counts
from geoloc.train.spectradino.model import (SpectraDinoStudent, Teacher, merge_and_export,
                                            teacher_weights_sha256, to_gray3)


# ---- config ----------------------------------------------------------------------------------

def set_dotted(cfg: dict, key: str, value) -> None:
    node = cfg
    parts = key.split(".")
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    node[parts[-1]] = value


def load_config(path, overrides=()) -> dict:
    cfg = yaml.safe_load(open(path))
    for o in overrides:
        k, _, v = o.partition("=")
        if not _:
            raise ValueError(f"--set expects key=value, got {o!r}")
        set_dotted(cfg, k.strip(), yaml.safe_load(v))
    return cfg


def git_hash() -> str:
    try:
        from geoloc.provenance import git_version
        return git_version(short=False)
    except Exception:
        return "unknown"


# ---- schedule and checkpoints ----------------------------------------------------------------

def lr_factor(step: int, warmup: int, total: int, min_ratio: float = 0.05) -> float:
    """Linear warm-up, then cosine to min_ratio of the peak at `total` steps."""
    if step < warmup:
        return (step + 1) / max(1, warmup)
    p = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * p))


def rng_state() -> dict:
    return {"py": random.getstate(), "np": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def set_rng_state(s: dict) -> None:
    random.setstate(s["py"])
    np.random.set_state(s["np"])
    torch.set_rng_state(s["torch"])
    if s.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])


def save_checkpoint(path, student, losses, opt, scaler, step, cfg) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"step": step, "student": student.trainable_state(), "losses": losses.state_dict(),
                "opt": opt.state_dict(), "scaler": scaler.state_dict(), "rng": rng_state(),
                "config": cfg, "git": git_hash()}, tmp)
    os.replace(tmp, path)
    return path


def load_checkpoint(path, student, losses, opt, scaler, restore_rng: bool = True) -> int:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    student.load_trainable(ck["student"])
    losses.load_state_dict(ck["losses"])
    opt.load_state_dict(ck["opt"])
    scaler.load_state_dict(ck["scaler"])
    if restore_rng:
        set_rng_state(ck["rng"])
    return int(ck["step"])


def prune_local(ckpt_dir, keep: int) -> None:
    files = sorted(Path(ckpt_dir).glob("ckpt_step*.pt"), key=lambda p: hubsync.ckpt_step(p.name))
    for p in files[:-keep] if keep > 0 else []:
        p.unlink()


# ---- batches on the device -------------------------------------------------------------------

def teacher_targets(teacher: Teacher, batch: dict, dcfg: dict, device) -> dict:
    """Teacher tokens under the student's crop. crop context: the teacher sees the crop; full: it
    sees the larger window and we cut out the crop's patches (patch-aligned offsets)."""
    rgb = batch["rgb"].to(device, non_blocking=True).float() / 255.0
    if dcfg.get("teacher_map_kind", "rgb") == "gray":
        rgb = to_gray3(rgb)
    out = teacher(rgb)
    h, w = batch["ir"].shape[2] // D.PATCH, batch["ir"].shape[3] // D.PATCH
    if dcfg.get("teacher_context", "crop") == "full":
        pt = torch.stack([out["patches"][b, oy:oy + h, ox:ox + w] for b, (oy, ox) in enumerate(batch["off"].tolist())])
        return {"patches": pt, "cls": None}      # the global token would describe the whole window
    return out


def student_forward(student, batch, device, amp: bool):
    ir = batch["ir"].to(device, non_blocking=True).float() / 255.0
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
        return student(ir)


# ---- validation ------------------------------------------------------------------------------

def val_subset(df, max_images: int):
    """Stratified by source, deterministic (stem hash order)."""
    import hashlib
    key = df["stem"].map(lambda s: hashlib.md5(s.encode()).hexdigest())
    d = df.assign(_k=key).sort_values("_k")
    per = max(1, math.ceil(max_images / max(1, d["source"].nunique())))
    return d.groupby("source", sort=True).head(per).sort_values("stem").reset_index(drop=True).drop(columns="_k")


@torch.no_grad()
def run_validation(model: str, student, teacher, vds: D.PairDataset, crops, losses: PatchLosses, device, amp: bool):
    """Rows (crop, source, metric, value). model "student" or "baseline" (the IR image, replicated to
    3 channels, through the frozen teacher: what we have without training)."""
    acc = {}      # (crop, source, variant) -> counts
    lsum = {}     # (crop, source) -> {term: sum}, n
    for crop in crops:
        for i in range(len(vds)):
            h, w = int(vds.df["h"][i]), int(vds.df["w"][i])
            ch, cw = D.fit_crop(w, h, crop)
            b = D.collate([vds[(i, ch, cw)]])
            t = teacher_targets(teacher, b, vds.cfg, device)
            if model == "student":
                s = student_forward(student, b, device, amp)
                sp, scls = s["patches"].float(), s["cls"].float()
            else:
                ir3 = (b["ir"].to(device).float() / 255.0).expand(-1, 3, -1, -1)
                sp, scls = teacher(ir3)["patches"], None
            v = b["patch_valid"].to(device)
            src = vds.df["source"][i]
            for variant, centred in (("raw", False), ("centred", True)):
                c = reid_counts(sp[0], t["patches"][0], v[0], centred)
                for key in ((crop, src, variant), (crop, "all", variant)):
                    add_counts(acc.setdefault(key, {}), c)
            if model == "student":
                _, terms = losses(sp, t["patches"], v, scls, t["cls"])
                for key in ((crop, src), (crop, "all")):
                    d = lsum.setdefault(key, {"n": 0})
                    d["n"] += 1
                    for k, x in terms.items():
                        d[k] = d.get(k, 0.0) + x
    rows = []
    for (crop, src, variant), c in acc.items():
        r = rates(c)
        rows += [(crop, src, f"top1_{variant}", r["top1"]), (crop, src, f"within1_{variant}", r["within1"])]
        if variant == "raw":
            rows.append((crop, src, "n_patches", r["n_patches"]))
    for (crop, src), d in lsum.items():
        rows += [(crop, src, f"loss_{k}", x / d["n"]) for k, x in d.items() if k != "n"]
    return rows


class Csv:
    def __init__(self, path, header):
        self.path, self.header = Path(path), header
        self.new = not self.path.exists()

    def write(self, rows):
        with open(self.path, "a", newline="") as f:
            w = csv.writer(f)
            if self.new:
                w.writerow(self.header)
                self.new = False
            w.writerows(rows)


# ---- main ------------------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides (dotted keys)")
    ap.add_argument("--resume", default="none", help="none | auto | path to a checkpoint")
    ap.add_argument("--hf-repo", default=None, help="private HF repo for checkpoint upload/download")
    ap.add_argument("--time-budget-h", type=float, default=None, help="stop cleanly before this many hours")
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)
    t_start = time.time()

    cfg = load_config(args.config, args.set)
    if args.run_dir:
        cfg["run"]["dir"] = args.run_dir
    if args.hf_repo:
        cfg.setdefault("hf", {})["repo"] = args.hf_repo
    budget_h = args.time_budget_h if args.time_budget_h is not None else cfg["train"].get("time_budget_h")
    tc, dc, lc = cfg["train"], cfg["data"], cfg["loss"]

    world = int(os.environ.get("WORLD_SIZE", 1))
    rank, local = int(os.environ.get("RANK", 0)), int(os.environ.get("LOCAL_RANK", 0))
    if world > 1:
        torch.distributed.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
    device = torch.device(args.device or (f"cuda:{local}" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        torch.cuda.set_device(device)
    main_proc = rank == 0
    log = print if main_proc else (lambda *a, **k: None)
    amp = bool(tc.get("amp", True)) and device.type == "cuda"

    run_dir = Path(cfg["run"]["dir"])
    ckpt_dir = run_dir / "checkpoints"
    run_dir.mkdir(parents=True, exist_ok=True)
    seed = int(cfg.get("seed", 0))
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    # data
    index = D.build_index(dc["root"])
    train_df, val_df = D.split_index(index, dc["val_frac"], seed)
    weights = D.sampling_weights(train_df, dc["source_weights"])
    log(f"[data] {len(index):,} pairs -> {len(train_df):,} train / {len(val_df):,} val (hash split, {dc['val_frac']:.0%})")
    log(D.describe_sampling(train_df, weights).to_string(float_format=lambda x: f"{x:.3f}"))
    log(f"[data] teacher_context={dc.get('teacher_context', 'crop')}  crops={dc['crop_sizes']}  "
        f"teacher_map_kind={dc.get('teacher_map_kind', 'rgb')}  device={device}  amp={amp}")

    # models
    student = SpectraDinoStudent(cfg["model"], **{k: v for k, v in cfg["lora"].items()
                                                  if k in ("rank", "alpha", "dropout", "targets", "unfreeze_last")}).to(device)
    teacher = Teacher(cfg["model"], device)
    losses = PatchLosses(lc["nce_weight"], lc["cls_weight"], lc.get("ccos_weight", 0.0), lc["tau"],
                         lc.get("learnable_tau", False), lc["n_neg"]).to(device)
    if dc.get("teacher_context", "crop") == "full" and lc["cls_weight"] > 0:
        log("[loss] teacher_context full: L_cls is skipped (the teacher's global token covers the whole window)")
    n_train, n_all = student.count_params()
    log(f"[model] trainable {n_train:,} of {n_all:,} parameters; lora {student.lora_cfg}")

    stem = [p for n, p in student.named_parameters() if p.requires_grad and "patch_embed" in n]
    rest = [p for n, p in student.named_parameters() if p.requires_grad and "patch_embed" not in n]
    groups = [{"params": rest, "lr": tc["lr"], "base": tc["lr"]},
              {"params": stem, "lr": tc.get("lr_stem", tc["lr"]), "base": tc.get("lr_stem", tc["lr"])}]
    extra = [p for p in losses.parameters() if p.requires_grad]
    if extra:
        groups.append({"params": extra, "lr": tc["lr"], "base": tc["lr"], "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups, weight_decay=tc["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    # resume
    hub = hubsync.CheckpointHub(cfg["hf"]["repo"]) if cfg.get("hf", {}).get("repo") else None
    step = 0
    ck = None
    if args.resume == "auto":
        ck = hubsync.find_resume(ckpt_dir, hub)
    elif args.resume not in ("none", ""):
        ck = Path(args.resume)
    if ck is not None:
        step = load_checkpoint(ck, student, losses, opt, scaler)
        log(f"[resume] {ck} at step {step}")
    elif args.resume == "auto":
        log("[resume] nothing to resume, starting fresh")
    torch.manual_seed(seed + step)          # fresh sample stream after a resume
    net = torch.nn.parallel.DistributedDataParallel(student, device_ids=[local] if device.type == "cuda" else None) \
        if world > 1 else student

    # validation reference (the untrained baseline), once per run folder
    vcsv = Csv(run_dir / "val_metrics.csv", ["step", "model", "crop", "source", "metric", "value"])
    val_dc = {**dc, "teacher_context": "crop"}        # validation always compares the same crop
    val_ds = D.PairDataset(val_subset(val_df, cfg["val"]["max_images"]), dc["root"], val_dc, train=False)
    if main_proc and not (run_dir / "baseline.done").exists() and len(val_ds):
        student.eval()
        rows = run_validation("baseline", student, teacher, val_ds, cfg["val"]["crops"], losses, device, amp)
        vcsv.write([(0, "baseline") + r for r in rows])
        (run_dir / "baseline.done").write_text("ok")
        log(f"[val] baseline (untrained: IR through the frozen teacher) on {len(val_ds)} images written")

    sampler = D.MixedSizeBatchSampler(train_df, weights, tc["batch_size"], dc["crop_sizes"], dc["nonsquare_p"],
                                      seed + step, rank)
    loader = D.make_loader(D.PairDataset(train_df, dc["root"], dc, train=True, seed=seed + step), sampler,
                           dc["num_workers"])
    tcsv = Csv(run_dir / "train_log.csv", ["step", "elapsed_s", "lr", "crop", "total", "cos", "nce", "cls",
                                           "ccos", "valid_patch_frac", "img_per_s"])
    last_ckpt, t_loop, n_img = time.time(), time.time(), 0
    stopped_by_budget = False

    saved = {"step": -1}

    def checkpoint(final=False):
        if not main_proc or saved["step"] == step:       # nothing new since the last save
            return
        saved["step"] = step
        p = save_checkpoint(ckpt_dir / hubsync.ckpt_name(step), student, losses, opt, scaler, step, cfg)
        prune_local(ckpt_dir, tc.get("keep", 2))
        log(f"[ckpt] {p.name}")
        if hub is not None:
            try:
                hub.upload(p)
            except Exception as e:                       # a failed upload must not kill the run
                log(f"[ckpt] upload failed ({type(e).__name__}: {e}); will retry at the next checkpoint")

    it = iter(loader)
    student.train()
    while step < tc["max_steps"]:
        batch = next(it)
        f = lr_factor(step, tc["warmup_steps"], tc["max_steps"])
        for g in opt.param_groups:
            g["lr"] = g["base"] * f
        t = teacher_targets(teacher, batch, dc, device)
        out = student_forward(net, batch, device, amp)
        v = batch["patch_valid"].to(device)
        loss, terms = losses(out["patches"], t["patches"], v, out["cls"], t["cls"])
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        if world > 1 and extra:
            for p in extra:
                torch.distributed.all_reduce(p.grad)
                p.grad /= world
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], tc["clip"])
        scaler.step(opt)
        scaler.update()
        step += 1
        n_img += len(batch["idx"])

        if main_proc and (step % tc["log_every"] == 0 or step == 1):
            dt = max(time.time() - t_loop, 1e-9)
            row = (step, round(time.time() - t_start), f"{opt.param_groups[0]['lr']:.3e}",
                   f"{batch['ir'].shape[2]}x{batch['ir'].shape[3]}", terms["total"], terms["cos"],
                   terms.get("nce", ""), terms.get("cls", ""), terms.get("ccos", ""),
                   float(v.float().mean()), round(n_img / dt, 1))
            tcsv.write([row])
            log(f"step {step:6d}  loss {terms['total']:.4f}  cos {terms['cos']:.4f}  nce {terms.get('nce', float('nan')):.4f}  "
                f"crop {row[3]}  {row[-1]} img/s")
            t_loop, n_img = time.time(), 0
        if main_proc and tc["val_every"] and step % tc["val_every"] == 0 and len(val_ds):
            student.eval()
            rows = run_validation("student", student, teacher, val_ds, cfg["val"]["crops"], losses, device, amp)
            vcsv.write([(step, "student") + r for r in rows])
            allr = {(r[0], r[2]): r[3] for r in rows if r[1] == "all"}
            log("[val] " + "  ".join(f"{c}px top1 raw {allr.get((c, 'top1_raw'), float('nan')):.3f} / centred "
                                     f"{allr.get((c, 'top1_centred'), float('nan')):.3f}" for c in cfg["val"]["crops"]))
            student.train()
        if time.time() - last_ckpt >= tc["ckpt_every_min"] * 60:
            checkpoint()
            last_ckpt = time.time()
        if budget_h and (time.time() - t_start) >= budget_h * 3600 - tc.get("time_margin_min", 10) * 60:
            stopped_by_budget = True
            log(f"[budget] {budget_h} h budget reached at step {step}: saving and stopping")
            break

    checkpoint(final=True)
    if main_proc:
        meta = {"step": step, "git": git_hash(), "teacher_weights_sha256": teacher_weights_sha256(cfg["model"]),
                "stopped_by_budget": stopped_by_budget, "teacher_context": dc.get("teacher_context", "crop"),
                "teacher_map_kind": dc.get("teacher_map_kind", "rgb"), "config": cfg}
        p = merge_and_export(student, run_dir / "student_merged.pt", meta)
        log(f"[export] merged student -> {p}")
    if world > 1:
        torch.distributed.destroy_process_group()
    return step


if __name__ == "__main__":
    sys.exit(0 if main() is not None else 1)
