"""Training and evaluation of the pose refiner (network + unrolled LM), driven by a YAML config (configs/refine/*.yaml).

    PYTHONPATH=. python scripts/refine_train.py --config configs/refine/refiner_v1.yaml [--overfit 100] [--epochs N] [--resume ckpt]

Model: Refiner = geoloc.refine.net.RefineNet (one network for the thermal query and the warped PAN reference) + the solver's learnable
damping 6-vector (geoloc.refine.lm, PixLoc's DampingNet "constant"; learning-rate scale train.damping_lr_scale, PixLoc 100).
Step: query and reference concatenated in one batch through the network under AMP (fp16 autocast, GradScaler); reference descriptors
sampled at the geo-anchors; lm.unroll from the perturbed prior (one hypothesis, as PiLoT training) over solver.schedule (9 steps:
levels 2, 2, 1, 1, 1, 0, 0, 0, 0); lm.reprojection_loss over the anchors (PiLoT / v2 supplement Sec. III-C). Adam, StepLR (v2 supplement
Sec. III-D: lr 1e-3, x 0.25 every 10 epochs, 30 epochs).
Evaluation (val split, or the overfit examples): from the same prior, (a) single start: lm.refine with M = 1; (b) the hypothesis grid
(lm.hypothesis_grid, 225 seeds, best 32 kept after level 2). Errors vs the truth (lm.pose_errors): horizontal metres and / sigma,
rotation angle, heading; plus the initial errors.
Outputs (train.out_root / run name): config.yaml, log.jsonl (every train.log_every steps), val.jsonl (every epoch), last.pt (every epoch and
every train.ckpt_every_steps), best.pt (lowest val median position error / sigma with the grid, or single start when val_grid is off).
"""

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

from geoloc.refine import lm
from geoloc.refine.net import RefineNet

REPO = Path(__file__).resolve().parents[2]


def load_config(path) -> dict:
    """YAML with an optional `base:` (path relative to this file) deep-merged under it."""
    path = Path(path)
    cfg = yaml.safe_load(path.read_text()) or {}
    base = cfg.pop("base", None)
    if base:
        return deep_merge(load_config(path.parent / base), cfg)
    return cfg


def deep_merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


class Refiner(nn.Module):
    def __init__(self, net_cfg: dict | None = None, learn_damping: bool = True, damping: torch.Tensor | None = None):
        super().__init__()
        self.net = RefineNet(**(net_cfg or {}))
        d = torch.zeros(6) if damping is None else damping.clone().float()
        if learn_damping:
            self.damping = nn.Parameter(d)
        else:
            self.register_buffer("damping", d)


def to_device(batch: dict, device) -> dict:
    out = {}
    for k, v in batch.items():
        if isinstance(v, dict):
            out[k] = {kk: vv.to(device, non_blocking=True) for kk, vv in v.items()}
        elif torch.is_tensor(v):
            out[k] = v.to(device, non_blocking=True)
        else:
            out[k] = v
    return out


def solver_inputs(b: dict) -> dict:
    """World -> camera poses and priors of a batch (geoloc.refine.prior_view keys)."""
    R_t, t_t = lm.world_to_camera(b["R_true"], b["C_true"])
    R_0, t_0 = lm.world_to_camera(b["R_init"], b["C_init"])
    priors = {"R_meta": b["R_meta"].transpose(-1, -2), "h": b["h_prior"]}
    return {"R_true": R_t, "t_true": t_t, "R0": R_0[:, None], "t0": t_0[:, None], "priors": priors}


def features(model: Refiner, b: dict, amp: bool) -> tuple:
    B = b["thermal"].shape[0]
    x = torch.cat([b["thermal"], b["ref"]], 0)
    with torch.autocast(device_type=x.device.type, dtype=torch.float16, enabled=amp):
        levels = model.net(x)
    lv_q = [(f[:B], c[:B]) for f, c in levels]
    lv_r = [(f[B:], c[B:]) for f, c in levels]
    return lv_q, lm.reference_terms(lv_r, b["anchors_px"])


def train_step(model: Refiner, b: dict, scfg: lm.SolverConfig, amp: bool) -> dict:
    s = solver_inputs(b)
    lv_q, ref = features(model, b, amp)
    poses = lm.unroll(lv_q, ref, b["anchors"], b["anchors_ok"], b["K_new"], s["R0"], s["t0"], scfg, model.damping, s["priors"])
    H, W = b["thermal"].shape[-2:]
    L = lm.reprojection_loss(poses, s["R_true"], s["t_true"], b["anchors"].float(), b["anchors_ok"], b["K_new"].float(), W, H)
    with torch.no_grad():
        e0 = lm.pose_errors(s["R0"][:, 0], s["t0"][:, 0], s["R_true"], s["t_true"], b["sigma"])
        e1 = lm.pose_errors(poses[-1][0][:, 0], poses[-1][1][:, 0], s["R_true"], s["t_true"], b["sigma"])
    return {"loss": L, "init": e0, "final": e1}


@torch.no_grad()
def evaluate(model: Refiner, loader, scfg: lm.SolverConfig, device, amp: bool, grid: bool = True, max_batches: int | None = None) -> dict:
    model.eval()
    rows = []
    for bi, batch in enumerate(loader):
        if max_batches is not None and bi >= max_batches:
            break
        b = to_device(batch, device)
        s = solver_inputs(b)
        lv_q, ref = features(model, b, amp)
        args = (lv_q, ref, b["anchors"], b["anchors_ok"], b["K_new"])
        one = lm.refine(*args, s["R0"], s["t0"], scfg, model.damping, s["priors"])
        res = {"init": lm.pose_errors(s["R0"][:, 0], s["t0"][:, 0], s["R_true"], s["t_true"], b["sigma"]),
               "single": lm.pose_errors(one["R"], one["t"], s["R_true"], s["t_true"], b["sigma"])}
        if grid:
            Rg, tg = lm.hypothesis_grid(b["R_init"], b["C_init"], b["sigma"], scfg)
            gr = lm.refine(*args, Rg, tg, scfg, model.damping, s["priors"])
            res["grid"] = lm.pose_errors(gr["R"], gr["t"], s["R_true"], s["t_true"], b["sigma"])
        for i in range(len(batch["key"])):
            r = {"key": batch["key"][i], "matched": float(b["init_draws"]["matched"][i]), "sigma": float(b["sigma"][i]),
                 "alt": float(b["alt"][i])}
            for name, e in res.items():
                for k, v in e.items():
                    r[f"{name}_{k}"] = float(v[i])
            rows.append(r)
    model.train()
    return summarise(rows), rows


ALT_BANDS = ((100, 600), (600, 1200), (1200, 2000), (2000, 1e9))     # the bands of scripts/analysis/precision_offline.py (BANDS)


def band_name(lo: float, hi: float) -> str:
    return f"{lo:.0f}+" if hi >= 1e9 else f"{lo:.0f}-{hi:.0f}"


def summarise_by(rows: list) -> dict:
    """summarise() per altitude band (metadata altitude, ALT_BANDS) and per perturbation half (matched / wide)."""
    out = {"band": {}, "mix": {}}
    for lo, hi in ALT_BANDS:
        sub = [r for r in rows if lo <= r["alt"] < hi]
        if sub:
            out["band"][band_name(lo, hi)] = summarise(sub)
    for name, m in (("matched", 1.0), ("wide", 0.0)):
        sub = [r for r in rows if r["matched"] == m]
        if sub:
            out["mix"][name] = summarise(sub)
    return out


def summarise(rows: list) -> dict:
    out = {"n": len(rows)}
    if not rows:
        return out
    for name in ("init", "single", "grid"):
        if f"{name}_pos_sigma" not in rows[0]:
            continue
        ps = np.array([r[f"{name}_pos_sigma"] for r in rows])
        pm = np.array([r[f"{name}_pos_m"] for r in rows])
        rd = np.array([r[f"{name}_rot_deg"] for r in rows])
        yd = np.abs([r[f"{name}_yaw_deg"] for r in rows])
        out[name] = {"pos_sigma_p50": float(np.median(ps)), "pos_sigma_p90": float(np.percentile(ps, 90)),
                     "pos_m_p50": float(np.median(pm)), "rot_deg_p50": float(np.median(rd)), "yaw_abs_deg_p50": float(np.median(yd)),
                     "within_0.5sigma": float(np.mean(ps < 0.5)), "within_1sigma": float(np.mean(ps < 1.0))}
    return out


def make_loaders(cfg: dict, overfit: int | None):
    from torch.utils.data import DataLoader

    from geoloc.refine.dataset import collate
    from geoloc.refine.prior_view import PriorViewDataset, PriorViewSettings
    d, tr = cfg["data"], cfg["train"]
    st = PriorViewSettings.from_dict(d.get("settings"))
    if overfit:
        base = PriorViewDataset(d["root"], d.get("train_split", "train"), d.get("subset", "all"), st, augment=False, seed=tr.get("seed", 0))
        keys = sorted(base.examples.key)[:overfit]
        st.fixed_epoch = 0
        train = PriorViewDataset(d["root"], d.get("train_split", "train"), d.get("subset", "all"), st, augment=False,
                                 seed=tr.get("seed", 0), keys=keys)
        val = train
    else:
        train = PriorViewDataset(d["root"], d.get("train_split", "train"), d.get("subset", "all"), st, augment=True, seed=tr.get("seed", 0))
        vst = PriorViewSettings.from_dict(d.get("settings"))
        vst.fixed_epoch = 0
        val = PriorViewDataset(d["root"], d.get("val_split", "val"), d.get("subset", "all"), vst, augment=False, seed=tr.get("seed", 0) + 1)
        n = d.get("val_n")
        if n:
            val.examples = val.examples.sample(n=min(n, len(val.examples)), random_state=0).reset_index(drop=True)
    w = int(d.get("workers", 4))
    g = torch.Generator()
    g.manual_seed(int(tr.get("seed", 0)))
    tl = DataLoader(train, batch_size=int(tr["batch_size"]), shuffle=True, num_workers=w, collate_fn=collate, drop_last=not overfit,
                    pin_memory=True, persistent_workers=w > 0, generator=g)
    vl = DataLoader(val, batch_size=int(tr.get("val_batch_size", 4)), shuffle=False, num_workers=w, collate_fn=collate, pin_memory=True)
    return train, val, tl, vl


def _jsonable(x):
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if torch.is_tensor(x):
        return x.detach().float().cpu().tolist()
    return x


def train(cfg: dict, out_dir: Path, resume: str | None = None, overfit: int | None = None, device: str = "cuda") -> dict:
    tr = cfg["train"]
    torch.manual_seed(int(tr.get("seed", 0)))
    np.random.seed(int(tr.get("seed", 0)))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    scfg = lm.SolverConfig.from_dict(cfg.get("solver"))
    model = Refiner(cfg.get("net"), bool(tr.get("learn_damping", True)), lm.damping_init(scfg)).to(device)
    dmp = [p for n, p in model.named_parameters() if n == "damping"]
    rest = [p for n, p in model.named_parameters() if n != "damping"]
    lr = float(tr["lr"])
    groups = [{"params": rest, "lr": lr}] + ([{"params": dmp, "lr": lr * float(tr.get("damping_lr_scale", 100.0))}] if dmp else [])
    opt = torch.optim.Adam(groups, lr=lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, int(tr.get("lr_step_epochs", 10)), float(tr.get("lr_gamma", 0.25)))
    amp = bool(tr.get("amp", True)) and device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    trainset, valset, tl, vl = make_loaders(cfg, overfit)
    epoch0, step, best = 0, 0, math.inf
    if resume:
        ck = torch.load(resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        epoch0, step, best = ck["epoch"] + 1, ck["step"], ck.get("best", math.inf)
    log = open(out_dir / "log.jsonl", "a")
    vlog = open(out_dir / "val.jsonl", "a")

    def save(name: str, epoch: int) -> None:
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": epoch, "step": step, "best": best, "config": cfg}, out_dir / name)

    epochs = int(tr["epochs"])
    val_grid = bool(tr.get("val_grid", True))
    every = int(tr.get("log_every", 20))
    clip = tr.get("grad_clip")
    status = open(out_dir / "status.log", "a")
    es = tr.get("early_stop") or {}
    rise_n = int(es.get("val_rise_epochs", 0))            # stop after this many consecutive epochs of rising validation error (0 = off)
    nan_run = int(es.get("nonfinite_consecutive", 0))     # stop after this many consecutive non-finite training losses (0 = off)
    nan_frac = float(es.get("nonfinite_epoch_frac", 1.0))  # ... or when this fraction of an epoch's steps had a non-finite loss
    hist = []                                              # validation key per epoch (this process)
    stop_reason = None
    model.train()
    for epoch in range(epoch0, epochs):
        trainset.set_epoch(epoch)
        t0 = time.time()
        n_ex, n_steps, n_bad, bad_run, loss_sum = 0, 0, 0, 0, 0.0
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        for batch in tl:
            n_ex += len(batch["key"])
            b = to_device(batch, device)
            ts = time.time()
            out = train_step(model, b, scfg, amp)
            loss = out["loss"]["total"]
            opt.zero_grad(set_to_none=True)
            n_steps += 1
            if not torch.isfinite(loss):
                n_bad += 1
                bad_run += 1
                if nan_run and bad_run >= nan_run:
                    stop_reason = f"{bad_run} consecutive non-finite training losses (epoch {epoch}, step {step + 1})"
                    break
            else:
                bad_run = 0
                loss_sum += float(loss.detach())
            if torch.isfinite(loss):
                scaler.scale(loss).backward()
                if clip:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(clip))
                scaler.step(opt)
                scaler.update()
            step += 1
            if step % every == 0 or step == 1:
                rec = {"step": step, "epoch": epoch, "loss": float(loss.detach()), "per_step": out["loss"]["per_step"],
                       "init_pos_sigma_p50": float(out["init"]["pos_sigma"].median()),
                       "final_pos_sigma_p50": float(out["final"]["pos_sigma"].median()),
                       "final_pos_m_p50": float(out["final"]["pos_m"].median()), "final_rot_deg_p50": float(out["final"]["rot_deg"].median()),
                       "lr": opt.param_groups[0]["lr"], "damping_lambda": lm.damping_lambda(model.damping.detach(), scfg),
                       "step_s": time.time() - ts, "finite": bool(torch.isfinite(loss)),
                       "gpu_mem_gb": torch.cuda.max_memory_allocated() / 1e9 if device.startswith("cuda") else 0.0}
                rec = _jsonable(rec)
                log.write(json.dumps(rec) + "\n")
                log.flush()
                print(f"ep {epoch} step {step} loss {rec['loss']:.4f} pos/sigma {rec['init_pos_sigma_p50']:.2f} -> "
                      f"{rec['final_pos_sigma_p50']:.2f} rot {rec['final_rot_deg_p50']:.2f} deg {rec['step_s']:.2f} s", flush=True)
            if tr.get("ckpt_every_steps") and step % int(tr["ckpt_every_steps"]) == 0:
                save("last.pt", epoch - 1)
        if stop_reason:
            status.write(f"STOP {time.strftime('%Y-%m-%d %H:%M:%S')} {stop_reason}\n")
            status.flush()
            print("STOP", stop_reason, flush=True)
            break
        if n_steps and n_bad / n_steps >= nan_frac:
            stop_reason = f"non-finite loss in {n_bad} of {n_steps} steps of epoch {epoch}"
        if not all(torch.isfinite(p_).all() for p_ in model.parameters()):
            stop_reason = f"non-finite weights after epoch {epoch}"
        train_s = time.time() - t0
        peak = torch.cuda.max_memory_allocated() / 1e9 if device.startswith("cuda") else 0.0
        sched.step()
        summ, rows = evaluate(model, vl, scfg, device, amp, grid=val_grid, max_batches=tr.get("val_max_batches"))
        summ.update({"epoch": epoch, "step": step, "epoch_s": time.time() - t0, "train_s": train_s, "train_examples": n_ex,
                     "train_loss_mean": loss_sum / max(n_steps - n_bad, 1), "train_nonfinite_steps": n_bad, "lr": opt.param_groups[0]["lr"],
                     "train_examples_per_s": n_ex / max(train_s, 1e-9), "train_peak_gpu_gb": peak})
        summ.update(summarise_by(rows))
        (out_dir / "val_rows").mkdir(exist_ok=True)
        with open(out_dir / "val_rows" / f"ep{epoch:03d}.jsonl", "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        vlog.write(json.dumps(summ) + "\n")
        vlog.flush()
        print("val", json.dumps(summ), flush=True)
        key = summ.get("grid" if val_grid else "single", {}).get("pos_sigma_p50", math.inf)
        save("last.pt", epoch)
        if tr.get("keep_epoch_ckpts"):
            save(f"ep{epoch:03d}.pt", epoch)
        is_best = key < best
        hist.append(key)
        sv = summ.get("single", {})
        gv = summ.get("grid", {})
        bands = " ".join(f"{k}:{v.get('grid', v.get('single', {})).get('pos_sigma_p50', float('nan')):.3f}/"
                         f"{100 * v.get('grid', v.get('single', {})).get('within_1sigma', float('nan')):.0f}%"
                         for k, v in summ.get("band", {}).items())
        status.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} ep {epoch:2d}/{epochs - 1} wall {summ['epoch_s'] / 60:5.1f} min "
                     f"loss {summ['train_loss_mean']:.3f} nonfinite {n_bad} lr {summ['lr']:.2e} | single p50 {sv.get('pos_sigma_p50', float('nan')):.3f}σ "
                     f"in1σ {100 * sv.get('within_1sigma', float('nan')):.1f}% | grid p50 {gv.get('pos_sigma_p50', float('nan')):.3f}σ "
                     f"in1σ {100 * gv.get('within_1sigma', float('nan')):.1f}% | grid by band (p50/in1σ) {bands}"
                     f"{' | BEST' if is_best else ''}\n")
        status.flush()
        if rise_n and len(hist) > rise_n and all(hist[-i] > hist[-i - 1] for i in range(1, rise_n + 1)):
            stop_reason = stop_reason or f"validation error rose {rise_n} epochs in a row ({', '.join(f'{h:.3f}' for h in hist[-rise_n - 1:])})"
        if is_best:
            best = key
            save("best.pt", epoch)
            with open(out_dir / "best_val_rows.jsonl", "w") as f:
                f.writelines(json.dumps(r) + "\n" for r in rows)
        if stop_reason:
            status.write(f"STOP {time.strftime('%Y-%m-%d %H:%M:%S')} {stop_reason}\n")
            status.flush()
            print("STOP", stop_reason, flush=True)
            break
    else:
        status.write(f"DONE {time.strftime('%Y-%m-%d %H:%M:%S')} best {best:.4f}\n")
    log.close()
    vlog.close()
    status.close()
    return {"best": best, "step": step, "stop": stop_reason}
