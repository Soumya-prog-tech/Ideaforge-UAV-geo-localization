"""Train the pose refiner (geoloc.refine.train). GPU job: give the command, do not run it during a bench run.

    PYTHONPATH=. python scripts/refine_train.py --config configs/refine/refiner_v1.yaml [--name NAME] [--resume PATH]
    PYTHONPATH=. python scripts/refine_train.py --config configs/refine/overfit100.yaml --overfit 100         # sanity check (c)

Writes to train.out_root / NAME (default: the config's stem + a time stamp): config.yaml, log.jsonl, val.jsonl, last.pt, best.pt.
"""

import argparse
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def main(argv=None) -> int:
    from geoloc.refine.train import load_config, train
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--name")
    ap.add_argument("--resume")
    ap.add_argument("--overfit", type=int, help="train and evaluate on the first N train examples (sorted keys), fixed draws, no augmentation")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    if a.epochs:
        cfg["train"]["epochs"] = a.epochs
    if a.overfit:
        cfg.setdefault("train", {})["overfit"] = a.overfit
    name = a.name or f"{Path(a.config).stem}-{time.strftime('%Y%m%d-%H%M')}"
    out = Path(cfg["train"]["out_root"]) / name
    print("run dir", out, flush=True)
    r = train(cfg, out, resume=a.resume, overfit=a.overfit, device=a.device)
    print("done", r, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
