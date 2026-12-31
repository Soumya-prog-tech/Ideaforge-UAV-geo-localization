"""Fit the T1 query transforms with leave-one-area-out folds (geoloc/eval/t1_fit.py).

    uv run python scripts/t1_fit.py --encoder dinov2
    uv run python scripts/t1_fit.py --encoder spectradino --variants ridge nce_place --folds 0 1

Writes outputs/query_transforms/<encoder>/<variant>/{fold_<k>.npz, all.npz, folds.json, params_*.json}.
Fold k is fitted without area k (areas sorted); the transform of a frame is the one of its own area's fold.
"""

import argparse
import json
from pathlib import Path

from geoloc.coarse import qtransform as qt
from geoloc.eval.t1 import Cache, fold_table
from geoloc.eval.t1_eval import Env
from geoloc.eval.t1_fit import VARIANTS, TrainData, run_fold


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--encoder", required=True, choices=["dinov2", "spectradino"])
    ap.add_argument("--variants", nargs="+", default=["coral_frame", "coral_pool", "ridge", "nce_cell", "nce_place"],
                    choices=list(VARIANTS), help="nce_place_ext: tau grid extended to 0.0025; coral_nce_place: coral_frame, then nce_place on top")
    ap.add_argument("--folds", nargs="*", type=int, help="fold numbers to fit (default: all); use --all-areas for all.npz")
    ap.add_argument("--all-areas", action="store_true", help="also fit the deployment transform on every area")
    ap.add_argument("--only-all-areas", action="store_true")
    ap.add_argument("--cache", default="outputs/t1_cache")
    ap.add_argument("--out", default=str(qt.ROOT))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps-nce-cell", type=int, default=300)
    ap.add_argument("--steps-nce-place", type=int, default=400)
    ap.add_argument("--l2-place", type=float, default=1e-3)
    ap.add_argument("--n-eval", type=int, default=40, help="frames per inner-CV group used for the criterion")
    a = ap.parse_args()
    cache = Cache(Path(a.cache) / a.encoder)
    env = Env(a.encoder)
    data = TrainData(env, cache)
    folds = fold_table(cache.index.area)
    areas = sorted(folds)
    steps = {"nce_cell": a.steps_nce_cell, "nce_place": a.steps_nce_place, "l2_place": a.l2_place}
    out = Path(a.out)
    for v in a.variants:
        d = qt.variant_dir(a.encoder, v, out)
        d.mkdir(parents=True, exist_ok=True)
        (d / "folds.json").write_text(json.dumps(folds, indent=1))
    todo = [] if a.only_all_areas else [(areas[k], k) for k in (a.folds if a.folds else range(len(areas)))]
    if a.all_areas or a.only_all_areas:
        todo.append((None, "all"))
    for held, fid in todo:
        run_fold(env, cache, data, a.variants, held, out, fid, areas, a.seed, steps, a.n_eval)


if __name__ == "__main__":
    main()
