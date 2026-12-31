"""nce_place_384 (geoloc/eval/t1_w384.py): fit, held-out evaluation, and the new-PCA simulation. DINOv2 only.

    uv run python scripts/t1_w384.py fit [--folds 0 1] [--all-areas]      # outputs/query_transforms/dinov2/nce_place_384/
    uv run python scripts/t1_w384.py eval                                  # LOAO, the map's own PCA   -> outputs/t1_eval/dinov2/rows_w384.parquet
    uv run python scripts/t1_w384.py sim [--folds 0 1]                     # LOAO, a fresh PCA per area -> outputs/t1_checks/newpca/rows_fold<k>_w384.parquet

`eval` also scores the identity (= m1) through the same code ("m1_pre"), as a check that the 384-d pipeline is m1.

W trained through coral_frame (docs/experiments/T1_nce384_coral_train.md):
    fit  --variant nce_place_384_coral [--seed 1]    # outputs/query_transforms/dinov2/nce_place_384_coral[_s1]/; --variant nce_place_384 --seed 1 -> nce_place_384_s1
    eval --coral-train [--seeds 0 1]                 # E1: m1_pre, coral_pre, nce_place_384 (M1), Q4 (old W + coral), newQ4 (new Tungsten + coral) -> rows_coral_train.parquet
    sim  --coral-train [--folds ..]                  # E2: the same variants (seed 0) with a fresh PCA per held-out area -> rows_fold<k>_coral_train.parquet
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from geoloc.coarse import qtransform as qt
from geoloc.eval import t1_pca as tp
from geoloc.eval import t1_w384 as w
from geoloc.eval.t1 import Cache, fold_table
from geoloc.eval.t1_eval import MAP_SITE, Env, evaluate

from geoloc.offline.features import PCA, Dinov2Encoder, store_for
from geoloc.offline.map_store import PreparedMap

ENCODER = "dinov2"
SEED = 0


def stored_pcas(env) -> dict:
    """{cell_m: PCA} of every level of the map store (read from its manifest)."""
    man = json.loads((store_for(env.cfg, MAP_SITE) / "manifest.json").read_text())
    return {float(l["cell_m"]): PCA.from_dict(l["pca"]) for l in man["levels"]}


def per_area(folds: dict, directory: Path):
    """area -> (W, b) of the fold that left the area out (guarded: the fold file lists the area as held out)."""
    qt.check_fold_files(directory, folds)
    ft = qt.FileTransforms(directory, "area")
    return lambda area: ft.for_area(area)[:2]


def cmd_fit(a, env, cache):
    raw = tp.RawCache(tp.ROOT / "q_raw" / ENCODER, cache)
    pca8 = stored_pcas(env)[8.0]
    folds = fold_table(cache.index.area)
    areas = sorted(folds, key=folds.get)
    seed = a.seed if a.seed is not None else SEED
    d = qt.variant_dir(ENCODER, w.variant_folder(a.variant, seed), Path(a.transforms))
    d.mkdir(parents=True, exist_ok=True)
    (d / "folds.json").write_text(json.dumps(folds, indent=1))
    for area, k in sorted(folds.items(), key=lambda t: t[1]):
        if a.folds and k not in a.folds:
            continue
        w.run_fold(env, cache, raw, pca8, area, Path(a.transforms), k, areas, seed, a.steps, a.n_eval, variant=a.variant)
    if a.all_areas or a.only_all_areas:
        w.run_fold(env, cache, raw, pca8, None, Path(a.transforms), "all", areas, seed, a.steps, a.n_eval, variant=a.variant)


def coral_train_fns(env, pcas, folds, seeds, root):
    """The E1 / E2 variants as t1_eval transforms of raw tokens: the identity ones (m1_pre, coral_pre) and, per seed, the old W through M1
    (nce_place_384) and through coral (Q4), and the new Tungsten through coral (newQ4). Each frame is served by the fold that never saw its area."""
    fns = {"m1_pre": w.chain_fn(env, pcas, None, "m1"), "coral_pre": w.chain_fn(env, pcas, None, "coral")}
    for s in seeds:
        old = per_area(folds, qt.variant_dir(ENCODER, w.variant_folder(w.VARIANT, s), root))
        new = per_area(folds, qt.variant_dir(ENCODER, w.variant_folder(w.VARIANT_CORAL, s), root))
        fns[f"nce_place_384@s{s}"] = w.chain_fn(env, pcas, old, "m1")
        fns[f"Q4@s{s}"] = w.chain_fn(env, pcas, old, "coral")
        fns[f"newQ4@s{s}"] = w.chain_fn(env, pcas, new, "coral")
    return fns


def cmd_eval_coral_train(a, env, cache):
    import pandas as pd
    raw = tp.RawCache(tp.ROOT / "q_raw" / ENCODER, cache)
    folds = fold_table(cache.index.area)
    fns = coral_train_fns(env, stored_pcas(env), folds, a.seeds, Path(a.transforms))
    frames = None if not a.limit else np.unique(np.linspace(0, len(cache) - 1, a.limit).round().astype(int))
    rows = evaluate(env, w.TokenCache(raw), fns, frames)
    out = Path(a.out or "outputs/t1_eval/dinov2/rows_coral_train.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    rows.to_parquet(out)
    print(rows.groupby("variant", sort=False).r1.mean().round(4).to_dict())


def cmd_eval(a, env, cache):
    if a.coral_train:
        return cmd_eval_coral_train(a, env, cache)
    raw = tp.RawCache(tp.ROOT / "q_raw" / ENCODER, cache)
    folds = fold_table(cache.index.area)
    pcas = stored_pcas(env)
    d = qt.variant_dir(ENCODER, w.VARIANT, Path(a.transforms))
    ident = lambda f, va, r: f
    rows = []
    for name, weights in (("m1_pre", None), (w.VARIANT, per_area(folds, d))):
        wc = w.W384Cache(raw, pcas, env, weights)
        r = evaluate(env, wc, {name: ident})
        rows.append(r)
    out = Path("outputs/t1_eval") / ENCODER / "rows_w384.parquet"
    import pandas as pd
    pd.concat(rows).to_parquet(out)
    print(pd.concat(rows).groupby("variant").r1.mean().round(4).to_dict())


def cmd_sim(a, env, cache):
    import pandas as pd
    fcfg = env.cfg["features"]
    pm = PreparedMap(tp.MAP_DIR, "rgb", num_threads=4)
    enc = Dinov2Encoder(fcfg["model"], fp16=fcfg["fp16"])
    raw_q = tp.RawCache(tp.ROOT / "q_raw" / ENCODER, cache)
    stored = stored_pcas(env)
    folds = fold_table(cache.index.area)
    d = qt.variant_dir(ENCODER, w.VARIANT, Path(a.transforms))
    res = tp.ROOT / "newpca"
    res.mkdir(parents=True, exist_ok=True)
    resolve = per_area(folds, d)
    ident = lambda f, va, r: f
    for area, k in sorted(folds.items(), key=lambda t: t[1]):
        if a.folds and k not in a.folds:
            continue
        dest = res / (f"rows_fold{k}_coral_train.parquet" if a.coral_train else f"rows_fold{k}_w384.parquet")
        if dest.exists():
            print(f"[t1 w384] fold {k} ({area}): done, skipped")
            continue
        t0 = time.time()
        frames = np.flatnonzero((cache.index.area == area).to_numpy())
        levels = sorted(set(cache.index.cell_m.iloc[frames]))
        bounds = tp.fold_bounds(cache.index, area, pm.bounds)
        pcas, new_feats = {}, {}
        for c in levels:
            pcas[c] = tp.fit_region_pca(pm, enc, fcfg, bounds, c)
            rawmap = np.load(tp.ROOT / "map_raw" / f"l{int(c):03d}m_raw.npy", mmap_mode="r")
            new_feats[c] = tp.reproject_map(rawmap, np.asarray(env.level(c).grid.valid), pcas[c], env.device)
        env_p = tp.EnvPCA(env, new_feats)
        rows = {}
        if a.coral_train:       # E2: seed 0 only; the identity variants and the old W (M1 and coral) next to the new Tungsten (coral)
            fns = coral_train_fns(env_p, pcas, folds, [0], Path(a.transforms))
            rows["all"] = evaluate(env_p, w.TokenCache(raw_q), fns, frames)
        else:
            for name, weights in (("m1_pre", None), (w.VARIANT, resolve)):
                rows[name] = evaluate(env_p, w.W384Cache(raw_q, pcas, env_p, weights), {name: ident}, frames)
        out = pd.concat(rows.values())
        out["fold"] = k
        out.to_parquet(dest)
        print(f"[t1 w384] fold {k} ({area}) {len(frames)} frames, {time.time() - t0:.0f} s: R@1 "
              + str(out.groupby("variant").r1.mean().round(3).to_dict()))
        del env_p, new_feats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["fit", "eval", "sim"])
    ap.add_argument("--cache", default="outputs/t1_cache")
    ap.add_argument("--transforms", default=str(qt.ROOT))
    ap.add_argument("--folds", nargs="*", type=int)
    ap.add_argument("--all-areas", action="store_true")
    ap.add_argument("--only-all-areas", action="store_true")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--n-eval", type=int, default=40)
    ap.add_argument("--variant", default=w.VARIANT, choices=sorted(w.CHAINS), help="fit: nce_place_384 (trained through M1) or nce_place_384_coral (through coral_frame)")
    ap.add_argument("--seed", type=int, default=None, help="fit: seed (default 0 = the files the pipeline reads; 1 -> <variant>_s1)")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1], help="eval --coral-train: the fit seeds to score")
    ap.add_argument("--coral-train", action="store_true", help="eval / sim: the E1 / E2 variants of the coral-in-training experiment")
    ap.add_argument("--limit", type=int, help="eval --coral-train: only this many evenly spaced frames (smoke test)")
    ap.add_argument("--out", help="eval --coral-train: output parquet")
    a = ap.parse_args()
    cache = Cache(Path(a.cache) / ENCODER)
    env = Env(ENCODER)
    {"fit": cmd_fit, "eval": cmd_eval, "sim": cmd_sim}[a.cmd](a, env, cache)


if __name__ == "__main__":
    main()
