"""Does the map's PCA throw away what the query encoder says? (SpectraDINO-T diagnosis, point 3)

    uv run python scripts/feature_check.py --n 50 \\
        --run dinov2=outputs/benchmark/EXP-006+fft/thermal_quick \\
        --run student=outputs/benchmark/EXP-046/thermal_quick

For the same `--n` thermal_quick frames (evenly spaced in name order) and each encoder it replays the run's
coarse step (geoloc/eval/coarse_replay.py), takes the raw 384-d query tokens of the canvas at the best rotation
(the rotation with the highest score at the true placement) and reports, as the median over frames:
  var_share_centred  share of the tokens' variance (around the photo's own mean) that lies in the map's PCA
                     subspace: sum |C (x - mean)|^2 / sum |x - mean|^2, C = the PCA's orthonormal rows
  var_share_map_mean the same around the map's PCA mean (the PCA's own centring)
  eff_dim            participation ratio of the token covariance (how many directions carry the variance)
  cos_truth          mean over the query's valid cells of the cosine between the query cell and the map cell
                     under it at the true placement (after the PCA, unit length; centred = the pipeline's query)
  cos_random         the same at random allowed placements >= 5 cells from the truth (median of their means)
  gap                per-frame cos_truth - cos_random, median over frames; also with no query centring.
Writes <out> (JSON). The map-side number (variance the PCA keeps of the MAP tokens) is read from the manifest.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from geoloc.coarse.query import center_cells
from geoloc.eval import datasets as ds
from geoloc.eval.coarse_replay import Replay, load_run

RANDOM_PLACEMENTS = 300
MIN_DIST_CELLS = 5


def cells_cos(q: np.ndarray, qvalid: np.ndarray, win, y: int, x: int, n: int) -> float:
    """Mean cosine of the valid query cells with the map cells under placement (y, x); nan if it leaves the window."""
    m = np.asarray(win.features[y:y + n, x:x + n], np.float32)
    mv = np.asarray(win.valid[y:y + n, x:x + n], bool)
    if m.shape[:2] != (n, n):
        return float("nan")
    ok = qvalid & mv
    return float((q[ok] * m[ok]).sum(-1).mean()) if ok.any() else float("nan")


def one_frame(rp: Replay, name: str, rng) -> dict | None:
    fr = rp.frame(name)
    y, x = fr.truth_yx
    sc = fr.scores
    if not (0 <= y < sc.shape[1] and 0 <= x < sc.shape[2]) or not np.isfinite(sc[:, y, x]).any():
        return None                                              # the truth placement is not an allowed one
    r = int(np.argmax(np.where(np.isfinite(sc[:, y, x]), sc[:, y, x], -np.inf)))
    n, valid = fr.q.n, fr.q.valid[r]
    grid_tokens = np.asarray(rp.encoder(fr.q.canvases[r:r + 1]), np.float32)[0]           # (n, n, 384) raw tokens
    tok = grid_tokens[valid]
    grid = rp.grid(ds.map_name(rp.cfg, fr.row), fr.cell_m)
    pca = grid.pca
    out = {"name": name, "n_cells": int(valid.sum())}
    xc = tok - tok.mean(0)
    C = np.asarray(pca.components, np.float32)
    out["var_share_centred"] = float(((xc @ C.T) ** 2).sum() / max((xc ** 2).sum(), 1e-12))
    xm = tok - np.asarray(pca.mean, np.float32)
    out["var_share_map_mean"] = float(((xm @ C.T) ** 2).sum() / max((xm ** 2).sum(), 1e-12))
    ev = np.clip(np.linalg.eigvalsh(np.cov(xc.T)), 0, None)
    out["eff_dim"] = float(ev.sum() ** 2 / max((ev ** 2).sum(), 1e-12))
    f = np.zeros((1, n, n, C.shape[0]), np.float32)
    p = pca.project(grid_tokens)
    p /= np.maximum(np.linalg.norm(p, axis=-1, keepdims=True), 1e-12)
    f[0][valid] = p[valid]
    variants = {"centred": center_cells(f, valid[None])[0], "raw": f[0]}
    allowed = np.argwhere(np.isfinite(sc[r]))
    far = allowed[np.hypot(allowed[:, 0] - y, allowed[:, 1] - x) >= MIN_DIST_CELLS]
    pick = far[rng.choice(len(far), size=min(RANDOM_PLACEMENTS, len(far)), replace=False)] if len(far) else far
    win = fr.res.window
    for tag, q in variants.items():
        t = cells_cos(q, valid, win, y, x, n)
        rand = [cells_cos(q, valid, win, int(a), int(b), n) for a, b in pick]
        rand = [v for v in rand if np.isfinite(v)]
        out[f"cos_truth_{tag}"] = t
        out[f"cos_random_{tag}"] = float(np.median(rand)) if rand else float("nan")
        out[f"gap_{tag}"] = t - out[f"cos_random_{tag}"]
    return out


def pick_names(run_dir: Path, n: int) -> list[str]:
    names = sorted(load_run(run_dir).images["name"].astype(str))
    step = max(len(names) // n, 1)
    return names[::step][:n]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--run", action="append", required=True, metavar="LABEL=RUN_DIR",
                    help="repeatable: a label and a finished outputs/benchmark/<run>/<set> folder (its config is replayed)")
    ap.add_argument("--n", type=int, default=50, help="frames, evenly spaced in name order (default 50)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="outputs/diagnostics/feature_check.json")
    a = ap.parse_args(argv)
    runs = [r.split("=", 1) for r in a.run]
    names = pick_names(Path(runs[0][1]), a.n)
    result = {}
    for label, d in runs:
        rp = Replay(load_run(d).cfg, root=Path("."))
        rng = np.random.default_rng(a.seed)
        rows = [r for r in (one_frame(rp, nm, rng) for nm in names) if r]
        result[label] = rows
        del rp
    cols = ["var_share_centred", "var_share_map_mean", "eff_dim", "cos_truth_centred", "cos_random_centred",
            "gap_centred", "cos_truth_raw", "cos_random_raw", "gap_raw"]
    table = pd.DataFrame({lab: pd.DataFrame(rows)[cols].median() for lab, rows in result.items()})
    table.loc["n_frames"] = [len(rows) for rows in result.values()]
    print(table.round(4).to_string())
    for lab, d in runs:
        man = json.loads((Path(load_run(d).cfg["paths"]["map_store"]) / "thermal_uav_changsha" / "manifest.json").read_text())
        lv = [l for l in man["levels"] if abs(float(l["cell_m"]) - float(load_run(d).cfg["coarse"]["cell_m"])) < 1e-6]
        if lv:
            print(f"map-side PCA keeps {sum(lv[0]['pca']['explained_variance_ratio']):.3f} of the MAP token variance ({lab} run)")
            break
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(result, indent=1))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
