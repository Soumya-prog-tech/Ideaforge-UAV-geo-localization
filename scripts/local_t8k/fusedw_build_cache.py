"""Cache, per frame, what training W against the fused coarse score needs (nano_t8k code, current W = w8B, PyTorch).

    UAVLOC_DATA=~/interiit_local/root python build_cache.py <kit metadata.csv> <out_dir>

Per frame (<out_dir>/<filename>.npz):
  tokens (R, n, n, 384) fp16   raw DINOv2 tokens of the R canvases (rotations x polarity) exactly as the search encodes them
  valid  (R, n, n) bool        query cell validity
  offsets_deg, polarity (R,)   canvas heading offsets / polarity
  cell_m, n, footprint_m       level and canvas size; footprint (w, h, diag)
  prior_en, truth_en           search centre and true position (UTM of the level grid)
  pool_e, pool_n, pool_ci      the K coarse candidates (DINOv2 NMS order) and the canvas index that found each
  pool_scfog, pool_zcfog       CFOG score (fuse_div) and its z over the pool (CFOG does not depend on W)
  sigma_m                      the frame's scoring sigma
The first frame also checks that the training chain (t1_w384.pipeline_t_coral with W = w8B) reproduces the deployed query cells.
"""
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

ROOT = Path(os.environ["UAVLOC_DATA"])
sys.path.insert(0, str(ROOT / "code"))
os.environ.setdefault("TORCH_HOME", str(ROOT / "models" / "torch"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from geoloc.coarse.cfog_rerank import rerank, settings as cfog_settings  # noqa: E402
from geoloc.coarse.query import encode_canvases  # noqa: E402
from geoloc.coarse.search import coarse_locate  # noqa: E402
from geoloc.coarse.stats import grid_transform, encoder_of  # noqa: E402
from geoloc.geometry.crs import latlon_to_utm  # noqa: E402
from geoloc.serve import row as R  # noqa: E402
from geoloc.serve.engine import prepare_encoder  # noqa: E402
from geoloc.serve.locator import Locator  # noqa: E402


def main():
    meta_csv, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(open(ROOT / "code" / "config.yaml"))
    cfg["coarse"]["query"]["transform_dir"] = str(ROOT / "models" / "query_transform")
    log = lambda *a: print(*a, flush=True)  # noqa: E731
    enc = prepare_encoder(cfg, str(ROOT / "models"), log)
    loc = Locator(cfg, store_dir=str(ROOT / "preprocess" / "features"), map_dir=str(ROOT / "preprocess" / "map"),
                  encoder=enc, matcher=None, gate=None, log=log)
    pipe = loc.pipe
    rows = pd.read_csv(meta_csv, dtype=str)
    radius = float(cfg["prior"]["radius_m"])
    k_pool = int(cfog_settings(cfg["coarse"])["k"])
    fuse_div = int(cfog_settings(cfg["coarse"])["fuse_div"])
    checked = False
    t0 = time.time()
    for i, rr in enumerate(rows.to_dict("records")):
        fn = rr["filename"]
        dst = out / (fn + ".npz")
        if dst.exists():
            continue
        r = R.parse_row(rr)
        raw = cv2.imread(str(ROOT / "dataset" / "images" / fn), cv2.IMREAD_UNCHANGED)
        meta = R.meta_series(r, loc.epsg, loc.conventions, cfg["scoring"])
        p_coarse, _, cam = loc.frames(raw, r)
        cell = pipe.cell_for(meta, cam)
        img = pipe.decode(p_coarse, meta, cam, cell)
        grid = pipe.grids[cell]
        ccfg = pipe.ccfg if cell == float(pipe.ccfg["cell_m"]) else {**pipe.ccfg, "cell_m": cell}
        pe, pn, _ = latlon_to_utm(r["lat_sc"], r["lon_sc"], epsg=grid.epsg)
        q, res = coarse_locate(img, meta, cam, grid, (float(pe), float(pn)), ccfg, pipe.encoder, radius)
        if res is None or not res.peaks:
            log(f"{fn}: no coarse candidate, skipped")
            continue
        res2 = rerank(res, q, pipe.cfog_map, ccfg)
        pool = res.peaks[:k_pool]
        rows_pool = res2.cfog_pool
        sc = np.array([np.nan if p[f"s_cfog_d{fuse_div}"] is None else p[f"s_cfog_d{fuse_div}"] for p in rows_pool], float)
        fin = np.isfinite(sc)
        z = np.zeros_like(sc)
        if fin.sum() > 1 and sc[fin].std() > 0:
            z[fin] = (sc[fin] - sc[fin].mean()) / sc[fin].std()
        ci = []
        for p in pool:
            m = np.where((np.abs(q.offsets_deg - p["rotation_deg"]) < 1e-6) & (q.polarity == int(p.get("polarity", 0))))[0]
            ci.append(int(m[0]))
        _, valid, _, tokens = encode_canvases(q.canvases, q.valid_px, pipe.encoder, grid.pca, ccfg["query"], None, return_tokens=True)
        if not checked:
            check_chain(cfg, grid, tokens, valid, q, ccfg, log)
            checked = True
        te, tn, _ = latlon_to_utm(float(rr["lat_gtruth"]), float(rr["lon_gtruth"]), epsg=grid.epsg)
        gsd = max(float(rr["alt"]), 100.0) / float(rr["cam_fx"])
        np.savez(dst, tokens=tokens.astype(np.float16), valid=valid, offsets_deg=np.asarray(q.offsets_deg, float),
                 polarity=np.asarray(q.polarity, int), cell_m=cell, n=q.n, footprint_m=np.asarray(q.footprint_m, float),
                 prior_en=np.array([pe, pn], float), truth_en=np.array([te, tn], float),
                 pool_e=np.array([p["e"] for p in pool]), pool_n=np.array([p["n"] for p in pool]), pool_ci=np.array(ci),
                 pool_scfog=sc, pool_zcfog=z, sigma_m=np.sqrt(64.0 + (3 * gsd) ** 2))
        if (i + 1) % 25 == 0:
            log(f"{i + 1}/{len(rows)} cached, {(time.time() - t0) / (i + 1):.1f} s/frame")
    log("done")


def check_chain(cfg, grid, tokens, valid, q, ccfg, log):
    """The training chain with the deployed W must give the deployed query cells (q.features)."""
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import fusedw_chain as T  # verbatim copy of the repo's differentiable chain (geoloc/eval/t1_w384.py)
    from geoloc.coarse import qtransform as qt
    st = grid_transform(grid, ccfg["query"], encoder=encoder_of(ccfg))
    W, b, _ = qt.load_affine(ROOT / "models" / "query_transform" / "all.npz")
    shrink, eps = float(ccfg["query"]["coral_shrink"]), float(ccfg["query"]["stats_eps"])
    cm_half = torch.from_numpy(qt.sym_pow(qt.shrink(np.asarray(st.stats.cov, np.float64), shrink), 0.5, 0.0))
    with torch.no_grad():
        f = T.pipeline_t_coral(torch.from_numpy(tokens.astype(np.float32)), torch.from_numpy(valid),
                               torch.from_numpy(W.astype(np.float32)), torch.from_numpy(b.astype(np.float32)),
                               torch.from_numpy(np.asarray(grid.pca.mean, np.float32)), torch.from_numpy(np.asarray(grid.pca.components, np.float32)),
                               cm_half, shrink, eps).numpy()
    v = q.valid
    cos = (f[v] * q.features[v]).sum(-1)
    log(f"CHAIN CHECK: training chain vs deployed cells: cosine min {cos.min():.6f} median {np.median(cos):.6f} over {int(v.sum())} cells")


if __name__ == "__main__":
    main()
