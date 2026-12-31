"""Per frame: the 40-candidate coarse pool with its DINOv2 and CFOG numbers, under the CURRENT W of <root>/models (nano_t8k coarse + CFOG
rerank, exactly the serve path up to verification). One JSON line per frame -> fits a per-frame CFOG fusion weight offline.

    UAVLOC_DATA=<root> python cache_pool.py <kit dir (images/ + metadata.csv)> <out.jsonl>

Per frame: cell_m, n, agl, native_gsd_m, sigma_m, truth (E, N), the coarse signals (s1, s2, z, ...), and per candidate: e, n, rank_dino,
score (DINOv2 masked mean cosine), s_cfog (fuse_div, NaN where CFOG could not score), dist_m to the truth.
Resumable: frames already in out.jsonl are skipped.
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
from geoloc.coarse.search import coarse_locate  # noqa: E402
from geoloc.geometry.camera import intrinsics_from_config  # noqa: E402
from geoloc.geometry.crs import latlon_to_utm  # noqa: E402
from geoloc.serve import row as R  # noqa: E402
from geoloc.serve.engine import prepare_encoder  # noqa: E402
from geoloc.serve.locator import Locator  # noqa: E402


def main():
    kit, out = Path(sys.argv[1]), Path(sys.argv[2])
    done = set()
    if out.exists():
        done = {json.loads(l)["filename"] for l in out.read_text().splitlines() if l.strip()}
    cfg = yaml.safe_load(open(ROOT / "code" / "config.yaml"))
    cfg["coarse"]["query"]["transform_dir"] = str(ROOT / "models" / "query_transform")
    log = lambda *a: print(*a, flush=True)  # noqa: E731
    enc = prepare_encoder(cfg, str(ROOT / "models"), log)
    loc = Locator(cfg, store_dir=str(ROOT / "preprocess" / "features"), map_dir=str(ROOT / "preprocess" / "map"),
                  encoder=enc, matcher=None, gate=None, log=log)
    pipe = loc.pipe
    radius = float(cfg["prior"]["radius_m"])
    s = cfog_settings(cfg["coarse"])
    k_pool, fuse_div = int(s["k"]), int(s["fuse_div"])
    rows = pd.read_csv(kit / "metadata.csv", dtype=str).to_dict("records")
    t0, n_new = time.time(), 0
    with open(out, "a") as fo:
        for i, rr in enumerate(rows):
            fn = rr["filename"]
            if fn in done:
                continue
            r = R.parse_row(rr)
            raw = cv2.imread(str(kit / "images" / fn), cv2.IMREAD_UNCHANGED)
            meta = R.meta_series(r, loc.epsg, loc.conventions, cfg["scoring"])
            p_coarse, _, cam = loc.frames(raw, r)
            cell = pipe.cell_for(meta, cam)
            img = pipe.decode(p_coarse, meta, cam, cell)
            grid = pipe.grids[cell]
            ccfg = pipe.ccfg if cell == float(pipe.ccfg["cell_m"]) else {**pipe.ccfg, "cell_m": cell}
            pe, pn, _ = latlon_to_utm(r["lat_sc"], r["lon_sc"], epsg=grid.epsg)
            q, res = coarse_locate(img, meta, cam, grid, (float(pe), float(pn)), ccfg, pipe.encoder, radius)
            te, tn, _ = latlon_to_utm(float(rr["lat_gtruth"]), float(rr["lon_gtruth"]), epsg=grid.epsg)
            agl = float(meta.agl)
            native = agl / float(intrinsics_from_config(cam)[0, 0])
            gsd = max(float(rr["alt"]), 100.0) / float(rr["cam_fx"])
            rec = {"filename": fn, "cell_m": cell, "n": None if q is None else int(q.n), "agl": agl, "native_gsd_m": native,
                   "sigma_m": float(np.sqrt(64.0 + (3 * gsd) ** 2)), "truth": [float(te), float(tn)], "signals": {}, "pool": []}
            if res is not None and res.peaks:
                res2 = rerank(res, q, pipe.cfog_map, ccfg)
                rec["signals"] = {k: (float(v) if isinstance(v, (int, float, np.floating)) else None) for k, v in res.signals.items()}
                for j, (p, pr) in enumerate(zip(res.peaks[:k_pool], res2.cfog_pool)):
                    sc = pr.get(f"s_cfog_d{fuse_div}")
                    rec["pool"].append({"rank_dino": j + 1, "e": float(p["e"]), "n": float(p["n"]), "score": float(p["score"]),
                                        "s_cfog": None if sc is None else float(sc),
                                        "dist_m": float(np.hypot(p["e"] - te, p["n"] - tn))})
            fo.write(json.dumps(rec) + "\n")
            fo.flush()
            n_new += 1
            if n_new % 25 == 0:
                log(f"{n_new} new frames cached ({i + 1}/{len(rows)}), {(time.time() - t0) / n_new:.1f} s/frame")
    log("done")


if __name__ == "__main__":
    main()
