"""What does the XoFTR network see in the serve pipeline? Tile sizes, coarse sequence lengths and numbers of coarse matches M (CPU only).

    nice -n 19 .venv/bin/python scripts/xoftr_tile_sizes.py --preprocess submission/runs/old/preprocess --models submission/models_testonly \
        --dataset submission/devset --every 3 --wrong 3 --threads 6 --out outputs/xoftr_tiles/old.json

For every n-th DEV frame (the held-out split is not in submission/devset) the verify stage runs on the real code path (Locator.frames,
Pipeline.decode, verify_candidates) at candidates placed (a) at the true position (the best case: the matcher finds the match) and
(b) at `--wrong` seeded random places 0.5-3 km away (the matcher sees unrelated terrain). The true position is used ONLY to place those
candidates; the pipeline itself never reads it. The PyTorch XoFTR runs on the CPU and a recording wrapper keeps, per call: the two tensors'
shapes (what the TensorRT backbone gets), the two coarse sequence lengths (what the coarse engine gets) and M (what the fine engine gets).
The result is the ranges that decide the TensorRT optimisation profiles (geoloc.accel.trt_xoftr.DEFAULT_PROFILE) and says how often a
profile would be left. The numbers do not depend on the map's content, only on altitude, camera and the tile rule, so a pan map gives
the same shapes; M depends a little on the map.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preprocess", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--dataset", required=True, help="kit-format dev set: images/ + metadata.csv")
    ap.add_argument("--config", default="configs/serve/r3.yaml")
    ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--wrong", type=int, default=3)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--out", default="outputs/xoftr_tiles/tiles.json")
    a = ap.parse_args(argv)

    import cv2
    import torch
    torch.set_num_threads(a.threads)
    cv2.setNumThreads(a.threads)
    from geoloc.geometry.crs import latlon_to_utm
    from geoloc.serve import row as R
    from geoloc.serve.locator import Locator
    from geoloc.verify.matchers import XoftrMatcher
    from geoloc.verify.verify import verify_candidates, verify_gsd, verify_margin

    cfg = yaml.safe_load(open(a.config))
    cfg["verify"]["engine"] = "torch"
    cfg["verify"]["xoftr"]["weights"] = os.path.join(a.models, "xoftr.ckpt")
    cfg["coarse"]["query"]["transform_dir"] = os.path.join(a.models, "query_transform")
    cfg["coarse"]["cfog"] = {"enabled": False}
    log = []

    class Rec(XoftrMatcher):
        def _match(self, q, m):
            s = min(1.0, self.max_side / max(*q.shape, *m.shape))
            t0, t1 = self._tensor(q, s), self._tensor(m, s)
            data = {"image0": t0, "image1": t1}
            with self.torch.inference_mode():
                self.model(data)
            conf = data["mconf_f"].cpu().numpy()
            log.append({"q_hw": list(t0.shape[2:]), "m_hw": list(t1.shape[2:]), "seq_q": int(t0.shape[2] // 8 * (t0.shape[3] // 8)),
                        "seq_m": int(t1.shape[2] // 8 * (t1.shape[3] // 8)), "M": int(len(data["b_ids"])), "n_match": int(len(conf))})
            from geoloc.verify.matchers import to_full_res
            return (to_full_res(data["mkpts0_f"].cpu().numpy(), s), to_full_res(data["mkpts1_f"].cpu().numpy(), s), conf)

    matcher = Rec({"matcher": "xoftr", "xoftr": {"weights": cfg["verify"]["xoftr"]["weights"]}}, device="cpu")
    from geoloc.serve.gate import ServeGate  # noqa: F401 (the gate is not used here)
    loc = Locator(cfg, store_dir=os.path.join(a.preprocess, "features"), map_dir=os.path.join(a.preprocess, "map"), encoder=None, matcher=matcher,
                  gate=None, log=lambda m: None)
    meta = pd.read_csv(Path(a.dataset) / "metadata.csv", dtype=str)
    rng = np.random.default_rng(0)
    rows = []
    for k in range(0, len(meta), a.every):
        raw_row = meta.iloc[k].to_dict()
        truth = (float(raw_row["lat_gtruth"]), float(raw_row["lon_gtruth"]))
        row = {c: v for c, v in raw_row.items() if c not in ("lat_gtruth", "lon_gtruth")}
        r = R.parse_row(row)
        raw = cv2.imread(str(Path(a.dataset) / "images" / r["filename"]), cv2.IMREAD_UNCHANGED)
        m = R.meta_series(r, loc.epsg, loc.conventions, cfg["scoring"])
        _, p_fine, cam = loc.frames(raw, r)
        cell = loc.pipe.cell_for(m, cam)
        fine = loc.pipe.decode(p_fine, m, cam)
        te, tn, _ = latlon_to_utm(truth[0], truth[1], epsg=loc.epsg)
        peaks = [{"rank": 1, "e": float(te), "n": float(tn), "score": 1.0, "rotation_deg": 0.0}]
        for j in range(a.wrong):
            ang, dist = rng.uniform(0, 2 * np.pi), rng.uniform(500, 3000)
            peaks.append({"rank": j + 2, "e": float(te + dist * np.cos(ang)), "n": float(tn + dist * np.sin(ang)), "score": 1.0, "rotation_deg": 0.0})
        for pk in peaks:
            log.clear()
            v = verify_candidates(fine, m, cam, loc.pipe.map, [pk], matcher, loc.pipe.vcfg, cell)
            for rec in log:
                rows.append({"frame": r["filename"], "agl": r["alt"], "cell_m": cell, "true_place": pk["rank"] == 1, **rec,
                             "verified": bool(v.checks[0].verified), "inliers": int(v.checks[0].n_inliers)})
        if len(rows) and (k // a.every) % 10 == 0:
            print(f"  frame {k}/{len(meta)}: {len(rows)} calls", flush=True)
    df = pd.DataFrame(rows)
    q = lambda s: {"min": float(s.min()), "p5": float(s.quantile(.05)), "median": float(s.median()), "p95": float(s.quantile(.95)), "max": float(s.max())}   # noqa: E731
    hw = pd.concat([pd.Series([h for h, w in df.q_hw]), pd.Series([w for h, w in df.q_hw]), pd.Series([h for h, w in df.m_hw]), pd.Series([w for h, w in df.m_hw])])
    summ = {"calls": len(df), "frames": df.frame.nunique(), "image_side_px": q(hw), "query_hw_max": int(max(max(x) for x in df.q_hw)),
            "map_hw_max": int(max(max(x) for x in df.m_hw)), "seq": q(pd.concat([df.seq_q, df.seq_m])), "M_all": q(df.M),
            "M_true_place": q(df[df.true_place].M), "M_wrong_place": q(df[~df.true_place].M),
            "verified_true_place": float(df[df.true_place].verified.mean()), "verified_wrong_place": float(df[~df.true_place].verified.mean()),
            "share_M_above": {str(t): float((df.M > t).mean()) for t in (256, 512, 1024, 1536, 2048)}}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"summary": summ, "calls": rows}, indent=1))
    print(json.dumps(summ, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
