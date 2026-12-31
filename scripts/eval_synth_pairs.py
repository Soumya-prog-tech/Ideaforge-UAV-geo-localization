"""Matcher accuracy on the synthetic thermal <-> satellite pairs (configs/splits_visloc_synthetic.yaml).

Usage:
    uv run python scripts/eval_synth_pairs.py --roles val report --matchers xoftr minima_loftr \
        --out outputs/synth_eval/pre --limit 20

Per pair (geoloc/synth/pairs.py): the thermal query (day and night) normalised to the reference frame with a seeded
rotation / scale error, CLAHE on both images as in the fine stage (verify.contrast), matched by each matcher with
the fine stage's settings (configs/default.yaml verify, the matcher's own block). Metrics:
- n_matches, n_correct and precision: matches within --px of the ground truth (ref px);
- similarity fit (the fine stage's model, MAGSAC++): inliers, verified (>= verify.min_inliers), centre error
  (the refined position, ref px and metres);
- homography fit: mean corner error (ref px) -> AUC@3/5/10 px over the pairs (inf without a fit).
Writes pairs.parquet (one row per pair x matcher) and summary.csv (per matcher x role x thermal x kind).
--weights-dir replaces the directory of every local weights file (e.g. a Kaggle input folder).
"""

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from geoloc.eval.benchmark import load_config  # noqa: E402
from geoloc.synth.evaluate import eval_pair, matcher_cfg, summarise  # noqa: E402
from geoloc.synth.pairs import KINDS, load_split, normalise_pair, read_sample  # noqa: E402
from geoloc.verify.matchers import make_matcher  # noqa: E402

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--split", default="configs/splits_visloc_synthetic.yaml")
    ap.add_argument("--root", default=None, help="dataset root (default: the split file's)")
    ap.add_argument("--roles", nargs="+", default=["val", "report"])
    ap.add_argument("--matchers", nargs="+", default=["xoftr", "minima_xoftr", "minima_loftr", "superpoint_lightglue"])
    ap.add_argument("--thermal", nargs="+", default=list(KINDS))
    ap.add_argument("--weights-dir", default=None)
    ap.add_argument("--xoftr-weights", default=None, help="a fine-tuned checkpoint (.ckpt / .safetensors) for `xoftr`")
    ap.add_argument("--rot-err-deg", type=float, default=4.0)
    ap.add_argument("--scale-err", type=float, default=0.05)
    ap.add_argument("--px", type=float, default=3.0, help="correct-match / right-answer threshold, ref px")
    ap.add_argument("--limit", type=int, default=None, help="first N samples per role (smoke test)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)

    vcfg = load_config("configs/default.yaml", dataset="thermal_uav")["verify"]
    vcfg = {**vcfg, "contrast": "clahe", "polarity": "normal"}
    splits = {r: load_split(args.split, r, args.root) for r in args.roles}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in args.matchers:
        matcher = make_matcher(matcher_cfg(vcfg, name, args.weights_dir, args.xoftr_weights), device=args.device)
        t0 = time.perf_counter()
        for role, df in splits.items():
            df = df.head(args.limit) if args.limit else df
            for _, row in df.iterrows():
                for th in args.thermal:
                    p = normalise_pair(read_sample(row, th), args.rot_err_deg, args.scale_err)
                    rows.append({"matcher": name, "role": role, "thermal": th, "kind": row["kind"], "id": row["id"],
                                 "map": row["map"], "gsd_m": row["gsd_m"],
                                 **eval_pair(matcher, p, vcfg, args.px, float(row["ref_gsd_m"]))})
        print(f"{name}: {time.perf_counter() - t0:.0f} s", flush=True)
        del matcher
    df = pd.DataFrame(rows)
    df.to_parquet(out / "pairs.parquet")
    s = summarise(df, args.px)
    s.to_csv(out / "summary.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(s[s["kind"] == "all"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
