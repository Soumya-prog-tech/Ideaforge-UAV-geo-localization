"""End to end WITHOUT Docker: `code/run serve` over the kit's protocol on a kit-format dev set, scored with the kit's harness/score.py.

    UAVLOC layout (a folder with code/, models/, preprocess/, dataset/ -> the dev set; see --help of scripts/serve_determinism.py)

    .venv/bin/python scripts/serve_e2e.py --root submission/runs/old --dataset submission/devset --out submission/runs/old/e2e \
        [--limit 40] [--shuffle 1] [--python .venv/bin/python]

Starts `code/run serve` once (the same command line, environment variable UAVLOC_DATA instead of the /data mounts), waits for READY, sends the
metadata rows one at a time (the kit's header line first), writes the run folder the harness writes -- results.csv (filename,status,lat,lon,
confidence), timing.csv (seconds per image), serve.stderr.log -- plus summary.json, and prints the kit's score.py report with the
numbers that matter here: accuracy score, answer rate, wrong answers, seconds per image, images where the 29.0 s soft or hard deadline fired; the per-stage table (scripts/stage_table.py) goes to <out>/stages.json.
Only the rows of the given metadata.csv are sent (dev frames: never pass the held-out split).
"""

import argparse
import csv
import json
import os
import random
import re
import statistics
import subprocess
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from serve_driver import serve_session  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="UAVLOC_DATA folder with code/, models/, preprocess/")
    ap.add_argument("--dataset", required=True, help="kit-format dev set: images/ + metadata.csv (linked as <root>/dataset)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--shuffle", type=int, help="seed of a shuffled order (the answer of an image must not depend on the order)")
    ap.add_argument("--score", default="team_kit/harness/score.py")
    a = ap.parse_args(argv)

    root, out = Path(a.root).resolve(), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ds = root / "dataset"
    if not ds.exists():
        ds.symlink_to(Path(a.dataset).resolve())
    meta = Path(a.dataset) / "metadata.csv"
    lines = meta.read_text().splitlines()
    header, rows = lines[0], [r for r in lines[1:] if r.strip()]
    if a.shuffle is not None:
        random.Random(a.shuffle).shuffle(rows)
    if a.limit:
        rows = rows[:a.limit]
    env = {**os.environ, "UAVLOC_DATA": str(root)}
    results, timing = [], []
    with serve_session([a.python, str(root / "code" / "run"), "serve"], env, out / "serve.stderr.log", header) as s:
        print(f"READY after {s.ready_s:.0f} s; {len(rows)} images", flush=True)
        for i, row in enumerate(rows):
            fn = row.split(",", 1)[0]
            line, secs = s.ask(row, fn, timeout=60)
            if line is None:
                results.append((fn, "no_match", "", "", ""))
                timing.append((fn, 30.0, "no answer within 60 s"))
            else:
                p = line.split(",")
                results.append((fn, p[2], p[3], p[4], p[5] if len(p) > 5 else ""))
                timing.append((fn, secs, ""))
            if (i + 1) % 25 == 0:
                print(f"  {i + 1}/{len(rows)}  last {secs:.1f} s  mean {statistics.mean(t[1] for t in timing):.1f} s", flush=True)
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename", "status", "lat", "lon", "confidence"])
        w.writerows(results)
    with open(out / "timing.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename", "seconds", "note"])
        w.writerows(timing)
    sub = out / "dataset_subset.csv"
    sub.write_text("\n".join([header] + rows) + "\n")
    rep = subprocess.run([a.python, a.score, str(out / "results.csv"), str(sub), "--json", str(out / "score.json")], capture_output=True, text=True)
    print(rep.stdout + rep.stderr)
    secs = [t[1] for t in timing]
    err = (out / "serve.stderr.log").read_text(errors="replace")
    slow = [ln for ln in err.splitlines() if "SLOW(" in ln or "HARD TIMEOUT" in ln or "] DEADLINE " in ln]
    n_match = sum(r[1] == "match" for r in results)
    summ = {"images": len(rows), "ready_s": round(s.ready_s, 1), "answered": n_match, "answer_rate": round(n_match / max(len(rows), 1), 4),
            "seconds_mean": round(statistics.mean(secs), 2), "seconds_median": round(statistics.median(secs), 2), "seconds_max": round(max(secs), 2),
            "past_soft_deadline_or_hard_stop": len(slow), "slow_lines": slow[:10], "start_up_failed": "START-UP FAILED" in err}
    # TensorRT honesty: with an engine configured, a PyTorch fallback anywhere (start-up lines, per-image fb=N) makes this run exit non-zero
    cfgy = yaml.safe_load((root / "code" / "config.yaml").read_text())
    wants = [k for k, v in (("verify.engine", cfgy["verify"].get("engine")), ("features.engine", cfgy["features"].get("engine"))) if v not in (None, "torch")]
    fb_lines = [ln.split("] ", 1)[-1] for ln in err.splitlines() if "TRT FALLBACK" in ln]
    fb_images = sum(1 for ln in err.splitlines() if "STAGES " in ln and re.search(r" fb=[1-9]", ln))
    summ["trt"] = {"engines_configured": wants, "fallback_lines": len(fb_lines), "images_with_fallback": fb_images}
    trt_bad = bool(wants) and (fb_lines or fb_images or summ["start_up_failed"])
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    st = subprocess.run([a.python, str(Path(__file__).resolve().parent / "stage_table.py"), str(out / "serve.stderr.log"), "--timing", str(out / "timing.csv"),
                         "--json", str(out / "stages.json")], capture_output=True, text=True)
    print(st.stdout + st.stderr)
    print(json.dumps(summ, indent=1))
    if trt_bad:
        print(f"FAILED: TensorRT was configured ({', '.join(wants)}) but {len(fb_lines)} start-up TRT FALLBACK line(s), {fb_images} image(s) with PyTorch fallbacks"
              f"{', START-UP FAILED' if summ['start_up_failed'] else ''}:\n  " + "\n  ".join(fb_lines[:10]), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
