"""serve.stderr.log -> a per-stage table (median / p90 / max), the candidates, the deadlines, and the overhead against the harness clock.

    python scripts/stage_table.py RUN/serve.stderr.log [--timing RUN/timing.csv] [--over 25] [--json out.json]

Reads the `STAGES <file> total=.. decode=.. coarse=.. cfog=.. verify=.. v_match=.. gate=.. cands=N early_exit=K soft=1 hard=1 | c1=trt/52/1/2.10 ...`
lines and the `DEADLINE` lines the serve process writes (geoloc.verify.budget), and prints:
  * seconds per stage over the images: median, p90, max (cfog is part of coarse; v_* are summed over the candidates and part of verify);
  * frames over --over seconds (default 25) and over 29, with the images that fired a soft or hard deadline;
  * candidates per image, how often the early exit fired, and how many candidates fell back to PyTorch (label trt+torchN) or ran without an engine;
  * with --timing (the harness's timing.csv: filename, seconds): internal total against the harness seconds per image, the overhead median / max.
Only the Python standard library and numpy are used.
"""

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

MEMORY = ("rss", "swap", "avail", "gpu")        # MiB, from budget.memory(): not stages
LINE = re.compile(r"STAGES (\S+) (.*?)(?: \| (.*))?$")


def parse(text: str):
    """[(filename, {stage: seconds, flag: value}, [(engine, inliers, verified, seconds), ...])] and the DEADLINE lines."""
    rows, deadlines = [], []
    for ln in text.splitlines():
        m = LINE.search(ln)
        if m:
            vals = {}
            for tok in m.group(2).split():
                k, _, v = tok.partition("=")
                try:
                    vals[k] = float(v)
                except ValueError:
                    vals[k] = v
            cands = []
            for tok in (m.group(3) or "").split():
                k, _, v = tok.partition("=")
                eng, inl, ver, sec = v.split("/")[:4]                  # further fields: matcher calls and tile sizes (budget.ImageTrace._cand)
                cands.append((eng, int(inl), bool(int(ver)), float(sec)))
            rows.append((m.group(1), vals, cands))
        elif " DEADLINE " in ln or ln.split("] ")[-1].startswith("DEADLINE "):
            deadlines.append(ln.split("] ")[-1])
    return rows, deadlines


def stat(x):
    x = np.asarray(x, float)
    return (float(np.median(x)), float(np.percentile(x, 90)), float(x.max())) if len(x) else (float("nan"),) * 3


def report(rows, deadlines, over=25.0, timing=None) -> dict:
    out = {"images": len(rows), "stages": {}}
    names = sorted({k for _, v, _ in rows for k, x in v.items() if isinstance(x, float) and k not in ("cands", "soft", "hard", "early_exit", "fb", *MEMORY)},
                   key=lambda k: (k != "total", not k.startswith(("decode", "coarse", "cfog", "fine_frame", "verify", "gate")), k))
    for k in names:
        out["stages"][k] = stat([v[k] for _, v, _ in rows if k in v])
    ncand = [len(c) for _, _, c in rows]
    out["candidates"] = {"per_image": stat(ncand), "seconds_each": stat([s for _, _, c in rows for *_, s in c]),
                         "early_exit_images": sum(1 for _, v, _ in rows if "early_exit" in v),
                         "trt": sum(1 for _, _, c in rows for e, *_ in c if e == "trt"),
                         "trt_with_torch_fallback": sum(1 for _, _, c in rows for e, *_ in c if e.startswith("trt+torch")),
                         "torch_only": sum(1 for _, _, c in rows for e, *_ in c if e == "torch")}
    out["memory_mib"] = {k: {"median": float(np.median([v[k] for _, v, _ in rows if k in v])), "max": float(max(v[k] for _, v, _ in rows if k in v))}
                         for k in MEMORY if any(k in v for _, v, _ in rows)}
    out["trt_fallbacks"] = {"images_with_fb": sum(1 for _, v, _ in rows if v.get("fb")), "total": int(sum(v.get("fb", 0) for _, v, _ in rows)),
                            "images_reporting": sum(1 for _, v, _ in rows if "fb" in v)}
    tot = [v["total"] for _, v, _ in rows if "total" in v]
    out["over"] = {f">{over:g}s": sum(t > over for t in tot), ">29s": sum(t > 29.0 for t in tot),
                   "soft_fired": sum(1 for _, v, _ in rows if v.get("soft")), "hard_fired": sum(1 for _, v, _ in rows if v.get("hard")),
                   "deadline_lines": len(deadlines)}
    if timing:
        harness = {r["filename"]: float(r["seconds"]) for r in csv.DictReader(open(timing))}
        d = [harness[f] - v["total"] for f, v, _ in rows if f in harness and "total" in v]
        if d:
            out["overhead_vs_harness_s"] = {"n": len(d), "median": float(np.median(d)), "max": float(np.max(d)), "min": float(np.min(d))}
    return out


def show(rep: dict) -> str:
    L = [f"{rep['images']} images", f"{'stage':<14}{'median':>9}{'p90':>9}{'max':>9}"]
    L += [f"{k:<14}{a:>9.3f}{b:>9.3f}{c:>9.3f}" for k, (a, b, c) in rep["stages"].items()]
    c = rep["candidates"]
    L += ["", f"candidates per image: median {c['per_image'][0]:.0f} p90 {c['per_image'][1]:.0f} max {c['per_image'][2]:.0f};"
          f" seconds per candidate: median {c['seconds_each'][0]:.2f} p90 {c['seconds_each'][1]:.2f} max {c['seconds_each'][2]:.2f}",
          f"early exit fired in {c['early_exit_images']} images; candidates on TensorRT {c['trt']}, with a PyTorch fallback {c['trt_with_torch_fallback']},"
          f" PyTorch only {c['torch_only']}", "frames over: " + ", ".join(f"{k} {v}" for k, v in rep["over"].items())]
    t = rep.get("trt_fallbacks") or {}
    if t.get("images_reporting"):
        L.append(f"PyTorch fallbacks of the TensorRT parts: {t['total']} in {t['images_with_fb']} of {t['images_reporting']} images")
    if rep.get("memory_mib"):
        L.append("memory MiB (median / max over images): " + ", ".join(f"{k} {m['median']:.0f}/{m['max']:.0f}" for k, m in rep["memory_mib"].items()))
    for ln in rep.get("slow", []):
        L.append("SLOW " + ln)
    if "overhead_vs_harness_s" in rep:
        o = rep["overhead_vs_harness_s"]
        L.append(f"harness seconds minus internal total ({o['n']} images): median {o['median']:.3f} s, max {o['max']:.3f} s, min {o['min']:.3f} s")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log")
    ap.add_argument("--timing")
    ap.add_argument("--over", type=float, default=25.0)
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    rows, deadlines = parse(Path(a.log).read_text(errors="replace"))
    if not rows:
        print("no STAGES lines in the log", file=sys.stderr)
        return 1
    rep = report(rows, deadlines, a.over, a.timing)
    rep["slow"] = [ln[ln.index("STAGES"):] for ln in Path(a.log).read_text(errors="replace").splitlines()
                   if "STAGES " in ln and (LINE.search(ln) and float(re.search(r" total=([\d.]+)", ln).group(1)) > a.over)][:20]
    print(show(rep))
    if a.json:
        Path(a.json).write_text(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
