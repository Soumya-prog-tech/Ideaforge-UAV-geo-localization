"""Comparison table of serve_e2e.py runs on one map, per-image differences against a reference run, and a decision rule (CPU only, reads files).

    .venv/bin/python scripts/compare_e2e_runs.py --dir submission/runs/pan --runs torch fp32 fp16 adaptive --ref fp32 \
        --candidate adaptive [--max-loss 0.3] [--faster-than-ref] [--out outputs/e2e_compare_pan.json]

Each run is the folder <dir>/e2e_<name>/ (results.csv, timing.csv, score.json, summary.json, serve.stderr.log, written by scripts/serve_e2e.py).
Table: score (of 60), points, answered / rate, wrong answers (an answer that scores below 0), no_match, median / p90 error, seconds per image (mean, p90, max),
frames over 25 s, DEADLINE / SLOW / HARD TIMEOUT lines, TensorRT fallbacks, READY seconds, peak RSS and GPU memory. A run that did not start (START-UP FAILED, nothing
answered) is marked INVALID and left out of the decisions: a table with zeros must not look like a result.
Per-image differences of every other run against --ref: frames whose status, points or error (> 10 m) changed, better or worse, net points.
Decision for --candidate against --ref: ADOPT when its score is within --max-loss points of the reference's, its wrong answers do not increase, and (with
--faster-than-ref) its mean seconds per image are lower; otherwise KEEP the reference, with the failing conditions named.
"""

import argparse
import csv
import json
import math
import re
import statistics as st
import sys
from pathlib import Path


def load(d: Path) -> dict:
    sc = json.loads((d / "score.json").read_text())
    sm = json.loads((d / "summary.json").read_text())
    res = {r["filename"]: r for r in csv.DictReader(open(d / "results.csv"))}
    tim = {r["filename"]: float(r["seconds"]) for r in csv.DictReader(open(d / "timing.csv"))}
    pi = {p["filename"]: p for p in sc["per_image"]}
    err = (d / "serve.stderr.log").read_text(errors="replace")
    nums = lambda tag: [int(x) for x in re.findall(rf" {tag}=(\d+)", err)]          # noqa: E731
    return {"sc": sc, "sm": sm, "res": res, "tim": tim, "pi": pi, "rss": nums("rss"), "gpu": nums("gpu"),
            "dead": sum(1 for ln in err.splitlines() if "DEADLINE" in ln or "HARD TIMEOUT" in ln or "SLOW(" in ln),
            "valid": not sm.get("start_up_failed") and sm.get("answered", 0) > 0 and bool(nums("rss"))}


def stats(d: dict) -> dict:
    t = sorted(d["tim"].values())
    n = len(t)
    ans = [f for f, r in d["res"].items() if r["status"] == "match"]
    trt = d["sm"].get("trt", {})
    return {"score": d["sc"]["final_score_60"], "points": d["sc"]["total_points"], "answered": len(ans), "rate": len(ans) / max(n, 1),
            "wrong": sum(1 for f in ans if d["pi"][f]["points"] < 0), "no_match": n - len(ans),
            "med_err": d["sc"]["overall"].get("median_error_m"), "p90_err": d["sc"]["overall"].get("p90_error_m"),
            "mean_s": st.mean(t), "p90_s": t[min(n - 1, int(round(0.9 * (n - 1))))], "max_s": t[-1], "over25": sum(x > 25 for x in t),
            "deadline": d["dead"], "fallbacks": trt.get("fallback_lines", 0) + trt.get("images_with_fallback", 0),
            "ready_s": d["sm"].get("ready_s"), "rss_mb": max(d["rss"]) if d["rss"] else None, "gpu_mb": max(d["gpu"]) if d["gpu"] else None}


def diff_vs(ref: dict, run: dict, tol_m: float = 10.0) -> dict:
    ch = []
    for f in ref["res"]:
        if f not in run["res"]:
            continue
        a, b = ref["res"][f], run["res"][f]
        pa = ref["pi"][f]["points"] if a["status"] == "match" else 0
        pb = run["pi"][f]["points"] if b["status"] == "match" else 0
        ea = ref["pi"][f]["error_m"] if a["status"] == "match" else None
        eb = run["pi"][f]["error_m"] if b["status"] == "match" else None
        moved = ea is not None and eb is not None and abs(ea - eb) > tol_m
        if a["status"] != b["status"] or pa != pb or moved:
            ch.append({"frame": f[:8], "ref": a["status"], "run": b["status"], "pts_ref": pa, "pts_run": pb,
                       "err_ref": None if ea is None else round(ea, 1), "err_run": None if eb is None else round(eb, 1), "alt": round(ref["pi"][f]["alt"])})
    pos = []
    for f in ref["res"]:
        if f in run["res"] and ref["res"][f]["status"] == run["res"][f]["status"] == "match":
            la, lo = float(ref["res"][f]["lat"]), float(ref["res"][f]["lon"])
            lb, ob = float(run["res"][f]["lat"]), float(run["res"][f]["lon"])
            pos.append(math.hypot((la - lb) * 111320, (lo - ob) * 111320 * math.cos(math.radians(la))))
    pos.sort()
    n = len(pos)
    return {"changed": ch, "better": sum(c["pts_run"] > c["pts_ref"] for c in ch), "worse": sum(c["pts_run"] < c["pts_ref"] for c in ch),
            "net_points": sum(c["pts_run"] - c["pts_ref"] for c in ch),
            "pos": {"both_answered": n, "median_m": pos[n // 2] if n else None, "p90_m": pos[int(0.9 * n)] if n else None, "max_m": pos[-1] if n else None,
                    "identical_0p5m": sum(x < 0.5 for x in pos)}}


def decide(ref: dict, cand: dict, max_loss: float, faster: bool) -> dict:
    loss = ref["score"] - cand["score"]
    conds = {f"score within {max_loss} points of the reference (loss {loss:+.3f})": loss <= max_loss,
             f"wrong answers do not increase ({ref['wrong']} -> {cand['wrong']})": cand["wrong"] <= ref["wrong"]}
    if faster:
        conds[f"faster than the reference ({ref['mean_s']:.2f} -> {cand['mean_s']:.2f} s/image)"] = cand["mean_s"] < ref["mean_s"]
    return {"adopt": all(conds.values()), "conditions": conds}


ROWS = [("score (of 60)", "score", "{:.3f}"), ("points", "points", "{}"), ("answered", "answered", "{}"), ("answer rate", "rate", "{:.1%}"),
        ("wrong answers", "wrong", "{}"), ("no_match", "no_match", "{}"), ("median error m", "med_err", "{:.2f}"), ("p90 error m", "p90_err", "{:.2f}"),
        ("s/image mean", "mean_s", "{:.2f}"), ("s/image p90", "p90_s", "{:.2f}"), ("s/image max", "max_s", "{:.2f}"), ("frames over 25 s", "over25", "{}"),
        ("DEADLINE/SLOW lines", "deadline", "{}"), ("TRT fallbacks (must be 0)", "fallbacks", "{}"), ("READY s", "ready_s", "{:.0f}"),
        ("peak RSS MB", "rss_mb", "{}"), ("peak GPU MB", "gpu_mb", "{}")]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--candidate")
    ap.add_argument("--max-loss", type=float, default=0.3)
    ap.add_argument("--faster-than-ref", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    data, S = {}, {}
    for r in a.runs:
        d = Path(a.dir) / f"e2e_{r}"
        data[r] = load(d)
        if data[r]["valid"]:
            S[r] = stats(data[r])
    bad = [r for r in a.runs if not data[r]["valid"]]
    cols = [r for r in a.runs if r in S]
    print("| | " + " | ".join(cols) + " |\n|---|" + "---|" * len(cols))
    for label, key, fmt in ROWS:
        print(f"| {label} | " + " | ".join("-" if S[r][key] is None else fmt.format(S[r][key]) for r in cols) + " |")
    for r in bad:
        print(f"\nINVALID run {r}: did not start or answered nothing (summary.json start_up_failed / answered); excluded")
    if a.ref not in S:
        print(f"\nreference run {a.ref} is invalid")
        return 2
    out = {"table": S, "invalid": bad, "diffs": {}}
    for r in cols:
        if r == a.ref:
            continue
        d = diff_vs(data[a.ref], data[r])
        out["diffs"][r] = d
        print(f"\n== {r} vs {a.ref}: {len(d['changed'])} frame(s) changed (status, points, or error moved > 10 m); better {d['better']}, worse {d['worse']}, net points {d['net_points']:+d}")
        for c in d["changed"]:
            print(f"   {c['frame']} alt {c['alt']:>4} m  {a.ref}: {c['ref']:<8} {c['pts_ref']:>3} pts {c['err_ref']} m  |  {r}: {c['run']:<8} {c['pts_run']:>3} pts {c['err_run']} m")
        p = d["pos"]
        if p["both_answered"]:
            print(f"   both answered {p['both_answered']}: position difference median {p['median_m']:.3f} m, p90 {p['p90_m']:.2f} m, max {p['max_m']:.1f} m; identical (< 0.5 m) {p['identical_0p5m']}")
    rc = 0
    if a.candidate:
        if a.candidate not in S:
            print(f"\ncandidate {a.candidate} is invalid: no decision")
            return 2
        dec = decide(S[a.ref], S[a.candidate], a.max_loss, a.faster_than_ref)
        out["decision"] = dec
        print(f"\nDECISION for {a.candidate} against {a.ref}: {'ADOPT' if dec['adopt'] else 'KEEP ' + a.ref}")
        for k, v in dec["conditions"].items():
            print(f"   [{'x' if v else ' '}] {k}")
        rc = 0 if dec["adopt"] else 1
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=1))
    return rc


if __name__ == "__main__":
    sys.exit(main())
