"""How far from the SPEC 30 s limit does a run answer, and what soft / hard deadlines keep p99 of the answer time under a target? (CPU only, reads files)

    .venv/bin/python scripts/deadline_margin.py RUN [RUN ...] [--target 29.5] [--lag-s S] [--safety 0.25] [--out margin.json]

RUN is a folder with timing.csv (the seconds the harness / serve_e2e.py measured from sending the row to receiving the RESULT line) and serve.stderr.log.
Reported over all the runs given:
  harness seconds      mean / p50 / p90 / p99 / max, and the images over the target and over 30 s
  overhead             harness seconds minus the server's own `total` of the same image (the per-image log line `<file> <status> <s>s`): the pipe, the harness clock, the
                       scheduler; this is what the server cannot see and must be left as margin
  hard timeouts        images the hard timer stopped: harness seconds minus the hard limit (the latency from the timer to the written RESULT line, as the harness sees it),
                       and the `alarm_lag` of the MARGIN lines (how late Python ran the SIGALRM handler: the signal waits for the C / TensorRT call that is running)
  candidates, stages   seconds per verify candidate (p50 / p99 / max) and the slowest stages: a candidate bounds the work between two Python bytecodes only from above
Proposal: HARD_S = target - overhead p99 - lag - safety, SOFT_S = HARD_S - candidate p99 - finalize p99 (gate, fine frame, write), where lag is --lag-s, else the
largest measured alarm_lag when there are at least 5 of them (a run with UAVLOC_HARD_S=1.5 UAVLOC_SOFT_S=1.0 makes the timer fire inside every kind of call), else the largest
candidate time (a conservative bound: no single call is longer). With no Nano run the numbers come from whatever machine the RUN folders are from: say so when quoting them.
It changes no setting.
"""

import argparse
import csv
import json
import re
import statistics as st
import sys
from pathlib import Path

IMG = re.compile(r"\] (\S+) (match|no_match) ([0-9.]+)s")
MARGIN = re.compile(r"MARGIN (\S+) total=([0-9.]+) to_limit=(-?[0-9.]+) over_hard=([0-9.]+) write=([0-9.]+)(?: alarm_lag=(-?[0-9.]+))?")
STAGES = re.compile(r"STAGES (\S+) (.*?)(?: \| (.*))?$")
CAND = re.compile(r"\bc\d+=[^/\s]+/[^/\s]*/[^/\s]*/([0-9.]+)")
HARD = re.compile(r"HARD TIMEOUT after ([0-9.]+) s")


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))] if xs else None


def load(run: Path) -> dict:
    tim = {r["filename"]: float(r["seconds"]) for r in csv.DictReader(open(run / "timing.csv"))}
    own, hard, lag, write, cand, stages, hard_s = {}, set(), [], [], [], {}, None
    for ln in (run / "serve.stderr.log").read_text(errors="replace").splitlines():
        m = IMG.search(ln)
        if m:
            own[m.group(1)] = float(m.group(3))
            if "HARD TIMEOUT" in ln:
                hard.add(m.group(1))
                hard_s = float(HARD.search(ln).group(1))
        m = MARGIN.search(ln)
        if m:
            write.append(float(m.group(5)))
            if m.group(6) is not None:
                lag.append(float(m.group(6)))
        m = STAGES.search(ln)
        if m:
            kv = dict(p.split("=", 1) for p in m.group(2).split() if "=" in p)
            for k, v in kv.items():
                if k in ("cfog", "coarse", "decode", "fine_frame", "gate", "v_map_read", "v_match", "v_normalize", "v_pnp", "verify"):
                    stages.setdefault(k, []).append(float(v))
            if m.group(3):
                cand += [float(x) for x in CAND.findall(m.group(3))]
            if kv.get("hard") == "1":
                hard.add(m.group(1))
    return {"tim": tim, "own": own, "hard": hard, "lag": lag, "write": write, "cand": cand, "stages": stages, "hard_s": hard_s}


def analyse(runs: list[dict], target: float, lag_s: float | None, safety: float, soft_now: float = 29.0, hard_now: float = 29.0) -> dict:
    secs = [s for r in runs for s in r["tim"].values()]
    over = [r["tim"][f] - r["own"][f] for r in runs for f in r["tim"] if f in r["own"]]
    hard_lat = [r["tim"][f] - (r["hard_s"] or hard_now) for r in runs for f in r["hard"] if f in r["tim"]]
    lag = [x for r in runs for x in r["lag"]]
    cand = [x for r in runs for x in r["cand"]]
    write = [x for r in runs for x in r["write"]]
    fin = []
    for r in runs:
        g, ff = r["stages"].get("gate", []), r["stages"].get("fine_frame", [])
        fin += [a + b for a, b in zip(g, ff)] if len(g) == len(ff) else g
    out = {"images": len(secs),
           "harness_s": {"mean": st.mean(secs), "p50": pct(secs, .5), "p90": pct(secs, .9), "p99": pct(secs, .99), "max": max(secs), "over_target": sum(s > target for s in secs), "over_30": sum(s > 30 for s in secs)},
           "overhead_s": {"n": len(over), "mean": st.mean(over) if over else None, "p50": pct(over, .5), "p99": pct(over, .99), "max": max(over) if over else None},
           "hard_timeouts": {"n": len(hard_lat), "harness_minus_hard_s": {"p50": pct(hard_lat, .5), "max": max(hard_lat) if hard_lat else None},
                             "alarm_lag_s": {"n": len(lag), "p50": pct(lag, .5), "p99": pct(lag, .99), "max": max(lag) if lag else None}},
           "candidate_s": {"n": len(cand), "p50": pct(cand, .5), "p99": pct(cand, .99), "max": max(cand) if cand else None},
           "write_s": {"p99": pct(write, .99), "max": max(write) if write else None},
           "finalize_s_p99": pct(fin, .99),
           "stage_max_s": {k: max(v) for k in ("coarse", "cfog", "v_map_read", "v_match", "verify", "gate") for v in [[x for q in runs for x in q["stages"].get(k, [])]] if v}}
    ov99 = out["overhead_s"]["p99"] or 0.0
    if lag_s is not None:
        lag_used, lag_src = lag_s, "--lag-s"
    elif len(lag) >= 5:
        lag_used, lag_src = max(lag), f"largest measured alarm_lag ({len(lag)} timeouts)"
    else:
        lag_used, lag_src = (out["candidate_s"]["max"] or 0.0), "largest candidate time (conservative bound; no alarm_lag measured)"
    hard = round(target - ov99 - lag_used - safety, 2)
    soft = round(hard - (out["candidate_s"]["p99"] or 0.0) - (out["finalize_s_p99"] or 0.0) - (out["write_s"]["p99"] or 0.0), 2)
    out["proposal"] = {"target_p99_s": target, "lag_used_s": lag_used, "lag_source": lag_src, "safety_s": safety, "HARD_S": hard, "SOFT_S": soft,
                       "worst_case_with_current": round(hard_now + lag_used + ov99, 2), "current": {"SOFT_S": soft_now, "HARD_S": hard_now}}
    return out


def render(o: dict) -> str:
    h, ov, hd, c, p = o["harness_s"], o["overhead_s"], o["hard_timeouts"], o["candidate_s"], o["proposal"]
    f = lambda x, n=3: "-" if x is None else f"{x:.{n}f}"                       # noqa: E731
    lines = [f"images {o['images']}; harness seconds: mean {f(h['mean'], 2)}  p50 {f(h['p50'], 2)}  p90 {f(h['p90'], 2)}  p99 {f(h['p99'], 2)}  max {f(h['max'], 2)}; over target {h['over_target']}, over 30 s {h['over_30']}",
             f"overhead (harness minus the server's own time, n {ov['n']}): mean {f(ov['mean'], 4)}  p50 {f(ov['p50'], 4)}  p99 {f(ov['p99'], 4)}  max {f(ov['max'], 4)} s",
             f"hard timeouts {hd['n']}: harness minus hard limit p50 {f(hd['harness_minus_hard_s']['p50'])} max {f(hd['harness_minus_hard_s']['max'])} s; alarm_lag n {hd['alarm_lag_s']['n']} p50 {f(hd['alarm_lag_s']['p50'])} p99 {f(hd['alarm_lag_s']['p99'])} max {f(hd['alarm_lag_s']['max'])} s",
             f"verify candidates n {c['n']}: p50 {f(c['p50'], 2)}  p99 {f(c['p99'], 2)}  max {f(c['max'], 2)} s; finalize (gate + fine frame) p99 {f(o['finalize_s_p99'], 3)} s; RESULT write p99 {f(o['write_s']['p99'], 4)} s",
             "slowest stage per image (max): " + ", ".join(f"{k} {v:.2f}" for k, v in o["stage_max_s"].items()),
             f"proposal for p99(answer) < {p['target_p99_s']}: lag {p['lag_used_s']:.3f} s from {p['lag_source']}, safety {p['safety_s']} s  ->  HARD_S {p['HARD_S']}  SOFT_S {p['SOFT_S']}   (now {p['current']['SOFT_S']} / {p['current']['HARD_S']}: worst case "
             f"{p['worst_case_with_current']} s = hard + lag + overhead p99)"]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--target", type=float, default=29.5)
    ap.add_argument("--lag-s", type=float)
    ap.add_argument("--safety", type=float, default=0.25)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    runs = [load(Path(r)) for r in a.runs]
    o = analyse(runs, a.target, a.lag_s, a.safety)
    print(render(o))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(o, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
