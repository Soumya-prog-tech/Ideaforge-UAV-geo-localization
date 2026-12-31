"""SPEC section 6 test: the answer of an image must not depend on the other images, their order, or the process it runs in.

    # local layout (links only, nothing copied): UAVLOC_DATA=/tmp/uavloc_data
    PYTHONPATH=. .venv/bin/python scripts/serve_determinism.py --setup /tmp/uavloc_data --models submission/models_smoke \
        --store outputs/map_store/ideaforge_small_sat --map data/processed/maps/ideaforge_small_sat --dataset submission/devset
    PYTHONPATH=. .venv/bin/python scripts/serve_determinism.py --data /tmp/uavloc_data --n 24 --fresh 6

Runs the real `code/run serve` (python <data>/code/run serve) over the same N dev frames:
  T1  natural order, one process                      (the reference)
  T2  natural order, a second FRESH process           -> must equal T1 byte for byte
  T3  shuffled order (seeded), one process            -> per-file lines must equal T1
  T4  K frames, each in its OWN fresh process         -> the one-container-per-image re-run the organisers may do; must equal T1
Every RESULT line (status, 8-decimal position, confidence) is compared as text. Prints the table and the first differences, writes
<out>/determinism.json and the stderr of every session. Exit status 1 when anything differs. GPU job: about (3 + K) start-ups
(engine build or load, a minute each) plus 2N + K images of a few seconds.
"""

import argparse
import csv
import io
import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from serve_driver import serve_session  # noqa: E402


def setup(root: Path, models, store, map_dir, dataset, code):
    root.mkdir(parents=True, exist_ok=True)
    pre = root / "preprocess"
    pre.mkdir(exist_ok=True)
    (pre / "manifest.json").write_text(json.dumps({"schema": 1, "note": "local test layout"}))
    links = {root / "code": Path(code), root / "models": Path(models), pre / "features": Path(store), pre / "map": Path(map_dir),
             root / "dataset": Path(dataset)}
    for dst, src in links.items():
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        dst.symlink_to(src.resolve())
    print(f"layout ready: {root}")


def rows_of(csv_path, n):
    text = Path(csv_path).read_text().splitlines()
    header = text[0]
    rdr = csv.reader(io.StringIO("\n".join(text[1:])))
    out = []
    for raw, fields in zip(text[1:], rdr):
        out.append((fields[0], raw))
    return header, out[:n]


def session_run(data, python, rows, header, tag, out):
    env = {**os.environ, "UAVLOC_DATA": str(data), "PYTHONPATH": str(Path(data) / "code")}
    res, times = {}, []
    with serve_session([python, str(Path(data) / "code/run"), "serve"], env, out / f"{tag}.stderr.log", header) as s:
        ready = s.ready_s
        for fn, raw in rows:
            line, dt = s.ask(raw, fn)
            res[fn] = line
            times.append(dt)
    return res, ready, times


def diff(a, b):
    return [(fn, a[fn], b.get(fn)) for fn in a if a[fn] != b.get(fn)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--setup")
    ap.add_argument("--models")
    ap.add_argument("--store")
    ap.add_argument("--map")
    ap.add_argument("--dataset", default="submission/devset")
    ap.add_argument("--code", default="submission/code")
    ap.add_argument("--data", help="UAVLOC_DATA root (made by --setup)")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--fresh", type=int, default=6, help="T4: how many frames get their own process")
    ap.add_argument("--shuffle-seed", type=int, default=7)
    ap.add_argument("--out", default="/tmp/serve_determinism")
    a = ap.parse_args(argv)
    if a.setup:
        setup(Path(a.setup), a.models, a.store, a.map, a.dataset, a.code)
        return 0
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    header, rows = rows_of(Path(data) / "dataset/metadata.csv", a.n)
    header = ",".join(c for c in header.split(",") if c not in ("lat_gtruth", "lon_gtruth"))
    # the kit never sends the truth columns: drop them from header and rows
    import csv as _csv
    cols = next(_csv.reader([Path(data / "dataset/metadata.csv").read_text().splitlines()[0]]))
    keep = [i for i, c in enumerate(cols) if c not in ("lat_gtruth", "lon_gtruth")]

    def strip(raw):
        f = next(_csv.reader([raw]))
        buf = io.StringIO()
        _csv.writer(buf, lineterminator="").writerow([f[i] for i in keep])
        return buf.getvalue()
    rows = [(fn, strip(raw)) for fn, raw in rows]

    summary, results = {}, {}
    results["T1"], ready, t1 = session_run(data, a.python, rows, header, "T1_natural", out)
    summary["T1"] = {"ready_s": ready, "mean_s": sum(t1) / len(t1), "max_s": max(t1)}
    results["T2"], ready, t2 = session_run(data, a.python, rows, header, "T2_fresh_process", out)
    shuffled = rows[:]
    random.Random(a.shuffle_seed).shuffle(shuffled)
    results["T3"], ready, t3 = session_run(data, a.python, shuffled, header, "T3_shuffled", out)
    results["T4"] = {}
    for i, (fn, raw) in enumerate(rows[:a.fresh]):
        r, ready, _ = session_run(data, a.python, [(fn, raw)], header, f"T4_{i}_{fn[:8]}", out)
        results["T4"].update(r)
    ref, bad = results["T1"], 0
    print(f"\n{'test':34s} {'frames':>6s} {'identical':>9s}  {'differing':>9s}")
    for k, name in (("T2", "T2 fresh process, same order"), ("T3", "T3 shuffled order, one process"), ("T4", "T4 one process per frame")):
        d = diff({fn: ref[fn] for fn in results[k]}, results[k])
        bad += len(d)
        print(f"{name:34s} {len(results[k]):6d} {len(results[k]) - len(d):9d}  {len(d):9d}")
        for fn, x, y in d[:3]:
            print(f"    {fn[:8]}\n      T1 {x}\n      {k} {y}")
    n_none = sum(v is None for v in ref.values())
    failed = [p.name for p in out.glob("*.stderr.log") if "START-UP FAILED" in p.read_text(errors="replace")]
    if failed:
        print(f"START-UP FAILED in {len(failed)} session(s) (every answer was a no_match, so the comparison above means nothing): {failed[:3]}")
        bad += len(failed)
    print(f"\nT1 mean {summary['T1']['mean_s']:.2f} s/image, max {summary['T1']['max_s']:.2f} s, start-up {summary['T1']['ready_s']:.0f} s; "
          f"no answer line for {n_none} frame(s); matches {sum((v or '').split(',')[2:3] == ['match'] for v in ref.values())}/{len(ref)}")
    (out / "determinism.json").write_text(json.dumps({"summary": summary, "T1": ref, "differences": bad}, indent=1))
    print(f"stderr logs and determinism.json in {out}")
    return 1 if bad or n_none else 0


if __name__ == "__main__":
    raise SystemExit(main())
