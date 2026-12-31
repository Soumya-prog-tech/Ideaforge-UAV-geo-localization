"""Before / after check of a change to the serve path: the same frames through `code/run serve`'s start-up and loop with two code trees,
the same TensorRT engines, then every answer compared exactly (bench-v2 phase 1: the Locator's extra Answer.info must not change an answer).

    # 1. "after" (this tree): builds the engines once and keeps them in <work>/models/engines/ (a link farm of the models + the plans)
    PYTHONPATH=. .venv/bin/python scripts/check_serve_answers_unchanged.py run --label after --work <work> --limit 40
    # 2. "before" (main, in a worktree): the same engines, prebuilt
    git worktree add <main_wt> main
    PYTHONPATH=<main_wt> .venv/bin/python scripts/check_serve_answers_unchanged.py run --label before --work <work> --limit 40
    # 3. compare: identical status, position and confidence (bit for bit) on every frame
    .venv/bin/python scripts/check_serve_answers_unchanged.py diff <work>/before.csv <work>/after.csv

    # named frames of another dataset and config (no before / after: what they answer now)
    uv run bench config experiments/high_altitude.yaml --out <work>/high.yaml
    PYTHONPATH=. .venv/bin/python scripts/check_serve_answers_unchanged.py run --label high14 --work <work> \
        --dataset ideaforge_high --config <work>/high.yaml --names <names.txt>

Self-contained on purpose: it imports only geoloc.serve (present in both trees), reads configs/datasets/<dataset>.yaml (default
ideaforge_d1) and the serve config (default configs/serve/r3.yaml) of THIS tree with plain yaml, and calls server.startup(paths, log) with code/config.yaml = r3.yaml, as code/run does.
TensorRT engines are shared because two builds can pick different kernels (geoloc.serve.determinism): the first run builds into
$TMPDIR/trt as serve does and then copies the plans to <work>/models/engines/, where every later run finds them prebuilt.
"""

import argparse
import csv
import io
import os
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]


def models_farm(src: Path, work: Path) -> Path:
    """<work>/models: a link to every entry of the real models/ plus an engines/ folder of our own (the real folder is never written)."""
    dst = work / "models"
    dst.mkdir(parents=True, exist_ok=True)
    for p in src.iterdir():
        if p.name != "engines" and not (dst / p.name).exists():
            (dst / p.name).symlink_to(p.resolve())
    (dst / "engines").mkdir(exist_ok=True)
    return dst


def run(a):
    from geoloc.serve import determinism
    determinism.prepare_environment()
    import pandas as pd
    import yaml
    from geoloc.serve import server

    work = Path(a.work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    ds = yaml.safe_load((HERE / f"configs/datasets/{a.dataset}.yaml").read_text())
    root = lambda k: (HERE / ds[k]).resolve()                              # noqa: E731
    models = models_farm(root("models"), work)
    code = work / "code"
    code.mkdir(exist_ok=True)
    shutil.copyfile(Path(a.config) if a.config else HERE / "configs/serve/r3.yaml", code / "config.yaml")
    tmp = work / "tmp"
    tmp.mkdir(exist_ok=True)
    os.environ["TMPDIR"] = str(tmp)                                          # engines built here go to models/engines afterwards
    paths = server.Paths(root=work)
    paths.code, paths.models, paths.preprocess, paths.dataset = str(code), str(models), str(root("preprocess")), str(root("dataset"))

    split = pd.read_parquet(root("split_table"), columns=["filename", "split"])
    keep = set(split.loc[split.split == "dev", "filename"])
    names = [ln.strip() for ln in Path(a.names).read_text().splitlines() if ln.strip()] if a.names else None
    with open(root("metadata"), newline="") as f:
        reader = csv.DictReader(f)
        allrows = list(reader)
        header = reader.fieldnames
    if names:                                                                # dev frames only, in the list's order, every name found
        by = {r["filename"]: r for r in allrows if r["filename"] in keep}
        missing = [n for n in names if n not in by]
        if missing:
            raise SystemExit(f"{len(missing)} name(s) are not dev frames of {a.dataset}: {missing[:3]}")
        rows = [by[n] for n in names]
    else:
        rows = [r for r in allrows if r["filename"] in keep][:a.limit]
    log_f = open(work / f"{a.label}.log", "w")

    def log(msg):
        log_f.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")
        log_f.flush()

    import geoloc
    log(f"label {a.label}: geoloc from {Path(geoloc.__file__).parent}, {len(rows)} dev frames of {a.dataset}, config {a.config or 'r3.yaml'}")
    answer = server.startup(paths, log)
    for p in (tmp / "trt").glob("*.plan"):                                    # first run: keep its engines for every later run
        if not (models / "engines" / p.name).exists():
            shutil.copyfile(p, models / "engines" / p.name)
            log(f"engine kept: {p.name}")
    got = {}

    def recorded(row, deadline):
        ans = answer(row, deadline)
        got[row["filename"]] = ans
        return ans

    send = [c for c in header if not c.endswith("_gtruth")]
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(send)
    for r in rows:
        w.writerow([r[c] for c in send])
    buf.seek(0)
    proto = io.StringIO()
    server.serve_loop(buf, proto, recorded, log)
    out = work / f"{a.label}.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename", "result_line", "status", "lat", "lon", "confidence", "reason"])
        lines = {ln.split(",")[1]: ln for ln in proto.getvalue().splitlines() if ln.startswith("RESULT,")}
        for r in rows:
            ans = got.get(r["filename"])
            w.writerow([r["filename"], lines.get(r["filename"], ""), getattr(ans, "status", "none"), repr(getattr(ans, "lat", None)),
                        repr(getattr(ans, "lon", None)), repr(getattr(ans, "confidence", None)), getattr(ans, "reason", "")])
    st = [getattr(got.get(r["filename"]), "status", "none") for r in rows]
    errs = st.count("none")                                                   # the frame raised: the loop answered no_match itself (see the log)
    fb = sum(1 for ln in (work / f"{a.label}.log").read_text().splitlines() if "TRT FALLBACK encoder" in ln)
    print(f"{a.label}: {len(rows)} frames -> {out} (log {work / (a.label + '.log')}): {st.count('match')} match, {st.count('no_match')} no_match, "
          f"{errs} failed with an error, {fb} frame(s) with an encoder fallback to PyTorch")


def diff(a):
    def load(p):
        with open(p, newline="") as f:
            return {r["filename"]: r for r in csv.DictReader(f)}
    x, y = load(a.before), load(a.after)
    if list(x) != list(y):
        raise SystemExit(f"different frames: {len(x)} vs {len(y)}")
    cols = ["result_line", "status", "lat", "lon", "confidence", "reason"]
    bad = [(fn, c, x[fn][c], y[fn][c]) for fn in x for c in cols if x[fn][c] != y[fn][c]]
    for fn, c, u, v in bad:
        print(f"DIFF {fn} {c}: before {u} | after {v}")
    n_match = sum(y[fn]["status"] == "match" for fn in y)
    print(f"{len(x)} frames ({n_match} match), {len({b[0] for b in bad})} with a difference in {', '.join(cols)}")
    print("IDENTICAL" if not bad else "NOT IDENTICAL")
    return 0 if not bad else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--label", required=True)
    r.add_argument("--work", required=True)
    r.add_argument("--limit", type=int, default=40)
    r.add_argument("--dataset", default="ideaforge_d1", help="configs/datasets/<name>.yaml (default ideaforge_d1)")
    r.add_argument("--config", help="serve config (default configs/serve/r3.yaml; `bench config experiments/X.yaml --out F` for an experiment)")
    r.add_argument("--names", help="file with one frame name per line: exactly these dev frames, in this order (instead of the first --limit)")
    d = sub.add_parser("diff")
    d.add_argument("before")
    d.add_argument("after")
    a = ap.parse_args(argv)
    return run(a) if a.cmd == "run" else diff(a)


if __name__ == "__main__":
    sys.exit(main())
