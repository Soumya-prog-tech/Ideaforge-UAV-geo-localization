"""Checks of a finished `code/preprocess` run and of a serve run on it (CPU only, reads files).

    .venv/bin/python scripts/final_preprocess_check.py output ROOT [--code submission/code] [--models submission/models] [--scenes scene_a.tif scene_b.tif]
    .venv/bin/python scripts/final_preprocess_check.py serve NEW_RUN REF_RUN [--max-m 5]

output: ROOT/preprocess/ (ROOT is the UAVLOC_DATA-like folder, or the folder the harness was given as --preprocess when ROOT/preprocess does not exist):
  * preprocess.log ends with PREPROCESS OK and has no FAILED / Traceback line
  * every given scene is in the log and in manifest.json (scenes[].file)
  * manifest.json is valid for <code> and <models>: geoloc.preprocess.provenance.stale() hashes again the code files the run loaded (+ the entry point), the model files the preprocess
    reads (models/torch) and the config values it reads; a change to anything else (gate, query transform, timing caches, serve-only code or config) does not make it stale
  * no .work folder, no stray file, the expected sub-folders; prints the file list with sizes
  * features/manifest.json and map/manifest.json hold no time values (the output is repeatable)
Exit 1 when a check fails.
serve: results.csv of NEW_RUN against the same frames of REF_RUN: status changes, position differences in metres (largest, count over --max-m), frames only in one run.
Exit 1 when a status changes or a position moves by more than --max-m.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

EXPECTED_TOP = {"features", "features.stats", "map", "manifest.json", "preprocess.log"}


def check_output(pre: Path, code: Path, models: Path, scenes: list[str]) -> tuple[list[str], list[str]]:
    """(report lines, problems)."""
    rep, bad = [], []

    def need(ok: bool, what: str) -> None:
        rep.append(("ok   " if ok else "FAIL ") + what)
        if not ok:
            bad.append(what)
    log = (pre / "preprocess.log").read_text(errors="replace") if (pre / "preprocess.log").is_file() else ""
    lines = [ln for ln in log.splitlines() if ln.strip()]
    need(bool(lines) and lines[-1].rstrip().endswith("PREPROCESS OK"), f"preprocess.log ends with PREPROCESS OK (last line: {lines[-1][-60:] if lines else 'no log'})")
    need("FAILED" not in log and "Traceback" not in log, "no FAILED / Traceback in the log")
    try:
        man = json.loads((pre / "manifest.json").read_text())
    except (OSError, ValueError) as e:
        need(False, f"manifest.json readable ({e})")
        return rep, bad
    in_man = [Path(s["file"]).name for s in man.get("scenes", [])]
    for s in scenes:
        need(s in in_man and f"scene {s}" in log, f"scene {s} is in the log and in manifest.json (scenes: {in_man})")
    import yaml
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from geoloc.preprocess import provenance as P
    cfg_path = code / "config.yaml"
    cfg = yaml.safe_load(cfg_path.read_text()) if cfg_path.is_file() else {}
    why = P.stale(man, code, models, cfg)
    n_code, n_models = len((man.get("code") or {}).get("files") or {}), len((man.get("models") or {}).get("files") or {})
    need(not why, f"manifest is valid for {code.name}/ and {models.name}/: {n_code} code files (loaded modules + entry point), {n_models} model files (models/torch), the config values it reads"
         + (f" -- STALE: {'; '.join(why[:4])}" if why else ""))
    commit = (man.get("code") or {}).get("git_commit")
    stamp = json.loads((code / "BUILD_INFO.json").read_text()) if (code / "BUILD_INFO.json").is_file() else {}
    need(bool(commit) and commit != "unknown" and not commit.endswith("-dirty"), f"manifest names a clean code commit ({commit})")
    rep.append(f"info {code.name}/BUILD_INFO.json is {stamp.get('git_commit')} (dirty={stamp.get('dirty')}); " + ("the same build" if commit == stamp.get("git_commit") else "a different build: fine while the check above passes (serve-only changes do not make the preprocess stale)"))
    need(not (pre / ".work").exists(), "no .work scratch folder left")
    names = {p.name for p in pre.iterdir()}
    need(names == EXPECTED_TOP, f"top level is exactly {sorted(EXPECTED_TOP)} (found {sorted(names)})")
    for rel, key in (("features/manifest.json", "seconds"), ("map/manifest.json", "created")):
        try:
            txt = (pre / rel).read_text()
            need(f'"{key}"' not in txt, f'{rel} has no "{key}" (no clock value in a stored file)')
        except OSError:
            need(False, f"{rel} readable")
    rep.append("files (relative path, bytes):")
    total = 0
    for p in sorted(pre.rglob("*")):
        if p.is_file():
            total += p.stat().st_size
            rep.append(f"  {p.relative_to(pre).as_posix():45s} {p.stat().st_size:>14,d}")
    rep.append(f"  total {total:,d} bytes = {total / 2**30:.2f} GiB")
    return rep, bad


def haversine_m(a, b) -> float:
    p1, p2 = math.radians(a[0]), math.radians(b[0])
    dl = math.radians(b[1] - a[1])
    h = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371008.8 * math.asin(math.sqrt(h))


def read_results(path: Path) -> dict:
    return {r["filename"]: r for r in csv.DictReader(open(path))}


def compare_results(new: dict, ref: dict, max_m: float) -> tuple[list[str], bool]:
    common = sorted(set(new) & set(ref))
    rows, status_changes, moved = [], [], []
    for f in common:
        a, b = new[f], ref[f]
        if a["status"] != b["status"]:
            status_changes.append(f)
        elif a["status"] == "match":
            d = haversine_m((float(a["lat"]), float(a["lon"])), (float(b["lat"]), float(b["lon"])))
            if d > max_m:
                moved.append((f, d))
            rows.append(d)
    out = [f"frames compared {len(common)} (new {len(new)}, reference {len(ref)}; only in new {len(set(new) - set(ref))}, only in reference {len(set(ref) - set(new))} not counted)",
           f"status changes {len(status_changes)}" + (": " + ", ".join(status_changes) if status_changes else ""),
           f"matches in both {len(rows)}: position difference max {max(rows) if rows else 0:.3f} m, mean {sum(rows) / len(rows) if rows else 0:.3f} m; over {max_m:g} m: {len(moved)}"]
    out += [f"  {f}: {d:.1f} m" for f, d in moved]
    return out, not status_changes and not moved


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("output")
    o.add_argument("root")
    o.add_argument("--code", default="submission/code")
    o.add_argument("--models", default="submission/models")
    o.add_argument("--scenes", nargs="+", default=["scene_a.tif", "scene_b.tif"])
    s = sub.add_parser("serve")
    s.add_argument("new")
    s.add_argument("ref")
    s.add_argument("--max-m", type=float, default=5.0)
    a = ap.parse_args(argv)
    if a.cmd == "output":
        root = Path(a.root)
        pre = root / "preprocess" if (root / "preprocess").is_dir() else root
        rep, bad = check_output(pre, Path(a.code), Path(a.models), a.scenes)
        print("\n".join(rep))
        print("ALL CHECKS PASSED" if not bad else f"{len(bad)} CHECK(S) FAILED")
        return 1 if bad else 0
    new, ref = read_results(Path(a.new) / "results.csv"), read_results(Path(a.ref) / "results.csv")
    out, ok = compare_results(new, ref, a.max_m)
    print("\n".join(out))
    print("SAME ANSWERS" if ok else "ANSWERS DIFFER")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
