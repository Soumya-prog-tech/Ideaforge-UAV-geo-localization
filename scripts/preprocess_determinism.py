"""Run `code/preprocess` more than once on the same small map and compare every output file byte for byte (SPEC section 4: the organisers run it again and expect the same result).

    .venv/bin/python scripts/preprocess_determinism.py --code submission/code --models submission/models [--map DIR | synthetic] [--runs 2] [--threads 4 2] [--gpu] [--keep DIR]

Builds /data-like roots (code, models, map = a folder of GeoTIFFs or two synthetic overlapping 1-band uint16 scenes of 3000 x 3000 px; preprocess/ is fresh for every run), runs
`<python> code/preprocess` with UAVLOC_DATA set, then hashes every file of every preprocess/ folder. `--threads` gives OMP_NUM_THREADS / MKL_NUM_THREADS per run (cycled), so a result that depends on the
thread count shows up. By default the GPU is hidden (CUDA_VISIBLE_DEVICES=""): the encoder runs on the CPU, which only tests the CPU path; `--gpu` leaves it visible (the real path).
preprocess.log is compared with its time stamps and durations removed (it must keep them: it is a log); every other file must be identical. Every run uses the same root path (as /data), so the absolute paths inside manifests agree. For a file that differs the report says whether only metadata
differs (the pixels / arrays are equal, e.g. a time stamp inside a zip or TIFF header) or the content. Exit 1 when any file other than the log differs. Nothing outside --work is written.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(16 << 20), b""):
            h.update(c)
    return h.hexdigest()


def tree(root: Path) -> dict:
    return {p.relative_to(root).as_posix(): p for p in sorted(root.rglob("*")) if p.is_file()}


def normalise_log(text: str) -> str:
    """The log without its time stamps, elapsed seconds and durations."""
    out = []
    for ln in text.splitlines():
        ln = re.sub(r"^\[\d\d:\d\d:\d\d \+\s*\d+s\] ", "", ln)
        ln = re.sub(r"\b\d+(\.\d+)? s\b", "N s", ln)
        out.append(ln)
    return "\n".join(out)


def what_differs(a: Path, b: Path) -> str:
    """For two files with different bytes: 'metadata only' when their contents (arrays / pixels) are equal, else what differs."""
    suffix = a.suffix.lower()
    try:
        if suffix == ".npy":
            x, y = np.load(a, mmap_mode="r"), np.load(b, mmap_mode="r")
            if x.shape != y.shape or x.dtype != y.dtype:
                return f"shape / dtype {x.shape} {x.dtype} vs {y.shape} {y.dtype}"
            n = int(np.count_nonzero(np.asarray(x) != np.asarray(y)))
            return "metadata only (header)" if n == 0 else f"{n} of {x.size} values differ, max abs {float(np.abs(np.asarray(x, np.float64) - np.asarray(y, np.float64)).max()):.3g}"
        if suffix == ".npz":
            x, y = np.load(a), np.load(b)
            if sorted(x.files) != sorted(y.files):
                return "different members"
            bad = [k for k in x.files if not np.array_equal(x[k], y[k])]
            return "metadata only (the zip headers: the members' time stamps); the arrays are equal" if not bad else f"arrays differ: {bad}"
        if suffix in (".tif", ".tiff"):
            import rasterio
            with rasterio.open(a) as x, rasterio.open(b) as y:
                same_px = x.shape == y.shape and all(np.array_equal(x.read(i), y.read(i)) for i in range(1, x.count + 1))
                ox = [o for o in x.overviews(1)]
                same_ov = ox == [o for o in y.overviews(1)] and all(np.array_equal(x.read(1, out_shape=(x.height // o, x.width // o)), y.read(1, out_shape=(y.height // o, y.width // o))) for o in ox[:2])
                return ("metadata / layout only (pixels and overviews are equal; tags, tile order or a time stamp differ): " + f"{ {k: (x.tags().get(k), y.tags().get(k)) for k in set(x.tags()) | set(y.tags()) if x.tags().get(k) != y.tags().get(k)} }") if same_px and same_ov else "pixels or overviews differ"
        if suffix == ".json":
            return "json differs: " + ("same data, different bytes" if json.loads(a.read_text()) == json.loads(b.read_text()) else "different data")
    except Exception as e:                                                    # noqa: BLE001
        return f"could not compare ({type(e).__name__}: {e})"
    return "content differs"


def synthetic_map(dst: Path) -> None:
    import cv2
    import rasterio
    from rasterio import Affine

    def texture(n, seed, lo=300, hi=480):
        rng = np.random.default_rng(seed)
        a = cv2.GaussianBlur(rng.random((n, n)).astype(np.float32), (0, 0), 3.0)
        a = (a - a.min()) / (a.max() - a.min())
        return (lo + a * (hi - lo)).astype(np.uint16)
    dst.mkdir(parents=True)
    for name, seed, dx, dy, lo, hi in (("scene_1.tif", 1, 0, 0, 300, 480), ("scene_2.tif", 2, 700, -100, 330, 520)):
        arr = texture(3000, seed, lo, hi)
        with rasterio.open(dst / name, "w", driver="GTiff", dtype="uint16", count=1, height=3000, width=3000, crs="EPSG:32643",
                           transform=Affine(0.3, 0, 500000.0 + dx, 0, -0.3, 3000000.0 + dy), nodata=0, tiled=True, blockxsize=256, blockysize=256) as d:
            d.write(arr[None])


def run_once(i: int, work: Path, code: Path, models: Path, mapdir: Path, python: str, threads: str | None, gpu: bool) -> Path:
    """One run under the SAME root path every time (a manifest holds absolute paths, as under /data); its preprocess/ is then moved to work/run<i>/."""
    root = work / "root"
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    for name, src in (("code", code), ("models", models), ("map", mapdir)):
        (root / name).symlink_to(src.resolve())
    (root / "preprocess").mkdir()
    env = {**os.environ, "UAVLOC_DATA": str(root), "PREPROCESS_KEEP_WORK": "0"}
    env.pop("PREPROCESS_RESUME", None)
    if not gpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    if threads:
        env["OMP_NUM_THREADS"] = env["MKL_NUM_THREADS"] = env["OPENBLAS_NUM_THREADS"] = threads     # the preprocess must ignore these
    p = subprocess.run([python, str(root / "code" / "preprocess")], env=env, capture_output=True, text=True)
    (work / f"run{i}.stderr").write_text(p.stderr)
    if p.returncode != 0:
        sys.exit(f"run {i} failed (exit {p.returncode}), see {work}/run{i}.stderr:\n{p.stderr[-1500:]}")
    out = work / f"run{i}" / "preprocess"
    out.parent.mkdir(parents=True)
    shutil.move(str(root / "preprocess"), str(out))
    shutil.rmtree(root, ignore_errors=True)
    return out


def compare(outs: list[Path]) -> dict:
    ref = outs[0]
    t0 = tree(ref)
    rows, ok = [], True
    for k, o in enumerate(outs[1:], 1):
        t1 = tree(o)
        for rel in sorted(set(t0) | set(t1)):
            if rel not in t0 or rel not in t1:
                rows.append({"run": k, "file": rel, "same": False, "why": "present in only one run"})
                ok = False
                continue
            if rel == "preprocess.log":
                same = normalise_log(t0[rel].read_text()) == normalise_log(t1[rel].read_text())
                rows.append({"run": k, "file": rel, "same": same, "bytes_same": sha(t0[rel]) == sha(t1[rel]),
                             "why": "" if same else "the log differs beyond time stamps and durations"})
                ok &= same
                continue
            same = sha(t0[rel]) == sha(t1[rel])
            rows.append({"run": k, "file": rel, "same": same, "bytes": t0[rel].stat().st_size, "why": "" if same else what_differs(t0[rel], t1[rel])})
            ok &= same
    return {"identical": ok, "files": len(t0), "rows": rows}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--code", default="submission/code")
    ap.add_argument("--models", default="submission/models")
    ap.add_argument("--map", help="a folder of GeoTIFFs (default: two synthetic scenes)")
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--threads", nargs="*", help="OMP_NUM_THREADS of each run, cycled (default: the environment's)")
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--work", help="scratch folder (default: a temporary one, removed)")
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    work = Path(a.work) if a.work else Path(tempfile.mkdtemp(prefix="pre_det_"))
    work.mkdir(parents=True, exist_ok=True)
    mapdir = Path(a.map) if a.map else work / "map"
    if not a.map:
        synthetic_map(mapdir)
    outs = [run_once(i, work, Path(a.code), Path(a.models), mapdir, a.python, (a.threads[i % len(a.threads)] if a.threads else None), a.gpu) for i in range(a.runs)]
    res = compare(outs)
    bad = [r for r in res["rows"] if not r["same"]]
    print(f"{a.runs} runs ({'GPU' if a.gpu else 'CPU only'}, threads {a.threads or 'default'}): {res['files']} files in preprocess/; "
          + ("ALL IDENTICAL (preprocess.log compared without time stamps and durations)" if not bad else f"{len(bad)} file(s) DIFFER"))
    for r in res["rows"]:
        if not r["same"] or r["file"] == "preprocess.log":
            print(f"  {'same' if r['same'] else 'DIFF'} {r['file']}" + (f" (log bytes identical: {r['bytes_same']})" if "bytes_same" in r else "") + (f": {r['why']}" if r["why"] else ""))
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(res, indent=1))
    if not (a.keep or a.work):
        shutil.rmtree(work, ignore_errors=True)
    return 0 if res["identical"] else 1


if __name__ == "__main__":
    sys.exit(main())
