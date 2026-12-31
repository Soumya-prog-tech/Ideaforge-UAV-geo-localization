"""One command from a fresh clone to UAV-VisLoc (legacy EO) data (docs/SERVER_RUNBOOK.md).

Usage:
    uv run python scripts/setup_data.py              # everything, ~40 GB of disk
    uv run python scripts/setup_data.py --zip /path/UAV_VisLoc_dataset.zip   # zip already here
    uv run python scripts/setup_data.py --dataset /path/to/UAV_VisLoc         # extracted copy here

Steps (each is skipped when its output already exists, so re-running after an interruption
continues where it stopped):
  1. download the UAV-VisLoc zip (Hugging Face mirror; resumable; SHA-256 checked), or with
     --dataset link an existing extracted copy to data/UAV_VisLoc (nothing is copied)
  2. extract it to data/UAV_VisLoc (without the __MACOSX junk); check 6774 images; delete the zip
  3. Copernicus DEM tiles (scripts/download_dem.py)
  4. metadata table (scripts/build_uav_visloc_meta.py); if any calibrated image has no AGL
     (a DEM tile silently failed), the DEM step and the table are redone
  5. prepared maps for every site (scripts/preprocess_map.py --all)
  6. simulated priors (scripts/make_priors.py --dataset uav_visloc)
  7. DINOv2 feature grids of the dev sites (scripts/encode_map.py --all)
  8. data hash vs the reference in configs/default.yaml (benchmark.data_hash)
"""

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
import yaml

ZIP_URL = ("https://huggingface.co/datasets/haiduonghuynhle/UAV_VisLoc_dataset/resolve/main/"
           "UAV_VisLoc_dataset.zip")
ZIP_SHA256 = "9a15341c111ef227266782207e38df8d39e7cc5258f982a72152c7b23c4fd150"
ZIP_SIZE = 17_663_981_368
ZIP_PREFIX = "UAV_VisLoc_dataset/"
N_IMAGES = 6774


def step(n, title):
    print(f"\n=== [{n}] {title}", flush=True)


def run(*args):
    """A repo script with this interpreter; UTF-8 mode so reports write on Windows too."""
    env = {**os.environ, "PYTHONUTF8": "1"}
    subprocess.run([sys.executable, *args], check=True, env=env)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(16 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, dst: Path, size: int, tries: int = 20) -> None:
    """Resumable download (HTTP Range); progress every ~5 %."""
    for attempt in range(1, tries + 1):
        have = dst.stat().st_size if dst.exists() else 0
        if have >= size:
            return
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r, open(dst, "ab") as f:
                t0, done, next_mark = time.time(), have, have + size // 20
                while chunk := r.read(8 << 20):
                    f.write(chunk)
                    done += len(chunk)
                    if done >= next_mark:
                        rate = (done - have) / max(time.time() - t0, 1e-6) / 2**20
                        print(f"  {done / size:5.1%}  {rate:6.1f} MiB/s", flush=True)
                        next_mark += size // 20
        except OSError as e:
            print(f"  interrupted ({e}); resuming (attempt {attempt}/{tries})", flush=True)
            time.sleep(5)
    if dst.stat().st_size < size:
        raise SystemExit(f"download incomplete after {tries} attempts: {dst}")


def extract(zip_path: Path, dst: Path) -> None:
    with zipfile.ZipFile(zip_path) as z:
        members = [m for m in z.infolist()
                   if m.filename.startswith(ZIP_PREFIX) and not m.is_dir()]
        for i, m in enumerate(members, 1):
            out = dst / m.filename[len(ZIP_PREFIX):]
            out.parent.mkdir(parents=True, exist_ok=True)
            with z.open(m) as src, open(out, "wb") as f:
                shutil.copyfileobj(src, f, 16 << 20)
            if i % 1000 == 0:
                print(f"  {i}/{len(members)} files", flush=True)


def link_dataset(src: Path, root: Path) -> None:
    """Point data/UAV_VisLoc at an existing extracted copy (symlink; nothing is copied)."""
    src = src.resolve()
    if not (src / "01").is_dir():
        raise SystemExit(f"{src} does not look like UAV-VisLoc (expected 01/, 02/, ... inside)")
    n = count_images(src)
    if n != N_IMAGES:
        raise SystemExit(f"{src} has {n} images, expected {N_IMAGES} (the full dataset, "
                         "not the 2 GB example)")
    if root.is_symlink() or root.exists():
        if root.resolve() == src:
            print(f"  {root} already points to {src}")
            return
        raise SystemExit(f"{root} already exists and is not {src}: move it away first")
    root.parent.mkdir(parents=True, exist_ok=True)
    try:
        root.symlink_to(src, target_is_directory=True)
    except OSError as e:     # Windows without Developer Mode / admin rights
        raise SystemExit(f"could not link {root} -> {src} ({e}); move or copy the dataset to "
                         f"{root} instead and run again without --dataset")
    print(f"  linked {root} -> {src} ({n} images)")


def count_images(root: Path) -> int:
    return sum(1 for p in root.rglob("*") if p.suffix.lower() == ".jpg")


def missing_agl(meta_path: Path, cameras: dict) -> int:
    meta = pd.read_parquet(meta_path)
    calibrated = [k for k, c in cameras.items() if c.get("calibrated")]
    return int(meta[meta.camera_id.isin(calibrated)].agl.isna().sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--zip", help="use this already-downloaded zip instead of downloading")
    ap.add_argument("--dataset", help="existing extracted UAV-VisLoc folder (01/ ... 11/): "
                                        "linked to data/UAV_VisLoc instead of downloading")
    ap.add_argument("--keep-zip", action="store_true", help="do not delete the zip after extracting")
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    root = Path(cfg["paths"]["uav_visloc"])
    proc = Path(cfg["paths"]["processed"])
    cameras = yaml.safe_load(open(cfg["uav_visloc"]["cameras"], encoding="utf-8"))["cameras"]
    t_all = time.time()

    step(1, "UAV-VisLoc dataset")
    if args.dataset:
        link_dataset(Path(args.dataset), root)
    have_data = root.exists() and count_images(root) == N_IMAGES
    zip_path = Path(args.zip) if args.zip else root.parent / "UAV_VisLoc.zip"
    if have_data:
        print(f"  {root} already has {N_IMAGES} images: skipping download and extraction")
    else:
        if not args.zip:
            zip_path.parent.mkdir(parents=True, exist_ok=True)
            print(f"  {ZIP_URL}\n  -> {zip_path} ({ZIP_SIZE / 1e9:.1f} GB)")
            download(ZIP_URL, zip_path, ZIP_SIZE)
        print("  checking SHA-256 ...", flush=True)
        if sha256(zip_path) != ZIP_SHA256:
            raise SystemExit(f"{zip_path}: SHA-256 mismatch; delete it and run again")
        print("  OK")

        step(2, f"extract -> {root}")
        extract(zip_path, root)
        n = count_images(root)
        if n != N_IMAGES:
            raise SystemExit(f"expected {N_IMAGES} images, found {n} under {root}")
        print(f"  {n} images")
        if not args.keep_zip and not args.zip:
            zip_path.unlink()
            print(f"  deleted {zip_path}")

    meta_path = proc / "uav_visloc_meta.parquet"
    for attempt in range(1, 4):
        step(3, f"DEM tiles (attempt {attempt})")
        run("scripts/download_dem.py")
        step(4, "metadata table")
        if meta_path.exists() and attempt == 1 and missing_agl(meta_path, cameras) == 0:
            print(f"  {meta_path} exists and is complete: skipping")
            break
        run("scripts/build_uav_visloc_meta.py")
        miss = missing_agl(meta_path, cameras)
        if miss == 0:
            break
        print(f"  {miss} calibrated images have no AGL (a DEM tile is missing): retrying")
    else:
        raise SystemExit("DEM tiles still missing after 3 attempts (network?): run again later")

    step(5, "prepared maps (all sites)")
    run("scripts/preprocess_map.py", "--all")

    step(6, "simulated priors")
    if (proc / "priors_uav_visloc.parquet").exists():
        print("  exists: skipping")
    else:
        run("scripts/make_priors.py", "--dataset", "uav_visloc")

    step(7, "DINOv2 feature grids (dev sites)")
    run("scripts/encode_map.py", "--all")

    step(8, "data hash")
    from geoloc.eval.benchmark import data_hash
    h = data_hash(pd.read_parquet(meta_path), pd.read_parquet(proc / "priors_uav_visloc.parquet"))
    ref = str(cfg["benchmark"].get("data_hash"))
    print(f"  {h} (reference {ref}): " + ("MATCH" if h == ref else
          "MISMATCH: results would not be comparable with other machines; report this"))

    print(f"\nsetup finished in {(time.time() - t_all) / 60:.0f} min")
    if h != ref:
        sys.exit(1)


if __name__ == "__main__":
    main()
