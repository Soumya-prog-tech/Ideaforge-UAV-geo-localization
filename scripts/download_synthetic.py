#!/usr/bin/env python
"""Download the team's synthetic datasets from Hugging Face (private, org MAOW-ir).

  reference : MAOW-ir/ideaforge-generated-test-dataset-1  -> data/synthetic/reference_gen1
  thermal   : MAOW-ir/uav-pseudo-lwir-pairs               -> data/synthetic/thermal_uav_pseudo

Usage (from the repo root):
  python scripts/download_synthetic.py --list                 # sizes only, nothing downloaded
  python scripts/download_synthetic.py                        # download both
  python scripts/download_synthetic.py --only thermal --include "nudt/*"
  python scripts/download_synthetic.py --unzip                # download, then extract archives

Uses the token stored by `hf auth login` (a classic Read token, or a fine-grained token
with read access to the MAOW-ir org). An HF_TOKEN environment variable would override
that login, so it is ignored unless --use-env-token is given. The token is never printed.
Re-running resumes: files already present are skipped.
"""
import argparse
import os
import shutil
import sys
import tarfile
import zipfile
from collections import Counter
from pathlib import Path

DATASETS = {
    "reference": ("MAOW-ir/ideaforge-generated-test-dataset-1", "reference_gen1"),
    "thermal": ("MAOW-ir/uav-pseudo-lwir-pairs", "thermal_uav_pseudo"),
}
ARCHIVE_EXT = (".zip", ".tar", ".tar.gz", ".tgz")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", choices=sorted(DATASETS), action="append",
                   help="download only this dataset (repeatable); default: all")
    p.add_argument("--root", default="data/synthetic", help="destination root (default: data/synthetic)")
    p.add_argument("--include", action="append", default=None,
                   help='glob of files to fetch, repeatable (e.g. "nudt/*"); default: everything')
    p.add_argument("--list", action="store_true", help="only list folders and sizes, download nothing")
    p.add_argument("--unzip", action="store_true", help="extract .zip/.tar archives after download")
    p.add_argument("--workers", type=int, default=8, help="parallel downloads (default 8)")
    p.add_argument("--use-env-token", action="store_true", help="use HF_TOKEN from the environment")
    return p.parse_args()


def human(n):
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.1f} {unit}"
        n /= 1024


def matches(path, patterns):
    from fnmatch import fnmatch
    return patterns is None or any(fnmatch(path, pat) for pat in patterns)


def list_repo(api, repo_id, patterns):
    files = [f for f in api.list_repo_tree(repo_id, repo_type="dataset", recursive=True)
             if getattr(f, "size", None) is not None and matches(f.path, patterns)]
    by_top = Counter()
    count_top = Counter()
    for f in files:
        top = f.path.split("/", 1)[0] if "/" in f.path else "(root)"
        by_top[top] += f.size
        count_top[top] += 1
    total = sum(by_top.values())
    print(f"  {'folder':<40} {'files':>8} {'size':>12}")
    for top, size in sorted(by_top.items(), key=lambda kv: -kv[1]):
        print(f"  {top:<40} {count_top[top]:>8} {human(size):>12}")
    print(f"  {'TOTAL':<40} {sum(count_top.values()):>8} {human(total):>12}")
    return total


def extract_archives(folder):
    for arc in sorted(folder.rglob("*")):
        if not arc.is_file() or not arc.name.lower().endswith(ARCHIVE_EXT):
            continue
        marker = arc.with_name(arc.name + ".extracted")
        if marker.exists():
            print(f"  already extracted: {arc.relative_to(folder)}")
            continue
        print(f"  extracting {arc.relative_to(folder)} ...")
        dest = arc.parent
        if arc.name.lower().endswith(".zip"):
            with zipfile.ZipFile(arc) as z:
                z.extractall(dest)
        else:
            with tarfile.open(arc) as t:
                t.extractall(dest, filter="data")
        marker.touch()


def summarise(folder):
    exts = Counter(p.suffix.lower() or "(none)" for p in folder.rglob("*")
                   if p.is_file() and not p.name.endswith(".extracted") and ".cache" not in p.parts)
    print(f"  files by extension in {folder}:")
    for ext, n in exts.most_common(12):
        print(f"    {ext:<10} {n}")


def main():
    args = parse_args()
    if "HF_TOKEN" in os.environ and not args.use_env_token:
        print("note: HF_TOKEN is set in the environment; ignoring it and using the stored `hf auth login` token.")
        os.environ.pop("HF_TOKEN")

    from huggingface_hub import HfApi, snapshot_download
    from huggingface_hub.errors import RepositoryNotFoundError, GatedRepoError

    api = HfApi()
    try:
        who = api.whoami()
    except Exception:
        sys.exit("Not logged in. Run `hf auth login` with a Read token first.")
    print(f"logged in as {who.get('name')} (orgs: {', '.join(o['name'] for o in who.get('orgs', []))})")

    root = Path(args.root).expanduser()
    keys = args.only or list(DATASETS)

    for key in keys:
        repo_id, sub = DATASETS[key]
        dest = root / sub
        print(f"\n== {key}: {repo_id} -> {dest}")
        try:
            api.dataset_info(repo_id)
        except (RepositoryNotFoundError, GatedRepoError):
            print("  NOT VISIBLE to this token. If the browser shows it, the token lacks access to the "
                  "MAOW-ir org: use a classic Read token, or add MAOW-ir under the fine-grained token's "
                  "Org permissions, then `hf auth login` again.")
            continue

        total = list_repo(api, repo_id, args.include)
        if args.list:
            continue

        dest.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(dest).free
        if total > 0.9 * free:
            print(f"  not enough disk: need ~{human(total)}, free {human(free)}. Skipping.")
            continue

        snapshot_download(repo_id=repo_id, repo_type="dataset", local_dir=str(dest),
                          allow_patterns=args.include, max_workers=args.workers)
        print("  download complete")
        if args.unzip:
            extract_archives(dest)
        summarise(dest)

    print("\ndone.")


if __name__ == "__main__":
    main()
