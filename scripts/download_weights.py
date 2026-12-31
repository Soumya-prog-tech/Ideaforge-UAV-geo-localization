#!/usr/bin/env python
"""Download the team's model weights from Hugging Face (private, org MAOW-ir).

  xoftr : MAOW-ir/xoftr-ft-visloc-synthetic  -> weights/xoftr_ft_visloc_synthetic

Usage (from the repo root):
  python scripts/download_weights.py --list          # files and sizes only
  python scripts/download_weights.py                 # download everything listed in MODELS
  python scripts/download_weights.py --only xoftr --include "*.ckpt" "*.md" "*.json" "*.yaml"

Uses the token stored by `hf auth login` (a classic Read token, or a fine-grained token with
read access to the MAOW-ir org). An HF_TOKEN environment variable would override that login,
so it is ignored unless --use-env-token is given. The token is never printed.
Re-running resumes. After download it prints a SHA-256 for every weight file, so results can
record exactly which checkpoint was used.
"""
import argparse
import hashlib
import os
import shutil
import subprocess
import sys
from fnmatch import fnmatch
from pathlib import Path

MODELS = {
    "xoftr": ("MAOW-ir/xoftr-ft-visloc-synthetic", "xoftr_ft_visloc_synthetic"),
}
WEIGHT_EXT = (".ckpt", ".pt", ".pth", ".bin", ".safetensors", ".onnx")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", choices=sorted(MODELS), action="append", help="download only this model (repeatable)")
    p.add_argument("--root", default="weights", help="destination root (default: weights)")
    p.add_argument("--include", nargs="+", default=None, help='file globs to fetch (default: everything)')
    p.add_argument("--list", action="store_true", help="only list files and sizes, download nothing")
    p.add_argument("--revision", default=None, help="branch, tag or commit to download (default: main)")
    p.add_argument("--use-env-token", action="store_true", help="use HF_TOKEN from the environment")
    return p.parse_args()


def human(n):
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.1f} {unit}"
        n /= 1024


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def warn_if_not_ignored(dest):
    try:
        r = subprocess.run(["git", "check-ignore", "-q", str(dest)], capture_output=True)
        if r.returncode == 1:
            print(f"  WARNING: {dest} is NOT git-ignored. Add it to .gitignore before committing anything.")
    except FileNotFoundError:
        pass


def main():
    args = parse_args()
    if "HF_TOKEN" in os.environ and not args.use_env_token:
        print("note: HF_TOKEN is set in the environment; ignoring it and using the stored `hf auth login` token.")
        os.environ.pop("HF_TOKEN")

    from huggingface_hub import HfApi, snapshot_download
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

    api = HfApi()
    try:
        who = api.whoami()
    except Exception:
        sys.exit("Not logged in. Run `hf auth login` with a Read token first.")
    print(f"logged in as {who.get('name')} (orgs: {', '.join(o['name'] for o in who.get('orgs', []))})")

    root = Path(args.root).expanduser()
    for key in args.only or list(MODELS):
        repo_id, sub = MODELS[key]
        dest = root / sub
        print(f"\n== {key}: {repo_id} -> {dest}")
        try:
            info = api.model_info(repo_id, revision=args.revision, files_metadata=True)
        except (RepositoryNotFoundError, GatedRepoError):
            print("  NOT VISIBLE to this token. If the browser shows it, the token lacks access to the MAOW-ir "
                  "org: use a classic Read token, or add MAOW-ir under the fine-grained token's Org permissions, "
                  "then `hf auth login` again.")
            continue

        files = [s for s in info.siblings
                 if args.include is None or any(fnmatch(s.rfilename, g) for g in args.include)]
        total = sum(s.size or 0 for s in files)
        print(f"  revision {info.sha[:12]}  ({len(files)} files, {human(total)})")
        for s in sorted(files, key=lambda s: -(s.size or 0)):
            print(f"    {s.rfilename:<60} {human(s.size or 0):>10}")
        if args.list:
            continue

        dest.mkdir(parents=True, exist_ok=True)
        warn_if_not_ignored(dest)
        free = shutil.disk_usage(dest).free
        if total > 0.9 * free:
            print(f"  not enough disk: need ~{human(total)}, free {human(free)}. Skipping.")
            continue

        snapshot_download(repo_id=repo_id, repo_type="model", revision=args.revision,
                          local_dir=str(dest), allow_patterns=args.include)
        (dest / "SOURCE.txt").write_text(f"repo: {repo_id}\nrevision: {info.sha}\n")
        print("  download complete; SHA-256 of weight files:")
        for p in sorted(dest.rglob("*")):
            if p.is_file() and p.name.lower().endswith(WEIGHT_EXT) and ".cache" not in p.parts:
                print(f"    {p.relative_to(dest)}  {sha256(p)[:16]}  ({human(p.stat().st_size)})")
        readme = dest / "README.md"
        if readme.exists():
            print("  README (first 25 lines):")
            for line in readme.read_text(errors="replace").splitlines()[:25]:
                print("    " + line)

    print("\ndone.")


if __name__ == "__main__":
    main()
