#!/usr/bin/env python
"""Download the team's model files from Hugging Face (private model repo, org benzene-ir) into models/.

  benzene-ir/geoloc-models  @ REVISION (a pinned commit)  ->  models/<same paths as in the repo>
    query_transform/w8B/        the fine-tuned query transform Tungsten (t8k) + provenance.json
    gates/gate2_t8k_synthetic/  t8k's second answer gate (needs the base gate's E) + gate2.json
    gates/base_gate_t8k/        t8k's base gate (byte-identical to main_shipped)
    gates/main_shipped/         the shipped gate (gate.joblib + gate.json)
  benzene-ir/nce_coral_384_fused @ FUSED_REVISION  ->  models/query_transform/nce_coral_384_fused/all.npz
    the fused-score Tungsten of P'(high) (Vendetta675; base w8B, trained on z_dino + alpha z_cfog + placement NCE)

Derived from organiser imagery: private, team use only, do not redistribute. The repo's README.md is its model card.

Usage (from the repo root):
  python scripts/download_models.py --list                    # the files, sizes, sha256 and what is already in models/ (no network)
  python scripts/download_models.py                           # download every file of the pinned revision, verify every sha256
  python scripts/download_models.py --only query_transform/w8B --only gates/main_shipped
  python scripts/download_models.py --root /path/to/models    # another destination (default: models)

Every file is checked against the sha256 written in this script (the pinned revision cannot change under it); a file that fails is deleted and the
script exits with an error. Re-running resumes: a file already present with the right sha256 is skipped.
Uses the token stored by `hf auth login` (a classic Read token, or a fine-grained token with read access to the benzene-ir org). An HF_TOKEN
environment variable would override that login, so it is ignored unless --use-env-token is given. The token is never printed.
"""
import argparse
import hashlib
import os
import sys
from pathlib import Path

REPO_ID = "benzene-ir/geoloc-models"
REVISION = "db29d1d731da3dc11087a4990b6d1c4624488548"       # the upload commit: the repo's content at the time of writing
FILES = {                                                     # path in the repo -> (sha256, bytes)
    "README.md": ("824bafa5cd2be06cdaafb66d37c8ccdfe86f0a2ed8991a65f23d2ee62dfb2702", 6347),
    "gates/base_gate_t8k/gate.joblib": ("fb22b9b6011d39daeaf4784eb0f22f29cd1fd04619299cb88c3b86a83ad85c7f", 3889194),
    "gates/base_gate_t8k/gate.json": ("9d5010aec0c0c4e2d612c0957cd1a5c1914a7bd8e5250152c7473350d37cd210", 1083),
    "gates/gate2_t8k_synthetic/gate2.joblib": ("099c7469d843cccbdcf1cc4724d26964e9618ea26c236ff524fe231ff576daa5", 170015),
    "gates/gate2_t8k_synthetic/gate2.json": ("c67b7654d9419b663341efd0751b43f2875cedbe45ede6c0940e0452e9294dab", 2428),
    "gates/main_shipped/gate.joblib": ("fb22b9b6011d39daeaf4784eb0f22f29cd1fd04619299cb88c3b86a83ad85c7f", 3889194),
    "gates/main_shipped/gate.json": ("9d5010aec0c0c4e2d612c0957cd1a5c1914a7bd8e5250152c7473350d37cd210", 1083),
    "query_transform/w8B/all.npz": ("0c19ec6b19032ce74b77037019c0dcb5b0de3100f540146e0d6064611aaf7c66", 592386),
    "query_transform/w8B/provenance.json": ("0f6418fcc7379a5274e16092bdfc8dbe05672ebdd2db2e5505b61a08e8370213", 1184),
}
FUSED_REPO_ID = "benzene-ir/nce_coral_384_fused"
FUSED_REVISION = "f76ada7acc03fcad75a2cf69a6776acc7a8e14f7"
OTHER = {                                                     # local path -> (repo, revision, path in that repo); sha256 / bytes in FILES
    "query_transform/nce_coral_384_fused/all.npz": (FUSED_REPO_ID, FUSED_REVISION, "all.npz"),
}
FILES["query_transform/nce_coral_384_fused/all.npz"] = ("2911a9d36e55fdb0b0d88937be7d8b8a0f6452a6d317e8af5e08dce15a120ffe", 593358)


def source(path, revision):
    """(repo, revision, path in the repo) of a local path."""
    return OTHER.get(path, (REPO_ID, revision, path))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", action="append", default=None,
                   help='download only the files under this folder or this exact path, e.g. "gates/main_shipped" (repeatable); default: everything')
    p.add_argument("--root", default="models", help="destination root (default: models)")
    p.add_argument("--revision", default=REVISION,
                   help="commit to download; the sha256 table of this script only matches the pinned one (default: the pinned commit)")
    p.add_argument("--list", action="store_true", help="only list the files and their local status, download nothing")
    p.add_argument("--use-env-token", action="store_true", help="use HF_TOKEN from the environment")
    return p.parse_args()


def human(n):
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}"
        n /= 1024


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def selected(only):
    if not only:
        return list(FILES)
    keep = [p for p in FILES if any(p == o.rstrip("/") or p.startswith(o.rstrip("/") + "/") for o in only)]
    if not keep:
        sys.exit(f"--only {only}: no file of the repo matches (see --list)")
    return keep


def local_status(root, path):
    """'ok' (present, sha256 matches), 'WRONG SHA256' or 'missing'."""
    p = root / path
    if not p.is_file():
        return "missing"
    return "ok" if sha256_of(p) == FILES[path][0] else "WRONG SHA256"


def print_list(root, paths):
    print(f"{REPO_ID} @ {REVISION}, {FUSED_REPO_ID} @ {FUSED_REVISION}  ->  {root}/")
    print(f"  {'path':<42} {'size':>10}  {'sha256':<16} local")
    for p in paths:
        sha, size = FILES[p]
        print(f"  {p:<42} {human(size):>10}  {sha[:16]} {local_status(root, p)}")
    print(f"  {len(paths)} file(s), {human(sum(FILES[p][1] for p in paths))}")


def main():
    args = parse_args()
    root = Path(args.root).expanduser()
    paths = selected(args.only)
    if args.list:
        print_list(root, paths)
        return
    if args.revision != REVISION:
        print(f"note: revision {args.revision} is not the pinned one; the sha256 table of this script may not match it.")
    if "HF_TOKEN" in os.environ and not args.use_env_token:
        print("note: HF_TOKEN is set in the environment; ignoring it and using the stored `hf auth login` token.")
        os.environ.pop("HF_TOKEN")

    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError

    api = HfApi()
    try:
        who = api.whoami()
    except Exception:
        sys.exit("Not logged in. Run `hf auth login` with a Read token first.")
    print(f"logged in as {who.get('name')} (orgs: {', '.join(o['name'] for o in who.get('orgs', []))})")
    for rid, rev in sorted({source(p, args.revision)[:2] for p in paths}):
        try:
            api.model_info(rid, revision=rev)
        except (RepositoryNotFoundError, GatedRepoError):
            sys.exit(f"{rid} is NOT VISIBLE to this token. Use a classic Read token, or add the benzene-ir org under the fine-grained "
                     "token's Org permissions, then `hf auth login` again.")

    root.mkdir(parents=True, exist_ok=True)
    bad = []
    for path in paths:
        sha, size = FILES[path]
        if local_status(root, path) == "ok":
            print(f"  have      {path}")
            continue
        rid, rev, rpath = source(path, args.revision)
        got = Path(hf_hub_download(repo_id=rid, repo_type="model", filename=rpath, revision=rev, local_dir=str(root)))
        if rpath != path:                                     # another repo's file: move it to its local path
            dest = root / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            got = got.replace(dest)
        if sha256_of(got) != sha:
            got.unlink()
            bad.append(path)
            print(f"  BAD SHA256 {path}: deleted")
        else:
            print(f"  downloaded {path}  ({human(size)}, sha256 ok)")
    if bad:
        sys.exit(f"sha256 mismatch, file(s) deleted: {', '.join(bad)}")
    print(f"\ndone: {len(paths)} file(s) in {root}/, every sha256 verified.")


if __name__ == "__main__":
    main()
