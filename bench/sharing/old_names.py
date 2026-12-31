"""Names retired by a rename (docs/RENAMES.md): no tracked text file may contain them, except the files listed in EXEMPT.

    python -m bench.sharing.old_names [--repo .]     # exit 1 and one line per hit (bench.sharing.ci_check runs it too)

photo view -> render match (2026-11-30): photo_view / photoview / photo view / photo-view, any case; the abbreviation pv_ / pv- / _pv
(not XoFTR's upstream supervision prefix spv_ / spvs_, which only contains the letters), nopv, pvgsd, pvbest.
Only the standard library: it runs in CI on a bare python3.
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path

OLD = re.compile(r"photo[ _-]?view|(?<![a-z])pv[_-]|_pv\b|nopv|pvgsd|pvbest", re.IGNORECASE)
EXEMPT = (
    "docs/RENAMES.md",                     # the mapping old -> new (it must name the old names)
    "geoloc/eval/renamed_columns.py",      # load-time names of old run tables (outputs/runs/*/per_image.parquet)
    "bench/sharing/old_names.py",          # this pattern
)


def hits(repo: Path) -> list[str]:
    """'path:line: text' of every old name in the tracked text files (binary files skipped), plus tracked file names that carry one."""
    files = subprocess.run(["git", "ls-files", "-z"], cwd=repo, capture_output=True, check=True).stdout.decode().split("\0")
    out = []
    for f in filter(None, files):
        if OLD.search(f):
            out.append(f"{f}: file name")
        if f in EXEMPT:
            continue
        p = repo / f
        if not p.is_file() or p.is_symlink():
            continue
        b = p.read_bytes()
        if b"\0" in b[:8192]:
            continue
        text = b.decode("utf-8", errors="replace")
        if not OLD.search(text):
            continue
        out += [f"{f}:{i}: {line.strip()[:160]}" for i, line in enumerate(text.splitlines(), 1) if OLD.search(line)]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bench.sharing.old_names")
    ap.add_argument("--repo", default=".")
    h = hits(Path(ap.parse_args(argv).repo).resolve())
    for x in h:
        print(f"ERROR old name: {x}")
    print(f"bench.sharing.old_names: {'FAILED, ' + str(len(h)) + ' hit(s)' if h else 'ok'}")
    return 1 if h else 0


if __name__ == "__main__":
    sys.exit(main())
