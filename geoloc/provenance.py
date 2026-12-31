"""Which code built an output: git commit + a "-dirty" mark, one rule for every stamp.

    git_version()                 # 'abc1234' or 'abc1234-dirty' ('unknown' outside git)
    git_version(short=False)      # full hash (map / feature-store manifests)
    git_dirty(exclude=("benchmarks/results_full.csv",))

"Dirty" = tracked files differ from HEAD. Ignored: untracked files, everything under
notebooks/ and any *.ipynb (editors rewrite notebook metadata just by opening them), plus the
caller's `exclude` paths. Used by map_prep / features manifests, the Thermal-UAV table stamp and
the benchmark provenance.
"""

import subprocess
from pathlib import Path

IGNORED = ("notebooks", "*.ipynb")


def _git(repo, *args) -> str:
    return subprocess.run(["git", "-C", str(repo or Path.cwd()), *args], capture_output=True,
                          text=True, check=True).stdout.strip()


def git_head(repo=None, short: bool = True) -> str | None:
    """HEAD commit hash (short or full), None outside a git repository."""
    try:
        return _git(repo, "rev-parse", *(["--short"] if short else []), "HEAD")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def git_dirty(repo=None, exclude=()) -> bool | None:
    """True if tracked files (outside notebooks/, *.ipynb and `exclude`) differ from HEAD;
    None outside a git repository. Paths are relative to the repository root."""
    specs = [":/"] + [f":(top,exclude){p}" for p in (*IGNORED, *exclude)]   # :/ = repo root
    try:
        return bool(_git(repo, "status", "--porcelain", "--untracked-files=no", "--", *specs))
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


BUILD_INFO = "BUILD_INFO.json"


def build_info(path=None) -> dict | None:
    """The stamp scripts/build_submission.py writes next to the package in a built code/ ({"git_commit": full hash, "dirty": bool}); None when absent.
    Inside the container there is no git, so this is how the output of /data/code/preprocess names the code that made it."""
    import json
    p = Path(path) if path else Path(__file__).resolve().parents[1] / BUILD_INFO
    try:
        d = json.loads(p.read_text())
        return d if isinstance(d, dict) and d.get("git_commit") else None
    except (OSError, ValueError):
        return None


def git_version(repo=None, short: bool = True, exclude=()) -> str:
    """HEAD hash + "-dirty" if git_dirty; the BUILD_INFO stamp of a built code/ outside git; "unknown" when there is neither."""
    head = git_head(repo, short)
    if head is None:
        info = build_info()
        if info is None:
            return "unknown"
        return (info["git_commit"][:7] if short else info["git_commit"]) + ("-dirty" if info.get("dirty") else "")
    return head + ("-dirty" if git_dirty(repo, exclude) else "")
