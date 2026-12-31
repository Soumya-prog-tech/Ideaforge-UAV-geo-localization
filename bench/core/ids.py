"""Run ids and provenance of a bench run.

    run_id = <YYYYMMDD-HHMM>-<owner>-<experiment>-<6 hex>       e.g. 20261123-1405-soumya_jhunjhunwala-final-3fa9c1

owner and experiment are slugs (lowercase letters, digits and _; '-' only separates the parts). owner is `git config user.name`.
"""

import re
import secrets
import subprocess
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RUN_ID_RE = re.compile(r"^\d{8}-\d{4}-[a-z0-9_]+-[a-z0-9_]+-[0-9a-f]{6}$")


def slug(text: str) -> str:
    """'Soumya Jhunjhunwala' -> 'soumya_jhunjhunwala'; never empty."""
    s = re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")
    return s or "unknown"


def make_run_id(owner: str, experiment: str, when: float | None = None, suffix: str | None = None) -> str:
    stamp = time.strftime("%Y%m%d-%H%M", time.localtime(time.time() if when is None else when))
    return f"{stamp}-{slug(owner)}-{slug(experiment)}-{suffix or secrets.token_hex(3)}"


def _git(*args) -> str:
    try:
        return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def git_owner() -> str:
    return _git("config", "user.name") or "unknown"


def git_commit() -> str:
    return _git("rev-parse", "--short", "HEAD")


def uncommitted_changes() -> bool:
    """True when tracked files differ from HEAD (untracked files are not counted)."""
    return bool(_git("status", "--porcelain", "--untracked-files=no"))


def git_diff() -> str:
    """The uncommitted changes of tracked files against HEAD (what `uncommitted_changes` counts)."""
    return _git_raw("diff", "HEAD")


def _git_raw(*args) -> str:
    try:
        return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return ""
