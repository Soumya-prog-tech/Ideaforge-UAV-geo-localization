"""Where bench keeps runs: the results root, holding results/runs/<run_id>.csv (the rows), results/all.csv and outputs/runs/<run_id>/ (bundles).

    root = results_root()        # BENCH_RESULTS_ROOT, else configs/bench.yaml bench.results_root, else the MAIN worktree of this repository
    runs_dir(), all_csv(), out_root()

The default is the main worktree (the folder that holds the repository's shared .git, `git rev-parse --git-common-dir`), so a run made in any
worktree (git worktree add ...) writes its row and bundle where `bench ui` / `bench table` in the main folder read them, and its row is committed
from there. In a plain clone (CI) the main worktree is the clone itself. A relative path in the environment variable or the config is taken
relative to this checkout. bench.sharing.ci_check does not use this: it checks the rows committed in the checkout it runs in.
"""

import functools
import os
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ENV = "BENCH_RESULTS_ROOT"
CONFIG = REPO / "configs/bench.yaml"


def main_worktree(repo: Path = REPO) -> Path:
    """The main worktree of the git repository `repo` belongs to; `repo` itself outside git or for a bare common directory."""
    try:
        common = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=repo, capture_output=True, text=True,
                                check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return Path(repo)
    c = Path(common)
    return c.parent if c.name == ".git" and c.parent.is_dir() else Path(repo)


def configured_root(config: Path = CONFIG):
    """bench.results_root of configs/bench.yaml (None when absent, empty or unreadable; PyYAML is optional)."""
    try:
        import yaml
        with open(config) as f:
            return ((yaml.safe_load(f) or {}).get("bench") or {}).get("results_root")
    except (ImportError, OSError, AttributeError):
        return None


@functools.cache
def results_root() -> Path:
    """The folder that holds results/ and outputs/runs/ (cached per process; results_root.cache_clear() after changing the setting)."""
    v = os.environ.get(ENV) or configured_root()
    if v:
        p = Path(os.path.expanduser(str(v)))
        return p if p.is_absolute() else (REPO / p).resolve()
    return main_worktree()


def runs_dir() -> Path:
    return results_root() / "results/runs"


def all_csv() -> Path:
    return results_root() / "results/all.csv"


def out_root() -> Path:
    return results_root() / "outputs/runs"


def shown(p: Path) -> str:
    """A path for log lines: relative to this checkout when inside it, else absolute."""
    p = Path(p)
    try:
        return str(p.relative_to(REPO))
    except ValueError:
        return str(p)
