"""bench/core/paths.py: the results root is the main worktree (also from a linked worktree), BENCH_RESULTS_ROOT and bench.results_root override
it, and the modules that write / read rows and bundles use it."""

import subprocess
from pathlib import Path

import pytest

from bench.core import paths


def _git(cwd, *args):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True,
                   env={"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t",
                        "PATH": "/usr/bin:/bin", "HOME": str(cwd)})


@pytest.fixture
def repo_with_worktree(tmp_path):
    main = tmp_path / "main"
    main.mkdir()
    _git(main, "init", "-q", "-b", "main")
    (main / "f.txt").write_text("x")
    _git(main, "add", "f.txt")
    _git(main, "commit", "-q", "-m", "init")
    wt = tmp_path / "wt"
    _git(main, "worktree", "add", "-q", "-b", "side", str(wt))
    return main, wt


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.delenv(paths.ENV, raising=False)
    paths.results_root.cache_clear()
    yield
    paths.results_root.cache_clear()


def test_main_worktree_from_a_linked_worktree(repo_with_worktree):
    main, wt = repo_with_worktree
    assert paths.main_worktree(wt).resolve() == main.resolve()
    assert paths.main_worktree(main).resolve() == main.resolve()


def test_outside_git_the_checkout_itself(tmp_path):
    assert paths.main_worktree(tmp_path) == tmp_path


def test_env_overrides_and_relative_paths(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.ENV, str(tmp_path))
    assert paths.results_root() == tmp_path
    assert paths.runs_dir() == tmp_path / "results/runs" and paths.out_root() == tmp_path / "outputs/runs"
    assert paths.all_csv() == tmp_path / "results/all.csv"
    paths.results_root.cache_clear()
    monkeypatch.setenv(paths.ENV, "some/where")
    assert paths.results_root() == (paths.REPO / "some/where").resolve()


def test_config_key(monkeypatch, tmp_path):
    cfg = tmp_path / "bench.yaml"
    cfg.write_text(f"bench:\n  hf_repo: x/y\n  results_root: {tmp_path / 'r'}\n")
    assert paths.configured_root(cfg) == str(tmp_path / "r")
    cfg.write_text("bench:\n  hf_repo: x/y\n  results_root: null\n")
    assert paths.configured_root(cfg) is None
    assert paths.configured_root(tmp_path / "missing.yaml") is None
    monkeypatch.setattr(paths, "configured_root", lambda config=None: str(tmp_path / "r"))
    assert paths.results_root() == tmp_path / "r"


def test_default_is_this_repositorys_main_worktree():
    assert paths.results_root() == paths.main_worktree(paths.REPO)
    assert paths.runs_dir().parent.parent == paths.results_root()


def test_writers_and_readers_use_the_root():
    """The constants the run writes to and the UI / refs / hub read from all sit under the results root of this process."""
    from bench.core import refs, runner, table
    from bench.sharing import hub
    root = paths.main_worktree(paths.REPO) if not paths.configured_root() else paths.results_root()
    assert runner.OUT_ROOT == refs.OUT_ROOT == hub.OUT_ROOT == root / "outputs/runs"
    assert runner.RESULTS_ROOT == table.RUNS == root / "results/runs" and table.ALL == root / "results/all.csv"


def test_shown():
    assert paths.shown(paths.REPO / "outputs/runs/x") == "outputs/runs/x"
    assert paths.shown(Path("/elsewhere/outputs/runs/x")) == "/elsewhere/outputs/runs/x"
