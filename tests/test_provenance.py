"""geoloc.provenance: one "-dirty" rule for every build stamp (temporary git repository)."""

import subprocess

import pytest

from geoloc.provenance import git_dirty, git_head, git_version


def _repo(tmp_path):
    git = ["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(["git", "-C", str(tmp_path), "init", "-q"], check=True)
    for rel in ("code.py", "results.csv", "notebooks/a.ipynb", "sub/b.ipynb", "sub/c.py"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("1")
    subprocess.run(git + ["add", "."], check=True)
    subprocess.run(git + ["commit", "-qm", "c"], check=True)
    return tmp_path


def test_outside_git(tmp_path):
    assert git_version(tmp_path) == "unknown"
    assert git_head(tmp_path) is None and git_dirty(tmp_path) is None


def test_dirty_ignores_notebooks_and_untracked(tmp_path):
    repo = _repo(tmp_path)
    head = git_head(repo)
    assert len(git_head(repo, short=False)) == 40 and git_head(repo, short=False).startswith(head)
    assert git_version(repo) == head and git_dirty(repo) is False
    (repo / "new_untracked.py").write_text("x")                     # untracked: not dirty
    (repo / "notebooks/a.ipynb").write_text("kernelspec changed")   # notebooks/: not dirty
    (repo / "sub/b.ipynb").write_text("kernelspec changed")         # any *.ipynb: not dirty
    assert git_version(repo) == head
    (repo / "results.csv").write_text("2")                          # tracked output
    assert git_dirty(repo) is True
    assert git_dirty(repo, exclude=("results.csv",)) is False       # caller's exclusion
    (repo / "sub/c.py").write_text("2")                             # tracked code
    assert git_version(repo) == head + "-dirty"
    assert git_version(repo / "sub") == head + "-dirty"             # any directory in the repo
    assert git_version(repo, short=False) == git_head(repo, short=False) + "-dirty"


@pytest.mark.parametrize("module, fn", [("geoloc.io.thermal_uav", "git_commit"),
                                        ("geoloc.offline.map_prep", "code_version")])
def test_stamps_use_the_shared_rule(tmp_path, monkeypatch, module, fn):
    import importlib
    repo = _repo(tmp_path)
    (repo / "notebooks/a.ipynb").write_text("editor metadata")
    monkeypatch.chdir(repo)                       # code_version() looks at the working directory
    out = getattr(importlib.import_module(module), fn)()
    assert out in (git_head(repo), git_head(repo, short=False))     # not -dirty
