"""Checkpoint upload/download logic against a stub Hub API (no network)."""

from pathlib import Path

import pytest

from geoloc.train.spectradino import hubsync as H


class StubApi:
    def __init__(self):
        self.files, self.calls = {}, []

    def list_repo_files(self, repo_id, repo_type=None):
        self.calls.append("list")
        return list(self.files)

    def upload_file(self, path_or_fileobj, path_in_repo, repo_id, repo_type=None, commit_message=None):
        self.calls.append(("upload", path_in_repo))
        self.files[path_in_repo] = Path(path_or_fileobj).read_bytes()

    def delete_file(self, name, repo_id, repo_type=None, commit_message=None):
        self.calls.append(("delete", name))
        del self.files[name]

    def hf_hub_download(self, repo_id, filename, repo_type=None, local_dir=None):
        p = Path(local_dir) / filename
        p.write_bytes(self.files[filename])
        return str(p)


def make(tmp_path, step):
    p = tmp_path / H.ckpt_name(step)
    p.write_bytes(f"step{step}".encode())
    return p


def test_names():
    assert H.ckpt_name(120) == "ckpt_step00000120.pt" and H.ckpt_step("x/ckpt_step00000120.pt") == 120
    assert H.ckpt_step("other.pt") is None


def test_upload_keeps_only_the_newest_two(tmp_path):
    api = StubApi()
    hub = H.CheckpointHub("u/r", api=api, keep=2)
    for s in (10, 20, 30, 40):
        hub.upload(make(tmp_path, s))
    assert sorted(api.files) == [H.ckpt_name(30), H.ckpt_name(40)]
    assert hub.latest_step() == 40


def test_download_latest(tmp_path):
    api = StubApi()
    hub = H.CheckpointHub("u/r", api=api)
    assert hub.download_latest(tmp_path / "d") is None            # empty repo
    hub.upload(make(tmp_path, 5))
    hub.upload(make(tmp_path, 9))
    got = hub.download_latest(tmp_path / "d")
    assert got.name == H.ckpt_name(9) and got.read_bytes() == b"step9"


def test_dry_run_touches_nothing(tmp_path, capsys):
    class Boom:
        def __getattr__(self, name):
            raise AssertionError(f"dry-run called the API ({name})")
    hub = H.CheckpointHub("u/r", api=Boom(), dry_run=True)
    assert hub.upload(make(tmp_path, 3)) is None
    assert hub.download_latest(tmp_path / "d") is None and hub.latest_step() is None
    assert "dry-run" in capsys.readouterr().out


def test_find_resume_newest_wins_local_on_tie(tmp_path):
    local, api = tmp_path / "local", StubApi()
    local.mkdir()
    hub = H.CheckpointHub("u/r", api=api)
    assert H.find_resume(local, hub) is None
    make(local, 100)
    assert H.find_resume(local, None).name == H.ckpt_name(100)
    hub.upload(make(tmp_path, 100))                               # tie -> local
    assert H.find_resume(local, hub).parent == local
    hub.upload(make(tmp_path, 250))                               # hub is newer -> downloaded into local
    got = H.find_resume(local, hub)
    assert got.name == H.ckpt_name(250) and got.parent == local and got.exists()


def test_token_comes_from_the_environment_and_is_not_exposed(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "secret-token")
    hub = H.CheckpointHub("u/r", api=StubApi())
    assert hub._token == "secret-token" and "secret-token" not in repr(hub.__dict__.get("repo_id"))
