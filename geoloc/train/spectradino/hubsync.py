"""Checkpoint sync with a private Hugging Face repo, so a training run survives Kaggle sessions.

    hub = CheckpointHub("user/spectradino-t-ckpt")            # token from HF_TOKEN (Kaggle Secrets)
    hub.upload(path)                  # after each local checkpoint
    path = hub.download_latest(dest)  # at the start of a new session (None if the repo is empty)

Checkpoint files are named ckpt_step<8 digits>.pt. The token is never printed or stored.
`dry_run=True` only prints what would happen (no network). `api` can be any object with the
HfApi methods used here (a stub in the tests); the real huggingface_hub is imported lazily.
"""

import os
import re
from pathlib import Path

CKPT_RE = re.compile(r"ckpt_step(\d+)\.pt$")


def ckpt_name(step: int) -> str:
    return f"ckpt_step{int(step):08d}.pt"


def ckpt_step(name: str) -> int | None:
    m = CKPT_RE.search(str(name))
    return int(m.group(1)) if m else None


def newest_local(dirpath) -> Path | None:
    """The checkpoint with the highest step in a folder, or None."""
    d = Path(dirpath)
    found = [(ckpt_step(p.name), p) for p in d.glob("ckpt_step*.pt")] if d.exists() else []
    found = [(s, p) for s, p in found if s is not None]
    return max(found)[1] if found else None


class CheckpointHub:
    def __init__(self, repo_id: str, token: str | None = None, api=None, dry_run: bool = False,
                 keep: int = 2, log=print):
        self.repo_id, self.dry_run, self.keep, self.log = repo_id, dry_run, int(keep), log
        self._token = token or os.environ.get("HF_TOKEN")
        self._api = api

    @property
    def api(self):
        if self._api is None:
            from huggingface_hub import HfApi          # lazy: not needed for local runs
            self._api = HfApi(token=self._token)
        return self._api

    def list_steps(self) -> dict:
        """{step: file name in the repo}."""
        if self.dry_run:
            self.log(f"[hub dry-run] would list files of {self.repo_id}")
            return {}
        files = self.api.list_repo_files(self.repo_id, repo_type="model")
        return {s: f for f in files if (s := ckpt_step(f)) is not None}

    def upload(self, path) -> str | None:
        path = Path(path)
        if self.dry_run:
            self.log(f"[hub dry-run] would upload {path.name} ({path.stat().st_size / 2**20:.1f} MiB) "
                     f"to {self.repo_id}")
            return None
        self.api.upload_file(path_or_fileobj=str(path), path_in_repo=path.name, repo_id=self.repo_id,
                             repo_type="model", commit_message=f"checkpoint {path.name}")
        self._prune()
        return path.name

    def _prune(self) -> None:
        """Keep only the newest `keep` checkpoints in the repo."""
        steps = self.list_steps()
        for s in sorted(steps)[:-self.keep] if self.keep > 0 else []:
            self.api.delete_file(steps[s], repo_id=self.repo_id, repo_type="model",
                                 commit_message=f"drop old {steps[s]}")

    def latest_step(self) -> int | None:
        steps = self.list_steps()
        return max(steps) if steps else None

    def download_latest(self, dest_dir) -> Path | None:
        steps = self.list_steps()
        if not steps:
            return None
        name = steps[max(steps)]
        dest = Path(dest_dir)
        dest.mkdir(parents=True, exist_ok=True)
        if self.dry_run:
            return None
        from_hub = self.api.hf_hub_download(repo_id=self.repo_id, filename=name, repo_type="model",
                                            local_dir=str(dest))
        return Path(from_hub)


def find_resume(local_dir, hub: CheckpointHub | None) -> Path | None:
    """`--resume auto`: the newest checkpoint among the local folder and the hub (local wins a tie)."""
    local = newest_local(local_dir)
    ls = ckpt_step(local.name) if local else -1
    hs = hub.latest_step() if hub else None
    if hub is not None and hs is not None and hs > ls:
        return hub.download_latest(local_dir)
    return local
