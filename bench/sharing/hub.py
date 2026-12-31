"""Run bundles on the team's private Hugging Face dataset repo.

    upload_run(run_id)        -> (ok, message): config.yaml, per_image.parquet, run.log (+ changes.diff) to runs/<run_id>/ of the repo
    sync_unsynced()           -> {run_id: (ok, message)} for every run in outputs/runs/ marked unsynced
    download_run(run_id)      -> the local run folder; fetches the bundle files it does not have yet (bench ui)

The repo id is `bench.hf_repo` of configs/bench.yaml, or the environment variable BENCH_HF_REPO. The repo must exist (it is never created
here: it is private and the team's). A failed upload never fails a run: the run folder gets an `unsynced` marker and `bench sync` uploads
it later. The bundle holds the four files only; the row is committed to git (results/runs/<run_id>.csv).
"""

import os
import subprocess
import sys
from pathlib import Path

import yaml

from bench.core import paths

REPO = Path(__file__).resolve().parents[2]
OUT_ROOT = paths.out_root()          # under the results root (bench/core/paths.py)
CONFIG = REPO / "configs/bench.yaml"
BUNDLE_FILES = ("config.yaml", "per_image.parquet", "run.log", "changes.diff")      # changes.diff only when the tree had uncommitted changes
MARKER = "unsynced"
UPLOAD_TIMEOUT_S = 900


def repo_id() -> str | None:
    """BENCH_HF_REPO, else bench.hf_repo of configs/bench.yaml, else None."""
    env = os.environ.get("BENCH_HF_REPO", "").strip()
    if env:
        return env
    try:
        return (yaml.safe_load(CONFIG.read_text()) or {}).get("bench", {}).get("hf_repo") or None
    except (OSError, yaml.YAMLError, AttributeError):
        return None


def mark_unsynced(out_dir: Path, why: str = "") -> None:
    (Path(out_dir) / MARKER).write_text(why + "\n")


def is_unsynced(out_dir: Path) -> bool:
    return (Path(out_dir) / MARKER).is_file()


def upload_run(run_id: str, out_root: Path | None = None, api=None) -> tuple[bool, str]:
    """Upload one run's bundle in a single commit; removes its unsynced marker on success. Never raises."""
    out = (out_root or OUT_ROOT) / run_id
    try:
        repo = repo_id()
        if not repo:
            return False, "no Hugging Face repo: set bench.hf_repo in configs/bench.yaml or BENCH_HF_REPO"
        missing = [f for f in BUNDLE_FILES[:3] if not (out / f).is_file()]
        if missing:
            return False, f"{out}: missing {', '.join(missing)}"
        if api is None:
            from huggingface_hub import HfApi
            api = HfApi()
        api.upload_folder(folder_path=str(out), path_in_repo=f"runs/{run_id}", repo_id=repo, repo_type="dataset",
                          allow_patterns=list(BUNDLE_FILES), commit_message=f"bench run {run_id}")
        (out / MARKER).unlink(missing_ok=True)
        return True, f"uploaded to {repo}/runs/{run_id}"
    except Exception as e:                                                   # noqa: BLE001 - any failure (network, auth, quota) leaves the run unsynced
        return False, f"{type(e).__name__}: {str(e).splitlines()[0][:300] if str(e) else ''}"


def sync_unsynced(out_root: Path | None = None, api=None) -> dict:
    """Upload every run folder carrying the unsynced marker, oldest first."""
    root = out_root or OUT_ROOT
    todo = sorted(p.name for p in root.glob("*") if p.is_dir() and is_unsynced(p)) if root.is_dir() else []
    return {rid: upload_run(rid, root, api) for rid in todo}


def upload_in_subprocess(run_id: str) -> tuple[bool, str]:
    """Upload from a fresh interpreter: a `bench run` process has HF_HUB_OFFLINE=1 (the serve path loads models from disk only), which
    would block the upload. Returns what `bench sync <run_id>` reports; a crash or timeout counts as a failed upload."""
    env = {k: v for k, v in os.environ.items() if k != "HF_HUB_OFFLINE"}
    env["PYTHONPATH"] = os.pathsep.join([str(REPO), *filter(None, [os.environ.get("PYTHONPATH")])])
    try:
        p = subprocess.run([sys.executable, "-m", "bench", "sync", run_id], capture_output=True, text=True, env=env, cwd=REPO,
                           timeout=UPLOAD_TIMEOUT_S)
    except (OSError, subprocess.SubprocessError) as e:
        return False, f"{type(e).__name__}: {e}"
    msg = (p.stdout.strip().splitlines() or p.stderr.strip().splitlines() or [""])[-1]
    return p.returncode == 0, msg


def download_run(run_id: str, out_root: Path | None = None, files=BUNDLE_FILES[:3], api=None) -> Path:
    """The local folder outputs/runs/<run_id>/ with the bundle files `files`, downloading from the Hugging Face repo those that are missing.
    Raises FileNotFoundError naming what could not be had (no repo configured, not uploaded, no network, no access)."""
    out = (out_root or OUT_ROOT) / run_id
    need = [f for f in files if not (out / f).is_file()]
    if not need:
        return out
    repo = repo_id()
    if not repo:
        raise FileNotFoundError(f"{out}: missing {', '.join(need)} and no Hugging Face repo is set (bench.hf_repo in configs/bench.yaml or BENCH_HF_REPO)")
    if api is None:
        from huggingface_hub import HfApi
        api = HfApi()
    out.mkdir(parents=True, exist_ok=True)
    for f in need:
        try:
            src = api.hf_hub_download(repo_id=repo, filename=f"runs/{run_id}/{f}", repo_type="dataset")
        except Exception as e:                                               # noqa: BLE001 - network, auth, not uploaded
            raise FileNotFoundError(f"{run_id}: {f} is not on this machine and could not be downloaded from {repo} ({type(e).__name__}: "
                                    f"{str(e).splitlines()[0][:200] if str(e) else ''}); is it uploaded (bench sync) and are you logged in?") from None
        (out / f).write_bytes(Path(src).read_bytes())
    return out
