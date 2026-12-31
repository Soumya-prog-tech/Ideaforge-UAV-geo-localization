"""Pre-flight of a bench run (`bench run <experiment> --check`, and the first thing `bench run` does).

    errors, warnings = preflight("experiments/mine.yaml", frames=None, confirm_holdout=False, hf=True)

Errors stop a run: the experiment file is valid, every key of `changes:` exists in configs/serve/r3.yaml with the right type, the experiment
name is unique among experiments/*.yaml, the dataset's folders, models and preprocess exist, the frame set can be selected. Warnings do not:
the Hugging Face login and repo (a run still works without them; its bundle stays unsynced).
"""

from pathlib import Path

import yaml

from bench.core import experiment as X
from bench.sharing import hub
from bench.core import ids

EXPERIMENTS = X.REPO / "experiments"


def name_clashes(exp_path, name: str, experiments_dir: Path = EXPERIMENTS) -> list[str]:
    """The other experiment files whose name is the same (compared as slugs: run ids use the slug)."""
    me = Path(exp_path).resolve()
    out = []
    for p in sorted(Path(experiments_dir).glob("*.yaml")):
        if p.resolve() == me:
            continue
        try:
            other = str((yaml.safe_load(p.read_text()) or {}).get("name"))
        except (OSError, yaml.YAMLError, AttributeError):
            continue
        if ids.slug(other) == ids.slug(name):
            out.append(p.name)
    return out


def hf_status(repo: str | None = None) -> list[str]:
    """Warnings about the Hugging Face side (empty = login works and the repo is reachable)."""
    repo = repo or hub.repo_id()
    if not repo:
        return ["no Hugging Face repo: set bench.hf_repo in configs/bench.yaml or BENCH_HF_REPO; bundles stay unsynced"]
    try:
        from huggingface_hub import HfApi
    except ImportError:
        return ["huggingface_hub is not installed in this environment (uv sync --inexact)"]
    try:
        api = HfApi()
        info = api.whoami()
        who = info["name"]
    except Exception as e:                                                   # noqa: BLE001 - warn only
        return [f"Hugging Face login does not work ({type(e).__name__}); run `hf auth login` (docs/BENCHMARK.md section 9). "
                "Without it, bundles stay unsynced until `bench sync`"]
    try:
        api.repo_info(repo, repo_type="dataset")
    except Exception as e:                                                   # noqa: BLE001
        return [f"logged in as {who}, but the dataset repo {repo} is not reachable ({type(e).__name__}): ask for access"]
    if not can_write(info, repo):
        return [f"logged in as {who}, but the token cannot write to {repo} (a read-only token, or a fine-grained one without repo write "
                f"permission on {repo.split('/')[0]}): create a token with write access (docs/BENCHMARK.md section 9); bundles stay unsynced"]
    return []


def can_write(whoami: dict, repo: str) -> bool:
    """False when the token that `whoami` describes is known to be unable to write to `repo` (read role, or a fine-grained token whose
    scope for the repo's owner lacks repo write). True when it can, or when that cannot be told."""
    tok = (whoami.get("auth") or {}).get("accessToken") or {}
    role = tok.get("role")
    if role == "read":
        return False
    if role == "fineGrained":
        owner = repo.split("/")[0].lower()
        for sc in (tok.get("fineGrained") or {}).get("scoped") or []:
            name = str((sc.get("entity") or {}).get("name", "")).lower()
            if name in (owner, "") or (sc.get("entity") or {}).get("type") == "repo" and name == repo.lower():
                perms = set(sc.get("permissions") or [])
                if perms & {"repo.write", "repo.content.write"}:
                    return True
        return False
    return True


def preflight(exp_path, frames: str | None = None, confirm_holdout: bool = False, hf: bool = False) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    try:
        exp = X.load_experiment(exp_path)
    except (OSError, ValueError, X.ExperimentError) as e:
        return [f"{exp_path}: {e}"], []
    try:
        X.resolve_config(exp)
    except X.ExperimentError as e:
        errors.append(str(e))
    clash = name_clashes(exp_path, exp["name"])
    if clash:
        errors.append(f"experiment name {exp['name']!r} is already used by {', '.join(clash)}: names must be unique")
    try:
        ds = X.load_dataset(exp["dataset"])
        X.check_paths(ds)
        for k in ("models", "preprocess", "dataset"):
            if not ds[k].is_dir():
                errors.append(f"dataset {ds['name']}: {k} folder {ds[k]} does not exist")
        X.select_frames(ds, frames or exp["frames"], confirm_holdout)
    except X.ExperimentError as e:
        errors.append(str(e))
    return errors, (hf_status() if hf else [])
