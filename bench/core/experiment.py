"""An experiment file, its dataset and the config it runs.

    exp = load_experiment("experiments/final.yaml")        # name, owner, dataset, frames, changes
    ds = load_dataset(exp["dataset"])                       # configs/datasets/<name>.yaml, paths resolved
    cfg, applied = resolve_config(exp)                      # configs/serve/r3.yaml + changes (dotted keys)
    rows = select_frames(ds, "dev")                         # metadata.csv rows (dicts of strings), in file order
    check_prior(ds)                                         # a dataset with a `prior` block: lat_sc / lon_sc really are a fake prior

An experiment has exactly the fields name, owner, dataset, frames and changes. `changes` maps dotted keys of the serve config
to values (e.g. `verify.early_exit_inliers: 30`); each key must exist in r3.yaml and keep its type (geoloc.eval.overrides).
"""

import csv
import math
from pathlib import Path

import pandas as pd
import yaml

from geoloc.eval.overrides import apply_changes

REPO = Path(__file__).resolve().parents[2]
SERVE_CONFIG = REPO / "configs/serve/r3.yaml"
DATASETS = REPO / "configs/datasets"
FIELDS = ("name", "owner", "dataset", "frames", "changes")
FRAME_SETS = ("dev", "holdout", "all")


class ExperimentError(ValueError):
    pass


def load_experiment(path) -> dict:
    exp = yaml.safe_load(Path(path).read_text()) or {}
    if not isinstance(exp, dict) or set(exp) != set(FIELDS):
        have = sorted(exp) if isinstance(exp, dict) else type(exp).__name__
        raise ExperimentError(f"{path}: an experiment has exactly the fields {', '.join(FIELDS)}; this one has {have}")
    if exp["frames"] not in FRAME_SETS:
        raise ExperimentError(f"{path}: frames must be one of {' | '.join(FRAME_SETS)}, got {exp['frames']!r}")
    if exp["changes"] is None:
        exp["changes"] = {}
    if not isinstance(exp["changes"], dict):
        raise ExperimentError(f"{path}: changes must be a mapping of dotted keys to values")
    return exp


def resolve_config(exp: dict) -> tuple[dict, list]:
    """(the serve config the run uses, [(key, value)] applied): configs/serve/r3.yaml with the experiment's changes."""
    base = yaml.safe_load(SERVE_CONFIG.read_text())
    try:
        return apply_changes(base, exp["changes"])
    except ValueError as e:
        raise ExperimentError(f"changes: {e}") from None


def load_dataset(name: str) -> dict:
    path = DATASETS / f"{name}.yaml"
    if not path.is_file():
        raise ExperimentError(f"no dataset file {path.relative_to(REPO)}")
    ds = yaml.safe_load(path.read_text())
    for k in ("dataset", "metadata", "preprocess", "models", "split_table"):
        ds[k] = (REPO / ds[k]).resolve()
    ds["file"] = path
    return ds


def check_paths(ds: dict) -> None:
    """Fail early, naming what is missing."""
    need = {"metadata": ds["metadata"], "images": ds["dataset"] / "images", "preprocess manifest": ds["preprocess"] / "manifest.json",
            "models gate": ds["models"] / "gate.joblib", "split table": ds["split_table"]}
    if ds["metadata"].exists():
        check_prior(ds)                                       # before the missing files: a wrong prior is the more serious finding
    missing = [f"{k}: {p}" for k, p in need.items() if not p.exists()]
    if missing:
        raise ExperimentError(f"dataset {ds['name']}: missing\n  " + "\n  ".join(missing))


def check_prior(ds: dict) -> None:
    """A dataset file with `prior: {radius_m, seed}` promises that metadata.csv's search centre (lat_sc, lon_sc) is the truth moved
    by a random draw within radius_m. Refuse it when a row's centre equals its truth or lies farther than radius_m from it: the run
    would search around the answer (or around a different prior than the one the dataset file names)."""
    prior = ds.get("prior")
    if not prior:
        return
    radius = float(prior["radius_m"])
    _, rows = read_metadata(ds)
    same, far = [], []
    for r in rows:
        lat, lon, tlat, tlon = (float(r[k]) for k in ("lat_sc", "lon_sc", "lat_gtruth", "lon_gtruth"))
        if lat == tlat and lon == tlon:
            same.append(r["filename"])
            continue
        d = 6371008.8 * math.hypot(math.radians(lat - tlat), math.radians(lon - tlon) * math.cos(math.radians(tlat)))
        if d > radius * 1.001 + 1.0:
            far.append(f"{r['filename']} ({d:.0f} m)")
    if same or far:
        raise ExperimentError(f"dataset {ds['name']}: metadata {ds['metadata']} is not a {radius:g} m fake prior: "
                              + (f"{len(same)} row(s) with lat_sc, lon_sc = the truth (e.g. {same[0]})" if same else "")
                              + ("; " if same and far else "")
                              + (f"{len(far)} row(s) farther than {radius:g} m (e.g. {far[0]})" if far else ""))


def config_text(cfg: dict) -> str:
    """The resolved config exactly as a run writes it to outputs/runs/<run_id>/config.yaml."""
    return yaml.safe_dump(cfg, sort_keys=True, default_flow_style=False)


def read_metadata(ds: dict) -> tuple[list[str], list[dict]]:
    """(header, rows) of metadata.csv as strings, exactly as written (the serve loop receives these strings)."""
    with open(ds["metadata"], newline="") as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames), list(reader)


def select_frames(ds: dict, frames: str, confirm_holdout: bool = False) -> tuple[list[str], list[dict]]:
    """(header, rows) of the frame set, in metadata.csv order. The holdout set needs confirm_holdout."""
    if frames not in FRAME_SETS:
        raise ExperimentError(f"frames must be one of {' | '.join(FRAME_SETS)}, got {frames!r}")
    if frames not in ds["frames"]:
        raise ExperimentError(f"dataset {ds['name']} has no {frames} frame set (it has {', '.join(ds['frames'])})")
    spec = ds["frames"][frames]
    if spec.get("confirm") and not confirm_holdout:
        raise ExperimentError(f"the {frames} frames are evaluation only: pass --confirm-holdout (no choice may be made from their result)")
    header, rows = read_metadata(ds)
    if "split" in spec:
        split = pd.read_parquet(ds["split_table"], columns=["filename", "split"])
        keep = set(split.loc[split.split == spec["split"], "filename"])
        rows = [r for r in rows if r["filename"] in keep]
    if len(rows) != int(spec["count"]):
        raise ExperimentError(f"{frames}: {len(rows)} frames in {ds['metadata']}, the dataset file expects {spec['count']}")
    return header, rows
