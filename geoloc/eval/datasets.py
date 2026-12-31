"""Dataset profiles of the benchmark: which table, priors, cameras, images and maps a run uses.

    name = resolve_dataset("configs/default.yaml", [exp_yaml], cli=args.dataset)
    cfg = load_config("configs/default.yaml", [exp_yaml], dataset=name)
    meta, priors = load_meta(cfg), load_priors(cfg)
    image_path(cfg, row); map_name(cfg, row); sets(cfg); default_set(cfg); baseline_exp(cfg)

Thermal-UAV is the primary dataset (benchmark.default_dataset). Which dataset a run uses:
--dataset, else the experiment YAML's top-level `dataset:` key, else benchmark.default_dataset.

Profiles: the `benchmark:` section of the dataset's file in DATASETS (e.g.
configs/datasets/thermal_uav.yaml). apply_dataset merges its `config_overrides` (data facts only,
e.g. which feature levels are encoded) and stores the rest under cfg["dataset"]. Merge order
(geoloc.eval.benchmark.load_config): default.yaml -> profile overrides -> EXP -> --override, so
an experiment changes exactly what its YAML says.

UAV-VisLoc (legacy, BUILTIN) has no profile file: no `dataset` key in cfg means UAV-VisLoc, and
the helpers read its keys in configs/default.yaml (paths.processed/uav_visloc_meta.parquet,
uav_visloc.cameras, benchmark.sets / data_hash / baseline_exp / default_set, map = site).
"""

from pathlib import Path

import pandas as pd
import yaml

from geoloc.eval.benchmark import deep_merge

REPO = Path(__file__).resolve().parents[2]
BUILTIN = "uav_visloc"   # the dataset without a profile file (legacy)
# dataset -> profile file (its `benchmark:` section); None = the built-in UAV-VisLoc behaviour
DATASETS = {"uav_visloc": None, "thermal_uav": "configs/datasets/thermal_uav.yaml",
            "ideaforge": "configs/datasets/ideaforge.yaml", "ideaforge_syn": "configs/datasets/ideaforge_syn.yaml",
            "ideaforge_pan": "configs/datasets/ideaforge_pan.yaml",
            "ideaforge_pan_s1": "configs/datasets/ideaforge_pan_s1.yaml", "ideaforge_pan_s2": "configs/datasets/ideaforge_pan_s2.yaml"}
PROFILE_KEYS = {"meta", "priors", "image_root", "image_path_column", "cameras", "map_site",
                "extra_flags", "priors_options", "sets", "default_set", "baseline_exp",
                "data_hash", "breakdown_columns", "block_column", "config_overrides"}


def load_profile(name: str) -> dict:
    """The `benchmark:` section of a dataset's file, plus its name."""
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}; datasets: {', '.join(DATASETS)}")
    if DATASETS[name] is None:
        raise ValueError(f"{name} has no profile file (built in: no dataset key)")
    prof = yaml.safe_load(open(REPO / DATASETS[name], encoding="utf-8"))["benchmark"]
    unknown = set(prof) - PROFILE_KEYS
    if unknown:
        raise ValueError(f"{DATASETS[name]} benchmark: unknown keys {sorted(unknown)}")
    return {"name": name, **prof}


def experiment_dataset(overrides) -> str | None:
    """The `dataset:` named by the last override YAML that has one (experiments set it)."""
    name = None
    for p in overrides or ():
        d = yaml.safe_load(open(p, encoding="utf-8")) or {}
        if isinstance(d.get("dataset"), str):
            name = d["dataset"]
    return name


def resolve_dataset(config_path, overrides=(), cli: str | None = None) -> str:
    """Dataset of a run: --dataset, else the experiment's `dataset:`, else
    benchmark.default_dataset of the base config (else UAV-VisLoc)."""
    name = cli or experiment_dataset(overrides)
    if name is None:
        base = yaml.safe_load(open(config_path, encoding="utf-8"))
        name = (base.get("benchmark") or {}).get("default_dataset") or BUILTIN
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}; datasets: {', '.join(DATASETS)}")
    return name


def apply_dataset(cfg: dict, name: str | None) -> dict:
    """cfg for a dataset: UAV-VisLoc (or None) -> cfg itself (no profile); otherwise a copy
    with the profile's config_overrides merged and the profile under cfg["dataset"]."""
    if name in (None, BUILTIN):
        return cfg
    prof = load_profile(name)
    out = deep_merge(cfg, prof.get("config_overrides") or {})
    out["dataset"] = {k: v for k, v in prof.items() if k != "config_overrides"}
    return out


def profile(cfg: dict) -> dict | None:
    """The applied profile, or None for UAV-VisLoc."""
    return cfg.get("dataset")


def dataset_name(cfg: dict) -> str:
    p = profile(cfg)
    return p["name"] if p else BUILTIN


def meta_path(cfg: dict) -> Path:
    p = profile(cfg)
    return Path(p["meta"]) if p else Path(cfg["paths"]["processed"]) / "uav_visloc_meta.parquet"


def priors_path(cfg: dict) -> Path:
    p = profile(cfg)
    return Path(p["priors"]) if p else Path(cfg["paths"]["processed"]) / "priors_uav_visloc.parquet"


def load_meta(cfg: dict) -> pd.DataFrame:
    return pd.read_parquet(meta_path(cfg))


def load_priors(cfg: dict) -> pd.DataFrame:
    return pd.read_parquet(priors_path(cfg))


def cameras_path(cfg: dict) -> str:
    p = profile(cfg)
    return p["cameras"] if p else cfg["uav_visloc"]["cameras"]


def image_path(cfg: dict, row) -> Path:
    """Photo of a meta row: UAV-VisLoc <paths.uav_visloc>/<site>/drone/<filename>; a profile
    <image_root>/<row[image_path_column]>."""
    p = profile(cfg)
    if p:
        return Path(p["image_root"]) / row[p["image_path_column"]]
    from geoloc.io.uav_visloc import drone_image_path
    return drone_image_path(cfg["paths"]["uav_visloc"], row["site"], row["filename"])


def fine_image_path(cfg: dict, row) -> Path:
    """The photo the fine stage (step 4) reads: image_path, unless verify.frame_method names another 8-bit preparation of
    the same frames (percentile | clahe: geoloc.io.ideaforge.image_folder, e.g. images_clahe/), then the same file name in
    that folder. Coarse (and CropTTA) keep reading image_path, so the query cells of steps 2-3 do not change.
    verify.frame_method null / absent: image_path, the behaviour before the option existed."""
    method = (cfg.get("verify") or {}).get("frame_method")
    p = profile(cfg)
    if not method or not p:
        return image_path(cfg, row)
    folder = "images" if method == "percentile" else f"images_{method}"
    return Path(p["image_root"]) / folder / Path(str(row[p["image_path_column"]])).name


def map_name(cfg: dict, row) -> str:
    """Prepared map / feature store of a meta row: its site (UAV-VisLoc) or the profile's
    map_site (one map for every flight)."""
    p = profile(cfg)
    return str(p["map_site"]) if p else str(row["site"])


def map_names(cfg: dict, df: pd.DataFrame) -> pd.Series:
    """map_name of every row of df (same index)."""
    p = profile(cfg)
    if p:
        return pd.Series(str(p["map_site"]), index=df.index, name="map")
    return df["site"].astype(str).rename("map")


def sets(cfg: dict) -> dict:
    """Benchmark set definitions: benchmark.sets (UAV-VisLoc) or the profile's sets."""
    p = profile(cfg)
    return p["sets"] if p else cfg["benchmark"]["sets"]


def extra_flags(cfg: dict) -> list:
    """Flags excluded on top of eval.exclude_flags."""
    p = profile(cfg)
    return list(p.get("extra_flags") or []) if p else []


def priors_options(cfg: dict) -> dict:
    """make_priors keyword options (centre, seeding); {} = its defaults (UAV-VisLoc)."""
    p = profile(cfg)
    opts = dict(p.get("priors_options") or {}) if p else {}
    if "centre" in opts:
        opts["centre"] = tuple(opts["centre"])
    return opts


def default_set(cfg: dict) -> str:
    """--set default: the profile's default_set, or benchmark.default_set (UAV-VisLoc)."""
    p = profile(cfg)
    name = p.get("default_set") if p else cfg["benchmark"].get("default_set", "quick")
    if not name:
        raise ValueError(f"dataset {p['name']} has no default_set: pass --set")
    return name


def baseline_exp(cfg: dict) -> str | None:
    """Experiment runs are compared with automatically (None: no comparison)."""
    p = profile(cfg)
    return p.get("baseline_exp") if p else cfg["benchmark"].get("baseline_exp")


def breakdown_columns(cfg: dict) -> list:
    """Meta columns the benchmark also breaks results down by (carried into the per-image
    table): the profile's breakdown_columns; UAV-VisLoc: none beyond the built-in groups."""
    p = profile(cfg)
    return list(p.get("breakdown_columns") or []) if p else []


def block_column(cfg: dict) -> str:
    """Meta column whose groups are resampled together in paired bootstraps (frames of one
    flight are correlated): the profile's block_column (Thermal-UAV: sub_flight), else site."""
    p = profile(cfg)
    return (p.get("block_column") if p else None) or "site"


def reference_hash(cfg: dict):
    """Reference data_hash runs are compared with (None until pinned)."""
    p = profile(cfg)
    return p.get("data_hash") if p else cfg["benchmark"].get("data_hash")


def owner_of_set(cfg: dict, set_name: str) -> str | None:
    """Dataset whose sets include set_name (UAV-VisLoc: benchmark.sets and set_aliases)."""
    b = cfg["benchmark"]
    if set_name in b["sets"] or set_name in (b.get("set_aliases") or {}):
        return BUILTIN
    for name, path in DATASETS.items():
        if path is not None and set_name in (load_profile(name).get("sets") or {}):
            return name
    return None
