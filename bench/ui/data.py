"""Loading for the app: rows, run bundles, dataset profiles, cached (st.cache_data). The numbers the pages show are computed in bench/analysis/.

Sources: rows = results/runs/*.csv; bundles = outputs/runs/<run_id>/ (per_image.parquet, config.yaml, run.log), downloaded from Hugging Face
by bench.sharing.hub when missing; truth positions and frames = the dataset profile (configs/datasets/<name>.yaml). The environment variables
BENCH_UI_RUNS and BENCH_UI_OUT point the app at other folders (the tests' synthetic runs).

Nothing here invents a number: a value that cannot be computed is NaN / None, and the page shows "—" or says why.
"""

import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import yaml

from bench.analysis import causes as C
from bench.analysis.bootstrap import bootstrap_ci
from bench.analysis.timing import with_stage_times
from bench.core import ids, paths, refs
from bench.core import table as TB
from bench.metrics.columns import NAMES

REPO = Path(__file__).resolve().parents[2]
cache = st.cache_data(show_spinner=False, max_entries=64)


def runs_dir() -> Path:
    return Path(os.environ.get("BENCH_UI_RUNS") or paths.runs_dir())


def out_root() -> Path:
    return Path(os.environ.get("BENCH_UI_OUT") or paths.out_root())


# ---------------------------------------------------------------------------------------------------------------- rows

def _stat_sig(paths) -> tuple:
    """(name, mtime_ns, size) of each file that exists: a cache key that changes when a file is added, rewritten or removed."""
    out = []
    for p in paths:
        try:
            st_ = Path(p).stat()
            out.append((str(p), st_.st_mtime_ns, st_.st_size))
        except OSError:
            pass
    return tuple(out)


def rows_signature() -> tuple:
    """Changes whenever a row file appears, is rewritten or disappears (results/runs/*.csv, outputs/runs/<id>/row.csv)."""
    rd, od = runs_dir(), out_root()
    paths = sorted(rd.glob("*.csv")) if rd.is_dir() else []
    paths += sorted(od.glob("*/row.csv")) if od.is_dir() else []
    return _stat_sig(paths)


def load_rows() -> pd.DataFrame:
    """Every committed row plus the uncommitted rows of runs made here (outputs/runs/<id>/row.csv), oldest first.
    Cached on the row files themselves (rows_signature), so a run that finishes while the app is open shows up on the next page load / rerun
    without restarting the app."""
    return _load_rows(rows_signature())


@cache
def _load_rows(signature: tuple) -> pd.DataFrame:
    rows = TB.load_rows(runs_dir())
    local = refs._local_rows(out_root())
    if len(local):
        rows = pd.concat([rows, local[~local.run_id.isin(rows.run_id)]], ignore_index=True)
    rows = rows.sort_values(["date", "run_id"], kind="stable").reset_index(drop=True)
    rows["ref"] = rows.run_id.map(refs.short_ref)
    rows["gate_gives_away"] = rows.score_perfect_rejection - rows.accuracy_score
    return rows


load_rows.clear = _load_rows.clear          # the wrappers keep the st.cache_data API (tests, `D.load_rows.clear()`)


def resolve(ref: str | None, rows: pd.DataFrame) -> dict | None:
    """A reference -> row dict, None when empty or not found (pages show why with resolve_error)."""
    if not ref:
        return None
    try:
        return refs.resolve(str(ref), rows, out_root=out_root())
    except refs.RefError:
        return None


def resolve_error(ref: str, rows: pd.DataFrame) -> str:
    try:
        refs.resolve(str(ref), rows, out_root=out_root())
        return ""
    except refs.Ambiguous as e:
        return f"{e} — use a longer reference"
    except refs.RefError as e:
        return str(e)


# ------------------------------------------------------------------------------------------------------------- bundles

def bundle_dir(run_id: str, files=("per_image.parquet", "config.yaml")) -> Path:
    """outputs/runs/<run_id>/ with `files`, downloaded from Hugging Face when missing (FileNotFoundError naming why)."""
    from bench.sharing import hub
    return hub.download_run(run_id, out_root(), files=files)


def load_run(run_id: str) -> dict:
    """{"df": enriched per-frame table, "cfg": config.yaml, "times": source of the stage times, "log": run.log text or "", "dir": Path}.
    Cached on the bundle's files, so a rewritten bundle is read again."""
    d = out_root() / run_id
    return _load_run(run_id, _stat_sig(d / f for f in ("per_image.parquet", "config.yaml", "run.log", "changes.diff")))


@cache
def _load_run(run_id: str, signature: tuple) -> dict:
    d = bundle_dir(run_id)
    df = pd.read_parquet(d / "per_image.parquet")
    try:
        log = (bundle_dir(run_id, ("run.log",)) / "run.log").read_text(errors="replace")
    except FileNotFoundError:
        log = ""
    df, times = with_stage_times(df, log)
    df = C.enrich(df)
    df["order"] = np.arange(len(df))
    cfg = yaml.safe_load((d / "config.yaml").read_text()) or {}
    diff = (d / "changes.diff").read_text(errors="replace") if (d / "changes.diff").is_file() else ""
    return {"df": df, "cfg": cfg, "times": times, "log": log, "dir": d, "diff": diff}


load_run.clear = _load_run.clear


def try_load_run(run_id: str) -> tuple[dict | None, str]:
    try:
        return load_run(run_id), ""
    except (FileNotFoundError, OSError, ValueError) as e:
        return None, str(e)


# ------------------------------------------------------------------------------------------------------------ datasets

def load_dataset(name: str) -> dict | None:
    """The dataset profile (see _load_dataset), re-read when configs/datasets/<name>.yaml changes."""
    return _load_dataset(name, _stat_sig([REPO / "configs/datasets" / f"{name}.yaml"]))


@cache
def _load_dataset(name: str, signature: tuple) -> dict | None:
    """The dataset profile with absolute paths, the map's EPSG (preprocess/map/manifest.json) when the preprocess is here; None if no profile."""
    from bench.core import experiment as X
    try:
        ds = X.load_dataset(name)
    except Exception:                                                     # noqa: BLE001 - a teammate's dataset that is not on this machine
        return None
    man = Path(ds["preprocess"]) / "map" / "manifest.json"
    ds["map_dir"] = man.parent if man.is_file() else None
    ds["epsg"] = json.loads(man.read_text())["epsg"] if man.is_file() else None
    top = Path(ds["preprocess"]) / "manifest.json"                       # the map patches, in the preprocess's overlap order
    try:
        ds["scenes"] = [(Path(sc["file"]).stem, tuple(float(v) for v in sc["bounds"])) for sc in json.loads(top.read_text()).get("scenes", [])]
    except (OSError, ValueError, KeyError, TypeError):
        ds["scenes"] = []
    return ds


@cache
def metadata_rows(name: str) -> dict:
    """{filename: metadata row (strings)} of the dataset, {} when its metadata is not here."""
    from bench.core import experiment as X
    ds = load_dataset(name)
    if not ds or not Path(ds["metadata"]).is_file():
        return {}
    return {r["filename"]: r for r in X.read_metadata(ds)[1]}


def run_ci(run_id: str) -> tuple[float, float]:
    """95 % interval of a run's accuracy (bench.analysis.bootstrap), NaN when its bundle is not available (not cached then: it may be downloaded later)."""
    sig = _stat_sig([out_root() / run_id / "per_image.parquet"])
    return _run_ci(run_id, sig) if sig else (np.nan, np.nan)


@cache
def _run_ci(run_id: str, signature: tuple) -> tuple[float, float]:
    r, _ = try_load_run(run_id)
    return bootstrap_ci(r["df"].points) if r else (np.nan, np.nan)


run_ci.clear = _run_ci.clear


# --------------------------------------------------------------------------------------------------------- formatting

def fmt(v, f="{:.3f}", none="—") -> str:
    try:
        if v is None or (isinstance(v, float) and not math.isfinite(v)):
            return none
        return f.format(v)
    except (TypeError, ValueError):
        return none


def column_groups() -> dict:
    """The leaderboard's column-group chips -> row columns."""
    return {
        "Key": ["accuracy_score", "delta", "answered_pct", "wrong_answers", "gate_gives_away", "cfog_top10_pct", "median_s"],
        "Score": ["accuracy_score", "delta", "final_score_60", "total_points", "score_if_all_answered", "score_perfect_rejection"],
        "Answers": ["answered_pct", "declined", "points_per_answer", "declined_would_score"],
        "Accuracy": ["within_1sigma_pct", "sigma_1_to_2_pct", "sigma_2_to_4_pct", "sigma_4_to_8_pct", "wrong_answers"],
        "Altitude": ["score_low", "answered_low_pct", "score_mid", "answered_mid_pct", "score_high", "answered_high_pct"],
        "Coarse + CFOG": ["coarse_truth_rank_median", "coarse_top1_pct", "coarse_top10_pct", "coarse_top50_pct", "cfog_top1_pct", "cfog_top10_pct"],
        "Verify": ["verify_truth_inliers_median", "verify_best_wrong_inliers_median", "verify_max_inliers_median", "verify_max_is_truth_pct",
                   "verify_max_rank_median", "verify_candidates_tried_mean", "early_exit_pct"],
        "Gate": ["gate_auc", "declined_would_score", "gate_gives_away", "score_perfect_rejection"],
        "Time": ["median_s", "p90_s", "max_s", "over_30s", "total_s", "peak_gpu_mem_mb"],
        "All 52": [c for c in NAMES if c not in ("run_id", "experiment", "owner")],
    }


def me() -> str:
    return ids.git_owner()


@cache
def exif_times(name: str) -> dict:
    """{filename: EXIF DateTimeOriginal (or DateTime)} of the dataset's images that have one; {} when none does or the images are not here.
    Reads only the file headers."""
    from PIL import Image
    ds = load_dataset(name)
    rows = metadata_rows(name)
    if not ds or not rows:
        return {}
    out = {}
    for f in rows:
        p = Path(ds["dataset"]) / "images" / f
        try:
            with Image.open(p) as im:
                ex = im.getexif()
                v = ex.get_ifd(0x8769).get(36867) or ex.get(306)
        except Exception:                                                 # noqa: BLE001 - a missing or unreadable image has no time
            v = None
        if v:
            out[f] = str(v)
    return out
