"""Helpers of the standard benchmark (scripts/benchmark.py, docs/BENCHMARK.md).

    cfg = load_config("configs/default.yaml", ["configs/experiments/x.yaml"])   # deep-merged
    rows = select_set(meta, cfg, "quick")          # the fixed image set of a benchmark
    with GpuMonitor() as gm: ...;  gm.stats()      # GPU utilisation / memory while running
    latency_stats(df, ["coarse_s"], warmup=5)      # median / p90 / mean, warm-up excluded
    environment()                                  # git commit, GPU, torch, ...
    append_results("benchmarks/results_full.csv", row)  # one row per benchmark run

Nothing here imports the pipeline, so evaluation code cannot leak into it.
"""

import copy
import csv
import hashlib
import json
import platform
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from geoloc.provenance import git_dirty, git_head


def deep_merge(base: dict, override: dict) -> dict:
    """A copy of base with override applied recursively (dicts merged, everything else replaced)."""
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) \
            else copy.deepcopy(v)
    return out


LABEL_KEYS = ("change", "baseline_exp")   # labels of the readable table / the comparison
RUN_KEYS = ("stages", "modules")          # how the experiment is run (scripts/benchmark.py --from reuses them)
META_KEYS = LABEL_KEYS + RUN_KEYS         # labels in an experiment YAML (benchmarks/experiments.py), not config


def load_config(path, overrides=(), dataset=None) -> dict:
    """The base config, then the dataset profile's config_overrides (geoloc.eval.datasets),
    then each override YAML merged on top, in order. dataset None: the one an override names
    (`dataset:`, e.g. an experiment), else no profile (UAV-VisLoc); tools that pick the default
    dataset resolve it first (geoloc.eval.datasets.resolve_dataset). An override's `dataset:`
    selects the profile and is not merged as a config key; the labels `change:` and `baseline_exp:`
    (META_KEYS) are not either, so they never reach a config hash."""
    from geoloc.eval.datasets import apply_dataset, experiment_dataset

    cfg = apply_dataset(yaml.safe_load(open(path, encoding="utf-8")),
                        dataset if dataset is not None else experiment_dataset(overrides))
    for p in overrides:
        o = yaml.safe_load(open(p, encoding="utf-8")) or {}
        cfg = deep_merge(cfg, {k: v for k, v in o.items()
                               if k not in META_KEYS and not (k == "dataset" and isinstance(v, str))})
    return cfg


def config_hash(obj) -> str:
    """Short stable hash of any JSON-able config fragment (cache keys, results rows)."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:12]


META_HASH_COLS = {"filename": None, "site": None, "split": None, "flags": None,
                  "camera_id": None, "lat": 7, "lon": 7, "agl": 2, "phi1": 3, "texture_tag": None}
PRIOR_HASH_COLS = {"name": None, "prior_lat": 7, "prior_lon": 7}


def data_hash(meta: pd.DataFrame, priors: pd.DataFrame) -> str:
    """Content hash of the metadata table and the priors (sorted rows, rounded values), so two
    machines with the same data agree regardless of parquet / pandas versions."""
    def canon(df, cols, key):
        d = df[list(cols)].sort_values(key).reset_index(drop=True)
        for c, nd in cols.items():
            d[c] = d[c].round(nd).map(lambda v, nd=nd: f"{v:.{nd}f}") if nd is not None \
                else d[c].astype(str)
        return d.to_csv(index=False, lineterminator="\n")
    h = hashlib.sha256()
    h.update(canon(meta, META_HASH_COLS, "filename").encode())
    h.update(canon(priors, PRIOR_HASH_COLS, "name").encode())
    return h.hexdigest()[:16]


def select_set(meta: pd.DataFrame, cfg: dict, set_name: str, set_def: dict | None = None,
               extra_flags=()) -> pd.DataFrame:
    """Rows of a benchmark set (config benchmark.sets, or set_def, e.g. a dataset profile's set):
    split minus eval.exclude_flags and extra_flags, every N-th frame per site in filename order,
    then (optional `limit`) that many spread evenly. Same rule as scripts/run_coarse.py, so
    `full` = dev_every3. Flags are read as meta["flags"] (meta.flags is pandas' DataFrame.flags)."""
    s = set_def if set_def is not None else cfg["benchmark"]["sets"][set_name]
    rows = meta[meta["split"] == s["split"]]
    for f in [*cfg["eval"]["exclude_flags"], *extra_flags]:
        rows = rows[~rows["flags"].str.split("|").apply(lambda fl, f=f: f in fl)]
    if s.get("sites"):
        rows = rows[rows.site.isin(s["sites"])]
    rows = pd.concat([g.sort_values("filename").iloc[::int(s["every"])]
                      for _, g in rows.groupby("site", sort=True)])
    if s.get("limit") and s["limit"] < len(rows):
        rows = rows.iloc[np.unique(np.linspace(0, len(rows) - 1, s["limit"]).round().astype(int))]
    return rows.reset_index(drop=True)


class GpuMonitor:
    """Samples `nvidia-smi` (utilisation %, memory used MiB) in the background.

    Device-wide numbers: they include other processes, which is why the benchmark records the
    idle baseline before it starts. stats() is empty if nvidia-smi is unavailable."""

    def __init__(self, interval_ms: int = 200):
        self.interval_ms = interval_ms
        self.samples: list[tuple[float, float]] = []
        self._proc = None
        self._thread = None

    def __enter__(self):
        try:
            self._proc = subprocess.Popen(
                ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                 "--format=csv,noheader,nounits", f"-lms={self.interval_ms}"],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        except (FileNotFoundError, OSError):
            return self
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()
        return self

    def _read(self):
        for line in self._proc.stdout:
            s = parse_smi_line(line)
            if s is not None:
                self.samples.append(s)

    def __exit__(self, *exc):
        if self._proc is not None:
            self._proc.terminate()
            self._proc.wait(timeout=5)
        if self._thread is not None:
            self._thread.join(timeout=5)
        return False

    def stats(self) -> dict:
        if not self.samples:
            return {}
        a = np.array(self.samples, float)
        return {"gpu_util_mean_pct": float(a[:, 0].mean()),
                "gpu_util_p90_pct": float(np.percentile(a[:, 0], 90)),
                "gpu_mem_peak_mib": float(a[:, 1].max()), "gpu_samples": len(a)}


def parse_smi_line(line: str):
    """'45, 2345' -> (45.0, 2345.0); None for anything else (e.g. '[N/A], 100')."""
    try:
        u, m = (float(x) for x in line.strip().split(","))
        return u, m
    except ValueError:
        return None


def idle_gpu(seconds: float = 2.0, interval_ms: int = 200) -> dict:
    """GPU utilisation / memory before the run: a busy GPU makes latency numbers worse."""
    with GpuMonitor(interval_ms) as gm:
        time.sleep(seconds)
    s = gm.stats()
    return {"idle_gpu_util_pct": s.get("gpu_util_mean_pct", np.nan),
            "idle_gpu_mem_mib": s.get("gpu_mem_peak_mib", np.nan)}


def latency_stats(df: pd.DataFrame, cols, warmup: int = 0) -> dict:
    """{col: {median, p90, mean, n}} over rows after the first `warmup` (model load, autotune)."""
    d = df.iloc[warmup:] if len(df) > warmup else df
    out = {}
    for c in cols:
        if c in d:
            v = pd.to_numeric(d[c], errors="coerce").dropna()
            out[c] = {"median": float(v.median()) if len(v) else np.nan,
                      "p90": float(v.quantile(0.9)) if len(v) else np.nan,
                      "mean": float(v.mean()) if len(v) else np.nan, "n": int(len(v))}
    return out


def _git(*args) -> str:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return ""


def environment() -> dict:
    """Where and on what a benchmark ran (goes into metrics.json and the results row)."""
    env = {"git_commit": git_head() or "",
           "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
           "git_dirty": bool(git_dirty()),                 # notebooks ignored (geoloc.provenance)
           "python": sys.version.split()[0], "platform": platform.platform()}
    try:
        import torch
        env["torch"] = torch.__version__
        env["cuda"] = torch.version.cuda
        env["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except ImportError:
        env["torch"] = None
    return env


def append_results(path, row: dict) -> None:
    """Append one row to the results CSV, widening the header if the row has new columns."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    old = pd.read_csv(path, dtype=str) if path.exists() and path.stat().st_size else pd.DataFrame()
    new = pd.concat([old, pd.DataFrame([{k: row[k] for k in row}]).astype(str)], ignore_index=True)
    new.to_csv(path, index=False, quoting=csv.QUOTE_MINIMAL)
