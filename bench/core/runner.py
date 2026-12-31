"""One bench run: the shipped serve path on a frame set, then the per-frame table and the row.

    out = run(exp, frames="all", smoke=False, confirm_holdout=False)     # -> {"run_id", "dir", "row"}

The path is `code/run serve` itself, in process:
  * start-up: geoloc.serve.server.startup (engines, encoder, matcher, gate, Locator, warm-up), given the resolved config;
  * frames: geoloc.serve.server.serve_loop, fed the metadata rows as CSV text without the *_gtruth columns (what the kit harness
    sends), in metadata.csv order, with the serve deadlines (soft 29 s per frame, hard SIGALRM 29 s: the kit's 30 s limit);
  * each Answer is kept as the loop hands it on (the position of a declined frame too), the RESULT line gives the status.
Outputs: outputs/runs/<run_id>/{config.yaml, per_image.parquet, row.csv, run.log, changes.diff when the tree had uncommitted changes}
and results/runs/<run_id>.csv. Then the bundle goes to Hugging Face (bench/sharing/hub.py); a failed upload leaves the run `unsynced`, never failed.
"""

import copy
import csv
import io
import os
import subprocess
import sys
import threading
import time
from pathlib import Path


from bench.core import check
from bench.sharing import hub
from bench.core import experiment as X
from bench.metrics import frames as F
from bench.core import ids, paths
from bench.metrics import row as R
from geoloc.eval.benchmark import config_hash

REPO = ids.REPO
OUT_ROOT = paths.out_root()          # the results root (bench/core/paths.py): the main worktree unless BENCH_RESULTS_ROOT / bench.results_root
RESULTS_ROOT = paths.runs_dir()
SMOKE_FRAMES = 20


class Log:
    """Timestamped lines to run.log and stderr."""

    def __init__(self, path: Path):
        self.f = open(path, "a", encoding="utf-8")

    def __call__(self, msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        self.f.write(line + "\n")
        self.f.flush()
        sys.stderr.write(line + "\n")
        sys.stderr.flush()


class GpuPeak:
    """Peak GPU memory of this process (nvidia-smi, every 0.5 s; TensorRT memory included). Falls back to torch's peak reserved."""

    def __init__(self):
        self.peak, self._stop = 0.0, threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True)

    def _sample(self) -> float:
        try:
            out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=5).stdout
        except (OSError, subprocess.SubprocessError):
            return 0.0
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 2 and parts[0] == str(os.getpid()) and parts[1].isdigit():
                return float(parts[1])
        return 0.0

    def _loop(self):
        while not self._stop.wait(0.5):
            self.peak = max(self.peak, self._sample())

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join(timeout=5)
        try:
            import torch
            if torch.cuda.is_available():
                self.peak = max(self.peak, torch.cuda.max_memory_reserved() / 2**20)
        except Exception:                                   # noqa: BLE001 - informational only
            pass


def gpu_name() -> str:
    try:
        import torch
        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except Exception:                                       # noqa: BLE001
        return "unknown"


def serve_frames(cfg: dict, ds: dict, header: list[str], rows: list[dict], log) -> tuple[dict, dict]:
    """Start the serve path once and run every row through its loop. Returns (records, results): records[filename] = {"ans", "seconds",
    "error"}, results[filename] = (status, lat, lon, confidence) from the RESULT line."""
    from geoloc.serve import server
    paths = server.Paths(root=REPO)
    paths.models, paths.preprocess, paths.dataset = str(ds["models"]), str(ds["preprocess"]), str(ds["dataset"])
    answer = server.startup(paths, log, cfg=cfg)                 # raises if something is missing: no row is written then
    records: dict = {}

    def recorded(row, deadline):
        rec = {"error": ""}
        records[row["filename"]] = rec
        t0 = time.monotonic()
        try:
            rec["ans"] = answer(row, deadline)
            return rec["ans"]
        except BaseException as e:                                 # the loop answers no_match (as in serve); kept for the table
            rec["error"] = f"{type(e).__name__}: {e}"
            raise
        finally:
            rec["seconds"] = time.monotonic() - t0

    send = [c for c in header if not c.endswith("_gtruth")]       # the kit harness never sends the ground truth
    stdin = io.StringIO()
    w = csv.writer(stdin, lineterminator="\n")
    w.writerow(send)
    for r in rows:
        w.writerow([r[c] for c in send])
    stdin.seek(0)
    proto = io.StringIO()
    soft_s, hard_s = server.deadlines_from_env(log=log)
    server.serve_loop(stdin, proto, recorded, log, soft_s=soft_s, hard_s=hard_s)
    results = {}
    for line in proto.getvalue().splitlines():
        p = line.split(",")
        if p[0] == "RESULT" and len(p) >= 6:
            results[p[1]] = (p[2], *(float(x) if x else float("nan") for x in p[3:6]))
    return records, results


def run(exp_path, frames: str | None = None, smoke: bool = False, confirm_holdout: bool = False) -> dict:
    errors, _ = check.preflight(exp_path, frames, confirm_holdout)               # the same checks as `bench run --check`, before any long work
    if errors:
        raise X.ExperimentError("pre-flight failed:\n  " + "\n  ".join(errors))
    exp = X.load_experiment(exp_path)
    ds = X.load_dataset(exp["dataset"])
    frames = frames or exp["frames"]
    header, rows = X.select_frames(ds, frames, confirm_holdout)
    if smoke:
        rows = rows[:SMOKE_FRAMES]
    cfg, applied = X.resolve_config(exp)
    owner = ids.git_owner()
    t_start = time.time()
    run_id = ids.make_run_id(owner, exp["name"], when=t_start)
    out = OUT_ROOT / run_id
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.yaml").write_text(X.config_text(cfg))
    dirty = ids.uncommitted_changes()
    if dirty:
        (out / "changes.diff").write_text(ids.git_diff())
    log = Log(out / "run.log")
    log(f"bench run {run_id}: experiment {exp['name']} ({exp_path}), dataset {ds['name']}, frames {frames} ({len(rows)}{', smoke' if smoke else ''})")
    log(f"changes on configs/serve/r3.yaml: {applied or 'none'}; config hash {config_hash(cfg)}")
    log(f"python {sys.executable} ({sys.version.split()[0]}); models {ds['models']}; preprocess {ds['preprocess']}")
    prov = {"run_id": run_id, "experiment": exp["name"], "owner": owner, "date": time.strftime("%Y-%m-%dT%H:%M", time.localtime(t_start)),
            "git_commit": ids.git_commit(), "uncommitted_changes": "yes" if dirty else "no",
            "config_hash": config_hash(cfg), "dataset": ds["name"], "frames_set": frames, "frames": len(rows), "gpu": gpu_name(),
            "smoke": "yes" if smoke else "no"}
    with GpuPeak() as gpu:
        records, results = serve_frames(copy.deepcopy(cfg), ds, header, rows, log)
    df = F.frame_table(rows, records, results, float(ds["truth_candidate_sigma"]))
    df.to_parquet(out / "per_image.parquet", index=False)
    eng = {"encoder": (cfg.get("features") or {}).get("engine", "torch"), "XoFTR": (cfg.get("verify") or {}).get("engine", "torch")}
    if any(v != "torch" for v in eng.values()):                     # every TensorRT -> PyTorch fallback of the run, by stage and reason
        for line in F.fallback_summary(df, (out / "run.log").read_text(errors="replace"), ", ".join(f"{k} {v}" for k, v in eng.items())):
            log(line)
    if (~df.cfog_order_ok).any():
        log(f"WARNING: the recomputed CFOG order differs from the peaks verify got on {int((~df.cfog_order_ok).sum())} frames")
    row = R.build_row(prov, df, ds["altitude_bands_m"], round(gpu.peak))
    R.write_row(row, out / "row.csv")
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    R.write_row(row, RESULTS_ROOT / f"{run_id}.csv")
    log(f"accuracy {row['accuracy_score']} (final {row['final_score_60']}), answered {row['answered_pct']} %, wrong {row['wrong_answers']}, "
        f"within 1 sigma {row['within_1sigma_pct']} %, median {row['median_s']} s, max {row['max_s']} s")
    log(f"wrote {paths.shown(out)} and {paths.shown(RESULTS_ROOT / f'{run_id}.csv')}")
    hub.mark_unsynced(out, "not uploaded yet")                      # removed by a successful upload; a crash in between leaves it for `bench sync`
    ok, msg = hub.upload_in_subprocess(run_id)
    log(f"bundle: {msg}" if ok else f"WARNING: the bundle was not uploaded ({msg}); the run stays unsynced: `bench sync` uploads it")
    return {"run_id": run_id, "dir": out, "row": row, "synced": ok}

