# PYTHON_ARGCOMPLETE_OK
"""uv run bench <command>

    run <experiment.yaml> [--frames dev|holdout|all] [--smoke] [--confirm-holdout] [--check] [--python PY]
                  run an experiment on a frame set (--check: only the pre-flight checks, nothing is run)
    config <experiment.yaml> [--out FILE]   the experiment's resolved serve config (r3.yaml + changes), as a run writes it; the
                  preprocess of a dataset must be built with it (its manifest hashes the coarse levels and the verify GSD mode)
    sync [run_id ...]   upload the bundles of unsynced runs (all of them without arguments) to the Hugging Face repo
    table [--dataset D] [--frames F] [--owner O] [--all] [--open]   rows best first in the terminal (--open: the leaderboard); rebuilds results/all.csv
    ui [REF] [--frame NAME] [--vs REF2] [--page leaderboard|trends|run|frame|compare]   the results app in the browser (bench/ui/):
                  no REF: the leaderboard; REF: its run page; REF --frame NAME: that frame's page; REF --vs REF2: the compare page (A = REF)

Runs are named by short references everywhere (bench/core/refs.py): the 6-hex suffix (dd6fc0), an experiment name (its latest non-smoke run;
final~1 = the one before), latest (your newest run), #N (row N of bench table) or the full run id. Tab completion of experiment names:
`eval "$(register-python-argcomplete bench)"` in a shell where the venv is active.

`run` needs the serve environment: the scikit-learn version the shipped gate was fitted with (models/gate.json, 1.7.2) and
TensorRT. The project's .venv is that environment (pyproject.toml pins the team image's stack), so `uv run bench` runs directly. Started
from an interpreter without them, `bench run` re-runs itself under --python, else $BENCH_PYTHON, else .venv/bin/python (with the
repository on PYTHONPATH). The process settings of `code/run serve` (geoloc.serve.determinism.prepare_environment) are applied before numpy or torch load.
The other commands need no serve environment. The app (`bench ui`) runs on localhost only; a running app is reused by the other commands.
"""

import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_PYTHON = REPO / ".venv/bin/python"


def parse(argv):
    ap = argparse.ArgumentParser(prog="bench", description="Benchmark of the shipped serve path (docs/BENCHMARK.md).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run an experiment on a frame set; writes outputs/runs/<run_id>/ and results/runs/<run_id>.csv")
    r.add_argument("experiment", help="experiments/<name>.yaml")
    r.add_argument("--frames", choices=["dev", "holdout", "all"], help="frame set (default: the experiment's frames)")
    r.add_argument("--smoke", action="store_true", help="only the first 20 frames of the set; the row says smoke=yes")
    r.add_argument("--confirm-holdout", action="store_true", help="allow the holdout frames (evaluation only)")
    r.add_argument("--check", action="store_true", help="only check that the run can start (files, models, changes keys, unique name, HF login) and exit")
    r.add_argument("--python", help="interpreter of the serve environment (default: $BENCH_PYTHON, else .venv/bin/python)")
    from bench.core.refs import HELP as REF_HELP
    refs_ = []
    u = sub.add_parser("ui", help="the results app in the browser: leaderboard; REF: its run page; --frame: a frame; --vs: compare")
    refs_.append(u.add_argument("ref", nargs="?", help=REF_HELP))
    u.add_argument("--frame", help="a frame (filename) of the run REF: opens the frame page")
    refs_.append(u.add_argument("--vs", help="a second run: opens the compare page, A = REF, B = this one"))
    u.add_argument("--page", choices=["leaderboard", "trends", "run", "frame", "compare"], help="page to open (default: leaderboard without REF, "
                   "else run, or frame with --frame, or compare with --vs)")
    u.add_argument("--no-browser", action="store_true", help="only start the app (or print the address of the running one)")
    t = sub.add_parser("table", help="rows best first in the terminal (--open: the leaderboard page); rebuilds results/all.csv")
    t.add_argument("--dataset", help="only this dataset")
    t.add_argument("--frames", choices=["dev", "holdout", "all"], help="only this frame set")
    t.add_argument("--owner", help="only this owner's runs")
    t.add_argument("--all", action="store_true", help="also drafts (uncommitted_changes=yes) and smoke runs")
    t.add_argument("--open", action="store_true", help="open the leaderboard page of the app")
    s = sub.add_parser("sync", help="upload the bundles of unsynced runs to the Hugging Face repo")
    s.add_argument("run_ids", nargs="*", help="runs to upload (default: every run marked unsynced)")
    g = sub.add_parser("config", help="write the experiment's resolved serve config (the input of the dataset's preprocess)")
    g.add_argument("experiment", help="experiments/<name>.yaml")
    g.add_argument("--out", help="file to write (default: print it)")
    try:                                                                  # tab completion of run references (optional)
        import argcomplete

        from bench.core.refs import completions
        for act in refs_:
            act.completer = lambda prefix, **_: completions(prefix)
        argcomplete.autocomplete(ap)
    except ImportError:
        pass
    return ap.parse_args(argv)


def gate_sklearn(exp_path) -> str | None:
    """scikit-learn version the experiment's gate was fitted with (models/gate.json of its dataset), None if unknown."""
    import yaml
    try:
        exp = yaml.safe_load(Path(exp_path).read_text())
        ds = yaml.safe_load((REPO / "configs/datasets" / f"{exp['dataset']}.yaml").read_text())
        return str(json.loads((REPO / ds["models"] / "gate.json").read_text())["scikit_learn"])
    except Exception:                                             # noqa: BLE001 - the run itself reports what is missing
        return None


def serve_env_ok(want_sklearn: str | None) -> tuple[bool, str]:
    """(this interpreter can run the serve path, why not)."""
    import importlib.util
    if importlib.util.find_spec("tensorrt") is None:
        return False, "no TensorRT"
    try:
        import sklearn
    except ImportError:
        return False, "no scikit-learn"
    if want_sklearn and sklearn.__version__.split(".")[:2] != want_sklearn.split(".")[:2]:
        return False, f"scikit-learn {sklearn.__version__}, the gate needs {want_sklearn}"
    return True, ""


def reexec(python: str, argv: list[str], why: str) -> None:
    py = Path(python)
    if not py.is_file():
        raise SystemExit(f"bench: this interpreter cannot run the serve path ({why}) and the serve interpreter {py} does not exist; "
                         "pass --python or set BENCH_PYTHON")
    env = dict(os.environ, BENCH_REEXEC="1", PYTHONPATH=os.pathsep.join([str(REPO), *filter(None, [os.environ.get("PYTHONPATH")])]))
    env.pop("VIRTUAL_ENV", None)
    sys.stderr.write(f"bench: {why} here; running in {py}\n")
    sys.stderr.flush()
    os.execve(str(py), [str(py), "-m", "bench", *argv], env)


def cmd_check(a) -> int:
    from bench.core import check
    errors, warnings = check.preflight(a.experiment, a.frames, a.confirm_holdout, hf=True)
    for w in warnings:
        print(f"WARNING {w}")
    for e in errors:
        print(f"ERROR {e}")
    print("bench run --check: " + (f"FAILED, {len(errors)} problem(s)" if errors else "ok, the run can start"))
    return 1 if errors else 0


def _rows():
    from bench.core import table
    return table.load_rows()


def _ref(text: str, rows) -> str:
    """A reference as the app gets it: checked here (an ambiguous one asks which run), then its suffix, or the full id if the suffix is shared."""
    from bench.core import refs
    try:
        row = refs.pick(text, rows)
    except refs.RefError as e:
        raise SystemExit(f"bench: {e}") from None
    short = refs.short_ref(row["run_id"])
    return short if (rows.run_id.map(refs.short_ref) == short).sum() <= 1 else row["run_id"]


def ui_target(ref: str | None, frame: str | None, vs: str | None, page: str | None) -> tuple[str, dict]:
    """(page, query parameters) of `bench ui`, with the references as typed (cmd_ui checks them): no REF -> leaderboard; REF -> run;
    REF --frame -> frame; REF --vs -> compare (a = REF, b = REF2; without --vs the page picks B). --page overrides the page; only the
    parameters that page reads are passed."""
    if (frame or vs) and not ref:
        raise SystemExit(f"bench ui: {'--frame' if frame else '--vs'} needs a run: bench ui REF {'--frame NAME' if frame else '--vs REF2'}")
    if frame and vs:
        raise SystemExit("bench ui: --frame and --vs open different pages; give one")
    page = page or ("compare" if vs else "frame" if frame else "run" if ref else "leaderboard")
    params = {"run": {"run": ref}, "frame": {"run": ref, "frame": frame}, "compare": {"a": ref, "b": vs}}.get(page, {})
    return page, {k: v for k, v in params.items() if v}


def cmd_ui(a) -> int:
    from bench.ui import launch
    page, params = ui_target(a.ref, a.frame, a.vs, a.page)
    rows = _rows()
    params = {k: (v if k == "frame" else _ref(v, rows)) for k, v in params.items()}
    return launch.open_page(page, browser=not a.no_browser, **params)


def cmd_table(a) -> int:
    from bench.core import table
    n, problems = table.build()
    for p in problems:
        print(f"WARNING {p}")
    print(f"{table.ALL.relative_to(REPO)}: {n} run(s)")
    print(table.text(_rows(), a.dataset, a.frames, a.owner, a.all))
    if a.open:
        from bench.ui import launch
        return launch.open_page("leaderboard")
    return 1 if problems else 0


def cmd_sync(run_ids) -> int:
    from bench.sharing import hub
    if run_ids:
        res = {r: hub.upload_run(r) for r in run_ids}
    else:
        res = hub.sync_unsynced()
        if not res:
            print("bench sync: nothing to upload, every run is synced")
    for rid, (ok, msg) in res.items():
        print(f"{'OK  ' if ok else 'FAIL'} {rid}: {msg}")
    return 0 if all(ok for ok, _ in res.values()) else 1


def cmd_config(a) -> int:
    from bench.core import experiment as X
    try:
        cfg, applied = X.resolve_config(X.load_experiment(a.experiment))
    except X.ExperimentError as e:
        raise SystemExit(f"bench: {e}") from None
    text = X.config_text(cfg)
    if not a.out:
        sys.stdout.write(text)
        return 0
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(text)
    print(f"{a.out}: r3.yaml + {len(applied)} change(s)" + "".join(f"\n  {k}: {v!r}" for k, v in applied))
    return 0


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    a = parse(argv)
    if a.cmd == "config":
        return cmd_config(a)
    if a.cmd == "ui":
        return cmd_ui(a)
    if a.cmd == "table":
        return cmd_table(a)
    if a.cmd == "sync":
        return cmd_sync(a.run_ids)
    if a.check:
        return cmd_check(a)
    ok, why = serve_env_ok(gate_sklearn(a.experiment))
    if not ok:
        if os.environ.get("BENCH_REEXEC") == "1":
            raise SystemExit(f"bench: the serve interpreter {sys.executable} cannot run the serve path either ({why})")
        reexec(a.python or os.environ.get("BENCH_PYTHON") or str(DEFAULT_PYTHON), argv, why)
    from geoloc.serve import determinism
    determinism.prepare_environment()                             # before numpy / torch load, as in code/run serve
    os.environ.setdefault("HF_HUB_OFFLINE", "1")                  # the serve path loads models from disk only (the bundle upload runs in its own process)
    from bench.core import runner
    from bench.core.experiment import ExperimentError
    try:
        out = runner.run(a.experiment, frames=a.frames, smoke=a.smoke, confirm_holdout=a.confirm_holdout)
    except ExperimentError as e:
        raise SystemExit(f"bench: {e}") from None
    print(out["dir"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
