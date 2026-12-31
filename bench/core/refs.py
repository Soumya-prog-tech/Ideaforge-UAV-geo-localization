"""Short references to bench runs, for every command and the app (bench ui).

    row = resolve("dd6fc0", rows)          # the 6-hex suffix of a run id (3-6 leading hex characters of it also work)
    row = resolve("final", rows)           # an experiment name: its latest non-smoke run
    row = resolve("final~1", rows)         # the non-smoke run before that one (final~0 = final)
    row = resolve("latest", rows)          # the newest run (smoke runs included) whose owner is `git config user.name`
    row = resolve("#3", rows)              # row 3 of `bench table` (non-draft, non-smoke runs, best accuracy first)
    row = resolve("20261123-1138-soumya_jhunjhunwala-final-dd6fc0", rows)   # a full run id
    short_ref(run_id) -> "dd6fc0"

rows: the committed rows (bench.core.table.load_rows). A run made on this machine whose row is not committed yet is found by its full run id
or its suffix through outputs/runs/<run_id>/row.csv. A reference that fits several runs raises Ambiguous with them; `pick` (the CLI) prints a
numbered list and asks which one.
"""

import re
import sys
from pathlib import Path

import pandas as pd

from bench.core import ids, paths

REPO = Path(__file__).resolve().parents[2]
OUT_ROOT = paths.out_root()          # under the results root (bench/core/paths.py)
HEX_RE = re.compile(r"^[0-9a-f]{3,6}$")
NAME_RE = re.compile(r"^(?P<name>.+?)(?:~(?P<back>\d+))?$")
HELP = "a run: 6-hex suffix (dd6fc0), experiment name (final; final~1 = the run before), latest, #N (row N of bench table), or a full run id"


class RefError(ValueError):
    pass


class Ambiguous(RefError):
    def __init__(self, ref: str, candidates: list[dict]):
        self.ref, self.candidates = ref, candidates
        super().__init__(f"{ref!r} fits {len(candidates)} runs: " + ", ".join(c["run_id"] for c in candidates))


def short_ref(run_id: str) -> str:
    """The last part of a run id, its 6 hex characters."""
    return str(run_id).rsplit("-", 1)[-1]


def _local_rows(out_root: Path) -> pd.DataFrame:
    """Rows of runs made here (outputs/runs/<id>/row.csv) that are not committed: they resolve by id or suffix only."""
    from bench.core.table import read_rows
    paths = sorted(Path(out_root).glob("*/row.csv")) if Path(out_root).is_dir() else []
    return read_rows(paths) if paths else pd.DataFrame()


def _newest(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(["date", "run_id"], kind="stable")


def table_order(rows: pd.DataFrame) -> pd.DataFrame:
    """The rows in `bench table` order (its default filters): the numbering #N refers to."""
    from bench.core import table
    return table.select(rows)


def resolve(ref: str, rows: pd.DataFrame, user: str | None = None, out_root: Path | None = None) -> dict:
    """One run's row (a dict) for a reference; RefError when nothing fits, Ambiguous when several runs do."""
    ref = str(ref).strip()
    if not ref:
        raise RefError("empty run reference")
    out_root = OUT_ROOT if out_root is None else Path(out_root)
    hit = rows[rows.run_id == ref]
    if len(hit):
        return hit.iloc[-1].to_dict()
    if ids.RUN_ID_RE.match(ref):
        local = _local_rows(out_root)
        hit = local[local.run_id == ref] if len(local) else local
        if len(hit):
            return hit.iloc[-1].to_dict()
        raise RefError(f"run {ref} is neither in results/runs/ nor in {out_root}")
    if ref == "latest":
        me = ids.slug(user or ids.git_owner())
        mine = _newest(rows[rows.owner.map(ids.slug) == me])
        if not len(mine):
            raise RefError(f"'latest': no run of {me} (git config user.name) in results/runs/")
        return mine.iloc[-1].to_dict()
    if ref.startswith("#"):
        try:
            n = int(ref[1:])
        except ValueError:
            raise RefError(f"{ref!r}: #N takes a row number of bench table") from None
        order = table_order(rows)
        if not 1 <= n <= len(order):
            raise RefError(f"{ref}: bench table has {len(order)} row(s)")
        return order.iloc[n - 1].to_dict()
    m = NAME_RE.match(ref)
    name, back = m.group("name"), int(m.group("back") or 0)
    named = rows[(rows.experiment == name) | (rows.experiment.map(ids.slug) == ids.slug(name))]
    if len(named):
        real = _newest(named[named.smoke != "yes"])
        if not len(real):
            raise RefError(f"experiment {name!r} has only smoke runs: use the run's suffix ({', '.join(short_ref(r) for r in named.run_id)})")
        if back >= len(real):
            raise RefError(f"{ref}: experiment {name!r} has {len(real)} non-smoke run(s), so {name}~{len(real) - 1} is the oldest")
        return real.iloc[-1 - back].to_dict()
    if HEX_RE.match(ref):
        local = _local_rows(out_root)
        pool = pd.concat([rows, local[~local.run_id.isin(rows.run_id)]] if len(local) else [rows], ignore_index=True)
        cands = _newest(pool[pool.run_id.map(short_ref).str.startswith(ref)])
        if len(cands) == 1:
            return cands.iloc[0].to_dict()
        if len(cands) > 1:
            raise Ambiguous(ref, [r for _, r in cands.iloc[::-1].iterrows()])
    known = ", ".join(sorted(rows.experiment.unique())) or "none"
    raise RefError(f"{ref!r} is not a run. A run is {HELP[len('a run: '):]}. Experiments: {known}")


def describe(row: dict) -> str:
    """One line per run for lists: suffix, experiment, owner, date, smoke / draft flags, score."""
    flags = "".join(f" [{f}]" for f, on in (("smoke", row.get("smoke") == "yes"), ("draft", row.get("uncommitted_changes") == "yes")) if on)
    score = row.get("accuracy_score")
    score = f"{float(score):.4f}" if score == score and score is not None else "—"
    return f"{short_ref(row['run_id'])}  {row['experiment']:<24} {row['owner']:<22} {row['date']}  {row['dataset']}/{row['frames_set']}  {score}{flags}"


def pick(ref: str, rows: pd.DataFrame, ask=input, out=print, **kw) -> dict:
    """resolve(), and on an ambiguous reference a numbered list and a question (the CLI). Without a terminal it raises."""
    try:
        return resolve(ref, rows, **kw)
    except Ambiguous as e:
        out(f"{ref!r} fits {len(e.candidates)} runs:")
        for i, r in enumerate(e.candidates, 1):
            out(f"  {i}. {describe(r)}")
        if ask is input and not sys.stdin.isatty():
            raise RefError(f"{e}; pass a longer reference or the full run id") from None
        answer = ask(f"which one (1-{len(e.candidates)})? ").strip()
        if not answer.isdigit() or not 1 <= int(answer) <= len(e.candidates):
            raise RefError(f"no run chosen for {ref!r}") from None
        return e.candidates[int(answer) - 1]


def completions(prefix: str = "", runs_dir: Path | None = None, exp_dir: Path | None = None) -> list[str]:
    """Words for shell tab completion: experiment names (from the row files and experiments/*.yaml), 'latest' and run suffixes. Cheap:
    no pandas, only the CSV files' second line."""
    import csv
    runs_dir = paths.runs_dir() if runs_dir is None else Path(runs_dir)
    exp_dir = REPO / "experiments" if exp_dir is None else Path(exp_dir)
    words = {"latest"}
    for p in runs_dir.glob("*.csv"):
        try:
            with open(p, newline="", encoding="utf-8") as f:
                head, row = list(csv.reader(f))[:2]
            words.add(row[head.index("experiment")])
            words.add(short_ref(row[0]))
        except (ValueError, OSError):
            continue
    words |= {p.stem for p in exp_dir.glob("*.yaml")}
    return sorted(w for w in words if w.startswith(prefix))
