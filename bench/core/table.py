"""Listing runs: the committed rows (results/runs/*.csv) as a table, results/all.csv, and `bench table` in the terminal (the rows sorted by
accuracy_score; drafts, i.e. uncommitted_changes=yes, and smoke runs are hidden unless --all). `bench table --open` opens the app's leaderboard.

    rows = load_rows()                                                   # DataFrame, one row per committed run, numbers parsed, oldest first
    select(rows, dataset=None, frames=None, owner=None, show_all=False)  # the rows to show, best first (#N of a run reference counts these)
    text(rows, ...)                                                      # the terminal table
    build()                                                              # results/all.csv
"""

import csv
from pathlib import Path

import pandas as pd

from bench.core import paths
from bench.metrics.columns import KINDS, NAMES

REPO = Path(__file__).resolve().parents[2]
RUNS = paths.runs_dir()              # under the results root (bench/core/paths.py: the main worktree by default)
ALL = paths.all_csv()
NUMERIC = [c for c in NAMES if KINDS[c] in ("int", "pct", "frac", "num", "pos", "rank")]


def read_rows(paths) -> pd.DataFrame:
    """The one-row CSV files `paths` as a table, numbers parsed (a malformed file is skipped: bench table / the CI name it), oldest first."""
    recs = []
    for p in paths:
        with open(p, newline="", encoding="utf-8") as f:
            lines = list(csv.reader(f))
        if len(lines) == 2 and lines[0] == NAMES and len(lines[1]) == len(NAMES):
            recs.append(dict(zip(NAMES, lines[1])))
    df = pd.DataFrame(recs, columns=NAMES)
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c], errors="coerce")             # an empty cell becomes NaN
    return df.sort_values(["date", "run_id"], kind="stable").reset_index(drop=True)


def load_rows(runs_dir: Path = RUNS) -> pd.DataFrame:
    """Every committed row: results/runs/*.csv."""
    return read_rows(sorted(Path(runs_dir).glob("*.csv")))


def build(runs_dir: Path = RUNS, out: Path = ALL) -> tuple[int, list[str]]:
    """Write `out` with the header NAMES and one line per results/runs/*.csv, oldest run first (date, then run_id).
    Returns (rows written, problems): a file that is not one row of the 52 columns is skipped and named."""
    rows, problems = [], []
    for p in sorted(Path(runs_dir).glob("*.csv")):
        with open(p, newline="", encoding="utf-8") as f:
            lines = list(csv.reader(f))
        if not lines or lines[0] != NAMES or len(lines) != 2 or len(lines[1]) != len(NAMES):
            problems.append(f"{p.name}: not one row of the {len(NAMES)} columns of bench/metrics/columns.py (skipped)")
            continue
        rows.append(lines[1])
    rows.sort(key=lambda r: (r[NAMES.index("date")], r[0]))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(NAMES)
        w.writerows(rows)
    return len(rows), problems


FLAGS = ["smoke", "uncommitted_changes"]


def select(rows, dataset=None, frames=None, owner=None, show_all=False):
    """Filter and sort the committed rows (a DataFrame from load_rows). dataset / frames (frames_set) / owner match exactly
    (owner as a slug: 'Soumya Jhunjhunwala' = soumya_jhunjhunwala). Drafts and smoke rows stay out unless show_all. Best accuracy first."""
    from bench.core import ids
    df = rows
    if dataset:
        df = df[df.dataset == dataset]
    if frames:
        df = df[df.frames_set == frames]
    if owner:
        df = df[df.owner.map(ids.slug) == ids.slug(owner)]
    if not show_all:
        df = df[(df.uncommitted_changes != "yes") & (df.smoke != "yes")]
    return df.sort_values(["accuracy_score", "date"], ascending=[False, False], kind="stable").reset_index(drop=True)


def _f(v, fmt):
    return "—" if v != v or v is None else fmt.format(v)


def text(rows, dataset=None, frames=None, owner=None, show_all=False) -> str:
    """The rows best first, one line each: # (the #N of a reference), ref, experiment, owner, date, dataset / frame set, score, answered, wrong,
    within 1 sigma, median s; flags for smoke / draft rows."""
    from bench.core.refs import short_ref
    sel = select(rows, dataset, frames, owner, show_all)
    hidden = len(select(rows, dataset, frames, owner, True)) - len(sel)
    if not len(sel):
        return "no run matches" + (f" ({hidden} draft / smoke run(s) hidden: --all shows them)" if hidden else "")
    head = f"{'#':>3}  {'ref':<6}  {'experiment':<22} {'owner':<20} {'date':<16} {'dataset / frames':<24} {'score':>6} {'answ.':>6} {'wrong':>5} {'≤1σ':>6} {'med s':>6}"
    lines = [head, "-" * len(head)]
    for i, r in enumerate(sel.itertuples(), 1):
        flags = "".join(f" [{f}]" for f, on in (("smoke", r.smoke == "yes"), ("draft", r.uncommitted_changes == "yes")) if on)
        lines.append(f"{i:>3}  {short_ref(r.run_id):<6}  {r.experiment[:22]:<22} {r.owner[:20]:<20} {r.date:<16} {(r.dataset + ' / ' + r.frames_set)[:24]:<24} "
                     f"{_f(r.accuracy_score, '{:.4f}'):>6} {_f(r.answered_pct, '{:.1f}'):>6} {_f(r.wrong_answers, '{:.0f}'):>5} "
                     f"{_f(r.within_1sigma_pct, '{:.1f}'):>6} {_f(r.median_s, '{:.2f}'):>6}{flags}")
    lines.append(f"{len(sel)} run(s), best accuracy first" + (f"; {hidden} draft / smoke run(s) hidden (--all shows them)" if hidden else "")
                 + ". Use #N, the ref or the experiment name in bench ui (bench ui REF, --frame NAME, --vs REF2); bench table --open shows the leaderboard.")
    return "\n".join(lines)
