"""The checks GitHub Actions runs on a pull request (.github/workflows/bench-check.yml): no GPU, no models, no Hugging Face token.

    python -m bench.sharing.ci_check [--repo .]        # exit 1 and one line per problem

  * every results/runs/*.csv is one row with the 52 columns of bench/metrics/columns.py in order, valid values, a name that is its run_id, and a
    run_id that agrees with its experiment and owner columns;
  * its git_commit exists in the repository (the workflow checks out with fetch-depth: 0);
  * experiment names are unique (compared as slugs, the form run_ids use);
  * every experiments/*.yaml has at least one non-smoke row, unless its name is listed in experiments/planned.txt (written, not run yet);
    a listed experiment that has a row, or a listed name with no experiment file, is an error, so the list stays current;
  * no tracked file contains a name retired by a rename (bench/sharing/old_names.py, docs/RENAMES.md).
Needs only the standard library: experiment files are read with PyYAML when it is installed (the workflow installs it), else their top-level
`name:` line is read directly, so the check also runs on a bare python3.
"""

import argparse
import csv
import math
import re
import subprocess
import sys
import time
from pathlib import Path

from bench.core import ids
from bench.sharing import old_names
from bench.metrics.columns import KINDS, NAMES, OPTIONAL


NAME_RE = re.compile(r"""^name:[ \t]*(?P<q>["']?)(?P<name>[^"'#\n]*?)(?P=q)[ \t]*(?:#.*)?$""", re.M)


def experiment_name(text: str) -> str:
    """The `name` of an experiment file: with PyYAML when it is installed, else the top-level `name:` line. KeyError when there is none,
    ValueError when the file is not YAML."""
    try:
        import yaml
    except ImportError:
        m = NAME_RE.search(text)
        if not m or not m.group("name").strip():
            raise KeyError("name") from None
        return m.group("name").strip()
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise ValueError(str(e)) from None
    if not isinstance(data, dict) or "name" not in data:
        raise KeyError("name")
    return str(data["name"])


PLANNED = "experiments/planned.txt"


def planned(repo: Path) -> dict:
    """{name: line number} of experiments/planned.txt: one experiment name per line (the first word), `#` starts a comment."""
    p = repo / PLANNED
    if not p.is_file():
        return {}
    out = {}
    for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        word = line.split("#", 1)[0].strip().split()
        if word:
            out[word[0]] = i
    return out


def _num(v: str):
    try:
        x = float(v)
    except ValueError:
        return None
    return x if math.isfinite(x) else None


def check_cell(col: str, v: str) -> str | None:
    """Why the value is not valid for the column, or None."""
    kind = KINDS[col]
    if v == "":
        return None if col in OPTIONAL else "empty"
    if kind == "text":
        return None
    if kind == "yes_no":
        return None if v in ("yes", "no") else f"{v!r} is not yes / no"
    if kind.startswith("set:"):
        return None if v in kind[4:].split("|") else f"{v!r} is not one of {kind[4:]}"
    x = _num(v)
    if x is None:
        return f"{v!r} is not a number"
    if kind == "int":
        return None if x >= 0 and x == int(x) else f"{v} is not a whole number >= 0"
    lo, hi = {"pct": (0, 100), "frac": (0, 1), "pos": (0, math.inf), "rank": (1, math.inf), "num": (-math.inf, math.inf)}[kind]
    return None if lo <= x <= hi else f"{v} is outside {lo}..{hi}"


def commit_exists(repo: Path, commit: str) -> bool:
    if not re.fullmatch(r"[0-9a-f]{7,40}", commit):
        return False
    return subprocess.run(["git", "cat-file", "-e", f"{commit}^{{commit}}"], cwd=repo, capture_output=True).returncode == 0


def check_row_file(path: Path, repo: Path) -> list[str]:
    """Problems of one results/runs/<run_id>.csv (empty list = fine)."""
    name = path.name
    try:
        with open(path, newline="", encoding="utf-8") as f:
            lines = list(csv.reader(f))
    except (OSError, UnicodeDecodeError, csv.Error) as e:
        return [f"{name}: cannot be read ({e})"]
    if not lines or lines[0] != NAMES:
        have = lines[0] if lines else []
        return [f"{name}: the header is not the {len(NAMES)} columns of bench/metrics/columns.py in order "
                f"(missing {[c for c in NAMES if c not in have]}, unexpected {[c for c in have if c not in NAMES]}"
                f"{', wrong order' if sorted(have) == sorted(NAMES) else ''})"]
    if len(lines) != 2 or len(lines[1]) != len(NAMES):
        return [f"{name}: must hold exactly one row of {len(NAMES)} cells (has {len(lines) - 1} rows, "
                f"{[len(r) for r in lines[1:]]} cells)"]
    row = dict(zip(NAMES, lines[1]))
    errs = [f"{name}: {c}: {why}" for c in NAMES if (why := check_cell(c, row[c]))]
    rid = row["run_id"]
    if rid != path.stem or not ids.RUN_ID_RE.match(rid):
        errs.append(f"{name}: run_id {rid!r} must be the file name and look like <YYYYMMDD-HHMM>-<owner>-<experiment>-<6 hex>")
    else:
        stamp, rest = rid[:13], rid[14:]
        if not rest.startswith(ids.slug(row["owner"]) + "-") or not rest[:-7].endswith("-" + ids.slug(row["experiment"])):
            errs.append(f"{name}: run_id does not agree with the owner and experiment columns")
        try:
            time.strptime(row["date"], "%Y-%m-%dT%H:%M")
            if row["date"].replace("-", "").replace("T", "-").replace(":", "") != stamp:
                errs.append(f"{name}: date {row['date']} does not match the run_id stamp {stamp}")
        except ValueError:
            errs.append(f"{name}: date {row['date']!r} is not YYYY-MM-DDTHH:MM")
    acc, fin = _num(row["accuracy_score"]), _num(row["final_score_60"])
    if acc is not None and fin is not None and abs(60 * acc - fin) > 0.01:
        errs.append(f"{name}: final_score_60 {row['final_score_60']} is not 60 x accuracy_score {row['accuracy_score']}")
    if not commit_exists(repo, row["git_commit"]):
        errs.append(f"{name}: git_commit {row['git_commit']!r} does not exist in this repository (was it pushed? fetch-depth: 0)")
    return errs


def check_all(repo: Path) -> list[str]:
    """Every problem of the repository's results and experiment files."""
    errs: list[str] = []
    rows = sorted((repo / "results/runs").glob("*.csv"))
    seen: dict[str, list[tuple[str, str]]] = {}                    # experiment name -> [(smoke, file)]
    for p in rows:
        errs += check_row_file(p, repo)
        try:
            with open(p, newline="", encoding="utf-8") as f:
                r = next(csv.DictReader(f))
            seen.setdefault(r["experiment"], []).append((r["smoke"], p.name))
        except (StopIteration, KeyError, OSError, UnicodeDecodeError, csv.Error):
            pass                                                   # already reported above
    names: dict[str, str] = {}
    plan = planned(repo)
    for p in sorted((repo / "experiments").glob("*.yaml")):
        try:
            name = experiment_name(p.read_text())
        except (OSError, ValueError, KeyError, TypeError):
            errs.append(f"{p.name}: not an experiment file (needs a `name`)")
            continue
        if ids.slug(name) in names:
            errs.append(f"{p.name}: experiment name {name!r} is already used by {names[ids.slug(name)]}")
            continue
        names[ids.slug(name)] = p.name
        ran = any(smoke == "no" for smoke, _ in seen.get(name, []))
        if name in plan and ran:
            errs.append(f"{PLANNED}:{plan[name]}: {name!r} has a non-smoke row now; remove it from the planned list")
        elif not ran and name not in plan:
            errs.append(f"{p.name}: no non-smoke row in results/runs/ for experiment {name!r} (run it without --smoke and commit its row, "
                        f"or list it in {PLANNED} until it has run)")
    known = {experiment_name_or_none(p) for p in (repo / "experiments").glob("*.yaml")}
    errs += [f"{PLANNED}:{line}: no experiments/*.yaml is named {name!r}" for name, line in plan.items() if name not in known]
    errs += [f"old name (docs/RENAMES.md): {h}" for h in old_names.hits(repo)]
    return errs


def experiment_name_or_none(p: Path):
    try:
        return experiment_name(p.read_text())
    except (OSError, ValueError, KeyError, TypeError):
        return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m bench.sharing.ci_check")
    ap.add_argument("--repo", default=".", help="repository root (default: the current directory)")
    repo = Path(ap.parse_args(argv).repo).resolve()
    errs = check_all(repo)
    for e in errs:
        print(f"ERROR {e}")
    n = len(list((repo / "results/runs").glob("*.csv")))
    print(f"bench.sharing.ci_check: {n} result file(s), {len(list((repo / 'experiments').glob('*.yaml')))} experiment file(s): "
          f"{'FAILED, ' + str(len(errs)) + ' problem(s)' if errs else 'ok'}")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
