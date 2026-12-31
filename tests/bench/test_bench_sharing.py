"""bench/ team sharing: the CI check of results rows, results/all.csv, Hugging Face bundles (fake API), `bench sync`, the pre-flight."""

import csv
import subprocess
from pathlib import Path

import pytest
import yaml

from bench.core import check
from bench.sharing import ci_check
from bench.sharing import hub
from bench.core import table
from bench.metrics.columns import NAMES

REAL_ROW = next(Path("results/runs").glob("*.csv"))


def read_row(path=REAL_ROW) -> dict:
    with open(path, newline="") as f:
        return next(csv.DictReader(f))


def write_row(path: Path, row: dict, header=None) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header or NAMES)
        w.writerow([row.get(c, "") for c in (header or NAMES)])


@pytest.fixture
def repo(tmp_path):
    """A small git repository with results/runs/, experiments/ and one commit."""
    for args in (["init", "-q"], ["config", "user.email", "t@t"], ["config", "user.name", "t"]):
        subprocess.run(["git", *args], cwd=tmp_path, check=True)
    (tmp_path / "results/runs").mkdir(parents=True)
    (tmp_path / "experiments").mkdir()
    (tmp_path / "f").write_text("x")
    subprocess.run(["git", "add", "f"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-qm", "c"], cwd=tmp_path, check=True)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=tmp_path, capture_output=True, text=True).stdout.strip()
    return tmp_path, commit


def good(repo_commit, exp="mine", smoke="no"):
    row = read_row()
    rid = f"20261124-1000-ann_lee-{exp}-abc123"
    row.update(run_id=rid, experiment=exp, owner="Ann Lee", date="2026-11-24T10:00", git_commit=repo_commit, smoke=smoke)
    return rid, row


def put_experiment(root, name, fname=None):
    (root / "experiments" / f"{fname or name}.yaml").write_text(yaml.safe_dump(
        {"name": name, "owner": "Ann", "dataset": "ideaforge_d1", "frames": "dev", "changes": {}}))


def test_the_committed_rows_and_experiments_pass_the_ci_check():
    assert ci_check.check_all(Path(".").resolve()) == []


def test_a_good_row_passes_and_each_kind_of_break_fails(repo):
    root, commit = repo
    rid, row = good(commit)
    put_experiment(root, "mine")
    write_row(root / f"results/runs/{rid}.csv", row)
    assert ci_check.check_all(root) == []
    p = root / f"results/runs/{rid}.csv"
    cases = {
        "a column missing": lambda: write_row(p, row, header=NAMES[:-1]),
        "columns in a different order": lambda: write_row(p, row, header=NAMES[1:2] + NAMES[:1] + NAMES[2:]),
        "a value out of range": lambda: write_row(p, {**row, "answered_pct": "140"}),
        "a non-number": lambda: write_row(p, {**row, "accuracy_score": "high"}),
        "a bad enumeration": lambda: write_row(p, {**row, "frames_set": "everything"}),
        "an empty required cell": lambda: write_row(p, {**row, "owner": ""}),
        "a commit that does not exist": lambda: write_row(p, {**row, "git_commit": "deadbee"}),
        "a run_id that is not the file name": lambda: write_row(p, {**row, "run_id": "20261124-1000-ann_lee-mine-ffffff"}),
        "a score that is not 60 x accuracy": lambda: write_row(p, {**row, "final_score_60": "1.0"}),
    }
    for what, make in cases.items():
        make()
        assert ci_check.check_all(root), f"{what} was not caught"
    write_row(p, row)
    assert ci_check.check_all(root) == []


def test_every_experiment_needs_a_non_smoke_row_and_a_unique_name(repo):
    root, commit = repo
    rid, row = good(commit, smoke="yes")
    write_row(root / f"results/runs/{rid}.csv", row)
    put_experiment(root, "mine")
    errs = ci_check.check_all(root)
    assert len(errs) == 1 and "no non-smoke row" in errs[0]
    rid2, row2 = good(commit)
    row2["run_id"] = rid2 = rid2.replace("abc123", "abc124")
    write_row(root / f"results/runs/{rid2}.csv", row2)
    assert ci_check.check_all(root) == []
    put_experiment(root, "Mine", fname="other")                 # the same slug
    errs = ci_check.check_all(root)
    assert any("already used" in e for e in errs)


def test_table_collects_the_rows_oldest_first_and_names_a_broken_file(repo, tmp_path):
    root, commit = repo
    for stamp, rid_hex in (("20261124-1200", "000002"), ("20261124-0900", "000001")):
        _, row = good(commit)
        row.update(run_id=f"{stamp}-ann_lee-mine-{rid_hex}", date=f"2026-11-24T{stamp[-4:-2]}:{stamp[-2:]}")
        write_row(root / f"results/runs/{row['run_id']}.csv", row)
    (root / "results/runs/broken.csv").write_text("a,b\n1,2\n")
    out = tmp_path / "all.csv"
    n, problems = table.build(root / "results/runs", out)
    lines = out.read_text().splitlines()
    assert n == 2 and len(lines) == 3 and lines[0].split(",") == NAMES
    assert lines[1].startswith("20261124-0900") and lines[2].startswith("20261124-1200")
    assert len(problems) == 1 and "broken.csv" in problems[0]


class FakeApi:
    def __init__(self, fail=False):
        self.fail, self.calls = fail, []

    def upload_folder(self, **kw):
        if self.fail:
            raise ConnectionError("network is off")
        self.calls.append(kw)


def make_run(root: Path, rid="20261124-1000-ann_lee-mine-abc123", diff=False) -> Path:
    d = root / rid
    d.mkdir(parents=True)
    for f in ("config.yaml", "per_image.parquet", "run.log", "row.csv"):
        (d / f).write_text(f)
    if diff:
        (d / "changes.diff").write_text("diff")
    return d


def test_upload_sends_the_bundle_files_to_runs_run_id(tmp_path, monkeypatch):
    monkeypatch.setenv("BENCH_HF_REPO", "team/repo")
    d = make_run(tmp_path, diff=True)
    hub.mark_unsynced(d)
    api = FakeApi()
    ok, msg = hub.upload_run(d.name, tmp_path, api)
    assert ok and "team/repo/runs/" in msg and not hub.is_unsynced(d)
    kw = api.calls[0]
    assert kw["path_in_repo"] == f"runs/{d.name}" and kw["repo_id"] == "team/repo" and kw["repo_type"] == "dataset"
    assert set(kw["allow_patterns"]) == {"config.yaml", "per_image.parquet", "run.log", "changes.diff"}      # not row.csv, not the marker


def test_a_failed_upload_does_not_raise_and_sync_uploads_it_later(tmp_path, monkeypatch):
    monkeypatch.setenv("BENCH_HF_REPO", "team/repo")
    a, b = make_run(tmp_path), make_run(tmp_path, "20261124-1100-ann_lee-mine-abc124")
    hub.mark_unsynced(a)
    ok, msg = hub.upload_run(a.name, tmp_path, FakeApi(fail=True))
    assert not ok and "network is off" in msg and hub.is_unsynced(a) and not hub.is_unsynced(b)
    api = FakeApi()
    res = hub.sync_unsynced(tmp_path, api)
    assert list(res) == [a.name] and res[a.name][0] and not hub.is_unsynced(a) and len(api.calls) == 1
    assert hub.sync_unsynced(tmp_path, api) == {}


def test_no_repo_configured_is_a_failed_upload_not_a_crash(tmp_path, monkeypatch):
    monkeypatch.delenv("BENCH_HF_REPO", raising=False)
    monkeypatch.setattr(hub, "CONFIG", tmp_path / "none.yaml")
    d = make_run(tmp_path)
    ok, msg = hub.upload_run(d.name, tmp_path, FakeApi())
    assert not ok and "no Hugging Face repo" in msg


def test_repo_id_comes_from_the_config_and_the_environment_wins(tmp_path, monkeypatch):
    monkeypatch.setattr(hub, "CONFIG", tmp_path / "bench.yaml")
    (tmp_path / "bench.yaml").write_text("bench:\n  hf_repo: a/b\n")
    monkeypatch.delenv("BENCH_HF_REPO", raising=False)
    assert hub.repo_id() == "a/b"
    monkeypatch.setenv("BENCH_HF_REPO", "c/d")
    assert hub.repo_id() == "c/d"


def test_the_shipped_config_names_the_team_repo():
    assert yaml.safe_load(Path("configs/bench.yaml").read_text())["bench"]["hf_repo"] == "MAOW-ir/Experiments"


def test_preflight_names_an_unknown_changes_key_and_a_name_clash(tmp_path):
    exp = {"name": "final", "owner": "x", "dataset": "ideaforge_d1", "frames": "dev", "changes": {"verify.no_such_key": 1}}
    p = tmp_path / "mine.yaml"
    p.write_text(yaml.safe_dump(exp))
    errors, warnings = check.preflight(p)
    assert any("no_such_key" in e for e in errors) and any("already used by final.yaml" in e for e in errors) and warnings == []
    p.write_text(yaml.safe_dump({**exp, "name": "mine_unique", "changes": {}}))
    errors, _ = check.preflight(p)
    assert not [e for e in errors if "no_such_key" in e or "already used" in e]


def test_preflight_rejects_a_file_with_wrong_fields(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("name: x\n")
    errors, _ = check.preflight(p)
    assert len(errors) == 1 and "exactly the fields" in errors[0]


def test_hf_status_is_only_a_warning_without_a_repo(monkeypatch):
    monkeypatch.delenv("BENCH_HF_REPO", raising=False)
    monkeypatch.setattr(hub, "CONFIG", Path("/nonexistent.yaml"))
    assert "no Hugging Face repo" in check.hf_status()[0]


def test_can_write_reads_the_token_scope():
    tok = lambda role, scoped=None: {"auth": {"accessToken": {"role": role, "fineGrained": {"scoped": scoped or []}}}}   # noqa: E731
    assert not check.can_write(tok("read"), "o/r")
    assert check.can_write(tok("write"), "o/r") and check.can_write({}, "o/r")
    ro = tok("fineGrained", [{"entity": {"name": "o"}, "permissions": ["repo.content.read"]},
                             {"entity": {"name": "me"}, "permissions": ["repo.write"]}])
    assert not check.can_write(ro, "o/r")                                     # write on my own namespace does not help on o/r
    assert check.can_write(tok("fineGrained", [{"entity": {"name": "o"}, "permissions": ["repo.content.read", "repo.write"]}]), "o/r")


def test_a_planned_experiment_needs_no_row_until_it_has_one(repo):
    """experiments/planned.txt: a listed experiment passes without a row; once it has a non-smoke row, or when its file is gone, the
    list is reported as out of date."""
    root, commit = repo
    put_experiment(root, "mine")
    errs = ci_check.check_all(root)
    assert len(errs) == 1 and "no non-smoke row" in errs[0] and "planned.txt" in errs[0]
    (root / "experiments/planned.txt").write_text("# comment line\nmine   # waits for the GPU\n")
    assert ci_check.check_all(root) == []
    rid, row = good(commit)
    write_row(root / f"results/runs/{rid}.csv", row)
    errs = ci_check.check_all(root)
    assert len(errs) == 1 and errs[0].startswith("experiments/planned.txt:2:") and "remove it" in errs[0]
    (root / "experiments/planned.txt").write_text("ghost\n")
    errs = ci_check.check_all(root)
    assert len(errs) == 1 and "no experiments/*.yaml is named 'ghost'" in errs[0]


def test_ci_check_runs_without_pyyaml_and_reads_the_same_names():
    """A bare python3 has no PyYAML: the experiment names come from the top-level `name:` line, and the whole check still passes."""
    import subprocess
    import sys

    from bench.sharing import ci_check
    for text, want in (("name: final\nowner: a\n", "final"), ("name: 'x_y'  # c\n", "x_y")):
        assert ci_check.experiment_name(text) == want                          # with PyYAML
    code = ("import sys; sys.modules['yaml'] = None\nfrom bench.sharing import ci_check as c\n"
            "assert c.experiment_name('name: final\\nowner: a\\n') == 'final' and c.experiment_name(\"name: 'x_y'  # c\\n\") == 'x_y'\n"
            "try:\n    c.experiment_name('owner: a\\n  name: nested\\n')\n    raise SystemExit('a nested name was read')\nexcept KeyError:\n    pass\n"
            "raise SystemExit(c.main([]))")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.strip().endswith(": ok")
