"""bench table: table filtering and the terminal table, run resolution, bundle download, sig_* columns. (The app's numbers:
test_bench_analysis.py.)
Synthetic rows; no GPU, no data, no network."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bench.metrics import frames as F
from bench.metrics.columns import NAMES
from bench.core import refs
from bench.core import table as T
from bench.sharing import hub

REAL_ROW = next(Path("results/runs").glob("*.csv"))


def rows_df(**over) -> pd.DataFrame:
    """Committed-row table with several runs: experiment, owner, flags, accuracy."""
    base = T.read_rows([REAL_ROW]).iloc[0].to_dict()
    specs = [("final", "Ann Lee", "no", "no", 0.83, "all", "ideaforge_d1", "2026-11-20T10:00"),
             ("better", "Ann Lee", "no", "no", 0.86, "all", "ideaforge_d1", "2026-11-21T10:00"),
             ("worse", "Bo Chen", "no", "no", 0.70, "all", "ideaforge_d1", "2026-11-22T10:00"),
             ("draft", "Bo Chen", "no", "yes", 0.95, "all", "ideaforge_d1", "2026-11-23T10:00"),
             ("smoky", "Ann Lee", "yes", "no", 0.99, "all", "ideaforge_d1", "2026-11-23T11:00"),
             ("devrun", "Ann Lee", "no", "no", 0.80, "dev", "ideaforge_d1", "2026-11-23T12:00"),
             ("other", "Cy Dee", "no", "no", 0.60, "all", "thermal_uav", "2026-11-23T13:00")]
    recs = []
    for i, (e, o, smoke, dirty, acc, fs, ds, date) in enumerate(specs):
        r = dict(base, run_id=f"{date[:4]}{date[5:7]}{date[8:10]}-{date[11:13]}{date[14:]}-{o.lower().replace(' ', '_')}-{e}-00000{i}", experiment=e, owner=o,
                 smoke=smoke, uncommitted_changes=dirty, accuracy_score=acc, final_score_60=60 * acc, frames_set=fs, dataset=ds, date=date)
        recs.append(r)
    return pd.DataFrame(recs, columns=NAMES)


def test_table_hides_drafts_and_smoke_and_sorts_by_accuracy():
    sel = T.select(rows_df())
    assert list(sel.experiment) == ["better", "final", "devrun", "worse", "other"]
    assert "draft" not in set(sel.experiment) and "smoky" not in set(sel.experiment)
    assert sel.accuracy_score.is_monotonic_decreasing
    assert set(T.select(rows_df(), show_all=True).experiment) >= {"draft", "smoky"}
    assert T.select(rows_df(), show_all=True).experiment.iloc[0] == "smoky"


def test_table_filters_by_dataset_frames_and_owner():
    r = rows_df()
    assert set(T.select(r, dataset="thermal_uav").experiment) == {"other"}
    assert set(T.select(r, frames="dev").experiment) == {"devrun"}
    assert set(T.select(r, owner="Bo Chen").experiment) == {"worse"}           # the draft of Bo is hidden
    assert set(T.select(r, owner="bo_chen", show_all=True).experiment) == {"worse", "draft"}
    assert len(T.select(r, dataset="nothing")) == 0


def test_table_text_numbers_the_rows_and_says_what_is_hidden():
    text = T.text(rows_df())
    lines = text.splitlines()
    assert lines[2].split()[:3] == ["1", "000001", "better"] and "draft / smoke run(s) hidden" in lines[-1]
    assert "draft" not in "".join(lines[2:-1]) and "[smoke]" in T.text(rows_df(), show_all=True)
    assert T.text(rows_df(), dataset="none").startswith("no run matches")


def test_signal_columns_only_for_frames_that_reached_the_gate():
    assert F.signal_columns({}) == {}
    assert np.isnan(F.signal_columns({"signals": {"name": "x"}})["sig_name"])                 # a non-number is NaN, never an error
    out = F.signal_columns({"signals": {"n_peaks": 10, "z": 1.5}})
    assert out == {"sig_n_peaks": 10.0, "sig_z": 1.5}


def test_resolve_takes_a_run_id_or_the_latest_non_smoke_row_of_a_name(tmp_path):
    r = rows_df()
    res = lambda ref, rows=r: refs.resolve(ref, rows, out_root=tmp_path)            # noqa: E731
    assert res("final")["experiment"] == "final"
    assert res(r.run_id.iloc[1])["experiment"] == "better"
    with pytest.raises(refs.RefError, match="not a run"):
        res("nope")
    with pytest.raises(refs.RefError, match="only smoke runs"):
        res("smoky")
    two = pd.concat([r, r.iloc[[0]].assign(run_id="20261124-0900-ann_lee-final-00000f", date="2026-11-24T09:00", accuracy_score=0.9)])
    assert res("final", two)["accuracy_score"] == 0.9                                # the latest


class FakeDownloadApi:
    def __init__(self, src_dir: Path, missing=()):
        self.src, self.missing, self.calls = src_dir, set(missing), []

    def hf_hub_download(self, repo_id, filename, repo_type):
        self.calls.append((repo_id, filename, repo_type))
        if filename.split("/")[-1] in self.missing:
            raise FileNotFoundError("404")
        return str(self.src / filename.split("/")[-1])


def test_download_run_fetches_only_missing_files(tmp_path, monkeypatch):
    monkeypatch.setenv("BENCH_HF_REPO", "team/repo")
    src = tmp_path / "hf"
    src.mkdir()
    for f in ("per_image.parquet", "config.yaml", "run.log"):
        (src / f).write_text(f)
    out_root = tmp_path / "runs"
    (out_root / "rid").mkdir(parents=True)
    (out_root / "rid" / "config.yaml").write_text("have")
    api = FakeDownloadApi(src)
    d = hub.download_run("rid", out_root, files=("per_image.parquet", "config.yaml"), api=api)
    assert (d / "per_image.parquet").read_text() == "per_image.parquet" and (d / "config.yaml").read_text() == "have"
    assert api.calls == [("team/repo", "runs/rid/per_image.parquet", "dataset")]
    assert hub.download_run("rid", out_root, files=("per_image.parquet", "config.yaml"), api=api) == d and len(api.calls) == 1
    assert not hub.is_unsynced(d)                                                    # a downloaded run is not an unsynced one


def test_download_run_names_what_is_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("BENCH_HF_REPO", "team/repo")
    with pytest.raises(FileNotFoundError, match="could not be downloaded"):
        hub.download_run("rid", tmp_path, files=("per_image.parquet",), api=FakeDownloadApi(tmp_path, missing=["per_image.parquet"]))
    monkeypatch.delenv("BENCH_HF_REPO")
    monkeypatch.setattr(hub, "CONFIG", tmp_path / "none.yaml")
    with pytest.raises(FileNotFoundError, match="no Hugging Face repo"):
        hub.download_run("rid2", tmp_path, files=("per_image.parquet",), api=FakeDownloadApi(tmp_path))
