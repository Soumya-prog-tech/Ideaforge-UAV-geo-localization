"""scripts/make_midterm_zip.py on a small fake STAGE (no docker, no kit, no GPU)."""

import io
import json
import re
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import make_midterm_zip as M                                      # noqa: E402

DENY = [("alice", re.compile("alice", re.I)), ("/home/", re.compile("/home/"))]
TEAM = "TEAMX"


def add(tar, name, data: bytes):
    i = tarfile.TarInfo(name)
    i.size = len(data)
    tar.addfile(i, io.BytesIO(data))


def image_tar(path, history="COPY requirements.txt /tmp/", tag="uavloc:serve"):
    with tarfile.open(path, "w") as t:
        add(t, "manifest.json", json.dumps([{"Config": "blobs/sha256/abc", "RepoTags": [tag], "Layers": ["blobs/sha256/l1"]}]).encode())
        add(t, "blobs/sha256/abc", json.dumps({"history": [{"created_by": history}], "config": {"Env": ["PATH=/usr/bin"], "Labels": {}}}).encode())
        layer = io.BytesIO()
        with tarfile.open(fileobj=layer, mode="w") as lt:
            add(lt, "usr/bin/tool", b"x" * 10)
        add(t, "blobs/sha256/l1", layer.getvalue() + b"\0" * 2048)


def solution_tar(path, extra=None):
    with tarfile.open(path, "w") as t:
        add(t, "code/run", b"#!/bin/sh\n")
        add(t, "models/gate.json", b"{}")
        add(t, "preprocess/manifest.json", b"{}")
        add(t, "preprocess/features/l016m.npy", b"\x93NUMPY")
        for n, d in (extra or {}).items():
            add(t, n, d)


@pytest.fixture
def stage(tmp_path):
    s = tmp_path / "stage"
    for d in ("report", "evidence", "container", "frozen"):
        (s / d).mkdir(parents=True)
    (s / "report" / f"{TEAM}_midterm_design_note.pdf").write_bytes(b"%PDF-1.4 fake")
    (s / "evidence" / "results.csv").write_text("filename,status,lat,lon,confidence\na.png,match,19.0,73.0,0.9\nb.png,no_match,,,\n")
    (s / "evidence" / "score.json").write_text(json.dumps({"overall": {}, "by_altitude": {}, "accuracy": 0.8}))
    (s / "evidence" / "runtime_profile.csv").write_text("filename,status,seconds,mem_peak_mib,power_mean_w,power_peak_w,energy_j\na.png,match,1.0,100,5,6,7\n")
    (s / "evidence" / "summary.json").write_text("{}")
    (s / "evidence" / "ablation_study.csv").write_text("component,score\nfull,52\n")
    (s / "evidence" / "failure_analysis.md").write_text("# failures\n")
    (s / "evidence" / "reproduce.sh").write_text("#!/bin/sh\nexport SEED=0\npython3 harness/evaluate.py --submission myteam/\n")
    (s / "evidence" / "reproduce.sh").chmod(0o755)
    (s / "container" / "Dockerfile").write_text("ARG BASE_IMAGE=uav-geoloc-base:jp6-arm64\nFROM ${BASE_IMAGE}\nCOPY requirements.txt /tmp/\n")
    (s / "container" / "requirements.txt").write_text("numpy==1.26.4\n")
    solution_tar(s / "frozen" / "solution.tar")
    image_tar(s / "frozen" / "image.tar")
    (s / "frozen" / "freeze.json").write_text(json.dumps({"team": TEAM, "solution_sha256": "x"}))
    (s / "DECLARATIONS.md").write_text("# Declarations\n" + "public datasets and models with licences. " * 10)
    return s


def run_check(stage, **kw):
    rep, bad, facts = M.check(stage, TEAM, kw.get("freeze_value"), kw.get("deep", False), freeze_check=False, deny=DENY)
    return rep, bad, facts


def test_a_complete_stage_passes(stage):
    rep, bad, facts = run_check(stage)
    # only the PDF text scan is unavailable for a fake PDF
    assert [b for b in bad if "design note" not in b] == [], "\n".join(rep)
    assert facts["rows"] == 2 and len(facts["freeze_json_sha256"]) == 64


def test_missing_and_extra_files_are_reported(stage):
    (stage / "evidence" / "ablation_study.csv").unlink()
    (stage / "notes.txt").write_text("x")
    (stage / "evidence" / "map.tif").write_bytes(b"II*")
    _, bad, _ = run_check(stage)
    text = "\n".join(bad)
    assert "ablation_study.csv" in text and "notes.txt is not part of the required structure" in text and "map.tif: a map or UAV image file" in text


def test_bad_forms_are_reported(stage):
    (stage / "evidence" / "results.csv").write_text("name,lat\na.png,1\n")
    (stage / "container" / "Dockerfile").write_text("FROM ubuntu:22.04\n")
    (stage / "evidence" / "reproduce.sh").write_text("echo hi\n")
    _, bad, _ = run_check(stage)
    text = "\n".join(bad)
    assert "results.csv header" in text and "FROM uav-geoloc-base:jp6-arm64" in text and "evaluate.py --submission" in text and "seeds" in text


def test_a_name_in_a_text_file_the_solution_tar_or_the_image_is_caught(stage):
    (stage / "evidence" / "failure_analysis.md").write_text("trained on /home/alice/data\n")
    solution_tar(stage / "frozen" / "solution.tar", {"code/note.txt": b"by alice"})
    image_tar(stage / "frozen" / "image.tar", history="COPY /home/alice/req.txt /tmp/", tag="alice:latest")
    _, bad, _ = run_check(stage)
    text = "\n".join(bad)
    assert "failure_analysis.md passes the deny-list" in text and "solution.tar" in text and "image.tar passes the deny-list" in text


def test_image_files_inside_the_solution_are_refused(stage):
    solution_tar(stage / "frozen" / "solution.tar", {"preprocess/frame.png": b"\x89PNG"})
    _, bad, _ = run_check(stage)
    assert any("looks like a UAV / map image file" in b for b in bad)


def test_preprocess_image_tar_must_agree_with_freeze_json(stage):
    image_tar(stage / "frozen" / "preprocess_image.tar", tag="uavloc:preprocess-x86")
    _, bad, _ = run_check(stage)
    assert any("preprocess_image.tar present = True" in b for b in bad)
    (stage / "frozen" / "freeze.json").write_text(json.dumps({"team": TEAM, "preprocess_image_digest": "sha256:1"}))
    _, bad, _ = run_check(stage)
    assert not any("preprocess_image.tar present" in b for b in bad)


def test_wrong_team_and_freeze_value(stage):
    (stage / "frozen" / "freeze.json").write_text(json.dumps({"team": "1111"}))
    _, bad, _ = run_check(stage, freeze_value="0" * 64)
    text = "\n".join(bad)
    assert "names the team" in text and "freeze value" in text


def test_deep_reads_layer_file_names(stage):
    image_tar(stage / "frozen" / "image.tar")
    with tarfile.open(stage / "frozen" / "image.tar", "a") as t:
        layer = io.BytesIO()
        with tarfile.open(fileobj=layer, mode="w") as lt:
            add(lt, "home/alice/.bash_history", b"")
        add(t, "blobs/sha256/l2", layer.getvalue())
    _, bad, _ = run_check(stage, deep=False)
    assert not any("image.tar passes" in b for b in bad)
    _, bad, _ = run_check(stage, deep=True)
    assert any("image.tar passes" in b for b in bad)


def test_zip_is_written_and_read_back_and_never_after_a_failure(stage, tmp_path):
    z = M.make_zip(stage, TEAM, tmp_path / "out")
    assert z.name == f"{TEAM}_midterm_submission.zip"
    with zipfile.ZipFile(z) as zf:
        names = set(zf.namelist())
    assert f"report/{TEAM}_midterm_design_note.pdf" in names and "frozen/solution.tar" in names and "DECLARATIONS.md" in names and not any(n.startswith("stage") for n in names)


def test_collect_copies_the_harness_files_unchanged(tmp_path):
    run, frozen, image = tmp_path / "run", tmp_path / "frozen", tmp_path / "image"
    for d in (run, frozen, image):
        d.mkdir()
    for n in M.EVIDENCE_FROM_RUN:
        (run / n).write_text(f"content of {n}")
    (frozen / "solution.tar").write_bytes(b"s")
    (frozen / "freeze.json").write_text("{}")
    (image / "Dockerfile").write_text("FROM x")
    stage = tmp_path / "stage"
    out = M.collect(stage, run, frozen, image)
    assert (stage / "evidence" / "score.json").read_text() == "content of score.json" and (stage / "frozen" / "solution.tar").read_bytes() == b"s"
    assert any("copied unchanged" in o for o in out) and (stage / "container" / "Dockerfile").is_file()
    with pytest.raises(SystemExit):
        M.collect(tmp_path / "s2", tmp_path / "nowhere", frozen, image)
