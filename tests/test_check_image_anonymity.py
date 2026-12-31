"""scripts/check_image_anonymity.py with a fake docker (no docker needed)."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_submission as B                                      # noqa: E402
import check_image_anonymity as C                                 # noqa: E402


def fake_docker(history, inspect):
    def run(cmd, capture_output=True, text=True):
        if cmd[1] == "history":
            return SimpleNamespace(returncode=0, stdout="\n".join(json.dumps(h) for h in history), stderr="")
        return SimpleNamespace(returncode=0, stdout=json.dumps([inspect]), stderr="")
    return run


DENY = [("alice", __import__("re").compile("alice", __import__("re").I)), ("word:IIT", __import__("re").compile(r"(?<![A-Za-z0-9])IIT(?![A-Za-z0-9])", __import__("re").I)),
        ("/home/", __import__("re").compile("/home/"))]
BASE_LABEL = "Inter IIT UAV geo-localisation base image (JetPack 6)"


def test_a_clean_image_passes_and_base_phrases_are_allowed():
    hist = [{"CreatedBy": "COPY requirements.txt /tmp/ # buildkit", "Comment": "buildkit.dockerfile.v0"}, {"CreatedBy": f"LABEL description={BASE_LABEL}"}]
    info = {"RepoTags": ["uavloc:serve"], "Config": {"Labels": {"description": BASE_LABEL}, "Env": ["PATH=/usr/bin"], "User": "", "Cmd": ["/bin/bash"]}}
    hits, fields = C.check_image("uavloc:serve", DENY, fake_docker(hist, info))
    assert hits == [] and fields["RepoTags"] == ["uavloc:serve"] and fields["allowed base phrases seen (history + inspect, with repeats)"] >= 2


def test_names_paths_and_new_mentions_are_hits_with_their_location():
    hist = [{"CreatedBy": "COPY /home/alice/work/req.txt /tmp/req.txt"}, {"CreatedBy": "RUN echo hi"}]
    info = {"RepoTags": ["alice-solution:latest"], "Config": {"Labels": {"team": "IIT Somewhere"}, "Env": ["USER=alice"]}}
    hits, _ = C.check_image("alice-solution:latest", DENY, fake_docker(hist, info))
    text = "\n".join(hits)
    assert "the tag itself" in text and "history[0]" in text and "history[1]" not in text and "inspect.Config" in text
    assert "[alice]" in text and "[/home/]" in text and "[word:IIT]" in text


def test_a_docker_failure_is_reported_not_hidden(capsys):
    def run(cmd, capture_output=True, text=True):
        return SimpleNamespace(returncode=1, stdout="", stderr="no such image")
    try:
        C.check_image("x", DENY, run)
    except RuntimeError as e:
        assert "no such image" in str(e)
    else:
        raise AssertionError("expected RuntimeError")


def test_the_repo_denylist_loads():
    assert B.load_denylist(local=None)
