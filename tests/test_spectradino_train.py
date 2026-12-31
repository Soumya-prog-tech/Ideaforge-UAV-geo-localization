"""CPU smoke test of the whole training script on a tiny fake dataset: 2 steps, checkpoint,
resume, 2 more steps, validation, merged export, time budget."""

import csv
from pathlib import Path

import pytest
import torch
import yaml

from geoloc.train.spectradino import hubsync, train as T
from geoloc.train.spectradino import model as M
from geoloc.train.spectradino.fake import make_ir500k

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs/spectradino_t.yaml"
MODEL = yaml.safe_load(open(CFG))["model"]

pytestmark = pytest.mark.skipif(not (M._hub_local(MODEL).exists() and M.teacher_weights_file(MODEL)),
                                reason="DINOv2 weights are not in the torch hub cache")


def overrides(data_root, **extra):
    o = {"data.root": str(data_root), "data.val_frac": 0.25, "data.crop_sizes": [56, 84], "data.context_px": 112,
         "data.num_workers": 0, "train.batch_size": 3, "train.max_steps": 2, "train.warmup_steps": 1,
         "train.log_every": 1, "train.val_every": 2, "train.ckpt_every_min": 0, "train.amp": False,
         "val.max_images": 6, "val.crops": [56, 84], "loss.n_neg": 16}
    o.update(extra)
    return [f"{k}={v}" for k, v in o.items()]


def rows(path):
    return list(csv.DictReader(open(path)))


@pytest.fixture(scope="module")
def data_root(tmp_path_factory):
    return make_ir500k(tmp_path_factory.mktemp("ir"))


def test_config_overrides_parse():
    c = T.load_config(CFG, ["train.max_steps=7", "data.crop_sizes=[28, 56]", "hf.repo=null", "data.teacher_context=full"])
    assert c["train"]["max_steps"] == 7 and c["data"]["crop_sizes"] == [28, 56] and c["hf"]["repo"] is None
    assert c["data"]["teacher_context"] == "full"
    with pytest.raises(ValueError):
        T.load_config(CFG, ["oops"])


def test_lr_schedule():
    assert T.lr_factor(0, 10, 100) == pytest.approx(0.1) and T.lr_factor(9, 10, 100) == pytest.approx(1.0)
    assert T.lr_factor(100, 10, 100) == pytest.approx(0.05) and T.lr_factor(55, 10, 100) < 1.0


def test_train_resume_validate_export(data_root, tmp_path):
    run = tmp_path / "run"
    ov = overrides(data_root)
    step = T.main(["--config", str(CFG), "--run-dir", str(run), "--device", "cpu", "--set"] + ov)
    assert step == 2
    ck = sorted((run / "checkpoints").glob("ckpt_step*.pt"))
    assert [hubsync.ckpt_step(p.name) for p in ck] == [1, 2]            # a checkpoint every step (ckpt_every_min 0)
    assert (run / "student_merged.pt").exists() and (run / "baseline.done").exists()

    val = rows(run / "val_metrics.csv")
    models = {r["model"] for r in val}
    assert models == {"baseline", "student"}
    metrics = {r["metric"] for r in val}
    assert {"top1_raw", "top1_centred", "within1_raw", "within1_centred", "n_patches", "loss_cos", "loss_nce"} <= metrics
    crops = {r["crop"] for r in val}
    assert crops == {"56", "84"} and {"all", "visdrone", "LLVIP"} <= {r["source"] for r in val}
    assert all(0.0 <= float(r["value"]) <= 1.0 for r in val if r["metric"].startswith(("top1", "within1")))

    log = rows(run / "train_log.csv")
    assert [int(r["step"]) for r in log] == [1, 2] and all(float(r["total"]) > 0 for r in log)

    # resume 2 more steps from the newest checkpoint
    step = T.main(["--config", str(CFG), "--run-dir", str(run), "--device", "cpu", "--resume", "auto", "--set"]
                  + overrides(data_root, **{"train.max_steps": 4}))
    assert step == 4
    log = rows(run / "train_log.csv")
    assert [int(r["step"]) for r in log] == [1, 2, 3, 4]
    assert [hubsync.ckpt_step(p.name) for p in sorted((run / "checkpoints").glob("ckpt_step*.pt"))] == [3, 4]
    assert {r["model"] for r in rows(run / "val_metrics.csv") if r["model"] == "baseline"} == {"baseline"}
    assert len([r for r in rows(run / "val_metrics.csv") if r["model"] == "baseline" and r["metric"] == "top1_raw"
                and r["source"] == "all"]) == 2            # the baseline is computed once (2 crops), not again

    # the saved training state restores exactly
    blob = torch.load(run / "checkpoints" / hubsync.ckpt_name(4), weights_only=False)
    assert blob["step"] == 4 and {"opt", "scaler", "rng", "config", "git", "student"} <= set(blob)

    # merging a checkpoint later gives the same weights as the file train.py wrote
    from geoloc.train.spectradino.export import merge_checkpoint
    again = merge_checkpoint(run / "checkpoints" / hubsync.ckpt_name(4), tmp_path / "again.pt")
    a, b = (torch.load(q, weights_only=False)["state_dict"] for q in (run / "student_merged.pt", again))
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)

    vit, info = M.load_merged(run / "student_merged.pt", "cpu")
    assert info["meta"]["step"] == 4 and info["meta"]["teacher_context"] == "crop"
    assert info["meta"]["teacher_weights_sha256"]


def test_untrained_student_scores_exactly_like_the_baseline(data_root):
    """At step 0 the student is the teacher on grey: the validation must give the baseline numbers."""
    c = T.load_config(CFG, overrides(data_root))
    index = T.D.build_index(data_root)
    _, val_df = T.D.split_index(index, 0.25, 0)
    ds = T.D.PairDataset(T.val_subset(val_df, 6), data_root, {**c["data"], "teacher_context": "crop"}, train=False)
    student = M.SpectraDinoStudent(c["model"], rank=4, alpha=4)
    teacher = M.Teacher(c["model"], "cpu", fp16=False)
    losses = T.PatchLosses()
    a = T.run_validation("student", student, teacher, ds, [56, 84], losses, torch.device("cpu"), False)
    b = T.run_validation("baseline", student, teacher, ds, [56, 84], losses, torch.device("cpu"), False)
    ka = {r[:3]: r[3] for r in a if not r[2].startswith("loss")}
    kb = {r[:3]: r[3] for r in b}
    assert ka == kb and len(ka) > 20
    # the loss target is the teacher on the RGB image, so at step 0 the cosine loss is the IR-RGB gap, not 0
    assert all(0.0 < r[3] < 1.5 for r in a if r[2] == "loss_cos")


def test_trains_the_student(data_root, tmp_path):
    """The loss goes down on the fake data (IR is a smooth function of the RGB grey)."""
    run = tmp_path / "learn"
    T.main(["--config", str(CFG), "--run-dir", str(run), "--device", "cpu", "--set"]
           + overrides(data_root, **{"train.max_steps": 12, "train.val_every": 0, "train.lr": 3e-3,
                                     "train.lr_stem": 3e-3, "train.warmup_steps": 1, "val.max_images": 1,
                                     "loss.cls_weight": 0.0, "data.scale_range": "[1.0, 1.0]",
                                     "data.rotate": "false", "data.flip": "false"}))
    log = [float(r["cos"]) for r in rows(run / "train_log.csv")]
    assert sum(log[-4:]) / 4 < sum(log[:4]) / 4


def test_full_teacher_context_and_ccos_run(data_root, tmp_path):
    run = tmp_path / "full"
    T.main(["--config", str(CFG), "--run-dir", str(run), "--device", "cpu", "--set"]
           + overrides(data_root, **{"data.teacher_context": "full", "loss.ccos_weight": 0.3,
                                     "train.val_every": 0, "val.max_images": 1}))
    log = rows(run / "train_log.csv")
    assert log[0]["cls"] == "" and log[0]["ccos"] != ""        # no global-token loss with a full-window teacher
    assert M.load_merged(run / "student_merged.pt", "cpu")[1]["meta"]["teacher_context"] == "full"


def test_time_budget_stops_cleanly(data_root, tmp_path):
    run = tmp_path / "budget"
    step = T.main(["--config", str(CFG), "--run-dir", str(run), "--device", "cpu", "--time-budget-h", "0.00001",
                   "--set"] + overrides(data_root, **{"train.max_steps": 50, "train.time_margin_min": 0,
                                                     "train.val_every": 0, "val.max_images": 1}))
    assert step < 50
    assert (run / "student_merged.pt").exists() and list((run / "checkpoints").glob("ckpt_step*.pt"))
    assert M.load_merged(run / "student_merged.pt", "cpu")[1]["meta"]["stopped_by_budget"] is True


def test_upload_is_called_for_every_checkpoint_and_failures_do_not_kill_the_run(data_root, tmp_path, monkeypatch):
    uploaded = []

    class FakeHub:
        def __init__(self, repo, **kw):
            self.repo = repo

        def upload(self, p):
            uploaded.append(Path(p).name)
            raise RuntimeError("network down")

        def latest_step(self):
            return None

    monkeypatch.setattr(hubsync, "CheckpointHub", FakeHub)
    run = tmp_path / "hub"
    step = T.main(["--config", str(CFG), "--run-dir", str(run), "--device", "cpu", "--hf-repo", "u/r", "--set"]
                  + overrides(data_root, **{"train.val_every": 0, "val.max_images": 1}))
    assert step == 2 and uploaded == [hubsync.ckpt_name(1), hubsync.ckpt_name(2)]
    assert (run / "student_merged.pt").exists()
