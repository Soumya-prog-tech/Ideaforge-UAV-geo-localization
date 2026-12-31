"""SpectraDINO-T model: the student starts as the teacher (on grey), LoRA merges exactly, the
merged file loads without LoRA, the folded stem and the constants match the map side."""

from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from geoloc.train.spectradino import model as M

ROOT = Path(__file__).resolve().parents[1]
MODEL_CFG = yaml.safe_load(open(ROOT / "configs/default.yaml"))["features"]["model"]


def _hub_ready() -> bool:
    return M._hub_local(MODEL_CFG).exists() and M.teacher_weights_file(MODEL_CFG) is not None


pytestmark = pytest.mark.skipif(not _hub_ready(), reason="DINOv2 weights are not in the torch hub cache")


@pytest.fixture(scope="module")
def models():
    return M.Teacher(MODEL_CFG, device="cpu", fp16=False), M.SpectraDinoStudent(MODEL_CFG, rank=4, alpha=4)


def test_constants_match_the_map_side():
    from geoloc.offline.features import IMAGENET_MEAN, IMAGENET_STD
    from geoloc.offline.map_prep import LUMA
    assert np.allclose(M.IMAGENET_MEAN, IMAGENET_MEAN) and np.allclose(M.IMAGENET_STD, IMAGENET_STD)
    assert tuple(M.LUMA) == tuple(LUMA)
    assert MODEL_CFG == yaml.safe_load(open(ROOT / "configs/spectradino_t.yaml"))["model"]


def test_student_on_grey_equals_teacher_on_grey_x3_at_step_0(models):
    teacher, student = models
    g = torch.randint(0, 256, (2, 1, 112, 168)).float() / 255
    with torch.no_grad():
        a = teacher(g.expand(-1, 3, -1, -1))
        b = student(g)
    diff = (a["patches"] - b["patches"]).abs().max().item()
    print(f"\nstudent(1-ch grey) vs teacher(grey x 3) at step 0: max abs diff {diff:.2e}, "
          f"cls diff {(a['cls'] - b['cls']).abs().max().item():.2e}")
    assert a["patches"].shape == b["patches"].shape == (2, 8, 12, 384)
    assert diff < 1e-3


def test_only_stem_and_lora_train(models):
    _, student = models
    names = [n for n, p in student.named_parameters() if p.requires_grad]
    assert names and all(("lora_" in n) or ("patch_embed" in n) for n in names)
    n_lora = sum("lora_a" in n for n in names)
    assert n_lora == 12 * 3                       # qkv + fc1 + fc2 in each of the 12 blocks
    assert set(student.trainable_state()) == set(names)


def test_merge_is_exact_and_load_merged_needs_no_lora(models, tmp_path):
    _, student = models
    g = torch.rand(1, 1, 112, 112)
    with torch.no_grad():                         # make LoRA do something
        for n, p in student.named_parameters():
            if "lora_" in n:
                p.add_(0.05 * torch.randn_like(p))
    path = M.merge_and_export(student, tmp_path / "m.pt", {"step": 7})
    vit, info = M.load_merged(path, "cpu")
    assert not any("lora" in n for n in vit.state_dict())
    assert info["meta"]["step"] == 7 and info["model"]["in_chans"] == 1
    with torch.no_grad():
        a = student(g)["patches"]
        b = vit.forward_features(g)["x_norm_patchtokens"].reshape(a.shape)
    diff = (a - b).abs().max().item()
    print(f"\nLoRA-merged ViT vs student with LoRA: max abs diff {diff:.2e}")
    assert diff < 1e-3
    assert (a - M.Teacher(MODEL_CFG, device="cpu", fp16=False)(g.expand(-1, 3, -1, -1))["patches"]).abs().max() > 1e-2, \
        "the LoRA perturbation did not change the output: the test would prove nothing"


def test_trainable_state_roundtrip(models):
    _, student = models
    st = student.trainable_state()
    student.load_trainable(st)
    bad = dict(list(st.items())[:-1])
    with pytest.raises(ValueError):
        student.load_trainable(bad)


def test_unfreeze_last_blocks():
    s = M.SpectraDinoStudent(MODEL_CFG, rank=2, alpha=2, unfreeze_last=2)
    assert any(p.requires_grad for p in s.vit.blocks[-1].norm1.parameters())
    assert not any(p.requires_grad for p in s.vit.blocks[0].norm1.parameters())


def test_gray3_is_luminance():
    rgb = torch.rand(1, 3, 4, 4)
    g = M.to_gray3(rgb)
    assert g.shape == rgb.shape and torch.allclose(g[:, 0], g[:, 2])
    assert torch.allclose(g[:, 0], 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2], atol=1e-6)
