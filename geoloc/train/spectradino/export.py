"""ONNX export of the merged SpectraDINO-T student, with a check against PyTorch.

    onnx_path = export_onnx("student_merged.pt", "student_434.onnx", height=434, width=434)
    diff = check_onnx("student_merged.pt", onnx_path, height=434, width=434)     # max abs diff, onnxruntime vs torch

The model takes a grey image (B, 1, H, W) in [0, 1] (ImageNet normalisation is inside the stem) and
returns the patch tokens (B, H/14, W/14, 384). The size is fixed (the query canvas: 434 = 31 cells
at the 8 m level); the batch axis is dynamic (rotations). Only standard ops: no LoRA (merged), no
custom CUDA, no xformers.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from geoloc.train.spectradino.model import load_merged


def freeze_pos_embed(vit: nn.Module, height: int, width: int) -> None:
    """Replace DINOv2's run-time position-embedding resize by its result for this fixed size.

    The hub model resizes its 37x37 position grid with antialiased bicubic interpolation, which ONNX
    cannot express. The input size is fixed here, so the resized embedding is a constant: computing it
    once gives the identical numbers and an export-friendly graph.
    """
    with torch.no_grad():
        x = vit.patch_embed(torch.zeros(1, 1, height, width))
        x = torch.cat([vit.cls_token.expand(1, -1, -1), x], dim=1)
        pos = vit.interpolate_pos_encoding(x, height, width).detach().clone()
    vit.interpolate_pos_encoding = lambda x, w, h: pos.to(x.dtype)


class PatchTokens(nn.Module):
    """Plain ViT -> patch tokens as (B, h, w, D) for a fixed input size."""

    def __init__(self, vit: nn.Module, height: int, width: int):
        super().__init__()
        p = vit.patch_embed.patch_size
        p = p[0] if isinstance(p, tuple) else p
        if height % p or width % p:
            raise ValueError(f"input size {height}x{width} must be a multiple of the patch size {p}")
        freeze_pos_embed(vit, height, width)
        self.vit, self.h, self.w = vit, height // p, width // p

    def forward(self, x):
        t = self.vit.forward_features(x)["x_norm_patchtokens"]
        return t.reshape(t.shape[0], self.h, self.w, t.shape[-1])


def export_onnx(merged_path, onnx_path, height: int = 434, width: int = 434, opset: int = 17,
                dynamic_batch: bool = True) -> Path:
    vit, _ = load_merged(merged_path, "cpu", fp16=False)
    model = PatchTokens(vit, height, width).eval()
    dummy = torch.rand(1, 1, height, width)
    onnx_path = Path(onnx_path)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    axes = {"image": {0: "batch"}, "patch_tokens": {0: "batch"}} if dynamic_batch else None
    with torch.no_grad():
        torch.onnx.export(model, dummy, str(onnx_path), opset_version=opset, input_names=["image"],
                          output_names=["patch_tokens"], dynamic_axes=axes, do_constant_folding=True)
    return onnx_path


def check_onnx(merged_path, onnx_path, height: int = 434, width: int = 434, batch: int = 2,
               seed: int = 0) -> float:
    """Max abs difference between onnxruntime (CPU) and PyTorch on a random batch."""
    import onnxruntime as ort
    vit, _ = load_merged(merged_path, "cpu", fp16=False)
    model = PatchTokens(vit, height, width).eval()
    x = torch.from_numpy(np.random.default_rng(seed).random((batch, 1, height, width), dtype=np.float32))
    with torch.no_grad():
        ref = model(x).numpy()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    out = sess.run(None, {"image": x.numpy()})[0]
    if out.shape != ref.shape:
        raise AssertionError(f"ONNX output {out.shape} != PyTorch {ref.shape}")
    return float(np.abs(out - ref).max())


def merge_checkpoint(ckpt_path, out_path, device: str = "cpu") -> Path:
    """Turn a training checkpoint (ckpt_step########.pt, e.g. pulled from the HF repo) into the merged
    student file the pipeline loads, without re-running training. The model and LoRA settings are
    read from the checkpoint's own config. Needs the DINOv2 weights (torch hub cache) to rebuild the
    frozen part."""
    from geoloc.train.spectradino.model import (SpectraDinoStudent, merge_and_export,
                                                teacher_weights_sha256)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    lc = {k: v for k, v in cfg["lora"].items() if k in ("rank", "alpha", "dropout", "targets", "unfreeze_last")}
    student = SpectraDinoStudent(cfg["model"], **lc)
    student.load_trainable(ck["student"])
    meta = {"step": int(ck["step"]), "git": ck.get("git"), "teacher_weights_sha256": teacher_weights_sha256(cfg["model"]),
            "stopped_by_budget": None, "teacher_context": cfg["data"].get("teacher_context", "crop"),
            "teacher_map_kind": cfg["data"].get("teacher_map_kind", "rgb"), "config": cfg,
            "merged_from": Path(ckpt_path).name}
    return merge_and_export(student, out_path, meta)
