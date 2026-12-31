"""Fine-tuning pieces (geoloc/synth/{supervision,loss,train_data}.py, the XoFTR training branches): synthetic tensors
and made-up files only (no dataset, no weights)."""

import numpy as np
import pandas as pd
import pytest
import torch

from geoloc.synth.loss import XoFTRLoss
from geoloc.synth.supervision import RESOLUTION, cell_valid, spvs_coarse, spvs_fine, warp_points
from geoloc.synth.train_data import augment_thermal, crop_or_pad, epoch_batches, sample_weights
from geoloc.verify.xoftr_net import CONFIG, XoFTR


def shift_H(dx, dy):
    return torch.tensor([[1.0, 0, dx], [0, 1.0, dy], [0, 0, 1.0]])


def batch(n=1, q=64, r=96, dx=16.0, dy=8.0, valid=None):
    v = torch.ones(n, q, q, dtype=torch.bool) if valid is None else valid
    return {"image0": torch.rand(n, 1, q, q), "image1": torch.rand(n, 1, r, r), "valid0": v,
            "H_0to1": shift_H(dx, dy)[None].repeat(n, 1, 1)}


def test_warp_points_uses_the_corner_origin_convention():
    H = shift_H(10.0, -4.0)
    assert torch.allclose(warp_points(H[None], torch.tensor([[[3.0, 5.0]]])), torch.tensor([[[13.0, 1.0]]]))
    th = np.radians(90.0)                                  # a 90 degree turn about the pixel (0, 0) corner
    R = torch.tensor([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1.0]], dtype=torch.float32)
    # keypoint (1, 0) is the pixel centre (1.5, 0.5); turned: (-0.5, 1.5); back in keypoint coordinates: (-1, 1)
    assert torch.allclose(warp_points(R[None], torch.tensor([[[1.0, 0.0]]])), torch.tensor([[[-1.0, 1.0]]]), atol=1e-5)


def test_coarse_supervision_pairs_cells_by_the_shift():
    d = batch(dx=16.0, dy=8.0)                              # 2 cells right, 1 cell down
    spvs_coarse(d)
    h0, w0, h1, w1 = 8, 8, 12, 12
    b, i, j = d["spv_b_ids"], d["spv_i_ids"], d["spv_j_ids"]
    assert d["spv_has_gt"].all() and len(b)
    ix, iy, jx, jy = i % w0, i // w0, j % w1, j // w1
    assert torch.equal(jx, ix + 2) and torch.equal(jy, iy + 1)
    assert len(torch.unique((b * h0 * w0 + i) * h1 * w1 + j)) == len(b)       # once each
    assert len(b) == h0 * w0                                                    # every query cell lands in the reference


def test_coarse_supervision_skips_invalid_cells_and_out_of_bounds_targets():
    v = torch.ones(1, 64, 64, dtype=torch.bool)
    v[:, :, 32:] = False                                    # the right half has no photo
    d = batch(valid=v, dx=48.0)                             # 6 cells right: the columns >= 6 fall off the 12-cell reference
    spvs_coarse(d)
    ix = d["spv_i_ids"] % 8
    assert (ix < 4).all() and (ix + 6 < 12).all()           # only valid cells, only those landing inside
    assert cell_valid(v).sum() == 8 * 4
    none = batch(dx=500.0)                                  # nothing overlaps: a dummy entry whose loss is zero
    spvs_coarse(none)
    assert not none["spv_has_gt"].any() and len(none["spv_b_ids"]) == 1


def test_fine_supervision_marks_the_shifted_window_cell():
    d = batch(dx=16.0, dy=8.0)                              # 8 x 4 fine cells: window 1's centre is window 0's plus that
    d.update({"hw0_c": (8, 8), "hw1_c": (12, 12),
              "b_ids": torch.tensor([0]), "i_ids": torch.tensor([3 * 8 + 3]), "j_ids": torch.tensor([4 * 12 + 5])})
    spvs_fine(d)
    g = d["conf_matrix_f_gt"]
    assert g.shape == (1, 25, 25) and torch.equal(g[0], torch.eye(25))      # element a matches element a
    d["j_ids"] = torch.tensor([4 * 12 + 6])                # one coarse cell too far: only the window's edge overlaps
    spvs_fine(d)
    assert d["conf_matrix_f_gt"][0].sum() < 25
    d.update({"b_ids": torch.zeros(0, dtype=torch.long), "i_ids": torch.zeros(0, dtype=torch.long),
              "j_ids": torch.zeros(0, dtype=torch.long)})
    spvs_fine(d)
    assert d["conf_matrix_f_gt"].shape == (1, 25, 25) and d["conf_matrix_f_gt"].sum() == 0


def test_supervised_forward_loss_and_backward_on_cpu():
    torch.manual_seed(0)
    small = {**CONFIG, "match_coarse": {**CONFIG["match_coarse"], "thr": 0.2, "train_coarse_percent": 0.3,
                                        "train_pad_num_gt_min": 10}}
    net = XoFTR(small).train()
    net.set_supervised(True)
    d = batch(n=1, q=64, r=96, dx=16.0, dy=8.0)
    spvs_coarse(d)
    net(d)
    spvs_fine(d)
    losses = XoFTRLoss()(d)
    assert torch.isfinite(losses["loss"])
    losses["loss"].backward()
    g = [p.grad for p in net.parameters() if p.grad is not None]
    assert g and all(torch.isfinite(x).all() for x in g)
    assert d["mkpts0_f_train"].requires_grad and d["conf_matrix_fine"].requires_grad


def test_inference_output_is_unchanged_by_the_training_branches():
    torch.manual_seed(1)
    net = XoFTR(CONFIG).eval()
    x0, x1 = torch.rand(1, 1, 64, 64), torch.rand(1, 1, 64, 64)
    a = {"image0": x0, "image1": x1}
    with torch.no_grad():
        net(a)
        net.set_supervised(True).set_supervised(False)
        b = {"image0": x0, "image1": x1}
        net(b)
    assert torch.equal(a["mkpts0_f"], b["mkpts0_f"]) and torch.equal(a["mconf_f"], b["mconf_f"])


def test_loss_is_zero_without_ground_truth_and_decreases_for_better_matches():
    loss = XoFTRLoss()
    n, hw0, hw1 = 1, 16, 20
    sim = torch.randn(n, hw0, hw1)
    data = {"conf_matrix_0_to_1": sim.softmax(2), "conf_matrix_1_to_0": sim.softmax(1),
            "spv_b_ids": torch.zeros(1, dtype=torch.long), "spv_i_ids": torch.zeros(1, dtype=torch.long),
            "spv_j_ids": torch.zeros(1, dtype=torch.long), "spv_has_gt": torch.tensor([False])}
    assert loss.coarse(data) == 0
    ids = torch.arange(hw0)
    data.update({"spv_b_ids": torch.zeros(hw0, dtype=torch.long), "spv_i_ids": ids, "spv_j_ids": ids,
                 "spv_has_gt": torch.ones(hw0, dtype=torch.bool)})
    bad = loss.coarse(data)
    good_sim = sim.clone()
    good_sim[0, ids, ids] += 8.0
    data.update({"conf_matrix_0_to_1": good_sim.softmax(2), "conf_matrix_1_to_0": good_sim.softmax(1)})
    assert loss.coarse(data) < bad * 0.1


def test_sub_pixel_loss_ignores_gross_errors():
    loss = XoFTRLoss()
    H = shift_H(5.0, 0.0)[None]
    p0 = torch.tensor([[10.0, 10.0], [20.0, 20.0]])
    p1 = torch.tensor([[15.5, 10.0], [90.0, 90.0]])          # 0.5 px off, and a gross outlier (not counted)
    data = {"mkpts0_f_train": p0, "mkpts1_f_train": p1, "H_0to1": H, "m_bids": torch.zeros(2, dtype=torch.long)}
    assert loss.sub_pixel(data).item() == pytest.approx(0.25)


def test_sampler_weights_and_batches_are_deterministic_and_resumable():
    df = pd.DataFrame({"kind": ["T1_sat", "T1_sat", "T2_drone", "T1_sat"], "gsd_m": [4.0, 1.0, 0.7, 2.0],
                       "id": list("abcd")})
    assert sample_weights(df).tolist() == [1.0, 2.0, 4.0, 1.0]
    a = epoch_batches(df, seed=3, epoch=1, bs=2, n=40)
    b = epoch_batches(df, seed=3, epoch=1, bs=2, n=40)
    c = epoch_batches(df, seed=3, epoch=2, bs=2, n=40)
    assert a == b and a != c and len(a) == 20
    assert epoch_batches(df, seed=3, epoch=1, bs=2, n=40, start=7) == a[7:]
    uids = [u for batch_ in a for _, u in batch_]
    assert len(set(uids)) == len(uids)                      # every draw has its own augmentation seed


def test_crop_or_pad_keeps_the_homography_consistent():
    rng = np.random.default_rng(0)
    q = (np.arange(100 * 140) % 251).astype(np.uint8).reshape(100, 140)
    v = np.ones_like(q, bool)
    H = np.array([[1.0, 0, 30], [0, 1.0, 20], [0, 0, 1.0]])
    pq, pv, pH = crop_or_pad(q, v, H, 64, (300, 300), 7, rng)          # larger than 64: cropped
    assert pq.shape == (64, 64) and pv.all()
    x0, y0 = pH[0, 2] - 30, pH[1, 2] - 20
    assert np.array_equal(pq, q[int(y0):int(y0) + 64, int(x0):int(x0) + 64])
    pq, pv, pH = crop_or_pad(q[:40, :50], v[:40, :50], H, 64, (300, 300), 7, rng)       # smaller: padded, invalid
    assert pq.shape == (64, 64) and pv[:40, :50].all() and not pv[40:].any() and (pq[40:] == 7).all()
    assert np.array_equal(pH, H)


def test_augmentation_touches_only_photo_pixels():
    rng = np.random.default_rng(0)
    q = np.full((32, 32), 120, np.uint8)
    v = np.zeros((32, 32), bool)
    v[8:24, 8:24] = True
    out = augment_thermal(q, v, rng, p_invert=1.0)
    assert (out[~v] == 120).all() and not (out[v] == 120).all()
