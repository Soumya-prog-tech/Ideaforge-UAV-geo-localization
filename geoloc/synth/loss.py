"""XoFTR fine-tuning loss.

Ported from github.com/OnderT/XoFTR (e9635d8) src/losses/xoftr_loss.py (Apache-2.0): the coarse focal loss on the two
softmax matrices (positives only: the dual softmax already normalises), the fine-window focal loss, and a sub-pixel loss.
Upstream's sub-pixel loss is a symmetric epipolar distance (it needs poses and intrinsics); here the pair is a
homography, so it is the squared distance of the warped query point to the matched reference point,

    loss_sub = mean( ||H p0 - p1||^2 ) over the predicted fine matches whose error is under `sub_max_px`,

(keypoints and H in the corner-origin convention of geoloc/synth/supervision.py). Weights: upstream's coarse 0.5, fine
0.3, focal alpha 0.25 / gamma 2; `sub_weight` 0.04 stands in for upstream's 1e4 on the normalised epipolar distance
(about 0.04 per squared pixel at a 500 px focal length).
"""

import torch
import torch.nn as nn

from geoloc.synth.supervision import warp_points

DEFAULTS = {"focal_alpha": 0.25, "focal_gamma": 2.0, "pos_weight": 1.0, "neg_weight": 1.0, "coarse_weight": 0.5,
            "fine_weight": 0.3, "sub_weight": 0.04, "sub_max_px": 3.0}


class XoFTRLoss(nn.Module):
    def __init__(self, **cfg):
        super().__init__()
        self.cfg = {**DEFAULTS, **cfg}

    def coarse(self, data) -> torch.Tensor:
        c = self.cfg
        c01, c10 = data["conf_matrix_0_to_1"], data["conf_matrix_1_to_0"]
        keep = data["spv_has_gt"]
        b, i, j = (data[k][keep] for k in ("spv_b_ids", "spv_i_ids", "spv_j_ids"))
        if not len(b):                                                         # no ground truth in the batch
            return c01.sum() * 0.0
        p01 = c01[b, i, j].clamp(1e-6, 1 - 1e-6)
        p10 = c10[b, i, j].clamp(1e-6, 1 - 1e-6)
        a, g = c["focal_alpha"], c["focal_gamma"]
        loss = -a * (1 - p01) ** g * p01.log() - a * (1 - p10) ** g * p10.log()
        return c["pos_weight"] * loss.mean()

    def fine(self, data) -> torch.Tensor:
        c = self.cfg
        conf = data["conf_matrix_fine"].clamp(1e-6, 1 - 1e-6)
        gt = data["conf_matrix_f_gt"]
        pos, neg = gt > 0, gt == 0
        pos_w, neg_w = c["pos_weight"], c["neg_weight"]
        if not pos.any():                                                      # upstream: a wrong gt with zero weight
            pos = pos.clone()
            pos[0, 0, 0] = True
            pos_w = 0.0
        a, g = c["focal_alpha"], c["focal_gamma"]
        loss_pos = -a * (1 - conf[pos]) ** g * conf[pos].log()
        loss_neg = -a * conf[neg] ** g * (1 - conf[neg]).log()
        return pos_w * loss_pos.mean() + neg_w * loss_neg.mean()

    def sub_pixel(self, data) -> torch.Tensor:
        p0, p1 = data["mkpts0_f_train"].float(), data["mkpts1_f_train"].float()
        if not len(p0):
            return p0.sum() * 0.0
        H = data["H_0to1"][data["m_bids"]]
        err2 = ((warp_points(H, p0[:, None])[:, 0] - p1) ** 2).sum(-1)
        err2 = err2[err2 < self.cfg["sub_max_px"] ** 2]                        # only the roughly right matches
        return err2.mean() if len(err2) else p0.sum() * 0.0

    def forward(self, data) -> dict:
        c = self.cfg
        lc, lf, ls = self.coarse(data), self.fine(data), self.sub_pixel(data)
        total = c["coarse_weight"] * lc + c["fine_weight"] * lf + c["sub_weight"] * ls
        return {"loss": total, "loss_c": lc.detach(), "loss_f": lf.detach(), "loss_sub": ls.detach()}
