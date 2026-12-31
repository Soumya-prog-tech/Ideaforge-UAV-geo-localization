"""UASTHN network (Xiao & Loianno, ICRA 2025, arXiv 2502.01035): vendored inference code, no training parts.

Source: github.com/arplaboratory/UASTHN at 80ab6b5 (UASTHN_demo.py and local_pipeline/{extractor, corr, update,
utils}.py), trimmed to what inference needs. The repository is MIT (LICENSE), its local_pipeline folder Apache-2.0
(local_pipeline/LICENSE, from IHN, github.com/imdumpl78/IHN). Module and attribute names are kept so the published
checkpoint (hf.co/xjh19972/UASTHN, model.safetensors) loads with strict key matching.

    net = UASTHN(config["model_config"]); net.load_state_dict(safetensors.torch.load_file(path))
    four_pred, std = net.forward_with_uncertainty(sat, thermal, ue_num_crops=5, ue_shift=32)

sat: (B, 3, database_size, database_size) RGB in [0, 1]; thermal: (B, 3, resize_width, resize_width) gray x 3 in
[0, 1]. four_pred[:, 0 | 1, row, col] = x | y displacement of the thermal corner (row 0 top, col 0 left) from the
corner of a resize_width image, in the satellite image resized to resize_width (the thermal footprint is expected
to lie inside the satellite crop, at 1/3 of its width for database_size 1536). std: the CropTTA spread per corner.
Code changes from the source: no args object, no wandb/skimage imports, CorrBlock.delta built on the right device.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import kornia.geometry.bbox as bbox_utils
import kornia.geometry.transform as tgm


# ---- local_pipeline/utils.py ------------------------------------------------------------------------------------

def bilinear_sampler(img, coords):
    """grid_sample with pixel coordinates."""
    H, W = img.shape[-2:]
    xgrid, ygrid = coords.split([1, 1], dim=-1)
    xgrid = 2 * xgrid / (W - 1) - 1
    ygrid = 2 * ygrid / (H - 1) - 1
    return F.grid_sample(img, torch.cat([xgrid, ygrid], dim=-1), align_corners=True)


def coords_grid(batch, ht, wd):
    coords = torch.meshgrid(torch.arange(ht), torch.arange(wd), indexing="ij")
    coords = torch.stack(coords[::-1], dim=0).float()
    return coords[None].expand(batch, -1, -1, -1)


# ---- local_pipeline/extractor.py --------------------------------------------------------------------------------

class ResidualBlock(nn.Module):
    def __init__(self, in_planes, planes, norm_fn="group", stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, padding=1, stride=stride)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        norm = {"group": lambda: nn.GroupNorm(num_groups=planes // 8, num_channels=planes),
                "batch": lambda: nn.BatchNorm2d(planes),
                "instance": lambda: nn.InstanceNorm2d(planes),
                "none": lambda: nn.Sequential()}[norm_fn]
        self.norm1, self.norm2, self.norm3 = norm(), norm(), norm()
        self.downsample = nn.Sequential(nn.Conv2d(in_planes, planes, kernel_size=1, stride=stride), self.norm3)

    def forward(self, x):
        y = self.relu(self.norm1(self.conv1(x)))
        y = self.relu(self.norm2(self.conv2(y)))
        return self.relu(self.downsample(x) + y)


class BasicEncoderQuarter(nn.Module):
    """Feature extractor at 1/4 resolution (two max-pools)."""

    def __init__(self, output_dim=128, norm_fn="batch"):
        super().__init__()
        self.norm_fn = norm_fn
        self.norm1 = {"group": lambda: nn.GroupNorm(num_groups=8, num_channels=64),
                      "batch": lambda: nn.BatchNorm2d(64),
                      "instance": lambda: nn.InstanceNorm2d(64),
                      "none": lambda: nn.Sequential()}[norm_fn]()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=1, padding=3)
        self.relu1 = nn.ReLU(inplace=True)
        self.in_planes = 64
        self.layer2 = self._make_layer(64)
        self.layer3 = self._make_layer(96)
        self.conv2 = nn.Conv2d(96, output_dim, kernel_size=1)

    def _make_layer(self, dim):
        layers = (ResidualBlock(self.in_planes, dim, self.norm_fn), ResidualBlock(dim, dim, self.norm_fn))
        self.in_planes = dim
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.relu1(self.norm1(self.conv1(x)))
        x = self.layer2(F.max_pool2d(x, 2, stride=2))
        x = self.layer3(F.max_pool2d(x, 2, stride=2))
        return self.conv2(x)


# ---- local_pipeline/corr.py -------------------------------------------------------------------------------------

class CorrBlock:
    def __init__(self, fmap1, fmap2, num_levels=4, radius=4):
        self.num_levels, self.radius = num_levels, radius
        batch, dim, ht, wd = fmap1.shape
        corr = torch.relu(torch.matmul(fmap1.view(batch, dim, ht * wd).transpose(1, 2),
                                       fmap2.view(batch, dim, ht * wd)))
        corr = corr.reshape(batch * ht * wd, 1, ht, wd)
        self.corr_pyramid = [corr]
        for _ in range(num_levels - 1):
            corr = F.avg_pool2d(corr, 2, stride=2)
            self.corr_pyramid.append(corr)
        d = torch.linspace(-radius, radius, 2 * radius + 1, device=fmap1.device)
        self.delta = torch.stack(torch.meshgrid(d, d, indexing="ij"), dim=-1)

    def __call__(self, coords):
        r = self.radius
        coords = coords.permute(0, 2, 3, 1)
        batch, h1, w1, _ = coords.shape
        out = []
        for i in range(self.num_levels):
            centroid = coords.reshape(batch * h1 * w1, 1, 1, 2) / 2 ** i
            corr = bilinear_sampler(self.corr_pyramid[i], centroid + self.delta.view(1, 2 * r + 1, 2 * r + 1, 2))
            out.append(corr.view(batch, h1, w1, -1))
        return torch.cat(out, dim=-1).permute(0, 3, 1, 2).contiguous().float()


# ---- local_pipeline/update.py -----------------------------------------------------------------------------------

class CNN_64(nn.Module):
    """Regresses the (2, 2, 2) corner update from a 64 x 64 correlation + flow volume (5 max-pools -> 2 x 2)."""

    def __init__(self, input_dim=256, init_dim=164):
        super().__init__()

        def block(cin):
            return nn.Sequential(nn.Conv2d(cin, input_dim, 3, padding=1, stride=1),
                                 nn.GroupNorm(num_groups=input_dim // 8, num_channels=input_dim), nn.ReLU(),
                                 nn.MaxPool2d(kernel_size=2, stride=2))
        self.layer1, self.layer2, self.layer3 = block(init_dim), block(input_dim), block(input_dim)
        self.layer4, self.layer5 = block(input_dim), block(input_dim)
        self.layer10 = nn.Sequential(nn.Conv2d(input_dim, input_dim, 3, padding=1, stride=1),
                                     nn.GroupNorm(num_groups=input_dim // 8, num_channels=input_dim),
                                     nn.ReLU(), nn.Conv2d(input_dim, 2, 1))

    def forward(self, x):
        return self.layer10(self.layer5(self.layer4(self.layer3(self.layer2(self.layer1(x))))))


# ---- UASTHN_demo.py ---------------------------------------------------------------------------------------------

class GMA(nn.Module):
    def __init__(self, corr_level, sz):
        super().__init__()
        if sz != 64 or corr_level not in (2, 4, 6):
            raise NotImplementedError(f"GMA: sz={sz}, corr_level={corr_level} not supported")
        self.cnn = CNN_64(128, init_dim=corr_level * 81 + 2)

    def forward(self, corr, flow):
        return self.cnn(torch.cat((corr, flow), dim=1))


def four_point_org(size, device, batch=1):
    """(batch, 2, 2, 2) corner coordinates of a size x size image (pixel centres 0 .. size - 1)."""
    fp = torch.zeros((batch, 2, 2, 2), device=device)
    fp[:, :, 0, 1] = torch.tensor([size - 1.0, 0.0], device=device)
    fp[:, :, 1, 0] = torch.tensor([0.0, size - 1.0], device=device)
    fp[:, :, 1, 1] = torch.tensor([size - 1.0, size - 1.0], device=device)
    return fp


class IHN(nn.Module):
    """Iterative homography network: correlation lookups -> 4-corner displacement updates."""

    def __init__(self, resize_width, corr_level):
        super().__init__()
        self.resize_width = resize_width
        self.fnet1 = BasicEncoderQuarter(output_dim=256, norm_fn="instance")
        self.update_block_4 = GMA(corr_level, resize_width // 4)
        self.register_buffer("imagenet_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("imagenet_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

    def get_flow_now_4(self, four_point):
        b, _, h, w = self.sz
        four_point = four_point / 4
        org = torch.zeros((b, 2, 2, 2), device=four_point.device)
        org[:, :, 0, 1] = torch.tensor([w - 1.0, 0.0], device=four_point.device)
        org[:, :, 1, 0] = torch.tensor([0.0, h - 1.0], device=four_point.device)
        org[:, :, 1, 1] = torch.tensor([w - 1.0, h - 1.0], device=four_point.device)
        src = org.flatten(2).permute(0, 2, 1).contiguous()
        dst = (org + four_point).flatten(2).permute(0, 2, 1).contiguous()
        H = tgm.get_perspective_transform(src, dst)
        n = self.resize_width // 4
        gy, gx = torch.meshgrid(torch.linspace(0, n - 1, steps=n), torch.linspace(0, n - 1, steps=n), indexing="ij")
        pts = torch.cat((gx.flatten()[None], gy.flatten()[None], torch.ones((1, n * n))), dim=0)
        pts = H.bmm(pts[None].repeat(H.shape[0], 1, 1).to(four_point.device))
        if torch.isnan(pts).any():
            raise KeyError("Some of transformed coords are NaN!")
        pts = pts[:, 0:2, :] / pts[:, 2:3, :]
        return torch.cat((pts[:, 0, :].reshape(b, w, h)[:, None], pts[:, 1, :].reshape(b, w, h)[:, None]), dim=1)

    def forward(self, image1, image2, iters_lev0=6, corr_level=2, corr_radius=4):
        image1 = (image1.contiguous() - self.imagenet_mean) / self.imagenet_std
        image2 = (image2.contiguous() - self.imagenet_mean) / self.imagenet_std
        fmap1, fmap2 = self.fnet1(image1).float(), self.fnet1(image2).float()
        corr_fn = CorrBlock(fmap1, fmap2, num_levels=corr_level, radius=corr_radius)
        N, _, H, W = image1.shape
        coords0 = coords_grid(N, H // 4, W // 4).to(image1.device)
        coords1 = coords_grid(N, H // 4, W // 4).to(image1.device)
        self.sz = fmap1.shape
        disp = torch.zeros((self.sz[0], 2, 2, 2), device=fmap1.device)
        preds = []
        for _ in range(iters_lev0):
            delta = self.update_block_4(corr_fn(coords1), coords1 - coords0)
            last = disp
            disp = disp + delta
            try:
                coords1 = self.get_flow_now_4(disp)
            except KeyError:                       # a degenerate update: keep the previous corners
                disp = last
                coords1 = self.get_flow_now_4(disp)
            preds.append(disp)
        return preds, disp


class UASTHN(nn.Module):
    """Two-stage model (coarse IHN on the whole satellite crop, fine IHN on the crop it points to) + CropTTA."""

    def __init__(self, model_config: dict):
        super().__init__()
        self.resize_width = int(model_config.get("resize_width", 256))
        self.database_size = int(model_config.get("database_size", 1536))
        self.corr_level = int(model_config.get("corr_level", 4))
        self.iters_lev0 = int(model_config.get("iters_lev0", 6))
        self.iters_lev1 = int(model_config.get("iters_lev1", 6))
        self.fine_padding = float(model_config.get("fine_padding", 0))
        self.netG = IHN(self.resize_width, self.corr_level)
        self.netG_fine = IHN(self.resize_width, 2)

    def _two_stage(self, sat, thermal):
        rw = self.resize_width
        image_1 = F.interpolate(sat, size=rw, mode="bilinear", align_corners=True, antialias=True)
        _, coarse = self.netG(image1=image_1, image2=thermal, iters_lev0=self.iters_lev0, corr_level=self.corr_level)
        crop, delta, flow_bbox = self._crop_for_refinement(sat, coarse)
        _, fine = self.netG_fine(image1=crop, image2=thermal, iters_lev0=self.iters_lev1)
        return fine * (delta / (self.database_size / rw)) + flow_bbox / (self.database_size / rw)

    def forward(self, sat, thermal):
        return self._two_stage(sat, thermal)

    def forward_with_uncertainty(self, sat, thermal, ue_num_crops=5, ue_shift=32, ue_shift_crops_types="grid"):
        """(four_pred (B, 2, 2, 2) of the uncropped thermal, std (B, 2, 2, 2) across the crops)."""
        device = sat.device
        B, C, Ht, Wt = thermal.shape
        _, _, Hs, Ws = sat.shape
        rw = self.resize_width
        rng = np.random.default_rng(seed=0)
        if ue_shift_crops_types == "grid":
            if not 2 <= ue_num_crops <= 5:
                raise NotImplementedError(f"grid CropTTA supports 2-5 crops, got {ue_num_crops}")
            xx, yy = np.meshgrid(np.linspace(0, ue_shift, 2), np.linspace(0, ue_shift, 2))
            xx, yy = xx.reshape(-1), yy.reshape(-1)
            idx = list(range(len(xx)))
            rng.shuffle(idx)
            idx = idx[:ue_num_crops - 1]
            sel_x, sel_y = list(xx[idx]), list(yy[idx])
        elif ue_shift_crops_types == "random":
            sel_x = [float(rng.integers(0, ue_shift)) for _ in range(ue_num_crops - 1)]
            sel_y = [float(rng.integers(0, ue_shift)) for _ in range(ue_num_crops - 1)]
        else:
            raise NotImplementedError(f"unknown CropTTA crop type {ue_shift_crops_types!r}")
        crop_w = float(rw - ue_shift)
        x_start = torch.tensor([0.0] + sel_x, dtype=torch.float32, device=device).repeat(B)
        y_start = torch.tensor([0.0] + sel_y, dtype=torch.float32, device=device).repeat(B)
        w = torch.tensor([float(rw)] + [crop_w] * (ue_num_crops - 1), dtype=torch.float32, device=device).repeat(B)
        n = B * ue_num_crops
        sat_rep = sat.unsqueeze(1).repeat(1, ue_num_crops, 1, 1, 1).view(n, C, Hs, Ws)
        th_rep = thermal.unsqueeze(1).repeat(1, ue_num_crops, 1, 1, 1).view(n, C, Ht, Wt)
        bbox_s = bbox_utils.bbox_generator(x_start, y_start, w, w)
        bbox_s_swap = torch.stack([bbox_s[:, 0], bbox_s[:, 1], bbox_s[:, 3], bbox_s[:, 2]], dim=1)
        org = four_point_org(rw, device, n)
        H_CTtoT = tgm.get_perspective_transform(bbox_s_swap, org.view(n, 2, 4).permute(0, 2, 1).contiguous())
        all_preds = self._two_stage(sat_rep, tgm.crop_and_resize(th_rep, bbox_s, (rw, rw)))
        # back from crop coordinates to the uncropped thermal (as in the source, one at a time)
        org1 = four_point_org(rw, device)
        rec = []
        for i in range(n):
            corners = all_preds[i:i + 1] + org1
            homo = torch.cat([corners.view(1, 2, 4), torch.ones(1, 1, 4, device=device)], dim=1)
            H_StoT = tgm.get_perspective_transform(bbox_s_swap[i:i + 1],
                                                   corners.view(1, 2, 4).permute(0, 2, 1).contiguous())
            t = H_StoT @ H_CTtoT[i:i + 1] @ torch.linalg.inv(H_StoT) @ homo
            rec.append((t[:, :2, :] / t[:, 2:, :]).view(1, 2, 2, 2) - org1)
        rec = torch.cat(rec, dim=0).view(B, ue_num_crops, 2, 2, 2)
        return rec[:, 0], torch.std(rec, dim=1)

    def _crop_for_refinement(self, sat, four_pred):
        device = four_pred.device
        rw, ds = self.resize_width, self.database_size
        alpha = ds / rw
        fp = four_pred + four_point_org(rw, device)
        x, y = fp[:, 0].clone(), fp[:, 1].clone()
        x[:, :, 0] = x[:, :, 0] * alpha
        x[:, :, 1] = (x[:, :, 1] + 1) * alpha
        y[:, 0, :] = y[:, 0, :] * alpha
        y[:, 1, :] = (y[:, 1, :] + 1) * alpha
        left, right = x.flatten(1).min(1)[0], x.flatten(1).max(1)[0]
        top, bottom = y.flatten(1).min(1)[0], y.flatten(1).max(1)[0]
        w = torch.stack([right - left, bottom - top], dim=1).max(1)[0] + 2 * self.fine_padding
        c = torch.stack([(left + right) / 2, (bottom + top) / 2], dim=1)
        tl = c - w[:, None] / 2
        bbox_s = bbox_utils.bbox_generator(tl[:, 0], tl[:, 1], w, w)
        delta = (w / rw).view(-1, 1, 1, 1)
        crop = tgm.crop_and_resize(sat, bbox_s, (rw, rw))
        bbox_s_swap = torch.stack([bbox_s[:, 0], bbox_s[:, 1], bbox_s[:, 3], bbox_s[:, 2]], dim=1)
        flow_bbox = bbox_s_swap.permute(0, 2, 1).view(-1, 2, 2, 2) - four_point_org(ds, device)
        return crop.detach(), delta.detach(), flow_bbox.detach()
