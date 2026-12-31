"""Training / validation pairs for the REGION fine-tune of XoFTR: synthetic frames of the reference map, built exactly like the fine stage's inputs.

    ds = RegionPairs(meta_rows, cfg, split="train")        # meta_rows: data/processed/ideaforge_syn_meta.parquet rows (SYN-TRAIN or SYN-VAL)
    item = ds[(i, uid)]                                     # image0 (1, Q, Q), image1 (1, R, R), valid0, H_0to1, id, kind, thermal (as geoloc.synth.train_data.TrainPairs)

Per item (seeded by the frame name and the draw number):
1. a candidate = the true position + an offset uniform in +-1 coarse cell (the cell of the frame's V6 level), a heading error uniform in +-rot_deg (the coarse rotation
   search's range): the query tile is `normalize_image(frame, phi1 + error, gsd, centre = candidate)` of the fine stage's frame (images_clahe/), the map tile is
   `PreparedMap.read` of the same box + the verify margin, both at the verify GSD, then `contrast_enhance` (CLAHE) as `check_tile` does, and with probability p_invert the
   query is inverted (the polarity hedge tries the inverted query too). Invalid query pixels take the tile mean, as the matcher is fed.
1b. thermal augmentation of the query photo pixels before CLAHE (`augment`).
2. the ground truth H_0to1 (query tile px -> map tile px, corner origin) from the TRUE pose and position of the synthetic frame (flat ground, as rendered), through the
   actual normalisation homography: inv(A_map) @ image_to_ground(K_prescaled, R_true, C_true) @ inv(H_view). It is exact for the frame, whatever the candidate and error.
3. the query is cropped / padded to `query_size`, the map tile to `ref_size` (around the true position), H follows.
"""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from rasterio import Affine
from torch.utils.data import Dataset

from geoloc.coarse.levels import choose_cell
from geoloc.geometry.crs import latlon_to_utm
from geoloc.geometry.homography import image_to_ground_homography
from geoloc.normalize import camera_pose, normalize_image, scaled_intrinsics
from geoloc.synth.pairs import seeded_rng
from geoloc.synth.train_data import augment_thermal, crop_or_pad
from geoloc.verify.verify import contrast_enhance, invert_polarity, to_gray, verify_margin

DEFAULTS = {"query_size": 384, "ref_size": 512, "rot_deg": 4.0, "p_invert": 0.5, "offset_cells": 1.0, "full": False, "augment": True}


def gt_homography(view_H: np.ndarray, K_pre: np.ndarray, R_true: np.ndarray, C_true, map_transform: Affine) -> np.ndarray:
    """Query tile px -> map tile px (corner origin): tile -> (inverse of the view homography) pre-scaled photo px -> ground of the TRUE pose -> the map tile's pixels."""
    A_map = np.array(map_transform).reshape(3, 3)                     # map tile px -> UTM
    Hg = image_to_ground_homography(K_pre, R_true, C_true)            # pre-scaled photo px -> ground (E, N)
    H = np.linalg.inv(A_map) @ Hg @ np.linalg.inv(view_H)
    return H / H[2, 2]


def build_pair(row, img: np.ndarray, cam: dict, pmap, vcfg: dict, rng: np.random.Generator, ccfg: dict, gsd: float, **kw) -> dict:
    """One augmented verification pair (numpy; see the module doc). row: a meta row (phi1, agl, lat, lon, ...); img: the fine stage's RGB frame."""
    c = {**DEFAULTS, **kw}
    epsg = pmap.epsg
    te, tn, _ = latlon_to_utm(float(row.lat), float(row.lon), epsg=epsg)
    cell = float(choose_cell(float(row.agl), cam, ccfg, 14))
    off = rng.uniform(-c["offset_cells"] * cell, c["offset_cells"] * cell, 2)
    rot = float(rng.uniform(-c["rot_deg"], c["rot_deg"]))
    cand = (float(te + off[0]), float(tn + off[1]))
    r_aug = row.copy()
    r_aug["phi1"] = float(row.phi1) + rot
    nv = normalize_image(img, r_aug, cam, gsd, epsg, centre_en=cand)
    m = verify_margin(cell, vcfg)
    t, w, h = nv.transform, nv.image.shape[1], nv.image.shape[0]
    win = pmap.read((t.c - m, t.f - h * gsd - m, t.c + w * gsd + m, t.f + m), gsd)
    q, valid, mp = to_gray(nv.image), nv.valid, to_gray(win.data)
    if c["augment"]:       # the generator simulates no real-camera effects: gain / gamma, noise, blur, column stripes (the original recipe's augmentation; inversion is the hedge below)
        q = augment_thermal(q, valid, rng, p_invert=0.0)
    q = contrast_enhance(q, valid, vcfg)
    mp = contrast_enhance(mp, win.valid, vcfg)
    inverted = bool(rng.random() < c["p_invert"])
    if inverted:
        q = invert_polarity(q, valid)
    fill = int(round(float(q[valid].mean()))) if valid.any() else 128
    q = q.copy()
    q[~valid] = fill
    # ground truth: the TRUE pose and position of the frame
    K, R_true, C_true = camera_pose(row, cam, epsg, nv.src_size, centre_en=(float(te), float(tn)))
    K_pre = scaled_intrinsics(K, nv.pre_size[0] / nv.src_size[0], nv.pre_size[1] / nv.src_size[1])
    H = gt_homography(nv.view.H, K_pre, R_true, C_true, win.transform)
    if c["full"]:      # validation: the whole tiles, as the fine stage feeds the matcher (no crop / pad)
        return {"q": q, "valid": valid, "ref": mp, "ref_valid": win.valid, "H": H, "centre_px": nv.centre_px, "inverted": inverted, "rot_deg": rot, "offset_m": off, "cell_m": cell}
    q, valid, H = crop_or_pad(q, valid, H, c["query_size"], mp.shape, fill, rng)
    # the map tile: a ref_size window around where the query centre lands
    ctr = H @ np.array([c["query_size"] / 2, c["query_size"] / 2, 1.0])
    cx, cy = ctr[0] / ctr[2], ctr[1] / ctr[2]
    S = c["ref_size"]
    x0 = int(np.clip(round(cx - S / 2), 0, max(mp.shape[1] - S, 0)))
    y0 = int(np.clip(round(cy - S / 2), 0, max(mp.shape[0] - S, 0)))
    ref = np.full((S, S), int(round(float(mp.mean()))), np.uint8)
    crop = mp[y0:y0 + S, x0:x0 + S]
    ref[:crop.shape[0], :crop.shape[1]] = crop
    H = np.array([[1.0, 0, -x0], [0, 1.0, -y0], [0, 0, 1.0]]) @ H
    return {"q": q, "valid": valid, "ref": ref, "H": H, "inverted": inverted, "rot_deg": rot, "offset_m": off, "cell_m": cell}


class RegionPairs(Dataset):
    def __init__(self, meta: pd.DataFrame, cfg: dict, pmap, cam: dict, image_dir="data/processed/ideaforge_syn/images_clahe", **kw):
        self.meta = meta.reset_index(drop=True)
        self.cfg, self.pmap, self.cam, self.dir, self.kw = cfg, pmap, cam, Path(image_dir), kw
        self.vcfg = {**cfg["verify"], "contrast": "clahe"}
        self.gsd = float(cfg["verify"]["gsd_m"])
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.meta)

    def __getitem__(self, item) -> dict:
        idx, uid = item if isinstance(item, tuple) else (item, None)
        row = self.meta.iloc[idx]
        rng = seeded_rng(row["filename"], f"ep{self.epoch}" if uid is None else f"u{uid}")
        img = cv2.imread(str(self.dir / row["filename"]))[:, :, ::-1].copy()
        p = build_pair(row, img, self.cam, self.pmap, self.vcfg, rng, self.cfg["coarse"], self.gsd, **self.kw)
        return {"image0": torch.from_numpy(p["q"]).float().div(255.0)[None], "image1": torch.from_numpy(p["ref"]).float().div(255.0)[None],
                "valid0": torch.from_numpy(p["valid"]), "H_0to1": torch.from_numpy(p["H"]).float(), "id": row["filename"], "kind": "region", "thermal": "ir"}
