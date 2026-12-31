"""Training data for matcher fine-tuning: synthetic thermal <-> satellite pairs as the fine stage sees them.

    df = load_split("configs/splits_visloc_synthetic.yaml", "train")
    ds = TrainPairs(df, vcfg)                                # vcfg: config `verify` (the CLAHE settings)
    loader = DataLoader(ds, batch_size=8, sampler=make_sampler(df, seed=0), num_workers=4)
    ds.set_epoch(e)                                          # a new residual rotation / scale error per epoch

Per sample (everything seeded by the sample id and the epoch, so a run is reproducible):
1. day or night thermal (50/50); the query rotated north-up and scaled to the reference GSD with a random residual
   error (rotation U(-rot_err_deg, +), scale x U(1 -+ scale_err)), as geoloc.synth.pairs.normalise_pair;
2. thermal augmentation on the photo pixels: polarity inversion (p_invert), gain, gamma, noise, blur, column stripes
   (the generator simulates none of the real camera's effects);
3. CLAHE on both images and the invalid query pixels filled with the tile mean, exactly as the fine stage feeds a
   matcher (verify.contrast: clahe; the network normalises each image by its own mean and std);
4. a tile larger than `query_size` is cropped around a photo pixel that lands inside the reference, a smaller one is
   padded on the right / bottom with the fill value; H_0to1 follows.
Returns image0 (1, Q, Q) and image1 (1, R, R) in [0, 1], valid0 (Q, Q) bool (photo pixels), H_0to1 (3, 3) float32
(query px -> reference px, corner-origin), and id / kind / thermal.
"""

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

from geoloc.synth.pairs import KINDS, apply_h, normalise_pair, read_sample, seeded_rng
from geoloc.verify.verify import contrast_enhance

DEFAULTS = {"query_size": 384, "rot_err_deg": 8.0, "scale_err": 0.10, "p_invert": 0.2}


def sample_weights(df: pd.DataFrame, t2: float = 4.0, fine: float = 2.0, fine_gsd_m: float = 1.5) -> np.ndarray:
    """Sampling weights: real UAV photos (T2_drone) x4, satellite crops at `fine_gsd_m` m/px or finer x2, else 1."""
    w = np.ones(len(df))
    w[(df["gsd_m"].to_numpy() <= fine_gsd_m)] = fine
    w[(df["kind"] == "T2_drone").to_numpy()] = t2
    return w


def make_sampler(df: pd.DataFrame, seed: int = 0, n: int | None = None) -> WeightedRandomSampler:
    g = torch.Generator()
    g.manual_seed(seed)
    return WeightedRandomSampler(torch.as_tensor(sample_weights(df)), n or len(df), replacement=True, generator=g)


def epoch_batches(df: pd.DataFrame, seed: int, epoch: int, bs: int, n: int | None = None, start: int = 0) -> list:
    """The batches of one epoch as lists of (row index, draw number): weighted draws with replacement, deterministic in
    (seed, epoch), so a resumed run continues at batch `start` of the same epoch. Pass to DataLoader(batch_sampler=...)."""
    n = n or len(df)
    g = torch.Generator()
    g.manual_seed(seed * 100003 + epoch)
    idx = torch.multinomial(torch.as_tensor(sample_weights(df)), n, replacement=True, generator=g).tolist()
    uid0 = epoch * n
    batches = [[(idx[i + k], uid0 + i + k) for k in range(bs)] for i in range(0, n - bs + 1, bs)]
    return batches[start:]


def augment_thermal(q: np.ndarray, valid: np.ndarray, rng: np.random.Generator, p_invert: float = 0.2) -> np.ndarray:
    """Thermal-camera style changes on the photo pixels of the 8-bit query (invalid pixels are left alone)."""
    x = q.astype(np.float32)
    if rng.random() < p_invert:
        x[valid] = 255.0 - x[valid]
    x = 255.0 * (x / 255.0) ** rng.uniform(0.7, 1.5) * rng.uniform(0.7, 1.3)            # gamma, gain
    if rng.random() < 0.3:
        s = rng.uniform(0.3, 1.0)
        x = cv2.GaussianBlur(x, (0, 0), s)
    x = x + rng.normal(0.0, rng.uniform(0.0, 6.0), x.shape)
    if rng.random() < 0.3:                                                              # column-stripe noise
        x = x + np.clip(rng.normal(0.0, 3.0, (1, x.shape[1])), -6, 6)
    out = q.copy()
    out[valid] = np.clip(x[valid], 0, 255).astype(np.uint8)
    return out


def crop_or_pad(q: np.ndarray, valid: np.ndarray, H: np.ndarray, size: int, ref_hw: tuple, fill: int,
                rng: np.random.Generator):
    """(q, valid, H) of exactly size x size. A larger tile is cropped around a random photo pixel that H maps inside the
    reference; a smaller one is padded right / bottom with `fill` (invalid)."""
    h, w = q.shape
    x0 = y0 = 0
    if max(h, w) > size:
        ys, xs = np.nonzero(valid[::8, ::8])
        pts = np.stack([xs * 8 + 0.5, ys * 8 + 0.5], 1).astype(float)
        if len(pts):
            m = apply_h(H, pts)
            inside = (m[:, 0] > 0) & (m[:, 0] < ref_hw[1]) & (m[:, 1] > 0) & (m[:, 1] < ref_hw[0])
            if inside.any():
                cx, cy = pts[rng.choice(np.nonzero(inside)[0])]
            else:
                cx, cy = w / 2, h / 2
        else:
            cx, cy = w / 2, h / 2
        x0 = int(np.clip(round(cx - size / 2), 0, max(w - size, 0)))
        y0 = int(np.clip(round(cy - size / 2), 0, max(h - size, 0)))
    qc, vc = q[y0:y0 + size, x0:x0 + size], valid[y0:y0 + size, x0:x0 + size]
    out_q = np.full((size, size), fill, np.uint8)
    out_v = np.zeros((size, size), bool)
    out_q[:qc.shape[0], :qc.shape[1]] = qc
    out_v[:vc.shape[0], :vc.shape[1]] = vc
    T = np.array([[1.0, 0, x0], [0, 1.0, y0], [0, 0, 1.0]])
    return out_q, out_v, H @ T


class TrainPairs(Dataset):
    def __init__(self, df: pd.DataFrame, vcfg: dict, thermal=KINDS, augment: bool = True, **cfg):
        self.df = df.reset_index(drop=True)
        self.vcfg = {**vcfg, "contrast": "clahe"}
        self.thermal, self.augment = tuple(thermal), augment
        self.cfg = {**DEFAULTS, **cfg}
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, item) -> dict:
        """item: a row index, or (row index, draw number) so the same row drawn twice gets different augmentation."""
        idx, uid = item if isinstance(item, tuple) else (item, None)
        c, row = self.cfg, self.df.iloc[idx]
        salt = f"ep{self.epoch}" if uid is None else f"u{uid}"
        rng = seeded_rng(row["id"], salt + "aug")
        th = self.thermal[int(rng.integers(len(self.thermal)))]
        p = normalise_pair(read_sample(row, th), c["rot_err_deg"], c["scale_err"], salt)
        q = augment_thermal(p.query, p.valid, rng, c["p_invert"]) if self.augment else p.query
        q = contrast_enhance(q, p.valid, self.vcfg)
        ref = contrast_enhance(p.ref, np.ones(p.ref.shape, bool), self.vcfg)
        fill = int(round(float(q[p.valid].mean()))) if p.valid.any() else 128
        q = q.copy()
        q[~p.valid] = fill
        q, valid, H = crop_or_pad(q, p.valid, p.H_n2r, c["query_size"], ref.shape, fill, rng)
        return {"image0": torch.from_numpy(q).float().div(255.0)[None],
                "image1": torch.from_numpy(ref).float().div(255.0)[None],
                "valid0": torch.from_numpy(valid), "H_0to1": torch.from_numpy(H).float(),
                "id": row["id"], "kind": row["kind"], "thermal": th}
