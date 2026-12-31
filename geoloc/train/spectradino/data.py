"""IR-500K pairs for SpectraDINO-T: index, val split, source weights, paired augmentation, batches.

Layout (the Kaggle dataset): <root>/rgb/<stem>.jpg, <root>/ir/<stem>.jpg (IR 1-channel), same
stem, same size per pair; <root>/manifest.csv with columns stem, source, orig_w, orig_h, w, h, error.
The source of a pair is read from the stem prefix (visdrone, DUTUAV, AVIID: aerial; LLVIP:
elevated surveillance; FLIR, MSRS: street level); the manifest's `source` column is the fallback.

What a training sample is
- Geometry is drawn once and applied identically to the RGB and the IR image: random rotation
  0-360 deg (a nadir view has no "up"), scale 0.6-1.4, flip, a random window position.
- Photometric changes are applied to the IR only, before the geometry: a random percentile stretch,
  gamma, gain/bias, blur, noise (they mimic per-frame gain and contrast differences between thermal
  cameras; DJI JPEGs are already stretched per frame to 8 bit), optional polarity inversion.
- Pixels that come from outside the image (rotation, small images) are marked invalid. The area is
  filled with geoloc.coarse.query.fill_empty(..., "pushpull"), the same function that fills the
  query canvas in the pipeline, and the patches that are mostly padding (query_cell_valid, the
  pipeline's rule: >= min_valid_frac real pixels) are excluded from the loss and from validation.
- The crop (what the student sees) is a multiple of 14 px per side, non-square allowed. Its size
  is drawn per batch from `crop_sizes` (all samples of a batch share it: the sampler caps it to the
  largest multiple of 14 that fits the smallest image of the batch).
- teacher_context "crop": the teacher sees the same crop. "full": the teacher sees a larger window
  of the augmented RGB (context_px, default 518 = the map tile size) that contains the crop at a
  patch-aligned offset, and the loss uses its tokens under the crop.
"""

import hashlib
import math
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from geoloc.coarse.query import fill_empty, query_cell_valid

SOURCES = ("visdrone", "DUTUAV", "AVIID", "LLVIP", "FLIR", "MSRS")
AERIAL = ("visdrone", "DUTUAV", "AVIID")
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")
PATCH = 14


# ---- index and split -------------------------------------------------------------------------

def source_of(stem: str, fallback: str | None = None) -> str:
    low = str(stem).lower()
    for s in SOURCES:
        if low.startswith(s.lower()):
            return s
    return fallback if fallback else "other"


def _files_by_stem(folder: Path) -> dict:
    return {Path(f).stem: f for f in os.listdir(folder) if f.lower().endswith(IMG_EXT)}


def build_index(root) -> pd.DataFrame:
    """One row per usable pair: stem, source, w, h, rgb (file name), ir (file name).
    Rows with a manifest `error`, or with a missing file in either folder, are dropped."""
    root = Path(root)
    rgb, ir = _files_by_stem(root / "rgb"), _files_by_stem(root / "ir")
    man_path = root / "manifest.csv"
    if man_path.exists():
        m = pd.read_csv(man_path, dtype={"stem": str})
        if "error" in m.columns:
            m = m[m["error"].isna() | (m["error"].astype(str).str.strip() == "")]
        if "w" not in m.columns and "orig_w" in m.columns:
            m = m.rename(columns={"orig_w": "w", "orig_h": "h"})
        fb = m["source"] if "source" in m.columns else pd.Series([None] * len(m), index=m.index)
        df = pd.DataFrame({"stem": m["stem"].astype(str).to_numpy(), "w": m["w"].astype(int).to_numpy(),
                           "h": m["h"].astype(int).to_numpy(),
                           "fallback": fb.to_numpy()})
    else:
        from PIL import Image
        stems = sorted(set(rgb) & set(ir))
        wh = [Image.open(root / "rgb" / rgb[s]).size for s in stems]
        df = pd.DataFrame({"stem": stems, "w": [a for a, _ in wh], "h": [b for _, b in wh],
                           "fallback": None})
    df = df[df["stem"].isin(rgb.keys() & ir.keys())].copy()
    df["source"] = [source_of(s, f if isinstance(f, str) else None)
                    for s, f in zip(df["stem"], df["fallback"])]
    df["rgb"] = df["stem"].map(rgb)
    df["ir"] = df["stem"].map(ir)
    return df.drop(columns="fallback").sort_values("stem").reset_index(drop=True)


def is_val(stem: str, frac: float, seed: int = 0) -> bool:
    """Deterministic: ~frac of the stems of every source (a hash of the stem, never random per run)."""
    h = int(hashlib.md5(f"{seed}:{stem}".encode()).hexdigest()[:8], 16) / 2 ** 32
    return h < frac


def split_index(df: pd.DataFrame, val_frac: float = 0.03, seed: int = 0):
    v = np.array([is_val(s, val_frac, seed) for s in df["stem"]])
    return df[~v].reset_index(drop=True), df[v].reset_index(drop=True)


def sampling_weights(df: pd.DataFrame, source_weights: dict) -> np.ndarray:
    """Per-image sampling weight = the weight of its source (default 1; a source with 0 is never drawn)."""
    return np.array([float(source_weights.get(s, 1.0)) for s in df["source"]])


def describe_sampling(df: pd.DataFrame, weights: np.ndarray) -> pd.DataFrame:
    """Per source: images, weight and the share of draws it gets (n * weight / sum)."""
    g = pd.DataFrame({"source": df["source"], "w": weights}).groupby("source")
    out = pd.DataFrame({"images": g.size(), "weight": g["w"].first()})
    out["share"] = out["images"] * out["weight"] / (out["images"] * out["weight"]).sum()
    return out


def fit_crop(w: int, h: int, size_h: int, size_w: int | None = None) -> tuple[int, int]:
    """(crop_h, crop_w): the drawn size, or the largest multiple of 14 that fits the image."""
    size_w = size_h if size_w is None else size_w
    return (max(PATCH, min(size_h, h // PATCH * PATCH)), max(PATCH, min(size_w, w // PATCH * PATCH)))


# ---- augmentation ----------------------------------------------------------------------------

def photometric_ir(g: np.ndarray, rng: np.random.Generator, pc: dict, invert_p: float = 0.0) -> np.ndarray:
    """IR photometric augmentation. g float32 in [0, 1] (H, W) -> uint8 (8-bit like the real JPEGs).
    pc: probabilities and ranges (configs/spectradino_t.yaml data.photometric)."""
    g = g.astype(np.float32)
    if rng.random() < pc["p_stretch"]:            # random percentile stretch
        lo, hi = np.percentile(g, [rng.uniform(*pc["stretch_lo"]), rng.uniform(*pc["stretch_hi"])])
        g = np.clip((g - lo) / max(hi - lo, 1e-3), 0, 1)
    if rng.random() < pc["p_gamma"]:
        g = np.power(np.clip(g, 0, 1), math.exp(rng.uniform(math.log(pc["gamma"][0]), math.log(pc["gamma"][1]))))
    if rng.random() < pc["p_contrast"]:           # gain and bias
        g = (g - 0.5) * rng.uniform(*pc["gain"]) + 0.5 + rng.uniform(-pc["bias"], pc["bias"])
    if rng.random() < pc["p_blur"]:
        g = cv2.GaussianBlur(g, (0, 0), rng.uniform(*pc["blur_sigma"]))
    if rng.random() < pc["p_noise"]:
        g = g + rng.normal(0.0, rng.uniform(0, pc["noise_sigma"]), g.shape).astype(np.float32)
    g = np.clip(g, 0, 1)
    if invert_p > 0 and rng.random() < invert_p:
        g = 1.0 - g
    return np.clip(np.rint(g * 255), 0, 255).astype(np.uint8)


def sample_affine(rng: np.random.Generator, src_wh, win_hw, scale_range, rotate: bool, flip: bool,
                  centre_margin: float = 0.15) -> np.ndarray:
    """2x3 matrix mapping source pixels to window pixels: random centre inside the source, scale,
    rotation, optional flip, window centre = that point."""
    W, H = src_wh
    Hw, Ww = win_hw
    s = math.exp(rng.uniform(math.log(scale_range[0]), math.log(scale_range[1])))
    th = rng.uniform(0, 2 * math.pi) if rotate else 0.0
    fx = -1.0 if (flip and rng.random() < 0.5) else 1.0
    cx, cy = rng.uniform(W * centre_margin, W * (1 - centre_margin)), rng.uniform(H * centre_margin, H * (1 - centre_margin))
    A = s * np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]]) @ np.diag([fx, 1.0])
    t = np.array([Ww / 2.0, Hw / 2.0]) - A @ np.array([cx, cy])
    return np.hstack([A, t[:, None]])


def centred_affine(src_wh, win_hw) -> np.ndarray:
    """Identity geometry with the window centred on the source (validation)."""
    W, H = src_wh
    Hw, Ww = win_hw
    return np.array([[1.0, 0.0, Ww / 2.0 - W / 2.0], [0.0, 1.0, Hw / 2.0 - H / 2.0]])


def warp(img: np.ndarray, M: np.ndarray, win_hw) -> np.ndarray:
    Hw, Ww = win_hw
    return cv2.warpAffine(img, M, (Ww, Hw), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


# ---- dataset ---------------------------------------------------------------------------------

class PairDataset(Dataset):
    """Indexed by (row, crop_h, crop_w). train=True augments; train=False is a deterministic centred crop.

    Returns a dict: rgb uint8 (3, Hw, Ww) (the teacher's window), ir uint8 (1, ch, cw) (the student's
    crop), patch_valid bool (ch/14, cw/14), valid bool (ch, cw) real-image pixels of the crop, off int64 (2,) the crop's patch offset in the window
    (0, 0 with teacher_context "crop"), src int (index into SOURCES + other), idx int.
    """

    def __init__(self, df: pd.DataFrame, root, dcfg: dict, train: bool = True, seed: int = 0):
        self.df, self.root, self.cfg, self.train, self.seed = df.reset_index(drop=True), Path(root), dcfg, train, seed
        self.rgb = (self.root / "rgb" / self.df["rgb"]).astype(str).to_numpy()
        self.ir = (self.root / "ir" / self.df["ir"]).astype(str).to_numpy()
        names = list(SOURCES) + ["other"]
        self.src_id = np.array([names.index(s) if s in names else len(SOURCES) for s in self.df["source"]])
        self._n = 0

    def __len__(self):
        return len(self.df)

    def read(self, i: int):
        rgb = cv2.imread(self.rgb[i], cv2.IMREAD_COLOR)
        ir = cv2.imread(self.ir[i], cv2.IMREAD_GRAYSCALE)
        if rgb is None or ir is None:
            raise FileNotFoundError(self.rgb[i] if rgb is None else self.ir[i])
        rgb = np.ascontiguousarray(rgb[:, :, ::-1])
        if ir.shape != rgb.shape[:2]:
            ir = cv2.resize(ir, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
        return rgb, ir

    def _rng(self):
        self._n += 1
        return np.random.default_rng((torch.initial_seed() + 7919 * self._n + self.seed) % 2 ** 32)

    def __getitem__(self, key):
        i, ch, cw = (int(k) for k in key)
        rgb, ir = self.read(i)
        H, W = rgb.shape[:2]
        ch, cw = fit_crop(W, H, ch, cw)
        cfg = self.cfg
        full = cfg.get("teacher_context", "crop") == "full"
        ctx = int(cfg.get("context_px", 518))
        if full:
            Hw, Ww = max(ch, ctx // PATCH * PATCH), max(cw, ctx // PATCH * PATCH)
        else:
            Hw, Ww = ch, cw
        rng = self._rng() if self.train else None
        tries = int(cfg.get("max_tries", 3)) if self.train else 1
        for _ in range(tries):
            if self.train:
                oy = int(rng.integers(0, (Hw - ch) // PATCH + 1)) * PATCH
                ox = int(rng.integers(0, (Ww - cw) // PATCH + 1)) * PATCH
                M = sample_affine(rng, (W, H), (Hw, Ww), cfg["scale_range"], cfg.get("rotate", True),
                                  cfg.get("flip", True))
            else:
                oy, ox = (Hw - ch) // 2 // PATCH * PATCH, (Ww - cw) // 2 // PATCH * PATCH
                M = centred_affine((W, H), (Hw, Ww))
            valid_win = warp(np.full((H, W), 255, np.uint8), M, (Hw, Ww)) >= 128
            valid_crop = valid_win[oy:oy + ch, ox:ox + cw]
            if valid_crop.mean() >= float(cfg.get("min_crop_valid", 0.5)):
                break
        ir_u8 = photometric_ir(ir.astype(np.float32) / 255.0, rng, cfg["photometric"],
                               float(cfg.get("invert_p", 0.0))) if self.train else ir
        ir_win = warp(ir_u8, M, (Hw, Ww))[oy:oy + ch, ox:ox + cw]
        rgb_win = warp(rgb, M, (Hw, Ww))
        ir_f = fill_empty(np.repeat(ir_win[..., None], 3, axis=2), valid_crop, "pushpull")[..., 0]
        rgb_f = fill_empty(rgb_win, valid_win, "pushpull")
        pv = query_cell_valid(valid_crop, PATCH, float(cfg.get("min_valid_frac", 0.5)))
        return {"rgb": torch.from_numpy(np.ascontiguousarray(rgb_f.transpose(2, 0, 1))),
                "ir": torch.from_numpy(np.ascontiguousarray(ir_f))[None],
                "patch_valid": torch.from_numpy(pv), "valid": torch.from_numpy(valid_crop),
                "off": torch.tensor([oy // PATCH, ox // PATCH]),
                "src": int(self.src_id[i]), "idx": i}


def collate(batch: list) -> dict:
    out = {k: torch.stack([b[k] for b in batch]) for k in ("rgb", "ir", "patch_valid", "valid", "off")}
    out["src"] = torch.tensor([b["src"] for b in batch])
    out["idx"] = torch.tensor([b["idx"] for b in batch])
    return out


# ---- batches ---------------------------------------------------------------------------------

class MixedSizeBatchSampler:
    """Endless stream of batches [(row, crop_h, crop_w), ...]: rows drawn with replacement by source
    weight; the crop size is drawn per batch from `crop_sizes` (a fraction `nonsquare_p` of the
    batches get a non-square crop) and capped so it fits the smallest image of the batch.
    Each rank (DDP) has its own stream; `seed` should include the resume step."""

    def __init__(self, df: pd.DataFrame, weights: np.ndarray, batch_size: int, crop_sizes, nonsquare_p: float,
                 seed: int = 0, rank: int = 0):
        w = np.asarray(weights, float)
        if w.sum() <= 0:
            raise ValueError("all sampling weights are 0")
        self.p, self.w_px, self.h_px = w / w.sum(), df["w"].to_numpy(), df["h"].to_numpy()
        self.bs, self.sizes, self.nonsq = int(batch_size), [int(s) for s in crop_sizes], float(nonsquare_p)
        self.rng = np.random.default_rng([int(seed), int(rank)])

    def draw(self) -> list:
        idx = self.rng.choice(len(self.p), self.bs, p=self.p)
        s = int(self.rng.choice(self.sizes))
        ch = cw = s
        if self.rng.random() < self.nonsq:
            a = int(round(s * self.rng.uniform(0.6, 1.0) / PATCH)) * PATCH
            ch, cw = (s, max(PATCH * 2, a)) if self.rng.random() < 0.5 else (max(PATCH * 2, a), s)
        ch = min(ch, int(self.h_px[idx].min()) // PATCH * PATCH)
        cw = min(cw, int(self.w_px[idx].min()) // PATCH * PATCH)
        return [(int(i), max(ch, PATCH), max(cw, PATCH)) for i in idx]

    def __iter__(self):
        while True:
            yield self.draw()


def worker_init(_):
    cv2.setNumThreads(0)


def make_loader(ds: PairDataset, sampler, num_workers: int, pin: bool = True):
    return torch.utils.data.DataLoader(ds, batch_sampler=sampler, num_workers=num_workers, collate_fn=collate,
                                       pin_memory=pin and torch.cuda.is_available(),
                                       worker_init_fn=worker_init, persistent_workers=num_workers > 0)
