"""PyTorch Dataset over the refinement shards (geoloc.refine.convert).

    ds = RefineDataset(root, split="train", subset="all", k=5.0, augment=True)
    ds.set_epoch(e)                                 # per-epoch draws; k may be a callable epoch -> k (curriculum hook)
    dl = DataLoader(ds, batch_size=16, num_workers=4, collate_fn=collate)

One example (dict):
  thermal    (1, H, W) float32 in [0, 1]: geoloc.io.frame_prep.prepare_frame(raw, K, dist, K_new, serve.stretch_percentiles, "clahe",
             serve.clahe) / 255 (the pipeline's fine frame: undistorted to K_new, min-max + CLAHE), then the augmentations
  map        (1, 512, 512) float32 in [0, 1]: a 512 x 512 crop of the stored 640 x 640 patch, centred (to the nearest pixel, clamped
             inside the patch) on the footprint centre of the PERTURBED initial pose (as inference centres its tile on the PnP pose), then
             the optional GSD coarsening, geoloc.verify.verify.contrast_enhance(crop, crop > 0, verify cfg) / 255 (the pipeline's tile
             contrast: CLAHE) and the photometric augmentations; map_valid (1, 512, 512) bool
  crop_xy    (2,) int: the crop's top-left pixel in the 640 patch; crop_origin_en (2,) float64: its top-left corner (E, N), EPSG:32642;
             crop_clamped: the window had to be moved to stay inside the patch. Crop georeference = (crop_origin_en, gsd), north-up.
  rays       (H, W, 3) float32 camera rays (x, y, 1) of the prepared frame (K_new), one cached array
  R_true, C_true        (3, 3), (3,): camera -> ENU rotation; camera centre in CROP metres (e, n from the crop centre, height above z = 0)
  R_init, C_init        the perturbed initial pose of this call: position uniform in a disc of radius k sigma, height x U(1 - 0.05, 1 + 0.05),
                        pitch and roll + U(-2, 2) deg, yaw + U(-3, 3) deg (cfg PerturbConfig)
  gsd, sigma, alt, K_new, key (str), dataset (int)
Draws: numpy default_rng([seed, epoch, index]) per call, so an epoch is reproducible and every epoch differs.
The configs (serve.clahe, serve.stretch_percentiles, verify.contrast / clahe) are read from configs/serve/r3.yaml (the served settings).
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from geoloc.refine import geometry as G

REPO = Path(__file__).resolve().parents[2]


@dataclass
class PerturbConfig:
    k: float = 5.0                    # position radius in sigma (or a callable epoch -> k)
    alt_frac: float = 0.05
    pitch_deg: float = 2.0
    roll_deg: float = 2.0
    yaw_deg: float = 3.0


@dataclass
class AugmentConfig:
    polarity_p: float = 0.5
    gamma: tuple = (0.7, 1.4)
    noise_std: tuple = (0.0, 0.03)
    blur_p: float = 0.3
    blur_sigma: tuple = (0.3, 1.2)
    map_gamma: tuple = (0.8, 1.25)
    map_contrast: tuple = (0.8, 1.2)
    map_offset: tuple = (-0.08, 0.08)
    coarsen_p: float = 0.3
    coarsen_to_m: tuple = (1.2, 2.0)


@dataclass
class LoaderSettings:
    perturb: PerturbConfig = field(default_factory=PerturbConfig)
    augment: AugmentConfig = field(default_factory=AugmentConfig)
    serve_cfg: str = "configs/serve/r3.yaml"


def served_settings(path) -> dict:
    import yaml
    c = yaml.safe_load(open(REPO / path if not Path(path).is_absolute() else path))
    return {"pct": tuple(c["serve"].get("stretch_percentiles", (1, 99))), "clahe": c["serve"].get("clahe"),
            "verify": {"contrast": c["verify"].get("contrast", "none"), "clahe": c["verify"].get("clahe")}}


def perturb(rng, pose: dict, sigma: float, pc: PerturbConfig, k: float) -> tuple:
    """(R_init, C_init, draws) of one call."""
    r = k * sigma * np.sqrt(rng.uniform())
    a = rng.uniform(0, 2 * np.pi)
    s = rng.uniform(1 - pc.alt_frac, 1 + pc.alt_frac)
    dy, dp, dr = rng.uniform(-pc.yaw_deg, pc.yaw_deg), rng.uniform(-pc.pitch_deg, pc.pitch_deg), rng.uniform(-pc.roll_deg, pc.roll_deg)
    C = np.asarray(pose["C_patch_m"], float)
    C_init = np.array([C[0] + r * np.cos(a), C[1] + r * np.sin(a), C[2] * s])
    R_init = G.rotation(pose["yaw_deg"] + dy, pose["pitch_deg"] + dp, pose["roll_deg"] + dr, pose["grid_convergence_deg"])
    return R_init, C_init, {"dr_m": r, "alt_scale": s, "dyaw": dy, "dpitch": dp, "droll": dr}


class RefineDataset:
    """Map-style dataset over the shards in root/shards (index root/index.parquet: key, part, offset, size, shard; examples root/examples.parquet)."""

    def __init__(self, root, split: str | None = None, subset: str = "all", settings: LoaderSettings | None = None, augment: bool = True,
                 seed: int = 0):
        import torch  # noqa: F401  (fail early when torch is missing)
        self.root = Path(root)
        self.settings = settings or LoaderSettings()
        ex = pd.read_parquet(self.root / "examples.parquet")
        if split is not None:
            ex = ex[ex.split == split]
        if subset == "clean":
            ex = ex[ex.in_clean]
        elif subset != "all":
            raise ValueError(f"subset must be all or clean, got {subset!r}")
        self.examples = ex.reset_index(drop=True)
        idx = pd.read_parquet(self.root / "index.parquet")
        self.where = {(k, p): (s, o, z) for k, p, s, o, z in idx[["key", "part", "shard", "offset", "size"]].itertuples(index=False)}
        self.augment, self.seed, self.epoch = augment, int(seed), 0
        self.served = served_settings(self.settings.serve_cfg)
        self._rays = {}
        self._border = {}
        self._files = {}

    def __len__(self) -> int:
        return len(self.examples)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def k(self) -> float:
        k = self.settings.perturb.k
        return float(k(self.epoch) if callable(k) else k)

    def _read(self, key: str, part: str) -> bytes:
        shard, off, size = self.where[key, part]
        f = self._files.get(shard)
        if f is None:                                 # one handle per worker process
            f = self._files[shard] = open(self.root / "shards" / shard, "rb")
        f.seek(off)
        return f.read(size)

    def rays(self, K_new: np.ndarray, w: int, h: int) -> np.ndarray:
        key = (K_new.tobytes(), w, h)
        if key not in self._rays:
            self._rays[key] = G.pinhole_rays(K_new, w, h)
        return self._rays[key]

    def border_rays(self, cam: dict) -> np.ndarray:
        key = (np.asarray(cam["K"]).tobytes(), np.asarray(cam["dist"]).tobytes())
        if key not in self._border:
            self._border[key] = G.raw_border_rays({"K": np.asarray(cam["K"], float), "dist": np.asarray(cam["dist"], float),
                                                   "width": cam["width"], "height": cam["height"]})
        return self._border[key]

    def __getitem__(self, i: int) -> dict:
        import torch

        from geoloc.io.frame_prep import prepare_frame
        from geoloc.verify.verify import contrast_enhance
        key = self.examples.key.iloc[i]
        rec = json.loads(self._read(key, "json"))
        rng = np.random.default_rng([self.seed, self.epoch, int(i)])
        a = self.settings.augment
        cam = rec["camera"]
        K, dist, K_new = np.array(cam["K"]), np.array(cam["dist"]), np.array(cam["K_new"])
        raw = cv2.imdecode(np.frombuffer(self._read(key, "thermal.png"), np.uint8), cv2.IMREAD_UNCHANGED).astype(np.float32)
        if self.augment and rng.uniform() < a.polarity_p:
            raw = raw.max() + raw.min() - raw                                  # polarity flip of the counts, before the pipeline's normalisation
        fr = prepare_frame(raw, K, dist, K_new, self.served["pct"], "clahe", self.served["clahe"]).astype(np.float32) / 255.0
        pose = rec["pose_true"]
        R_init, C_init, draws = perturb(rng, pose, rec["sigma_m"], self.settings.perturb, self.k())
        full = cv2.imdecode(np.frombuffer(self._read(key, "map.jpg"), np.uint8), cv2.IMREAD_GRAYSCALE)
        gsd, S = float(rec["patch"]["gsd_m"]), full.shape[0]
        crop = int(rec["patch"].get("crop_size", S))
        (x0, y0), centre, clamped = G.crop_window(G.footprint_centre(R_init, C_init, self.border_rays(cam)), gsd, S, crop)
        patch = full[y0:y0 + crop, x0:x0 + crop]
        valid = patch > 0
        origin = np.asarray(rec["patch"]["origin_en_top_left_corner"], np.float64) + [x0 * gsd, -y0 * gsd]
        shift = np.array([centre[0], centre[1], 0.0])
        if self.augment and gsd < a.coarsen_to_m[0] and rng.uniform() < a.coarsen_p:   # coarsen the detail, keep the pixel grid (georef unchanged)
            f = gsd / rng.uniform(*a.coarsen_to_m)
            s = patch.shape[0]
            small = cv2.resize(patch, (max(8, int(round(s * f))),) * 2, interpolation=cv2.INTER_AREA)
            patch = np.where(valid, cv2.resize(small, (s, s), interpolation=cv2.INTER_LINEAR), 0).astype(np.uint8)
        mp = contrast_enhance(patch, valid, self.served["verify"]).astype(np.float32) / 255.0
        if self.augment:
            fr = np.clip(fr, 0, 1) ** rng.uniform(*a.gamma)
            fr = fr + rng.normal(0, rng.uniform(*a.noise_std), fr.shape).astype(np.float32)
            if rng.uniform() < a.blur_p:
                fr = cv2.GaussianBlur(fr, (0, 0), rng.uniform(*a.blur_sigma))
            fr = np.clip(fr, 0, 1)
            mp = np.clip(rng.uniform(*a.map_contrast) * (np.clip(mp, 0, 1) ** rng.uniform(*a.map_gamma)) + rng.uniform(*a.map_offset), 0, 1)
            mp = np.where(valid, mp, 0.0).astype(np.float32)
        t = lambda x: torch.as_tensor(np.asarray(x, np.float32))                           # noqa: E731
        return {"thermal": t(fr)[None], "map": t(mp)[None], "map_valid": torch.as_tensor(valid)[None],
                "rays": torch.as_tensor(self.rays(K_new, cam["width"], cam["height"])),
                "R_true": t(pose["R_cam_to_enu"]), "C_true": t(np.asarray(pose["C_patch_m"]) - shift), "R_init": t(R_init),
                "C_init": t(C_init - shift), "crop_xy": torch.as_tensor([x0, y0]), "crop_origin_en": torch.as_tensor(origin),
                "crop_clamped": torch.as_tensor(clamped),
                "gsd": t(gsd), "sigma": t(rec["sigma_m"]), "alt": t(rec["alt_m"]), "K_new": t(K_new),
                "init_draws": {k: t(v) for k, v in draws.items()}, "key": key, "dataset": int(rec["dataset"])}


def collate(batch: list) -> dict:
    """Stack tensors (rays: one shared array, stacked like the rest), keep strings / ints as lists."""
    import torch
    out = {}
    for k in batch[0]:
        v = [b[k] for b in batch]
        if isinstance(v[0], dict):
            out[k] = {kk: torch.stack([x[kk] for x in v]) for kk in v[0]}
        elif hasattr(v[0], "shape"):
            out[k] = torch.stack(v)
        else:
            out[k] = v
    return out
