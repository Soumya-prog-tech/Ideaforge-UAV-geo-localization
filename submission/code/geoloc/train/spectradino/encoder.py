"""The student as a drop-in query encoder for the coarse search, and the config switch.

    enc = make_query_encoder(cfg)        # coarse.encoder.query: dinov2 (default) | spectradino

SpectraDinoEncoder mirrors the interface of geoloc.offline.features.Dinov2Encoder that the query
side uses (`__call__(tiles uint8 (B, H, W, 3)) -> (B, H/14, W/14, 384)`, `patch_px`, `dim`, `device`,
`fp16`, `name`). The thermal photo reaches it as 3 identical channels (DJI JPEGs are grey), so it
takes channel 0 and feeds it as grey in [0, 1] (the ImageNet normalisation is inside its stem).
Everything after the encoder (the map store's PCA, L2 norm, centring, correlation) is unchanged.
"""

import numpy as np
import torch

from geoloc.train.spectradino.model import load_merged


class SpectraDinoEncoder:
    def __init__(self, ckpt, device: str | None = None, fp16: bool = True):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.fp16 = bool(fp16 and self.device == "cuda")
        self.vit, self.info = load_merged(ckpt, self.device, self.fp16)
        self.patch_px = int(self.info["model"]["patch_px"])
        self.dim = int(self.info["model"]["dim"])
        self.name = "spectradino_t:" + str(self.info["model"]["name"])
        self.ckpt = str(ckpt)

    def __call__(self, tiles: np.ndarray, masks=None, mask_mode: str = "token") -> np.ndarray:
        if masks is not None:
            raise NotImplementedError("the SpectraDINO-T encoder has no masked-token mode: use a "
                                      "pixel fill (coarse.query.fill: pushpull | mean | zero)")
        b, h, w, _ = tiles.shape
        with torch.inference_mode():
            x = torch.from_numpy(np.ascontiguousarray(tiles[..., 0])).to(self.device)
            x = x.float().div_(255.0).unsqueeze(1)
            x = x.half() if self.fp16 else x
            tok = self.vit.forward_features(x)["x_norm_patchtokens"]
            return tok.float().reshape(b, h // self.patch_px, w // self.patch_px, -1).cpu().numpy()

    def describe(self, model_cfg: dict | None = None) -> dict:
        return {"encoder": self.name, "ckpt": self.ckpt, "fp16": self.fp16, "device": self.device,
                "meta": self.info.get("meta", {})}


def make_query_encoder(cfg: dict, fp16: bool | None = None):
    """The query encoder of a full config. coarse.encoder.query: dinov2 (the map's own encoder,
    default) or spectradino (merged student at coarse.encoder.query_ckpt)."""
    from geoloc.offline.features import Dinov2Encoder
    fcfg = cfg["features"]
    fp16 = fcfg["fp16"] if fp16 is None else fp16
    ecfg = (cfg.get("coarse") or {}).get("encoder") or {}
    kind = ecfg.get("query", "dinov2")
    if kind == "dinov2":
        return Dinov2Encoder(fcfg["model"], fp16=fp16)
    if kind == "spectradino":
        if not ecfg.get("query_ckpt"):
            raise ValueError("coarse.encoder.query: spectradino needs coarse.encoder.query_ckpt")
        return SpectraDinoEncoder(ecfg["query_ckpt"], fp16=fp16)
    raise ValueError(f"unknown coarse.encoder.query {kind!r}, expected dinov2 or spectradino")
