"""
Inference wrapper: numpy RGB image in, 8-bit pseudo-LWIR image out (white = hot).

    from lwir_gen import RGB2LWIR
    gen = RGB2LWIR()                                  # downloads the weights on first use, GPU if available
    ir = gen(rgb, "day", source="nudt")               # whole image at 640 px working width
    ir = gen.tiled(rgb, "night", source="nudt")       # native resolution, 640x512 tiles, blended
"""
import os

import cv2
import numpy as np
import torch

from .model import N_S2, SOURCES, LWIRGenerator, condition_vector

# fp32 weights live in a PRIVATE Hugging Face repo (members of the MAOW-ir org only; run `hf auth login` once).
# The revision is pinned so everyone gets exactly this checkpoint.
HF_REPO = "MAOW-ir/pseudo-rgb-lwir-generator"
HF_FILE = "rgb2lwir_r7_fp32.pt"
HF_REVISION = "f0ffa9af746834fe39fcccd62e4267cc129056f7"
LOCAL_WEIGHTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "weights", HF_FILE)
TILE_W, TILE_H = 640, 512


def resolve_weights(weights=None):
    """Weights path, in order: the `weights` argument, $LWIR_WEIGHTS, weights/rgb2lwir_r7_fp32.pt next to the
    package, else download from the Hugging Face repo (cached in ~/.cache/huggingface)."""
    for p in (weights, os.environ.get("LWIR_WEIGHTS"), LOCAL_WEIGHTS):
        if p and os.path.isfile(p):
            return p
    if weights:
        raise FileNotFoundError(weights)
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as e:
        raise ImportError("pip install huggingface_hub, or put the weights at " + LOCAL_WEIGHTS) from e
    try:
        return hf_hub_download(HF_REPO, HF_FILE, revision=HF_REVISION)
    except Exception as e:
        raise RuntimeError(f"Could not download {HF_FILE} from the private repo {HF_REPO}. You must be a member of the "
                           f"MAOW-ir Hugging Face org and logged in (`hf auth login`). Alternatively place the file at "
                           f"{LOCAL_WEIGHTS} or set LWIR_WEIGHTS. ({type(e).__name__}: {e})") from e


class RGB2LWIR:
    def __init__(self, weights=None, device=None, work_width=640, source="visdrone"):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.weights = resolve_weights(weights)
        ck = torch.load(self.weights, map_location="cpu")
        self.G = LWIRGenerator()
        self.G.load_state_dict({k: v.float() for k, v in ck["G"].items()})
        self.G.to(self.device).eval()
        self.work_width = work_width
        assert source in SOURCES, f"source must be one of {SOURCES}"
        self.source = source

    @torch.no_grad()
    def __call__(self, rgb, condition="day", hour=None, month=None, source=None, s2=None):
        """rgb: HxWx3 uint8 RGB (not BGR). condition: 'day' | 'night' | 'fog' | 'night_fog'.
        source: input domain flag, 'nudt' for satellite/aerial maps, 'visdrone' for low-altitude drone photos.
        s2: optional HxWx3 uint8 [NIR, NDVI, NDWI] Sentinel-2 channels on the same grid as rgb.
        The image is resized to the working width (640 px) and the result resized back to HxW."""
        h0, w0 = rgb.shape[:2]
        w = self.work_width // 32 * 32
        h = max(32, int(round(h0 * w / w0 / 32)) * 32)
        x = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA if w < w0 else cv2.INTER_LINEAR)
        t = torch.from_numpy(x).permute(2, 0, 1).float()[None].to(self.device) / 127.5 - 1
        c = torch.from_numpy(condition_vector(condition, hour, month, source or self.source))[None].to(self.device)
        st = torch.zeros(1, N_S2, h, w, device=self.device)
        if s2 is not None:
            st[0, :3] = torch.from_numpy(cv2.resize(s2, (w, h), interpolation=cv2.INTER_AREA)).permute(2, 0, 1).float().to(self.device) / 255
            st[0, 3] = 1
        y = self.G(t, c, st)[0, 0].float().cpu().numpy()
        y = np.clip((y + 1) * 127.5 + 0.5, 0, 255).astype(np.uint8)
        return cv2.resize(y, (w0, h0), interpolation=cv2.INTER_CUBIC)

    def tiled(self, rgb, condition="day", source=None, hour=None, month=None):
        """Native-resolution conversion for images larger than 640x512: overlapping (50 %) 640x512 tiles,
        each converted at full resolution, blended with a raised-cosine window."""
        H, W = rgb.shape[:2]
        ph, pw = max(0, TILE_H - H), max(0, TILE_W - W)
        if ph or pw:
            rgb = cv2.copyMakeBorder(rgb, 0, ph, 0, pw, cv2.BORDER_REFLECT)
        H2, W2 = rgb.shape[:2]
        ys = sorted(set(list(range(0, H2 - TILE_H + 1, TILE_H // 2)) + [H2 - TILE_H]))
        xs = sorted(set(list(range(0, W2 - TILE_W + 1, TILE_W // 2)) + [W2 - TILE_W]))
        win = np.outer(np.hanning(TILE_H + 2)[1:-1], np.hanning(TILE_W + 2)[1:-1]).astype(np.float32)
        acc, wsum = np.zeros((H2, W2), np.float32), np.zeros((H2, W2), np.float32)
        for y in ys:
            for x in xs:
                out = self(rgb[y:y + TILE_H, x:x + TILE_W], condition, hour, month, source).astype(np.float32)
                acc[y:y + TILE_H, x:x + TILE_W] += out * win
                wsum[y:y + TILE_H, x:x + TILE_W] += win
        return np.clip(acc / np.maximum(wsum, 1e-6), 0, 255).astype(np.uint8)[:H, :W]
