"""Point matchers for step 4: query tile <-> map tile correspondences.

    m = make_matcher(vcfg)                          # vcfg: config `verify`
    pts_q, pts_m, conf = m.match(q_gray, q_valid, m_gray, m_valid)

Both images are grayscale uint8 at the SAME GSD and north-up (step 1 already removed scale
and heading), so the matcher only has to find the shift. Points come back in our pixel
convention (continuous, corner origin; docs/GEOMETRY.md): OpenCV and SuperPoint report pixel
centres at integers, so 0.5 is added. Matches whose point lies outside its tile's valid area
(eroded by `mask_erode_px`, so nothing sits on the black/fill border) are dropped.

Matchers (config `verify.matcher`):
    superpoint_lightglue  SuperPoint keypoints + LightGlue (docs/pipeline.md step 4, EO)
    sift                  OpenCV SIFT + ratio test + mutual nearest neighbour (no network or
                          GPU needed; a baseline and the matcher used by the unit tests)
    loftr                 detector-free LoFTR via kornia (experiment exp/verify-loftr)
    minima_loftr          the same LoFTR network with the MINIMA modality-invariant weights (cross-modal
                          thermal <-> visible), read from a LOCAL file, never downloaded
    minima_xoftr          XoFTR (cross-modal, visible <-> thermal; network vendored in geoloc.verify.xoftr_net) with
                          the MINIMA weights, read from a LOCAL file, never downloaded
    xoftr                 the same network with the original XoFTR weights (no MINIMA training), local file
    uasthn                not a point matcher: UASTHN regresses the thermal -> satellite homography with a
                          CropTTA uncertainty (geoloc.verify.uasthn); local weights, never downloaded
Names in UNAVAILABLE (minima_roma, matchanything_eloftr) are recognised but need code or packages
this repo does not carry: make_matcher raises MatcherUnavailable with the reason (docs/MATCHERS.md).
"""

from pathlib import Path

import cv2
import numpy as np


class MatcherUnavailable(RuntimeError):
    """The matcher cannot be built here (missing package or local weights); the message says why."""


def _eroded(valid: np.ndarray, px: int) -> np.ndarray:
    if px <= 0:
        return valid
    k = np.ones((2 * px + 1, 2 * px + 1), np.uint8)
    return cv2.erode(valid.astype(np.uint8), k, borderValue=0).astype(bool)


def _inside(pts: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """(N,) bool: corner-origin points that fall on a True pixel of `valid`."""
    if not len(pts):
        return np.zeros(0, bool)
    x = np.floor(pts[:, 0]).astype(int)
    y = np.floor(pts[:, 1]).astype(int)
    ok = (x >= 0) & (y >= 0) & (x < valid.shape[1]) & (y < valid.shape[0])
    out = np.zeros(len(pts), bool)
    out[ok] = valid[y[ok], x[ok]]
    return out


class Matcher:
    """Base class: subclasses implement `_match` on OpenCV-convention points."""

    name = "base"

    def __init__(self, vcfg: dict):
        self.mask_erode_px = int(vcfg.get("mask_erode_px", 0))

    def _match(self, q: np.ndarray, m: np.ndarray):
        raise NotImplementedError

    def match(self, q_gray: np.ndarray, q_valid: np.ndarray, m_gray: np.ndarray,
              m_valid: np.ndarray):
        """(pts_q (N, 2), pts_m (N, 2), conf (N,)) float32, corner-origin pixels."""
        pq, pm, conf = self._match(q_gray, m_gray)
        pq, pm = pq + 0.5, pm + 0.5
        keep = _inside(pq, _eroded(q_valid, self.mask_erode_px)) & \
            _inside(pm, _eroded(m_valid, self.mask_erode_px))
        return (pq[keep].astype(np.float32), pm[keep].astype(np.float32),
                conf[keep].astype(np.float32))


class SiftMatcher(Matcher):
    name = "sift"

    def __init__(self, vcfg: dict):
        super().__init__(vcfg)
        c = vcfg["sift"]
        self.sift = cv2.SIFT_create(nfeatures=int(c["max_keypoints"]))
        self.ratio = float(c["ratio"])
        self.bf = cv2.BFMatcher(cv2.NORM_L2)

    def _match(self, q, m):
        kq, dq = self.sift.detectAndCompute(q, None)
        km, dm = self.sift.detectAndCompute(m, None)
        empty = (np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0))
        if dq is None or dm is None or len(kq) < 2 or len(km) < 2:
            return empty
        back = {b.queryIdx: b.trainIdx for b in self.bf.match(dm, dq)}
        pairs, conf = [], []
        for a, b in self.bf.knnMatch(dq, dm, k=2):
            if a.distance < self.ratio * b.distance and back.get(a.trainIdx) == a.queryIdx:
                pairs.append((a.queryIdx, a.trainIdx))
                conf.append(1.0 - a.distance / max(b.distance, 1e-6))
        if not pairs:
            return empty
        pairs = np.array(pairs)
        pq = np.array([kq[i].pt for i in pairs[:, 0]])
        pm = np.array([km[i].pt for i in pairs[:, 1]])
        return pq, pm, np.array(conf)


MINIMA_LIGHTGLUE_URL = "https://github.com/LSXI7/storage/releases/download/MINIMA/minima_lightglue.pth"


def load_lightglue_weights(lightglue, weights: str):
    """Load fine-tuned weights into a LightGlue built with features="superpoint".

    weights: "minima" (MINIMA-LightGlue, CVPR 2025, Apache-2.0: LightGlue fine-tuned on
    multimodal pairs incl. infrared; downloaded on first use into the torch hub cache), a URL, or
    a local .pth path. The architecture is unchanged, so only the weights differ. Handles
    checkpoints saved with the older layer names (self_attn.<i> -> transformers.<i>.self_attn)
    and a "matcher." prefix; raises if the checkpoint does not cover the network."""
    import torch
    if weights == "minima":
        weights = MINIMA_LIGHTGLUE_URL
    if str(weights).startswith(("http://", "https://")):
        sd = torch.hub.load_state_dict_from_url(weights, map_location="cpu")
    else:
        sd = torch.load(weights, map_location="cpu")
    sd = sd.get("state_dict", sd)
    sd = {k.removeprefix("matcher."): v for k, v in sd.items()}
    for i in range(lightglue.conf.n_layers):
        for old, new in ((f"self_attn.{i}", f"transformers.{i}.self_attn"),
                         (f"cross_attn.{i}", f"transformers.{i}.cross_attn")):
            sd = {k.replace(old, new): v for k, v in sd.items()}
    result = lightglue.load_state_dict(sd, strict=False)
    missing = [k for k in result.missing_keys if not k.startswith("confidence_thresholds")]
    if missing:
        raise RuntimeError(f"LightGlue weights {weights!r} miss {len(missing)} tensors, e.g. {missing[:3]}")
    return lightglue


class SuperPointLightGlueMatcher(Matcher):
    """SuperPoint + LightGlue (github.com/cvg/LightGlue). Weights download on first use into
    the torch hub cache; images are NOT resized (both tiles share a GSD by construction).

    Config `verify.lightglue.weights` (optional, default: the stock RGB-trained weights):
    "minima" or a URL / path of fine-tuned LightGlue weights, see load_lightglue_weights. On
    Thermal-UAV (matcher alone, right tile supplied) MINIMA raised the accepted-and-correct share
    of right tiles from about 8 % to 40 %."""

    name = "superpoint_lightglue"

    def __init__(self, vcfg: dict, device: str | None = None):
        super().__init__(vcfg)
        import torch
        from lightglue import LightGlue, SuperPoint
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        sp, lg = vcfg["superpoint"], vcfg["lightglue"]
        self.extractor = SuperPoint(max_num_keypoints=int(sp["max_keypoints"]),
                                    detection_threshold=float(sp["detection_threshold"])
                                    ).eval().to(self.device)
        self.lightglue = LightGlue(features="superpoint",
                                   depth_confidence=float(lg["depth_confidence"]),
                                   width_confidence=float(lg["width_confidence"]),
                                   filter_threshold=float(lg["filter_threshold"])
                                   )
        if lg.get("weights"):
            load_lightglue_weights(self.lightglue, lg["weights"])
        self.lightglue = self.lightglue.eval().to(self.device)

    def _tensor(self, g: np.ndarray):
        return self.torch.from_numpy(np.ascontiguousarray(g)).float().div(255.0)[None] \
            .to(self.device)

    def _match(self, q, m):
        from lightglue.utils import rbd
        with self.torch.inference_mode():
            fq = self.extractor.extract(self._tensor(q), resize=None)
            fm = self.extractor.extract(self._tensor(m), resize=None)
            out = self.lightglue({"image0": fq, "image1": fm})
        fq, fm, out = rbd(fq), rbd(fm), rbd(out)
        idx = out["matches"].cpu().numpy()
        pq = fq["keypoints"].cpu().numpy()[idx[:, 0]]
        pm = fm["keypoints"].cpu().numpy()[idx[:, 1]]
        return pq, pm, out["scores"].cpu().numpy()


def to_full_res(pts: np.ndarray, s: float) -> np.ndarray:
    """OpenCV-convention points found on an image resized by s -> the full-size image."""
    return (np.asarray(pts, float) + 0.5) / s - 0.5


class LoftrMatcher(Matcher):
    """Detector-free dense matching: LoFTR (github.com/zju3dv/LoFTR) through kornia.

    Config `verify.loftr`: pretrained (outdoor | indoor), max_side (both tiles are resized by
    the SAME factor so the longer side of the larger one fits; they share a GSD, so scale stays
    equal), min_conf (matches below are dropped). Invalid pixels are filled with the tile's mean
    gray first (LoFTR sees no hard black border; matches there are dropped anyway). Weights
    download on first use into the torch hub cache (loftr_<pretrained>.ckpt)."""

    name = "loftr"
    DEFAULTS = {"pretrained": "outdoor", "max_side": 1024, "min_conf": 0.2}

    def __init__(self, vcfg: dict, device: str | None = None):
        super().__init__(vcfg)
        import torch
        from kornia.feature import LoFTR
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        c = {**self.DEFAULTS, **(vcfg.get("loftr") or {})}
        self.max_side, self.min_conf = int(c["max_side"]), float(c["min_conf"])
        self.model = LoFTR(pretrained=c["pretrained"]).eval().to(self.device)

    @staticmethod
    def _filled(gray: np.ndarray, valid: np.ndarray) -> np.ndarray:
        out = gray.copy()
        if valid.any() and not valid.all():
            out[~valid] = int(round(float(gray[valid].mean())))
        return out

    def match(self, q_gray, q_valid, m_gray, m_valid):
        return super().match(self._filled(q_gray, q_valid), q_valid,
                             self._filled(m_gray, m_valid), m_valid)

    def _tensor(self, g: np.ndarray, s: float):
        if s != 1:                                                # LoFTR only ever shrinks (s < 1); the XoFTR clamp may enlarge a tiny tile
            g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        h, w = g.shape[0] // 8 * 8, g.shape[1] // 8 * 8          # LoFTR needs multiples of 8
        return self.torch.from_numpy(np.ascontiguousarray(g[:h, :w])).float().div(255.0)[None, None] \
            .to(self.device)

    def _match(self, q, m):
        s = min(1.0, self.max_side / max(*q.shape, *m.shape))
        with self.torch.inference_mode():
            out = self.model({"image0": self._tensor(q, s), "image1": self._tensor(m, s)})
        conf = out["confidence"].cpu().numpy()
        keep = conf >= self.min_conf
        return (to_full_res(out["keypoints0"].cpu().numpy()[keep], s),
                to_full_res(out["keypoints1"].cpu().numpy()[keep], s), conf[keep])


class MinimaLoftrMatcher(LoftrMatcher):
    """MINIMA-LoFTR (github.com/LSXI7/MINIMA): the original LoFTR network (kornia's implementation, the
    keys of the checkpoint are the same once the 'matcher.' prefix is removed) with weights trained for
    cross-modal pairs (thermal / infrared <-> visible). Pre- and post-processing as `loftr`.

    Config `verify.minima_loftr`: weights (local .ckpt, default the Thermal-UAV download folder),
    max_side, min_conf. The file is never downloaded: a missing file raises MatcherUnavailable."""

    name = "minima_loftr"
    DEFAULTS = {"weights": "data/thermal_uav/checkpoint/MINIMA/minima_loftr.ckpt", "max_side": 1024,
                "min_conf": 0.2}

    def __init__(self, vcfg: dict, device: str | None = None):
        Matcher.__init__(self, vcfg)
        import torch
        from kornia.feature import LoFTR
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        c = {**self.DEFAULTS, **(vcfg.get("minima_loftr") or {})}
        self.max_side, self.min_conf = int(c["max_side"]), float(c["min_conf"])
        path = Path(c["weights"])
        if not path.exists():
            raise MatcherUnavailable(f"minima_loftr: weights file {path} not found (it is not downloaded "
                                     "at run time; see docs/MATCHERS.md for the source)")
        state = torch.load(path, map_location="cpu", weights_only=False).get("state_dict")
        self.model = LoFTR(pretrained=None)
        self.model.load_state_dict({k.removeprefix("matcher."): v for k, v in state.items()})
        self.model = self.model.eval().to(self.device)


class MinimaXoftrMatcher(LoftrMatcher):
    """MINIMA-XoFTR: XoFTR ("Cross-modal Feature Matching Transformer", github.com/OnderT/XoFTR; network vendored in
    geoloc/verify/xoftr_net.py, Apache-2.0) with the MINIMA cross-modal weights. Pre- and post-processing as `loftr`
    (same max_side resize, mean-filled invalid pixels, multiples of 8); the network's own thresholds pick the matches.

    Config `verify.minima_xoftr`: weights (local .ckpt), min_conf (on the fine confidence; 0 keeps every
    match the network returns), coarse_thr, fine_thr (MINIMA's inference values 0.3 / 0.1). The file is never
    downloaded: a missing file raises MatcherUnavailable.

    Tile limits: whatever the input, no tile reaches the network (or an engine) with a side outside min_side..max_side, the hw range of
    `verify.xoftr_trt.profile` (default trt_xoftr.DEFAULT_PROFILE, 64..1024): both tiles share one scale (geoloc.accel.trt_xoftr.fit_scale);
    a side above max_side is scaled down (as always), a side below min_side is scaled up, and a pair no single scale can fit (aspect ratio above
    max_side / min_side, 16 : 1) is SKIPPED: no matches, so the candidate is not verified. The coarse sequence is then (side / 8)^2 per tile, inside
    the profile's seq range, and the fine engine splits any number of matches into chunks of the profile's M. `tile_stats` counts
    the scaled-down, scaled-up and skipped calls. The limits cannot be set separately: `max_side` / `min_side` keys are refused."""

    name = "minima_xoftr"
    DEFAULTS = {"weights": "data/thermal_uav/checkpoint/MINIMA/minima_xoftr.ckpt",
                "min_conf": 0.0, "coarse_thr": 0.3, "fine_thr": 0.1}

    @classmethod
    def weights_file(cls, vcfg: dict) -> Path:
        """The weights file this matcher loads for the verify config (its own block's `weights`, else DEFAULTS)."""
        return Path({**cls.DEFAULTS, **(vcfg.get(cls.name) or {})}["weights"])

    @classmethod
    def tile_limits(cls, vcfg: dict) -> tuple[int, int]:
        """(min_side, max_side) from the profile in the config (verify.xoftr_trt.profile); refuses separately configured limits."""
        from geoloc.accel.trt_xoftr import tile_limits
        c = vcfg.get(cls.name) or {}
        bad = [k for k in ("max_side", "min_side") if k in c]
        if bad:
            raise ValueError(f"verify.{cls.name}.{bad[0]}: the tile limits are the hw range of verify.xoftr_trt.profile, they are not set separately")
        return tile_limits((vcfg.get("xoftr_trt") or {}).get("profile"))

    def __init__(self, vcfg: dict, device: str | None = None):
        Matcher.__init__(self, vcfg)
        import torch
        from geoloc.verify.xoftr_net import CONFIG, XoFTR
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        c = {**self.DEFAULTS, **(vcfg.get(self.name) or {})}
        self.min_side, self.max_side = self.tile_limits(vcfg)
        self.min_conf = float(c["min_conf"])
        self.tile_stats = {"calls": 0, "downscaled": 0, "upscaled": 0, "skipped": 0}
        path = Path(c["weights"])
        if not path.exists():
            raise MatcherUnavailable(f"{self.name}: weights file {path} not found (it is not downloaded "
                                     "at run time; see docs/MATCHERS.md for the source)")
        net_cfg = {**CONFIG, "match_coarse": {**CONFIG["match_coarse"], "thr": float(c["coarse_thr"])},
                   "fine": {**CONFIG["fine"], "thr": float(c["fine_thr"])}}
        self.model = XoFTR(net_cfg)
        if path.suffix == ".safetensors":
            from geoloc.verify.uasthn import read_safetensors
            state = read_safetensors(path)
        else:
            state = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
        self.model.load_state_dict(state, strict=True)
        self.model = self.model.eval().to(self.device)
        self.weights_path = path
        self.engine = str(vcfg.get("engine") or "torch")
        if self.engine in ("trt", "trt_fp32"):           # verify.engine: the static parts in TensorRT (geoloc.accel.trt_xoftr); the serve start-up builds its own
            from geoloc.accel import trt_xoftr
            self.model = trt_xoftr.wrap(self.model, path, **trt_xoftr.engine_spec(vcfg))
        elif self.engine != "torch":
            raise ValueError(f"verify.engine must be torch | trt | trt_fp32, got {self.engine!r}")

    def engine_stats(self):
        """PyTorch fallbacks of the TensorRT parts so far (None without an engine); verify._check_peaks logs them per candidate."""
        f = getattr(self.model, "engine_stats", None)
        return f() if f else None

    def _match(self, q, m):
        from geoloc.accel.trt_xoftr import fit_scale
        s = fit_scale([q.shape, m.shape], self.min_side, self.max_side)
        st = self.tile_stats
        st["calls"] += 1
        if s is None:                                      # no common scale keeps both tiles inside the engine's range: not a candidate we can match
            st["skipped"] += 1
            return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0)
        st["downscaled"] += s < 1
        st["upscaled"] += s > 1
        data = {"image0": self._tensor(q, s), "image1": self._tensor(m, s)}
        with self.torch.inference_mode():
            self.model(data)
        conf = data["mconf_f"].cpu().numpy()
        keep = conf >= self.min_conf
        return (to_full_res(data["mkpts0_f"].cpu().numpy()[keep], s),
                to_full_res(data["mkpts1_f"].cpu().numpy()[keep], s), conf[keep])


class XoftrMatcher(MinimaXoftrMatcher):
    """The original XoFTR weights (no MINIMA training): pre-trained on KAIST thermal / visible pairs, fine-tuned on
    MegaDepth, 640 px version. The authors' Google Drive copy is rate-limited; the file is the Hugging Face mirror
    image-matching-models/xoftr (revision 267abda, xoftr_640.safetensors, Apache-2.0; sha256 4d5ed62e...cc69). Same
    network, processing and thresholds as `minima_xoftr`; config `verify.xoftr`."""

    name = "xoftr"
    DEFAULTS = {**MinimaXoftrMatcher.DEFAULTS, "weights": "weights/xoftr/xoftr_640.safetensors"}


from geoloc.verify.uasthn import UasthnRegressor  # noqa: E402 (needs MatcherUnavailable above)

MATCHERS = {c.name: c for c in (SiftMatcher, SuperPointLightGlueMatcher, LoftrMatcher, MinimaLoftrMatcher,
                                MinimaXoftrMatcher, XoftrMatcher, UasthnRegressor)}

# Recognised names that cannot be built in this repo today (docs/MATCHERS.md has the details)
UNAVAILABLE = {
    "minima_roma": "needs the `romatch` package (RoMa code), which is not a dependency of this repo; the "
                   "weights are local (MINIMA/minima_roma.pth, RoMa/dinov2_vitl14_pretrain.pth)",
    "matchanything_eloftr": "needs `transformers` with EfficientLoFTR (a post-release commit), which is "
                            "not a dependency; the weights are local (weights/matchanything_eloftr)",
}


def matcher_status(vcfg: dict | None = None) -> dict:
    """{matcher name: (available, reason)} for every known matcher, by building each (cheap: CPU)."""
    out = {}
    for name in [*MATCHERS, *UNAVAILABLE]:
        try:
            make_matcher({**(vcfg or {}), "matcher": name}, device="cpu")
            out[name] = (True, "")
        except (MatcherUnavailable, ImportError, OSError, FileNotFoundError) as e:
            out[name] = (False, str(e))
    return out


def make_matcher(vcfg: dict, device: str | None = None) -> Matcher:
    name = vcfg["matcher"]
    if name in UNAVAILABLE:
        raise MatcherUnavailable(f"{name}: {UNAVAILABLE[name]}")
    if name not in MATCHERS:
        raise ValueError(f"unknown matcher {name!r}, expected one of {sorted([*MATCHERS, *UNAVAILABLE])}")
    cls = MATCHERS[name]
    m = cls(vcfg) if cls is SiftMatcher else cls(vcfg, device)
    from geoloc.verify.uasthn import second_config
    scfg = second_config(vcfg)
    if scfg is not None:                 # verify.second: UASTHN second opinion on the answer (verify_candidates)
        m.second, m.second_cfg = UasthnRegressor(scfg, device), scfg
    fcfg = fallback_config(vcfg)
    if fcfg is not None:                 # verify.fallback: the cascade's second matcher (verify_candidates)
        m.fallback, m.fallback_cfg = make_matcher(fcfg, device), fcfg
    return m


def fallback_config(vcfg: dict) -> dict | None:
    """The verify config of the cascade's fallback matcher, or None without `verify.fallback`: verify with the
    `fallback` keys on top (`matcher` required); no second opinion or further fallback of its own."""
    f = vcfg.get("fallback")
    if not f:
        return None
    if not f.get("matcher"):
        raise ValueError("verify.fallback needs a matcher")
    base = {k: v for k, v in vcfg.items() if k not in ("fallback", "second")}
    return {**base, **f}
