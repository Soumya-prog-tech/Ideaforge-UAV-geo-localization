"""Step 3, query side: the photo at several heading offsets -> unit feature grids.

    q = build_query(image, meta_row, cam, ccfg, grid.pca, encoder, epsg, centre_en=prior_en)
    q.features (R, n, n, D) float32 unit vectors (0 where invalid), q.valid (R, n, n) bool

How (docs/COARSE.md):
- The photo is normalised (step 1, geoloc.normalize) at GSD = cell / 14 m/px, so one ViT
  patch is one map cell. Heading = phi1 + offset for each offset in the search set.
- Every rotation is drawn on the SAME square canvas of n x n cells (n odd), centred on the
  image-centre ground point. Side = footprint diagonal, so the photo fits at any heading, and
  the centre point is the middle of the centre cell.
- Canvas area outside the photo is filled (config `coarse.query.fill`) so the ViT sees no
  hard black border; those cells are marked invalid anyway.
- All rotations go through the encoder in one batch; tokens are projected with the PCA
  stored with THIS site's map grid and L2-normalised per cell, exactly like the map.
- A query cell is valid if at least `min_valid_frac` of its pixels are real photo pixels
  (optionally eroded by `erode_cells` along the photo edge).
- Optional self-centring (`coarse.query.center: self`, center_cells): per canvas, the mean of
  the valid cells is subtracted and the cells re-normalised, removing the direction all cells
  of a thermal photo share (docs/COARSE.md "Query centring"). Default none: unchanged.
- Optional polarity hedge (`coarse.query.polarity`: normal | both | inverted; default normal): the
  brightness-inverted photo (255 - pixel, real pixels only) is encoded too, as extra canvases after
  the R rotations, so a night thermal photo whose contrast is flipped against the RGB map still
  finds its place. q.polarity (R,) says which canvas is which (0 normal, 1 inverted); how the
  two score stacks are merged is coarse.search.polarity_merge (geoloc.coarse.search).
The camera is placed at `centre_en` (pass the PRIOR position, never the truth): the image
content does not depend on it, only the canvas's georeference, which the search ignores.
"""

import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from geoloc.coarse import qtransform as qt
from geoloc.coarse.stats import apply_query_stats, bind_stats
from geoloc.geometry.homography import ground_footprint
from geoloc.normalize import camera_pose, normalize_image
from geoloc.offline import preprocess as pp
from geoloc.offline.features import cell_valid_fraction

PIXEL_FILLS = ("zero", "mean", "pushpull")
MASKED_FILLS = {"attnmask": "attention"}    # fill -> encoder mask_mode (mask_mode "token",
#   DINOv2's mask token, was tried and destroys every cell: cos -0.08, docs/COARSE.md)
FILL_MODES = PIXEL_FILLS + tuple(MASKED_FILLS)
CENTER_MODES = ("none", "self")
POLARITY_MODES = ("normal", "both", "inverted")


def invert_canvases(canvases: np.ndarray, valid_px: np.ndarray) -> np.ndarray:
    """255 - pixel on the real photo pixels, 0 elsewhere (the fill is applied later, as for normal canvases)."""
    return np.where(valid_px[..., None], 255 - canvases, 0).astype(canvases.dtype)


def apply_polarity(canvases: np.ndarray, valid_px: np.ndarray, offsets, mode: str):
    """(canvases, valid_px, offsets, polarity) for coarse.query.polarity: normal keeps them (polarity 0);
    inverted replaces them by their negatives (1); both appends the negatives after the normals."""
    if mode not in POLARITY_MODES:
        raise ValueError(f"unknown coarse.query.polarity {mode!r}, expected one of {POLARITY_MODES}")
    offsets = np.asarray(offsets, float)
    if mode == "normal":
        return canvases, valid_px, offsets, np.zeros(len(offsets), np.int8)
    inv = invert_canvases(canvases, valid_px)
    if mode == "inverted":
        return inv, valid_px, offsets, np.ones(len(offsets), np.int8)
    return (np.concatenate([canvases, inv]), np.concatenate([valid_px, valid_px]),
            np.concatenate([offsets, offsets]), np.repeat(np.int8([0, 1]), len(offsets)))


def rotation_offsets(rcfg: dict) -> np.ndarray:
    """Heading offsets (deg): 0, +-step, +-2 step, ... up to +-max_deg (symmetric about 0)."""
    k = int(np.floor(rcfg["max_deg"] / rcfg["step_deg"] + 1e-9))
    return np.arange(-k, k + 1, dtype=float) * rcfg["step_deg"]


def footprint_size_m(meta_row, camera_cfg: dict, epsg: int, centre_en=(0.0, 0.0)):
    """(width, height, diagonal) of the ground footprint in metres, from the camera model.

    Width = top edge (TL-TR), height = right edge (TR-BR), diagonal = twice the largest
    distance from the point below the camera (the canvas centre, see normalize_image) to a
    corner. For a nadir camera that point is the image-centre ground point.
    """
    K, R, C = camera_pose(meta_row, camera_cfg, epsg, centre_en=centre_en)
    w, h = camera_cfg["width_px"], camera_cfg["height_px"]
    g = ground_footprint(K, R, C, w, h)
    c = np.asarray(C, float)[:2]
    diag = 2 * float(np.max(np.linalg.norm(g - c, axis=1)))
    return float(np.linalg.norm(g[0] - g[1])), float(np.linalg.norm(g[1] - g[2])), diag


def canvas_cells(diag_m: float, cell_m: float) -> int:
    """Odd number of cells n with n * cell >= diag (odd: the centre point is a cell centre)."""
    n = int(np.ceil(diag_m / cell_m - 1e-9))
    return n if n % 2 else n + 1


def pushpull_fill(img: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Fill invalid pixels with a smooth extension of the valid ones (push-pull pyramid).

    Push: halve (area average) colour x validity and validity until nothing is empty.
    Pull: from the coarsest level up, each level = its own valid colour plus the upsampled
    coarser level for the missing fraction: f + (1 - w) * up. At full resolution (w = 0 or 1)
    valid pixels keep their value and empty ones take the smooth fill.
    """
    f = img.astype(np.float32) * valid[..., None]
    w = valid.astype(np.float32)
    pyr = [(f, w)]
    while min(f.shape[:2]) > 1 and pyr[-1][1].min() <= 0:
        h, wd = f.shape[:2]
        size = (max(1, wd // 2), max(1, h // 2))
        f = cv2.resize(f, size, interpolation=cv2.INTER_AREA)
        w = cv2.resize(w, size, interpolation=cv2.INTER_AREA)
        pyr.append((f, w))
    f, w = pyr[-1]
    mean = f.reshape(-1, 3).sum(0) / max(float(w.sum()), 1e-6)
    cur = f + (1 - w)[..., None] * mean
    for f, w in reversed(pyr[:-1]):
        up = cv2.resize(cur, (f.shape[1], f.shape[0]), interpolation=cv2.INTER_LINEAR)
        cur = f + (1 - w)[..., None] * up
    return np.clip(np.rint(cur), 0, 255).astype(np.uint8)


def fill_empty(img: np.ndarray, valid: np.ndarray, mode: str) -> np.ndarray:
    """Canvas with the area outside the photo filled: zero (black), mean (the photo's mean
    colour) or pushpull (smooth extension of the photo's edge colours)."""
    if mode not in PIXEL_FILLS:
        raise ValueError(f"unknown pixel fill {mode!r}, expected one of {PIXEL_FILLS}")
    if mode == "zero" or valid.all() or not valid.any():
        out = img.copy()
        out[~valid] = 0
        return out
    if mode == "mean":
        out = img.copy()
        out[~valid] = np.rint(img[valid].mean(axis=0)).astype(np.uint8)
        return out
    return pushpull_fill(img, valid)


def query_cell_valid(valid_px: np.ndarray, patch_px: int, min_valid_frac: float,
                     erode_cells: int = 0) -> np.ndarray:
    """(n, n) bool: cells with >= min_valid_frac real photo pixels, minus erode_cells rings."""
    ok = cell_valid_fraction(valid_px, patch_px) >= min_valid_frac
    if erode_cells > 0:
        k = 2 * erode_cells + 1
        ok = cv2.erode(ok.astype(np.uint8), np.ones((k, k), np.uint8),
                       borderValue=0).astype(bool)
    return ok


def normalise_rotations(image: np.ndarray, meta_row, camera_cfg: dict, gsd_m: float, epsg: int,
                        offsets_deg, canvas_px: int, centre_en):
    """The photo normalised at heading phi1 + offset, each on the same canvas_px square.

    Returns (images (R, S, S, 3) uint8, valid (R, S, S) bool), centre point at (S/2, S/2).
    """
    imgs, valids = [], []
    for off in offsets_deg:
        rv = meta_row.copy()
        rv["phi1"] = float(meta_row.phi1) + float(off)
        nv = normalize_image(image, rv, camera_cfg, gsd_m, epsg, centre_en=centre_en,
                             size=(canvas_px, canvas_px))
        imgs.append(nv.image)
        valids.append(nv.valid)
    return np.stack(imgs), np.stack(valids)


def center_cells(features: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Self-centring of query cells (coarse.query.center: self), per canvas (rotation).

    features (R, n, n, D): unit vectors after the map's PCA, 0 where invalid; valid (R, n, n).
    For each canvas: subtract the mean of its VALID cells (fill / invalid cells excluded), then
    L2-normalise each valid cell again. A cell equal to the mean becomes 0 and stays 0 (no
    division by zero); invalid cells stay 0; the valid mask is unchanged. Returns a new array.
    Why: every cell of a thermal photo shares one direction (the photo's tint); a mean cosine
    then rewards flat map areas (lakes, no-data) that point the same way. Removing the mean keeps
    only how cells differ from each other inside the photo (docs/COARSE.md "Query centring").
    """
    f = np.array(features, np.float32, copy=True)
    v = np.asarray(valid, bool)
    for r in range(f.shape[0]):
        if not v[r].any():
            continue
        cells = f[r][v[r]]
        cells = cells - cells.mean(axis=0)
        norm = np.linalg.norm(cells, axis=-1, keepdims=True)
        f[r][v[r]] = np.where(norm > 1e-12, cells / np.maximum(norm, 1e-12), 0.0)
    return f


def tokens_to_cells(tokens: np.ndarray, valid: np.ndarray, pca, stats=None) -> np.ndarray:
    """Raw encoder tokens (R, n, n, C) -> PCA-projected, L2-normalised cells (R, n, n, D) float32, 0 where invalid.
    stats a pre-PCA mode (nce_place_384, ...): its W, b act on the tokens first (mu = each canvas's valid-token mean)."""
    if stats is not None and stats.mode in qt.PRE_MODES:      # nce_place_384: W acts on the raw tokens, before the map's PCA
        if stats.AB is None:
            raise RuntimeError(f"stats {stats.mode} is a fitted transform: bind it to a frame first (transform.bind(meta_row))")
        tokens = qt.apply_pre(tokens, valid, *stats.AB)
    f = pca.project(tokens).astype(np.float32)
    f /= np.maximum(np.linalg.norm(f, axis=-1, keepdims=True), 1e-12)
    f[~valid] = 0.0
    return f


def cells_from_tokens(tokens: np.ndarray, valid: np.ndarray, pca, center: str, stats=None) -> np.ndarray:
    """tokens -> the query cells of the search: tokens_to_cells, then (center: self) the self-centring and the stats."""
    f = tokens_to_cells(tokens, valid, pca, stats)
    return apply_query_stats(center_cells(f, valid), valid, stats) if center == "self" else f


def encode_canvases(canvases: np.ndarray, valid_px: np.ndarray, encoder, pca, qcfg: dict,
                    stats=None, return_tokens: bool = False):
    """Fill, encode (batched), PCA-project and L2-normalise R canvases.

    Pixel fills (zero, mean, pushpull) only change the pixels. attnmask fills pixels with the
    mean colour and also hides the empty patches (the invalid cells) from attention. stats: a
    geoloc.coarse.stats.StatsTransform (M1 / M2, applied after the self-centring) or None.
    Returns (features (R, n, n, D) float32, 0 where invalid; valid (R, n, n) bool;
    filled canvases (R, S, S, 3) uint8); return_tokens: a fourth item, the raw encoder tokens (R, n, n, C) before any transform.
    """
    p = encoder.patch_px
    mode = qcfg["fill"]
    if mode not in FILL_MODES:
        raise ValueError(f"unknown fill {mode!r}, expected one of {FILL_MODES}")
    center = qcfg.get("center", "none")
    if center not in CENTER_MODES:
        raise ValueError(f"unknown coarse.query.center {center!r}, expected one of {CENTER_MODES}")
    pix = "mean" if mode in MASKED_FILLS else mode
    filled = np.stack([fill_empty(c, v, pix) for c, v in zip(canvases, valid_px)])
    inside = np.stack([query_cell_valid(v, p, qcfg["min_valid_frac"]) for v in valid_px])
    pps = pp.settings(qcfg.get("preprocess"))                 # features.preprocess, mirrored on the query (default off): the encoder sees
    enc_in = np.stack([pp.apply(f, v, p, pps) for f, v in zip(filled, valid_px)]) if pps else filled   # the same local normalisation as the map
    bs = int(qcfg.get("max_batch") or len(filled))
    tok = []
    for i in range(0, len(filled), bs):
        if mode in MASKED_FILLS:
            tok.append(encoder(enc_in[i:i + bs], masks=~inside[i:i + bs],
                               mask_mode=MASKED_FILLS[mode]))
        else:
            tok.append(encoder(enc_in[i:i + bs]))
    valid = np.stack([query_cell_valid(v, p, qcfg["min_valid_frac"], qcfg.get("erode_cells", 0))
                      for v in valid_px])
    tokens = np.concatenate(tok)
    if stats is not None and stats.members is not None:
        raise ValueError("stats ensemble: encode with build_query (one encoder pass, one cell set per member)")
    f = cells_from_tokens(tokens, valid, pca, center, stats)
    return (f, valid, filled, tokens) if return_tokens else (f, valid, filled)


@dataclass
class QueryFeatures:
    """features: (R, n, n, D) unit vectors, 0 where invalid; valid: (R, n, n);
    offsets_deg: (R,) heading offsets added to phi1; canvases: filled photos (R, S, S, 3);
    valid_px: (R, S, S) real-photo pixels. The image-centre point is the middle of the canvas
    (cell n // 2, n // 2). footprint_m: (width, height, diagonal). polarity: (R,) 0 normal,
    1 inverted (coarse.query.polarity; all 0 by default)."""
    features: np.ndarray
    valid: np.ndarray
    offsets_deg: np.ndarray
    canvases: np.ndarray
    valid_px: np.ndarray
    cell_m: float
    n: int
    footprint_m: tuple[float, float, float]
    timings: dict = field(default_factory=dict)
    polarity: np.ndarray | None = None
    member: np.ndarray | None = None      # stats ensemble: (M R,) which member each row belongs to (member-major); None otherwise

    def __post_init__(self):
        if self.polarity is None:
            self.polarity = np.zeros(len(self.offsets_deg), np.int8)

    def base(self) -> "QueryFeatures":
        """The first member's R rows (the canvases, offsets and polarities every member shares); self without an ensemble."""
        if self.member is None:
            return self
        r = int((self.member == 0).sum())
        return QueryFeatures(self.features[:r], self.valid[:r], self.offsets_deg[:r], self.canvases[:r], self.valid_px[:r],
                             self.cell_m, self.n, self.footprint_m, self.timings, self.polarity[:r])


def build_query(image: np.ndarray, meta_row, camera_cfg: dict, ccfg: dict, pca, encoder,
                epsg: int, centre_en, stats=None) -> QueryFeatures:
    """Normalise at every rotation offset, encode in one batch, project, normalise.

    image may be a reduced JPEG decode (normalize_image rescales K). ccfg: config `coarse`.
    stats: StatsTransform of the map level (coarse.query.stats m1 / m2) or None.
    """
    t0 = time.perf_counter()
    stats = bind_stats(stats, meta_row)           # a fitted transform is picked by the frame's area
    cell = float(ccfg["cell_m"])
    p = encoder.patch_px
    offsets = rotation_offsets(ccfg["rotation"])
    fw, fh, diag = footprint_size_m(meta_row, camera_cfg, epsg, centre_en)
    n = canvas_cells(diag, cell)
    canv, vpx = normalise_rotations(image, meta_row, camera_cfg, cell / p, epsg, offsets,
                                    n * p, centre_en)
    canv, vpx, offsets, pol = apply_polarity(canv, vpx, offsets, ccfg["query"].get("polarity", "normal"))
    t1 = time.perf_counter()
    if stats is not None and stats.members is not None:
        _, valid, filled, tokens = encode_canvases(canv, vpx, encoder, pca, ccfg["query"], None, return_tokens=True)
        centre = ccfg["query"].get("center", "none")
        f = np.concatenate([cells_from_tokens(tokens, valid, pca, centre, m) for m in stats.members])
        t2 = time.perf_counter()
        M, R = len(stats.members), len(valid)
        return QueryFeatures(f, np.tile(valid, (M, 1, 1)), np.tile(offsets, M), np.tile(filled, (M, 1, 1, 1)),
                             np.tile(vpx, (M, 1, 1)), cell, n, (fw, fh, diag),
                             {"normalise_s": t1 - t0, "encode_s": t2 - t1}, np.tile(pol, M),
                             np.repeat(np.arange(M), R))
    f, valid, filled = encode_canvases(canv, vpx, encoder, pca, ccfg["query"], stats)
    t2 = time.perf_counter()
    return QueryFeatures(f, valid, offsets, filled, vpx, cell, n, (fw, fh, diag),
                         {"normalise_s": t1 - t0, "encode_s": t2 - t1}, pol)
