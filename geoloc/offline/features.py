"""O3/O4: dense, L2-normalised feature grids of a prepared map, one grid per cell size.

    enc = Dinov2Encoder(cfg["features"]["model"])
    write_feature_grids(PreparedMap(".../maps/06"), enc, cfg["features"], "outputs/map_store/06",
                        desc, cell_sizes=[8, 16, 32])        # merges into an existing manifest
    g = load_feature_level("outputs/map_store/06", cell_m=16)   # g.features (rows, cols, D) fp16
    g = load_feature_level(store_dir("06", "gray"), 16, use_dim=64)   # first 64 dims, unit length

How a level with cell size c is built (docs: the "O3" section of docs/pipeline.md):
- The map is read at GSD c / 14 m/px, so one ViT patch (14 px) covers exactly one cell.
- It is cut into tiles of T x T patches (default 37, i.e. 518 px) with stride S < T. Tile
  starts are offset by -(T - S) // 2 so even the outermost cells sit inside some tile.
- Each tile goes through the encoder; its final-layer patch tokens (not CLS, not registers)
  are projected with PCA (384 -> D) and added to the grid with a 2-D Hann weight. Cells near
  a tile edge see less context, so their tokens are less reliable and count less. The PCA is
  linear, so projecting before averaging gives the same result as averaging before projecting.
- The PCA is fitted first on a random sample of valid, tile-interior tokens of THIS map; its
  mean and components go into the manifest so queries can be projected identically.
- Cells whose 14 x 14 pixels are mostly nodata are invalid (zero vector). Every valid cell is
  L2-normalised and stored as float16 in a .npy memmap.
Rows are written as soon as no later tile can touch them, so memory stays at about one tile
row of the grid even for a 100 km map.

Map kind (features.map_kind): rgb (default) or gray (the map's luminance, given to the encoder
as 3 identical channels, closer to a thermal photo). Stores: store_dir(site, map_kind) =
<map_store>/<site>/ for rgb (unchanged), <map_store>/<site>__gray/ for gray. The manifest lists
every level; write_feature_grids merges new levels into it and refuses a store built from another
map kind, model or prepared map. features.pca_dim is one int or {cell_m: dim}.
Projection (features.projection): pca (default, the above) or none: the 384-d tokens are stored as
they are (no mean subtraction, no rotation), averaged with the same Hann weights and L2-normalised
per cell. The manifest then holds an identity "PCA" (IdentityPCA), so the query side (which projects
with the level's PCA) needs no special case. A none store lives next to the pca one, in
<site>__nopca (<site>__gray__nopca for the gray map); it is never written into the pca store.
Load-time truncation (coarse.use_dim): the first k PCA dims, re-normalised per cell; the same
truncated PCA projects the query, so map and query stay consistent.
"""

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rasterio import Affine

from geoloc.offline import preprocess as pp
from geoloc.offline.map_prep import code_version

MAP_KINDS = ("rgb", "gray")
PROJECTIONS = ("pca", "none")
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


# ---- configuration helpers -----------------------------------------------------------------

def store_dir(site, map_kind: str = "rgb", root="outputs/map_store", projection: str = "pca") -> Path:
    """Feature store of a site: <root>/<site> (rgb, the original layout), <root>/<site>__gray, and
    with projection none the same name plus __nopca (a separate store, 384-d)."""
    if map_kind not in MAP_KINDS:
        raise ValueError(f"features.map_kind must be one of {MAP_KINDS}, got {map_kind!r}")
    if projection not in PROJECTIONS:
        raise ValueError(f"features.projection must be one of {PROJECTIONS}, got {projection!r}")
    name = (str(site) if map_kind == "rgb" else f"{site}__{map_kind}") + ("__nopca" if projection == "none" else "")
    return Path(root) / name


def store_for(cfg: dict, site) -> Path:
    """store_dir of a site for a full config (paths.map_store, features.map_kind, features.projection)."""
    f = cfg["features"]
    return store_dir(site, f.get("map_kind", "rgb"), cfg["paths"]["map_store"], f.get("projection", "pca"))


def pca_dim_for(fcfg: dict, cell_m: float) -> int:
    """Stored dims of one level: features.pca_dim (an int for every level, or a mapping
    {cell_m: dim}), or the model's own dim when features.projection is none."""
    if fcfg.get("projection", "pca") == "none":
        return int(fcfg["model"]["dim"])
    d = fcfg["pca_dim"]
    if isinstance(d, dict):
        for k, v in d.items():
            if abs(float(k) - float(cell_m)) < 1e-6:
                return int(v)
        raise KeyError(f"features.pca_dim has no entry for {float(cell_m):g} m "
                       f"(has {sorted(float(k) for k in d)})")
    return int(d)


# ---- grid geometry -------------------------------------------------------------------------

@dataclass
class GridSpec:
    """A cell grid: cell (row, col) covers transform * (col, row) .. (col + 1, row + 1)."""
    cell_m: float
    transform: Affine   # cell (col, row) corner-origin -> (E, N); north up
    rows: int
    cols: int


def grid_spec(bounds_utm, cell_m: float) -> GridSpec:
    """Grid covering bounds (left, bottom, right, top), origin snapped outward to multiples of
    cell_m, so the grids of different levels nest (a 32 m cell = 2 x 2 cells of 16 m)."""
    left, bottom, right, top = bounds_utm
    x0, y0 = np.floor(left / cell_m) * cell_m, np.ceil(top / cell_m) * cell_m
    cols = int(np.ceil((right - x0) / cell_m - 1e-9))
    rows = int(np.ceil((y0 - bottom) / cell_m - 1e-9))
    return GridSpec(cell_m, Affine(cell_m, 0.0, x0, 0.0, -cell_m, y0), rows, cols)


def tile_starts(n_cells: int, tile: int, stride: int, offset: int = 0) -> np.ndarray:
    """Start cells of the tiles along one axis (may be negative).

    The first tile starts (tile - stride) // 2 cells before the grid (shifted by `offset`,
    for the seam test), so every cell lies at least that far inside some tile.
    """
    if not 0 < stride <= tile:
        raise ValueError("need 0 < stride <= tile")
    margin = (tile - stride) // 2
    s = -margin + (offset % stride) - (stride if offset % stride else 0)
    starts = []
    while True:
        starts.append(s)
        if s + tile - margin >= n_cells:
            break
        s += stride
    return np.array(starts)


def window_weights(tile: int, kind: str = "hann", floor: float = 1e-3) -> np.ndarray:
    """(tile, tile) blending weight: 2-D Hann (sin^2, peak at the centre) or uniform."""
    if kind == "uniform":
        return np.ones((tile, tile), np.float32)
    if kind != "hann":
        raise ValueError(f"unknown window {kind}")
    h = np.sin(np.pi * (np.arange(tile) + 0.5) / tile) ** 2
    return np.maximum(np.outer(h, h), floor).astype(np.float32)


def cell_valid_fraction(valid_px: np.ndarray, patch_px: int) -> np.ndarray:
    """Fraction of valid pixels in each patch_px x patch_px block (rows, cols)."""
    h, w = valid_px.shape
    b = valid_px[:h // patch_px * patch_px, :w // patch_px * patch_px]
    b = b.reshape(h // patch_px, patch_px, w // patch_px, patch_px)
    return b.mean(axis=(1, 3)).astype(np.float32)


def read_cells(prepared_map, grid: GridSpec, row0: int, col0: int, n_rows: int, n_cols: int,
               patch_px: int, resampling: str = "average"):
    """Map pixels for cells [row0, row0 + n_rows) x [col0, col0 + n_cols) at cell/patch_px m/px.

    Returns (rgb (H, W, 3) uint8, valid (H, W) bool). Outside the map: black and invalid. A
    gray map (1 band) is returned as 3 identical channels, the input the encoder expects.
    """
    c = grid.cell_m
    left = grid.transform.c + col0 * c
    top = grid.transform.f - row0 * c
    win = prepared_map.read((left, top - n_rows * c, left + n_cols * c, top),
                            gsd_m=c / patch_px, resampling=resampling)
    img = np.transpose(win.data, (1, 2, 0))
    if img.shape[-1] == 1:
        img = np.repeat(img, 3, axis=-1)
    return np.ascontiguousarray(img), win.valid


# ---- encoders ------------------------------------------------------------------------------

class Dinov2Encoder:
    """DINOv2 via torch.hub; returns final-layer, normalised patch tokens.

    __call__(tiles uint8 (B, H, W, 3)) -> float32 (B, H / 14, W / 14, 384). The CLS and
    register tokens are dropped. Uses the local hub cache if present (works offline).
    """

    def __init__(self, model_cfg: dict, device: str | None = None, fp16: bool = True):
        import torch
        self.torch = torch
        self.name = model_cfg["name"]
        self.patch_px = int(model_cfg["patch_px"])
        self.dim = int(model_cfg["dim"])
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.fp16 = fp16 and self.device == "cuda"
        hub = Path(torch.hub.get_dir())
        local = hub / (model_cfg["repo"].replace("/", "_") + "_main")
        if local.exists():
            model = torch.hub.load(str(local), self.name, source="local")
        else:
            model = torch.hub.load(model_cfg["repo"], self.name, trust_repo=True)
        model = model.to(self.device).eval()
        self.model = model.half() if self.fp16 else model
        self.mean = torch.tensor(IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=self.device).view(1, 3, 1, 1)
        ckpts = sorted((hub / "checkpoints").glob(f"{self.name.replace('_reg', '')}_reg*"
                                                  if "_reg" in self.name else f"{self.name}_*"))
        self.weights_file = str(ckpts[0]) if ckpts else None

    def describe(self, model_cfg: dict) -> dict:
        sha = None
        if self.weights_file:
            sha = hashlib.sha256(Path(self.weights_file).read_bytes()).hexdigest()
        return {"repo": model_cfg["repo"], "name": self.name, "weights_file": self.weights_file,
                "weights_sha256": sha, "layer": "final block, after norm (x_norm_patchtokens)",
                "tokens": "patch tokens only (CLS and registers dropped)",
                "patch_px": self.patch_px, "embed_dim": self.dim, "fp16": self.fp16,
                "input_norm": {"mean": IMAGENET_MEAN.tolist(), "std": IMAGENET_STD.tolist()},
                "device": self.device}

    def __call__(self, tiles: np.ndarray, masks: np.ndarray | None = None,
                 mask_mode: str = "token") -> np.ndarray:
        """masks: optional (B, H / 14, W / 14) bool, True = empty patch (no image there).
        mask_mode "token": those patches are replaced by the model's learned mask token
        (DINOv2 is trained with masked patches); "attention": no token may attend to them,
        so the image tokens only see image tokens (the empty patches' own outputs are junk)."""
        torch = self.torch
        b, h, w, _ = tiles.shape
        with torch.inference_mode():
            x = torch.from_numpy(np.ascontiguousarray(tiles)).to(self.device)
            x = x.permute(0, 3, 1, 2).float().div_(255.0).sub_(self.mean).div_(self.std)
            x = x.half() if self.fp16 else x
            if masks is None:
                tok = self.model.forward_features(x)["x_norm_patchtokens"]
            else:
                m = torch.from_numpy(np.ascontiguousarray(masks)).to(self.device).reshape(b, -1)
                if mask_mode == "token":
                    tok = self.model.forward_features(x, masks=m)["x_norm_patchtokens"]
                elif mask_mode == "attention":
                    tok = self._forward_key_masked(x, m)
                else:
                    raise ValueError(f"unknown mask_mode {mask_mode!r}")
            tok = tok.float().reshape(b, h // self.patch_px, w // self.patch_px, -1)
            return tok.cpu().numpy()

    def _forward_key_masked(self, x, empty):
        """forward_features with masked-out keys: same blocks and weights, but attention to
        empty patches is disabled (CLS and register tokens stay visible)."""
        torch, model = self.torch, self.model
        n_extra = 1 + model.num_register_tokens
        keep = torch.cat([torch.ones(empty.shape[0], n_extra, dtype=torch.bool,
                                     device=empty.device), ~empty], dim=1)
        bias = keep[:, None, None, :]                       # (B, 1, 1, N): True = may attend

        def attn(mod, t):
            B, N, C = t.shape
            qkv = mod.qkv(t).reshape(B, N, 3, mod.num_heads, C // mod.num_heads)
            q, k, v = [a.transpose(1, 2) for a in torch.unbind(qkv, 2)]
            o = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=bias)
            return mod.proj(o.transpose(1, 2).reshape(B, N, C))

        t = model.prepare_tokens_with_masks(x)
        for blk in model.blocks:
            t = t + blk.ls1(attn(blk.attn, blk.norm1(t)))
            t = t + blk.ls2(blk.mlp(blk.norm2(t)))
        return model.norm(t)[:, n_extra:]


# ---- PCA -----------------------------------------------------------------------------------

@dataclass
class PCA:
    mean: np.ndarray          # (C,)
    components: np.ndarray    # (D, C), orthonormal rows
    explained_variance_ratio: np.ndarray  # (D,)
    n_samples: int

    def project(self, tokens: np.ndarray) -> np.ndarray:
        """(..., C) -> (..., D): (x - mean) @ components.T. Not normalised."""
        return (tokens - self.mean) @ self.components.T

    def to_dict(self) -> dict:
        return {"n_samples": self.n_samples, "mean": self.mean.tolist(),
                "components": self.components.tolist(),
                "explained_variance_ratio": self.explained_variance_ratio.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "PCA":
        if d.get("identity"):
            return IdentityPCA(int(d["dim"]))
        return cls(np.asarray(d["mean"], np.float32), np.asarray(d["components"], np.float32),
                   np.asarray(d["explained_variance_ratio"], np.float32), int(d["n_samples"]))


class IdentityPCA(PCA):
    """No projection (features.projection: none): project() returns the tokens unchanged, so the
    map and the query stay in the encoder's own space. Stored in a manifest as {"identity": true,
    "dim": C}; components is the identity only so shape-based code (truncation, D) keeps working."""

    def __init__(self, dim: int):
        super().__init__(np.zeros(dim, np.float32), np.eye(dim, dtype=np.float32),
                         np.full(dim, 1.0 / dim, np.float32), 0)

    def project(self, tokens: np.ndarray) -> np.ndarray:
        return tokens

    def to_dict(self) -> dict:
        d = int(self.components.shape[0])
        return {"identity": True, "dim": d, "n_samples": 0,
                "explained_variance_ratio": self.explained_variance_ratio.tolist()}


def fit_pca(samples: np.ndarray, dim: int) -> PCA:
    """PCA by eigen-decomposition of the sample covariance (float64). Signs fixed (largest
    loading positive) so the result is deterministic."""
    if len(samples) <= dim:
        raise ValueError(f"need more than {dim} samples for PCA, got {len(samples)}")
    x = samples.astype(np.float64)
    mean = x.mean(axis=0)
    xc = x - mean
    var, vec = np.linalg.eigh(xc.T @ xc / (len(x) - 1))
    order = np.argsort(var)[::-1]
    var, comps = var[order], vec[:, order[:dim]].T
    comps *= np.sign(comps[np.arange(dim), np.abs(comps).argmax(axis=1)])[:, None]
    return PCA(mean.astype(np.float32), comps.astype(np.float32),
               (var[:dim] / var.sum()).astype(np.float32), len(samples))


def sample_tokens_for_pca(prepared_map, encoder, grid: GridSpec, fcfg: dict,
                          rng: np.random.Generator) -> np.ndarray:
    """Tokens of valid, tile-interior cells from randomly chosen tiles of this map."""
    T, S, p = fcfg["tile_patches"], fcfg["stride_patches"], encoder.patch_px
    rs, cs = tile_starts(grid.rows, T, S), tile_starts(grid.cols, T, S)
    pairs = [(r, c) for r in rs for c in cs]
    order = rng.permutation(len(pairs))[:fcfg["pca_sample_tiles"]]
    interior = window_weights(T, "hann") >= 0.5
    out = []
    for k in order:
        r, c = pairs[k]
        img, vpx = read_cells(prepared_map, grid, r, c, T, T, p, fcfg["resampling"])
        img = pp.apply(img, vpx, p, pp.settings(fcfg.get("preprocess")))     # features.preprocess (default off)
        ok = (cell_valid_fraction(vpx, p) >= fcfg["min_valid_frac"]) & interior
        if ok.sum() == 0:
            continue
        out.append(encoder(img[None])[0][ok])
    if not out:
        raise ValueError("no valid map cells found for the PCA sample")
    tok = np.concatenate(out)
    n = min(len(tok), fcfg["pca_sample_cells"])
    return tok[rng.choice(len(tok), n, replace=False)]


# ---- encoding one level --------------------------------------------------------------------

@dataclass
class LevelResult:
    features: np.ndarray      # (rows, cols, D) float16, L2-normalised, 0 where invalid
    valid: np.ndarray         # (rows, cols) bool
    valid_frac: np.ndarray    # (rows, cols) float32, fraction of valid map pixels
    grid: GridSpec
    pca: PCA
    row_starts: np.ndarray    # tile layout (for drawing seams)
    col_starts: np.ndarray
    tiles_encoded: int
    seconds: float


def encode_level(prepared_map, encoder, cell_m: float, fcfg: dict, bounds_utm=None,
                 pca: PCA | None = None, origin_offset=(0, 0), out: dict | None = None,
                 window: str | None = None, seed: int = 0) -> LevelResult:
    """Encode the map (or a sub-window `bounds_utm`) at one cell size.

    pca: reuse a projection (e.g. the seam test encodes the same area twice); otherwise one is
    fitted on this map. out: optional preallocated arrays (e.g. memmaps) with keys
    'features', 'valid', 'valid_frac'. origin_offset: tile-layout shift in cells (rows, cols).
    """
    t0 = time.time()
    T, S, p = fcfg["tile_patches"], fcfg["stride_patches"], encoder.patch_px
    pps = pp.settings(fcfg.get("preprocess"))        # features.preprocess: local normalisation of the strips before the encoder (default off)
    grid = grid_spec(bounds_utm or prepared_map.bounds, cell_m)
    rng = np.random.default_rng(seed)
    if pca is None and fcfg.get("projection", "pca") == "none":
        pca = IdentityPCA(pca_dim_for(fcfg, cell_m))
    if pca is None:
        pca = fit_pca(sample_tokens_for_pca(prepared_map, encoder, grid, fcfg, rng),
                      pca_dim_for(fcfg, cell_m))
    D = pca.components.shape[0]
    rs = tile_starts(grid.rows, T, S, origin_offset[0])
    cs = tile_starts(grid.cols, T, S, origin_offset[1])
    w = window_weights(T, window or fcfg["window"], fcfg["window_floor"])
    if out is None:
        out = {"features": np.zeros((grid.rows, grid.cols, D), np.float16),
               "valid": np.zeros((grid.rows, grid.cols), bool),
               "valid_frac": np.zeros((grid.rows, grid.cols), np.float32)}
    c0, ncb = cs[0], cs[-1] + T - cs[0]         # buffer columns [c0, c0 + ncb)
    acc = np.zeros((T, ncb, D), np.float32)
    wsum = np.zeros((T, ncb), np.float32)
    frac = np.zeros((T, ncb), np.float32)
    buf_r0 = rs[0]
    n_enc = 0

    def flush(n: int):
        """Finalise buffer rows [buf_r0, buf_r0 + n) that fall inside the grid."""
        for k in range(n):
            r = buf_r0 + k
            if not 0 <= r < grid.rows:
                continue
            a = acc[k, -c0:-c0 + grid.cols]
            ws = wsum[k, -c0:-c0 + grid.cols]
            fr = frac[k, -c0:-c0 + grid.cols]
            ok = (fr >= fcfg["min_valid_frac"]) & (ws > 0)
            f = np.where(ok[:, None], a / np.maximum(ws, 1e-12)[:, None], 0.0)
            norm = np.linalg.norm(f, axis=1, keepdims=True)
            out["features"][r] = np.where(ok[:, None], f / np.maximum(norm, 1e-12), 0.0)
            out["valid"][r] = ok
            out["valid_frac"][r] = fr

    for r in rs:
        if r > buf_r0:  # rows above this tile row are final: write them, slide the buffer
            k = r - buf_r0
            flush(k)
            for b in (acc, wsum, frac):
                b[:-k] = b[k:]
                b[-k:] = 0
            buf_r0 = r
        strip, vpx = read_cells(prepared_map, grid, r, c0, T, ncb, p, fcfg["resampling"])
        strip = pp.apply(strip, vpx, p, pps)                                  # features.preprocess (default off)
        frac[:] = cell_valid_fraction(vpx, p)
        todo = [c for c in cs if frac[:, c - c0:c - c0 + T].max() >= fcfg["min_valid_frac"]]
        for i in range(0, len(todo), fcfg["batch_size"]):
            batch = todo[i:i + fcfg["batch_size"]]
            tiles = np.stack([strip[:, (c - c0) * p:(c - c0 + T) * p] for c in batch])
            proj = pca.project(encoder(tiles))           # (B, T, T, D)
            for c, f in zip(batch, proj):
                j = c - c0
                acc[:, j:j + T] += w[..., None] * f
                wsum[:, j:j + T] += w
            n_enc += len(batch)
    flush(T)
    return LevelResult(out["features"], out["valid"], out["valid_frac"], grid, pca, rs, cs,
                       n_enc, time.time() - t0)


# ---- storage -------------------------------------------------------------------------------

def level_name(cell_m: float) -> str:
    return f"l{int(round(cell_m)):03d}m"


def _map_source(prepared_map) -> dict:
    man = getattr(prepared_map, "manifest", {}) or {}
    return {"map_manifest": man.get("code_version"), "map_params": man.get("params")}


def check_store_compatible(old: dict, new: dict) -> None:
    """Raise ValueError if an existing store manifest was built from another map kind, model
    weights or prepared map (keys missing from an old manifest are not compared; a missing
    map_kind means rgb)."""
    diffs = []
    if old.get("projection", "pca") != new.get("projection", "pca"):
        diffs.append(f"projection {old.get('projection', 'pca')!r} != {new.get('projection', 'pca')!r}")
    if old.get("map_kind", "rgb") != new["map_kind"]:
        diffs.append(f"map_kind {old.get('map_kind', 'rgb')!r} != {new['map_kind']!r}")
    if old.get("preprocess") != new.get("preprocess"):
        diffs.append(f"preprocess {old.get('preprocess')!r} != {new.get('preprocess')!r}")
    a, b = (old.get("model") or {}).get("weights_sha256"), (new.get("model") or {}).get("weights_sha256")
    if a is not None and b is not None and a != b:
        diffs.append(f"model weights_sha256 {a[:12]} != {b[:12]}")
    for k in ("map_manifest", "map_params"):
        if old.get(k) is not None and new.get(k) is not None and old[k] != new[k]:
            diffs.append(f"{k} {old[k]} != {new[k]}")
    if diffs:
        raise ValueError("feature store was built from a different source: " + "; ".join(diffs)
                         + ". Encode into a new store (or delete the old one).")


def write_feature_grids(prepared_map, encoder, fcfg: dict, out_dir, model_desc: dict,
                        cell_sizes=None, seed: int = 0, log=print, overwrite: bool = False) -> dict:
    """Encode levels to out_dir/<level>_{features,valid,valid_frac}.npy and merge them into
    out_dir/manifest.json (written after each level, so finished levels survive a crash).

    cell_sizes: the levels to encode (default features.cell_sizes_m; callers normally pass
    geoloc.coarse.levels.encoding_levels(cfg)). The map kind is the PreparedMap's (`kind`,
    default features.map_kind / rgb). An existing manifest must come from the same map kind,
    model weights and prepared map (check_store_compatible); a level already in it is replaced
    only with overwrite=True."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    map_kind = getattr(prepared_map, "kind", None) or fcfg.get("map_kind", "rgb")
    if fcfg.get("map_kind", map_kind) != map_kind:
        raise ValueError(f"features.map_kind {fcfg['map_kind']!r} but the PreparedMap is {map_kind!r}")
    cells = [float(c) for c in (cell_sizes or fcfg.get("cell_sizes_m") or [])]
    if not cells:
        raise ValueError("no levels to encode: pass cell_sizes (encoding_levels(cfg))")
    header = {"map_dir": str(prepared_map.site_dir) if hasattr(prepared_map, "site_dir") else None,
              **_map_source(prepared_map), "map_kind": map_kind,
              "projection": fcfg.get("projection", "pca"), "model": model_desc, "seed": seed,
              **({"preprocess": pp.settings(fcfg.get("preprocess"))} if pp.settings(fcfg.get("preprocess")) else {})}
    man_path = out_dir / "manifest.json"
    levels = {}
    if man_path.exists():
        old = json.loads(man_path.read_text())
        check_store_compatible(old, header)
        levels = {float(lv["cell_m"]): lv for lv in old.get("levels", [])}
        clash = [c for c in cells if c in levels]
        if clash and not overwrite:
            raise FileExistsError(f"levels {[f'{c:g}' for c in clash]} already in {man_path}: "
                                  "pass overwrite=True to replace them")

    def save():
        manifest = {**header, "code_version": code_version(),
                    "levels": [levels[c] for c in sorted(levels)]}
        man_path.write_text(json.dumps(manifest))
        return manifest

    manifest = None
    for cell in cells:
        grid = grid_spec(prepared_map.bounds, cell)
        name = level_name(cell)
        D = pca_dim_for(fcfg, cell)
        files = {k: f"{name}_{k}.npy" for k in ("features", "valid", "valid_frac")}
        out = {"features": np.lib.format.open_memmap(out_dir / files["features"], "w+",
                                                     np.float16, (grid.rows, grid.cols, D)),
               "valid": np.lib.format.open_memmap(out_dir / files["valid"], "w+", bool,
                                                  (grid.rows, grid.cols)),
               "valid_frac": np.lib.format.open_memmap(out_dir / files["valid_frac"], "w+",
                                                       np.float32, (grid.rows, grid.cols))}
        res = encode_level(prepared_map, encoder, cell, fcfg, out=out, seed=seed)
        for a in out.values():
            a.flush()
        nbytes = sum((out_dir / f).stat().st_size for f in files.values())
        levels[cell] = {
            "name": name, "cell_m": cell, "input_gsd_m": cell / encoder.patch_px,
            "rows": grid.rows, "cols": grid.cols, "dim": D, "dtype": "float16",
            "transform": list(grid.transform)[:6], "epsg": prepared_map.epsg,
            "map_kind": map_kind, "code_version": code_version(),
            "files": files, "n_valid": int(res.valid.sum()),
            "tiles": {"tile_patches": fcfg["tile_patches"], "stride_patches": fcfg["stride_patches"],
                      "row_starts": res.row_starts.tolist(), "col_starts": res.col_starts.tolist(),
                      "window": fcfg["window"], "window_floor": fcfg["window_floor"],
                      "encoded": res.tiles_encoded},
            "min_valid_frac": fcfg["min_valid_frac"], "resampling": fcfg["resampling"],
            "pca": res.pca.to_dict(), "bytes": nbytes,
            # features.record_times = false (the competition preprocess): the encoding time goes to the log only, so the store (and the
            # map statistics key, which hashes this entry) is the same on every run
            **({"seconds": round(res.seconds, 1)} if fcfg.get("record_times", True) else {})}
        manifest = save()
        log(f"  {name}: {grid.rows} x {grid.cols} cells ({res.valid.mean():.0%} valid), "
            f"{res.tiles_encoded} tiles, {res.seconds:.1f} s, {nbytes / 2**20:.1f} MiB, "
            + (f"no PCA, {D} dims" if isinstance(res.pca, IdentityPCA)
               else f"PCA {D} dims keep {res.pca.explained_variance_ratio.sum():.0%} of variance"))
    return manifest


@dataclass
class FeatureGrid:
    features: np.ndarray   # (rows, cols, D) float16 memmap, L2-normalised, 0 where invalid
    valid: np.ndarray      # (rows, cols) bool
    valid_frac: np.ndarray
    transform: Affine      # cell (col, row) -> (E, N)
    epsg: int
    cell_m: float
    pca: PCA
    meta: dict             # the level's manifest entry
    store_dir: Path | None = None   # where the level was loaded from (coarse statistics cache)


def available_levels(store_dir) -> list[float]:
    p = Path(store_dir) / "manifest.json"
    return [lv["cell_m"] for lv in json.loads(p.read_text())["levels"]] if p.exists() else []


def truncate_unit(features: np.ndarray, k: int, chunk_rows: int = 256) -> np.ndarray:
    """(rows, cols, D) -> (rows, cols, k) float16: the first k dims, each cell re-normalised to
    unit length (zero vectors stay zero). Chunked, so a memmap is read row band by row band."""
    out = np.empty(features.shape[:2] + (k,), np.float16)
    for a in range(0, features.shape[0], chunk_rows):
        f = np.asarray(features[a:a + chunk_rows, :, :k], np.float32)
        n = np.linalg.norm(f, axis=-1, keepdims=True)
        out[a:a + chunk_rows] = np.where(n > 0, f / np.maximum(n, 1e-12), 0.0)
    return out


def truncate_pca(pca: PCA, k: int) -> PCA:
    """The PCA with only its first k components (what a k-dim query projection uses)."""
    return PCA(pca.mean, pca.components[:k], pca.explained_variance_ratio[:k], pca.n_samples)


def load_feature_level(store_dir, cell_m: float, mmap: bool = True,
                       use_dim: int | None = None) -> FeatureGrid:
    """One level of a store. use_dim (coarse.use_dim): keep the first use_dim PCA dims,
    re-normalised per cell (loaded into memory), with the PCA truncated to match; None = all."""
    store_dir = Path(store_dir)
    man = json.loads((store_dir / "manifest.json").read_text())
    lv = next((l for l in man["levels"] if abs(l["cell_m"] - cell_m) < 1e-6), None)
    if lv is None:
        have = sorted(float(l["cell_m"]) for l in man["levels"])
        raise KeyError(f"no {float(cell_m):g} m level in {store_dir} (encoded: {have}); encode it "
                       f"with scripts/encode_map.py --cells {float(cell_m):g}")
    mode = "r" if mmap else None

    def load(k):
        return np.load(store_dir / lv["files"][k], mmap_mode=mode)
    features, pca = load("features"), PCA.from_dict(lv["pca"])
    if use_dim is not None:
        k = int(use_dim)
        if not 0 < k <= features.shape[2]:
            raise ValueError(f"coarse.use_dim {k} must be in 1..{features.shape[2]} "
                             f"(stored dims of {lv['name']})")
        if k < features.shape[2]:
            features, pca = truncate_unit(features, k), truncate_pca(pca, k)
        lv = {**lv, "use_dim": k}
    return FeatureGrid(features, load("valid"), load("valid_frac"), Affine(*lv["transform"]),
                       lv["epsg"], lv["cell_m"], pca, lv, store_dir)


# ---- brute-force similarity (checks and viewing only; the real search is step 3) ----------

def window_similarity(features: np.ndarray, query: np.ndarray, query_valid: np.ndarray,
                      device: str | None = None) -> np.ndarray:
    """Mean cosine between a query window (h, w, D) and the grid at every placement.

    Returns (rows - h + 1, cols - w + 1): out[y, x] = mean over valid query cells of
    <q[i, j], F[y + i, x + j]> (grid features are unit vectors or 0 where invalid).
    `features` may be the float16 memmap: it is converted to float32 on the device, so a
    large grid never needs a float32 copy in host memory when a GPU is available.
    """
    import torch
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    q = np.where(query_valid[..., None], query, 0).astype(np.float32)
    n = max(int(query_valid.sum()), 1)
    with torch.inference_mode():
        F = torch.from_numpy(np.array(features)).to(device).float()  # fp16 copy, writable
        K = torch.from_numpy(q).to(device)
        r = torch.nn.functional.conv2d(F.permute(2, 0, 1)[None], K.permute(2, 0, 1)[None])
        return (r[0, 0] / n).cpu().numpy()
