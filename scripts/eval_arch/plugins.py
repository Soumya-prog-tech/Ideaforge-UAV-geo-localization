"""Plug-in interfaces of the architecture eval harness (scripts/eval_arch/harness.py) and the built-in baselines.

(a) Re-rank descriptor: what CFOG and MIND are in geoloc/coarse/cfog_rerank.py.
        describe(images (B, H, W) float32 gray at the re-rank GSD, valid (B, H, W) bool, device)
            -> (desc (B, C, H, W) float32, unit length per pixel, ok (B, H, W) bool)
    The harness scores every pool candidate with the pipeline's own masked FFT correlation (cfog_rerank.best_score: best mean dot
    product over the query rotations and +-shift_cells, at least half of the query's valid pixels over valid map) and fuses
    z(DINOv2 score) + alpha x z(descriptor score) over the pool. `alpha` is fixed by the plug-in before it sees the held-out frames.

(b) Coarse feature extractor: what DINOv2 + W is in the pipeline.
        query(ctx) -> object with features (R, n, n, D) unit, valid (R, n, n), offsets_deg, polarity, n, cell_m, footprint_m, member
        window(ctx) -> geoloc.coarse.window.SearchWindow (features (H, W, D) unit, valid, the grid's cell lattice)
    The harness then runs the pipeline's coarse_search (correlation, allowed mask, NMS, peaks) on them. ctx: FrameContext.
    PixelExtractor implements both from one function, features(images (B, S, S) uint8, valid, patch_px) -> (B, S/p, S/p, D), ok,
    applied to the pipeline's normalised query canvases and to the gray map read on the grid's cell lattice: a new extractor only writes
    that function. DinoW is the pipeline itself (build_query + the stored map feature grid).

Built-ins: re-rank CFOG (alpha 2.0, the shipped re-rank), MIND (alpha 3.0, radius 1, sigma 1.0; docs/analysis/mind_rerank.md); extractors
dinov2_w (the pipeline, GPU) and cfog_cells (CFOG orientation histograms pooled per cell, 2 x 2 sub-cells, 36-D, at cell_m / 4 m/px; a hand-made CPU reference).
"""

from dataclasses import dataclass
from types import SimpleNamespace

import cv2
import numpy as np

# ---------------------------------------------------------------- (a) re-rank descriptors

class RerankDescriptor:
    name = "base"
    alpha = 1.0

    def describe(self, images: np.ndarray, valid: np.ndarray, device=None) -> tuple:
        raise NotImplementedError


class CFOG(RerankDescriptor):
    name, alpha = "cfog", 2.0

    def __init__(self, n_orient: int = 9, sigma_px: float = 0.8):
        self.n_orient, self.sigma_px = n_orient, sigma_px

    def describe(self, images, valid, device=None):
        from geoloc.coarse.cfog import cfog
        out = [cfog(g, v, self.n_orient, self.sigma_px, device=device) for g, v in zip(images, valid)]
        return np.stack([d for d, _ in out]), np.stack([o for _, o in out])


class MIND(RerankDescriptor):
    name, alpha = "mind", 3.0

    def __init__(self, radius: int = 1, sigma: float = 1.0):
        self.radius, self.sigma = radius, sigma

    def describe(self, images, valid, device=None):
        from geoloc.coarse.mind import mind_batch
        return mind_batch(images, valid, self.radius, self.sigma, device)


# ---------------------------------------------------------------- (b) coarse feature extractors

@dataclass
class FrameContext:
    """What an extractor may use for one frame: the pipeline (loc.pipe), the decoded image, metadata row, camera, the level (cell_m),
    the prior (E, N) in the map zone, the search radius, the coarse config at this level."""
    loc: object
    img: np.ndarray
    meta: object
    cam: dict
    cell_m: float
    prior_en: tuple
    radius_m: float
    ccfg: dict

    @property
    def grid(self):
        return self.loc.pipe.grids[float(self.cell_m)]


class CoarseExtractor:
    name = "base"

    def query(self, ctx: FrameContext):
        raise NotImplementedError

    def window(self, ctx: FrameContext, query_cells: int):
        raise NotImplementedError


class DinoW(CoarseExtractor):
    """The pipeline's coarse step: DINOv2 + W query encoding (build_query) and the stored map features (search_window)."""
    name = "dinov2_w"

    def query(self, ctx):
        from geoloc.coarse.query import build_query
        from geoloc.coarse.stats import encoder_of, grid_transform
        g = ctx.grid
        return build_query(ctx.img, ctx.meta, ctx.cam, ctx.ccfg, g.pca, ctx.loc.pipe.encoder, g.epsg, ctx.prior_en,
                           grid_transform(g, ctx.ccfg.get("query") or {}, encoder=encoder_of(ctx.ccfg)))

    def window(self, ctx, query_cells):
        from geoloc.coarse.search import search_window
        return search_window(ctx.grid, ctx.prior_en, ctx.radius_m, query_cells, ctx.ccfg)


class PixelExtractor(CoarseExtractor):
    """An extractor defined by features() on pixels: queries = the pipeline's normalised canvases (n x patch_px px per side at
    cell_m / patch_px m/px, rotations and polarities of coarse.rotation / coarse.query.polarity), map = the gray map read on the stored
    grid's cell lattice at the same GSD."""
    name = "pixels"
    patch_px = 14

    def features(self, images: np.ndarray, valid: np.ndarray, patch_px: int) -> tuple:
        """images (B, S, S) uint8, valid (B, S, S) bool, S = m x patch_px -> (feat (B, m, m', D) float32 unit, ok (B, m, m') bool)."""
        raise NotImplementedError

    def query(self, ctx):
        from geoloc.coarse.query import MASKED_FILLS, apply_polarity, canvas_cells, fill_empty, footprint_size_m, normalise_rotations, rotation_offsets
        p, cell, epsg = self.patch_px, float(ctx.cell_m), ctx.grid.epsg
        offsets = rotation_offsets(ctx.ccfg["rotation"])
        fw, fh, diag = footprint_size_m(ctx.meta, ctx.cam, epsg, ctx.prior_en)
        n = canvas_cells(diag, cell)
        canv, vpx = normalise_rotations(ctx.img, ctx.meta, ctx.cam, cell / p, epsg, offsets, n * p, ctx.prior_en)
        canv, vpx, offsets, pol = apply_polarity(canv, vpx, offsets, ctx.ccfg["query"].get("polarity", "normal"))
        mode = ctx.ccfg["query"]["fill"]
        filled = np.stack([fill_empty(c, v, "mean" if mode in MASKED_FILLS else mode) for c, v in zip(canv, vpx)])
        gray = np.stack([(c.mean(axis=-1) if c.ndim == 3 else c).astype(np.uint8) for c in filled])
        f, ok = self.features(gray, vpx, p)
        f = np.where(ok[..., None], f, 0).astype(np.float32)
        return SimpleNamespace(features=f, valid=ok, offsets_deg=np.asarray(offsets, float), polarity=np.asarray(pol), n=n, cell_m=cell,
                               footprint_m=(fw, fh, diag), member=None, canvases=filled, valid_px=vpx)

    def window(self, ctx, query_cells):
        from geoloc.coarse.window import SearchWindow, window_cells
        g = ctx.grid
        rows, cols = g.valid.shape
        box = window_cells(g.transform, rows, cols, g.cell_m, ctx.prior_en, ctx.radius_m, query_cells, ctx.ccfg["window"]["margin_m"])
        if box is None:
            return None
        r0, r1, c0, c1 = box
        t = g.transform
        left, top = t.c + c0 * g.cell_m, t.f - r0 * g.cell_m
        bounds = (left, top - (r1 - r0) * g.cell_m, left + (c1 - c0) * g.cell_m, top)
        gray = ctx.loc.pipe.cfog_map or ctx.loc.pipe.map                     # the gray map (Locator sets cfog_map when the re-rank is on)
        w = gray.read(bounds, gsd_m=g.cell_m / self.patch_px, resampling="average")
        img = w.data[0] if w.data.shape[0] == 1 else w.data.mean(axis=0).astype(np.uint8)
        f, ok = self.features(img[None], w.valid[None], self.patch_px)
        f, ok = f[0], ok[0]
        return SearchWindow(np.where(ok[..., None], f, 0).astype(np.float16), ok, r0, c0, g.transform, g.cell_m, g.epsg,
                            (float(ctx.prior_en[0]), float(ctx.prior_en[1])))


class CFOGCells(PixelExtractor):
    """Hand-made reference: CFOG (9 orientations) per pixel, averaged over the 2 x 2 sub-cells of each cell (36-D), L2-normalised.
    A cell is valid when >= 50 % of its input pixels are valid and CFOG (eroded at borders) is defined somewhere in it."""
    name = "cfog_cells"
    patch_px = 4                                                             # cell_m / 4 m/px: 2 x 2 sub-cells of 2 x 2 px

    def features(self, images, valid, patch_px):
        from geoloc.coarse.cfog import cfog, erosion_radius
        out_f, out_ok = [], []
        for g, v in zip(images, valid):
            r = erosion_radius(0.8) + 1                                                  # reflect-pad so border cells keep a descriptor
            gp = cv2.copyMakeBorder(g.astype(np.float32), r, r, r, r, cv2.BORDER_REFLECT)
            vp = cv2.copyMakeBorder(v.astype(np.uint8), r, r, r, r, cv2.BORDER_REFLECT) > 0
            d, o = cfog(gp, vp, 9, 0.8)                                                # (9, H + 2r, W + 2r)
            d, o = d[:, r:-r, r:-r], o[r:-r, r:-r]
            m = g.shape[0] // patch_px, g.shape[1] // patch_px
            s = (m[1] * 2, m[0] * 2)
            sub = np.stack([cv2.resize((d[k] * o).astype(np.float32), s, interpolation=cv2.INTER_AREA) for k in range(len(d))])
            cnt = cv2.resize(o.astype(np.float32), s, interpolation=cv2.INTER_AREA)
            sub = sub / np.maximum(cnt, 1e-6)
            f = sub.reshape(len(d), m[0], 2, m[1], 2).transpose(1, 3, 0, 2, 4).reshape(m[0], m[1], -1)
            f = f / np.maximum(np.linalg.norm(f, axis=-1, keepdims=True), 1e-6)
            out_f.append(f.astype(np.float32))
            cell_in = cv2.resize(v.astype(np.float32), (m[1], m[0]), interpolation=cv2.INTER_AREA)       # input (not eroded) coverage
            cell_desc = cv2.resize(o.astype(np.float32), (m[1], m[0]), interpolation=cv2.INTER_AREA)
            out_ok.append((cell_in >= 0.5) & (cell_desc > 0))
        return np.stack(out_f), np.stack(out_ok)


RERANK = {"cfog": CFOG, "mind": MIND}
EXTRACTORS = {"dinov2_w": DinoW, "cfog_cells": CFOGCells}


def load(kind: str, spec: str):
    """A built-in name, or 'module.path:ClassName' for an external plug-in (importable from the repo root)."""
    table = RERANK if kind == "rerank" else EXTRACTORS
    if spec in table:
        return table[spec]()
    if ":" in spec:
        import importlib
        mod, cls = spec.split(":", 1)
        return getattr(importlib.import_module(mod), cls)()
    raise SystemExit(f"unknown {kind} plug-in {spec!r}: built-ins {sorted(table)} or module.path:ClassName")
