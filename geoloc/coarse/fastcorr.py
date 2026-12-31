"""Whole-map correlation with the map's spectra kept on the GPU (offline evaluation and training of
query transforms, docs/experiments T1). Not used by the pipeline.

    tm = TiledMap(grid)                              # once per feature level: FFT of the whole map in tiles
    scores, counts = tm.window_scores(q, qv, n)      # (R, Hp, Wp) like correlate() on the whole-map window

correlate_fft (geoloc.coarse.search) transforms the whole map again for every image, which costs far
more than the query side. Here the map is cut into overlapping T x T tiles (overlap-save: a tile gives
S = T - nmax + 1 valid output offsets per axis for any query up to nmax cells), their spectra are
computed once and stay on the device, and one batched complex matrix product per call correlates any
number of query canvases (rotations x transform variants) against all tiles. The output is the same
numerator and overlap count as correlate(), up to float32 rounding (a test checks it against the conv
backend), cut to the window that read_window would give for that query size, so the rest of the search
(search_from_scores) is the pipeline's own code.

Padding: the map sits inside a zero-padded plane P with `pad` cells on every side, so placements that
hang off the map (allowed when enough map is under the query) need no special case. Offset i of the
output is the canvas whose top-left is P cell i, i.e. grid cell i - pad.
"""

import numpy as np
import torch

from geoloc.coarse.window import SearchWindow, window_cells

NMAX = 35            # largest query canvas (cells) the tiling serves; thermal_dev_every3 has 17..33


def _block(arr, y0: int, x0: int, size: int):
    """arr[y0:y0+size, x0:x0+size] as float32 with zeros outside arr (arr may be a memmap)."""
    h, w = arr.shape[:2]
    out = np.zeros((size, size) + arr.shape[2:], np.float32)
    a0, a1, b0, b1 = max(y0, 0), min(y0 + size, h), max(x0, 0), min(x0 + size, w)
    if a1 > a0 and b1 > b0:
        out[a0 - y0:a1 - y0, b0 - x0:b1 - x0] = arr[a0:a1, b0:b1]
    return out


class TiledMap:
    """The spectra of one feature level (a FeatureGrid), see the module doc."""

    def __init__(self, grid, nmax: int = NMAX, tile: int = 128, device: str | None = None):
        rows, cols = grid.valid.shape
        self.grid, self.nmax, self.T = grid, nmax, tile
        self.Tb = tile // 2 + 1
        self.S = tile - nmax + 1
        self.pad = nmax // 2 + 2
        self.nti = -(-(rows + 2 * self.pad) // self.S)
        self.ntj = -(-(cols + 2 * self.pad) // self.S)
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        D, B, nT = grid.features.shape[2], tile * self.Tb, self.nti * self.ntj
        self.D = D
        valid = np.asarray(grid.valid, np.float32)
        with torch.inference_mode(False), torch.no_grad():     # plain tensors: training code differentiates through Mh
            self.Mh = torch.empty((B, nT, D), dtype=torch.complex64, device=self.dev)     # (bin, tile, channel)
            self.Vh = torch.empty((B, nT, 1), dtype=torch.complex64, device=self.dev)
            for ti in range(self.nti):
                for tj in range(self.ntj):
                    t, y0, x0 = ti * self.ntj + tj, ti * self.S - self.pad, tj * self.S - self.pad
                    f = torch.from_numpy(_block(grid.features, y0, x0, tile)).to(self.dev).permute(2, 0, 1)
                    self.Mh[:, t, :] = torch.fft.rfft2(f).reshape(D, B).T
                    v = torch.from_numpy(_block(valid, y0, x0, tile)).to(self.dev)
                    self.Vh[:, t, 0] = torch.fft.rfft2(v).reshape(B)
        self._geom = {}

    # -- geometry of the pipeline's whole-map window for a query of n cells -------------------------

    def geometry(self, n: int):
        """(r_lo, r_hi, c_lo, c_hi) of read_window(region whole_map) for an n-cell query."""
        if n not in self._geom:
            rows, cols = self.grid.valid.shape
            self._geom[n] = window_cells(self.grid.transform, rows, cols, self.grid.cell_m, (0.0, 0.0), 0.0, n,
                                         0.0, "whole_map")
        return self._geom[n]

    def window(self, n: int, prior_en=(0.0, 0.0)) -> SearchWindow:
        """A SearchWindow with the right geometry (row0, col0, transform) and no feature arrays: all the
        rest of the search needs of the window is its coordinates."""
        r_lo, _, c_lo, _ = self.geometry(n)
        g = self.grid
        return SearchWindow(np.zeros((0, 0, 0), np.float16), np.zeros((0, 0), bool), r_lo, c_lo, g.transform,
                            float(g.cell_m), g.epsg, (float(prior_en[0]), float(prior_en[1])), "whole_map")

    # -- correlation ---------------------------------------------------------------------------------

    def _bmm(self, Mh, Qh, R: int):
        """(B, nT, C) x (B, C, R) -> (R, nti*S, ntj*S): the per-bin channel sum, then the inverse FFTs."""
        T, S = self.T, self.S
        out = torch.bmm(Mh, Qh.conj())                                    # (B, nT, R)
        out = out.permute(1, 2, 0).reshape(-1, R, T, self.Tb)
        x = torch.fft.irfft2(out, s=(T, T))[:, :, :S, :S]                 # (nT, R, S, S)
        return x.reshape(self.nti, self.ntj, R, S, S).permute(2, 0, 3, 1, 4).reshape(R, self.nti * S, self.ntj * S)

    def correlate(self, q: torch.Tensor, qv: torch.Tensor, chunk: int = 12):
        """q (R, n, n, D) float, invalid cells 0 (on the device); qv (R, n, n) bool. Returns (scores, counts),
        each (R, nti*S, ntj*S) in P-offset coordinates: scores = masked mean cosine (0 where the count is 0),
        counts = cells valid in both, as correlate(). Differentiable in q (scores)."""
        R, n = q.shape[0], q.shape[1]
        if n > self.nmax:
            raise ValueError(f"query of {n} cells exceeds the tiling's nmax {self.nmax}")
        T = self.T
        sc, cn = [], []
        for a in range(0, R, chunk):
            qa, va = q[a:a + chunk], qv[a:a + chunk].to(q.dtype)
            r = len(qa)
            qp = qa.new_zeros((r, self.D, T, T))
            qp[:, :, :n, :n] = qa.permute(0, 3, 1, 2)
            qh = torch.fft.rfft2(qp).reshape(r, self.D, -1).permute(2, 1, 0).contiguous()      # (B, D, r)
            sc.append(self._bmm(self.Mh, qh, r))
            vp = qa.new_zeros((r, 1, T, T))
            vp[:, 0, :n, :n] = va
            vh = torch.fft.rfft2(vp).reshape(r, 1, -1).permute(2, 1, 0).contiguous()
            with torch.no_grad():
                cn.append(self._bmm(self.Vh, vh, r).round())
        sc, cn = torch.cat(sc), torch.cat(cn)
        return torch.where(cn > 0, sc / cn.clamp(min=1), torch.zeros_like(sc)), cn      # masked mean, as correlate()

    def crop(self, x: torch.Tensor, n: int) -> torch.Tensor:
        """Cut (R, ., .) P-offset arrays to the pipeline's window placements (Hp, Wp) for n cells."""
        r_lo, r_hi, c_lo, c_hi = self.geometry(n)
        return x[:, self.pad + r_lo:self.pad + r_hi - n + 1, self.pad + c_lo:self.pad + c_hi - n + 1]

    def window_scores(self, q: torch.Tensor, qv: torch.Tensor, n: int | None = None):
        """(scores, counts) of the whole-map window, shaped like correlate()'s output."""
        n = q.shape[1] if n is None else n
        sc, cn = self.correlate(q, qv)
        return self.crop(sc, n), self.crop(cn, n)
