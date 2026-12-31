"""Step 3, feature statistics: make the query's cell vectors look like the map's (M1, M2).

    coarse.query.stats: none | m1 | m2      (default none: nothing here runs, output unchanged)

Why. The query cells come from DINOv2 on a thermal photo, the map cells from DINOv2 on RGB. Even
after self-centring (coarse.query.center: self) the two sets of 128-d vectors have different
spreads: some dimensions vary a lot in the map and little in the query, or the reverse. These two
options test whether matching more of the map's statistics helps. Both need center: self.

Map statistics (MapStats), per store level, from the cells where the map is valid: the mean mu (D),
the per-dimension std sigma (D) and the covariance cov (D x D). Computed once in a chunked float64
pass and cached next to the store (`<store dir>.stats/l008m_d128.npz`, not inside the store); the
file carries a key of the level's manifest entry, so a re-encoded store recomputes it.

M1 (per-dimension std matching, query only; the map is untouched). After the query's self-centring,
per canvas: each dim is divided by the canvas's own std over its valid cells and multiplied by
sigma_map, then every cell is re-normalised. A std below `stats_eps` is clamped to it, so a flat
dimension is not blown up.

M2 (whitening, both sides). W = (cov + lam I)^(-1/2) with lam = m2_lambda x mean eigenvalue.
Map: (m - mu) W, re-normalised, applied to the loaded window (read_window) so nothing is
re-encoded; invalid cells stay 0. Query: self-centred, times W, re-normalised. m2_dims k keeps only
the k whitened directions of the largest eigenvalues (both sides then have k dims); null keeps all
(W is then the symmetric ZCA matrix, so cos is the same as for the eigenbasis).

CropTTA: apply_query_stats runs right after every center_cells (each crop is a canvas with its own
valid cells), so crops are treated like the full photo.
"""

import copy
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from geoloc.coarse import qtransform as qt

ENSEMBLE = "ensemble"       # several members' score maps, z-normalised and averaged (geoloc.coarse.search.ensemble_scores)
MODES = ("none", "m1", "m2") + qt.NEW_MODES + (ENSEMBLE,)        # the rest: geoloc/coarse/qtransform.py (docs/experiments T1)
DEFAULTS = {"stats": "none", "stats_eps": 1e-3, "m2_lambda": 0.1, "m2_dims": None,
            "coral_shrink": 0.5, "transform_dir": "auto", "transform_fold": "area", "ensemble": None, "transform_name": None}


def transform_folder(s: dict, encoder: str):
    """The folder of the fitted transforms of a stats setting: transform_dir if given, else outputs/query_transforms/<encoder>/<transform_name>
    (e.g. nce_place_384_syn_ref_S1), else the mode's own folder (the default, e.g. the Thermal-UAV nce_place_384)."""
    if s["transform_dir"] != "auto":
        return s["transform_dir"]
    if s.get("transform_name"):
        return qt.variant_dir(encoder, s["transform_name"])
    return qt.variant_dir(encoder, qt.fit_variant(s["stats"]))


def settings(qcfg: dict) -> dict:
    """coarse.query's statistics options with the defaults filled in, validated."""
    s = {k: (qcfg or {}).get(k, v) for k, v in DEFAULTS.items()}
    if s["stats"] not in MODES:
        raise ValueError(f"coarse.query.stats must be one of {MODES}, got {s['stats']!r}")
    if s["stats"] != "none" and (qcfg or {}).get("center", "none") != "self":
        raise ValueError(f"coarse.query.stats {s['stats']} works on self-centred cells: set "
                         "coarse.query.center: self")
    if float(s["stats_eps"]) <= 0:
        raise ValueError(f"coarse.query.stats_eps must be > 0, got {s['stats_eps']!r}")
    if float(s["m2_lambda"]) < 0:
        raise ValueError(f"coarse.query.m2_lambda must be >= 0, got {s['m2_lambda']!r}")
    if s["m2_dims"] is not None and int(s["m2_dims"]) < 1:
        raise ValueError(f"coarse.query.m2_dims must be null or >= 1, got {s['m2_dims']!r}")
    if not 0.0 <= float(s["coral_shrink"]) <= 1.0:
        raise ValueError(f"coarse.query.coral_shrink must be in [0, 1], got {s['coral_shrink']!r}")
    if s["transform_fold"] not in ("area", "all"):
        raise ValueError(f"coarse.query.transform_fold must be area or all, got {s['transform_fold']!r}")
    if s["stats"] == ENSEMBLE:
        mem = s["ensemble"]
        if not isinstance(mem, (list, tuple)) or len(mem) < 2:
            raise ValueError(f"coarse.query.stats ensemble needs coarse.query.ensemble: a list of at least two modes, got {mem!r}")
        bad = [m for m in mem if m in ("none", "m2", ENSEMBLE) or m not in MODES]
        if bad:
            raise ValueError(f"coarse.query.ensemble members must be query-side modes (m1, coral_frame, nce_*, ...), not {bad}")
    return s


def encoder_of(ccfg: dict) -> str:
    """The query encoder's name in the fitted-transform folders: coarse.encoder.query (default dinov2)."""
    return (ccfg.get("encoder") or {}).get("query", "dinov2")


def area_of(meta_row) -> str:
    """The frame's area (the gate's cv_group column region_group, else area): the fold key of a fitted transform."""
    for k in ("region_group", "area"):
        if k in meta_row.index:
            return str(meta_row[k])
    raise KeyError("the frame has no region_group / area column: fitted query transforms are served by area")


@dataclass
class MapStats:
    """mu, sigma: (D,); cov: (D, D) float64 over the valid cells of one store level.
    file: the cache file used (None when computed in memory); file_hash: its sha256[:12]."""
    mu: np.ndarray
    sigma: np.ndarray
    cov: np.ndarray
    n_cells: int
    file: str | None = None
    file_hash: str | None = None


def compute_map_stats(features, valid, chunk_rows: int = 128) -> MapStats:
    """mu, sigma, cov of the cells where valid, in float64, one row band at a time (a memmap is
    never loaded whole). features (rows, cols, D); valid (rows, cols) bool."""
    D = features.shape[2]
    s1, s2, n = np.zeros(D), np.zeros((D, D)), 0
    for a in range(0, features.shape[0], chunk_rows):
        v = np.asarray(valid[a:a + chunk_rows], bool)
        if not v.any():
            continue
        x = np.asarray(features[a:a + chunk_rows], np.float64)[v]
        s1 += x.sum(axis=0)
        s2 += x.T @ x
        n += len(x)
    if n < 2:
        raise ValueError("a feature level with fewer than 2 valid cells has no statistics")
    mu = s1 / n
    cov = s2 / n - np.outer(mu, mu)
    cov = (cov + cov.T) / 2
    return MapStats(mu, np.sqrt(np.maximum(np.diag(cov), 0.0)), cov, n)


def _key(grid) -> str:
    """What the statistics depend on: the level's manifest entry (PCA, size, code version), the
    stored dims actually used, the feature array's shape."""
    ident = {"level": grid.meta, "shape": list(grid.features.shape)}
    return hashlib.sha256(json.dumps(ident, sort_keys=True, default=str).encode()).hexdigest()[:16]


def stats_path(grid) -> Path | None:
    """`<store dir>.stats/<level name>_d<D>.npz`, or None for a grid without a store dir."""
    sd = getattr(grid, "store_dir", None)
    if sd is None:
        return None
    sd = Path(sd)
    return sd.with_name(sd.name + ".stats") / f"{grid.meta['name']}_d{grid.features.shape[2]}.npz"


def _file_hash(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:12]


_STATS: dict = {}     # (store dir, level, dims) -> MapStats, per process


def load_map_stats(grid) -> MapStats:
    """The level's statistics: from the cache file if its key matches, else computed and saved."""
    sd = getattr(grid, "store_dir", None)
    mem = (str(sd), grid.meta["name"], int(grid.features.shape[2])) if sd is not None else id(grid.features)
    if mem in _STATS:
        return _STATS[mem]
    key, path = _key(grid), stats_path(grid)
    st = None
    if path is not None and path.exists():
        z = np.load(path)
        if str(z["key"]) == key:
            st = MapStats(z["mu"], z["sigma"], z["cov"], int(z["n_cells"]), str(path),
                          _file_hash(path))
    if st is None:
        st = compute_map_stats(grid.features, grid.valid)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, mu=st.mu, sigma=st.sigma, cov=st.cov, n_cells=st.n_cells, key=key)
            st.file, st.file_hash = str(path), _file_hash(path)
    _STATS[mem] = st
    return st


def whitening_matrix(cov: np.ndarray, lam_frac: float, dims: int | None = None):
    """(W, lam): W = (cov + lam I)^(-1/2), lam = lam_frac x mean eigenvalue. W is (D, D) symmetric
    (ZCA) when dims is None, else (D, k): the k eigenvectors of the largest eigenvalues, each
    scaled by (eigenvalue + lam)^(-1/2)."""
    e, V = np.linalg.eigh(np.asarray(cov, np.float64))
    e = np.maximum(e, 0.0)
    lam = float(lam_frac) * float(e.mean())
    scale = 1.0 / np.sqrt(e + lam)
    if dims is None:
        return (V * scale) @ V.T, lam
    k = min(int(dims), len(e))
    top = np.argsort(e)[::-1][:k]
    return V[:, top] * scale[top], lam


class StatsTransform:
    """The statistics options bound to one grid's MapStats: what the search applies."""

    def __init__(self, qcfg: dict, stats: MapStats, encoder: str | None = None):
        self.s = settings(qcfg)
        self.mode, self.stats = self.s["stats"], stats
        self.eps = float(self.s["stats_eps"])
        self.W = self.lam = self.Cm_half = self.files = self.AB = None
        self.members = None
        if self.mode == ENSEMBLE:          # the members share the map statistics and every other option of coarse.query
            self.members = [StatsTransform({**qcfg, "stats": m}, stats, encoder) for m in self.s["ensemble"]]
            return
        if qt.post_mode(self.mode) == "coral_frame":
            self.Cm_half = qt.sym_pow(qt.shrink(stats.cov, float(self.s["coral_shrink"])), 0.5, 0.0)
        if self.mode in qt.FITTED_MODES:
            self.files = qt.FileTransforms(transform_folder({**self.s, "stats": self.mode}, encoder or "dinov2"), self.s["transform_fold"])
        if self.mode == "m2":
            dims = None if self.s["m2_dims"] is None else int(self.s["m2_dims"])
            self.W, self.lam = whitening_matrix(stats.cov, self.s["m2_lambda"], dims)

    @property
    def tag(self) -> tuple:
        """Identifies the transform (cache key of a whole-map window)."""
        if self.members is not None:
            return (self.mode, tuple(m.tag for m in self.members))
        return (self.mode, self.s["m2_lambda"], self.s["m2_dims"], self.stats.file_hash)

    def bind(self, meta_row):
        """The transform for one frame: a fitted one (ridge, nce_*, coral_pool) is picked by the frame's area
        (fold) or all.npz; the others are frame-independent and returned as they are."""
        if self.members is not None:
            t = copy.copy(self)
            t.members = [m.bind(meta_row) for m in self.members]
            return t
        if self.files is None:
            return self
        t = copy.copy(self)
        t.AB = self.files.for_area(area_of(meta_row))
        return t

    def describe(self) -> str:
        if self.members is not None:
            return "stats=ensemble [" + "; ".join(m.describe() for m in self.members) + "]"
        if self.mode in qt.NEW_MODES:
            extra = " ".join(([f"coral_shrink={self.s['coral_shrink']}"] if qt.post_mode(self.mode) == "coral_frame" else [])
                             + ([f"dir={self.files.dir} fold={self.files.fold}"] if self.files is not None else []))
            return f"stats={self.mode} {extra} eps={self.eps:g} file={self.stats.file or 'in-memory'}"
        return self._describe_stats()

    def _describe_stats(self) -> str:
        return (f"stats={self.mode} lambda={self.lam if self.lam is not None else '-'} "
                f"(m2_lambda {self.s['m2_lambda']}, m2_dims {self.s['m2_dims']}) "
                f"eps={self.eps:g} file={self.stats.file or 'in-memory'} "
                f"hash={self.stats.file_hash or '-'}")


_ANNOUNCED: set = set()


def grid_transform(grid, qcfg: dict, log=print, encoder: str | None = None) -> StatsTransform | None:
    """None for stats none (nothing to do); else the transform for this grid. Prints its settings
    and the statistics file once per process and combination. encoder: the query encoder's name
    (encoder_of(ccfg)), the folder of the fitted transforms."""
    if settings(qcfg)["stats"] == "none":
        return None
    t = StatsTransform(qcfg, load_map_stats(grid), encoder)
    line = f"coarse stats: level {grid.meta['name']}: {t.describe()}"
    if line not in _ANNOUNCED:
        _ANNOUNCED.add(line)
        log(line)
    return t


def _unit(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.where(n > 1e-12, x / np.maximum(n, 1e-12), 0.0)


def apply_query_stats(feats: np.ndarray, valid: np.ndarray, t: StatsTransform | None) -> np.ndarray:
    """M1 / M2 on self-centred query cells. feats (R, n, n, D) (each R a canvas with its own valid
    cells); valid (R, n, n). Returns a new float32 array (D -> k for m2_dims); invalid cells 0,
    zero-norm cells stay 0. t None: feats unchanged (the same object)."""
    if t is None:
        return feats
    if t.members is not None:
        raise ValueError("stats ensemble has several members: build the query with geoloc.coarse.query.build_query")
    v = np.asarray(valid, bool)
    f = np.asarray(feats, np.float32)
    if qt.post_mode(t.mode) == "coral_frame":        # W per canvas from its own valid cells
        s = float(t.s["coral_shrink"])
        W = np.stack([qt.coral_matrix(qt.cov_of(f[r][v[r]]), None, s, t.eps, t.Cm_half) if v[r].any()
                      else np.eye(f.shape[3]) for r in range(len(f))])
        return qt.apply_affine(f, v, W)
    if t.mode in qt.FILE_MODES:
        if t.AB is None:
            raise RuntimeError(f"stats {t.mode} is a fitted transform: bind it to a frame first (transform.bind(meta_row))")
        return qt.apply_affine(f, v, *t.AB)
    out = np.zeros(f.shape[:3] + ((t.W.shape[1],) if t.mode == "m2" else (f.shape[3],)), np.float32)
    for r in range(f.shape[0]):
        if not v[r].any():
            continue
        cells = f[r][v[r]].astype(np.float64)
        if qt.post_mode(t.mode) == "m1":                 # m1, or nce_place_384: its W already acted on the raw tokens
            sq = np.maximum(cells.std(axis=0), t.eps)
            cells = cells * (t.stats.sigma / sq)
        else:
            cells = cells @ t.W
        out[r][v[r]] = _unit(cells)
    return out


def transform_files(ccfg: dict) -> list:
    """The fitted-transform files the configuration can read (for the benchmark cache key); [] for the
    statistics that need none."""
    s = settings(ccfg.get("query") or {})
    if s["stats"] == ENSEMBLE:
        return [f for m in s["ensemble"] for f in transform_files({**ccfg, "query": {**ccfg["query"], "stats": m}})]
    if s["stats"] not in qt.FITTED_MODES:
        return []
    return qt.FileTransforms(transform_folder(s, encoder_of(ccfg)), s["transform_fold"]).files()


def bind_stats(t: StatsTransform | None, meta_row) -> StatsTransform | None:
    """t.bind(meta_row) (None stays None): the transform of this frame's area for a fitted variant."""
    return None if t is None else t.bind(meta_row)


def whiten_window(win, t: StatsTransform | None, chunk_rows: int = 256):
    """M2 on the map side: (m - mu) W re-normalised on a SearchWindow's valid cells, in row bands.
    Returns the window itself for no transform / M1 (map untouched), else a copy with the new
    features (float16, invalid cells 0)."""
    import dataclasses
    if win is None or t is None or t.mode != "m2":
        return win
    H, Wd, _ = win.features.shape
    k = t.W.shape[1]
    out = np.zeros((H, Wd, k), np.float16)
    mu = t.stats.mu.astype(np.float32)
    Wm = t.W.astype(np.float32)
    for a in range(0, H, chunk_rows):
        v = win.valid[a:a + chunk_rows]
        if not v.any():
            continue
        x = (win.features[a:a + chunk_rows].astype(np.float32) - mu) @ Wm
        out[a:a + chunk_rows] = np.where(v[..., None], _unit(x), 0.0)
    return dataclasses.replace(win, features=out)
