"""Query-side feature transforms beyond M1 (coarse.query.stats: coral_frame, coral_pool, ridge, nce_cell,
nce_place; docs/experiments T1). They generalise M1: M1 is a diagonal W (the map's per-dimension std over
the query canvas's own std). Here W is a full 128 x 128 matrix plus a bias b, applied to the self-centred,
PCA-projected query cells (the tensor apply_query_stats receives), followed by the same per-cell
re-normalisation M1 uses:

    cell' = (W cell + b) / |W cell + b|        (valid cells; invalid cells stay 0; a zero vector stays 0)

The map side is never touched.

coral_frame  unsupervised, computed per canvas at run time. CORAL: W = C_map^(1/2) C_q^(-1/2), both covariances
             shrunk toward their diagonal, C_s = (1 - s) C + s diag(C). C_q = the canvas's valid cells,
             C_map = the map level's covariance (MapStats). s = 1 gives diag(sigma_map / sigma_q), which is
             exactly M1 (a test checks it); s = 0 is full CORAL.
coral_pool   the same W with C_q pooled over the training frames (one matrix per fold), fitted offline.
ridge, nce_cell, nce_place   supervised, fitted offline (geoloc/eval/t1_fit.py).
nce_place_384+coral_frame  nce_place_384's token transform, then coral_frame (instead of M1) on the projected,
             self-centred cells; coral_frame at coral_shrink 1 is M1, so shrink 1 equals nce_place_384 (a test checks it).
nce_place_384_coral+coral_frame  the same chain with a W that was TRAINED through coral_frame 0.1 (variant nce_place_384_coral: train = deploy).
nce_place_384  supervised like nce_place, but W (384 x 384) acts on the encoder's RAW tokens before the map's PCA, so it
             does not depend on the PCA basis of the map it was fitted on (geoloc/eval/t1_w384.py;
             docs/experiments/T1_query_transform.md). x' = mu + W (x - mu) + b with mu the canvas's mean valid token;
             everything after it is M1 with the map's own PCA and sigma. Applied in encode_canvases.

Files (outputs/query_transforms/<encoder>/<variant>/): fold_<k>.npz (fitted without area k), all.npz (all areas,
for deployment) and folds.json ({area: k}). Each holds W (128, 128), b (128,) and a `meta` JSON string. A frame
is served by the transform of its own area's fold (benchmark use, never fitted on its own area) or by all.npz
(coarse.query.transform_fold: all).
"""

import json
from pathlib import Path

import numpy as np

UNSUPERVISED = ("coral_frame",)
FILE_MODES = ("coral_pool", "ridge", "nce_cell", "nce_place")      # an affine map of the PCA-projected, self-centred cells
COMBINED = {"nce_place_384+coral_frame": ("nce_place_384", "coral_frame"),                  # pre-PCA fitted transform, THEN a post-PCA statistic
            "nce_place_384_coral+coral_frame": ("nce_place_384_coral", "coral_frame")}     # the same, with W trained through coral_frame (T1_nce384_coral_train)
PRE_MODES = ("nce_place_384",) + tuple(COMBINED)                    # an affine map of the raw encoder tokens, before the PCA
FITTED_MODES = FILE_MODES + PRE_MODES                               # modes that read fitted files
NEW_MODES = UNSUPERVISED + FITTED_MODES
ROOT = Path("outputs/query_transforms")


def fit_variant(mode: str) -> str:
    """The folder (fitted variant) a stats mode reads its W, b from: the first part of a combined mode."""
    return COMBINED[mode][0] if mode in COMBINED else mode


def post_mode(mode: str) -> str:
    """The statistic applied to the self-centred, PCA-projected cells: a combined mode's second part;
    nce_place_384 alone ends in M1 (its W acts on the raw tokens, the rest is M1); every other mode is its own."""
    if mode in COMBINED:
        return COMBINED[mode][1]
    return "m1" if mode == "nce_place_384" else mode


def unit_rows(x: np.ndarray) -> np.ndarray:
    """L2-normalise the last axis; a zero vector stays 0 (as geoloc.coarse.stats._unit)."""
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.where(n > 1e-12, x / np.maximum(n, 1e-12), 0.0)


def apply_affine(feats: np.ndarray, valid: np.ndarray, W: np.ndarray, b: np.ndarray | None = None) -> np.ndarray:
    """cell' = unit(W cell + b) on the valid cells of every canvas. feats (R, n, n, D); valid (R, n, n).
    W may also be a (R, D', D) stack, one matrix per canvas (coral_frame). Returns a new float32 array."""
    v = np.asarray(valid, bool)
    f = np.asarray(feats, np.float32)
    W = np.asarray(W)
    k = W.shape[-2]
    out = np.zeros(f.shape[:3] + (k,), np.float32)
    for r in range(f.shape[0]):
        if not v[r].any():
            continue
        Wr = W[r] if W.ndim == 3 else W
        cells = f[r][v[r]].astype(np.float64) @ Wr.T
        if b is not None:
            cells = cells + np.asarray(b, np.float64)
        out[r][v[r]] = unit_rows(cells)
    return out


# ---- CORAL -------------------------------------------------------------------------------------------

def cov_of(cells: np.ndarray) -> np.ndarray:
    """Covariance (population, about the mean) of cells (m, D), float64."""
    x = np.asarray(cells, np.float64)
    xc = x - x.mean(axis=0)
    return xc.T @ xc / max(len(x), 1)


def shrink(C: np.ndarray, s: float) -> np.ndarray:
    """(1 - s) C + s diag(C): s = 0 keeps C, s = 1 keeps only the per-dimension variances."""
    return (1.0 - s) * C + s * np.diag(np.diag(C))


def sym_pow(C: np.ndarray, power: float, floor: float) -> np.ndarray:
    """C^power for a symmetric PSD matrix, eigenvalues floored at `floor` (a variance)."""
    e, V = np.linalg.eigh((C + C.T) / 2)
    return (V * np.maximum(e, floor) ** power) @ V.T


def coral_matrix(Cq: np.ndarray, Cm: np.ndarray, s: float, eps: float, Cm_half: np.ndarray | None = None) -> np.ndarray:
    """W = shrink(C_map)^(1/2) shrink(C_q)^(-1/2). eps is M1's stats_eps: a std below it is clamped, so the
    variance floor is eps^2 (s = 1 then equals M1 exactly). Cm_half: shrink(C_map)^(1/2) if already known."""
    if Cm_half is None:
        Cm_half = sym_pow(shrink(Cm, s), 0.5, 0.0)
    return Cm_half @ sym_pow(shrink(Cq, s), -0.5, eps ** 2)


# ---- files -------------------------------------------------------------------------------------------

def apply_pre(tokens: np.ndarray, valid: np.ndarray, W: np.ndarray, b: np.ndarray) -> np.ndarray:
    """nce_place_384: x' = mu + W (x - mu) + b on the raw tokens (R, n, n, C) of each canvas, mu = the mean of the canvas's
    valid tokens (R, n, n). Invalid cells are transformed too (they are zeroed after the PCA); returns float32."""
    t = np.asarray(tokens, np.float32)
    v = np.asarray(valid, bool)
    out = np.empty_like(t)
    W32, b32 = np.asarray(W, np.float32), np.asarray(b, np.float32)
    for r in range(len(t)):
        mu = t[r][v[r]].mean(axis=0) if v[r].any() else np.zeros(t.shape[-1], np.float32)
        out[r] = mu + (t[r] - mu) @ W32.T + b32
    return out


def save_affine(path, W: np.ndarray, b: np.ndarray, meta: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, W=np.asarray(W, np.float32), b=np.asarray(b, np.float32), meta=json.dumps(meta, default=str))
    return path


def load_affine(path):
    """(W, b, meta) from a transform file."""
    z = np.load(path)
    return z["W"].astype(np.float64), z["b"].astype(np.float64), json.loads(str(z["meta"]))


def variant_dir(encoder: str, variant: str, root=ROOT) -> Path:
    return Path(root) / encoder / variant


class FileTransforms:
    """The fitted transforms of one (encoder, variant) directory, served by a frame's area."""

    def __init__(self, directory, fold: str = "area"):
        self.dir, self.fold = Path(directory), fold
        if fold not in ("area", "all"):
            raise ValueError(f"coarse.query.transform_fold must be area or all, got {fold!r}")
        if not self.dir.is_dir():
            raise FileNotFoundError(f"no fitted transforms in {self.dir}: run scripts/t1_fit.py first")
        self.folds = json.loads((self.dir / "folds.json").read_text()) if (self.dir / "folds.json").exists() else {}
        self._cache = {}

    def files(self) -> list:
        """The files this configuration can read (for the benchmark cache key)."""
        return [self.dir / "all.npz"] if self.fold == "all" else sorted(self.dir.glob("fold_*.npz"))

    def for_area(self, area: str):
        if self.fold == "all":
            key, path = "all", self.dir / "all.npz"
        else:
            if str(area) not in self.folds:
                raise KeyError(f"area {area!r} has no fitted fold in {self.dir} (areas: {sorted(self.folds)}); "
                               "use coarse.query.transform_fold: all for areas outside the dev folds")
            key, path = int(self.folds[str(area)]), self.dir / f"fold_{self.folds[str(area)]}.npz"
        if key not in self._cache:
            W, b, meta = load_affine(path)
            if self.fold == "area" and str(meta.get("held_out")) != str(area):     # never score a frame with its own area's fit
                raise ValueError(f"{path} was fitted without area {meta.get('held_out')!r}, not {area!r}")
            self._cache[key] = (W, b)
        return self._cache[key]


def check_fold_files(directory, folds: dict) -> None:
    """Assert that fold k of `directory` was fitted without area k and on no frame of it: its params_<k>.json
    lists the training areas and the held-out one, its fold_<k>.npz carries the held-out area in its meta."""
    d = Path(directory)
    for area, k in folds.items():
        j = json.loads((d / f"params_{k}.json").read_text())
        if str(j["held_out"]) != str(area) or str(area) in map(str, j["train_areas"]):
            raise AssertionError(f"{d.name} fold {k}: area {area} is in its own training set")
        if (d / f"fold_{k}.npz").exists() and str(load_affine(d / f"fold_{k}.npz")[2].get("held_out")) != str(area):
            raise AssertionError(f"{d.name} fold_{k}.npz was not fitted without {area}")
