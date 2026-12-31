"""Synthetic thermal <-> satellite pairs (data/visloc-synthetic, configs/splits_visloc_synthetic.yaml).

    split = load_split("configs/splits_visloc_synthetic.yaml", "val")    # DataFrame, one row per sample
    s = read_sample(split.iloc[0], "night")                            # query thermal, ref gray, H_q2r
    p = normalise_pair(s, rot_err_deg=4.0, scale_err=0.05)             # as the fine stage sees it

Each sample (one shard folder per ~4k samples): <id>.json (metadata, H_q2r: query px -> ref px),
<id>.q_rgb.jpg and <id>.q_ir_day.png / <id>.q_ir_night.png (320 x 256, the thermal pixel-aligned with the RGB),
<id>.ref.jpg (512 x 512 north-up satellite tile). kind T1_sat: the query is a warped crop of the satellite map;
T2_drone: a real UAV-VisLoc photo (label_residual_qpx: the label's error in query px).

normalise_pair mirrors the pipeline's step 1: the query is rotated north-up and scaled to the reference GSD (from
the true H at the query centre, i.e. a perfect heading and altitude), then a seeded rotation / scale error is added
so the matcher sees the residual it sees in deployment. H_n2r maps the normalised query to the reference.
"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

_trapezoid = getattr(np, "trapezoid", None) or np.trapz      # numpy 2 renamed trapz (the image pins numpy 1.26)

KINDS = ("day", "night")


def _sha(ids) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


def index(root: Path, source: str) -> pd.DataFrame:
    """Every sample of one source split (train | test): index.jsonl rows plus the shard folder."""
    root = Path(root)
    rows = [json.loads(line) for line in open(root / source / "index.jsonl")]
    shard = {p.name.split(".")[0]: d.name for d in (root / source).iterdir() if d.is_dir()
             for p in d.glob("*.json")}
    df = pd.DataFrame(rows)
    df["shard"] = df["id"].map(shard)
    if df["shard"].isna().any():
        raise FileNotFoundError(f"{int(df['shard'].isna().sum())} samples of {source} have no files on disk")
    df["dir"] = [str(root / source / s) for s in df["shard"]]
    return df


def load_split(split_file: str | Path, role: str, root: str | Path | None = None, check: bool = True) -> pd.DataFrame:
    """The samples of `role` (train | val | report) under the locked split; check: the count matches the file."""
    cfg = yaml.safe_load(open(split_file))
    r = cfg["roles"][role]
    df = index(Path(root or cfg["root"]), r["source"])
    df = df[df["map"].isin(r["maps"])].reset_index(drop=True)
    if check and len(df) != int(r["n"]):
        raise ValueError(f"split {role}: {len(df)} samples on disk, the locked split has {r['n']}")
    if check and r.get("ids_sha256") and _sha(df["id"]) != r["ids_sha256"]:
        raise ValueError(f"split {role}: the sample ids on disk differ from the locked split (ids_sha256)")
    return df


@dataclass
class Sample:
    id: str
    kind: str                 # T1_sat | T2_drone
    thermal: str              # day | night
    query: np.ndarray         # (h, w) uint8 thermal
    ref: np.ndarray           # (H, W) uint8 gray satellite
    H_q2r: np.ndarray         # (3, 3) query px -> ref px
    ref_gsd_m: float


def read_sample(row, thermal: str = "day") -> Sample:
    if thermal not in KINDS:
        raise ValueError(f"thermal must be one of {KINDS}, got {thermal!r}")
    d, i = Path(row["dir"]), row["id"]
    q = cv2.imread(str(d / f"{i}.q_ir_{thermal}.png"), cv2.IMREAD_GRAYSCALE)
    ref = cv2.imread(str(d / f"{i}.ref.jpg"), cv2.IMREAD_GRAYSCALE)
    if q is None or ref is None:
        raise FileNotFoundError(f"{d}/{i}: query or reference image missing")
    H = np.stack([np.asarray(r, float) for r in row["H_q2r"]])
    return Sample(i, row["kind"], thermal, q, ref, H, float(row["ref_gsd_m"]))


def apply_h(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    p = np.c_[pts, np.ones(len(pts))] @ H.T
    return p[:, :2] / p[:, 2:3]


def local_similarity(H: np.ndarray, x: float, y: float) -> tuple[float, float]:
    """(scale, rotation rad) of H's Jacobian at (x, y), as a similarity (the closest rotation + one scale)."""
    w = H[2, 0] * x + H[2, 1] * y + H[2, 2]
    u = apply_h(H, np.array([[x, y]]))[0]
    J = (H[:2, :2] - np.outer(u, H[2, :2])) / w
    a, b = (J[0, 0] + J[1, 1]) / 2, (J[1, 0] - J[0, 1]) / 2
    return float(np.hypot(a, b)), float(np.arctan2(b, a))


def seeded_rng(sample_id: str, salt: str = "") -> np.random.Generator:
    return np.random.default_rng(int(hashlib.sha256(f"{salt}{sample_id}".encode()).hexdigest()[:16], 16))


@dataclass
class Pair:
    query: np.ndarray         # normalised thermal (north-up, ~ reference GSD)
    valid: np.ndarray         # (h, w) bool: pixels that came from the photo
    ref: np.ndarray
    H_n2r: np.ndarray         # normalised query px -> ref px (the ground truth)
    corners: np.ndarray       # (4, 2) the original query's corners in normalised px
    rot_err_deg: float
    scale_err: float


def normalise_pair(s: Sample, rot_err_deg: float = 4.0, scale_err: float = 0.05, salt: str = "") -> Pair:
    """Rotate / scale the query to the reference frame with a seeded error: rotation U(-rot_err_deg, +), scale
    x U(1 - scale_err, 1 + scale_err), the same for every matcher and thermal kind of a sample."""
    h, w = s.query.shape
    sc, th = local_similarity(s.H_q2r, w / 2, h / 2)
    rng = seeded_rng(s.id, salt)
    de, ds = rng.uniform(-rot_err_deg, rot_err_deg), rng.uniform(-scale_err, scale_err)
    sc, th = sc * (1 + ds), th + np.radians(de)
    c, si = sc * np.cos(th), sc * np.sin(th)
    A = np.array([[c, -si, 0.0], [si, c, 0.0], [0.0, 0.0, 1.0]])
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], float)
    cn = apply_h(A, corners)
    lo = np.floor(cn.min(0))
    A[:2, 2] -= lo
    size = tuple(int(v) for v in np.ceil(cn.max(0) - lo))
    q = cv2.warpAffine(s.query, A[:2], size, flags=cv2.INTER_AREA if sc < 1 else cv2.INTER_LINEAR)
    valid = cv2.warpAffine(np.ones_like(s.query), A[:2], size, flags=cv2.INTER_NEAREST) > 0
    return Pair(q, valid, s.ref, s.H_q2r @ np.linalg.inv(A), apply_h(A, corners), float(de), float(ds))


def corner_error(H_est: np.ndarray | None, H_true: np.ndarray, corners: np.ndarray) -> float:
    """Mean distance (ref px) of the query corners under the estimate vs the truth; inf without an estimate."""
    if H_est is None:
        return float("inf")
    return float(np.linalg.norm(apply_h(H_est, corners) - apply_h(H_true, corners), axis=1).mean())


def pose_auc(errors, thresholds=(3, 5, 10)) -> dict:
    """Area under the cumulative error curve up to each threshold, normalised to 1 (HPatches / LoFTR style)."""
    e = np.sort(np.asarray(errors, float))
    recall = (np.arange(len(e)) + 1) / len(e)
    e, recall = np.r_[0.0, e], np.r_[0.0, recall]
    out = {}
    for t in thresholds:
        i = np.searchsorted(e, t)
        x, y = np.r_[e[:i], t], np.r_[recall[:i], recall[i - 1]]
        out[f"auc@{t}px"] = float(_trapezoid(y, x) / t)
    return out
