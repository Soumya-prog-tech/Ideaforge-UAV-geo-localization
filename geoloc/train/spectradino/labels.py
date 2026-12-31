"""Small helpers that must not import torch (used by the benchmark runner and the cache key)."""

import hashlib
from pathlib import Path


def query_encoder_kind(cfg: dict) -> str:
    """coarse.encoder.query of a full config: dinov2 (default) or spectradino."""
    return ((cfg.get("coarse") or {}).get("encoder") or {}).get("query", "dinov2")


def encoder_label(cfg: dict) -> str:
    """Value of the results `encoder` column: the map's encoder name, plus +spectradino_t when the
    query side uses the thermal student."""
    name = cfg["features"]["model"].get("name")
    return name if query_encoder_kind(cfg) == "dinov2" else f"{name}+spectradino_t"


def query_ckpt_hash(cfg: dict) -> str | None:
    """sha256[:16] of the student file when the query encoder is the student (None for dinov2).
    Raises if the file is missing: a cache key must never stand for weights that are not there."""
    if query_encoder_kind(cfg) == "dinov2":
        return None
    path = Path(cfg["coarse"]["encoder"].get("query_ckpt") or "")
    if not path.is_file():
        raise FileNotFoundError(f"coarse.encoder.query_ckpt {path} is missing")
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]
