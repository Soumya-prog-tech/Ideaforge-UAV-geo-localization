"""What `preprocess/` depends on, and nothing else (SPEC section 5: the frozen preprocess/ is the output of the frozen code/preprocess and models/).

The manifest records three fingerprints:

    models   the files the preprocess READS: the DINOv2 hub code and checkpoint under models/torch (TORCH_HOME). Not the gate, not the
             query transform, not the XoFTR weights, not TensorRT / timing caches: changing them cannot change a single byte of preprocess/.
    code     the geoloc modules the run actually LOADED (sys.modules at the end of the run: 26 modules, not the serve path) plus the entry point
             `preprocess`. A change to serve-only code (locator, gate, matchers ...) leaves them, and so the output, valid.
    config   only the config values the preprocess reads (`config_view`). Serve-only settings (coarse search, verify, confidence ...) are not in it.

`scripts/final_preprocess_check.py` recomputes the same three from the folders that will be frozen, so "stale" means exactly "an input of the
preprocess changed". Pure functions: no clock, no environment, sorted keys.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

MODEL_SUBDIR = "torch"                       # models/torch = TORCH_HOME: the DINOv2 hub code + checkpoint (the only models the preprocess reads)
ENTRY = "preprocess"                         # code/preprocess, the entry point script


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(16 << 20), b""):
            h.update(c)
    return h.hexdigest()


def hash_files(root, rels) -> dict:
    root = Path(root)
    return {r: sha256_file(root / r) for r in sorted(rels)}


def list_tree(root) -> list[str]:
    """Relative posix paths of every file under root (symlinks followed), sorted; __pycache__ and *.pyc are not part of a source tree."""
    out = []
    for dirpath, dirs, names in os.walk(root, followlinks=True):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        out += [(Path(dirpath) / n).relative_to(root).as_posix() for n in sorted(names) if not n.endswith(".pyc")]
    return out


def model_files(models) -> dict:
    """{path relative to models/: sha256} of the files the preprocess reads (models/torch/**)."""
    base = Path(models) / MODEL_SUBDIR
    if not base.is_dir():
        return {}
    return {f"{MODEL_SUBDIR}/{r}": sha256_file(base / r) for r in list_tree(base)}


def loaded_code_files(code) -> list[str]:
    """Paths (relative to code/) of the geoloc module files loaded in this process, plus the entry point when it exists."""
    code = Path(code).resolve()
    rels = set()
    for name, mod in list(sys.modules.items()):
        f = getattr(mod, "__file__", None)
        if not f or not (name == "geoloc" or name.startswith("geoloc.")):
            continue
        try:
            rels.add(Path(f).resolve().relative_to(code).as_posix())
        except ValueError:
            continue                          # a module from outside this code folder (a development checkout): not part of it
    if (code / ENTRY).is_file():
        rels.add(ENTRY)
    return sorted(rels)


def config_view(cfg: dict) -> dict:
    """The config values the preprocess reads (geoloc/preprocess/run.py): features, map_prep, preprocess, seed, the coarse levels and the verify map GSD / kind."""
    c, v = cfg.get("coarse") or {}, cfg.get("verify") or {}
    return {"features": cfg.get("features"), "map_prep": cfg.get("map_prep"), "preprocess": cfg.get("preprocess"), "seed": cfg.get("seed", 0),
            "coarse": {k: c.get(k) for k in ("level_mode", "levels_m", "cell_m", "use_dim")},
            "verify": {k: v.get(k) for k in ("gsd_mode", "gsd_m", "map_kind")}}


def config_view_sha256(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(config_view(cfg), sort_keys=True, default=str).encode()).hexdigest()


def list_sha256(files: dict) -> str:
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def record(code, models, cfg: dict, git_commit: str, model_hashes: dict | None = None) -> dict:
    """The manifest sections `code`, `models`, `config` (call after the run: every module it needs is loaded by then)."""
    mh = model_hashes if model_hashes is not None else model_files(models)
    files = hash_files(code, loaded_code_files(code))
    return {"code": {"git_commit": git_commit, "files": files, "sha256": list_sha256(files)},
            "models": {"scope": f"{MODEL_SUBDIR}/ (what the preprocess reads)", "sha256": list_sha256(mh), "files": mh},
            "config": {"scope": "values the preprocess reads (geoloc.preprocess.provenance.config_view)", "sha256": config_view_sha256(cfg)}}


def stale(man: dict, code, models, cfg: dict) -> list[str]:
    """Why a manifest no longer matches code/, models/ and the config (empty = it is valid for them). Used by the final checks."""
    why = []
    code = Path(code)
    for r, h in ((man.get("code") or {}).get("files") or {}).items():
        p = code / r
        if not p.is_file():
            why.append(f"code file {r} is missing")
        elif sha256_file(p) != h:
            why.append(f"code file {r} changed")
    if not (man.get("code") or {}).get("files"):
        why.append("manifest lists no code files")
    mm = (man.get("models") or {}).get("files") or {}
    now = model_files(models)
    if not mm or mm != now:
        diff = sorted(set(mm) ^ set(now)) + sorted(k for k in set(mm) & set(now) if mm[k] != now[k])
        why.append(f"preprocess models differ ({len(mm)} recorded, {len(now)} now; first: {diff[:3]})")
    if (man.get("config") or {}).get("sha256") != config_view_sha256(cfg):
        why.append("the config values the preprocess reads changed")
    return why
