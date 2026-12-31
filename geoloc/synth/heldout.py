"""The fixed real held-out frames shared by the synthetic engine (never trained on, never near a training sample's centre) and the
architecture eval harness (scripts/eval_arch/).

  d1    the locked test split of the ideaforge d1 set: data/processed/ideaforge_meta.parquet split == test (123 frames, 4 region groups of
        500 m, chosen once by scripts/make_ideaforge_split.py from metadata only)
  high  the 30 held-out 500 m blocks of the high-altitude set of Vendetta675's study (docs/LOCAL_T8K_FUSEDW_GATES.md: "30 of 87 500 m
        blocks (140 frames) were held out before any tuning (seed 0)"; docs/LOCAL_T8K_MIND.md). Their list (high_alt_split.csv) is not in
        git; it is rebuilt here: blocks = floor(UTM E / 500), floor(UTM N / 500) of the truth (EPSG:32642), ids "E_N" sorted as strings,
        held out = numpy default_rng(0).permutation(87)[:30]. This rebuild gives their counts (87 blocks, 140 frames); that the blocks
        are the same ones cannot be checked without their file.
"""

from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
HIGH_META = "data/high_altitude_kit/metadata.csv"
D1_META = "data/d1/images/metadata.csv"
D1_SPLIT = "data/processed/ideaforge_meta.parquet"
HIGH_EPSG, D1_EPSG = 32642, 32643
BLOCK_M, N_HELD, SEED = 500.0, 30, 0


def high_blocks(meta: pd.DataFrame) -> pd.Series:
    from geoloc.geometry.crs import latlon_to_utm
    e, n, _ = latlon_to_utm(meta.lat_gtruth.to_numpy(float), meta.lon_gtruth.to_numpy(float), epsg=HIGH_EPSG)
    return pd.Series([f"{int(a)}_{int(b)}" for a, b in zip(np.floor(e / BLOCK_M), np.floor(n / BLOCK_M))], index=meta.index)


def high_split(meta: pd.DataFrame) -> pd.Series:
    """test / dev per frame of the high-altitude metadata (see the module doc)."""
    blk = high_blocks(meta)
    blocks = np.array(sorted(set(blk)))
    held = set(blocks[np.random.default_rng(SEED).permutation(len(blocks))[:N_HELD]])
    return blk.map(lambda b: "test" if b in held else "dev")


def frames(root: Path = REPO) -> pd.DataFrame:
    """Every real frame of both sets with its split: filename, set (d1 | high), split (dev | test), epsg, the metadata columns."""
    root = Path(root)
    h = pd.read_csv(root / HIGH_META)
    h["set"], h["split"], h["epsg"], h["images"] = "high", high_split(h).to_numpy(), HIGH_EPSG, str(Path(HIGH_META).parent / "images")
    d = pd.read_csv(root / D1_META)
    sp = pd.read_parquet(root / D1_SPLIT)[["filename", "split"]]
    d = d.merge(sp, on="filename", how="left", validate="one_to_one")
    if d.split.isna().any():
        raise ValueError(f"{int(d.split.isna().sum())} d1 frames have no split in {D1_SPLIT}")
    d["set"], d["epsg"], d["images"] = "d1", D1_EPSG, str(Path(D1_META).parent)
    out = pd.concat([d, h], ignore_index=True)
    for c in ("pitch", "roll"):                                   # the organiser stores them wrapped to [0, 360)
        out[c] = (out[c] + 180.0) % 360.0 - 180.0
    return out


def heldout(root: Path = REPO) -> pd.DataFrame:
    f = frames(root)
    return f[f.split == "test"].reset_index(drop=True)
