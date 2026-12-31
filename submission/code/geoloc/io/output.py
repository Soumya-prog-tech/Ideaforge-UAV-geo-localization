"""Prediction CSV: the step-6 output format, plus a strict validator.

Columns (in this order):
    name        image file name, e.g. 01_0001.JPG (the key)
    status      matched | no_match
    latitude    WGS84 degrees; required for matched rows. no_match rows may leave it empty,
    longitude   or keep the would-be answer (the evaluator's "oracle" row needs it)
    confidence  P(correct) in [0, 1]; required for matched rows
"""

import numpy as np
import pandas as pd

COLUMNS = ["name", "status", "latitude", "longitude", "confidence"]
STATUSES = {"matched", "no_match"}


class PredictionError(ValueError):
    """Raised by `validate_predictions`; `.problems` lists everything that is wrong."""

    def __init__(self, problems: list[str]):
        super().__init__("invalid predictions:\n  - " + "\n  - ".join(problems))
        self.problems = problems


def write_predictions(df: pd.DataFrame, path) -> None:
    """Write predictions with the canonical column order (validates the columns first)."""
    missing = [c for c in COLUMNS if c not in df]
    if missing:
        raise PredictionError([f"missing columns: {missing}"])
    df[COLUMNS].to_csv(path, index=False, float_format="%.8f")


def read_predictions(path) -> pd.DataFrame:
    """Read a prediction CSV (name as string, everything else as parsed by pandas)."""
    return pd.read_csv(path, dtype={"name": str, "status": str})


def validate_predictions(df: pd.DataFrame, expected_names=None, allowed_names=None) -> None:
    """Check columns, types, value ranges and that each image appears at most once.

    expected_names: every one must be present (e.g. the images of the evaluated split).
    allowed_names:  any other name is an error (default: expected_names). Lets a file cover
                    several splits while only one is evaluated.
    Collects every problem, then raises PredictionError.
    """
    problems = []
    if list(df.columns) != COLUMNS:
        problems.append(f"columns must be exactly {COLUMNS}, got {list(df.columns)}")
        raise PredictionError(problems)

    bad_status = ~df.status.isin(STATUSES)
    if bad_status.any():
        problems.append(f"{bad_status.sum()} rows with status not in {sorted(STATUSES)}: "
                        f"{df.status[bad_status].unique()[:5].tolist()}")
    nums = {}
    for c in ("latitude", "longitude", "confidence"):
        nums[c] = pd.to_numeric(df[c], errors="coerce")
        non_numeric = nums[c].isna() & df[c].notna()
        if non_numeric.any():
            problems.append(f"{non_numeric.sum()} non-numeric values in {c}")
    lat, lon, conf = nums["latitude"], nums["longitude"], nums["confidence"]
    matched = df.status == "matched"
    for c, v in nums.items():
        if (matched & ~np.isfinite(v)).any():
            problems.append(f"{(matched & ~np.isfinite(v)).sum()} matched rows without {c}")
    if ((lat < -90) | (lat > 90)).any():
        problems.append(f"{((lat < -90) | (lat > 90)).sum()} latitudes outside [-90, 90]")
    if ((lon < -180) | (lon > 180)).any():
        problems.append(f"{((lon < -180) | (lon > 180)).sum()} longitudes outside [-180, 180]")
    if ((conf < 0) | (conf > 1)).any():
        problems.append(f"{((conf < 0) | (conf > 1)).sum()} confidences outside [0, 1]")
    if (lat.isna() != lon.isna()).any():
        problems.append("latitude and longitude must be both set or both empty")

    dup = df.name[df.name.duplicated()]
    if len(dup):
        problems.append(f"{len(dup)} duplicated names, e.g. {dup.unique()[:5].tolist()}")
    got = set(df.name)
    if expected_names is not None:
        missing = set(expected_names) - got
        if missing:
            problems.append(f"{len(missing)} expected images missing, e.g. {sorted(missing)[:5]}")
    allowed = allowed_names if allowed_names is not None else expected_names
    if allowed is not None:
        unknown = got - set(allowed)
        if unknown:
            problems.append(f"{len(unknown)} unknown names, e.g. {sorted(unknown)[:5]}")
    if problems:
        raise PredictionError(problems)
