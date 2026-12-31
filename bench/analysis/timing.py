"""Where a run's time went: the stage seconds per frame (t_* columns of per_image.parquet, or the STAGES lines of run.log for older runs),
the slowest frames by stage, the peak GPU memory.

    df, source = with_stage_times(df, log_text)     # source: "per_image" | "run.log" | ""
    slowest(df, 20)                                 # the 20 slowest frames: stage seconds, "other", and whether they have a breakdown
"""

import re

import numpy as np
import pandas as pd

STAGES_RE = re.compile(r"STAGES (\S+) (.*?)(?: \||$)")
T_COLS = ["t_decode", "t_coarse", "t_cfog", "t_verify", "t_gate"]


def stage_times_from_log(text: str) -> pd.DataFrame:
    """Per-frame stage seconds from the STAGES lines of a run.log (runs before the t_* columns): filename, t_decode, t_coarse (without
    CFOG), t_cfog, t_verify (fine frame + verify), t_gate, t_total."""
    out = []
    for m in STAGES_RE.finditer(text):
        kv = dict(p.split("=", 1) for p in m.group(2).split() if "=" in p)
        f = {k: float(v) for k, v in kv.items() if re.fullmatch(r"-?[0-9.]+", v)}
        out.append({"filename": m.group(1), "t_decode": f.get("decode", np.nan),
                    "t_coarse": f.get("coarse", np.nan) - f.get("cfog", 0.0), "t_cfog": f.get("cfog", np.nan),
                    "t_verify": f.get("verify", np.nan) + f.get("fine_frame", 0.0), "t_gate": f.get("gate", np.nan), "t_total": f.get("total", np.nan)})
    return pd.DataFrame(out, columns=["filename", *T_COLS, "t_total"]).drop_duplicates("filename", keep="last")


def with_stage_times(df: pd.DataFrame, log_text: str | None) -> tuple[pd.DataFrame, str]:
    """(df with the t_* columns, where they came from: 'per_image' | 'run.log' | '')."""
    if all(c in df for c in T_COLS):
        return df, "per_image"
    if log_text:
        st_ = stage_times_from_log(log_text)
        if len(st_):
            return df.drop(columns=[c for c in T_COLS if c in df]).merge(st_.drop(columns="t_total"), on="filename", how="left"), "run.log"
    return df, ""


def gpu_peak(log: str) -> float:
    vals = [int(v) for v in re.findall(r" gpu=(\d+)", log or "")]
    return float(max(vals)) if vals else np.nan


def slowest(df: pd.DataFrame, k: int = 20) -> pd.DataFrame:
    """The k slowest frames, slowest first: the t_* columns there are, `other` (the rest of the frame's time) and `no_breakdown` (a hard
    timeout writes only its total, so no stage time; its other is 0 and the chart draws its whole time as one segment)."""
    s = df.nlargest(k, "seconds").copy()
    cols = [c for c in T_COLS if c in s]
    s["no_breakdown"] = ~np.isfinite(s[cols].to_numpy(float)).any(axis=1) if cols else True
    s["other"] = np.where(s.no_breakdown, 0.0, (s.seconds - s[cols].sum(axis=1)).clip(lower=0)) if cols else 0.0
    return s
