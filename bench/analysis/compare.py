"""Whether two runs can be compared, and how their numbers differ: same frames (a fingerprint of filenames and truth), side-by-side metrics
with paired intervals, the altitude bands of both, the config differences.

    check_pair(ra, rb, da, db)        # (check, ok | warn | fail, detail): same frames and dataset are required
    compare_table(da, db)             # metric, A, B, B - A, its paired 95 % interval
    band_compare(da, db, edges)       # per altitude band: frames, both scores and their change, both answered %
    config_diff(ra, rb, ca, cb)       # the resolved settings, commit, GPU and draft flag that differ
"""

import hashlib

import numpy as np
import pandas as pd

from bench.analysis import funnel as FN
from bench.analysis.altitude import band_of
from bench.analysis.bootstrap import paired_boot
from bench.analysis.gate import gate_auc
from bench.metrics.score import accuracy


def frames_fingerprint(df: pd.DataFrame) -> str:
    """Which frames a run ran, with their truth: hash of the sorted (filename, truth lat / lon, alt)."""
    t = df[["filename", "lat_true", "lon_true", "alt"]].sort_values("filename")
    text = "\n".join(f"{a},{b:.7f},{c:.7f},{d:.1f}" for a, b, c, d in t.itertuples(index=False))
    return hashlib.sha256(text.encode()).hexdigest()[:12]


COMPARE_METRICS = [                    # name, per-frame table -> number, display format, which way is better (+1 up, -1 down, 0 neither)
    ("Accuracy score", lambda d: accuracy(d.points), "{:.3f}", +1),
    ("Answered %", lambda d: 100 * d.answered.mean(), "{:.1f} %", 0),
    ("Wrong answers", lambda d: float((d.outcome == "wrong").sum()), "{:.0f}", -1),
    ("Within 1σ %", lambda d: 100 * (d.outcome == "scored").mean(), "{:.1f} %", +1),
    ("Declined, would score", lambda d: float((d.outcome == "declined_good").sum()), "{:.0f}", -1),
    ("CFOG top 10 %", lambda d: 100 * FN.in_verify_list(d).mean(), "{:.1f} %", +1),
    (FN.MOST_ALL, lambda d: 100 * FN.most_inliers_truth(d).mean(), "{:.1f} %", +1),
    ("Gate AUC", gate_auc, "{:.3f}", +1),
    ("Median s", lambda d: float(d.seconds.median()), "{:.2f}", -1),
    ("Max s", lambda d: float(d.seconds.max()), "{:.2f}", -1),
]


def compare_table(da: pd.DataFrame, db: pd.DataFrame, n_boot: int = 1000) -> pd.DataFrame:
    """Metric, A, B, B - A and its paired 95 % interval, on the frames both ran (same order)."""
    keep = da.filename.isin(db.filename)
    a = da[keep].set_index("filename")
    b = db.set_index("filename").loc[a.index]
    a, b = a.reset_index(), b.reset_index()
    rows = []
    for name, fn, fmt, better in COMPARE_METRICS:
        va, vb = fn(a), fn(b)
        lo, hi = paired_boot(a, b, fn, n_boot)
        rows.append({"metric": name, "A": va, "B": vb, "delta": vb - va, "lo": lo, "hi": hi, "fmt": fmt, "better": better})
    return pd.DataFrame(rows)


def check_pair(ra: dict, rb: dict, da: pd.DataFrame, db: pd.DataFrame) -> list[tuple[str, str, str]]:
    """(check, state ok | warn | fail, detail): same frames and dataset are required; GPU and drafts only warn."""
    fa, fb = frames_fingerprint(da), frames_fingerprint(db)
    same_frames = ra["frames_set"] == rb["frames_set"] and int(ra["frames"]) == int(rb["frames"]) and fa == fb
    out = [("Same frames", "ok" if same_frames else "fail",
            f"frames fingerprint {fa}" if same_frames else
            f"different frame sets: A ran {ra['frames_set']} ({int(ra['frames'])} frames{', smoke' if ra['smoke'] == 'yes' else ''}), "
            f"B ran {rb['frames_set']} ({int(rb['frames'])} frames{', smoke' if rb['smoke'] == 'yes' else ''})"),
           ("Same dataset", "ok" if ra["dataset"] == rb["dataset"] else "fail", f"{ra['dataset']} / {rb['dataset']}"),
           ("Same GPU", "ok" if ra["gpu"] == rb["gpu"] else "warn",
            ra["gpu"] if ra["gpu"] == rb["gpu"] else f"{ra['gpu']} / {rb['gpu']}: times do not compare, answers may differ slightly"),
           ("Neither is a draft", "ok" if "yes" not in (ra["uncommitted_changes"], rb["uncommitted_changes"]) else "warn",
            "no uncommitted changes" if "yes" not in (ra["uncommitted_changes"], rb["uncommitted_changes"])
            else "a run was made with uncommitted changes: its code is not exactly its commit")]
    return out


def band_compare(da: pd.DataFrame, db: pd.DataFrame, edges) -> pd.DataFrame:
    """Per altitude band of the dataset: frames, A and B score, B - A, A and B answered % (NaN for an empty band)."""
    ga = FN.group_table(da.assign(_b=band_of(da.alt, edges)), "_b")
    gb = FN.group_table(db.assign(_b=band_of(db.alt, edges)), "_b")
    bt = pd.DataFrame({"band": ga._b.astype(str), "frames": ga.frames.astype(int), "score_a": ga.score, "score_b": gb.score,
                       "delta": gb.score - ga.score, "answered_a": ga.answered, "answered_b": gb.answered})
    bt.loc[bt.frames == 0, bt.columns[2:]] = np.nan
    return bt


def flat(d, pre="") -> dict:
    out = {}
    for k, v in (d or {}).items():
        out.update(flat(v, f"{pre}{k}.") if isinstance(v, dict) else {f"{pre}{k}": v})
    return out


def config_diff(ra: dict, rb: dict, ca: dict, cb: dict) -> pd.DataFrame:
    a, b = flat(ca), flat(cb)
    keys = sorted(k for k in set(a) | set(b) if a.get(k, "<absent>") != b.get(k, "<absent>"))
    rows = [{"setting": k, "A": str(a.get(k, "<absent>")), "B": str(b.get(k, "<absent>"))} for k in keys]
    for k in ("git_commit", "gpu", "uncommitted_changes"):
        if str(ra[k]) != str(rb[k]):
            rows.append({"setting": k.replace("_", " "), "A": str(ra[k]), "B": str(rb[k])})
    return pd.DataFrame(rows, columns=["setting", "A", "B"])
