"""Frames by flight and by attitude: the run page's "along the flight" strips and "outcome vs attitude" bars.

metadata.csv order is not flight order (on ideaforge_high consecutive rows are kilometres apart), so frames are put in flight order from a
capture time when any source has one (a metadata column, a timestamp in the file name, EXIF; capture_times), and otherwise grouped by
where they are (frames closer than link_m join one group, ordered along a nearest-neighbour path). Groups of a few frames say nothing about
a stretch of flight going wrong, so the page hides the strips when the median group is short (too_short).

    times, source = capture_times(df, meta, exif)   # capture time per frame (NaT where unknown) and where it came from, or (None, why not)
    fl = flights(df, epsg, times, source)           # {"flight", "step", "how", "by"}: group and position per frame
    too_short(fl)                                   # None, or the one-line reason the strips are not drawn
    attitude(df, meta)                              # camera tilt off nadir and heading sector per frame, from metadata.csv
"""

import re

import numpy as np
import pandas as pd

from bench.analysis.positions import utm_positions

TIME_COLS = ("capture_time", "timestamp", "datetime", "date_time", "time", "gps_time", "time_utc", "DateTimeOriginal")
NAME_TIME = re.compile(r"(?<!\d)(20\d\d)[-_]?([01]\d)[-_]?([0-3]\d)[T_ -]?([0-2]\d)[-_:]?([0-5]\d)[-_:]?([0-5]\d)(?!\d)")
MIN_MEDIAN = 10                    # frames: a shorter median group is not a stretch of flight


def _parse(values) -> pd.Series:
    """Capture times from strings: ISO / EXIF ("2024:05:01 10:00:00") dates, or numbers (seconds since the epoch)."""
    v = pd.Series(values, dtype=object).astype(str).str.strip()
    num = pd.to_numeric(v, errors="coerce")
    if num.notna().all():
        return pd.to_datetime(num, unit="s", errors="coerce")
    v = v.str.replace(r"^(\d{4}):(\d{2}):(\d{2})", r"\1-\2-\3", regex=True)                  # EXIF date separators
    return pd.to_datetime(v, errors="coerce", format="mixed")


def capture_times(df: pd.DataFrame, meta: dict | None = None, exif: dict | None = None) -> tuple[pd.Series | None, str]:
    """(capture time per frame, its source), or (None, why there is none). Sources in order: a time column of metadata.csv, a timestamp in
    the file name (20240501_103000, 2024-05-01T10-30-00, ...), EXIF DateTimeOriginal ({filename: string}, read by the app). A source counts
    when it gives at least 90 % of the frames distinct-enough times (not all equal)."""
    names = df.filename.astype(str)
    cand = []
    meta = meta or {}
    first = next(iter(meta.values()), {}) if meta else {}
    for col in TIME_COLS:
        if col in first:
            cand.append((f"the '{col}' column of metadata.csv", [meta.get(n, {}).get(col) for n in names]))
    m = names.str.extract(NAME_TIME)
    if m.notna().all(axis=1).mean() >= 0.9:
        cand.append(("the timestamp in the file names", (m[0] + "-" + m[1] + "-" + m[2] + " " + m[3] + ":" + m[4] + ":" + m[5]).tolist()))
    if exif:
        cand.append(("the EXIF capture time of the images", [exif.get(n) for n in names]))
    for source, vals in cand:
        t = _parse(vals)
        t.index = df.index
        if t.notna().mean() >= 0.9 and t.dropna().nunique() > 1:
            return t, source
    return None, "no capture time (no time column in metadata.csv, no timestamp in the file names, no EXIF time)"


def _path_order(e: np.ndarray, n: np.ndarray) -> np.ndarray:
    """A nearest-neighbour path through points: start at the one farthest from their centroid, then always the nearest unvisited one."""
    k = len(e)
    left = np.ones(k, bool)
    i = int(np.argmax(np.hypot(e - e.mean(), n - n.mean())))
    out = []
    for _ in range(k):
        out.append(i)
        left[i] = False
        if not left.any():
            break
        d = np.where(left, np.hypot(e - e[i], n - n[i]), np.inf)
        i = int(np.argmin(d))
    return np.asarray(out)


def _components(e: np.ndarray, n: np.ndarray, link_m: float) -> np.ndarray:
    """Single-linkage groups: points closer than link_m are in one group (KD-tree pairs + union-find)."""
    from scipy.spatial import cKDTree
    parent = np.arange(len(e))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for a, b in cKDTree(np.c_[e, n]).query_pairs(link_m):
        ra, rb = root(a), root(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return np.array([root(i) for i in range(len(e))])


def flights(df: pd.DataFrame, epsg: int, times: pd.Series | None = None, source: str = "", link_m: float = 300.0,
            gap_s: float = 120.0, gap_m: float = 3000.0) -> dict:
    """Group and order the frames. {"flight": group per frame (0 = the largest), "step": position in its group, "how": one line, "by":
    "column" | "time" | "space"}, both Series on df's index.
    - a flight / flight_id / sequence column: its groups, in run order;
    - capture times: by time; a new flight after a pause over gap_s or a jump over gap_m at the truth;
    - else by place: frames closer than link_m (truth positions) form a group, ordered along a nearest-neighbour path (not a flight: the
      order in which the frames were taken is unknown)."""
    idx = df.index
    for col in ("flight", "flight_id", "sequence"):
        if col in df:
            fl = pd.Series(pd.factorize(df[col])[0], index=idx)
            return {"flight": fl, "step": fl.groupby(fl).cumcount(), "how": f"the '{col}' column, in run order", "by": "column"}
    u = utm_positions(df, epsg)
    e, n = u.te.to_numpy(float), u.tn.to_numpy(float)
    if times is not None:
        t = pd.to_datetime(times.reindex(idx))
        order = np.argsort(t.to_numpy("datetime64[ns]").astype("int64"), kind="stable")
        ts = t.to_numpy("datetime64[ns]")[order].astype("int64") / 1e9
        jump = np.r_[False, (np.diff(ts) > gap_s) | (np.hypot(np.diff(e[order]), np.diff(n[order])) > gap_m)]
        fl = np.empty(len(idx), int)
        fl[order] = np.cumsum(jump)
        fl_s = pd.Series(fl, index=idx)
        step = pd.Series(0, index=idx)
        step.iloc[order] = pd.Series(fl[order]).groupby(fl[order]).cumcount().to_numpy()
        return {"flight": fl_s, "step": step, "by": "time",
                "how": f"capture time ({source}); a new flight after a pause over {gap_s:g} s or a jump over {gap_m / 1000:g} km"}
    ok = np.isfinite(e) & np.isfinite(n)
    lab = np.full(len(idx), -1)
    if ok.any():
        lab[ok] = _components(e[ok], n[ok], link_m)
    sizes = pd.Series(lab[ok]).value_counts()
    rank = {g: k for k, g in enumerate(sizes.index)}                           # 0 = the largest group
    fl = np.array([rank.get(g, len(rank)) for g in lab])                       # frames without a truth position: one last group
    step = np.zeros(len(idx), int)
    for g in np.unique(fl):
        m = np.flatnonzero(fl == g)
        okm = m[ok[m]]
        path = okm[_path_order(e[okm], n[okm])] if len(okm) else okm
        step[np.r_[path, m[~ok[m]]]] = np.arange(len(m))
    return {"flight": pd.Series(fl, index=idx), "step": pd.Series(step, index=idx), "by": "space",
            "how": f"place, not time ({source or 'no capture time'}): frames closer than {link_m:g} m at the truth form a group, ordered along "
                   "a nearest-neighbour path"}


def too_short(fl: dict, min_median: int = MIN_MEDIAN) -> str | None:
    """Why the strips are not drawn (the median group has fewer than min_median frames), or None."""
    sizes = fl["flight"].value_counts()
    med = float(sizes.median()) if len(sizes) else 0.0
    if med >= min_median:
        return None
    return (f"not drawn: grouped by {'time' if fl['by'] == 'time' else 'place'}, the {len(sizes)} groups have a median of {med:g} frame(s) "
            f"(fewer than {min_median}), too short to show a stretch of flight going wrong")


SECTORS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
TILT_BINS = [(0, 5), (5, 10), (10, 15), (15, 20), (20, 90)]
TILT_LABELS = [f"{a}–{b}°" if b < 90 else f"{a}°+" for a, b in TILT_BINS]


def _wrap(a: float) -> float:
    return (a + 180) % 360 - 180


def tilt_deg(roll: float, pitch: float) -> float:
    """Camera tilt off nadir (degrees) = arccos(cos roll x cos pitch), the angles wrapped to +-180."""
    return float(np.degrees(np.arccos(np.clip(np.cos(np.radians(_wrap(roll))) * np.cos(np.radians(_wrap(pitch))), -1, 1))))


def attitude(df: pd.DataFrame, meta: dict) -> pd.DataFrame:
    """Per frame (metadata.csv yaw / pitch / roll, degrees): camera tilt off nadir, its bin, and the heading sector (yaw: 0 = north,
    clockwise). Frames without metadata are dropped."""
    out = []
    for r in df.itertuples():
        m = meta.get(r.filename)
        if not m:
            continue
        try:
            yaw, pitch, roll = (float(m[k]) for k in ("yaw", "pitch", "roll"))
        except (KeyError, TypeError, ValueError):
            continue
        tilt = tilt_deg(roll, pitch)
        out.append({"filename": r.filename, "outcome": r.outcome, "tilt": tilt, "yaw": yaw % 360,
                    "tilt_bin": next(lab for (a, b), lab in zip(TILT_BINS, TILT_LABELS) if tilt < b or b == 90),
                    "sector": SECTORS[int(((yaw % 360) + 22.5) // 45) % 8]})
    t = pd.DataFrame(out, columns=["filename", "outcome", "tilt", "yaw", "tilt_bin", "sector"])
    t["tilt_bin"] = pd.Categorical(t.tilt_bin, TILT_LABELS, ordered=True)
    t["sector"] = pd.Categorical(t.sector, SECTORS, ordered=True)
    return t
