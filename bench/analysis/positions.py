"""Positions in metres: the map's UTM zone, the truth and our position in it, and the east / north error of the answers.

    epsg = map_epsg(ds, df)             # the dataset's map zone, else the UTM zone of the frames' median truth
    utm_positions(df, epsg)             # te, tn (truth), oe, on (ours, NaN without one)
    t, summary = error_offsets(df, epsg, edges)
    patch_of(e, n, scenes)              # the map patch of each point (the preprocess's scenes)
    offset_breakdown(t, groups)         # mean offset and its spread per altitude band / map patch / heading sector
"""

import numpy as np
import pandas as pd

from bench.analysis.altitude import band_of, gsd, sigma_at_gsd


def utm_epsg(lat: float, lon: float) -> int:
    return (32600 if lat >= 0 else 32700) + int((lon + 180) // 6) + 1


def map_epsg(ds: dict | None, df: pd.DataFrame) -> int:
    """The EPSG of the dataset's map (its preprocess manifest) when it is here, else the UTM zone of the median truth position."""
    return int((ds or {}).get("epsg") or utm_epsg(float(np.nanmedian(df.lat_true)), float(np.nanmedian(df.lon_true))))


def to_utm(lat, lon, epsg: int) -> tuple[np.ndarray, np.ndarray]:
    from geoloc.geometry.crs import latlon_to_utm
    e, n, _ = latlon_to_utm(np.asarray(lat, float), np.asarray(lon, float), epsg=int(epsg))
    return np.asarray(e, float), np.asarray(n, float)


def utm_positions(df: pd.DataFrame, epsg: int) -> pd.DataFrame:
    """te, tn (truth) and oe, on (our position, NaN without one) in the map's UTM zone, metres."""
    te, tn = to_utm(df.lat_true, df.lon_true, epsg)
    lat, lon = df.lat.to_numpy(float), df.lon.to_numpy(float)
    pos = np.isfinite(lat) & np.isfinite(lon)
    oe, on = np.full(len(df), np.nan), np.full(len(df), np.nan)
    if pos.any():
        oe[pos], on[pos] = to_utm(lat[pos], lon[pos], epsg)
    return pd.DataFrame({"te": te, "tn": tn, "oe": oe, "on": on}, index=df.index)


def error_offsets(df: pd.DataFrame, epsg: int, edges) -> tuple[pd.DataFrame, dict]:
    """Answered frames: east / north error (ours - truth, m), altitude band, GSD and sigma. Summary: the mean offset over the answered frames
    within 8 sigma (wrong answers would only say where the wrong peaks were), its length, and the median GSD / sigma per band."""
    a = df[df.answered.astype(bool) & df.has_position.astype(bool)]
    if not len(a):
        return pd.DataFrame(columns=["filename", "de", "dn", "band", "gsd", "sigma", "err_sigma", "outcome"]), {}
    u = utm_positions(a, epsg)
    t = pd.DataFrame({"filename": a.filename, "de": u.oe - u.te, "dn": u.on - u.tn, "band": np.asarray(band_of(a.alt, edges)).astype(str),
                      "gsd": gsd(a.alt, a.f_px), "sigma": a.sigma_m, "err_sigma": a.err_sigma, "outcome": a.outcome}, index=a.index)
    ok = t.err_sigma <= 8
    me, mn = (float(t.de[ok].mean()), float(t.dn[ok].mean())) if ok.any() else (np.nan, np.nan)
    per_band = {b: {"gsd": float(g.gsd.median()), "sigma": float(sigma_at_gsd(g.gsd.median())), "frames": len(g)}
                for b, g in t.groupby("band", sort=False)}
    return t, {"mean_e": me, "mean_n": mn, "mean_len": float(np.hypot(me, mn)), "n_mean": int(ok.sum()), "n_wrong": int((~ok).sum()),
               "bands": per_band}


def patch_of(e, n, scenes) -> np.ndarray:
    """The map patch (scene) each UTM point lies in: scenes = [(name, (left, bottom, right, top))] in the preprocess's overlap order (the
    first scene wins where scenes overlap, as in the map), so a point takes the first scene whose bounds contain it; "outside" else."""
    e, n = np.asarray(e, float), np.asarray(n, float)
    out = np.full(len(e), "outside", dtype=object)
    for name, (l, b, r, t) in reversed(list(scenes)):
        out[(e >= l) & (e <= r) & (n >= b) & (n <= t)] = name
    return out


def offset_breakdown(t: pd.DataFrame, groups: dict) -> pd.DataFrame:
    """The mean east / north offset and its spread (standard deviation) per group, over the answers within 8 sigma (as the summary's
    mean). groups = {"altitude band": labels, "map patch": labels, "heading sector": labels}, each aligned to t (NaN: left out). Columns:
    by, group, frames, mean_e, mean_n, sd_e, sd_n, mean_len. A constant offset in every group points to the map or its datum; one that grows
    with altitude to attitude or boresight; one that turns with the heading to timing or the lens."""
    ok = t.err_sigma <= 8
    rows = []
    for by, lab in groups.items():
        lab = pd.Series(lab, index=t.index)
        sel = ok & lab.notna()
        cats = lab.cat.categories if isinstance(lab.dtype, pd.CategoricalDtype) else sorted(lab[sel].unique(), key=str)
        for g in cats:
            m = sel & (lab == g)
            if not m.any():
                continue
            de, dn = t.de[m], t.dn[m]
            rows.append({"by": by, "group": str(g), "frames": int(m.sum()), "mean_e": float(de.mean()), "mean_n": float(dn.mean()),
                         "sd_e": float(de.std()) if m.sum() > 1 else np.nan, "sd_n": float(dn.std()) if m.sum() > 1 else np.nan,
                         "mean_len": float(np.hypot(de.mean(), dn.mean()))})
    return pd.DataFrame(rows, columns=["by", "group", "frames", "mean_e", "mean_n", "sd_e", "sd_n", "mean_len"])
