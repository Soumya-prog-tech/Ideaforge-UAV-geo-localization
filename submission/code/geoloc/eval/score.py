"""Competition scoring: geodesic error -> score band -> points, and summary metrics.

Two scoring modes (config `scoring.mode`):

    metres (default; UAV-VisLoc, legacy placeholder table)
        bins: [{max_error_m: 100, points: 8}, {max_error_m: 250, points: 4}, ...]
        beyond_points: points when the error is >= the last bin edge
        no_match_points: points for a no_match answer
        Band edges are half-open [lo, hi): 99.9 m is in the first band, exactly 100 m in the
        second.
    sigma (official problem statement v2; Thermal-UAV)
        sigma = sqrt(floor_m^2 + (gsd_mult * GSD)^2) m per image, GSD = max(h, min_altitude_m) / f
        sigma.bands: [{max_sigma: 1, points: 10}, {max_sigma: 2, points: 6}, ...]
        sigma.beyond_points (-20), sigma.no_match_points (0)
        Bands are closed on the upper side: error <= 1 sigma -> +10, exactly 8 sigma -> 0,
        just above -> -20 (sigma.boundary: inclusive).
        Accuracy score = total points / (max_points * N), floored at 0; final score = 60 x that.

One contract for every function below: the "error" argument is in the UNIT of the scoring
(`scoring_unit`: metres, or multiples of the image's sigma). `error_units(err_m, sigma_m,
scoring)` converts; callers that hold both keep them apart (`err_m` for reports in metres,
`err_score` for points). Nothing outside this module reads `scoring["bins"]` or
`scoring["sigma"]` directly.
"""

import numpy as np
import pandas as pd
from pyproj import Geod

GEOD = Geod(ellps="WGS84")


def geodesic_m(lat1, lon1, lat2, lon2) -> np.ndarray:
    """WGS84 geodesic distance in metres (NaN where any input is NaN)."""
    lat1, lon1, lat2, lon2 = np.broadcast_arrays(
        *(np.asarray(a, float) for a in (lat1, lon1, lat2, lon2)))
    ok = np.isfinite(lat1) & np.isfinite(lon1) & np.isfinite(lat2) & np.isfinite(lon2)
    out = np.full(lat1.shape, np.nan)
    _, _, d = GEOD.inv(lon1[ok], lat1[ok], lon2[ok], lat2[ok])
    out[ok] = d
    return out


# ---- the scoring table, in the unit of the mode ----------------------------------------------

def scoring_mode(scoring: dict) -> str:
    """'metres' (default) or 'sigma'."""
    mode = scoring.get("mode", "metres")
    if mode not in ("metres", "sigma"):
        raise ValueError(f"scoring.mode must be metres or sigma, got {mode!r}")
    return mode


def is_sigma(scoring: dict) -> bool:
    return scoring_mode(scoring) == "sigma"


def scoring_unit(scoring: dict) -> str:
    """Unit of the `error` argument of the points functions: 'm' or 'sigma'."""
    return "sigma" if is_sigma(scoring) else "m"


def scoring_tag(scoring: dict) -> str:
    """Value of the results_full.csv `scoring` column: metres_v0 | sigma_v2."""
    return "sigma_v2" if is_sigma(scoring) else "metres_v0"


def band_edges(scoring: dict) -> list[float]:
    """Upper edge of every answer band but the last ('beyond'), in the scoring's unit."""
    if is_sigma(scoring):
        return [float(b["max_sigma"]) for b in scoring["sigma"]["bands"]]
    return [float(b["max_error_m"]) for b in scoring["bins"]]


def band_point_values(scoring: dict) -> np.ndarray:
    """Points per answer band, then the beyond band (len(edges) + 1 values)."""
    if is_sigma(scoring):
        sg = scoring["sigma"]
        return np.array([b["points"] for b in sg["bands"]] + [sg["beyond_points"]], float)
    return np.array([b["points"] for b in scoring["bins"]] + [scoring["beyond_points"]], float)


def no_match_points(scoring: dict) -> float:
    return float(scoring["sigma"]["no_match_points"] if is_sigma(scoring)
                 else scoring["no_match_points"])


def _inclusive(scoring: dict) -> bool:
    """Band edges closed on the upper side (sigma mode), else half-open [lo, hi)."""
    if not is_sigma(scoring):
        return False
    b = scoring["sigma"].get("boundary", "inclusive")
    if b not in ("inclusive", "exclusive"):
        raise ValueError(f"scoring.sigma.boundary must be inclusive or exclusive, got {b!r}")
    return b == "inclusive"


def band_index(error, scoring: dict) -> np.ndarray:
    """Band of each error: 0 = first band, ..., len(edges) = beyond. NaN -> beyond."""
    err = np.nan_to_num(np.asarray(error, float), nan=np.inf)
    edges = np.array(band_edges(scoring), float)
    # side="left": error == edge stays in that band (better); "right": moves to the next
    return np.searchsorted(edges, err, side="left" if _inclusive(scoring) else "right")


def require_metres(scoring: dict, what: str) -> None:
    """Guard for the UAV-VisLoc tools that report in metres only."""
    if is_sigma(scoring):
        raise ValueError(f"{what} reports in metres (scoring.mode: metres); sigma scoring runs "
                         "through scripts/benchmark.py and scripts/rescore_run.py")


def band_labels(scoring: dict) -> list[str]:
    """Human-readable band names: ['<100', '100-250', '250-500', '>=500'] (metres) or
    ['<=1s', '1-2s', '2-4s', '4-8s', '>8s'] (sigma)."""
    edges = band_edges(scoring)
    if is_sigma(scoring):
        labels, lo = [], 0.0
        for hi in edges:
            labels.append(f"<={hi:g}s" if lo == 0 else f"{lo:g}-{hi:g}s")
            lo = hi
        return labels + [f">{edges[-1]:g}s"]
    labels, lo = [], 0
    for hi in edges:
        labels.append(f"<{hi:g}" if lo == 0 else f"{lo:g}-{hi:g}")
        lo = hi
    return labels + [f">={edges[-1]:g}"]


def points_for_error(error, scoring: dict) -> tuple[np.ndarray, np.ndarray]:
    """(points, band label) for each error (in the scoring's unit), as if every row were
    answered. Metres: half-open bands. Sigma: an error exactly on an edge takes the better band."""
    idx = band_index(error, scoring)
    labels = np.array(band_labels(scoring), dtype=object)
    return band_point_values(scoring)[idx], labels[idx]


# ---- sigma: the per-image tolerance -------------------------------------------------------------

def gsd_m(altitude_m, f_px, scoring: dict) -> np.ndarray:
    """GSD in m/px = max(altitude, sigma.min_altitude_m) / f. Altitude and f may be arrays."""
    h = np.maximum(np.asarray(altitude_m, float), float(scoring["sigma"]["min_altitude_m"]))
    return h / np.asarray(f_px, float)


def sigma_m(altitude_m, f_px, scoring: dict) -> np.ndarray:
    """sigma = sqrt(floor_m^2 + (gsd_mult * GSD)^2) metres (problem statement v2)."""
    sg = scoring["sigma"]
    g = gsd_m(altitude_m, f_px, scoring)
    return np.sqrt(float(sg["floor_m"]) ** 2 + (float(sg["gsd_mult"]) * g) ** 2)


def focal_px(camera_ids, cameras: dict, scoring: dict, which: str | None = None) -> np.ndarray:
    """Focal length in pixels for each image, for the sigma camera `which` (default:
    scoring.sigma.camera): 'dataset' = each image's own camera (cameras yaml, from hfov_deg and
    width_px), 'competition' = sigma.competition_f_px for all, else a camera id of the file."""
    from geoloc.geometry.camera import intrinsics_from_config
    sg = scoring["sigma"]
    which = which or sg.get("camera", "dataset")
    ids = np.asarray(camera_ids, dtype=object)
    if which == "competition":
        return np.full(len(ids), float(sg["competition_f_px"]))
    if which != "dataset" and which not in cameras:
        raise ValueError(f"scoring.sigma.camera {which!r}: not dataset, competition or a camera "
                         f"of the cameras file ({sorted(cameras)})")
    f = {c: float(intrinsics_from_config(cameras[c])[0, 0]) for c in cameras
         if cameras[c].get("hfov_deg") is not None}
    out = np.full(len(ids), np.nan)
    for i, c in enumerate(ids):
        key = c if which == "dataset" else which
        out[i] = f.get(key, np.nan)
    return out


def sigma_columns(df: pd.DataFrame, cameras: dict, scoring: dict) -> pd.DataFrame:
    """gsd_m, sigma_m (the scoring camera) and gsd_comp_m, sigma_comp_m (competition camera,
    same altitude) for each row of df (needs the sigma.altitude_col and camera_id columns)."""
    alt = df[scoring["sigma"].get("altitude_col", "agl")].to_numpy(float)
    f_main = focal_px(df.camera_id, cameras, scoring)
    f_comp = focal_px(df.camera_id, cameras, scoring, "competition")
    return pd.DataFrame({"gsd_m": gsd_m(alt, f_main, scoring), "sigma_m": sigma_m(alt, f_main, scoring),
                         "gsd_comp_m": gsd_m(alt, f_comp, scoring),
                         "sigma_comp_m": sigma_m(alt, f_comp, scoring)}, index=df.index)


def error_units(err_m, sigma_m_, scoring: dict) -> np.ndarray:
    """The error in the scoring's unit: metres as given, or err_m / sigma_m (NaN stays NaN)."""
    err = np.asarray(err_m, float)
    if not is_sigma(scoring):
        return err
    return err / np.asarray(sigma_m_, float)


def score_errors(err_m, sigma_m_, scoring: dict, answered=None) -> pd.DataFrame:
    """Per image: err_m, err_sigma (NaN in metres mode), band, points. answered (bool, default
    all True): unanswered rows are 'no_match' with the no-match points. One vectorised function
    behind every points number of the project."""
    err_m = np.asarray(err_m, float)
    n = len(err_m)
    sig = np.full(n, np.nan) if sigma_m_ is None else np.asarray(sigma_m_, float)
    units = error_units(err_m, sig, scoring)
    pts, band = points_for_error(units, scoring)
    ans = np.ones(n, bool) if answered is None else np.asarray(answered, bool)
    return pd.DataFrame({
        "err_m": err_m, "err_sigma": err_m / sig if is_sigma(scoring) else np.full(n, np.nan),
        "band": np.where(ans, band, "no_match"),
        "points": np.where(ans, pts, no_match_points(scoring))})


def accuracy_score(points, scoring: dict) -> float:
    """Total points / (max points per image * N), floored at 0 (problem statement v2). N counts
    no-match images too. NaN for an empty set."""
    pts = np.asarray(points, float)
    if not len(pts):
        return float("nan")
    return float(max(pts.sum() / (band_point_values(scoring).max() * len(pts)), 0.0))


def final_score(points, scoring: dict) -> float:
    """60 x the accuracy score (sigma.final_scale, default 60)."""
    scale = float(scoring.get("sigma", {}).get("final_scale", 60))
    return scale * accuracy_score(points, scoring)


def score_rows(pred: pd.DataFrame, truth: pd.DataFrame, scoring: dict) -> pd.DataFrame:
    """Per-image scoring. pred: prediction CSV rows; truth: name, lat, lon (+ any group columns).

    Adds: pred_lat/lon, error_m (whenever the row has coordinates, even no_match),
    answered, band ('no_match' when not answered), points. In sigma mode truth must carry
    `sigma_m` (see sigma_columns); the points then follow error_m / sigma_m.
    """
    df = truth.merge(pred.rename(columns={"latitude": "pred_lat", "longitude": "pred_lon"}),
                     on="name", how="left", validate="one_to_one")
    df["error_m"] = geodesic_m(df.lat, df.lon, df.pred_lat, df.pred_lon)
    df["answered"] = df.status.eq("matched")
    units = error_units(df.error_m, df["sigma_m"] if is_sigma(scoring) else None, scoring)
    pts, band = points_for_error(units, scoring)
    df["band"] = np.where(df.answered, band, "no_match")
    df["points"] = np.where(df.answered, pts, no_match_points(scoring))
    return df


def summarize(rows: pd.DataFrame, scoring: dict) -> dict:
    """Metrics for a set of scored rows.

    accuracy_answered and within_* are fractions of the ANSWERED rows; error percentiles
    are over answered rows too. mean_score is per image (answered or not).
    """
    require_metres(scoring, "summarize")
    n = len(rows)
    ans = rows[rows.answered]
    err = ans.error_m.to_numpy()
    first_edge = scoring["bins"][0]["max_error_m"]
    out = {
        "n": n,
        "answered": int(len(ans)),
        "answer_rate": len(ans) / n if n else np.nan,
        "total_score": float(rows.points.sum()),
        "mean_score": float(rows.points.mean()) if n else np.nan,
        "accuracy_answered": float(np.mean(err < first_edge)) if len(ans) else np.nan,
    }
    for edge in (b["max_error_m"] for b in scoring["bins"]):
        out[f"within_{edge:g}m"] = float(np.mean(err < edge)) if len(ans) else np.nan
    for q in (50, 75, 90):
        out[f"error_p{q}_m"] = float(np.percentile(err, q)) if len(ans) else np.nan
    return out


def has_all_coordinates(rows: pd.DataFrame) -> bool:
    return bool(rows.error_m.notna().all())


def earns_points(error, scoring: dict) -> np.ndarray:
    """(N,) bool: answering would earn more than no_match (error within the last band edge: below
    it in metres, at most 4 sigma with the v2 table, where the 4-8 sigma band earns 0).
    `error` in the scoring's unit. NaN (no position) never earns points. The single oracle
    definition of the project."""
    pts, _ = points_for_error(error, scoring)
    return pts > no_match_points(scoring)


def oracle_rows(rows: pd.DataFrame, scoring: dict) -> pd.DataFrame:
    """Answer exactly where answering earns points (needs coordinates on every row)."""
    return _rescore(rows, pd.Series(earns_points(_row_units(rows, scoring), scoring),
                                    index=rows.index), scoring)


def answer_everything_rows(rows: pd.DataFrame, scoring: dict) -> pd.DataFrame:
    """Treat every row as matched (needs coordinates on every row)."""
    return _rescore(rows, pd.Series(True, index=rows.index), scoring)


def _row_units(rows, scoring):
    """error_m of scored rows in the scoring's unit (needs sigma_m in sigma mode)."""
    return error_units(rows.error_m, rows["sigma_m"] if is_sigma(scoring) else None, scoring)


def _rescore(rows, answered, scoring):
    r = rows.copy()
    r["answered"] = answered.to_numpy()
    pts, band = points_for_error(_row_units(r, scoring), scoring)
    r["band"] = np.where(r.answered, band, "no_match")
    r["points"] = np.where(r.answered, pts, no_match_points(scoring))
    return r


def recall_at_k(cands: pd.DataFrame, truth: pd.DataFrame, ks, ds) -> pd.DataFrame:
    """Recall@K within d metres: fraction of images with any candidate of rank <= K within d.

    cands: name, rank (1 = best), latitude, longitude, score. Images without candidates count
    as misses. Returns a table indexed by K with one column per d.
    """
    c = cands.merge(truth[["name", "lat", "lon"]], on="name", how="inner")
    c["error_m"] = geodesic_m(c.lat, c.lon, c.latitude, c.longitude)
    n = len(truth)
    table = {}
    for d in ds:
        col = {}
        for k in ks:
            hit = c[(c["rank"] <= k) & (c.error_m < d)].name.nunique()
            col[k] = hit / n if n else np.nan
        table[f"within_{d:g}m"] = col
    out = pd.DataFrame(table)
    out.index.name = "K"
    return out


def recall_by_group(cands: pd.DataFrame, truth: pd.DataFrame, ks, ds, col: str) -> pd.DataFrame:
    """Recall@K within d for each value of truth[col]: rows (group, K), one column per d,
    plus n (images in the group)."""
    parts = []
    for g, t in truth.groupby(col, sort=True):
        r = recall_at_k(cands[cands.name.isin(t.name)], t, ks, ds)
        r.insert(0, "n", len(t))
        parts.append(r.assign(**{col: g}).set_index(col, append=True).swaplevel())
    return pd.concat(parts) if parts else pd.DataFrame()


def top_k_min_error_m(cands: pd.DataFrame, truth: pd.DataFrame, k: int) -> np.ndarray:
    """(len(truth),) smallest geodesic error in metres among each image's candidates of rank
    <= k (NaN for an image without a candidate), in truth row order. truth: name, lat, lon."""
    c = cands[cands["rank"] <= k].merge(truth[["name", "lat", "lon"]], on="name", how="inner")
    c = c.assign(error_m=geodesic_m(c.lat, c.lon, c.latitude, c.longitude))
    best = c.groupby("name").error_m.min()
    return truth["name"].map(best).to_numpy(float)


def hit_within_sigma(cands: pd.DataFrame, truth: pd.DataFrame, ks, mults,
                     sigma_col: str = "sigma_m") -> pd.DataFrame:
    """Share of images with any candidate of rank <= K within m x sigma (closed: an error of
    exactly m sigma is a hit), for K in ks and m in mults. truth: name, lat, lon, sigma_col.
    Images without a candidate are misses. Table indexed by K, columns within_<m>s."""
    sig = truth[sigma_col].to_numpy(float)
    out = {f"within_{m:g}s": {} for m in mults}
    for k in ks:
        ratio = top_k_min_error_m(cands, truth, k) / sig
        for m in mults:
            out[f"within_{m:g}s"][k] = float(np.mean(np.nan_to_num(ratio, nan=np.inf) <= m)) \
                if len(sig) else np.nan
    t = pd.DataFrame(out)
    t.index.name = "K"
    return t


# ---- policies: points of an answer / no_match decision per image ----------------------------

def policy_points(answer, error, scoring: dict) -> np.ndarray:
    """(N,) points per image when `answer` is the decision; `error` in the scoring's unit, NaN
    (no position) counts as beyond."""
    pts, _ = points_for_error(error, scoring)
    return np.where(np.asarray(answer, bool), pts, no_match_points(scoring))


def band_keys(scoring: dict) -> list[str]:
    """Column suffixes of the scoring bands. Metres: lt<e0>, <e0>_<e1>, ..., gt<eN>, no_match
    (lt100, 100_250, 250_500, gt500, no_match). Sigma: le<e0>s, <e0>s_<e1>s, ..., gt<eN>s,
    no_match (le1s, 1s_2s, 2s_4s, 4s_8s, gt8s, no_match). Band columns are n_<key> and
    pct_<key> (benchmarks/modules/core.py, the Google Sheet)."""
    edges = band_edges(scoring)
    if is_sigma(scoring):
        return [f"le{edges[0]:g}s"] + [f"{a:g}s_{b:g}s" for a, b in zip(edges, edges[1:])] \
            + [f"gt{edges[-1]:g}s", "no_match"]
    return [f"lt{edges[0]:g}"] + [f"{a:g}_{b:g}" for a, b in zip(edges, edges[1:])] \
        + [f"gt{edges[-1]:g}", "no_match"]


def band_counts(answer, error, scoring: dict) -> dict:
    """Counts per band among answered images plus no_match, keyed n_<band_keys> (n_lt100, ...,
    n_gt500, n_no_match; or n_le1s, ..., n_gt8s, n_no_match). `error` in the scoring's unit."""
    answer = np.asarray(answer, bool)
    idx = band_index(error, scoring)
    keys = [f"n_{k}" for k in band_keys(scoring)]
    out = {k: int((answer & (idx == j)).sum()) for j, k in enumerate(keys[:-1])}
    out[keys[-1]] = int((~answer).sum())
    return out


def policy_metrics(answer, error, scoring: dict, error_m=None) -> dict:
    """Answer rate, points (total, per image), wrong answers (answered with an error beyond the
    last band: count and rate among answered), median error of answered images in metres and
    the band counts, for one decision vector. `error` is in the scoring's unit; `error_m`
    (metres; default = `error`, which is right in metres mode) feeds the median error. Sigma
    mode adds acc_score (accuracy score) and final_score (60 x acc_score)."""
    answer = np.asarray(answer, bool)
    err = np.nan_to_num(np.asarray(error, float), nan=np.inf)
    err_m = err if error_m is None else np.nan_to_num(np.asarray(error_m, float), nan=np.inf)
    pts = policy_points(answer, err, scoring)
    n, n_ans = len(answer), int(answer.sum())
    wrong = int((answer & (band_index(err, scoring) == len(band_edges(scoring)))).sum())
    ans_err = err_m[answer]
    out = {"n": n, "answered": n_ans, "answer_rate": n_ans / n if n else np.nan,
           "points_total": float(pts.sum()), "points_per_image": float(pts.mean()) if n else np.nan,
           "wrong_n": wrong, "wrong_rate": wrong / n_ans if n_ans else np.nan,
           "err_median_answered_m": float(np.median(ans_err)) if n_ans else np.nan,
           **band_counts(answer, err, scoring)}
    if is_sigma(scoring):
        out["acc_score"] = accuracy_score(pts, scoring)
        out["final_score"] = final_score(pts, scoring)
    return out
