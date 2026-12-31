"""Orientation / alignment check at the true pose, for any dataset (UAV-VisLoc, Thermal-UAV, ...).

    res = check_orientation(meta, load_image, camera_for, map_for, gsd_m=0.6, margin_m=60,
                            blur_for=lambda r: blur_sigma_for(r, cfg["alignment"]["blur_sigma_px"]))
    summary = summarise_orientation(res)              # win rate of rot0, margins, shifts, ...
    rows, vis = check_frame(image, meta_row, camera_cfg, prepared_map, 0.6, 60)   # one frame

Each frame is normalised (step 1, geoloc.normalize) at its true image-centre point with every
heading/flip variant and compared with the map by geoloc.eval.alignment (kinds grad_mag and
orient2). If the metadata and our conventions are right, `rot0` (phi1 as given, image as read)
wins with a near-zero shift. Variants (VARIANTS): phi1 + 0/90/180/270 deg, each with and without
a left-right flip of the input image (rot0 ... rot270, flip_rot0 ... flip_rot270). UAV-VisLoc's
script and benchmark keep their 5 CONVENTION_VARIANTS (geoloc.eval.alignment).

Result table (check_orientation): one row per frame x variant x kind with name, the meta columns
in PASS_COLUMNS that exist, agl_used / agl_column, blur_uav / blur_map, variant, kind, peak, dx,
dy (output px, x right, y down), shift_e_m, shift_n_m, shift_m, at_margin (best shift on the edge
of the search window: the true shift may be larger), and per frame x kind: winner (best
variant), is_best, margin (best minus second-best score).
"""

import cv2
import numpy as np
import pandas as pd

from geoloc.eval.alignment import SCORE_KINDS, align_arrays, heading_sweep_curve, read_map_for
from geoloc.normalize import normalize_image

VARIANTS = {f"{'flip_' if flip else ''}rot{k}": ((lambda p, k=k: p + k), flip)
            for flip in (False, True) for k in (0, 90, 180, 270)}
PASS_COLUMNS = ("site", "area", "region_group", "split", "orig_split", "sub_flight", "day_night",
                "fog", "modality", "agl", "agl_dsm", "agl_laser", "texture_tag", "phi1", "flags")


def blur_sigma_for(row, blur_cfg: dict) -> tuple[float, float]:
    """(UAV, map) blur sigma for a meta row from config alignment.blur_sigma_px: the row's
    `modality` (default EO), or IR_night for an IR row whose day_night is night (if configured)."""
    mod = row.get("modality", "EO")
    mod = "EO" if mod is None or (isinstance(mod, float) and np.isnan(mod)) else str(mod).upper()
    key = mod
    if mod == "IR" and str(row.get("day_night", "")).lower() == "night" and "IR_night" in blur_cfg:
        key = "IR_night"
    v = blur_cfg.get(key, blur_cfg.get(mod, blur_cfg.get("EO", (1.0, 1.0))))
    return float(v[0]), float(v[1])


def spread_rows(df: pd.DataFrame, n: int, by=None) -> pd.DataFrame:
    """n rows evenly spaced through df (in its order), per group of `by` if given."""
    def pick(g):
        if not len(g):
            return g
        return g.iloc[np.unique(np.linspace(0, len(g) - 1, n).round().astype(int))]
    if by is None:
        return pick(df)
    return pd.concat([pick(g) for _, g in df.groupby(by, sort=True)]) if len(df) else df


def check_frame(image, meta_row, camera_cfg: dict, prepared_map, gsd_m: float, margin_m: float,
                variants=VARIANTS, kinds=SCORE_KINDS, blur_sigma_px=(1.0, 1.0),
                keep_visuals: bool = False) -> tuple[list[dict], dict | None]:
    """Score every variant x kind for one frame at its true pose (meta_row lat, lon, agl, phi1).

    variants: {name: (phi1 -> heading, flip left-right)}; the first is the reference whose
    visuals (nv, map_rgb, map_valid, gsd_m) are returned when keep_visuals. The map is read once
    per variant and shared by the kinds. Returns (rows, visuals or None)."""
    rows, vis = [], None
    ref = next(iter(variants))
    for name, (phi_fn, flip) in variants.items():
        rv = meta_row.copy()
        rv["phi1"] = phi_fn(float(meta_row.phi1))
        im = np.ascontiguousarray(image[:, ::-1]) if flip else image
        nv = normalize_image(im, rv, camera_cfg, gsd_m, prepared_map.epsg)
        map_rgb, map_valid, m = read_map_for(nv, prepared_map, margin_m)
        for kind in kinds:
            a = align_arrays(nv, map_rgb, map_valid, m, kind, blur_sigma_px)
            rows.append({"variant": name, "kind": kind, "peak": a.ncc, "dx": a.dx, "dy": a.dy,
                         "shift_e_m": a.dx * gsd_m, "shift_n_m": -a.dy * gsd_m,
                         "shift_m": float(np.hypot(a.dx, a.dy) * gsd_m),
                         "at_margin": bool(max(abs(a.dx), abs(a.dy)) >= m)})
        if keep_visuals and name == ref:
            vis = {"nv": nv, "map_rgb": a.map_rgb, "map_valid": a.map_valid, "gsd_m": gsd_m,
                   "variant": name}
    return rows, vis


def rank_variants(df: pd.DataFrame) -> pd.DataFrame:
    """Add winner, is_best and margin (best - second-best peak) per frame x kind; NaN peaks
    never win."""
    df = df.copy()
    score = df.peak.fillna(-np.inf)
    g = score.groupby([df["name"], df.kind])
    best = g.transform("max")
    second = g.transform(lambda s: np.sort(s.to_numpy())[-2] if len(s) > 1 else np.nan)
    df["is_best"] = (score == best) & np.isfinite(best)
    first = df[df.is_best].drop_duplicates(["name", "kind"]).set_index(["name", "kind"]).variant
    df["winner"] = [first.get((a, b), None) for a, b in zip(df["name"], df.kind)]
    df["margin"] = (best - second).where(np.isfinite(best) & np.isfinite(second))
    return df


def check_orientation(meta: pd.DataFrame, load_image, camera_for, map_for, gsd_m: float,
                      margin_m: float, variants=VARIANTS, kinds=SCORE_KINDS, blur_for=None,
                      visuals=None, agl_column: str = "agl", allow_test: bool = False,
                      log=None) -> pd.DataFrame:
    """check_frame over every row of meta -> the result table (module docstring).

    load_image(row) -> image array; camera_for(row) -> camera config; map_for(row) ->
    PreparedMap; blur_for(row) -> (UAV, map) sigma (default (1, 1)); visuals(row, vis): called
    with the reference variant's visuals per frame (None: not kept). agl_column: the column used
    as agl for normalisation (e.g. agl_laser to compare). Refuses rows with split == test unless
    allow_test."""
    if not allow_test and "split" in meta and (meta.split == "test").any():
        raise ValueError(f"{int((meta.split == 'test').sum())} rows are in the locked test split: "
                         "pass allow_test=True for a final report")
    out = []
    for i, (idx, row) in enumerate(meta.iterrows()):
        r = row.copy()
        r["agl"] = float(row[agl_column])
        blur = tuple(blur_for(row)) if blur_for is not None else (1.0, 1.0)
        rows, vis = check_frame(load_image(row), r, camera_for(row), map_for(row), gsd_m,
                                margin_m, variants, kinds, blur, keep_visuals=visuals is not None)
        ident = {"name": row["filename"] if "filename" in row.index else idx,
                 **{c: row[c] for c in PASS_COLUMNS if c in row.index},
                 "agl_used": r["agl"], "agl_column": agl_column,
                 "blur_uav": blur[0], "blur_map": blur[1]}
        out += [{**ident, **x} for x in rows]
        if visuals is not None:
            visuals(row, vis)
        if log is not None and ((i + 1) % 10 == 0 or i + 1 == len(meta)):
            log(f"  orientation {i + 1}/{len(meta)}")
    return rank_variants(pd.DataFrame(out)) if out else pd.DataFrame(out)


def _area_type(df: pd.DataFrame) -> pd.DataFrame:
    if "area" in df and "area_type" not in df:
        df = df.assign(area_type=df.area.astype(str).str.rstrip("0123456789"))
    return df


def summarise_orientation(df: pd.DataFrame, reference: str = "rot0",
                          groups=("day_night", "area_type")) -> dict:
    """Summary of a check_orientation table.

    win_rate {kind: share of frames whose winner is `reference`}; win_rate_by {group:
    DataFrame group value x kind}; variant_share (variant x kind: share of frames each variant
    wins); variant_share_by {group: (group value, kind) x variant}; margin_median {kind};
    shift (kind x e_p50, e_p90, n_p50, n_p90 of |shift| in m, e_median, n_median signed) and
    at_margin {kind: share} for the reference variant; n_frames."""
    d = _area_type(df)
    frames = d.drop_duplicates(["name", "kind"])
    ref = d[d.variant == reference]
    variants = list(dict.fromkeys(d.variant))
    out = {"n_frames": int(d["name"].nunique()),
           "win_rate": (frames.winner == reference).groupby(frames.kind).mean().to_dict(),
           "margin_median": frames.groupby("kind").margin.median().to_dict(),
           "variant_share": pd.crosstab(frames.winner, frames.kind, normalize="columns")
           .reindex(variants, fill_value=0.0),
           "win_rate_by": {}, "variant_share_by": {}}
    for g in groups:
        if g in frames:
            out["win_rate_by"][g] = (frames.winner == reference).groupby(
                [frames[g], frames.kind]).mean().unstack("kind")
            out["variant_share_by"][g] = pd.crosstab([frames[g], frames.kind], frames.winner,
                                                     normalize="index").reindex(
                columns=variants, fill_value=0.0)
    q = ref.groupby("kind")
    out["shift"] = pd.DataFrame({
        "e_p50": q.shift_e_m.apply(lambda s: s.abs().quantile(0.5)),
        "e_p90": q.shift_e_m.apply(lambda s: s.abs().quantile(0.9)),
        "n_p50": q.shift_n_m.apply(lambda s: s.abs().quantile(0.5)),
        "n_p90": q.shift_n_m.apply(lambda s: s.abs().quantile(0.9)),
        "e_median": q.shift_e_m.median(), "n_median": q.shift_n_m.median()})
    out["at_margin"] = q.at_margin.mean().to_dict()
    return out


def heading_sweep_best(image, meta_row, camera_cfg: dict, prepared_map, gsd_m: float,
                       margin_m: float, max_deg: float, step: float = 2.0, downscale: int = 4,
                       kind: str = "grad_mag", blur_sigma_px=(1.0, 1.0)) -> dict:
    """Heading offset (deg, added to phi1) in [-max_deg, +max_deg] with the highest score.

    The image is first shrunk by `downscale` (INTER_AREA; 1 = as given) for speed. Returns
    sweep_offset_deg, sweep_ncc, sweep_shift_m and leg (phi2, else phi1, rounded to 90 deg: the
    flight-leg direction sector)."""
    small = image if downscale == 1 else cv2.resize(
        image, (image.shape[1] // downscale, image.shape[0] // downscale),
        interpolation=cv2.INTER_AREA)
    best = (-np.inf, 0.0, 0, 0)
    for p in heading_sweep_curve(small, meta_row, camera_cfg, gsd_m, prepared_map, margin_m,
                                 np.arange(-max_deg, max_deg + 1e-9, step), kind, blur_sigma_px):
        if np.isfinite(p["ncc"]) and p["ncc"] > best[0]:
            best = (p["ncc"], p["offset_deg"], p["dx"], p["dy"])
    leg_deg = meta_row.phi2 if "phi2" in meta_row.index else meta_row.phi1
    return {"sweep_offset_deg": best[1], "sweep_ncc": best[0],
            "sweep_shift_m": float(np.hypot(best[2], best[3]) * gsd_m),
            "leg": f"{int(round(leg_deg / 90.0)) * 90 % 360:03d}"}


def jpeg_loader(path_for, camera_for, out_gsd_m: float, agl_column: str = "agl"):
    """load_image for check_orientation: path_for(row) decoded at the largest JPEG reduction
    that stays at least as sharp as out_gsd_m (native GSD = agl / f)."""
    from geoloc.geometry.camera import intrinsics_from_config
    from geoloc.io.uav_visloc import decode_reduction, read_drone_image

    def load(row):
        f = intrinsics_from_config(camera_for(row))[0, 0]
        return read_drone_image(path_for(row), decode_reduction(float(row[agl_column]) / f,
                                                                out_gsd_m))
    return load
