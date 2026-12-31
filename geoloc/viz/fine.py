"""Figures and tables for fine matching (notebooks/09_fine_matching.ipynb, docs/FINE.md).

    frames = pick_frames(per_image)                         # {"right": name, "rescued": name, "wrong_night": name, "rejected": name}
    chk = candidate_check(cfg, meta_row, peak, matcher, cell_m)   # one candidate re-checked with the tiles kept (GPU or CPU)
    fig = plot_matches(chk, title="...")                    # query tile | map tile with the inlier matches
    tab = matcher_table(rows)                               # one line per matcher run, from results_full.csv rows

pick_frames reads a fine-matching run's per_image table. candidate_check redoes ONE candidate with
geoloc.verify.verify.check_candidate(debug=True), so the figure shows exactly what the stage saw: the
north-up thermal tile (after contrast / polarity when configured), the map tile, the matches (grey) and the
inliers (lime). plot_matches / matcher_table are pure functions of their inputs (no GPU).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from geoloc.eval.datasets import cameras_path, image_path, map_name
from geoloc.eval.score import earns_points

TABLE_COLUMNS = {"matcher": "matcher", "fine_hit1_1s_after": "answer ≤1σ", "fine_hit1_1s_coarse": "coarse top-1 ≤1σ",
                 "rescued_n": "rescued", "broken_n": "broken", "fine_verified_precision_le1s": "verified precision ≤1σ",
                 "acc_score_decide": "accuracy score (gate)", "acc_score_answer_all": "accuracy score (answer-all)",
                 "t_candidate_median_s": "s per candidate", "t_img_median_s": "s per image"}


def pick_frames(per_image: pd.DataFrame, scoring: dict) -> dict:
    """The four frames of the notebook, first by name so every run shows the same ones (None if absent):
    right      the coarse top-1 and the answer are both within 1 sigma
    rescued    the coarse top-1 did not earn points, the answer does (re-ranking worked)
    wrong_night  a night frame whose answer is beyond 8 sigma
    rejected   the gate answers 'no match'
    per_image: a fine-matching run's per_image table (name, coarse_err_sigma, err_score, day_night, answer_oof)."""
    d = per_image.sort_values("name").reset_index(drop=True)
    before, after = d.coarse_err_sigma.to_numpy(float), d.err_score.to_numpy(float)
    one = lambda e: np.nan_to_num(e, nan=np.inf) <= 1.0                              # noqa: E731
    masks = {"right": one(before) & one(after),
             "rescued": ~earns_points(before, scoring) & earns_points(after, scoring),
             "wrong_night": (d.get("day_night", pd.Series("", index=d.index)) == "night").to_numpy()
             & (np.nan_to_num(after, nan=np.inf) > 8.0),
             "rejected": ~d.answer_oof.to_numpy(bool) if "answer_oof" in d else np.zeros(len(d), bool)}
    return {k: (str(d.name[m].iloc[0]) if m.any() else None) for k, m in masks.items()}


def candidate_check(cfg: dict, meta_row, peak: dict, matcher, cell_m: float):
    """Re-check one coarse candidate with the tiles and matches kept (CandidateCheck.debug).

    peak: {rank, e, n, score, rotation_deg} (e, n in the map's UTM zone, as in candidates.parquet); cell_m:
    the image's coarse cell (per_image.cell_m), which sets the map margin. Decodes the photo like the stage."""
    from geoloc.offline.map_store import PreparedMap
    from geoloc.pipeline import Pipeline
    from geoloc.verify.verify import check_candidate, verify_gsd, verify_margin

    vcfg = cfg["verify"]
    cam = yaml.safe_load(open(cameras_path(cfg)))["cameras"][meta_row.camera_id]
    pmap = PreparedMap(Path(cfg["paths"]["maps"]) / map_name(cfg, meta_row), kind=vcfg["map_kind"])
    pipe = Pipeline(cfg, None, pmap, None, matcher)
    img = pipe.decode(image_path(cfg, meta_row), meta_row, cam, float(cell_m))
    return check_candidate(img, meta_row, cam, pmap, peak, matcher, vcfg, verify_gsd(float(meta_row.agl), cam, vcfg),
                           verify_margin(float(cell_m), vcfg), debug=True)


def plot_matches(chk, title: str = "", max_lines: int = 150):
    """Query tile (left) and map tile (right) of a CandidateCheck made with debug=True; every match is a thin
    grey line, the inliers lime; the red cross is the refined image-centre point on the map tile, the white
    one the coarse peak's place (the query tile's centre sits there by construction)."""
    dbg = chk.debug
    if not dbg or "query" not in dbg:
        raise ValueError("plot_matches needs a CandidateCheck from check_candidate(..., debug=True)")
    q, m = _gray(dbg["query"]), _gray(dbg["map"])
    h = max(q.shape[0], m.shape[0])
    fig, ax = plt.subplots(figsize=(11, 5))
    canvas = np.zeros((h, q.shape[1] + m.shape[1]), np.uint8)
    canvas[:q.shape[0], :q.shape[1]], canvas[:m.shape[0], q.shape[1]:] = q, m
    ax.imshow(canvas, cmap="gray", vmin=0, vmax=255)
    off = q.shape[1]
    pq, pm = dbg["pts_q"], dbg["pts_m"]
    inl = dbg["inliers"] if dbg.get("inliers") is not None else np.zeros(len(pq), bool)
    for tag, sel, colour, lw in (("matches", ~inl, "0.55", 0.4), ("inliers", inl, "lime", 0.8)):
        idx = np.flatnonzero(sel)[:max_lines]
        for i in idx:
            ax.plot([pq[i, 0], pm[i, 0] + off], [pq[i, 1], pm[i, 1]], color=colour, lw=lw, alpha=0.8)
    cx, cy = dbg["query_centre_px"]
    ax.plot([cx], [cy], "w+", ms=12, mew=2)
    if chk.H is not None:
        (x, y), = _apply(chk.H, [dbg["query_centre_px"]])
        ax.plot([x + off], [y], "r+", ms=14, mew=2)
    ax.set_axis_off()
    ax.set_title(f"{title}  rank {chk.rank} · {chk.polarity} · {chk.n_matches} matches, {chk.n_inliers} inliers"
                 f"{' · verified' if chk.verified else ''} · shift {chk.shift_m:.0f} m")
    fig.tight_layout()
    return fig


def _apply(H: np.ndarray, pts) -> np.ndarray:
    from geoloc.geometry.homography import apply_homography
    return apply_homography(H, pts)


def _gray(a: np.ndarray) -> np.ndarray:
    from geoloc.verify.verify import to_gray
    return to_gray(np.asarray(a))


def matcher_table(rows: pd.DataFrame, names: dict | None = None) -> pd.DataFrame:
    """One line per fine-matching run for the comparison table: hit@1 after re-ranking (answer within 1 sigma)
    next to the coarse top-1, rescued / broken, precision of verified answers, accuracy score of the gate and
    of answer-all, time per candidate and per image. rows: results_full.csv rows (strings or numbers); names:
    {exp_id: label} to show instead of the matcher column (which results_full.csv carries)."""
    d = rows.copy()
    for c in TABLE_COLUMNS:
        if c not in d:
            d[c] = np.nan
    num = [c for c in TABLE_COLUMNS if c not in ("matcher",)]
    d[num] = d[num].apply(pd.to_numeric, errors="coerce")
    if names:
        d["matcher"] = [names.get(e, m) for e, m in zip(d.exp_id, d.matcher)]
    out = d[["exp_id", *TABLE_COLUMNS]].rename(columns=TABLE_COLUMNS)
    for c in ("answer ≤1σ", "coarse top-1 ≤1σ", "verified precision ≤1σ", "accuracy score (gate)",
              "accuracy score (answer-all)"):
        out[c] = (out[c] * 100).round(1)
    return out.round({"s per candidate": 2, "s per image": 2}).reset_index(drop=True)
