"""Step 5 inputs: per-image signals -> the confidence model's feature table.

    X = feature_frame(signals, ccfg["features"])     # signals: one row per image
    y = error_bands(error_m, scoring)                # training labels (needs the truth)

Signals come from coarse search (geoloc.coarse.search.coarse_signals), verification
(geoloc.verify.verify.verify_signals, `v_*`) and context known at run time (altitude, photo
texture, query size). Missing values stay NaN: the GBM handles them natively, the logistic
fallback imputes them. Counts are log-transformed and signed angles made absolute, so the
features mean the same thing for every image.
"""

import numpy as np
import pandas as pd

GROUPS = {
    "coarse": ["s1", "s2", "ratio_s1_s2", "diff_s1_s2", "z", "spread_top_m",
               "rotation_sharpness", "allowed_km2"],
    "verify": ["v_verified", "v_n_verified", "v_inliers", "v_matches", "v_inlier_ratio",
               "v_reproj_px", "v_rotation_deg", "v_log_scale", "v_anisotropy", "v_shear",
               "v_perspective", "v_plausible", "v_shift_m", "v_inliers_2nd", "v_inlier_margin",
               "v_agree_m", "v_rank"],
    "context": ["agl", "texture_score", "query_cells", "cell_m"],
    # Gate v0 (coarse-only confidence, docs/GATE.md): no raw altitude, no day/night. Lengths are
    # divided by the image's sigma (scoring.sigma, column sigma_m) so they mean the same at every height.
    "coarse_v0": ["s1", "s2", "ratio_s1_s2", "diff_s1_s2", "z", "heat_mean", "heat_std",
                  "spread_top_sigma", "rotation_sharpness", "best_rotation_deg", "n_peaks",
                  "allowed_km2", "valid_cells"],
    "image": ["texture_score", "img_entropy", "img_grad_energy", "img_flat_frac", "img_sat_frac"],
    # Fine matching (docs/FINE.md): of the chosen candidate (or, if none verified, the one with the most
    # inliers) and across the checked candidates; the shift is divided by the image's sigma
    "verify_v0": ["v_verified", "v_n_verified", "v_n_plausible", "v_inliers", "v_inlier_ratio",
                  "v_ratio_best_second", "v_inlier_margin", "v_reproj_px", "v_plausible", "v_rotation_deg",
                  "v_log_scale", "v_shift_sigma", "v_reranked", "v_rank", "v_polarity", "v_time_chosen_s"],
    # UASTHN fine stage (verify.matcher uasthn, docs/FINE.md): no inliers; the CropTTA std is the evidence
    "verify_uasthn": ["v_verified", "v_n_verified", "v_n_plausible", "v_plausible", "v_std_sigma", "v_std_2nd_sigma",
                      "v_std_ratio", "v_rotation_deg", "v_log_scale", "v_anisotropy", "v_perspective",
                      "v_shift_sigma", "v_reranked", "v_rank", "v_polarity", "v_side_m"],
    # UASTHN second opinion on the point matcher's answer (verify.second): agreement and std in sigma
    "verify_second": ["u_ran", "u_verified", "u_plausible", "u_std_sigma", "u_agree_sigma", "u_rotation_deg",
                      "u_log_scale"],
    # coarse polarity hedge (coarse.query.polarity: both): which polarity found the top-1, and by how much
    "coarse_polarity": ["best_polarity", "pol_gap"],
    # cascade (verify.fallback): 1 when the first matcher verified nothing and the fallback matcher ran
    "verify_fallback": ["v_fallback"],
    # Features that should mean the same for another camera / sensor / region (docs/experiments/region_xoftr_gate_note.md): ratios, counts, geometry-of-the-fit, no
    # absolute image statistics, no raw score levels, no timing. `coarse_t` + `verify_t` are the gate-for-a-new-domain feature set; the PnP ones are NaN without fine.position pnp.
    "coarse_t": ["ratio_s1_s2", "z", "spread_top_sigma", "rotation_sharpness", "n_peaks", "pol_gap"],
    "verify_t": ["v_verified", "v_n_verified", "v_n_plausible", "v_inlier_ratio", "v_ratio_best_second", "v_inlier_margin", "v_shift_sigma", "v_plausible",
                 "v_rotation_deg", "v_log_scale", "v_inlier_spread", "v_pnp_ok", "v_pnp_rmse_px", "v_pnp_datt_deg", "v_pnp_anchor_dist_sigma"],
    "croptta": ["crop_dmax_sigma", "crop_dstd_sigma", "crop_agree_frac", "crop_s1_min",
                "crop_margin_min", "crop_rank_of_P0", "crop_votes_top1", "n_crops_used"],
}
# derived from other columns: name -> (numerator column, divisor column)
DERIVED = {"spread_top_sigma": ("spread_top_m", "sigma_m"), "v_shift_sigma": ("v_shift_m", "sigma_m"),
           "v_std_sigma": ("v_std_m", "sigma_m"), "v_std_2nd_sigma": ("v_std_2nd_m", "sigma_m"),
           "u_std_sigma": ("u_std_m", "sigma_m"), "u_agree_sigma": ("u_agree_m", "sigma_m"),
           "v_pnp_anchor_dist_sigma": ("v_pnp_anchor_dist_m", "sigma_m")}
LOG1P = {"v_inliers", "v_matches", "v_inliers_2nd", "v_n_verified", "v_n_plausible", "v_ratio_best_second", "spread_top_m",
         "v_shift_m", "v_agree_m", "n_peaks", "crop_rank_of_P0", "v_pnp_anchor_dist_sigma",
         "v_std_sigma", "v_std_2nd_sigma", "v_std_ratio", "u_std_sigma", "u_agree_sigma"}
ABS = {"v_rotation_deg", "v_log_scale", "v_shear", "best_rotation_deg", "u_rotation_deg", "u_log_scale"}


def feature_columns(groups) -> list[str]:
    """Column names for the configured groups (config `confidence.features`)."""
    unknown = set(groups) - set(GROUPS)
    if unknown:
        raise ValueError(f"unknown feature groups {sorted(unknown)}, expected {sorted(GROUPS)}")
    return list(dict.fromkeys(c for g in groups for c in GROUPS[g]))     # texture_score is in two groups


def feature_frame(signals: pd.DataFrame, groups) -> pd.DataFrame:
    """(N, F) float64 features, NaN where a signal is missing or undefined."""
    out = {}
    for c in feature_columns(groups):
        if c in DERIVED:
            num, den = DERIVED[c]
            if den not in signals:
                raise ValueError(f"feature {c} = {num} / {den} needs the {den} column: sigma scoring "
                                 "(scoring.mode: sigma, Thermal-UAV) with benchmarks.scoring.add_scoring_columns")
            if num not in signals:         # e.g. the PnP signals of a run without fine.position pnp: undefined, NaN
                out[c] = pd.Series(np.nan, index=signals.index)
                continue
            v = pd.to_numeric(signals[num], errors="coerce") / pd.to_numeric(signals[den], errors="coerce")
        else:
            v = pd.to_numeric(signals[c], errors="coerce") if c in signals else \
                pd.Series(np.nan, index=signals.index)
        v = v.astype(float)
        if c in ABS:
            v = v.abs()
        if c in LOG1P:
            v = np.log1p(v.clip(lower=0))
        out[c] = v.replace([np.inf, -np.inf], np.nan)
    return pd.DataFrame(out, index=signals.index)


def error_bands(error, scoring: dict) -> np.ndarray:
    """Band index of each error: 0 = first band, ..., len(edges) = beyond the last (the
    classes of the confidence model). `error` is in the scoring's unit (metres, or multiples of
    sigma in sigma mode); edges follow geoloc.eval.score.points_for_error (half-open in metres,
    closed on the upper side in sigma mode)."""
    from geoloc.eval.score import band_index
    return band_index(error, scoring)


def band_points(scoring: dict) -> np.ndarray:
    """Points per band, aligned with `error_bands` (e.g. [8, 4, 2, -4] in metres,
    [10, 6, 3, 0, -20] in sigma mode)."""
    from geoloc.eval.score import band_point_values
    return band_point_values(scoring)
