"""Inline config overrides for the benchmark CLI: `-c key.sub=value`, checked against the config.

    specs = ["coarse.search.backend=fft", "features.engine=trt"]
    cfg2, applied = apply_overrides(cfg, specs)          # applied: [(key, value), ...] as typed
    variant_name("EXP-026", applied)                     # "EXP-026+fft+trt"
    speed_only(applied)                                  # True: every key is a speed-only option

A value is parsed as YAML (numbers, true/false, null, lists, `{a: 1}`), so `top_k=3`, `rerank=margin`,
`levels_m=[8,16]` and `m2_dims=null` all work; `1e-3` is read as a number (YAML 1.1 would call it text).

Nothing is applied silently:
- every key must already exist in the merged config (an unknown key is an error that names the closest
  keys, so a typo cannot run the default behaviour under a new name);
- the value must have the type of the value it replaces (a bool for a bool, a number for a number, ...);
- a key with a known set of values (ENUMS: backend conv|fft, engine torch|trt, ...) must use one of them.
The config is never edited in place and the override YAML files stay the way to add a key that the
default config does not have. SPEED_ONLY lists the keys that change time or memory but, by design, not
the answer; benchmarks/runner.py checks a run that only uses those against its base run (--equiv).
"""

import copy
import difflib
import re

import yaml

KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

# Keys with a fixed set of values (the value, or each item of a list value, must be one of them).
ENUMS = {
    "coarse.level_mode": ("fixed", "adaptive"),
    "coarse.query.fill": ("zero", "mean", "pushpull", "attnmask"),
    "coarse.query.center": ("none", "self"),
    "coarse.query.transform_fold": ("area", "all"),
    "coarse.search.backend": ("conv", "fft"),
    "coarse.search.region": ("prior_disc", "whole_map"),
    "coarse.cropTTA.layouts": ("corners", "centre", "halves"),
    "coarse.cropTTA.recenter": ("crop", "none"),
    "features.engine": ("torch", "trt"),
    "features.projection": ("pca", "none"),
    "verify.gsd_mode": ("fixed", "floor", "adaptive"),
    "verify.map_kind": ("gray", "rgb"),
    "verify.model": ("homography", "affine", "similarity"),
    "verify.rerank": ("inliers", "coarse", "margin"),
    "verify.contrast": ("none", "clahe"),
    "verify.polarity": ("normal", "both", "adaptive"),
    "confidence.model": ("gbm", "logreg", "tabpfn"),
    "confidence.calibration": ("isotonic", "sigmoid", "none"),
}


def _enum_providers() -> dict:
    """Value sets that live in code (so they cannot drift from it). Imported on demand."""
    out = {}
    try:
        from geoloc.coarse.stats import MODES
        out["coarse.query.stats"] = tuple(MODES)
    except ImportError:
        pass
    try:
        from geoloc.verify.matchers import MATCHERS
        out["verify.matcher"] = tuple(MATCHERS)
    except ImportError:
        pass
    return out


# Options that change speed or memory but, by design, not the answer: a run that uses only these is
# compared with its base run frame by frame (benchmarks/equivalence.py, --equiv).
SPEED_ONLY = (
    "coarse.search.backend",         # conv | fft: the same correlation
    "coarse.search.fp16",            # correlation precision
    "coarse.search.max_window_cells",  # tile size of the correlation (memory)
    "coarse.query.max_batch",        # rotations per encoder pass
    "features.engine",               # torch | trt: the online query encoder
    "features.fp16",                 # encoder precision
    "features.batch_size",           # tiles per GPU batch
)

# Keys whose tag in a variant name is the bare value (`fft`, `trt`), not `key=value`.
TAG_VALUE_ONLY = ("coarse.search.backend", "features.engine")

# Keys the code reads with a default but the default config does not list (adding them there would
# change every config hash and invalidate the caches): allowed by name, with the type of their value.
OPTIONAL = {"verify.lightglue.weights": str,      # minima | URL | path; absent = the stock RGB weights
            "coarse.query.coral_shrink": float,   # coarse.query.stats coral_frame (geoloc/coarse/qtransform.py)
            "coarse.query.transform_dir": str,    # fitted transforms: auto | folder (default outputs/query_transforms/<encoder>/<stats>)
            "verify.xoftr.coarse_thr": float,     # XoFTR coarse matching threshold (matcher default 0.3 from the MINIMA config; the clean baseline uses 0.1, chosen on the tile benchmark)
            "verify.xoftr": dict,                 # verify.matcher xoftr: {weights: path} (the fine-tuned checkpoint; docs/MATCHERS.md)
            "verify.frame_method": str,           # the fine stage's 8-bit frames: percentile | clahe (default null: the dataset's own; geoloc/eval/datasets.py fine_image_path)
            "coarse.query.ensemble": list,        # coarse.query.stats ensemble: the member modes (z-normalised score maps, averaged)
            "coarse.query.transform_fold": str,   # area (out-of-fold, benchmark) | all (deployment)
            "coarse.query.transform_name": str,   # folder name under outputs/query_transforms/<encoder>/ (default: the mode's own, the Thermal-UAV fit)
            # attitude / height / fine-position switches (geoloc/geometry/attitude.py geometry_settings): absent = the legacy behaviour
            "geometry.attitude_model": str,       # legacy (default) | official (R_b2n Rz(-90), docs/GEOMETRY.md)
            "geometry.height": str,               # takeoff (default: h_agl = alt) | dem_agl (alt + H_takeoff - H_ground)
            "geometry.dem_scope": str,            # with dem_agl: all (default: every camera height, retrieval and verify included) | pnp (DEM only in the PnP solves)
            "geometry.dem": str,                  # the DEM raster in the map CRS (default data/processed/dem/ideaforge_dem_utm.tif)
            "geometry.takeoff_height_m": float,   # H_takeoff when the frame has no alt_takeoff_pt_dem
            "camera.boresight_deg": list,         # [roll, pitch, yaw] mount offset in degrees, needs attitude_model official
            "fine.position": str,                 # anchor (default: the similarity at the nadir anchor) | pnp
            "fine.pnp": dict,                      # pnp priors / rejection rules (geoloc/verify/pnp.py DEFAULTS)
            "coarse.cfog": dict,                  # CFOG mode A rerank (geoloc/coarse/cfog_rerank.py): {enabled, k, gsd_div, alpha, ...}; absent = off
            "coarse.rerank": dict,                # the re-rank descriptor (geoloc/coarse/cfog_rerank.py): {descriptor, mind, input_scale, score, render_match}; absent = cfog
            "coarse.rerank.cfog_score": str,      # cos | zncc for CFOG alone (geoloc/coarse/cfog_rerank.py); absent = coarse.rerank.score
            "coarse.rerank.descriptor": str,      # cfog (default) | mind (geoloc/coarse/mind.py) | cfog+mind (z_dino + alpha_cfog z_cfog + alpha_mind z_mind)
            "coarse.rerank.mind": dict,           # MIND: {alpha (3.0), radius (1), sigma (1.0)}
            "coarse.rerank.input_scale": str,     # legacy (default: query gray 0-255, map 0-1) | unit (both 0-1; geoloc/coarse/cfog_rerank.py)
            "coarse.rerank.score": str,           # cos (default: masked mean cosine) | zncc (zero-mean normalised cross-correlation)
            "coarse.rerank.render_match": dict,     # {enabled (false), min_agl_m (0), max_offnadir_deg (75)}: both descriptors compare the photo with the map drawn in its view
            "coarse.high_alt_nms": dict,          # {above_m, radius_frac, k}: at AGL >= above_m a smaller NMS radius and k re-rank candidates; absent = off
            "verify.engine": str,                 # xoftr / minima_xoftr: torch (default) | trt (fp16 engines) | trt_fp32 (geoloc/accel/trt_xoftr.py)
            "verify.xoftr_trt": dict,             # TensorRT XoFTR: {profile: {hw, seq, m}, build_timeout_s}
            "verify.high_alt": dict,              # {above_m, <verify keys>}: at AGL >= above_m these replace the verify keys in verify_gsd (nano_t8k); absent = off
            "verify.very_high_alt": dict,         # the same, applied after high_alt (nano_t8k: {above_m: 2000, max_upsample: 0.7})
            "decide.gate2": dict,                 # {enabled: true}: nano_t8k's second gate from <models>/gate2.joblib (geoloc/serve/gate2.py); absent = off
            "decide.high_alt_min_conf": dict,     # {above_m, min_conf}: no answer at AGL >= above_m when p_pos < min_conf (nano_t8k); absent = off
            "decide.min_candidates_checked": int, # no answer when v_n_checked < n (nano_t8k: 1); absent = off
            "decide.require_verified": bool,      # no answer when no candidate verified (v_verified < 1; geoloc/serve/gate2.py checked_overrides); absent = off
            "decide.va_gate": dict,               # {enabled, file gate_v5.joblib / gate_v7.joblib, rescue {rule consensus, ...}, on_load_error fail | base_gate}: Venn-Abers V5 / V7 replaces the base gate / gate2 / high_alt_min_conf (geoloc/serve/va.py); absent = off
            "verify.recentre": dict,              # {max_shift_m, max_shift_frac, rule mean | keep_better}: one more match centred on the answer (geoloc/verify/precision.py); absent = off
            "verify.consensus": dict,             # {passes, offset_frac, scales, max_elapsed_s}: jittered re-verifications, median answer (geoloc/verify/precision.py); absent = off
            "verify.render_match": dict,            # {mode off | replace | fallback | best, min_agl_m, max_pad_px, gsd native | verify, ...}: the map drawn in the photo's view (geoloc/verify/render_match.py); absent = off
            "verify.scale_from_solve": dict,      # {enabled: true, max_dev 0.2}: recentre / consensus / their renders use the first PnP's height, not the metadata AGL (geoloc/verify/verify.py solved_scale_row); absent = off
            "verify.frame_f": dict,               # {enabled, sigma_f_frac 0.02, min_inliers 30, min_spread 0.15, max_dev 0.2}: the frame's own f from the chosen check, the check redone at it, the chain with it (geoloc/verify/verify.py); absent = off
            "verify.refiner": dict,               # {ckpt, max_agl_m 600, cap_sigma 3, selector inliers | none, device}: the pose refiner after the precision chain (geoloc/refine/stage.py); absent = off
            "features.preprocess": dict,          # map / query preprocessing for the encoder (geoloc/offline/preprocess.py); absent = none
            "map_prep.serve_overview_factors": list,  # internal overviews of the serve map, factors of verify.gsd_m (geoloc/preprocess/mosaic.py); absent = none
            "serve.camera_f_scale": float}        # every frame's cam_fx / cam_fy times this for the camera model (prepared frame + PnP; geoloc/serve/row.py); absent = 1

# Allowed values of the optional string keys.
OPTIONAL_ENUMS = {"geometry.attitude_model": ("legacy", "official"), "geometry.height": ("takeoff", "dem_agl"),
                  "geometry.dem_scope": ("all", "pnp"),
                  "fine.position": ("anchor", "pnp"), "verify.engine": ("torch", "trt", "trt_fp32"),
                  "coarse.rerank.descriptor": ("cfog", "mind", "cfog+mind"),
                  "coarse.rerank.input_scale": ("legacy", "unit"), "coarse.rerank.score": ("cos", "zncc")}

# Mappings whose keys are free-form (not listed in the default config): a new key is allowed there.
FREE_FORM = ("benchmark.sets", "benchmark.set_aliases", "alignment.blur_sigma_px")


class OverrideError(ValueError):
    """A bad `-c` argument: the message says what is wrong and what would be valid."""


def parse_value(text: str):
    """The YAML value of `text`, with numbers like 1e-3 read as numbers."""
    try:
        v = yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise OverrideError(f"cannot read the value {text!r}: {e}") from None
    if isinstance(v, str):
        try:
            return float(v) if re.fullmatch(r"[+-]?\d+(\.\d*)?[eE][+-]?\d+", v) else v
        except ValueError:
            return v
    return v


def parse_spec(spec: str) -> tuple[str, object]:
    """`a.b.c=value` -> ("a.b.c", value). The value may be empty (null)."""
    if "=" not in spec:
        raise OverrideError(f"-c needs key=value, got {spec!r}")
    key, _, text = spec.partition("=")
    key = key.strip()
    parts = key.split(".")
    if not key or not all(KEY_RE.match(p) for p in parts):
        raise OverrideError(f"{key!r} is not a dotted config key (letters, digits and _ separated by dots)")
    return key, parse_value(text) if text.strip() else None


def key_paths(cfg: dict, prefix: str = "") -> list[str]:
    """Every dotted path of a nested mapping, branches and leaves."""
    out = []
    for k, v in cfg.items():
        p = f"{prefix}.{k}" if prefix else str(k)
        out.append(p)
        if isinstance(v, dict):
            out += key_paths(v, p)
    return out


def _unknown(cfg: dict, key: str, parent: str, node: dict) -> OverrideError:
    leaf = key.rsplit(".", 1)[-1]
    near = difflib.get_close_matches(key, key_paths(cfg) + list(OPTIONAL), n=3, cutoff=0.6)
    sibling = difflib.get_close_matches(f"{parent}.{leaf}" if parent else leaf,
                                        [f"{parent}.{k}" if parent else str(k) for k in node]
                                        + [k for k in OPTIONAL if k.rsplit(".", 1)[0] == parent], n=3, cutoff=0.5)
    best = list(dict.fromkeys(sibling + near))[:3]
    msg = f"unknown config key {key!r}"
    if best:
        msg += f"; closest valid keys: {', '.join(best)}"
    if parent and isinstance(node, dict):
        keys = ", ".join(map(str, node))
        msg += f". Keys under {parent!r}: {keys}" if len(keys) < 300 else f". {len(node)} keys under {parent!r}"
    return OverrideError(msg)


def _child(node: dict, part: str):
    """The key of `node` that `part` names (YAML mappings may use int keys, e.g. a level in m), or None."""
    if part in node:
        return part
    if part.lstrip("-").isdigit() and int(part) in node:
        return int(part)
    return None


def _type_ok(old, new) -> bool:
    if old is None or new is None:
        return True
    if isinstance(old, bool) or isinstance(new, bool):
        return isinstance(old, bool) and isinstance(new, bool)
    if isinstance(old, (int, float)):
        return isinstance(new, (int, float))
    if isinstance(old, str):
        return isinstance(new, str)
    if isinstance(old, list):
        return isinstance(new, list)
    if isinstance(old, dict):
        return isinstance(new, dict)
    return True


def _type_name(v) -> str:
    return "null" if v is None else type(v).__name__


def _check_enum(key: str, value, providers: dict) -> None:
    allowed = ENUMS.get(key) or providers.get(key)
    if allowed is None or value is None:
        return
    items = value if isinstance(value, list) else [value]
    bad = [x for x in items if x not in allowed]
    if bad:
        raise OverrideError(f"{key}: {bad[0]!r} is not valid; use one of {' | '.join(map(str, allowed))}")


def _set(cfg: dict, root: dict, key: str, value, providers: dict, applied: list) -> None:
    parts = key.split(".")
    node, parent = cfg, ""
    for i, part in enumerate(parts):
        last = i == len(parts) - 1
        if not isinstance(node, dict):
            raise OverrideError(f"{parent!r} is a value, not a section, so {key!r} does not exist")
        k = _child(node, part)
        if k is None and not last and key in OPTIONAL:           # an optional key may open a section the default config lacks
            node[part] = {}
            k = part
        if k is None:
            if last and key in OPTIONAL:
                if value is not None and not isinstance(value, OPTIONAL[key]):
                    raise OverrideError(f"{key}: expected {OPTIONAL[key].__name__}, got {_type_name(value)} {value!r}")
                if key in OPTIONAL_ENUMS and value is not None and value not in OPTIONAL_ENUMS[key]:
                    raise OverrideError(f"{key}: {value!r} is not valid; use one of {' | '.join(OPTIONAL_ENUMS[key])}")
                node[part] = value
                applied.append((key, value))
                return
            if last and parent in FREE_FORM:
                node[part] = value
                applied.append((key, value))
                return
            raise _unknown(root, key, parent, node)
        if last:
            old = node[k]
            if not _type_ok(old, value):
                raise OverrideError(f"{key}: expected {_type_name(old)} like the current value {old!r}, "
                                    f"got {_type_name(value)} {value!r}")
            if isinstance(old, dict) and isinstance(value, dict):   # a section: set its keys one by one
                for sk, sv in value.items():
                    _set(cfg, root, f"{key}.{sk}", sv, providers, applied)
                return
            _check_enum(key, value, providers)
            node[k] = copy.deepcopy(value)
            applied.append((key, value))
            return
        node, parent = node[k], f"{parent}.{part}" if parent else part


def apply_overrides(cfg: dict, specs) -> tuple[dict, list]:
    """(new config, [(key, value)] in the order given). Raises OverrideError on the first bad spec."""
    out, applied, providers = copy.deepcopy(cfg), [], _enum_providers()
    for spec in specs or []:
        key, value = parse_spec(spec)
        _set(out, out, key, value, providers, applied)
    return out, applied


def apply_changes(cfg: dict, changes: dict | None) -> tuple[dict, list]:
    """apply_overrides for values that are already parsed: {dotted key: value} (an experiment's `changes:`, bench/experiment.py).
    The same checks: the key must exist, the value must have its type, an enum key must use one of its values."""
    out, applied, providers = copy.deepcopy(cfg), [], _enum_providers()
    for key, value in (changes or {}).items():
        key = str(key).strip()
        if not key or not all(KEY_RE.match(p) for p in key.split(".")):
            raise OverrideError(f"{key!r} is not a dotted config key (letters, digits and _ separated by dots)")
        _set(out, out, key, value, providers, applied)
    return out, applied


def speed_only(applied) -> bool:
    """True when there is at least one override and every one is a SPEED_ONLY key."""
    return bool(applied) and all(k in SPEED_ONLY for k, _ in applied)


def _tag(key: str, value) -> str:
    leaf = key.rsplit(".", 1)[-1]
    if key in TAG_VALUE_ONLY:
        s = str(value)
    elif isinstance(value, bool):
        s = leaf if value else f"no_{leaf}"
    elif isinstance(value, list):
        s = f"{leaf}=" + "-".join(map(str, value))
    else:
        s = f"{leaf}={value}"
    return re.sub(r"[^A-Za-z0-9_.=-]+", "-", s).strip("-")


def override_tag(applied) -> str:
    """`fft+trt` from [("coarse.search.backend", "fft"), ("features.engine", "trt")]."""
    return "+".join(_tag(k, v) for k, v in applied) or "rerun"


def variant_name(base: str, applied) -> str:
    """`EXP-026+fft+trt`: the base experiment and what was changed on top of it."""
    return f"{base}+{override_tag(applied)}"


def format_overrides(applied) -> str:
    """`coarse.search.backend=fft; features.engine=trt` (the results row's `overrides` cell)."""
    return "; ".join(f"{k}={yaml.safe_dump(v, default_flow_style=True).strip().removesuffix('...').strip()}"
                     for k, v in applied)
