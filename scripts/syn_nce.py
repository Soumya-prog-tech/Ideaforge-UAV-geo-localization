"""Competition rehearsal for the coarse stage: nce_place_384 refitted on SYNTHETIC thermal frames cut from the reference map.

    export PYTHONPATH=.:scripts
    python scripts/syn_nce.py meta                  # the synthetic frames as a benchmark dataset (ideaforge_syn): meta + priors inputs
    python scripts/syn_nce.py data                  # Step 1 report: format, pose distributions, leakage (positions only), examples
    ... (further subcommands are added by geoloc/eval/syn_nce.py: sanity, realism, cache, fit, evalsyn, report)

Synthetic data: data/synthetic/reference_gen1 (see geoloc/eval/syn_nce.py for what is known about it and how its frames join the real query path).
Real ideaforge_test frames are never read here: their POSITIONS (lat, lon columns only) are used once, for the leakage check.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path("data/synthetic/reference_gen1")
OUT = Path("outputs/diagnostics/syn_nce")
META = Path("data/processed/ideaforge_syn_meta.parquet")
ALT_RANGE = (100.0, 351.0)           # the real dev frames' altitude range (metadata only): the V6 rule's two levels (8, 16 m) cover it
BLOCK_M, VAL_FRACTION = 250.0, 0.2
EPSG = 32643


def block_ids(x, y) -> np.ndarray:
    return np.array([f"syn_{int(a // BLOCK_M)}_{int(b // BLOCK_M)}" for a, b in zip(x, y)])


def is_val_block(block: str, seed: int = 3) -> bool:
    """Spatial split by a stable hash of the 250 m block id: ~20 % of the blocks are SYN-VAL. The seed (3) was chosen among 0-7 by the block share alone (0.201), no image or result seen."""
    import hashlib
    return int(hashlib.sha256(f"{seed}:{block}".encode()).hexdigest(), 16) % 1000 < VAL_FRACTION * 1000


SRC = ROOT / "data"                                   # the HF webdataset shards, extracted: <split>/<key>.png + <key>.json (the organiser's metadata columns)
D1 = Path("data/synthetic/ref_gen_d1")                # the synthetic frames laid out like data/d1: images/metadata.csv + the raw frames
CFG = Path("configs/datasets/ideaforge_syn.yaml")
MCOLS = ["filename", "lat_sc", "lon_sc", "lat_gtruth", "lon_gtruth", "alt", "alt_takeoff_pt_dem", "yaw", "pitch", "roll", "cam_fx", "cam_fy",
         "cam_cx", "cam_cy", "cam_k1", "cam_k2", "cam_k3", "cam_p1", "cam_p2"]


def read_labels() -> pd.DataFrame:
    """The labels of all synthetic samples (one JSON per frame) in the organiser's metadata layout, plus the HF split they came in (not used)."""
    rows = []
    for sp in ("train", "validation", "test"):
        for f in sorted((SRC / sp).glob("*.json")):
            d = json.loads(f.read_text())
            rows.append({**d, "filename": d["key"] + ".png", "hf_split": sp, "src": str((SRC / sp / (d["key"] + ".png")).resolve())})
    return pd.DataFrame(rows)


def assemble(lab: pd.DataFrame) -> pd.DataFrame:
    """Frames with altitude in ALT_RANGE (the real dev frames' range), laid out as <D1>/images/{metadata.csv, <name>.png (symlinks)} so that the REAL ideaforge
    loader (geoloc.io.ideaforge: read_metadata, prepare_images, build_meta) runs on them unchanged."""
    sel = lab[(lab.alt >= ALT_RANGE[0]) & (lab.alt <= ALT_RANGE[1])].sort_values("filename").reset_index(drop=True)
    img = D1 / "images"
    img.mkdir(parents=True, exist_ok=True)
    for r in sel.itertuples():
        link = img / r.filename
        if not link.exists():
            link.symlink_to(r.src)
    sel[MCOLS].to_csv(img / "metadata.csv", index=False)
    return sel


def cmd_meta(a) -> int:
    import yaml
    from geoloc.io import ideaforge as I
    ds = yaml.safe_load(open(CFG))
    cam = yaml.safe_load(open(ds["paths"]["cameras"]))["cameras"][ds["camera_id"]]
    lab = read_labels()
    sel = assemble(lab)
    prep = Path(ds["paths"]["prepared"])
    prep.mkdir(parents=True, exist_ok=True)
    sat = prep / "sat_rgb8.tif"
    if not sat.exists():
        sat.symlink_to((Path("data/processed/ideaforge") / "sat_rgb8.tif").resolve())
    n = I.prepare_images(ds, cam)
    meta, _ = I.build_meta(ds, cam)
    blk = meta.sub_flight.to_numpy()
    meta["split"] = np.where([is_val_block(b) for b in blk], "dev", "train")
    meta["orig_split"] = meta.split
    meta["area"] = "ideaforge_syn"
    META.parent.mkdir(parents=True, exist_ok=True)
    meta.to_parquet(META)
    (OUT).mkdir(parents=True, exist_ok=True)
    meta.merge(sel[["filename", "hf_split"]], on="filename")[["filename", "split", "hf_split"]].to_csv(OUT / "split_table.csv", index=False)
    v = meta[meta.split == "dev"]
    print(f"{n} frames prepared; {META}: {len(meta)} frames (labels: {len(lab)} total, altitude {ALT_RANGE[0]:.0f}-{ALT_RANGE[1]:.0f} m kept); "
          f"SYN-VAL {len(v)} ({v.sub_flight.nunique()} blocks), SYN-TRAIN {int((meta.split == 'train').sum())} ({meta[meta.split == 'train'].sub_flight.nunique()} blocks)")
    return 0


CACHE = Path("outputs/syn_nce/cache")
N_TRAIN, N_VAL = 1000, 400                         # cached frames: the fits use at most 800 steps (one frame per step); SYN-VAL: every k-th frame


def select_frames(meta: pd.DataFrame) -> pd.DataFrame:
    """The frames to cache: N_TRAIN random SYN-TRAIN frames (seed 0) and ~N_VAL SYN-VAL frames (every k-th by file name). Synthetic metadata only."""
    tr = meta[meta.split == "train"].sample(N_TRAIN, random_state=0)
    va = meta[meta.split == "dev"].sort_values("filename")
    va = va.iloc[::max(1, len(va) // N_VAL)]
    return pd.concat([tr, va]).reset_index(drop=True)


def cmd_cache(a) -> int:
    from geoloc.eval import syn_nce as S
    meta = pd.read_parquet(META)
    rows = select_frames(meta)
    env = S.SynEnv()
    S.build_cache(rows, CACHE, env, budget_s=a.budget_min * 60)
    return 0


GRID = Path("outputs/syn_nce/grid")
LAMBDAS, STEPS, TAU = (1e-4, 1e-3, 1e-2), (200, 400, 800), 0.01
TU_W = Path("outputs/query_transforms/dinov2/nce_place_384/all.npz")


def cmd_fit(a) -> int:
    """S1 (identity start/penalty) and S2 (Thermal-UAV W start/penalty): one run per (variant, lambda) of 800 steps with checkpoints at 200 / 400 / 800."""
    import time
    from geoloc.coarse import qtransform as qt
    from geoloc.eval import syn_nce as S
    env, raw = S.SynEnv(), S.SynRaw(CACHE)
    idx = raw.index
    train = np.flatnonzero(((idx.split == "train") & idx.gt_allowed).to_numpy())
    W_tu, b_tu, _ = qt.load_affine(TU_W)
    starts = {"S1": (np.eye(S.D_TOK), np.zeros(S.D_TOK)), "S2": (W_tu, b_tu)}
    GRID.mkdir(parents=True, exist_ok=True)
    steps = tuple(a.steps) if a.steps else STEPS
    for v in a.variants:
        for lam in (a.lambdas or LAMBDAS):
            tag = f"{v}_l{lam:g}"
            if all((GRID / f"{tag}_s{s}.npz").exists() for s in steps) and not a.force:
                print(f"{tag}: done"); continue
            t0 = time.time()
            res = S.fit_to(env, raw, train, *starts[v], TAU, lam, steps, seed=0)
            for st, (W, b) in res["checkpoints"].items():
                qt.save_affine(GRID / f"{tag}_s{st}.npz", W, b, {"variant": v, "lambda": lam, "steps": st, "tau": TAU, "held_out": None})
            (GRID / f"{tag}.json").write_text(json.dumps({"curve": res["curve"], "fit_s": time.time() - t0, "n_train_frames": len(train)}))
            print(f"{tag}: {len(steps)} checkpoints, last train CE {res['curve'][-1][1]:.4f}, {time.time() - t0:.0f} s")
    return 0


def cmd_data(a) -> int:
    """Step 1 report: structure, formats, pose distributions against the real dev frames, leakage (POSITIONS ONLY for the held-out frames), 12 examples."""
    import cv2
    from scipy.spatial import cKDTree
    from geoloc.geometry.crs import latlon_to_utm
    OUT.mkdir(parents=True, exist_ok=True)
    lab = read_labels()
    lab["e"], lab["n"], _ = latlon_to_utm(lab.lat_gtruth.to_numpy(), lab.lon_gtruth.to_numpy(), epsg=EPSG)
    real = pd.read_parquet("data/processed/ideaforge_meta.parquet", columns=["split", "lat", "lon", "agl", "yaw_dji", "pitch_dji", "roll_dji", "filename"])
    dev = real[real.split == "dev"].reset_index(drop=True)
    pos_test = real.loc[real.split == "test", ["lat", "lon"]]                      # held-out: positions only, nothing else is kept
    de, dn, _ = latlon_to_utm(dev.lat.to_numpy(), dev.lon.to_numpy(), epsg=EPSG)
    te, tn, _ = latlon_to_utm(pos_test.lat.to_numpy(), pos_test.lon.to_numpy(), epsg=EPSG)
    S = np.c_[lab.e, lab.n]
    dd, di = cKDTree(np.c_[de, dn]).query(S)
    dt = cKDTree(np.c_[te, tn]).query(S)[0]
    rng = np.random.default_rng(0)
    R = rng.uniform(S.min(0), S.max(0), (20000, 2))
    rd, rt = cKDTree(np.c_[de, dn]).query(R)[0], cKDTree(np.c_[te, tn]).query(R)[0]
    wrap = lambda x: (np.asarray(x) + 180) % 360 - 180
    pit, rol = wrap(lab.pitch.to_numpy()), wrap(lab.roll.to_numpy())
    dpit, drol = wrap(dev.pitch_dji.to_numpy()), wrap(dev.roll_dji.to_numpy())
    tree = cKDTree(np.c_[dpit, drol])
    pr_d = tree.query(np.c_[pit, rol])[0]
    near = dd <= 25
    q = lambda x: [float(v) for v in np.percentile(x, [5, 25, 50, 75, 95])]
    keep = lab.alt.between(*ALT_RANGE)
    out = {"n_labels": len(lab), "hf_split": lab.hf_split.value_counts().to_dict(), "kept_100_351m": int(keep.sum()),
           "image": {"dtype": "uint16", "shape": [256, 320], "distorted": True, "camera": "real (fx 200.27, k1 -0.257)", "condition": lab.condition.value_counts().to_dict()},
           "pose": {"alt_syn_all": q(lab.alt), "alt_syn_kept": q(lab.alt[keep]), "alt_real_dev": q(dev.agl),
                    "pitch_syn": q(pit[keep]), "pitch_real_dev": q(dpit), "roll_syn": q(rol[keep]), "roll_real_dev": q(drol),
                    "yaw_syn_hist36": np.histogram(lab.yaw[keep], bins=np.linspace(0, 360, 10))[0].tolist(), "yaw_real_dev_hist36": np.histogram(dev.yaw_dji % 360, bins=np.linspace(0, 360, 10))[0].tolist()},
           "leakage": {"to_dev": {"within25": float((dd <= 25).mean()), "within100": float((dd <= 100).mean()), "uniform_chance_within100": float((rd <= 100).mean()), "min_m": float(dd.min())},
                       "to_test_positions_only": {"within25": float((dt <= 25).mean()), "within100": float((dt <= 100).mean()), "uniform_chance_within100": float((rt <= 100).mean()), "min_m": float(dt.min())},
                       "syn_within25_of_dev": int(near.sum()),
                       "same_alt_1m_and_yaw_1deg_as_nearest_dev": int(((np.abs(lab.alt[near].to_numpy() - dev.agl.to_numpy()[di[near]]) < 1) & (np.abs(wrap(lab.yaw[near].to_numpy() - dev.yaw_dji.to_numpy()[di[near]])) < 1)).sum()),
                       "pitch_roll_within_0.01deg_of_a_dev_frame": float((pr_d < 0.01).mean()), "pitch_roll_median_distance_to_nearest_dev_deg": float(np.median(pr_d))}}
    (OUT / "data_report.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    # 12 examples: synthetic | real dev frame of similar altitude | map crop at the synthetic footprint (dev frames only)
    meta = pd.read_parquet(META)
    sm = meta.sample(12, random_state=1).sort_values("agl")
    import rasterio
    ex = OUT / "examples"
    ex.mkdir(exist_ok=True)
    devm = pd.read_parquet("data/processed/ideaforge_meta.parquet", filters=[("split", "==", "dev")])
    with rasterio.open("data/processed/ideaforge/sat_rgb8.tif") as src:
        for k, r in enumerate(sm.itertuples()):
            syn = cv2.imread(f"data/processed/ideaforge_syn/{r.path}", cv2.IMREAD_GRAYSCALE)
            rd_ = devm.iloc[(devm.agl - r.agl).abs().argmin()]
            rl = cv2.imread(f"data/processed/ideaforge/{rd_.path}", cv2.IMREAD_GRAYSCALE)
            e, n, _ = latlon_to_utm(r.lat, r.lon, epsg=EPSG)
            half = 0.5 * r.agl * 320 / 200.24 * 1.2
            win = rasterio.windows.from_bounds(e - half, n - half, e + half, n + half, src.transform)
            mp = src.read(window=win, boundless=True, fill_value=0)
            mp = cv2.resize(np.moveaxis(mp, 0, -1), (256, 256), interpolation=cv2.INTER_AREA)
            tile = lambda g: cv2.resize(g, (320, 256))
            canvas = np.concatenate([np.stack([tile(syn)] * 3, -1), np.stack([tile(rl)] * 3, -1), cv2.resize(mp, (320, 256))], axis=1)
            cv2.putText(canvas, f"synthetic {r.agl:.0f} m", (4, 14), 0, 0.45, (255, 255, 0), 1)
            cv2.putText(canvas, f"real dev {rd_.agl:.0f} m", (324, 14), 0, 0.45, (255, 255, 0), 1)
            cv2.putText(canvas, "map (north up)", (644, 14), 0, 0.45, (255, 255, 0), 1)
            cv2.imwrite(str(ex / f"example_{k:02d}_{r.agl:.0f}m.png"), canvas[:, :, ::-1][:, :, ::-1])
    print("examples ->", ex)
    return 0


TRANSFORMS = Path("outputs/query_transforms/dinov2")
RULE = {"min_r1_gain_points": 2.0, "top10_may_not_drop": True}      # fixed before any real-dev result: accept a synthetic W only if SYN-VAL R@1 (8 sigma) improves over the Thermal-UAV W by >= 2 points and top-10 does not drop


def rule_accepts(best_r1: float, best_r10: float, tu_r1: float, tu_r10: float) -> bool:
    """The fixed accept rule (percent values): R@1 (8 sigma) gain over the Thermal-UAV W >= 2 points AND top-10 not lower."""
    return bool(best_r1 - tu_r1 >= RULE["min_r1_gain_points"] and best_r10 >= tu_r10 - 1e-9)


def git_hash() -> str:
    import subprocess
    return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def cmd_evalsyn(a) -> int:
    """SYN-VAL numbers of every fitted setting + the Thermal-UAV W + the identity (M1); picks (lambda, steps) per variant on SYN-VAL R@1 (ties: SYN-VAL loss),
    applies the accept / reject rule, and saves the selected W of S1 and S2 (always saved; the rule says which one the real-dev stage should use)."""
    from geoloc.coarse import qtransform as qt
    from geoloc.eval import syn_nce as S
    env, raw = S.SynEnv(), S.SynRaw(CACHE)
    idx = raw.index
    val = np.flatnonzero(((idx.split == "dev") & idx.gt_allowed).to_numpy())
    train = np.flatnonzero(((idx.split == "train") & idx.gt_allowed).to_numpy())[:200]
    if a.limit:
        val, train = val[:a.limit], train[:a.limit]
    W_tu, b_tu, _ = qt.load_affine(TU_W)
    variants = {"identity_m1": (None, None, None), "TU": (W_tu, b_tu, None), "TU+coral": (W_tu, b_tu, 0.1)}
    files = {}
    for f in sorted(GRID.glob("S[12]_l*_s*.npz")):
        W, b, meta = qt.load_affine(f)
        variants[f.stem] = (W, b, None)
        files[f.stem] = (meta["variant"], float(meta["lambda"]), int(meta["steps"]))
    rows = S.evaluate(env, raw, variants, val)
    res = []
    for name, (W, b, _) in variants.items():
        d = rows[rows.variant == name]
        rec = {"setting": name, "r1_8s": 100 * d.r1_8s.mean(), "r10_8s": 100 * d.r10_8s.mean(), "z": d.z.median(), "margin_pos": 100 * (d.margin > 0).mean(),
               "heat_std": d.heat_std.median(), "eff_dim": d.eff_dim.median(), "n": len(d)}
        if W is not None:
            rec["val_loss"] = S.val_loss(env, raw, val, W, b, TAU)
            rec["train_loss"] = S.val_loss(env, raw, train, W, b, TAU)
        if name in files:
            rec["variant"], rec["lambda"], rec["steps"] = files[name]
        res.append(rec)
    df = pd.DataFrame(res)
    rows.to_parquet(OUT / "syn_val_rows.parquet")
    tu = df[df.setting == "TU"].iloc[0]
    out = {"rule": RULE, "tu": tu.to_dict(), "variants": {}}
    for v in ("S1", "S2"):
        c = df[df.get("variant") == v]
        if c.empty:
            continue
        best = c.sort_values(["r1_8s", "val_loss"], ascending=[False, True]).iloc[0]
        gain = best.r1_8s - tu.r1_8s
        accept = rule_accepts(best.r1_8s, best.r10_8s, tu.r1_8s, tu.r10_8s)
        d = TRANSFORMS / f"nce_place_384_syn_ref_{v}"
        d.mkdir(parents=True, exist_ok=True)
        W, b, _ = qt.load_affine(GRID / f"{best.setting}.npz")
        qt.save_affine(d / "all.npz", W, b, {"variant": f"nce_place_384_syn_ref_{v}", "held_out": None, "lambda": float(best["lambda"]), "steps": int(best.steps), "tau": TAU})
        (d / "params_all.json").write_text(json.dumps({"setting": best.setting, "lambda": float(best["lambda"]), "steps": int(best.steps), "tau": TAU, "seed": 0,
                                                       "git": git_hash(), "data": {"cache": str(CACHE), "train_frames": int(len(np.flatnonzero(((idx.split == 'train') & idx.gt_allowed).to_numpy()))),
                                                                                  "val_frames": int(len(val)), "cache_index_sha": __import__("hashlib").sha256(open(CACHE / "index.parquet", "rb").read()).hexdigest()[:16]},
                                                       "syn_val": best.to_dict(), "tu_syn_val": tu.to_dict(), "accept": accept}, indent=1, default=float))
        out["variants"][v] = {"best": best.to_dict(), "r1_gain_points": float(gain), "top10_delta": float(best.r10_8s - tu.r10_8s), "accept": accept,
                              "decision": f"{v}: use the {'synthetic' if accept else 'Thermal-UAV'} W"}
        print(out["variants"][v]["decision"], f"(SYN-VAL R@1 {best.r1_8s:.2f} vs TU {tu.r1_8s:.2f}, top-10 {best.r10_8s:.2f} vs {tu.r10_8s:.2f}; {best.setting})")
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "syn_val_settings.csv", index=False)
    (OUT / "rule.json").write_text(json.dumps(out, indent=1, default=float))
    print(df.round(3).to_string())
    return 0


REAL_CACHE = Path("outputs/syn_nce/cache_real_dev")


def cmd_realism(a) -> int:
    """T0-style comparison synthetic (SYN-VAL, cached) vs REAL ideaforge_dev frames at the GT rotation, per altitude tier, identical code on both: query shared share,
    effective dimension, heat_std, truth score and truth z under V6 (no transform: identity + M1) and under Q4 (Thermal-UAV W + coral 0.1). Builds the real-dev token
    cache (377 dev frames, ~40 s) first. Real ideaforge_test frames are never touched."""
    from geoloc.coarse import qtransform as qt
    from geoloc.eval import syn_nce as S
    env = S.SynEnv()
    if not (REAL_CACHE / "index.parquet").exists():
        real = pd.read_parquet("data/processed/ideaforge_meta.parquet", filters=[("split", "==", "dev")])
        S.build_cache(real, REAL_CACHE, env, prepared="data/processed/ideaforge")
    W, b, _ = qt.load_affine(TU_W)
    variants = {"V6 (no transform)": (None, None, None), "Q4": (W, b, 0.1)}
    tiers = [("100-130 m", 100, 130), ("130-260 m", 130, 260), ("260-351 m", 260, 351.5)]
    res = {}
    for label, root, sel in (("synthetic SYN-VAL", CACHE, lambda i: (i.split == "dev")), ("real ideaforge_dev", REAL_CACHE, lambda i: i.gt_allowed | True)):
        f = OUT / f"realism_{'syn' if 'syn' in label else 'real'}.parquet"
        if f.exists() and not a.force:
            res[label] = pd.read_parquet(f)
            continue
        raw = S.SynRaw(root)
        idx = raw.index
        frames = np.flatnonzero((sel(idx) & idx.gt_allowed).to_numpy())
        rows = S.evaluate(env, raw, variants, frames)
        rows.to_parquet(f)
        res[label] = rows
    out = {}
    lines = ["| tier | set | frames | variant | shared share | eff dim | heat_std | truth score | truth z | margin>0 | R@1 8s |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for tn, lo, hi in tiers:
        for label, rows in res.items():
            for vname in variants:
                d = rows[(rows.variant == vname) & (rows.agl >= lo) & (rows.agl < hi)]
                rec = {"frames": len(d), "shared": d.shared.median(), "eff_dim": d.eff_dim.median(), "heat_std": d.heat_std.median(), "truth": d.truth.median(), "z": d.z.median(),
                       "margin_pos": float((d.margin > 0).mean()), "r1_8s": float(d.r1_8s.mean())}
                out[f"{tn}|{label}|{vname}"] = rec
                lines.append(f"| {tn} | {label} | {rec['frames']} | {vname} | {rec['shared']:.3f} | {rec['eff_dim']:.1f} | {rec['heat_std']:.4f} | {rec['truth']:.3f} | {rec['z']:.2f} | {100 * rec['margin_pos']:.0f} % | {100 * rec['r1_8s']:.0f} % |")
    (OUT / "realism.json").write_text(json.dumps(out, indent=1))
    (OUT / "realism.md").write_text("\n".join(lines))
    print("\n".join(lines))
    return 0


RUNS = {"Q4": "syn_Q4_rerun", "S1": "syn_S1", "S1+coral": "syn_S1_coral", "S2": "syn_S2", "S2+coral": "syn_S2_coral", "rule+coral": "syn_rule_coral"}
EXPECT_Q4 = {"r1_8s": 88.33, "top10_8s": 97.08, "rank10": 93.10, "z": 6.24}        # EXP-060+Q4_v6_nce384_then_coral_s0.1 (the bar)
TIERS = [("100-130 m", 100.0, 130.0), ("130-260 m", 130.0, 260.0), ("260-351 m", 260.0, 351.5)]


def run_frame(name: str) -> pd.DataFrame:
    p = pd.read_parquet(Path("outputs/benchmark") / name / "ideaforge_dev/per_image.parquet").sort_values("name").reset_index(drop=True)
    return pd.DataFrame({"name": p.name, "sub_flight": p.sub_flight, "region_group": p.region_group, "agl": p.agl,
                         "r1": (p.coarse_err_sigma <= 8).to_numpy(float), "top10": (p.top10_err_sigma <= 8).to_numpy(float),
                         "rank10": (p.gt_peak_rank <= 10).to_numpy(float), "z": p.gt_truth_z, "heat_std": p.heat_std,
                         "t_encode": p.t_encode, "t_correlate": p.t_correlate})


def cluster_ci(a: np.ndarray, b: np.ndarray, cl: np.ndarray, n_boot=2000, seed=0):
    """paired mean difference b - a (frames aligned), whole clusters resampled; (delta, lo, hi)."""
    labels = pd.unique(cl)
    idx = {k: np.flatnonzero(cl == k) for k in labels}
    rng = np.random.default_rng(seed)
    boots = np.array([np.mean(((b - a)[np.concatenate([idx[labels[j]] for j in rng.choice(len(labels), len(labels))])])) for _ in range(n_boot)])
    return float((b - a).mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def cmd_compare(a) -> int:
    """Step 4 table from the finished coarse benchmark runs (names in RUNS; `python scripts/syn_nce.py commands` prints them) + the T1-harness columns."""
    have = {k: v for k, v in RUNS.items() if (Path("outputs/benchmark") / v / "ideaforge_dev/per_image.parquet").exists()}
    if "Q4" not in have:
        print("the Q4 rerun is missing"); return 1
    fr = {k: run_frame(v) for k, v in have.items()}
    q4 = fr["Q4"]
    got = {"r1_8s": 100 * q4.r1.mean(), "top10_8s": 100 * q4.top10.mean(), "rank10": 100 * q4.rank10.mean(), "z": float(q4.z.median())}
    repro = {k: (round(got[k], 2), EXPECT_Q4[k], abs(got[k] - EXPECT_Q4[k]) < 0.006 + (0.0 if k != "z" else 0.006)) for k in EXPECT_Q4}
    out = {"q4_reproduces": repro, "runs": {}}
    lines = [f"Q4 rerun vs the bar: {repro}", "", "| run | R@1 8s | top-10 8s | rank<=10 | truth z | heat_std | encode s | correlate s | dR@1 vs Q4 [CI by sub_flight] | dtop10 [CI] | gained / lost R@1 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, d in fr.items():
        rec = {"r1_8s": 100 * d.r1.mean(), "top10_8s": 100 * d.top10.mean(), "rank10": 100 * d.rank10.mean(), "z": float(d.z.median()), "heat_std": float(d.heat_std.median()),
               "t_encode": float(d.t_encode.median()), "t_correlate": float(d.t_correlate.median()), "tiers": {}}
        for tn, lo, hi in TIERS:
            m = ((d.agl >= lo) & (d.agl < hi)).to_numpy()
            rec["tiers"][tn] = {"n": int(m.sum()), "r1": 100 * d.r1[m].mean(), "top10": 100 * d.top10[m].mean(), "z": float(d.z[m].median())}
        cell = ""
        if k != "Q4":
            for key in ("r1", "top10", "rank10"):
                rec[f"d_{key}"] = {"sub_flight": cluster_ci(q4[key].to_numpy(), d[key].to_numpy(), d.sub_flight.to_numpy()),
                                   "region_group": cluster_ci(q4[key].to_numpy(), d[key].to_numpy(), d.region_group.to_numpy())}
            g, l = int(((d.r1 == 1) & (q4.r1 == 0)).sum()), int(((d.r1 == 0) & (q4.r1 == 1)).sum())
            rec["gained_lost_r1"] = [g, l]
            r, t = rec["d_r1"]["sub_flight"], rec["d_top10"]["sub_flight"]
            cell = f"{100 * r[0]:+.2f} [{100 * r[1]:+.2f}, {100 * r[2]:+.2f}] | {100 * t[0]:+.2f} [{100 * t[1]:+.2f}, {100 * t[2]:+.2f}] | +{g} / -{l}"
        out["runs"][k] = rec
        lines.append(f"| {k} | {rec['r1_8s']:.2f} | {rec['top10_8s']:.2f} | {rec['rank10']:.2f} | {rec['z']:.2f} | {rec['heat_std']:.4f} | {rec['t_encode']:.3f} | {rec['t_correlate']:.3f} | {cell or '-'} |" if cell else
                     f"| {k} | {rec['r1_8s']:.2f} | {rec['top10_8s']:.2f} | {rec['rank10']:.2f} | {rec['z']:.2f} | {rec['heat_std']:.4f} | {rec['t_encode']:.3f} | {rec['t_correlate']:.3f} | - | - | - |")
    lines += ["", "Per tier (R@1 8s / top-10 8s / truth z):", "", "| run | " + " | ".join(t[0] for t in TIERS) + " |", "|---|---|---|---|"]
    for k, rec in out["runs"].items():
        lines.append(f"| {k} | " + " | ".join(f"{rec['tiers'][t[0]]['r1']:.1f} / {rec['tiers'][t[0]]['top10']:.1f} / {rec['tiers'][t[0]]['z']:.2f} (n {rec['tiers'][t[0]]['n']})" for t in TIERS) + " |")
    (OUT / "compare.json").write_text(json.dumps(out, indent=1, default=float))
    (OUT / "compare.md").write_text("\n".join(lines))
    print("\n".join(lines))
    return 0


def cmd_commands(a) -> int:
    base = ("PYTHONPATH=.:scripts .venv/bin/python scripts/benchmark.py --from EXP-060 --dataset ideaforge --set ideaforge_dev --stages coarse --modules core,coarse,verify,confidence,breakdowns,latency,memory "
            "--no-cache -c coarse.levels_m=[8,16] -c coarse.min_input_gsd_ratio=0.45 -c coarse.target_cells=48 -c coarse.query.coral_shrink=0.1 -c coarse.query.transform_fold=all "
            "-c coarse.search.backend=fft -c features.engine=trt")
    coral, plain = "-c coarse.query.stats=nce_place_384+coral_frame", "-c coarse.query.stats=nce_place_384"
    cmds = [f"{base} --name {RUNS['Q4']} {coral}"]
    for v in ("S1", "S2"):
        tn = f"-c coarse.query.transform_name=nce_place_384_syn_ref_{v}"
        cmds += [f"{base} --name {RUNS[v]} {plain} {tn}", f"{base} --name {RUNS[v + '+coral']} {coral} {tn}"]
    rule = OUT / "rule.json"
    if rule.exists():
        d = json.loads(rule.read_text())["variants"]
        acc = [v for v in d if d[v]["accept"]]
        if acc:
            v = max(acc, key=lambda v: d[v]["best"]["r1_8s"])
            cmds.append(f"{base} --name {RUNS['rule+coral']} {coral} -c coarse.query.transform_name=nce_place_384_syn_ref_{v}   # only needed if it is not simply Q4: the rule accepted {v}")
        else:
            cmds.append("# rule's choice + coral = the Thermal-UAV W + coral = the Q4 rerun above (the rule accepted neither synthetic W): no extra run")
    print("\n".join(cmds))
    return 0


def md_table(df: pd.DataFrame) -> str:
    """A DataFrame as a markdown table (no tabulate dependency)."""
    cols = list(df.columns)
    rows = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    rows += ["| " + " | ".join("" if (isinstance(v, float) and np.isnan(v)) else str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(rows)


def cmd_report(a) -> int:
    """outputs/diagnostics/syn_nce_place.{md,json} from the pieces that exist (data report, realism, SYN-VAL settings + rule, real-dev table)."""
    res, md = {}, ["# Competition rehearsal: nce_place_384 refitted on synthetic thermal frames of the reference map", "",
                   "Branch feat/syn-nce-place. Dev frames only; the held-out ideaforge_test frames were never read (their positions only, for the leakage check). Script: `scripts/syn_nce.py`, "
                   "module `geoloc/eval/syn_nce.py`. See docs/experiments/syn_nce_place_note.md for the reading.", ""]
    f = OUT / "data_report.json"
    if f.exists():
        d = json.loads(f.read_text()); res["data"] = d
        L, P = d["leakage"], d["pose"]
        md += ["## Step 1: the data", "", f"{d['n_labels']} frames (HF split {d['hf_split']}; our own spatial split is used instead), {d['kept_100_351m']} with altitude 100-351 m (the real dev range), all condition 'day'. "
               "320 x 256 **16-bit raw counts, distorted, rendered with the real camera** (fx 200.27, k1 -0.257): the real loader (`geoloc.io.ideaforge`) undistorts and stretches them like the real frames, so nothing is applied twice.", "",
               "Pose quantiles (5 / 25 / 50 / 75 / 95 %):", "", "| quantity | synthetic (100-351 m) | real dev |", "|---|---|---|",
               f"| altitude m | {[round(x) for x in P['alt_syn_kept']]} | {[round(x) for x in P['alt_real_dev']]} |", f"| pitch deg | {[round(x, 1) for x in P['pitch_syn']]} | {[round(x, 1) for x in P['pitch_real_dev']]} |",
               f"| roll deg | {[round(x, 1) for x in P['roll_syn']]} | {[round(x, 1) for x in P['roll_real_dev']]} |", "",
               f"Yaw is uniform in the synthetic set (9 bins of 40 deg: {P['yaw_syn_hist36']}); the real dev frames are not ({P['yaw_real_dev_hist36']}).", "",
               "Leakage (positions only for held-out):", "", "| to | within 25 m | within 100 m | uniform-random chance within 100 m | nearest m |", "|---|---|---|---|---|",
               f"| dev frames | {100 * L['to_dev']['within25']:.1f} % | {100 * L['to_dev']['within100']:.1f} % | {100 * L['to_dev']['uniform_chance_within100']:.1f} % | {L['to_dev']['min_m']:.1f} |",
               f"| held-out frames (positions) | {100 * L['to_test_positions_only']['within25']:.1f} % | {100 * L['to_test_positions_only']['within100']:.1f} % | {100 * L['to_test_positions_only']['uniform_chance_within100']:.1f} % | {L['to_test_positions_only']['min_m']:.1f} |", "",
               f"No pose copies: of {L['syn_within25_of_dev']} synthetic frames within 25 m of a dev frame, {L['same_alt_1m_and_yaw_1deg_as_nearest_dev']} share its altitude (1 m) and yaw (1 deg); pitch / roll are within 0.01 deg of a dev "
               f"frame's for {100 * L['pitch_roll_within_0.01deg_of_a_dev_frame']:.2f} % (median distance to the nearest {L['pitch_roll_median_distance_to_nearest_dev_deg']:.2f} deg). Positions follow the map, not the flights.", ""]
    f = OUT / "realism.md"
    if f.exists():
        res["realism"] = json.loads((OUT / "realism.json").read_text())
        md += ["## Realism (T0-style; both sets through the same code at the GT rotation)", "", f.read_text(), ""]
    f = OUT / "rule.json"
    if f.exists():
        r = json.loads(f.read_text()); res["rule"] = r
        df = pd.read_csv(OUT / "syn_val_settings.csv")
        md += ["## Steps 2-3: fits, SYN-VAL, the rule", "", "Settings (SYN-VAL R@1 / top-10 within 8 sigma at the GT rotation, % ; CE losses at tau 0.01):", "",
               md_table(df.round(3)), "", f"Rule (fixed before any real-dev result): {r['rule']}.", ""]
        for v, d in r["variants"].items():
            md += [f"- **{v}**: best setting {d['best']['setting']} (lambda {d['best']['lambda']}, {int(d['best']['steps'])} steps); R@1 gain {d['r1_gain_points']:+.2f} points, top-10 change {d['top10_delta']:+.2f} -> **{d['decision']}**"]
        md += [""]
    f = OUT / "compare.md"
    if f.exists():
        res["compare"] = json.loads((OUT / "compare.json").read_text())
        md += ["## Step 4: real ideaforge_dev, coarse only", "", f.read_text(), ""]
    (OUT.parent / "syn_nce_place.md").write_text("\n".join(md))
    (OUT.parent / "syn_nce_place.json").write_text(json.dumps(res, indent=1, default=float))
    print("wrote", OUT.parent / "syn_nce_place.md")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["meta", "data", "cache", "fit", "evalsyn", "realism", "compare", "commands", "report"])
    ap.add_argument("--variants", nargs="+", default=["S1", "S2"])
    ap.add_argument("--lambdas", nargs="*", type=float)
    ap.add_argument("--steps", nargs="*", type=int)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--limit", type=int, help="evalsyn: only the first N SYN-VAL frames (smoke test)")
    ap.add_argument("--budget-min", type=float, default=9.0)
    a = ap.parse_args(argv)
    return {"meta": cmd_meta, "data": cmd_data, "cache": cmd_cache, "fit": cmd_fit, "evalsyn": cmd_evalsyn, "realism": cmd_realism, "compare": cmd_compare, "commands": cmd_commands, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
