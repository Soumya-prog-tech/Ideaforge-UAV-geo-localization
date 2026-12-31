"""Refinement training data: convert the synthetic Pokhran sets into examples, and check them (geoloc/refine).

    $PY scripts/refine_data.py convert  --audit $W --out $O [--workers 8] [--shards 3:12,3:13]
    $PY scripts/refine_data.py check    --audit $W --out $O [--n 200]      # (a) patch projected at the true pose vs their pan/*.png
    $PY scripts/refine_data.py montage  --out $O [--n 16]                   # (b) frame | patch with the true and initial footprints
    $PY scripts/refine_data.py speed    --out $O [--workers 4] [--batches 60]   # (c) loader examples / s and shard size
    $PY scripts/refine_data.py clamp    --out $O [--draws 5]                    # how often the 512 crop must be clamped inside the 640 patch

$W = the data audit folder (scripts/analysis/pixloc_data_audit.py: dl/, lists/all.csv, lists/clean.csv). The PAN mosaics should carry
external overviews (dl/ds*/maps/*.tif.ovr) so cutting a coarse patch reads an overview instead of the full resolution.
$O/shards/ds{n}_shard_{k}.tar, $O/index.parquet (member offsets), $O/examples.parquet (one row per example), $O/manifest.json.
"""

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts/analysis"))

DS_MAP = {3: "pan_mosaic_056", 4: "pan_mosaic2_056"}
REALISM = {3: "v1 (obscure 1.0)", 4: "v2 (obscure 1.5)"}
BANDS = [(100, 600, "100-600"), (600, 1200, "600-1200"), (1200, 2000, "1200-2000"), (2000, 3100, "2000-3000")]


def band(a):
    for lo, hi, nm in BANDS:
        if lo <= a < hi:
            return nm
    return ""


def _job(args):
    from geoloc.refine.convert import ConvertConfig, convert_shard
    src, n, rows, out, cam, tif, extras = args
    return convert_shard(src, n, rows, out, cam, tif, extras, ConvertConfig())


def cmd_convert(a):
    W, O = Path(a.audit), Path(a.out)
    (O / "shards").mkdir(parents=True, exist_ok=True)
    lst = pd.read_csv(W / "lists/all.csv")
    clean = set(map(tuple, pd.read_csv(W / "lists/clean.csv")[["dataset", "idx"]].to_numpy()))
    jobs = []
    want = None if not a.shards else {tuple(map(int, s.split(":"))) for s in a.shards.split(",")}
    for n in (3, 4):
        meta = pd.read_csv(W / f"dl/ds{n}/metadata.csv")
        meta["idx"] = meta.image_ir.str.extract(r"(\d+)").astype(int)[0]
        cj = json.loads((W / f"dl/ds{n}/camera.json").read_text())
        stretch = tuple(cj["map"]["pan_stretch_p2_p98_counts"])
        L = lst[lst.dataset == n].set_index("idx")
        for k in range(20):
            src = W / f"dl/ds{n}/shards/shard_{k:02d}.tar"
            out = O / f"shards/ds{n}_shard_{k:02d}.tar"
            if (want is not None and (n, k) not in want) or not src.exists() or out.exists():    # incremental: converted shards are kept
                continue
            rows = meta[meta.idx // 1000 == k]
            extras = {int(i): {"split": L.split[i], "block": L.block[i], "clean": (n, int(i)) in clean, "realism": REALISM[n],
                               "overlaps_real_high": bool(L.overlaps_real_high[i]), "overlaps_heldout_high": bool(L.overlaps_heldout_high[i]),
                               "stretch": stretch} for i in rows.idx}
            jobs.append((str(src), n, rows, str(out), str(W / f"dl/ds{n}/camera.json"),
                         str(W / f"dl/ds{n}/maps/{DS_MAP[n]}.tif"), extras))
    t0 = time.perf_counter()
    res = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for r in ex.map(_job, jobs):
            res.append(r)
            print(f"{Path(r['out']).name}: {r['n']} examples, {r['coarsened']} coarsened, {r['seconds']:.0f} s (cut {r['cut_seconds']:.0f} s), "
                  f"{r['bytes'] / 1e6:.0f} MB", flush=True)
    wall = time.perf_counter() - t0
    import tarfile                                  # index and examples over EVERY output shard on disk (runs are incremental)
    ix, exs = [], []
    for tp in sorted((O / "shards").glob("*.tar")):
        with tarfile.open(tp) as t:
            for m in t.getmembers():
                key, part = m.name.split(".", 1)
                ix.append({"key": key, "part": part, "offset": m.offset_data, "size": m.size, "shard": tp.name})
                if part == "json":
                    j = json.loads(t.extractfile(m).read())
                    exs.append({"key": j["key"], "dataset": j["dataset"], "idx": j["idx"], "split": j["split"], "in_clean": j["in_clean"],
                                "alt_m": j["alt_m"], "band": band(j["alt_m"]), "sigma_m": j["sigma_m"], "gsd_m": j["patch"]["gsd_m"],
                                "base_gsd_m": j["patch"]["base_gsd_m"], "coarsened": j["patch"]["coarsened"],
                                "valid_frac": j["patch"]["valid_frac"], "shard": tp.name})
    pd.DataFrame(ix).to_parquet(O / "index.parquet")
    E = pd.DataFrame(exs)
    E.to_parquet(O / "examples.parquet")
    mp = O / "manifest.json"
    runs = json.loads(mp.read_text())["runs"] if mp.exists() else []
    runs.append({"shards_converted": len(res), "wall_s": wall, "workers": a.workers, "cpu_s": float(sum(r["seconds"] for r in res)),
                 "cut_s": float(sum(r["cut_seconds"] for r in res))})
    man = {"examples": len(E), "shards": len(list((O / "shards").glob("*.tar"))),
           "bytes": int(sum(p.stat().st_size for p in (O / "shards").glob("*.tar"))),
           "config": res[0]["config"] if res else json.loads(mp.read_text()).get("config") if mp.exists() else None, "runs": runs}
    mp.write_text(json.dumps(man, indent=1))
    pd.set_option("display.width", 250)
    print(json.dumps(man, indent=1))
    print(E.groupby("band").agg(n=("key", "size"), gsd_med=("gsd_m", "median"), base_med=("base_gsd_m", "median"),
                                coarsened_pct=("coarsened", lambda v: 100 * v.mean()), valid_med=("valid_frac", "median"),
                                valid_min=("valid_frac", "min")).round(3).to_string())


def _read_member(O, idx, key, part):
    r = idx[(idx.key == key) & (idx.part == part)].iloc[0]
    with open(O / "shards" / r.shard, "rb") as f:
        f.seek(int(r.offset))
        return f.read(int(r["size"]))


def cmd_check(a):
    """(a) through the loader (augment off; the 512 crop is cut around a perturbed initial pose, k 5): the crop projected into the camera at the
    TRUE pose (crop-relative C_true, crop georeference) vs their pan/*.png undistorted to K_new. Also: the true camera's offset from the crop
    centre, the clamp rate, and whether the crop holds the whole true footprint."""
    import tarfile

    from pixloc_data_audit import compare

    from geoloc.refine import geometry as G
    from geoloc.refine.dataset import RefineDataset
    W, O = Path(a.audit), Path(a.out)
    ds = RefineDataset(O, augment=False, seed=0)
    E = ds.examples
    pick = E.sample(n=min(a.n, len(E)), random_state=0).index
    rows = []
    for i in pick:
        x = ds[int(i)]
        e = E.loc[i]
        rec = json.loads(ds._read(e.key, "json"))
        cam = rec["camera"]
        K, dist, Kn = np.array(cam["K"]), np.array(cam["dist"]), np.array(cam["K_new"])
        mp, gsd = x["map"][0].numpy(), float(x["gsd"])
        R, C = x["R_true"].numpy().astype(float), x["C_true"].numpy().astype(float)
        img, val = G.project_patch(mp, gsd, R, C, x["rays"].numpy())
        with tarfile.open(W / f"dl/ds{e.dataset}/{rec['source']['shard']}") as t:
            pan = cv2.imdecode(np.frombuffer(t.extractfile(f"pan/{e.idx:06d}.png").read(), np.uint8), cv2.IMREAD_UNCHANGED)
        pan_u = cv2.undistort(pan.astype(np.float32), K, dist, None, Kn)          # their view in the prepared frame (prepare_frame's undistort)
        tv = cv2.undistort(np.ones_like(pan, np.float32), K, dist, None, Kn) > 0.999
        border = G.raw_border_rays({"K": K, "dist": dist, "width": cam["width"], "height": cam["height"]})
        fp = G.footprint_px(R, C, border, gsd, mp.shape[0])
        fc = G.footprint_centre(R, C, border)                                   # the TRUE footprint centre, crop metres
        inside = bool(((fp >= 0) & (fp <= mp.shape[0] - 1)).all())
        rows.append({"key": e.key, "dataset": e.dataset, "alt_m": e.alt_m, "band": e.band, "gsd_m": gsd, "sigma_m": e.sigma_m,
                     "true_dx_m": C[0], "true_dy_m": C[1], "true_fc_dx_m": fc[0], "true_fc_dy_m": fc[1], "init_dr_m": float(x["init_draws"]["dr_m"]), "clamped": bool(x["crop_clamped"]),
                     "true_footprint_inside": inside, **compare(img, val & (img > 0), pan_u, tv & (pan_u > 0))})
    D = pd.DataFrame(rows)
    D.to_csv(O / "check_projection.csv", index=False)
    q = lambda s: pd.Series({"n": s.size, "median": s.median(), "p90": s.quantile(0.9), "max": s.max()})   # noqa: E731
    pd.set_option("display.width", 250)
    t = pd.concat({"shift_px": D.groupby("band").shift_px.apply(q).unstack(), "grad_ncc": D.groupby("band").grad_ncc.apply(q).unstack()}, axis=1)
    allr = pd.concat({"shift_px": q(D.shift_px), "grad_ncc": q(D.grad_ncc)}).to_frame("all").T
    print(pd.concat([t, allr]).round(3).to_string())
    print("median dx, dy px:", round(D.shift_dx_px.median(), 3), round(D.shift_dy_px.median(), 3))
    D["off_sigma"] = np.hypot(D.true_dx_m, D.true_dy_m) / D.sigma_m
    D["fc_off_sigma"] = np.hypot(D.true_fc_dx_m, D.true_fc_dy_m) / D.sigma_m
    D["init_dr_sigma"] = D.init_dr_m / D.sigma_m
    print("true FOOTPRINT centre offset from the crop centre (sigma): median", round(D.fc_off_sigma.median(), 2), "p90",
          round(D.fc_off_sigma.quantile(0.9), 2), "max", round(D.fc_off_sigma.max(), 2), "| drawn position offset (sigma): median",
          round(D.init_dr_sigma.median(), 2), "max", round(D.init_dr_sigma.max(), 2))
    print("true camera offset from the crop centre (sigma): median", round(D.off_sigma.median(), 2), "p90", round(D.off_sigma.quantile(0.9), 2),
          "max", round(D.off_sigma.max(), 2), "| clamped", int(D.clamped.sum()), "/", len(D), "| true footprint inside the crop",
          int(D.true_footprint_inside.sum()), "/", len(D))


def cmd_montage(a):
    from geoloc.refine import geometry as G
    from geoloc.refine.dataset import RefineDataset
    O = Path(a.out)
    ds = RefineDataset(O, split="train", augment=True, seed=1)
    pick = np.random.default_rng(0).choice(len(ds), size=a.n, replace=False)
    pick = sorted(pick, key=lambda i: ds.examples.alt_m.iloc[i])
    rows = []
    for i in pick:
        x = ds[int(i)]
        Kn = x["K_new"].numpy()
        border = G.prepared_border_rays({"width": 320, "height": 256, "K_new": Kn})
        S, gsd = x["map"].shape[-1], float(x["gsd"])
        m = cv2.cvtColor((x["map"][0].numpy() * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        for R, C, col in ((x["R_true"], x["C_true"], (0, 255, 0)), (x["R_init"], x["C_init"], (0, 0, 255))):
            fp = G.footprint_px(R.numpy().astype(float), C.numpy().astype(float), border, gsd, S)
            cv2.polylines(m, [np.round(fp).astype(np.int32)], True, col, 2)
            c = G.to_patch_px(C.numpy()[None, :2].astype(float), gsd, S)[0]
            cv2.circle(m, tuple(int(v) for v in np.round(c)), 5, col, -1)
        m = cv2.resize(m, (256, 256), interpolation=cv2.INTER_AREA)
        fr = cv2.cvtColor((x["thermal"][0].numpy() * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        row = np.hstack([fr, np.zeros((256, 4, 3), np.uint8), m])
        cv2.putText(row, f"{x['key']} alt {float(x['alt']):.0f} m gsd {gsd:.2f}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        rows.append(row)
    half = (len(rows) + 1) // 2
    left, right = np.vstack(rows[:half]), np.vstack(rows[half:] + [np.zeros_like(rows[0])] * (half - len(rows[half:])))
    cv2.imwrite(str(O / "montage.png"), np.hstack([left, np.zeros((left.shape[0], 8, 3), np.uint8), right]))
    print(O / "montage.png")


def cmd_speed(a):
    import torch
    from torch.utils.data import DataLoader

    from geoloc.refine.dataset import RefineDataset, collate
    O = Path(a.out)
    ds = RefineDataset(O, split="train", augment=True)
    dl = DataLoader(ds, batch_size=16, shuffle=True, num_workers=a.workers, collate_fn=collate, persistent_workers=False,
                    generator=torch.Generator().manual_seed(0))
    it = iter(dl)
    next(it)                                              # worker start-up
    t0, n = time.perf_counter(), 0
    for _ in range(a.batches):
        b = next(it)
        n += len(b["key"])
    dt = time.perf_counter() - t0
    size = sum(p.stat().st_size for p in (O / "shards").glob("*.tar"))
    print(f"{a.workers} workers, batch 16: {n} examples in {dt:.1f} s = {n / dt:.0f} examples/s | shards {size / 1e9:.2f} GB "
          f"({size / max(len(pd.read_parquet(O / 'examples.parquet')), 1) / 1e3:.0f} KB / example)")
    print({k: (tuple(v.shape), str(v.dtype)) for k, v in b.items() if hasattr(v, "shape")})


def cmd_clamp(a):
    """Every example x `--draws` epochs: the loader's crop window (perturbed pose, k 5) and whether it had to be clamped inside the 640 patch;
    the needed shift beyond the margin when it was. JSON only (no images)."""
    from geoloc.refine import geometry as G
    from geoloc.refine.dataset import RefineDataset, perturb
    O = Path(a.out)
    ds = RefineDataset(O, augment=False, seed=0)
    rows = []
    for i, e in enumerate(ds.examples.itertuples()):
        rec = json.loads(ds._read(e.key, "json"))
        S, crop, gsd = rec["patch"]["size"], rec["patch"]["crop_size"], rec["patch"]["gsd_m"]
        border = ds.border_rays(rec["camera"])
        for ep in range(a.draws):
            rng = np.random.default_rng([0, ep, i])
            R0, C0, d = perturb(rng, rec["pose_true"], rec["sigma_m"], ds.settings.perturb, ds.k())
            c = G.footprint_centre(R0, C0, border)
            p = G.to_patch_px(c[None], gsd, S)[0] - (crop - 1) / 2.0
            over = float(np.max(np.maximum(-p, p - (S - crop))).clip(0))
            rows.append({"band": e.band, "clamped": over > 0.5, "over_px": over})
    D = pd.DataFrame(rows)
    print(D.groupby("band").agg(draws=("clamped", "size"), clamped=("clamped", "sum"), clamped_pct=("clamped", lambda v: 100 * v.mean()),
                                over_px_max=("over_px", "max")).round(3).to_string())
    print("all:", len(D), "draws,", int(D.clamped.sum()), "clamped,", round(100 * D.clamped.mean(), 3), "%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["convert", "check", "montage", "speed", "clamp"])
    ap.add_argument("--audit", default="/media/soumya/Windows-SSD/geoloc/pixloc_audit")
    ap.add_argument("--out", default="/media/soumya/Windows-SSD/geoloc/refine_data/v1")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--shards", default="")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--batches", type=int, default=60)
    ap.add_argument("--draws", type=int, default=5)
    a = ap.parse_args()
    {"convert": cmd_convert, "check": cmd_check, "montage": cmd_montage, "speed": cmd_speed, "clamp": cmd_clamp}[a.cmd](a)


if __name__ == "__main__":
    main()
