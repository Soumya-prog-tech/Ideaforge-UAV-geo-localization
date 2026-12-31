"""The input shapes every XoFTR part really gets, from the verify geometry alone (CPU, no matcher, no map read, no GPU).

    PYTHONPATH=. .venv/bin/python scripts/xoftr_shapes.py [--out outputs/xoftr_tiles/shapes.json]

For EVERY frame of a dataset's dev split and for every rotation the coarse search can hand to the verify stage (coarse.rotation: +-max_deg in
step_deg), the tiles of geoloc.verify.verify.check_candidate are computed exactly as there:
  query tile  = geoloc.normalize.normalize_image output size at verify_gsd (a zero image of the camera's size is warped: the size depends on the
                geometry only: camera model, AGL, heading + rotation, tilt),
  map tile    = round((query px * gsd + 2 * margin) / gsd) with margin = max(margin_min_m, margin_cells * cell) (150 m for every cell of the pipeline),
  XoFTR input = both tiles scaled by one factor chosen by geoloc.accel.trt_xoftr.fit_scale (min(1, max_side / longest side), raised if a side would fall below min_side), cv2.resize rounding,
  cut down to multiples of 8 (MinimaXoftrMatcher._tensor); the limits are the hw range of the engine profile.
Per part: backbone gets each input as (1, 1, h, w) -> h and w; coarse transformer gets the 1/8 grids: sequence length (h // 8) * (w // 8);
fine gets the M windows of the coarse matches: M <= min(sequence of query, sequence of map) (mutual nearest neighbours), and the engine runs in chunks
of at most its profile's M, so M is never outside a profile (only its opt matters for speed).
Datasets: the saved resolved configs of the reference runs (old-map ideaforge dev = the R3 run, pan dev, Thermal-UAV dev = the gate run) -> their
meta, camera files and geometry switches. The synthetic 100 km map case has the same tiles as the pan case: nothing in these sizes depends on the map.
Prints min / max / modal bin per part and dataset and writes the numbers (and the profile suggestion) to --out.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

RUNS = {
    "old_dev": ("outputs/benchmark/EXP-060+F4_fft_trt_nocroptta_att_R3/ideaforge_dev", {"split": "dev", "every": 1}),
    "pan_dev": ("outputs/benchmark/pan_B_F2_pan_disc_full/ideaforge_dev", {"split": "dev", "every": 1}),
    "thermal_uav_dev": ("outputs/benchmark/TU_gate_run/thermal_dev_every3", {"split": "dev", "every": 1}),
}


def frame_shapes(row, cam, vcfg, epsg, offsets):
    """[(query tensor (h, w), map tensor (h, w), (raw h, w, map h, w, gsd, outcome))] for the rotations `offsets` of one frame; outcome is what the
    matcher's tile limits do with the pair: "ok" (the long-standing rule min(1, max_side / longest) fits), "down" (that rule scaled it down, a
    side above max_side), "raised" (a side was below min_side and the scale was raised above that rule), "skip" (no scale fits; the pair is not matched, its tensors are (0, 0))."""
    from geoloc.accel.trt_xoftr import fit_scale, tensor_hw, tile_limits
    from geoloc.geometry.crs import latlon_to_utm
    from geoloc.normalize import normalize_image
    from geoloc.verify.verify import verify_gsd, verify_margin
    lo, hi = tile_limits((vcfg.get("xoftr_trt") or {}).get("profile"))
    gsd = verify_gsd(float(row.agl), cam, vcfg)
    margin = verify_margin(None, vcfg)                     # the floor; margin_cells * cell stays below it for every cell of the pipeline (checked in main)
    e, n, _ = latlon_to_utm(row.lat, row.lon, epsg=epsg)
    img = np.zeros((int(cam["height_px"]), int(cam["width_px"])), np.uint8)
    out = []
    for off in offsets:
        r = row.copy()
        r["phi1"] = float(row.phi1) + off
        nv = normalize_image(img, r, cam, gsd, epsg, centre_en=(float(e), float(n)))
        w, h = nv.image.shape[1], nv.image.shape[0]
        mw, mh = round((w * gsd + 2 * margin) / gsd), round((h * gsd + 2 * margin) / gsd)
        s = fit_scale([(h, w), (mh, mw)], lo, hi)
        raw = (h, w, mh, mw, round(gsd, 3))
        if s is None:
            out.append(((0, 0), (0, 0), (*raw, "skip")))
            continue
        first = min(1.0, hi / max(h, w, mh, mw))
        out.append((tensor_hw(h, w, s), tensor_hw(mh, mw, s), (*raw, "raised" if s != first else "down" if s < 1 else "ok")))
    return out


def summarize(shapes):
    """shapes: [(q_hw, m_hw, raw)] -> per-part ranges, the modal bin and how often the tile limits acted (skipped pairs reach no engine and are left out of the ranges)."""
    clamp = Counter(r[5] for _, _, r in shapes)
    shapes = [x for x in shapes if x[2][5] != "skip"]
    sides = [v for q, m, _ in shapes for hw in (q, m) for v in hw]
    seq = [(hw[0] // 8) * (hw[1] // 8) for q, m, _ in shapes for hw in (q, m)]
    mmax = [min((q[0] // 8) * (q[1] // 8), (m[0] // 8) * (m[1] // 8)) for q, m, _ in shapes]
    mode = lambda xs, b: Counter(int(round(x / b) * b) for x in xs).most_common(1)[0][0]            # noqa: E731
    pct = lambda xs: [int(np.percentile(xs, p)) for p in (1, 50, 99)]                              # noqa: E731
    return {"tiles": len(shapes) * 2,
            "clamp_pairs": {"total": int(sum(clamp.values())), "scaled_down_by_max_side": clamp["down"], "raised_to_min_side": clamp["raised"], "skipped": clamp["skip"]},
            "backbone_side_px": {"min": int(min(sides)), "max": int(max(sides)), "p1_p50_p99": pct(sides), "mode_bin32": mode(sides, 32),
                                 "min_query_hw": [int(min(q[0] for q, _, _ in shapes)), int(min(q[1] for q, _, _ in shapes))],
                                 "share_below_160": round(float(np.mean([v < 160 for v in sides])), 4)},
            "coarse_seq": {"min": int(min(seq)), "max": int(max(seq)), "p1_p50_p99": pct(seq), "mode_bin256": mode(seq, 256)},
            "fine_M_upper_bound": {"min": int(min(mmax)), "max": int(max(mmax)), "p50": int(np.median(mmax))}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="outputs/xoftr_tiles/shapes.json")
    ap.add_argument("--limit", type=int, help="only the first N frames per dataset (tests)")
    a = ap.parse_args(argv)
    from geoloc.eval import datasets as D
    from geoloc.geometry.attitude import with_geometry
    from geoloc.eval.benchmark import select_set
    res, allshapes = {}, []
    for name, (run, set_def) in RUNS.items():
        cfg = yaml.safe_load(open(Path(run) / "config.yaml"))
        meta = D.load_meta(cfg)
        rows = select_set(meta, cfg, "dev", set_def, D.extra_flags(cfg))
        if a.limit:
            rows = rows.iloc[:a.limit]
        cams = with_geometry(yaml.safe_load(open(D.cameras_path(cfg)))["cameras"], cfg)       # the run's attitude / height / fine-position switches, if any
        vcfg = cfg["verify"]
        rot = cfg["coarse"].get("rotation") or {"max_deg": 0, "step_deg": 1}
        offsets = list(np.arange(-rot["max_deg"], rot["max_deg"] + 1e-9, rot["step_deg"])) if rot["max_deg"] else [0.0]
        if float(vcfg["margin_cells"]) * 32 > float(vcfg["margin_min_m"]):
            print(f"  WARNING {name}: margin_cells x the largest cell (32 m) exceeds margin_min_m: map tiles would be larger than computed here", file=sys.stderr)
        from geoloc.geometry.crs import utm_epsg
        epsg = utm_epsg(float(rows.lon.mean()), float(rows.lat.mean()))
        shapes = []
        for i, r in rows.iterrows():
            try:
                shapes += frame_shapes(r, cams[r.camera_id], vcfg, epsg, offsets)
            except Exception as e:                                         # noqa: BLE001 - reported, never silently skipped
                print(f"  {name}: {r.filename}: {type(e).__name__}: {str(e)[:100]}", file=sys.stderr)
        res[name] = {"frames": len(rows), "rotations": [float(o) for o in offsets], "gsd_m": sorted({s[2][4] for s in shapes}),
                     **summarize(shapes)}
        allshapes += shapes
        r = res[name]
        print(f"{name}: {r['frames']} frames x {len(offsets)} rotations, gsd {r['gsd_m'][:4]}  backbone side {r['backbone_side_px']['min']}-{r['backbone_side_px']['max']} px "
              f"(p1/p50/p99 {r['backbone_side_px']['p1_p50_p99']}, share <160: {r['backbone_side_px']['share_below_160']})  coarse seq {r['coarse_seq']['min']}-{r['coarse_seq']['max']} "
              f"(mode {r['coarse_seq']['mode_bin256']})  M bound {r['fine_M_upper_bound']['min']}-{r['fine_M_upper_bound']['max']}", flush=True)
    res["all"] = summarize(allshapes)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print("ALL:", json.dumps(res["all"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
