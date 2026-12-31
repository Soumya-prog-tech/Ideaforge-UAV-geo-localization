"""Training examples for pose refinement from the synthetic Pokhran sets (benzene-ir/ideaforge-pokhran-generated-dataset-3 / -4).

    examples = convert_shard(src_tar, dataset, rows, out_tar, cfg)     # one source shard -> one output shard (run in parallel workers)

Per sample (webdataset layout, key = ds{n}_{idx:06d}):
  {key}.thermal.png   the source ir/NNNNNN.png bytes, unchanged (uint16 counts, the raw distorted frame)
  {key}.map.jpg       north-up PAN patch, size x size (640), JPEG quality 90, cut from the dataset's own mosaic with area averaging (rasterio
                      average from the external overviews), stretched with the set's p2/p98 (camera.json) to uint8; outside the mosaic = 0
  {key}.json          true pose, patch georeference, sample fields (record() below)
Patch GSD: base = max(map GSD 0.56, 0.8 x nadir GSD (alt / f)). Patch centre: the centre of the bounding box of the true footprint (the RAW
frame's border rays cast to z = 0). Half side needed = (max |footprint - centre| over E and N + k_cut sigma + alt tan(tilt_deg)) x (1 + margin);
if 2 x half > crop x base, the GSD is coarsened to 2 x half / crop (recorded: coarsened, base_gsd_m). The GSD rule is that of a crop x crop (512)
window; the stored patch is size x size (640) at that GSD, so the loader can cut its 512 window around the PERTURBED pose's footprint
(geoloc.refine.dataset) with (size - crop) / 2 = 64 px of extra margin per side.
Defaults (cfg): size 640, crop 512, k_cut 5, tilt_deg 2, margin 0.10, jpeg 90. sigma: bench.metrics.score.sigma_m(alt, fx) (the official sigma).
"""

import io
import json
import tarfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from geoloc.refine import geometry as G

MAP_GSD = 0.56


@dataclass
class ConvertConfig:
    size: int = 640
    crop: int = 512
    k_cut: float = 5.0
    tilt_deg: float = 2.0
    margin: float = 0.10
    jpeg: int = 90
    base_mult: float = 0.8


def sigma_m(alt: float, f_px: float) -> float:
    from bench.metrics.score import sigma_m as official
    return float(official(np.array([alt]), np.array([f_px]))[0])


def patch_spec(footprint_en: np.ndarray, alt: float, sigma: float, f_px: float, cfg: ConvertConfig) -> dict:
    """Centre (E, N), GSD, half side and the coarsening flag of the patch for a footprint (N, 2) (see the module doc)."""
    lo, hi = footprint_en.min(0), footprint_en.max(0)
    centre = (lo + hi) / 2.0
    half_fp = float(np.max(hi - centre))
    need = (half_fp + cfg.k_cut * sigma + alt * np.tan(np.radians(cfg.tilt_deg))) * (1.0 + cfg.margin)
    base = max(MAP_GSD, cfg.base_mult * alt / f_px)
    gsd = max(base, 2.0 * need / cfg.crop)
    return {"centre_e": float(centre[0]), "centre_n": float(centre[1]), "gsd_m": float(gsd), "base_gsd_m": float(base),
            "coarsened": bool(gsd > base + 1e-12), "half_needed_m": float(need), "half_footprint_m": half_fp}


def cut_patch(ds, spec: dict, stretch: tuple, size: int) -> tuple:
    """(uint8 patch (size, size), valid fraction) from an open rasterio dataset of the PAN mosaic."""
    from rasterio.enums import Resampling
    from rasterio.windows import from_bounds
    half = spec["gsd_m"] * size / 2.0
    left, top = spec["centre_e"] - half, spec["centre_n"] + half
    win = from_bounds(left, top - 2 * half, left + 2 * half, top, ds.transform)
    a = ds.read(1, window=win, out_shape=(size, size), boundless=True, fill_value=0, resampling=Resampling.average).astype(np.float32)
    valid = a > 0
    lo, hi = stretch
    g = np.clip((a - lo) / (hi - lo) * 255.0 + 0.5, 1, 255)          # valid pixels never 0 (0 = outside the mosaic)
    return np.where(valid, g, 0).astype(np.uint8), float(valid.mean())


def record(r, n: int, cam: dict, spec: dict, R: np.ndarray, C: np.ndarray, gamma: float, sigma: float, valid_frac: float, extra: dict,
           cfg: ConvertConfig, fp_raw_m: np.ndarray, centre_ground: np.ndarray) -> dict:
    size, gsd = cfg.size, spec["gsd_m"]
    half = gsd * size / 2.0
    C_m = np.array([C[0] - spec["centre_e"], C[1] - spec["centre_n"], C[2]])
    return {
        "key": f"ds{n}_{int(r.idx):06d}", "dataset": n, "idx": int(r.idx), "realism": extra["realism"], "split": extra["split"],
        "block": extra["block"], "in_all": True, "in_clean": bool(extra["clean"]), "overlaps_real_high": bool(extra["overlaps_real_high"]),
        "overlaps_heldout_high": bool(extra["overlaps_heldout_high"]), "donor": int(r.donor),
        "alt_m": float(r.alt_m), "sigma_m": sigma, "nadir_gsd_m": float(r.alt_m) / float(cam["K"][0, 0]), "ground_height_m": 0.0,
        "patch": {"size": size, "crop_size": cfg.crop, "gsd_m": gsd, "base_gsd_m": spec["base_gsd_m"], "coarsened": spec["coarsened"], "crs": f"EPSG:{G.EPSG}",
                  "centre_en": [spec["centre_e"], spec["centre_n"]], "origin_en_top_left_corner": [spec["centre_e"] - half, spec["centre_n"] + half],
                  "transform": [gsd, 0.0, spec["centre_e"] - half, 0.0, -gsd, spec["centre_n"] + half], "valid_frac": valid_frac,
                  "half_needed_m": spec["half_needed_m"], "k_cut": cfg.k_cut, "tilt_deg": cfg.tilt_deg, "margin": cfg.margin,
                  "stretch_counts": extra["stretch"], "jpeg_quality": cfg.jpeg},
        "pose_true": {"C_utm": [float(C[0]), float(C[1]), float(C[2])], "C_patch_m": C_m.tolist(),
                      "C_patch_px": G.to_patch_px(C_m[None, :2], gsd, size)[0].tolist(), "R_cam_to_enu": np.asarray(R).tolist(),
                      "yaw_deg": float(r.yaw_deg), "pitch_deg": float(G.wrap(r.pitch_deg)), "roll_deg": float(G.wrap(r.roll_deg)),
                      "grid_convergence_deg": gamma, "convention": "geoloc.geometry.attitude.camera_to_world(yaw, pitch, roll, None, 'enu', gamma)"},
        "image_centre_ground_patch_m": (centre_ground - [spec["centre_e"], spec["centre_n"]]).tolist(),
        "footprint_raw_patch_px": np.round(G.to_patch_px(fp_raw_m - [spec["centre_e"], spec["centre_n"]], gsd, size), 2).tolist(),
        "camera": {"width": cam["width"], "height": cam["height"], "K": cam["K"].tolist(), "dist": cam["dist"].tolist(),
                   "K_new": cam["K_new"].tolist()},
        "source": {"repo": f"benzene-ir/ideaforge-pokhran-generated-dataset-{n}", "member_ir": f"ir/{int(r.idx):06d}.png",
                   "shard": f"shards/shard_{int(r.idx) // 1000:02d}.tar", "lat": float(r.lat), "lon": float(r.lon)},
    }


def _add(t: tarfile.TarFile, name: str, data: bytes) -> None:
    ti = tarfile.TarInfo(name)
    ti.size, ti.mtime, ti.mode = len(data), 0, 0o644
    t.addfile(ti, io.BytesIO(data))


def convert_shard(src_tar, n: int, rows, out_tar, cam_json, pan_tif, extras: dict, cfg: ConvertConfig = ConvertConfig()) -> dict:
    """Convert the samples `rows` (metadata rows of this source shard) into out_tar; returns timing and counts. extras: idx -> split, block,
    clean and overlap flags, realism, stretch."""
    import rasterio

    from geoloc.geometry.convergence import grid_convergence_deg
    from geoloc.geometry.crs import latlon_to_utm
    cam = G.camera_from_json(cam_json)
    border = G.raw_border_rays(cam)
    centre_ray = np.linalg.solve(cam["K_new"], [(cam["width"] - 1) / 2, (cam["height"] - 1) / 2, 1.0])
    out_tar = Path(out_tar)
    tmp = out_tar.with_suffix(".tar.part")
    t0, n_done, n_coarse, cut_s = time.perf_counter(), 0, 0, 0.0
    with rasterio.open(pan_tif) as ds, tarfile.open(src_tar) as src, tarfile.open(tmp, "w") as dst:
        for r in rows.itertuples():
            ex = extras[int(r.idx)]
            E, N, _ = latlon_to_utm(np.array([r.lat]), np.array([r.lon]), G.EPSG)
            gamma = float(grid_convergence_deg(float(r.lat), float(r.lon), G.EPSG))
            R = G.rotation(r.yaw_deg, r.pitch_deg, r.roll_deg, gamma)
            C = np.array([float(E[0]), float(N[0]), float(r.alt_m)])
            fp, ok = G.ground_points(R, C, border)
            fp = fp[ok]
            cg, _ = G.ground_points(R, C, centre_ray[None])
            sigma = sigma_m(float(r.alt_m), float(cam["K"][0, 0]))
            spec = patch_spec(fp, float(r.alt_m), sigma, float(cam["K"][0, 0]), cfg)
            tc = time.perf_counter()
            patch, vf = cut_patch(ds, spec, ex["stretch"], cfg.size)
            cut_s += time.perf_counter() - tc
            ok_, jpg = cv2.imencode(".jpg", patch, [cv2.IMWRITE_JPEG_QUALITY, cfg.jpeg])
            rec = record(r, n, cam, spec, R, C, gamma, sigma, vf, ex, cfg, fp, cg[0])
            key = rec["key"]
            _add(dst, f"{key}.thermal.png", src.extractfile(f"ir/{int(r.idx):06d}.png").read())
            _add(dst, f"{key}.map.jpg", jpg.tobytes())
            _add(dst, f"{key}.json", json.dumps(rec).encode())
            n_done += 1
            n_coarse += spec["coarsened"]
    tmp.replace(out_tar)
    index = []
    with tarfile.open(out_tar) as t:                                 # member offsets for random access (the loader's index)
        for m in t.getmembers():
            key, part = m.name.split(".", 1)
            index.append({"key": key, "part": part, "offset": m.offset_data, "size": m.size})
    return {"out": str(out_tar), "n": n_done, "coarsened": n_coarse, "seconds": time.perf_counter() - t0, "cut_seconds": cut_s,
            "bytes": out_tar.stat().st_size, "index": index, "config": asdict(cfg)}
