"""Pictures of the app, drawn from this machine's data only (nothing is uploaded): the thermal frame (raw, or normalised top-down north-up),
the frame overlaid on the map, thumbnails, map crops around a position, a light basemap of a dataset, and the cached GPU replays of
bench/core/replay.py.

Each function returns (picture, reason): picture None and a one-line reason when the data is not here.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from bench.analysis import positions as PO
from bench.ui import data as D

REPO = Path(__file__).resolve().parents[2]
CACHE = REPO / "outputs/ui_cache"


def stretch(a: np.ndarray, lo_p=1, hi_p=99, valid=None) -> np.ndarray:
    a = a.astype(np.float32)
    v = a[valid] if valid is not None and valid.any() else a
    lo, hi = np.percentile(v, (lo_p, hi_p)) if v.size else (0, 1)
    out = np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)
    return (255 * out).astype(np.uint8)


@D.cache
def raw_frame(dataset: str, name: str):
    import cv2
    ds = D.load_dataset(dataset)
    if not ds:
        return None, f"no dataset profile configs/datasets/{dataset}.yaml on this machine"
    p = Path(ds["dataset"]) / "images" / name
    raw = cv2.imread(str(p), cv2.IMREAD_UNCHANGED) if p.is_file() else None
    if raw is None:
        return None, f"frame not on this machine ({p})"
    return stretch(raw if raw.ndim == 2 else raw[..., 0]), ""


def _serve_inputs(dataset: str, name: str, cfg: dict):
    """(metadata row parsed, meta series, camera entry, epsg, raw) as the serve path builds them, or raises with why."""
    import cv2

    from geoloc.geometry.attitude import with_geometry
    from geoloc.serve import row as R
    ds = D.load_dataset(dataset)
    row = D.metadata_rows(dataset).get(name)
    if not ds or row is None:
        raise FileNotFoundError("the dataset's metadata is not on this machine")
    raw = cv2.imread(str(Path(ds["dataset"]) / "images" / name), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError("the frame is not on this machine")
    r = R.parse_row(row)
    epsg = ds["epsg"] or PO.utm_epsg(float(row["lat_gtruth"]), float(row["lon_gtruth"]))
    meta = R.meta_series(r, epsg, cfg["serve"]["conventions"], cfg["scoring"])
    h, w = raw.shape[:2]
    cam = with_geometry({"CAM": R.camera_cfg(r, w, h)}, cfg)["CAM"]
    return r, meta, cam, epsg, raw


def _normalise(dataset: str, name: str, cfg: dict, gsd_m: float | None = None):
    """The serve path's prepared coarse frame warped top-down and north-up (geoloc.normalize) at about its native GSD: the NormalisedImage,
    with the image-centre ground point at UTM (0, 0)."""
    from geoloc.io.frame_prep import prepare_frame
    from geoloc.normalize import normalize_image
    from geoloc.serve import row as R
    r, meta, cam, epsg, raw = _serve_inputs(dataset, name, cfg)
    h, w = raw.shape[:2]
    K, dist, K_new = R.lens_model(r, w, h)
    img = prepare_frame(raw, K, dist, K_new, tuple(cfg["serve"].get("stretch_percentiles", (1, 99))), "percentile")
    native = float(meta.agl) / float(K_new[0, 0] if K_new is not None else K[0, 0])
    return normalize_image(img, meta, cam, float(gsd_m or max(native, 0.3)), epsg, centre_en=(0.0, 0.0))


@D.cache
def normalised_frame(dataset: str, name: str, cfg_json: str, gsd_m: float | None = None):
    """The frame warped top-down and north-up (geoloc.normalize, the serve path's prepared coarse frame) at about its native GSD.
    Returns ((image, valid, gsd), reason)."""
    try:
        nv = _normalise(dataset, name, json.loads(cfg_json), gsd_m)
    except Exception as e:                                                 # noqa: BLE001 - shown as the reason
        return None, f"normalised view unavailable: {type(e).__name__}: {str(e)[:160]}"
    im = nv.image if nv.image.ndim == 2 else nv.image[..., 0]
    return (stretch(im, valid=nv.valid) * nv.valid, nv.valid, float(nv.gsd_m)), ""


@D.cache
def overlay(dataset: str, name: str, cfg_json: str, centre_e: float, centre_n: float, margin: float = 0.35, px: int = 800):
    """The normalised frame placed with its image-centre ground point on (centre_e, centre_n) over a map crop sized to its footprint plus
    `margin`, both on the map crop's grid. Returns ((map, frame, valid, extent, footprint, gsd), reason): map / frame uint8 (H, W), valid bool,
    extent (l, r, b, t) in metres from the centre, footprint = [(xs, ys)] outlines in metres from the centre, gsd = the frame's own GSD."""
    import cv2
    try:
        nv = _normalise(dataset, name, json.loads(cfg_json))
    except Exception as e:                                                 # noqa: BLE001
        return None, f"normalised view unavailable: {type(e).__name__}: {str(e)[:160]}"
    im = nv.image if nv.image.ndim == 2 else nv.image[..., 0]
    fr = (stretch(im, valid=nv.valid) * nv.valid).astype(np.uint8)
    T = nv.transform
    H, W = fr.shape
    xs, ys = [T.c, T.c + W * T.a], [T.f, T.f + H * T.e]
    half = max(abs(v) for v in xs + ys) * (1 + margin) + 30.0
    crop, why = map_crop(dataset, float(centre_e), float(centre_n), half, px)
    if crop is None:
        return None, why
    mg, (l, r, b, t) = crop
    gm = (r - l) / mg.shape[1]
    ys, xs_ = np.nonzero(mg > 0)                                       # trim the no-data border (the crop runs past the map's edge)
    if len(ys) and (ys.min() > 0 or xs_.min() > 0 or ys.max() < mg.shape[0] - 1 or xs_.max() < mg.shape[1] - 1):
        y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs_.min()), int(xs_.max()) + 1
        mg = mg[y0:y1, x0:x1]
        l, r, t, b = l + x0 * gm, l + x1 * gm, t - y0 * gm, t - y1 * gm
    mg = stretch(mg, 2, 98, mg > 0)
    M = np.array([[gm / T.a, 0.0, (l + 0.5 * gm - centre_e - T.c) / T.a - 0.5],
                  [0.0, -gm / T.e, (t - 0.5 * gm - centre_n - T.f) / T.e - 0.5]], np.float64)
    size = (mg.shape[1], mg.shape[0])
    on_map = cv2.warpAffine(fr, M, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=0)
    valid = cv2.warpAffine(nv.valid.astype(np.uint8), M, size, flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderValue=0).astype(bool)
    cs, _ = cv2.findContours(valid.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    outline = []
    for c in cs:
        c = c[:, 0, :].astype(float)
        if len(c) < 3:
            continue
        c = np.vstack([c, c[:1]])
        outline.append((l + (c[:, 0] + 0.5) * gm - centre_e, t - (c[:, 1] + 0.5) * gm - centre_n))
    return (mg, on_map, valid, (l - centre_e, r - centre_e, b - centre_n, t - centre_n), outline, float(nv.gsd_m)), ""


def thumbnail(dataset: str, name: str, cfg_json: str, px: int = 112) -> bytes | None:
    """A small PNG of the normalised frame (top-down, north-up), cached under outputs/ui_cache/thumbs/; None when the frame is not here."""
    import hashlib

    import cv2
    key = CACHE / "thumbs" / dataset / hashlib.sha1(cfg_json.encode()).hexdigest()[:10] / f"{Path(name).stem}_{px}.png"
    if key.is_file():
        return key.read_bytes()
    nv, _ = normalised_frame(dataset, name, cfg_json)
    if nv is None:
        return None
    a = nv[0]
    s = px / max(a.shape)
    a = cv2.resize(a, (max(int(a.shape[1] * s), 1), max(int(a.shape[0] * s), 1)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", a)
    if not ok:
        return None
    key.parent.mkdir(parents=True, exist_ok=True)
    key.write_bytes(buf.tobytes())
    return buf.tobytes()


@D.cache
def map_crop(dataset: str, centre_e: float, centre_n: float, half_m: float, px: int = 512):
    """((gray uint8, (left, right, bottom, top) UTM m), reason) of the dataset's serve map around a point."""
    ds = D.load_dataset(dataset)
    if not ds or not ds.get("map_dir"):
        return None, f"the preprocess map of {dataset} is not on this machine"
    from geoloc.offline.map_store import PreparedMap
    pm = PreparedMap(ds["map_dir"], kind="gray")
    gsd = max(2 * half_m / px, pm.levels[0][1])
    b = (centre_e - half_m, centre_n - half_m, centre_e + half_m, centre_n + half_m)
    try:
        w = pm.read(b, gsd)
    except Exception as e:                                                 # noqa: BLE001
        return None, f"map read failed: {type(e).__name__}: {e}"
    return (w.data[0], (b[0], b[2], b[1], b[3])), ""


@D.cache
def basemap(dataset: str, bounds: tuple, max_px: int = 900):
    """((gray uint8, (left, right, bottom, top)), reason): the dataset map over `bounds` (UTM), downsampled to about max_px, cached as .npz
    under outputs/ui_cache/ (a whole-map read without overviews takes a few seconds once)."""
    ds = D.load_dataset(dataset)
    if not ds or not ds.get("map_dir"):
        return None, f"the preprocess map of {dataset} is not on this machine"
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.windows import from_bounds
    l, b, r, t = (float(x) for x in bounds)
    key = CACHE / f"basemap_{dataset}_{int(l)}_{int(b)}_{int(r)}_{int(t)}_{max_px}.npz"
    if key.is_file():
        z = np.load(key)
        return (z["a"], tuple(z["extent"])), ""
    man = json.loads((Path(ds["map_dir"]) / "manifest.json").read_text())
    with rasterio.open(Path(ds["map_dir"]) / man["files"]["gray"]) as src:
        mb = src.bounds
        l, b, r, t = max(l, mb.left), max(b, mb.bottom), min(r, mb.right), min(t, mb.top)
        if r <= l or t <= b:
            return None, "the frames lie outside the map"
        win = from_bounds(l, b, r, t, transform=src.transform)
        scale = max(win.width, win.height) / max_px
        shape = (max(int(win.height / scale), 1), max(int(win.width / scale), 1))
        a = src.read(1, window=win, out_shape=shape, resampling=Resampling.average)
    a = (stretch(a, 2, 98, a > 0) * 0.55 + 255 * 0.45).astype(np.uint8)   # light: the dots carry the colour
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(key, a=a, extent=np.array([l, r, b, t]))
    return (a, (l, r, b, t)), ""


# ------------------------------------------------------------------------------------------------------------ replays

def cached_replay(run_dir: Path, name: str) -> tuple[dict | None, dict | None]:
    """(coarse.npz, verify.npz) of a frame's replay as dicts, None where not computed yet."""
    from bench.core.replay import frame_dir
    d = frame_dir(run_dir, name)
    co = dict(np.load(d / "coarse.npz")) if (d / "coarse.npz").is_file() else None
    ve = None
    if (d / "verify.npz").is_file():
        z = np.load(d / "verify.npz", allow_pickle=False)
        ve = {k: z[k] for k in z.files}
        ve["summary"] = json.loads(str(ve["summary"]))
    return co, ve


def run_replay(run_id: str, name: str, verify: bool, chosen=None, truth=None, timeout_s: int = 900) -> tuple[bool, str]:
    """Start bench/core/replay.py in its own process (the GPU and the TensorRT engines are freed when it ends)."""
    cmd = [sys.executable, "-m", "bench.core.replay", run_id, name]
    if verify:
        cmd.append("--verify")
        if chosen is not None:
            cmd += ["--chosen", str(int(chosen))]
        if truth is not None:
            cmd += ["--truth", str(int(truth))]
    try:
        p = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=timeout_s)
    except (OSError, subprocess.SubprocessError) as e:
        return False, f"{type(e).__name__}: {e}"
    if p.returncode != 0:
        tail = (p.stderr.strip().splitlines() or p.stdout.strip().splitlines() or ["no output"])[-1]
        return False, tail[:400]
    return True, (p.stdout.strip().splitlines() or [""])[-1]


def match_picture(query: np.ndarray, mp: np.ndarray, pq: np.ndarray, pm: np.ndarray, inl: np.ndarray, max_lines: int = 150) -> np.ndarray:
    """Query tile left, map tile right (same height), matches drawn: inliers green, outliers red (at most max_lines each). RGB uint8."""
    import cv2
    h = max(query.shape[0], mp.shape[0])
    sq, sm = h / query.shape[0], h / mp.shape[0]
    q = cv2.resize(stretch(query), (int(query.shape[1] * sq), h))
    m = cv2.resize(stretch(mp), (int(mp.shape[1] * sm), h))
    canvas = cv2.cvtColor(np.hstack([q, np.full((h, 8), 255, np.uint8), m]), cv2.COLOR_GRAY2RGB)
    off = q.shape[1] + 8
    rng = np.random.default_rng(0)
    for good, col in ((False, (185, 28, 28)), (True, (22, 163, 74))):
        idx = np.where(inl == good)[0]
        if len(idx) > max_lines:
            idx = rng.choice(idx, max_lines, replace=False)
        for i in idx:
            a = (int(pq[i, 0] * sq), int(pq[i, 1] * sq))
            b = (int(pm[i, 0] * sm) + off, int(pm[i, 1] * sm))
            cv2.line(canvas, a, b, col, 1, cv2.LINE_AA)
    return canvas
