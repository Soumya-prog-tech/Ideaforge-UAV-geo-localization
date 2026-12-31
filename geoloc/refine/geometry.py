"""Geometry shared by the converter, the loader and the checks of the refinement data.

Frames: the loader's frame is the pipeline's prepared frame (geoloc.io.frame_prep.prepare_frame: undistorted to the ideal camera K_new of
geoloc.serve.row.lens_model, principal point ((w - 1) / 2, (h - 1) / 2), f = (fx + fy) / 2). Its ray of pixel (u, v) (OpenCV convention,
integer = pixel centre) is K_new^-1 (u, v, 1) in camera axes (x right, y down, z forward).
Pose: R = camera -> UTM-grid ENU rotation (geoloc.geometry.attitude.camera_to_world, frame "enu", with the grid convergence at the camera;
the synthetic sets' convention, checked in docs/analysis/pixloc_data_audit.md); C = camera centre. Ground: flat, z = 0 (the synthetic sets'
ground model). Patch: north-up (UTM grid), square, `size` px of `gsd` m; patch metres = (E - E_c, N - N_c) from the patch centre (E_c, N_c);
patch pixel (x, y) = (e / gsd + (size - 1) / 2, -n / gsd + (size - 1) / 2), integer = pixel centre.
"""

import json
from pathlib import Path

import cv2
import numpy as np

EPSG = 32642
EXACT = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 200, 1e-14)


def wrap(a):
    return (np.asarray(a, float) + 180.0) % 360.0 - 180.0


def camera_from_json(path) -> dict:
    """{K, dist, K_new, width, height, row}: the synthetic set's camera.json as the pipeline's lens model (geoloc.serve.row.lens_model)."""
    from geoloc.serve.row import lens_model
    cj = json.loads(Path(path).read_text())
    K, d = np.array(cj["K"], float), cj["distortion_coeffs_k1_k2_p1_p2_k3"]
    row = {"cam_fx": K[0, 0], "cam_fy": K[1, 1], "cam_cx": K[0, 2], "cam_cy": K[1, 2],
           "cam_k1": d[0], "cam_k2": d[1], "cam_p1": d[2], "cam_p2": d[3], "cam_k3": d[4]}
    K, dist, K_new = lens_model(row, int(cj["width"]), int(cj["height"]))
    return {"K": K, "dist": dist, "K_new": K_new, "width": int(cj["width"]), "height": int(cj["height"]), "row": row}


def rotation(yaw: float, pitch: float, roll: float, gamma: float) -> np.ndarray:
    """Camera -> UTM-grid ENU (columns = camera axes), the pipeline's official attitude."""
    from geoloc.geometry.attitude import camera_to_world
    return camera_to_world(float(yaw), float(wrap(pitch)), float(wrap(roll)), None, "enu", float(gamma))


def pinhole_rays(K_new: np.ndarray, width: int, height: int) -> np.ndarray:
    """(H, W, 3) float32 camera-frame rays (x, y, 1) of every pixel of the prepared (undistorted) frame."""
    u, v = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    x = (u - K_new[0, 2]) / K_new[0, 0]
    y = (v - K_new[1, 2]) / K_new[1, 1]
    return np.stack([x, y, np.ones_like(x)], -1).astype(np.float32)


def raw_border_rays(cam: dict, k: int = 24) -> np.ndarray:
    """(4k, 3) camera-frame rays of the RAW (distorted) frame's border pixels (distortion removed exactly): the widest view of the sample."""
    w, h = cam["width"], cam["height"]
    u = np.r_[np.linspace(0, w - 1, k), np.full(k, w - 1.0), np.linspace(w - 1, 0, k), np.zeros(k)]
    v = np.r_[np.zeros(k), np.linspace(0, h - 1, k), np.full(k, h - 1.0), np.linspace(h - 1, 0, k)]
    n = cv2.undistortPointsIter(np.c_[u, v].reshape(-1, 1, 2), cam["K"], cam["dist"], None, None, EXACT).reshape(-1, 2)
    return np.c_[n, np.ones(len(n))]


def prepared_border_rays(cam: dict, k: int = 24) -> np.ndarray:
    """(4k, 3) rays of the prepared frame's border pixels (pinhole K_new)."""
    w, h, Kn = cam["width"], cam["height"], cam["K_new"]
    u = np.r_[np.linspace(0, w - 1, k), np.full(k, w - 1.0), np.linspace(w - 1, 0, k), np.zeros(k)]
    v = np.r_[np.zeros(k), np.linspace(0, h - 1, k), np.full(k, h - 1.0), np.linspace(h - 1, 0, k)]
    return np.c_[(u - Kn[0, 2]) / Kn[0, 0], (v - Kn[1, 2]) / Kn[1, 1], np.ones(len(u))]


def ground_points(R: np.ndarray, C, rays: np.ndarray, z0: float = 0.0) -> tuple:
    """Points (..., 2) where rays (..., 3) from camera C (3) with rotation R meet the plane z = z0, and a validity mask (ray downward)."""
    d = rays @ np.asarray(R, float).T
    dz = d[..., 2]
    ok = dz < -1e-9
    t = np.where(ok, (z0 - float(C[2])) / np.where(ok, dz, -1.0), np.nan)
    P = np.asarray(C, float)[:2] + t[..., None] * d[..., :2]
    return P, ok


def footprint_centre(R: np.ndarray, C, rays: np.ndarray) -> np.ndarray:
    """(2,) centre of the bounding box of the ground points of border rays (the converter's patch-centre rule), in C's coordinates."""
    P, ok = ground_points(R, C, rays)
    P = P[ok]
    return (P.min(0) + P.max(0)) / 2.0


def crop_window(centre_m, gsd: float, size: int, crop: int) -> tuple:
    """Integer top-left (x0, y0) of the crop x crop window of a size x size patch whose centre is nearest `centre_m` (patch metres), clamped
    inside the patch; the crop centre in patch metres; and whether the clamp moved it."""
    p = to_patch_px(np.asarray(centre_m, float)[None], gsd, size)[0]
    want = np.round(p - (crop - 1) / 2.0).astype(int)
    x0, y0 = np.clip(want, 0, size - crop)
    off = (crop - 1) / 2.0 - (size - 1) / 2.0
    centre = np.array([(x0 + off) * gsd, -(y0 + off) * gsd])
    return (int(x0), int(y0)), centre, bool((want != (x0, y0)).any())


def to_patch_px(P_m: np.ndarray, gsd: float, size: int) -> np.ndarray:
    """Patch metres (e, n) from the patch centre -> patch pixels (x, y)."""
    c = (size - 1) / 2.0
    return np.stack([P_m[..., 0] / gsd + c, -P_m[..., 1] / gsd + c], -1)


def project_patch(patch: np.ndarray, gsd: float, R: np.ndarray, C_m, rays: np.ndarray, z0: float = 0.0) -> tuple:
    """The patch as the camera sees it: for every frame pixel (rays (H, W, 3)) the patch value where its ray meets z = z0 (bilinear);
    C_m = camera centre in patch metres (e, n, height above the ground plane at 0). Returns (image float32 (H, W), valid)."""
    P, ok = ground_points(R, C_m, rays, z0)
    xy = to_patch_px(P, gsd, patch.shape[0]).astype(np.float32)
    img = cv2.remap(patch.astype(np.float32), xy[..., 0], xy[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    inside = (xy[..., 0] >= 0) & (xy[..., 1] >= 0) & (xy[..., 0] <= patch.shape[1] - 1) & (xy[..., 1] <= patch.shape[0] - 1)
    return img, ok & inside


def footprint_px(R: np.ndarray, C_m, rays: np.ndarray, gsd: float, size: int) -> np.ndarray:
    """(N, 2) patch pixels of the ground points of border rays (for drawing)."""
    P, ok = ground_points(R, C_m, rays)
    return to_patch_px(P[ok], gsd, size)
