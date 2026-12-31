"""Ray-cast rendering of a UAV frame from a map over a DEM, with exact frame -> ground correspondences (geoloc/synth engine).

    cam = Camera.from_row(metadata_row)                      # real intrinsics + distortion (OpenCV model)
    R = cam_to_world(yaw, pitch, roll, gamma)                # official attitude (geoloc.geometry.attitude), UTM grid (ENU)
    C = place_camera(cam, R, G, h_agl, dem)                  # camera centre whose image-centre ray hits ground point G
    enz, ok = cast(cam, R, C, u, v, dem)                     # ground point (E, N, Z) of pixels (u, v)
    img, valid = render(cam, R, C, dem, gray_map, supersample=2)

Conventions (the pipeline's): pixel coordinates are OpenCV's (integer = pixel centre); the image centre is (W / 2, H / 2) as in
geoloc.geometry.homography.image_centre_ground_point (the point the pipeline answers). Rays: cv2.undistortPointsIter with a tight
criterion (the inverse of the distortion to ~1e-10 px), camera x right / y down / z optical axis, rotated to the UTM grid frame with
geoloc.geometry.attitude.camera_to_world (frame enu, grid convergence gamma). The ray hits the DEM by fixed-point iteration on the
height (t = (C_z - DEM(P)) / -d_z), which converges when slope x tan(off-nadir angle) < 1; a ray whose height residual stays above
HEIGHT_TOL is marked invalid.
The forward check (project): cv2.projectPoints of a ground point gives its pixel; tests/test_synth_engine.py and `synth_engine check`
reproject the stored correspondences with it (residual ~0 by construction).
"""

from dataclasses import dataclass

import cv2
import numpy as np

from geoloc.geometry.attitude import camera_to_world

EXACT = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 200, 1e-14)
HEIGHT_TOL = 0.05                      # m: |P_z - DEM(P)| allowed after the iterations
ITERS = 30
STOP_M = 1e-4                          # a ray stops iterating once its height changes by less than this
_GRID_RAYS: dict = {}


@dataclass
class Camera:
    K: np.ndarray
    dist: np.ndarray                   # k1, k2, p1, p2, k3 (OpenCV order)
    width: int
    height: int

    @classmethod
    def from_row(cls, r, width=320, height=256) -> "Camera":
        K = np.array([[float(r["cam_fx"]), 0.0, float(r["cam_cx"])], [0.0, float(r["cam_fy"]), float(r["cam_cy"])], [0, 0, 1.0]])
        d = np.array([float(r["cam_k1"]), float(r["cam_k2"]), float(r["cam_p1"]), float(r["cam_p2"]), float(r["cam_k3"])])
        return cls(K, d, int(width), int(height))

    @property
    def centre(self) -> tuple:
        return self.width / 2.0, self.height / 2.0

    def as_dict(self) -> dict:
        return {"K": self.K.tolist(), "dist": self.dist.tolist(), "width": self.width, "height": self.height}


def cam_to_world(yaw: float, pitch: float, roll: float, gamma: float = 0.0) -> np.ndarray:
    """Camera -> UTM-grid ENU rotation of the official definition (columns = camera axes)."""
    return camera_to_world(yaw, pitch, roll, None, "enu", gamma)


def rays(cam: Camera, u, v) -> np.ndarray:
    """(N, 3) camera-frame ray directions (x, y, 1) of pixels (u, v), distortion removed exactly."""
    pts = np.stack([np.ravel(u), np.ravel(v)], -1).astype(np.float64).reshape(-1, 1, 2)
    n = cv2.undistortPointsIter(pts, cam.K, cam.dist, None, None, EXACT).reshape(-1, 2)
    return np.concatenate([n, np.ones((len(n), 1))], axis=1)


def grid_rays(cam: Camera, step: float) -> tuple:
    """(u, v, camera-frame rays (N, 3)) of pixel_grid(step), computed once per camera and step (the undistortion is the costly part)."""
    key = (cam.K.tobytes(), cam.dist.tobytes(), cam.width, cam.height, float(step))
    if key not in _GRID_RAYS:
        u, v = pixel_grid(cam.width, cam.height, step)
        _GRID_RAYS[key] = (u, v, rays(cam, u, v))
    return _GRID_RAYS[key]


def cast(cam: Camera, R: np.ndarray, C, u, v, dem, cam_rays: np.ndarray | None = None) -> tuple:
    """Ground points (N, 3) E, N, Z where the rays of pixels (u, v) meet the DEM, and a validity mask (ray downward, converged,
    inside the DEM). cam_rays: the precomputed rays(cam, u, v) (grid_rays)."""
    d = (rays(cam, u, v) if cam_rays is None else cam_rays) @ R.T      # world directions
    C = np.asarray(C, float)
    down = d[:, 2] < -1e-6
    dz = np.where(down, -d[:, 2], 1.0)
    z = np.full(len(d), float(dem.height(np.array([C[0]]), np.array([C[1]]))[0]))
    t = (C[2] - z) / dz
    act = np.flatnonzero(down)
    for _ in range(ITERS):                                             # fixed point on the height; converged rays drop out
        if not len(act):
            break
        Pa = C[None] + t[act, None] * d[act]
        za = dem.height(Pa[:, 0], Pa[:, 1])
        moved = ~(np.abs(za - z[act]) < STOP_M)                       # NaN (left the DEM) also stops below
        z[act], t[act] = za, (C[2] - za) / dz[act]
        act = act[moved & np.isfinite(za)]
    P = C[None] + t[:, None] * d
    zf = dem.height(P[:, 0], P[:, 1])
    ok = down & np.isfinite(zf) & (np.abs(P[:, 2] - zf) <= HEIGHT_TOL) & (t > 0)
    return P, ok


def place_camera(cam: Camera, R: np.ndarray, G, h_agl: float, dem, iters: int = 20) -> np.ndarray:
    """Camera centre (E, N, Z) at h_agl above the DEM under it whose image-centre ray meets the ground at G = (E, N)."""
    d = (rays(cam, *[np.array([c]) for c in cam.centre]) @ R.T)[0]
    if d[2] >= -1e-6:
        raise ValueError("the image-centre ray does not point down")
    gz = float(dem.height(np.array([G[0]]), np.array([G[1]]))[0])
    C = np.array([G[0], G[1], gz + h_agl])
    for _ in range(iters):
        s = (C[2] - gz) / -d[2]
        xy = np.array([G[0], G[1]]) - s * d[:2]
        C = np.array([xy[0], xy[1], float(dem.height(xy[:1], xy[1:])[0]) + h_agl])
    return C


def project(cam: Camera, R: np.ndarray, C, enz) -> np.ndarray:
    """Pixels (N, 2) of ground points enz (N, 3): the forward model (cv2.projectPoints with the distortion)."""
    Rw2c = R.T
    rvec, _ = cv2.Rodrigues(Rw2c)
    tvec = -Rw2c @ np.asarray(C, float)
    px, _ = cv2.projectPoints(np.asarray(enz, np.float64).reshape(-1, 1, 3), rvec, tvec, cam.K, cam.dist)
    return px.reshape(-1, 2)


def pixel_grid(width: int, height: int, step: float) -> tuple:
    """Pixel-centre coordinates (OpenCV) of a grid of cells of `step` px: (u (h, w), v (h, w)); step 0.5 = 2x supersampling."""
    nx, ny = int(round(width / step)), int(round(height / step))
    u = (np.arange(nx) + 0.5) * step - 0.5
    v = (np.arange(ny) + 0.5) * step - 0.5
    return np.meshgrid(u, v)


def sample_map(gray_map, E: np.ndarray, N: np.ndarray, ok: np.ndarray, gsd: float, margin_px: int = 4) -> tuple:
    """Values of the map at ground points (E, N) (arrays of one shape), read at gsd m/px with area averaging and interpolated bilinearly.
    Returns (uint8 image, valid bool) of the input shape."""
    e, n = E[ok], N[ok]
    if not len(e):
        return np.zeros(E.shape, np.uint8), np.zeros(E.shape, bool)
    left, right = e.min() - margin_px * gsd, e.max() + margin_px * gsd
    bottom, top = n.min() - margin_px * gsd, n.max() + margin_px * gsd
    w = gray_map.read((left, bottom, right, top), gsd_m=gsd, resampling="average")
    data = w.data[0].astype(np.float32)
    mx = ((E - left) / gsd - 0.5).astype(np.float32)
    my = ((top - N) / gsd - 0.5).astype(np.float32)
    img = cv2.remap(data, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    val = cv2.remap(w.valid.astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0.999
    val &= ok
    return np.clip(img + 0.5, 0, 255).astype(np.uint8), val


def ground_gsd(P: np.ndarray, shape: tuple) -> np.ndarray:
    """Ground distance (m) between horizontally adjacent grid points (shape (h, w)), NaN at the last column."""
    E, N = P[:, 0].reshape(shape), P[:, 1].reshape(shape)
    g = np.full(shape, np.nan)
    g[:, :-1] = np.hypot(np.diff(E, axis=1), np.diff(N, axis=1))
    return g


def render(cam: Camera, R: np.ndarray, C, dem, gray_map, supersample: int = 2, native_gsd: float = 0.0, gsd_quantile: float = 10.0):
    """The map as the camera sees it: (image (s H, s W) uint8 at the supersampled grid, valid, per-sub-pixel ground points (sH*sW, 3),
    the read GSD). The map is read at the `gsd_quantile` percentile of the sub-pixel ground spacing (>= native_gsd), so the
    finest part of the view is not aliased; area-downsample the result by `supersample` for the frame."""
    u, v, r = grid_rays(cam, 1.0 / supersample)
    P, ok = cast(cam, R, C, u, v, dem, r)
    g = ground_gsd(P, u.shape)
    fin = g[np.isfinite(g) & ok.reshape(u.shape)]
    gsd = max(float(native_gsd), float(np.percentile(fin, gsd_quantile))) if len(fin) else max(native_gsd, 1.0)
    img, val = sample_map(gray_map, P[:, 0].reshape(u.shape), P[:, 1].reshape(u.shape), ok.reshape(u.shape), gsd)
    return img, val, P, gsd


def downsample(img: np.ndarray, valid: np.ndarray, s: int) -> tuple:
    """Area-downsample by s; a pixel is valid when all its sub-pixels are."""
    if s == 1:
        return img, valid
    h, w = img.shape[0] // s, img.shape[1] // s
    out = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    ok = cv2.resize(valid.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) > 0.999
    return out, ok
