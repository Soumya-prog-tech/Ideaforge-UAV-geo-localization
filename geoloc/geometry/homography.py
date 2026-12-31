"""Ground-plane homographies, the image-centre ground point and the top-down normalisation.

Ground: the plane U = 0 under the camera, points (E, N) in UTM metres. Camera centre
C = (E, N, AGL). Pixels: continuous (x, y), corner origin. See docs/GEOMETRY.md.
"""

from dataclasses import dataclass

import numpy as np
from rasterio import Affine


def apply_homography(H: np.ndarray, pts) -> np.ndarray:
    """Map Nx2 points through H (with the perspective divide). Returns Nx2."""
    pts = np.atleast_2d(np.asarray(pts, float))
    q = np.c_[pts, np.ones(len(pts))] @ H.T
    return q[:, :2] / q[:, 2:3]


def ground_to_image_homography(K: np.ndarray, R: np.ndarray, C) -> np.ndarray:
    """H_img<-ground: ground (E, N) on U = 0 -> image pixel (x, y).

    A ground point X = (E, N, 0) projects to K R (X - C) = K [r1 r2 t] (E, N, 1) with t = -R C,
    where r1, r2 are the first two columns of R.
    """
    C = np.asarray(C, float)
    t = -R @ C
    return K @ np.column_stack([R[:, 0], R[:, 1], t])


def image_to_ground_homography(K: np.ndarray, R: np.ndarray, C) -> np.ndarray:
    """H_ground<-img: image pixel (x, y) -> ground (E, N). Inverse of the above."""
    return np.linalg.inv(ground_to_image_homography(K, R, C))


def pixel_ray_ground_point(K: np.ndarray, R: np.ndarray, C, x: float, y: float) -> np.ndarray:
    """Where the ray through pixel (x, y) hits the ground plane U = 0. Returns (E, N).

    Raises if the ray points at or above the horizon (it never reaches the ground).
    """
    C = np.asarray(C, float)
    d = R.T @ np.linalg.solve(K, [x, y, 1.0])  # ray direction in world coordinates
    if d[2] >= 0:
        raise ValueError(f"pixel ({x}, {y}) looks at or above the horizon")
    s = -C[2] / d[2]
    return (C + s * d)[:2]


def image_centre_ground_point(K: np.ndarray, R: np.ndarray, C, width: int, height: int):
    """Ground point (E, N) seen at the image centre (W/2, H/2): the answer we must output."""
    return pixel_ray_ground_point(K, R, C, width / 2, height / 2)


def ground_footprint(K: np.ndarray, R: np.ndarray, C, width: int, height: int) -> np.ndarray:
    """Ground points (E, N) of the four image corners, in the order TL, TR, BR, BL. (4, 2)."""
    corners = [(0, 0), (width, 0), (width, height), (0, height)]
    return np.array([pixel_ray_ground_point(K, R, C, x, y) for x, y in corners])


@dataclass
class NormalisedView:
    """Result of `normalisation_homography`.

    H:          original image pixel -> output pixel (corner-origin convention; use to_cv2 for OpenCV)
    size:       (W_out, H_out) of the output raster in pixels
    centre_px:  output pixel (x, y) where the anchor ground point lands (the image-centre point,
                or the point below the camera: see `normalisation_homography`)
    centre_en:  that ground point (E, N) in UTM metres
    gsd_m:      output metres per pixel
    transform:  rasterio Affine: output pixel (x, y) -> (E, N); north up, east right
    """
    H: np.ndarray
    size: tuple[int, int]
    centre_px: tuple[float, float]
    centre_en: tuple[float, float]
    gsd_m: float
    transform: Affine


def normalisation_homography(K: np.ndarray, R: np.ndarray, C, width: int, height: int,
                             gsd_m: float, size: tuple[int, int] | None = None,
                             anchor: str = "look") -> NormalisedView:
    """Homography from the original image to a top-down, north-up raster at `gsd_m` m/px.

    The anchor ground point lands at the middle of the output, (W_out/2, H_out/2): anchor "look" =
    the image-centre ground point, "nadir" = the point straight below the camera, C[:2]. They are
    the same for a nadir camera; for a tilted one "nadir" is the camera position (what the
    competition scores), and the footprint sits off-centre in the raster.
    If `size` is None the output is the smallest even-sized box, symmetric about the anchor,
    that holds the whole ground footprint.
    """
    if anchor not in ("look", "nadir"):
        raise ValueError(f"anchor must be 'look' or 'nadir', got {anchor!r}")
    H_gi = image_to_ground_homography(K, R, C)
    if anchor == "look":
        ce, cn = image_centre_ground_point(K, R, C, width, height)
    else:
        ce, cn = float(C[0]), float(C[1])
    if size is None:
        g = ground_footprint(K, R, C, width, height)
        half_w = np.max(np.abs(g[:, 0] - ce)) / gsd_m
        half_h = np.max(np.abs(g[:, 1] - cn)) / gsd_m
        size = (2 * int(np.ceil(half_w)), 2 * int(np.ceil(half_h)))
    cu, cv = size[0] / 2, size[1] / 2
    transform = Affine(gsd_m, 0.0, ce - cu * gsd_m, 0.0, -gsd_m, cn + cv * gsd_m)
    A = np.array(transform).reshape(3, 3)  # output pixel -> ground, as a 3x3 matrix
    H = np.linalg.inv(A) @ H_gi
    return NormalisedView(H / H[2, 2], (int(size[0]), int(size[1])), (cu, cv),
                          (float(ce), float(cn)), gsd_m, transform)


def to_cv2(H: np.ndarray) -> np.ndarray:
    """Convert H from our corner-origin pixels to OpenCV's (pixel centres at integers).

    x_cv = x - 0.5 on both sides, so H_cv = T(-0.5) @ H @ T(+0.5).
    """
    T = lambda d: np.array([[1.0, 0.0, d], [0.0, 1.0, d], [0.0, 0.0, 1.0]])
    return T(-0.5) @ H @ T(0.5)


@dataclass
class HomographyParts:
    """H = [[Rot(rotation) @ [[scale_x, shear], [0, scale_y]], translation], [perspective, 1]] form.

    rotation_deg > 0 is clockwise on screen (image y points down). reflection = det < 0.
    """
    rotation_deg: float
    scale_x: float
    scale_y: float
    shear: float
    translation: tuple[float, float]
    perspective: tuple[float, float]
    reflection: bool


def decompose_homography(H: np.ndarray) -> HomographyParts:
    """Split H into rotation, scale, shear, translation and perspective parts.

    With H scaled so H[2,2] = 1 and written [[A, t], [v^T, 1]]:
        H = [[M, t], [0, 1]] @ [[I, 0], [v^T, 1]],  M = A - t v^T
    and M = Rot(a) @ [[sx, k], [0, sy]] (a QR-style factorisation with sx > 0).
    """
    H = np.asarray(H, float) / H[2, 2]
    A, t, v = H[:2, :2], H[:2, 2], H[2, :2]
    M = A - np.outer(t, v)
    reflection = bool(np.linalg.det(M) < 0)
    a = np.arctan2(M[1, 0], M[0, 0])
    c, s = np.cos(a), np.sin(a)
    U = np.array([[c, s], [-s, c]]) @ M  # Rot(-a) @ M: upper triangular
    return HomographyParts(float(np.degrees(a)), float(U[0, 0]), float(U[1, 1]),
                           float(U[0, 1]), (float(t[0]), float(t[1])),
                           (float(v[0]), float(v[1])), reflection)
