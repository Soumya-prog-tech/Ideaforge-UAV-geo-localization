"""The official attitude definition (ideaForge problem statement) as ONE function: camera -> world rotation.

Definition (given, not inferred):
- Attitude (yaw, pitch, roll), degrees: the body-to-world rotation from the FRD body axes (x front, y right, z down) to
  NED (x north, y east, z down), aerospace ZYX:      R_b2n = Rz(yaw) @ Ry(pitch) @ Rx(roll).
  yaw clockwise from north seen from above (nose to the east = +90); pitch positive = nose up; roll positive = right wing down.
- The camera is hard-mounted looking straight down (nadir at zero roll and pitch) and rotated -90 degrees about its optical
  axis, Rz(-90): image right = UAV left, image down = UAV front. So the image top points to the UAV rear: the compass
  direction of the image top is yaw + 180 (what the pipeline's `conventions.heading_offset_deg: 180` says).

Camera frame used by the rest of the code (geoloc.geometry.pose, geoloc.geometry.homography): x right, y down, z along the
optical axis (OpenCV), pixels with a corner origin. A camera-to-world rotation R_c2w has the camera axes as its COLUMNS; the
pipeline's R (world -> camera, `rotation_world_to_camera`) is its transpose (the camera axes are its ROWS).

    R_cam2world = R_b2n @ R_bs @ R_mount          R_mount = Rz(-90), R_bs = a small boresight rotation (default identity)

R_mount in numbers: its columns are the camera axes in FRD, x_cam = (0, -1, 0) (left), y_cam = (1, 0, 0) (front), z_cam = (0, 0, 1)
(down). R_bs = Rz(yaw_bs) @ Ry(pitch_bs) @ Rx(roll_bs) with `boresight` = (roll, pitch, yaw) in degrees, expressed in the BODY
frame, the same axes as the attitude angles; it is a property of the camera mount (config `camera.boresight_deg`).

World frames: "ned" (x north, y east, z down) and "enu" (x east, y north, z up: the pipeline's, UTM easting / northing). In UTM the
grid north differs from true north by the grid convergence gamma (positive east of the central meridian); the heading in the grid
is yaw - gamma, so for a UTM-grid frame the rotation is pre-multiplied by Rz(-gamma) (`grid_convergence_deg`). That is exactly how
the ideaforge meta builds phi1 (= yaw + 180 - gamma).

Use `rotation_world_to_camera_official` where the pipeline wants R; `camera_to_world` is the definition and the tested function.
"""

import numpy as np

from geoloc.geometry.pose import rot_x, rot_y


def rot_z(deg: float) -> np.ndarray:
    """Right-handed rotation about the z axis (counter-clockwise seen from +z; in NED, +z is down, so this is clockwise from above)."""
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


# camera axes written in FRD body coordinates, as columns: x_cam (image right) = UAV left, y_cam (image down) = UAV front, z_cam = down
R_MOUNT = rot_z(-90.0)
_NED_TO_ENU = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])


def body_to_ned(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """R_b2n = Rz(yaw) Ry(pitch) Rx(roll): FRD body -> NED (aerospace ZYX)."""
    return rot_z(yaw_deg) @ rot_y(pitch_deg) @ rot_x(roll_deg)


def boresight_rotation(boresight=None) -> np.ndarray:
    """R_bs from boresight = (roll, pitch, yaw) degrees (None / zeros: identity), in the body axes: Rz(yaw) Ry(pitch) Rx(roll)."""
    if boresight is None:
        return np.eye(3)
    roll, pitch, yaw = (float(x) for x in boresight)
    return rot_z(yaw) @ rot_y(pitch) @ rot_x(roll)


def camera_to_world(yaw_deg: float, pitch_deg: float, roll_deg: float, boresight=None, frame: str = "ned",
                    grid_convergence_deg: float = 0.0) -> np.ndarray:
    """Rotation camera -> world (columns = camera axes x right, y down, z optical axis, in world coordinates).

    frame "ned" (default): the definition, R_b2n @ R_bs @ R_mount. frame "enu": the same in (east, north, up). grid_convergence_deg:
    the UTM grid convergence at the image (0 = true north); the world is then the grid frame (heading = yaw - gamma). A point x_cam
    maps to the world by R @ x_cam."""
    if frame not in ("ned", "enu"):
        raise ValueError(f"frame must be ned or enu, got {frame!r}")
    R = rot_z(-float(grid_convergence_deg)) @ body_to_ned(yaw_deg, pitch_deg, roll_deg) @ boresight_rotation(boresight) @ R_MOUNT
    return R if frame == "ned" else _NED_TO_ENU @ R


def rotation_world_to_camera_official(yaw_deg: float, pitch_deg: float, roll_deg: float, boresight=None,
                                      grid_convergence_deg: float = 0.0) -> np.ndarray:
    """World (E, N, U; UTM grid) -> camera rotation of the official definition: the form `geoloc.geometry.pose.rotation_world_to_camera`
    returns (camera axes as rows), so it is a drop-in for the pipeline. Xc = R @ (Xw - C)."""
    return camera_to_world(yaw_deg, pitch_deg, roll_deg, boresight, "enu", grid_convergence_deg).T


def image_up_heading_deg(R_w2c: np.ndarray) -> float:
    """Compass heading (0 = north, clockwise) of the image top for a world -> camera rotation in ENU: the direction of -y_cam."""
    up = -R_w2c[1]
    return float(np.degrees(np.arctan2(up[0], up[1])) % 360.0)


def optical_axis_ground_offset(R_w2c: np.ndarray, agl: float) -> np.ndarray:
    """(E, N) offset from the point below the camera to where the optical axis meets flat ground, for a camera at height `agl`."""
    d = R_w2c[2]                                   # optical axis in the world
    if d[2] >= 0:
        raise ValueError("the optical axis does not point at the ground")
    return (agl / -d[2]) * d[:2]


# ---- config: the switches live in the camera dicts the pipeline already passes around ---------------------------------
def geometry_settings(cfg: dict) -> dict | None:
    """The attitude / height / fine-position switches of a run config, or None when none is set (the defaults: legacy attitude,
    no boresight, flat ground = height above take-off, anchor position). None keeps every camera dict, cache key and config hash
    exactly as before. Keys: geometry.attitude_model (legacy | official), camera.boresight_deg [roll, pitch, yaw], geometry.height
    (takeoff | dem_agl), geometry.dem (path), geometry.takeoff_height_m, fine.position (anchor | pnp), fine.pnp (dict)."""
    g, c, f = (cfg.get("geometry") or {}), (cfg.get("camera") or {}), (cfg.get("fine") or {})
    out = {}
    if g.get("attitude_model") not in (None, "legacy"):
        out["attitude_model"] = g["attitude_model"]
    bs = c.get("boresight_deg")
    if bs is not None and any(float(x) != 0.0 for x in bs):
        out["boresight_deg"] = [float(x) for x in bs]
    if g.get("height") not in (None, "takeoff"):
        out["height"] = g["height"]
        out["dem"] = g.get("dem")
        if g.get("dem_scope") not in (None, "all"):                     # absent / all: unchanged settings, cache keys and hashes
            out["dem_scope"] = g["dem_scope"]
    if g.get("takeoff_height_m") is not None:
        out["takeoff_height_m"] = float(g["takeoff_height_m"])
    if f.get("position") not in (None, "anchor"):
        out["fine"] = {"position": f["position"], "pnp": dict(f.get("pnp") or {})}
    if out.get("dem_scope") not in (None, "pnp"):
        raise ValueError(f"geometry.dem_scope must be all or pnp, got {out['dem_scope']!r}")
    if g.get("dem_scope") not in (None, "all") and out.get("height") != "dem_agl":
        raise ValueError("geometry.dem_scope needs geometry.height: dem_agl")
    if out.get("boresight_deg") and out.get("attitude_model") != "official":
        raise ValueError("camera.boresight_deg needs geometry.attitude_model: official (the boresight is defined on the official body frame)")
    if out.get("fine") and out["fine"]["position"] not in ("anchor", "pnp"):
        raise ValueError(f"fine.position must be anchor or pnp, got {out['fine']['position']!r}")
    pp = (out.get("fine") or {}).get("pnp", {}).get("principal_point")
    if pp is not None and pp not in ("legacy", "prepared"):              # geoloc.verify.pnp.PRINCIPAL_POINTS; checked here so a run fails at start
        raise ValueError(f"fine.pnp.principal_point must be legacy or prepared, got {pp!r}")
    pn = (out.get("fine") or {}).get("pnp", {})
    if "estimate_f" in pn and not isinstance(pn["estimate_f"], bool):
        raise ValueError(f"fine.pnp.estimate_f must be true or false, got {pn['estimate_f']!r}")
    if "sigma_f_frac" in pn and not (isinstance(pn["sigma_f_frac"], (int, float)) and not isinstance(pn["sigma_f_frac"], bool)
                                     and pn["sigma_f_frac"] > 0):
        raise ValueError(f"fine.pnp.sigma_f_frac must be a positive number, got {pn['sigma_f_frac']!r}")
    return out or None


def with_geometry(cameras: dict, cfg: dict) -> dict:
    """The cameras with the run's geometry switches under the key `_geometry` (read by geoloc.normalize.camera_pose and the fine stage).
    Unchanged (the same dicts) when no switch is set."""
    g = geometry_settings(cfg)
    return cameras if g is None else {k: {**v, "_geometry": g} for k, v in cameras.items()}
