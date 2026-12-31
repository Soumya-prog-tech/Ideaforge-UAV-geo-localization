"""Pure-geometry self-test of the PnP serve path (scripts/analysis/geometry_selftest.py, docs/analysis/geometry_selftest.md part 1).

Exact flat-ground points of the true pose (official attitude model, mount Rz(-90)) -> distorted pixels (cv2.projectPoints) -> the serve
path (row.lens_model undistortion, camera_pose, pnp_intrinsics, solve_pnp with the metadata attitude as prior). A reduced grid of the doc's sweep.

What the tests pin down (fix/pnp-centre-ippe, 2026-11-26):
- the solve is exact (error < 1 cm) when PnP's principal point and the pixels it gets share a convention: corner-origin pixels (what the serve
  path hands PnP: the matcher adds 0.5) with `legacy` (w/2, h/2), and OpenCV pixel-centre pixels with `prepared` ((w-1)/2, (h-1)/2);
- a mismatched pair is off by the 0.5 px principal-point offset, at most h * 0.5 * sqrt(2) / f;
- a 0.5 deg error of the prior attitude is removed by PnP (residual attitude < 0.02 deg, position < 1 cm);
- the 20 sweep cases where IPPE returns a non-finite solution (d1, nadir, yaw 90 deg; LinAlgError before the fix) solve with status ok.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

SPEC = importlib.util.spec_from_file_location("geometry_selftest", Path(__file__).resolve().parents[1] / "scripts/analysis/geometry_selftest.py")
G = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(G)

CASES = [(cam, alt, kind, t, yaw) for cam in G.CAMERAS for alt in (150.0, 2000.0) for yaw in (0.0, 200.0)
         for kind, t in (("roll", 0.0), ("roll", 15.0), ("pitch", 25.0), ("both", 15.0), ("both", 25.0))]
CONSISTENT = [("corner", "legacy"), ("centre", "prepared")]
MISMATCHED = [("corner", "prepared"), ("centre", "legacy")]


def _id(c):
    return f"{c[0]}-{int(c[1])}m-{c[2]}{int(c[3])}-yaw{int(c[4])}"


@pytest.mark.parametrize("px,pp", CONSISTENT)
@pytest.mark.parametrize("c", CASES, ids=_id)
def test_exact_when_pixels_and_principal_point_agree(c, px, pp):
    r = G.case(*c, err="none", pp=pp, px=px)
    assert r["status"] == "ok"
    assert r["roundtrip_px"] < 1e-5
    assert r["len"] < 0.01, r
    assert abs(r["dh_frac"]) < 1e-5
    assert r["att_res"] < 1e-3


@pytest.mark.parametrize("px,pp", MISMATCHED)
@pytest.mark.parametrize("c", CASES, ids=_id)
def test_mismatch_error_is_the_half_pixel_offset(c, px, pp):
    r = G.case(*c, err="none", pp=pp, px=px)
    cam = G.CAMERAS[c[0]]
    f = (cam["cam_fx"] + cam["cam_fy"]) / 2
    bound = c[1] * 0.5 * np.sqrt(2) / f
    assert r["status"] == "ok"
    assert r["len"] <= bound * 1.001 + 1e-3, (r["len"], bound)
    assert r["len"] >= (0.99 * bound if c[3] == 0 else 0.002), (r["len"], bound)    # and it is there (nadir: all of it; tilted, part goes into the attitude)


@pytest.mark.parametrize("err", ["roll", "pitch", "yaw"])
@pytest.mark.parametrize("c", [c for c in CASES if c[3] in (0.0, 25.0)], ids=_id)
def test_prior_attitude_error_is_corrected(c, err):
    r = G.case(*c, err=err, pp="legacy", px="corner")
    assert r["status"] == "ok"
    assert r["len"] < 0.01, r
    assert r["att_res"] < 0.02, r


# the 20 cases of the first sweep (geometry_selftest 812f279) where cv2.solvePnPGeneric IPPE returned a non-finite second solution and
# _ippe_starts raised LinAlgError; (alt, prior error, pixels, principal point), all d1, nadir, yaw 90 deg. 812f279's "serve" = centre pixels
# with legacy, its "k_new" = centre pixels with prepared.
IPPE_CASES = ([(a, e, "centre", "legacy") for a in (150.0, 1000.0) for e in ("none", "roll", "pitch", "yaw")]
              + [(a, e, "centre", "prepared") for a in (150.0, 500.0, 2000.0) for e in ("none", "roll", "pitch", "yaw")])


def test_ippe_case_list_has_20():
    assert len(IPPE_CASES) == 20


@pytest.mark.parametrize("alt,err,px,pp", IPPE_CASES, ids=lambda v: str(v))
def test_ippe_nonfinite_cases_solve(alt, err, px, pp):
    r = G.case("d1", alt, "roll", 0.0, 90.0, err=err, pp=pp, px=px)          # raised LinAlgError before the fix
    assert r["status"] == "ok"
    assert np.isfinite(r["len"])
    cam = G.CAMERAS["d1"]
    bound = alt * 0.5 * np.sqrt(2) / ((cam["cam_fx"] + cam["cam_fy"]) / 2)
    assert r["len"] < (0.01 if pp == "prepared" else bound * 1.001 + 1e-3)


def test_cameras_match_the_metadata():
    """The two cameras of the self-test are the ones in the metadata files (when the data is present)."""
    import pandas as pd
    for name, path in (("pokhran", "data/high_altitude_kit/metadata.csv"), ("d1", "data/d1/images/metadata.csv")):
        p = Path(__file__).resolve().parents[1] / path
        if not p.exists():
            continue
        m = pd.read_csv(p)
        for k in ("cam_fx", "cam_fy", "cam_cx", "cam_cy", "cam_k1", "cam_k2", "cam_k3", "cam_p1", "cam_p2"):
            assert m[k].nunique() == 1 and np.isclose(m[k].iloc[0], G.CAMERAS[name][k], rtol=0, atol=1e-9), (name, k)
