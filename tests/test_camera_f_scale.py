"""serve.camera_f_scale (ported from analysis/calib-residuals 934a967): the camera model's cam_fx / cam_fy times the scale; absent = the row."""

import pytest

from geoloc.eval.overrides import apply_changes
from geoloc.serve import row as R


def test_camera_f_scale_row_and_config_key():
    r = R.parse_row({k: str(v) for k, v in {"filename": "a.png", "lat_sc": 1, "lon_sc": 2, "alt": 500, "yaw": 0, "pitch": 0, "roll": 0,
                                             "cam_fx": 200.0, "cam_fy": 202.0, "cam_cx": 160, "cam_cy": 128}.items()})
    assert R.scale_focal(r, 1.0) is r
    s = R.scale_focal(r, 0.985)
    assert s["cam_fx"] == pytest.approx(197.0) and s["cam_fy"] == pytest.approx(198.97) and r["cam_fx"] == 200.0
    K, _, K_new = R.lens_model(s, 320, 256)
    assert K[0, 0] == pytest.approx(197.0) and K_new[0, 0] == pytest.approx((197.0 + 198.97) / 2)
    with pytest.raises(ValueError):
        R.scale_focal(r, 0.0)
    cfg, applied = apply_changes({"serve": {"per_candidate_s": 2.5}}, {"serve.camera_f_scale": 0.985})
    assert cfg["serve"]["camera_f_scale"] == 0.985 and applied == [("serve.camera_f_scale", 0.985)]


def test_locator_camera_row_reads_the_config():
    from geoloc.serve.locator import Locator

    class Stub:
        serve = {"camera_f_scale": 0.985}
    r = {"cam_fx": 200.0, "cam_fy": 200.0}
    assert Locator.camera_row(Stub(), r)["cam_fx"] == pytest.approx(197.0)
    Stub.serve = {}
    assert Locator.camera_row(Stub(), r) is r
