"""Inline config overrides (`-c key=value`): parsing, validation against the config, naming."""

import pytest

from geoloc.eval.benchmark import load_config
from geoloc.eval.overrides import (ENUMS, OverrideError, SPEED_ONLY, apply_overrides, format_overrides,
                                   override_tag, parse_spec, speed_only, variant_name)


@pytest.fixture(scope="module")
def cfg():
    return load_config("configs/default.yaml", dataset="thermal_uav")


@pytest.mark.parametrize("spec,expected", [
    ("coarse.search.backend=fft", ("coarse.search.backend", "fft")),
    ("verify.top_k=3", ("verify.top_k", 3)),
    ("coarse.query.m2_lambda=0.25", ("coarse.query.m2_lambda", 0.25)),
    ("coarse.query.stats_eps=1e-3", ("coarse.query.stats_eps", 0.001)),        # YAML 1.1 would say text
    ("coarse.cropTTA.enabled=true", ("coarse.cropTTA.enabled", True)),
    ("coarse.cropTTA.enabled=False", ("coarse.cropTTA.enabled", False)),
    ("coarse.levels_m=[8, 16]", ("coarse.levels_m", [8, 16])),
    ("coarse.query.m2_dims=null", ("coarse.query.m2_dims", None)),
    ("coarse.query.m2_dims=", ("coarse.query.m2_dims", None)),
    ("coarse.rotation={max_deg: 2, step_deg: 2}", ("coarse.rotation", {"max_deg": 2, "step_deg": 2})),
    (" verify.contrast = clahe ", ("verify.contrast", "clahe")),
])
def test_parse_spec_types(spec, expected):
    assert parse_spec(spec) == expected


@pytest.mark.parametrize("bad", ["coarse.search.backend", "=fft", "coarse..backend=fft", "coarse.a b=1",
                                 "1coarse=2", "coarse.levels_m=[8,"])
def test_parse_spec_rejects(bad):
    with pytest.raises(OverrideError):
        parse_spec(bad)


def test_apply_sets_nested_keys_without_touching_the_input(cfg):
    out, applied = apply_overrides(cfg, ["coarse.search.backend=fft", "features.engine=trt", "verify.top_k=3"])
    assert out["coarse"]["search"]["backend"] == "fft" and out["features"]["engine"] == "trt"
    assert out["verify"]["top_k"] == 3
    assert cfg["coarse"]["search"]["backend"] == "conv" and cfg["verify"]["top_k"] != 3     # input intact
    assert applied == [("coarse.search.backend", "fft"), ("features.engine", "trt"), ("verify.top_k", 3)]
    out["coarse"]["levels_m"].append(99)                                                     # deep copy
    assert 99 not in cfg["coarse"]["levels_m"]


def test_a_section_value_is_applied_key_by_key_and_validated(cfg):
    out, applied = apply_overrides(cfg, ["coarse.rotation={max_deg: 2, step_deg: 2}"])
    assert out["coarse"]["rotation"] == {"max_deg": 2, "step_deg": 2}
    assert [k for k, _ in applied] == ["coarse.rotation.max_deg", "coarse.rotation.step_deg"]
    with pytest.raises(OverrideError, match="unknown config key 'coarse.rotation.step'"):
        apply_overrides(cfg, ["coarse.rotation={step: 2}"])


def test_unknown_key_is_an_error_with_the_closest_keys(cfg):
    with pytest.raises(OverrideError) as e:
        apply_overrides(cfg, ["coarse.search.backen=fft"])
    msg = str(e.value)
    assert "unknown config key 'coarse.search.backen'" in msg and "coarse.search.backend" in msg
    with pytest.raises(OverrideError, match="closest valid keys: .*features.engine"):
        apply_overrides(cfg, ["feature.engine=trt"])
    with pytest.raises(OverrideError, match="unknown config key 'nonsense'"):
        apply_overrides(cfg, ["nonsense=1"])
    with pytest.raises(OverrideError, match="is a value, not a section"):
        apply_overrides(cfg, ["coarse.cell_m.x=1"])


def test_enum_like_keys_are_checked(cfg):
    with pytest.raises(OverrideError, match=r"'fast' is not valid; use one of conv \| fft"):
        apply_overrides(cfg, ["coarse.search.backend=fast"])
    with pytest.raises(OverrideError, match=r"torch \| trt"):
        apply_overrides(cfg, ["features.engine=onnx"])
    with pytest.raises(OverrideError, match="verify.matcher"):
        apply_overrides(cfg, ["verify.matcher=nope"])
    with pytest.raises(OverrideError, match="coarse.query.stats"):
        apply_overrides(cfg, ["coarse.query.stats=m3"])
    out, _ = apply_overrides(cfg, ["coarse.cropTTA.layouts=[corners, centre]"])      # each item checked
    assert out["coarse"]["cropTTA"]["layouts"] == ["corners", "centre"]
    with pytest.raises(OverrideError, match="'diagonal'"):
        apply_overrides(cfg, ["coarse.cropTTA.layouts=[corners, diagonal]"])
    assert "coarse.search.backend" in ENUMS and "features.engine" in ENUMS


def test_types_must_match_the_current_value(cfg):
    with pytest.raises(OverrideError, match="expected int .* got str 'abc'"):
        apply_overrides(cfg, ["verify.top_k=abc"])
    with pytest.raises(OverrideError, match="expected bool .* got int 1"):
        apply_overrides(cfg, ["coarse.search.fp16=1"])
    with pytest.raises(OverrideError, match="expected dict"):
        apply_overrides(cfg, ["coarse.search=3"])
    apply_overrides(cfg, ["coarse.query.m2_dims=64", "verify.rerank_factor=3"])        # int for a float is fine
    apply_overrides(cfg, ["coarse.query.m2_dims=null"])                                # null always allowed


def test_optional_key_that_the_default_config_lacks(cfg):
    assert "weights" not in cfg["verify"]["lightglue"]
    out, applied = apply_overrides(cfg, ["verify.lightglue.weights=minima"])
    assert out["verify"]["lightglue"]["weights"] == "minima" and applied == [("verify.lightglue.weights", "minima")]
    with pytest.raises(OverrideError, match="closest valid keys: verify.lightglue.weights"):
        apply_overrides(cfg, ["verify.lightglue.weight=minima"])


def test_speed_only_detection():
    assert speed_only([("coarse.search.backend", "fft"), ("features.engine", "trt")])
    assert not speed_only([("coarse.search.backend", "fft"), ("verify.top_k", 3)])
    assert not speed_only([])
    assert "coarse.search.backend" in SPEED_ONLY and "features.engine" in SPEED_ONLY
    assert "verify.top_k" not in SPEED_ONLY and "coarse.query.stats" not in SPEED_ONLY


def test_variant_names_and_the_override_cell():
    ap = [("coarse.search.backend", "fft"), ("features.engine", "trt")]
    assert variant_name("EXP-026", ap) == "EXP-026+fft+trt"
    assert variant_name("EXP-023", [("verify.top_k", 3)]) == "EXP-023+top_k=3"
    assert variant_name("EXP-009", [("coarse.cropTTA.enabled", False)]) == "EXP-009+no_enabled"
    assert override_tag([("coarse.levels_m", [8, 16])]) == "levels_m=8-16"
    assert override_tag([]) == "rerun"
    assert format_overrides(ap) == "coarse.search.backend=fft; features.engine=trt"
    assert format_overrides([("coarse.levels_m", [8, 16]), ("coarse.query.m2_dims", None)]) == \
        "coarse.levels_m=[8, 16]; coarse.query.m2_dims=null"
