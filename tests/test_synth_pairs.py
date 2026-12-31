"""Synthetic pairs (geoloc/synth/pairs.py): normalisation, the split lock, metrics (made-up files: no dataset)."""

import json

import cv2
import numpy as np
import pytest
import yaml

from geoloc.synth.pairs import (Sample, _sha, apply_h, corner_error, load_split, local_similarity, normalise_pair,
                                pose_auc, read_sample)


def rot_scale_shift(deg, s, tx, ty):
    t = np.radians(deg)
    return np.array([[s * np.cos(t), -s * np.sin(t), tx], [s * np.sin(t), s * np.cos(t), ty], [0, 0, 1.0]])


def sample(H, sid="a"):
    q = cv2.GaussianBlur(np.random.default_rng(0).integers(0, 255, (256, 320)).astype(np.uint8), (0, 0), 2)
    return Sample(sid, "T1_sat", "day", q, np.zeros((512, 512), np.uint8), H, 2.0)


@pytest.mark.parametrize("deg,s", [(0, 1.0), (137.0, 0.8), (-72.5, 1.3)])
def test_local_similarity_of_a_similarity(deg, s):
    sc, th = local_similarity(rot_scale_shift(deg, s, 40, -7), 160, 128)
    assert np.isclose(sc, s) and np.isclose(np.degrees(th), deg)


@pytest.mark.parametrize("deg,s", [(214.0, 1.15), (31.0, 0.7)])
def test_normalised_query_maps_to_ref_by_a_shift(deg, s):
    p = normalise_pair(sample(rot_scale_shift(deg, s, 250, 260)), rot_err_deg=0, scale_err=0)
    sc, th = local_similarity(p.H_n2r, *(np.array(p.query.shape[::-1]) / 2))
    assert np.isclose(sc, 1.0, atol=1e-6) and abs(np.degrees(th)) < 1e-6
    assert p.valid.any() and p.query.shape == p.valid.shape
    # the corners in normalised px land where the original corners land under H_q2r
    orig = np.array([[0, 0], [320, 0], [320, 256], [0, 256]], float)
    assert np.allclose(apply_h(p.H_n2r, p.corners), apply_h(rot_scale_shift(deg, s, 250, 260), orig))


def test_injected_error_is_seeded_bounded_and_shared():
    H = rot_scale_shift(80, 1.0, 250, 260)
    a, b = normalise_pair(sample(H, "x")), normalise_pair(sample(H, "x"))
    c = normalise_pair(sample(H, "y"))
    assert (a.rot_err_deg, a.scale_err) == (b.rot_err_deg, b.scale_err) != (c.rot_err_deg, c.scale_err)
    assert abs(a.rot_err_deg) <= 4 and abs(a.scale_err) <= 0.05
    sc, th = local_similarity(a.H_n2r, *(np.array(a.query.shape[::-1]) / 2))
    assert np.isclose(np.degrees(th), -a.rot_err_deg, atol=1e-6) and np.isclose(sc * (1 + a.scale_err), 1.0)


def test_corner_error_and_auc():
    H = rot_scale_shift(0, 1, 5, 0)
    c = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float)
    assert corner_error(H, np.eye(3), c) == pytest.approx(5.0) and corner_error(None, H, c) == np.inf
    auc = pose_auc([0.0, 0.0, np.inf, np.inf])
    assert auc["auc@3px"] == pytest.approx(0.5) and pose_auc([10.0])["auc@5px"] == 0.0


def test_load_split_checks_count_and_ids(tmp_path):
    root = tmp_path / "ds"
    for i, m in enumerate(["visloc01", "visloc11", "visloc11"]):
        d = root / "test" / "shard-0"
        d.mkdir(parents=True, exist_ok=True)
        meta = {"id": f"s{i}", "map": m, "kind": "T1_sat", "ref_gsd_m": 2.0, "H_q2r": np.eye(3).tolist()}
        (d / f"s{i}.json").write_text(json.dumps(meta))
        with open(root / "test" / "index.jsonl", "a") as f:
            f.write(json.dumps(meta) + "\n")
        cv2.imwrite(str(d / f"s{i}.q_ir_day.png"), np.zeros((4, 4), np.uint8))
        cv2.imwrite(str(d / f"s{i}.ref.jpg"), np.zeros((8, 8, 3), np.uint8))
    split = {"root": str(root), "roles": {"val": {"source": "test", "maps": ["visloc11"], "n": 2,
                                                  "ids_sha256": _sha(["s1", "s2"])}}}
    f = tmp_path / "split.yaml"
    f.write_text(yaml.safe_dump(split))
    df = load_split(f, "val")
    assert sorted(df["id"]) == ["s1", "s2"] and read_sample(df.iloc[0], "day").ref.shape == (8, 8)
    split["roles"]["val"]["ids_sha256"] = _sha(["s1", "s9"])
    f.write_text(yaml.safe_dump(split))
    with pytest.raises(ValueError, match="ids"):
        load_split(f, "val")
