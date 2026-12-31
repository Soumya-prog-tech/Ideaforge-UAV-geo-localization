"""ideaforge loader pieces that need no dataset: frame preparation, camera config, held-out block choice."""

import numpy as np
import pandas as pd
import yaml

from geoloc.io.ideaforge import prepare_frame, raw_camera
from scripts.make_ideaforge_split import choose

CAM = yaml.safe_load(open("configs/cameras_ideaforge.yaml"))["cameras"]["IDEAFORGE_IR"]


def test_camera_config_hfov_matches_the_prepared_pinhole():
    K, dist, K_new = raw_camera(CAM)
    assert K_new[0, 0] == K_new[1, 1] == (K[0, 0] + K[1, 1]) / 2
    assert np.isclose(2 * np.degrees(np.arctan(CAM["width_px"] / 2 / K_new[0, 0])), CAM["hfov_deg"], atol=1e-3)
    assert (K_new[0, 2], K_new[1, 2]) == ((CAM["width_px"] - 1) / 2, (CAM["height_px"] - 1) / 2)


def test_prepare_frame_gives_a_stretched_uint8_frame_of_the_same_size():
    K, dist, K_new = raw_camera(CAM)
    raw = (20000 + 800 * np.random.default_rng(0).random((256, 320))).astype(np.uint16)   # ~1 % of the 16-bit range
    out = prepare_frame(raw, K, dist, K_new)
    assert out.dtype == np.uint8 and out.shape == (256, 320)
    assert out.min() == 0 and out.max() == 255                       # the 1-99 % stretch fills the range


def test_held_out_blocks_are_whole_groups_and_deterministic():
    rng = np.random.default_rng(1)
    meta = pd.DataFrame({"region_group": rng.choice([f"g{i}" for i in range(8)], 200),
                         "alt_band": rng.choice(["a", "b", "c"], 200)})
    (s1, combo1, n1, _), _ = choose(meta, 2)
    (s2, combo2, n2, _), _ = choose(meta, 2)
    assert combo1 == combo2 and n1 == n2 == int(meta.region_group.isin(combo1).sum())
    assert len(set(combo1)) == 2


def test_clahe_frames_use_their_own_folder_and_keep_the_full_range():
    from geoloc.io.ideaforge import image_folder
    assert image_folder({"images": {"method": "percentile"}}) == "images" and image_folder({}) == "images"
    assert image_folder({"images": {"method": "clahe"}}) == "images_clahe"
    K, dist, K_new = raw_camera(CAM)
    raw = (20000 + 800 * np.random.default_rng(0).random((256, 320))).astype(np.uint16)
    raw[0, 0] = 60000                                                # one hot pixel: the percentile stretch clips it, min..max does not
    clahe = prepare_frame(raw, K, dist, K_new, method="clahe", clahe={"clip": 2.0, "tile": 8})
    assert clahe.dtype == np.uint8 and clahe.shape == (256, 320) and clahe.std() > 20
    try:
        prepare_frame(raw, K, dist, K_new, method="sharpen")
    except ValueError as e:
        assert "percentile or clahe" in str(e)
    else:
        raise AssertionError("an unknown method must raise")


def test_fine_image_path_changes_only_the_fine_stage_frames():
    import pandas as pd
    from pathlib import Path
    from geoloc.eval.datasets import fine_image_path, image_path
    prof = {"image_root": "data/processed/ideaforge", "image_path_column": "path"}
    row = pd.Series({"path": "images/f001.png", "filename": "f001.png"})
    base = {"dataset": prof, "verify": {}}
    assert image_path(base, row) == Path("data/processed/ideaforge/images/f001.png")
    assert fine_image_path(base, row) == image_path(base, row)                               # option absent: unchanged
    assert fine_image_path({**base, "verify": {"frame_method": None}}, row) == image_path(base, row)
    on = {**base, "verify": {"frame_method": "clahe"}}
    assert fine_image_path(on, row) == Path("data/processed/ideaforge/images_clahe/f001.png")
    assert image_path(on, row) == Path("data/processed/ideaforge/images/f001.png")            # coarse / CropTTA frames untouched
    assert fine_image_path({**base, "verify": {"frame_method": "percentile"}}, row) == image_path(base, row)


def test_prepare_images_split_reads_only_that_splits_raw_frames(tmp_path, monkeypatch):
    from pathlib import Path
    import pandas as pd
    from geoloc.io import ideaforge as I
    names = [f"f{i}.png" for i in range(6)]
    meta = pd.DataFrame({"filename": names, "split": ["dev", "test"] * 3})
    meta.to_parquet(tmp_path / "meta.parquet")
    ds = {"paths": {"root": str(tmp_path / "raw"), "prepared": str(tmp_path / "prep")}, "images": {"method": "percentile"},
          "benchmark": {"meta": str(tmp_path / "meta.parquet")}}
    read, written = [], []
    monkeypatch.setattr(I, "read_metadata", lambda root: pd.DataFrame({"filename": names}))
    monkeypatch.setattr(I, "raw_camera", lambda cam, m=None: (None, None, None))
    monkeypatch.setattr(I.cv2, "imread", lambda p, f=None: (read.append(Path(p).name), np.zeros((4, 4), np.uint16))[1])
    monkeypatch.setattr(I.cv2, "imwrite", lambda p, im: written.append(str(p)))
    monkeypatch.setattr(I, "prepare_frame", lambda *a, **k: np.zeros((4, 4), np.uint8))
    n = I.prepare_images(ds, {}, split="dev", method="clahe")
    assert n == 3 and sorted(read) == ["f0.png", "f2.png", "f4.png"]                        # the test frames' pixels are never read
    assert all("/images_clahe/" in w for w in written)
