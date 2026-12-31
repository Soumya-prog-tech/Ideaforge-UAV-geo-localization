"""Alignment check: finds a deliberate shift, writes the overlays."""

import cv2
import numpy as np

from geoloc.train.spectradino import alignment as A
from geoloc.train.spectradino.fake import make_ir500k


def test_residual_shift_is_small_for_registered_pairs_and_large_for_shifted(tmp_path):
    root = make_ir500k(tmp_path / "d", per_source=3, size=(256, 192))
    rgb = cv2.imread(str(root / "rgb" / "visdrone_0000.jpg"))[:, :, ::-1]
    ir = cv2.imread(str(root / "ir" / "visdrone_0000.jpg"), cv2.IMREAD_GRAYSCALE)
    dx, dy, resp = A.residual_shift(np.ascontiguousarray(rgb), ir)
    assert np.hypot(dx, dy) < 1.0
    M = np.float32([[1, 0, 9], [0, 1, 5]])
    moved = cv2.warpAffine(ir, M, (ir.shape[1], ir.shape[0]))
    dx2, dy2, _ = A.residual_shift(np.ascontiguousarray(rgb), moved)
    assert abs(dx2 - 9) < 1.5 and abs(dy2 - 5) < 1.5


def test_check_alignment_writes_overlays_and_flags(tmp_path):
    root = make_ir500k(tmp_path / "d", per_source=4, size=(256, 192))
    # misregister one source: shift all its IR images by 10 px
    for f in (root / "ir").glob("MSRS_*.jpg"):
        im = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        cv2.imwrite(str(f), cv2.warpAffine(im, np.float32([[1, 0, 10], [0, 1, 6]]), (im.shape[1], im.shape[0])))
    summ = A.check_alignment(root, tmp_path / "out", n_per_source=3, seed=0, flag_px=3.0)
    assert set(summ.index) == {"visdrone", "DUTUAV", "AVIID", "LLVIP", "FLIR", "MSRS"}
    assert list(summ.index[summ["flagged"]]) == ["MSRS"]
    assert len(list((tmp_path / "out" / "LLVIP").glob("*_checker.png"))) == 3
    assert (tmp_path / "out" / "alignment_summary.csv").exists()
