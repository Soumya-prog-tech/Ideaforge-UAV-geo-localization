"""geoloc.viz.coarse and geoloc.eval.coarse_replay on a synthetic planted search (no encoder, no
map files): helpers compute the right things, every figure draws."""

import matplotlib

matplotlib.use("Agg")

from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from geoloc.coarse.query import QueryFeatures
from geoloc.coarse.search import coarse_search, correlate, nms_radius_cells
from geoloc.coarse.window import allowed_mask, placement_of_centre, read_window
from geoloc.eval.coarse_replay import Frame, pick_frames
from geoloc.eval.diagnostics import truth_diagnostics
from geoloc.viz import coarse as vc
from test_coarse import CCFG, CELL, centre_of_grid_placement, make_grid, planted_query

RCFG = {**CCFG, "diag_max_peaks": 1000, "diag_hit_m": 100.0}


@pytest.fixture(scope="module")
def frame():
    rng = np.random.default_rng(0)
    grid = make_grid(rng)
    n, y0, x0 = 7, 23, 31
    q0 = planted_query(grid, y0, x0, n, 1, 3, rng)
    S = n * 14
    canv = rng.integers(0, 255, (3, S, S, 3), dtype=np.uint8)
    vpx = np.zeros((3, S, S), bool)
    vpx[:, 20:80, 10:90] = True
    q = QueryFeatures(q0.features, q0.valid, q0.offsets_deg, canv, vpx, CELL, n, q0.footprint_m)
    e, nn = centre_of_grid_placement(y0, x0, n)
    prior = (float(e) + 200.0, float(nn) - 150.0)
    win = read_window(grid, prior, 600.0, n, 0.0)
    res = coarse_search(win, q, CCFG, 600.0, device="cpu")
    sc, ct = correlate(win.features, win.valid, q.features, q.valid, device="cpu")
    ok = allowed_mask(win, ct, q.valid.sum(axis=(1, 2)), n, 600.0, 0.5)
    truth = (float(e), float(nn))
    y, x = placement_of_centre(win, *truth, n)
    return Frame("f1", pd.Series({"agl": 300.0}), {}, CELL, canv[0], q, res,
                 np.where(ok, sc, -np.inf).astype(np.float32), truth_diagnostics(res, q, truth, RCFG),
                 truth, prior, (int(round(float(y))), int(round(float(x)))),
                 float(nms_radius_cells(q, CCFG, CELL)), 600.0, "prior_disc")


class FakeMap:
    def read(self, bounds, gsd_m):
        w = round((bounds[2] - bounds[0]) / gsd_m)
        return SimpleNamespace(data=np.full((3, w, w), 90, np.uint8))


def test_cell_helpers(frame):
    qf, qv, mf, mv, r = vc.truth_cells(frame)
    assert qf.shape == mf.shape and r == 1                     # the planted rotation
    cos = vc.cell_cosine(qf, qv, mf, mv)
    assert np.nanmin(cos) > 0.999                              # planted: query = map under truth
    assert np.isnan(cos[~(qv & mv)]).all()
    rgb = vc.pca_rgb([qf, mf], [qv, mv])
    assert rgb[0].shape == qf.shape[:2] + (3,)
    np.testing.assert_allclose(rgb[0][qv & mv], rgb[1][qv & mv], atol=1e-5)   # same colours
    assert np.nanmin(rgb[0]) >= 0 and np.nanmax(rgb[0]) <= 1


def test_heat_extent_and_km(frame):
    l, r, b, t = vc.heat_extent(frame.res)
    assert r - l == pytest.approx(frame.res.heat.shape[1] * CELL / 1e3)
    assert b - t == pytest.approx(frame.res.heat.shape[0] * CELL / 1e3)
    x, y = vc.to_km(frame.res.window, *frame.truth_en)
    assert l < x < r and t < y < b


def test_rotation_curves_peak_at_the_planted_rotation(frame):
    c = vc.rotation_curves(frame)
    assert set(c) == {"top-1", "truth"} and int(np.nanargmax(c["truth"])) == 1
    assert vc.outside_disc(frame) == []


def test_every_figure_draws(frame):
    fig, axes = vc.new_figure(6, 2)
    vc.plot_canvas(axes[0][0], frame.q.canvases[0], frame.q.valid_px[0], "canvas")
    vc.plot_rotations(axes[0][1:5], frame.q, chosen=1)
    vc.explain_cells(axes[1][:3], frame)
    vc.plot_heat(axes[1][3], frame)
    vc.plot_heat(axes[1][4], frame, zoom_km=0.3, centre="top1", extent_of=frame)
    vc.plot_score_hist(axes[1][5], frame)
    assert "rank 1" in axes[1][5].get_title() and len(axes[1][3].patches) >= 2
    plt.close(fig)
    fig, axes = vc.new_figure(6, 2)
    vc.gallery(axes, frame, FakeMap(), k=5)
    assert axes[0][-1].get_title().startswith("truth")
    plt.close(fig)
    fig, ax = plt.subplots()
    vc.plot_rotation_curves(ax, frame)
    assert len(ax.lines) == 2
    plt.close(fig)


def test_pick_frames():
    df = pd.DataFrame({
        "name": [f"f{i}" for i in range(8)],
        "gt_peak_rank": [1, 1, 4, 30, 50, 2, 1, 8],
        "gt_truth_z": [6.0, 5.0, 3.0, 2.5, -0.5, 1.0, 4.0, 0.2],
        "coarse_err_m": [10, 20, 400, 900, 2000, 300, 15, 700],
        "area": ["city2", "city2", "city3", "city2", "village2", "city2", "city2", "city3"],
        "day_night": ["day", "night", "night", "day", "night", "day", "night", "night"],
        "lat": [28.2, 28.2001, 28.3, 28.25, 28.1, 28.21, 28.24, 28.3],
        "lon": [113.0, 113.0001, 113.1, 113.05, 112.9, 113.01, 113.05, 113.1]})
    p = pick_frames(df).set_index("case")
    assert p.loc["success", "name"] in {"f0", "f1", "f6"}
    assert p.loc["rank2_10", "name"] in {"f2", "f5", "f7"}
    assert p.loc["rank_gt10_z2", "name"] == "f3" and p.loc["blind", "name"] == "f4"
    day, night = p.loc["pair_day", "name"], p.loc["pair_night", "name"]
    assert df.set_index("name").loc[[day, night], "area"].tolist() == ["city2", "city2"]
    assert df.set_index("name").loc[night, "day_night"] == "night"
    with pytest.raises(ValueError, match="truth-rank"):
        pick_frames(df.drop(columns="gt_truth_z"))


def test_zoomed_heat_keeps_labels_inside_the_axes(frame):
    """Peak numbers outside a zoom must be clipped, or bbox_inches='tight' grows the saved
    figure around them (notebook 04: empty margins, squashed panels)."""
    fig, ax = plt.subplots(figsize=(4, 4), layout="constrained")
    vc.plot_heat(ax, frame, zoom_km=0.05, centre="truth")
    assert all(t.get_clip_on() for t in ax.texts)
    fig.canvas.draw()
    tight = fig.get_tightbbox(fig.canvas.get_renderer())
    assert tight.width <= fig.bbox_inches.width + 0.5 and tight.height <= fig.bbox_inches.height + 0.5
    plt.close(fig)
