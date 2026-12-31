"""geoloc.viz.failure smoke tests on synthetic diagnosis outputs."""

import matplotlib

matplotlib.use("Agg")

from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from geoloc.viz import failure as vf


def test_hists_map_bars_spectrum_and_pairs():
    rng = np.random.default_rng(0)
    cos = {"q_night": rng.uniform(0.6, 0.9, 500), "m_night": rng.uniform(0.2, 0.7, 500)}
    fig, axes = plt.subplots(2, 3)
    vf.plot_cos_hists(axes[0][0], cos, "night")
    assert "thermal queries" in axes[0][0].get_legend().get_texts()[1].get_text()
    cm = rng.normal(size=(30, 40)).astype(np.float32)
    cm[:3] = np.nan
    vf.plot_direction_map(axes[0][1], cm, (0, 4, 3, 0))
    assert len(axes[0][1].images) == 1
    summary = pd.DataFrame([{"run": "prior", "day_night": "all", "group": g, "n": 10,
                             "low_texture": 0.5, "touches_nodata": 0.2, "water": 0.1, "any": 0.6}
                            for g in ("wrong top-1", "truth", "random allowed")])
    vf.plot_share_bars(axes[0][2], summary, "prior")
    assert len(axes[0][2].patches) == 3 * 4
    f = np.fft.rfftfreq(360)[1:]
    P = np.ones_like(f)
    P[np.argmin(np.abs(1 / f - 18))] = 50
    period, rel = vf.relative_power(np.stack([f, P]))
    assert period[np.argmax(rel)] == np.float64(1 / f[np.argmin(np.abs(1 / f - 18))])
    vf.plot_line_spectrum(axes[1][0], np.stack([f, P]), stride=18, tile=37, label="grid")
    assert len(axes[1][0].lines) == 3
    plt.close(fig)

    class FakeMap:
        def read(self, bounds, gsd_m, resampling="bilinear"):
            w = round((bounds[2] - bounds[0]) / gsd_m)
            return SimpleNamespace(data=np.full((3, w, w), 100, np.uint8))
    items = [{"e": 0.0, "n": 0.0, "te": 50.0, "tn": 50.0, "half_m": 10.0, "title": f"#{i}"}
             for i in range(5)]
    fig, axes = plt.subplots(4, 3)
    vf.crop_pairs(axes, items, FakeMap())
    assert axes[0][0].get_title() == "#0" and axes[1][0].get_title() == "truth"
    assert axes[2][1].get_title() == "#4" and axes[3][2].get_title() == ""
    plt.close(fig)
