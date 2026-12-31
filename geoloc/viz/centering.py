"""Figures for query self-centring (notebooks/06_query_centering.ipynb; docs/COARSE.md
"Query centring").

    toy = toy_centering()                       # the 2-D example: vectors and scores
    plot_toy(ax_before, ax_after, toy)
    cells = centred_cells(fr_none, fr_self)     # one frame replayed without / with centring
    plot_centred_cells(axes, cells)             # PCA colours and per-cell cosine, before / after
"""

import numpy as np

from geoloc.coarse.query import center_cells
from geoloc.viz.coarse import cell_cosine, pca_rgb, plot_cells, plot_cosine, truth_cells


def _unit(x):
    x = np.asarray(x, float)
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def toy_centering() -> dict:
    """The 2-D example: tint (1, 0); query cells (1, +-0.3); lake cells (1, 0); true cells
    (0.2, +-1). Scores = mean cosine of the query cells with the place's cells."""
    q = _unit([[1, 0.3], [1, -0.3]])
    lake, truth = _unit([[1, 0.0], [1, 0.0]]), _unit([[0.2, 1.0], [0.2, -1.0]])
    qc = center_cells(q[None, None].astype(np.float32), np.ones((1, 1, 2), bool))[0, 0]

    def score(a, b):
        return float(np.mean(np.sum(a * b, axis=-1)))
    return {"tint": np.array([1.0, 0.0]), "query": q, "query_centred": qc, "lake": lake,
            "truth": truth,
            "scores": {"before": {"lake": score(q, lake), "truth": score(q, truth)},
                       "after": {"lake": score(qc, lake), "truth": score(qc, truth)}}}


def _arrows(ax, vecs, color, label, ls="-"):
    for i, v in enumerate(vecs):
        ax.annotate("", xy=v, xytext=(0, 0), arrowprops={"arrowstyle": "->", "color": color,
                                                         "lw": 2, "ls": ls})
    ax.plot([], [], color=color, ls=ls, lw=2, label=label)


def plot_toy(ax_before, ax_after, toy: dict | None = None):
    """Query cells (red), lake (blue) and true cells (green) before and after centring, with
    the two scores in the titles."""
    toy = toy or toy_centering()
    for ax, q, key in ((ax_before, toy["query"], "before"), (ax_after, toy["query_centred"], "after")):
        circle = np.linspace(0, 2 * np.pi, 100)
        ax.plot(np.cos(circle), np.sin(circle), color="0.85", lw=0.8)
        _arrows(ax, toy["lake"][:1], "C0", "lake (1, 0)")
        _arrows(ax, toy["truth"], "C2", "true place (0.2, ±1)")
        _arrows(ax, q, "C3", "query cells", ls="--")
        s = toy["scores"][key]
        ax.set_title(f"{key} centring: score at the lake {s['lake']:.3f}, at the truth "
                     f"{s['truth']:.3f}", fontsize="small")
        ax.set_xlim(-1.2, 1.2)
        ax.set_ylim(-1.2, 1.2)
        ax.set_aspect("equal")
        ax.axhline(0, color="0.9", lw=0.5)
        ax.axvline(0, color="0.9", lw=0.5)
        ax.legend(fontsize="x-small", loc="lower left")
    return ax_before, ax_after


def centred_cells(fr_none, fr_self) -> dict:
    """Query cells at the true placement before (fr_none) and after (fr_self) centring, the map
    cells under the truth, one shared PCA-RGB projection, and the per-cell cosines."""
    qb, vb, mf, mv, rb = truth_cells(fr_none)
    qa, va, _, _, ra = truth_cells(fr_self)
    rgb_b, rgb_a, rgb_m = pca_rgb([qb, qa, mf], [vb, va, mv])
    return {"rgb_before": rgb_b, "rgb_after": rgb_a, "rgb_map": rgb_m,
            "cos_before": cell_cosine(qb, vb, mf, mv), "cos_after": cell_cosine(qa, va, mf, mv),
            "rot_before": float(fr_none.q.offsets_deg[rb]), "rot_after": float(fr_self.q.offsets_deg[ra])}


def plot_centred_cells(axes, cells: dict):
    """axes (5,): query cells before / after (shared PCA colours), map cells at the truth,
    per-cell cosine before / after."""
    plot_cells(axes[0], cells["rgb_before"], f"query cells, no centring ({cells['rot_before']:+g}°)")
    plot_cells(axes[1], cells["rgb_after"], f"query cells, centred ({cells['rot_after']:+g}°)")
    plot_cells(axes[2], cells["rgb_map"], "map cells under the truth")
    plot_cosine(axes[3], cells["cos_before"], "cosine at the truth, before")
    return plot_cosine(axes[4], cells["cos_after"], "cosine at the truth, after")
