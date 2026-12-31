"""Shared Plotly charts of the app: one clean template (transparent: the card colour shows through; bench/ui/theme.py recolours ink and grid
for dark mode), axis titles with units, numbers in a monospace font, the outcome colours of bench/analysis/causes.py. Every function takes
tables bench/analysis/ computed and returns a figure (it only draws); customdata carries what a click opens (a frame or a run)."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

from bench.analysis import altitude as AL
from bench.analysis import causes as C

MONO = "JetBrains Mono, SFMono-Regular, Menlo, Consolas, monospace"
SANS = "Inter, system-ui, -apple-system, Segoe UI, sans-serif"
INK, MUTED, GRID, BLUE, ORANGE, GREEN, RED = "#111827", "#6B7280", "#E5E7EB", "#1D4ED8", "#F59E0B", "#16A34A", "#B91C1C"
PLACEHOLDER = "#E5E7EB"
ON_IMAGE = "#0A0A0A"        # ink drawn on map pictures: not INK, so dark mode (bench/ui/theme.py) leaves it dark on the white candidate dots

pio.templates["bench"] = go.layout.Template(layout=go.Layout(
    font=dict(family=SANS, size=12, color=INK), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    xaxis=dict(automargin=True, gridcolor=GRID, linecolor="#D1D5DB", zeroline=False, tickfont=dict(family=MONO, size=11), title=dict(font=dict(size=12, color=MUTED))),
    yaxis=dict(automargin=True, gridcolor=GRID, linecolor="#D1D5DB", zeroline=False, tickfont=dict(family=MONO, size=11), title=dict(font=dict(size=12, color=MUTED))),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(size=11)), margin=dict(l=64, r=16, t=40, b=56),
    hoverlabel=dict(font=dict(family=MONO, size=11), bgcolor="white"), colorway=[BLUE, ORANGE, "#6B7280", "#93C5FD", RED]))
pio.templates.default = "bench"


def _h(fig, height):
    fig.update_layout(height=height)
    return fig


# ------------------------------------------------------------------------------------------------------- lost points

def points_bar(df: pd.DataFrame, total_frames: int) -> go.Figure:
    """One horizontal bar of 10 x frames: the earned points, then one segment per cause (customdata = cause key)."""
    bc = C.by_cause(df)
    earned = float(df.points.clip(lower=None).sum())
    fig = go.Figure()
    fig.add_bar(y=[""], x=[max(earned, 0)], orientation="h", marker_color=BLUE, name="Earned", customdata=[["right"]],
                hovertemplate="Earned: %{x:.0f} points<extra></extra>")
    for r in bc.itertuples():
        fig.add_bar(y=[""], x=[r.lost], orientation="h", marker_color=C.colour(r.cause), name=r.label, customdata=[[r.cause]],
                    hovertemplate=f"{r.label}: {r.frames} frames, %{{x:.0f}} points lost<extra></extra>")
    fig.update_layout(barmode="stack", showlegend=False, margin=dict(l=0, r=0, t=0, b=0), bargap=0, dragmode=False)
    fig.update_xaxes(visible=False, range=[0, 10 * total_frames])
    fig.update_yaxes(visible=False)
    return _h(fig, 46)


def lost_per_experiment(items: list[tuple[str, str, pd.DataFrame]]) -> go.Figure:
    """items: (experiment, run_id, enriched frames). One stacked horizontal bar each, by cause; customdata = (run_id, cause)."""
    fig = go.Figure()
    names = [e for e, _, _ in items]
    lost = [C.by_cause(df).set_index("cause") for _, _, df in items]
    for key in C.LOSS_ORDER:
        xs = [float(b.lost.get(key, 0.0)) for b in lost]
        cd = [[rid, key, int(b.frames.get(key, 0))] for (_, rid, _), b in zip(items, lost)]
        if any(xs):
            fig.add_bar(y=names, x=xs, orientation="h", name=C.label(key), marker_color=C.colour(key), customdata=cd,
                        hovertemplate="%{y}: " + C.label(key) + ", %{customdata[2]} frames, %{x:.0f} points<extra></extra>")
    fig.update_layout(barmode="stack", margin=dict(l=130))
    fig.update_xaxes(title_text="points lost (of 10 × frames)")
    fig.update_yaxes(autorange="reversed")
    return _h(fig, 90 + 42 * len(items))


# ---------------------------------------------------------------------------------------------------------- leaderboard

def score_axis(fig, values, axis: str = "y", pad: float = 0.03, from_zero: bool = False, **kw) -> tuple[float, float]:
    """Set a score axis: from 0 (or near the lowest value, in steps of 0.05) to just above the highest, never above 1.0. Returns the range."""
    v = np.asarray([x for x in np.ravel(values) if x is not None and np.isfinite(x)], float)
    lo = 0.0 if from_zero or not len(v) else max(0.0, np.floor((v.min() - pad) * 20) / 20)
    hi = 1.0 if not len(v) else min(1.0, np.ceil((v.max() + pad) * 20) / 20)
    hi = max(hi, min(1.0, lo + 0.05))
    (fig.update_yaxes if axis == "y" else fig.update_xaxes)(range=[lo, hi], **kw)
    return lo, hi


def score_dots(df: pd.DataFrame, base_score: float | None) -> tuple[go.Figure, str]:
    """Accuracy per experiment as a dot with its 95 % bootstrap interval (columns lo, hi; NaN = no bundle) and a dashed baseline line. Dots, not
    bars: the axis may start above 0 to show small gaps, and a bar on a non-zero baseline would exaggerate them. Returns (figure, axis note)."""
    colours = [BLUE if r.is_base else "#60A5FA" for r in df.itertuples()]
    err = dict(type="data", symmetric=False, array=(df.hi - df.accuracy_score).to_numpy(float),
               arrayminus=(df.accuracy_score - df.lo).to_numpy(float), color=INK, thickness=1.4, width=8)
    fig = go.Figure(go.Scatter(x=df.label, y=df.accuracy_score, mode="markers+text", marker=dict(color=colours, size=13, line=dict(color="white", width=1)),
                               error_y=err, customdata=df[["run_id"]].to_numpy(), text=[f"{v:.3f}" for v in df.accuracy_score],
                               textposition="middle right", textfont=dict(family=MONO, size=11), cliponaxis=False,
                               hovertemplate="%{x}<br>score %{y:.3f}<extra></extra>"))
    if base_score is not None and np.isfinite(base_score):
        fig.add_hline(y=base_score, line_dash="dash", line_color=BLUE, line_width=1, annotation_text=f"baseline {base_score:.3f}",
                      annotation_position="top right", annotation_font=dict(color=BLUE, size=11))
    lo, _ = score_axis(fig, np.r_[df.lo.to_numpy(float), df.hi.to_numpy(float), df.accuracy_score.to_numpy(float), [base_score or np.nan]],
                       title_text="accuracy score")
    fig.update_xaxes(title_text="experiment")
    return _h(fig, 340), (f"The y axis starts at {lo:.2f}, not 0, to show small gaps." if lo > 0 else "")


# --------------------------------------------------------------------------------------------------------------- trends

def score_vs_time(df: pd.DataFrame, x: str, frontier: pd.Series, limit: float | None) -> go.Figure:
    fig = go.Figure()
    other = ~frontier
    fig.add_scatter(x=df.loc[other, x], y=df.loc[other, "accuracy_score"], mode="markers", marker=dict(color="#CBD5E1", size=10),
                    name="run", customdata=df.loc[other, ["run_id", "experiment"]].to_numpy(),
                    hovertemplate="%{customdata[1]}<br>%{x:.2f} s · %{y:.3f}<extra></extra>")
    f = df[frontier].sort_values(x)
    fig.add_scatter(x=f[x], y=f.accuracy_score, mode="lines+markers+text", marker=dict(color=BLUE, size=11), line=dict(color=BLUE, width=1, dash="dot"),
                    text=[f"{e} · {s:.3f}" for e, s in zip(f.experiment, f.accuracy_score)], textposition="top right",
                    name="best score for the time", customdata=f[["run_id", "experiment"]].to_numpy(),
                    hovertemplate="%{customdata[1]}<br>%{x:.2f} s · %{y:.3f}<extra></extra>")
    if limit:
        fig.add_vline(x=limit, line_color=RED, line_dash="dash", annotation_text="30 s limit", annotation_font_color=RED)
    fig.update_xaxes(title_text=("median" if x == "median_s" else "max") + " seconds per frame", rangemode="tozero")
    score_axis(fig, df.accuracy_score, title_text="accuracy score")
    return _h(fig, 330)


def best_so_far(b: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_scatter(x=pd.to_datetime(b.date), y=b.score, mode="markers", marker=dict(color="#CBD5E1", size=8), name="every run",
                    customdata=b[["run_id", "experiment"]].to_numpy(), hovertemplate="%{customdata[1]} · %{y:.3f}<extra></extra>")
    fig.add_scatter(x=pd.to_datetime(b.date), y=b.best, mode="lines", line=dict(color=BLUE, shape="hv", width=2), name="best so far",
                    hoverinfo="skip")
    s = b[b.step]
    fig.add_scatter(x=pd.to_datetime(s.date), y=s.best, mode="markers+text", marker=dict(color=BLUE, size=9),
                    text=[f"{e} · {v:.3f}" for e, v in zip(s.experiment, s.best)], textposition="top left", showlegend=False,
                    customdata=s[["run_id", "experiment"]].to_numpy(), hovertemplate="%{customdata[1]} beat the best: %{y:.3f}<extra></extra>")
    date_axis(fig, pd.to_datetime(b.date))
    score_axis(fig, b.score, title_text="accuracy score")
    return _h(fig, 330)


DAY_MS = 86_400_000


def date_axis(fig, dates: pd.Series) -> None:
    """A date axis padded to whole days (midnight before the first run to midnight after the last) with ticks at least a day apart."""
    if not len(dates):
        return
    lo, hi = dates.min().normalize(), dates.max().normalize() + pd.Timedelta(days=1)
    days = max((hi - lo).days, 1)
    step = max(1, int(np.ceil(days / 10)))
    fig.update_xaxes(title_text="date", range=[lo, hi], dtick=step * DAY_MS, tick0=lo, tickformat="%d %b", hoverformat="%d %b %H:%M")


# ------------------------------------------------------------------------------------------------------------------ run

def funnel_bars(f: pd.DataFrame) -> go.Figure:
    shades = ["#D1D5DB", "#93C5FD", "#60A5FA", "#3B82F6", "#2563EB", BLUE]
    fig = go.Figure(go.Bar(y=f.stage, x=f.pct, orientation="h", marker_color=shades[:len(f)], cliponaxis=False,
                           text=[f"{n} · {p:.1f} %" for n, p in zip(f.frames, f.pct)], textposition="outside",
                           textfont=dict(family=MONO, size=11), hovertemplate="%{y}: %{x:.1f} %<extra></extra>"))
    fig.update_yaxes(autorange="reversed", tickfont=dict(family=SANS, size=12))
    fig.update_xaxes(range=[0, 100], title_text="% of frames", tickvals=[0, 25, 50, 75, 100])
    fig.update_layout(margin=dict(r=110))
    return _h(fig, 290)


def outcome_bands(b: pd.DataFrame) -> go.Figure:
    col = [BLUE, "#93C5FD", "#93C5FD", "#93C5FD", RED, "#9CA3AF"]
    fig = go.Figure(go.Bar(x=[f"{l}<br>{p:+d}" if p else f"{l}<br>0" for l, p in zip(b.band, b.points_each)], y=b.frames, marker_color=col,
                           text=b.frames, textposition="outside", textfont=dict(family=MONO), cliponaxis=False,
                           customdata=b[["points"]].to_numpy(), hovertemplate="%{x}: %{y} frames, %{customdata[0]:+.0f} points<extra></extra>"))
    fig.update_yaxes(title_text="frames", range=[0, max(b.frames.max(), 1) * 1.15])
    return _h(fig, 290)


def outcome_mix(df: pd.DataFrame, by: str, x_title: str = "altitude bin (m)", unit: str = " m") -> go.Figure:
    """100 % stacked outcome bars per bin of `by` (empty bins left out)."""
    t, pct = C.outcome_shares(df, by)
    fig = go.Figure()
    for k, (lab, col) in C.OUTCOMES.items():
        if k in pct:
            fig.add_bar(x=[str(i) for i in pct.index], y=pct[k], name=lab, marker_color=col, customdata=t[k].to_numpy()[:, None],
                        hovertemplate="%{x}" + unit + ": " + lab + " %{customdata[0]} frames (%{y:.0f} %)<extra></extra>")
    fig.update_layout(barmode="stack")
    fig.update_yaxes(title_text="% of frames in the bin", range=[0, 100])
    fig.update_xaxes(title_text=x_title, type="category")
    n = t.sum(axis=1)
    for i, v in zip(pct.index, n):
        fig.add_annotation(x=str(i), y=100, text=f"n={int(v)}", showarrow=False, yanchor="bottom", font=dict(size=10, color=MUTED))
    return _h(fig, 320)


def error_vs_altitude(df: pd.DataFrame) -> go.Figure:
    """Error in metres of every frame with a position, against altitude, over the 1 / 4 / 8 sigma curves (bench.analysis.altitude.sigma_curve)."""
    d = df[df.has_position.astype(bool)]
    fig = go.Figure()
    if len(d):
        a, sig = AL.sigma_curve(df.alt, df.f_px)
        for k, dash in ((8, "dot"), (4, "dash"), (1, "solid")):
            fig.add_scatter(x=a, y=k * sig, mode="lines", line=dict(color="#9CA3AF", dash=dash, width=1), name=f"{k}σ", hoverinfo="skip",
                            showlegend=False)
            fig.add_annotation(x=a[-1], y=np.log10(k * sig[-1]), text=f"{k}σ", showarrow=False, xanchor="left", font=dict(size=10, color=MUTED))
    for k, (lab, col) in C.OUTCOMES.items():
        s = d[d.outcome == k]
        if len(s):
            fig.add_scatter(x=s.alt, y=s.err_m.clip(lower=0.5), mode="markers", marker=dict(color=col, size=6, opacity=0.8), name=lab,
                            customdata=s[["filename"]].to_numpy(), hovertemplate="%{customdata[0]}<br>%{x:.0f} m · error %{y:.1f} m<extra></extra>")
    fig.update_yaxes(type="log", title_text="error (m, log)")
    fig.update_xaxes(title_text="altitude (m)")
    return _h(fig, 320)


def funnel_by_bin(g: pd.DataFrame, by: str) -> go.Figure:
    fig = go.Figure()
    for col, lab, c in (("coarse_top50", "coarse top 50", "#6B7280"), ("cfog_top10", "CFOG top 10", "#9CA3AF"),
                        ("most_inliers_truth", "most inliers = truth", "#60A5FA"), ("answered", "answered", ORANGE), ("within_1s", "within 1σ", BLUE)):
        fig.add_scatter(x=g[by].astype(str), y=g[col], mode="lines+markers", name=lab, line=dict(color=c))
    fig.update_yaxes(title_text="% of frames in the bin", range=[0, 105])
    fig.update_xaxes(title_text="altitude bin (m)")
    return _h(fig, 300)


def time_by_bin(g: pd.DataFrame, by: str) -> go.Figure:
    fig = go.Figure()
    fig.add_bar(x=g[by].astype(str), y=g.median_s, name="median s", marker_color="#93C5FD")
    fig.add_scatter(x=g[by].astype(str), y=g.max_s, mode="markers", name="max s", marker=dict(color=INK, size=9, symbol="line-ew-open"))
    fig.add_hline(y=30, line_color=RED, line_dash="dash", annotation_text="30 s", annotation_font_color=RED)
    fig.update_yaxes(title_text="seconds per frame", rangemode="tozero")
    fig.update_xaxes(title_text="altitude bin (m)")
    return _h(fig, 300)


def count_by_bin(g: pd.DataFrame, by: str, col: str, title: str) -> go.Figure:
    fig = go.Figure(go.Bar(x=g[by].astype(str), y=g[col], marker_color=ORANGE, text=g[col].astype(int), textposition="outside", cliponaxis=False))
    fig.update_yaxes(title_text=title, range=[0, max(g[col].max(), 1) * 1.15])
    fig.update_xaxes(title_text="altitude bin (m)")
    return _h(fig, 300)


# ----------------------------------------------------------------------------------------------------------------- gate

def gate_curve(curve: pd.DataFrame, pts: dict) -> go.Figure:
    fig = go.Figure()
    fig.add_scatter(x=100 * curve.answered_share, y=curve.score, mode="lines", line=dict(color="#9CA3AF"), name="sweep the cut-off",
                    customdata=curve[["cutoff"]].to_numpy(), hovertemplate="answer %{x:.1f} % · score %{y:.3f}<br>cut-off %{customdata[0]:.3f}<extra></extra>")
    where = {"now": "middle left", "perfect": "top left", "all": "bottom left"}
    for key, lab, col, sym in (("now", "Now", BLUE, "circle"), ("perfect", "Perfect gate", ORANGE, "star"), ("all", "Answer all", "#6B7280", "square")):
        x, y = pts[key]
        fig.add_scatter(x=[100 * x], y=[y], mode="markers+text", marker=dict(color=col, size=12, symbol=sym), text=[f"{lab} · {100 * x:.1f} % · {y:.3f}"],
                        textposition=where[key], textfont=dict(color=col, size=11), name=lab, showlegend=False)
    fig.update_xaxes(title_text="% of frames answered")
    score_axis(fig, np.r_[curve.score.to_numpy(float), [v[1] for v in pts.values()]], from_zero=True, title_text="accuracy score")
    return _h(fig, 330)


def confidence_hist(df: pd.DataFrame, cutoff: float, agree: float = np.nan) -> go.Figure:
    """Gate confidence of every frame with one, stacked by outcome, and the gate's cut-off (bench.ui.data.gate_cutoff: where E crosses 0)."""
    fig = go.Figure()
    groups = [("scored", "Answered, scored", BLUE), ("declined_good", "Declined, would score", ORANGE),
              ("declined_bad", "Declined, would not score", "#6B7280"), ("wrong", "Answered, wrong", RED), ("imprecise", "Answered, imprecise", "#93C5FD")]
    for k, lab, col in groups:
        s = df[(df.outcome == k) & np.isfinite(df.confidence)]
        if len(s):
            fig.add_histogram(x=s.confidence, name=lab, marker_color=col, xbins=dict(start=0, end=1.0001, size=0.05))
    fig.update_layout(barmode="stack", bargap=0.05)
    if np.isfinite(cutoff):
        fig.add_vline(x=cutoff, line_dash="dash", line_color=INK)
        fig.add_annotation(x=cutoff, y=1, yref="paper", text=f"gate cut-off {cutoff:.3f} (E = 0)", showarrow=False, xanchor="right", yanchor="bottom",
                           font=dict(size=11, color=INK))
    fig.update_xaxes(title_text="gate confidence = P(not wrong: error ≤ 8σ)", range=[0, 1])
    fig.update_yaxes(title_text="frames")
    return _h(fig, 330)


def reliability(rel: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color="#D1D5DB", dash="dash"), name="perfectly calibrated", hoverinfo="skip")
    fig.add_scatter(x=rel.predicted, y=rel.actual, mode="lines+markers", marker=dict(size=4 + 14 * np.sqrt(rel.frames / max(rel.frames.max(), 1))),
                    line=dict(color=BLUE), name="this run", customdata=rel[["frames"]].to_numpy(),
                    hovertemplate="predicted %{x:.2f} · actual %{y:.2f}<br>%{customdata[0]} frames<extra></extra>")
    fig.update_xaxes(title_text="gate confidence (predicted P(error ≤ 8σ))", range=[0, 1])
    fig.update_yaxes(title_text="share with error ≤ 8σ", range=[0, 1.02])
    return _h(fig, 330)


def inliers_vs_confidence(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for k, (lab, col) in C.OUTCOMES.items():
        s = df[(df.outcome == k) & np.isfinite(df.confidence)]
        if len(s):
            fig.add_scatter(x=s.verify_max_inliers.fillna(0), y=s.confidence, mode="markers", name=lab, marker=dict(color=col, size=6, opacity=0.8),
                            customdata=s[["filename"]].to_numpy(), hovertemplate="%{customdata[0]}<br>%{x:.0f} inliers · P %{y:.3f}<extra></extra>")
    fig.update_xaxes(title_text="most inliers among the tried candidates", type="log")
    fig.update_yaxes(title_text="gate confidence P(≤ 8σ)", range=[0, 1.02])
    return _h(fig, 330)


# ------------------------------------------------------------------------------------------------------------------ map

def frames_on_map(df: pd.DataFrame, e, n, base) -> go.Figure:
    """Frames at their true positions (UTM e, n arrays) over a light basemap ((gray, (l, r, b, t)) or None), coloured by outcome."""
    fig = go.Figure()
    if base is not None:
        a, (l, r, b, t) = base
        fig.add_trace(go.Heatmap(z=a[::-1], x0=l / 1e3, dx=(r - l) / 1e3 / a.shape[1], y0=b / 1e3, dy=(t - b) / 1e3 / a.shape[0],
                                 colorscale="gray", showscale=False, hoverinfo="skip", zmin=0, zmax=255))
    d = df.assign(_e=np.asarray(e) / 1e3, _n=np.asarray(n) / 1e3)
    for k, (lab, col) in C.OUTCOMES.items():
        s = d[d.outcome == k]
        if len(s):
            fig.add_scatter(x=s._e, y=s._n, mode="markers", name=lab, marker=dict(color=col, size=7, line=dict(color="white", width=0.6)),
                            customdata=s[["filename", "alt", "points"]].to_numpy(),
                            hovertemplate="%{customdata[0]}<br>%{customdata[1]:.0f} m · %{customdata[2]:+.0f} points<extra></extra>")
    fig.update_xaxes(title_text="UTM easting (km)", showgrid=False)
    fig.update_yaxes(title_text="UTM northing (km)", scaleanchor="x", showgrid=False)
    return _h(fig, 520)


# ----------------------------------------------------------------------------------------------------------------- time

def time_hist(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure(go.Histogram(x=df.seconds, marker_color="#93C5FD", xbins=dict(size=1)))
    for i, (v, lab, col) in enumerate(((df.seconds.median(), "median", BLUE), (df.seconds.quantile(0.9), "p90", "#6B7280"), (30, "30 s", RED))):
        fig.add_vline(x=v, line_color=col, line_dash="dash")
        fig.add_annotation(x=v, y=1 - 0.09 * i, yref="paper", text=f"{lab} {v:.2f}" if lab != "30 s" else lab, showarrow=False, xanchor="left",
                           font=dict(color=col, size=11))
    fig.update_xaxes(title_text="seconds per frame", range=[0, max(31, df.seconds.max() + 1)])
    fig.update_yaxes(title_text="frames")
    return _h(fig, 300)


STAGE_BARS = (("t_decode", "decode", "#D1D5DB"), ("t_coarse", "coarse", "#6B7280"), ("t_cfog", "CFOG", "#9CA3AF"),
              ("t_verify", "verify", BLUE), ("t_gate", "gate", ORANGE))


def slowest(s: pd.DataFrame) -> go.Figure:
    """The slowest frames (bench.analysis.timing.slowest), one stacked bar each: the stage seconds, 'other' (the rest of the frame's time), and,
    for a frame without a stage breakdown (a hard timeout writes only its total), one hatched 'no breakdown' segment over its whole time."""
    lab = [f"{f[:14]}{' ⏱' if n else ''}" for f, n in zip(s.filename, s.no_breakdown)]
    fig = go.Figure()
    for col, name, c in STAGE_BARS:
        if col in s:
            fig.add_bar(y=lab, x=s[col].fillna(0), orientation="h", name=name, marker_color=c, customdata=s[["filename"]].to_numpy(),
                        hovertemplate="%{customdata[0]}<br>" + name + " %{x:.2f} s<extra></extra>")
    fig.add_bar(y=lab, x=s.other, orientation="h", name="other", marker_color="#E5E7EB", marker_line=dict(color="#9CA3AF", width=0.5),
                customdata=s[["filename"]].to_numpy(), hovertemplate="%{customdata[0]}<br>other %{x:.2f} s<extra></extra>")
    if s.no_breakdown.any():
        fig.add_bar(y=lab, x=np.where(s.no_breakdown, s.seconds, 0.0), orientation="h", name="no breakdown (hard timeout)", marker_color="#FCA5A5",
                    marker_pattern_shape="/", marker_line=dict(color=RED, width=0.8), customdata=s[["filename", "reason"]].to_numpy() if "reason" in s
                    else s[["filename"]].to_numpy(), hovertemplate="%{customdata[0]}<br>%{x:.2f} s without a stage breakdown<extra></extra>")
    fig.update_layout(barmode="stack")
    fig.add_vline(x=30, line_color=RED, line_dash="dash")
    fig.update_yaxes(autorange="reversed", tickfont=dict(family=MONO, size=10))
    fig.update_xaxes(title_text="seconds", range=[0, max(31, float(s.seconds.max()) + 1) if len(s) else 31])
    return _h(fig, 520)


# ---------------------------------------------------------------------------------------------------------------- frame

def picture(a: np.ndarray, extent=None, title: str = "") -> go.Figure:
    """A gray picture; with extent (l, r, b, t) in metres the axes are metres from its left / bottom."""
    fig = go.Figure(go.Heatmap(z=a[::-1] if extent else a, colorscale="gray", showscale=False, hoverinfo="skip", zmin=0, zmax=255,
                               **({"x0": extent[0], "dx": (extent[1] - extent[0]) / a.shape[1], "y0": extent[2],
                                   "dy": (extent[3] - extent[2]) / a.shape[0]} if extent else {})))
    if not extent:
        fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(visible=bool(extent), showgrid=False)
    fig.update_yaxes(visible=bool(extent), showgrid=False, scaleanchor="x")
    fig.update_layout(margin=dict(l=0, r=0, t=24 if title else 0, b=0), title=dict(text=title, font=dict(size=12)))
    return _h(fig, 340)


def spread_offsets(x, y, min_d: float, r_px: float = 20.0) -> list[tuple[float, float]]:
    """Label offsets (pixels, ax / ay of a Plotly annotation) for points that would overlap: points closer than min_d (data units) form a
    group, and a group of m > 1 gets its labels on a ring around it, evenly spaced from the top; a lone point keeps its label on it (0, 0)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    group = list(range(n))

    def root(i):
        while group[i] != i:
            group[i] = group[group[i]]
            i = group[i]
        return i
    for i in range(n):
        for j in range(i + 1, n):
            if np.hypot(x[i] - x[j], y[i] - y[j]) < min_d:
                group[root(i)] = root(j)
    members: dict = {}
    for i in range(n):
        members.setdefault(root(i), []).append(i)
    out = [(0.0, 0.0)] * n
    for idx in members.values():
        if len(idx) < 2:
            continue
        r = r_px + 3 * len(idx)
        for k, i in enumerate(idx):
            a = np.pi / 2 - 2 * np.pi * k / len(idx)
            out[i] = (float(r * np.cos(a)), float(-r * np.sin(a)))          # annotation ay grows downwards
    return out


def map_with_candidates(crop, truth, ours, cands: pd.DataFrame, prior=None, radius=None, highlight=None, span_m: float | None = None) -> go.Figure:
    """The map crop ((gray, (l, r, b, t)) or None) in km around the truth, the numbered candidates (labels of crowded candidates spread on a ring
    with a leader line), the search disc, the truth x and our position drawn last (on top of the truth)."""
    tx, ty = truth
    fig = go.Figure()
    if crop is not None:
        a, (l, r, b, t) = crop
        fig.add_trace(go.Heatmap(z=a[::-1], x0=(l - tx) / 1e3, dx=(r - l) / 1e3 / a.shape[1], y0=(b - ty) / 1e3, dy=(t - b) / 1e3 / a.shape[0],
                                 colorscale="gray", showscale=False, hoverinfo="skip", zmin=0, zmax=255))
    if prior is not None and radius:
        th = np.linspace(0, 2 * np.pi, 200)
        fig.add_scatter(x=(prior[0] - tx + radius * np.cos(th)) / 1e3, y=(prior[1] - ty + radius * np.sin(th)) / 1e3, mode="lines",
                        line=dict(color=ON_IMAGE, dash="dash", width=1), name="search disc", hoverinfo="skip")
    if len(cands):
        hl = (cands.cfog_rank == highlight).to_numpy() if highlight is not None else np.zeros(len(cands), bool)
        cx, cy = ((cands.e - tx) / 1e3).to_numpy(float), ((cands.n - ty) / 1e3).to_numpy(float)
        fig.add_scatter(x=cx, y=cy, mode="markers", marker=dict(size=np.where(hl, 22, 16), color="white",
                                                                line=dict(color=np.where(hl, ORANGE, ON_IMAGE), width=np.where(hl, 3, 1))),
                        name="candidates (after CFOG)", customdata=cands[["cfog_rank", "dino_rank", "dist_m"]].to_numpy(),
                        hovertemplate="CFOG #%{customdata[0]} (DINOv2 #%{customdata[1]})<br>%{customdata[2]:.0f} m from the truth<extra></extra>")
        span_km = (span_m or max(np.ptp(cx) * 1e3, np.ptp(cy) * 1e3, 500.0)) * 2 / 1e3
        for (dx, dy), x_, y_, lab in zip(spread_offsets(cx, cy, 0.045 * span_km), cx, cy, cands.label):
            moved = dx or dy
            fig.add_annotation(x=x_, y=y_, text=lab, showarrow=bool(moved), ax=dx, ay=dy, arrowhead=0, arrowwidth=1, arrowcolor=ON_IMAGE,
                               font=dict(size=9, family=MONO, color=ON_IMAGE), bgcolor="white" if moved else None, borderpad=1)
    fig.add_scatter(x=[0], y=[0], mode="markers", marker=dict(color="#C2410C", size=14, symbol="x-thin", line=dict(width=3, color="#C2410C")),
                    name="truth", hovertemplate="truth<extra></extra>")
    if ours is not None and np.all(np.isfinite(ours)):                   # after the truth: drawn on top of it
        fig.add_scatter(x=[(ours[0] - tx) / 1e3], y=[(ours[1] - ty) / 1e3], mode="markers", marker=dict(color=BLUE, size=11, line=dict(color="white", width=1.5)),
                        name="our position", hovertemplate="our position<extra></extra>")
    fig.update_xaxes(title_text="km east of the truth", showgrid=False, zeroline=False)
    fig.update_yaxes(title_text="km north", scaleanchor="x", showgrid=False, zeroline=False)
    fig.update_layout(margin=dict(l=56, r=8, t=56, b=48))
    return _h(fig, 380)


def heat_map(co: dict) -> go.Figure:
    """The coarse heat map (max over rotations) of a replay in km around the truth, the truth x, the top-10 peaks numbered, the search disc."""
    h = co["heat"]
    l, r, b, t = co["extent"]
    tx, ty = co["truth"]
    fig = go.Figure(go.Heatmap(z=h[::-1], x0=(l - tx) / 1e3, dx=(r - l) / 1e3 / max(h.shape[1] - 1, 1), y0=(b - ty) / 1e3,
                               dy=(t - b) / 1e3 / max(h.shape[0] - 1, 1), colorscale="Magma", colorbar=dict(title="score", thickness=10),
                               hovertemplate="%{z:.3f}<extra></extra>"))
    th = np.linspace(0, 2 * np.pi, 200)
    pe, pn = co["prior"]
    rad = float(co["radius"])
    fig.add_scatter(x=(pe - tx + rad * np.cos(th)) / 1e3, y=(pn - ty + rad * np.sin(th)) / 1e3, mode="lines", line=dict(color="cyan", width=1),
                    name="search disc", hoverinfo="skip")
    p = co["peaks"][:10]
    if len(p):
        fig.add_scatter(x=(p[:, 1] - tx) / 1e3, y=(p[:, 2] - ty) / 1e3, mode="text", text=[str(int(k)) for k in p[:, 0]],
                        textfont=dict(color="white", size=11, family=MONO), name="peaks (DINOv2 rank)", hoverinfo="skip")
    fig.add_scatter(x=[0], y=[0], mode="markers", marker=dict(color="#22C55E", size=13, symbol="x"), name="truth")
    fig.update_xaxes(title_text="km east of the truth", showgrid=False)
    fig.update_yaxes(title_text="km north", scaleanchor="x", showgrid=False)
    fig.update_layout(margin=dict(l=56, r=8, t=56, b=48))
    return _h(fig, 380)


def signal_bands(rows: pd.DataFrame) -> go.Figure:
    """Per signal: the 10-90th percentile band of the run's scored frames (blue) and this frame's value (orange), on each signal's own scale."""
    fig = go.Figure()
    y = rows.signal.tolist()
    span = (rows.p90 - rows.p10).replace(0, 1).abs()
    lo, hi = rows.p10 - span, rows.p90 + span
    norm = lambda v: (v - lo) / (hi - lo)                                       # noqa: E731
    fig.add_bar(y=y, x=norm(rows.p90) - norm(rows.p10), base=norm(rows.p10), orientation="h", marker_color="#BFDBFE", name="scored frames, 10-90th pct",
                hoverinfo="skip")
    fig.add_scatter(y=y, x=norm(rows.value).clip(-0.05, 1.05), mode="markers", marker=dict(color="#C2410C", symbol="line-ns", size=18, line=dict(width=3, color="#C2410C")),
                    name="this frame", customdata=rows[["value", "pct"]].to_numpy(),
                    hovertemplate="%{y}: %{customdata[0]:.4g} (percentile %{customdata[1]:.0f})<extra></extra>")
    fig.update_xaxes(visible=False, range=[-0.08, 1.08])
    fig.update_yaxes(autorange="reversed", tickfont=dict(size=11))
    return _h(fig, 60 + 34 * len(rows))


# ---------------------------------------------------------------------------------------------------------------- compare

def delta_bars(m: pd.DataFrame) -> go.Figure:
    d = m[m.delta != 0].sort_values(["delta", "filename"]).reset_index(drop=True)
    fig = go.Figure(go.Bar(x=np.arange(len(d)), y=d.delta, marker_color=np.where(d.delta > 0, GREEN, "#D97706"), customdata=d[["filename", "cls_a", "cls_b"]].to_numpy(),
                           hovertemplate="%{customdata[0]}<br>%{customdata[1]} → %{customdata[2]}: %{y:+.0f}<extra></extra>"))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(title_text="Δ points (B − A)")
    return _h(fig, 260)


def bridge(total_a: float, steps: pd.DataFrame, total_b: float) -> go.Figure:
    """How B's points differ from A's: one bar per kind of flip (its Δ points, from 0) and the net change. Only the deltas: the totals (thousands
    of points) are in the title, so a bar never starts at a cut axis."""
    x = steps.step.tolist() + ["net B − A"]
    y = steps.points.tolist() + [total_b - total_a]
    col = [GREEN if v > 0 else "#D97706" for v in steps.points] + ["#6B7280"]
    fig = go.Figure(go.Bar(x=x, y=y, marker_color=col, text=[f"{v:+.0f}" for v in y], textposition="outside", cliponaxis=False,
                           textfont=dict(family=MONO, size=11), customdata=np.r_[steps.frames.to_numpy(), [np.nan]] if len(steps) else [np.nan],
                           hovertemplate="%{x}: %{y:+.0f} points<extra></extra>"))
    m = max([abs(v) for v in y] + [1])
    fig.update_yaxes(title_text="Δ points (B − A)", range=[min(min(y), 0) - 0.18 * m, max(max(y), 0) + 0.18 * m], zeroline=True, zerolinecolor=INK)
    fig.update_layout(title=dict(text=f"A {total_a:,.0f} points → B {total_b:,.0f} points", font=dict(size=12)), margin=dict(t=48))
    return _h(fig, 320)


def funnel_ab(fa: pd.DataFrame, fb: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_bar(y=fa.stage, x=fa.pct, orientation="h", name="A", marker_color=BLUE, text=[f"{v:.1f} %" for v in fa.pct], textposition="outside", cliponaxis=False)
    fig.add_bar(y=fb.stage, x=fb.pct, orientation="h", name="B", marker_color="#CBD5E1", text=[f"{v:.1f} %" for v in fb.pct], textposition="outside", cliponaxis=False)
    fig.update_layout(barmode="group")
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(range=[0, 100], title_text="% of frames", tickvals=[0, 50, 100])
    fig.update_layout(margin=dict(r=64))
    return _h(fig, 360)


# ---------------------------------------------------------------------------------------------------------- debugging views

BAND_COLOURS = [BLUE, ORANGE, "#6B7280", "#16A34A", "#9333EA"]


def error_offsets(t: pd.DataFrame, summ: dict, view_m: float | None = None) -> go.Figure:
    """East / north error of the answered frames coloured by altitude band, 1 sigma circles at each band's median GSD, the mean offset arrow."""
    fig = go.Figure()
    th = np.linspace(0, 2 * np.pi, 120)
    for i, (band, g) in enumerate(t.groupby("band", sort=False)):
        col = BAND_COLOURS[i % len(BAND_COLOURS)]
        fig.add_scatter(x=g.de, y=g.dn, mode="markers", name=f"{band} ({len(g)})", marker=dict(color=col, size=6, opacity=0.75),
                        customdata=g[["filename", "err_sigma"]].to_numpy(), hovertemplate="%{customdata[0]}<br>%{x:+.0f} m E, %{y:+.0f} m N · "
                        "%{customdata[1]:.2f} σ<extra></extra>")
        b = summ["bands"].get(band)
        if b:
            fig.add_scatter(x=b["sigma"] * np.cos(th), y=b["sigma"] * np.sin(th), mode="lines", line=dict(color=col, width=1, dash="dot"),
                            name=f"1σ = {b['sigma']:.0f} m at GSD {b['gsd']:.2f} m", hoverinfo="skip")
    me, mn = summ.get("mean_e", np.nan), summ.get("mean_n", np.nan)
    if np.isfinite(me):
        fig.add_annotation(x=me, y=mn, ax=0, ay=0, axref="x", ayref="y", showarrow=True, arrowhead=3, arrowwidth=2.5, arrowcolor=RED, text="")
        fig.add_annotation(x=me, y=mn, text=f"mean {me:+.1f} m E, {mn:+.1f} m N ({summ['mean_len']:.1f} m)", showarrow=False, yanchor="bottom",
                           font=dict(size=11, color=RED), bgcolor="rgba(255,255,255,0.7)")
    v = view_m or float(np.nanpercentile(np.hypot(t.de, t.dn), 95) * 1.2) if len(t) else 100.0
    fig.update_xaxes(title_text="east error (m)", range=[-v, v], zeroline=True, zerolinecolor="#9CA3AF")
    fig.update_yaxes(title_text="north error (m)", range=[-v, v], scaleanchor="x", zeroline=True, zerolinecolor="#9CA3AF")
    fig.update_layout(legend=dict(font=dict(size=10)))
    return _h(fig, 460)


def flight_strips(df: pd.DataFrame, flight: pd.Series, word: str = "flight", xlabel: str = "frame in run order", max_flights: int = 8) -> go.Figure:
    """Per flight (or group): the altitude line above a strip of cells, one per frame in df's order, coloured by outcome; customdata =
    filename. df and flight are already in the order to draw."""
    from plotly.subplots import make_subplots
    fl = sorted(flight.unique())[:max_flights]
    fig = make_subplots(rows=2 * len(fl), cols=1, vertical_spacing=0.012, row_heights=[0.62, 0.38] * len(fl),
                        subplot_titles=sum([[f"{word} {k + 1} · {int((flight == k).sum())} frames", ""] for k in fl], []))
    seen = set()
    for j, k in enumerate(fl):
        d = df[flight.to_numpy() == k]
        x = np.arange(len(d))
        fig.add_scatter(x=x, y=d.alt, mode="lines", line=dict(color="#6B7280", width=1.2), showlegend=False, row=2 * j + 1, col=1,
                        hovertemplate="frame %{x} · %{y:.0f} m<extra></extra>")
        for key, (lab, col) in C.OUTCOMES.items():
            m = (d.outcome == key).to_numpy()
            if m.any():
                fig.add_bar(x=x[m], y=np.ones(m.sum()), marker_color=col, marker_line_width=0, name=lab, legendgroup=key, showlegend=key not in seen,
                            customdata=d.loc[m, ["filename", "alt", "points"]].to_numpy(), row=2 * j + 2, col=1, width=1.0,
                            hovertemplate="%{customdata[0]}<br>%{customdata[1]:.0f} m · %{customdata[2]:+.0f} points<extra></extra>")
                seen.add(key)
        fig.update_yaxes(title_text="alt (m)", row=2 * j + 1, col=1, title_font=dict(size=10))
        fig.update_yaxes(visible=False, range=[0, 1], row=2 * j + 2, col=1)
        fig.update_xaxes(showticklabels=False, matches=f"x{2 * j + 2 if j else 2}", row=2 * j + 1, col=1)
        fig.update_xaxes(title_text=xlabel if j == len(fl) - 1 else None, row=2 * j + 2, col=1)
    fig.update_layout(barmode="overlay", bargap=0)
    return _h(fig, 70 + 150 * len(fl))


def count_bars(x, y, x_title: str, y_title: str = "frames", colours=None, pct=None) -> go.Figure:
    text = [f"{int(v)}" + (f" · {p:.1f} %" if pct is not None else "") for v, p in zip(y, pct if pct is not None else [0] * len(y))]
    fig = go.Figure(go.Bar(x=list(x), y=list(y), marker_color=colours or BLUE, text=text, textposition="outside", cliponaxis=False,
                           textfont=dict(family=MONO, size=11)))
    fig.update_yaxes(title_text=y_title, range=[0, max(max(y) if len(y) else 1, 1) * 1.18])
    fig.update_xaxes(title_text=x_title, type="category")
    return _h(fig, 300)


def margin_box(df: pd.DataFrame, margin: pd.Series) -> go.Figure:
    """Best minus second coarse score, one box per outcome."""
    fig = go.Figure()
    for k, (lab, col) in C.OUTCOMES.items():
        m = margin[(df.outcome == k).to_numpy()].dropna()
        if len(m):
            fig.add_box(y=m, name=f"{lab} ({len(m)})", marker_color=col, boxpoints="outliers", line=dict(width=1.2))
    fig.update_yaxes(title_text="coarse score: best − second")
    fig.update_layout(showlegend=False)
    return _h(fig, 320)


def truth_vs_wrong_inliers(df: pd.DataFrame) -> go.Figure:
    """Inliers of the truth candidate against the most inliers of any wrong candidate (frames where verify tried the truth), by outcome, with the
    diagonal; frames where no wrong candidate was verified sit on the 'none tried' line at the bottom."""
    d = df[np.isfinite(df.verify_truth_inliers.to_numpy(float))]
    fig = go.Figure()
    none_y = 0.7
    for k, (lab, col) in C.OUTCOMES.items():
        s = d[d.outcome == k]
        if len(s):
            y = s.verify_best_wrong_inliers.to_numpy(float)
            fig.add_scatter(x=s.verify_truth_inliers.clip(lower=1), y=np.where(np.isfinite(y), np.maximum(y, 1), none_y), mode="markers", name=lab,
                            marker=dict(color=col, size=6, opacity=0.8), customdata=s[["filename"]].to_numpy(),
                            hovertemplate="%{customdata[0]}<br>truth %{x:.0f} · best wrong %{y:.0f} inliers<extra></extra>")
    hi = float(np.nanmax(np.r_[d.verify_truth_inliers.to_numpy(float), d.verify_best_wrong_inliers.to_numpy(float), [10]])) * 1.3
    fig.add_scatter(x=[1, hi], y=[1, hi], mode="lines", line=dict(color="#9CA3AF", dash="dash"), name="equal", hoverinfo="skip")
    fig.add_annotation(x=np.log10(hi), y=np.log10(none_y), text="no wrong candidate tried", showarrow=False, xanchor="right", yanchor="bottom",
                       font=dict(size=10, color=MUTED))
    fig.update_xaxes(title_text="inliers of the truth candidate (log)", type="log", range=[0, np.log10(hi)])
    fig.update_yaxes(title_text="most inliers of a wrong candidate (log)", type="log", range=[np.log10(0.55), np.log10(hi)])
    return _h(fig, 360)


def overlay(map_gray, frame_gray, valid, extent, opacity: float, checker: int | None, footprint, truth_xy, ours_xy) -> go.Figure:
    """The warped thermal frame over the map crop (both north-up, same grid), metres from the centre: blended with `opacity`, or as a
    checkerboard of `checker`-pixel tiles; the footprint outline, the truth x and our position."""
    m = map_gray.astype(np.float32)
    f = frame_gray.astype(np.float32)
    if checker:
        yy, xx = np.indices(m.shape)
        tile = ((yy // checker + xx // checker) % 2 == 0) & valid
        out = np.where(tile, f, m)
    else:
        out = np.where(valid, (1 - opacity) * m + opacity * f, m)
    l, r, b, t = extent
    dx, dy = (r - l) / out.shape[1], (t - b) / out.shape[0]
    fig = go.Figure(go.Heatmap(z=out[::-1], x0=l + dx / 2, dx=dx, y0=b + dy / 2, dy=dy, colorscale="gray", showscale=False,   # cell centres
                               zmin=0, zmax=255, hoverinfo="skip"))
    for xs, ys in footprint:
        fig.add_scatter(x=xs, y=ys, mode="lines", line=dict(color=ORANGE, width=2), name="footprint", hoverinfo="skip", showlegend=False)
    if truth_xy is not None:
        fig.add_scatter(x=[truth_xy[0]], y=[truth_xy[1]], mode="markers", marker=dict(color="#C2410C", size=15, symbol="x-thin", line=dict(width=3, color="#C2410C")),
                        name="truth", hovertemplate="truth<extra></extra>")
    if ours_xy is not None and np.all(np.isfinite(ours_xy)):
        fig.add_scatter(x=[ours_xy[0]], y=[ours_xy[1]], mode="markers", marker=dict(color=BLUE, size=11, line=dict(color="white", width=1.5)),
                        name="our position", hovertemplate="our position<extra></extra>")
    # equal aspect, the axes exactly on the crop: the plot area shrinks to the crop's shape instead of the axes growing past it
    fig.update_xaxes(title_text="m east of the centre", showgrid=False, range=[l, r], constrain="domain", zeroline=False)
    fig.update_yaxes(title_text="m north", scaleanchor="x", scaleratio=1, showgrid=False, range=[b, t], constrain="domain", zeroline=False)
    fig.update_layout(margin=dict(l=56, r=8, t=30, b=48))
    return _h(fig, int(np.clip(560 * (t - b) / max(r - l, 1e-9), 300, 640)))
