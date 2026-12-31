"""What every page shares besides the look (bench/ui/theme.py): the sidebar filters and baseline, cards, tables, charts, navigation between
pages, widgets whose value survives a page change.
"""

import html

import numpy as np
import pandas as pd
import streamlit as st

from bench.analysis import rows as RW
from bench.core import refs

PAGES: dict = {}            # page key -> st.Page, filled by app.py (empty when a page is rendered alone, as in the tests)


# ------------------------------------------------------------------------------------------------------------- navigation

def go(page: str, **params) -> None:
    """Open another page with query parameters (a frame, a run, a filter)."""
    q = {k: str(v) for k, v in params.items() if v is not None and v != ""}
    if page in PAGES:
        st.switch_page(PAGES[page], query_params=q)
    st.session_state["_go"] = (page, q)                       # pages rendered alone (tests): remember where the click led


def qp(name: str, default=None):
    v = st.query_params.get(name)
    return v if v not in (None, "") else default


def link(page: str, label: str, **params) -> str:
    from urllib.parse import urlencode
    path = "" if page == "leaderboard" else page                        # the default page lives at /
    return f'<a href="/{path}?{urlencode({k: v for k, v in params.items() if v})}" target="_self">{html.escape(label)}</a>'


# ----------------------------------------------------------------------------------------------------------- persistence

def _store(k):
    st.session_state[k] = st.session_state["_" + k]


def keep(widget, label, k, default, options=None, where=st.sidebar, **kw):
    """A widget whose value survives page changes (Streamlit drops the state of widgets a page does not draw)."""
    if k not in st.session_state or (options is not None and st.session_state[k] not in options):
        st.session_state[k] = default
    st.session_state["_" + k] = st.session_state[k]
    if options is not None:
        kw["options"] = options
    return getattr(where, widget)(label, key="_" + k, on_change=_store, args=(k,), **kw)


# ----------------------------------------------------------------------------------------------------------------- sidebar

def filters(rows: pd.DataFrame, baseline: bool = True, toggles: bool = True, latest_toggle: bool = False) -> dict:
    """Dataset, frame set, owner, drafts / smoke toggles and the baseline (default the latest `final`): every delta is against it."""
    sb = st.sidebar
    if not len(rows):
        sb.info("No runs in results/runs/ yet.")
        return {"dataset": None, "frames": None, "owner": None, "drafts": False, "smoke": False, "baseline": None, "latest": True}
    base0 = RW.default_baseline(rows)
    datasets = sorted(rows.dataset.unique())
    ds = keep("selectbox", "Dataset", "f_dataset", base0["dataset"] if base0 else datasets[0], datasets)
    in_ds = rows[rows.dataset == ds]
    sets = sorted(in_ds.frames_set.unique())
    counts = {s: int(in_ds[(in_ds.frames_set == s) & (in_ds.smoke != "yes")].frames.max() if len(in_ds[(in_ds.frames_set == s) & (in_ds.smoke != "yes")])
                     else in_ds[in_ds.frames_set == s].frames.max()) for s in sets}
    fs = keep("selectbox", "Frame set", "f_frames", "all" if "all" in sets else sets[0], sets, format_func=lambda s: f"{s} ({counts[s]})")
    owners = ["Everyone"] + sorted(rows.owner.unique())
    ow = keep("selectbox", "Owner", "f_owner", "Everyone", owners)
    out = {"dataset": ds, "frames": fs, "owner": None if ow == "Everyone" else ow}
    if baseline:
        pool = RW.filter_rows(rows, ds, fs, drafts=True).sort_values(["date", "run_id"], ascending=False)
        b0, note = RW.baseline_for(rows, ds, fs)                    # the latest `final` on this dataset, else its best run (note says so)
        opts = pool.run_id.tolist()
        d0 = b0["run_id"] if b0 else None
        tag = "best, no final" if note else "latest"
        lab = {r.run_id: f"{r.experiment} · {tag + ' ' if r.run_id == d0 else ''}({r.ref})" for r in pool.itertuples()}
        if opts:
            if st.session_state.get("_f_baseline_for") != (ds, fs):            # another dataset / frame set: its own default baseline
                st.session_state.pop("f_baseline", None)
                st.session_state["_f_baseline_for"] = (ds, fs)
            bid = keep("selectbox", "Baseline", "f_baseline", d0 if d0 in opts else opts[0], opts, format_func=lambda r: lab.get(r, r),
                       help="every Δ is against this run; default: the latest `final` run on this dataset and frame set")
            out["baseline"] = pool[pool.run_id == bid].iloc[0].to_dict()
            if note and bid == d0:
                sb.caption(f"Baseline: {note}.")
        else:
            sb.caption("Baseline: no full run on this dataset and frame set")
            out["baseline"] = None
    if toggles:
        out["drafts"] = keep("checkbox", "Show draft runs", "f_drafts", False)
        out["smoke"] = keep("checkbox", "Show smoke runs", "f_smoke", False)
    if latest_toggle:
        out["latest"] = keep("checkbox", "Only the latest run per experiment", "f_latest", True)
    return out


def follow_run(row: dict | None) -> None:
    """Opening a run (its URL or the sidebar) sets the dataset and frame set filters to that run's, once per run: the filters can still be
    changed while it is open."""
    if not row or st.session_state.get("_filters_for_run") == row["run_id"]:
        return
    st.session_state["_filters_for_run"] = row["run_id"]
    st.session_state["f_dataset"], st.session_state["f_frames"] = row["dataset"], row["frames_set"]


def subtitle(f: dict, what: str) -> str:
    bits = [f.get("dataset") or "all datasets", f"frame set {f['frames']}" if f.get("frames") else "all frame sets"]
    if f.get("owner"):
        bits.append(f["owner"])
    bits.append(what)
    return " · ".join(bits)


# ------------------------------------------------------------------------------------------------------------------- cards

def delta_html(v, base, f="{:+.3f}", better=+1, scale=1.0) -> str:
    """'Δ vs baseline: +0.0123' coloured green when better, orange when worse; '—' without a comparable baseline."""
    if base is None or v is None or not np.isfinite(v) or not np.isfinite(base):
        return '<span class="bu-flat">Δ vs baseline: —</span>'
    d = (v - base) * scale
    cls = "bu-flat" if abs(d) < 1e-12 or better == 0 else ("bu-good" if d * better > 0 else "bu-bad")
    return f'<span class="{cls}">Δ vs baseline: {f.format(d)}</span>'


def cards(items: list[dict], small: bool = False) -> None:
    """items: {label, value, sub, delta (html), hl}. One row of cards (small: smaller values, for many cards)."""
    parts = []
    for it in items:
        parts.append(f'<div class="bu-card{" hl" if it.get("hl") else ""}"><div class="l">{html.escape(it["label"])}</div>'
                     f'<div class="v">{html.escape(str(it["value"]))}</div><div class="s">{it.get("sub", "")}</div>'
                     f'<div class="d">{it.get("delta", "")}</div></div>')
    st.html(f'<div class="bu-cards{" sm" if small else ""}" style="grid-template-columns:repeat({len(items)},minmax(0,1fr))">{"".join(parts)}</div>')


def legend(items: list[tuple[str, str]]) -> None:
    st.html('<div class="bu-legend">' + "".join(f'<span><i class="bu-dot" style="background:{c}"></i>{html.escape(l)}</span>' for l, c in items) + "</div>")


def reason(text: str) -> None:
    """A one-line reason where a chart or value cannot be shown."""
    st.caption(f"— {text}")


def run_label(r: dict) -> str:
    return f"{r['experiment']} · {refs.short_ref(r['run_id'])}" + (" · smoke" if r.get("smoke") == "yes" else "") + \
        (" · draft" if r.get("uncommitted_changes") == "yes" else "")


def selected_rows(event, n: int) -> list[int]:
    """The selected row numbers of a table event that exist in the table as drawn now (n rows). A selection is kept by the widget while the
    table under it changes (a filter, another band, another frame), so an index can be past the end or point at another row: those past the
    end are ignored."""
    try:
        return [int(i) for i in event.selection.rows if 0 <= int(i) < n]
    except (AttributeError, TypeError, ValueError):
        return []


def selected_points(event) -> list[dict]:
    try:
        return list(event.selection.points)
    except AttributeError:
        return []


class Table:
    """A table for dataframe(): the data (or a Styler that only colours it) and the column_config that formats its numbers."""

    def __init__(self, data, column_config: dict):
        self.data, self.column_config = data, column_config


def _printf(f: str) -> str:
    """"{:.4f}" -> "%.4f", "{:+.0f}" -> "%+d", "{:,.0f}" -> "localized" (Streamlit's number formats)."""
    body = f[f.index(":") + 1:f.index("}")]
    if body == ",.0f":
        return "localized"
    if body in (".0f", "+.0f"):
        return "%" + body.replace(".0f", "d")
    return "%" + body.replace(",", "")


def fmt_table(df: pd.DataFrame, formats: dict | None = None, styler=None) -> Table:
    """`df` with its numbers formatted by `formats` ({column: "{:.2f}"}), other number columns as whole numbers or 4 significant digits, missing
    values as "—", and `styler` (a function of df.style) for colours only. Formats go through column_config: st.dataframe ignores a Styler's
    formatted text for number columns. Sorting uses the numbers."""
    formats = formats or {}
    cc = {}
    if any(f == "{:,.0f}" for f in formats.values()):
        df = df.copy()
    for c in df.select_dtypes("number").columns:
        if formats.get(c) == "{:,.0f}":
            df[c] = df[c].round(0)                  # "localized" keeps decimals: round so it shows 4,359
        if c in formats:
            cc[c] = st.column_config.NumberColumn(format=_printf(formats[c]))
        else:
            whole = df[c].dropna().map(lambda v: float(v).is_integer()).all()
            cc[c] = st.column_config.NumberColumn(format="localized" if whole else "%.4g")
    return Table(styler(df.style) if styler else df, cc)


def dataframe(data, **kw):
    """st.dataframe with missing values shown as "—"; a Table brings its own number formats (column_config given here wins)."""
    kw.setdefault("placeholder", "—")
    if isinstance(data, Table):
        kw["column_config"] = data.column_config | (kw.get("column_config") or {})
        data = data.data
    return st.dataframe(data, **kw)


def plot(fig, key: str, select: bool = False):
    """st.plotly_chart with the app's config; with select, clicks rerun the page and the selection is returned."""
    cfg = {"displaylogo": False, "displayModeBar": False, "scrollZoom": False}
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")      # the card shows through, in both themes
    if select:
        return st.plotly_chart(fig, key=key, on_select="rerun", selection_mode="points", config=cfg, theme=None)
    st.plotly_chart(fig, key=key, config=cfg, theme=None)
    return None


def keyboard_steps() -> None:
    """← / → click the page's Previous / Next buttons (Streamlit has no key bindings: a tiny script in the page looks the buttons up)."""
    import streamlit.components.v1 as components
    components.html("""<script>
    const doc = window.parent.document;
    if (!doc.__benchKeys) { doc.__benchKeys = true;
      doc.addEventListener('keydown', (e) => {
        const t = (e.target.tagName || '').toLowerCase(); if (t === 'input' || t === 'textarea') return;
        const want = e.key === 'ArrowLeft' ? '← Previous' : e.key === 'ArrowRight' ? 'Next →' : null; if (!want) return;
        const b = [...doc.querySelectorAll('button')].find(x => x.innerText.trim() === want); if (b) { b.click(); e.preventDefault(); }
      }); }
    </script>""", height=0)
