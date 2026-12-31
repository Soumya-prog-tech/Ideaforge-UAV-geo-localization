"""Compare: two runs on the same frames, frame by frame (B against A). Refuses runs on different frames or datasets."""

import html

import numpy as np
import pandas as pd
import streamlit as st

from bench.analysis import altitude as AL
from bench.analysis import bootstrap as BS
from bench.analysis import causes as C
from bench.analysis import compare as CM
from bench.analysis import flips as FL
from bench.analysis import funnel as FN
from bench.analysis import rows as RW
from bench.core import refs
from bench.ui import data as D
from bench.ui import plots as P
from bench.ui import theme as T
from bench.ui import widgets as U


def _signed(f: str, v: float) -> str:
    """v in the metric's format with a sign: "{:.3f}" -> +0.012."""
    return ("+" if v > 0 else "") + f.format(v).replace("+", "")


ICON = {"ok": ("✓", "var(--good)"), "warn": ("!", "#D97706"), "fail": ("✕", "#B91C1C")}


NONE = "—"


def pickers(rows: pd.DataFrame) -> tuple[dict | None, dict | None]:
    """A: ?a= or the latest final. B: ?b= or the newest other run on the same frames as A (RW.default_b); None when there is none."""
    sb = st.sidebar
    ordered = rows.sort_values(["date", "run_id"], ascending=False)
    ids_ = ordered.run_id.tolist()
    lab = {r.run_id: f"{r.experiment} · {r.ref} · " + ("smoke" if r.smoke == "yes" else D.fmt(r.accuracy_score)) for r in ordered.itertuples()}
    lab[NONE] = "— nothing to compare yet —"
    qa, qb = U.qp("a"), U.qp("b")
    ra = D.resolve(qa, rows) if qa else RW.default_baseline(rows)
    rb = D.resolve(qb, rows) if qb else RW.default_b(rows, ra)
    for q, r in ((qa, ra), (qb, rb)):
        if q and r is None:
            st.error(f"Run {q!r}: {D.resolve_error(q, rows)}")
    if st.session_state.get("_cmp_qp") != (qa, qb):                 # a link sets the pickers once; afterwards the sidebar does
        st.session_state["cmp_a"] = ra["run_id"] if ra else None
        st.session_state["cmp_b"] = rb["run_id"] if rb else NONE
        st.session_state["_cmp_qp"] = (qa, qb)
    a = U.keep("selectbox", "A (baseline)", "cmp_a", ra["run_id"] if ra else ids_[0], ids_, format_func=lambda r: lab.get(r, r))
    b = U.keep("selectbox", "B (experiment)", "cmp_b", rb["run_id"] if rb else NONE, [NONE] + ids_, format_func=lambda r: lab.get(r, r))
    if sb.button("⇄ Swap A and B", width="stretch", disabled=b == NONE):
        U.go("compare", a=refs.short_ref(b), b=refs.short_ref(a))
        st.session_state["cmp_a"], st.session_state["cmp_b"] = b, a
        st.rerun()
    get = lambda rid: rows[rows.run_id == rid].iloc[0].to_dict() if rid in set(rows.run_id) else None       # noqa: E731
    return get(a), get(b)


def nothing_to_compare(ra: dict) -> None:
    st.title("Compare")
    st.info(f"Nothing to compare yet: no other run of {ra['dataset']} / {ra['frames_set']} ({int(ra['frames'])} frames) besides "
            f"{U.run_label(ra)}. Run another experiment on the same frames, or pick B in the sidebar.")


def checks_sidebar(checks) -> None:
    st.sidebar.markdown("**Can these two be compared?**")
    parts = []
    for name, state, detail in checks:
        icon, col = ICON[state]
        need = " · required" if name in ("Same frames", "Same dataset") else (" · warning only" if state == "warn" else "")
        parts.append(f'<div class="bu-check"><span style="color:{col};font-weight:700">{icon}</span> <b>{html.escape(name)}</b><br>'
                     f'<span class="s">{html.escape(detail)}{need}</span></div>')
    st.sidebar.html("".join(parts))


def side_by_side(m: pd.DataFrame, da, db, ra, rb, name: str) -> None:
    """One frame in both runs: outcome, points, error, cause, the truth's ranks, inliers, confidence; links to both frame pages."""
    st.markdown(f"**{name}** in both runs")
    c1, c2 = st.columns(2)
    for col, df, r, tag in ((c1, da, ra, "A"), (c2, db, rb, "B")):
        x = df[df.filename == name].iloc[0]
        with col:
            U.cards([{"label": f"{tag}: {r['experiment']} {refs.short_ref(r['run_id'])}", "value": f"{x.points:+.0f}",
                      "sub": f"{C.label(x.cause)} · error {D.fmt(x.err_sigma, '{:.2f}')} σ ({D.fmt(x.err_m, '{:.0f}')} m)<br>"
                             f"coarse rank {D.fmt(x.dino_truth_rank, '{:.0f}')} · CFOG rank {D.fmt(x.verify_rank, '{:.0f}')} · max inliers "
                             f"{D.fmt(x.verify_max_inliers, '{:.0f}')} · conf. {D.fmt(x.confidence, '{:.3f}')} · {D.fmt(x.seconds, '{:.1f}')} s",
                      "hl": x.lost > 0}])
            if st.button(f"Open in {tag} →", key=f"cmp_open_{tag}_{name}"):
                U.go("frame", run=refs.short_ref(r["run_id"]), frame=name)


def flip_grid(cnt: pd.DataFrame, pts: pd.DataFrame, m: pd.DataFrame) -> None:
    css = []
    head = st.columns([1.1] + [1] * 4 + [0.8])
    head[0].markdown("&nbsp;")
    for j, cb in enumerate(FL.COMPARE_CLASSES):
        head[j + 1].markdown(f"<div style='text-align:center;font-size:.8rem;font-weight:600'>B: {cb}</div>", unsafe_allow_html=True)
    head[-1].markdown("<div style='font-size:.8rem;font-weight:600'>A total</div>", unsafe_allow_html=True)
    for i, ca in enumerate(FL.COMPARE_CLASSES):
        cols = st.columns([1.1] + [1] * 4 + [0.8], vertical_alignment="center")
        cols[0].markdown(f"<span class='bu-mono' style='font-size:.8rem;font-weight:600'>A: {ca}</span>", unsafe_allow_html=True)
        for j, cb in enumerate(FL.COMPARE_CLASSES):
            n, p = int(cnt.loc[ca, cb]), float(pts.loc[ca, cb])
            key = f"flip_{i}_{j}"
            bg = "var(--cell)" if i == j else ("var(--cell-good)" if p > 0 else ("var(--cell-bad)" if p < 0 else "var(--cell-none)"))
            css.append(f".st-key-{key} button {{background:{bg};border-color:var(--line);min-height:58px;font-family:var(--mono);padding:4px 2px}} .st-key-{key} button p {{white-space:pre-line;overflow:visible}}")
            sub = "" if n == 0 or (i == j and not p) else f"{p:+.0f}"
            if cols[j + 1].button(f"{n}  \n{sub}", key=key, width="stretch", disabled=n == 0):
                st.session_state["cmp_cell"] = (ca, cb)
        cols[-1].markdown(f"<b class='bu-mono'>{int(cnt.loc[ca].sum())}</b>", unsafe_allow_html=True)
    st.html("<style>" + "\n".join(css) + "</style>")


def render() -> None:
    rows = D.load_rows()
    T.brand("compare two runs")
    if len(rows) < 1:
        st.title("Compare")
        U.reason("no runs in results/runs/")
        return
    ra, rb = pickers(rows)
    if ra is None:
        st.title("Compare")
        U.reason("pick run A in the sidebar")
        return
    if rb is None or rb["run_id"] == ra["run_id"]:                  # never compare a run with itself
        nothing_to_compare(ra)
        return
    la, lb = D.try_load_run(ra["run_id"]), D.try_load_run(rb["run_id"])
    for (run, err), r in ((la, ra), (lb, rb)):
        if run is None:
            st.error(f"The bundle of {U.run_label(r)} is not available: {err}")
    if la[0] is None or lb[0] is None:
        return
    da, db = la[0]["df"], lb[0]["df"]
    checks = CM.check_pair(ra, rb, da, db)
    checks_sidebar(checks)
    st.html(f'<div class="bu-crumb">Compare · {html.escape(ra["dataset"])} · {ra["frames_set"]} {int(ra["frames"])} frames</div>')
    st.html(f'<h1 style="margin:0">{html.escape(ra["experiment"])} <span class="bu-mono" style="font-weight:400;font-size:1.2rem;color:var(--muted)">'
            f'{refs.short_ref(ra["run_id"])}</span> <span style="color:var(--muted);font-weight:400">vs</span> {html.escape(rb["experiment"])} '
            f'<span class="bu-mono" style="font-weight:400;font-size:1.2rem;color:var(--muted)">{refs.short_ref(rb["run_id"])}</span></h1>')
    fails = [d for n, s, d in checks if s == "fail"]
    if fails:
        st.error("These two runs cannot be compared frame by frame: " + "; ".join(fails) + ".")
        return
    for n, s, d in checks:
        if s == "warn":
            st.warning(f"{n}: {d}")

    m = FL.pair(da, db)
    t = CM.compare_table(da, db)
    s0 = t.iloc[0]
    diff = CM.config_diff(ra, rb, la[0]["cfg"], lb[0]["cfg"])
    st.html(f'<div class="bu-verdict"><div style="display:flex;justify-content:space-between;gap:12px"><div><div class="big">Verdict: '
            f'{html.escape(BS.verdict(s0.delta, s0.lo, s0.hi))}</div><div class="bu-sub">95 % interval [{s0.lo:+.3f}, {s0.hi:+.3f}] from resampling the '
            f'{len(m)} frames (paired, 1000 resamples). If the interval crosses 0, the change is not proven on this frame set.</div></div>'
            f'<div class="bu-sub" style="white-space:nowrap">Changed settings: {len(diff)} · see bottom</div></div></div>')

    with st.container(key="card_side"):
        st.subheader("Side by side")
        show = pd.DataFrame({"Metric": t.metric, f"A: {ra['experiment']}": [f.format(v) if np.isfinite(v) else "—" for f, v in zip(t.fmt, t.A)],
                             f"B: {rb['experiment']}": [f.format(v) if np.isfinite(v) else "—" for f, v in zip(t.fmt, t.B)],
                             "Δ (B − A)": [("+" if d > 0 else "") + f.format(d).replace("+", "") if np.isfinite(d) else "—" for f, d in zip(t.fmt, t.delta)],
                             "95 % interval": [f"[{_signed(f, lo)}, {_signed(f, hi)}]" if np.isfinite(lo) else "—" for f, lo, hi in zip(t.fmt, t.lo, t.hi)]})

        def tint_row(rw):
            i = rw.name
            d, better = t.delta.iloc[i], t.better.iloc[i]
            c = "" if not np.isfinite(d) or d == 0 or better == 0 else (f"color:{T.good()}" if d * better > 0 else f"color:{T.bad()}")
            return ["", "", "", c, ""]
        U.dataframe(show.style.apply(tint_row, axis=1), hide_index=True, width="stretch")
        st.caption("Better is green, worse orange, unchanged grey. Intervals: paired bootstrap over frames.")

    c1, c2 = st.columns(2)
    cnt, pts = FL.flip_matrix(m)
    with c1.container(key="card_flip"):
        st.subheader("Which frames changed outcome")
        flip_grid(cnt, pts, m)
        st.caption("Rows are A's outcome, columns B's; the diagonal is unchanged frames. Cells show frames and, below, the points B gained (green) or lost "
                   "(orange); click one to list its frames.")
    with c2.container(key="card_bridge"):
        st.subheader("How the score moved: A → B")
        steps = FL.bridge(m)
        U.plot(P.bridge(float(m.points_a.sum()), steps, float(m.points_b.sum())), "cmp_bridge")
        st.caption(f"A's {m.points_a.sum():,.0f} points, plus or minus each kind of flip, give B's {m.points_b.sum():,.0f}. 'same class': points that "
                   "moved inside a class (for example 1σ→2σ within 1–8σ).")
    cell = st.session_state.get("cmp_cell")
    if cell:
        sel = m[(m.cls_a == cell[0]) & (m.cls_b == cell[1])]
        with st.container(key="card_cell"):
            x, y = st.columns([5, 1])
            x.markdown(f"**{len(sel)} frames: A {cell[0]} → B {cell[1]}**")
            if y.button("Close", key="cmp_cell_close"):
                st.session_state.pop("cmp_cell")
                st.rerun()
            U.dataframe(U.fmt_table(sel[["filename", "points_a", "points_b", "delta", "cause_a", "cause_b", "alt"]].rename(columns={
                "filename": "Frame", "points_a": "A points", "points_b": "B points", "delta": "Δ points", "cause_a": "A cause", "cause_b": "B cause", "alt": "Altitude m"}),
                {"A points": "{:+.0f}", "B points": "{:+.0f}", "Δ points": "{:+.0f}", "Altitude m": "{:.0f}"}), hide_index=True, width="stretch")

    with st.container(key="card_delta"):
        a, b = st.columns([3, 2], vertical_alignment="bottom")
        a.subheader("Every frame whose points changed")
        b.caption("Sorted from biggest loss to biggest gain · click a bar to see the frame in both runs")
        if (m.delta != 0).any():
            ev = U.plot(P.delta_bars(m), "cmp_delta", select=True)
            for p in U.selected_points(ev):
                if p.get("customdata"):
                    st.session_state["cmp_frame"] = p["customdata"][0]
        else:
            U.reason("no frame changed points")
    if st.session_state.get("cmp_frame") in set(m.filename):
        with st.container(key="card_sbs"):
            side_by_side(m, da, db, ra, rb, st.session_state["cmp_frame"])

    c3, c4 = st.columns(2)
    with c3.container(key="card_altcmp"):
        st.subheader("By altitude band")
        ds = D.load_dataset(ra["dataset"])
        bt = CM.band_compare(da, db, AL.band_edges(ds)).rename(columns={
            "band": "Band", "frames": "Frames", "score_a": "A score", "score_b": "B score", "delta": "Δ score", "answered_a": "A answered %",
            "answered_b": "B answered %"})
        tint = lambda v: "" if not isinstance(v, float) or not np.isfinite(v) or v == 0 else (f"color:{T.good()}" if v > 0 else f"color:{T.bad()}")  # noqa: E731
        U.dataframe(U.fmt_table(bt, {"A score": "{:.3f}", "B score": "{:.3f}", "Δ score": "{:+.3f}"} | {c: "{:.1f}" for c in ("A answered %", "B answered %")},
                                lambda s: s.map(tint, subset=["Δ score"])), hide_index=True, width="stretch")
        st.caption("Catches a change that helps high frames but costs low ones.")
    with c4.container(key="card_funnelab"):
        st.subheader("By pipeline stage")
        U.plot(P.funnel_ab(FN.funnel(da), FN.funnel(db)), "cmp_funnel")

    with st.container(key="card_flipped"):
        a, b = st.columns([3, 2], vertical_alignment="center")
        order = b.segmented_control("order", ["Losses first", "Gains first"], default="Losses first", key="cmp_order", label_visibility="collapsed")
        fl = FL.flipped(m, losses_first=order != "Gains first")
        a.subheader(f"Flipped frames ({len(fl)})")
        show = pd.DataFrame({"Frame": fl.filename, "A outcome": fl.cls_a, "B outcome": fl.cls_b, "Δ points": fl.delta, "A cause": fl.cause_a.map(C.label),
                             "B cause": fl.cause_b.map(C.label), "Altitude m": fl.alt})
        if len(show):
            ev = U.dataframe(U.fmt_table(show, {"Δ points": "{:+.0f}", "Altitude m": "{:.0f}"}, lambda s: s.map(
                lambda v: f"color:{T.good()}" if v > 0 else f"color:{T.bad()}", subset=["Δ points"])), hide_index=True, on_select="rerun",
                selection_mode="single-row", key="cmp_flipped", width="stretch")
            for i in U.selected_rows(ev, len(fl)):
                if st.session_state.get("cmp_frame") != fl.filename.iloc[i]:
                    st.session_state["cmp_frame"] = fl.filename.iloc[i]
                    st.rerun()
            st.caption("Click a row to see the frame in both runs (above the altitude table).")
        else:
            U.reason("no frame changed outcome class")

    with st.container(key="card_config"):
        st.subheader("What changed between the runs")
        if len(diff):
            U.dataframe(diff.rename(columns={"setting": "Setting"}), hide_index=True, width="stretch")
        else:
            U.reason("the resolved config.yaml files, commits, GPUs and draft flags are identical")
        for tag, run, r in (("A", la[0], ra), ("B", lb[0], rb)):
            if run["diff"]:
                with st.expander(f"Uncommitted changes of {tag} ({U.run_label(r)}): changes.diff"):
                    st.code(run["diff"][:20000], language="diff")
        st.caption("The resolved config.yaml of each run (configs/serve/r3.yaml + the experiment's changes), plus commit, GPU and uncommitted changes.")
