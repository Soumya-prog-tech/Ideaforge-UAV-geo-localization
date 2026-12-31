"""Frame: one frame of a run in depth: the decision trail, the pictures (frame, map crop with candidates, coarse heat map), the candidates,
the matches (re-run on demand on this machine's GPU) and the gate signals."""

import html
import json

import numpy as np
import pandas as pd
import streamlit as st

from bench.analysis import altitude as AL
from bench.analysis import candidates as CA
from bench.analysis import causes as C
from bench.analysis import gate as G
from bench.analysis import positions as PO
from bench.analysis import rows as RW
from bench.analysis.causes import FAIL, SORTS
from bench.core import refs
from bench.ui import data as D
from bench.ui import images as I
from bench.ui import plots as P
from bench.ui import theme as T
from bench.ui import widgets as U


def sidebar_list(df: pd.DataFrame, run_ref: str) -> tuple[pd.DataFrame, str]:
    """The sidebar: which frames (failures by default, all, or one cause) and their order."""
    keys = [k for k in C.CAUSES if (df.cause == k).any()]
    q = U.qp("cause")
    start = q.split(",")[0] if q and q.split(",")[0] in keys + ["all", FAIL] else FAIL
    opts = [FAIL, "all"] + keys
    if st.session_state.get("_fr_cause_qp") != q:                 # a new link sets the filter once; afterwards the sidebar does
        st.session_state["fr_cause"] = start
        st.session_state["_fr_cause_qp"] = q
    names = {FAIL: f"Failures: lost points ({int((df.lost > 0).sum())})", "all": f"All ({len(df)})"}
    cause = U.keep("selectbox", "Frames shown", "fr_cause", start, opts,
                   format_func=lambda k: names.get(k) or f"{C.label(k)} ({int((df.cause == k).sum())})")
    sort = U.keep("selectbox", "Sort by", "fr_sort", "Points lost", list(SORTS))
    return C.frame_list(df, cause, sort), cause


def sidebar_window(lst: pd.DataFrame, k: int, run_ref: str, cause: str) -> None:
    """14 frames around the current one, each with a bar in its cause's colour."""
    st.sidebar.markdown("**Frames** (keys: ← → to step)")
    lo = max(0, min(k - 6, len(lst) - 14))
    css = []
    for i in range(lo, min(len(lst), lo + 14)):
        r = lst.iloc[i]
        css.append(f".st-key-fr_pick_{i} button {{border-left:6px solid {C.colour(r.cause)} !important}}")
        lab = f"`{r.filename[:22]}`  \n{C.label(r.cause)} · {r.alt:.0f} m · conf. {D.fmt(r.confidence, '{:.2f}')} · {r.points:+.0f}"
        if st.sidebar.button(lab, key=f"fr_pick_{i}", width="stretch", type="primary" if i == k else "secondary", help=C.CAUSES[r.cause][3]):
            U.go("frame", run=run_ref, frame=r.filename, cause=cause)
    st.sidebar.html("<style>" + "\n".join(css) + "</style>")
    if len(lst) > 14:
        st.sidebar.caption(f"showing {lo + 1}–{min(len(lst), lo + 14)} of {len(lst)}")


def trail(r, cfg: dict) -> None:
    top_k = (cfg.get("verify") or {}).get("top_k", 10)
    early = (cfg.get("verify") or {}).get("early_exit_inliers")
    p_pts = G.p_earns(r.P)
    steps = [
        ("Coarse search", f"truth rank {D.fmt(r.dino_truth_rank, '{:.0f}')} / 50", "DINOv2 over the search disc, best of the headings tried"),
        ("CFOG re-rank", f"truth rank {D.fmt(r.verify_rank, '{:.0f}')} / {top_k}", "which candidates verify gets to see"),
        ("Verify", f"{int(r.candidates_tried)} candidates · max {D.fmt(r.verify_max_inliers, '{:.0f}')} inliers",
         f"early exit at {early} inliers: {'yes' if r.early_exit else 'no'}"),
        ("Gate", f"E {D.fmt(r.E, '{:+.2f}')} pts · P(≤ 8σ) {D.fmt(r.confidence, '{:.3f}')}",
         f"P(earns points, ≤ 4σ) {D.fmt(p_pts, '{:.3f}')} · answer only if E > 0"),
        ("Answer", "match" if r.answered else "no match", f"scored {r.points:+.0f}" + (f" in {r.seconds:.1f} s" if np.isfinite(r.seconds) else "")),
    ]
    lost = C.lost_step(r)
    parts = []
    for i, (t, m, s) in enumerate(steps, 1):
        parts.append(f'<div class="bu-step{" lost" if i == lost else ""}"><span class="n">{i}</span><span class="t">{t}</span>'
                     f'<div class="m">{html.escape(m)}</div><div class="s">{html.escape(s)}</div></div>')
    st.html(f'<div class="bu-steps">{"".join(parts)}</div>')
    st.caption(("The orange box is the step where this frame was lost (from its main cause). " if lost else "This frame earned its +10: no step lost it. ") +
               "Gate: the gate confidence is P(not wrong) = P(error ≤ 8σ) (the fact card above); P(earns points) = P(error ≤ 4σ) is a smaller number "
               "from the same five band probabilities; the gate answers when the expected points E > 0.")


def images_row(r, row: dict, run: dict, ds, epsg: int, cands: pd.DataFrame) -> None:
    with st.container(key="card_images"):
        a, b = st.columns([3, 2], vertical_alignment="center")
        a.subheader("Images")
        view = b.segmented_control("view", ["Raw frame", "Normalised (top-down, north-up)"], default="Normalised (top-down, north-up)",
                                   key="fr_view", label_visibility="collapsed")
        c1, c2, c3 = st.columns(3)
        with c1:
            if view == "Raw frame":
                im, why = I.raw_frame(row["dataset"], r.filename)
                st.image(im, width="stretch") if im is not None else U.reason(why)
            else:
                nv, why = I.normalised_frame(row["dataset"], r.filename, json.dumps(run["cfg"], default=str))
                if nv is not None:
                    st.image(nv[0], width="stretch")
                    why = f"warped top-down and north-up at {nv[2]:.2f} m/px (geoloc.normalize, at the metadata heading)"
                else:
                    U.reason(why)
            st.caption(f"**Thermal frame** · from this machine's data/ · {why if view != 'Raw frame' else 'as recorded, stretched'}")
        u = PO.utm_positions(pd.DataFrame([r]), epsg).iloc[0]
        te, tn = float(u.te), float(u.tn)
        ours = (float(u.oe), float(u.on)) if np.isfinite(u.oe) else None
        meta = D.metadata_rows(row["dataset"]).get(r.filename)
        prior = tuple(float(v) for v in PO.to_utm(float(meta["lat_sc"]), float(meta["lon_sc"]), epsg)) if meta and meta.get("lat_sc") else None
        radius = float((run["cfg"].get("prior") or {}).get("radius_m", 5000))
        show = cands.head(10) if len(cands) else cands
        span = CA.crop_span(show, float(np.hypot(ours[0] - te, ours[1] - tn)) if ours else None, radius, prior is not None)
        with c2:
            crop, why = I.map_crop(row["dataset"], float(te), float(tn), span, 640)
            U.plot(P.map_with_candidates(crop, (float(te), float(tn)), ours, show, prior, radius, st.session_state.get("fr_hl"), span), "fr_map")
            st.caption("**Map around the truth** · ✕ truth · blue: our position · 1–10: candidates after CFOG · dashed: search disc" +
                       ("" if crop is not None else f" · no map: {why}"))
        with c3:
            co, _ = I.cached_replay(run["dir"], r.filename)
            if co is not None:
                U.plot(P.heat_map(co), "fr_heat")
                st.caption("**Coarse search heat map** · DINOv2 similarity over the search window (max over the headings tried), truth ✕, "
                           "numbers: DINOv2 ranks. Replayed on this machine.")
            else:
                st.html('<div style="height:250px;border:1px dashed #D1D5DB;border-radius:8px;display:flex;align-items:center;justify-content:center;'
                        'color:var(--muted);font-size:.85rem;text-align:center;padding:12px">The heat map is not stored in the run.<br>'
                        'Replaying the coarse search needs the GPU (about a minute the first time: the serve path starts).</div>')
                if st.button("Compute the heat map (local GPU)", key="fr_heat_btn"):
                    with st.spinner("Replaying the coarse search on the GPU…"):
                        ok, msg = I.run_replay(row["run_id"], r.filename, verify=False)
                    st.toast("heat map ready" if ok else f"replay failed: {msg}")
                    if ok:
                        st.rerun()
                    st.error(msg)
                st.caption("**Coarse search heat map** · computed once, cached under outputs/runs/<run>/frames/<frame>/.")


def overlay_card(r, row: dict, run: dict, epsg: int) -> None:
    """The normalised frame drawn over the map, centred on our position (or the truth), blended or as a checkerboard."""
    with st.container(key="card_overlay"):
        u = PO.utm_positions(pd.DataFrame([r]), epsg).iloc[0]
        has_ours = bool(np.isfinite(u.oe))
        a, b, c, d = st.columns([2.3, 1.5, 1.7, 1.5], vertical_alignment="bottom")
        a.subheader("Overlay: the frame on the map")
        on_truth = b.toggle("Centre on the truth", key="ov_truth", value=not has_ours, disabled=not has_ours,
                            help="off: the frame is placed at our position; on: at the truth" if has_ours else "this frame has no position of ours")
        mode = c.segmented_control("Mode", ["Blend", "Checkerboard"], default="Blend", key="ov_mode", label_visibility="collapsed") or "Blend"
        op = d.slider("Frame opacity", 0.0, 1.0, 0.6, 0.05, key="ov_op", disabled=mode == "Checkerboard")
        ce, cn = (u.te, u.tn) if on_truth or not has_ours else (u.oe, u.on)
        res, why = I.overlay(row["dataset"], r.filename, json.dumps(run["cfg"], default=str), float(ce), float(cn))
        if res is None:
            U.reason(why)
            return
        mg, fr, valid, ext, fp, g = res
        U.plot(P.overlay(mg, fr, valid, ext, op, 24 if mode == "Checkerboard" else None, fp, (u.te - ce, u.tn - cn),
                         (u.oe - ce, u.on - cn) if has_ours else None), "fr_overlay")
        st.caption(f"The thermal frame warped top-down and north-up ({g:.2f} m/px, at the metadata attitude) with the point the pipeline answers "
                   f"with (below the camera) on {'the truth' if on_truth or not has_ours else 'our position'}; orange: its footprint; ✕ truth; blue: our "
                   "position. Map and frame from this machine; where the two disagree, the frame is not where its centre says.")


def candidates_table(cands: pd.DataFrame, r) -> None:
    with st.container(key="card_cands"):
        a, b = st.columns([3, 2], vertical_alignment="center")
        a.subheader("Candidates")
        all50 = b.toggle("Show all 50 (top 10 after CFOG otherwise)", key="fr_all50")
        if not len(cands):
            U.reason("no coarse candidate recorded for this frame")
            return
        t = cands if all50 else cands.head(10)
        show = pd.DataFrame({"CFOG rank": t.cfog_rank, "DINOv2 rank": t.dino_rank, "DINOv2 score": t.dino_score, "CFOG score": t.cfog_score,
                             "Verified": t.verified.map(lambda v: "—" if v is None else ("yes" if v else "no")), "Inliers": t.inliers,
                             "To truth (m)": t.dist_m, "To truth (σ)": t.dist_sigma, "Tags": t.tags})
        fm = {"DINOv2 score": "{:.4f}", "CFOG score": "{:.3f}", "Inliers": "{:.0f}", "To truth (m)": "{:,.0f}", "To truth (σ)": "{:.1f}",
              "CFOG rank": "{:.0f}", "DINOv2 rank": "{:.0f}"}
        styled = U.fmt_table(show, fm, lambda s: s.apply(lambda row_: [f"background-color:{T.HL_ROW}" if row_["Tags"] else "" for _ in row_], axis=1))
        has_cfog = bool(np.isfinite(t.cfog_score).any())
        ev = U.dataframe(styled, hide_index=True, on_select="rerun", selection_mode="single-row", key="fr_cands", width="stretch",
                          height=min(36 * (len(show) + 1) + 3, 420),
                          column_config={"CFOG score": st.column_config.NumberColumn(format="%.3f", help="the candidate's CFOG score that the rerank "
                                                                                    "fused with the DINOv2 score" if has_cfog else "not recorded in this run")})
        for i in U.selected_rows(ev, len(t)):
            hl = t.cfog_rank.iloc[i]
            if st.session_state.get("fr_hl") != hl:
                st.session_state["fr_hl"] = hl
                st.rerun()
        st.caption("Click a row to ring that candidate on the map. Truth: the best-ranked candidate within 8σ of the truth; chosen: the one verify "
                   "answered with. " + ("CFOG score: the candidate's CFOG score, stored since bench ui; empty where CFOG gave none." if has_cfog else
                                        "CFOG scores are stored for runs made since bench ui; this run has only the CFOG order."))


def matches(r, row: dict, run: dict, cands: pd.DataFrame) -> None:
    with st.container(key="card_matches"):
        a, b = st.columns([3, 2], vertical_alignment="center")
        a.subheader("Matches: chosen candidate vs truth candidate")
        chosen, truth = CA.replay_ranks(r, cands)
        if b.button("Re-run verify on this frame (local GPU)", key="fr_verify_btn", width="stretch", disabled=chosen is None):
            with st.spinner("XoFTR + MAGSAC++ on the chosen and the truth candidates…"):
                ok, msg = I.run_replay(row["run_id"], r.filename, verify=True, chosen=chosen, truth=truth)
            if ok:
                st.rerun()
            st.error(f"Re-run failed: {msg}")
        _, ve = I.cached_replay(run["dir"], r.filename)
        if ve is None:
            U.reason("not computed yet: the button re-runs verify for the chosen and the truth candidates (a minute the first time; nothing leaves this machine)")
            return
        c1, c2 = st.columns(2)
        for col, role, title in ((c1, "chosen", "Chosen candidate"), (c2, "truth", "Truth candidate")):
            s = ve["summary"].get(role, {})
            with col:
                if f"{role}_query" in ve:
                    st.image(I.match_picture(ve[f"{role}_query"], ve[f"{role}_map"], ve[f"{role}_pq"], ve[f"{role}_pm"], ve[f"{role}_inl"]),
                             width="stretch")
                    st.caption(f"**{title}** (DINOv2 #{s.get('rank')}) · thermal left, map right · {s.get('inliers')} inliers of {s.get('matches')} "
                               f"matches · {'verified' if s.get('verified') else 'not verified'} · {s.get('polarity', '')} polarity")
                else:
                    U.reason(f"{title}: {s.get('missing', 'no candidate')}")
        U.legend([("Inlier", "#16A34A"), ("Outlier", "#B91C1C")])
        st.caption(f"Matched at {float(ve['gsd']):.2f} m/px. Same candidate on both sides when verify chose the truth.")


def gate_signals(r, df: pd.DataFrame) -> None:
    with st.container(key="card_signals"):
        a, b = st.columns([3, 2], vertical_alignment="bottom")
        a.subheader("Why the gate decided")
        b.caption("Each signal against this run's scored frames (shaded: their 10th–90th percentile)")
        if not G.signal_columns(df):
            U.reason("this run's bundle has no gate signals (sig_* columns, written since phase 4 of the benchmark refactor; a new run has them)")
            return
        t = G.signals_of_frame(r, df)
        if not len(t) or not np.isfinite(t.value).any():
            U.reason("this frame never reached the gate (no signals)")
            return
        U.plot(P.signal_bands(t), "fr_signals")
        U.dataframe(U.fmt_table(t.rename(columns={"signal": "Signal", "value": "This frame", "p10": "Scored p10", "p90": "Scored p90", "pct": "Percentile"}),
                                 {"This frame": "{:.4g}", "Scored p10": "{:.4g}", "Scored p90": "{:.4g}", "Percentile": "{:.0f}"}),
                     hide_index=True, width="stretch")


def render() -> None:
    rows = D.load_rows()
    ref = U.qp("run")
    row = D.resolve(ref, rows) if ref else None
    if row is None:
        base = RW.default_baseline(rows)
        row = base
    T.brand(U.run_label(row) if row else "no run")
    if row is None:
        st.title("Frame")
        U.reason("no run: open a frame from a run page, or pass ?run=<ref>&frame=<name>")
        return
    if ref and D.resolve(ref, rows) is None:
        st.error(f"Run {ref!r}: {D.resolve_error(ref, rows)} — showing {U.run_label(row)}")
    run, err = D.try_load_run(row["run_id"])
    if run is None:
        st.error(f"The bundle of {U.run_label(row)} is not available: {err}")
        return
    df = run["df"]
    run_ref = refs.short_ref(row["run_id"])
    lst, cause = sidebar_list(df, run_ref)
    if not len(lst):                                                 # no failure (or none of that cause): list every frame
        lst, cause = C.frame_list(df, "all"), "all"
    name = U.qp("frame")
    if name and name not in set(df.filename):
        st.error(f"{name} is not a frame of {U.run_label(row)}")
        name = None
    if name is None or name not in set(lst.filename):
        if name is not None:                                         # the frame is outside the current list: show it, list all frames
            lst, cause = C.frame_list(df, "all"), "all"
        name = name or (lst.filename.iloc[0] if len(lst) else df.filename.iloc[0])
    k = int(np.where(lst.filename.to_numpy() == name)[0][0])
    r = lst.iloc[k]
    sidebar_window(lst, k, run_ref, cause)
    U.keyboard_steps()

    base = RW.default_baseline(rows, row["dataset"], row["frames_set"])
    crumb = U.link("run", row["experiment"] + " · " + run_ref, run=run_ref)
    st.html(f'<div class="bu-crumb">{crumb} / '
            f'{html.escape({"all": "all frames", FAIL: "failures"}.get(cause) or C.label(cause))} / frame {k + 1} of {len(lst)}</div>')
    st.html(f'<h1 class="bu-mono" style="margin:0;font-size:1.45rem !important;word-break:break-all">{html.escape(r.filename)}</h1>')
    _, b1, b2, b3, b4 = st.columns([3, 1.1, 1, 1.6, 1.3], vertical_alignment="bottom")
    q = {"run": run_ref, "cause": None if cause == "all" else cause}
    if b1.button("← Previous", width="stretch", disabled=k == 0):
        U.go("frame", frame=lst.filename.iloc[k - 1], **q)
    if b2.button("Next →", width="stretch", disabled=k >= len(lst) - 1):
        U.go("frame", frame=lst.filename.iloc[k + 1], **q)
    in_base = base is not None and base["run_id"] != row["run_id"]
    if b3.button("Same frame in baseline", width="stretch", disabled=not in_base,
                 help=f"{U.run_label(base)}" if base else "no baseline"):
        U.go("frame", run=refs.short_ref(base["run_id"]), frame=r.filename)
    nxt = C.next_failure(df, r.order)
    if b4.button("Next failure →", type="primary", width="stretch", disabled=nxt is None):
        U.go("frame", run=run_ref, frame=nxt.filename)

    gsd = float(AL.gsd(r.alt, r.f_px))
    lab = {"scored": ("Scored", "within 1σ"), "imprecise": ("Imprecise", "answered within 1–8σ"), "wrong": ("Wrong", "answered beyond 8σ"),
           "declined_good": ("Declined", "would have scored"), "declined_bad": ("Declined", "would not have scored")}[r.outcome]
    would = r.points_if_answered if r.has_position else np.nan
    U.cards([
        {"label": "Outcome", "value": lab[0], "sub": lab[1], "hl": r.lost > 0},
        {"label": "Points", "value": f"{r.points:+.0f}", "sub": (f"would be {would:+.0f} if answered" if not r.answered and np.isfinite(would)
                                                                 else ("no position to answer" if not r.answered else f"lost {r.lost:.0f} of 10"))},
        {"label": "Error", "value": D.fmt(r.err_m, "{:.0f} m"), "sub": f"{D.fmt(r.err_sigma, '{:.2f}')} σ (σ = {r.sigma_m:.1f} m)"},
        {"label": "Altitude", "value": f"{r.alt:.0f} m", "sub": f"GSD {gsd:.2f} m/px · coarse cell {D.fmt(r.cell_m, '{:.0f} m')}"},
        {"label": "Gate confidence P(≤ 8σ)", "value": D.fmt(r.confidence, "{:.3f}"), "sub": f"P(not wrong) · expected points {D.fmt(r.E, '{:+.2f}')}"},
        {"label": "Time", "value": D.fmt(r.seconds, "{:.2f} s"), "sub": "of 30 s"},
        {"label": "Main cause", "value": C.CAUSES[r.cause][2] if r.cause != "right" else "—", "sub": C.label(r.cause)},
    ], small=True)
    with st.container(key="card_trail"):
        st.subheader("What happened, stage by stage")
        trail(r, run["cfg"])
    ds = D.load_dataset(row["dataset"])
    epsg = PO.map_epsg(ds, pd.DataFrame([r]))
    overlay_card(r, row, run, epsg)
    cands = CA.candidates(r, epsg, float(r.sigma_m))
    images_row(r, row, run, ds, epsg, cands)
    candidates_table(cands, r)
    matches(r, row, run, cands)
    gate_signals(r, df)
