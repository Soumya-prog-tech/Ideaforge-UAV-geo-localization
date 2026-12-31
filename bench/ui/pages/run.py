"""Run: one run in depth, the main debugging page. Where every lost point went and which stage lost it, by altitude, the gate, the map,
time, and every frame (a click opens it)."""

import html
import json

import numpy as np
import pandas as pd
import streamlit as st

from bench.analysis import altitude as AL
from bench.analysis import causes as C
from bench.analysis import cutoff as CU
from bench.analysis import flights as FT
from bench.analysis import funnel as FN
from bench.analysis import gate as G
from bench.analysis import positions as PO
from bench.analysis import rows as RW
from bench.analysis import summary as SM
from bench.analysis import timing as TM
from bench.core import refs
from bench.ui import data as D
from bench.ui import images as I
from bench.ui import plots as P
from bench.ui import theme as T
from bench.ui import widgets as U


def pick_run(rows: pd.DataFrame, f: dict) -> dict | None:
    """The run of the page: ?run= (any reference), else the newest run of the filters; the sidebar lists the filtered runs."""
    ref = U.qp("run")
    row = D.resolve(ref, rows) if ref else None
    if ref and row is None:
        st.error(f"Run {ref!r}: {D.resolve_error(ref, rows)}")
    pool = RW.filter_rows(rows, f["dataset"], f["frames"], f["owner"], f["drafts"], f["smoke"]).sort_values(["date", "run_id"], ascending=False)
    if row is None and len(pool):
        row = pool.iloc[0].to_dict()
    if row is not None and row["run_id"] not in set(pool.run_id):
        pool = pd.concat([rows[rows.run_id == row["run_id"]], pool])
    st.sidebar.markdown("**Run**")
    for r in pool.head(12).itertuples():
        score = D.fmt(r.accuracy_score) if r.smoke != "yes" else "—"
        lab = f"**{r.experiment}{' · smoke' if r.smoke == 'yes' else ''}** · {score}  \n{r.ref} · {r.owner.split()[0]} · {r.date[5:10]} {r.date[11:]}"
        if st.sidebar.button(lab, key=f"runpick_{r.run_id}", width="stretch", type="primary" if row and r.run_id == row["run_id"] else "secondary"):
            U.go("run", run=r.ref)
    return row


def header(row: dict, base: dict | None, df: pd.DataFrame) -> None:
    st.html(f'<div class="bu-crumb">{U.link("leaderboard", "Leaderboard")} / {html.escape(row["experiment"])} / {refs.short_ref(row["run_id"])}</div>')
    a, b, c = st.columns([6, 1.2, 1.2], vertical_alignment="bottom")
    a.html(f'<h1 style="margin:0">{html.escape(row["experiment"])} <span class="bu-mono" style="font-weight:400;font-size:1.3rem;color:var(--label)">'
           f'{refs.short_ref(row["run_id"])}</span></h1>')
    when = pd.to_datetime(row["date"])
    flags = (" · <b>smoke</b>" if row["smoke"] == "yes" else "") + (" · <b>draft</b> (uncommitted changes)" if row["uncommitted_changes"] == "yes" else "")
    a.html(f'<div class="bu-sub">{html.escape(row["owner"])} · {when.day} {when:%b %Y, %H:%M} · commit <span class="bu-mono">{row["git_commit"]}</span> · '
           f'{row["dataset"]} · {row["frames_set"]} {int(row["frames"])} frames · {html.escape(str(row["gpu"]).replace("NVIDIA GeForce ", ""))}{flags}</div>')
    if b.button("Compare with…", width="stretch", disabled=not base or base["run_id"] == row["run_id"],
                help="compare against the baseline (sidebar)" if base else "no baseline"):
        U.go("compare", a=refs.short_ref(base["run_id"]), b=refs.short_ref(row["run_id"]))
    fails = C.failures(df)
    if c.button("Next failure →", type="primary", width="stretch", disabled=not len(fails)):
        U.go("frame", run=refs.short_ref(row["run_id"]), frame=fails.iloc[0].filename)


def score_cards(m: dict, mb: dict | None) -> None:
    g = lambda k: None if mb is None else mb[k]                                                     # noqa: E731
    U.cards([
        {"label": "Accuracy score", "value": D.fmt(m["acc"]), "sub": f"{D.fmt(m['final60'], '{:.2f}')} / 60 · {m['points']:,.0f} points",
         "delta": U.delta_html(m["acc"], g("acc"))},
        {"label": "Answered", "value": D.fmt(m["answered_pct"], "{:.1f} %"), "sub": f"{m['n_ans']} of {m['n']} · {m['declined']} declined",
         "delta": U.delta_html(m["answered_pct"], g("answered_pct"), "{:+.1f} pp", 0)},
        {"label": "Wrong answers", "value": m["wrong"], "sub": "beyond 8σ, −20 each", "delta": U.delta_html(m["wrong"], g("wrong"), "{:+.0f}", -1)},
        {"label": "Within 1σ", "value": D.fmt(m["within1_pct"], "{:.1f} %"), "sub": f"{m['n_within1']} frames at +10",
         "delta": U.delta_html(m["within1_pct"], g("within1_pct"), "{:+.1f} pp")},
        {"label": "Points the gate gives away", "value": D.fmt(m["gate_away"]), "sub": f"perfect gate would score {D.fmt(m['perfect'])}",
         "delta": U.delta_html(m["gate_away"], g("gate_away"), "{:+.3f}", -1)},
        {"label": "Median time", "value": D.fmt(m["median"], "{:.2f} s"), "sub": f"p90 {D.fmt(m['p90'], '{:.2f}')} · max {D.fmt(m['max'], '{:.2f}')}",
         "delta": U.delta_html(m["median"], g("median"), "{:+.2f} s", -1)},
    ])


def where_points_went(df: pd.DataFrame) -> None:
    with st.container(key="card_points"):
        n = len(df)
        a, b = st.columns([3, 2], vertical_alignment="bottom")
        a.subheader(f"Where the points went: {df.points.sum():,.0f} earned of {10 * n:,}")
        b.caption("Every frame gets one main cause · click a segment or a row for its frames")
        ev = U.plot(P.points_bar(df, n), "run_points_bar", select=True)
        for p in U.selected_points(ev):
            if p.get("customdata") and p["customdata"][0] != "right":
                st.session_state["run_cause"] = [p["customdata"][0]]
        bc = C.by_cause(df)
        if not len(bc):
            U.reason("no point was lost")
            return
        t = pd.DataFrame({"Cause": bc.label, "What": bc.what, "Frames": bc.frames, "Points lost": bc.lost,
                          "Share of lost": 100 * bc.share, "Stage to fix": bc.stage})
        styled = t.style.apply(lambda col: [f"border-left:6px solid {C.colour(k)}" for k in bc.cause], subset=["Cause"])
        ev = U.dataframe(styled, hide_index=True, on_select="rerun", selection_mode="single-row", key="run_cause_table", width="stretch",
                          column_config={"Share of lost": st.column_config.ProgressColumn(f"Share of {bc.lost.sum():,.0f} lost", format="%.0f %%",
                                                                                          min_value=0, max_value=100),
                                         "Points lost": st.column_config.NumberColumn(format="%.0f")})
        for i in U.selected_rows(ev, len(bc)):
            st.session_state["run_cause"] = [bc.cause.iloc[i]]
        if st.session_state.get("run_cause"):
            st.info(f"The frame table at the bottom shows only: {', '.join(C.label(k) for k in st.session_state['run_cause'])}.")
        m = SM.run_summary(df)
        st.caption(f"Lost points = 10 − points per frame, so the causes add up to {10 * n:,} − {m['points']:,.0f} = {df.lost.sum():,.0f}. "
                   f"'Declined, would score': {m['declined_good']} frames whose position was within 4σ; answering them would have earned "
                   f"{m['declined_good_points']:,.0f} of their {10 * m['declined_good']} points.")


def funnel_and_bands(df: pd.DataFrame) -> None:
    a, b = st.columns(2)
    with a.container(key="card_funnel"):
        st.subheader("Pipeline funnel")
        U.plot(P.funnel_bars(FN.funnel(df)), "run_funnel")
        v = FN.verify_numbers(df)
        st.caption(f"Every bar is % of all {v['n']} frames. Coarse top 50 → CFOG top 10 → most inliers: each counts the frames that also passed "
                   f"the step before. Of the {v['n_saw']} frames where verify tried the truth candidate, its most-inlier candidate was the truth on "
                   f"{D.fmt(v['max_truth_of_saw_pct'], '{:.1f} %')} (the results row's verify_max_is_truth_pct). Verify tried "
                   f"{D.fmt(v['tried_all_mean'], '{:.2f}')} candidates per frame over all frames, {D.fmt(v['tried_saw_mean'], '{:.2f}')} over the "
                   f"frames where it tried the truth (the row's verify_candidates_tried_mean) · coarse top-1 "
                   f"{D.fmt(v['coarse_top1_pct'], '{:.1f} %')} · early exit on {D.fmt(v['early_exit_pct'], '{:.1f} %')}.")
    with b.container(key="card_bands"):
        st.subheader("Outcome by scoring band")
        U.plot(P.outcome_bands(FN.band_counts(df)), "run_bands")
        st.caption("Frames per band of the error in σ; under each bar, the points that band earns.")


def _open_frames(ev, row) -> None:
    for p in U.selected_points(ev):
        cd = p.get("customdata")
        if cd and isinstance(cd[0], str) and cd[0].lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff")):
            U.go("frame", run=refs.short_ref(row["run_id"]), frame=cd[0])


def band_table_key() -> str:
    """The key of the band table. A table keeps its selection while its key is the same, so clearing the band changes the key (a new widget,
    nothing selected): setting a dataframe's selection from code is not possible."""
    return f"run_band_table_{st.session_state.get('_run_band_gen', 0)}"


def clear_band() -> None:
    """Back to all frames: forget the band and the band table's selection, or the selected row would apply the band again at the next rerun."""
    st.session_state.pop("run_band", None)
    st.session_state.pop(band_table_key(), None)
    st.session_state["_run_band_gen"] = st.session_state.get("_run_band_gen", 0) + 1


def by_altitude(df: pd.DataFrame, ds: dict | None, row: dict, full: pd.DataFrame) -> None:
    """df: the frames the page shows (one band when a band is selected); full: every frame of the run. The band table is built from full, so it
    always lists every band (its rows keep their numbers and the active band is marked); the bins and charts below use df."""
    with st.container(key="card_alt"):
        a, b = st.columns([3, 2], vertical_alignment="bottom")
        a.subheader("By altitude")
        b.caption("Bands from the dataset file · click a band to filter the whole page to it")
        edges = AL.band_edges(ds)
        g = FN.group_table(full.assign(_band=AL.band_of(full.alt, edges)), "_band")
        t = pd.DataFrame({"Band": g._band.astype(str), "Frames": g.frames.astype(int), "Score": g.score, "Answered %": g.answered,
                          "Within 1σ %": g.within_1s, "Coarse top 50 %": g.coarse_top50, "CFOG top 10 %": g.cfog_top10, "Median s": g.median_s})
        empty = t[t.Frames == 0].Band.tolist()
        t = t[t.Frames > 0].reset_index(drop=True)
        active = st.session_state.get("run_band")
        mark = lambda s: s.apply(lambda r_: [f"background-color:{T.HL_ROW};font-weight:600" if r_["Band"] == active else "" for _ in r_], axis=1)  # noqa: E731
        ev = U.dataframe(U.fmt_table(t, {"Score": "{:.3f}"} | {c: "{:.1f}" for c in t.columns[3:]}, mark if active else None), hide_index=True,
                         on_select="rerun", selection_mode="single-row", key=band_table_key(), width="stretch")
        for i in U.selected_rows(ev, len(t)):
            if st.session_state.get("run_band") != t.Band.iloc[i]:
                st.session_state["run_band"] = t.Band.iloc[i]
                st.rerun()
        if active:
            st.caption(f"Highlighted: {active}, the band the whole page shows. Click another band to switch, or 'Show all frames' at the top.")
        if empty:
            U.reason(f"no frames {' or '.join(b.lower() for b in empty)} in {row['dataset']} ({row['frames_set']})")
        fb = df.assign(_bin=AL.fine_bin_of(df.alt))
        gb = FN.group_table(fb, "_bin")
        gb = gb[gb.frames > 0]
        st.markdown("**Outcome mix per altitude bin**")
        U.plot(P.outcome_mix(fb, "_bin"), "run_alt_mix")
        st.caption("Finer bins than the dataset's bands (100–300, 300–600, 600–1000, 1000–1500, 1500–2000, 2000–3000 m); empty bins are hidden.")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Error vs altitude**")
            _open_frames(U.plot(P.error_vs_altitude(df), "run_err_alt", select=True), row)
            st.caption("Every frame with a position (answered or not), error in metres; 1σ / 4σ / 8σ curves behind (σ grows with GSD).")
        with c2:
            st.markdown("**Funnel per bin**")
            U.plot(P.funnel_by_bin(gb, "_bin"), "run_alt_funnel")
            st.caption("Which stage breaks first as altitude rises.")
        c3, c4 = st.columns(2)
        with c3:
            st.markdown("**Time per bin**")
            U.plot(P.time_by_bin(gb, "_bin"), "run_alt_time")
        with c4:
            st.markdown("**Declined, would score, per bin**")
            if gb.declined_good.sum():
                U.plot(P.count_by_bin(gb, "_bin", "declined_good", "frames declined that would have scored"), "run_alt_dg")
            else:
                U.reason("no declined frame would have scored")


def gate_panel(df: pd.DataFrame, row: dict) -> None:
    with st.container(key="card_gate"):
        auc = G.gate_auc(df)
        pts = G.gate_points(df)
        m = SM.run_summary(df)
        dg, gap = m["declined_good"], m["gate_away"]
        word = "ranks well" if np.isfinite(auc) and auc >= 0.9 else ("ranks fairly" if np.isfinite(auc) and auc >= 0.75 else "ranks poorly")
        a, b = st.columns([3, 2], vertical_alignment="bottom")
        a.subheader(f"Gate: {word} (AUC {D.fmt(auc)} for earning points), gives away {D.fmt(gap)}")
        b.caption(f"{dg} declined frames would have scored · rule: answer if expected points > 0")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Score vs share of frames answered**")
            U.plot(P.gate_curve(G.gate_curve(df), pts), "run_gate_curve")
            nop = G.no_position(df)
            k = int(nop.frames.sum())
            st.caption("The curve answers the most confident frames first and lowers the cut-off; 'Now' is what the gate did. " +
                       (f"{k} frame(s) had no position at all, so answering everything reaches {D.fmt(100 * pts['all'][0], '{:.1f} %')}, not 100 %: " +
                        "; ".join(f"{w.why} ({w.frames})" for w in nop.itertuples()) + "." if k else "Every frame had a position."))
        with c2:
            st.markdown("**Gate confidence by outcome**")
            cut, agree = CU.gate_cutoff(df)
            U.plot(P.confidence_hist(df, cut, agree), "run_gate_hist")
            st.caption(f"Gate confidence = P(not wrong) = P(error ≤ 8σ). The gate answers when its expected points E > 0; on these frames that "
                       f"happens above a confidence of {D.fmt(cut)} (the dashed line: the threshold that best separates E > 0 from E ≤ 0, agreeing "
                       f"with {D.fmt(100 * agree, '{:.1f} %')} of the gate's decisions). E > 0 needs a confidence above 2/3 whatever the other bands are "
                       f"(E ≤ 10 c − 20 (1 − c)).")
        c3, c4 = st.columns(2)
        with c3:
            st.markdown("**Reliability diagram**")
            rel = G.reliability(df)
            if len(rel):
                U.plot(P.reliability(rel), "run_gate_rel")
                st.caption("10 confidence bins: the gate confidence (predicted P(error ≤ 8σ)) against the share of frames that were within 8σ; dot size = frames.")
            else:
                U.reason("no frame has a confidence")
        with c4:
            st.markdown("**Inliers vs confidence**")
            _open_frames(U.plot(P.inliers_vs_confidence(df), "run_gate_inl", select=True), row)
        what_if(df, row)
        st.markdown("**Gate signals**")
        sig = G.signal_table(df)
        if len(sig):
            U.dataframe(U.fmt_table(sig, {c: "{:.4g}" for c in sig.columns[1:]}), hide_index=True, width="stretch")
            st.caption("Median of each gate input for the scored, declined-would-score and declined-would-not-score frames.")
        else:
            U.reason("this run's bundle has no gate signals (sig_* columns, written since phase 4 of the benchmark refactor; a new run has them)" if not G.signal_columns(df) else
                     "no scored or declined frame has a gate signal")


def frames_map(df: pd.DataFrame, ds: dict | None, row: dict) -> None:
    with st.container(key="card_map"):
        st.subheader("Failures on the map")
        ok = np.isfinite(df.lat_true) & np.isfinite(df.lon_true)
        if not ok.any():
            U.reason("no truth positions in the bundle")
            return
        d = df[ok]
        u = PO.utm_positions(d, PO.map_epsg(ds, d))
        e, n = u.te.to_numpy(), u.tn.to_numpy()
        pad = 1000.0
        base, why = I.basemap(row["dataset"], (float(e.min() - pad), float(n.min() - pad), float(e.max() + pad), float(n.max() + pad)))
        _open_frames(U.plot(P.frames_on_map(d, e, n, base), "run_map", select=True), row)
        st.caption("Each frame at its true position, coloured by outcome; hover for the frame, click to open it. " +
                   ("Basemap: the dataset's map, downsampled, from this machine." if base is not None else f"No basemap: {why}."))


def time_panel(df: pd.DataFrame, run: dict, row: dict) -> None:
    with st.container(key="card_time"):
        st.subheader(f"Time per frame: max {D.fmt(df.seconds.max(), '{:.2f}')} s of 30")
        U.plot(P.time_hist(df), "run_time_hist")
        m = SM.run_summary(df)
        st.caption(f"{m['over_30']} frame(s) over 30 s · whole run {m['total_s']:,.0f} s · peak GPU memory "
                   f"{D.fmt(row.get('peak_gpu_mem_mb'), '{:,.0f} MB')}")
        st.markdown("**20 slowest frames, by stage**")
        if run["times"]:
            slow = TM.slowest(df, 20)
            _open_frames(U.plot(P.slowest(slow), "run_slowest", select=True), row)
            none = slow[slow.no_breakdown]
            st.caption("Stage seconds from " + ("per_image.parquet." if run["times"] == "per_image" else
                                                "the STAGES lines of run.log (this run predates the t_* columns).") +
                       " Coarse is without CFOG; verify includes the fine frame; 'other' is the rest of the frame's time. " +
                       (f"⏱ hatched: {len(none)} frame(s) stopped by the hard timeout, whose STAGES line has only the total. " if len(none) else "") +
                       "Gate = the gate model alone (geoloc/serve/gate.py: 3 calibrated HistGradientBoosting folds × 300 trees × 5 bands, about "
                       "0.03 s on an idle CPU); its long times in a run are CPU-thread contention, not the model's work.")
        else:
            U.reason("no stage times: neither t_* columns in per_image.parquet nor STAGES lines in run.log")


def what_if(df: pd.DataFrame, row: dict) -> None:
    """Score the frames again with another cut-off on the gate confidence (and an optional "always answer above N inliers")."""
    st.markdown("**What-if: another answer rule**")
    st.caption("Measured on these frames: shows a direction, not a result. A rule tuned on the frames it is scored on looks better than it is.")
    cut, _ = CU.gate_cutoff(df)
    start = float(np.round(cut, 3)) if np.isfinite(cut) else round(CU.CONF_FLOOR, 3)
    run_key = (row["run_id"], st.session_state.get("run_band"), start)
    if st.session_state.get("_wi_for") != run_key or "wi_cut" not in st.session_state:   # a new run (or band): back to the actual gate
        st.session_state.update(wi_cut=start, wi_use_n=False, _wi_for=run_key)
    a, b, c, d = st.columns([2.2, 1, 2, 1.2], vertical_alignment="bottom")
    v = a.slider("Answer when the gate confidence ≥", 0.0, 1.0, step=0.001, format="%.3f", key="wi_cut",
                 help=f"starts at the gate's actual cut-off ({start:.3f}): there, the gate's own decisions are used, so Δ = 0")
    use_n = b.toggle("Inliers rule", key="wi_use_n", help="also answer every frame with a position whose most inliers reach N (adds answers, never removes one)")
    hi = int(np.nanmax(np.r_[df.verify_max_inliers.to_numpy(float), [50]]))
    n = c.slider("Also answer when most inliers ≥ N", 0, max(hi, 10), min(100, hi), 5, key="wi_n", disabled=not use_n)
    actual = abs(v - start) < 5e-4
    d.button("Actual gate", width="stretch", disabled=actual and not use_n, on_click=lambda: st.session_state.update(wi_cut=start, wi_use_n=False),
             help="back to the gate's decisions")
    w = CU.what_if(df, None if actual else v, n if use_n else None)
    st.caption(("Rule: the gate's actual decisions (answer when E > 0)" if actual else f"Rule: answer every frame with a position and a confidence ≥ {v:.3f}") +
               (f", plus every frame with ≥ {n} inliers." if use_n else "."))
    now = SM.run_summary(df)
    U.cards([{"label": "Score", "value": D.fmt(w["score"]), "sub": f"actual {D.fmt(now['acc'])}", "delta": U.delta_html(w["score"], now["acc"]).replace("vs baseline", "vs actual")},
             {"label": "Answered", "value": D.fmt(w["answered_pct"], "{:.1f} %"), "sub": f"{w['answered']} frames · actual {now['n_ans']}",
              "delta": U.delta_html(w["answered_pct"], now["answered_pct"], "{:+.1f} pp", 0).replace("vs baseline", "vs actual")},
             {"label": "Wrong answers", "value": w["wrong"], "sub": f"actual {now['wrong']}",
              "delta": U.delta_html(w["wrong"], now["wrong"], "{:+.0f}", -1).replace("vs baseline", "vs actual")},
             {"label": "Δ score vs actual", "value": D.fmt(w["delta"], "{:+.3f}"), "sub": "same frames, same positions"}], small=True)


def coarse_verify(df: pd.DataFrame, row: dict) -> None:
    c1, c2 = st.columns(2)
    with c1.container(key="card_coarse"):
        st.subheader("Coarse search")
        rb = FN.coarse_rank_bins(df)
        U.plot(P.count_bars(rb.bin, rb.frames, "rank of the truth in the coarse (DINOv2) list", pct=rb.pct,
                            colours=[P.BLUE, "#60A5FA", "#93C5FD", "#BFDBFE", "#9CA3AF"]), "run_rank_bins")
        st.caption("Where the truth candidate ranked in the coarse list (not found: not in the top 50).")
        mg = FN.coarse_margin(df)
        if mg.notna().any():
            U.plot(P.margin_box(df, mg), "run_margin")
            st.caption("Best minus second coarse score per frame, by outcome: a small margin means the coarse search could not tell its top two apart.")
        else:
            U.reason("no frame has two coarse candidates")
    with c2.container(key="card_verify"):
        st.subheader("Verify: truth against the best wrong candidate")
        tw = FN.truth_vs_wrong(df)
        if tw["n"]:
            _open_frames(U.plot(P.truth_vs_wrong_inliers(df), "run_inliers", select=True), row)
            st.caption(f"{tw['n']} frames where verify tried the truth candidate. Above the diagonal ({tw['above']}): a wrong candidate had more inliers "
                       f"than the truth. Bottom line: no wrong candidate was tried ({tw['no_wrong']}). Click a dot to open the frame.")
        else:
            U.reason("verify never tried the truth candidate in this run")


def offsets_and_attitude(df: pd.DataFrame, ds: dict | None, row: dict) -> None:
    c1, c2 = st.columns(2)
    epsg = PO.map_epsg(ds, df)
    with c1.container(key="card_offsets"):
        st.subheader("Error offsets")
        t, summ = PO.error_offsets(df, epsg, AL.band_edges(ds))
        if not len(t):
            U.reason("no answered frame with a position")
        else:
            _open_frames(U.plot(P.error_offsets(t, summ), "run_offsets", select=True), row)
            st.caption(f"Our position minus the truth for the {len(t)} answered frames, by altitude band; dotted: 1σ at each band's median GSD. Red arrow: "
                       f"the mean offset of the {summ['n_mean']} answers within 8σ, {D.fmt(summ['mean_e'], '{:+.1f}')} m east, "
                       f"{D.fmt(summ['mean_n'], '{:+.1f}')} m north ({D.fmt(summ['mean_len'], '{:.1f}')} m): a long arrow is a systematic shift "
                       f"(datum, lens or attitude), not noise." + (f" {summ['n_wrong']} wrong answer(s) left out of the mean." if summ["n_wrong"] else ""))
            offsets_table(df, t, ds, row)
    with c2.container(key="card_attitude"):
        st.subheader("Outcome vs attitude")
        meta = D.metadata_rows(row["dataset"])
        at = FT.attitude(df, meta) if meta else pd.DataFrame()
        if not len(at):
            U.reason(f"no yaw / pitch / roll for these frames: the metadata of {row['dataset']} is not on this machine")
        else:
            U.plot(P.outcome_mix(at, "tilt_bin", "camera tilt off nadir (from roll and pitch)", ""), "run_tilt")
            U.plot(P.outcome_mix(at, "sector", "heading sector (yaw: 0 = north, clockwise)", ""), "run_heading")
            st.caption("Outcome mix per bin, % of the frames in the bin (n above each bar). Tilt = arccos(cos roll · cos pitch) from metadata.csv.")


def offsets_table(df: pd.DataFrame, t: pd.DataFrame, ds: dict | None, row: dict) -> None:
    """The mean offset and its spread per altitude band, map patch and heading sector: constant (map / datum), growing with altitude
    (attitude / boresight) or turning with the heading (timing / lens)."""
    u = PO.utm_positions(df.loc[t.index], PO.map_epsg(ds, df))
    scenes = (ds or {}).get("scenes") or []
    at = FT.attitude(df.loc[t.index], D.metadata_rows(row["dataset"])).set_index("filename")
    groups = {"altitude band": pd.Categorical(t.band, AL.band_labels(AL.band_edges(ds)), ordered=True)}
    groups["map patch"] = PO.patch_of(u.te, u.tn, scenes) if scenes else pd.Series(np.nan, index=t.index)
    groups["heading sector"] = pd.Categorical(t.filename.map(at.sector), FT.SECTORS, ordered=True) if len(at) else pd.Series(np.nan, index=t.index)
    b = PO.offset_breakdown(t, {k: pd.Series(v, index=t.index) if not isinstance(v, pd.Series) else v for k, v in groups.items()})
    if not len(b):
        U.reason("no answer within 8σ to average")
        return
    show = b.rename(columns={"by": "By", "group": "Group", "frames": "Frames", "mean_e": "Mean east m", "mean_n": "Mean north m",
                             "sd_e": "SD east m", "sd_n": "SD north m", "mean_len": "Mean offset m"})
    U.dataframe(U.fmt_table(show, {c: "{:+.1f}" for c in ("Mean east m", "Mean north m")} | {c: "{:.1f}" for c in ("SD east m", "SD north m", "Mean offset m")}),
                hide_index=True, width="stretch", height=min(38 + 35 * len(show), 420))
    missing = [k for k in ("map patch", "heading sector") if not (b.by == k).any()]
    st.caption("Mean offset and its spread (SD) of the answers within 8σ, per group. The same arrow in every group: the map or its datum; one "
               "that grows with altitude: attitude or boresight; one that turns with the heading: timing or the lens. Compare a mean with its "
               "SD / √frames." + (f" No {' or '.join(missing)}: " + ("no map patches in this preprocess manifest" if "map patch" in missing else "") +
                                   ("; " if len(missing) == 2 else "") + ("no yaw in this metadata" if "heading sector" in missing else "") + "." if missing else ""))


def along_flight(df: pd.DataFrame, ds: dict | None, row: dict) -> None:
    with st.container(key="card_flight"):
        st.subheader("Along the flight")
        meta = D.metadata_rows(row["dataset"])
        times, source = FT.capture_times(df, meta, D.exif_times(row["dataset"]))
        fl = FT.flights(df, PO.map_epsg(ds, df), times, source)
        why = FT.too_short(fl)
        if why:
            U.reason(f"{why}. Order: {fl['how']}.")
            return
        order = pd.DataFrame({"f": fl["flight"], "s": fl["step"]}).sort_values(["f", "s"], kind="stable").index
        word = "flight" if fl["by"] != "space" else "group"
        _open_frames(U.plot(P.flight_strips(df.loc[order], fl["flight"].loc[order], word,
                                            "frame in capture order" if fl["by"] == "time" else
                                            "frame along a nearest-neighbour path" if fl["by"] == "space" else "frame in run order"),
                            "run_flight", select=True), row)
        n = int(fl["flight"].nunique())
        st.caption(f"{n} {word}(s), by {fl['how']}" + (" (the 8 largest are drawn)" if n > 8 else "") + ". One cell per frame, coloured by outcome, "
                   "with its altitude above. Runs of one colour show where a stretch goes wrong" +
                   (" (here a stretch of ground, not of time: these frames have no capture time)" if fl["by"] == "space" else "") +
                   ". Click a cell to open the frame.")


def thumbnails(df: pd.DataFrame, run: dict, row: dict) -> None:
    import base64
    from urllib.parse import urlencode
    with st.container(key="card_thumbs"):
        a, b = st.columns([3, 2], vertical_alignment="bottom")
        a.subheader("Failure thumbnails")
        b.caption("Normalised frames (top-down, north-up) from this machine · up to 24 per cause, worst first · click one to open it")
        fails = C.failures(df)
        if not len(fails):
            U.reason("no frame lost points")
            return
        cfg_json = json.dumps(run["cfg"], default=str)
        ref = refs.short_ref(row["run_id"])
        missing = 0
        for k in [c for c in C.LOSS_ORDER if (fails.cause == c).any()]:
            g = fails[fails.cause == k].head(24)
            cells = []
            for r in g.itertuples():
                png = I.thumbnail(row["dataset"], r.filename, cfg_json)
                if png is None:
                    missing += 1
                    continue
                href = "/frame?" + urlencode({"run": ref, "frame": r.filename})
                tip = html.escape(f"{r.filename} · {r.alt:.0f} m · {r.points:+.0f} · conf. {D.fmt(r.confidence, '{:.2f}')}")
                cells.append(f'<a href="{href}" target="_self" title="{tip}" class="bu-thumb" style="border-color:{C.colour(k)}">'
                             f'<img src="data:image/png;base64,{base64.b64encode(png).decode()}"><span>{r.points:+.0f} · {r.alt:.0f} m</span></a>')
            n_all = int((fails.cause == k).sum())
            st.html(f'<div class="bu-thumb-head"><i class="bu-dot" style="background:{C.colour(k)}"></i><b>{html.escape(C.label(k))}</b> · {n_all} frame(s)'
                    f'{f", the worst {len(g)}" if n_all > len(g) else ""}</div><div class="bu-thumbs">{"".join(cells)}</div>' if cells else
                    f'<div class="bu-thumb-head"><b>{html.escape(C.label(k))}</b> · no frame on this machine</div>')
        if missing:
            U.reason(f"{missing} frame(s) not on this machine (data/ of {row['dataset']})")


def frame_table(df: pd.DataFrame, ds: dict | None, row: dict) -> None:
    with st.container(key="card_frames"):
        a, b, c, d = st.columns([2, 2, 2.4, 1.6], vertical_alignment="bottom")
        a.subheader(f"All {len(df)} frames")
        q = b.text_input("Search", placeholder="frame name", key="run_search")
        keys = [k for k in C.CAUSES if (df.cause == k).any()]
        st.session_state["run_cause"] = [k for k in st.session_state.get("run_cause", []) if k in keys]
        st.session_state["_run_cause_w"] = st.session_state["run_cause"]
        cause = c.multiselect("Cause", keys, format_func=lambda k: f"{C.label(k)} ({int((df.cause == k).sum())})", key="_run_cause_w",
                              on_change=lambda: st.session_state.update(run_cause=st.session_state["_run_cause_w"]))
        alt = d.selectbox("Altitude", ["any"] + AL.band_labels(AL.band_edges(ds)), key="run_alt_filter")
        t = df
        if q:
            t = t[t.filename.str.contains(q, case=False, regex=False)]
        if cause:
            t = t[t.cause.isin(cause)]
        if alt != "any":
            t = t[np.asarray(AL.band_of(t.alt, AL.band_edges(ds))) == alt]
        show = pd.DataFrame({"Frame": t.filename, "Cause": t.cause.map(C.label), "Error σ": t.err_sigma, "Points": t.points, "Conf.": t.confidence,
                             "Coarse rank": t.dino_truth_rank, "CFOG rank": t.verify_rank, "Inliers": t.verify_max_inliers, "Altitude m": t.alt,
                             "Time s": t.seconds})
        fm = {"Error σ": "{:.2f}", "Conf.": "{:.3f}", "Points": "{:+.0f}", "Altitude m": "{:.0f}", "Time s": "{:.2f}", "Coarse rank": "{:.0f}",
              "CFOG rank": "{:.0f}", "Inliers": "{:.0f}"}
        ev = U.dataframe(U.fmt_table(show, fm), hide_index=True, on_select="rerun", selection_mode="single-row", key="run_frames",
                          width="stretch", height=420)
        for i in U.selected_rows(ev, len(t)):
            U.go("frame", run=refs.short_ref(row["run_id"]), frame=t.filename.iloc[i], cause=",".join(cause) if cause else None)
        st.caption(f"{len(t)} shown · click a row to open the frame page (images, candidates, matches) · sort by any column. "
                   "Coarse rank: the truth's DINOv2 rank (empty: not in the top 50); CFOG rank: its rank in the list verify gets.")


def render() -> None:
    T.brand()
    rows = D.load_rows()
    ref = U.qp("run")
    U.follow_run(D.resolve(ref, rows) if ref else None)
    f = U.filters(rows)
    row = pick_run(rows, f)
    if row is None:
        st.title("Run")
        U.reason("no run matches the filters")
        return
    run, err = D.try_load_run(row["run_id"])
    base = f["baseline"]
    if run is None:
        st.title(f"{row['experiment']} {refs.short_ref(row['run_id'])}")
        st.error(f"The bundle of this run is not available: {err}")
        return
    df = full = run["df"]
    ds = D.load_dataset(row["dataset"])
    cause_qp = U.qp("cause")                                       # a click on another page (Trends) opens the frame table on one cause
    if cause_qp and st.session_state.get("_cause_qp") != (row["run_id"], cause_qp):
        st.session_state["run_cause"] = cause_qp.split(",")
        st.session_state["_cause_qp"] = (row["run_id"], cause_qp)
    band = st.session_state.get("run_band")
    if band:
        sel = np.asarray(AL.band_of(df.alt, AL.band_edges(ds))) == band
        if sel.any():
            df = df[sel]
            x, y = st.columns([5, 1], vertical_alignment="center")
            x.warning(f"The whole page shows only the {len(df)} frames of {band}.")
            if y.button("Show all frames", width="stretch"):
                clear_band()
                st.rerun()
        else:
            clear_band()
            band = None
    mb = None
    if base and base["run_id"] != row["run_id"] and RW.comparable(base, row):
        rb, _ = D.try_load_run(base["run_id"])
        if rb is not None:
            bdf = rb["df"]
            if band:
                bdf = bdf[np.asarray(AL.band_of(bdf.alt, AL.band_edges(ds))) == band]
            mb = SM.run_summary(bdf)
    header(row, base, df)
    score_cards(SM.run_summary(df), mb)
    if base and not RW.comparable(base, row):
        st.caption(f"No Δ: the baseline {U.run_label(base)} ran {base['dataset']} / {base['frames_set']} ({int(base['frames'])} frames).")
    where_points_went(df)
    funnel_and_bands(df)
    coarse_verify(df, row)
    by_altitude(df, ds, row, full)
    gate_panel(df, row)
    offsets_and_attitude(df, ds, row)
    along_flight(df, ds, row)
    thumbnails(df, run, row)
    a, b = st.columns(2)
    with a:
        frames_map(df, ds, row)
    with b:
        time_panel(df, run, row)
    frame_table(df, ds, row)
