"""Trends: what each experiment changed, across runs (one dataset and frame set at a time)."""

import html

import numpy as np
import streamlit as st

from bench.analysis import altitude as AL
from bench.analysis import funnel as FN
from bench.analysis import rows as RW
from bench.ui import data as D
from bench.ui import plots as P
from bench.ui import theme as T
from bench.ui import widgets as U


def render() -> None:
    T.brand()
    rows = D.load_rows()
    f = U.filters(rows)
    runs = RW.filter_rows(rows, f["dataset"], f["frames"], f["owner"], f["drafts"], f["smoke"])
    latest = RW.latest_per_experiment(runs)
    order = U.keep("selectbox", "Order experiments by", "t_order", "Score", ["Score", "Points lost", "Date"])
    st.sidebar.markdown("**Experiments shown**")
    base = f["baseline"]
    keep = [r.experiment for r in latest.itertuples()
            if st.sidebar.checkbox(r.experiment + (" (baseline)" if base and r.run_id == base["run_id"] else ""), True, key=f"t_show_{r.experiment}")]
    latest = latest[latest.experiment.isin(keep)]
    latest = latest.sort_values("date", ascending=False) if order == "Date" else RW.best_first(latest)

    st.html(f'<div class="bu-crumb">{html.escape(U.subtitle(f, "latest run per experiment"))}</div>')
    st.title("Trends across experiments")
    st.html('<div class="bu-sub">Which stage each experiment improved, what it cost in time, and how scores move over the weeks.</div>')
    if not len(latest):
        U.reason("no run matches the filters")
        return

    with st.container(key="card_lost"):
        a, b = st.columns([3, 2], vertical_alignment="bottom")
        a.subheader("Where each experiment loses points")
        b.caption("Points lost of 10 × frames · shorter bar = better · click a segment for its frames")
        items, missing = [], []
        for r in latest.itertuples():
            run, _ = D.try_load_run(r.run_id)
            if run is None:
                missing.append(r.experiment)
            else:
                items.append((r.experiment, r.run_id, run["df"]))
        if order == "Points lost":
            items.sort(key=lambda it: it[2].lost.sum())
        if items:
            ev = U.plot(P.lost_per_experiment(items), "t_lost", select=True)
            for p in U.selected_points(ev):
                cd = p.get("customdata")
                if cd:
                    U.go("run", run=cd[0].rsplit("-", 1)[-1], cause=cd[1])
            st.caption("Causes as on the run page (bench/analysis/causes.py), from each run's per_image.parquet." +
                       (f" Not shown (bundle not available): {', '.join(missing)}." if missing else ""))
        else:
            U.reason(f"no bundle available for {', '.join(missing)}")

    c1, c2 = st.columns(2)
    with c1.container(key="card_scatter"):
        st.subheader("Score vs time per frame")
        use_max = st.toggle("Max seconds (against the 30 s limit)", key="t_max")
        x = "max_s" if use_max else "median_s"
        ev = U.plot(P.score_vs_time(latest, x, RW.pareto(latest, x), 30 if use_max else None), "t_scatter", select=True)
        for p in U.selected_points(ev):
            if p.get("customdata"):
                U.go("run", run=p["customdata"][0].rsplit("-", 1)[-1])
        st.caption("Blue: the runs no other run beats on both score and time (the best score for the time). Click a dot for its run.")
    with c2.container(key="card_best"):
        st.subheader("Best score so far, by date")
        allr = runs[runs.experiment.isin(keep)]
        bsf = RW.best_so_far(allr)
        ev = U.plot(P.best_so_far(bsf), "t_best", select=True)
        for p in U.selected_points(ev):
            if p.get("customdata"):
                U.go("run", run=p["customdata"][0].rsplit("-", 1)[-1])
        st.caption("Each step up is labelled with the experiment that beat the previous best; grey dots are every run.")

    c3, c4 = st.columns(2)
    with c3.container(key="card_funnel"):
        st.subheader("Funnel per experiment")
        t, big = FN.funnel_table(latest, base if base and RW.comparable(base, latest.iloc[0].to_dict()) else None)

        def mark(col):
            return [f"background-color:{T.HL_CELL};font-weight:600" if big.get(col.name) == i else "" for i in col.index]
        U.dataframe(t.style.apply(mark).format("{:.1f} %", na_rep="—"), width="stretch")
        st.caption("From the results rows. Every stage is % of all frames except the most-inliers row, which is % of the frames where verify tried the "
                   "truth candidate (the row's verify_max_is_truth_pct; the run page's funnel shows it of all frames). Highlighted: each experiment's "
                   "stage that moved most against the baseline.")
    with c4.container(key="card_altband"):
        st.subheader("Score per altitude band")
        ds = D.load_dataset(f["dataset"]) if f["dataset"] else None
        sc, an = RW.band_scores(latest, AL.band_labels(AL.band_edges(ds)))
        text = sc.copy().astype(object)
        for c in sc:
            text[c] = [f"{s:.3f} · {a:.0f} %" if np.isfinite(s) else "no frames" for s, a in zip(sc[c], an[c])]
        U.dataframe(text.style.apply(lambda col: [T.heat_style(v) for v in sc[col.name]]), width="stretch")
        U.legend([(f"{a:.1f}–{a + 0.1:.1f}", bg) for a, (bg, _) in zip(T.HEAT_STEPS, T.HEAT[T.theme()])])
        st.caption("Each cell: score · answered %. A fixed colour scale from 0.5 to 1.0 (darker = higher; below 0.5 no fill), the same in every "
                   "table, so colours compare across filters. Bands from the dataset file.")
