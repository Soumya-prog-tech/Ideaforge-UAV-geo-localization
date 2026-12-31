"""Leaderboard: every experiment, best first (rows of results/runs/*.csv)."""

import html

import numpy as np
import pandas as pd
import streamlit as st

from bench.analysis import rows as RW
from bench.ui import data as D
from bench.ui import plots as P
from bench.ui import theme as T
from bench.ui import widgets as U

LABELS = {"accuracy_score": "Score", "delta": "Δ vs base", "answered_pct": "Answered %", "wrong_answers": "Wrong", "gate_gives_away": "Gate gives away",
          "cfog_top10_pct": "CFOG top 10 %", "median_s": "Median s", "final_score_60": "/ 60", "total_points": "Points",
          "score_if_all_answered": "Score if all answered", "score_perfect_rejection": "Perfect-gate score", "declined": "Declined",
          "points_per_answer": "Points / answer", "declined_would_score": "Declined, would score", "within_1sigma_pct": "Within 1σ %"}


def table(rows: pd.DataFrame, base: dict | None, cols: list[str]) -> pd.DataFrame:
    t = pd.DataFrame({"#": np.arange(1, len(rows) + 1), "Experiment": rows.experiment, "Ref": rows.ref, "Owner": rows.owner}, index=rows.index)
    for c in cols:
        if c == "delta":
            t["Δ vs base"] = RW.delta_vs_base(rows, base)
        else:
            t[LABELS.get(c, c)] = rows[c]
    return t.reset_index(drop=True)


def number_format(c: str) -> str:
    """Display format of a row column: scores 3 decimals, counts whole, percentages 1 decimal, seconds 2."""
    from bench.metrics.columns import KINDS
    k = KINDS.get(c, "num")
    if k == "frac" or c == "gate_gives_away":
        return "%.3f"
    if k == "int":
        return "%d"
    if k == "pct" or c.endswith("_pct"):
        return "%.1f"
    return "%.2f"


def _delta_style(v):
    if not isinstance(v, str) or v in ("—", "baseline"):
        return f"background-color:{T.BASE_CHIP};font-weight:600" if v == "baseline" else f"color:{T.muted()}"
    return f"color:{T.good()}" if v.startswith("+") and float(v) > 0 else (f"color:{T.bad()}" if float(v) < 0 else f"color:{T.muted()}")


def render() -> None:
    T.brand()
    rows = D.load_rows()
    f = U.filters(rows, latest_toggle=True)
    shown = RW.filter_rows(rows, f["dataset"], f["frames"], f["owner"], f["drafts"], f["smoke"])
    hidden_smoke = len(RW.filter_rows(rows, f["dataset"], f["frames"], f["owner"], True, True)) - len(RW.filter_rows(rows, f["dataset"], f["frames"], f["owner"], True, f["smoke"]))
    if f.get("latest"):
        shown = RW.latest_per_experiment(shown)
    shown = RW.best_first(shown)
    base = f["baseline"]

    st.html(f'<div class="bu-crumb">{html.escape(U.subtitle(f, "non-draft, non-smoke runs" if not (f["drafts"] or f["smoke"]) else "runs"))}</div>')
    head, b1, b2 = st.columns([5, 1.6, 1.1], vertical_alignment="bottom")
    head.title("Leaderboard")
    sel_slot = b1.empty()
    b2.download_button("Download CSV", shown.drop(columns=["ref", "gate_gives_away"]).to_csv(index=False), "bench_leaderboard.csv", "text/csv",
                       width="stretch")

    full = RW.filter_rows(rows, f["dataset"], f["frames"], f["owner"], True, False)
    if len(shown):
        best = shown.iloc[0]
        last = rows[rows.dataset == f["dataset"]].sort_values("date").iloc[-1] if f["dataset"] else rows.iloc[-1]
        when = pd.to_datetime(last.date)
        U.cards([
            {"label": "Best score", "value": D.fmt(best.accuracy_score), "sub": f"{best.experiment} · {best.ref} · {D.fmt(best.final_score_60, '{:.2f}')} / 60"},
            {"label": "Full runs", "value": len(full), "sub": f"plus {hidden_smoke} smoke run(s) ({'shown' if f['smoke'] else 'hidden'})"},
            {"label": "Teammates with runs", "value": full.owner.nunique(), "sub": html.escape(", ".join(sorted(full.owner.unique())))},
            {"label": "Last run", "value": f"{when.day} {when:%b}", "sub": f"{when:%H:%M} · {html.escape(last.experiment)}"},
        ])
    else:
        U.cards([{"label": "Best score", "value": "—", "sub": "no run matches the filters"}])

    with st.container(key="card_table"):
        c1, c2 = st.columns([1.4, 4], vertical_alignment="center")
        c1.subheader("All experiments, best first")
        groups = D.column_groups()
        g = c2.pills("Columns", list(groups), default="Key", key="lb_group", label_visibility="collapsed") or "Key"
        cols = [c for c in groups[g] if c in shown or c == "delta"]
        t = table(shown, base, cols)
        cc = {LABELS.get(c, c): st.column_config.NumberColumn(format=number_format(c)) for c in cols if c != "delta"}
        cc["Ref"] = st.column_config.TextColumn(help="what you type in the terminal: bench ui dd6fc0, bench ui final --vs dd6fc0")
        styled = t.style.map(_delta_style, subset=["Δ vs base"]) if "Δ vs base" in t else t
        ev = U.dataframe(styled, hide_index=True, on_select="rerun", selection_mode="multi-row", key="lb_table", width="stretch", column_config=cc)
        picked = [shown.iloc[i] for i in U.selected_rows(ev, len(shown))]
        if sel_slot.button(f"Compare selected ({len(picked)})", disabled=len(picked) != 2, width="stretch", type="secondary"):
            U.go("compare", a=picked[0].ref, b=picked[1].ref)
        if len(picked) == 1:
            r = picked[0]
            a, b = st.columns([1, 3], vertical_alignment="center")
            if a.button(f"Open run {r.ref} →", type="primary"):
                U.go("run", run=r.ref)
            b.code(f"bench ui {r.ref}", language="bash")
        st.caption("Tick one row to open its run page (and copy its reference), two rows to compare them. Sort by clicking a column header.")

    with st.container(key="card_chart"):
        st.subheader("Score per experiment, with 95 % interval")
        latest = RW.best_first(RW.latest_per_experiment(shown))
        if not len(latest):
            U.reason("no run matches the filters")
            return
        lo, hi, missing = [], [], []
        for r in latest.itertuples():
            a, b = D.run_ci(r.run_id)
            lo.append(a)
            hi.append(b)
            if not np.isfinite(a):
                missing.append(r.experiment)
        latest = latest.assign(lo=lo, hi=hi, label=latest.experiment, is_base=latest.run_id == (base or {}).get("run_id"))
        fig, note = P.score_dots(latest, base["accuracy_score"] if base and RW.comparable(base, latest.iloc[0].to_dict()) else None)
        ev = U.plot(fig, "lb_chart", select=True)
        for p in U.selected_points(ev):
            U.go("run", run=p["customdata"][0])
        st.caption(" ".join(filter(None, [
            "Dots: each experiment's latest run; whiskers: 95 % interval from resampling its frames (2000 resamples). Overlapping intervals are not real differences.",
            note, f"No interval for {', '.join(missing)} (bundle not available)." if missing else ""])))
