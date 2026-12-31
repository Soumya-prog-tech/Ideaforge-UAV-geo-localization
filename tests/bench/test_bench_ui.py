"""bench ui: run references and the `bench ui` command, the launcher URLs, the charts (axes, cut-off line, timeouts), the theme, and every page
rendered with streamlit.testing (synthetic runs; runs dd6fc0 and 253766 too when their bundles are on this machine). No GPU, no network.
The numbers the pages show are tested without Streamlit in test_bench_analysis.py."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from bench.analysis import bootstrap as BS  # noqa: E402
from bench.analysis import causes as C  # noqa: E402
from bench.analysis import compare as CM  # noqa: E402
from bench.analysis import gate as G  # noqa: E402
from bench.analysis import rows as RW  # noqa: E402
from bench.analysis import timing as TM  # noqa: E402
from bench.core import refs  # noqa: E402
from bench.core import table as TB  # noqa: E402
from bench.ui import data as D  # noqa: E402
from bench.ui import launch  # noqa: E402
from bench.ui import plots as P  # noqa: E402
from bench.ui import theme as T  # noqa: E402
from bench.ui import widgets as U  # noqa: E402
from tests.bench import ui_fixtures as FX  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
DD6 = "20261123-1138-soumya_jhunjhunwala-final-dd6fc0"
HAVE_DD6 = (REPO / "outputs/runs" / DD6 / "per_image.parquet").is_file() and (REPO / "results/runs" / f"{DD6}.csv").is_file()
HIGH = "20261124-0646-soumya_jhunjhunwala-high_altitude-253766"           # the high-altitude run (ideaforge_high, a draft row)
HAVE_HIGH = (REPO / "outputs/runs" / HIGH / "per_image.parquet").is_file() and (REPO / "results/runs" / f"{HIGH}.csv").is_file()


@pytest.fixture()
def synth(tmp_path, monkeypatch):
    s = FX.make_runs(tmp_path)
    monkeypatch.setenv("BENCH_UI_RUNS", str(s["runs"]))
    monkeypatch.setenv("BENCH_UI_OUT", str(s["out"]))
    monkeypatch.setenv("BENCH_HF_REPO", "")                          # never reach Hugging Face from a test
    D.load_rows.clear()
    D.load_run.clear()
    D.run_ci.clear()
    s["rows"] = TB.read_rows(sorted(s["runs"].glob("*.csv")))
    yield s
    D.load_rows.clear()
    D.load_run.clear()
    D.run_ci.clear()


# ------------------------------------------------------------------------------------------------------------- refs

def test_refs_resolve_every_kind_of_reference(synth):
    rows, out = synth["rows"], synth["out"]
    r = lambda ref, **kw: refs.resolve(ref, rows, out_root=out, **kw)["run_id"]                 # noqa: E731
    assert r("bbb222") == synth["better"]["run_id"]                                              # 6-hex suffix
    assert r("bbb") == synth["better"]["run_id"]                                                 # a unique leading part of it
    assert r("final") == synth["final"]["run_id"]                                                # latest non-smoke run of the name
    assert r("final~1") == synth["old"]["run_id"] and r("final~0") == synth["final"]["run_id"]
    assert r(synth["smoke"]["run_id"]) == synth["smoke"]["run_id"]                               # full run id
    assert r("latest", user="Ann Lee") == synth["smoke"]["run_id"]                               # newest by that owner, smoke included
    assert r("latest", user="Bo Chen") == synth["better"]["run_id"]
    order = refs.table_order(rows)
    assert len(order) == 3 and synth["smoke"]["run_id"] not in set(order.run_id)                # bench table hides the smoke run
    assert r("#1") == order.run_id.iloc[0] and r("#3") == order.run_id.iloc[2]
    with pytest.raises(refs.Ambiguous) as e:
        r("aaa")                                                                                 # aaa111 and aaa444
    assert {c["run_id"][-6:] for c in e.value.candidates} == {"aaa111", "aaa444"}
    for bad, msg in (("final~3", "non-smoke run"), ("#9", "bench table has 3"), ("nope", "not a run"), ("latest", "no run of")):
        with pytest.raises(refs.RefError, match=msg):
            refs.resolve(bad, rows, out_root=out, user="Nobody Here")


def test_refs_pick_asks_on_an_ambiguous_reference(synth):
    said = []
    row = refs.pick("aaa", synth["rows"], ask=lambda q: "2", out=said.append, out_root=synth["out"])
    assert row["run_id"].endswith(("aaa111", "aaa444")) and said[0].startswith("'aaa' fits 2 runs") and said[1].strip().startswith("1.")
    with pytest.raises(refs.RefError, match="no run chosen"):
        refs.pick("aaa", synth["rows"], ask=lambda q: "x", out=said.append, out_root=synth["out"])


def test_refs_only_smoke_rows_say_how_to_name_them(synth):
    rows = synth["rows"][synth["rows"].experiment != "better"].assign(smoke="yes")
    with pytest.raises(refs.RefError, match="only smoke runs"):
        refs.resolve("final", rows, out_root=synth["out"])


def test_completions_list_names_suffixes_and_latest(synth, tmp_path):
    exp = tmp_path / "exps"
    exp.mkdir()
    (exp / "high_altitude.yaml").write_text("name: high_altitude\n")
    words = refs.completions("", synth["runs"], exp)
    assert {"final", "better", "latest", "high_altitude", "bbb222"} <= set(words)
    assert refs.completions("be", synth["runs"], exp) == ["better"]


# ----------------------------------------------------------------------------------------------------------- causes

# ------------------------------------------------------------------------------------------------- compare numbers

# --------------------------------------------------------------------------------------------- other numbers

def test_launcher_urls():
    assert launch.url_for("run", 8501, run="dd6fc0") == "http://localhost:8501/run?run=dd6fc0"
    assert launch.url_for("compare", 9000, a="final", b="x y") == "http://localhost:9000/compare?a=final&b=x+y"
    assert launch.url_for("leaderboard", 8501, run=None) == "http://localhost:8501/"
    with pytest.raises(ValueError):
        launch.url_for("nope")
    cmd = launch.server_cmd(8600)
    assert "--server.address" in cmd and cmd[cmd.index("--server.address") + 1] == "localhost" and str(launch.APP) in cmd


def test_bench_ui_opens_the_page_each_form_asks_for(synth, monkeypatch):
    """bench ui: no REF -> leaderboard; REF -> run page; REF --frame -> frame page; REF --vs REF2 -> compare; --page overrides. References are
    resolved to their suffix; the old commands (plot, inspect, compare, rebuild-row) are gone."""
    from bench import cli
    opened = []
    monkeypatch.setattr(launch, "open_page", lambda page, **kw: opened.append((page, {k: v for k, v in kw.items() if v and k != "browser"})) or 0)
    monkeypatch.setattr(cli, "_rows", lambda: synth["rows"])
    cases = [(["ui"], ("leaderboard", {})), (["ui", "final"], ("run", {"run": "aaa111"})),
             (["ui", "bbb222", "--frame", "f001.png"], ("frame", {"run": "bbb222", "frame": "f001.png"})),
             (["ui", "final", "--vs", "ccc333"], ("compare", {"a": "aaa111", "b": "ccc333"})),
             (["ui", "final", "--page", "compare"], ("compare", {"a": "aaa111"})), (["ui", "--page", "trends"], ("trends", {})),
             (["ui", "better", "--no-browser"], ("run", {"run": "bbb222"})), (["table", "--open"], ("leaderboard", {}))]
    monkeypatch.setattr(TB, "ALL", REPO / "results/all.csv")                        # only printed: build is patched, nothing is written
    monkeypatch.setattr(TB, "build", lambda: (0, []))
    for argv, want in cases:
        assert cli.main(argv) == 0 and opened[-1] == want, argv
    for argv, msg in ((["ui", "nope"], "not a run"), (["ui", "--frame", "f001.png"], "--frame needs a run"), (["ui", "--vs", "final"], "--vs needs a run"),
                      (["ui", "final", "--frame", "x", "--vs", "better"], "give one")):
        with pytest.raises(SystemExit, match=msg):
            cli.main(argv)
    for old in ("plot", "inspect", "compare", "rebuild-row"):
        with pytest.raises(SystemExit):
            cli.parse([old, "final"])


@pytest.mark.skipif(not (HAVE_DD6 and HAVE_HIGH), reason="runs dd6fc0 and 253766 are not on this machine")
def test_bench_ui_on_the_real_runs_lands_on_the_right_pages(monkeypatch):
    """The commands of the review, against the committed rows: each lands on its page, and that page renders the right run."""
    from bench import cli
    opened = []
    monkeypatch.setattr(launch, "open_page", lambda page, **kw: opened.append((page, {k: v for k, v in kw.items() if v and k != "browser"})) or 0)
    name = pd.read_parquet(REPO / "outputs/runs" / DD6 / "per_image.parquet").filename.iloc[3]
    cli.main(["ui", "dd6fc0"])
    assert opened[-1] == ("run", {"run": "dd6fc0"})
    cli.main(["ui", "dd6fc0", "--frame", name])
    assert opened[-1] == ("frame", {"run": "dd6fc0", "frame": name})
    cli.main(["ui", "final", "--vs", "253766"])
    assert opened[-1][0] == "compare" and opened[-1][1]["b"] == "253766"
    for k in ("BENCH_UI_RUNS", "BENCH_UI_OUT"):
        monkeypatch.delenv(k, raising=False)
    D.load_rows.clear()
    for page, params in opened:
        at = render(page, **params)
        ok(at)
        if page == "compare":
            assert any("different frame sets" in e.value for e in at.error)
        else:
            assert not at.error, [e.value for e in at.error]
            assert "dd6fc0" in htmls(at)
    assert name in htmls(render("frame", run="dd6fc0", frame=name))


# ------------------------------------------------------------------------------------------------------------ pages

PAGE = "from bench.ui import theme as T\nfrom bench.ui.pages import {m}\nT.style()\n{m}.render()"


def render(module: str, **params) -> AppTest:
    at = AppTest.from_string(PAGE.format(m=module), default_timeout=120)
    for k, v in params.items():
        at.query_params[k] = v
    return at.run()


def ok(at: AppTest) -> None:
    assert not at.exception, [e.value for e in at.exception]


@pytest.mark.parametrize("module,params", [("leaderboard", {}), ("trends", {}), ("run", {}), ("run", {"run": "bbb222"}),
                                           ("frame", {"run": "final", "frame": "f007.png"}), ("frame", {}), ("compare", {"a": "final", "b": "better"})])
def test_every_page_renders_on_synthetic_runs(synth, module, params):
    at = render(module, **params)
    ok(at)
    assert not at.error, [e.value for e in at.error]


def test_run_page_numbers_match_the_frames(synth):
    at = render("run", run="final")
    ok(at)
    df = C.enrich(FX.frames(60, 0))
    heads = [s.value for s in at.subheader]
    assert f"Where the points went: {df.points.sum():,.0f} earned of 600" in heads
    cause_table = at.dataframe[0].value
    assert cause_table["Points lost"].sum() == 600 - df.points.sum()


def test_compare_page_refuses_runs_on_different_frames(synth):
    at = render("compare", a="final", b="ccc333")
    ok(at)
    assert any("different frame sets" in e.value for e in at.error)


def test_unknown_reference_says_why(synth):
    at = render("run", run="zzz999")
    ok(at)
    assert any("not a run" in e.value for e in at.error)


def test_app_entry_renders_the_leaderboard(synth):
    at = AppTest.from_file(str(REPO / "bench/ui/app.py"), default_timeout=120).run()
    ok(at)
    assert [t.value for t in at.title] == ["Leaderboard"]


@pytest.mark.skipif(not HAVE_DD6, reason="run dd6fc0's bundle is not on this machine")
@pytest.mark.parametrize("module,params", [("leaderboard", {}), ("trends", {}), ("run", {"run": "dd6fc0"}),
                                           ("frame", {"run": "dd6fc0", "frame": "764e3a5eb51644fcbf48a21c27d12209.png"}),
                                           ("compare", {"a": "dd6fc0", "b": "dd6fc0"})])
def test_every_page_renders_on_run_dd6fc0(module, params, monkeypatch):
    monkeypatch.delenv("BENCH_UI_RUNS", raising=False)
    monkeypatch.delenv("BENCH_UI_OUT", raising=False)
    D.load_rows.clear()
    at = render(module, **params)
    ok(at)
    assert not at.error, [e.value for e in at.error]


# ------------------------------------------------------------------------------------- fixes of the review (bugs 1-14)

def htmls(at: AppTest) -> str:
    return "\n".join(e.proto.body for e in at.get("html"))


@pytest.mark.skipif(not HAVE_HIGH, reason="run 253766's bundle is not on this machine")
@pytest.mark.parametrize("module", ["leaderboard", "trends", "run", "frame", "compare"])
def test_every_page_renders_on_the_high_altitude_run(module, monkeypatch):
    """Run 253766 (ideaforge_high, 100-2017 m, a draft row): its own pages, and compare against final refuses (different frame sets)."""
    monkeypatch.delenv("BENCH_UI_RUNS", raising=False)
    monkeypatch.delenv("BENCH_UI_OUT", raising=False)
    D.load_rows.clear()
    name = pd.read_parquet(REPO / "outputs/runs" / HIGH / "per_image.parquet").filename.iloc[0]
    params = {"run": {"run": "253766"}, "frame": {"run": "253766", "frame": name}, "compare": {"a": "final", "b": "253766"}}.get(module, {})
    at = render(module, **params)
    ok(at)
    if module == "compare":
        assert any("different frame sets" in e.value for e in at.error)
    else:
        assert not at.error, [e.value for e in at.error]
    if module in ("run", "frame"):
        assert "high_altitude" in htmls(at) and "253766" in htmls(at)


@pytest.mark.skipif(not HAVE_DD6, reason="run dd6fc0's bundle is not on this machine")
def test_run_dd6fc0_page_shows_both_verify_denominators():
    """Bugs 1 and 2 on the real run (the numbers themselves: test_bench_analysis.py): the run page says which denominator each one has."""
    at = render("run", run="dd6fc0")
    caps = " ".join(c.value for c in at.caption)
    assert "Verify tried 2.49 candidates per frame over all frames, 1.93 over the frames where it tried the truth" in caps and "98.9 %" in caps


def test_gate_confidence_and_trail_show_the_same_value_with_their_names(synth):
    """Bug 3: the fact card and the trail both show the gate confidence P(<= 8 sigma); P(earns points) is labelled as the other quantity."""
    at = render("frame", run="final", frame="f007.png")
    ok(at)
    conf = FX.frames(60, 0).set_index("filename").confidence["f007.png"]
    h = htmls(at)
    assert "Gate confidence P(≤ 8σ)" in h and f"P(≤ 8σ) {conf:.3f}" in h and h.count(f"{conf:.3f}") >= 2
    assert "P(earns points, ≤ 4σ) 0.900" in h                                      # 0.6 + 0.2 + 0.1 of the synthetic P


def test_gate_histogram_marks_the_computed_cutoff():
    """The gate histogram's line is the gate's cut-off (bench.analysis.cutoff), labelled with its value, not the lowest answered confidence."""
    df = C.enrich(FX.frames(60, 0))
    cut = 0.6667
    fig = P.confidence_hist(df, cut)
    assert any(f"gate cut-off {cut:.3f}" in (a.text or "") for a in fig.layout.annotations)
    assert not any("lowest answered" in (a.text or "") for a in fig.layout.annotations)


def test_slowest_frames_show_a_frame_without_a_stage_breakdown():
    """A hard-timeout frame has only a total in its STAGES line; it gets a visible 'no breakdown' segment, not an empty row."""
    df = FX.frames(30, 0)
    df.loc[5, TM.T_COLS] = np.nan
    df.loc[5, "seconds"] = 29.1
    fig = P.slowest(TM.slowest(df, 10))
    nb = [t for t in fig.data if t.name.startswith("no breakdown")]
    i = [str(y) for y in nb[0].y].index("f005.png ⏱")
    assert len(nb) == 1 and list(nb[0].x)[i] == pytest.approx(29.1) and sum(nb[0].x) == pytest.approx(29.1)
    other = [t for t in fig.data if t.name == "other"][0]
    assert list(other.x)[i] == 0 and all(not str(y).endswith("⏱") for j, y in enumerate(nb[0].y) if j != i)


def test_compare_defaults_to_the_newest_other_run_on_the_same_frames(synth, tmp_path):
    """Bug 6: B = the newest other run on A's frames; none -> 'nothing to compare yet', never A against itself."""
    rows = D.load_rows()
    a = rows[rows.run_id == synth["final"]["run_id"]].iloc[0].to_dict()
    assert RW.default_b(rows, a)["run_id"] == synth["better"]["run_id"]             # not the smoke run (other frames), not A
    at = render("compare", a="final")
    ok(at)
    assert at.selectbox(key="_cmp_b").value == synth["better"]["run_id"] and not at.info
    smoke = rows[rows.run_id == synth["smoke"]["run_id"]].iloc[0].to_dict()
    assert RW.default_b(rows, smoke) is None
    at = render("compare", a=synth["smoke"]["run_id"])
    ok(at)
    assert any("Nothing to compare yet" in i.value for i in at.info) and not at.error
    at = render("compare", a="final", b="final")
    assert any("Nothing to compare yet" in i.value for i in at.info)


def test_trends_date_axis_is_padded_to_whole_days():
    """Bug 7: two runs minutes apart: the axis spans midnight to midnight with ticks a day apart."""
    b = RW.best_so_far(pd.DataFrame({"run_id": ["a", "b"], "experiment": ["x", "y"], "date": ["2026-11-24T06:43", "2026-11-24T06:46"],
                                    "accuracy_score": [0.70, 0.71]}))
    ax = P.best_so_far(b).layout.xaxis
    lo, hi = (pd.Timestamp(v) for v in ax.range)
    assert lo == pd.Timestamp("2026-11-24") and hi == pd.Timestamp("2026-11-25") and ax.dtick >= P.DAY_MS and ax.tickformat == "%d %b"


def test_heat_cells_use_a_fixed_scale_from_half_to_one():
    """Bug 8: the colour of a score does not depend on the other scores in the table."""
    assert T.heat_style(0.83, "light") == T.heat_style(0.83, "light")
    assert "background" not in T.heat_style(0.45, "light") and T.HEAT["light"][0][0] in T.heat_style(0.5, "light")
    assert T.HEAT["light"][3][0] in T.heat_style(0.83, "light") and T.HEAT["light"][4][0] in T.heat_style(0.97, "light")
    assert T.HEAT["light"][4][0] in T.heat_style(1.0, "light") and "background" not in T.heat_style(np.nan, "light")


def test_score_axes_never_go_above_one():
    """Bug 9."""
    t = pd.DataFrame({"run_id": list("ab"), "experiment": list("ab"), "label": list("ab"), "date": ["2026-11-20", "2026-11-21"],
                      "accuracy_score": [0.97, 0.99], "lo": [0.95, 0.975], "hi": [0.995, 1.0], "median_s": [3.0, 4.0], "is_base": [True, False]})
    figs = [P.score_dots(t, 0.97)[0], P.score_vs_time(t, "median_s", RW.pareto(t, "median_s"), None), P.best_so_far(RW.best_so_far(t))]
    df = C.enrich(FX.frames(60, 0))
    figs.append(P.gate_curve(G.gate_curve(df), G.gate_points(df)))
    for f in figs:
        assert f.layout.yaxis.range[1] <= 1.0 and f.layout.yaxis.range[0] >= 0


def test_no_bars_on_a_non_zero_baseline():
    """Bug 10: the leaderboard shows dots with whiskers; the compare bridge shows only the deltas, from 0."""
    t = pd.DataFrame({"run_id": list("ab"), "label": list("ab"), "accuracy_score": [0.80, 0.83], "lo": [0.78, 0.81], "hi": [0.82, 0.85],
                      "is_base": [True, False]})
    fig, note = P.score_dots(t, 0.80)
    assert {tr.type for tr in fig.data} == {"scatter"} and fig.data[0].error_y.array is not None and "not 0" in note
    steps = pd.DataFrame({"step": ["declined → ≤ 1σ", "≤ 1σ → declined"], "points": [40.0, -10.0], "frames": [4, 1]})
    br = P.bridge(4162.0, steps, 4192.0)
    assert {tr.type for tr in br.data} == {"bar"} and list(br.data[0].y) == [40.0, -10.0, 30.0]
    assert br.layout.yaxis.range[0] < 0 < br.layout.yaxis.range[1] and br.data[0].base is None


def test_scores_have_three_decimals():
    """Bug 11."""
    from bench.ui.pages import leaderboard as LB
    assert LB.number_format("accuracy_score") == "%.3f" and LB.number_format("gate_gives_away") == "%.3f"
    assert {m: f for m, _, f, _ in CM.COMPARE_METRICS}["Accuracy score"] == "{:.3f}"
    assert "+0.012<" in U.delta_html(0.844, 0.832) and BS.verdict(0.0123, 0.001, 0.02) == "B is better by +0.012"


def test_theme_is_light_by_default_and_every_custom_colour_has_contrast():
    """Bug 12: .streamlit/config.toml starts in light and matches the CSS colours; every custom cell colour reads at 4.5:1 in both themes."""
    tomllib = pytest.importorskip("tomli")                                         # Python 3.10: tomllib's backport (streamlit's dependency)
    cfg = tomllib.loads((REPO / ".streamlit/config.toml").read_text())
    assert cfg["theme"]["base"] == "light" and cfg["theme"]["textColor"] == T.LIGHT["ink"] == cfg["theme"]["light"]["textColor"]
    assert cfg["theme"]["backgroundColor"] == T.LIGHT["page"] and cfg["theme"]["dark"]["backgroundColor"] == T.DARK["page"]
    assert cfg["theme"]["dark"]["textColor"] == T.DARK["ink"]
    for name, th in (("light", T.LIGHT), ("dark", T.DARK)):
        card, ink = th["card"], th["ink"]
        for bg in (T.HL_ROW, T.HL_CELL, T.BASE_CHIP, th["cell"], th["cell-good"], th["cell-bad"], th["cell-none"], th["hl-bg"]):
            assert T.contrast(ink, bg, card) >= 4.5, (name, bg)
        for k in ("good", "bad", "muted"):
            assert T.contrast(T.TEXT[name][k], card) >= 4.5, (name, k)
        for bg, fg in T.HEAT[name]:
            assert T.contrast(fg, bg) >= 4.5, (name, bg, fg)
        assert T.contrast(th["good"], card) >= 4.5 and T.contrast(th["bad"], card) >= 4.5


def test_frame_page_lists_failures_first_ties_by_confidence_and_spreads_labels(synth):
    """Bug 13 (the list's order: test_bench_analysis.py)."""
    at = render("frame", run="final")
    ok(at)
    assert "/ failures / frame 1 of" in htmls(at) and "border-left:6px solid" in htmls(at)
    off = P.spread_offsets([0, 0.001, 0.002, 5], [0, 0, 0.001, 5], 0.1)
    assert off[3] == (0.0, 0.0) and len({o for o in off[:3]}) == 3 and all(o != (0.0, 0.0) for o in off[:3])
    cands = pd.DataFrame({"e": [10.0, 12.0], "n": [0.0, 1.0], "cfog_rank": [1, 2], "dino_rank": [1, 2], "dist_m": [10.0, 12.0], "label": ["1", "2"]})
    fig = P.map_with_candidates(None, (0.0, 0.0), (5.0, 5.0), cands, span_m=1000)
    names = [t.name for t in fig.data]
    assert names.index("our position") > names.index("truth")                     # drawn on top of the truth marker
    assert sum(1 for a in fig.layout.annotations if a.showarrow) == 2              # the two crowded labels moved out, with leader lines


# ------------------------------------------------------------------------------------------------ new debugging views

def test_overlay_figure_blends_and_checkers():
    m = np.full((40, 40), 100, np.uint8)
    f = np.full((40, 40), 200, np.uint8)
    valid = np.zeros((40, 40), bool)
    valid[10:30, 10:30] = True
    fig = P.overlay(m, f, valid, (-20, 20, -20, 20), 0.5, None, [([-5, 5, 5, -5, -5], [-5, -5, 5, 5, -5])], (1.0, 2.0), (0.0, 0.0))
    z = np.asarray(fig.data[0].z)
    assert z[0, 0] == 100 and z[20, 20] == 150
    chk = np.asarray(P.overlay(m, f, valid, (-20, 20, -20, 20), 0.5, 4, [], None, None).data[0].z)
    assert set(np.unique(chk[10:30, 10:30])) == {100, 200} and chk[0, 0] == 100


@pytest.mark.skipif(not HAVE_DD6, reason="run dd6fc0's bundle is not on this machine")
def test_run_dd6fc0_new_views_render():
    at = render("run", run="dd6fc0")
    ok(at)
    heads = [s.value for s in at.subheader]
    for h in ("Coarse search", "Verify: truth against the best wrong candidate", "Error offsets", "Outcome vs attitude", "Along the flight",
              "Failure thumbnails"):
        assert h in heads
    assert "data:image/png;base64," in htmls(at) and not at.error
    fr = render("frame", run="dd6fc0", frame="764e3a5eb51644fcbf48a21c27d12209.png")
    ok(fr)
    assert "Overlay: the frame on the map" in [s.value for s in fr.subheader]
    i = [s.value for s in fr.subheader]
    assert i.index("Overlay: the frame on the map") == i.index("What happened, stage by stage") + 1


# ------------------------------------------------------------------------------------------------- review of 6793319

def _caps(at: AppTest) -> list[str]:
    return [c.value for c in at.caption]


def test_what_if_starts_at_the_actual_gate_and_moving_it_changes_the_rule(synth):
    """Item 2 in the page: at its defaults the what-if is the gate itself (Δ = 0); a moved slider uses the threshold; Actual gate resets."""
    at = render("run", run="final")
    ok(at)
    assert "Rule: the gate's actual decisions (answer when E > 0)." in _caps(at)
    h = htmls(at)
    i = h.find("Δ score vs actual")
    assert i > 0 and "+0.000" in h[i:i + 400]
    at.slider(key="wi_cut").set_value(0.95).run()
    ok(at)
    assert any(c.startswith("Rule: answer every frame with a position and a confidence ≥ 0.950") for c in _caps(at))
    at.toggle(key="wi_use_n").set_value(True).run()
    assert any(c.endswith("inliers.") and "plus every frame with ≥" in c for c in _caps(at))
    next(b for b in at.button if b.label == "Actual gate").click().run()
    ok(at)
    assert "Rule: the gate's actual decisions (answer when E > 0)." in _caps(at)


def test_gate_signals_say_so_when_the_bundle_has_none(synth):
    """Item 5: sig_* columns without values: the message on both pages, no empty table."""
    p = synth["out"] / synth["final"]["run_id"] / "per_image.parquet"
    df = pd.read_parquet(p)
    df[[c for c in df if c.startswith("sig_")]] = np.nan
    df.to_parquet(p)
    D.load_run.clear()
    for page, kw in (("run", {"run": "final"}), ("frame", {"run": "final", "frame": "f001.png"})):
        at = render(page, **kw)
        ok(at)
        assert any("has no gate signals" in c for c in _caps(at)), page
    at = render("run", run="final")
    assert not any("signal" in str(d.value.columns[0]).lower() for d in at.dataframe)


def test_gate_curve_counts_the_frames_without_a_position(synth):
    """Item 7: the synthetic run has 6 frames with no position (coarse misses: no candidate within reach)."""
    at = render("run", run="final")
    cap = next(c for c in _caps(at) if c.startswith("The curve answers"))
    assert "6 frame(s) had no position at all, so answering everything reaches 90.0 %, not 100 %" in cap


def test_overlay_has_equal_aspect_and_axes_on_the_crop():
    """Item 4: the axes span exactly the crop and the plot area shrinks to its shape (no empty margins)."""
    m = np.full((40, 80), 120, np.uint8)
    fig = P.overlay(m, m, np.ones_like(m, bool), (-400.0, 400.0, -200.0, 200.0), 0.5, None, [], (0, 0), None)
    lay = fig.layout
    assert list(lay.xaxis.range) == [-400, 400] and list(lay.yaxis.range) == [-200, 200]
    assert lay.xaxis.constrain == lay.yaxis.constrain == "domain" and lay.yaxis.scaleanchor == "x" and lay.yaxis.scaleratio == 1
    hm = fig.data[0]
    assert hm.x0 == pytest.approx(-395.0) and hm.x0 - hm.dx / 2 == pytest.approx(-400) and hm.y0 - hm.dy / 2 == pytest.approx(-200)


@pytest.mark.skipif(not (HAVE_DD6 and HAVE_HIGH), reason="runs dd6fc0 and 253766 are not on this machine")
def test_review_items_on_the_real_runs(monkeypatch):
    """Items 1, 2, 3, 6 and 7 on dd6fc0 and 253766."""
    monkeypatch.delenv("BENCH_UI_RUNS", raising=False)
    monkeypatch.delenv("BENCH_UI_OUT", raising=False)
    D.load_rows.clear()
    at = render("run", run="253766")
    ok(at)
    caps = _caps(at)
    assert any(c.startswith("— not drawn: grouped by place, the 40 groups have a median of 2 frame(s)") for c in caps)          # 1
    assert "Rule: the gate's actual decisions (answer when E > 0)." in caps                                                       # 2
    assert at.slider(key="wi_cut").value == pytest.approx(0.678)
    assert at.session_state["f_dataset"] == "ideaforge_high"                                                                      # 3
    assert any("no `final` run on ideaforge_high: the baseline is its best run" in c.value for c in at.sidebar.caption)
    off = next(d.value for d in at.dataframe if "Mean east m" in d.value.columns)                                               # 6
    assert {"altitude band", "map patch", "heading sector"} <= set(off["By"]) and (off[off.By == "map patch"].Group.str.startswith("patch_")).all()
    assert any("14 frame(s) had no position at all, so answering everything reaches 97.2 %" in c and "engine profile" in c for c in caps)  # 7
    at = render("run", run="dd6fc0")
    ok(at)
    assert at.session_state["f_dataset"] == "ideaforge_d1" and not any("no `final` run" in c.value for c in at.sidebar.caption)
    assert any(c.startswith("1 group(s), by place, not time") for c in _caps(at))                                               # drawn: one 500-frame group
    assert "Rule: the gate's actual decisions (answer when E > 0)." in _caps(at)


# ------------------------------------------------------------------------------------------------- run page: the band filter

def _band_walk(params: dict, df: pd.DataFrame, ds: dict | None) -> None:
    """Click each band of the 'By altitude' table in turn, then 'Show all frames': no error, the whole page shows only that band's frames, the
    active band is marked, and after 'Show all frames' the band is gone and the old click does not apply it again."""
    from bench.analysis import altitude as AL
    edges = AL.band_edges(ds)
    lab = np.asarray(AL.band_of(df.alt, edges)).astype(str)
    bands = [b for b in AL.band_labels(edges) if (lab == b).any()]                  # the table lists the bands that have frames, in this order
    assert len(bands) >= 2
    at = render("run", **params)
    ok(at)
    gen = at.session_state["_run_band_gen"] if "_run_band_gen" in at.session_state else 0
    key = f"run_band_table_{gen}"
    for i, b in enumerate(bands):
        n = int((lab == b).sum())
        at.session_state[key] = {"selection": {"rows": [i], "columns": []}}          # the click on row i
        at.run()
        ok(at)
        assert not at.error, [e.value for e in at.error]
        assert at.session_state["run_band"] == b, (b, i)
        assert any(w.value == f"The whole page shows only the {n} frames of {b}." for w in at.warning), (b, n)
        assert any(s.value == f"All {n} frames" for s in at.subheader)               # the frame table at the bottom: this band's frames only
        assert any(c.value.startswith(f"Highlighted: {b}") for c in at.caption)       # the active band is marked in the table
        assert any(s.value.startswith("Where the points went:") and f"of {10 * n:,}" in s.value for s in at.subheader)
    stale = at.session_state[key]
    next(b for b in at.button if b.label == "Show all frames").click()
    at.run()
    ok(at)
    assert "run_band" not in at.session_state and not at.warning
    new = f"run_band_table_{at.session_state['_run_band_gen']}"
    assert new != key and (new not in at.session_state or not at.session_state[new]["selection"]["rows"])
    at.run()                                                                           # one more rerun: the old selection does not bring the band back
    ok(at)
    assert "run_band" not in at.session_state and stale["selection"]["rows"] == [len(bands) - 1]
    assert any(s.value == f"All {len(df)} frames" for s in at.subheader)


def test_run_page_band_filter_walk_on_a_synthetic_run(synth):
    """The crash: click the 3rd band; the filtered page rebuilt the band table with 1 row while the widget still held row 2."""
    _band_walk({"run": "final"}, C.enrich(FX.frames(60, 0)), None)


@pytest.mark.skipif(not HAVE_DD6, reason="run dd6fc0's bundle is not on this machine")
def test_run_page_band_filter_walk_on_d1_run(monkeypatch):
    monkeypatch.delenv("BENCH_UI_RUNS", raising=False)
    monkeypatch.delenv("BENCH_UI_OUT", raising=False)
    D.load_rows.clear()
    df = pd.read_parquet(REPO / "outputs/runs" / DD6 / "per_image.parquet")
    _band_walk({"run": "dd6fc0"}, df, D.load_dataset("ideaforge_d1"))


@pytest.mark.skipif(not HAVE_HIGH, reason="run 253766's bundle is not on this machine")
def test_run_page_band_filter_walk_on_the_high_altitude_run(monkeypatch):
    """ideaforge_high, 3 bands: the 3rd row (1200 m+) is the repro of the reported IndexError."""
    monkeypatch.delenv("BENCH_UI_RUNS", raising=False)
    monkeypatch.delenv("BENCH_UI_OUT", raising=False)
    D.load_rows.clear()
    df = pd.read_parquet(REPO / "outputs/runs" / HIGH / "per_image.parquet")
    _band_walk({"run": "253766"}, df, D.load_dataset("ideaforge_high"))


def test_a_selected_row_past_the_end_of_a_table_is_ignored():
    class Ev:
        def __init__(self, rows):
            self.selection = type("S", (), {"rows": rows})()
    assert U.selected_rows(Ev([2, 0, 5]), 3) == [2, 0] and U.selected_rows(Ev([2]), 1) == [] and U.selected_rows(Ev([]), 3) == []
    assert U.selected_rows(Ev([-1, 1]), 3) == [1] and U.selected_rows(object(), 3) == []


def test_stale_row_selections_on_the_other_tables_do_not_crash_or_navigate(synth):
    """Every table that indexes rows built from changing data (cause table, frame table, leaderboard, flipped frames, candidates): a selection
    past the end changes nothing."""
    for page, params, key in (("run", {"run": "final"}, "run_cause_table"), ("run", {"run": "final"}, "run_frames"),
                              ("leaderboard", {}, "lb_table"), ("compare", {"a": "final", "b": "better"}, "cmp_flipped"),
                              ("frame", {"run": "final", "frame": "f007.png"}, "fr_cands")):
        at = render(page, **params)
        ok(at)
        at.session_state[key] = {"selection": {"rows": [9999], "columns": []}}
        at.run()
        ok(at)
        assert not at.error, (page, key)
        assert "_go" not in at.session_state and "run_cause" not in at.session_state or not at.session_state["run_cause"], (page, key)


# ------------------------------------------------------------------------------------------ a new run needs no restart

def test_a_run_written_while_the_app_is_open_shows_up_without_clearing_the_cache(synth):
    """load_rows / load_run are cached on the row and bundle files themselves: a run that finishes after the first page load is listed on the next one."""
    before = D.load_rows()
    assert "20261125-1000-ann_lee-newrun-ddd555" not in set(before.run_id)
    FX.write_run(synth["runs"], synth["out"], "20261125-1000-ann_lee-newrun-ddd555", FX.frames(60, 5), experiment="newrun", date="2026-11-25T10:00")
    after = D.load_rows()                                                      # no .clear(): the signature of the row files changed
    assert "20261125-1000-ann_lee-newrun-ddd555" in set(after.run_id) and len(after) == len(before) + 1
    run = D.load_run("20261125-1000-ann_lee-newrun-ddd555")
    assert len(run["df"]) == 60
    # a rewritten bundle is read again (same run id, new frames)
    FX.write_run(synth["runs"], synth["out"], "20261125-1000-ann_lee-newrun-ddd555", FX.frames(30, 6), experiment="newrun", date="2026-11-25T10:00")
    assert len(D.load_run("20261125-1000-ann_lee-newrun-ddd555")["df"]) == 30
    assert len(D.load_rows()) == len(before) + 1                               # the row was rewritten, still one row
