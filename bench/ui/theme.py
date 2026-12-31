"""The look of the app: colours (light and dark), the CSS (Inter, white cards on a light-grey page, or dark cards on a near-black page in dark
mode), score heat cells, WCAG contrast. The widgets every page shares (filters, cards, navigation) are in bench/ui/widgets.py.

Theme: the app opens in light (.streamlit/config.toml, like the mockups); Streamlit's Settings menu switches to dark. Every colour here is a CSS
variable with a light and a dark value; theme_watch() marks the page with Streamlit's theme (data-bu-theme) so the CSS follows a switch at once.
Colours inside tables (a canvas) follow theme() instead. Charts are transparent, and CSS recolours the dark ink Plotly draws, so a theme switch needs no rerun."""

import html

import numpy as np
import streamlit as st

LIGHT = {"ink": "#111827", "label": "#374151", "muted": "#6B7280", "line": "#E5E7EB", "blue": "#1D4ED8", "link": "#1D4ED8", "page": "#F3F4F6",
         "card": "#FFFFFF", "bar": "#FFFFFF", "grid": "#E5E7EB", "hl-bg": "#FFFBEB", "chip-bg": "#DBEAFE", "chip-ink": "#1E3A8A",
         "good": "#15803D", "bad": "#C2410C", "cell": "#F3F4F6", "cell-good": "#DCFCE7", "cell-bad": "#FFEDD5", "cell-none": "#FFFFFF"}
DARK = {"ink": "#E5E7EB", "label": "#D1D5DB", "muted": "#9CA3AF", "line": "#2A303B", "blue": "#3B82F6", "link": "#60A5FA", "page": "#0B0E14",
        "card": "#151922", "bar": "#11151C", "grid": "#262C36", "hl-bg": "rgba(245,158,11,0.12)", "chip-bg": "rgba(59,130,246,0.22)",
        "chip-ink": "#BFDBFE", "good": "#4ADE80", "bad": "#FB923C", "cell": "#1F2530", "cell-good": "rgba(34,197,94,0.20)",
        "cell-bad": "rgba(249,115,22,0.22)", "cell-none": "#151922"}


# Colours inside st.dataframe (a canvas: CSS cannot reach it) are picked for the theme in use (theme()); no single green or orange reaches 4.5:1
# contrast on both the white and the dark cards. tests/bench/test_bench_ui.py checks every pair below in both themes.
TEXT = {"light": {"good": "#15803D", "bad": "#C2410C", "muted": "#6B7280"}, "dark": {"good": "#4ADE80", "bad": "#FB923C", "muted": "#9CA3AF"}}
HL_ROW = "rgba(245,158,11,0.18)"            # a tagged row (frame page: truth / chosen candidate)
HL_CELL = "rgba(245,158,11,0.22)"           # trends funnel: the stage that moved most
BASE_CHIP = "rgba(59,130,246,0.18)"         # leaderboard: the baseline's Δ cell
# Score heat cells (trends): a fixed scale 0.5-1.0 in five steps, each with the text colour that reads on it; below 0.5 = no fill.
HEAT_STEPS = [0.5, 0.6, 0.7, 0.8, 0.9]
HEAT = {"light": [("#EFF6FF", "#111827"), ("#DBEAFE", "#111827"), ("#BFDBFE", "#111827"), ("#60A5FA", "#111827"), ("#1D4ED8", "#FFFFFF")],
        "dark": [("#1A2233", "#E5E7EB"), ("#1E2E4D", "#E5E7EB"), ("#1E3A70", "#E5E7EB"), ("#1D4ED8", "#FFFFFF"), ("#60A5FA", "#0B0E14")]}


def theme() -> str:
    """'light' or 'dark': Streamlit's theme in use (.streamlit/config.toml starts in light; the Settings menu can switch)."""
    try:
        return "dark" if st.context.theme.type == "dark" else "light"
    except Exception:                                                     # noqa: BLE001 - outside a session (tests)
        return "light"


def good() -> str:
    return TEXT[theme()]["good"]


def bad() -> str:
    return TEXT[theme()]["bad"]


def muted() -> str:
    return TEXT[theme()]["muted"]


def heat_style(v, which: str | None = None) -> str:
    """CSS for one score cell on the fixed 0.5-1.0 scale (theme-aware fill and text)."""
    if not isinstance(v, (int, float)) or not np.isfinite(v):
        return f"color:{TEXT[which or theme()]['muted']}"
    i = int(np.searchsorted(HEAT_STEPS, min(float(v), 1.0), side="right")) - 1
    if i < 0:
        return "font-family:monospace"
    bg, fg = HEAT[which or theme()][i]
    return f"background-color:{bg};color:{fg};font-family:monospace"


def _rgb(c: str, over: str | None = None) -> tuple[float, float, float]:
    """#RRGGBB or rgba(r,g,b,a) composited over `over` (#RRGGBB) -> (r, g, b) 0-255."""
    if c.startswith("#"):
        return tuple(int(c[i:i + 2], 16) for i in (1, 3, 5))
    r, g, b, a = (float(x) for x in c[c.index("(") + 1:c.index(")")].split(","))
    base = _rgb(over or "#FFFFFF")
    return tuple(a * x + (1 - a) * y for x, y in zip((r, g, b), base))


def contrast(fg: str, bg: str, over: str | None = None) -> float:
    """WCAG contrast ratio of text fg on background bg (an rgba bg is composited over `over`)."""
    def lum(c):
        v = [x / 255 for x in c]
        v = [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in v]
        return 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2]
    la, lb = lum(_rgb(fg, over)), lum(_rgb(bg, over))
    return (max(la, lb) + 0.05) / (min(la, lb) + 0.05)


def _vars(v: dict) -> str:
    return " ".join(f"--{k}:{c};" for k, c in v.items())


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');
:root { --mono:'JetBrains Mono',SFMono-Regular,Menlo,Consolas,monospace; @@LIGHT@@ }
:root[data-bu-theme="dark"] { @@DARK@@ }
html, body, .stApp, .stMarkdown, button, input, select, textarea { font-family: Inter, system-ui, -apple-system, 'Segoe UI', sans-serif !important; }
.stApp { background: var(--page); }
[data-testid="stSidebar"] { background: var(--bar); border-right: 1px solid var(--line); }
[data-testid="stHeader"] { background: var(--bar); border-bottom: 1px solid var(--line); }
.block-container { padding-top: 3.6rem; max-width: 1500px; }
[class*="st-key-card"] { background: var(--card); border: 1px solid var(--line); border-radius: 12px; padding: 18px 22px 14px 22px; }
h1 { font-weight: 700 !important; letter-spacing: -0.02em; font-size: 2rem !important; padding: 0 !important; }
h3 { font-weight: 600 !important; font-size: 1.15rem !important; padding: 0 0 .25rem 0 !important; }
.bu-crumb { color: var(--muted); font-size: .85rem; margin-bottom: -.4rem; }
.bu-crumb a { color: var(--link); text-decoration: none; }
.bu-sub { color: var(--muted); font-size: .9rem; }
.bu-mono, code { font-family: var(--mono) !important; }
.bu-cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin: 6px 0 4px 0; }
.bu-card { background: var(--card); border: 1px solid var(--line); border-radius: 12px; padding: 14px 16px; min-height: 104px; }
.bu-card.hl { border: 2px solid #F59E0B; background: var(--hl-bg); }
.bu-card .l { color: var(--label); font-size: .82rem; font-weight: 500; }
@media (max-width: 1100px) { .bu-cards { grid-template-columns: repeat(3, minmax(0, 1fr)) !important; } }
.bu-card .v { font-size: 1.7rem; font-weight: 700; letter-spacing: -0.02em; line-height: 1.25; color: var(--ink); }
.bu-cards.sm .bu-card .v { font-size: 1.2rem; line-height: 1.35; padding: 2px 0; }
.bu-card .s { color: var(--muted); font-size: .78rem; line-height: 1.35; }
.bu-card .d { font-family: var(--mono); font-size: .76rem; margin-top: 4px; }
.bu-good { color: var(--good); } .bu-bad { color: var(--bad); } .bu-flat { color: var(--muted); }
.bu-chip { display: inline-block; padding: 1px 8px; border-radius: 999px; font-size: .75rem; font-weight: 600; background: var(--chip-bg); color: var(--chip-ink); }
.bu-dot { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 6px; vertical-align: middle; }
.bu-legend span { margin-right: 14px; font-size: .82rem; color: var(--label); white-space: nowrap; }
.bu-steps { display: grid; grid-template-columns: repeat(5, 1fr); gap: 10px; }
.bu-step { border: 1px solid var(--line); border-radius: 10px; padding: 10px 12px; background: var(--card); }
.bu-step.lost { border: 2px solid #F59E0B; background: var(--hl-bg); }
.bu-step .n { display: inline-block; width: 20px; height: 20px; border-radius: 50%; background: var(--blue); color: #fff; text-align: center;
              font-size: .72rem; line-height: 20px; margin-right: 6px; }
.bu-step.lost .n { background: #C2410C; }
.bu-step .t { font-weight: 600; font-size: .92rem; } .bu-step .m { font-family: var(--mono); font-size: .8rem; margin-top: 6px; }
.bu-step .s { color: var(--muted); font-size: .75rem; margin-top: 4px; }
.bu-verdict { border-left: 4px solid var(--blue); background: var(--card); border-radius: 10px; padding: 14px 18px; border-top: 1px solid var(--line);
              border-right: 1px solid var(--line); border-bottom: 1px solid var(--line); }
.bu-verdict .big { font-size: 1.15rem; font-weight: 700; }
.bu-check { font-size: .82rem; margin: 6px 0; } .bu-check b { font-weight: 600; } .bu-check .s { color: var(--muted); font-size: .75rem; }
.bu-brand { display: flex; align-items: center; gap: 10px; margin: -8px 0 14px 0; }
.bu-brand .logo { width: 30px; height: 30px; border-radius: 7px; background: var(--blue); color: #fff; display: flex; align-items: center;
                  justify-content: center; font-size: 15px; }
.bu-brand .t { font-weight: 700; font-size: 1rem; line-height: 1.1; } .bu-brand .s { color: var(--muted); font-size: .75rem; }
[data-testid="stMetricValue"] { font-family: var(--mono); }
.bu-thumb-head { font-size: .85rem; margin: 10px 0 6px 0; color: var(--label); }
.bu-thumbs { display: grid; grid-template-columns: repeat(auto-fill, minmax(104px, 1fr)); gap: 8px; }
.bu-thumb { display: block; border: 2px solid var(--line); border-radius: 8px; overflow: hidden; background: #000; text-decoration: none; }
.bu-thumb img { display: block; width: 100%; aspect-ratio: 1; object-fit: contain; }
.bu-thumb span { display: block; background: var(--card); color: var(--label); font-family: var(--mono); font-size: .7rem; padding: 2px 6px; }
.bu-thumb:hover { outline: 2px solid var(--blue); }
.bu-hidden-frame, .stElementContainer:has(> iframe[height="0"]), .stElementContainer:has(iframe[height="0"]) { display: none; }
/* charts: Plotly draws ink, muted text and grid lines in the light colours; these follow the theme without a rerun */
.js-plotly-plot text[style*="fill: rgb(17, 24, 39)"] { fill: var(--ink) !important; }
.js-plotly-plot text[style*="fill: rgb(107, 114, 128)"] { fill: var(--muted) !important; }
.js-plotly-plot .gridlayer path, .js-plotly-plot .zerolinelayer path { stroke: var(--grid) !important; }
.js-plotly-plot path[style*="stroke: rgb(17, 24, 39)"] { stroke: var(--ink) !important; }
.js-plotly-plot .legend .bg { fill: transparent !important; }
:root[data-bu-theme="dark"] .st-key-run_map image { filter: brightness(.72) contrast(1.05); }
</style>
""".replace("@@LIGHT@@", _vars(LIGHT)).replace("@@DARK@@", _vars(DARK))


THEME_WATCH = """<script>
// Mark the page light or dark from Streamlit's own theme (the text colour of .stApp, which the app's CSS never sets), so the CSS above
// follows a theme switch in the Settings menu at once. Each copy of this frame keeps its own timer, which stops when the frame is removed.
const doc = window.parent.document;
function mark() {
  const app = doc.querySelector('.stApp'); if (!app) return;
  const m = getComputedStyle(app).color.match(/[0-9.]+/g); if (!m) return;
  const t = (0.299 * m[0] + 0.587 * m[1] + 0.114 * m[2]) > 128 ? 'dark' : 'light';
  if (doc.documentElement.dataset.buTheme !== t) doc.documentElement.dataset.buTheme = t;
}
mark(); setInterval(mark, 300);
</script>"""


def style() -> None:
    st.html(CSS)
    theme_watch()


def theme_watch() -> None:
    """A hidden frame that keeps data-bu-theme on the page in step with Streamlit's theme (st.html cannot run scripts)."""
    import streamlit.components.v1 as components
    with st.sidebar:
        components.html(THEME_WATCH, height=0)


def brand(subtitle: str = "interiit15.0 · local") -> None:
    st.sidebar.html(f'<div class="bu-brand"><div class="logo">⌁</div><div><div class="t">bench ui</div><div class="s">{html.escape(subtitle)}</div></div></div>')
