"""bench ui: the local app for exploring and debugging bench runs (`uv run bench ui`; docs/BENCHMARK.md section 8).

    streamlit run bench/ui/app.py           # what `bench ui` starts; deep links: /run?run=dd6fc0, /frame?run=dd6fc0&frame=NAME, /compare?a=final&b=dd6fc0

Pages (one module each, bench/ui/pages/): leaderboard, trends, run, frame, compare. Shared: data.py (loading, caching), plots.py (charts),
images.py (frames, map crops), theme.py (the look), widgets.py (sidebar, cards, navigation). The numbers come from bench/analysis/; the GPU
replay of one frame is bench/core/replay.py.
Nothing is uploaded: rows and bundles are read from results/ and outputs/ (bundles are downloaded from Hugging Face when missing), pictures
from the local dataset folders.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:                       # `streamlit run bench/ui/app.py` puts bench/ui on the path, not the repository
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from bench.ui import theme as T  # noqa: E402
from bench.ui import widgets as U  # noqa: E402
from bench.ui.pages import compare, frame, leaderboard, run, trends  # noqa: E402

st.set_page_config(page_title="bench ui", page_icon="📈", layout="wide", initial_sidebar_state="expanded")
T.style()
pages = {
    "leaderboard": st.Page(leaderboard.render, title="Leaderboard", url_path="leaderboard", default=True),
    "trends": st.Page(trends.render, title="Trends", url_path="trends"),
    "run": st.Page(run.render, title="Run", url_path="run"),
    "frame": st.Page(frame.render, title="Frame", url_path="frame"),
    "compare": st.Page(compare.render, title="Compare", url_path="compare"),
}
U.PAGES.clear()
U.PAGES.update(pages)
st.navigation(list(pages.values()), position="top").run()
