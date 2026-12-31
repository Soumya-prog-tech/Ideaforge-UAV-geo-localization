"""Start the app (or reuse the one already running) and open a page of it in the browser.

    open_page("run", run="dd6fc0")        # http://localhost:8501/run?run=dd6fc0; starts `streamlit run bench/ui/app.py` when nothing answers there

A running app is reused: `bench ui dd6fc0` in a second terminal only opens the browser. The server listens on localhost only.
"""

import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path
from urllib.parse import urlencode

REPO = Path(__file__).resolve().parents[2]
APP = REPO / "bench/ui/app.py"
PORT = int(os.environ.get("BENCH_UI_PORT", "8501"))
CONFIG = REPO / ".streamlit/config.toml"       # the theme: light by default (the mockups), dark from the ⋮ menu; read from the cwd (REPO)
PAGES = ("leaderboard", "trends", "run", "frame", "compare")


def url_for(page: str = "leaderboard", port: int = PORT, **params) -> str:
    if page not in PAGES:
        raise ValueError(f"page must be one of {', '.join(PAGES)}")
    q = {k: v for k, v in params.items() if v not in (None, "")}
    path = "" if page == "leaderboard" else page                       # the default page lives at /
    return f"http://localhost:{port}/{path}" + (f"?{urlencode(q)}" if q else "")


def running(port: int = PORT) -> bool:
    """True when a Streamlit app answers its health check on localhost:port."""
    try:
        with urllib.request.urlopen(f"http://localhost:{port}/_stcore/health", timeout=1) as r:
            return r.status == 200
    except OSError:
        return False


def port_busy(port: int) -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


def server_cmd(port: int = PORT) -> list[str]:
    cmd = [sys.executable, "-m", "streamlit", "run", str(APP), "--server.port", str(port), "--server.address", "localhost",
           "--server.headless", "true", "--browser.gatherUsageStats", "false", "--client.toolbarMode", "minimal"]
    return cmd


def open_page(page: str = "leaderboard", port: int = PORT, browser: bool = True, **params) -> int:
    """Open `page` with `params`; start the server in the foreground (Ctrl+C stops it) when none is running. Returns an exit code."""
    url = url_for(page, port, **params)
    if running(port):
        print(f"bench ui is running: {url}")
        if browser:
            webbrowser.open(url)
        return 0
    if port_busy(port):
        print(f"bench ui: port {port} is taken by something that is not the app; set BENCH_UI_PORT to another port")
        return 1
    print(f"bench ui: starting on localhost:{port} (Ctrl+C stops it) -> {url}")

    def opener():
        for _ in range(120):
            if running(port):
                if browser:
                    webbrowser.open(url)
                return
            time.sleep(0.5)
    threading.Thread(target=opener, daemon=True).start()
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(REPO), *filter(None, [os.environ.get("PYTHONPATH")])]))
    try:
        return subprocess.call(server_cmd(port), cwd=REPO, env=env)
    except KeyboardInterrupt:
        return 0
