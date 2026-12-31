"""Drive `code/run serve` over the kit's protocol from a script (no Docker): start it, wait for READY, send rows one at a time,
read the RESULT lines, keep stderr in a file. Used by scripts/serve_determinism.py; also a quick way to try code/run on a laptop or a Jetson.

    from serve_driver import serve_session
    with serve_session(cmd, env, stderr_path) as s:
        s.ready_s                          # seconds until READY
        line, secs = s.ask(csv_row_text)   # the RESULT line (or None on timeout) and the wall time

Local layout (UAVLOC_DATA=<root>): <root>/code, models, preprocess, dataset/images (+ metadata.csv). See scripts/serve_determinism.py --help.
"""

import contextlib
import os
import select
import subprocess
import time


class Session:
    def __init__(self, proc):
        self.proc, self.ready_s, self.t0 = proc, None, time.monotonic()
        self._buf = b""

    def _readline(self, timeout):
        end = time.monotonic() + timeout
        while b"\n" not in self._buf:
            left = end - time.monotonic()
            if left <= 0:
                return None
            if select.select([self.proc.stdout], [], [], left)[0]:
                chunk = os.read(self.proc.stdout.fileno(), 65536)
                if not chunk:
                    return None
                self._buf += chunk
        line, self._buf = self._buf.split(b"\n", 1)
        return line.decode()

    def wait_ready(self, timeout=600):
        while True:
            line = self._readline(timeout)
            if line is None:
                raise TimeoutError("no READY")
            if line == "READY":
                self.ready_s = time.monotonic() - self.t0
                return

    def send(self, text):
        self.proc.stdin.write(text.encode())
        self.proc.stdin.flush()

    def ask(self, row_text, filename, timeout=60):
        t0 = time.monotonic()
        self.send(row_text if row_text.endswith("\n") else row_text + "\n")
        while True:
            line = self._readline(timeout)
            if line is None:
                return None, time.monotonic() - t0
            if line.startswith(f"RESULT,{filename},"):
                return line, time.monotonic() - t0


@contextlib.contextmanager
def serve_session(cmd, env, stderr_path, header, ready_timeout=600):
    err = open(stderr_path, "wb")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, env=env)
    s = Session(proc)
    try:
        s.wait_ready(ready_timeout)
        s.send(header if header.endswith("\n") else header + "\n")
        yield s
    finally:
        try:
            proc.stdin.close()
            proc.wait(timeout=30)
        except Exception:                                    # noqa: BLE001
            proc.kill()
        err.close()
