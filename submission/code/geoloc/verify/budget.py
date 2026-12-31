"""Time budget and per-image stage trace of the serve path (the benchmark never creates either; every hook is a no-op without them).

    budget = Budget(deadline=t0 + 29.0, per_candidate_s=2.5)   # t0: when the row was read
    trace.begin(); with trace.stage("decode"): ...; line = trace.end().render(filename)

Budget (soft stop). The first candidate always runs. Before every further candidate: start it only if now + the expected time of one
candidate still ends before the deadline. The expectation is the running 90th percentile of the candidate times measured IN THIS IMAGE
so far, and the configured default (serve.per_candidate_s) before the first one has been measured. Nothing is carried from one image
to the next (SPEC section 6: no timing or cross-image information may change an answer).

HardTimeout. Raised by the SIGALRM guard of geoloc.serve.server at the hard limit; a BaseException so that no library's `except Exception`
swallows it. During verification it is caught between candidates' work (verify._check_peaks): the candidates finished so far are
used, the answer is made from them.

Trace. One line per image on stderr (never stdout): stage seconds, one entry per verified candidate (engine, inliers, verified, seconds),
where the early exit happened and whether a deadline fired. scripts/stage_table.py turns a log of these lines into a median / p90 / max table.
"""

import contextlib
import time

import numpy as np


class HardTimeout(BaseException):
    """The hard limit passed while something was still running."""


class Budget:
    def __init__(self, deadline: float, per_candidate_s: float = 2.5, clock=time.monotonic):
        self.deadline, self.default, self.clock = float(deadline), float(per_candidate_s), clock
        self.times: list[float] = []
        self.soft_fired = False
        self.hard_fired = False

    def record(self, seconds: float) -> None:
        self.times.append(float(seconds))

    def expected(self) -> float:
        return float(np.percentile(self.times, 90)) if self.times else self.default

    def allow_next(self) -> bool:
        """May another candidate be started now?"""
        if self.clock() + self.expected() <= self.deadline:
            return True
        self.soft_fired = True
        return False


def memory() -> dict:
    """MiB at the end of an image: rss (this process), swap (this process's pages in swap), avail (system MemAvailable), gpu (peak torch allocation).
    A frame that is slow while swap grows or avail is near zero was waiting for memory, not for compute."""
    out = {}
    try:
        for ln in open("/proc/self/status"):
            if ln.startswith("VmRSS:"):
                out["rss"] = int(ln.split()[1]) // 1024
            elif ln.startswith("VmSwap:"):
                out["swap"] = int(ln.split()[1]) // 1024
        for ln in open("/proc/meminfo"):
            if ln.startswith("MemAvailable:"):
                out["avail"] = int(ln.split()[1]) // 1024
        import sys
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_available():
            out["gpu"] = int(torch.cuda.max_memory_allocated() // 2**20)
    except (OSError, ValueError, RuntimeError):
        pass
    return out


class ImageTrace:
    """What happened in one image. Filled by the Locator and the verify loop through the module-level `current`."""

    def __init__(self):
        self.t0 = time.perf_counter()
        self.stages: dict[str, float] = {}
        self.cands: list[dict] = []
        self.flags: dict[str, object] = {}
        self._att: list[dict] = []

    def add(self, name: str, seconds: float) -> None:
        self.stages[name] = self.stages.get(name, 0.0) + float(seconds)

    def attempt(self, **kw) -> None:
        """One matcher call (one query polarity) of the candidate being checked; taken over by the next `candidate()`."""
        self._att.append(kw)

    def candidate(self, **kw) -> None:
        kw["attempts"], self._att = self._att, []
        self.cands.append(kw)

    def end(self) -> "ImageTrace":
        self.stages["total"] = time.perf_counter() - self.t0
        self.flags.update(memory())
        return self

    def render(self, filename: str) -> str:
        """`STAGES <file> total=5.41 decode=0.30 coarse=2.11 ... cands=3 early_exit=2 soft=0 hard=0 | c1=trt/52/1/2.10 c2=...`"""
        head = " ".join(f"{k}={v:.3f}" for k, v in sorted(self.stages.items(), key=lambda kv: (kv[0] != "total", kv[0])))
        flags = " ".join(f"{k}={v}" for k, v in self.flags.items())
        cands = " ".join(self._cand(i, c) for i, c in enumerate(self.cands))
        return f"STAGES {filename} {head} cands={len(self.cands)} {flags} | {cands}".rstrip(" |")

    @staticmethod
    def _cand(i: int, c: dict) -> str:
        """`c2=trt/52/1/2.10/a=n:41:0:0.85,i:52:1:1.20/q=296x296/m=544x544`: engine / inliers / verified / seconds, then (when known) the matcher
        calls (polarity n|i : inliers : verified : seconds, in the order tried) and the query and map tile sizes in pixels."""
        out = f"c{i + 1}={c.get('engine', '?')}/{c.get('inliers', 0)}/{int(bool(c.get('verified')))}/{c.get('seconds', 0.0):.2f}"
        att = c.get("attempts") or []
        if att:
            out += "/a=" + ",".join(f"{a['pol'][0]}:{a.get('inliers', 0)}:{int(bool(a.get('verified')))}:{a.get('seconds', 0.0):.2f}" for a in att)
            out += "/q=" + "x".join(str(v) for v in att[0].get("q", ())) + "/m=" + "x".join(str(v) for v in att[0].get("m", ()))
        return out


current: ImageTrace | None = None


def begin() -> ImageTrace:
    global current
    current = ImageTrace()
    return current


def finish() -> ImageTrace | None:
    global current
    t, current = current, None
    return t.end() if t is not None else None


@contextlib.contextmanager
def stage(name: str):
    """Add the elapsed time to stage `name` of the current trace (no-op without a trace)."""
    if current is None:
        yield
        return
    t0 = time.perf_counter()
    try:
        yield
    finally:
        current.add(name, time.perf_counter() - t0)
