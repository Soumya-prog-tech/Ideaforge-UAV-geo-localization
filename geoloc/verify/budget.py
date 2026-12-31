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
import gc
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
        self.fallbacks: dict[tuple[str, str], dict] = {}   # (stage, kind) -> {"n": calls, "detail": the first call's detail}: TensorRT -> PyTorch

    def fallback(self, stage: str, kind: str, detail: str = "") -> None:
        """One TensorRT call of this image that ran on PyTorch instead: stage encoder | backbone | coarse | fine, kind = the reason class
        (FALLBACK_KINDS), detail = the call's shape / sequence / error."""
        f = self.fallbacks.setdefault((stage, kind), {"n": 0, "detail": str(detail)[:240]})
        f["n"] += 1

    def fallback_list(self) -> list[dict]:
        """[{"stage", "kind", "n", "detail"}] of this image, in FALLBACK_STAGES order."""
        order = {k: i for i, k in enumerate(FALLBACK_STAGES)}
        return [{"stage": st, "kind": k, **v} for (st, k), v in sorted(self.fallbacks.items(), key=lambda kv: (order.get(kv[0][0], 9), kv[0][1]))]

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

# TensorRT -> PyTorch fallbacks, recorded per image (ImageTrace.fallback). The PyTorch fallback stays on in the serve path; every call that
# uses it is recorded with its stage and reason, logged once per frame (TRT FALLBACK FRAME) and summarised at the end of a bench run.
FALLBACK_STAGES = ("encoder", "backbone", "coarse", "fine")
FALLBACK_KINDS = {
    "canvas outside the profile": "the encoder's canvas (sequence of cells) is outside the engine's profile (the known large-canvas case)",
    "outside the profile": "an XoFTR tensor is outside the part's profile",
    "no engine": "the part has no engine (not built, build failed or dropped at start-up)",
    "engine error": "the engine raised during the call; that call ran on PyTorch",
}
EXPECTED_FALLBACKS = {("encoder", "canvas outside the profile")}


def note_fallback(stage: str, kind: str, detail: str = "") -> None:
    """Record a fallback on the current image's trace (no-op outside an image)."""
    if current is not None:
        current.fallback(stage, kind, detail)



def begin() -> ImageTrace:
    global current
    if _gc_timer not in gc.callbacks:                     # once per process, serve path only (begin() is never called by the benchmark tables)
        gc.callbacks.append(_gc_timer)
    current = ImageTrace()
    return current


_GC_T0 = [0.0]


def _gc_timer(phase: str, info: dict) -> None:
    """gc.callbacks hook: the seconds Python's garbage collector runs during an image go to stage "gc" (all generations, the whole image).
    A frame whose time is in gc paused for the collector, not for its own work."""
    if phase == "start":
        _GC_T0[0] = time.perf_counter()
    elif current is not None:
        current.add("gc", time.perf_counter() - _GC_T0[0])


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
