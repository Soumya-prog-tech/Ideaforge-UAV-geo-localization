"""`code/run serve`: the kit's stdin/stdout protocol around the Locator (submission plan section 5; SPEC section 3).

    code/run serve          READY on stdout once everything is loaded, then one RESULT line per metadata row on stdin.

Rules this file enforces (each has a test in tests/test_serve_server.py):
  * STDOUT DISCIPLINE. The protocol writes through a private handle on the original stdout; file descriptor 1 and sys.stdout are
    redirected to stderr before anything else is imported, so no library (or C extension) can put a stray line on the protocol stream.
  * ONE LINE PER ROW, ALWAYS. Every row gets exactly one RESULT line: the answer, or `no_match` when the image fails for any reason
    (bad row, exception, deadline). The process never exits on a bad image, because a crash costs a restart and counts as a failure.
  * WATCHDOG. Soft (29.0 s after the row is read): a further verify candidate is started only if the expected time of one candidate (running
    90th percentile of this image's own candidates, serve.per_candidate_s before the first) still ends before it. Hard (29.0 s, SIGALRM): what
    is running is stopped; during the verification the answer is made from the candidates finished so far, anywhere else the row is answered
    `no_match`; the next row proceeds. Both are safety nets against the kit's 30 s limit: they never change an answer that is ready before
    them, and every image where one fires is logged (DEADLINE lines).
  * STAGE LOG. One `STAGES` line per image on stderr (decode, coarse, cfog, each verify candidate, early exit, gate, total, deadline flags);
    scripts/stage_table.py turns a log into median / p90 / max per stage. Nothing from it ever reaches stdout.
  * START-UP FAILURE IS NOT A CRASH. If the models or /data/preprocess cannot be loaded, READY is still printed and every row is answered
    `no_match` (stderr says why), so the container is not restarted into the "three failures in a row" rule.
  * NO CROSS-IMAGE STATE. The answer of a row depends on that row, its image, map/, preprocess/, models/ and code/ only (SPEC section 6):
    random generators are reseeded with a constant before each image (geoloc.serve.determinism), nothing is cached between images but
    the loaded models and the memory-mapped map.
"""

import csv
import math
import os
import signal
import sys
import time
import traceback

from geoloc.verify.budget import HardTimeout, ImageTrace  # noqa: E402 (the SIGALRM guard raises it; the verification catches it)

SOFT_S = 29.0          # no new candidate is started when its expected time would end past this (geoloc.verify.budget.Budget)
HARD_S = 29.0          # whatever is running is stopped here and the answer is made from the finished candidates


def open_protocol():
    """A private handle on the real stdout. Descriptor 1 (and sys.stdout) then point at stderr for everything else."""
    out = os.fdopen(os.dup(1), "w", buffering=1, encoding="utf-8", newline="\n")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return out


def fmt_result(filename: str, ans) -> str:
    """RESULT,<filename>,match,<lat>,<lon>,<confidence>   |   RESULT,<filename>,no_match,,,   (position / confidence optional on no_match)."""
    ok = lambda v: v is not None and isinstance(v, (int, float)) and math.isfinite(v)          # noqa: E731
    lat, lon, conf = (getattr(ans, "lat", None), getattr(ans, "lon", None), getattr(ans, "confidence", None))
    c = f"{min(max(float(conf), 0.0), 1.0):.4f}" if ok(conf) else ""
    if getattr(ans, "status", "no_match") == "match" and ok(lat) and ok(lon) and -90 <= lat <= 90 and -180 <= lon <= 180:
        return f"RESULT,{filename},match,{lat:.8f},{lon:.8f},{c}"
    return f"RESULT,{filename},no_match,,,"


class NoMatch:
    status, lat, lon, confidence, reason = "no_match", None, None, None, ""

    def __init__(self, reason=""):
        self.reason = reason


def serve_loop(stdin, proto, answer, log, soft_s=SOFT_S, hard_s=HARD_S, clock=time.monotonic) -> int:
    """Header line, then one RESULT line per row until stdin closes. answer(row: dict, deadline: float) -> object with
    status / lat / lon / confidence (geoloc.serve.locator.Answer). Returns the number of rows answered."""
    reader = csv.reader(stdin)
    header = next(reader, None)
    if not header:
        return 0

    def on_alarm(signum, frame):
        raise HardTimeout()
    use_alarm = hasattr(signal, "setitimer")
    if use_alarm:
        signal.signal(signal.SIGALRM, on_alarm)
    n = 0
    for fields in reader:
        if not fields:
            continue
        t0 = clock()
        filename = fields[0]
        reason = ""
        try:
            if len(fields) != len(header):
                raise ValueError(f"row has {len(fields)} fields, the header {len(header)}")
            if use_alarm:
                signal.setitimer(signal.ITIMER_REAL, hard_s)
            ans = answer(dict(zip(header, fields)), t0 + soft_s)
        except HardTimeout:
            ans, reason = NoMatch("hard timeout"), f"HARD TIMEOUT after {hard_s:.1f} s"
        except Exception as e:                                           # noqa: BLE001 - one bad image must not end the run
            ans, reason = NoMatch(str(e)), f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
        finally:
            if use_alarm:
                signal.setitimer(signal.ITIMER_REAL, 0)
        line = fmt_result(filename, ans)
        proto.write(line + "\n")
        proto.flush()
        dt = clock() - t0
        tr = (getattr(ans, "info", None) or {}).get("trace")
        flags = tr.flags if isinstance(tr, ImageTrace) else {}
        slow = " SLOW(past the soft deadline)" if dt > soft_s else ""
        log(f"{filename} {line.split(',')[2]} {dt:.2f}s{slow} {reason or getattr(ans, 'reason', '')}")
        if isinstance(tr, ImageTrace):
            log(tr.render(filename))
        elif reason.startswith("HARD TIMEOUT"):
            log(f"STAGES {filename} total={dt:.3f} cands=0 hard=1")
        if flags.get("soft") or flags.get("hard") or reason.startswith("HARD TIMEOUT"):
            log(f"DEADLINE {filename} soft={int(bool(flags.get('soft')))} hard={int(bool(flags.get('hard')) or reason.startswith('HARD TIMEOUT'))} after {dt:.2f}s")
        n += 1
    return n


# ---- start-up -----------------------------------------------------------------------------------------------------------------

class Paths:
    """Where the kit mounts things (SPEC section 1). UAVLOC_DATA replaces /data for tests on a development machine only."""

    def __init__(self, root=None):
        self.root = os.environ.get("UAVLOC_DATA", "/data") if root is None else str(root)
        j = lambda *p: os.path.join(self.root, *p)                      # noqa: E731
        self.code, self.models, self.preprocess, self.dataset, self.map = j("code"), j("models"), j("preprocess"), j("dataset"), j("map")


def log_to_stderr(msg: str) -> None:
    sys.stderr.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")
    sys.stderr.flush()


def startup(paths: Paths, log):
    """Load everything; return answer(row, deadline). Raises when something required is missing (the caller then answers no_match)."""
    from geoloc.serve import determinism
    determinism.prepare_environment()
    os.environ.setdefault("TORCH_HOME", os.path.join(paths.models, "torch"))        # vendored DINOv2 hub code + weights
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import yaml

    from geoloc.serve.engine import prepare_encoder, prepare_matcher
    from geoloc.serve.gate import ServeGate
    from geoloc.serve.locator import Locator
    from geoloc.verify.matchers import make_matcher
    determinism.configure_torch(log)

    cfg = yaml.safe_load(open(os.path.join(paths.code, "config.yaml")))
    pre = os.path.join(paths.preprocess, "features")
    if not os.path.isfile(os.path.join(paths.preprocess, "manifest.json")):
        raise FileNotFoundError(f"{paths.preprocess}/manifest.json: no preprocess output (run code/preprocess on the map first)")
    cfg["verify"]["xoftr"]["weights"] = os.path.join(paths.models, "xoftr.ckpt")
    cfg["coarse"]["query"]["transform_dir"] = os.path.join(paths.models, "query_transform")
    encoder = prepare_encoder(cfg, paths.models, log)
    matcher = prepare_matcher(cfg, paths.models, log, make_matcher({**cfg["verify"], "engine": "torch"}))
    gate = ServeGate.load(os.path.join(paths.models, "gate.joblib"))
    loc = Locator(cfg, store_dir=pre, map_dir=os.path.join(paths.preprocess, "map"), encoder=encoder, matcher=matcher, gate=gate, log=log)
    forbidden = [m for m in ("kornia", "lightglue") if m in sys.modules]         # not in the image: the frozen config must never reach them
    log(f"locator ready; forbidden modules imported: {forbidden or 'none'}")

    def answer(row, deadline):
        determinism.reseed()
        return loc.locate(row, os.path.join(paths.dataset, "images", row["filename"]), deadline=deadline)

    try:                                                                # warm CUDA / cuDNN with one synthetic frame; a failure here is harmless
        from geoloc.serve.warmup import warm_up
        warm_up(loc, log)
    except Exception as e:                                               # noqa: BLE001
        log(f"warm-up skipped: {type(e).__name__}: {e}")
    return answer


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    proto = open_protocol()
    if argv != ["serve"]:
        log_to_stderr("usage: run serve")
        return 2
    paths = Paths()
    try:
        answer = startup(paths, log_to_stderr)
    except Exception as e:                                               # noqa: BLE001
        log_to_stderr(f"START-UP FAILED, every image will be answered no_match: {type(e).__name__}: {e}\n{traceback.format_exc()}")
        answer = lambda row, deadline: NoMatch("start-up failed")      # noqa: E731
    proto.write("READY\n")
    proto.flush()
    serve_loop(sys.stdin, proto, answer, log_to_stderr)
    return 0
