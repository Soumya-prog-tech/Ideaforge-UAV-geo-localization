"""Assemble submission/code from the repo and scan anything for forbidden strings (submission plan, stage S1).

    .venv/bin/python scripts/build_submission.py build [--out submission] [--dry-run]
    .venv/bin/python scripts/build_submission.py check PATH [PATH ...]          # folders, files, tar / zip archives
    docker history --no-trunc IMAGE | .venv/bin/python scripts/build_submission.py check -     # stdin text

build   Copies exactly the modules reachable from the serve entry points (scripts/import_closure.py; nothing else of
        geoloc/), the serve config (configs/serve/r3.yaml as code/config.yaml) into <out>/code/. No .git, tests, notebooks,
        docs, scripts, credentials, data, no byte-code. Then runs `check` on the result and fails if it finds anything.
        `code/run` and `code/preprocess` (configs/serve/run, configs/serve/preprocess) are added.
check   Scans file NAMES and CONTENTS (text, binaries, and the members of zip-based files such as .npz / .pth / .ckpt / .tar)
        against the deny-list in scripts/submission_denylist.txt plus, when present, the git-ignored scripts/submission_denylist.local.txt
        (personal names, roll numbers; `build --final` is refused without it). Case-insensitive. The deny-lists themselves are never copied.
        Exit status 1 when there is any hit; every hit is printed with the file and a short context.
Nothing is modified by `check`. The only place the repo name / org name / usernames may live is the repo itself.
"""

import argparse
import hashlib
import io
import json
import re
import shutil
import sys
import tarfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import import_closure as IC  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DENYLIST = ROOT / "scripts" / "submission_denylist.txt"
LOCAL_DENYLIST = ROOT / "scripts" / "submission_denylist.local.txt"      # git-ignored: personal names, user names, roll numbers (same format)
ENTRIES = ["geoloc.serve.server", "geoloc.serve.locator", "geoloc.serve.gate", "geoloc.confidence.model", "geoloc.serve.engine", "geoloc.serve.warmup", "geoloc.serve.determinism",
           "geoloc.accel.trt_dinov2", "geoloc.verify.matchers", "geoloc.pipeline", "geoloc.preprocess.run"]
CONTEXT = 40
IMAGE_SKLEARN = "1.7.2"           # the team image's scikit-learn (submission/image/requirements.txt); the shipped gate must be fitted with it


def load_denylist(path: Path = DENYLIST, local: Path | None = LOCAL_DENYLIST) -> list[tuple[str, re.Pattern]]:
    """(label, compiled case-insensitive pattern) per line: `word:` prefix = whole word, `re:` prefix = regex, else a literal.
    The shared list (in git) is extended by the local list when that file exists (it never goes to git: it holds personal names)."""
    out = []
    lines = path.read_text().splitlines()
    if local is not None and Path(local).is_file():
        lines += Path(local).read_text().splitlines()
    for raw in lines:
        line = raw.split("#", 1)[0].strip() if not raw.lstrip().startswith("re:") else raw.strip()
        if not line:
            continue
        if line.startswith("re:"):
            pat = line[3:].strip()
        elif line.startswith("word:"):
            pat = r"(?<![A-Za-z0-9])" + re.escape(line[5:].strip()) + r"(?![A-Za-z0-9])"
        else:
            pat = re.escape(line)
        out.append((line, re.compile(pat, re.I)))
    return out


STRINGS = re.compile(rb"[ -~\t\r\n]{6,}")
TENSOR_MEMBER = re.compile(r"(^|/)data/\d+$")          # raw tensor bytes inside a torch zip: random floats, nothing to read


def is_text(data: bytes) -> bool:
    if b"\0" in data[:8192]:
        return False
    try:
        data[:65536].decode("utf-8")
        return True
    except UnicodeDecodeError:
        return False


TEXTY = re.compile(r"[A-Za-z0-9 _./:\\@-]")


def wordlike(ctx: str) -> bool:
    """A match inside a binary counts only when its surroundings look like text (>= 75 % letters, digits, space and path characters):
    float weights are random bytes, and a short word such as IIT turns up by chance inside their printable runs."""
    return len(TEXTY.findall(ctx)) >= 0.75 * len(ctx)


def scan_bytes(label: str, data: bytes, deny) -> list[str]:
    """Text: the whole content. Binary: only its printable runs of 6+ characters (what `strings` shows), because a short
    word matches by chance in raw float data."""
    hits = []
    binary = not is_text(data)
    text = b"\n".join(STRINGS.findall(data)).decode("latin-1") if binary else data.decode("utf-8", "replace")
    for term, rx in deny:
        for m in rx.finditer(text):
            s = text[max(0, m.start() - CONTEXT): m.end() + CONTEXT]
            if binary and not wordlike(text[max(0, m.start() - 20): m.end() + 20]):
                continue                       # inside a printable run of random bytes (float weights), not inside text
            hits.append(f"{label}: [{term}] ...{re.sub(r'[^ -~]', '.', s)}...")
            break
    return hits


def scan_file(path: Path, deny, root: Path | None = None) -> list[str]:
    rel = str(path.relative_to(root)) if root else path.name
    hits = scan_bytes(f"{rel} (name)", rel.encode(), deny)
    data = path.read_bytes()
    if not zipfile.is_zipfile(path):
        hits += scan_bytes(rel, data, deny)
    if zipfile.is_zipfile(path):                      # .npz, torch .pth / .ckpt: members are compressed or stored separately
        with zipfile.ZipFile(path) as z:
            for info in z.infolist():
                hits += scan_bytes(f"{rel}::{info.filename} (name)", info.filename.encode(), deny)
                if info.file_size <= 1 << 30 and not TENSOR_MEMBER.search(info.filename):
                    hits += scan_bytes(f"{rel}::{info.filename}", z.read(info), deny)
    elif tarfile.is_tarfile(path):
        with tarfile.open(path) as t:
            for m in t:
                hits += scan_bytes(f"{rel}::{m.name} (name)", m.name.encode(), deny)
                if m.isfile() and m.size <= 1 << 30:
                    hits += scan_bytes(f"{rel}::{m.name}", t.extractfile(m).read(), deny)
    return hits


def gate_problems(joblib_path: Path) -> list[str]:
    """Why this gate must not be packaged (empty list = it may ship). A shipped gate is fitted on Thermal-UAV only, with the image's
    scikit-learn, and its sidecar must describe exactly this joblib file."""
    side = joblib_path.with_suffix(".json")
    if not side.is_file():
        return [f"{joblib_path.name}: no JSON sidecar, so its provenance is unknown"]
    try:
        m = json.loads(side.read_text())
    except ValueError as e:
        return [f"{side.name}: unreadable ({e})"]
    why = []
    if m.get("trained_on") != "thermal_uav":
        why.append(f"trained_on is {m.get('trained_on')!r}, the shipped gate is fitted on thermal_uav only (plan D1)")
    if m.get("purpose") != "ship":
        why.append(f"purpose is {m.get('purpose')!r}, only a gate fitted with the image's scikit-learn is marked 'ship'")
    if m.get("scikit_learn") != IMAGE_SKLEARN:
        why.append(f"fitted with scikit-learn {m.get('scikit_learn')!r}, the image has {IMAGE_SKLEARN}")
    if m.get("joblib_sha256") != hashlib.sha256(joblib_path.read_bytes()).hexdigest():
        why.append("the sidecar's joblib_sha256 does not match the file (the model was replaced after fitting)")
    run = m.get("train_run") or {}
    if not (run.get("name") and run.get("set") and run.get("git_commit")):
        why.append("no train_run (name, set, git_commit): the sidecar must say which Thermal-UAV run the gate was fitted on and with which code "
                   "(scripts/fit_serve_gate.py writes it; --annotate adds it to an older gate)")
    if m.get("dropped") is None or "v_time_chosen_s" not in m.get("dropped", []):
        why.append("v_time_chosen_s is not in 'dropped': a timing feature is not allowed (SPEC section 6)")
    return [f"{joblib_path.name}: GATE REFUSED: {w}" for w in why]


def check(paths: list[str], deny=None) -> list[str]:
    deny = deny or load_denylist()
    hits = []
    for p in paths:
        pp = Path(p) if p != "-" else None
        if pp is not None:                                  # a gate in the folder (or given directly) must pass the provenance rule
            gates = sorted(pp.rglob("*.joblib")) if pp.is_dir() else ([pp] if pp.suffix == ".joblib" else [])
            for g in gates:
                hits += gate_problems(g)
    for p in paths:
        if p == "-":
            hits += scan_bytes("<stdin>", sys.stdin.buffer.read(), deny)
            continue
        p = Path(p)
        if p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file() and not f.is_symlink():
                    hits += scan_file(f, deny, p)
                elif f.is_symlink():
                    hits.append(f"{f.relative_to(p)}: symbolic link (the freeze stores the file it points to; use real files)")
        elif p.is_file():
            hits += scan_file(p, deny)
        else:
            hits.append(f"{p}: does not exist")
    return hits


def build_info_stamp(final: bool) -> dict | None:
    """{"git_commit", "dirty"} of the repo the code is built from (code/BUILD_INFO.json: the container has no git). A final build must be clean."""
    import subprocess

    def git(*a):
        return subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True, check=True).stdout.strip()
    try:
        commit = git("rev-parse", "HEAD")
        dirty = bool(git("status", "--porcelain", "--untracked-files=no", "--", ":/", ":(top,exclude)notebooks", ":(top,exclude)*.ipynb"))
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = "unknown", True
    if final and (dirty or commit == "unknown"):
        print("REFUSED (final build): the working tree differs from HEAD (or there is no git): commit first, the stamp must name the code", file=sys.stderr)
        return None
    if dirty:
        print("WARNING: the working tree differs from HEAD: BUILD_INFO.json says dirty", file=sys.stderr)
    return {"git_commit": commit, "dirty": dirty}


def build(out: Path, dry_run: bool, final: bool = False, local: Path = LOCAL_DENYLIST) -> int:
    """final: the build that will be frozen. It is refused without the local deny-list (names, user names and roll numbers cannot be in the
    shared list), because a scan without them would pass what it must catch. A development build only warns."""
    if not Path(local).is_file():
        msg = (f"{Path(local).name} is missing: the scan does not know the team's personal names / user names / roll numbers "
               "(create it, same format as submission_denylist.txt; it is git-ignored)")
        if final:
            print(f"REFUSED (final build): {msg}", file=sys.stderr)
            return 1
        print(f"WARNING: {msg}", file=sys.stderr)
    seen, ext = IC.closure(ENTRIES)
    code = out / "code"
    files = {m: f for m, f in seen.items()}
    # every package directory on the way needs its __init__.py (closure() already includes them when they exist)
    print(f"{len(files)} modules, {sum(len(f.read_text().splitlines()) for f in files.values())} lines; third-party: {', '.join(sorted(ext))}")
    if dry_run:
        return 0
    if code.exists():
        shutil.rmtree(code)
    for m, f in sorted(files.items()):
        dst = code / f.relative_to(ROOT)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, dst)
    shutil.copyfile(ROOT / "configs/serve/r3.yaml", code / "config.yaml")
    for entry in ("run", "preprocess"):
        shutil.copyfile(ROOT / "configs/serve" / entry, code / entry)
        (code / entry).chmod(0o755)
    info = build_info_stamp(final)
    if info is None:
        return 1
    (code / "BUILD_INFO.json").write_text(json.dumps(info, indent=1, sort_keys=True) + "\n")
    img = out / "image"                                  # the team image's build context: Dockerfile, requirements, .dockerignore only
    if img.exists():
        shutil.rmtree(img)
    shutil.copytree(ROOT / "configs/serve/image", img)
    gpu_check = ROOT / "team_kit/starter/gpu_check.py"   # the kit's own file (the Dockerfile COPYs it): taken from the kit at build time, never stored in git
    if gpu_check.is_file():
        shutil.copyfile(gpu_check, img / "gpu_check.py")
    else:
        print("WARNING: team_kit/starter/gpu_check.py not found: put the organisers' kit in team_kit/ before building the image")
    hits = check([str(code), str(out / "image")], deny=load_denylist(local=local))      # the `local` argument decides which personal list is used (tests pass a neutral file)
    size = sum(f.stat().st_size for f in code.rglob("*") if f.is_file())
    print(f"wrote {code} ({size / 1e3:.0f} kB); scan: {len(hits)} hit(s)")
    for h in hits:
        print("  HIT", h)
    return 1 if hits else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", default="submission")
    b.add_argument("--dry-run", action="store_true")
    b.add_argument("--final", action="store_true", help="the build that gets frozen: refused when the local deny-list is missing")
    c = sub.add_parser("check")
    c.add_argument("paths", nargs="+")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        return build(Path(a.out), a.dry_run, a.final)
    if not LOCAL_DENYLIST.is_file():
        print(f"WARNING: {LOCAL_DENYLIST.name} is missing: personal names are not scanned for", file=sys.stderr)
    hits = check(a.paths)
    for h in hits:
        print("HIT", h)
    print(f"{len(hits)} hit(s)")
    return 1 if hits else 0


if __name__ == "__main__":
    raise SystemExit(main())
