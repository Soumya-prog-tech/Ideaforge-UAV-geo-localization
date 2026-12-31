"""Assemble and check the mid-term ZIP (mid-term guidelines section 2; docs/SUBMISSION_PLAN.md "Mid-term").

    python3 scripts/make_midterm_zip.py collect STAGE --team "$TEAM_CODE" --run RUN_DIR --frozen FROZEN_DIR [--image-dir submission/image]
    python3 scripts/make_midterm_zip.py check   STAGE --team "$TEAM_CODE" [--freeze-value V] [--deep] [--no-freeze-check]
    python3 scripts/make_midterm_zip.py zip     STAGE --team "$TEAM_CODE" --out DIR [--freeze-value V] [--deep]

STAGE is a folder laid out exactly like the ZIP (this is the layout, nothing else goes in the ZIP):

    report/<team>_midterm_design_note.pdf
    evidence/results.csv  score.json  runtime_profile.csv  summary.json  ablation_study.csv  failure_analysis.md|pdf  reproduce.sh|py
    container/Dockerfile  [requirements.txt]
    frozen/solution.tar  image.tar  freeze.json  [preprocess_image.tar]
    DECLARATIONS.md

collect  copies what already exists: the four harness files from RUN_DIR (the run of `evaluate.py --submission ...`) into evidence/ UNCHANGED (sha256 compared after the copy),
         frozen/ from FROZEN_DIR (hard links when on the same disk, else copies), container/Dockerfile + requirements.txt from submission/image. The note, the ablation, the failure
         analysis, reproduce.sh and DECLARATIONS.md you put in STAGE yourself.
check    every file of the guidelines is there under the right name (and nothing else, except what is listed as optional); results.csv / runtime_profile.csv / score.json / summary.json
         have the form the harness writes; the Dockerfile is FROM uav-geoloc-base:jp6-arm64; reproduce.* runs `evaluate.py --submission` and names the seeds; freeze.json names the team and
         agrees with the tars (`team_kit/tools/freeze.py STAGE --check [VALUE]`, which needs no docker); no map / UAV image files; the PDF text and metadata, every text file and the
         members of solution.tar and of the image tars' manifest + config (docker history, labels, env, build paths) pass the DENY-LIST scan (shared list + the git-ignored local list;
         the same scanner as scripts/build_submission.py). --deep also reads the file NAMES inside the image layers (slow: reads the whole image tars). Exit 1 on any failure.
zip      runs check, then writes OUT/<team>_midterm_submission.zip (ZIP64, tars stored, text deflated), reads the zip back (names, sizes, CRC of the small files) and prints its size and
         the freeze value. The ZIP is never written when a check fails.
Nothing in STAGE is modified by check / zip. STAGE is outside git (submission/midterm/ is untracked).
"""

import argparse
import csv
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_submission as B                                   # noqa: E402  (load_denylist, scan_bytes, TENSOR_MEMBER)
import check_image_anonymity as CI                              # noqa: E402  (strip_allowed: the organisers' base text)

ROOT = Path(__file__).resolve().parents[1]
FREEZE_PY = ROOT / "team_kit" / "tools" / "freeze.py"
BASE_TAG = "uav-geoloc-base:jp6-arm64"
EVIDENCE_FROM_RUN = ("results.csv", "score.json", "runtime_profile.csv", "summary.json")
RESULT_HEADER = ["filename", "status", "lat", "lon", "confidence"]
PROFILE_COLS = ["mem_peak_mib", "power_mean_w", "power_peak_w", "energy_j"]
DATA_SUFFIXES = (".tif", ".tiff", ".jp2", ".png", ".jpg", ".jpeg", ".bmp")     # map and UAV image files: not part of the submission (outside the preprocess output)
SKIP_CONTENT = (".npy", ".tif", ".tiff")                                       # arrays / pixels inside solution.tar: nothing to read
MAX_READ = 64 << 20


def required(team: str) -> dict:
    """{path: alternatives}: each required file; a tuple lists the accepted names."""
    return {"report": (f"report/{team}_midterm_design_note.pdf",), "results": ("evidence/results.csv",), "score": ("evidence/score.json",),
            "profile": ("evidence/runtime_profile.csv",), "summary": ("evidence/summary.json",), "ablation": ("evidence/ablation_study.csv",),
            "failure": ("evidence/failure_analysis.pdf", "evidence/failure_analysis.md"), "repro": ("evidence/reproduce.sh", "evidence/reproduce.py"),
            "dockerfile": ("container/Dockerfile",), "solution": ("frozen/solution.tar",), "image": ("frozen/image.tar",), "freeze": ("frozen/freeze.json",),
            "declarations": ("DECLARATIONS.md",)}


OPTIONAL = ("container/requirements.txt", "frozen/preprocess_image.tar")


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(16 << 20), b""):
            h.update(c)
    return h.hexdigest()


# ---- deny-list scanning ----------------------------------------------------------------------------------------------

def scan_blob(label: str, data: bytes, deny) -> list[str]:
    """One file's bytes: zip-based files (.npz, .pth, .ckpt) member by member, everything else as text or printable runs."""
    if zipfile.is_zipfile(io.BytesIO(data)):
        hits = []
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for info in z.infolist():
                hits += B.scan_bytes(f"{label}::{info.filename} (name)", info.filename.encode(), deny)
                if info.file_size <= MAX_READ and not B.TENSOR_MEMBER.search(info.filename):
                    hits += B.scan_bytes(f"{label}::{info.filename}", z.read(info), deny)
        return hits
    return B.scan_bytes(label, data, deny)


def scan_solution_tar(path: Path, deny) -> tuple[list[str], list[str], int]:
    """(hits, problems, members): file names and the content of every member up to 64 MB (arrays and pixels skipped) of solution.tar."""
    hits, problems, n = [], [], 0
    with tarfile.open(path) as t:
        for m in t:
            n += 1
            hits += B.scan_bytes(f"solution.tar::{m.name} (name)", m.name.encode(), deny)
            if m.issym() or m.islnk():
                problems.append(f"solution.tar::{m.name} is a link (freeze.py stores symlinks as files)")
            if not m.isfile():
                continue
            low = m.name.lower()
            if low.endswith((".png", ".jpg", ".jpeg", ".bmp", ".jp2")):
                problems.append(f"solution.tar::{m.name} looks like a UAV / map image file")
            if low.endswith(SKIP_CONTENT) or m.size > MAX_READ:
                continue
            hits += scan_blob(f"solution.tar::{m.name}", t.extractfile(m).read(), deny)
    return hits, problems, n


def scan_image_tar(path: Path, deny, deep: bool) -> tuple[list[str], dict]:
    """A `docker save` tar: manifest.json, index.json, repositories and every small JSON blob (the image config: history with the build instructions, labels, env, user,
    repo tags) are scanned in full; with deep, the file names inside every layer as well."""
    hits, info = [], {"json": 0, "layers": 0, "tags": []}
    with tarfile.open(path) as t:
        for m in t:
            hits += B.scan_bytes(f"{path.name}::{m.name} (name)", m.name.encode(), deny)
            if not m.isfile():
                continue
            small = m.size <= (4 << 20) and (m.name.endswith(".json") or m.name in ("repositories",) or "blobs/sha256/" in m.name)
            data = t.extractfile(m).read() if small else None
            if data is not None and data[:1] in (b"{", b"["):                 # the image config, manifests, index: history, labels, env, user, tags
                info["json"] += 1
                hits += B.scan_bytes(f"{path.name}::{m.name}", CI.strip_allowed(data.decode("utf-8", "replace"))[0].encode(), deny)
                if m.name == "manifest.json":
                    info["tags"] = [tag for entry in json.loads(data) for tag in (entry.get("RepoTags") or [])]
            elif deep and (m.name.endswith("layer.tar") or "blobs/sha256/" in m.name):
                info["layers"] += 1
                try:
                    src = io.BytesIO(data) if data is not None else t.extractfile(m)
                    with tarfile.open(fileobj=src, mode="r|*") as layer:
                        for lm in layer:
                            hits += B.scan_bytes(f"{path.name}::{m.name[-12:]}::{lm.name} (name)", lm.name.encode(), deny)
                except tarfile.TarError:
                    pass                                                   # not a layer (a big blob of another kind)
    return hits, info


def pdf_text_and_meta(path: Path) -> tuple[str, str, int | None]:
    """(text, metadata, pages) with poppler's pdftotext / pdfinfo; ('', '', None) when they are missing."""
    try:
        txt = subprocess.run(["pdftotext", "-layout", str(path), "-"], capture_output=True, text=True, check=True).stdout
        meta = subprocess.run(["pdfinfo", str(path)], capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return "", "", None
    m = re.search(r"^Pages:\s+(\d+)", meta, re.M)
    return txt, meta, int(m.group(1)) if m else None


# ---- the check ---------------------------------------------------------------------------------------------------------

def check(stage: Path, team: str, freeze_value: str | None, deep: bool, freeze_check: bool = True, deny=None) -> tuple[list[str], list[str], dict]:
    """(report lines, problems, facts)."""
    rep, bad, facts = [], [], {}
    deny = deny or B.load_denylist()

    def need(ok: bool, what: str) -> bool:
        rep.append(("ok   " if ok else "FAIL ") + what)
        if not ok:
            bad.append(what)
        return ok

    def note(what: str) -> None:
        rep.append("info " + what)

    if not re.fullmatch(r"[A-Za-z0-9_-]+", team or ""):
        need(False, f"team code {team!r} is a plain code (letters, digits, - _), not a name")
        return rep, bad, facts
    files = {p.relative_to(stage).as_posix(): p for p in sorted(stage.rglob("*")) if p.is_file()}
    found = {}
    for key, alts in required(team).items():
        hit = [a for a in alts if a in files]
        both_ok = key == "failure"                                    # the PDF (what the generator writes) and its .md may both be present: the PDF is the one that is read
        need(len(hit) == 1 or (both_ok and len(hit) >= 1), f"{' or '.join(alts)} is present" + (f" (found {hit})" if len(hit) > 1 and not both_ok else ""))
        if hit:
            found[key] = files[hit[0]]
    if "evidence/failure_analysis.md" in files:
        found["failure_md"] = files["evidence/failure_analysis.md"]
    if "failure" in found and found["failure"].suffix == ".pdf":
        txt, meta, pages = pdf_text_and_meta(found["failure"])
        if pages is not None:
            hits = B.scan_bytes("failure_analysis.pdf text", txt.encode(), deny) + B.scan_bytes("failure_analysis.pdf metadata", meta.encode(), deny)
            need(not hits, "failure_analysis.pdf text and metadata pass the deny-list" + ("".join("\n       " + h for h in hits)))
    allowed = {a for alts in required(team).values() for a in alts} | set(OPTIONAL)
    for extra in sorted(set(files) - allowed):
        need(False, f"{extra} is not part of the required structure (remove it, or ask whether it may go in)")
    for f in files:
        if f.lower().endswith(DATA_SUFFIXES):
            need(False, f"{f}: a map or UAV image file; the supplied data must not be in the ZIP")
    # evidence forms
    if "results" in found:
        with open(found["results"], newline="", encoding="utf-8") as fh:
            rows = list(csv.reader(fh))
        need(rows[:1] == [RESULT_HEADER] and len(rows) > 1, f"results.csv header {RESULT_HEADER} and {max(len(rows) - 1, 0)} rows")
        facts["rows"] = len(rows) - 1
        names = [r[0] for r in rows[1:]]
        need(len(names) == len(set(names)), "results.csv: one row per image")
    if "profile" in found:
        with open(found["profile"], newline="", encoding="utf-8") as fh:
            head = next(csv.reader(fh), [])
        need(head[:3] == ["filename", "status", "seconds"] and all(c in head for c in PROFILE_COLS), f"runtime_profile.csv columns {head}")
    for key, keys in (("score", ("overall", "by_altitude", "accuracy")), ("summary", ())):
        if key in found:
            try:
                d = json.loads(found[key].read_text())
                need(all(k in d for k in keys), f"{found[key].name} is JSON" + (f" with {list(keys)}" if keys else ""))
                if key == "summary":
                    facts["summary"] = d
            except ValueError as e:
                need(False, f"{found[key].name} is valid JSON ({e})")
    if "dockerfile" in found:
        text = found["dockerfile"].read_text()
        need(BASE_TAG in text and re.search(r"^FROM\s", text, re.M) is not None, f"Dockerfile is FROM {BASE_TAG} (ARG default or FROM line)")
        if re.search(r"^\s*COPY\s+[^\n]*requirements\.txt", text, re.M):
            need("container/requirements.txt" in files, "Dockerfile copies requirements.txt and container/requirements.txt is present")
    if "repro" in found:
        text = found["repro"].read_text()
        need("evaluate.py" in text and "--submission" in text, "reproduce.* runs harness/evaluate.py --submission")
        need(re.search(r"seed", text, re.I) is not None, "reproduce.* sets / names the seeds")
        if found["repro"].suffix == ".sh":
            need(os.access(found["repro"], os.X_OK), "reproduce.sh is executable (chmod +x)")
    if "declarations" in found:
        need(found["declarations"].stat().st_size > 200, "DECLARATIONS.md is not empty")
    # the note
    if "report" in found:
        txt, meta, pages = pdf_text_and_meta(found["report"])
        if pages is None:
            note("pdftotext / pdfinfo missing: the note's text and metadata were NOT scanned (apt install poppler-utils)")
        else:
            facts["pages"] = pages
            need(pages <= 14, f"design note has {pages} pages (10 of main content; title page, contents and code appendices do not count: check by hand)")
            hits = B.scan_bytes("report text", txt.encode(), deny) + B.scan_bytes("report PDF metadata (author, producer, title)", meta.encode(), deny)
            need(not hits, "design note text and PDF metadata pass the deny-list" + ("".join("\n       " + h for h in hits)))
            need("Orin" in txt, "design note names the device of the runtime profile (a run that was not on an Orin NX 16 GB at 15 W must say so in Edge Feasibility)")
    # text files
    for key in ("results", "score", "profile", "summary", "ablation", "failure", "repro", "dockerfile", "declarations", "failure_md"):
        p = found.get(key)
        if p is None or p.suffix == ".pdf":
            continue
        hits = B.scan_bytes(p.name, p.read_bytes(), deny)
        need(not hits, f"{p.relative_to(stage).as_posix()} passes the deny-list" + ("".join("\n       " + h for h in hits)))
    if (stage / "container" / "requirements.txt").is_file():
        hits = B.scan_bytes("requirements.txt", (stage / "container" / "requirements.txt").read_bytes(), deny)
        need(not hits, "container/requirements.txt passes the deny-list" + ("".join("\n       " + h for h in hits)))
    # frozen
    if "freeze" in found:
        try:
            fj = json.loads(found["freeze"].read_text())
        except ValueError as e:
            need(False, f"freeze.json is valid JSON ({e})")
            fj = {}
        need(fj.get("team") == team, f"freeze.json names the team {fj.get('team')!r} = {team!r}")
        has_pre_tar = "frozen/preprocess_image.tar" in files
        need(has_pre_tar == bool(fj.get("preprocess_image_digest")), f"preprocess_image.tar present = {has_pre_tar} agrees with freeze.json ({'preprocess_image_digest' in fj})")
        hits = B.scan_bytes("freeze.json", found["freeze"].read_bytes(), deny)
        need(not hits, "freeze.json passes the deny-list (declared datasets, hardware text)" + ("".join("\n       " + h for h in hits)))
        facts["freeze_json_sha256"] = sha256_file(found["freeze"])
        need(freeze_value is None or freeze_value.strip().lower() == facts["freeze_json_sha256"], f"freeze value {facts['freeze_json_sha256']}" + (" equals the submitted one" if freeze_value else " (give --freeze-value to compare with the submitted one)"))
        if freeze_check and FREEZE_PY.is_file():
            p = subprocess.run([sys.executable, str(FREEZE_PY), str(stage), "--check"] + ([freeze_value] if freeze_value else []), capture_output=True, text=True)
            need(p.returncode == 0 and "FREEZE OK" in p.stdout, "team_kit/tools/freeze.py --check: " + (p.stdout.strip().splitlines() or ["(no output)"])[-1] + (f" {p.stderr.strip()[-200:]}" if p.returncode else ""))
        elif freeze_check:
            need(False, f"{FREEZE_PY} not found (the kit is git-ignored here; run freeze.py --check yourself)")
    if "solution" in found:
        hits, problems, n = scan_solution_tar(found["solution"], deny)
        need(not hits, f"solution.tar ({n} members) passes the deny-list: names and contents" + ("".join("\n       " + h for h in hits[:12])))
        for pr in problems:
            need(False, pr)
    for key in ("image",):
        for p in [found.get(key)] + ([stage / "frozen" / "preprocess_image.tar"] if (stage / "frozen" / "preprocess_image.tar").is_file() else []):
            if p is None:
                continue
            hits, info = scan_image_tar(p, deny, deep)
            need(not hits, f"{p.name} passes the deny-list: {info['json']} json blobs (config, history, labels, env, tags {info['tags']})" + (f", {info['layers']} layer name lists" if deep else " (layer file names only with --deep)")
                 + ("".join("\n       " + h for h in hits[:12])))
    sizes = {p.relative_to(stage).as_posix(): p.stat().st_size for p in stage.rglob("*") if p.is_file()}
    facts["bytes"] = sum(sizes.values())
    note("sizes: " + ", ".join(f"{k} {v / 1e6:.1f} MB" for k, v in sizes.items() if v > 5e6) + f"; total {facts['bytes'] / 2**30:.2f} GiB")
    return rep, bad, facts


# ---- collect and zip ---------------------------------------------------------------------------------------------------

def link_or_copy(src: Path, dst: Path) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
        return "hard link"
    except OSError:
        shutil.copy2(src, dst)
        return "copy"


def collect(stage: Path, run: Path, frozen: Path, image_dir: Path) -> list[str]:
    out = []
    for name in EVIDENCE_FROM_RUN:
        src, dst = run / name, stage / "evidence" / name
        if not src.is_file():
            raise SystemExit(f"{src} not found: run harness/evaluate.py --submission first")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        if sha256_file(src) != sha256_file(dst):
            raise SystemExit(f"{dst} differs from {src} after the copy")
        out.append(f"evidence/{name}: copied unchanged (sha256 {sha256_file(dst)[:12]})")
    for name in ("solution.tar", "image.tar", "freeze.json", "preprocess_image.tar"):
        src = frozen / name
        if src.is_file():
            out.append(f"frozen/{name}: {link_or_copy(src, stage / 'frozen' / name)}")
    for name in ("Dockerfile", "requirements.txt"):
        src = image_dir / name
        if src.is_file():
            (stage / "container").mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, stage / "container" / name)
            out.append(f"container/{name}: copied from {image_dir}")
    return out


def make_zip(stage: Path, team: str, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{team}_midterm_submission.zip"
    tmp = target.with_suffix(".zip.part")
    tmp.unlink(missing_ok=True)
    names = []
    with zipfile.ZipFile(tmp, "w", allowZip64=True) as z:
        for p in sorted(stage.rglob("*")):
            if p.is_file():
                rel = p.relative_to(stage).as_posix()
                comp = zipfile.ZIP_STORED if p.suffix == ".tar" else zipfile.ZIP_DEFLATED
                z.write(p, rel, compress_type=comp)
                names.append(rel)
    with zipfile.ZipFile(tmp) as z:                                    # read back: names, sizes, and the CRC of everything except the big tars
        listed = {i.filename: i.file_size for i in z.infolist()}
        if sorted(listed) != sorted(names):
            raise SystemExit("zip read-back: the names differ from the staged files")
        for i in z.infolist():
            if i.file_size != (stage / i.filename).stat().st_size:
                raise SystemExit(f"zip read-back: size of {i.filename} differs")
            if i.file_size < (256 << 20):
                z.read(i)                                              # raises BadZipFile on a CRC error
    tmp.replace(target)
    return target


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("collect", "check", "zip"))
    ap.add_argument("stage")
    ap.add_argument("--team", required=True)
    ap.add_argument("--run", help="collect: the harness output folder of `evaluate.py --submission`")
    ap.add_argument("--frozen", help="collect: the frozen/ folder written by freeze.py")
    ap.add_argument("--image-dir", default=str(ROOT / "submission" / "image"))
    ap.add_argument("--freeze-value")
    ap.add_argument("--deep", action="store_true")
    ap.add_argument("--no-freeze-check", action="store_true")
    ap.add_argument("--out", help="zip: the folder that gets the ZIP")
    a = ap.parse_args(argv)
    stage = Path(a.stage)
    if a.cmd == "collect":
        if not (a.run and a.frozen):
            ap.error("collect needs --run and --frozen")
        stage.mkdir(parents=True, exist_ok=True)
        print("\n".join(collect(stage, Path(a.run), Path(a.frozen), Path(a.image_dir))))
        return 0
    deny = B.load_denylist()
    local = B.LOCAL_DENYLIST.is_file()
    print(f"deny-list: {len(deny)} terms ({'shared + local personal list' if local else 'SHARED ONLY: scripts/submission_denylist.local.txt is missing, personal names are NOT checked'})")
    rep, bad, facts = check(stage, a.team, a.freeze_value, a.deep, not a.no_freeze_check, deny)
    print("\n".join(rep))
    if not local:
        bad.append("local deny-list missing")
    print("ALL CHECKS PASSED" if not bad else f"{len(bad)} CHECK(S) FAILED")
    if bad or a.cmd == "check":
        return 1 if bad else 0
    if not a.out:
        ap.error("zip needs --out")
    z = make_zip(stage, a.team, Path(a.out))
    print(f"wrote {z} ({z.stat().st_size / 2**30:.2f} GiB); freeze value {facts.get('freeze_json_sha256')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
