"""Anonymity check of a docker IMAGE (mid-term guidelines section 3: labels, build paths and user names are part of the image).

    python3 scripts/check_image_anonymity.py IMAGE [IMAGE ...] [--denylist FILE] [--show]

For every image it takes
  * `docker history --no-trunc IMAGE`   one line per layer: the full build instruction (COPY paths, RUN lines, ARG / ENV values, build paths)
  * `docker image inspect IMAGE`        repo tags, labels, env, user, working directory, entrypoint, author, comment, parent, graph driver paths
and scans both texts with the submission deny-list (scripts/submission_denylist.txt, plus the git-ignored scripts/submission_denylist.local.txt when present: the
personal names and the user name of the machine that built the image belong there; the shared list has `/home/` for build paths). The same scanner as
scripts/build_submission.py. Exit 1 when anything hits or the docker call fails; every hit is printed with the history line or inspect field it is in.
Text that is in the organisers' own base image or in NVIDIA's CUDA layers underneath it is not yours to change and is not a revelation: ALLOWED below
(the base's label "Inter IIT UAV geo-localisation base image", the x86 twin's "Inter IIT base image", NVIDIA's maintainer address). Those exact phrases are
removed before the scan and counted in the output; anything else, also "Inter IIT" somewhere new, is a hit.

The image is not run and not modified. `--show` also prints the fields the organisers will look at (tags, labels, env names, user, workdir, entrypoint).
Needs only the docker CLI (works on the Jetson and on the laptop). Whatever tag you give it is scanned too: use a neutral one (uavloc:serve).
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_submission as B                                   # noqa: E402  (load_denylist, scan_bytes)


ALLOWED = ("Inter IIT UAV geo-localisation base image",                 # org.opencontainers.image.description of team_kit/base/Dockerfile.jp6-base
           "development twin of the Inter IIT base image",              # ... of team_kit/base/Dockerfile.x86-twin
           "NVIDIA CORPORATION <cudatools@nvidia.com>")                  # `LABEL maintainer` of every nvidia/cuda layer under the base


def strip_allowed(text: str) -> tuple[str, int]:
    n = 0
    for phrase in ALLOWED:
        n += text.count(phrase)
        text = text.replace(phrase, "[base]")
    return text, n


def docker(args, run=subprocess.run) -> str:
    p = run(["docker", *args], capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(f"docker {' '.join(args)} failed ({p.returncode}): {p.stderr.strip()[:300]}")
    return p.stdout


def history_lines(image: str, run=subprocess.run) -> list[str]:
    """One text per layer (newest first, as docker prints): CreatedBy, comment and tags of the layer."""
    out = []
    for ln in docker(["history", "--no-trunc", "--format", "{{json .}}", image], run).splitlines():
        if ln.strip():
            d = json.loads(ln)
            out.append(" | ".join(f"{k}={d.get(k, '')}" for k in ("CreatedBy", "Comment", "CreatedAt", "Tag")))
    return out


def inspect_fields(image: str, run=subprocess.run) -> dict:
    return json.loads(docker(["image", "inspect", image], run))[0]


def check_image(image: str, deny, run=subprocess.run) -> tuple[list[str], dict]:
    """(hits, fields). A hit names where it is: 'history[3]' (0 = newest layer) or 'inspect.Config.Env' ..."""
    allowed = 0

    def scan(label: str, text: str) -> list[str]:
        nonlocal allowed
        text, n = strip_allowed(text)
        allowed += n
        return B.scan_bytes(label, text.encode(), deny)
    hits = scan(f"{image} (the tag itself)", image)
    hist = history_lines(image, run)
    for i, ln in enumerate(hist):
        hits += scan(f"history[{i}] of {image}", ln)
    info = inspect_fields(image, run)
    hits += scan(f"inspect of {image}", json.dumps(info, indent=1, sort_keys=True))
    for top in info:                                           # name the field when the whole-document hit is not enough
        hits += scan(f"inspect.{top}", json.dumps(info[top], sort_keys=True))
    cfg = info.get("Config") or {}
    fields = {"RepoTags": info.get("RepoTags"), "Author": info.get("Author"), "Comment": info.get("Comment"), "Architecture": info.get("Architecture"),
              "Labels": cfg.get("Labels"), "Env (names)": sorted(e.split("=", 1)[0] for e in cfg.get("Env") or []), "User": cfg.get("User"),
              "WorkingDir": cfg.get("WorkingDir"), "Entrypoint": cfg.get("Entrypoint"), "Cmd": cfg.get("Cmd"), "layers": len(hist),
              "allowed base phrases seen (history + inspect, with repeats)": allowed}
    return hits, fields


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+")
    ap.add_argument("--denylist", help="shared list (default: scripts/submission_denylist.txt)")
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args(argv)
    deny = B.load_denylist(Path(a.denylist)) if a.denylist else B.load_denylist()
    local = B.LOCAL_DENYLIST.is_file() and not a.denylist
    print(f"deny-list: {len(deny)} terms ({'shared + local personal list' if local else 'SHARED LIST ONLY: scripts/submission_denylist.local.txt is missing, personal names and user names are NOT checked'})")
    bad = 0
    for image in a.images:
        try:
            hits, fields = check_image(image, deny)
        except (RuntimeError, ValueError, KeyError, IndexError) as e:
            print(f"{image}: CHECK FAILED: {e}")
            bad += 1
            continue
        if a.show:
            for k, v in fields.items():
                print(f"  {k}: {v}")
        for h in dict.fromkeys(hits):
            print("  HIT " + h)
        print(f"{image}: {'ANONYMOUS (0 hits)' if not hits else str(len(set(hits))) + ' hit(s): rebuild with a neutral tag / --build-arg-free Dockerfile, no host paths (BUILDX_NO_DEFAULT_ATTESTATIONS=1)'}")
        bad += bool(hits)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
