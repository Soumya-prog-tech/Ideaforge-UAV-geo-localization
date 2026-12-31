"""Write submission/MANIFEST.md: what the committed part of submission/ was built from, and the parts that are NOT in git (size, sha256, how produced).

    python scripts/make_submission_manifest.py --models PATH/models [--preprocess pan=PATH/preprocess old=PATH/preprocess ...] [--submission submission]

The committed part: submission/code (built by scripts/build_submission.py from the git commit named in the manifest) and submission/image
(Dockerfile, requirements.txt, .dockerignore). The manifest names the commit, gives the sha256 of every committed file group and the resolved serve
config (submission/code/config.yaml, the file code/run serve reads), and lists every file of the given models/ and preprocess/ folders that git does
NOT hold: path (relative, with the label of the folder), size, sha256, and how it is produced. The DINOv2 repository code under models/torch/hub/
is listed as one group (file count, bytes, one hash over the sorted per-file hashes); every file's hash is in models_manifest.json, which
scripts/build_models.py writes and this script copies next to the manifest. No absolute paths, user names or map file names are written.
Read-only on the folders it hashes.
"""

import argparse
import hashlib
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# models/ path (regex) -> how it is produced
MODELS_HOW = [
    (r"^dinov2_blocks\.onnx$", "scripts/build_models.py: ONNX export of the DINOv2 ViT-S/14+reg blocks (geoloc.accel.trt_dinov2.export_onnx) from the encoder weights below"),
    (r"^torch/hub/checkpoints/dinov2_vits14_reg4_pretrain\.pth$", "external weights: Meta's DINOv2 ViT-S/14 with registers, from the torch hub cache (Apache-2.0); copied by build_models.py"),
    (r"^xoftr\.ckpt$", "external weights: the fine-tuned XoFTR matcher (F4), not in git (licence of the fine-tune unsettled; fetched with scripts/download_weights.py); copied by build_models.py"),
    (r"^xoftr_(backbone|coarse|fine)\.onnx$", "scripts/build_models.py: ONNX export of one static part of XoFTR (geoloc.accel.trt_xoftr.export_all_onnx) from xoftr.ckpt (same licence question)"),
    (r"^query_transform/all\.npz$", "fitted query transform Tungsten (nce_place_384, all areas): scripts/t1_w384.py fit --all-areas; copied by build_models.py"),
    (r"^gate\.joblib$", "confidence gate: scripts/fit_serve_gate.py (this build: a TEST-ONLY gate, see TEST_ONLY_GATE.txt; the shipped gate is fitted on Thermal-UAV with the image's scikit-learn)"),
    (r"^gate\.json$", "metadata of the gate (scripts/fit_serve_gate.py)"),
    (r"^TEST_ONLY_GATE\.txt$", "marker written by scripts/build_models.py when the gate has purpose smoke_only: the gate in this folder must not be shipped"),
    (r"^models_manifest\.json$", "scripts/build_models.py: sha256 and size of every file of models/ (a copy is committed as submission/models_manifest.json)"),
    (r"^trt_timing(_xoftr)?\.cache$", "TensorRT timing cache made on the target device (scripts/trt_determinism.py / docs/RUN_NANO.md); not reproducible elsewhere"),
]
HUB_CODE = "torch/hub/facebookresearch_dinov2_main/"
PRE_HOW = [
    (r"^features/l\d+m_features\.npy$", "code/preprocess (geoloc.preprocess.run): DINOv2 feature grid of the map, PCA 128, one array per level"),
    (r"^features/l\d+m_valid(_frac)?\.npy$", "code/preprocess: validity mask / fraction of valid map pixels per feature cell"),
    (r"^features/manifest\.json$", "code/preprocess: index of the feature store"),
    (r"^features\.stats/.*\.npz$", "code/preprocess: per-level feature statistics (used for the query statistics)"),
    (r"^map/map_gray\.tif$", "code/preprocess: the organiser map reduced to one grey band at the working resolution"),
    (r"^map/manifest\.json$", "code/preprocess: description of the grey map"),
    (r"^manifest\.json$", "code/preprocess: inputs (map bounds, scene list, config hash, weights hash) of this preprocess run"),
    (r"^preprocess\.log$", "code/preprocess: log of the run"),
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(16 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def how(rel: str, table) -> str:
    return next((txt for pat, txt in table if re.match(pat, rel)), "NOT KNOWN to this script: add a rule")


def files(root: Path):
    return sorted((p for p in root.rglob("*") if p.is_file()), key=lambda p: p.relative_to(root).as_posix())


def group_hash(items) -> str:
    return hashlib.sha256("".join(f"{rel} {h}\n" for rel, h in items).encode()).hexdigest()


def human(n: int) -> str:
    x = float(n)
    for unit in ("B", "kB", "MB", "GB"):
        if x < 1000 or unit == "GB":
            return f"{x:.0f} B" if unit == "B" else f"{x:.1f} {unit}"
        x /= 1000


def table(rows) -> str:
    out = ["| path | size | sha256 | how it is produced |", "|---|---:|---|---|"]
    out += [f"| `{p}` | {human(s)} ({s} B) | `{h}` | {w} |" for p, s, h, w in rows]
    return "\n".join(out)


def committed_group(d: Path):
    items = [(p.relative_to(d).as_posix(), sha256(p)) for p in files(d)]
    return len(items), sum(p.stat().st_size for p in files(d)), group_hash(items), items


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--submission", default="submission")
    ap.add_argument("--models", required=True, help="the models/ folder to describe (not committed)")
    ap.add_argument("--models-label", default="test-only build")
    ap.add_argument("--preprocess", nargs="*", default=[], metavar="LABEL=PATH", help="preprocess/ folders to describe (not committed)")
    ap.add_argument("--git-hash", help="commit the code was built from (default: HEAD)")
    a = ap.parse_args(argv)
    sub = Path(a.submission)
    head = a.git_hash or subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    cfg = sub / "code" / "config.yaml"
    parts = ["# Submission manifest", "",
             f"`submission/code` and `submission/image` were built from git commit `{head}` with `scripts/build_submission.py build`; "
             "everything below the committed part is NOT in git (see `submission/README.md`).", "", "## Committed", ""]
    rows = []
    for name in ("code", "image"):
        n, size, gh, _ = committed_group(sub / name)
        rows.append(f"| `submission/{name}/` | {n} | {size} B | `{gh}` |")
    parts += ["| folder | files | bytes | sha256 over the sorted `path sha256` lines |", "|---|---:|---:|---|"] + rows
    parts += ["", f"`code/config.yaml` (the resolved serve config, `configs/serve/r3.yaml`), sha256 `{sha256(cfg)}`:", "", "```yaml", cfg.read_text().rstrip(), "```", ""]

    mdir = Path(a.models)
    mrows, hub = [], []
    for p in files(mdir):
        rel = p.relative_to(mdir).as_posix()
        if rel.startswith(HUB_CODE):
            hub.append((rel[len(HUB_CODE):], sha256(p)))
        else:
            mrows.append((f"models/{rel}", p.stat().st_size, sha256(p), how(rel, MODELS_HOW)))
    hub_bytes = sum((mdir / (HUB_CODE + rel)).stat().st_size for rel, _ in hub)
    mrows.append((f"models/{HUB_CODE}", hub_bytes, group_hash(hub),
                  f"{len(hub)} files (group hash = sha256 over the sorted `path sha256` lines): the DINOv2 repository code (Apache-2.0) copied from the torch hub cache by "
                  "build_models.py (no notebooks, no git data); every file's hash is in models_manifest.json"))
    parts += [f"## models/ ({a.models_label}; not committed)", "", table(mrows), ""]
    if (mdir / "TEST_ONLY_GATE.txt").exists():
        parts += ["**This models/ folder carries a TEST-ONLY gate**: it was built to run the serve path on the laptop; the shipped gate (fitted on Thermal-UAV with the image's "
                  "scikit-learn 1.7.2) is built later and `build_models.py` refuses a gate that fails `gate_problems()`. No TensorRT engine or timing cache is part of models/: the "
                  "engines are built at start-up from the ONNX files.", ""]
    for spec in a.preprocess:
        label, _, path = spec.partition("=")
        pdir = Path(path)
        prow = [(f"preprocess[{label}]/{p.relative_to(pdir).as_posix()}", p.stat().st_size, sha256(p), how(p.relative_to(pdir).as_posix(), PRE_HOW)) for p in files(pdir)]
        parts += [f"## preprocess/ `{label}` (a development build of `code/preprocess`; not committed)", "", table(prow), ""]
    if a.preprocess:
        parts += ["The development preprocess folders were made on the maps of the development sets, to run the serve path on dev frames; the preprocess of the "
                  "competition is made from the organisers' map by `code/preprocess` inside the time budget. Nothing derived from a map is committed.", ""]
    Path(sub / "MANIFEST.md").write_text("\n".join(parts))
    src = mdir / "models_manifest.json"
    if src.exists():
        shutil.copyfile(src, sub / "models_manifest.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
