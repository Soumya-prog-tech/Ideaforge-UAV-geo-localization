#!/usr/bin/env bash
# reproduce.sh - reproduce the evidence in evidence/ from the frozen files.
#
# What it does
#   1. Checks frozen/ against its freeze value          (tools/freeze.py --check)
#   2. Runs the frozen solution on the development set  (harness/evaluate.py --submission)
#      The harness loads frozen/image.tar, mounts code/ models/ preprocess/ from
#      frozen/solution.tar read-only and runs code/run, one image at a time.
#   3. Prints the versions of the Python packages our team image adds to the
#      published base image (uav-geoloc-base:jp6-arm64), computed from the images.
#
# Usage (on the Jetson, from anywhere):
#   KIT=/path/to/organiser/kit  MAP=/path/to/map  DATASET=/path/to/dev/dataset \
#     bash evidence/reproduce.sh
#
#   KIT      folder with harness/evaluate.py and tools/freeze.py   (required)
#   MAP      the released map folder                               (required)
#   DATASET  the development set: images/ + metadata.csv           (required)
#   SUB      folder that contains frozen/  (default: the parent of evidence/)
#   OUT      output folder                 (default: ./reproduce_run)
#   FREEZE_VALUE  default: sha256 of frozen/freeze.json
#   ANY_POWER_MODE=1  pass --any-power-mode (our evidence was measured on an
#                     Orin Nano 8 GB in nvpmodel mode 3, NX16GB_15W_SIM; on an
#                     Orin NX 16 GB in mode 2 (15 W) leave it unset)
#
# Seeds and determinism (set inside the frozen code, nothing to pass here):
#   code/geoloc/serve/determinism.py sets SEED = 0 and, before every image,
#   reseeds Python random, NumPy, OpenCV and torch (CPU and CUDA); it sets
#   PYTHONHASHSEED=0, CUBLAS_WORKSPACE_CONFIG=:4096:8, OMP_NUM_THREADS=4,
#   cudnn.benchmark=False, cudnn.deterministic=True and
#   torch.use_deterministic_algorithms(True, warn_only=True).
#   PYTHONHASHSEED is also exported below for the host-side tools.
set -euo pipefail
export PYTHONHASHSEED=0

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SUB="${SUB:-$(dirname "$HERE")}"
OUT="${OUT:-$PWD/reproduce_run}"
: "${KIT:?set KIT to the organiser kit folder (harness/, tools/)}"
: "${MAP:?set MAP to the map folder}"
: "${DATASET:?set DATASET to the development set folder (images/, metadata.csv)}"

FROZEN="$SUB/frozen"
for f in solution.tar image.tar freeze.json; do
  [[ -f "$FROZEN/$f" ]] || { echo "missing $FROZEN/$f" >&2; exit 1; }
done
[[ -f "$KIT/harness/evaluate.py" && -f "$KIT/tools/freeze.py" ]] || { echo "KIT has no harness/evaluate.py or tools/freeze.py" >&2; exit 1; }
[[ -f "$DATASET/metadata.csv" && -d "$DATASET/images" ]] || { echo "DATASET needs images/ and metadata.csv" >&2; exit 1; }

FREEZE_VALUE="${FREEZE_VALUE:-$(sha256sum "$FROZEN/freeze.json" | cut -d' ' -f1)}"

echo "== host"
uname -m
command -v nvpmodel >/dev/null && nvpmodel -q 2>/dev/null | tail -n 2 || echo "nvpmodel not available"
cat /etc/nv_tegra_release 2>/dev/null || true
docker --version
python3 --version

echo "== 1. check frozen/ against freeze value $FREEZE_VALUE"
python3 "$KIT/tools/freeze.py" "$SUB" --check "$FREEZE_VALUE"

echo "== 2. evaluate the frozen solution on the development set"
EXTRA=()
[[ "${ANY_POWER_MODE:-0}" == "1" ]] && EXTRA+=(--any-power-mode)
python3 "$KIT/harness/evaluate.py" --submission "$SUB" --freeze-value "$FREEZE_VALUE" \
  --map "$MAP" --dataset "$DATASET" --out "$OUT" "${EXTRA[@]}"

echo "== 3. Python packages the team image adds to the base image"
TEAM_IMAGE="$(docker load -i "$FROZEN/image.tar" | sed -n 's/^Loaded image: //p' | head -n1)"
BASE_IMAGE="uav-geoloc-base:jp6-arm64"
freeze_pkgs() { docker run --rm --entrypoint python3 "$1" -m pip list --format=freeze 2>/dev/null | LC_ALL=C sort; }
comm -13 <(freeze_pkgs "$BASE_IMAGE") <(freeze_pkgs "$TEAM_IMAGE") | tee "$OUT/added_packages.txt"
echo "(also listed with pins in container/requirements.txt)"

echo "== done: $OUT has results.csv, score.json, runtime_profile.csv, summary.json"
echo "Compare with evidence/: score.json and results.csv should match up to timing-dependent budget cut-offs."
