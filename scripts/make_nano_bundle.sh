#!/usr/bin/env bash
# Assemble the Orin Nano test bundle (docs/RUN_NANO.md) in ~/nano_bundle (override: BUNDLE=dir). Idempotent: run it again when a piece is ready
# (the pan preprocess output is optional). Copies only; reads nothing from the held-out split; no credentials, no .git.
#   bash scripts/make_nano_bundle.sh
set -euo pipefail
cd "$(dirname "$0")/.."
REPO=$PWD
SRC=${SRC_REPO:-$REPO}                       # where data/, team_kit/ and the built submission/ live (the main checkout)
B=${BUNDLE:-$HOME/nano_bundle}
BASE_TAR=${BASE_TAR:-$HOME/Downloads/uav-geoloc-base_jp6-arm64-001.tar.gz}
MODELS=${MODELS_DIR:-$REPO/submission/models_testonly}      # TEST-ONLY gate (build_models.py --smoke); the shipped gate waits for the final serve settings
OLD=${PRE_OLD:-$REPO/submission/runs/old/preprocess}
PAN=${PRE_PAN:-$REPO/submission/runs/pan/preprocess}
OLDMAP=${OLD_MAP:-$SRC/data/processed/ideaforge/sat_rgb8.tif}
KIT=$SRC/team_kit
mkdir -p "$B"/{kit,base,team,data}

# kit: files needed on the device (not base_image_oci, not the examples)
for d in harness tools interface base starter docs; do rm -rf "$B/kit/$d"; cp -r "$KIT/$d" "$B/kit/$d"; done
cp "$KIT/README.md" "$B/kit/" 
# base image tar, checked against published.json
want=$(python3 -c "import json;print(json.load(open('$KIT/base/published.json'))['file_sha256'])")
if [ -f "$BASE_TAR" ]; then
  have=$(sha256sum "$BASE_TAR" | cut -d' ' -f1)
  [ "$have" = "$want" ] || { echo "BASE TAR SHA256 MISMATCH: $have != $want"; exit 1; }
  [ -f "$B/base/$(basename "$BASE_TAR")" ] || cp "$BASE_TAR" "$B/base/"
else
  echo "no base tar at $BASE_TAR (only the extracted OCI layout is in team_kit/base_image_oci): set BASE_TAR=, or ask the organisers' Drive for uav-geoloc-base_jp6-arm64.tar.gz"
fi
# team image context + code + models + preprocess
for f in Dockerfile requirements.txt .dockerignore gpu_check.py; do cp "$REPO/submission/image/$f" "$B/team/$f"; done
rm -rf "$B/team/code" "$B/team/models"; cp -r "$REPO/submission/code" "$B/team/code"; cp -rL "$MODELS" "$B/team/models"; [ -f "$B/team/models/TEST_ONLY_GATE.txt" ] || { echo "models has no TEST_ONLY_GATE.txt: refusing, this bundle is for a test-only gate"; exit 1; }
# the two matcher variants of the Nano comparison (docs/RUN_NANO.md section 9): team/code = fp32 (the shipped default, verify.engine trt_fp32), team/code_fp16 = the same code with verify.engine=trt
PY=python3; [ -x "$REPO/.venv/bin/python" ] && PY="$REPO/.venv/bin/python"
"$PY" scripts/make_variant_root.py --root "$REPO/submission" --code-only "$B/team/code_fp16" --set verify.engine=trt
"$PY" - "$B/team/code/config.yaml" "$B/team/code_fp16/config.yaml" <<'PYEOF'
import sys, yaml
a, b = (yaml.safe_load(open(p)) for p in sys.argv[1:3])
def flat(d, pre=""):
    for k, v in d.items():
        yield from flat(v, pre + k + ".") if isinstance(v, dict) else [(pre + k, v)]
fa, fb = dict(flat(a)), dict(flat(b))
diff = {k: (fa.get(k), fb.get(k)) for k in sorted(set(fa) | set(fb)) if fa.get(k) != fb.get(k)}
assert diff == {"verify.engine": ("trt_fp32", "trt")}, f"code_fp16 must differ from code only in verify.engine: {diff}"
print("team/code_fp16 differs from team/code only in verify.engine:", diff)
PYEOF
rm -rf "$B/team/preprocess_old"; cp -rL "$OLD" "$B/team/preprocess_old"
if [ -f "$PAN/manifest.json" ]; then rm -rf "$B/team/preprocess_pan"; cp -rL "$PAN" "$B/team/preprocess_pan"; else echo "no pan preprocess yet ($PAN): bundle built without it"; fi
# data: the 377 dev frames, the old map, the pan stand-in
rm -rf "$B/data/dataset"; mkdir -p "$B/data/dataset"; cp -rL "$SRC/submission/devset/"* "$B/data/dataset/"
mkdir -p "$B/data/map_old" "$B/data/map_pan"; cp -L "$OLDMAP" "$B/data/map_old/sat_rgb8.tif"
echo "Stand-in: code/run never reads /data/map; everything it needs is in preprocess/. The two pan scenes (23.5 GB) are not copied." > "$B/data/map_pan/README.txt"
mkdir -p "$B/team_tools"; cp "$REPO/scripts/stage_table.py" "$B/team_tools/stage_table.py"; cp "$REPO/scripts/deadline_margin.py" "$B/team_tools/deadline_margin.py"
cp "$REPO/docs/RUN_NANO.md" "$B/RUN_NANO.md"

# checks
n=$(($(wc -l < "$B/data/dataset/metadata.csv") - 1)); [ "$n" = 377 ] || { echo "dev set has $n rows, expected 377"; exit 1; }
if [ -x "$REPO/.venv/bin/python" ]; then "$REPO/.venv/bin/python" scripts/build_submission.py check "$B/team" "$B/data/dataset/metadata.csv" | { grep -v "GATE REFUSED" || true; } | tail -5 || true; fi
find "$B" \( -name .git -o -name credentials -o -name "*.pyc" \) | grep . && { echo "forbidden entries above"; exit 1; } || true
( cd "$B" && find . -type f -printf '%s %p\n' | sort -k2 | awk '{s+=$1} END {printf "%d files, %.2f GB\n", NR, s/1e9}' ; du -sh ./* | sort -h ) | tee "$B/MANIFEST.txt"
