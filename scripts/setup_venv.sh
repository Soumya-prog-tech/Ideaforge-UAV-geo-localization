#!/usr/bin/env bash
# The team image's Python environment on the laptop: Python 3.10, torch 2.8.0 + torchvision 0.23.0 (the kit's x86 cu126 wheels, sha256 from
# team_kit/base/versions.env), numpy 1.26.4, OpenCV 4.10.0.84, and submission/image/requirements.txt (scikit-learn 1.7.2 ...).
# Gives .venv/ (git-ignored). Run from the repository root:   bash scripts/setup_venv.sh [--tensorrt] [--test-extras]
# The usual route is `uv sync --inexact` (pyproject.toml / uv.lock pin these same versions, TensorRT included) followed by
# `bash scripts/setup_venv.sh --fix-execstack` on Debian 13; this script is the image's own recipe (pip, the kit's wheel URLs).
#   --tensorrt      also install TensorRT 10.3.0 from PyPI (the version of the image); optional, see below
#   --fix-execstack clear the executable-stack flag of the TensorRT wheel's libraries (done automatically with --tensorrt, only on glibc >= 2.41; see below)
#   --test-extras   also install what the repository's test-suite imports beyond the image (pytest, pyarrow, tqdm, matplotlib, pygeomag, kornia, onnx: XoFTR/DINOv2 ONNX export in scripts/build_models.py and tests/test_trt_xoftr.py;
#                   NOT needed by the serve container, so it is not in submission/image/requirements.txt)
# Needs network (about 4 GB of downloads: torch 0.9 GB + NVIDIA CUDA libraries) and about 8 GB of disk. Nothing outside .venv/ and uv's cache.
set -euo pipefail
cd "$(dirname "$0")/.."
ENV=team_kit/base/versions.env
get() { grep -m1 "^$1=" "$ENV" | cut -d= -f2-; }
TORCH=$(get TORCH_WHL_X86); TV=$(get TORCHVISION_WHL_X86); NUMPY=$(get NUMPY_VERSION); CV=$(get OPENCV_VERSION)
[ -n "$TORCH" ] && [ -n "$TV" ] || { echo "versions.env has no x86 wheels"; exit 1; }
PIP="uv pip install --python .venv/bin/python"
# Slow or flaky connections: long timeout, few parallel downloads (the 300 MB NVIDIA wheels timed out at the default 30 s with 50 in flight).
# Finished downloads stay in uv's cache, so running this script again continues where it stopped.
export UV_HTTP_TIMEOUT=900 UV_CONCURRENT_DOWNLOADS=3

[ -x .venv/bin/python ] || uv venv -p 3.10 .venv
$PIP "$TORCH" "$TV" "numpy==$NUMPY"            # the #sha256= fragment of each URL is checked
.venv/bin/python - <<'PY' > .venv/constraints.txt
import importlib.metadata as m
print("\n".join(f"{d}=={m.version(d)}" for d in ("torch", "torchvision", "numpy")))
PY
cat .venv/constraints.txt
export UV_CONSTRAINT=$PWD/.venv/constraints.txt   # like the image's PIP_CONSTRAINT: a later install cannot change torch / numpy
$PIP "opencv-contrib-python-headless==$CV" -r submission/image/requirements.txt

# glibc >= 2.41 (Debian 13) refuses to load libnvinfer_builder_resource.so.10.3.0 of the TensorRT 10.3 wheel: its PT_GNU_STACK asks for an executable stack,
# so `trt.Builder` fails with "cannot enable executable stack". scripts/clear_execstack.py clears that flag on a NEW file (the uv cache's hard link is not modified,
# the original stays as *.orig). Idempotent: libraries without the flag are not touched. LAPTOP ONLY: never applied inside the container image (which neither runs this
# script nor needs it: its libc is older) and not on the Jetson (JetPack's own TensorRT).
fix_execstack() {
  if [ -f /.dockerenv ]; then echo "execstack fix: skipped inside a container"; return 0; fi
  local glibc; glibc=$(getconf GNU_LIBC_VERSION 2>/dev/null | awk '{print $2}')
  if [ -z "$glibc" ] || [ "$(printf '%s\n2.41\n' "$glibc" | sort -V | head -1)" != "2.41" ]; then
    echo "execstack fix: glibc ${glibc:-unknown} < 2.41, nothing to do"; return 0
  fi
  local libs; libs=$(.venv/bin/python -c "import importlib.util as u,os;s=u.find_spec('tensorrt_libs');print(os.path.dirname(s.origin) if s and s.origin else (list(s.submodule_search_locations)[0] if s else ''))" 2>/dev/null)
  if [ -z "$libs" ] || [ ! -d "$libs" ]; then echo "execstack fix: tensorrt_libs is not installed (run with --tensorrt first)"; return 0; fi
  echo "execstack fix: glibc $glibc, scanning $libs"
  .venv/bin/python scripts/clear_execstack.py "$libs"
}
for a in "$@"; do
  case "$a" in
    --tensorrt) $PIP "tensorrt-cu12==10.3.0" "tensorrt-cu12-libs==10.3.0" "tensorrt-cu12-bindings==10.3.0" --extra-index-url https://pypi.nvidia.com
                fix_execstack ;;
    --fix-execstack) fix_execstack ;;   # the meta package alone installs no libs / bindings
    --test-extras) $PIP pytest pyarrow tqdm matplotlib pygeomag kornia onnx ;;
    *) echo "unknown option $a"; exit 2 ;;
  esac
done
.venv/bin/python - <<'PY'
import sys, numpy, cv2, torch, sklearn, scipy, pandas, rasterio, pyproj, yaml, joblib
print("python", sys.version.split()[0], "| numpy", numpy.__version__, "| cv2", cv2.__version__, "| torch", torch.__version__,
      "| scikit-learn", sklearn.__version__, "| scipy", scipy.__version__, "| pandas", pandas.__version__, "| rasterio", rasterio.__version__)
print("cuda available:", torch.cuda.is_available(), "| built for CUDA", torch.version.cuda)
if torch.cuda.is_available():
    x = torch.randn(512, 512, device="cuda", dtype=torch.float16)
    print("fp16 matmul on", torch.cuda.get_device_name(0), "->", float((x @ x).float().abs().mean()))
PY
