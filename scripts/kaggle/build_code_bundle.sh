#!/usr/bin/env bash
# Build the code dataset for SpectraDINO-T training on Kaggle: dist/kaggle_code/spectradino_code.zip
# plus dataset-metadata.json. The zip holds only what training needs (the geoloc package without
# viz, the two configs, the pinned requirements): no data, no credentials/, no outputs, no tokens.
#
#   bash scripts/kaggle/build_code_bundle.sh                 # then edit dist/kaggle_code/dataset-metadata.json
#   kaggle datasets create  -p dist/kaggle_code              # first time
#   kaggle datasets version -p dist/kaggle_code -m "message" # later
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
OUT=dist/kaggle_code
rm -rf "$OUT"
mkdir -p "$OUT"
python3 - "$OUT" "$(git rev-parse --short HEAD)$(git diff --quiet HEAD -- geoloc configs kaggle 2>/dev/null || echo -dirty)" <<'PY'
import sys, zipfile
from pathlib import Path

out, version = Path(sys.argv[1]), sys.argv[2]
FORBIDDEN = ("credentials", "kaggle.json", ".env", "token", "secret", "__pycache__")
files = [p for p in Path("geoloc").rglob("*.py") if "viz" not in p.parts]
files += [Path("configs/spectradino_t.yaml"), Path("configs/default.yaml")]
with zipfile.ZipFile(out / "spectradino_code.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(files):
        if any(f in str(p).lower() for f in FORBIDDEN):
            raise SystemExit(f"refusing to bundle {p}")
        z.write(p, p.as_posix())
    z.write("kaggle/spectradino_train/requirements.txt", "requirements.txt")
    z.writestr("VERSION", version + "\n")
(out / "dataset-metadata.json").write_text(
    '{\n  "title": "spectradino-code",\n  "id": "YOUR_KAGGLE_USERNAME/spectradino-code",\n'
    '  "licenses": [{"name": "other"}]\n}\n')
print(f"{out}/spectradino_code.zip  ({version}, {len(files)} files + requirements)")
PY
unzip -l "$OUT/spectradino_code.zip" 2>/dev/null | tail -1 || true
