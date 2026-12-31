#!/usr/bin/env bash
# The private Kaggle dataset for notebooks/kaggle/rudra_v1_<tag>.ipynb: dist/kaggle_<tag>/ (flat: Kaggle's CLI skips sub-folders).
#   tag: rr_zncc (default; rudra_v1_rr_zncc.ipynb) or rr_zncc_rm (rudra_v1_rr_zncc_rm.ipynb); the notebook looks for the zip by its name
#   code zip         git archive of HEAD (tracked files only; the tree must be clean) + KAGGLE_SOURCE.txt (branch @ commit)
#   models           rudra_v1's files that are not on Hugging Face at a pinned revision, resolved from data/models_clean_w1x:
#                    gate.joblib/json + gate2.joblib/json (gates_t8k), W_all.npz (clean Tungsten), xoftr.ckpt (OrthoThermal), gate_v7.joblib
#                    (the timing-free V7, b438b60c...)
#   kit              data/high_altitude_kit/metadata.csv (seed-0 search centres) + data/processed/high_altitude_meta.parquet
#   SHA256SUMS, dataset-metadata.json (private by default; id = <KAGGLE_USER>/interiit-<tag with - for _>, e.g. interiit-rr-zncc-rm)
#
#   bash scripts/kaggle/make_rr_zncc_bundle.sh <kaggle user> [tag]
#   uvx --with six --from kaggle kaggle datasets create -p dist/kaggle_<tag>            # first time (private)
#   uvx --with six --from kaggle kaggle datasets version -p dist/kaggle_<tag> -m "..."  # later
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
USER_ID=${1:?usage: make_rr_zncc_bundle.sh <kaggle user> [tag]}
TAG=${2:-rr_zncc}
DS="interiit-${TAG//_/-}"
if ! git diff --quiet HEAD; then
  echo "refusing: uncommitted changes to tracked files (the zip must be one commit)" >&2
  exit 1
fi
OUT=dist/kaggle_$TAG
rm -rf "$OUT"
mkdir -p "$OUT"
REV="$(git rev-parse --abbrev-ref HEAD) @ $(git rev-parse HEAD)"
ZIP="$OUT/interiit15.0_${TAG}_$(git rev-parse --short HEAD).zip"
if git ls-files | grep -Ei '(^|/)(credentials|\.env|kaggle\.json|access_token)|secret|token\.' ; then
  echo "refusing: a tracked file looks like a credential (above)" >&2
  exit 1
fi
git archive --format=zip --prefix=interiit15.0/ -o "$ZIP" HEAD
TMP=$(mktemp -d -p "$OUT")
mkdir -p "$TMP/interiit15.0"
echo "$REV" > "$TMP/interiit15.0/KAGGLE_SOURCE.txt"
(cd "$TMP" && zip -q "../$(basename "$ZIP")" interiit15.0/KAGGLE_SOURCE.txt)
rm -rf "$TMP"

M=data/models_clean_w1x
cp -L "$M/gate.joblib" "$M/gate.json" "$M/gate2.joblib" "$M/gate2.json" "$M/gate_v7.joblib" "$M/xoftr.ckpt" "$OUT/"
cp -L "$M/query_transform/all.npz" "$OUT/W_all.npz"
cp -L data/high_altitude_kit/metadata.csv data/processed/high_altitude_meta.parquet "$OUT/"
(cd "$OUT" && sha256sum -- *.joblib *.json *.npz *.ckpt metadata.csv high_altitude_meta.parquet > SHA256SUMS)
cat > "$OUT/dataset-metadata.json" <<EOF
{
  "title": "$DS",
  "id": "$USER_ID/$DS",
  "licenses": [{"name": "other"}]
}
EOF
echo "$ZIP ($REV)"
cat "$OUT/SHA256SUMS"
du -sh "$OUT"
