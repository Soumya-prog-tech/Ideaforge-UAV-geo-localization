#!/usr/bin/env bash
# Keep a fine-tuned query transform W only if its full serve benchmark beats the shipped W's (CPU, a few minutes; the benchmark run itself is scripts/run_qt_sweep.sh full).
#   bash scripts/adopt_query_transform.sh <transform_name> <new run> [--dry-run]
#   e.g. bash scripts/adopt_query_transform.sh nce_place_384_pan_l2_mix_gray_s0 serve_pan_N30_mixs0
# Compares final_score_decide of outputs/benchmark/<new run>/ideaforge_dev with the shipped W's run (serve_pan_N30). Higher: builds the models folder with that W
# (scripts/build_models.py --query-transform, provenance in query_transform/provenance.json, deny-list scan) into submission/models_new, then swaps it in:
# submission/models -> submission/models_prev (kept as the backup), submission/models_new -> submission/models. Not higher (or equal): changes nothing.
set -euo pipefail
cd "$(dirname "$0")/.."
NAME=${1:?usage: adopt_query_transform.sh <transform_name> <new run> [--dry-run]}; NEW=${2:?new run name}; DRY=${3:-}
OLD=${OLD_RUN:-serve_pan_N30}
PY=.venv/bin/python
read -r VERDICT < <($PY - "$OLD" "$NEW" <<'PYEOF'
import json, sys
def h(run):
    m = json.load(open(f"outputs/benchmark/{run}/ideaforge_dev/metrics.json"))["modules"]["core"]["headline"]
    return m["final_score_decide"], m["wrong_n"], m["answer_rate"]
(so, wo, ao), (sn, wn, an) = h(sys.argv[1]), h(sys.argv[2])
print(f"shipped W  ({sys.argv[1]}): score {so:.4f}, wrong {wo}, answer rate {ao:.4f}", file=sys.stderr)
print(f"new W      ({sys.argv[2]}): score {sn:.4f}, wrong {wn}, answer rate {an:.4f}   change {sn - so:+.4f}", file=sys.stderr)
print("ADOPT" if sn > so else "KEEP")
PYEOF
)
echo "decision: $VERDICT"
[ "$VERDICT" = "ADOPT" ] || { echo "the shipped W stays; nothing changed"; exit 0; }
[ "$DRY" = "--dry-run" ] && { echo "dry run: would build submission/models_new with $NAME and swap it in"; exit 0; }
[ -e submission/models_prev ] && { echo "submission/models_prev exists: remove or rename it first (it is the backup of the previous models)"; exit 1; }
$PY scripts/build_models.py --gate submission/models_in/gate.joblib --query-transform "outputs/query_transforms/dinov2/$NAME" --out submission/models_new
mv submission/models submission/models_prev && mv submission/models_new submission/models
echo "submission/models now ships $NAME (backup: submission/models_prev)"; cat submission/models/query_transform/provenance.json | head -12
