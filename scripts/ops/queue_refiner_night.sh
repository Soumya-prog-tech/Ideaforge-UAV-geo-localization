#!/usr/bin/env bash
# Overnight GPU queue of 2026-11-28 (feat/refiner), one job at a time, each after the previous exits:
#   refiner select variants on c837ad -> 8d9f80 hard-timeout rerun -> Phase 1 landscapes d1 / high -> pprime_d1_f100.
#   setsid nohup scripts/ops/queue_refiner_night.sh [WAIT_PID] > /dev/null 2>&1 < /dev/null & disown
# WAIT_PID (optional): a running job to wait for first (by PID, kill -0). The whole queue runs under one systemd-inhibit lock
# (sleep + lid switch). Log: outputs/logs/queue_overnight.log (one line per step start / end with exit status).
set -u
if [ -z "${QUEUE_INHIBITED:-}" ]; then
  exec systemd-inhibit --what=sleep:handle-lid-switch --who=queue_overnight --why="refiner overnight GPU queue" \
    env QUEUE_INHIBITED=1 bash "$0" "$@"
fi
WAIT_PID=${1:-}
W=$(cd "$(dirname "$0")/../.." && pwd)
PY=/home/soumya/INTER_IIT/interiit15.0/.venv/bin/python
C837=/home/soumya/INTER_IIT/interiit15.0-integrate/outputs/runs/20261128-1732-soumya_jhunjhunwala-pprime_high-c837ad
R8D=$W/outputs/runs/20261128-1823-soumya_jhunjhunwala-pprime_refiner_high-8d9f80
LS=/media/soumya/Windows-SSD/geoloc/refiner_runs/landscape
Q=$W/outputs/logs/queue_overnight.log
L=$W/outputs/logs
cd "$W" || exit 1
export PYTHONPATH=$W
step() {  # step NAME LOGFILE CMD...
  local name=$1 log=$2; shift 2
  echo "[$(date +%T)] START $name" >> "$Q"
  "$@" > "$log" 2>&1 < /dev/null
  echo "[$(date +%T)] END   $name exit $?" >> "$Q"
}
echo "[$(date +%T)] queue started; waiting for pid ${WAIT_PID:-none}" >> "$Q"
[ -n "$WAIT_PID" ] && while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 30; done
E92=$(ls -d $W/outputs/runs/*-pprime_d1-e92ce3)
echo "[$(date +%T)] e92ce3 done: $(ls $E92 | tr '\n' ' ')" >> "$Q"

# 1. refiner offline on c837ad poses: baseline, metadata start rotation, tilt prior 1 deg, both
step sel_base   $L/sel_c837ad_base.log   $PY scripts/analysis/refiner_select_eval.py --run $C837
step sel_meta   $L/sel_c837ad_meta.log   $PY scripts/analysis/refiner_select_eval.py --run $C837 --start-rot meta
step sel_tilt1  $L/sel_c837ad_tilt1.log  $PY scripts/analysis/refiner_select_eval.py --run $C837 --tilt-prior-deg 1
step sel_both   $L/sel_c837ad_both.log   $PY scripts/analysis/refiner_select_eval.py --run $C837 --start-rot meta --tilt-prior-deg 1

# 2. 8d9f80's 3 hard-timeout frames again (shipped deadlines, the run's config), spliced
step rerun_8d9f80 $L/rerun_8d9f80.log $PY scripts/ops/rerun_frames.py $R8D ideaforge_high_ncf_g2 $R8D/rerun_timeouts \
  f15756aec3d24b308c5992369c84e113.png 85a2d5a77def4a9aba47f48045070fdc.png e24a3ff4276c4267ac3a33e36f288708.png

# 3. Phase 1 landscapes: d1 (all 500, e92ce3 poses), then high (diagnostic, c837ad poses); PnP rotation for the true pose in both
step land_d1   $L/landscape_d1.log   $PY scripts/analysis/refiner_landscape.py --name d1_e92ce3 --run $E92 --truth $E92/per_image.parquet \
  --dataset configs/datasets/ideaforge_d1_ncf_g2.yaml --truth-rot pnp
step land_high $L/landscape_high.log $PY scripts/analysis/refiner_landscape.py --name high_c837ad --run $C837 --truth $C837/per_image.parquet \
  --dataset configs/datasets/ideaforge_high_ncf_g2.yaml --truth-rot pnp
$PY scripts/analysis/refiner_landscape.py --report $LS/d1_e92ce3 $LS/high_c837ad > $LS/report_phase1.md 2>> "$Q"
echo "[$(date +%T)] landscape report: $LS/report_phase1.md" >> "$Q"

# 4. pprime_d1 at f 1.0 (bench run), paired with e92ce3 later
step pprime_d1_f100 $L/pprime_d1_f100.out $PY -m bench run experiments/pprime_d1_f100.yaml
echo "[$(date +%T)] queue finished" >> "$Q"
