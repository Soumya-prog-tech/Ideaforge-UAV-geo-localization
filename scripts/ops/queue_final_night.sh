#!/usr/bin/env bash
# Night queue of 2026-11-28 (decisions: chain-PnP rotation, camera_f_scale 1.0, r2): one job at a time, the whole queue under one
# systemd-inhibit (sleep + lid switch).
#   1. bench run pprime_final_high (pair: c837ad)      2. bench run pprime_final_d1 (pair: 9eb62d)
#   3. scripts/gate2_from_map.py on the d1 map, stage by stage (the window's recipe; wall time per stage in the queue log)
#   4. re-gate e92ce3 and 9eb62d offline with the shipped gate2 and with the retrained one (gate2_rescue_rules.py: with and without r2)
# Run: setsid nohup scripts/ops/queue_final_night.sh > /dev/null 2>&1 &      Log: outputs/logs/queue_final.log
set -u
W=/home/soumya/INTER_IIT/interiit15.0-refiner
if [ -z "${QUEUE_INHIBITED:-}" ]; then
  exec env QUEUE_INHIBITED=1 systemd-inhibit --what=sleep:handle-lid-switch --who=queue_final --why="final P' runs + gate2_from_map" "$0" "$@"
fi
cd "$W" || exit 1
export PYTHONPATH=$W
PY=/home/soumya/INTER_IIT/interiit15.0/.venv/bin/python
L=$W/outputs/logs
Q=$L/queue_final.log
G2ROOT=/media/soumya/Windows-SSD/geoloc/gate2_from_map
TAG=d1r
E92=$(ls -d $W/outputs/runs/*-pprime_d1-e92ce3)
F100=$(ls -d $W/outputs/runs/*-pprime_d1_f100-9eb62d)
mkdir -p "$L"

step() {  # step NAME LOGFILE CMD...
  local name=$1 log=$2; shift 2
  local t0; t0=$(date +%s)
  echo "[$(date +%T)] START $name" >> "$Q"
  "$@" > "$log" 2>&1 < /dev/null
  local rc=$?
  echo "[$(date +%T)] END   $name exit $rc ($(( ($(date +%s) - t0) / 60 )) min $(( ($(date +%s) - t0) % 60 )) s)" >> "$Q"
  return $rc
}

echo "[$(date +%T)] queue started (pid $$)" >> "$Q"
step final_high $L/pprime_final_high.out $PY -m bench run experiments/pprime_final_high.yaml
step final_d1   $L/pprime_final_d1.out   $PY -m bench run experiments/pprime_final_d1.yaml

G=(scripts/gate2_from_map.py --map d1 --tag $TAG --like configs/datasets/ideaforge_d1_ncf_g2.yaml
   --base-experiment experiments/pprime_final_d1.yaml --n 1200 --alt-min 100 --alt-max 600 --root $G2ROOT)
T0=$(date +%s)
ok=1
for s in generate kit run fit; do
  step g2_$s $L/g2map_$s.log $PY "${G[@]}" --stage $s || { ok=0; break; }
done
echo "[$(date +%T)] gate2_from_map total wall $(( ($(date +%s) - T0) / 60 )) min (ok=$ok)" >> "$Q"

if [ $ok = 1 ]; then
  step regate_shipped $L/regate_shipped.log $PY scripts/analysis/gate2_rescue_rules.py --run d1_e92ce3 $E92 --run d1_9eb62d $F100
  step regate_d1r     $L/regate_d1r.log     $PY scripts/analysis/gate2_rescue_rules.py --gate2 $G2ROOT/$TAG/gate2.joblib \
    --run d1_e92ce3 $E92 --run d1_9eb62d $F100
fi
echo "[$(date +%T)] queue finished" >> "$Q"
