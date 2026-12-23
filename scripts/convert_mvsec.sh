#!/usr/bin/env bash
# Event stores for MVSEC and DSEC, the v2e(APS) corpus of MVSEC, and the ground-truth cache.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
JOBS=${JOBS:-4}          # v2e processes sharing the GPU

events=$($PY -c "import yaml; print(yaml.safe_load(open('configs/paths.local.yaml'))['outputs']['events'])")
for seq in indoor_flying1 indoor_flying2 indoor_flying3 outdoor_day1 outdoor_day2; do
  [ -f "$events/mvsec_${seq}_left.h5" ] || $PY scripts/convert_events.py mvsec --sequence "$seq"
done
for seq in thun_00_a zurich_city_02_a zurich_city_11_a; do
  [ -f "$events/dsec_${seq}_left.h5" ] || $PY scripts/convert_events.py dsec --sequence "$seq"
done

$PY -m evflow.sim.corpus plan
$PY -m evflow.sim.corpus prepare
$PY -m evflow.sim.corpus units --exclude trial | xargs -P "$JOBS" -I{} \
  $PY -m evflow.sim.corpus unit --key {}

for split in mvsec_tune mvsec_train; do
  $PY scripts/cache_mvsec_gt.py --split "$split" --dt 1 4
done
