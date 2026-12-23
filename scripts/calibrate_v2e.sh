#!/usr/bin/env bash
# Calibrate the v2e contrast threshold on the MVSEC tune slice (48 cells, GPU).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
JOBS=${JOBS:-4}
WORK=${WORK:-runs/v2e-calibration}

for grid in calibration_grid calibration_grid_timing; do
  $PY -m evflow.sim.calibrate real --grid "$grid" --work "$WORK/$grid"
  $PY -m evflow.sim.calibrate cells --grid "$grid" | xargs -P "$JOBS" -I{} \
    $PY -m evflow.sim.calibrate cell --grid "$grid" --cell {} --work "$WORK/$grid"
done
$PY -m evflow.sim.calibrate summarise-timing --work "$WORK/calibration_grid_timing" \
  --base-work "$WORK/calibration_grid"
