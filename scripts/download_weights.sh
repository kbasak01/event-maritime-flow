#!/usr/bin/env bash
# Trained MVSEC checkpoints (3 arms x 3 seeds, 0.5 GB, CC BY-SA 4.0) into runs/train/<run>/best.pt.
set -euo pipefail
cd "$(dirname "$0")/.."
URL=https://github.com/kbasak01/event-maritime-flow/releases/download/v1.0
for arm in real_sup v2e_fixed_sup v2e_rand_sup; do
  for seed in 1337 2026 7; do
    run=${arm}_voxel5_s${seed}
    mkdir -p "runs/train/$run"
    [ -f "runs/train/$run/best.pt" ] || curl -fL -o "runs/train/$run/best.pt" "$URL/m1_$run.pt"
  done
done
