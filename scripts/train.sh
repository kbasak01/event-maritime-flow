#!/usr/bin/env bash
# Train every network. Finished runs are skipped, interrupted ones resume.
#   scripts/train.sh main        # 3 supervised arms x 3 seeds, 2 self-supervised arms
#   scripts/train.sh ablation    # other input representations, seed 1337
#   scripts/train.sh maritime    # arms trained on SMD and LaRS
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
export CUBLAS_WORKSPACE_CONFIG=:4096:8
train() { local arm=$1; shift; $PY -m evflow.train.loop --config "configs/train_$arm.yaml" "$@"; }

case "${1:-main}" in
  main)
    for seed in 1337 2026 7; do
      for arm in real_sup v2e_fixed_sup v2e_rand_sup; do train "$arm" --seed "$seed"; done
    done
    for arm in real_selfsup v2e_selfsup; do train "$arm" --seed 1337; done
    ;;
  ablation)
    for rep in voxel15 timesurface count; do
      for arm in real_sup v2e_fixed_sup; do train "$arm" --seed 1337 --representation "$rep"; done
    done
    ;;
  maritime)
    for arm in maritime_teacher maritime_selfsup; do train "$arm" --seed 1337; done
    ;;
  *) echo "usage: $0 main|ablation|maritime" >&2; exit 2 ;;
esac
