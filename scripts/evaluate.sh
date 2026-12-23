#!/usr/bin/env bash
# Evaluate models and rebuild the summaries. Units with a result file are skipped.
#   scripts/evaluate.sh headline   # 3 supervised arms x 3 seeds, real MVSEC test events
#   scripts/evaluate.sh mvsec      # all arms and baselines on MVSEC and DSEC, then the summary
#   scripts/evaluate.sh maritime   # all models on SMD and LaRS, sea-clutter study, summary
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
export CUBLAS_WORKSPACE_CONFIG=:4096:8
MVSEC="indoor_flying1 indoor_flying2 indoor_flying3 outdoor_day1"
DSEC="thun_00_a zurich_city_02_a zurich_city_11_a"
RUNS=$($PY -c "import yaml; print(yaml.safe_load(open('configs/paths.local.yaml'))['outputs']['runs'])")/train

mvsec() {     # script, model arguments..., for every MVSEC unit
  for seq in $MVSEC; do for dt in 1 4; do
    $PY "$@" --dataset mvsec --sequence "$seq" --dt "$dt"
  done; done
}
dsec() { for seq in $DSEC; do $PY "$@" --dataset dsec --sequence "$seq"; done; }

case "${1:-headline}" in
  headline)
    for arm in real_sup v2e_fixed_sup v2e_rand_sup; do for seed in 1337 2026 7; do
      mvsec scripts/run_eval.py --run-dir "$RUNS/${arm}_voxel5_s$seed"
    done; done
    ;;
  mvsec)
    [ -f results/baselines/cm_tune.json ] || $PY scripts/tune_cm_baseline.py
    for model in zero cm eraft; do
      mvsec scripts/run_baselines.py --model "$model"
      dsec scripts/run_baselines.py --model "$model"
    done
    mvsec scripts/run_baselines.py --model zero --events v2e
    for run in $($PY -c "from evflow.eval import study
for r in study.trained_runs(): print(r['run_id'])"); do
      mvsec scripts/run_eval.py --run-dir "$RUNS/$run"
      case $run in *_voxel5_*)
        mvsec scripts/run_eval.py --run-dir "$RUNS/$run" --events v2e
        dsec scripts/run_eval.py --run-dir "$RUNS/$run" ;;
      esac
    done
    $PY scripts/summarise_eval.py
    ;;
  maritime)
    $PY -m evflow.eval.study_maritime "$RUNS" | while read -r cmd; do $PY $cmd < /dev/null; done
    $PY scripts/run_clutter.py
    $PY scripts/summarise_maritime.py
    $PY scripts/summarise_eval.py
    ;;
  *) echo "usage: $0 headline|mvsec|maritime" >&2; exit 2 ;;
esac
