#!/usr/bin/env bash
# v2e events from SMD and LaRS video, and RAFT teacher flow on the same frames.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
JOBS=${JOBS:-4}

$PY -m evflow.sim.maritime_corpus plan
$PY -m evflow.sim.maritime_corpus units --exclude trial | xargs -P "$JOBS" -I{} \
  $PY -m evflow.sim.maritime_corpus unit --key {}
$PY scripts/run_teacher.py
