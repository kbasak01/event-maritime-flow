#!/usr/bin/env bash
# External environments, kept apart from the main one.
#   scripts/setup_external.sh v2e   # v2e, its environment and the SuperSloMo checkpoint
#   scripts/setup_external.sh ort   # ONNX Runtime + TensorRT (CUDA 13)
set -euo pipefail
cd "$(dirname "$0")/.."
V2E_COMMIT=cac638444557a224ba6ee5c29260916f152c00bd
mkdir -p external/venvs

case "${1:-}" in
  v2e)
    [ -d external/v2e ] || git clone https://github.com/SensorsINI/v2e external/v2e
    git -C external/v2e checkout "$V2E_COMMIT"
    uv venv -p 3.10 external/venvs/v2e
    uv pip install -p external/venvs/v2e -r configs/v2e_requirements.lock \
      --extra-index-url https://download.pytorch.org/whl/cu124 --index-strategy unsafe-best-match
    uv pip install -p external/venvs/v2e -e external/v2e --no-deps
    external/venvs/v2e/bin/gdown 1ETID_4xqLpRBrRo1aOT7Yphs3QqWR_fx \
      -O external/v2e/input/SuperSloMo39.ckpt
    ;;
  ort)
    uv venv -p 3.11 external/venvs/ort
    uv pip install -p external/venvs/ort -r configs/ort_requirements.lock
    ;;
  *) echo "usage: $0 v2e|ort" >&2; exit 2 ;;
esac
