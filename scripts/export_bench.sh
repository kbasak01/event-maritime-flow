#!/usr/bin/env bash
# ONNX export, parity with PyTorch and latency. Needs a CUDA GPU and `setup_external.sh ort`.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
ORT_PY=${ORT_PY:-external/venvs/ort/bin/python}
export PYTHONPATH=src CUBLAS_WORKSPACE_CONFIG=:4096:8

$PY scripts/export_onnx.py
$PY scripts/onnx_parity.py ref
$ORT_PY scripts/onnx_parity.py ort
$PY scripts/onnx_parity.py torch_fp16
$PY scripts/onnx_parity.py summarise
$PY scripts/latency_bench.py torch
$ORT_PY scripts/latency_bench.py ort
$PY scripts/latency_bench.py summarise
