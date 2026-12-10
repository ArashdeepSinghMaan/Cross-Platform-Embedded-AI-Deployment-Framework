#!/usr/bin/env bash
# Host pipeline (no GPU needed): export -> validate -> CPU benchmark -> report -> package -> verify,
# then build and test the C++ core.
#
#   bash scripts/run_host_pipeline.sh
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL=models/onnx/model.onnx
PLATFORM="${PLATFORM_NAME:-$(hostname) $(uname -m) CPU}"

python3 scripts/export_onnx.py --config configs/model.yaml --output "$MODEL"
python3 scripts/validate_onnx.py --model "$MODEL"
python3 scripts/benchmark.py run --model "$MODEL" --provider CPUExecutionProvider --precision fp32 \
    --platform-name "$PLATFORM" --output benchmarks/results/onnxruntime_cpu_fp32.json
python3 scripts/benchmark.py report benchmarks/results/*.json --output benchmarks/reports/summary.md
python3 scripts/package_artifact.py --model "$MODEL" --runtime-config configs/model.yaml \
    --benchmark benchmarks/results/onnxruntime_cpu_fp32.json \
    --target "$PLATFORM" --precision fp32 \
    --output models/artifacts/host_onnxruntime_fp32 --force
python3 scripts/package_artifact.py --verify models/artifacts/host_onnxruntime_fp32

cmake -S . -B build -DEDGEAI_WARNINGS_AS_ERRORS=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure
pytest -q
