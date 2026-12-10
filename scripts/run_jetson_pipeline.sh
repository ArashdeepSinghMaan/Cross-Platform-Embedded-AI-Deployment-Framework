#!/usr/bin/env bash
# Jetson pipeline: build with TensorRT, validate FP32/FP16 (and INT8 if a calibration set exists)
# against the PyTorch reference, benchmark each precision, and package the FP16 artifact.
#
# Prerequisites on the Jetson: JetPack (CUDA + TensorRT), cmake, python3 with numpy/pyyaml/pytest.
# Export the ONNX model on any host first (scripts/export_onnx.py) and copy models/onnx/ across,
# or run the export on the Jetson if PyTorch is installed there.
#
#   PLATFORM_NAME="Jetson AGX Orin 64GB, MAXN" bash scripts/run_jetson_pipeline.sh
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL=models/onnx/model.onnx
PLATFORM="${PLATFORM_NAME:?set PLATFORM_NAME, e.g. 'Jetson AGX Orin 64GB, MAXN'}"
CALIB_DIR="${CALIB_DIR:-data/calib_f32}"
ITER="${ITER:-1000}"
WARMUP="${WARMUP:-50}"

[[ -f "$MODEL" ]] || { echo "missing $MODEL — run scripts/export_onnx.py first"; exit 1; }

# Record the device state that the numbers depend on.
mkdir -p benchmarks/results
{
  echo "date: $(date -u +%FT%TZ)"
  echo "l4t: $(head -1 /etc/nv_tegra_release 2>/dev/null || echo unknown)"
  echo "tensorrt: $(dpkg -l 2>/dev/null | awk '/ tensorrt /{print $3}' | head -1)"
  echo "nvpmodel: $(nvpmodel -q 2>/dev/null | head -2 | tr '\n' ' ' || echo 'unknown (run as root)')"
} | tee benchmarks/results/jetson_conditions.txt
echo "Tip: lock clocks for repeatable numbers: sudo nvpmodel -m 0 && sudo jetson_clocks"

cmake -S . -B build -DENABLE_TENSORRT=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
./build/inference_app --list-backends

PRECISIONS=(fp32 fp16)
[[ -d "$CALIB_DIR" ]] && PRECISIONS+=(int8) || echo "no $CALIB_DIR — skipping INT8 (see scripts/make_calibration_set.py)"

for P in "${PRECISIONS[@]}"; do
  ENGINE=models/artifacts/model_${P}.engine
  EXTRA=()
  [[ "$P" == int8 ]] && EXTRA=(--calib-dir "$CALIB_DIR" --calib-cache models/artifacts/calib.cache)
  rm -f "$ENGINE"   # always rebuild: stale engines are a classic source of wrong results

  EDGEAI_BACKEND=tensorrt EDGEAI_PRECISION=$P EDGEAI_MODEL=$MODEL pytest -q -s tests/numerical
  ./build/inference_app --backend tensorrt --model "$MODEL" --precision "$P" --cache "$ENGINE" "${EXTRA[@]}" \
      --input examples/image_inference/sample.ppm \
      --benchmark "$ITER" --warmup "$WARMUP" \
      --platform-name "$PLATFORM" --result-json "benchmarks/results/tensorrt_${P}.json"
done

python3 scripts/benchmark.py report benchmarks/results/*.json --output benchmarks/reports/summary.md
python3 scripts/package_artifact.py --model "$MODEL" --runtime-config configs/tensorrt.yaml \
    --engine models/artifacts/model_fp16.engine \
    --benchmark benchmarks/results/tensorrt_fp16.json \
    --target "$PLATFORM" --precision fp16 \
    --output models/artifacts/tensorrt_fp16 --force
python3 scripts/package_artifact.py --verify models/artifacts/tensorrt_fp16
echo "Done. Review benchmarks/reports/summary.md before publishing any number."
