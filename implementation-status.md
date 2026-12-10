# Implementation status — 2026-12-11

Repository scaffolded and delivered as cross-platform-embedded-ai.zip.

## Verified (in the dev container: x86_64 CPU, no GPU)
- export_onnx.py → validate_onnx.py → benchmark.py → package_artifact.py (+ --verify), all pass
- Opset 17 enforced (TensorRT 8.6 limit); the dynamo exporter produced opset 18, so export falls back to the TorchScript exporter and records the actual opset
- C++ core (C++17, no dependencies): 5 test binaries + 2 CLI smoke tests pass, warnings-as-errors
- ARM64 cross-compile; tests run under qemu-aarch64
- C++↔Python preprocessing parity: max abs err about 2.4e-7
- pytest: 10 passed, 1 skipped (target numerical test skips without TensorRT)

## Not yet verified
- TensorRT backend: compiles cleanly (-fsyntax-only) against TRT 10.3 and 8.6 public headers, but has never been linked or run. First real step: `scripts/run_jetson_pipeline.sh` on the Orin
- QNN: feasibility doc + configs/qnn.yaml only; no code (deliberately)

## Next actions
1. Run on Jetson: build with -DENABLE_TENSORRT=ON, `pytest tests/numerical` for fp32/fp16, benchmark
2. Choose a real baseline model + dataset (replace the demo tiny_cnn)
3. INT8 PTQ with make_calibration_set.py; measure accuracy on a held-out set
4. Fill in the QNN feasibility table once a Qualcomm device/SDK is available
