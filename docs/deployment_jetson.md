# Deployment: NVIDIA Jetson (TensorRT)

Status: backend implemented; **not yet run on Jetson hardware**. It compiles cleanly
against the TensorRT 10.3 and 8.6 public headers. Update this page with the
JetPack/TensorRT versions and results once it has run on a device.

## 1. Check the device software

```bash
cat /etc/nv_tegra_release                  # L4T release
dpkg -l | grep -E "nvidia-jetpack|tensorrt|cuda-toolkit"
sudo nvpmodel -q                           # power mode
```

Use the TensorRT that ships with your JetPack. Engines are **not portable**
across TensorRT versions or devices; always rebuild them on the target.

## 2. Build

```bash
sudo apt-get install -y cmake build-essential python3-pip
pip3 install numpy pyyaml pytest onnx
cmake -S . -B build -DENABLE_TENSORRT=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
ctest --test-dir build --output-on-failure
./build/inference_app --list-backends      # should print: tensorrt
```

On JetPack, CMake finds TensorRT in `/usr/include/aarch64-linux-gnu` and
`/usr/lib/aarch64-linux-gnu`. Elsewhere, pass `-DTENSORRT_ROOT=/path/to/TensorRT`.

## 3. Get the ONNX model onto the device

Export on a workstation (`scripts/export_onnx.py`) and copy `models/onnx/`
(including `model.reference.npz`) to the Jetson.

## 4. Validate numerics on the target

```bash
for P in fp32 fp16; do
  EDGEAI_BACKEND=tensorrt EDGEAI_PRECISION=$P pytest -s tests/numerical
done
```

Starting tolerances are in `tests/numerical/test_backend_vs_reference.py`;
tune them per model and record the final values.

## 5. INT8 (PTQ)

```bash
python3 scripts/make_calibration_set.py --images data/calib_images \
    --output data/calib_f32 --max 500 --manifest data/calib_f32/manifest.json
./build/inference_app --backend tensorrt --model models/onnx/model.onnx --precision int8 \
    --calib-dir data/calib_f32 --calib-cache models/artifacts/calib.cache \
    --cache models/artifacts/model_int8.engine --input examples/image_inference/sample.ppm
```

Notes:
- The backend uses `IInt8EntropyCalibrator2` (implicit quantization). TensorRT 10
  deprecates implicit quantization in favour of explicit Q/DQ ONNX models
  (e.g. from NVIDIA's ModelOpt). Without `--calib-dir`, an INT8 build expects Q/DQ nodes.
- FP16 is enabled alongside INT8 so layers without INT8 kernels don't fall back to FP32.
- Measure accuracy on a held-out set, not the calibration set.

## 6. DLA (Orin)

`--dla-core 0` (or 1) puts supported layers on a DLA with GPU fallback. Check
the TensorRT log for layers that fell back to the GPU, and report DLA and GPU
results separately.

## 7. Benchmark and package

`scripts/run_jetson_pipeline.sh` runs steps 2–6 for FP32/FP16 (plus INT8 when
`data/calib_f32` exists), writes `benchmarks/results/tensorrt_*.json`, the
Markdown summary, and a verified FP16 package. Lock clocks first for
repeatable numbers (`sudo nvpmodel -m 0 && sudo jetson_clocks`) and see
[benchmark_methodology.md](benchmark_methodology.md).

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| `engine deserialization failed` | engine/cache built with a different TensorRT or on another device. Delete it. |
| `ONNX parse failed: ... unsupported` | operator/opset not supported by this TensorRT. Try a lower `--opset` on export, or simplify the graph. |
| FP16 outputs off by a lot | overflow in a layer; check activations, keep that layer in FP32 (`ILayer::setPrecision` + `kOBEY_PRECISION_CONSTRAINTS`). |
| `v0 interface requires float32 I/O tensors` | the engine was built with non-FP32 I/O; rebuild from ONNX with this backend. |
