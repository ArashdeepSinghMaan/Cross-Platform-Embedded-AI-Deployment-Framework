# Cross-Platform Embedded AI Deployment Framework

A portfolio project for building, validating, benchmarking and packaging computer-vision models
across embedded inference platforms.

> **Project status: active development.** The host tooling, the C++ core and the test suite are
> implemented and pass. The TensorRT backend is implemented and compiles against the TensorRT 10.3
> and 8.6 headers, **but has not yet been run on Jetson hardware**. The Qualcomm QNN backend is a
> **planned feasibility study**; there is no QNN code yet. See [Current status](#16-current-status-checklist).

---

## 1. Project overview

The framework takes a trained model through one consistent path: export → validation → embedded
inference → measurement → versioned package.

The first target is **NVIDIA Jetson** (ONNX + TensorRT). A second backend is planned for
**Qualcomm** platforms using Qualcomm AI Engine Direct (QNN), with HTP acceleration where the
device and SDK support it. Application code talks to a common C++ interface, so you can swap the
runtime without rewriting preprocessing, postprocessing or validation.

Focus areas: ONNX export and validation, runtime abstraction, FP32/FP16/INT8 experiments,
calibration workflows, ARM64 builds, accuracy/latency/throughput/memory measurement, reproducible
artifacts and automated regression tests.

## 2. Goals and non-goals

**Goals**
- A repeatable PyTorch → ONNX export workflow ✅
- ONNX validation before deployment ✅
- A common C++ interface for multiple runtimes ✅ (v0)
- A TensorRT backend, benchmarked on Jetson: 🟡 implemented, awaiting hardware run
- A QNN backend once a supported Qualcomm device + SDK is available: ⏳ planned
- Accuracy and performance comparison across backends and precisions: 🟡 tooling ready
- Automated tests for preprocessing, inference outputs and regressions ✅
- Documentation of setup, limitations and methodology ✅

**Non-goals**
- Not a production-certified automotive software stack.
- No claim of AUTOSAR, ISO 26262, QNX or Qualcomm HTP production experience.
- Does not assume that a Qualcomm HTP target is available; HTP execution must be verified on hardware.
- Does not promise identical performance across SoCs, runtime versions or architectures.

## 3. Architecture

```
PyTorch ─export_onnx.py─▶ ONNX ─validate_onnx.py─▶ validated ONNX + reference outputs
                                                        │
                    ┌───────────────────────────────────┘
                    ▼
  Image ─▶ preprocessToNCHW() ─▶ IInferenceBackend::infer() ─▶ softmax / topK
                                   ├─ TensorRTBackend   (ENABLE_TENSORRT)
                                   └─ QNN backend       (planned)
                    │
                    ▼
  tests/numerical · inference_app --benchmark · benchmark.py report · package_artifact.py
```

| Layer | Implementation |
|---|---|
| Model export | `scripts/export_onnx.py` (dynamo exporter, TorchScript fallback), records versions + reference outputs |
| Model validation | `scripts/validate_onnx.py`: checker, shape inference, op inventory, PyTorch vs ONNX Runtime numerics |
| Backend interface | `include/inference/backend.hpp`: `Status`-based errors, explicit `BackendOptions` |
| Runtime adapters | `src/backends/tensorrt/` (ONNX parse/build, engine cache, FP16, INT8 calibrator, DLA) |
| Pre/postprocessing | `src/preprocessing`, `src/postprocessing`; Python mirror checked for parity |
| Benchmarking | `src/benchmarking`, `inference_app --benchmark`, `scripts/benchmark.py` (same JSON schema) |
| Packaging | `scripts/package_artifact.py`: SHA-256 manifest, `--verify` |

More detail: [docs/architecture.md](docs/architecture.md).

## 4. Repository structure

```
├── CMakeLists.txt               core lib (SDK-free) + optional TensorRT backend + app + tests
├── cmake/toolchains/            aarch64 cross toolchain
├── configs/                     model.yaml, tensorrt.yaml, qnn.yaml (planned)
├── scripts/
│   ├── export_onnx.py           PyTorch → ONNX + metadata + reference outputs
│   ├── validate_onnx.py         structural + numerical validation report
│   ├── benchmark.py             ONNX Runtime benchmark; merges results into a Markdown table
│   ├── make_calibration_set.py  images → preprocessed INT8 calibration tensors
│   ├── package_artifact.py      versioned package with hash manifest / verification
│   ├── run_host_pipeline.sh     everything that runs without a GPU
│   ├── run_jetson_pipeline.sh   build, validate, benchmark and package on Jetson
│   └── common/                  config/versions, model registry, reference preprocessing
├── include/                     inference/, preprocessing/, postprocessing/, benchmarking/
├── src/                         core/, preprocessing/, postprocessing/, benchmarking/,
│                                backends/tensorrt/, app/inference_app.cpp
├── tests/
│   ├── unit/                    C++ unit tests (dependency-free harness)
│   ├── integration/             backend contract tests with a mock backend
│   ├── numerical/               compiled backend vs PyTorch reference (runs on target)
│   ├── python/                  pipeline + preprocessing tests
│   └── test_data/               C++/Python preprocessing parity fixtures
├── benchmarks/{results,reports}
├── docker/                      Dockerfile.dev (host), Dockerfile.jetson (L4T TensorRT)
├── docs/                        architecture, Jetson, Qualcomm feasibility, benchmark methodology
├── examples/image_inference/    sample image + walkthrough
└── .github/workflows/ci.yml     x86_64 build+test, aarch64 cross build+test (qemu), Python tests
```

There is deliberately no `src/backends/qnn/` until QNN code exists.

## 5. Quick start (host, no GPU)

```bash
pip install -r requirements.txt          # CPU PyTorch is enough
bash scripts/run_host_pipeline.sh        # export → validate → benchmark → package → C++ build/tests → pytest
```

Or step by step:

```bash
python scripts/export_onnx.py --config configs/model.yaml --output models/onnx/model.onnx
python scripts/validate_onnx.py --model models/onnx/model.onnx
python scripts/benchmark.py run --model models/onnx/model.onnx --output benchmarks/results/ort_cpu.json
python scripts/benchmark.py report benchmarks/results/*.json --output benchmarks/reports/summary.md
python scripts/package_artifact.py --model models/onnx/model.onnx --runtime-config configs/model.yaml \
    --benchmark benchmarks/results/ort_cpu.json --target "dev host" --output models/artifacts/host_fp32
python scripts/package_artifact.py --verify models/artifacts/host_fp32
```

The default model is `tiny_cnn`, a small random-weight demo classifier, so the pipeline runs without
downloads. To use your own, pass `--checkpoint` (TorchScript or a `state_dict`) and add the
architecture to `scripts/common/models.py`, or select `resnet18` / `mobilenet_v3_small`
(requires `torchvision`).

### Export & validation checklist (automated where marked)

- [x] input/output names, dims, static vs dynamic: validation report
- [x] tensor layout (NCHW) and dtype: config + report
- [x] operator inventory and custom domains: validation report
- [x] PyTorch vs ONNX numerics (max abs/rel error, cosine, top-1): validation report
- [x] preprocessing parity C++ ↔ Python ↔ `torch.interpolate`: unit tests
- [ ] per-target operator support / fallback: TensorRT log on device; QNN converter output

## 6. Runtime abstraction

```cpp
class IInferenceBackend {
public:
    virtual ~IInferenceBackend() = default;
    virtual std::string name() const = 0;
    virtual Status loadModel(const std::string& model_path, const BackendOptions& options) = 0;
    virtual Status infer(const std::vector<float>& input, std::vector<float>& output) = 0;
    virtual std::vector<TensorInfo> inputInfo() const = 0;
    virtual std::vector<TensorInfo> outputInfo() const = 0;
    virtual int64_t deviceMemoryBytes() const { return -1; }
};
```

The v0 contract is one FP32 input, one FP32 output, synchronous, one instance per thread. Planned
extensions (multiple I/O, device buffers, non-FP32 I/O, async) are listed in
[docs/architecture.md](docs/architecture.md).

| Backend | Target | Runtime | Status |
|---|---|---|---|
| `tensorrt` | NVIDIA Jetson AGX Orin | TensorRT 8.5+ / 10.x | Implemented; compiles against TRT 10.3 + 8.6 headers; **not yet run on hardware** |
| QNN | Supported Snapdragon/Qualcomm SoC | QNN; HTP if supported | Planned; requires compatible hardware and SDK ([feasibility](docs/deployment_qualcomm.md)) |

## 7. Precision and quantization experiments

| Mode | How | Validation |
|---|---|---|
| FP32 | `--precision fp32` | baseline numerics + performance |
| FP16 | `--precision fp16` | deviation vs FP32 reference, speed/memory change |
| INT8 PTQ | `--precision int8 --calib-dir …` (entropy calibrator) | calibration manifest, accuracy drop |
| INT8 Q/DQ / QAT | `--precision int8` on a Q/DQ ONNX model | training config + target agreement |

Record for every experiment: checkpoint, dataset + calibration subset (manifest from
`make_calibration_set.py`), input shape/batch, runtime/SDK/driver versions, precision config,
accuracy and numerical error, latency/throughput/memory, fallbacks and warnings. INT8 support
varies by runtime and hardware; check the scheme your target supports.

## 8. Benchmarking methodology

`inference_app --benchmark N` and `scripts/benchmark.py run` record load time, first-inference
latency, warm-up, p50/p90/p99 (identical percentile definition in C++ and Python), throughput,
peak RSS, device memory, and end-to-end latency when you pass an image. Full procedure:
[docs/benchmark_methodology.md](docs/benchmark_methodology.md).

| Platform | Backend | Precision | p50 latency | p90 latency | Throughput | Memory | Accuracy |
|---|---|---|---|---|---|---|---|
| Jetson AGX Orin | TensorRT | FP16 | TBD | TBD | TBD | TBD | TBD |
| Qualcomm target | QNN / HTP | INT8 | TBD | TBD | TBD | TBD | TBD |

Only measurements from the named hardware go in this table.

## 9. Build and run

**Common:** C++17 compiler, CMake ≥ 3.18, Python 3, Git, PyTorch + ONNX tooling (host only).
**Jetson:** a matching JetPack (CUDA + TensorRT). **Qualcomm:** supported SoC, matching QNN SDK.
**QNX:** licensed QNX SDP, only if QNX porting is included.

```bash
# Host / CI (SDK-free core, app, tests)
cmake -S . -B build && cmake --build build --parallel && ctest --test-dir build

# ARM64 cross-compile (core + app + tests; run tests with qemu)
cmake -S . -B build-arm64 -DCMAKE_TOOLCHAIN_FILE=cmake/toolchains/aarch64-linux-gnu.cmake \
      "-DCMAKE_CROSSCOMPILING_EMULATOR=qemu-aarch64;-L;/usr/aarch64-linux-gnu"

# Jetson, with TensorRT
cmake -S . -B build -DENABLE_TENSORRT=ON && cmake --build build --parallel
./build/inference_app --list-backends
./build/inference_app --backend tensorrt --model models/onnx/model.onnx --precision fp16 \
    --cache models/artifacts/model_fp16.engine --input examples/image_inference/sample.ppm \
    --benchmark 1000 --warmup 50 --platform-name "Jetson AGX Orin, MAXN" \
    --result-json benchmarks/results/tensorrt_fp16.json
```

Full Jetson walkthrough: [docs/deployment_jetson.md](docs/deployment_jetson.md), or run
`PLATFORM_NAME="…" bash scripts/run_jetson_pipeline.sh`.

## 10. Automated testing

| Level | What | Where | Runs in CI |
|---|---|---|---|
| Unit | types/status, preprocessing (resize, normalisation, BGR/RGB, layout, PPM I/O, invalid input), postprocessing, latency statistics | `tests/unit` | ✅ x86_64 + aarch64 (qemu) |
| Integration | factory, load errors, end-to-end pipeline, 10k repeated inferences, recovery after invalid input, resource cleanup (mock backend) | `tests/integration` | ✅ |
| Parity | C++ ↔ Python preprocessing (max err about 2e-7), Python ↔ `torch.interpolate` | `tests/unit`, `tests/python` | ✅ |
| Numerical | PyTorch vs ONNX Runtime; mismatch detection | `tests/python` | ✅ |
| Numerical (target) | PyTorch vs TensorRT FP32/FP16/INT8 with per-precision tolerances | `tests/numerical` | on device only (skips otherwise) |
| Packaging | manifest generation, verification, tamper detection | `tests/python` | ✅ |
| Stability | long-duration runs, memory growth on device | planned | — |

## 11. Reproducible artifacts

```
artifact/
├── model.onnx
├── compiled/                 engine / context binary (backend-specific, optional)
├── model_metadata.json       export parameters, shapes, tool versions
├── preprocessing.json
├── runtime_config.json
├── validation_report.json
├── benchmark_report.json
└── version_manifest.json     SHA-256 of every file, source revision, versions, target, precision
```

`package_artifact.py --verify <dir>` re-hashes everything and fails on missing, modified or unlisted files.

## 12. Development roadmap (90 days)

| Phase | Days | Focus | Deliverable |
|---|---|---|---|
| 1 | 1–20 | ONNX export, graph inspection, operator compatibility, tensor layouts | Reproducible export + numerical validation ✅ |
| 2 | 21–35 | FP32/FP16/INT8, PTQ calibration, QAT fundamentals | Precision comparison report on an available backend |
| 3 | 36–50 | Embedded C++, Linux/QNX concepts, threads, IPC, memory ownership | Robust C++ inference app; QNX port only if the environment is available |
| 4 | 51–65 | Runtime profiling, CPU/accelerator execution, memory and latency | Benchmark harness ✅ + profiling report |
| 5 | 66–80 | CMake, ARM64 cross-compilation, packaging, CI | Reproducible target build ✅ + versioned artifacts ✅ |
| 6 | 81–90 | Stability, error handling, regression testing, documentation | Demonstrable end-to-end release candidate |

Weekly allocation (about 30–32 h): QNN and platform deployment 8, embedded C++/QNX 6, quantization and
validation 5, implementation and integration 10, tests and docs 3. If time is short, prioritise the Jetson
path, ONNX numerical validation, benchmark automation and a clear QNN feasibility study.

## 13. Demonstration plan

1. Trained model exported to ONNX (`export_onnx.py`).
2. Automated validation against PyTorch (`validate_onnx.py`, CI).
3. Working Jetson/TensorRT inference (`inference_app`).
4. Runtime-independent application interface (`IInferenceBackend`).
5. FP16 and, if supported, INT8 accuracy/performance comparisons.
6. Benchmark report with recorded conditions.
7. Automated tests + verified deployment package.
8. A QNN result only if executed on supported hardware.

Demo video: model load → inference → measured latency → benchmark report, with device and software
versions on screen.

## 14. Resume evidence

Use only the statements that match completed, measured work:

- Built a C++ inference abstraction to deploy ONNX models across embedded inference runtimes.
- Implemented TensorRT deployment on Jetson with automated numerical validation against a reference model.
- Benchmarked FP32/FP16/INT8, reporting accuracy deviation, latency percentiles, throughput and memory.
- Added reproducible model packaging and automated regression tests, with ARM64 cross-compilation in CI.

Keep Qualcomm QNN, HTP and QNX as "learning", "prototype" or "implemented" according to the actual
level of validation.

## 15. References

ONNX documentation · NVIDIA TensorRT documentation · Qualcomm developer documentation · QNX developer
resources. Always use the docs for the exact SDK, runtime, hardware and OS versions in use.

## 16. Current status checklist

- [ ] Select and document the baseline model and dataset *(demo `tiny_cnn` in place; real model TBD)*
- [x] Implement PyTorch-to-ONNX export
- [x] Implement ONNX graph and numerical validation
- [x] Define and test the C++ backend interface
- [ ] Implement TensorRT backend on Jetson *(code done + header-checked; run on device)*
- [x] Add preprocessing and postprocessing parity tests
- [x] Implement benchmark collection and report generation
- [ ] Evaluate FP16 *(on Jetson)*
- [ ] Evaluate INT8 PTQ with a documented calibration set *(tooling ready)*
- [ ] Investigate QNN operator support and conversion workflow
- [ ] Execute QNN inference on supported Qualcomm hardware
- [x] Add ARM64 cross-compilation and packaging *(core + tests cross-built and run under qemu)*
- [ ] Add stability and regression tests *(regression + repeated-inference tests done; long-duration on device pending)*
- [ ] Document actual results, limitations and reproducibility steps

**Principle:** prioritise measured, reproducible deployment results over a long list of claimed
platform integrations.
