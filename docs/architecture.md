# Architecture

## Data flow

```
PyTorch checkpoint
   │  scripts/export_onnx.py           → model.onnx, model.export.json, model.reference.npz
   ▼
ONNX model
   │  scripts/validate_onnx.py         → checker, shape inference, op inventory,
   │                                     PyTorch vs ONNX Runtime numerics → model.validation.json
   ▼
inference_app / your application (C++)
   │  Image → preprocessToNCHW() → IInferenceBackend::infer() → softmax/topK
   │  backends compiled in via CMake options (ENABLE_TENSORRT, …)
   ▼
Results
   │  tests/numerical                  → backend vs PyTorch reference on the target
   │  inference_app --benchmark        → benchmarks/results/*.json
   │  scripts/benchmark.py report      → benchmarks/reports/summary.md
   ▼
scripts/package_artifact.py            → versioned package with SHA-256 manifest
```

## Layers and where they live

| Layer | Code | Depends on |
|---|---|---|
| Model export | `scripts/export_onnx.py`, `scripts/common/models.py` | PyTorch, ONNX |
| Model validation | `scripts/validate_onnx.py` | ONNX, ONNX Runtime |
| Backend interface | `include/inference/backend.hpp`, `types.hpp` | C++17 only |
| Backend factory | `src/core/backend_factory.cpp` | C++17 only |
| Runtime adapters | `src/backends/tensorrt/` | CUDA, TensorRT (optional) |
| Pre/postprocessing | `src/preprocessing/`, `src/postprocessing/`; Python mirror in `scripts/common/preprocess.py` | C++17 / NumPy |
| Benchmarking | `src/benchmarking/`, `scripts/benchmark.py` | — |
| Packaging | `scripts/package_artifact.py` | — |

The core library (`edgeai_core`) has no third-party dependencies, so it builds
with any C++17 toolchain — native x86_64, aarch64 cross-compilers, and in
principle QNX's `qcc` (not yet tried). Vendor SDKs enter only through backend
sources added by CMake options.

## Backend interface (v0)

```cpp
class IInferenceBackend {
    virtual std::string name() const = 0;
    virtual Status loadModel(const std::string& path, const BackendOptions&) = 0;
    virtual Status infer(const std::vector<float>& in, std::vector<float>& out) = 0;
    virtual std::vector<TensorInfo> inputInfo() const = 0;
    virtual std::vector<TensorInfo> outputInfo() const = 0;
    virtual int64_t deviceMemoryBytes() const;  // -1 if unknown
};
```

Design decisions:

- **Errors are values.** `Status` is returned instead of exceptions crossing the
  interface, because some embedded toolchains and safety-oriented code bases
  disable exceptions.
- **Options are explicit.** Precision, cache path, DLA core and calibration
  data are in `BackendOptions`; a backend that can't honour a setting returns
  an error instead of silently switching precision.
- **One instance per thread.** Backends hold device buffers and streams; the
  contract says instances are not thread-safe.
- **Registration, not `#ifdef`s in application code.** `registerBuiltinBackends()`
  registers what was compiled in; the app asks the factory by name and lists
  what's available if the name is unknown.

Known limitations, planned in order of need:

1. Multiple input/output tensors (detection models).
2. Caller-owned / device-resident buffers to avoid host copies (zero-copy on
   Jetson unified memory).
3. Non-FP32 I/O (FP16/INT8 I/O to skip conversions; needed for QNN quantized I/O).
4. Asynchronous `enqueue`/`wait` for pipelining preprocessing with inference.

## Preprocessing parity

Mismatched preprocessing is the most common reason a deployed model "loses
accuracy". The C++ and Python implementations use the same algorithm
(bilinear, half-pixel centres, `align_corners=false`), and
`tests/unit/test_preprocessing.cpp::parity_with_python_reference` checks the
C++ output against a fixture produced by the Python code (max abs error about
2e-7). `tests/python/test_preprocess_reference.py` checks the Python resize
against `torch.nn.functional.interpolate` and fails if the fixture goes stale.
