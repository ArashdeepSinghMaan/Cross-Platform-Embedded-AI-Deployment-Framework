# Cross-Platform-Embedded-AI-Deployment-Framework

A portfolio project for building, validating, benchmarking, and
packaging computer-vision models across embedded inference platforms.

> **Project status:** Proposed implementation / active development plan.
> This README describes the target architecture and staged roadmap; it
> does not imply that every backend or feature is already implemented.

## 1. Project Overview

The goal is to create a reusable deployment framework that takes a
trained model and provides a consistent path from model export to
embedded inference and performance evaluation.

The first target is NVIDIA Jetson using ONNX and TensorRT. A second
backend is planned for Qualcomm platforms using Qualcomm AI Engine
Direct (QNN), with HTP acceleration where supported by the target device
and SDK. The framework is designed around a common C++ inference
interface so that model execution can be changed without rewriting
application-level preprocessing, postprocessing, and validation logic.

The project focuses on practical embedded-AI engineering:

-   Model export and ONNX validation.
-   Runtime/backend abstraction.
-   FP32, FP16, and INT8 deployment experiments.
-   Quantization-aware evaluation and calibration workflows.
-   ARM64 build and deployment practices.
-   Accuracy, latency, throughput, and memory measurement.
-   Reproducible model artifacts and automated regression tests.

## 2. Goals and Non-Goals

### Goals

1.  Establish a repeatable PyTorch-to-ONNX export workflow.
2.  Validate ONNX models before target deployment.
3.  Provide a common C++ interface for multiple inference runtimes.
4.  Implement and benchmark a TensorRT backend on Jetson.
5.  Add a QNN backend when a supported Qualcomm device, SDK, and runtime
    are available.
6.  Compare numerical accuracy and performance across backends and
    precisions.
7.  Build automated tests for preprocessing, inference outputs, and
    deployment regressions.
8.  Document target-specific setup, limitations, and benchmark
    methodology.

### Non-Goals

-   This project is not a production-certified automotive software
    stack.
-   It does not claim AUTOSAR, ISO 26262, QNX, or Qualcomm HTP
    production experience.
-   It does not assume that a Qualcomm HTP target is available. HTP
    execution must be verified on supported hardware.
-   It does not promise identical performance across different SoCs,
    runtime versions, or model architectures.

## 3. High-Level Architecture

``` mermaid
flowchart TD
    A[Trained PyTorch Model] --> B[Export to ONNX]
    B --> C[ONNX Validation]
    C --> D[Model Metadata and Test Vectors]
    D --> E[Backend Interface]
    E --> F[NVIDIA Backend]
    E --> G[Qualcomm Backend - Planned]
    F --> H[TensorRT on Jetson]
    G --> I[QNN Runtime / HTP where supported]
    H --> J[Common Output and Benchmark Layer]
    I --> J
    J --> K[Accuracy, Latency, Throughput, Memory]
    K --> L[Reports and Versioned Artifacts]
```

### Main layers

  -----------------------------------------------------------------------
  Layer                               Responsibility
  ----------------------------------- -----------------------------------
  Model export                        Export trained model to ONNX with
                                      explicit input/output names and
                                      shapes

  Model validation                    Check graph validity, operators,
                                      shapes, dtypes, and numerical
                                      agreement

  Backend interface                   Hide runtime-specific details
                                      behind a common C++ API

  Runtime adapters                    Create and execute backend-specific
                                      inference sessions

  Pre/postprocessing                  Apply consistent input preparation
                                      and output decoding

  Benchmarking                        Measure warm-up, steady-state
                                      latency, throughput, and memory

  Validation                          Compare target outputs against a
                                      reference implementation

  Packaging                           Store model, metadata, runtime
                                      configuration, and test results
                                      together
  -----------------------------------------------------------------------

## 4. Proposed Repository Structure

``` text
cross-platform-embedded-ai/
├── README.md
├── LICENSE
├── .gitignore
├── CMakeLists.txt
├── configs/
│   ├── model.yaml
│   ├── tensorrt.yaml
│   └── qnn.yaml
├── models/
│   ├── source/
│   ├── onnx/
│   └── artifacts/
├── scripts/
│   ├── export_onnx.py
│   ├── validate_onnx.py
│   ├── benchmark.py
│   └── package_artifact.py
├── include/
│   ├── inference/
│   ├── preprocessing/
│   └── benchmarking/
├── src/
│   ├── core/
│   ├── preprocessing/
│   ├── postprocessing/
│   └── backends/
│       ├── tensorrt/
│       └── qnn/
├── tests/
│   ├── unit/
│   ├── integration/
│   ├── numerical/
│   └── test_data/
├── benchmarks/
│   ├── results/
│   └── reports/
├── docker/
├── docs/
│   ├── architecture.md
│   ├── deployment_jetson.md
│   ├── deployment_qualcomm.md
│   └── benchmark_methodology.md
└── examples/
    └── image_inference/
```

This is a proposed structure. It can be simplified initially; do not
create empty backend folders merely to make the repository look
complete.

## 5. Model Export and Validation

The export workflow should:

1.  Load a trained PyTorch checkpoint.
2.  Set the model to evaluation mode.
3.  Define representative input dimensions and preprocessing.
4.  Export to ONNX with stable input/output names.
5.  Run ONNX graph checking and shape inference where applicable.
6.  Execute reference and ONNX inference on the same test inputs.
7.  Compare outputs using absolute and relative error metrics.
8.  Record export parameters and tool versions.

Example export command (adapt the script arguments to the model):

``` bash
python scripts/export_onnx.py \
  --checkpoint models/source/model.pt \
  --output models/onnx/model.onnx \
  --height 640 \
  --width 640
```

Example ONNX validation:

``` bash
python scripts/validate_onnx.py \
  --model models/onnx/model.onnx
```

The scripts above are planned interfaces; implement and document their
actual arguments before treating these commands as executable.

### Operator and tensor compatibility checklist

-   Input/output tensor names and dimensions.
-   Static versus dynamic dimensions.
-   Tensor layout (for example NCHW or NHWC).
-   Data type and quantization parameters.
-   Supported operators and operator versions.
-   Unsupported or fallback operators.
-   Preprocessing parity between reference and target.
-   Output decoding and postprocessing parity.

## 6. Runtime Abstraction

The common interface should separate application code from
vendor-specific runtime APIs.

Illustrative C++ interface:

``` cpp
#pragma once

#include <string>
#include <vector>

struct TensorInfo {
    std::string name;
    std::vector<int64_t> shape;
    int data_type;
};

class IInferenceBackend {
public:
    virtual ~IInferenceBackend() = default;

    virtual bool loadModel(const std::string& model_path) = 0;
    virtual bool infer(
        const std::vector<float>& input,
        std::vector<float>& output
    ) = 0;

    virtual std::vector<TensorInfo> inputInfo() const = 0;
    virtual std::vector<TensorInfo> outputInfo() const = 0;
};
```

This is a starting point, not a finalized ABI. A production-quality
interface will also need explicit tensor buffers, ownership and lifetime
rules, error reporting, asynchronous execution decisions, and support
for non-FP32 input/output types.

### Planned backends

  ---------------------------------------------------------------------------
  Backend           Target                Runtime           Status
  ----------------- --------------------- ----------------- -----------------
  NVIDIA            Jetson AGX Orin       TensorRT          Initial
                                                            implementation
                                                            target

  Qualcomm          Supported             QNN; HTP if       Planned; requires
                    Snapdragon/Qualcomm   supported         compatible
                    SoC                                     hardware and SDK
  ---------------------------------------------------------------------------

Do not describe the Qualcomm backend as completed until a model has been
converted, executed on the target, and validated with recorded results.

## 7. Precision and Quantization Experiments

Evaluate precision modes independently for each supported backend.

  -----------------------------------------------------------------------
  Mode                    Purpose                 Validation required
  ----------------------- ----------------------- -----------------------
  FP32                    Reference or baseline   Baseline output and
                          where supported         performance

  FP16                    Reduced precision       Accuracy deviation and
                          inference               speed/memory change

  INT8 PTQ                Post-training           Calibration coverage
                          quantization using      and accuracy drop
                          calibration data        

  QAT                     Quantization-aware      Training configuration
                          training workflow       and target-runtime
                                                  agreement
  -----------------------------------------------------------------------

For each experiment, record:

-   Model/checkpoint version.
-   Dataset and calibration subset version.
-   Input resolution and batch size.
-   Runtime, SDK, compiler, and driver versions.
-   Precision and quantization configuration.
-   Accuracy metrics and numerical error.
-   Latency, throughput, and memory.
-   Unsupported operators, fallback behavior, and warnings.

INT8 support and calibration requirements vary by runtime and hardware.
Confirm the supported quantization scheme for the selected target
instead of assuming one configuration works everywhere.

## 8. Benchmarking Methodology

A useful benchmark must distinguish initialization and warm-up from
steady-state inference.

Recommended measurements:

-   Model load / engine creation time.
-   First-inference latency.
-   Warm-up duration and iteration count.
-   p50, p90, and p99 inference latency.
-   Throughput (frames or samples per second).
-   Peak and steady-state memory.
-   CPU utilization and accelerator utilization, where available.
-   End-to-end latency including preprocessing and postprocessing.
-   Accuracy or numerical deviation against the reference.

Run repeated trials under documented power, clock, thermal, and device
conditions. Report the input shape, batch size, precision, and runtime
versions alongside every result.

Example result table:

  ---------------------------------------------------------------------------------------
  Platform   Backend    Precision         p50       p90   Throughput    Memory   Accuracy
                                      latency   latency                        
  ---------- ---------- ----------- --------- --------- ------------ --------- ----------
  Jetson AGX TensorRT   FP16              TBD       TBD          TBD       TBD        TBD
  Orin                                                                         

  Qualcomm   QNN / HTP  INT8              TBD       TBD          TBD       TBD        TBD
  target                                                                       
  ---------------------------------------------------------------------------------------

Only populate this table with measurements collected on the named
hardware. Do not estimate or fabricate benchmark values.

## 9. Build and Run

### Prerequisites

The exact requirements depend on the target device and installed SDK.

Common development tools:

-   C++17 compiler.
-   CMake.
-   Python 3.
-   Git.
-   PyTorch and ONNX tooling for export and validation.

Target-specific requirements:

-   **Jetson:** compatible JetPack, CUDA, and TensorRT versions.
-   **Qualcomm:** supported SoC/device, matching QNN SDK/runtime, and
    target-specific deployment tools.
-   **QNX:** a licensed/available QNX development environment and target
    or supported simulator, if QNX porting is included.

Check vendor compatibility matrices before selecting versions. Do not
assume that SDKs from different platform releases are interchangeable.

### Build (illustrative)

``` bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
```

The build will only succeed after the relevant backend dependencies and
CMake targets have been implemented and configured.

### Run (illustrative)

``` bash
./build/inference_app \
  --model models/onnx/model.onnx \
  --backend tensorrt \
  --input examples/sample.jpg
```

The executable and command-line options are planned examples. Update
this section to match the actual application interface once implemented.

## 10. Automated Testing

Recommended test levels:

### Unit tests

-   Preprocessing and normalization.
-   Tensor shape and layout conversion.
-   Postprocessing and output decoding.
-   Quantization/dequantization helpers.
-   Configuration parsing and error handling.

### Numerical tests

-   PyTorch versus ONNX.
-   ONNX versus TensorRT.
-   ONNX/reference versus QNN on a supported target.
-   FP32 versus FP16/INT8 output deviation.

### Integration tests

-   Model loading and inference.
-   Invalid model/configuration handling.
-   Repeated inference and resource cleanup.
-   Multiple input shapes if dynamic shapes are supported.

### Stability tests

-   Long-duration inference.
-   Memory growth and resource leaks.
-   Recovery from invalid inputs and runtime errors.
-   Thread-safety tests if concurrent execution is supported.

Use tolerances appropriate to the model and precision. A single
universal tolerance is not suitable for every output type or
quantization mode.

## 11. Reproducible Artifacts

A deployable artifact should include more than the compiled model.

Suggested package contents:

``` text
artifact/
├── model.onnx
├── compiled_engine_or_context/
├── model_metadata.json
├── preprocessing.json
├── runtime_config.json
├── version_manifest.json
├── validation_report.json
└── benchmark_report.json
```

The manifest should record model and artifact hashes, source revision,
export parameters, runtime/SDK versions, target hardware, precision, and
build timestamp. Store only files that are actually required by the
selected backend.

## 12. Development Roadmap

The following is a proposed 90-day learning and implementation plan.
Adjust it to hardware access and available weekly time.

  ----------------------------------------------------------------------------
  Phase                         Timeline Focus                Deliverable
  ---------------- --------------------- -------------------- ----------------
  1                           Days 1--20 ONNX export, graph   Reproducible
                                         inspection, operator export and
                                         compatibility,       numerical
                                         tensor layouts       validation

  2                          Days 21--35 FP32/FP16/INT8       Precision
                                         concepts, PTQ        comparison
                                         calibration, QAT     report on an
                                         fundamentals         available
                                                              backend

  3                          Days 36--50 Embedded C++,        Robust C++
                                         Linux/QNX concepts,  inference
                                         threads, IPC, memory application; QNX
                                         ownership            port only if
                                                              environment is
                                                              available

  4                          Days 51--65 Runtime profiling,   Benchmark
                                         CPU/accelerator      harness and
                                         execution, memory    profiling report
                                         and latency          

  5                          Days 66--80 CMake, ARM64         Reproducible
                                         cross-compilation,   target build and
                                         packaging, CI        versioned
                                         validation           artifacts

  6                          Days 81--90 Stability, error     Demonstrable
                                         handling, regression end-to-end
                                         testing,             release
                                         documentation        candidate
  ----------------------------------------------------------------------------

### Suggested weekly allocation

For a schedule of approximately 30--32 hours per week:

-   QNN and platform deployment: 8 hours.
-   Embedded C++ / QNX concepts: 6 hours.
-   Quantization and model validation: 5 hours.
-   Implementation and integration: 10 hours.
-   Tests and documentation: 3 hours.

If less time is available, prioritize a working Jetson path, ONNX
numerical validation, benchmark automation, and a clear QNN feasibility
study over superficial coverage of every platform.

## 13. Demonstration Plan

A credible portfolio demonstration should show:

1.  A trained model exported to ONNX.
2.  Automated validation against the source framework.
3.  A working Jetson/TensorRT inference path.
4.  A common application interface independent of the runtime.
5.  FP16 and, if supported, INT8 accuracy/performance comparisons.
6.  A benchmark report with reproducible conditions.
7.  Automated tests and a versioned deployment package.
8.  A Qualcomm/QNN result only if executed on supported hardware.

A short demo video can show model loading, inference, measured latency,
and the benchmark report. Include device and software versions so that
results can be reproduced.

## 14. Resume Evidence

Once the work is implemented and measured, describe it using concrete
evidence, for example:

-   Built a C++ inference abstraction to deploy ONNX models across
    embedded inference runtimes.
-   Implemented TensorRT deployment on Jetson and automated numerical
    validation against a reference model.
-   Benchmarked FP32/FP16/INT8 configurations, reporting accuracy
    deviation, latency percentiles, throughput, and memory.
-   Added reproducible model packaging and automated regression tests.

Use only the statements that match completed work. Keep Qualcomm QNN,
HTP, and QNX as "learning," "prototype," or "implemented" according to
the actual level of validation.

## 15. References

-   [ONNX documentation](https://onnx.ai/)
-   [NVIDIA TensorRT
    documentation](https://docs.nvidia.com/deeplearning/tensorrt/)
-   [Qualcomm developer documentation](https://docs.qualcomm.com/)
-   [QNX developer resources](https://www.qnx.com/developers/)

Always consult the documentation for the exact SDK, runtime, hardware,
and operating-system versions being used.

## 16. Current Status Checklist

Update this checklist as implementation progresses.

-   [ ] Select and document the baseline model and dataset.
-   [ ] Implement PyTorch-to-ONNX export.
-   [ ] Implement ONNX graph and numerical validation.
-   [ ] Define and test the C++ backend interface.
-   [ ] Implement TensorRT backend on Jetson.
-   [ ] Add preprocessing and postprocessing parity tests.
-   [ ] Implement benchmark collection and report generation.
-   [ ] Evaluate FP16.
-   [ ] Evaluate INT8 PTQ with a documented calibration set.
-   [ ] Investigate QNN operator support and conversion workflow.
-   [ ] Execute QNN inference on supported Qualcomm hardware.
-   [ ] Add ARM64 cross-compilation and packaging.
-   [ ] Add stability and regression tests.
-   [ ] Document actual results, limitations, and reproducibility steps.

------------------------------------------------------------------------

**Principle:** prioritize measured, reproducible deployment results over
a long list of claimed platform integrations.
