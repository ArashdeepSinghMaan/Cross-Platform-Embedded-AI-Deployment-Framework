# Deployment: Qualcomm (QNN / HTP) — feasibility study

**Status: planned. No QNN backend code exists in this repository.** In line with
the project rule, there is no empty `src/backends/qnn/` folder; code is added
only when a model has been converted and executed on a supported target.

## Questions to answer before writing code

| Question | Answer (fill in) |
|---|---|
| Which device and SoC do I have access to? | |
| OS on the target (Android / Linux / QNX)? | |
| Does that SoC expose an HTP (Hexagon NPU) backend in the QNN SDK? | |
| Exact QNN / QAIRT SDK version, and is it compatible with the device firmware? | |
| Which backends work on the device (CPU, GPU, HTP)? | |
| Does the converter accept `models/onnx/model.onnx` without unsupported ops? | |
| Quantization scheme required by HTP for this model (bit widths, per-channel)? | |
| How are inputs/outputs laid out and typed in the converted model? | |

Check every answer against Qualcomm's documentation **for your SDK version**;
the tool names, flags and supported ops change between releases.

## Planned workflow

1. **Conversion on the host:** ONNX → QNN model using the SDK's ONNX converter,
   first unquantized (to check operator support), then quantized with a
   calibration input list produced by `scripts/make_calibration_set.py`
   (same preprocessing as validation).
2. **Model library / context binary:** compile for the target architecture and
   produce a context binary for the HTP backend where supported.
3. **Run on the target with the SDK's sample runner** using the raw `.f32`
   inputs from `model.reference.npz` (written as files), and compare against
   the PyTorch reference, as `tests/numerical` does for TensorRT.
4. **Only then** add `src/backends/qnn/qnn_backend.{hpp,cpp}` implementing
   `IInferenceBackend` (load backend library + context, graph execute), gated by
   a CMake option `ENABLE_QNN`, and register it in `registerBuiltinBackends()`.
5. Extend the interface for quantized I/O if the HTP graph keeps uint8/uint16
   inputs/outputs (see architecture.md, limitation 3).

## What to record

Everything in `configs/qnn.yaml`, plus: converter command lines, quantization
encodings, ops that fell back off the HTP, and per-precision accuracy vs the
FP32 reference.

## How to describe it until it's done

"Investigated QNN conversion workflow and operator support" is accurate
after step 1. "Implemented QNN/HTP deployment" is accurate only after steps 3–4
have produced recorded, validated results on hardware.
