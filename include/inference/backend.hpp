#pragma once

#include <memory>
#include <string>
#include <vector>

#include "inference/types.hpp"

namespace edgeai {

/// Options shared by all backends. A backend ignores options it does not support
/// and reports that through Status or log output, never silently changing precision.
struct BackendOptions {
    Precision precision = Precision::kFP32;
    int device_id = 0;
    /// Where a compiled engine/context is cached. Empty = do not cache.
    std::string cache_path;
    std::size_t workspace_bytes = std::size_t{1} << 30;
    /// TensorRT: -1 = GPU only, >= 0 = DLA core with GPU fallback.
    int dla_core = -1;
    /// INT8 calibration: directory of raw float32 tensors (*.f32) in the model's input shape.
    std::string calibration_dir;
    std::string calibration_cache;
    bool verbose = false;
};

/// Common inference interface.
///
/// Current contract (v0, deliberately narrow):
///   * one input tensor and one output tensor
///   * host-side FP32 buffers in the layout reported by inputInfo()/outputInfo()
///   * synchronous execution; an instance is NOT thread-safe — use one per thread
///
/// Planned extensions (see docs/architecture.md): multiple I/O tensors,
/// device-resident buffers, non-FP32 I/O types, async execution.
class IInferenceBackend {
public:
    virtual ~IInferenceBackend() = default;

    /// Short identifier, e.g. "tensorrt".
    virtual std::string name() const = 0;

    /// Load (and if needed compile) a model. May be called once per instance.
    virtual Status loadModel(const std::string& model_path, const BackendOptions& options) = 0;

    /// Run inference. `output` is resized to the output element count.
    virtual Status infer(const std::vector<float>& input, std::vector<float>& output) = 0;

    virtual std::vector<TensorInfo> inputInfo() const = 0;
    virtual std::vector<TensorInfo> outputInfo() const = 0;

    /// Device memory currently used by this backend in bytes, or -1 if unknown.
    virtual int64_t deviceMemoryBytes() const { return -1; }
};

}  // namespace edgeai
