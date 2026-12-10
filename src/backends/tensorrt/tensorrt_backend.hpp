#pragma once

#include <memory>
#include <string>
#include <vector>

#include "inference/backend.hpp"

// Forward declarations keep TensorRT/CUDA headers out of the public interface.
namespace nvinfer1 {
class IRuntime;
class ICudaEngine;
class IExecutionContext;
}  // namespace nvinfer1
struct CUstream_st;

namespace edgeai {

class TrtLogger;

/// TensorRT backend (TensorRT >= 8.5, name-based I/O API; tested target: Jetson / JetPack).
///
/// loadModel() accepts:
///   * *.engine / *.plan   a serialized engine built for THIS device + TensorRT version
///   * *.onnx              parsed and built with the requested precision; if
///                         options.cache_path is set the engine is cached there and
///                         reused on the next run (delete it when the model,
///                         precision or TensorRT version changes)
///
/// Dynamic dimensions are pinned to 1 (single optimisation profile). I/O tensors
/// must be float32; with FP16/INT8 builds TensorRT keeps float32 I/O by default.
class TensorRTBackend final : public IInferenceBackend {
public:
    TensorRTBackend();
    ~TensorRTBackend() override;
    TensorRTBackend(const TensorRTBackend&) = delete;
    TensorRTBackend& operator=(const TensorRTBackend&) = delete;

    std::string name() const override { return "tensorrt"; }
    Status loadModel(const std::string& model_path, const BackendOptions& options) override;
    Status infer(const std::vector<float>& input, std::vector<float>& output) override;
    std::vector<TensorInfo> inputInfo() const override { return inputs_; }
    std::vector<TensorInfo> outputInfo() const override { return outputs_; }
    int64_t deviceMemoryBytes() const override;

private:
    Status buildFromOnnx(const std::string& onnx_path, const BackendOptions& opt, std::vector<char>& plan);
    Status setupContext();
    void release();

    std::unique_ptr<TrtLogger> logger_;
    // Declaration order matters: destroyed context -> engine -> runtime.
    std::unique_ptr<nvinfer1::IRuntime> runtime_;
    std::unique_ptr<nvinfer1::ICudaEngine> engine_;
    std::unique_ptr<nvinfer1::IExecutionContext> context_;

    CUstream_st* stream_ = nullptr;
    void* d_input_ = nullptr;
    void* d_output_ = nullptr;
    std::size_t input_bytes_ = 0;
    std::size_t output_bytes_ = 0;
    std::vector<TensorInfo> inputs_;
    std::vector<TensorInfo> outputs_;
    BackendOptions options_;
};

}  // namespace edgeai
