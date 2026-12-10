// TensorRT backend implementation.
//
// Written against the name-based I/O API (TensorRT 8.5+, including 10.x as
// shipped with JetPack 6). Build with -DENABLE_TENSORRT=ON on a machine with
// CUDA + TensorRT; it is not compiled in the default (SDK-free) configuration.

#include "backends/tensorrt/tensorrt_backend.hpp"

#include <NvInfer.h>
#include <NvOnnxParser.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>

namespace fs = std::filesystem;

namespace edgeai {

// ---------------------------------------------------------------------------
// Logger
// ---------------------------------------------------------------------------
class TrtLogger final : public nvinfer1::ILogger {
public:
    explicit TrtLogger(bool verbose) : verbose_(verbose) {}
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING || (verbose_ && severity <= Severity::kINFO)) {
            const char* tag = severity <= Severity::kERROR ? "E" : severity == Severity::kWARNING ? "W" : "I";
            std::fprintf(stderr, "[TRT][%s] %s\n", tag, msg);
        }
    }
    void setVerbose(bool v) { verbose_ = v; }

private:
    bool verbose_;
};

namespace {

#define EDGEAI_CUDA_CHECK(expr)                                                                   \
    do {                                                                                          \
        cudaError_t _e = (expr);                                                                  \
        if (_e != cudaSuccess)                                                                    \
            return Status::Error(std::string(#expr " failed: ") + cudaGetErrorString(_e));         \
    } while (0)

DataType fromTrt(nvinfer1::DataType t) {
    switch (t) {
        case nvinfer1::DataType::kFLOAT: return DataType::kFloat32;
        case nvinfer1::DataType::kHALF: return DataType::kFloat16;
        case nvinfer1::DataType::kINT8: return DataType::kInt8;
        case nvinfer1::DataType::kINT32: return DataType::kInt32;
        case nvinfer1::DataType::kBOOL: return DataType::kBool;
        case nvinfer1::DataType::kUINT8: return DataType::kUInt8;
#if NV_TENSORRT_MAJOR >= 10
        case nvinfer1::DataType::kINT64: return DataType::kInt64;
#endif
        default: return DataType::kUnknown;
    }
}

std::vector<int64_t> toVec(const nvinfer1::Dims& d) {
    return std::vector<int64_t>(d.d, d.d + d.nbDims);
}

nvinfer1::Dims pinDynamic(nvinfer1::Dims d) {
    for (int i = 0; i < d.nbDims; ++i)
        if (d.d[i] < 0) d.d[i] = 1;
    return d;
}

bool endsWith(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

bool readFile(const std::string& path, std::vector<char>& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    out.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    return !out.empty();
}

// Implicit-quantization INT8 calibrator. Deprecated from TensorRT 10 in favour
// of explicit Q/DQ models, but still supported and useful for PTQ experiments.
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
class EntropyCalibrator final : public nvinfer1::IInt8EntropyCalibrator2 {
public:
    EntropyCalibrator(std::vector<std::string> files, std::size_t input_elems, std::string cache_path)
        : files_(std::move(files)), elems_(input_elems), cache_path_(std::move(cache_path)) {
        if (cudaMalloc(&d_buf_, elems_ * sizeof(float)) != cudaSuccess) d_buf_ = nullptr;
    }
    ~EntropyCalibrator() override {
        if (d_buf_) cudaFree(d_buf_);
    }
    int32_t getBatchSize() const noexcept override { return 1; }

    bool getBatch(void* bindings[], const char* /*names*/[], int32_t nb) noexcept override {
        if (!d_buf_ || next_ >= files_.size() || nb != 1) return false;
        std::vector<float> host(elems_);
        std::ifstream f(files_[next_++], std::ios::binary);
        f.read(reinterpret_cast<char*>(host.data()), static_cast<std::streamsize>(elems_ * sizeof(float)));
        if (f.gcount() != static_cast<std::streamsize>(elems_ * sizeof(float))) {
            std::fprintf(stderr, "[TRT][E] calibration file %s has the wrong size\n", files_[next_ - 1].c_str());
            return false;
        }
        if (cudaMemcpy(d_buf_, host.data(), elems_ * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
            return false;
        bindings[0] = d_buf_;
        return true;
    }

    const void* readCalibrationCache(std::size_t& length) noexcept override {
        cache_.clear();
        if (!cache_path_.empty()) readFile(cache_path_, cache_);
        length = cache_.size();
        return cache_.empty() ? nullptr : cache_.data();
    }

    void writeCalibrationCache(const void* data, std::size_t length) noexcept override {
        if (cache_path_.empty()) return;
        std::ofstream(cache_path_, std::ios::binary).write(static_cast<const char*>(data),
                                                          static_cast<std::streamsize>(length));
    }

private:
    std::vector<std::string> files_;
    std::size_t elems_;
    std::string cache_path_;
    std::size_t next_ = 0;
    void* d_buf_ = nullptr;
    std::vector<char> cache_;
};
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

}  // namespace

// ---------------------------------------------------------------------------
// TensorRTBackend
// ---------------------------------------------------------------------------
TensorRTBackend::TensorRTBackend() : logger_(std::make_unique<TrtLogger>(false)) {}

TensorRTBackend::~TensorRTBackend() { release(); }

void TensorRTBackend::release() {
    if (d_input_) cudaFree(d_input_);
    if (d_output_) cudaFree(d_output_);
    if (stream_) cudaStreamDestroy(stream_);
    d_input_ = d_output_ = nullptr;
    stream_ = nullptr;
    context_.reset();
    engine_.reset();
    runtime_.reset();
}

Status TensorRTBackend::buildFromOnnx(const std::string& onnx_path, const BackendOptions& opt,
                                      std::vector<char>& plan) {
    using namespace nvinfer1;
    std::unique_ptr<IBuilder> builder(createInferBuilder(*logger_));
    if (!builder) return Status::Error("createInferBuilder failed");

#if NV_TENSORRT_MAJOR >= 10
    const uint32_t flags = 0;  // explicit batch is the only mode in TensorRT 10
#else
    const uint32_t flags = 1U << static_cast<uint32_t>(NetworkDefinitionCreationFlag::kEXPLICIT_BATCH);
#endif
    std::unique_ptr<INetworkDefinition> network(builder->createNetworkV2(flags));
    std::unique_ptr<nvonnxparser::IParser> parser(nvonnxparser::createParser(*network, *logger_));
    if (!parser->parseFromFile(onnx_path.c_str(), static_cast<int>(ILogger::Severity::kWARNING))) {
        std::ostringstream os;
        os << "ONNX parse failed:";
        for (int32_t i = 0; i < parser->getNbErrors(); ++i) os << "\n  " << parser->getError(i)->desc();
        return Status::Error(os.str());
    }

    std::unique_ptr<IBuilderConfig> config(builder->createBuilderConfig());
    config->setMemoryPoolLimit(MemoryPoolType::kWORKSPACE, opt.workspace_bytes);

    // Pin dynamic dims to 1 with a single optimisation profile.
    bool dynamic = false;
    IOptimizationProfile* profile = builder->createOptimizationProfile();
    for (int32_t i = 0; i < network->getNbInputs(); ++i) {
        ITensor* in = network->getInput(i);
        Dims d = in->getDimensions();
        if (std::any_of(d.d, d.d + d.nbDims, [](int64_t v) { return v < 0; })) {
            dynamic = true;
            Dims p = pinDynamic(d);
            profile->setDimensions(in->getName(), OptProfileSelector::kMIN, p);
            profile->setDimensions(in->getName(), OptProfileSelector::kOPT, p);
            profile->setDimensions(in->getName(), OptProfileSelector::kMAX, p);
        }
    }
    if (dynamic) config->addOptimizationProfile(profile);

    std::unique_ptr<EntropyCalibrator> calibrator;
    switch (opt.precision) {
        case Precision::kFP32:
            break;
        case Precision::kFP16:
            config->setFlag(BuilderFlag::kFP16);
            break;
        case Precision::kINT8: {
            config->setFlag(BuilderFlag::kINT8);
            config->setFlag(BuilderFlag::kFP16);  // allow FP16 for layers without INT8 kernels
            if (opt.calibration_dir.empty()) {
                std::fprintf(stderr, "[TRT][W] INT8 without calibration_dir: the ONNX model must contain Q/DQ nodes\n");
                break;
            }
            if (network->getNbInputs() != 1) return Status::Error("INT8 calibrator supports one input");
            Dims d = pinDynamic(network->getInput(0)->getDimensions());
            std::size_t elems = 1;
            for (int i = 0; i < d.nbDims; ++i) elems *= static_cast<std::size_t>(d.d[i]);
            std::vector<std::string> files;
            for (const auto& e : fs::directory_iterator(opt.calibration_dir))
                if (e.path().extension() == ".f32") files.push_back(e.path().string());
            std::sort(files.begin(), files.end());
            if (files.empty()) return Status::Error("no *.f32 calibration tensors in " + opt.calibration_dir);
            calibrator = std::make_unique<EntropyCalibrator>(files, elems, opt.calibration_cache);
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
            config->setInt8Calibrator(calibrator.get());
            if (dynamic) config->setCalibrationProfile(profile);
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
            break;
        }
    }

    if (opt.dla_core >= 0) {
        if (builder->getNbDLACores() == 0) return Status::Error("dla_core requested but no DLA cores available");
        config->setDefaultDeviceType(DeviceType::kDLA);
        config->setDLACore(opt.dla_core);
        config->setFlag(BuilderFlag::kGPU_FALLBACK);
    }

    std::unique_ptr<IHostMemory> serialized(builder->buildSerializedNetwork(*network, *config));
    if (!serialized || serialized->size() == 0) return Status::Error("engine build failed (see TensorRT log)");
    const char* p = static_cast<const char*>(serialized->data());
    plan.assign(p, p + serialized->size());
    return Status::Ok();
}

Status TensorRTBackend::loadModel(const std::string& model_path, const BackendOptions& options) {
    if (engine_) return Status::Error("model already loaded; create a new backend instance");
    options_ = options;
    logger_->setVerbose(options.verbose);
    EDGEAI_CUDA_CHECK(cudaSetDevice(options.device_id));

    std::vector<char> plan;
    const bool is_engine = endsWith(model_path, ".engine") || endsWith(model_path, ".plan");
    if (is_engine) {
        if (!readFile(model_path, plan)) return Status::Error("cannot read engine " + model_path);
    } else if (!options.cache_path.empty() && fs::exists(options.cache_path)) {
        std::fprintf(stderr, "[TRT][I] using cached engine %s\n", options.cache_path.c_str());
        if (!readFile(options.cache_path, plan)) return Status::Error("cannot read cache " + options.cache_path);
    } else {
        Status s = buildFromOnnx(model_path, options, plan);
        if (!s) return s;
        if (!options.cache_path.empty()) {
            fs::path cp(options.cache_path);
            if (cp.has_parent_path()) fs::create_directories(cp.parent_path());
            std::ofstream(options.cache_path, std::ios::binary)
                .write(plan.data(), static_cast<std::streamsize>(plan.size()));
        }
    }

    runtime_.reset(nvinfer1::createInferRuntime(*logger_));
    if (!runtime_) return Status::Error("createInferRuntime failed");
    if (options.dla_core >= 0) runtime_->setDLACore(options.dla_core);
    engine_.reset(runtime_->deserializeCudaEngine(plan.data(), plan.size()));
    if (!engine_)
        return Status::Error("engine deserialization failed (engine built for another device/TensorRT version?)");
    return setupContext();
}

Status TensorRTBackend::setupContext() {
    using namespace nvinfer1;
    context_.reset(engine_->createExecutionContext());
    if (!context_) return Status::Error("createExecutionContext failed");

    inputs_.clear();
    outputs_.clear();
    std::string in_name, out_name;
    for (int32_t i = 0; i < engine_->getNbIOTensors(); ++i) {
        const char* name = engine_->getIOTensorName(i);
        if (engine_->getTensorIOMode(name) == TensorIOMode::kINPUT) {
            Dims d = engine_->getTensorShape(name);
            if (std::any_of(d.d, d.d + d.nbDims, [](int64_t v) { return v < 0; })) {
                if (!context_->setInputShape(name, pinDynamic(d)))
                    return Status::Error(std::string("setInputShape failed for ") + name);
            }
            inputs_.push_back({name, toVec(context_->getTensorShape(name)), fromTrt(engine_->getTensorDataType(name))});
            in_name = name;
        }
    }
    for (int32_t i = 0; i < engine_->getNbIOTensors(); ++i) {
        const char* name = engine_->getIOTensorName(i);
        if (engine_->getTensorIOMode(name) == TensorIOMode::kOUTPUT) {
            outputs_.push_back({name, toVec(context_->getTensorShape(name)), fromTrt(engine_->getTensorDataType(name))});
            out_name = name;
        }
    }
    if (inputs_.size() != 1 || outputs_.size() != 1)
        return Status::Error("v0 interface supports exactly one input and one output tensor");
    if (inputs_[0].data_type != DataType::kFloat32 || outputs_[0].data_type != DataType::kFloat32)
        return Status::Error("v0 interface requires float32 I/O tensors");

    input_bytes_ = static_cast<std::size_t>(inputs_[0].elementCount()) * sizeof(float);
    output_bytes_ = static_cast<std::size_t>(outputs_[0].elementCount()) * sizeof(float);
    EDGEAI_CUDA_CHECK(cudaStreamCreate(&stream_));
    EDGEAI_CUDA_CHECK(cudaMalloc(&d_input_, input_bytes_));
    EDGEAI_CUDA_CHECK(cudaMalloc(&d_output_, output_bytes_));
    if (!context_->setTensorAddress(in_name.c_str(), d_input_) ||
        !context_->setTensorAddress(out_name.c_str(), d_output_))
        return Status::Error("setTensorAddress failed");
    return Status::Ok();
}

Status TensorRTBackend::infer(const std::vector<float>& input, std::vector<float>& output) {
    if (!context_) return Status::Error("no model loaded");
    if (input.size() * sizeof(float) != input_bytes_) {
        return Status::Error("input has " + std::to_string(input.size()) + " elements, expected " +
                             std::to_string(input_bytes_ / sizeof(float)) + " " + inputs_[0].shapeString());
    }
    output.resize(output_bytes_ / sizeof(float));
    EDGEAI_CUDA_CHECK(cudaMemcpyAsync(d_input_, input.data(), input_bytes_, cudaMemcpyHostToDevice, stream_));
    if (!context_->enqueueV3(stream_)) return Status::Error("enqueueV3 failed");
    EDGEAI_CUDA_CHECK(cudaMemcpyAsync(output.data(), d_output_, output_bytes_, cudaMemcpyDeviceToHost, stream_));
    EDGEAI_CUDA_CHECK(cudaStreamSynchronize(stream_));
    return Status::Ok();
}

int64_t TensorRTBackend::deviceMemoryBytes() const {
    if (!engine_) return -1;
#if NV_TENSORRT_MAJOR > 10 || (NV_TENSORRT_MAJOR == 10 && NV_TENSORRT_MINOR >= 1)
    const int64_t activations = engine_->getDeviceMemorySizeV2();
#else
    const int64_t activations = static_cast<int64_t>(engine_->getDeviceMemorySize());
#endif
    return activations + static_cast<int64_t>(input_bytes_ + output_bytes_);
}

}  // namespace edgeai
