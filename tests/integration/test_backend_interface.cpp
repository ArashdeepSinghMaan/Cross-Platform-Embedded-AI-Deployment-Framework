// Integration tests of the backend contract using a mock backend, so that the
// application-side code paths (factory, load, repeated inference, error
// handling) are exercised without any vendor SDK.

#include <memory>

#include "inference/backend_factory.hpp"
#include "postprocessing/classification.hpp"
#include "preprocessing/image.hpp"
#include "test_framework.hpp"

using namespace edgeai;

namespace {

// y[k] = sum of channel k of a 1x3xHxW input; output shape [1, 3].
class MockBackend final : public IInferenceBackend {
public:
    static int live_instances;
    MockBackend() { ++live_instances; }
    ~MockBackend() override { --live_instances; }

    std::string name() const override { return "mock"; }
    Status loadModel(const std::string& path, const BackendOptions& opt) override {
        if (loaded_) return Status::Error("already loaded");
        if (path.empty() || path == "missing.onnx") return Status::Error("cannot open model");
        if (opt.precision == Precision::kINT8 && opt.calibration_dir.empty())
            return Status::Error("int8 requires calibration data");
        loaded_ = true;
        return Status::Ok();
    }
    Status infer(const std::vector<float>& in, std::vector<float>& out) override {
        if (!loaded_) return Status::Error("no model loaded");
        if (static_cast<int64_t>(in.size()) != input_.elementCount()) return Status::Error("bad input size");
        out.assign(3, 0.0f);
        const std::size_t plane = in.size() / 3;
        for (std::size_t c = 0; c < 3; ++c)
            for (std::size_t i = 0; i < plane; ++i) out[c] += in[c * plane + i];
        ++calls;
        return Status::Ok();
    }
    std::vector<TensorInfo> inputInfo() const override { return {input_}; }
    std::vector<TensorInfo> outputInfo() const override { return {{"y", {1, 3}, DataType::kFloat32}}; }

    int calls = 0;

private:
    bool loaded_ = false;
    TensorInfo input_{"x", {1, 3, 4, 4}, DataType::kFloat32};
};
int MockBackend::live_instances = 0;

}  // namespace

TEST(factory_registration) {
    registerBuiltinBackends();
    registerBackend("mock", [] { return std::make_unique<MockBackend>(); });
    auto names = availableBackends();
    bool found = false;
    for (auto& n : names) found |= (n == "mock");
    CHECK(found);
    CHECK(createBackend("definitely_not_a_backend") == nullptr);
}

TEST(load_errors_are_reported_not_thrown) {
    auto b = createBackend("mock");
    CHECK(b != nullptr);
    CHECK(!b->loadModel("missing.onnx", {}).ok());
    BackendOptions int8;
    int8.precision = Precision::kINT8;
    CHECK(!b->loadModel("model.onnx", int8).ok());
    std::vector<float> out;
    CHECK(!b->infer(std::vector<float>(48), out).ok());  // not loaded
}

TEST(end_to_end_pipeline) {
    auto b = createBackend("mock");
    CHECK(b->loadModel("model.onnx", {}).ok());
    CHECK(!b->loadModel("model.onnx", {}).ok());  // single load per instance

    const auto in = b->inputInfo().at(0);
    Image img{8, 8, 3, std::vector<uint8_t>(8 * 8 * 3)};
    for (std::size_t i = 0; i < img.data.size(); i += 3) {
        img.data[i] = 255;  // red image
    }
    PreprocessConfig cfg;
    cfg.target_height = static_cast<int>(in.shape[2]);
    cfg.target_width = static_cast<int>(in.shape[3]);
    cfg.mean = {0, 0, 0};
    cfg.std = {1, 1, 1};
    std::vector<float> x, y;
    CHECK(preprocessToNCHW(img, cfg, x).ok());
    CHECK(b->infer(x, y).ok());
    CHECK(topK(softmax(y), 1).at(0).index == 0);  // red channel dominates
    CHECK_NEAR(y[0], 16.0, 1e-5);
}

TEST(repeated_inference_is_deterministic_and_bounded) {
    auto b = createBackend("mock");
    CHECK(b->loadModel("model.onnx", {}).ok());
    std::vector<float> x(48, 0.5f), first, y;
    CHECK(b->infer(x, first).ok());
    for (int i = 0; i < 10000; ++i) {
        CHECK(b->infer(x, y).ok());
        if (y != first) { CHECK(y == first); break; }
    }
    CHECK(y.capacity() < 64);  // output buffer is reused, not grown
}

TEST(invalid_input_then_recovery) {
    auto b = createBackend("mock");
    CHECK(b->loadModel("model.onnx", {}).ok());
    std::vector<float> y;
    CHECK(!b->infer(std::vector<float>(7), y).ok());
    CHECK(b->infer(std::vector<float>(48, 1.0f), y).ok());  // still usable after an error
}

TEST(resource_cleanup) {
    const int before = MockBackend::live_instances;
    {
        auto a = createBackend("mock");
        auto c = createBackend("mock");
        CHECK(MockBackend::live_instances == before + 2);
    }
    CHECK(MockBackend::live_instances == before);
}

EDGEAI_TEST_MAIN()
