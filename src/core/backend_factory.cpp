#include "inference/backend_factory.hpp"

#include <algorithm>
#include <map>
#include <mutex>

#ifdef EDGEAI_WITH_TENSORRT
#include "backends/tensorrt/tensorrt_backend.hpp"
#endif

namespace edgeai {
namespace {

std::mutex& registryMutex() {
    static std::mutex m;
    return m;
}

std::map<std::string, BackendCreator>& registry() {
    static std::map<std::string, BackendCreator> r;
    return r;
}

}  // namespace

void registerBackend(const std::string& name, BackendCreator creator) {
    std::lock_guard<std::mutex> lock(registryMutex());
    registry()[name] = std::move(creator);
}

std::unique_ptr<IInferenceBackend> createBackend(const std::string& name) {
    BackendCreator creator;
    {
        std::lock_guard<std::mutex> lock(registryMutex());
        auto it = registry().find(name);
        if (it == registry().end()) return nullptr;
        creator = it->second;
    }
    return creator();
}

std::vector<std::string> availableBackends() {
    std::lock_guard<std::mutex> lock(registryMutex());
    std::vector<std::string> names;
    for (const auto& kv : registry()) names.push_back(kv.first);
    return names;  // std::map keeps them sorted
}

void registerBuiltinBackends() {
#ifdef EDGEAI_WITH_TENSORRT
    registerBackend("tensorrt", [] { return std::make_unique<TensorRTBackend>(); });
#endif
    // QNN: not implemented. Register it here only once it has been converted,
    // executed and validated on supported Qualcomm hardware.
}

}  // namespace edgeai
