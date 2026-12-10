#pragma once

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "inference/backend.hpp"

namespace edgeai {

using BackendCreator = std::function<std::unique_ptr<IInferenceBackend>()>;

/// Register a backend under `name`. Backends compiled into the binary register
/// themselves in registerBuiltinBackends(); tests may register mocks.
void registerBackend(const std::string& name, BackendCreator creator);

/// Returns nullptr if no backend with this name was compiled in.
std::unique_ptr<IInferenceBackend> createBackend(const std::string& name);

/// Names of all registered backends, sorted.
std::vector<std::string> availableBackends();

/// Registers every backend enabled at configure time (e.g. -DENABLE_TENSORRT=ON).
/// Safe to call more than once.
void registerBuiltinBackends();

}  // namespace edgeai
