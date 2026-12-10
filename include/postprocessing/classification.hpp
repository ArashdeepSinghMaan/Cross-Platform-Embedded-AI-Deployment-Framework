#pragma once

#include <cstddef>
#include <vector>

namespace edgeai {

struct ClassScore {
    int index = -1;
    float score = 0.0f;
};

/// Numerically stable softmax.
std::vector<float> softmax(const std::vector<float>& logits);

/// Top-k entries by score, highest first; ties broken by lower index.
std::vector<ClassScore> topK(const std::vector<float>& scores, std::size_t k);

}  // namespace edgeai
