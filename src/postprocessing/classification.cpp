#include "postprocessing/classification.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace edgeai {

std::vector<float> softmax(const std::vector<float>& logits) {
    std::vector<float> p(logits.size());
    if (logits.empty()) return p;
    const float m = *std::max_element(logits.begin(), logits.end());
    double sum = 0.0;
    for (std::size_t i = 0; i < logits.size(); ++i) {
        p[i] = std::exp(logits[i] - m);
        sum += p[i];
    }
    for (float& v : p) v = static_cast<float>(v / sum);
    return p;
}

std::vector<ClassScore> topK(const std::vector<float>& scores, std::size_t k) {
    std::vector<int> idx(scores.size());
    std::iota(idx.begin(), idx.end(), 0);
    k = std::min(k, scores.size());
    std::partial_sort(idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(k), idx.end(), [&](int a, int b) {
        return scores[a] > scores[b] || (scores[a] == scores[b] && a < b);
    });
    std::vector<ClassScore> out;
    out.reserve(k);
    for (std::size_t i = 0; i < k; ++i) out.push_back({idx[i], scores[idx[i]]});
    return out;
}

}  // namespace edgeai
