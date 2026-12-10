#include "postprocessing/classification.hpp"
#include "test_framework.hpp"

using namespace edgeai;

TEST(softmax_sums_to_one) {
    auto p = softmax({1.0f, 2.0f, 3.0f});
    CHECK_NEAR(p[0] + p[1] + p[2], 1.0, 1e-6);
    CHECK_NEAR(p[2], 0.66524096, 1e-6);
}

TEST(softmax_is_stable_for_large_logits) {
    auto p = softmax({1000.0f, 1000.0f});
    CHECK_NEAR(p[0], 0.5, 1e-6);
    CHECK_NEAR(p[1], 0.5, 1e-6);
}

TEST(softmax_empty) { CHECK(softmax({}).empty()); }

TEST(topk_order_and_ties) {
    auto t = topK({0.1f, 0.7f, 0.7f, 0.05f, 0.3f}, 3);
    CHECK(t.size() == 3);
    CHECK(t[0].index == 1 && t[1].index == 2 && t[2].index == 4);
}

TEST(topk_k_larger_than_size) { CHECK(topK({1.0f, 2.0f}, 10).size() == 2); }

EDGEAI_TEST_MAIN()
