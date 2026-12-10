#include "benchmarking/latency_stats.hpp"
#include "test_framework.hpp"

using namespace edgeai;

// Expected values computed with numpy.percentile (linear interpolation).
TEST(percentiles_match_numpy) {
    LatencyStats s;
    for (double v : {5.0, 1.0, 4.0, 2.0, 3.0, 10.0, 7.0, 6.0, 9.0, 8.0}) s.add(v);
    CHECK_NEAR(s.percentile(50), 5.5, 1e-12);
    CHECK_NEAR(s.percentile(90), 9.1, 1e-12);
    CHECK_NEAR(s.percentile(99), 9.91, 1e-12);
    CHECK_NEAR(s.percentile(0), 1.0, 1e-12);
    CHECK_NEAR(s.percentile(100), 10.0, 1e-12);
}

TEST(summary) {
    LatencyStats s;
    for (double v : {2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0}) s.add(v);
    auto r = s.summarize();
    CHECK(r.count == 8);
    CHECK_NEAR(r.mean, 5.0, 1e-12);
    CHECK_NEAR(r.std, 2.0, 1e-12);  // population std
    CHECK_NEAR(r.min, 2.0, 0);
    CHECK_NEAR(r.max, 9.0, 0);
}

TEST(empty_and_single) {
    LatencyStats s;
    CHECK(s.summarize().count == 0);
    CHECK_NEAR(s.percentile(50), 0.0, 0);
    s.add(3.5);
    CHECK_NEAR(s.percentile(99), 3.5, 0);
}

TEST(timer_and_rss) {
    Timer t;
    CHECK(t.elapsedMs() >= 0.0);
    CHECK(peakRssMb() != 0.0);
}

EDGEAI_TEST_MAIN()
