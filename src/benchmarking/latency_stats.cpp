#include "benchmarking/latency_stats.hpp"

#include <algorithm>
#include <cmath>

#if defined(__unix__) || defined(__QNX__) || defined(__APPLE__)
#include <sys/resource.h>
#define EDGEAI_HAVE_GETRUSAGE 1
#endif

namespace edgeai {

double LatencyStats::percentile(double q) const {
    if (samples_.empty()) return 0.0;
    std::vector<double> s(samples_);
    std::sort(s.begin(), s.end());
    q = std::min(std::max(q, 0.0), 100.0);
    const double pos = q / 100.0 * static_cast<double>(s.size() - 1);
    const auto lo = static_cast<std::size_t>(std::floor(pos));
    const auto hi = std::min(lo + 1, s.size() - 1);
    const double frac = pos - static_cast<double>(lo);
    return s[lo] + (s[hi] - s[lo]) * frac;
}

LatencySummary LatencyStats::summarize() const {
    LatencySummary r;
    r.count = samples_.size();
    if (samples_.empty()) return r;
    double sum = 0.0;
    for (double v : samples_) sum += v;
    r.mean = sum / static_cast<double>(r.count);
    double var = 0.0;
    for (double v : samples_) var += (v - r.mean) * (v - r.mean);
    r.std = std::sqrt(var / static_cast<double>(r.count));
    auto mm = std::minmax_element(samples_.begin(), samples_.end());
    r.min = *mm.first;
    r.max = *mm.second;
    r.p50 = percentile(50);
    r.p90 = percentile(90);
    r.p99 = percentile(99);
    return r;
}

double peakRssMb() {
#ifdef EDGEAI_HAVE_GETRUSAGE
    struct rusage ru {};
    if (getrusage(RUSAGE_SELF, &ru) != 0) return -1.0;
#if defined(__APPLE__)
    return static_cast<double>(ru.ru_maxrss) / (1024.0 * 1024.0);  // bytes
#else
    return static_cast<double>(ru.ru_maxrss) / 1024.0;  // KiB
#endif
#else
    return -1.0;
#endif
}

}  // namespace edgeai
