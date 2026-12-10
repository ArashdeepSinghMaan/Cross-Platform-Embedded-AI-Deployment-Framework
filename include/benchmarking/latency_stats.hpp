#pragma once

#include <chrono>
#include <cstddef>
#include <string>
#include <vector>

namespace edgeai {

struct LatencySummary {
    std::size_t count = 0;
    double mean = 0, std = 0, min = 0, p50 = 0, p90 = 0, p99 = 0, max = 0;
};

/// Collects latency samples (milliseconds) and computes percentiles with linear
/// interpolation — identical to NumPy's default, so C++ and Python reports agree.
class LatencyStats {
public:
    void reserve(std::size_t n) { samples_.reserve(n); }
    void add(double ms) { samples_.push_back(ms); }
    void clear() { samples_.clear(); }
    std::size_t size() const { return samples_.size(); }
    const std::vector<double>& samples() const { return samples_; }

    /// q in [0, 100]. Returns 0 if empty.
    double percentile(double q) const;
    LatencySummary summarize() const;

private:
    std::vector<double> samples_;
};

class Timer {
public:
    Timer() : start_(std::chrono::steady_clock::now()) {}
    void reset() { start_ = std::chrono::steady_clock::now(); }
    double elapsedMs() const {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start_).count();
    }

private:
    std::chrono::steady_clock::time_point start_;
};

/// Peak resident set size of this process in MiB (Linux/QNX getrusage), -1 if unavailable.
double peakRssMb();

}  // namespace edgeai
