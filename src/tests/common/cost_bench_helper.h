#pragma once

// Header-only target instrumentation helper for XIR cost-model profiling.
// UNTRACKED / UNCOMMITTED instrumentation helper. Never stage into a cost-model commit.
//
// Builds without C++ exceptions (_HAS_EXCEPTIONS=0): every std::filesystem call
// uses the std::error_code overloads.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <numeric>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include <luisa/core/clock.h>
#include <luisa/core/logging.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/rhi/resource.h>
#include <luisa/runtime/stream.h>

namespace luisa::cost_bench {

inline std::string sanitize_id(std::string_view s) noexcept {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        auto uc = static_cast<unsigned char>(c);
        bool ok = (uc >= 'a' && uc <= 'z') || (uc >= 'A' && uc <= 'Z') ||
                  (uc >= '0' && uc <= '9') || uc == '_' || uc == '-';
        out.push_back(ok ? c : '_');
    }
    if (out.empty()) { out = "unnamed"; }
    return out;
}

inline std::filesystem::path root_dir() noexcept {
    if (auto *env = std::getenv("LUISA_COST_BENCH_DIR"); env != nullptr && env[0] != '\0') {
        return std::filesystem::path{std::string{env}};
    }
    std::error_code ec;
    auto base = std::filesystem::temp_directory_path(ec);
    if (ec) { base = std::filesystem::path{"."}; }
    return base / "lc_cost_bench" / "default";
}

inline bool enabled() noexcept {
    if (auto *env = std::getenv("LUISA_COST_BENCH_DISABLE"); env != nullptr && env[0] == '1') {
        return false;
    }
    return true;
}

inline bool timing_enabled() noexcept {
    if (!enabled()) { return false; }
    if (auto *env = std::getenv("LUISA_COST_BENCH_SKIP_TIMING"); env != nullptr && env[0] == '1') {
        return false;
    }
    return true;
}

inline std::string stats_path(std::string_view backend,
                              std::string_view target,
                              std::string_view kernel) noexcept {
    auto p = root_dir() / "stats" / sanitize_id(backend) / sanitize_id(target) /
             (sanitize_id(kernel) + ".stats.json");
    std::error_code ec;
    if (!p.parent_path().empty()) {
        std::filesystem::create_directories(p.parent_path(), ec);
    }
    return p.generic_string();
}

inline std::string backend_of(const compute::Device &device) noexcept {
    auto bn = device.backend_name();
    return std::string{bn.data(), bn.size()};
}

inline std::string device_name_from_env() noexcept {
    if (auto *env = std::getenv("LUISA_COST_BENCH_DEVICE"); env != nullptr && env[0] != '\0') {
        return std::string{env};
    }
    return std::string{};
}

inline compute::ShaderOption make_option(const compute::Device &device,
                                         std::string_view target,
                                         std::string_view kernel,
                                         compute::ShaderOption base = {}) noexcept {
    if (!enabled()) { return base; }
    auto backend = backend_of(device);
    auto path = stats_path(backend, target, kernel);
    base.stats_file_path = luisa::string{path.c_str()};
    base.enable_cache = false;
    return base;
}

struct TimingResult {
    double min_ms{0.0};
    double median_ms{0.0};
    double p10_ms{0.0};
    double p90_ms{0.0};
    double mean_ms{0.0};
    double dispersion_pct{0.0};
    uint32_t batch_size{1u};
    uint32_t samples{0u};
};

inline std::string json_escape(std::string_view s) noexcept {
    std::string out;
    out.reserve(s.size() + 8u);
    for (char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(static_cast<unsigned char>(c)));
                    out += buf;
                } else {
                    out.push_back(c);
                }
        }
    }
    return out;
}

inline uint64_t total_threads_of(luisa::uint3 d) noexcept {
    return static_cast<uint64_t>(d.x) * static_cast<uint64_t>(d.y) * static_cast<uint64_t>(d.z);
}

inline std::mutex &timings_mutex() noexcept {
    static std::mutex m;
    return m;
}

inline void record_timing(std::string_view backend,
                          std::string_view target,
                          std::string_view kernel,
                          std::string_view stats_file,
                          luisa::uint3 dispatch_size,
                          luisa::uint3 block_size,
                          const TimingResult &timing,
                          bool verified = true) noexcept {
    if (!timing_enabled()) { return; }
    auto dir = root_dir() / "timings";
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    auto file = dir / ("timings_" + sanitize_id(backend) + ".jsonl");
    auto path_str = file.generic_string();
    auto dev = device_name_from_env();
    char buf[1024];
    std::snprintf(buf, sizeof(buf),
                  "{\"backend\":\"%s\",\"device_name\":\"%s\",\"target\":\"%s\","
                  "\"kernel\":\"%s\",\"stats_file\":\"%s\",\"dispatch_size\":[%u,%u,%u],"
                  "\"block_size\":[%u,%u,%u],\"total_threads\":%llu,\"batch_size\":%u,"
                  "\"samples\":%u,\"min_ms\":%.6f,\"median_ms\":%.6f,\"p10_ms\":%.6f,"
                  "\"p90_ms\":%.6f,\"mean_ms\":%.6f,\"dispersion_pct\":%.4f,"
                  "\"verified\":%s}\n",
                  json_escape(backend).c_str(),
                  json_escape(dev).c_str(),
                  json_escape(target).c_str(),
                  json_escape(kernel).c_str(),
                  json_escape(stats_file).c_str(),
                  dispatch_size.x, dispatch_size.y, dispatch_size.z,
                  block_size.x, block_size.y, block_size.z,
                  static_cast<unsigned long long>(total_threads_of(dispatch_size)),
                  timing.batch_size, timing.samples,
                  timing.min_ms, timing.median_ms, timing.p10_ms, timing.p90_ms,
                  timing.mean_ms, timing.dispersion_pct,
                  verified ? "true" : "false");
    std::lock_guard<std::mutex> lock{timings_mutex()};
    if (auto *f = std::fopen(path_str.c_str(), "ab"); f != nullptr) {
        std::fwrite(buf, 1u, std::strlen(buf), f);
        std::fflush(f);
        std::fclose(f);
    }
}

inline double percentile_sorted(const std::vector<double> &sorted, double q) noexcept {
    if (sorted.empty()) { return 0.0; }
    if (sorted.size() == 1u) { return sorted.front(); }
    auto pos = q * static_cast<double>(sorted.size() - 1u);
    auto lo = static_cast<size_t>(std::floor(std::max(0.0, pos)));
    auto hi = static_cast<size_t>(std::ceil(std::min(static_cast<double>(sorted.size() - 1u), pos)));
    if (lo == hi) { return sorted[lo]; }
    auto t = pos - static_cast<double>(lo);
    return sorted[lo] * (1.0 - t) + sorted[hi] * t;
}

inline uint32_t sample_count_argument(uint32_t requested) noexcept {
    if (auto *env = std::getenv("LUISA_COST_BENCH_SAMPLES"); env != nullptr && env[0] != '\0') {
        auto v = std::atoi(env);
        if (v > 0) { return static_cast<uint32_t>(v); }
    }
    return std::max(1u, requested);
}

template<typename DispatchFn>
inline TimingResult benchmark_kernel(const compute::Device &device,
                                     compute::Stream &stream,
                                     std::string_view target,
                                     std::string_view kernel,
                                     luisa::uint3 dispatch_size,
                                     luisa::uint3 block_size,
                                     DispatchFn &&submit_one,
                                     bool verified = true,
                                     uint32_t warmup = 3u,
                                     uint32_t samples = 15u) noexcept {
    TimingResult result{};
    if (!timing_enabled()) { return result; }
    (void)device;
    samples = sample_count_argument(samples);
    // Warmup and drain prior work.
    for (uint32_t i = 0u; i < warmup; ++i) { submit_one(); }
    stream << compute::synchronize();

    auto measure_batch = [&](uint32_t batch) noexcept -> double {
        luisa::Clock clock;
        clock.tic();
        for (uint32_t i = 0u; i < batch; ++i) { submit_one(); }
        stream << compute::synchronize();
        auto ms = clock.toc();
        return ms / static_cast<double>(std::max(1u, batch));
    };

    auto probe_ms = measure_batch(1u);
    if (!(probe_ms > 0.0) || !std::isfinite(probe_ms)) { probe_ms = 0.001; }
    double target_batch = 1.0 / probe_ms;
    if (target_batch < 1.0) { target_batch = 1.0; }
    if (target_batch > 256.0) { target_batch = 256.0; }
    if (probe_ms * target_batch > 50.0) {
        target_batch = std::max(1.0, 50.0 / probe_ms);
    }
    auto batch = static_cast<uint32_t>(std::llround(target_batch));
    if (batch < 1u) { batch = 1u; }

    std::vector<double> values;
    values.reserve(samples);
    for (uint32_t s = 0u; s < samples; ++s) {
        auto ms = measure_batch(batch);
        values.push_back(ms);
    }
    std::sort(values.begin(), values.end());
    double sum = 0.0;
    for (auto v : values) { sum += v; }
    result.batch_size = batch;
    result.samples = samples;
    result.min_ms = values.empty() ? 0.0 : values.front();
    result.median_ms = percentile_sorted(values, 0.5);
    result.p10_ms = percentile_sorted(values, 0.1);
    result.p90_ms = percentile_sorted(values, 0.9);
    result.mean_ms = values.empty() ? 0.0 : sum / static_cast<double>(values.size());
    result.dispersion_pct = result.median_ms > 0.0 ?
                                (result.p90_ms - result.p10_ms) / result.median_ms * 100.0 :
                                0.0;

    auto backend = backend_of(device);
    auto path = stats_path(backend, target, kernel);
    record_timing(backend, target, kernel, path, dispatch_size, block_size, result, verified);
    return result;
}

}// namespace luisa::cost_bench
