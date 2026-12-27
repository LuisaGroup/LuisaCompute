#pragma once

#include <luisa/core/basic_types.h>
#include <luisa/core/logging.h>
#include <yyjson.h>
#include <cmath>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace luisa::test::bindless_benchmark {

inline constexpr uint32_t kNumSlots = 256u;
inline constexpr uint32_t kCsPageElems = 65536u;// 1 MiB per page

struct Options {
    std::string backend;
    std::vector<std::string> cases;
    uint32_t vertices{20600004u};
    uint32_t threads{4194304u};
    uint32_t warmup{5u};
    uint32_t iterations{21u};
    uint32_t inner_repeats{4u};
    std::string json_path;
    std::string compare_path;
    std::string stats_dir;
    std::string artifact_dir;
    bool profile_scope{false};
};

// Keep the reference independent of the GPU page initialization and reduction.
[[nodiscard]] inline uint4 cpu_page_elem(uint32_t slot, uint32_t idx) noexcept {
    uint32_t k0 = (slot * 2654435761u) ^ (idx * 2246822519u) ^ 0x13579bdfu;
    uint32_t k1 = k0 ^ (k0 >> 16u);
    uint32_t x = k1 * 0x7feb352du;
    uint32_t y = (k1 + 1u) * 0x846ca68bu;
    uint32_t z = (k1 + 2u) * 0x9e3779b1u;
    uint32_t w = (k1 + 3u) * 0x85ebca6bu;
    return make_uint4(x, y, z, w);
}

[[nodiscard]] inline uint32_t cpu_reduce4(uint4 a, uint4 b, uint4 c, uint4 d) noexcept {
    uint4 sum = make_uint4(
        (a.x ^ (b.x * 3u)) + (c.x ^ (d.x * 5u)),
        (a.y ^ (b.y * 3u)) + (c.y ^ (d.y * 5u)),
        (a.z ^ (b.z * 3u)) + (c.z ^ (d.z * 5u)),
        (a.w ^ (b.w * 3u)) + (c.w ^ (d.w * 5u)));
    return sum.x ^ (sum.y * 17u) ^ (sum.z * 31u) ^ (sum.w * 61u);
}

[[nodiscard]] inline uint32_t cs_read_expected(uint32_t tid, bool divergent) noexcept {
    // Slots rotate per thread for divergent reads and per 64-thread patch
    // for both the typed and byte-addressed patch kernels.
    auto lanes = divergent ? 1u : 64u;
    auto patch = tid / lanes;
    auto slot = patch % kNumSlots;
    auto index = (patch / kNumSlots) * lanes + tid % lanes;
    auto base = (index * 4u) % kCsPageElems;
    return cpu_reduce4(cpu_page_elem(slot, base), cpu_page_elem(slot, base + 1u),
                       cpu_page_elem(slot, base + 2u), cpu_page_elem(slot, base + 3u));
}

// Both full outputs are already on the host. A power-of-two sample stride
// aliases the slot and lane bits, so check every thread outside the timed loop.
[[nodiscard]] inline size_t first_cs_read_mismatch(std::span<const uint32_t> bindless,
                                                    std::span<const uint32_t> direct,
                                                    bool divergent) noexcept {
    LUISA_ASSERT(bindless.size() == direct.size(), "Mismatched compute readback sizes.");
    for (size_t i = 0u; i < bindless.size(); ++i) {
        auto expected = cs_read_expected(static_cast<uint32_t>(i), divergent);
        if (bindless[i] != expected || direct[i] != expected) { return i; }
    }
    return bindless.size();
}

[[nodiscard]] inline bool matches_uint(yyjson_val *obj, const char *key, uint64_t expected) noexcept {
    auto *v = yyjson_obj_get(obj, key);
    return yyjson_is_uint(v) && yyjson_get_uint(v) == expected;
}

[[nodiscard]] inline const char *baseline_config_error(yyjson_val *root, const Options &opt) noexcept {
    if (!matches_uint(root, "schema", 1u)) { return "unsupported schema"; }
    if (!yyjson_equals_str(yyjson_obj_get(root, "backend"), opt.backend.c_str())) { return "backend mismatch"; }
    if (!matches_uint(root, "warmup", opt.warmup)) { return "warmup mismatch"; }
    if (!matches_uint(root, "iterations", opt.iterations)) { return "iterations mismatch"; }
    if (!matches_uint(root, "inner_repeats", opt.inner_repeats)) { return "inner_repeats mismatch"; }
    return nullptr;
}

[[nodiscard]] inline const char *baseline_case_error(yyjson_val *item, const Options &opt,
                                                     std::string_view stage, uint64_t workload) noexcept {
    if (!yyjson_equals_strn(yyjson_obj_get(item, "stage"), stage.data(), stage.size())) { return "stage mismatch"; }
    if (!yyjson_is_false(yyjson_obj_get(item, "skipped")) || !yyjson_is_true(yyjson_obj_get(item, "verified"))) {
        return "case skipped or unverified";
    }
    // The write workload is clamped to the number of disjoint elements. Use
    // actual counts per case; unrelated CLI sizes need not match.
    if (!matches_uint(item, "workload_count", workload)) { return "workload_count mismatch"; }
    if (!matches_uint(item, "inner_repeats", opt.inner_repeats)) { return "inner_repeats mismatch"; }
    for (auto key : {"bindless", "direct"}) {
        auto *timing = yyjson_obj_get(item, key);
        if (!matches_uint(timing, "samples", opt.iterations)) { return "sample count mismatch"; }
        auto median = yyjson_get_num(yyjson_obj_get(timing, "median_us"));
        if (!std::isfinite(median) || median <= 0.0) { return "invalid median_us"; }
    }
    return nullptr;
}

}// namespace luisa::test::bindless_benchmark
