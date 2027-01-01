#pragma once

// Registration entry points and shared helpers for the subgroup / warp Tier 1,
// Tier 2 and EXPECT paired A/B benchmark suite (`benchmark_subgroup_expect`).
//
// Every translation unit keeps its helpers in a unique namespace
// (`luisa::test::subgroup_expect::{tier1,tier2,expect_hint}`) because the xmake
// build enables unity (jumbo) translation units.

#include "ab_bench.h"

#include <luisa/core/logging.h>
#include <luisa/runtime/rhi/subgroup_capabilities.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace luisa::test::subgroup_expect {

void register_tier1_cases();
void register_tier2_cases();
void register_expect_cases();

namespace util {

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::test::ab;

inline constexpr uint32_t kSentinelU32 = 0xdeadbeefu;
inline constexpr uint32_t kMicroTimedN = 1048576u; // 4096 blocks of 256 = 32768 warps on 32-lane GPUs
inline constexpr uint32_t kMicroTimedIters = 64u;

// ---------------------------------------------------------------------------
// Verification helpers
// ---------------------------------------------------------------------------

[[nodiscard]] inline VerifyReport verify_u32_exact(luisa::span<const uint32_t> actual,
                                                   luisa::span<const uint32_t> expected,
                                                   std::string_view label = {}) noexcept {
    VerifyReport rep{};
    auto n = std::min(actual.size(), expected.size());
    rep.checked = n;
    if (actual.size() != expected.size()) {
        auto extra = actual.size() > expected.size() ?
                         actual.size() - expected.size() :
                         expected.size() - actual.size();
        rep.mismatches += static_cast<uint64_t>(extra);
        rep.first_mismatch = n;
    }
    for (size_t i = 0u; i < n; ++i) {
        if (actual[i] != expected[i]) {
            ++rep.mismatches;
            if (rep.first_mismatch == static_cast<size_t>(-1)) { rep.first_mismatch = i; }
        }
        auto d = std::abs(static_cast<double>(actual[i]) - static_cast<double>(expected[i]));
        rep.max_abs_error = std::max(rep.max_abs_error, d);
        rep.max_rel_error = std::max(rep.max_rel_error, d);
    }
    (void)label;
    return rep;
}

[[nodiscard]] inline VerifyReport verify_u64_exact(luisa::span<const uint64_t> actual,
                                                   luisa::span<const uint64_t> expected,
                                                   std::string_view label = {}) noexcept {
    VerifyReport rep{};
    auto n = std::min(actual.size(), expected.size());
    rep.checked = n;
    if (actual.size() != expected.size()) {
        auto extra = actual.size() > expected.size() ?
                         actual.size() - expected.size() :
                         expected.size() - actual.size();
        rep.mismatches += static_cast<uint64_t>(extra);
        rep.first_mismatch = n;
    }
    for (size_t i = 0u; i < n; ++i) {
        if (actual[i] != expected[i]) {
            ++rep.mismatches;
            if (rep.first_mismatch == static_cast<size_t>(-1)) { rep.first_mismatch = i; }
        }
        auto d = std::abs(static_cast<double>(actual[i]) - static_cast<double>(expected[i]));
        rep.max_abs_error = std::max(rep.max_abs_error, d);
        rep.max_rel_error = std::max(rep.max_rel_error, d);
    }
    (void)label;
    return rep;
}

[[nodiscard]] inline VerifyReport verify_bool_exact(luisa::span<const uint8_t> actual,
                                                    luisa::span<const uint8_t> expected,
                                                    std::string_view label = {}) noexcept {
    VerifyReport rep{};
    auto n = std::min(actual.size(), expected.size());
    rep.checked = n;
    if (actual.size() != expected.size()) {
        auto extra = actual.size() > expected.size() ?
                         actual.size() - expected.size() :
                         expected.size() - actual.size();
        rep.mismatches += static_cast<uint64_t>(extra);
        rep.first_mismatch = n;
    }
    for (size_t i = 0u; i < n; ++i) {
        if (actual[i] != expected[i]) {
            ++rep.mismatches;
            if (rep.first_mismatch == static_cast<size_t>(-1)) { rep.first_mismatch = i; }
        }
    }
    (void)label;
    return rep;
}

[[nodiscard]] inline VerifyReport verify_f32_tol(luisa::span<const float> actual,
                                                 luisa::span<const float> expected,
                                                 double eps,
                                                 std::string_view label = {}) noexcept {
    return verify_buffers_near(actual, expected, eps, label);
}

// ---------------------------------------------------------------------------
// Capability helpers
// ---------------------------------------------------------------------------

inline void mark_skipped(CaseContext &ctx, ArmResult &base, ArmResult &optimized,
                         const char *reason) noexcept {
    (void)ctx;
    std::string detail = std::string{"[SKIP] "} + (reason != nullptr ? reason : "skipped");
    LUISA_INFO("{}", detail);
    base.verified = true;
    optimized.verified = true;
    base.correctness_detail = detail;
    optimized.correctness_detail = detail;
}

[[nodiscard]] inline std::string backend_name(Device &device) {
    auto name = device.backend_name();
    return std::string{name.data(), name.size()};
}

[[nodiscard]] inline std::string query_device_string(Device &device, const char *key) {
    auto value = device.query(key);
    return std::string{value.c_str(), value.size()};
}

[[nodiscard]] inline bool check_subgroup_runtime_size(const SubgroupCapabilities &caps) noexcept {
    return caps.supported && caps.default_size != 0u &&
           caps.default_size <= 128u &&
           (caps.default_size & (caps.default_size - 1u)) == 0u;
}

/// Fetch and validate the default subgroup size; returns 0 when unusable.
[[nodiscard]] inline uint32_t subgroup_warp_size(Device &device,
                                                 SubgroupCapabilities &caps_out) noexcept {
    caps_out = device.query_subgroup_capabilities();
    if (!check_subgroup_runtime_size(caps_out)) { return 0u; }
    return caps_out.default_size;
}

[[nodiscard]] inline uint32_t block_threads_for_warp(uint32_t warp_size) noexcept {
    uint32_t block = 256u;
    if (warp_size > 256u || (256u % warp_size) != 0u) {
        block = ((256u + warp_size - 1u) / warp_size) * warp_size;
    }
    return block;
}

[[nodiscard]] inline bool has_feature(const SubgroupCapabilities &caps,
                                      SubgroupFeatureFlags flag) noexcept {
    return has_subgroup_feature(caps.features, flag);
}

// The Vulkan capability query does not set MultiPrefix / QuadVote bits even
// though the native SPIR-V codegen has a partitioned/clustered lowering and a
// portable ballot fallback. Accept those documented lowerings on vk so the
// benchmark exercises the real opcode instead of silently skipping it; record
// the effective gate in the printed meta line.
[[nodiscard]] inline bool supports_multi_prefix(const SubgroupCapabilities &caps,
                                                std::string_view backend) noexcept {
    if (has_feature(caps, SubgroupFeatureFlags::MultiPrefix)) { return true; }
    if (backend == "vk") {
        return has_feature(caps, SubgroupFeatureFlags::Partitioned) ||
               (has_feature(caps, SubgroupFeatureFlags::Ballot) &&
                has_feature(caps, SubgroupFeatureFlags::Shuffle));
    }
    return false;
}

[[nodiscard]] inline bool supports_quad_vote(const SubgroupCapabilities &caps,
                                             std::string_view backend) noexcept {
    if (has_feature(caps, SubgroupFeatureFlags::QuadVote)) { return true; }
    if (backend == "vk") {
        return has_feature(caps, SubgroupFeatureFlags::Quad) &&
               has_feature(caps, SubgroupFeatureFlags::Ballot);
    }
    return false;
}

[[nodiscard]] inline std::string decode_feature_flags(SubgroupFeatureFlags features) {
    struct Entry {
        SubgroupFeatureFlags bit;
        const char *name;
    };
    static constexpr Entry kEntries[] = {
        {SubgroupFeatureFlags::Basic, "Basic"},
        {SubgroupFeatureFlags::Vote, "Vote"},
        {SubgroupFeatureFlags::Arithmetic, "Arithmetic"},
        {SubgroupFeatureFlags::Ballot, "Ballot"},
        {SubgroupFeatureFlags::Shuffle, "Shuffle"},
        {SubgroupFeatureFlags::ShuffleRelative, "ShuffleRelative"},
        {SubgroupFeatureFlags::Clustered, "Clustered"},
        {SubgroupFeatureFlags::Quad, "Quad"},
        {SubgroupFeatureFlags::QuadVote, "QuadVote"},
        {SubgroupFeatureFlags::Partitioned, "Partitioned"},
        {SubgroupFeatureFlags::MultiPrefix, "MultiPrefix"},
        {SubgroupFeatureFlags::Rotate, "Rotate"},
        {SubgroupFeatureFlags::SizeControl, "SizeControl"},
        {SubgroupFeatureFlags::FullSubgroups, "FullSubgroups"},
        {SubgroupFeatureFlags::UniformControlFlow, "UniformControlFlow"},
        {SubgroupFeatureFlags::SubgroupBarrier, "SubgroupBarrier"},
        {SubgroupFeatureFlags::ExtendedTypesInt8, "ExtendedTypesInt8"},
        {SubgroupFeatureFlags::ExtendedTypesInt16, "ExtendedTypesInt16"},
        {SubgroupFeatureFlags::ExtendedTypesInt64, "ExtendedTypesInt64"},
        {SubgroupFeatureFlags::ExtendedTypesFloat16, "ExtendedTypesFloat16"},
        {SubgroupFeatureFlags::ExtendedTypesFloat64, "ExtendedTypesFloat64"},
        {SubgroupFeatureFlags::ExtendedTypesBFloat16, "ExtendedTypesBFloat16"},
        {SubgroupFeatureFlags::SubgroupClock, "SubgroupClock"},
        {SubgroupFeatureFlags::RasterStages, "RasterStages"},
    };
    std::string out;
    for (auto &&e : kEntries) {
        if (has_subgroup_feature(features, e.bit)) {
            if (!out.empty()) { out += "|"; }
            out += e.name;
        }
    }
    if (out.empty()) { out = "None"; }
    return out;
}

/// Log the negotiated Vulkan shader_expect_assume state (only meaningful on
/// vk; other backends return an empty string).
[[nodiscard]] inline std::string emit_expect_meta_flag(Device &device,
                                                       std::string_view backend) {
    if (backend != "vk") { return {}; }
    auto value = query_device_string(device, "shader_expect_assume");
    LUISA_INFO("Vulkan shader_expect_assume = '{}'", value);
    return value;
}

// ---------------------------------------------------------------------------
// Micro-benchmark kernel helpers
//
// All micro kernels share the signature
//   (BufferUInt out, UInt n, UInt iters, UInt ws, UInt param, UInt wstride)
// and write `fields_per_thread` uint32 values per thread at slot
// `thread_index * fields_per_thread + field`.
// ---------------------------------------------------------------------------

struct MicroShape {
    uint32_t n{0u};
    uint32_t iters{0u};
    uint32_t param{0u};
    uint32_t warp_stride{0u};
};

template<typename Lane, typename R, typename Bias>
[[nodiscard]] inline auto micro_input(Lane lane, R r, Bias bias) noexcept {
    return (lane * 3u + 1u) ^ (r * 5u) ^ (bias * 17u);
}

template<typename SimWarp>
inline void build_warp_oracle_multi(uint32_t n, uint32_t fields, uint32_t ws,
                                    uint32_t warp_stride, std::vector<uint32_t> &out,
                                    SimWarp &&sim) {
    out.assign(static_cast<size_t>(n) * fields, 0u);
    std::vector<uint32_t> warp_out;
    if (warp_stride == 0u) {
        sim(ws, 0u, warp_out);
        LUISA_ASSERT(warp_out.size() == static_cast<size_t>(ws) * fields,
                     "warp oracle returned {} values for {} lanes x {} fields",
                     warp_out.size(), ws, fields);
        for (uint32_t i = 0u; i < n; ++i) {
            auto lane = i % ws;
            for (uint32_t f = 0u; f < fields; ++f) {
                out[static_cast<size_t>(i) * fields + f] =
                    warp_out[static_cast<size_t>(lane) * fields + f];
            }
        }
    } else {
        auto warps = (n + ws - 1u) / ws;
        for (uint32_t w = 0u; w < warps; ++w) {
            auto bias = w * warp_stride;
            sim(ws, bias, warp_out);
            LUISA_ASSERT(warp_out.size() == static_cast<size_t>(ws) * fields,
                         "warp oracle returned {} values for {} lanes x {} fields",
                         warp_out.size(), ws, fields);
            for (uint32_t lane = 0u; lane < ws; ++lane) {
                auto i = w * ws + lane;
                if (i >= n) { break; }
                for (uint32_t f = 0u; f < fields; ++f) {
                    out[static_cast<size_t>(i) * fields + f] =
                        warp_out[static_cast<size_t>(lane) * fields + f];
                }
            }
        }
    }
}

template<typename SimWarp>
inline void build_warp_oracle(uint32_t n, uint32_t ws, uint32_t warp_stride,
                              std::vector<uint32_t> &out, SimWarp &&sim) {
    build_warp_oracle_multi(n, 1u, ws, warp_stride, out, std::forward<SimWarp>(sim));
}

[[nodiscard]] inline std::vector<MicroShape> default_verify_shapes(uint32_t block_threads,
                                                                   uint32_t param) {
    return {MicroShape{block_threads * 4u, 4u, param, 1u},
            MicroShape{block_threads * 4u + 37u, 5u, param, 1u}};
}

template<typename BaseShader, typename OptShader, typename OracleFn>
inline void run_micro_u32_case(CaseContext &ctx,
                               std::string_view case_label,
                               BaseShader &base_shader,
                               OptShader &opt_shader,
                               uint32_t fields_per_thread,
                               uint32_t warp_size,
                               uint32_t block_threads,
                               const std::vector<MicroShape> &verify_shapes,
                               const MicroShape &timed_shape,
                               OracleFn &&oracle,
                               ArmResult &base,
                               ArmResult &optimized) {
    auto &device = ctx.device;
    auto &stream = ctx.stream;
    (void)case_label;

    auto dispatch_into = [&](auto &shader, Canary<uint> &out, const MicroShape &shape) {
        auto total_threads =
            ((shape.n + block_threads - 1u) / block_threads) * block_threads;
        stream << shader(out.view(), shape.n, shape.iters, warp_size,
                         shape.param, shape.warp_stride)
                      .dispatch(total_threads);
    };

    auto verify_both_arms = [&](const MicroShape &shape, const char *tag,
                                bool &base_ok, bool &opt_ok,
                                std::string &base_detail, std::string &opt_detail) {
        auto total = static_cast<size_t>(shape.n) * fields_per_thread;
        std::vector<uint32_t> expected;
        oracle(shape.n, shape.iters, warp_size, shape.param, shape.warp_stride, expected);
        LUISA_ASSERT(expected.size() == total,
                     "micro oracle produced {} values, expected {}",
                     expected.size(), total);
        std::vector<uint32_t> interior(total, kSentinelU32);
        Canary<uint> out_base{device, total, 64u};
        Canary<uint> out_opt{device, total, 64u};
        if (!out_base.upload(stream, luisa::span<const uint32_t>{interior})) {
            LUISA_ERROR("micro case '{}' failed to upload baseline canary interior", case_label);
            base_ok = false;
            base_detail += std::string{" | "} + tag + " baseline upload: FAIL";
        }
        if (!out_opt.upload(stream, luisa::span<const uint32_t>{interior})) {
            LUISA_ERROR("micro case '{}' failed to upload optimized canary interior", case_label);
            opt_ok = false;
            opt_detail += std::string{" | "} + tag + " optimized upload: FAIL";
        }
        stream << synchronize();
        dispatch_into(base_shader, out_base, shape);
        dispatch_into(opt_shader, out_opt, shape);
        stream << synchronize();
        std::vector<uint32_t> got_base(total), got_opt(total);
        out_base.download(stream, luisa::span<uint32_t>{got_base});
        out_opt.download(stream, luisa::span<uint32_t>{got_opt});
        auto rep_base = verify_u32_exact(luisa::span<const uint32_t>{got_base},
                                         luisa::span<const uint32_t>{expected}, "base");
        auto rep_opt = verify_u32_exact(luisa::span<const uint32_t>{got_opt},
                                        luisa::span<const uint32_t>{expected}, "opt");
        auto guard_base = out_base.verify_guards(stream, "base");
        auto guard_opt = out_opt.verify_guards(stream, "opt");
        bool ok_base = rep_base.ok() && guard_base.ok();
        bool ok_opt = rep_opt.ok() && guard_opt.ok();
        auto describe = [&](const char *arm, const VerifyReport &rep,
                            const VerifyReport &guard) {
            return std::string{tag} + " " + arm + " n=" + std::to_string(shape.n) +
                   " iters=" + std::to_string(shape.iters) +
                   " param=" + std::to_string(shape.param) +
                   " stride=" + std::to_string(shape.warp_stride) +
                   ": " + format_verify_report(rep, "values") +
                   "; " + format_verify_report(guard, "guard");
        };
        base_detail += std::string{" | "} + describe("baseline", rep_base, guard_base);
        opt_detail += std::string{" | "} + describe("optimized", rep_opt, guard_opt);
        if (!ok_base) {
            LUISA_WARNING("{} baseline verification failed ({})",
                          case_label, describe("baseline", rep_base, guard_base));
        }
        if (!ok_opt) {
            LUISA_WARNING("{} optimized verification failed ({})",
                          case_label, describe("optimized", rep_opt, guard_opt));
        }
        base_ok = base_ok && ok_base;
        opt_ok = opt_ok && ok_opt;
    };

    bool base_ok = true;
    bool opt_ok = true;
    std::string base_detail;
    std::string opt_detail;
    for (auto &&shape : verify_shapes) {
        verify_both_arms(shape, "pre", base_ok, opt_ok, base_detail, opt_detail);
    }
    base.verified = base_ok;
    optimized.verified = opt_ok;
    base.correctness_detail = base_detail;
    optimized.correctness_detail = opt_detail;

    auto timed_total = static_cast<size_t>(timed_shape.n) * fields_per_thread;
    std::vector<uint32_t> timed_interior(timed_total, kSentinelU32);
    Canary<uint> timed_base{device, timed_total, 64u};
    Canary<uint> timed_opt{device, timed_total, 64u};
    timed_base.upload(stream, luisa::span<const uint32_t>{timed_interior});
    timed_opt.upload(stream, luisa::span<const uint32_t>{timed_interior});
    stream << synchronize();

    auto timed_total_threads =
        ((timed_shape.n + block_threads - 1u) / block_threads) * block_threads;
    auto enqueue_base = [&] {
        stream << base_shader(timed_base.view(), timed_shape.n, timed_shape.iters,
                              warp_size, timed_shape.param, timed_shape.warp_stride)
                      .dispatch(timed_total_threads);
    };
    auto enqueue_opt = [&] {
        stream << opt_shader(timed_opt.view(), timed_shape.n, timed_shape.iters,
                             warp_size, timed_shape.param, timed_shape.warp_stride)
                      .dispatch(timed_total_threads);
    };

    base.bytes_moved = 0.0;
    optimized.bytes_moved = 0.0;
    run_ab(ctx, enqueue_base, enqueue_opt, base, optimized);

    if (!ctx.opt.verify_only) {
        std::vector<uint32_t> expected_timed;
        oracle(timed_shape.n, timed_shape.iters, warp_size,
               timed_shape.param, timed_shape.warp_stride, expected_timed);
        std::vector<uint32_t> got_base(timed_total), got_opt(timed_total);
        timed_base.download(stream, luisa::span<uint32_t>{got_base});
        timed_opt.download(stream, luisa::span<uint32_t>{got_opt});
        auto rep_base = verify_u32_exact(luisa::span<const uint32_t>{got_base},
                                         luisa::span<const uint32_t>{expected_timed},
                                         "timed_base");
        auto rep_opt = verify_u32_exact(luisa::span<const uint32_t>{got_opt},
                                        luisa::span<const uint32_t>{expected_timed},
                                        "timed_opt");
        auto guard_base = timed_base.verify_guards(stream, "timed_base");
        auto guard_opt = timed_opt.verify_guards(stream, "timed_opt");
        bool timed_base_ok = rep_base.ok() && guard_base.ok();
        bool timed_opt_ok = rep_opt.ok() && guard_opt.ok();
        if (!timed_base_ok) {
            LUISA_WARNING("{} timed baseline verification failed: {}; {}",
                          case_label, format_verify_report(rep_base, "values"),
                          format_verify_report(guard_base, "guard"));
        }
        if (!timed_opt_ok) {
            LUISA_WARNING("{} timed optimized verification failed: {}; {}",
                          case_label, format_verify_report(rep_opt, "values"),
                          format_verify_report(guard_opt, "guard"));
        }
        bool post_base_ok = true;
        bool post_opt_ok = true;
        std::string post_base_detail;
        std::string post_opt_detail;
        for (auto &&shape : verify_shapes) {
            verify_both_arms(shape, "post", post_base_ok, post_opt_ok,
                             post_base_detail, post_opt_detail);
        }
        base.correctness_detail += std::string{" | timed: "} +
                                   (timed_base_ok ? "PASS" : "FAIL") +
                                   post_base_detail;
        optimized.correctness_detail += std::string{" | timed: "} +
                                        (timed_opt_ok ? "PASS" : "FAIL") +
                                        post_opt_detail;
        base.verified = base.verified && timed_base_ok && post_base_ok;
        optimized.verified = optimized.verified && timed_opt_ok && post_opt_ok;
    }
}

} // namespace util

} // namespace luisa::test::subgroup_expect
