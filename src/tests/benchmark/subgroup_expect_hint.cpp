// EXPECT / likely / unlikely / $if_assume / $elif_assume paired A/B cases.
//
// All helpers live in `luisa::test::subgroup_expect::expect_hint` (unique
// namespace for unity/jumbo builds).

#include "subgroup_expect_cases.h"

#include <luisa/core/logging.h>
#include <luisa/dsl/builtin.h>
#include <luisa/dsl/func.h>
#include <luisa/dsl/shared.h>
#include <luisa/dsl/sugar.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/rhi/subgroup_capabilities.h>
#include <luisa/runtime/stream.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace luisa::test::subgroup_expect::expect_hint {

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::test::ab;
using namespace luisa::test::subgroup_expect::util;

inline constexpr uint32_t kHintTimedN = 4u * 1024u * 1024u + 1337u;
inline constexpr uint32_t kHintBlock = 256u;

[[nodiscard]] inline float host_field(uint32_t i, uint32_t seed) noexcept {
    return static_cast<float>((i + seed * 17u) & 1023u) * 0.001f - 0.5f;
}

[[nodiscard]] inline float host_hot(float x) noexcept {
    float t = x;
    for (int k = 0; k < 8; ++k) {
        t = t * 0.997f + 0.001f;
    }
    return t;
}

[[nodiscard]] inline float host_cold(float x) noexcept {
    float t = x;
    for (int k = 0; k < 3; ++k) {
        float v = t * 3.0f;
        t = std::sin(v) + std::cos(t * 2.0f) + 1.0f / std::sqrt(t * t + 1.25f);
    }
    return t;
}

template<typename BaseShader, typename OptShader, typename OracleFn>
void run_float_hint_case(CaseContext &ctx,
                         std::string_view case_label,
                         BaseShader &base_shader,
                         OptShader &opt_shader,
                         uint32_t timed_n,
                         uint32_t timed_threshold,
                         uint32_t timed_seed,
                         double eps,
                         OracleFn &&oracle,
                         ArmResult &base,
                         ArmResult &optimized) {
    auto &device = ctx.device;
    auto &stream = ctx.stream;

    auto verify_shape = [&](uint32_t n, uint32_t threshold, uint32_t seed,
                            const char *tag, bool &base_ok, bool &opt_ok,
                            std::string &base_detail, std::string &opt_detail) {
        std::vector<float> expected;
        oracle(n, threshold, seed, expected);
        LUISA_ASSERT(expected.size() == n, "float hint oracle size mismatch");
        std::vector<float> interior(n, -777.0f);
        Canary<float> out_base{device, n, 64u};
        Canary<float> out_opt{device, n, 64u};
        out_base.upload(stream, luisa::span<const float>{interior});
        out_opt.upload(stream, luisa::span<const float>{interior});
        stream << synchronize();
        stream << base_shader(out_base.view(), n, threshold, seed).dispatch(n)
               << opt_shader(out_opt.view(), n, threshold, seed).dispatch(n)
               << synchronize();
        std::vector<float> got_base(n), got_opt(n);
        out_base.download(stream, luisa::span<float>{got_base});
        out_opt.download(stream, luisa::span<float>{got_opt});
        auto rep_base = verify_buffers_near(luisa::span<const float>{got_base},
                                            luisa::span<const float>{expected},
                                            eps, "base");
        auto rep_opt = verify_buffers_near(luisa::span<const float>{got_opt},
                                           luisa::span<const float>{expected},
                                           eps, "opt");
        auto guard_base = out_base.verify_guards(stream, "base");
        auto guard_opt = out_opt.verify_guards(stream, "opt");
        bool ok_base = rep_base.ok() && guard_base.ok();
        bool ok_opt = rep_opt.ok() && guard_opt.ok();
        auto describe = [&](const char *arm, const VerifyReport &rep,
                            const VerifyReport &guard) {
            return std::string{tag} + " " + arm + " n=" + std::to_string(n) +
                   " threshold=" + std::to_string(threshold) +
                   " seed=" + std::to_string(seed) +
                   ": " + format_verify_report(rep, "values") +
                   "; " + format_verify_report(guard, "guard");
        };
        base_detail += std::string{" | "} + describe("baseline", rep_base, guard_base);
        opt_detail += std::string{" | "} + describe("optimized", rep_opt, guard_opt);
        if (!ok_base) {
            LUISA_WARNING("{} baseline verification failed: {}", case_label,
                          describe("baseline", rep_base, guard_base));
        }
        if (!ok_opt) {
            LUISA_WARNING("{} optimized verification failed: {}", case_label,
                          describe("optimized", rep_opt, guard_opt));
        }
        base_ok = base_ok && ok_base;
        opt_ok = opt_ok && ok_opt;
    };

    bool base_ok = true;
    bool opt_ok = true;
    std::string base_detail;
    std::string opt_detail;
    for (uint32_t shape_n : {4097u, 4133u}) {
        verify_shape(shape_n, shape_n / 200u + 1u, 0x1234u,
                     "pre", base_ok, opt_ok, base_detail, opt_detail);
    }
    base.verified = base_ok;
    optimized.verified = opt_ok;
    base.correctness_detail = base_detail;
    optimized.correctness_detail = opt_detail;

    std::vector<float> interior(timed_n, -777.0f);
    Canary<float> timed_base{device, timed_n, 64u};
    Canary<float> timed_opt{device, timed_n, 64u};
    timed_base.upload(stream, luisa::span<const float>{interior});
    timed_opt.upload(stream, luisa::span<const float>{interior});
    stream << synchronize();

    auto enqueue_base = [&] {
        stream << base_shader(timed_base.view(), timed_n, timed_threshold, timed_seed)
                      .dispatch(timed_n);
    };
    auto enqueue_opt = [&] {
        stream << opt_shader(timed_opt.view(), timed_n, timed_threshold, timed_seed)
                      .dispatch(timed_n);
    };

    base.bytes_moved = static_cast<double>(timed_n) * sizeof(float);
    optimized.bytes_moved = base.bytes_moved;
    run_ab(ctx, enqueue_base, enqueue_opt, base, optimized);

    if (!ctx.opt.verify_only) {
        std::vector<float> expected;
        oracle(timed_n, timed_threshold, timed_seed, expected);
        std::vector<float> got_base(timed_n), got_opt(timed_n);
        timed_base.download(stream, luisa::span<float>{got_base});
        timed_opt.download(stream, luisa::span<float>{got_opt});
        auto rep_base = verify_buffers_near(luisa::span<const float>{got_base},
                                            luisa::span<const float>{expected},
                                            eps, "timed_base");
        auto rep_opt = verify_buffers_near(luisa::span<const float>{got_opt},
                                           luisa::span<const float>{expected},
                                           eps, "timed_opt");
        auto guard_base = timed_base.verify_guards(stream, "timed_base");
        auto guard_opt = timed_opt.verify_guards(stream, "timed_opt");
        bool timed_base_ok = rep_base.ok() && guard_base.ok();
        bool timed_opt_ok = rep_opt.ok() && guard_opt.ok();
        if (!timed_base_ok) {
            LUISA_WARNING("{} timed baseline verification failed: {}; {}", case_label,
                          format_verify_report(rep_base, "values"),
                          format_verify_report(guard_base, "guard"));
        }
        if (!timed_opt_ok) {
            LUISA_WARNING("{} timed optimized verification failed: {}; {}", case_label,
                          format_verify_report(rep_opt, "values"),
                          format_verify_report(guard_opt, "guard"));
        }
        // Post-timing re-run on the small aligned/ragged shapes.
        bool post_base_ok = true;
        bool post_opt_ok = true;
        std::string post_base_detail;
        std::string post_opt_detail;
        for (uint32_t shape_n : {4097u, 4133u}) {
            verify_shape(shape_n, shape_n / 200u + 1u, 0x5678u,
                         "post", post_base_ok, post_opt_ok,
                         post_base_detail, post_opt_detail);
        }
        base.correctness_detail += std::string{" | timed: "} +
                                   (timed_base_ok ? "PASS" : "FAIL") + post_base_detail;
        optimized.correctness_detail += std::string{" | timed: "} +
                                        (timed_opt_ok ? "PASS" : "FAIL") + post_opt_detail;
        base.verified = base.verified && timed_base_ok && post_base_ok;
        optimized.verified = optimized.verified && timed_opt_ok && post_opt_ok;
    }
}

// ---------------------------------------------------------------------------
// expect_if_assume_hot_cold
// ---------------------------------------------------------------------------
void case_if_assume_hot_cold(CaseContext &ctx, ArmResult &base, ArmResult &optimized) {
    auto base_kernel = Kernel1D([block = kHintBlock](BufferFloat out, UInt n,
                                                     UInt threshold, UInt seed) noexcept {
        set_block_size(block, 1u, 1u);
        auto i = dispatch_id().x;
        $if (i < n) {
            Bool cond = i >= threshold;
            Float y = 0.0f;
            $if (cond) {
                Float t = cast<float>((i + seed * 17u) & 1023u) * 0.001f - 0.5f;
                for (int k = 0; k < 8; ++k) { t = t * 0.997f + 0.001f; }
                y = t;
            } $else {
                Float t = cast<float>((i + seed * 17u) & 1023u) * 0.001f - 0.5f;
                for (int k = 0; k < 3; ++k) {
                    t = sin(t * 3.0f) + cos(t * 2.0f) + rsqrt(t * t + 1.25f);
                }
                y = t;
            };
            out.write(i, y);
        };
    });
    auto opt_kernel = Kernel1D([block = kHintBlock](BufferFloat out, UInt n,
                                                    UInt threshold, UInt seed) noexcept {
        set_block_size(block, 1u, 1u);
        auto i = dispatch_id().x;
        $if (i < n) {
            Bool cond = i >= threshold;
            Float y = 0.0f;
            $if_assume (cond) {
                Float t = cast<float>((i + seed * 17u) & 1023u) * 0.001f - 0.5f;
                for (int k = 0; k < 8; ++k) { t = t * 0.997f + 0.001f; }
                y = t;
            } $else {
                Float t = cast<float>((i + seed * 17u) & 1023u) * 0.001f - 0.5f;
                for (int k = 0; k < 3; ++k) {
                    t = sin(t * 3.0f) + cos(t * 2.0f) + rsqrt(t * t + 1.25f);
                }
                y = t;
            };
            out.write(i, y);
        };
    });
    auto base_shader = ctx.compile("baseline", base_kernel);
    auto opt_shader = ctx.compile("optimized", opt_kernel);
    auto oracle = [](uint32_t n, uint32_t threshold, uint32_t seed,
                     std::vector<float> &out) {
        out.resize(n);
        for (uint32_t i = 0u; i < n; ++i) {
            auto x = host_field(i, seed);
            out[i] = (i >= threshold) ? host_hot(x) : host_cold(x);
        }
    };
    run_float_hint_case(ctx, "expect_if_assume_hot_cold", base_shader, opt_shader,
                        kHintTimedN, kHintTimedN / 200u, 0x1u, 2e-3,
                        oracle, base, optimized);
}

// ---------------------------------------------------------------------------
// expect_if_assume_skewed_false
// ---------------------------------------------------------------------------
void case_if_assume_skewed_false(CaseContext &ctx, ArmResult &base, ArmResult &optimized) {
    auto base_kernel = Kernel1D([block = kHintBlock](BufferFloat out, UInt n,
                                                     UInt threshold, UInt seed) noexcept {
        set_block_size(block, 1u, 1u);
        auto i = dispatch_id().x;
        $if (i < n) {
            Bool rare = i < threshold;
            Float y = 0.0f;
            $if (rare) {
                Float t = cast<float>((i + seed * 17u) & 1023u) * 0.001f - 0.5f;
                for (int k = 0; k < 3; ++k) {
                    t = sin(t * 3.0f) + cos(t * 2.0f) + rsqrt(t * t + 1.25f);
                }
                y = t;
            } $else {
                Float t = cast<float>((i + seed * 17u) & 1023u) * 0.001f - 0.5f;
                for (int k = 0; k < 8; ++k) { t = t * 0.997f + 0.001f; }
                y = t;
            };
            out.write(i, y);
        };
    });
    auto opt_kernel = Kernel1D([block = kHintBlock](BufferFloat out, UInt n,
                                                    UInt threshold, UInt seed) noexcept {
        set_block_size(block, 1u, 1u);
        auto i = dispatch_id().x;
        $if (i < n) {
            Bool rare = i < threshold;
            Float y = 0.0f;
            $if_assume (rare, false) {
                Float t = cast<float>((i + seed * 17u) & 1023u) * 0.001f - 0.5f;
                for (int k = 0; k < 3; ++k) {
                    t = sin(t * 3.0f) + cos(t * 2.0f) + rsqrt(t * t + 1.25f);
                }
                y = t;
            } $else {
                Float t = cast<float>((i + seed * 17u) & 1023u) * 0.001f - 0.5f;
                for (int k = 0; k < 8; ++k) { t = t * 0.997f + 0.001f; }
                y = t;
            };
            out.write(i, y);
        };
    });
    auto base_shader = ctx.compile("baseline", base_kernel);
    auto opt_shader = ctx.compile("optimized", opt_kernel);
    auto oracle = [](uint32_t n, uint32_t threshold, uint32_t seed,
                     std::vector<float> &out) {
        out.resize(n);
        for (uint32_t i = 0u; i < n; ++i) {
            auto x = host_field(i, seed);
            out[i] = (i < threshold) ? host_cold(x) : host_hot(x);
        }
    };
    run_float_hint_case(ctx, "expect_if_assume_skewed_false", base_shader, opt_shader,
                        kHintTimedN, kHintTimedN / 1000u, 0x2u, 2e-3,
                        oracle, base, optimized);
}

// ---------------------------------------------------------------------------
// expect_switch_int_hint
// ---------------------------------------------------------------------------
void case_switch_int_hint(CaseContext &ctx, ArmResult &base, ArmResult &optimized) {
    auto base_kernel = Kernel1D([block = kHintBlock](BufferFloat out, UInt n,
                                                     UInt threshold, UInt seed) noexcept {
        set_block_size(block, 1u, 1u);
        auto i = dispatch_id().x;
        $if (i < n) {
            auto tag = ite(i < threshold, (i % 7u) + 1u, 0u);
            auto x = cast<float>((i + seed * 17u) & 1023u) * 0.001f - 0.5f;
            Float y = 0.0f;
            $switch (tag) {
                $case (0) {
                    Float t = x;
                    for (int k = 0; k < 8; ++k) { t = t * 0.997f + 0.001f; }
                    y = t;
                };
                $case (1) { y = x * 1.25f + 0.125f; };
                $case (2) { y = x * 1.5f - 0.125f; };
                $case (3) { y = x * 1.75f + 0.25f; };
                $case (4) { y = x * 2.0f - 0.25f; };
                $case (5) { y = x * 2.25f + 0.375f; };
                $case (6) { y = x * 2.5f - 0.375f; };
                $default { y = x * 2.75f + 0.5f; };
            };
            out.write(i, y);
        };
    });
    auto opt_kernel = Kernel1D([block = kHintBlock](BufferFloat out, UInt n,
                                                    UInt threshold, UInt seed) noexcept {
        set_block_size(block, 1u, 1u);
        auto i = dispatch_id().x;
        $if (i < n) {
            auto tag = ite(i < threshold, (i % 7u) + 1u, 0u);
            auto x = cast<float>((i + seed * 17u) & 1023u) * 0.001f - 0.5f;
            Float y = 0.0f;
            $switch (expect(tag, 0u)) {
                $case (0) {
                    Float t = x;
                    for (int k = 0; k < 8; ++k) { t = t * 0.997f + 0.001f; }
                    y = t;
                };
                $case (1) { y = x * 1.25f + 0.125f; };
                $case (2) { y = x * 1.5f - 0.125f; };
                $case (3) { y = x * 1.75f + 0.25f; };
                $case (4) { y = x * 2.0f - 0.25f; };
                $case (5) { y = x * 2.25f + 0.375f; };
                $case (6) { y = x * 2.5f - 0.375f; };
                $default { y = x * 2.75f + 0.5f; };
            };
            out.write(i, y);
        };
    });
    (void)ctx;
    auto base_shader = ctx.compile("baseline", base_kernel);
    auto opt_shader = ctx.compile("optimized", opt_kernel);
    auto oracle = [](uint32_t n, uint32_t threshold, uint32_t seed,
                     std::vector<float> &out) {
        out.resize(n);
        for (uint32_t i = 0u; i < n; ++i) {
            auto x = host_field(i, seed);
            auto tag = (i < threshold) ? ((i % 7u) + 1u) : 0u;
            float y = 0.0f;
            switch (tag) {
                case 0u: y = host_hot(x); break;
                case 1u: y = x * 1.25f + 0.125f; break;
                case 2u: y = x * 1.5f - 0.125f; break;
                case 3u: y = x * 1.75f + 0.25f; break;
                case 4u: y = x * 2.0f - 0.25f; break;
                case 5u: y = x * 2.25f + 0.375f; break;
                case 6u: y = x * 2.5f - 0.375f; break;
                default: y = x * 2.75f + 0.5f; break;
            }
            out[i] = y;
        }
    };
    run_float_hint_case(ctx, "expect_switch_int_hint", base_shader, opt_shader,
                        kHintTimedN, kHintTimedN / 100u, 0x3u, 2e-3,
                        oracle, base, optimized);
}

// ---------------------------------------------------------------------------
// expect_mishint_control (deliberately wrong hint)
// ---------------------------------------------------------------------------
void case_mishint_control(CaseContext &ctx, ArmResult &base, ArmResult &optimized) {
    auto base_kernel = Kernel1D([block = kHintBlock](BufferFloat out, UInt n,
                                                     UInt threshold, UInt seed) noexcept {
        set_block_size(block, 1u, 1u);
        auto i = dispatch_id().x;
        $if (i < n) {
            Bool cond = i < threshold;
            Float y = 0.0f;
            $if (cond) {
                Float t = cast<float>((i + seed * 17u) & 1023u) * 0.001f - 0.5f;
                for (int k = 0; k < 8; ++k) { t = t * 0.997f + 0.001f; }
                y = t;
            } $else {
                Float t = cast<float>((i + seed * 17u) & 1023u) * 0.001f - 0.5f;
                for (int k = 0; k < 3; ++k) {
                    t = sin(t * 3.0f) + cos(t * 2.0f) + rsqrt(t * t + 1.25f);
                }
                y = t;
            };
            out.write(i, y);
        };
    });
    auto opt_kernel = Kernel1D([block = kHintBlock](BufferFloat out, UInt n,
                                                    UInt threshold, UInt seed) noexcept {
        set_block_size(block, 1u, 1u);
        auto i = dispatch_id().x;
        $if (i < n) {
            Bool cond = i < threshold;
            Float y = 0.0f;
            // cond is false ~99% of threads, but we hint true on purpose.
            $if_assume (cond, true) {
                Float t = cast<float>((i + seed * 17u) & 1023u) * 0.001f - 0.5f;
                for (int k = 0; k < 8; ++k) { t = t * 0.997f + 0.001f; }
                y = t;
            } $else {
                Float t = cast<float>((i + seed * 17u) & 1023u) * 0.001f - 0.5f;
                for (int k = 0; k < 3; ++k) {
                    t = sin(t * 3.0f) + cos(t * 2.0f) + rsqrt(t * t + 1.25f);
                }
                y = t;
            };
            out.write(i, y);
        };
    });
    auto base_shader = ctx.compile("baseline", base_kernel);
    auto opt_shader = ctx.compile("optimized", opt_kernel);
    auto oracle = [](uint32_t n, uint32_t threshold, uint32_t seed,
                     std::vector<float> &out) {
        out.resize(n);
        for (uint32_t i = 0u; i < n; ++i) {
            auto x = host_field(i, seed);
            out[i] = (i < threshold) ? host_hot(x) : host_cold(x);
        }
    };
    run_float_hint_case(ctx, "expect_mishint_control", base_shader, opt_shader,
                        kHintTimedN, kHintTimedN / 100u, 0x4u, 2e-3,
                        oracle, base, optimized);
}

// ---------------------------------------------------------------------------
// expect_vector_passthrough (uint4 null control)
// ---------------------------------------------------------------------------
void case_vector_passthrough(CaseContext &ctx, ArmResult &base, ArmResult &optimized) {
    SubgroupCapabilities caps{};
    auto warp_size = subgroup_warp_size(ctx.device, caps);
    if (warp_size == 0u) {
        mark_skipped(ctx, base, optimized, "subgroup capabilities unavailable");
        return;
    }
    auto block_threads = block_threads_for_warp(warp_size);

    auto base_kernel = Kernel1D([block_threads](BufferUInt out, UInt n, UInt iters,
                                                UInt ws, UInt param, UInt wstride) noexcept {
        (void)ws;
        (void)param;
        (void)wstride;
        set_block_size(block_threads, 1u, 1u);
        auto i = linear_dispatch_id();
        UInt4 v = make_uint4(i, i ^ 0x9e3779b9u, i + 17u, i * 3u + 5u);
        $for (r, 0u, iters) {
            auto step = make_uint4(v.y + r * 131u,
                                   v.z ^ (r * 17u),
                                   v.w + v.x,
                                   v.x + 0x5a5a5a5au + r);
            v = step;
        };
        $if (i < n) {
            auto slot = i * 4u;
            out.write(slot + 0u, v.x);
            out.write(slot + 1u, v.y);
            out.write(slot + 2u, v.z);
            out.write(slot + 3u, v.w);
        };
    });
    auto opt_kernel = Kernel1D([block_threads](BufferUInt out, UInt n, UInt iters,
                                               UInt ws, UInt param, UInt wstride) noexcept {
        (void)ws;
        (void)param;
        (void)wstride;
        set_block_size(block_threads, 1u, 1u);
        auto i = linear_dispatch_id();
        UInt4 v = make_uint4(i, i ^ 0x9e3779b9u, i + 17u, i * 3u + 5u);
        $for (r, 0u, iters) {
            auto step = make_uint4(v.y + r * 131u,
                                   v.z ^ (r * 17u),
                                   v.w + v.x,
                                   v.x + 0x5a5a5a5au + r);
            auto expected = make_uint4(r, r + 1u, r + 2u, r + 3u);
            v = expect(step, expected);
        };
        $if (i < n) {
            auto slot = i * 4u;
            out.write(slot + 0u, v.x);
            out.write(slot + 1u, v.y);
            out.write(slot + 2u, v.z);
            out.write(slot + 3u, v.w);
        };
    });
    auto base_shader = ctx.compile("baseline", base_kernel);
    auto opt_shader = ctx.compile("optimized", opt_kernel);

    auto oracle = [](uint32_t n, uint32_t iters, uint32_t ws, uint32_t param,
                     uint32_t wstride, std::vector<uint32_t> &out) {
        (void)ws;
        (void)param;
        (void)wstride;
        out.assign(static_cast<size_t>(n) * 4u, 0u);
        for (uint32_t i = 0u; i < n; ++i) {
            uint32_t v0 = i;
            uint32_t v1 = i ^ 0x9e3779b9u;
            uint32_t v2 = i + 17u;
            uint32_t v3 = i * 3u + 5u;
            for (uint32_t r = 0u; r < iters; ++r) {
                uint32_t n0 = v1 + r * 131u;
                uint32_t n1 = v2 ^ (r * 17u);
                uint32_t n2 = v3 + v0;
                uint32_t n3 = v0 + 0x5a5a5a5au + r;
                v0 = n0;
                v1 = n1;
                v2 = n2;
                v3 = n3;
            }
            auto slot = static_cast<size_t>(i) * 4u;
            out[slot + 0u] = v0;
            out[slot + 1u] = v1;
            out[slot + 2u] = v2;
            out[slot + 3u] = v3;
        }
    };

    std::vector<MicroShape> verify_shapes{
        MicroShape{block_threads * 4u, 4u, 0u, 0u},
        MicroShape{block_threads * 4u + 37u, 5u, 0u, 0u}};
    run_micro_u32_case(ctx, "expect_vector_passthrough", base_shader, opt_shader,
                       4u, warp_size, block_threads, verify_shapes,
                       MicroShape{1048576u, 16u, 0u, 0u},
                       oracle, base, optimized);
}

void register_cases() {
    register_case(BenchCase{
        .name = "expect_if_assume_hot_cold",
        .description = "Hot/cold branch (~99.5% hot, contiguous runtime threshold): plain $if(cond) vs $if_assume(cond) (OpExpectKHR on vk; pass-through elsewhere)",
        .source_ref = "include/luisa/dsl/builtin.h dsl::expect / dsl::likely; include/luisa/dsl/sugar.h $if_assume",
        .expectation = Expectation::Any,
        .run = case_if_assume_hot_cold});
    register_case(BenchCase{
        .name = "expect_if_assume_skewed_false",
        .description = "Rare branch (~0.1% true, contiguous runtime threshold): plain $if(rare) vs $if_assume(rare, false)",
        .source_ref = "include/luisa/dsl/builtin.h dsl::unlikely; include/luisa/dsl/sugar.h $if_assume",
        .expectation = Expectation::Any,
        .run = case_if_assume_skewed_false});
    register_case(BenchCase{
        .name = "expect_switch_int_hint",
        .description = "Integer switch tag 0 taken ~99%: $switch(tag) vs $switch(expect(tag, 0u)) (non-boolean OpExpectKHR contract + value preservation)",
        .source_ref = "include/luisa/dsl/builtin.h dsl::expect (integer overload); include/luisa/dsl/sugar.h $switch",
        .expectation = Expectation::Any,
        .run = case_switch_int_hint});
    register_case(BenchCase{
        .name = "expect_mishint_control",
        .description = "Deliberately wrong hint: cond is false ~99% of threads but $if_assume(cond, true) is emitted; verifies semantic safety and any layout penalty",
        .source_ref = "include/luisa/dsl/builtin.h dsl::expect (probability hint never substitutes value)",
        .expectation = Expectation::Any,
        .run = case_mishint_control});
    register_case(BenchCase{
        .name = "expect_vector_passthrough",
        .description = "uint4 EXPECT null control: uint4 recurrence plain vs wrapped in expect(v, expected) every iteration; exact output oracle catches illegal substitution",
        .source_ref = "include/luisa/dsl/builtin.h dsl::expect (vector integer overload)",
        .expectation = Expectation::Any,
        .run = case_vector_passthrough});
}

} // namespace luisa::test::subgroup_expect::expect_hint

namespace luisa::test::subgroup_expect {

void register_expect_cases() {
    expect_hint::register_cases();
}

} // namespace luisa::test::subgroup_expect
