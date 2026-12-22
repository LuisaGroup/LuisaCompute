// Document-sourced optimization verification suite: compute / ILP / instruction
// selection cases (Candidates #15, #16, #12).
//
// All helpers live in `luisa::test::doc_opt::compute` (unique namespace for
// unity/jumbo builds).

#include "doc_opt_cases.h"

#include <luisa/core/logging.h>
#include <luisa/dsl/builtin.h>
#include <luisa/dsl/func.h>
#include <luisa/dsl/shared.h>
#include <luisa/dsl/sugar.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace luisa::test::doc_opt::compute {

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::test::ab;
using namespace luisa::test::doc_opt::util;

// ---------------------------------------------------------------------------
// Case 5: ilp_multi_accumulator_dot (Candidates #15 - ILP / multiple accumulators)
//
// Batched FP32 dot product over 8192 rows x K=1024 columns (runtime K), one
// thread per row:
//   baseline : single serial accumulator: acc = fma(a[j], b[j], acc) per element
//              (a 4-cycle dependent FMA chain + 2 loads per step).
//   optimized: 4 independent accumulators (acc0..acc3) processing 4 elements
//              per loop iteration (unroll-by-4) plus a guarded tail for
//              K % 4 != 0, summed pairwise at the end. The 4 parallel chains
//              also expose 4 independent load pairs per iteration (MLP).
// Only 8192 threads = 32 blocks of 256 are launched, so the GPU is
// TLP-starved (32 of 76 SMs carry one block each): per-warp ILP/MLP matters.
// K is a runtime kernel argument so the compiler cannot fold the trip count.
// Verified against a double-precision host oracle on K=1024 and ragged K=1031.
// ---------------------------------------------------------------------------

constexpr uint32_t kDotBenchRows = 8192u;
constexpr uint32_t kDotBenchK = 1024u;
constexpr uint32_t kDotSmallRows = 257u;
constexpr uint32_t kDotSmallK = 1024u;
constexpr uint32_t kDotRaggedK = 1031u;
constexpr uint32_t kDotBlock = 256u;

void case_ilp_multi_accumulator_dot(CaseContext &ctx, ArmResult &base, ArmResult &optimized) {
    auto &device = ctx.device;
    auto &stream = ctx.stream;

    auto base_kernel = Kernel1D([](BufferVar<float> a, BufferVar<float> b,
                                   BufferVar<float> out, UInt rows, UInt k) noexcept {
        set_block_size(kDotBlock, 1u, 1u);
        auto r = dispatch_id().x;
        $if (r < rows) {
            auto base_idx = r * k;
            Float acc = 0.0f;
            $for (j, 0u, k) {
                acc = fma(a.read(base_idx + j), b.read(base_idx + j), acc);
            };
            out.write(r, acc);
        };
    });

    auto opt_kernel = Kernel1D([](BufferVar<float> a, BufferVar<float> b,
                                  BufferVar<float> out, UInt rows, UInt k) noexcept {
        set_block_size(kDotBlock, 1u, 1u);
        auto r = dispatch_id().x;
        $if (r < rows) {
            auto base_idx = r * k;
            Float acc0 = 0.0f;
            Float acc1 = 0.0f;
            Float acc2 = 0.0f;
            Float acc3 = 0.0f;
            auto k4 = k / 4u;
            auto rem_begin = k4 * 4u;
            $for (j, 0u, k4) {
                auto idx = base_idx + j * 4u;
                acc0 = fma(a.read(idx), b.read(idx), acc0);
                acc1 = fma(a.read(idx + 1u), b.read(idx + 1u), acc1);
                acc2 = fma(a.read(idx + 2u), b.read(idx + 2u), acc2);
                acc3 = fma(a.read(idx + 3u), b.read(idx + 3u), acc3);
            };
            $for (j, rem_begin, k) {
                acc0 = fma(a.read(base_idx + j), b.read(base_idx + j), acc0);
            };
            out.write(r, (acc0 + acc1) + (acc2 + acc3));
        };
    });

    auto base_shader = ctx.compile("baseline", base_kernel);
    auto opt_shader = ctx.compile("optimized", opt_kernel);

    // Double-precision host oracle (one dot product per row).
    auto host_oracle = [](const std::vector<float> &a, const std::vector<float> &b,
                          uint32_t rows, uint32_t k, std::vector<float> &out) {
        out.resize(rows);
        for (uint32_t r = 0u; r < rows; ++r) {
            double acc = 0.0;
            auto base_idx = static_cast<size_t>(r) * k;
            for (uint32_t j = 0u; j < k; ++j) {
                acc += static_cast<double>(a[base_idx + j]) * static_cast<double>(b[base_idx + j]);
            }
            out[r] = static_cast<float>(acc);
        }
    };

    auto check_shape = [&](uint32_t rows, uint32_t k, uint32_t seed,
                           std::pair<bool, std::string> &base_out,
                           std::pair<bool, std::string> &opt_out) {
        std::vector<float> ha(static_cast<size_t>(rows) * k);
        std::vector<float> hb(static_cast<size_t>(rows) * k);
        fill_deterministic(luisa::span<float>{ha.data(), ha.size()}, seed);
        fill_deterministic(luisa::span<float>{hb.data(), hb.size()}, seed ^ 0x2468ace0u);
        std::vector<float> href;
        host_oracle(ha, hb, rows, k, href);
        auto a_buf = device.create_buffer<float>(ha.size());
        auto b_buf = device.create_buffer<float>(hb.size());
        Canary<float> out_base{device, rows, 64u};
        Canary<float> out_opt{device, rows, 64u};
        std::vector<float> interior(rows, -777.0f);
        stream << a_buf.copy_from(luisa::span<const float>{ha.data(), ha.size()})
               << b_buf.copy_from(luisa::span<const float>{hb.data(), hb.size()}) << synchronize();
        out_base.upload(stream, luisa::span<const float>{interior});
        out_opt.upload(stream, luisa::span<const float>{interior});
        stream.synchronize();
        stream << base_shader(a_buf, b_buf, out_base.view(), rows, k).dispatch(rows)
               << opt_shader(a_buf, b_buf, out_opt.view(), rows, k).dispatch(rows)
               << synchronize();
        auto verify = [&](const char *arm, Canary<float> &out,
                          std::pair<bool, std::string> &res) {
            std::vector<float> got(rows);
            out.download(stream, luisa::span<float>{got.data(), got.size()});
            auto rep = verify_buffers_near(luisa::span<const float>{got.data(), got.size()},
                                           luisa::span<const float>{href.data(), href.size()},
                                           1e-4, arm);
            auto guard = out.verify_guards(stream, arm);
            bool ok = rep.ok() && guard.ok();
            std::ostringstream ss;
            ss << (ok ? "PASS" : "FAIL") << " rows=" << rows << " k=" << k << ": "
               << format_verify_report(rep, "dot") << "; " << format_verify_report(guard, "guard");
            if (!ok) { LUISA_WARNING("ilp_multi_accumulator_dot {} verification failed: {}", arm, ss.str()); }
            res = {ok, ss.str()};
        };
        verify("baseline", out_base, base_out);
        verify("optimized", out_opt, opt_out);
    };

    std::pair<bool, std::string> small_b, small_o, ragged_b, ragged_o, bench_b, bench_o;
    check_shape(kDotSmallRows, kDotSmallK, 0x10203040u, small_b, small_o);
    check_shape(kDotSmallRows, kDotRaggedK, 0x50607080u, ragged_b, ragged_o);
    check_shape(kDotBenchRows, kDotBenchK, 0x90a0b0c0u, bench_b, bench_o);

    base.verified = small_b.first && ragged_b.first && bench_b.first;
    base.correctness_detail = small_b.second + " | " + ragged_b.second + " | " + bench_b.second;
    optimized.verified = small_o.first && ragged_o.first && bench_o.first;
    optimized.correctness_detail = small_o.second + " | " + ragged_o.second + " | " + bench_o.second;

    // Timed problem: 8192 rows x K=1024.
    constexpr uint32_t ROWS = kDotBenchRows;
    constexpr uint32_t K = kDotBenchK;
    std::vector<float> ha(static_cast<size_t>(ROWS) * K);
    std::vector<float> hb(static_cast<size_t>(ROWS) * K);
    fill_deterministic(luisa::span<float>{ha.data(), ha.size()}, 0x90a0b0c0u);
    fill_deterministic(luisa::span<float>{hb.data(), hb.size()}, 0x90a0b0c0u ^ 0x2468ace0u);
    std::vector<float> interior(ROWS, -777.0f);
    auto a_buf = device.create_buffer<float>(ha.size());
    auto b_buf = device.create_buffer<float>(hb.size());
    Canary<float> out_base{device, ROWS, 64u};
    Canary<float> out_opt{device, ROWS, 64u};
    stream << a_buf.copy_from(luisa::span<const float>{ha.data(), ha.size()})
           << b_buf.copy_from(luisa::span<const float>{hb.data(), hb.size()}) << synchronize();
    out_base.upload(stream, luisa::span<const float>{interior});
    out_opt.upload(stream, luisa::span<const float>{interior});
    stream.synchronize();

    auto enqueue_base = [&] {
        stream << base_shader(a_buf, b_buf, out_base.view(), ROWS, K).dispatch(ROWS);
    };
    auto enqueue_opt = [&] {
        stream << opt_shader(a_buf, b_buf, out_opt.view(), ROWS, K).dispatch(ROWS);
    };

    base.bytes_moved = (2.0 * static_cast<double>(ROWS) * K + ROWS) * sizeof(float);
    optimized.bytes_moved = base.bytes_moved;
    base.flops = 2.0 * static_cast<double>(ROWS) * K;
    optimized.flops = base.flops;

    run_ab(ctx, enqueue_base, enqueue_opt, base, optimized);

    if (!ctx.opt.verify_only) {
        auto base_guard_t = out_base.verify_guards(stream, "baseline_after_timing");
        auto opt_guard_t = out_opt.verify_guards(stream, "optimized_after_timing");
        stream << a_buf.copy_from(luisa::span<const float>{ha.data(), ha.size()})
               << b_buf.copy_from(luisa::span<const float>{hb.data(), hb.size()}) << synchronize();
        out_base.upload(stream, luisa::span<const float>{interior});
        out_opt.upload(stream, luisa::span<const float>{interior});
        stream.synchronize();
        enqueue_base();
        enqueue_opt();
        stream.synchronize();
        std::vector<float> href;
        host_oracle(ha, hb, ROWS, K, href);
        auto verify_post = [&](const char *arm, Canary<float> &out) {
            std::vector<float> got(ROWS);
            out.download(stream, luisa::span<float>{got.data(), got.size()});
            auto rep = verify_buffers_near(luisa::span<const float>{got.data(), got.size()},
                                           luisa::span<const float>{href.data(), href.size()},
                                           1e-4, arm);
            auto guard = out.verify_guards(stream, arm);
            if (!rep.ok() || !guard.ok()) {
                LUISA_WARNING("ilp_multi_accumulator_dot {} post-timing check failed: {} ; {}",
                              arm, format_verify_report(rep, "dot"),
                              format_verify_report(guard, "guard"));
            }
            return rep.ok() && guard.ok();
        };
        auto base_post = verify_post("baseline_post", out_base);
        auto opt_post = verify_post("optimized_post", out_opt);
        std::vector<float> a_chk(ha.size()), b_chk(hb.size());
        stream << a_buf.copy_to(luisa::span<float>{a_chk.data(), a_chk.size()})
               << b_buf.copy_to(luisa::span<float>{b_chk.data(), b_chk.size()}) << synchronize();
        bool intact = std::memcmp(a_chk.data(), ha.data(), ha.size() * sizeof(float)) == 0 &&
                      std::memcmp(b_chk.data(), hb.data(), hb.size() * sizeof(float)) == 0;
        if (!intact) { LUISA_WARNING("ilp_multi_accumulator_dot input buffers corrupted"); }
        base.verified = base.verified && base_guard_t.ok() && base_post && intact;
        optimized.verified = optimized.verified && opt_guard_t.ok() && opt_post && intact;
        base.correctness_detail += std::string{" | post-timing: "} +
                                   (base_guard_t.ok() && base_post && intact ? "PASS" : "FAIL");
        optimized.correctness_detail += std::string{" | post-timing: "} +
                                        (opt_guard_t.ok() && opt_post && intact ? "PASS" : "FAIL");
    }
}

// ---------------------------------------------------------------------------
// Case 6: branchless_select (Candidates #16 - eliminate warp divergence)
//
// Warp-divergent transcendental evaluation over N = 4M + 1337 elements whose
// sign alternates per lane (thread i & 1), so every warp diverges:
//   baseline : for k in 0..3, $if (x > 0) { sin(v)*cos(v) + rsqrt(v+1) }
//              $else { 0.5*sin(2v) + rsqrt(v+1) } with v = |x| + k, written in
//              DIFFERENT syntactic forms so the compiler cannot CSE the two
//              arms; a warp whose lanes alternate sign executes BOTH forms
//              (divergence / predication costs the sum of both arms).
//   optimized: both arms equal 0.5*sin(2v) + rsqrt(v+1) mathematically
//              (sin(v)cos(v) = 0.5 sin(2v)), so hoist abs(x) and evaluate ONE
//              branchless path with 4 sin + 4 rsqrt instead of both arms.
// Why 4 terms: on this RTX 4080 SUPER the CUDA AST/NVRTC route enables fast
// math by default (sin/cos/rsqrt are single MUFU SFU instructions), and the
// kernel is otherwise L2-bandwidth bound (~2.3 TB/s for 8 B/element), so a
// single-term transcendental is hidden behind memory traffic (measured
// NEUTRAL). Summing 4 terms raises the SFU work above the memory roof so the
// experiment measures divergence elimination rather than the DRAM/L2 wall.
// Against the host FP64 oracle a 2e-5 tolerance covers fast-math SFU and
// sin*cos vs 0.5*sin(2x) rounding; both arms are also cross-checked.
// 4M+1337 floats keeps the working set (~48 MB across in+2 outputs) in the
// 64 MB L2.
// ---------------------------------------------------------------------------

constexpr uint32_t kBranchBenchN = (4u * 1024u * 1024u) + 1337u;
constexpr uint32_t kBranchSmallN = 1u << 20u;
constexpr uint32_t kBranchBlock = 256u;

void case_branchless_select(CaseContext &ctx, ArmResult &base, ArmResult &optimized) {
    auto &device = ctx.device;
    auto &stream = ctx.stream;

    auto base_kernel = Kernel1D([](BufferVar<float> in, BufferVar<float> out, UInt n) noexcept {
        set_block_size(kBranchBlock, 1u, 1u);
        auto i = dispatch_id().x;
        $if (i < n) {
            auto x = in.read(i);
            Float y = 0.0f;
            $if (x > 0.0f) {
                for (uint32_t k = 0u; k < 4u; ++k) {
                    auto v = x + static_cast<float>(k);
                    y = y + (sin(v) * cos(v) + rsqrt(v + 1.0f));
                }
            } $else {
                for (uint32_t k = 0u; k < 4u; ++k) {
                    auto v = -x + static_cast<float>(k);
                    y = y + (0.5f * sin(2.0f * v) + rsqrt(v + 1.0f));
                }
            };
            out.write(i, y);
        };
    });

    auto opt_kernel = Kernel1D([](BufferVar<float> in, BufferVar<float> out, UInt n) noexcept {
        set_block_size(kBranchBlock, 1u, 1u);
        auto i = dispatch_id().x;
        $if (i < n) {
            auto x = in.read(i);
            auto ax = abs(x);
            Float y = 0.0f;
            for (uint32_t k = 0u; k < 4u; ++k) {
                auto v = ax + static_cast<float>(k);
                y = y + (0.5f * sin(2.0f * v) + rsqrt(v + 1.0f));
            }
            out.write(i, y);
        };
    });

    auto base_shader = ctx.compile("baseline", base_kernel);
    auto opt_shader = ctx.compile("optimized", opt_kernel);

    auto make_input = [](uint32_t n, uint32_t seed) {
        std::vector<float> hx(n);
        fill_deterministic(luisa::span<float>{hx.data(), hx.size()}, seed);
        for (uint32_t i = 0u; i < n; ++i) {
            float mag = std::fabs(hx[i]) + 0.02f; // never zero -> sign is unambiguous
            hx[i] = (i & 1u) ? -mag : mag;        // alternating sign per lane
        }
        return hx;
    };
    auto make_reference = [](const std::vector<float> &hx) {
        std::vector<float> href(hx.size());
        for (size_t i = 0u; i < hx.size(); ++i) {
            double ax = std::fabs(static_cast<double>(hx[i]));
            double e = 0.0;
            for (uint32_t k = 0u; k < 4u; ++k) {
                double v = ax + static_cast<double>(k);
                e += 0.5 * std::sin(2.0 * v) + 1.0 / std::sqrt(v + 1.0);
            }
            href[i] = static_cast<float>(e);
        }
        return href;
    };

    auto check_shape = [&](uint32_t n, uint32_t seed,
                           std::pair<bool, std::string> &base_out,
                           std::pair<bool, std::string> &opt_out) {
        auto hx = make_input(n, seed);
        auto href = make_reference(hx);
        auto in_buf = device.create_buffer<float>(n);
        Canary<float> out_base{device, n, 64u};
        Canary<float> out_opt{device, n, 64u};
        std::vector<float> interior(n, -777.0f);
        stream << in_buf.copy_from(luisa::span<const float>{hx.data(), hx.size()}) << synchronize();
        out_base.upload(stream, luisa::span<const float>{interior});
        out_opt.upload(stream, luisa::span<const float>{interior});
        stream.synchronize();
        stream << base_shader(in_buf, out_base.view(), n).dispatch(n)
               << opt_shader(in_buf, out_opt.view(), n).dispatch(n)
               << synchronize();
        std::vector<float> got_base(n), got_opt(n);
        out_base.download(stream, luisa::span<float>{got_base.data(), got_base.size()});
        out_opt.download(stream, luisa::span<float>{got_opt.data(), got_opt.size()});
        size_t arm_diff = 0u;
        for (uint32_t i = 0u; i < n; ++i) {
            if (!(std::fabs(got_base[i] - got_opt[i]) <= 2e-5f)) { ++arm_diff; }
        }
        auto rep_b = verify_buffers_near(luisa::span<const float>{got_base.data(), got_base.size()},
                                         luisa::span<const float>{href.data(), href.size()},
                                         2e-5, "baseline");
        auto rep_o = verify_buffers_near(luisa::span<const float>{got_opt.data(), got_opt.size()},
                                         luisa::span<const float>{href.data(), href.size()},
                                         2e-5, "optimized");
        auto gb = out_base.verify_guards(stream, "baseline");
        auto go = out_opt.verify_guards(stream, "optimized");
        bool ok_b = rep_b.ok() && gb.ok();
        bool ok_o = rep_o.ok() && go.ok() && arm_diff == 0u;
        std::ostringstream sb, so;
        sb << (ok_b ? "PASS" : "FAIL") << " n=" << n << ": " << format_verify_report(rep_b, "branchless")
           << "; " << format_verify_report(gb, "guard");
        so << (ok_o ? "PASS" : "FAIL") << " n=" << n << ": " << format_verify_report(rep_o, "branchless")
           << "; " << format_verify_report(go, "guard") << "; arm_diff=" << arm_diff;
        if (!ok_b) { LUISA_WARNING("branchless_select baseline verification failed: {}", sb.str()); }
        if (!ok_o) { LUISA_WARNING("branchless_select optimized verification failed: {}", so.str()); }
        base_out = {ok_b, sb.str()};
        opt_out = {ok_o, so.str()};
    };

    std::pair<bool, std::string> small_b, small_o, bench_b, bench_o;
    check_shape(kBranchSmallN, 0x1a2b3c4du, small_b, small_o);
    check_shape(kBranchBenchN, 0x5e6f7a8bu, bench_b, bench_o);
    base.verified = small_b.first && bench_b.first;
    base.correctness_detail = small_b.second + " | " + bench_b.second;
    optimized.verified = small_o.first && bench_o.first;
    optimized.correctness_detail = small_o.second + " | " + bench_o.second;

    constexpr uint32_t N = kBranchBenchN;
    auto hx = make_input(N, 0x5e6f7a8bu);
    auto href = make_reference(hx);
    std::vector<float> interior(N, -777.0f);
    auto in_buf = device.create_buffer<float>(N);
    Canary<float> out_base{device, N, 64u};
    Canary<float> out_opt{device, N, 64u};
    stream << in_buf.copy_from(luisa::span<const float>{hx.data(), hx.size()}) << synchronize();
    out_base.upload(stream, luisa::span<const float>{interior});
    out_opt.upload(stream, luisa::span<const float>{interior});
    stream.synchronize();

    auto enqueue_base = [&] {
        stream << base_shader(in_buf, out_base.view(), N).dispatch(N);
    };
    auto enqueue_opt = [&] {
        stream << opt_shader(in_buf, out_opt.view(), N).dispatch(N);
    };

    base.bytes_moved = 2.0 * static_cast<double>(N) * sizeof(float);
    optimized.bytes_moved = base.bytes_moved;

    run_ab(ctx, enqueue_base, enqueue_opt, base, optimized);

    if (!ctx.opt.verify_only) {
        auto gb_t = out_base.verify_guards(stream, "baseline_after_timing");
        auto go_t = out_opt.verify_guards(stream, "optimized_after_timing");
        stream << in_buf.copy_from(luisa::span<const float>{hx.data(), hx.size()}) << synchronize();
        out_base.upload(stream, luisa::span<const float>{interior});
        out_opt.upload(stream, luisa::span<const float>{interior});
        stream.synchronize();
        enqueue_base();
        enqueue_opt();
        stream.synchronize();
        std::vector<float> got_base(N), got_opt(N);
        out_base.download(stream, luisa::span<float>{got_base.data(), got_base.size()});
        out_opt.download(stream, luisa::span<float>{got_opt.data(), got_opt.size()});
        auto rep_b = verify_buffers_near(luisa::span<const float>{got_base.data(), got_base.size()},
                                         luisa::span<const float>{href.data(), href.size()},
                                         2e-5, "baseline_post");
        auto rep_o = verify_buffers_near(luisa::span<const float>{got_opt.data(), got_opt.size()},
                                         luisa::span<const float>{href.data(), href.size()},
                                         2e-5, "optimized_post");
        size_t arm_diff = 0u;
        for (uint32_t i = 0u; i < N; ++i) {
            if (!(std::fabs(got_base[i] - got_opt[i]) <= 2e-5f)) { ++arm_diff; }
        }
        auto gb = out_base.verify_guards(stream, "baseline_post");
        auto go = out_opt.verify_guards(stream, "optimized_post");
        std::vector<float> in_chk(N);
        stream << in_buf.copy_to(luisa::span<float>{in_chk.data(), in_chk.size()}) << synchronize();
        bool intact = std::memcmp(in_chk.data(), hx.data(), static_cast<size_t>(N) * sizeof(float)) == 0;
        if (!intact) { LUISA_WARNING("branchless_select input buffer corrupted"); }
        bool base_post = rep_b.ok() && gb.ok() && intact;
        bool opt_post = rep_o.ok() && go.ok() && arm_diff == 0u && intact;
        if (!base_post || !opt_post) {
            LUISA_WARNING("branchless_select post-timing check failed: base={} opt={} arm_diff={}",
                          base_post, opt_post, arm_diff);
        }
        base.verified = base.verified && gb_t.ok() && base_post;
        optimized.verified = optimized.verified && go_t.ok() && opt_post;
        base.correctness_detail += std::string{" | post-timing: "} + (gb_t.ok() && base_post ? "PASS" : "FAIL");
        optimized.correctness_detail += std::string{" | post-timing: "} +
                                        (go_t.ok() && opt_post ? "PASS" : "FAIL");
    }
}

// ---------------------------------------------------------------------------
// Case 9: packed_dp4a_int8_dot (Candidates #12 - DP4A / dot4x8)
//
// Batched INT8 dot product over rows x K_words packed little-endian int8x4
// words (Buffer<uint>, each word = 4 signed bytes), one thread per row:
//   baseline : manually unpack each word: 8 shift/sign-extend sequences
//              (as<int>(w << 24) >> 24 etc.) + 4 int multiplies + 4 adds.
//   optimized: acc = dot4x8(a_word, b_word, acc); Luisa lowers this to
//              CUDA __dp4a, HLSL dot4add_i8packed, SPIR-V OpSDot (when
//              VK_KHR_shader_integer_dot_product is enabled) or an exact
//              bitfield fallback; the 32-bit result is bit-identical everywhere.
// Verification is BIT-EXACT (integer compare) with inputs biased to cover
// -128/127 extremes and mixed bytes, on K_words=256 (K=1024 int8) and ragged
// K_words=257, ragged rows=257 and the 8192x256 benchmark shape.
// ---------------------------------------------------------------------------

constexpr uint32_t kDp4aBenchRows = 8192u;
constexpr uint32_t kDp4aBenchWords = 256u;
constexpr uint32_t kDp4aSmallRows = 257u;
constexpr uint32_t kDp4aRaggedWords = 257u;
constexpr uint32_t kDp4aBlock = 256u;

void case_packed_dp4a_int8_dot(CaseContext &ctx, ArmResult &base, ArmResult &optimized) {
    auto &device = ctx.device;
    auto &stream = ctx.stream;

    auto base_kernel = Kernel1D([](BufferVar<uint> a, BufferVar<uint> b,
                                   BufferVar<int> out, UInt rows, UInt k_words) noexcept {
        set_block_size(kDp4aBlock, 1u, 1u);
        auto r = dispatch_id().x;
        $if (r < rows) {
            auto base_idx = r * k_words;
            Int acc = 0;
            $for (j, 0u, k_words) {
                auto idx = base_idx + j;
                auto aw = a.read(idx);
                auto bw = b.read(idx);
                auto a0 = as<int>(aw << 24u) >> 24;
                auto a1 = as<int>(aw << 16u) >> 24;
                auto a2 = as<int>(aw << 8u) >> 24;
                auto a3 = as<int>(aw) >> 24;
                auto b0 = as<int>(bw << 24u) >> 24;
                auto b1 = as<int>(bw << 16u) >> 24;
                auto b2 = as<int>(bw << 8u) >> 24;
                auto b3 = as<int>(bw) >> 24;
                acc = acc + a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
            };
            out.write(r, acc);
        };
    });

    auto opt_kernel = Kernel1D([](BufferVar<uint> a, BufferVar<uint> b,
                                  BufferVar<int> out, UInt rows, UInt k_words) noexcept {
        set_block_size(kDp4aBlock, 1u, 1u);
        auto r = dispatch_id().x;
        $if (r < rows) {
            auto base_idx = r * k_words;
            Int acc = 0;
            $for (j, 0u, k_words) {
                auto idx = base_idx + j;
                acc = dot4x8(a.read(idx), b.read(idx), acc);
            };
            out.write(r, acc);
        };
    });

    auto base_shader = ctx.compile("baseline", base_kernel);
    auto opt_shader = ctx.compile("optimized", opt_kernel);

    auto make_words = [](size_t count, uint32_t seed, bool extreme_a) {
        std::vector<uint32_t> w(count);
        for (size_t i = 0u; i < count; ++i) {
            uint32_t h = splitmix32(seed ^ (static_cast<uint32_t>(i) * 0x9e3779b9u));
            uint32_t word = h; // 4 random signed bytes
            auto m = static_cast<uint32_t>(i % 17u);
            if (m == 0u) {
                word = extreme_a ? 0x80808080u : 0x7f7f7f7fu; // all -128 / all +127
            } else if (m == 1u) {
                word = extreme_a ? 0x7f7f7f7fu : 0x80808080u;
            } else if (m == 2u) {
                word = 0x807f80ffu; // bytes: -1, -128, 127, -128
            }
            w[i] = word;
        }
        return w;
    };
    auto sext_byte = [](uint32_t w, int k) -> int32_t {
        uint32_t shifted = w << (24 - 8 * k);
        return static_cast<int32_t>(shifted) >> 24;
    };
    auto host_oracle = [&](const std::vector<uint32_t> &ha, const std::vector<uint32_t> &hb,
                           uint32_t rows, uint32_t k_words) {
        std::vector<int> out(rows);
        for (uint32_t r = 0u; r < rows; ++r) {
            int64_t acc = 0;
            auto base_idx = static_cast<size_t>(r) * k_words;
            for (uint32_t j = 0u; j < k_words; ++j) {
                uint32_t aw = ha[base_idx + j];
                uint32_t bw = hb[base_idx + j];
                for (int k = 0; k < 4; ++k) {
                    acc += static_cast<int64_t>(sext_byte(aw, k)) *
                           static_cast<int64_t>(sext_byte(bw, k));
                }
            }
            out[r] = static_cast<int32_t>(static_cast<uint32_t>(acc));
        }
        return out;
    };

    auto check_shape = [&](uint32_t rows, uint32_t k_words, uint32_t seed,
                           std::pair<bool, std::string> &base_out,
                           std::pair<bool, std::string> &opt_out) {
        auto ha = make_words(static_cast<size_t>(rows) * k_words, seed, true);
        auto hb = make_words(static_cast<size_t>(rows) * k_words, seed ^ 0x44444444u, false);
        auto expected = host_oracle(ha, hb, rows, k_words);
        auto a_buf = device.create_buffer<uint>(ha.size());
        auto b_buf = device.create_buffer<uint>(hb.size());
        Canary<int> out_base{device, rows, 64u};
        Canary<int> out_opt{device, rows, 64u};
        std::vector<int> interior(rows, -777);
        stream << a_buf.copy_from(luisa::span<const uint32_t>{ha.data(), ha.size()})
               << b_buf.copy_from(luisa::span<const uint32_t>{hb.data(), hb.size()}) << synchronize();
        out_base.upload(stream, luisa::span<const int>{interior.data(), interior.size()});
        out_opt.upload(stream, luisa::span<const int>{interior.data(), interior.size()});
        stream.synchronize();
        stream << base_shader(a_buf, b_buf, out_base.view(), rows, k_words).dispatch(rows)
               << opt_shader(a_buf, b_buf, out_opt.view(), rows, k_words).dispatch(rows)
               << synchronize();
        auto verify = [&](const char *arm, Canary<int> &out,
                          std::pair<bool, std::string> &res) {
            std::vector<int> got(rows);
            out.download(stream, luisa::span<int>{got.data(), got.size()});
            auto rep = verify_int_exact(luisa::span<const int>{got.data(), got.size()},
                                        luisa::span<const int>{expected.data(), expected.size()},
                                        arm);
            auto guard = out.verify_guards(stream, arm);
            bool ok = rep.ok() && guard.ok();
            std::ostringstream ss;
            ss << (ok ? "PASS" : "FAIL") << " rows=" << rows << " words=" << k_words << " (exact): "
               << format_verify_report(rep, "dp4a") << "; " << format_verify_report(guard, "guard");
            if (!ok) { LUISA_WARNING("packed_dp4a_int8_dot {} verification failed: {}", arm, ss.str()); }
            res = {ok, ss.str()};
        };
        verify("baseline", out_base, base_out);
        verify("optimized", out_opt, opt_out);
    };

    std::pair<bool, std::string> small_b, small_o, ragged_b, ragged_o, bench_b, bench_o;
    check_shape(kDp4aSmallRows, kDp4aBenchWords, 0x0f0f0f0fu, small_b, small_o);
    check_shape(kDp4aSmallRows, kDp4aRaggedWords, 0x1e1e1e1eu, ragged_b, ragged_o);
    check_shape(kDp4aBenchRows, kDp4aBenchWords, 0x2d2d2d2du, bench_b, bench_o);

    base.verified = small_b.first && ragged_b.first && bench_b.first;
    base.correctness_detail = small_b.second + " | " + ragged_b.second + " | " + bench_b.second;
    optimized.verified = small_o.first && ragged_o.first && bench_o.first;
    optimized.correctness_detail = small_o.second + " | " + ragged_o.second + " | " + bench_o.second;

    // Timed problem: 8192 rows x 256 packed words (K = 1024 int8).
    constexpr uint32_t ROWS = kDp4aBenchRows;
    constexpr uint32_t WORDS = kDp4aBenchWords;
    auto ha = make_words(static_cast<size_t>(ROWS) * WORDS, 0x2d2d2d2du, true);
    auto hb = make_words(static_cast<size_t>(ROWS) * WORDS, 0x2d2d2d2du ^ 0x44444444u, false);
    std::vector<int> interior(ROWS, -777);
    auto a_buf = device.create_buffer<uint>(ha.size());
    auto b_buf = device.create_buffer<uint>(hb.size());
    Canary<int> out_base{device, ROWS, 64u};
    Canary<int> out_opt{device, ROWS, 64u};
    stream << a_buf.copy_from(luisa::span<const uint32_t>{ha.data(), ha.size()})
           << b_buf.copy_from(luisa::span<const uint32_t>{hb.data(), hb.size()}) << synchronize();
    out_base.upload(stream, luisa::span<const int>{interior.data(), interior.size()});
    out_opt.upload(stream, luisa::span<const int>{interior.data(), interior.size()});
    stream.synchronize();

    auto enqueue_base = [&] {
        stream << base_shader(a_buf, b_buf, out_base.view(), ROWS, WORDS).dispatch(ROWS);
    };
    auto enqueue_opt = [&] {
        stream << opt_shader(a_buf, b_buf, out_opt.view(), ROWS, WORDS).dispatch(ROWS);
    };

    base.bytes_moved = (2.0 * static_cast<double>(ROWS) * WORDS + ROWS) * sizeof(uint32_t);
    optimized.bytes_moved = base.bytes_moved;
    base.flops = 2.0 * static_cast<double>(ROWS) * WORDS * 4.0; // int8 MACs counted as 2 ops
    optimized.flops = base.flops;

    run_ab(ctx, enqueue_base, enqueue_opt, base, optimized);

    if (!ctx.opt.verify_only) {
        auto gb_t = out_base.verify_guards(stream, "baseline_after_timing");
        auto go_t = out_opt.verify_guards(stream, "optimized_after_timing");
        stream << a_buf.copy_from(luisa::span<const uint32_t>{ha.data(), ha.size()})
               << b_buf.copy_from(luisa::span<const uint32_t>{hb.data(), hb.size()}) << synchronize();
        out_base.upload(stream, luisa::span<const int>{interior.data(), interior.size()});
        out_opt.upload(stream, luisa::span<const int>{interior.data(), interior.size()});
        stream.synchronize();
        enqueue_base();
        enqueue_opt();
        stream.synchronize();
        auto expected = host_oracle(ha, hb, ROWS, WORDS);
        auto verify_post = [&](const char *arm, Canary<int> &out) {
            std::vector<int> got(ROWS);
            out.download(stream, luisa::span<int>{got.data(), got.size()});
            auto rep = verify_int_exact(luisa::span<const int>{got.data(), got.size()},
                                        luisa::span<const int>{expected.data(), expected.size()},
                                        arm);
            auto guard = out.verify_guards(stream, arm);
            if (!rep.ok() || !guard.ok()) {
                LUISA_WARNING("packed_dp4a_int8_dot {} post-timing check failed: {} ; {}",
                              arm, format_verify_report(rep, "dp4a"),
                              format_verify_report(guard, "guard"));
            }
            return rep.ok() && guard.ok();
        };
        auto base_post = verify_post("baseline_post", out_base);
        auto opt_post = verify_post("optimized_post", out_opt);
        std::vector<uint32_t> a_chk(ha.size()), b_chk(hb.size());
        stream << a_buf.copy_to(luisa::span<uint32_t>{a_chk.data(), a_chk.size()})
               << b_buf.copy_to(luisa::span<uint32_t>{b_chk.data(), b_chk.size()}) << synchronize();
        bool intact = std::memcmp(a_chk.data(), ha.data(), ha.size() * sizeof(uint32_t)) == 0 &&
                      std::memcmp(b_chk.data(), hb.data(), hb.size() * sizeof(uint32_t)) == 0;
        if (!intact) { LUISA_WARNING("packed_dp4a_int8_dot input buffers corrupted"); }
        base.verified = base.verified && gb_t.ok() && base_post && intact;
        optimized.verified = optimized.verified && go_t.ok() && opt_post && intact;
        base.correctness_detail += std::string{" | post-timing: "} +
                                   (gb_t.ok() && base_post && intact ? "PASS" : "FAIL");
        optimized.correctness_detail += std::string{" | post-timing: "} +
                                        (go_t.ok() && opt_post && intact ? "PASS" : "FAIL");
    }
}

void register_cases() {
    register_case(BenchCase{
        .name = "ilp_multi_accumulator_dot",
        .description = "Batched FP32 dot product 8192 rows x K=1024 (runtime K, one thread per row, 32 blocks): single serial fma chain vs 4 independent accumulators unrolled by 4 + guarded tail",
        .source_ref = "OPTIMIZATION_CANDIDATES.md #15 (optimize_content/docs/nvidia_docs/cuda-c-best-practices-guide.md §11.2 Hiding Register Dependencies; cloudrift-gpu-matmul-optimization.md Loop/ILP; aleksagordic-matmul.md Compute)",
        .expectation = Expectation::Any,
        .run = case_ilp_multi_accumulator_dot});
    register_case(BenchCase{
        .name = "branchless_select",
        .description = "4M+1337 elements, alternating per-lane sign, 4-term transcendental sum: divergent $if (x>0) with sin*cos arm vs 0.5*sin(2v) arm vs abs(x)-hoisted single branchless path",
        .source_ref = "OPTIMIZATION_CANDIDATES.md #16 (optimize_content/docs/nvidia_docs/cuda-c-best-practices-guide.md §12.1.2 Control Flow, §13.1 Branching and Divergence, §13.2 Branch Predication)",
        .expectation = Expectation::Any,
        .run = case_branchless_select});
    register_case(BenchCase{
        .name = "packed_dp4a_int8_dot",
        .description = "Batched INT8 dot product 8192 rows x 256 packed int8x4 words (K=1024): manual shift/sign-extend byte unpack + 4 mul/add vs dot4x8 DP4A; bit-exact on signed extremes and ragged K_words=257",
        .source_ref = "OPTIMIZATION_CANDIDATES.md #12 (optimize_content/docs/nvidia_docs/cuda-c-best-practices-guide.md §12.1.9 Math Libraries; pascal-tuning-guide.md §1.4.2.2 INT8 Dot Product; parallel-thread-execution.md §5.2.5 Packed Data Types)",
        .expectation = Expectation::Any,
        .run = case_packed_dp4a_int8_dot});
}

}// namespace luisa::test::doc_opt::compute

namespace luisa::test::doc_opt {

void register_compute_cases() {
    compute::register_cases();
}

}// namespace luisa::test::doc_opt
