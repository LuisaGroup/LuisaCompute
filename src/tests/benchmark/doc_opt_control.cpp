// Document-sourced optimization verification suite: control-flow, index math,
// atomics and the stretch tensor-core case (Candidates #17, #25, #11).
//
// All helpers live in `luisa::test::doc_opt::control` (unique namespace for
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

namespace luisa::test::doc_opt::control {

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::test::ab;
using namespace luisa::test::doc_opt::util;

// ---------------------------------------------------------------------------
// Case 4: runtime_div_mod_elimination (Candidates #17 - avoid runtime div/mod)
//
// 3D volume weighted transform over a runtime W x H x D grid:
//   out[i] = in[i] * (x * 0.5 + y * 0.25 + z * 0.125),  i = (z * H + y) * W + x
//   baseline : Kernel1D with runtime `w, h` kernel arguments; every thread
//              decomposes the flat index with runtime `i % w`, `i / w`,
//              `t % h`, `t / h` (two 32-bit runtime integer divisions per
//              element, emitted as full div.u32 sequences).
//   optimized: Kernel3D that reads the hardware-provided `dispatch_id().xyz()`
//              directly (zero integer division); the flat index is rebuilt with
//              two multiply-adds from the same runtime w, h.
// All dimensions are runtime kernel arguments (never compile-time constants) so
// the compiler cannot strength-reduce the baseline divisions. The weighting
// expression only uses exact power-of-two scales, so the result is bit-exact
// against the host oracle on every backend.
// ---------------------------------------------------------------------------

constexpr uint32_t kDivBenchW = 1920u;
constexpr uint32_t kDivBenchH = 1080u;
constexpr uint32_t kDivBenchD = 3u;
constexpr uint32_t kDivAlignedW = 256u;
constexpr uint32_t kDivAlignedH = 128u;
constexpr uint32_t kDivAlignedD = 64u;
constexpr uint32_t kDivRaggedW = 257u;
constexpr uint32_t kDivRaggedH = 129u;
constexpr uint32_t kDivRaggedD = 63u;
constexpr uint32_t kDivBlock = 256u;
constexpr uint32_t kDivBlockX = 32u;
constexpr uint32_t kDivBlockY = 8u;

void case_runtime_div_mod_elimination(CaseContext &ctx, ArmResult &base, ArmResult &optimized) {
    auto &device = ctx.device;
    auto &stream = ctx.stream;

    auto base_kernel = Kernel2D([](BufferVar<float> src, BufferVar<float> dst,
                                   UInt total, UInt w, UInt h) noexcept {
        set_block_size(kDivBlock, 1u, 1u);
        auto i = linear_dispatch_id();
        $if (i < total) {
            auto x = i % w;
            auto t = i / w;
            auto y = t % h;
            auto z = t / h;
            auto wgt = cast<float>(x) * 0.5f +
                       cast<float>(y) * 0.25f +
                       cast<float>(z) * 0.125f;
            dst.write(i, src.read(i) * wgt);
        };
    });

    auto opt_kernel = Kernel3D([](BufferVar<float> src, BufferVar<float> dst,
                                  UInt w, UInt h, UInt d) noexcept {
        set_block_size(kDivBlockX, kDivBlockY, 1u);
        auto p = dispatch_id();
        auto x = p.x;
        auto y = p.y;
        auto z = p.z;
        $if (x < w & y < h & z < d) {
            auto wgt = cast<float>(x) * 0.5f +
                       cast<float>(y) * 0.25f +
                       cast<float>(z) * 0.125f;
            auto i = (z * h + y) * w + x;
            dst.write(i, src.read(i) * wgt);
        };
    });

    auto base_shader = ctx.compile("baseline", base_kernel);
    auto opt_shader = ctx.compile("optimized", opt_kernel);

    // Host oracle: bit-exact FP32 expression (only exact power-of-two scales,
    // so FMA contraction and evaluation order cannot change a single bit).
    auto oracle_value = [](float v, uint32_t x, uint32_t y, uint32_t z) noexcept {
        float wgt = static_cast<float>(x) * 0.5f +
                    static_cast<float>(y) * 0.25f +
                    static_cast<float>(z) * 0.125f;
        return v * wgt;
    };

    auto check_shape = [&](uint32_t w, uint32_t h, uint32_t d, uint32_t seed,
                           std::pair<bool, std::string> &base_out,
                           std::pair<bool, std::string> &opt_out) {
        uint32_t total = w * h * d;
        std::vector<float> hsrc(total);
        fill_deterministic(luisa::span<float>{hsrc.data(), hsrc.size()}, seed);
        std::vector<float> href(total);
        for (uint32_t z = 0u; z < d; ++z) {
            for (uint32_t y = 0u; y < h; ++y) {
                for (uint32_t x = 0u; x < w; ++x) {
                    auto i = (z * h + y) * w + x;
                    href[i] = oracle_value(hsrc[i], x, y, z);
                }
            }
        }
        auto src_buf = device.create_buffer<float>(total);
        Canary<float> dst_base{device, total, 64u};
        Canary<float> dst_opt{device, total, 64u};
        std::vector<float> interior(total, -777.0f);
        stream << src_buf.copy_from(luisa::span<const float>{hsrc.data(), hsrc.size()}) << synchronize();
        dst_base.upload(stream, luisa::span<const float>{interior});
        dst_opt.upload(stream, luisa::span<const float>{interior});
        stream.synchronize();
        auto split = make_grid_split(total, kDivBlock);
        stream << base_shader(src_buf, dst_base.view(), total, w, h).dispatch(split.d1, split.d2)
               << opt_shader(src_buf, dst_opt.view(), w, h, d).dispatch(w, h, d)
               << synchronize();
        auto verify = [&](const char *arm, Canary<float> &dst,
                          std::pair<bool, std::string> &res) {
            std::vector<float> got(total);
            dst.download(stream, luisa::span<float>{got.data(), got.size()});
            auto rep = verify_buffers_exact(luisa::span<const float>{got.data(), got.size()},
                                            luisa::span<const float>{href.data(), href.size()}, arm);
            auto guard = dst.verify_guards(stream, arm);
            bool ok = rep.ok() && guard.ok();
            std::ostringstream ss;
            ss << (ok ? "PASS" : "FAIL") << " " << w << "x" << h << "x" << d << " (exact): "
               << format_verify_report(rep, "volume") << "; " << format_verify_report(guard, "guard");
            if (!ok) { LUISA_WARNING("runtime_div_mod_elimination {} verification failed: {}", arm, ss.str()); }
            res = {ok, ss.str()};
        };
        verify("baseline", dst_base, base_out);
        verify("optimized", dst_opt, opt_out);
    };

    std::pair<bool, std::string> aligned_b, aligned_o, ragged_b, ragged_o, bench_b, bench_o;
    check_shape(kDivAlignedW, kDivAlignedH, kDivAlignedD, 0xa1b2c3d4u, aligned_b, aligned_o);
    check_shape(kDivRaggedW, kDivRaggedH, kDivRaggedD, 0xb2c3d4e5u, ragged_b, ragged_o);
    check_shape(kDivBenchW, kDivBenchH, kDivBenchD, 0xc3d4e5f6u, bench_b, bench_o);

    base.verified = aligned_b.first && ragged_b.first && bench_b.first;
    base.correctness_detail = aligned_b.second + " | " + ragged_b.second + " | " + bench_b.second;
    optimized.verified = aligned_o.first && ragged_o.first && bench_o.first;
    optimized.correctness_detail = aligned_o.second + " | " + ragged_o.second + " | " + bench_o.second;

    // Timed problem: 1920 x 1080 x 3 (6,220,800 elements).
    constexpr uint32_t W = kDivBenchW;
    constexpr uint32_t H = kDivBenchH;
    constexpr uint32_t D = kDivBenchD;
    constexpr uint32_t TOTAL = W * H * D;
    std::vector<float> hsrc(TOTAL);
    fill_deterministic(luisa::span<float>{hsrc.data(), hsrc.size()}, 0xc3d4e5f6u);
    std::vector<float> interior(TOTAL, -777.0f);
    auto src_buf = device.create_buffer<float>(TOTAL);
    Canary<float> dst_base{device, TOTAL, 64u};
    Canary<float> dst_opt{device, TOTAL, 64u};
    stream << src_buf.copy_from(luisa::span<const float>{hsrc.data(), hsrc.size()}) << synchronize();
    dst_base.upload(stream, luisa::span<const float>{interior});
    dst_opt.upload(stream, luisa::span<const float>{interior});
    stream.synchronize();
    auto split = make_grid_split(TOTAL, kDivBlock);

    auto enqueue_base = [&] {
        stream << base_shader(src_buf, dst_base.view(), TOTAL, W, H).dispatch(split.d1, split.d2);
    };
    auto enqueue_opt = [&] {
        stream << opt_shader(src_buf, dst_opt.view(), W, H, D).dispatch(W, H, D);
    };

    base.bytes_moved = 2.0 * static_cast<double>(TOTAL) * sizeof(float);
    optimized.bytes_moved = base.bytes_moved;

    run_ab(ctx, enqueue_base, enqueue_opt, base, optimized);

    if (!ctx.opt.verify_only) {
        auto base_guard_t = dst_base.verify_guards(stream, "baseline_after_timing");
        auto opt_guard_t = dst_opt.verify_guards(stream, "optimized_after_timing");
        stream << src_buf.copy_from(luisa::span<const float>{hsrc.data(), hsrc.size()}) << synchronize();
        dst_base.upload(stream, luisa::span<const float>{interior});
        dst_opt.upload(stream, luisa::span<const float>{interior});
        stream.synchronize();
        enqueue_base();
        enqueue_opt();
        stream.synchronize();
        std::vector<float> href(TOTAL);
        for (uint32_t z = 0u; z < D; ++z) {
            for (uint32_t y = 0u; y < H; ++y) {
                for (uint32_t x = 0u; x < W; ++x) {
                    auto i = (z * H + y) * W + x;
                    href[i] = oracle_value(hsrc[i], x, y, z);
                }
            }
        }
        auto verify_post = [&](const char *arm, Canary<float> &dst) {
            std::vector<float> got(TOTAL);
            dst.download(stream, luisa::span<float>{got.data(), got.size()});
            auto rep = verify_buffers_exact(luisa::span<const float>{got.data(), got.size()},
                                            luisa::span<const float>{href.data(), href.size()}, arm);
            auto guard = dst.verify_guards(stream, arm);
            if (!rep.ok() || !guard.ok()) {
                LUISA_WARNING("runtime_div_mod_elimination {} post-timing check failed: {} ; {}",
                              arm, format_verify_report(rep, "volume"),
                              format_verify_report(guard, "guard"));
            }
            return rep.ok() && guard.ok();
        };
        auto base_post = verify_post("baseline_post", dst_base);
        auto opt_post = verify_post("optimized_post", dst_opt);
        std::vector<float> src_check(TOTAL);
        stream << src_buf.copy_to(luisa::span<float>{src_check.data(), src_check.size()}) << synchronize();
        bool intact = verify_buffers_exact(luisa::span<const float>{src_check.data(), src_check.size()},
                                           luisa::span<const float>{hsrc.data(), hsrc.size()}).ok();
        if (!intact) { LUISA_WARNING("runtime_div_mod_elimination source buffer corrupted"); }
        base.verified = base.verified && base_guard_t.ok() && base_post && intact;
        optimized.verified = optimized.verified && opt_guard_t.ok() && opt_post && intact;
        base.correctness_detail += std::string{" | post-timing: "} +
                                   (base_guard_t.ok() && base_post && intact ? "PASS" : "FAIL");
        optimized.correctness_detail += std::string{" | post-timing: "} +
                                        (opt_guard_t.ok() && opt_post && intact ? "PASS" : "FAIL");
    }
}

// ---------------------------------------------------------------------------
// Case 7: warp_aggregated_atomics (Candidates #25 - warp-aggregated atomics)
//
// Contended integer accumulation into 256 hot bins over N = 8M + 1337 inputs.
// Every warp in the benchmark maps to ONE bin (bin = (i >> 5) & 255, i.e.
// warp-uniform), so all 32 lanes of each warp target the same address:
//   baseline : every lane issues out.atomic(bin).fetch_add(val): 32 global
//              atomics per warp serialized on the same L2 address.
//   optimized: when warp_active_all_equal(bin) holds, compute
//              warp_active_sum(val) and let warp_is_first_active_lane() commit
//              ONE fetch_add(sum) per warp (32x fewer atomics); otherwise
//              (divergent bins) fall back to the per-lane atomic, which keeps
//              the kernel correct for any bin distribution.
// `bin_shift` is a runtime argument: shift=5 is the warp-uniform benchmark
// mode; shift=0/2 are exercised in verification to cover the divergent fallback
// path. All lanes stay converged at the warp collectives (the ragged `i < n`
// guard only wraps the input load; tail lanes contribute val = 0), so
// __activemask()-based warp intrinsics are well defined.
// Results are uint32 wrap-around sums verified BIT-EXACTLY against a host
// oracle; the output buffer is wrapped in Canary<uint>.
// ---------------------------------------------------------------------------

constexpr uint32_t kAtomBins = 256u;
constexpr uint32_t kAtomBlock = 256u;
constexpr uint32_t kAtomBenchN = (8u * 1024u * 1024u) + 1337u;
constexpr uint32_t kAtomVerifyN = (1u * 1024u * 1024u) + 1337u;

void case_warp_aggregated_atomics(CaseContext &ctx, ArmResult &base, ArmResult &optimized) {
    auto &device = ctx.device;
    auto &stream = ctx.stream;

    auto base_kernel = Kernel2D([](BufferVar<uint> in, BufferVar<uint> out,
                                   UInt n, UInt bin_shift) noexcept {
        set_block_size(kAtomBlock, 1u, 1u);
        auto i = linear_dispatch_id();
        UInt v = 0u;
        $if (i < n) { v = in.read(i); };
        auto bin = (i >> bin_shift) & (kAtomBins - 1u);
        out.atomic(bin).fetch_add(v);
    });

    auto opt_kernel = Kernel2D([](BufferVar<uint> in, BufferVar<uint> out,
                                  UInt n, UInt bin_shift) noexcept {
        set_block_size(kAtomBlock, 1u, 1u);
        auto i = linear_dispatch_id();
        UInt v = 0u;
        $if (i < n) { v = in.read(i); };
        auto bin = (i >> bin_shift) & (kAtomBins - 1u);
        $if (warp_active_all_equal(bin)) {
            auto warp_total = warp_active_sum(v);
            $if (warp_is_first_active_lane()) {
                out.atomic(bin).fetch_add(warp_total);
            };
        } $else {
            out.atomic(bin).fetch_add(v);
        };
    });

    auto base_shader = ctx.compile("baseline", base_kernel);
    auto opt_shader = ctx.compile("optimized", opt_kernel);

    auto make_input = [](uint32_t n, uint32_t seed) {
        std::vector<uint32_t> h(n);
        for (uint32_t i = 0u; i < n; ++i) {
            uint32_t hsh = splitmix32(seed ^ (i * 0x9e3779b9u));
            h[i] = (hsh % 1000u) + 1u; // small positive values, no overflow
        }
        return h;
    };
    auto make_oracle = [](const std::vector<uint32_t> &h, uint32_t bin_shift) {
        std::vector<uint32_t> expected(kAtomBins, 0u);
        std::vector<uint64_t> acc(kAtomBins, 0u);
        for (uint32_t i = 0u; i < h.size(); ++i) {
            auto bin = (i >> bin_shift) & (kAtomBins - 1u);
            acc[bin] += h[i];
        }
        for (uint32_t b = 0u; b < kAtomBins; ++b) { expected[b] = static_cast<uint32_t>(acc[b]); }
        return expected;
    };

    auto check_shape = [&](const char *tag, uint32_t n, uint32_t bin_shift, uint32_t seed,
                           std::pair<bool, std::string> &base_out,
                           std::pair<bool, std::string> &opt_out) {
        auto hin = make_input(n, seed);
        auto expected = make_oracle(hin, bin_shift);
        auto in_buf = device.create_buffer<uint>(n);
        Canary<uint> out_base{device, kAtomBins, 64u};
        Canary<uint> out_opt{device, kAtomBins, 64u};
        std::vector<uint32_t> interior(kAtomBins, 0u); // atomics accumulate on top of the interior
        stream << in_buf.copy_from(luisa::span<const uint32_t>{hin.data(), hin.size()}) << synchronize();
        out_base.upload(stream, luisa::span<const uint32_t>{interior});
        out_opt.upload(stream, luisa::span<const uint32_t>{interior});
        stream.synchronize();
        auto split = make_grid_split(n, kAtomBlock);
        stream << base_shader(in_buf, out_base.view(), n, bin_shift).dispatch(split.d1, split.d2)
               << opt_shader(in_buf, out_opt.view(), n, bin_shift).dispatch(split.d1, split.d2)
               << synchronize();
        auto verify = [&](const char *arm, Canary<uint> &out,
                          std::pair<bool, std::string> &res) {
            std::vector<uint32_t> got(kAtomBins);
            out.download(stream, luisa::span<uint32_t>{got.data(), got.size()});
            auto rep = verify_uint_exact(luisa::span<const uint32_t>{got.data(), got.size()},
                                         luisa::span<const uint32_t>{expected.data(), expected.size()},
                                         arm);
            auto guard = out.verify_guards(stream, arm);
            bool ok = rep.ok() && guard.ok();
            std::ostringstream ss;
            ss << (ok ? "PASS" : "FAIL") << " " << tag << " n=" << n << " shift=" << bin_shift
               << ": " << format_verify_report(rep, "bins") << "; "
               << format_verify_report(guard, "guard");
            if (!ok) { LUISA_WARNING("warp_aggregated_atomics {} verification failed: {}", arm, ss.str()); }
            res = {ok, ss.str()};
        };
        verify("baseline", out_base, base_out);
        verify("optimized", out_opt, opt_out);
    };

    std::pair<bool, std::string> b1, o1, b2, o2, b3, o3, b4, o4, b5, o5;
    check_shape("aligned_warp_uniform", kAtomVerifyN, 5u, 0x11111111u, b1, o1);
    check_shape("divergent_shift0", kAtomVerifyN, 0u, 0x22222222u, b2, o2);
    check_shape("mixed_shift2", kAtomVerifyN, 2u, 0x33333333u, b3, o3);
    check_shape("bench_warp_uniform", kAtomBenchN, 5u, 0x44444444u, b4, o4);

    base.verified = b1.first && b2.first && b3.first && b4.first;
    base.correctness_detail = b1.second + " | " + b2.second + " | " + b3.second + " | " + b4.second;
    optimized.verified = o1.first && o2.first && o3.first && o4.first;
    optimized.correctness_detail = o1.second + " | " + o2.second + " | " + o3.second + " | " + o4.second;

    // Timed problem: N = 8M + 1337, warp-uniform bins (shift 5).
    constexpr uint32_t N = kAtomBenchN;
    constexpr uint32_t SHIFT = 5u;
    auto hin = make_input(N, 0x44444444u);
    auto expected = make_oracle(hin, SHIFT);
    std::vector<uint32_t> interior(kAtomBins, 0u); // atomics accumulate on top of the interior
    auto in_buf = device.create_buffer<uint>(N);
    Canary<uint> out_base{device, kAtomBins, 64u};
    Canary<uint> out_opt{device, kAtomBins, 64u};
    stream << in_buf.copy_from(luisa::span<const uint32_t>{hin.data(), hin.size()}) << synchronize();
    out_base.upload(stream, luisa::span<const uint32_t>{interior});
    out_opt.upload(stream, luisa::span<const uint32_t>{interior});
    stream.synchronize();
    auto split = make_grid_split(N, kAtomBlock);

    auto enqueue_base = [&] {
        stream << base_shader(in_buf, out_base.view(), N, SHIFT).dispatch(split.d1, split.d2);
    };
    auto enqueue_opt = [&] {
        stream << opt_shader(in_buf, out_opt.view(), N, SHIFT).dispatch(split.d1, split.d2);
    };

    base.bytes_moved = static_cast<double>(N) * sizeof(uint32_t);
    optimized.bytes_moved = base.bytes_moved;

    run_ab(ctx, enqueue_base, enqueue_opt, base, optimized);

    if (!ctx.opt.verify_only) {
        auto gb_t = out_base.verify_guards(stream, "baseline_after_timing");
        auto go_t = out_opt.verify_guards(stream, "optimized_after_timing");
        // Fresh zeros in the output interior (atomics are cumulative!) + fresh input.
        std::vector<uint32_t> zeros(kAtomBins, 0u);
        stream << in_buf.copy_from(luisa::span<const uint32_t>{hin.data(), hin.size()}) << synchronize();
        out_base.upload(stream, luisa::span<const uint32_t>{zeros});
        out_opt.upload(stream, luisa::span<const uint32_t>{zeros});
        stream.synchronize();
        enqueue_base();
        enqueue_opt();
        stream.synchronize();
        auto verify_post = [&](const char *arm, Canary<uint> &out) {
            std::vector<uint32_t> got(kAtomBins);
            out.download(stream, luisa::span<uint32_t>{got.data(), got.size()});
            auto rep = verify_uint_exact(luisa::span<const uint32_t>{got.data(), got.size()},
                                         luisa::span<const uint32_t>{expected.data(), expected.size()},
                                         arm);
            auto guard = out.verify_guards(stream, arm);
            if (!rep.ok() || !guard.ok()) {
                LUISA_WARNING("warp_aggregated_atomics {} post-timing check failed: {} ; {}",
                              arm, format_verify_report(rep, "bins"),
                              format_verify_report(guard, "guard"));
            }
            return rep.ok() && guard.ok();
        };
        auto base_post = verify_post("baseline_post", out_base);
        auto opt_post = verify_post("optimized_post", out_opt);
        std::vector<uint32_t> in_chk(N);
        stream << in_buf.copy_to(luisa::span<uint32_t>{in_chk.data(), in_chk.size()}) << synchronize();
        bool intact = std::memcmp(in_chk.data(), hin.data(), static_cast<size_t>(N) * sizeof(uint32_t)) == 0;
        if (!intact) { LUISA_WARNING("warp_aggregated_atomics input buffer corrupted"); }
        base.verified = base.verified && gb_t.ok() && base_post && intact;
        optimized.verified = optimized.verified && go_t.ok() && opt_post && intact;
        base.correctness_detail += std::string{" | post-timing: "} +
                                   (gb_t.ok() && base_post && intact ? "PASS" : "FAIL");
        optimized.correctness_detail += std::string{" | post-timing: "} +
                                        (go_t.ok() && opt_post && intact ? "PASS" : "FAIL");
    }
}

// ---------------------------------------------------------------------------
// Case 11: l2_prefetch_stream (Candidates #20 - L2 prefetch, CUDA-only)
//
// Grid-stride 3-point stencil over a 256 MB streaming buffer (N = 64M + 1337
// floats, 4x larger than the 64 MB L2 so every dispatch streams from DRAM):
//     y[i] = 0.25*x[i-1] + 0.5*x[i] + 0.25*x[i+1]
//   baseline : no explicit prefetch.
//   optimized: same kernel plus one `prefetch_l2(x.device_address() +
//              (i + 8 * stride) * 4)` per grid-stride iteration, i.e. ~5 MB
//              (8 grid strides) of look-ahead into L2 before the line is read.
// prefetch_l2 is CUDA-only (PTX `prefetch.global.L2`); on VK/DX the case is
// skipped cleanly with verified=true and zero samples so full-suite runs on
// those backends still exit 0.
// Both arms compute the identical expression (0.25/0.5 are exact powers of two,
// so FMA contraction cannot change any bit) and are verified against the host
// oracle and against each other. A large Canary<float> guard surrounds y.
// ---------------------------------------------------------------------------

constexpr uint32_t kPrefetchN = (64u * 1024u * 1024u) + 1337u;
constexpr uint32_t kPrefetchSmallN = (1u * 1024u * 1024u) + 1337u;
constexpr uint32_t kPrefetchBlock = 256u;
constexpr uint32_t kPrefetchBlocks = 640u; // 8 blocks/SM on 80 SMs
constexpr uint32_t kPrefetchStride = kPrefetchBlocks * kPrefetchBlock;
constexpr uint32_t kPrefetchAhead = 8u;    // grid strides of look-ahead (~5 MB)

void case_l2_prefetch_stream(CaseContext &ctx, ArmResult &base, ArmResult &optimized) {
    if (std::string_view{ctx.device.backend_name()} != "cuda") {
        mark_skipped(ctx, base, optimized,
                     "l2_prefetch_stream is CUDA-only: prefetch_l2 lowers to PTX prefetch.global.L2 on the CUDA AST route and is rejected on VK/DX");
        return;
    }
    auto &device = ctx.device;
    auto &stream = ctx.stream;

    auto base_kernel = Kernel2D([](BufferVar<float> x, BufferVar<float> y,
                                   UInt n, UInt stride) noexcept {
        set_block_size(kPrefetchBlock, 1u, 1u);
        UInt i = linear_dispatch_id();
        $while (i < n) {
            auto il = max(i, 1u) - 1u;
            auto ir = min(i + 1u, n - 1u);
            auto xl = x.read(il);
            auto xc = x.read(i);
            auto xr = x.read(ir);
            y.write(i, 0.25f * xl + 0.5f * xc + 0.25f * xr);
            i = i + stride;
        };
    });

    auto opt_kernel = Kernel2D([](BufferVar<float> x, BufferVar<float> y,
                                  UInt n, UInt stride) noexcept {
        set_block_size(kPrefetchBlock, 1u, 1u);
        UInt i = linear_dispatch_id();
        $while (i < n) {
            auto pf_i = min(i + stride * kPrefetchAhead, n - 1u);
            prefetch_l2(x.device_address() +
                        cast<uint64_t>(pf_i) * static_cast<uint64_t>(sizeof(float)));
            auto il = max(i, 1u) - 1u;
            auto ir = min(i + 1u, n - 1u);
            auto xl = x.read(il);
            auto xc = x.read(i);
            auto xr = x.read(ir);
            y.write(i, 0.25f * xl + 0.5f * xc + 0.25f * xr);
            i = i + stride;
        };
    });

    auto base_shader = ctx.compile("baseline", base_kernel);
    auto opt_shader = ctx.compile("optimized", opt_kernel);

    auto make_reference = [](const std::vector<float> &hx) {
        size_t n = hx.size();
        std::vector<float> ref(n);
        for (size_t i = 0u; i < n; ++i) {
            float xl = hx[i > 0u ? i - 1u : 0u];
            float xc = hx[i];
            float xr = hx[i + 1u < n ? i + 1u : n - 1u];
            ref[i] = 0.25f * xl + 0.5f * xc + 0.25f * xr;
        }
        return ref;
    };

    auto check_shape = [&](uint32_t n, uint32_t seed,
                           std::pair<bool, std::string> &base_out,
                           std::pair<bool, std::string> &opt_out) {
        std::vector<float> hx(n);
        fill_deterministic(luisa::span<float>{hx.data(), hx.size()}, seed);
        auto ref = make_reference(hx);
        auto x_buf = device.create_buffer<float>(n);
        Canary<float> y_base{device, n, 64u};
        Canary<float> y_opt{device, n, 64u};
        std::vector<float> interior(n, -777.0f);
        stream << x_buf.copy_from(luisa::span<const float>{hx.data(), hx.size()}) << synchronize();
        y_base.upload(stream, luisa::span<const float>{interior});
        y_opt.upload(stream, luisa::span<const float>{interior});
        stream.synchronize();
        stream << base_shader(x_buf, y_base.view(), n, kPrefetchStride).dispatch(kPrefetchStride, 1u)
               << opt_shader(x_buf, y_opt.view(), n, kPrefetchStride).dispatch(kPrefetchStride, 1u)
               << synchronize();
        std::vector<float> got_base(n), got_opt(n);
        y_base.download(stream, luisa::span<float>{got_base.data(), got_base.size()});
        y_opt.download(stream, luisa::span<float>{got_opt.data(), got_opt.size()});
        size_t arm_diff = 0u;
        for (uint32_t i = 0u; i < n; ++i) {
            if (!(got_base[i] == got_opt[i])) { ++arm_diff; }
        }
        auto rep_b = verify_buffers_near(luisa::span<const float>{got_base.data(), got_base.size()},
                                         luisa::span<const float>{ref.data(), ref.size()},
                                         1e-6, "baseline");
        auto rep_o = verify_buffers_near(luisa::span<const float>{got_opt.data(), got_opt.size()},
                                         luisa::span<const float>{ref.data(), ref.size()},
                                         1e-6, "optimized");
        auto gb = y_base.verify_guards(stream, "baseline");
        auto go = y_opt.verify_guards(stream, "optimized");
        bool ok_b = rep_b.ok() && gb.ok();
        bool ok_o = rep_o.ok() && go.ok() && arm_diff == 0u;
        std::ostringstream sb, so;
        sb << (ok_b ? "PASS" : "FAIL") << " n=" << n << ": " << format_verify_report(rep_b, "stencil")
           << "; " << format_verify_report(gb, "guard");
        so << (ok_o ? "PASS" : "FAIL") << " n=" << n << ": " << format_verify_report(rep_o, "stencil")
           << "; " << format_verify_report(go, "guard") << "; arm_bitwise_diff=" << arm_diff;
        if (!ok_b) { LUISA_WARNING("l2_prefetch_stream baseline verification failed: {}", sb.str()); }
        if (!ok_o) { LUISA_WARNING("l2_prefetch_stream optimized verification failed: {}", so.str()); }
        base_out = {ok_b, sb.str()};
        opt_out = {ok_o, so.str()};
    };

    std::pair<bool, std::string> small_b, small_o, bench_b, bench_o;
    check_shape(kPrefetchSmallN, 0x6a5b4c3du, small_b, small_o);
    check_shape(kPrefetchN, 0x7b6c5d4eu, bench_b, bench_o);
    base.verified = small_b.first && bench_b.first;
    base.correctness_detail = small_b.second + " | " + bench_b.second;
    optimized.verified = small_o.first && bench_o.first;
    optimized.correctness_detail = small_o.second + " | " + bench_o.second;

    // Timed problem: N = 64M + 1337 (256 MB in + 256 MB out).
    constexpr uint32_t N = kPrefetchN;
    std::vector<float> hx(N);
    fill_deterministic(luisa::span<float>{hx.data(), hx.size()}, 0x7b6c5d4eu);
    std::vector<float> interior(N, -777.0f);
    auto x_buf = device.create_buffer<float>(N);
    Canary<float> y_base{device, N, 64u};
    Canary<float> y_opt{device, N, 64u};
    stream << x_buf.copy_from(luisa::span<const float>{hx.data(), hx.size()}) << synchronize();
    y_base.upload(stream, luisa::span<const float>{interior});
    y_opt.upload(stream, luisa::span<const float>{interior});
    stream.synchronize();

    auto enqueue_base = [&] {
        stream << base_shader(x_buf, y_base.view(), N, kPrefetchStride).dispatch(kPrefetchStride, 1u);
    };
    auto enqueue_opt = [&] {
        stream << opt_shader(x_buf, y_opt.view(), N, kPrefetchStride).dispatch(kPrefetchStride, 1u);
    };

    base.bytes_moved = 2.0 * static_cast<double>(N) * sizeof(float);
    optimized.bytes_moved = base.bytes_moved;
    base.flops = 4.0 * static_cast<double>(N);
    optimized.flops = base.flops;

    run_ab(ctx, enqueue_base, enqueue_opt, base, optimized);

    if (!ctx.opt.verify_only) {
        auto gb_t = y_base.verify_guards(stream, "baseline_after_timing");
        auto go_t = y_opt.verify_guards(stream, "optimized_after_timing");
        stream << x_buf.copy_from(luisa::span<const float>{hx.data(), hx.size()}) << synchronize();
        y_base.upload(stream, luisa::span<const float>{interior});
        y_opt.upload(stream, luisa::span<const float>{interior});
        stream.synchronize();
        enqueue_base();
        enqueue_opt();
        stream.synchronize();
        auto ref = make_reference(hx);
        std::vector<float> got_base(N), got_opt(N);
        y_base.download(stream, luisa::span<float>{got_base.data(), got_base.size()});
        y_opt.download(stream, luisa::span<float>{got_opt.data(), got_opt.size()});
        auto rep_b = verify_buffers_near(luisa::span<const float>{got_base.data(), got_base.size()},
                                         luisa::span<const float>{ref.data(), ref.size()},
                                         1e-6, "baseline_post");
        auto rep_o = verify_buffers_near(luisa::span<const float>{got_opt.data(), got_opt.size()},
                                         luisa::span<const float>{ref.data(), ref.size()},
                                         1e-6, "optimized_post");
        size_t arm_diff = 0u;
        for (uint32_t i = 0u; i < N; ++i) {
            if (!(got_base[i] == got_opt[i])) { ++arm_diff; }
        }
        auto gb = y_base.verify_guards(stream, "baseline_post");
        auto go = y_opt.verify_guards(stream, "optimized_post");
        std::vector<float> x_chk(N);
        stream << x_buf.copy_to(luisa::span<float>{x_chk.data(), x_chk.size()}) << synchronize();
        bool intact = std::memcmp(x_chk.data(), hx.data(), static_cast<size_t>(N) * sizeof(float)) == 0;
        if (!intact) { LUISA_WARNING("l2_prefetch_stream input buffer corrupted"); }
        bool base_post = rep_b.ok() && gb.ok() && intact;
        bool opt_post = rep_o.ok() && go.ok() && arm_diff == 0u && intact;
        if (!base_post || !opt_post) {
            LUISA_WARNING("l2_prefetch_stream post-timing check failed: base={} opt={} arm_diff={}",
                          base_post, opt_post, arm_diff);
        }
        base.verified = base.verified && gb_t.ok() && base_post;
        optimized.verified = optimized.verified && go_t.ok() && opt_post;
        base.correctness_detail += std::string{" | post-timing: "} + (gb_t.ok() && base_post ? "PASS" : "FAIL");
        optimized.correctness_detail += std::string{" | post-timing: "} +
                                        (go_t.ok() && opt_post ? "PASS" : "FAIL");
    }
}

void register_cases() {
    register_case(BenchCase{
        .name = "runtime_div_mod_elimination",
        .description = "Volume weighted transform 1920x1080x3 (runtime dims): Kernel1D with runtime i%w / i/w / t%h / t/h (2 integer divisions per element) vs Kernel3D using dispatch_id().xyz() (zero division)",
        .source_ref = "OPTIMIZATION_CANDIDATES.md #17 (optimize_content/docs/nvidia_docs/cuda-c-best-practices-guide.md §12.1.4 Division Modulo Operations)",
        .expectation = Expectation::Any,
        .run = case_runtime_div_mod_elimination});
    register_case(BenchCase{
        .name = "warp_aggregated_atomics",
        .description = "Contended uint atomic accumulation into 256 hot bins, N=8M+1337, one warp-uniform bin per warp: per-lane fetch_add (32 atomics/warp) vs warp_active_sum + first-active-lane single fetch_add (1 atomic/warp), divergent-bin fallback verified",
        .source_ref = "OPTIMIZATION_CANDIDATES.md #25 (optimize_content/docs/nvidia_docs/parallel-thread-execution.md §9.7.15.5 atom, §9.7.15.10 vote.sync, §9.7.15.12 activemask; pascal-tuning-guide.md §1.4.4)",
        .expectation = Expectation::Any,
        .run = case_warp_aggregated_atomics});
    register_case(BenchCase{
        .name = "l2_prefetch_stream",
        .description = "Grid-stride 3-point stencil over 256 MB (N=64M+1337, 4x L2): no prefetch vs prefetch_l2(x.device_address() + (i + 8*stride)*4) (CUDA-only; skipped on VK/DX)",
        .source_ref = "OPTIMIZATION_CANDIDATES.md #20 (optimize_content/docs/nvidia_docs/parallel-thread-execution.md §9.7.10.16 prefetch; cloudrift-gpu-matmul-optimization.md Async-Copy and TMA)",
        .expectation = Expectation::Any,
        .run = case_l2_prefetch_stream});
}

}// namespace luisa::test::doc_opt::control

namespace luisa::test::doc_opt {

void register_control_cases() {
    control::register_cases();
}

}// namespace luisa::test::doc_opt
