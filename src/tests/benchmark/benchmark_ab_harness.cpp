// Common paired A/B optimization benchmark harness + self-tests.
//
// Exercises `src/tests/common/ab_bench.h` end-to-end on a real device:
//   1. selftest_warp_reduction   - positive control (16391 rows x 256 floats,
//                                   two-level reduction): baseline is one
//                                   256-thread block per row with an 8-step
//                                   shared-memory tree (9 sync_block barriers);
//                                   optimized is one warp per row (register
//                                   accumulation + warp_active_sum, zero
//                                   barriers, zero shared memory), expects
//                                   IMPROVED. Ragged rows and ragged columns
//                                   (9 x 233) are verified against a
//                                   double-precision host reference.
//   2. selftest_coalesced_copy   - positive control (strided transpose vs
//                                   bank-conflict-free 32x32 shared tile), expects
//                                   IMPROVED; output buffer is wrapped in
//                                   Canary<float> to verify guard regions stay
//                                   untouched.
//   3. selftest_identity_neutral - null control (identical SAXPY kernel in both
//                                   arms, 16M floats), must be NEUTRAL or
//                                   INCONCLUSIVE, never a false IMPROVED.
//   4. selftest_buggy_rejected   - negative control (optimized arm writes
//                                   x[i] + 1.0f instead of x[i]); the harness
//                                   must mark verified=false and verdict INVALID,
//                                   which is a PASS of this self-test's meta-check.
//
// Every case verifies before AND after timing (fresh input uploads, input
// integrity, and canary guards) so races / out-of-bounds writes under load are
// caught. All shader names are deterministic (`lc_ab_<case>_<arm>`) so Nsight
// Compute / profiling scripts can select them with `-k regex:lc_ab_`.
//
// Usage:
//   benchmark_ab_harness <backend> [--list]
//     [--case NAME[,NAME...]|all] [--warmup N] [--iterations N] [--batch N]
//     [--threshold PCT] [--json PATH] [--csv PATH] [--stats-dir DIR]
//     [--artifact-dir DIR] [--verify-only] [--profile-scope] [--debug-info]
//     [--device-index N] [--quick]
//
// Exit codes: 0 all selected cases meet their meta-expectation, 1 correctness
// or harness self-check failure, 2 CLI usage error.

#include "ut/ut.hpp"
#include "test_device.h"
#include "ab_bench.h"

#include <luisa/core/logging.h>
#include <luisa/dsl/builtin.h>
#include <luisa/dsl/func.h>
#include <luisa/dsl/shared.h>
#include <luisa/dsl/sugar.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/context.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::test::ab;

namespace {

// ---------------------------------------------------------------------------
// Small host helpers
// ---------------------------------------------------------------------------

[[nodiscard]] uint32_t native_warp_size(const Device &device) noexcept {
    auto warp_size = device.compute_warp_size();
    if (warp_size == 0u || warp_size > 128u || (warp_size & (warp_size - 1u)) != 0u) {
        LUISA_WARNING("Device reported unsupported warp size {}; assuming 32.", warp_size);
        warp_size = 32u;
    }
    return warp_size;
}

[[nodiscard]] bool is_discrete_gpu_name(const std::string &name_lower) noexcept {
    return name_lower.find("nvidia") != std::string::npos ||
           name_lower.find("geforce") != std::string::npos ||
           name_lower.find("rtx") != std::string::npos ||
           name_lower.find("radeon") != std::string::npos ||
           name_lower.find("arc") != std::string::npos;
}

void set_env_var(const char *name, const std::string &value) noexcept {
#if defined(_WIN32)
    _putenv_s(name, value.c_str());
#else
    setenv(name, value.c_str(), 1);
#endif
}

// ---------------------------------------------------------------------------
// Case 1: selftest_warp_reduction (positive control)
//
// Row-wise sum of 16391 rows x 256 floats (16384 + 7 ragged tail rows; one
// extra small dispatch with 9 rows x 233 ragged columns exercises ragged
// column bounds):
//   baseline : one 256-thread block per row; each thread loads 1 element and
//              reduces via a shared-memory tree with sync_block() between every
//              step (log2(256) = 8 + initial = 9 barriers per row),
//   optimized: ONE WARP PER ROW (two-level reduction): each lane accumulates
//              256 / warp_lane_count() elements in a register (coalesced warp
//              reads), then a single warp_active_sum() and lane 0 writes the
//              row sum. No shared memory, no block-wide barrier.
// Warp width comes from device.compute_warp_size() and every in-kernel index
// uses warp_lane_count() / warp_lane_id() (never a hardcoded 32).
// ---------------------------------------------------------------------------

constexpr uint32_t kReductionBlock = 256u;
constexpr uint32_t kReductionMaxCols = 256u; // columns per row (<= block size)
constexpr uint32_t kReductionRows = 16384u + 7u;
constexpr uint32_t kReductionN = kReductionRows * kReductionMaxCols;
constexpr uint32_t kRaggedSmallRows = 9u;
constexpr uint32_t kRaggedSmallCols = 233u; // ragged columns (< kReductionMaxCols)
constexpr uint32_t kRaggedSmallN = kRaggedSmallRows * kRaggedSmallCols;

void case_selftest_warp_reduction(CaseContext &ctx, ArmResult &base, ArmResult &optimized) {
    auto &device = ctx.device;
    auto &stream = ctx.stream;
    auto warp_size = native_warp_size(device);
    auto warps_per_block = std::max(1u, kReductionBlock / warp_size);
    // Full-block thread counts (Luisa's codegen returns early for threads with
    // dispatch_id >= dispatch_size, so every dispatch is a whole number of
    // blocks; ragged data bounds are guarded inside the kernels).
    auto base_threads = kReductionRows * kReductionBlock;
    auto opt_blocks = (kReductionRows + warps_per_block - 1u) / warps_per_block;
    auto opt_threads = opt_blocks * kReductionBlock;
    auto small_base_threads = kRaggedSmallRows * kReductionBlock;
    auto small_opt_blocks = (kRaggedSmallRows + warps_per_block - 1u) / warps_per_block;
    auto small_opt_threads = small_opt_blocks * kReductionBlock;
    LUISA_INFO("selftest_warp_reduction: rows={} cols={} native_warp_size={} warps_per_block={}",
               kReductionRows, kReductionMaxCols, warp_size, warps_per_block);

    // Deterministic host inputs and double-precision per-row references.
    std::vector<float> host_in(kReductionN);
    fill_deterministic(luisa::span<float>{host_in}, 0x51a7c0deu);
    std::vector<float> expected_rows(kReductionRows);
    double total_ref = 0.0;
    for (uint32_t r = 0u; r < kReductionRows; ++r) {
        double sum = 0.0;
        for (uint32_t c = 0u; c < kReductionMaxCols; ++c) {
            sum += static_cast<double>(host_in[r * kReductionMaxCols + c]);
        }
        expected_rows[r] = static_cast<float>(sum);
        total_ref += sum;
    }

    std::vector<float> small_in(kRaggedSmallN);
    fill_deterministic(luisa::span<float>{small_in}, 0x0badf00du);
    std::vector<float> expected_small(kRaggedSmallRows);
    for (uint32_t r = 0u; r < kRaggedSmallRows; ++r) {
        double sum = 0.0;
        for (uint32_t c = 0u; c < kRaggedSmallCols; ++c) {
            sum += static_cast<double>(small_in[r * kRaggedSmallCols + c]);
        }
        expected_small[r] = static_cast<float>(sum);
    }

    auto in_buf = device.create_buffer<float>(kReductionN);
    auto small_in_buf = device.create_buffer<float>(kRaggedSmallN);
    auto base_out = device.create_buffer<float>(kReductionRows);
    auto opt_out = device.create_buffer<float>(kReductionRows);
    auto base_small_out = device.create_buffer<float>(kRaggedSmallRows);
    auto opt_small_out = device.create_buffer<float>(kRaggedSmallRows);
    stream << in_buf.copy_from(luisa::span{host_in})
           << small_in_buf.copy_from(luisa::span{small_in})
           << synchronize();

    // Baseline: one 256-thread block per row; shared-memory tree reduction with
    // a barrier between every step (9 barriers per row).
    auto base_kernel = Kernel1D([](BufferVar<float> in, BufferVar<float> out,
                                   UInt cols) noexcept {
        set_block_size(kReductionBlock, 1u, 1u);
        Shared<float> s{kReductionBlock};
        auto tid = thread_id().x;
        auto row = block_id().x;
        Float v = 0.0f;
        $if (tid < cols) { v = in.read(row * cols + tid); };
        s.write(tid, v);
        sync_block();
        for (uint32_t stride = kReductionBlock / 2u; stride > 0u; stride >>= 1u) {
            $if (tid < stride) {
                s.write(tid, s.read(tid) + s.read(tid + stride));
            };
            sync_block();
        }
        $if (tid == 0u) { out.write(row, s.read(0u)); };
    });

    // Optimized: one warp per row (two-level reduction), zero barriers. Lanes
    // stride across the columns by warp_lane_count() and accumulate in a
    // register, then a single warp_active_sum(); lane 0 writes the row sum.
    // Each lane runs the same number of loop iterations (warp_lane_count() is a
    // power of two dividing 256), so all lanes reach warp_active_sum converged.
    auto opt_kernel = Kernel1D([warp_size](BufferVar<float> in, BufferVar<float> out,
                                           UInt rows, UInt cols) noexcept {
        set_block_size(kReductionBlock, 1u, 1u);
        set_warp_size(static_cast<uint8_t>(warp_size));
        auto tid = thread_id().x;
        auto lane = warp_lane_id();
        auto warps_per_block = kReductionBlock / warp_lane_count();
        auto warp_in_block = tid / warp_lane_count();
        auto row = block_id().x * warps_per_block + warp_in_block;
        $if (row < rows) {
            auto base_index = row * cols;
            Float acc = 0.0f;
            $for(c, lane, kReductionMaxCols, warp_lane_count()) {
                $if (c < cols) { acc += in.read(base_index + c); };
            };
            auto row_sum = warp_active_sum(acc);
            $if (lane == 0u) { out.write(row, row_sum); };
        };
    });

    auto base_shader = ctx.compile("baseline", base_kernel);
    auto opt_shader = ctx.compile("optimized", opt_kernel);
    auto enqueue_base = [&] {
        stream << base_shader(in_buf, base_out, kReductionMaxCols).dispatch(base_threads);
    };
    auto enqueue_opt = [&] {
        stream << opt_shader(in_buf, opt_out, kReductionRows, kReductionMaxCols).dispatch(opt_threads);
    };

    auto verify_arm = [&](const char *arm, const Buffer<float> &out,
                          const Buffer<float> &small_out) -> std::pair<bool, std::string> {
        std::vector<float> got(kReductionRows);
        std::vector<float> got_small(kRaggedSmallRows);
        stream << out.copy_to(luisa::span{got})
               << small_out.copy_to(luisa::span{got_small})
               << synchronize();
        auto row_rep = verify_buffers_near(luisa::span{got}, luisa::span{expected_rows},
                                           1e-3, "rows");
        auto small_rep = verify_buffers_near(luisa::span{got_small}, luisa::span{expected_small},
                                             1e-3, "ragged_rows_cols");
        double total_got = 0.0;
        for (auto v : got) { total_got += static_cast<double>(v); }
        bool total_ok = std::abs(total_got - total_ref) <= 1e-2 + 1e-3 * std::abs(total_ref);
        bool ok = row_rep.ok() && small_rep.ok() && total_ok;
        std::ostringstream ss;
        ss << (ok ? "PASS" : "FAIL") << ": " << format_verify_report(row_rep, "rows")
           << "; " << format_verify_report(small_rep, "ragged_rows_cols")
           << "; total_got=" << std::setprecision(6) << total_got
           << " total_ref=" << total_ref << (total_ok ? " (ok)" : " (MISMATCH)");
        if (!ok) {
            LUISA_WARNING("selftest_warp_reduction {} verification failed: {}", arm, ss.str());
        }
        return {ok, ss.str()};
    };

    // Pre-timing verification (both arms, including the small ragged dispatch).
    stream << base_shader(small_in_buf, base_small_out, kRaggedSmallCols).dispatch(small_base_threads)
           << opt_shader(small_in_buf, opt_small_out, kRaggedSmallRows, kRaggedSmallCols).dispatch(small_opt_threads);
    enqueue_base();
    enqueue_opt();
    stream.synchronize();
    auto [base_ok, base_detail] = verify_arm("baseline", base_out, base_small_out);
    auto [opt_ok, opt_detail] = verify_arm("optimized", opt_out, opt_small_out);
    base.verified = base_ok;
    base.correctness_detail = base_detail;
    optimized.verified = opt_ok;
    optimized.correctness_detail = opt_detail;

    // One input read + one row-sum write per dispatch.
    base.bytes_moved = static_cast<double>(kReductionN + kReductionRows) * sizeof(float);
    optimized.bytes_moved = base.bytes_moved;

    run_ab(ctx, enqueue_base, enqueue_opt, base, optimized);

    if (!ctx.opt.verify_only) {
        // Post-timing verification: fresh input upload, re-dispatch, re-check
        // both outputs, and confirm the input buffer was not modified under load.
        stream << in_buf.copy_from(luisa::span{host_in})
               << small_in_buf.copy_from(luisa::span{small_in}) << synchronize();
        stream << base_shader(small_in_buf, base_small_out, kRaggedSmallCols).dispatch(small_base_threads)
               << opt_shader(small_in_buf, opt_small_out, kRaggedSmallRows, kRaggedSmallCols).dispatch(small_opt_threads);
        enqueue_base();
        enqueue_opt();
        stream.synchronize();
        auto [base_ok_post, base_detail_post] = verify_arm("baseline_post", base_out, base_small_out);
        auto [opt_ok_post, opt_detail_post] = verify_arm("optimized_post", opt_out, opt_small_out);
        std::vector<float> in_check(kReductionN);
        stream << in_buf.copy_to(luisa::span{in_check}) << synchronize();
        auto in_rep = verify_buffers_exact(luisa::span{in_check}, luisa::span{host_in}, "input_intact");
        bool intact = in_rep.ok();
        if (!intact) {
            LUISA_WARNING("selftest_warp_reduction input buffer corrupted: {}",
                          format_verify_report(in_rep, "input_intact"));
        }
        base.verified = base.verified && base_ok_post && intact;
        optimized.verified = optimized.verified && opt_ok_post && intact;
        base.correctness_detail += "; post-timing: " +
                                   std::string(base_ok_post && intact ? "PASS" : "FAIL");
        optimized.correctness_detail += "; post-timing: " +
                                        std::string(opt_ok_post && intact ? "PASS" : "FAIL");
    }
}

// ---------------------------------------------------------------------------
// Case 2: selftest_coalesced_copy (positive control)
//
// 1024x1024 float matrix transpose:
//   baseline : flat gather/scatter (coalesced read, strided write),
//   optimized: 32x32 shared-memory tile with [32][33] padding so both the
//              global read and the transposed global write are coalesced and
//              the shared accesses are bank-conflict free.
// The output buffers are wrapped in Canary<float> (NaN guard regions around the
// interior view) to verify no out-of-bounds writes occur.
// ---------------------------------------------------------------------------

constexpr uint32_t kTransposeW = 1024u;
constexpr uint32_t kTransposeH = 1024u;
constexpr uint32_t kTransposeN = kTransposeW * kTransposeH;
constexpr uint32_t kTransposeBlock = 256u;
constexpr uint32_t kTile = 32u;

void case_selftest_coalesced_copy(CaseContext &ctx, ArmResult &base, ArmResult &optimized) {
    auto &device = ctx.device;
    auto &stream = ctx.stream;

    std::vector<float> host_src(kTransposeN);
    fill_deterministic(luisa::span<float>{host_src}, 0x7a11c0deu);
    std::vector<float> host_expected(kTransposeN);
    for (uint32_t r = 0u; r < kTransposeH; ++r) {
        for (uint32_t c = 0u; c < kTransposeW; ++c) {
            host_expected[c * kTransposeH + r] = host_src[r * kTransposeW + c];
        }
    }
    std::vector<float> interior_init(kTransposeN, -777.0f);

    auto src_buf = device.create_buffer<float>(kTransposeN);
    stream << src_buf.copy_from(luisa::span{host_src}) << synchronize();
    Canary<float> base_dst{device, kTransposeN, 64u};
    Canary<float> opt_dst{device, kTransposeN, 64u};

    auto base_kernel = Kernel1D([](BufferVar<float> src, BufferVar<float> dst,
                                   UInt count) noexcept {
        set_block_size(kTransposeBlock, 1u, 1u);
        auto i = dispatch_id().x;
        $if (i < count) {
            auto r = i / kTransposeW;
            auto c = i % kTransposeW;
            // strided write: consecutive threads hit addresses H floats apart
            dst.write(c * kTransposeH + r, src.read(i));
        };
    });
    auto opt_kernel = Kernel2D([](BufferVar<float> src, BufferVar<float> dst) noexcept {
        set_block_size(kTile, kTile, 1u);
        Shared<float> tile{kTile * (kTile + 1u)};
        auto tx = thread_id().x;
        auto ty = thread_id().y;
        auto r0 = block_id().y * kTile;
        auto c0 = block_id().x * kTile;
        // coalesced read into the padded tile
        tile.write(ty * (kTile + 1u) + tx, src.read((r0 + ty) * kTransposeW + c0 + tx));
        sync_block();
        // coalesced transposed write out of the padded tile
        dst.write((c0 + ty) * kTransposeH + r0 + tx, tile.read(tx * (kTile + 1u) + ty));
    });

    auto base_shader = ctx.compile("baseline", base_kernel);
    auto opt_shader = ctx.compile("optimized", opt_kernel);
    auto enqueue_base = [&] {
        stream << base_shader(src_buf, base_dst.view(), kTransposeN).dispatch(kTransposeN);
    };
    auto enqueue_opt = [&] {
        // dispatch() takes total threads: (W, H) threads with a (32, 32) block
        // launches (W/32, H/32) tiles covering the full matrix.
        stream << opt_shader(src_buf, opt_dst.view())
                      .dispatch(kTransposeW, kTransposeH);
    };

    auto verify_arm = [&](const char *arm,
                          Canary<float> &dst) -> std::pair<bool, std::string> {
        std::vector<float> got(kTransposeN);
        dst.download(stream, luisa::span<float>{got});
        auto data_rep = verify_buffers_exact(luisa::span{got},
                                             luisa::span{host_expected}, "transpose_data");
        auto guard_rep = dst.verify_guards(stream, arm);
        bool ok = data_rep.ok() && guard_rep.ok();
        std::ostringstream ss;
        ss << (ok ? "PASS" : "FAIL") << ": " << format_verify_report(data_rep, "data")
           << "; " << format_verify_report(guard_rep, "guard");
        if (!ok) {
            LUISA_WARNING("selftest_coalesced_copy {} verification failed: {}", arm, ss.str());
        }
        return {ok, ss.str()};
    };

    // Pre-timing verification.
    base_dst.upload(stream, luisa::span<const float>{interior_init});
    opt_dst.upload(stream, luisa::span<const float>{interior_init});
    stream.synchronize();
    enqueue_base();
    enqueue_opt();
    stream.synchronize();
    auto [base_ok, base_detail] = verify_arm("baseline", base_dst);
    auto [opt_ok, opt_detail] = verify_arm("optimized", opt_dst);
    base.verified = base_ok;
    base.correctness_detail = base_detail;
    optimized.verified = opt_ok;
    optimized.correctness_detail = opt_detail;

    // One read of src + one write of dst per dispatch.
    base.bytes_moved = 2.0 * static_cast<double>(kTransposeN) * sizeof(float);
    optimized.bytes_moved = base.bytes_moved;

    run_ab(ctx, enqueue_base, enqueue_opt, base, optimized);

    if (!ctx.opt.verify_only) {
        // Post-timing verification. First check the canary guards untouched by
        // the timed loop (before re-uploading), then re-upload fresh interiors
        // and guards, re-dispatch, and re-verify data + guards + src integrity.
        auto base_guard_timing = base_dst.verify_guards(stream, "baseline_after_timing");
        auto opt_guard_timing = opt_dst.verify_guards(stream, "optimized_after_timing");
        base_dst.upload(stream, luisa::span<const float>{interior_init});
        opt_dst.upload(stream, luisa::span<const float>{interior_init});
        stream.synchronize();
        enqueue_base();
        enqueue_opt();
        stream.synchronize();
        auto [base_ok_post, base_detail_post] = verify_arm("baseline_post", base_dst);
        auto [opt_ok_post, opt_detail_post] = verify_arm("optimized_post", opt_dst);
        std::vector<float> src_check(kTransposeN);
        stream << src_buf.copy_to(luisa::span{src_check}) << synchronize();
        auto src_rep = verify_buffers_exact(luisa::span{src_check},
                                            luisa::span{host_src}, "src_intact");
        bool intact = src_rep.ok();
        if (!intact) {
            LUISA_WARNING("selftest_coalesced_copy source buffer corrupted: {}",
                          format_verify_report(src_rep, "src_intact"));
        }
        base.verified = base.verified && base_guard_timing.ok() &&
                        base_ok_post && intact;
        optimized.verified = optimized.verified && opt_guard_timing.ok() &&
                             opt_ok_post && intact;
        base.correctness_detail += "; post-timing: " +
                                   std::string(base_guard_timing.ok() && base_ok_post && intact ? "PASS" : "FAIL");
        optimized.correctness_detail += "; post-timing: " +
                                        std::string(opt_guard_timing.ok() && opt_ok_post && intact ? "PASS" : "FAIL");
    }
}

// ---------------------------------------------------------------------------
// Case 3: selftest_identity_neutral (null control)
//
// Identical SAXPY kernel registered as both arms (z[i] = a * x[i] + y[i],
// 16M floats). Interleaved paired timing must not hallucinate an IMPROVED (or
// REGRESSED) verdict when both arms are the same code.
// ---------------------------------------------------------------------------

constexpr uint32_t kSaxpyN = 16u * 1024u * 1024u;
constexpr uint32_t kSaxpyBlock = 256u;
constexpr float kSaxpyA = 2.0f;

void case_selftest_identity_neutral(CaseContext &ctx, ArmResult &base, ArmResult &optimized) {
    auto &device = ctx.device;
    auto &stream = ctx.stream;
    auto split = make_grid_split(kSaxpyN, kSaxpyBlock);

    std::vector<float> host_x(kSaxpyN);
    std::vector<float> host_y(kSaxpyN);
    std::vector<float> host_ref(kSaxpyN);
    fill_deterministic(luisa::span<float>{host_x}, 0x11111111u);
    fill_deterministic(luisa::span<float>{host_y}, 0x22222222u);
    for (uint32_t i = 0u; i < kSaxpyN; ++i) {
        host_ref[i] = kSaxpyA * host_x[i] + host_y[i];
    }

    auto x_buf = device.create_buffer<float>(kSaxpyN);
    auto y_buf = device.create_buffer<float>(kSaxpyN);
    auto base_z = device.create_buffer<float>(kSaxpyN);
    auto opt_z = device.create_buffer<float>(kSaxpyN);
    stream << x_buf.copy_from(luisa::span{host_x})
           << y_buf.copy_from(luisa::span{host_y})
           << synchronize();

    // Two independently compiled copies of the exact same program: the only
    // difference between the arms is the shader name and the output buffer.
    auto base_kernel = Kernel2D([](BufferVar<float> x, BufferVar<float> y,
                                   BufferVar<float> z, UInt count) noexcept {
        set_block_size(kSaxpyBlock, 1u, 1u);
        auto i = linear_dispatch_id();
        $if (i < count) { z.write(i, kSaxpyA * x.read(i) + y.read(i)); };
    });
    auto opt_kernel = Kernel2D([](BufferVar<float> x, BufferVar<float> y,
                                  BufferVar<float> z, UInt count) noexcept {
        set_block_size(kSaxpyBlock, 1u, 1u);
        auto i = linear_dispatch_id();
        $if (i < count) { z.write(i, kSaxpyA * x.read(i) + y.read(i)); };
    });

    auto base_shader = ctx.compile("baseline", base_kernel);
    auto opt_shader = ctx.compile("optimized", opt_kernel);
    auto enqueue_base = [&] {
        stream << base_shader(x_buf, y_buf, base_z, kSaxpyN).dispatch(split.d1, split.d2);
    };
    auto enqueue_opt = [&] {
        stream << opt_shader(x_buf, y_buf, opt_z, kSaxpyN).dispatch(split.d1, split.d2);
    };

    auto verify_z = [&](const char *arm, const Buffer<float> &z_buf) -> std::pair<bool, std::string> {
        std::vector<float> got(kSaxpyN);
        stream << z_buf.copy_to(luisa::span{got}) << synchronize();
        auto rep = verify_buffers_near(luisa::span{got}, luisa::span{host_ref}, 1e-5, arm);
        bool ok = rep.ok();
        auto detail = format_verify_report(rep, arm);
        if (!ok) {
            LUISA_WARNING("selftest_identity_neutral {} verification failed: {}", arm, detail);
        }
        return {ok, detail};
    };
    auto verify_inputs_intact = [&]() -> bool {
        std::vector<float> gx(kSaxpyN);
        std::vector<float> gy(kSaxpyN);
        stream << x_buf.copy_to(luisa::span{gx})
               << y_buf.copy_to(luisa::span{gy}) << synchronize();
        auto rx = verify_buffers_exact(luisa::span{gx}, luisa::span{host_x}, "x");
        auto ry = verify_buffers_exact(luisa::span{gy}, luisa::span{host_y}, "y");
        if (!rx.ok() || !ry.ok()) {
            LUISA_WARNING("selftest_identity_neutral input corrupted: {} ; {}",
                          format_verify_report(rx, "x"), format_verify_report(ry, "y"));
            return false;
        }
        return true;
    };

    // Pre-timing verification.
    enqueue_base();
    enqueue_opt();
    stream.synchronize();
    auto [base_ok, base_detail] = verify_z("baseline", base_z);
    auto [opt_ok, opt_detail] = verify_z("optimized", opt_z);
    bool inputs_ok = verify_inputs_intact();
    base.verified = base_ok && inputs_ok;
    base.correctness_detail = base_detail + (inputs_ok ? "; inputs intact" : "; inputs CORRUPTED");
    optimized.verified = opt_ok && inputs_ok;
    optimized.correctness_detail = opt_detail + (inputs_ok ? "; inputs intact" : "; inputs CORRUPTED");

    base.bytes_moved = 3.0 * static_cast<double>(kSaxpyN) * sizeof(float);
    optimized.bytes_moved = base.bytes_moved;
    base.flops = 2.0 * static_cast<double>(kSaxpyN);
    optimized.flops = base.flops;

    run_ab(ctx, enqueue_base, enqueue_opt, base, optimized);

    if (!ctx.opt.verify_only) {
        // Post-timing verification.
        auto [base_ok_post, base_detail_post] = verify_z("baseline_post", base_z);
        auto [opt_ok_post, opt_detail_post] = verify_z("optimized_post", opt_z);
        bool inputs_ok_post = verify_inputs_intact();
        base.verified = base.verified && base_ok_post && inputs_ok_post;
        optimized.verified = optimized.verified && opt_ok_post && inputs_ok_post;
        base.correctness_detail += "; post-timing: " +
                                   std::string(base_ok_post && inputs_ok_post ? "PASS" : "FAIL");
        optimized.correctness_detail += "; post-timing: " +
                                        std::string(opt_ok_post && inputs_ok_post ? "PASS" : "FAIL");
    }
}

// ---------------------------------------------------------------------------
// Case 4: selftest_buggy_rejected (negative control)
//
// Baseline copies x -> out; the "optimized" arm intentionally writes
// x + 1.0f, which must fail the correctness gate and be rejected as INVALID.
// ---------------------------------------------------------------------------

constexpr uint32_t kBuggyN = 1u << 16;
constexpr uint32_t kBuggyBlock = 256u;

void case_selftest_buggy_rejected(CaseContext &ctx, ArmResult &base, ArmResult &optimized) {
    auto &device = ctx.device;
    auto &stream = ctx.stream;

    std::vector<float> host_in(kBuggyN);
    fill_deterministic(luisa::span<float>{host_in}, 0xdeadbeefu);
    auto in_buf = device.create_buffer<float>(kBuggyN);
    auto base_out = device.create_buffer<float>(kBuggyN);
    auto opt_out = device.create_buffer<float>(kBuggyN);
    stream << in_buf.copy_from(luisa::span{host_in}) << synchronize();

    auto base_kernel = Kernel1D([](BufferVar<float> in, BufferVar<float> out,
                                   UInt count) noexcept {
        set_block_size(kBuggyBlock, 1u, 1u);
        auto i = dispatch_id().x;
        $if (i < count) { out.write(i, in.read(i)); };
    });
    auto opt_kernel = Kernel1D([](BufferVar<float> in, BufferVar<float> out,
                                  UInt count) noexcept {
        set_block_size(kBuggyBlock, 1u, 1u);
        auto i = dispatch_id().x;
        $if (i < count) {
            // BUG (intentional): wrong result, must be caught by verification.
            out.write(i, in.read(i) + 1.0f);
        };
    });

    auto base_shader = ctx.compile("baseline", base_kernel);
    auto opt_shader = ctx.compile("optimized", opt_kernel);
    auto enqueue_base = [&] {
        stream << base_shader(in_buf, base_out, kBuggyN).dispatch(kBuggyN);
    };
    auto enqueue_opt = [&] {
        stream << opt_shader(in_buf, opt_out, kBuggyN).dispatch(kBuggyN);
    };

    auto verify_arm = [&](const char *arm, const Buffer<float> &out) -> std::pair<bool, std::string> {
        std::vector<float> got(kBuggyN);
        stream << out.copy_to(luisa::span{got}) << synchronize();
        auto rep = verify_buffers_exact(luisa::span{got}, luisa::span{host_in}, arm);
        bool ok = rep.ok();
        auto detail = format_verify_report(rep, arm);
        if (!ok) {
            LUISA_INFO("selftest_buggy_rejected: {} arm rejected as expected: {}", arm, detail);
        }
        return {ok, detail};
    };

    // Pre-timing verification: baseline passes, optimized fails.
    enqueue_base();
    enqueue_opt();
    stream.synchronize();
    auto [base_ok, base_detail] = verify_arm("baseline", base_out);
    auto [opt_ok, opt_detail] = verify_arm("optimized", opt_out);
    base.verified = base_ok;
    base.correctness_detail = base_detail;
    optimized.verified = opt_ok;
    optimized.correctness_detail = opt_detail;

    base.bytes_moved = 2.0 * static_cast<double>(kBuggyN) * sizeof(float);
    optimized.bytes_moved = base.bytes_moved;

    // run_ab sees optimized.verified == false and skips timing of the broken arm.
    run_ab(ctx, enqueue_base, enqueue_opt, base, optimized);
}

// ---------------------------------------------------------------------------
// Case registration
// ---------------------------------------------------------------------------

void register_selftest_cases() {
    register_case(BenchCase{
        .name = "selftest_warp_reduction",
        .description = "Row sum (16391 rows x 256 cols, ragged rows/cols): block-per-row shared tree with 9 barriers vs warp-per-row register accumulation + warp_active_sum (0 barriers)",
        .source_ref = "lc_optimize SKILL.md two-level reduction (section 4.5) / warp reduction guidance",
        .expectation = Expectation::Improved,
        .run = case_selftest_warp_reduction});
    register_case(BenchCase{
        .name = "selftest_coalesced_copy",
        .description = "1024x1024 transpose: strided gather/scatter vs 32x32 padded shared-memory tile (guarded by Canary<float>)",
        .source_ref = "lc_optimize SKILL.md shared-memory tiling guidance (32x32 tile, [32][33] padding)",
        .expectation = Expectation::Improved,
        .run = case_selftest_coalesced_copy});
    register_case(BenchCase{
        .name = "selftest_identity_neutral",
        .description = "Null control: identical SAXPY kernel (16M floats) in both arms; paired statistics must not report IMPROVED",
        .source_ref = "lc_optimize SKILL.md section 25.5 paired A/B statistics (avoid false positives)",
        .expectation = Expectation::NeutralOrInconclusive,
        .run = case_selftest_identity_neutral});
    register_case(BenchCase{
        .name = "selftest_buggy_rejected",
        .description = "Negative control: optimized arm writes x+1 instead of x; correctness gate must yield verdict INVALID",
        .source_ref = "lc_optimize SKILL.md correctness gate requirements",
        .expectation = Expectation::Invalid,
        .run = case_selftest_buggy_rejected});
}

// ---------------------------------------------------------------------------
// Console output helpers
// ---------------------------------------------------------------------------

void print_case_list(std::ostream &out) {
    for (auto &&c : registered_cases()) {
        out << c.name << " [" << expectation_name(c.expectation) << "] " << c.description << "\n";
    }
}

void print_case_report(const CaseReport &r) {
    auto format_arm = [](const ArmResult &arm) {
        std::ostringstream ss;
        ss << std::fixed << std::setprecision(6)
           << "median=" << arm.summary.median_ms << " ms"
           << " p10=" << arm.summary.p10_ms
           << " p90=" << arm.summary.p90_ms
           << " disp=" << std::setprecision(1) << arm.summary.dispersion_pct << "%"
           << " batch=" << arm.batch
           << " samples=" << arm.samples_ms.size();
        if (arm.throughput_gbps > 0.0) {
            ss << " " << std::setprecision(1) << arm.throughput_gbps << " GB/s";
        }
        if (arm.throughput_gflops > 0.0) {
            ss << " " << std::setprecision(1) << arm.throughput_gflops << " GFLOPS";
        }
        return ss.str();
    };
    std::cout << "  baseline : " << format_arm(r.baseline)
              << " verified=" << (r.baseline.verified ? "PASS" : "FAIL") << "\n";
    std::cout << "  optimized: " << format_arm(r.optimized)
              << " verified=" << (r.optimized.verified ? "PASS" : "FAIL") << "\n";
    if (r.compare.n_pairs > 0u) {
        std::cout << std::fixed
                  << "  paired   : speedup=" << std::setprecision(4) << r.compare.speedup << "x"
                  << " improvement=" << std::setprecision(2) << r.compare.improvement_pct << "%"
                  << " CI95=[" << r.compare.improvement_ci_low_pct << "%, "
                  << r.compare.improvement_ci_high_pct << "%]"
                  << " win=" << std::setprecision(3) << r.compare.win_fraction
                  << " worst_pair=" << std::setprecision(2) << r.compare.worst_pair_improvement_pct << "%"
                  << " pairs=" << r.compare.n_pairs
                  << " (bootstrap=" << r.compare.bootstrap_samples << ")\n";
    } else {
        std::cout << "  paired   : (no timed samples)\n";
    }
    std::cout << "  verdict  : " << verdict_name(r.compare.verdict)
              << " (threshold=" << std::setprecision(2) << r.compare.threshold_pct << "%)"
              << "  meta=" << (!r.meta_evaluated ? "SKIPPED" : (r.meta_ok ? "PASS" : "FAIL"))
              << " (" << r.meta_detail << ")\n";
    if (!r.baseline.correctness_detail.empty()) {
        std::cout << "  baseline check : " << r.baseline.correctness_detail << "\n";
    }
    if (!r.optimized.correctness_detail.empty()) {
        std::cout << "  optimized check: " << r.optimized.correctness_detail << "\n";
    }
    if (r.expectation != Expectation::Any) {
        if (r.meta_ok) {
            if (r.expectation == Expectation::Invalid) {
                std::cout << "[SELFTEST PASS] " << r.name << " correctly rejected ("
                          << verdict_name(r.compare.verdict) << ")\n";
            } else {
                std::cout << "[SELFTEST PASS] " << r.name << " expected "
                          << expectation_name(r.expectation) << " got "
                          << verdict_name(r.compare.verdict)
                          << " (" << r.meta_detail << ")\n";
            }
        } else {
            std::cout << "[SELFTEST FAIL] " << r.name << " expected "
                      << expectation_name(r.expectation) << " got "
                      << verdict_name(r.compare.verdict)
                      << " (" << r.meta_detail << ")\n";
        }
    }
    std::cout.flush();
}

}// namespace

int main(int argc, char *argv[]) {
    register_selftest_cases();
    Options options;
    if (!parse_options(argc, argv, options)) {
        return 2;
    }
    if (options.list) {
        print_case_list(std::cout);
        return 0;
    }

    std::vector<const BenchCase *> selected;
    for (auto &&c : registered_cases()) {
        if (options.all_cases || options.cases.empty() ||
            std::find(options.cases.begin(), options.cases.end(), c.name) != options.cases.end()) {
            selected.push_back(&c);
        }
    }
    if (selected.empty()) {
        std::fprintf(stderr, "error: no registered case matches the --case filter\n");
        return 2;
    }

    // Environment must be configured before device creation.
    std::error_code ec;
    if (!options.stats_dir.empty()) {
        std::filesystem::create_directories(options.stats_dir, ec);
        if (ec) {
            LUISA_WARNING("Failed to create --stats-dir '{}': {}", options.stats_dir, ec.message());
            ec.clear();
        }
    }
    if (!options.artifact_dir.empty()) {
        std::filesystem::create_directories(options.artifact_dir, ec);
        if (ec) {
            LUISA_WARNING("Failed to create --artifact-dir '{}': {}", options.artifact_dir, ec.message());
            ec.clear();
        }
        set_env_var("LUISA_SHADER_MANIFEST", options.artifact_dir);
    }
    if (options.profile_scope && std::getenv("LUISA_PROFILE_MARKERS") == nullptr) {
        set_env_var("LUISA_PROFILE_MARKERS", "1");
    }

    const char *exe = (argc > 0 && argv != nullptr && argv[0] != nullptr) ?
                          argv[0] :
                          luisa::test::safe_argv0();
    Context context{exe};
    auto names = context.backend_device_names(options.backend);
    uint32_t device_index = 0u;
    if (options.device_index >= 0) {
        device_index = static_cast<uint32_t>(options.device_index);
    } else {
        for (size_t i = 0u; i < names.size(); ++i) {
            std::string lower{names[i]};
            std::transform(lower.begin(), lower.end(), lower.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            if (is_discrete_gpu_name(lower)) {
                device_index = static_cast<uint32_t>(i);
                break;
            }
        }
    }
    if (!names.empty() && device_index >= names.size()) {
        LUISA_WARNING("Device index {} out of range ({} device(s)); falling back to 0.",
                      device_index, names.size());
        device_index = 0u;
    }
    DeviceConfig config{};
    config.device_index = device_index;
    auto device = context.create_device(options.backend, &config);
    if (!device) {
        LUISA_ERROR("Failed to create device '{}' (index {}).", options.backend, device_index);
        return 1;
    }
    std::string device_name = names.empty() ? std::string{"unknown"} :
                                              std::string{names[device_index]};
    std::string driver = std::string{device.query("driver_version")};
    if (driver.empty()) { driver = "unknown"; }
    auto stream = device.create_stream();
    LUISA_INFO("A/B harness: backend={} device='{}' driver='{}' warmup={} iterations={} batch={} threshold={}% warp_size={}",
               options.backend, device_name, driver, options.warmup, options.iterations,
               options.batch, options.threshold_pct, device.compute_warp_size());

    const auto timestamp = timestamp_utc();
    std::vector<CaseReport> reports;
    reports.reserve(selected.size());
    int failures = 0;

    for (auto *bench_case : selected) {
        LUISA_INFO("=== A/B case '{}' ===", bench_case->name);
        CaseContext ctx{device, stream, options, bench_case->name, "baseline"};
        ArmResult base_result{};
        ArmResult opt_result{};
        base_result.shader_name = ctx.shader_name("baseline");
        base_result.stats_path = ctx.stats_path("baseline");
        opt_result.shader_name = ctx.shader_name("optimized");
        opt_result.stats_path = ctx.stats_path("optimized");
        bench_case->run(ctx, base_result, opt_result);
        if (base_result.shader_name.empty()) { base_result.shader_name = ctx.shader_name("baseline"); }
        if (opt_result.shader_name.empty()) { opt_result.shader_name = ctx.shader_name("optimized"); }
        if (base_result.stats_path.empty()) { base_result.stats_path = ctx.stats_path("baseline"); }
        if (opt_result.stats_path.empty()) { opt_result.stats_path = ctx.stats_path("optimized"); }
        if (!options.artifact_dir.empty()) {
            auto [base_symbol, base_artifact] =
                lookup_manifest_entry(options.artifact_dir, base_result.shader_name);
            base_result.symbol = std::move(base_symbol);
            base_result.artifact_path = std::move(base_artifact);
            auto [opt_symbol, opt_artifact] =
                lookup_manifest_entry(options.artifact_dir, opt_result.shader_name);
            opt_result.symbol = std::move(opt_symbol);
            opt_result.artifact_path = std::move(opt_artifact);
        }

        CaseReport report{};
        report.name = bench_case->name;
        report.description = bench_case->description;
        report.source_ref = bench_case->source_ref;
        report.expectation = bench_case->expectation;
        report.baseline = std::move(base_result);
        report.optimized = std::move(opt_result);
        report.compare = compare_paired(report.baseline.samples_ms, report.optimized.samples_ms,
                                        options.threshold_pct,
                                        report.baseline.verified, report.optimized.verified);
        auto meta = evaluate_expectation(bench_case->expectation, options.verify_only, report);
        report.meta_ok = meta.ok;
        report.meta_evaluated = meta.evaluated;
        report.meta_detail = std::move(meta.detail);

        print_case_report(report);
        if (!report.meta_ok) { ++failures; }
        reports.emplace_back(std::move(report));
    }

    if (!options.json_path.empty()) {
        std::string json_text;
        {
            std::ostringstream ss;
            write_report_json(ss, options, options.backend, device_name, driver, reports);
            json_text = ss.str();
        }
        if (options.json_path == "-") {
            std::cout << json_text;
            std::cout.flush();
        } else {
            std::error_code json_ec;
            auto json_path = std::filesystem::path{options.json_path};
            if (json_path.has_parent_path()) {
                std::filesystem::create_directories(json_path.parent_path(), json_ec);
                json_ec.clear();
            }
            std::ofstream out{options.json_path, std::ios::trunc};
            if (!out) {
                LUISA_ERROR("Failed to open JSON output '{}'.", options.json_path);
                failures++;
            } else {
                out << json_text;
                out.close();
                if (!out) {
                    LUISA_ERROR("Failed to write JSON output '{}'.", options.json_path);
                    failures++;
                }
            }
        }
    }
    if (!options.csv_path.empty()) {
        for (auto &&report : reports) {
            if (!append_csv_summary(options.csv_path, timestamp, options.backend,
                                    device_name, report)) {
                LUISA_ERROR("Failed to append CSV summary '{}'.", options.csv_path);
                failures++;
                break;
            }
        }
    }

    if (failures > 0) {
        LUISA_ERROR("A/B harness: {} of {} case(s) FAILED self-check/correctness.",
                    failures, reports.size());
        return 1;
    }
    LUISA_INFO("A/B harness: all {} case(s) passed self-check/correctness.", reports.size());
    return 0;
}
