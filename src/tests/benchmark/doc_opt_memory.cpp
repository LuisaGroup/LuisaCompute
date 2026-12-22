// Document-sourced optimization verification suite: memory access, data layout
// and shared-memory cases (Candidates #5, #7, #3, #31, #18, #20).
//
// All helpers live in `luisa::test::doc_opt::memory` (unique namespace for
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
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace luisa::test::doc_opt::memory {

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::test::ab;
using namespace luisa::test::doc_opt::util;

// ---------------------------------------------------------------------------
// Case 1: reg_tile_gemm (Candidates #5 - register tiling / thread coarsening)
//
// SGEMM C[MxN] = A[MxK] * B[KxN], row-major, FP32.
//   baseline : shared-memory tiled SGEMM, 32x32 block tile, BK=16, 32x32=1024
//              threads, ONE output element per thread (1x1 register tile).
//              Shared tiles are padded (A: stride 17, B: stride 33) so the
//              baseline is bank-conflict free too.
//   optimized: shared-memory staged SGEMM, 64x64 block tile, BK=16,
//              16x16=256 threads, each thread computes a 4x4 REGISTER TILE
//              (16 scalar accumulators updated as a 4x4 outer product per k
//              step). A is staged with stride 17 (As[row][k]); B is staged
//              transposed (Bs[n][k], stride 17) so both the 16-wide A row loads
//              and the 4-strided-column B reads are bank-conflict free.
//
// Both arms read A and B with coalesced global loads and write C coalesced.
// A double-precision host oracle verifies aligned 256^3 and ragged
// 517x259x381 shapes before and after timing; outputs are wrapped in
// Canary<float> NaN guards.
// ---------------------------------------------------------------------------

constexpr uint32_t kGemmBaseBlock = 32u;     // 32x32 threads = 1024
constexpr uint32_t kGemmBaseBM = 32u;
constexpr uint32_t kGemmBaseBN = 32u;
constexpr uint32_t kGemmBaseBK = 16u;
constexpr uint32_t kGemmOptBlock = 16u;      // 16x16 threads = 256
constexpr uint32_t kGemmOptBM = 64u;
constexpr uint32_t kGemmOptBN = 64u;
constexpr uint32_t kGemmOptBK = 16u;
constexpr uint32_t kGemmOptTM = 4u;
constexpr uint32_t kGemmOptTN = 4u;

/// Double-precision host GEMM oracle, rounded once to float for comparison.
[[nodiscard]] std::vector<float> host_gemm_oracle(const std::vector<float> &a,
                                                  const std::vector<float> &b,
                                                  uint32_t m, uint32_t n, uint32_t k) {
    std::vector<double> acc(static_cast<size_t>(m) * n, 0.0);
    for (uint32_t i = 0u; i < m; ++i) {
        double *ci = acc.data() + static_cast<size_t>(i) * n;
        const float *ai = a.data() + static_cast<size_t>(i) * k;
        for (uint32_t kk = 0u; kk < k; ++kk) {
            double aik = static_cast<double>(ai[kk]);
            const float *bk = b.data() + static_cast<size_t>(kk) * n;
            for (uint32_t j = 0u; j < n; ++j) {
                ci[j] += aik * static_cast<double>(bk[j]);
            }
        }
    }
    std::vector<float> out(acc.size());
    for (size_t i = 0u; i < acc.size(); ++i) {
        out[i] = static_cast<float>(acc[i]);
    }
    return out;
}

void case_reg_tile_gemm(CaseContext &ctx, ArmResult &base, ArmResult &optimized) {
    auto &device = ctx.device;
    auto &stream = ctx.stream;

    // Baseline: 32x32 block tile, BK=16, 32x32=1024 threads, 1x1 per thread.
    auto base_kernel = Kernel2D([](BufferVar<float> A, BufferVar<float> B, BufferVar<float> C,
                                   UInt m, UInt n, UInt k) noexcept {
        set_block_size(kGemmBaseBlock, kGemmBaseBlock, 1u);
        constexpr uint32_t BM = kGemmBaseBM;
        constexpr uint32_t BN = kGemmBaseBN;
        constexpr uint32_t BK = kGemmBaseBK;
        constexpr uint32_t AS = BK + 1u; // padded A stride (17)
        constexpr uint32_t BS = BN + 1u; // padded B stride (33)
        Shared<float> As{BM * AS};
        Shared<float> Bs{BK * BS};
        auto tx = thread_id().x;   // 0..31 (column in tile)
        auto ty = thread_id().y;   // 0..31 (row in tile)
        auto tid = ty * BN + tx;   // 0..1023
        auto row0 = block_id().y * BM;
        auto col0 = block_id().x * BN;
        Float acc = 0.0f;
        $for (k0, 0u, k, BK) {
            // A tile: 32x16 = 512 elements -> threads 0..511.
            $if (tid < BM * BK) {
                auto ar = tid / BK;
                auto ak = tid % BK;
                auto gr = row0 + ar;
                auto gk = k0 + ak;
                Float v = 0.0f;
                $if (gr < m & gk < k) { v = A.read(gr * k + gk); };
                As.write(ar * AS + ak, v);
            };
            // B tile: 16x32 = 512 elements -> threads 512..1023.
            $if (tid >= BM * BK) {
                auto idx = tid - BM * BK;
                auto bk = idx / BN;
                auto bn = idx % BN;
                auto gk = k0 + bk;
                auto gn = col0 + bn;
                Float v = 0.0f;
                $if (gk < k & gn < n) { v = B.read(gk * n + gn); };
                Bs.write(bk * BS + bn, v);
            };
            sync_block();
            $for (kk, 0u, BK) {
                // Warp lanes share ty (broadcast A) and read consecutive B
                // columns (stride-33 padded -> conflict free).
                acc = fma(As.read(ty * AS + kk), Bs.read(kk * BS + tx), acc);
            };
            sync_block();
        };
        $if (row0 + ty < m & col0 + tx < n) {
            C.write((row0 + ty) * n + col0 + tx, acc);
        };
    });

    // Optimized: 64x64 block tile, BK=16, 16x16=256 threads, 4x4 register tile.
    // Thread (tx, ty) owns C rows ty + 16*i and columns tx + 16*j (i, j in 0..3).
    auto opt_kernel = Kernel2D([](BufferVar<float> A, BufferVar<float> B, BufferVar<float> C,
                                  UInt m, UInt n, UInt k) noexcept {
        set_block_size(kGemmOptBlock, kGemmOptBlock, 1u);
        constexpr uint32_t BM = kGemmOptBM;
        constexpr uint32_t BN = kGemmOptBN;
        constexpr uint32_t BK = kGemmOptBK;
        constexpr uint32_t AS = BK + 1u; // 17: As[row][kk]
        constexpr uint32_t BS = BK + 1u; // 17: Bs[nn][kk] (transposed)
        Shared<float> As{BM * AS};
        Shared<float> Bs{BN * BS};
        auto tx = thread_id().x;   // 0..15
        auto ty = thread_id().y;   // 0..15
        auto tid = ty * kGemmOptBlock + tx;
        auto row0 = block_id().y * BM;
        auto col0 = block_id().x * BN;
        Float c[kGemmOptTM][kGemmOptTN];
        for (uint32_t i = 0u; i < kGemmOptTM; ++i) {
            for (uint32_t j = 0u; j < kGemmOptTN; ++j) { c[i][j] = 0.0f; }
        }
        $for (k0, 0u, k, BK) {
            // A tile: 64x16 = 1024 elements, 4 per thread. Iteration `it`
            // loads row (it*16 + ty), k-column tx. 16 lanes per row segment
            // -> sector-optimal coalesced 64 B requests.
            for (uint32_t it = 0u; it < 4u; ++it) {
                auto ar = it * kGemmOptBlock + ty;
                auto gr = row0 + ar;
                auto gk = k0 + tx;
                Float v = 0.0f;
                $if (gr < m & gk < k) { v = A.read(gr * k + gk); };
                As.write(ar * AS + tx, v);
            }
            // B tile: 16x64 = 1024 elements, 4 per thread. `kk = it*4 + tid/64`,
            // `nn = tid % 64` gives 64-wide coalesced global loads and a
            // conflict-free transpose into Bs[nn][kk] (stride 17 is odd).
            auto b_nn = tid & 63u;
            auto b_kk0 = tid >> 6u;
            for (uint32_t it = 0u; it < 4u; ++it) {
                auto bk = it * 4u + b_kk0;
                auto gk = k0 + bk;
                auto gn = col0 + b_nn;
                Float v = 0.0f;
                $if (gk < k & gn < n) { v = B.read(gk * n + gn); };
                Bs.write(b_nn * BS + bk, v);
            }
            sync_block();
            // 4x4 outer product over the BK=16 slab (host-unrolled).
            for (uint32_t kk = 0u; kk < BK; ++kk) {
                Float a[kGemmOptTM];
                Float b[kGemmOptTN];
                for (uint32_t i = 0u; i < kGemmOptTM; ++i) {
                    a[i] = As.read((ty + i * kGemmOptBlock) * AS + kk);
                }
                for (uint32_t j = 0u; j < kGemmOptTN; ++j) {
                    b[j] = Bs.read((tx + j * kGemmOptBlock) * BS + kk);
                }
                for (uint32_t i = 0u; i < kGemmOptTM; ++i) {
                    for (uint32_t j = 0u; j < kGemmOptTN; ++j) {
                        c[i][j] = fma(a[i], b[j], c[i][j]);
                    }
                }
            }
            sync_block();
        };
        for (uint32_t i = 0u; i < kGemmOptTM; ++i) {
            auto gr = row0 + ty + i * kGemmOptBlock;
            for (uint32_t j = 0u; j < kGemmOptTN; ++j) {
                auto gn = col0 + tx + j * kGemmOptBlock;
                $if (gr < m & gn < n) {
                    C.write(gr * n + gn, c[i][j]);
                };
            }
        }
    });

    auto base_shader = ctx.compile("baseline", base_kernel);
    auto opt_shader = ctx.compile("optimized", opt_kernel);

    // dispatch() takes TOTAL THREADS; grid dims are ceil(threads / block_size).
    // Each block covers BM x BN outputs, so the thread count must be
    // ceil(dim / tile) blocks * block_size (NOT dim rounded to a block multiple).
    auto base_dispatch = [](uint32_t n) noexcept {
        return (n + kGemmBaseBN - 1u) / kGemmBaseBN * kGemmBaseBlock;
    };
    auto base_dispatch_y = [](uint32_t m) noexcept {
        return (m + kGemmBaseBM - 1u) / kGemmBaseBM * kGemmBaseBlock;
    };
    auto opt_dispatch = [](uint32_t n) noexcept {
        return (n + kGemmOptBN - 1u) / kGemmOptBN * kGemmOptBlock;
    };
    auto opt_dispatch_y = [](uint32_t m) noexcept {
        return (m + kGemmOptBM - 1u) / kGemmOptBM * kGemmOptBlock;
    };

    // Verify one problem shape on both arms: pre-timing correctness of the
    // outputs against the FP64 oracle + canary guard integrity.
    auto check_shape = [&](uint32_t m, uint32_t n, uint32_t k, uint32_t seed,
                           std::pair<bool, std::string> &base_out,
                           std::pair<bool, std::string> &opt_out) {
        std::vector<float> ha(static_cast<size_t>(m) * k);
        std::vector<float> hb(static_cast<size_t>(k) * n);
        fill_deterministic(luisa::span<float>{ha}, seed);
        fill_deterministic(luisa::span<float>{hb}, seed ^ 0x5a5a5a5au);
        auto href = host_gemm_oracle(ha, hb, m, n, k);

        auto a_buf = device.create_buffer<float>(ha.size());
        auto b_buf = device.create_buffer<float>(hb.size());
        Canary<float> c_base{device, static_cast<size_t>(m) * n, 64u};
        Canary<float> c_opt{device, static_cast<size_t>(m) * n, 64u};
        std::vector<float> interior(static_cast<size_t>(m) * n, -777.0f);
        stream << a_buf.copy_from(luisa::span{ha})
               << b_buf.copy_from(luisa::span{hb}) << synchronize();
        c_base.upload(stream, luisa::span<const float>{interior});
        c_opt.upload(stream, luisa::span<const float>{interior});
        stream.synchronize();
        stream << base_shader(a_buf, b_buf, c_base.view(), m, n, k)
                      .dispatch(base_dispatch(n), base_dispatch_y(m))
               << opt_shader(a_buf, b_buf, c_opt.view(), m, n, k)
                      .dispatch(opt_dispatch(n), opt_dispatch_y(m))
               << synchronize();

        auto verify = [&](const char *arm, Canary<float> &out_canary,
                          std::pair<bool, std::string> &res) {
            std::vector<float> got(static_cast<size_t>(m) * n);
            out_canary.download(stream, luisa::span<float>{got});
            // Scaled tolerance: FP32 accumulation over K products vs FP64.
            double eps = 1e-4 * std::sqrt(static_cast<double>(k));
            auto rep = verify_buffers_near(luisa::span<const float>{got},
                                           luisa::span<const float>{href}, eps, arm);
            auto guard = out_canary.verify_guards(stream, arm);
            bool ok = rep.ok() && guard.ok();
            std::ostringstream ss;
            ss << (ok ? "PASS" : "FAIL") << " m=" << m << " n=" << n << " k=" << k
               << " eps=" << std::setprecision(3) << eps << ": "
               << format_verify_report(rep, "gemm") << "; "
               << format_verify_report(guard, "guard");
            if (!ok) {
                LUISA_WARNING("reg_tile_gemm {} verification failed: {}", arm, ss.str());
            }
            res = {ok, ss.str()};
        };
        verify("baseline", c_base, base_out);
        verify("optimized", c_opt, opt_out);
    };

    // Pre-timing verification: aligned 256^3 and ragged 517x259x381.
    std::pair<bool, std::string> small_b, small_o, ragged_b, ragged_o;
    check_shape(256u, 256u, 256u, 0x13572468u, small_b, small_o);
    check_shape(517u, 259u, 381u, 0x24681357u, ragged_b, ragged_o);

    // Benchmark problem: 1024^3.
    constexpr uint32_t M = 1024u;
    constexpr uint32_t N = 1024u;
    constexpr uint32_t K = 1024u;
    std::pair<bool, std::string> bench_b, bench_o;
    check_shape(M, N, K, 0x0badc0deu, bench_b, bench_o);

    base.verified = small_b.first && ragged_b.first && bench_b.first;
    base.correctness_detail = small_b.second + " | " + ragged_b.second + " | " + bench_b.second;
    optimized.verified = small_o.first && ragged_o.first && bench_o.first;
    optimized.correctness_detail = small_o.second + " | " + ragged_o.second + " | " + bench_o.second;

    // Timed problem buffers (1024^3).
    std::vector<float> ha(static_cast<size_t>(M) * K);
    std::vector<float> hb(static_cast<size_t>(K) * N);
    fill_deterministic(luisa::span<float>{ha}, 0x0badc0deu);
    fill_deterministic(luisa::span<float>{hb}, 0x0badc0deu ^ 0x5a5a5a5au);
    auto a_buf = device.create_buffer<float>(ha.size());
    auto b_buf = device.create_buffer<float>(hb.size());
    Canary<float> c_base{device, static_cast<size_t>(M) * N, 64u};
    Canary<float> c_opt{device, static_cast<size_t>(M) * N, 64u};
    std::vector<float> interior(static_cast<size_t>(M) * N, -777.0f);
    stream << a_buf.copy_from(luisa::span{ha})
           << b_buf.copy_from(luisa::span{hb}) << synchronize();
    c_base.upload(stream, luisa::span<const float>{interior});
    c_opt.upload(stream, luisa::span<const float>{interior});
    stream.synchronize();

    auto enqueue_base = [&] {
        stream << base_shader(a_buf, b_buf, c_base.view(), M, N, K)
                      .dispatch(base_dispatch(N), base_dispatch_y(M));
    };
    auto enqueue_opt = [&] {
        stream << opt_shader(a_buf, b_buf, c_opt.view(), M, N, K)
                      .dispatch(opt_dispatch(N), opt_dispatch_y(M));
    };

    double flops = 2.0 * static_cast<double>(M) * N * K;
    base.flops = flops;
    optimized.flops = flops;
    base.bytes_moved = (static_cast<double>(M) * N * K *
                            (1.0 / kGemmBaseBM + 1.0 / kGemmBaseBN) +
                        static_cast<double>(M) * N) *
                       4.0;
    optimized.bytes_moved = (static_cast<double>(M) * N * K *
                                 (1.0 / kGemmOptBM + 1.0 / kGemmOptBN) +
                             static_cast<double>(M) * N) *
                            4.0;

    run_ab(ctx, enqueue_base, enqueue_opt, base, optimized);

    if (!ctx.opt.verify_only) {
        // Post-timing verification: guards untouched by the timed loop, then
        // fresh input uploads + re-dispatch + data/guard/input re-check.
        auto base_guard_t = c_base.verify_guards(stream, "baseline_after_timing");
        auto opt_guard_t = c_opt.verify_guards(stream, "optimized_after_timing");
        stream << a_buf.copy_from(luisa::span{ha})
               << b_buf.copy_from(luisa::span{hb}) << synchronize();
        c_base.upload(stream, luisa::span<const float>{interior});
        c_opt.upload(stream, luisa::span<const float>{interior});
        stream.synchronize();
        enqueue_base();
        enqueue_opt();
        stream.synchronize();
        auto href = host_gemm_oracle(ha, hb, M, N, K);
        auto verify_post = [&](const char *arm, Canary<float> &out_canary) {
            std::vector<float> got(static_cast<size_t>(M) * N);
            out_canary.download(stream, luisa::span<float>{got});
            double eps = 1e-4 * std::sqrt(static_cast<double>(K));
            auto rep = verify_buffers_near(luisa::span<const float>{got},
                                           luisa::span<const float>{href}, eps, arm);
            auto guard = out_canary.verify_guards(stream, arm);
            if (!rep.ok() || !guard.ok()) {
                LUISA_WARNING("reg_tile_gemm {} post-timing verification failed: {} ; {}",
                              arm, format_verify_report(rep, "gemm"),
                              format_verify_report(guard, "guard"));
            }
            return rep.ok() && guard.ok();
        };
        auto base_post = verify_post("baseline_post", c_base);
        auto opt_post = verify_post("optimized_post", c_opt);
        std::vector<float> ha_check(ha.size());
        std::vector<float> hb_check(hb.size());
        stream << a_buf.copy_to(luisa::span{ha_check})
               << b_buf.copy_to(luisa::span{hb_check}) << synchronize();
        bool intact = verify_buffers_exact(luisa::span<const float>{ha_check},
                                           luisa::span<const float>{ha}).ok() &&
                      verify_buffers_exact(luisa::span<const float>{hb_check},
                                           luisa::span<const float>{hb}).ok();
        if (!intact) { LUISA_WARNING("reg_tile_gemm input buffers corrupted after timing"); }
        base.verified = base.verified && base_guard_t.ok() && base_post && intact;
        optimized.verified = optimized.verified && opt_guard_t.ok() && opt_post && intact;
        base.correctness_detail += std::string{" | post-timing: "} +
                                   (base_guard_t.ok() && base_post && intact ? "PASS" : "FAIL");
        optimized.correctness_detail += std::string{" | post-timing: "} +
                                        (opt_guard_t.ok() && opt_post && intact ? "PASS" : "FAIL");
    }
}

// ---------------------------------------------------------------------------
// Case 2: smem_bank_padding (Candidates #7 - bank-conflict-free shared memory)
//
// Isolates shared-memory bank conflicts: 32x32 tile transpose where BOTH arms
// use coalesced global reads, a 32x32 shared-memory tile and coalesced global
// writes; the only difference is the shared tile stride:
//   baseline : stride 32  -> the transposed read tile[tx * 32 + ty] makes all
//              32 lanes of a warp hit the same 4-byte bank (32-way conflict).
//   optimized: stride 33  -> tile[tx * 33 + ty] spreads lanes across all 32
//              banks (conflict free).
// ---------------------------------------------------------------------------

constexpr uint32_t kBankTile = 32u;      // 32x32 threads = 1024
constexpr uint32_t kBankBenchW = 4096u;
constexpr uint32_t kBankBenchH = 4096u;
constexpr uint32_t kBankSmallW = 1024u;
constexpr uint32_t kBankSmallH = 1024u;
constexpr uint32_t kBankRaggedW = 1023u;
constexpr uint32_t kBankRaggedH = 777u;

void case_smem_bank_padding(CaseContext &ctx, ArmResult &base, ArmResult &optimized) {
    auto &device = ctx.device;
    auto &stream = ctx.stream;

    // Both arms share the same body except for the compile-time tile stride.
    auto make_kernel = [](uint32_t stride) noexcept {
        return Kernel2D([stride](BufferVar<float> src, BufferVar<float> dst,
                                 UInt w, UInt h) noexcept {
            set_block_size(kBankTile, kBankTile, 1u);
            Shared<float> tile{kBankTile * stride};
            auto tx = thread_id().x;
            auto ty = thread_id().y;
            auto r0 = block_id().y * kBankTile;
            auto c0 = block_id().x * kBankTile;
            auto r = r0 + ty;
            auto c = c0 + tx;
            Float v = 0.0f;
            $if (r < h & c < w) { v = src.read(r * w + c); };
            tile.write(ty * stride + tx, v);
            sync_block();
            auto out_r = c0 + ty; // row in the transposed [w x h] output
            auto out_c = r0 + tx; // column in the transposed output
            $if (out_r < w & out_c < h) {
                dst.write(out_r * h + out_c, tile.read(tx * stride + ty));
            };
        });
    };
    auto base_kernel = make_kernel(kBankTile);
    auto opt_kernel = make_kernel(kBankTile + 1u);
    auto base_shader = ctx.compile("baseline", base_kernel);
    auto opt_shader = ctx.compile("optimized", opt_kernel);

    auto dispatch_for = [](uint32_t dim) noexcept {
        return (dim + kBankTile - 1u) / kBankTile * kBankTile;
    };

    // Verify one shape on both arms (pre-timing): exact match vs host transpose
    // + canary guard regions.
    auto check_shape = [&](uint32_t w, uint32_t h, uint32_t seed,
                           std::pair<bool, std::string> &base_out,
                           std::pair<bool, std::string> &opt_out) {
        std::vector<float> hsrc(static_cast<size_t>(w) * h);
        fill_deterministic(luisa::span<float>{hsrc}, seed);
        std::vector<float> href(hsrc.size());
        for (uint32_t r = 0u; r < h; ++r) {
            for (uint32_t c = 0u; c < w; ++c) {
                href[static_cast<size_t>(c) * h + r] = hsrc[static_cast<size_t>(r) * w + c];
            }
        }
        auto src_buf = device.create_buffer<float>(hsrc.size());
        Canary<float> dst_base{device, hsrc.size(), 64u};
        Canary<float> dst_opt{device, hsrc.size(), 64u};
        std::vector<float> interior(hsrc.size(), -777.0f);
        stream << src_buf.copy_from(luisa::span{hsrc}) << synchronize();
        dst_base.upload(stream, luisa::span<const float>{interior});
        dst_opt.upload(stream, luisa::span<const float>{interior});
        stream.synchronize();
        stream << base_shader(src_buf, dst_base.view(), w, h).dispatch(dispatch_for(w), dispatch_for(h))
               << opt_shader(src_buf, dst_opt.view(), w, h).dispatch(dispatch_for(w), dispatch_for(h))
               << synchronize();
        auto verify = [&](const char *arm, Canary<float> &dst,
                          std::pair<bool, std::string> &res) {
            std::vector<float> got(hsrc.size());
            dst.download(stream, luisa::span<float>{got});
            auto rep = verify_buffers_exact(luisa::span<const float>{got},
                                            luisa::span<const float>{href}, arm);
            auto guard = dst.verify_guards(stream, arm);
            bool ok = rep.ok() && guard.ok();
            std::ostringstream ss;
            ss << (ok ? "PASS" : "FAIL") << " " << w << "x" << h << ": "
               << format_verify_report(rep, "transpose") << "; "
               << format_verify_report(guard, "guard");
            if (!ok) { LUISA_WARNING("smem_bank_padding {} verification failed: {}", arm, ss.str()); }
            res = {ok, ss.str()};
        };
        verify("baseline", dst_base, base_out);
        verify("optimized", dst_opt, opt_out);
    };

    std::pair<bool, std::string> small_b, small_o, ragged_b, ragged_o, bench_b, bench_o;
    check_shape(kBankSmallW, kBankSmallH, 0x11112222u, small_b, small_o);
    check_shape(kBankRaggedW, kBankRaggedH, 0x33334444u, ragged_b, ragged_o);
    check_shape(kBankBenchW, kBankBenchH, 0x55556666u, bench_b, bench_o);

    base.verified = small_b.first && ragged_b.first && bench_b.first;
    base.correctness_detail = small_b.second + " | " + ragged_b.second + " | " + bench_b.second;
    optimized.verified = small_o.first && ragged_o.first && bench_o.first;
    optimized.correctness_detail = small_o.second + " | " + ragged_o.second + " | " + bench_o.second;

    // Timed problem buffers.
    constexpr uint32_t W = kBankBenchW;
    constexpr uint32_t H = kBankBenchH;
    std::vector<float> hsrc(static_cast<size_t>(W) * H);
    fill_deterministic(luisa::span<float>{hsrc}, 0x55556666u);
    std::vector<float> interior(hsrc.size(), -777.0f);
    auto src_buf = device.create_buffer<float>(hsrc.size());
    Canary<float> dst_base{device, hsrc.size(), 64u};
    Canary<float> dst_opt{device, hsrc.size(), 64u};
    stream << src_buf.copy_from(luisa::span{hsrc}) << synchronize();
    dst_base.upload(stream, luisa::span<const float>{interior});
    dst_opt.upload(stream, luisa::span<const float>{interior});
    stream.synchronize();

    auto enqueue_base = [&] {
        stream << base_shader(src_buf, dst_base.view(), W, H).dispatch(dispatch_for(W), dispatch_for(H));
    };
    auto enqueue_opt = [&] {
        stream << opt_shader(src_buf, dst_opt.view(), W, H).dispatch(dispatch_for(W), dispatch_for(H));
    };

    base.bytes_moved = 2.0 * static_cast<double>(W) * H * sizeof(float);
    optimized.bytes_moved = base.bytes_moved;

    run_ab(ctx, enqueue_base, enqueue_opt, base, optimized);

    if (!ctx.opt.verify_only) {
        auto base_guard_t = dst_base.verify_guards(stream, "baseline_after_timing");
        auto opt_guard_t = dst_opt.verify_guards(stream, "optimized_after_timing");
        stream << src_buf.copy_from(luisa::span{hsrc}) << synchronize();
        dst_base.upload(stream, luisa::span<const float>{interior});
        dst_opt.upload(stream, luisa::span<const float>{interior});
        stream.synchronize();
        enqueue_base();
        enqueue_opt();
        stream.synchronize();
        std::vector<float> href(hsrc.size());
        for (uint32_t r = 0u; r < H; ++r) {
            for (uint32_t c = 0u; c < W; ++c) {
                href[static_cast<size_t>(c) * H + r] = hsrc[static_cast<size_t>(r) * W + c];
            }
        }
        auto verify_post = [&](const char *arm, Canary<float> &dst) {
            std::vector<float> got(hsrc.size());
            dst.download(stream, luisa::span<float>{got});
            auto rep = verify_buffers_exact(luisa::span<const float>{got},
                                            luisa::span<const float>{href}, arm);
            auto guard = dst.verify_guards(stream, arm);
            if (!rep.ok() || !guard.ok()) {
                LUISA_WARNING("smem_bank_padding {} post-timing verification failed: {} ; {}",
                              arm, format_verify_report(rep, "transpose"),
                              format_verify_report(guard, "guard"));
            }
            return rep.ok() && guard.ok();
        };
        auto base_post = verify_post("baseline_post", dst_base);
        auto opt_post = verify_post("optimized_post", dst_opt);
        std::vector<float> src_check(hsrc.size());
        stream << src_buf.copy_to(luisa::span{src_check}) << synchronize();
        bool intact = verify_buffers_exact(luisa::span<const float>{src_check},
                                           luisa::span<const float>{hsrc}).ok();
        if (!intact) { LUISA_WARNING("smem_bank_padding source buffer corrupted after timing"); }
        base.verified = base.verified && base_guard_t.ok() && base_post && intact;
        optimized.verified = optimized.verified && opt_guard_t.ok() && opt_post && intact;
        base.correctness_detail += std::string{" | post-timing: "} +
                                   (base_guard_t.ok() && base_post && intact ? "PASS" : "FAIL");
        optimized.correctness_detail += std::string{" | post-timing: "} +
                                        (opt_guard_t.ok() && opt_post && intact ? "PASS" : "FAIL");
    }
}

// ---------------------------------------------------------------------------
// Case 3: soa_vs_float3_aos (Candidates #3 - aligned data layout: SoA vs AoS)
//
// Memory-bound particle integration p[i] = p[i] + v[i] * dt over
// N = 16M + 1337 particles (ragged tail):
//   baseline : Buffer<float3> AoS. NOTE: Luisa's float3 is alignas(16)
//              (sizeof == 16, like a padded float4 record), so each particle
//              occupies 16 B (x,y,z + 4 B padding): a warp touches 512 B for
//              384 B of payload and every load/store wastes 25% of bandwidth.
//   optimized: SoA, six Buffer<float> planes (px/py/pz, vx/vy/vz) where every
//              warp load/store is a fully coalesced 128-byte span with zero
//              padding waste (36 B/particle instead of 48 B/particle).
// dt = 0.25f is an exact power of two, so the product v * dt is exact and FMA
// contraction cannot change a single bit: the host oracle and both arms are
// compared BIT-EXACTLY. Primary outputs are wrapped in Canary guards.
// ---------------------------------------------------------------------------

constexpr uint32_t kSoaBenchN = (16u * 1024u * 1024u) + 1337u;
constexpr uint32_t kSoaSmallN = 1u << 20u;
constexpr uint32_t kSoaBlock = 256u;
constexpr float kSoaDt = 0.25f;

void case_soa_vs_float3_aos(CaseContext &ctx, ArmResult &base, ArmResult &optimized) {
    static_assert(sizeof(float3) == 16u, "Luisa float3 is alignas(16) (16-byte padded AoS record)");
    auto &device = ctx.device;
    auto &stream = ctx.stream;

    auto base_kernel = Kernel2D([](BufferVar<float3> p, BufferVar<float3> v, UInt n) noexcept {
        set_block_size(kSoaBlock, 1u, 1u);
        auto i = linear_dispatch_id();
        $if (i < n) {
            p.write(i, p.read(i) + v.read(i) * kSoaDt);
        };
    });
    auto opt_kernel = Kernel2D([](BufferVar<float> px, BufferVar<float> py, BufferVar<float> pz,
                                  BufferVar<float> vx, BufferVar<float> vy, BufferVar<float> vz,
                                  UInt n) noexcept {
        set_block_size(kSoaBlock, 1u, 1u);
        auto i = linear_dispatch_id();
        $if (i < n) {
            px.write(i, px.read(i) + vx.read(i) * kSoaDt);
            py.write(i, py.read(i) + vy.read(i) * kSoaDt);
            pz.write(i, pz.read(i) + vz.read(i) * kSoaDt);
        };
    });
    auto base_shader = ctx.compile("baseline", base_kernel);
    auto opt_shader = ctx.compile("optimized", opt_kernel);

    // Fill an AoS float3 host array deterministically (no aliasing games).
    auto fill_float3 = [](std::vector<float3> &dst, uint32_t seed) {
        std::vector<float> flat(dst.size() * 3u);
        fill_deterministic(luisa::span<float>{flat.data(), flat.size()}, seed);
        for (size_t i = 0u; i < dst.size(); ++i) {
            dst[i] = make_float3(flat[i * 3u], flat[i * 3u + 1u], flat[i * 3u + 2u]);
        }
    };

    // Host-side SoA problem split.
    struct HostProblem {
        std::vector<float3> p;
        std::vector<float3> v;
        std::vector<float> px, py, pz, vx, vy, vz;
        void build(uint32_t n, uint32_t seed) {
            p.resize(n);
            v.resize(n);
            std::vector<float> flat_p(static_cast<size_t>(n) * 3u);
            std::vector<float> flat_v(static_cast<size_t>(n) * 3u);
            fill_deterministic(luisa::span<float>{flat_p.data(), flat_p.size()}, seed);
            fill_deterministic(luisa::span<float>{flat_v.data(), flat_v.size()}, seed ^ 0x77777777u);
            px.resize(n); py.resize(n); pz.resize(n);
            vx.resize(n); vy.resize(n); vz.resize(n);
            for (uint32_t i = 0u; i < n; ++i) {
                p[i] = make_float3(flat_p[i * 3u], flat_p[i * 3u + 1u], flat_p[i * 3u + 2u]);
                v[i] = make_float3(flat_v[i * 3u], flat_v[i * 3u + 1u], flat_v[i * 3u + 2u]);
                px[i] = p[i].x; py[i] = p[i].y; pz[i] = p[i].z;
                vx[i] = v[i].x; vy[i] = v[i].y; vz[i] = v[i].z;
            }
        }
    };

    // One verification problem: exact bitwise match against the host oracle in
    // identical FP32 operation order, plus Canary guard integrity.
    auto check_shape = [&](uint32_t n, uint32_t seed,
                           std::pair<bool, std::string> &base_out,
                           std::pair<bool, std::string> &opt_out) {
        HostProblem host;
        host.build(n, seed);
        auto split = make_grid_split(n, kSoaBlock);
        auto p_base = Canary<float3>{device, n, 64u};
        auto v_base = device.create_buffer<float3>(n);
        auto px_opt = Canary<float>{device, n, 64u};
        auto py_opt = Canary<float>{device, n, 64u};
        auto pz_opt = Canary<float>{device, n, 64u};
        auto vx_opt = device.create_buffer<float>(n);
        auto vy_opt = device.create_buffer<float>(n);
        auto vz_opt = device.create_buffer<float>(n);
        bool uploaded = p_base.upload(stream, luisa::span<const float3>{host.p.data(), host.p.size()});
        stream << v_base.copy_from(luisa::span<const float3>{host.v.data(), host.v.size()});
        uploaded = uploaded &&
                   px_opt.upload(stream, luisa::span<const float>{host.px.data(), host.px.size()}) &&
                   py_opt.upload(stream, luisa::span<const float>{host.py.data(), host.py.size()}) &&
                   pz_opt.upload(stream, luisa::span<const float>{host.pz.data(), host.pz.size()});
        stream << vx_opt.copy_from(luisa::span<const float>{host.vx.data(), host.vx.size()})
               << vy_opt.copy_from(luisa::span<const float>{host.vy.data(), host.vy.size()})
               << vz_opt.copy_from(luisa::span<const float>{host.vz.data(), host.vz.size()})
               << synchronize();
        if (!uploaded) { LUISA_WARNING("soa_vs_float3_aos upload failed"); }
        stream << base_shader(p_base.view(), v_base, n).dispatch(split.d1, split.d2)
               << opt_shader(px_opt.view(), py_opt.view(), pz_opt.view(),
                             vx_opt, vy_opt, vz_opt, n).dispatch(split.d1, split.d2)
               << synchronize();

        // Baseline: exact component-wise check vs the host oracle.
        {
            std::vector<float3> got(n);
            p_base.download(stream, luisa::span<float3>{got.data(), got.size()});
            VerifyReport rep{};
            rep.checked = n;
            for (uint32_t i = 0u; i < n; ++i) {
                float3 p = host.p[i];
                float3 v = host.v[i];
                float ex = p.x + v.x * kSoaDt;
                float ey = p.y + v.y * kSoaDt;
                float ez = p.z + v.z * kSoaDt;
                bool ok = got[i].x == ex && got[i].y == ey && got[i].z == ez;
                if (!ok) {
                    ++rep.mismatches;
                    if (rep.first_mismatch == static_cast<size_t>(-1)) { rep.first_mismatch = i; }
                }
                rep.max_abs_error = std::max(rep.max_abs_error,
                                             std::max(std::abs(static_cast<double>(got[i].x - ex)),
                                                      std::max(std::abs(static_cast<double>(got[i].y - ey)),
                                                               std::abs(static_cast<double>(got[i].z - ez)))));
            }
            auto guard = p_base.verify_guards(stream, "baseline");
            bool ok = rep.ok() && guard.ok();
            std::ostringstream ss;
            ss << (ok ? "PASS" : "FAIL") << " n=" << n << " AoS float3 (exact): "
               << format_verify_report(rep, "aos") << "; " << format_verify_report(guard, "guard");
            if (!ok) { LUISA_WARNING("soa_vs_float3_aos baseline verification failed: {}", ss.str()); }
            base_out = {ok, ss.str()};
        }
        // Optimized: exact component-wise check of all three SoA planes.
        {
            std::vector<float> gx(n), gy(n), gz(n);
            px_opt.download(stream, luisa::span<float>{gx.data(), gx.size()});
            py_opt.download(stream, luisa::span<float>{gy.data(), gy.size()});
            pz_opt.download(stream, luisa::span<float>{gz.data(), gz.size()});
            VerifyReport rep{};
            rep.checked = static_cast<size_t>(n) * 3u;
            for (uint32_t i = 0u; i < n; ++i) {
                float ex = host.px[i] + host.vx[i] * kSoaDt;
                float ey = host.py[i] + host.vy[i] * kSoaDt;
                float ez = host.pz[i] + host.vz[i] * kSoaDt;
                bool ok = gx[i] == ex && gy[i] == ey && gz[i] == ez;
                if (!ok) {
                    ++rep.mismatches;
                    if (rep.first_mismatch == static_cast<size_t>(-1)) { rep.first_mismatch = i; }
                }
                rep.max_abs_error = std::max(rep.max_abs_error,
                                             std::max(std::abs(static_cast<double>(gx[i] - ex)),
                                                      std::max(std::abs(static_cast<double>(gy[i] - ey)),
                                                               std::abs(static_cast<double>(gz[i] - ez)))));
            }
            auto g1 = px_opt.verify_guards(stream, "optimized_px");
            auto g2 = py_opt.verify_guards(stream, "optimized_py");
            auto g3 = pz_opt.verify_guards(stream, "optimized_pz");
            VerifyReport guard{};
            guard.mismatches = g1.mismatches + g2.mismatches + g3.mismatches;
            guard.max_abs_error = std::max({g1.max_abs_error, g2.max_abs_error, g3.max_abs_error});
            guard.checked = g1.checked + g2.checked + g3.checked;
            bool ok = rep.ok() && guard.ok();
            std::ostringstream ss;
            ss << (ok ? "PASS" : "FAIL") << " n=" << n << " SoA 3xfloat (exact): "
               << format_verify_report(rep, "soa") << "; " << format_verify_report(guard, "guard");
            if (!ok) { LUISA_WARNING("soa_vs_float3_aos optimized verification failed: {}", ss.str()); }
            opt_out = {ok, ss.str()};
        }
    };

    std::pair<bool, std::string> small_b, small_o, bench_b, bench_o;
    check_shape(kSoaSmallN, 0x1234abcdu, small_b, small_o);
    check_shape(kSoaBenchN, 0x9876fedcu, bench_b, bench_o);

    base.verified = small_b.first && bench_b.first;
    base.correctness_detail = small_b.second + " | " + bench_b.second;
    optimized.verified = small_o.first && bench_o.first;
    optimized.correctness_detail = small_o.second + " | " + bench_o.second;

    // Timed problem: ragged N = 16M + 1337.
    constexpr uint32_t N = kSoaBenchN;
    HostProblem host;
    host.build(N, 0x9876fedcu);
    auto split = make_grid_split(N, kSoaBlock);
    auto p_base = Canary<float3>{device, N, 64u};
    auto v_base = device.create_buffer<float3>(N);
    auto px_opt = Canary<float>{device, N, 64u};
    auto py_opt = Canary<float>{device, N, 64u};
    auto pz_opt = Canary<float>{device, N, 64u};
    auto vx_opt = device.create_buffer<float>(N);
    auto vy_opt = device.create_buffer<float>(N);
    auto vz_opt = device.create_buffer<float>(N);
    p_base.upload(stream, luisa::span<const float3>{host.p.data(), host.p.size()});
    px_opt.upload(stream, luisa::span<const float>{host.px.data(), host.px.size()});
    py_opt.upload(stream, luisa::span<const float>{host.py.data(), host.py.size()});
    pz_opt.upload(stream, luisa::span<const float>{host.pz.data(), host.pz.size()});
    stream << v_base.copy_from(luisa::span<const float3>{host.v.data(), host.v.size()})
           << vx_opt.copy_from(luisa::span<const float>{host.vx.data(), host.vx.size()})
           << vy_opt.copy_from(luisa::span<const float>{host.vy.data(), host.vy.size()})
           << vz_opt.copy_from(luisa::span<const float>{host.vz.data(), host.vz.size()})
           << synchronize();

    auto enqueue_base = [&] {
        stream << base_shader(p_base.view(), v_base, N).dispatch(split.d1, split.d2);
    };
    auto enqueue_opt = [&] {
        stream << opt_shader(px_opt.view(), py_opt.view(), pz_opt.view(),
                             vx_opt, vy_opt, vz_opt, N).dispatch(split.d1, split.d2);
    };

    // AoS: 16 B record read + 16 B velocity read + 16 B write per particle.
    base.bytes_moved = 48.0 * static_cast<double>(N);
    // SoA: 3 planes * 4 B * (2 reads + 1 write) per particle.
    optimized.bytes_moved = 36.0 * static_cast<double>(N);
    base.flops = 6.0 * static_cast<double>(N);
    optimized.flops = base.flops;

    run_ab(ctx, enqueue_base, enqueue_opt, base, optimized);

    if (!ctx.opt.verify_only) {
        // Post-timing: guards untouched, fresh inputs re-uploaded, re-dispatch,
        // re-check outputs + guards + read-only velocity buffers intact.
        auto base_guard_t = p_base.verify_guards(stream, "baseline_after_timing");
        auto g1 = px_opt.verify_guards(stream, "optimized_after_timing_px");
        auto g2 = py_opt.verify_guards(stream, "optimized_after_timing_py");
        auto g3 = pz_opt.verify_guards(stream, "optimized_after_timing_pz");
        bool opt_guard_ok = g1.ok() && g2.ok() && g3.ok();
        p_base.upload(stream, luisa::span<const float3>{host.p.data(), host.p.size()});
        px_opt.upload(stream, luisa::span<const float>{host.px.data(), host.px.size()});
        py_opt.upload(stream, luisa::span<const float>{host.py.data(), host.py.size()});
        pz_opt.upload(stream, luisa::span<const float>{host.pz.data(), host.pz.size()});
        stream.synchronize();
        enqueue_base();
        enqueue_opt();
        stream.synchronize();
        bool base_ok_post = true;
        {
            std::vector<float3> got(N);
            p_base.download(stream, luisa::span<float3>{got.data(), got.size()});
            for (uint32_t i = 0u; i < N; ++i) {
                float3 p = host.p[i];
                float3 v = host.v[i];
                if (!(got[i].x == p.x + v.x * kSoaDt &&
                      got[i].y == p.y + v.y * kSoaDt &&
                      got[i].z == p.z + v.z * kSoaDt)) {
                    base_ok_post = false;
                    break;
                }
            }
            base_ok_post = base_ok_post && p_base.verify_guards(stream, "baseline_post").ok();
            if (!base_ok_post) { LUISA_WARNING("soa_vs_float3_aos baseline post-timing check failed"); }
        }
        bool opt_ok_post = true;
        {
            std::vector<float> gx(N), gy(N), gz(N);
            px_opt.download(stream, luisa::span<float>{gx.data(), gx.size()});
            py_opt.download(stream, luisa::span<float>{gy.data(), gy.size()});
            pz_opt.download(stream, luisa::span<float>{gz.data(), gz.size()});
            for (uint32_t i = 0u; i < N; ++i) {
                if (!(gx[i] == host.px[i] + host.vx[i] * kSoaDt &&
                      gy[i] == host.py[i] + host.vy[i] * kSoaDt &&
                      gz[i] == host.pz[i] + host.vz[i] * kSoaDt)) {
                    opt_ok_post = false;
                    break;
                }
            }
            opt_ok_post = opt_ok_post && px_opt.verify_guards(stream, "optimized_post_px").ok() &&
                          py_opt.verify_guards(stream, "optimized_post_py").ok() &&
                          pz_opt.verify_guards(stream, "optimized_post_pz").ok();
            if (!opt_ok_post) { LUISA_WARNING("soa_vs_float3_aos optimized post-timing check failed"); }
        }
        // Read-only velocity arrays must be untouched by the timed loop.
        bool intact = true;
        {
            std::vector<float3> v_chk(N);
            stream << v_base.copy_to(luisa::span<float3>{v_chk.data(), v_chk.size()}) << synchronize();
            intact = std::memcmp(v_chk.data(), host.v.data(), static_cast<size_t>(N) * sizeof(float3)) == 0;
        }
        {
            std::vector<float> vx_chk(N), vy_chk(N), vz_chk(N);
            stream << vx_opt.copy_to(luisa::span<float>{vx_chk.data(), vx_chk.size()})
                   << vy_opt.copy_to(luisa::span<float>{vy_chk.data(), vy_chk.size()})
                   << vz_opt.copy_to(luisa::span<float>{vz_chk.data(), vz_chk.size()})
                   << synchronize();
            intact = intact &&
                     std::memcmp(vx_chk.data(), host.vx.data(), static_cast<size_t>(N) * sizeof(float)) == 0 &&
                     std::memcmp(vy_chk.data(), host.vy.data(), static_cast<size_t>(N) * sizeof(float)) == 0 &&
                     std::memcmp(vz_chk.data(), host.vz.data(), static_cast<size_t>(N) * sizeof(float)) == 0;
        }
        if (!intact) { LUISA_WARNING("soa_vs_float3_aos read-only velocity buffers corrupted"); }
        base.verified = base.verified && base_guard_t.ok() && base_ok_post && intact;
        optimized.verified = optimized.verified && opt_guard_ok && opt_ok_post && intact;
        base.correctness_detail += std::string{" | post-timing: "} +
                                   (base_guard_t.ok() && base_ok_post && intact ? "PASS" : "FAIL");
        optimized.correctness_detail += std::string{" | post-timing: "} +
                                        (opt_guard_ok && opt_ok_post && intact ? "PASS" : "FAIL");
    }
}

// ---------------------------------------------------------------------------
// Case 8: fused_elementwise_chain (Candidates #31 - kernel fusion)
//
// Elementwise chain over N = 16M + 1337 floats:
//     t1 = x + bias
//     t2 = tanh(t1)
//     y  = t2 * 1.75 + residual
//   baseline : THREE kernels with intermediate global buffers t1, t2:
//              3 launches, 8 N*4 bytes of global traffic
//              (x,bias -> t1; t1 -> t2; t2,residual -> y).
//   optimized: ONE fused kernel keeping t1 and t2 in registers:
//              1 launch, 4 N*4 bytes (x,bias,residual read, y written).
//                     -> 2x lower DRAM traffic (roofline: bandwidth bound).
// Operation order is identical in both arms (x+bias, tanh, *1.75+residual);
// the fused arm's output is additionally cross-checked against the 3-kernel
// arm. Host oracle is FP64; tanh is evaluated with CUDA fast-math
// (tanh.approx / SFU) so the FP64 comparison uses a 2e-3 scaled tolerance,
// while the two GPU arms must agree to 1e-6.
// ---------------------------------------------------------------------------

constexpr uint32_t kFuseBenchN = (16u * 1024u * 1024u) + 1337u;
constexpr uint32_t kFuseSmallN = 1u << 20u;
constexpr uint32_t kFuseBlock = 256u;
constexpr float kFuseScale = 1.75f;

void case_fused_elementwise_chain(CaseContext &ctx, ArmResult &base, ArmResult &optimized) {
    auto &device = ctx.device;
    auto &stream = ctx.stream;

    auto add_kernel = Kernel2D([](BufferVar<float> x, BufferVar<float> bias,
                                  BufferVar<float> t, UInt n) noexcept {
        set_block_size(kFuseBlock, 1u, 1u);
        auto i = linear_dispatch_id();
        $if (i < n) { t.write(i, x.read(i) + bias.read(i)); };
    });
    auto tanh_kernel = Kernel2D([](BufferVar<float> t1, BufferVar<float> t2, UInt n) noexcept {
        set_block_size(kFuseBlock, 1u, 1u);
        auto i = linear_dispatch_id();
        $if (i < n) { t2.write(i, tanh(t1.read(i))); };
    });
    auto epilogue_kernel = Kernel2D([](BufferVar<float> t2, BufferVar<float> residual,
                                       BufferVar<float> y, UInt n) noexcept {
        set_block_size(kFuseBlock, 1u, 1u);
        auto i = linear_dispatch_id();
        $if (i < n) { y.write(i, t2.read(i) * kFuseScale + residual.read(i)); };
    });
    auto fused_kernel = Kernel2D([](BufferVar<float> x, BufferVar<float> bias,
                                    BufferVar<float> residual, BufferVar<float> y,
                                    UInt n) noexcept {
        set_block_size(kFuseBlock, 1u, 1u);
        auto i = linear_dispatch_id();
        $if (i < n) {
            auto t2 = tanh(x.read(i) + bias.read(i));
            y.write(i, t2 * kFuseScale + residual.read(i));
        };
    });

    auto add_shader = ctx.compile("baseline_add", add_kernel);
    auto tanh_shader = ctx.compile("baseline_tanh", tanh_kernel);
    auto epi_shader = ctx.compile("baseline_epilogue", epilogue_kernel);
    auto fused_shader = ctx.compile("optimized", fused_kernel);

    auto make_reference = [](const std::vector<float> &hx, const std::vector<float> &hb,
                             const std::vector<float> &hr) {
        std::vector<double> ref(hx.size());
        for (size_t i = 0u; i < hx.size(); ++i) {
            double t1 = static_cast<double>(hx[i]) + static_cast<double>(hb[i]);
            double t2 = std::tanh(t1);
            ref[i] = t2 * static_cast<double>(kFuseScale) + static_cast<double>(hr[i]);
        }
        return ref;
    };
    auto make_near_ref = [](const std::vector<double> &ref) {
        std::vector<float> out(ref.size());
        for (size_t i = 0u; i < ref.size(); ++i) { out[i] = static_cast<float>(ref[i]); }
        return out;
    };

    auto check_shape = [&](uint32_t n, uint32_t seed,
                           std::pair<bool, std::string> &base_out,
                           std::pair<bool, std::string> &opt_out) {
        std::vector<float> hx(n), hb(n), hr(n);
        fill_deterministic(luisa::span<float>{hx.data(), hx.size()}, seed);
        fill_deterministic(luisa::span<float>{hb.data(), hb.size()}, seed ^ 0x11111111u);
        fill_deterministic(luisa::span<float>{hr.data(), hr.size()}, seed ^ 0x22222222u);
        auto ref = make_reference(hx, hb, hr);
        auto ref_f = make_near_ref(ref);
        auto split = make_grid_split(n, kFuseBlock);
        auto x_buf = device.create_buffer<float>(n);
        auto b_buf = device.create_buffer<float>(n);
        auto r_buf = device.create_buffer<float>(n);
        auto t1_buf = device.create_buffer<float>(n);
        auto t2_buf = device.create_buffer<float>(n);
        Canary<float> y_base{device, n, 64u};
        Canary<float> y_opt{device, n, 64u};
        std::vector<float> interior(n, -777.0f);
        stream << x_buf.copy_from(luisa::span<const float>{hx.data(), hx.size()})
               << b_buf.copy_from(luisa::span<const float>{hb.data(), hb.size()})
               << r_buf.copy_from(luisa::span<const float>{hr.data(), hr.size()}) << synchronize();
        y_base.upload(stream, luisa::span<const float>{interior});
        y_opt.upload(stream, luisa::span<const float>{interior});
        stream.synchronize();
        stream << add_shader(x_buf, b_buf, t1_buf, n).dispatch(split.d1, split.d2)
               << tanh_shader(t1_buf, t2_buf, n).dispatch(split.d1, split.d2)
               << epi_shader(t2_buf, r_buf, y_base.view(), n).dispatch(split.d1, split.d2)
               << fused_shader(x_buf, b_buf, r_buf, y_opt.view(), n).dispatch(split.d1, split.d2)
               << synchronize();
        std::vector<float> got_base(n), got_opt(n);
        y_base.download(stream, luisa::span<float>{got_base.data(), got_base.size()});
        y_opt.download(stream, luisa::span<float>{got_opt.data(), got_opt.size()});
        auto rep_b = verify_buffers_near(luisa::span<const float>{got_base.data(), got_base.size()},
                                         luisa::span<const float>{ref_f.data(), ref_f.size()},
                                         2e-3, "baseline");
        auto rep_o = verify_buffers_near(luisa::span<const float>{got_opt.data(), got_opt.size()},
                                         luisa::span<const float>{ref_f.data(), ref_f.size()},
                                         2e-3, "optimized");
        size_t arm_diff = 0u;
        for (uint32_t i = 0u; i < n; ++i) {
            if (!(std::fabs(got_base[i] - got_opt[i]) <= 1e-6f)) { ++arm_diff; }
        }
        auto gb = y_base.verify_guards(stream, "baseline");
        auto go = y_opt.verify_guards(stream, "optimized");
        bool ok_b = rep_b.ok() && gb.ok();
        bool ok_o = rep_o.ok() && go.ok() && arm_diff == 0u;
        std::ostringstream sb, so;
        sb << (ok_b ? "PASS" : "FAIL") << " n=" << n << ": " << format_verify_report(rep_b, "fused3")
           << "; " << format_verify_report(gb, "guard");
        so << (ok_o ? "PASS" : "FAIL") << " n=" << n << ": " << format_verify_report(rep_o, "fused1")
           << "; " << format_verify_report(go, "guard") << "; arm_diff=" << arm_diff;
        if (!ok_b) { LUISA_WARNING("fused_elementwise_chain baseline verification failed: {}", sb.str()); }
        if (!ok_o) { LUISA_WARNING("fused_elementwise_chain optimized verification failed: {}", so.str()); }
        base_out = {ok_b, sb.str()};
        opt_out = {ok_o, so.str()};
    };

    std::pair<bool, std::string> small_b, small_o, bench_b, bench_o;
    check_shape(kFuseSmallN, 0xabcdef01u, small_b, small_o);
    check_shape(kFuseBenchN, 0x13579bdfu, bench_b, bench_o);
    base.verified = small_b.first && bench_b.first;
    base.correctness_detail = small_b.second + " | " + bench_b.second;
    optimized.verified = small_o.first && bench_o.first;
    optimized.correctness_detail = small_o.second + " | " + bench_o.second;

    // Timed problem: ragged N = 16M + 1337.
    constexpr uint32_t N = kFuseBenchN;
    std::vector<float> hx(N), hb(N), hr(N);
    fill_deterministic(luisa::span<float>{hx.data(), hx.size()}, 0x13579bdfu);
    fill_deterministic(luisa::span<float>{hb.data(), hb.size()}, 0x13579bdfu ^ 0x11111111u);
    fill_deterministic(luisa::span<float>{hr.data(), hr.size()}, 0x13579bdfu ^ 0x22222222u);
    std::vector<float> interior(N, -777.0f);
    auto split = make_grid_split(N, kFuseBlock);
    auto x_buf = device.create_buffer<float>(N);
    auto b_buf = device.create_buffer<float>(N);
    auto r_buf = device.create_buffer<float>(N);
    auto t1_buf = device.create_buffer<float>(N);
    auto t2_buf = device.create_buffer<float>(N);
    Canary<float> y_base{device, N, 64u};
    Canary<float> y_opt{device, N, 64u};
    stream << x_buf.copy_from(luisa::span<const float>{hx.data(), hx.size()})
           << b_buf.copy_from(luisa::span<const float>{hb.data(), hb.size()})
           << r_buf.copy_from(luisa::span<const float>{hr.data(), hr.size()}) << synchronize();
    y_base.upload(stream, luisa::span<const float>{interior});
    y_opt.upload(stream, luisa::span<const float>{interior});
    stream.synchronize();

    auto enqueue_base = [&] {
        stream << add_shader(x_buf, b_buf, t1_buf, N).dispatch(split.d1, split.d2)
               << tanh_shader(t1_buf, t2_buf, N).dispatch(split.d1, split.d2)
               << epi_shader(t2_buf, r_buf, y_base.view(), N).dispatch(split.d1, split.d2);
    };
    auto enqueue_opt = [&] {
        stream << fused_shader(x_buf, b_buf, r_buf, y_opt.view(), N).dispatch(split.d1, split.d2);
    };

    // Baseline: 3 passes * (read, read, write) + (read, write) + (read, read, write)
    //           = 8 * N * 4 bytes; fused: (3 reads + 1 write) = 4 * N * 4 bytes.
    base.bytes_moved = 8.0 * static_cast<double>(N) * sizeof(float);
    optimized.bytes_moved = 4.0 * static_cast<double>(N) * sizeof(float);

    run_ab(ctx, enqueue_base, enqueue_opt, base, optimized);

    if (!ctx.opt.verify_only) {
        auto gb_t = y_base.verify_guards(stream, "baseline_after_timing");
        auto go_t = y_opt.verify_guards(stream, "optimized_after_timing");
        stream << x_buf.copy_from(luisa::span<const float>{hx.data(), hx.size()})
               << b_buf.copy_from(luisa::span<const float>{hb.data(), hb.size()})
               << r_buf.copy_from(luisa::span<const float>{hr.data(), hr.size()}) << synchronize();
        y_base.upload(stream, luisa::span<const float>{interior});
        y_opt.upload(stream, luisa::span<const float>{interior});
        stream.synchronize();
        enqueue_base();
        enqueue_opt();
        stream.synchronize();
        auto ref = make_reference(hx, hb, hr);
        auto ref_f = make_near_ref(ref);
        std::vector<float> got_base(N), got_opt(N);
        y_base.download(stream, luisa::span<float>{got_base.data(), got_base.size()});
        y_opt.download(stream, luisa::span<float>{got_opt.data(), got_opt.size()});
        auto rep_b = verify_buffers_near(luisa::span<const float>{got_base.data(), got_base.size()},
                                         luisa::span<const float>{ref_f.data(), ref_f.size()},
                                         2e-3, "baseline_post");
        auto rep_o = verify_buffers_near(luisa::span<const float>{got_opt.data(), got_opt.size()},
                                         luisa::span<const float>{ref_f.data(), ref_f.size()},
                                         2e-3, "optimized_post");
        size_t arm_diff = 0u;
        for (uint32_t i = 0u; i < N; ++i) {
            if (!(std::fabs(got_base[i] - got_opt[i]) <= 1e-6f)) { ++arm_diff; }
        }
        auto gb = y_base.verify_guards(stream, "baseline_post");
        auto go = y_opt.verify_guards(stream, "optimized_post");
        std::vector<float> x_chk(N), b_chk(N), r_chk(N);
        stream << x_buf.copy_to(luisa::span<float>{x_chk.data(), x_chk.size()})
               << b_buf.copy_to(luisa::span<float>{b_chk.data(), b_chk.size()})
               << r_buf.copy_to(luisa::span<float>{r_chk.data(), r_chk.size()}) << synchronize();
        bool intact = std::memcmp(x_chk.data(), hx.data(), static_cast<size_t>(N) * sizeof(float)) == 0 &&
                      std::memcmp(b_chk.data(), hb.data(), static_cast<size_t>(N) * sizeof(float)) == 0 &&
                      std::memcmp(r_chk.data(), hr.data(), static_cast<size_t>(N) * sizeof(float)) == 0;
        if (!intact) { LUISA_WARNING("fused_elementwise_chain input buffers corrupted"); }
        bool base_post = rep_b.ok() && gb.ok() && intact;
        bool opt_post = rep_o.ok() && go.ok() && arm_diff == 0u && intact;
        if (!base_post || !opt_post) {
            LUISA_WARNING("fused_elementwise_chain post-timing check failed: base={} opt={} arm_diff={}",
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
// Case 10: constant_lut_vs_global (Candidates #18 - constant memory LUT)
//
// 256-entry FP32 lookup table applied to N = 16M + 1337 floats:
//     out[i] = lut[idx] * 0.5 + x[i]
//   baseline : lut stored in a runtime Buffer<float> (global memory; the
//              1 KiB table stays resident in L1 after warm-up).
//   optimized: lut baked into the kernel as `Constant<float> table(data, 256)`
//              (CUDA AST emits `__constant__ const auto c<hash> = {...}`).
//
// Runtime `uniform_mode` switches the index rule:
//   uniform_mode == 0 : data-dependent per-lane index quantized from x
//                       (realistic activation/color-grading LUT; divergent
//                       addresses across a warp)
//   uniform_mode == 1 : warp-uniform index ((i >> 5) * 17) & 255 (constant
//                       memory's fast broadcast path)
// The headline A/B uses uniform_mode == 0 (divergent per-lane indices) and a
// supplementary paired A/B for uniform_mode == 1 is logged from the same case.
// `* 0.5 + x` makes multiplication exact so both arms are verified BIT-EXACTLY
// against the host oracle; the output buffer is wrapped in Canary<float>.
// ---------------------------------------------------------------------------

constexpr uint32_t kLutSize = 256u;
constexpr uint32_t kLutBenchN = (16u * 1024u * 1024u) + 1337u;
constexpr uint32_t kLutSmallN = 1u << 20u;
constexpr uint32_t kLutBlock = 256u;

constexpr uint32_t lut_case_index(float x, uint32_t i, uint32_t uniform_mode) noexcept {
    if (uniform_mode != 0u) {
        return ((i >> 5u) * 17u) & (kLutSize - 1u);
    }
    float q = (x + 1.0f) * 127.5f;
    if (q < 0.0f) { q = 0.0f; }
    if (q > 255.0f) { q = 255.0f; }
    return static_cast<uint32_t>(q);
}

void case_constant_lut_vs_global(CaseContext &ctx, ArmResult &base, ArmResult &optimized) {
    auto &device = ctx.device;
    auto &stream = ctx.stream;

    std::array<float, kLutSize> lut_values{};
    for (uint32_t k = 0u; k < kLutSize; ++k) {
        double v = std::sin(static_cast<double>(k) * 0.0245) * 0.9 +
                   0.1 * std::cos(static_cast<double>(k) * 0.11);
        lut_values[k] = static_cast<float>(v);
    }

    auto base_kernel = Kernel2D([](BufferVar<float> in, BufferVar<float> lut,
                                   BufferVar<float> out, UInt n, UInt uniform_mode) noexcept {
        set_block_size(kLutBlock, 1u, 1u);
        auto i = linear_dispatch_id();
        $if (i < n) {
            auto x = in.read(i);
            UInt idx = 0u;
            $if (uniform_mode != 0u) {
                idx = ((i >> 5u) * 17u) & (kLutSize - 1u);
            } $else {
                auto q = (x + 1.0f) * 127.5f;
                idx = cast<uint>(clamp(q, 0.0f, 255.0f));
            };
            out.write(i, lut.read(idx) * 0.5f + x);
        };
    });

    auto opt_kernel = Kernel2D([lut_values](BufferVar<float> in, BufferVar<float> out,
                                            UInt n, UInt uniform_mode) noexcept {
        set_block_size(kLutBlock, 1u, 1u);
        Constant<float> table(lut_values.data(), kLutSize);
        auto i = linear_dispatch_id();
        $if (i < n) {
            auto x = in.read(i);
            UInt idx = 0u;
            $if (uniform_mode != 0u) {
                idx = ((i >> 5u) * 17u) & (kLutSize - 1u);
            } $else {
                auto q = (x + 1.0f) * 127.5f;
                idx = cast<uint>(clamp(q, 0.0f, 255.0f));
            };
            out.write(i, table.read(idx) * 0.5f + x);
        };
    });

    auto base_shader = ctx.compile("baseline", base_kernel);
    auto opt_shader = ctx.compile("optimized", opt_kernel);

    auto make_reference = [&](const std::vector<float> &hx, uint32_t uniform_mode) {
        std::vector<float> ref(hx.size());
        for (size_t i = 0u; i < hx.size(); ++i) {
            auto idx = lut_case_index(hx[i], static_cast<uint32_t>(i), uniform_mode);
            ref[i] = lut_values[idx] * 0.5f + hx[i];
        }
        return ref;
    };

    auto check_shape = [&](uint32_t n, uint32_t uniform_mode, uint32_t seed,
                           std::pair<bool, std::string> &base_out,
                           std::pair<bool, std::string> &opt_out) {
        std::vector<float> hx(n);
        fill_deterministic(luisa::span<float>{hx.data(), hx.size()}, seed);
        auto ref = make_reference(hx, uniform_mode);
        auto split = make_grid_split(n, kLutBlock);
        auto in_buf = device.create_buffer<float>(n);
        auto lut_buf = device.create_buffer<float>(kLutSize);
        Canary<float> out_base{device, n, 64u};
        Canary<float> out_opt{device, n, 64u};
        std::vector<float> interior(n, -777.0f);
        stream << in_buf.copy_from(luisa::span<const float>{hx.data(), hx.size()})
               << lut_buf.copy_from(luisa::span<const float>{lut_values.data(), lut_values.size()})
               << synchronize();
        out_base.upload(stream, luisa::span<const float>{interior});
        out_opt.upload(stream, luisa::span<const float>{interior});
        stream.synchronize();
        stream << base_shader(in_buf, lut_buf, out_base.view(), n, uniform_mode).dispatch(split.d1, split.d2)
               << opt_shader(in_buf, out_opt.view(), n, uniform_mode).dispatch(split.d1, split.d2)
               << synchronize();
        auto verify = [&](const char *arm, Canary<float> &out,
                          std::pair<bool, std::string> &res) {
            std::vector<float> got(n);
            out.download(stream, luisa::span<float>{got.data(), got.size()});
            auto rep = verify_buffers_exact(luisa::span<const float>{got.data(), got.size()},
                                            luisa::span<const float>{ref.data(), ref.size()}, arm);
            auto guard = out.verify_guards(stream, arm);
            bool ok = rep.ok() && guard.ok();
            std::ostringstream ss;
            ss << (ok ? "PASS" : "FAIL") << " n=" << n << " uniform_mode=" << uniform_mode
               << " (exact): " << format_verify_report(rep, "lut") << "; "
               << format_verify_report(guard, "guard");
            if (!ok) { LUISA_WARNING("constant_lut_vs_global {} verification failed: {}", arm, ss.str()); }
            res = {ok, ss.str()};
        };
        verify("baseline", out_base, base_out);
        verify("optimized", out_opt, opt_out);
    };

    std::pair<bool, std::string> b0, o0, b1, o1, b2, o2, b3, o3;
    check_shape(kLutSmallN, 0u, 0x01020304u, b0, o0);
    check_shape(kLutSmallN, 1u, 0x05060708u, b1, o1);
    check_shape(kLutBenchN, 0u, 0x090a0b0cu, b2, o2);
    check_shape(kLutBenchN, 1u, 0x0d0e0f10u, b3, o3);

    base.verified = b0.first && b1.first && b2.first && b3.first;
    base.correctness_detail = b0.second + " | " + b1.second + " | " + b2.second + " | " + b3.second;
    optimized.verified = o0.first && o1.first && o2.first && o3.first;
    optimized.correctness_detail = o0.second + " | " + o1.second + " | " + o2.second + " | " + o3.second;

    // Timed problem: N = 16M + 1337, divergent per-lane index (uniform_mode=0).
    constexpr uint32_t N = kLutBenchN;
    std::vector<float> hx(N);
    fill_deterministic(luisa::span<float>{hx.data(), hx.size()}, 0x090a0b0cu);
    std::vector<float> interior(N, -777.0f);
    auto split = make_grid_split(N, kLutBlock);
    auto in_buf = device.create_buffer<float>(N);
    auto lut_buf = device.create_buffer<float>(kLutSize);
    Canary<float> out_base{device, N, 64u};
    Canary<float> out_opt{device, N, 64u};
    stream << in_buf.copy_from(luisa::span<const float>{hx.data(), hx.size()})
           << lut_buf.copy_from(luisa::span<const float>{lut_values.data(), lut_values.size()})
           << synchronize();
    out_base.upload(stream, luisa::span<const float>{interior});
    out_opt.upload(stream, luisa::span<const float>{interior});
    stream.synchronize();

    auto enqueue_base = [&] {
        stream << base_shader(in_buf, lut_buf, out_base.view(), N, 0u).dispatch(split.d1, split.d2);
    };
    auto enqueue_opt = [&] {
        stream << opt_shader(in_buf, out_opt.view(), N, 0u).dispatch(split.d1, split.d2);
    };

    base.bytes_moved = 2.0 * static_cast<double>(N) * sizeof(float);
    optimized.bytes_moved = base.bytes_moved;

    run_ab(ctx, enqueue_base, enqueue_opt, base, optimized);

    // Supplementary paired A/B for the warp-uniform index mode (uniform_mode=1):
    // this is the access pattern constant memory is designed for. Logged (not
    // part of the case's headline verdict) for an honest two-mode comparison.
    if (!ctx.opt.verify_only && base.verified && optimized.verified) {
        auto enqueue_base_u = [&] {
            stream << base_shader(in_buf, lut_buf, out_base.view(), N, 1u).dispatch(split.d1, split.d2);
        };
        auto enqueue_opt_u = [&] {
            stream << opt_shader(in_buf, out_opt.view(), N, 1u).dispatch(split.d1, split.d2);
        };
        ArmResult base_u{};
        ArmResult opt_u{};
        base_u.verified = true;
        opt_u.verified = true;
        base_u.bytes_moved = base.bytes_moved;
        opt_u.bytes_moved = optimized.bytes_moved;
        run_paired_timing(ctx.device, ctx.stream, enqueue_base_u, enqueue_opt_u,
                          ctx.opt, base_u, opt_u);
        auto cmp_u = compare_paired(base_u.samples_ms, opt_u.samples_ms,
                                    ctx.opt.threshold_pct, true, true);
        LUISA_INFO("constant_lut_vs_global [supplementary uniform_mode=1]: "
                   "base_median={:.4f} ms opt_median={:.4f} ms speedup={:.4f}x "
                   "improvement={:.2f}% verdict={}",
                   cmp_u.base_median_ms, cmp_u.opt_median_ms, cmp_u.speedup,
                   cmp_u.improvement_pct, verdict_name(cmp_u.verdict));
    }

    // Supplementary paired A/B at an L2-resident size (4M + 1337): with the
    // DRAM wall removed, the divergent per-lane __constant__ index cost shows.
    if (!ctx.opt.verify_only && base.verified && optimized.verified) {
        constexpr uint32_t N_L2 = (4u * 1024u * 1024u) + 1337u;
        auto split_l2 = make_grid_split(N_L2, kLutBlock);
        auto enqueue_base_l2 = [&] {
            stream << base_shader(in_buf, lut_buf, out_base.view(), N_L2, 0u).dispatch(split_l2.d1, split_l2.d2);
        };
        auto enqueue_opt_l2 = [&] {
            stream << opt_shader(in_buf, out_opt.view(), N_L2, 0u).dispatch(split_l2.d1, split_l2.d2);
        };
        ArmResult base_l2{};
        ArmResult opt_l2{};
        base_l2.verified = true;
        opt_l2.verified = true;
        base_l2.bytes_moved = 2.0 * static_cast<double>(N_L2) * sizeof(float);
        opt_l2.bytes_moved = base_l2.bytes_moved;
        run_paired_timing(ctx.device, ctx.stream, enqueue_base_l2, enqueue_opt_l2,
                          ctx.opt, base_l2, opt_l2);
        auto cmp_l2 = compare_paired(base_l2.samples_ms, opt_l2.samples_ms,
                                     ctx.opt.threshold_pct, true, true);
        LUISA_INFO("constant_lut_vs_global [supplementary L2-resident n={} divergent]: "
                   "base_median={:.4f} ms opt_median={:.4f} ms speedup={:.4f}x "
                   "improvement={:.2f}% verdict={}",
                   N_L2, cmp_l2.base_median_ms, cmp_l2.opt_median_ms, cmp_l2.speedup,
                   cmp_l2.improvement_pct, verdict_name(cmp_l2.verdict));
    }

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
        auto ref = make_reference(hx, 0u);
        auto verify_post = [&](const char *arm, Canary<float> &out) {
            std::vector<float> got(N);
            out.download(stream, luisa::span<float>{got.data(), got.size()});
            auto rep = verify_buffers_exact(luisa::span<const float>{got.data(), got.size()},
                                            luisa::span<const float>{ref.data(), ref.size()}, arm);
            auto guard = out.verify_guards(stream, arm);
            if (!rep.ok() || !guard.ok()) {
                LUISA_WARNING("constant_lut_vs_global {} post-timing check failed: {} ; {}",
                              arm, format_verify_report(rep, "lut"),
                              format_verify_report(guard, "guard"));
            }
            return rep.ok() && guard.ok();
        };
        auto base_post = verify_post("baseline_post", out_base);
        auto opt_post = verify_post("optimized_post", out_opt);
        std::vector<float> in_chk(N);
        stream << in_buf.copy_to(luisa::span<float>{in_chk.data(), in_chk.size()}) << synchronize();
        bool intact = std::memcmp(in_chk.data(), hx.data(), static_cast<size_t>(N) * sizeof(float)) == 0;
        if (!intact) { LUISA_WARNING("constant_lut_vs_global input buffer corrupted"); }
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
        .name = "reg_tile_gemm",
        .description = "SGEMM 1024^3: 32x32 shared-tiled 1x1/thread (1024 threads) vs 64x64 shared-tiled 4x4 register-tiled (256 threads, padded shared strides)",
        .source_ref = "OPTIMIZATION_CANDIDATES.md #5 (optimize_content/docs/community_tutorials/siboehm-cuda-mmm.md Kernel 4/5; cloudrift-gpu-matmul-optimization.md Register Tiling; cuda-c-best-practices-guide.md §11.2)",
        .expectation = Expectation::Any,
        .run = case_reg_tile_gemm});
    register_case(BenchCase{
        .name = "smem_bank_padding",
        .description = "4096x4096 transpose, 32x32 shared tile: stride 32 (32-way bank conflict on transposed read) vs stride 33 (+1 padding, conflict free); identical coalesced global access",
        .source_ref = "OPTIMIZATION_CANDIDATES.md #7 (optimize_content/docs/nvidia_docs/cuda-c-best-practices-guide.md §10.2.3.1; cloudrift-gpu-matmul-optimization.md Bank Conflicts/Padding; aleksagordic-matmul.md Swizzling)",
        .expectation = Expectation::Any,
        .run = case_smem_bank_padding});
    register_case(BenchCase{
        .name = "soa_vs_float3_aos",
        .description = "Particle integration p = p + v*dt, N=16M+1337: Buffer<float3> AoS (Luisa float3 is alignas(16), 16 B records) vs SoA 6x Buffer<float> planes; bit-exact vs host oracle, Canary guards",
        .source_ref = "OPTIMIZATION_CANDIDATES.md #3 (optimize_content/docs/nvidia_docs/cuda-c-best-practices-guide.md §10.2.1.2-4; cloudrift-gpu-matmul-optimization.md Vectorized Loads)",
        .expectation = Expectation::Any,
        .run = case_soa_vs_float3_aos});
    register_case(BenchCase{
        .name = "fused_elementwise_chain",
        .description = "y = tanh(x + bias)*1.75 + residual over N=16M+1337: 3 kernels with global t1/t2 round-trips (8*N*4 B) vs 1 fused kernel keeping intermediates in registers (4*N*4 B)",
        .source_ref = "OPTIMIZATION_CANDIDATES.md #31 (optimize_content/docs/nvidia_docs/cuda-c-best-practices-guide.md §9.2 Bandwidth; digitalocean-cuda-performance-tuning-workflow.md Roofline; nvidia_blog/cutlass-3-x-abstractions-gemm.md Epilogue)",
        .expectation = Expectation::Any,
        .run = case_fused_elementwise_chain});
    register_case(BenchCase{
        .name = "constant_lut_vs_global",
        .description = "256-entry FP32 LUT activation/color-grade over N=16M+1337: Buffer<float> global LUT vs Constant<float> (__constant__) LUT; headline = divergent per-lane index (uniform_mode=0), supplementary warp-uniform index A/B logged",
        .source_ref = "OPTIMIZATION_CANDIDATES.md #18 (optimize_content/docs/nvidia_docs/cuda-c-best-practices-guide.md §10.2.6 Constant Memory; §10.2.5 Texture Memory)",
        .expectation = Expectation::Any,
        .run = case_constant_lut_vs_global});
}

}// namespace luisa::test::doc_opt::memory

namespace luisa::test::doc_opt {

void register_memory_cases() {
    memory::register_cases();
}

}// namespace luisa::test::doc_opt
