// Subgroup / warp Tier 1 paired A/B benchmark cases.
//
// All helpers live in `luisa::test::subgroup_expect::tier1` (unique namespace
// for unity/jumbo builds).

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
#include <cstdint>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace luisa::test::subgroup_expect::tier1 {

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::test::ab;
using namespace luisa::test::subgroup_expect::util;

namespace {

} // namespace

// ---------------------------------------------------------------------------
// t1_warp_broadcast_shared
// ---------------------------------------------------------------------------
void case_warp_broadcast_shared(CaseContext &ctx, ArmResult &base, ArmResult &optimized) {
    SubgroupCapabilities caps{};
    auto warp_size = subgroup_warp_size(ctx.device, caps);
    if (warp_size == 0u) {
        mark_skipped(ctx, base, optimized, "subgroup capabilities unavailable");
        return;
    }
    auto block_threads = block_threads_for_warp(warp_size);
    auto warps_per_block = block_threads / warp_size;
    auto &device = ctx.device;

    auto base_kernel = Kernel1D([block_threads](BufferUInt out, UInt n, UInt iters,
                                                UInt ws, UInt param, UInt wstride) noexcept {
        (void)ws;
        (void)param;
        (void)wstride;
        set_block_size(block_threads, 1u, 1u);
        Shared<uint> scratch{block_threads};
        auto i = linear_dispatch_id();
        auto lane = warp_lane_id();
        auto wid = subgroup_id();
        auto nwarps = subgroup_count();
        UInt acc = 0u;
        $for (r, 0u, iters) {
            auto v = (lane * 7u + r * 13u + wid * 3u + nwarps * 5u + 1u) ^
                     (wid << (r & 3u));
            $if (lane == 0u) { scratch[wid] = v; };
            sync_block();
            auto b = scratch[wid];
            sync_block();
            acc = acc * 131u + b;
        };
        $if (i < n) { out.write(i, acc); };
    });
    auto opt_kernel = Kernel1D([block_threads](BufferUInt out, UInt n, UInt iters,
                                               UInt ws, UInt param, UInt wstride) noexcept {
        (void)ws;
        (void)param;
        (void)wstride;
        set_block_size(block_threads, 1u, 1u);
        auto i = linear_dispatch_id();
        auto lane = warp_lane_id();
        auto wid = subgroup_id();
        auto nwarps = subgroup_count();
        UInt acc = 0u;
        $for (r, 0u, iters) {
            auto v = (lane * 7u + r * 13u + wid * 3u + nwarps * 5u + 1u) ^
                     (wid << (r & 3u));
            auto b = warp_broadcast(v, 0u);
            acc = acc * 131u + b;
        };
        $if (i < n) { out.write(i, acc); };
    });
    auto base_shader = ctx.compile("baseline", base_kernel);
    auto opt_shader = ctx.compile("optimized", opt_kernel);

    auto oracle = [warps_per_block, block_threads, warp_size](
                      uint32_t n, uint32_t iters, uint32_t ws,
                      uint32_t param, uint32_t wstride,
                      std::vector<uint32_t> &out) {
        (void)param;
        (void)wstride;
        out.assign(n, 0u);
        auto warps = (n + ws - 1u) / ws;
        std::vector<uint32_t> warp_lane0(iters, 0u);
        for (uint32_t w = 0u; w < warps; ++w) {
            auto wid = w % warps_per_block;
            auto lane0_v = [&](uint32_t r) {
                return (0u * 7u + r * 13u + wid * 3u +
                        warps_per_block * 5u + 1u) ^
                       (wid << (r & 3u));
            };
            uint32_t acc = 0u;
            for (uint32_t r = 0u; r < iters; ++r) {
                acc = acc * 131u + lane0_v(r);
            }
            for (uint32_t lane = 0u; lane < ws; ++lane) {
                auto i = w * ws + lane;
                if (i >= n) { break; }
                out[i] = acc;
            }
        }
    };

    std::vector<MicroShape> verify_shapes{
        MicroShape{block_threads * 4u, 4u, 0u, 0u},
        MicroShape{block_threads * 4u + 37u, 5u, 0u, 0u}};
    MicroShape timed_shape{kMicroTimedN, kMicroTimedIters, 0u, 0u};
    run_micro_u32_case(ctx, "t1_warp_broadcast_shared", base_shader, opt_shader,
                       1u, warp_size, block_threads, verify_shapes, timed_shape,
                       oracle, base, optimized);
}

// ---------------------------------------------------------------------------
// t1_warp_broadcast_vs_readlane
// ---------------------------------------------------------------------------
void case_warp_broadcast_vs_readlane(CaseContext &ctx, ArmResult &base, ArmResult &optimized) {
    SubgroupCapabilities caps{};
    auto warp_size = subgroup_warp_size(ctx.device, caps);
    if (warp_size == 0u) {
        mark_skipped(ctx, base, optimized, "subgroup capabilities unavailable");
        return;
    }
    auto block_threads = block_threads_for_warp(warp_size);

    auto base_kernel = Kernel1D([block_threads](BufferUInt out, UInt n, UInt iters,
                                                UInt ws, UInt param, UInt wstride) noexcept {
        set_block_size(block_threads, 1u, 1u);
        auto i = linear_dispatch_id();
        auto lane = warp_lane_id();
        auto bias = (i / ws) * wstride;
        auto src = param & (ws - 1u);
        UInt acc = 0u;
        $for (r, 0u, iters) {
            auto v = micro_input(lane, r, bias);
            auto b = warp_read_lane(v, src);
            acc = acc * 131u + b;
        };
        $if (i < n) { out.write(i, acc); };
    });
    auto opt_kernel = Kernel1D([block_threads](BufferUInt out, UInt n, UInt iters,
                                               UInt ws, UInt param, UInt wstride) noexcept {
        set_block_size(block_threads, 1u, 1u);
        auto i = linear_dispatch_id();
        auto lane = warp_lane_id();
        auto bias = (i / ws) * wstride;
        auto src = param & (ws - 1u);
        UInt acc = 0u;
        $for (r, 0u, iters) {
            auto v = micro_input(lane, r, bias);
            auto b = warp_broadcast(v, src);
            acc = acc * 131u + b;
        };
        $if (i < n) { out.write(i, acc); };
    });
    auto base_shader = ctx.compile("baseline", base_kernel);
    auto opt_shader = ctx.compile("optimized", opt_kernel);

    auto oracle = [](uint32_t n, uint32_t iters, uint32_t ws, uint32_t param,
                     uint32_t wstride, std::vector<uint32_t> &out) {
        build_warp_oracle(n, ws, wstride, out,
                          [=](uint32_t w, uint32_t bias, std::vector<uint32_t> &warp_out) {
                              (void)w;
                              auto src = param & (ws - 1u);
                              std::vector<uint32_t> acc(ws, 0u), v(ws);
                              for (uint32_t r = 0u; r < iters; ++r) {
                                  for (uint32_t lane = 0u; lane < ws; ++lane) {
                                      v[lane] = micro_input(lane, r, bias);
                                  }
                                  auto b = v[src];
                                  for (uint32_t lane = 0u; lane < ws; ++lane) {
                                      acc[lane] = acc[lane] * 131u + b;
                                  }
                              }
                              warp_out = acc;
                          });
    };

    std::vector<MicroShape> verify_shapes{
        MicroShape{block_threads * 4u, 4u, 1u, 1u},
        MicroShape{block_threads * 4u + 37u, 5u, 3u, 1u}};
    MicroShape timed_shape{kMicroTimedN, kMicroTimedIters, 3u, 0u};
    run_micro_u32_case(ctx, "t1_warp_broadcast_vs_readlane", base_shader, opt_shader,
                       1u, warp_size, block_threads, verify_shapes, timed_shape,
                       oracle, base, optimized);
}

// ---------------------------------------------------------------------------
// t1_shuffle_xor_reduction
// ---------------------------------------------------------------------------
void case_shuffle_xor_reduction(CaseContext &ctx, ArmResult &base, ArmResult &optimized) {
    SubgroupCapabilities caps{};
    auto warp_size = subgroup_warp_size(ctx.device, caps);
    if (warp_size == 0u) {
        mark_skipped(ctx, base, optimized, "subgroup capabilities unavailable");
        return;
    }
    auto block_threads = block_threads_for_warp(warp_size);

    auto base_kernel = Kernel1D([block_threads](BufferUInt out, UInt n, UInt iters,
                                                UInt ws, UInt param, UInt wstride) noexcept {
        (void)param;
        set_block_size(block_threads, 1u, 1u);
        auto i = linear_dispatch_id();
        auto lane = warp_lane_id();
        auto bias = (i / ws) * wstride;
        UInt acc = 0u;
        $for (r, 0u, iters) {
            UInt v = micro_input(lane, r, bias);
            UInt d = ws >> 1u;
            $while (d > 0u) {
                auto other = warp_read_lane(v, lane ^ d);
                v = v + other;
                d = d >> 1u;
            };
            acc = acc * 31u + v;
        };
        $if (i < n) { out.write(i, acc); };
    });
    auto opt_kernel = Kernel1D([block_threads](BufferUInt out, UInt n, UInt iters,
                                               UInt ws, UInt param, UInt wstride) noexcept {
        (void)param;
        set_block_size(block_threads, 1u, 1u);
        auto i = linear_dispatch_id();
        auto lane = warp_lane_id();
        auto bias = (i / ws) * wstride;
        UInt acc = 0u;
        $for (r, 0u, iters) {
            UInt v = micro_input(lane, r, bias);
            UInt d = ws >> 1u;
            $while (d > 0u) {
                auto other = warp_shuffle_xor(v, d);
                v = v + other;
                d = d >> 1u;
            };
            acc = acc * 31u + v;
        };
        $if (i < n) { out.write(i, acc); };
    });
    auto base_shader = ctx.compile("baseline", base_kernel);
    auto opt_shader = ctx.compile("optimized", opt_kernel);

    auto oracle = [](uint32_t n, uint32_t iters, uint32_t ws, uint32_t param,
                     uint32_t wstride, std::vector<uint32_t> &out) {
        (void)param;
        build_warp_oracle(n, ws, wstride, out,
                          [=](uint32_t w, uint32_t bias, std::vector<uint32_t> &warp_out) {
                              (void)w;
                              std::vector<uint32_t> acc(ws, 0u), v(ws), next(ws);
                              for (uint32_t r = 0u; r < iters; ++r) {
                                  for (uint32_t lane = 0u; lane < ws; ++lane) {
                                      v[lane] = micro_input(lane, r, bias);
                                  }
                                  for (uint32_t d = ws >> 1u; d > 0u; d >>= 1u) {
                                      for (uint32_t lane = 0u; lane < ws; ++lane) {
                                          next[lane] = v[lane] + v[lane ^ d];
                                      }
                                      v.swap(next);
                                  }
                                  for (uint32_t lane = 0u; lane < ws; ++lane) {
                                      acc[lane] = acc[lane] * 31u + v[lane];
                                  }
                              }
                              warp_out = acc;
                          });
    };

    run_micro_u32_case(ctx, "t1_shuffle_xor_reduction", base_shader, opt_shader,
                       1u, warp_size, block_threads,
                       default_verify_shapes(block_threads, 0u),
                       MicroShape{kMicroTimedN, kMicroTimedIters, 0u, 0u},
                       oracle, base, optimized);
}

// ---------------------------------------------------------------------------
// t1_shuffle_up_scan
// ---------------------------------------------------------------------------
void case_shuffle_up_scan(CaseContext &ctx, ArmResult &base, ArmResult &optimized) {
    SubgroupCapabilities caps{};
    auto warp_size = subgroup_warp_size(ctx.device, caps);
    if (warp_size == 0u) {
        mark_skipped(ctx, base, optimized, "subgroup capabilities unavailable");
        return;
    }
    auto block_threads = block_threads_for_warp(warp_size);

    auto base_kernel = Kernel1D([block_threads](BufferUInt out, UInt n, UInt iters,
                                                UInt ws, UInt param, UInt wstride) noexcept {
        (void)param;
        set_block_size(block_threads, 1u, 1u);
        auto i = linear_dispatch_id();
        auto lane = warp_lane_id();
        auto bias = (i / ws) * wstride;
        UInt acc = 0u;
        $for (r, 0u, iters) {
            UInt v = micro_input(lane, r, bias);
            UInt d = 1u;
            $while (d < ws) {
                auto src = ite(lane >= d, lane - d, lane);
                auto other = warp_read_lane(v, src);
                v = ite(lane >= d, v + other, v);
                d = d << 1u;
            };
            acc = acc * 73u + v;
        };
        $if (i < n) { out.write(i, acc); };
    });
    auto opt_kernel = Kernel1D([block_threads](BufferUInt out, UInt n, UInt iters,
                                               UInt ws, UInt param, UInt wstride) noexcept {
        (void)param;
        set_block_size(block_threads, 1u, 1u);
        auto i = linear_dispatch_id();
        auto lane = warp_lane_id();
        auto bias = (i / ws) * wstride;
        UInt acc = 0u;
        $for (r, 0u, iters) {
            UInt v = micro_input(lane, r, bias);
            UInt d = 1u;
            $while (d < ws) {
                auto other = warp_shuffle_up(v, d);
                v = ite(lane >= d, v + other, v);
                d = d << 1u;
            };
            acc = acc * 73u + v;
        };
        $if (i < n) { out.write(i, acc); };
    });
    auto base_shader = ctx.compile("baseline", base_kernel);
    auto opt_shader = ctx.compile("optimized", opt_kernel);

    auto oracle = [](uint32_t n, uint32_t iters, uint32_t ws, uint32_t param,
                     uint32_t wstride, std::vector<uint32_t> &out) {
        (void)param;
        build_warp_oracle(n, ws, wstride, out,
                          [=](uint32_t w, uint32_t bias, std::vector<uint32_t> &warp_out) {
                              (void)w;
                              std::vector<uint32_t> acc(ws, 0u), v(ws), old(ws);
                              for (uint32_t r = 0u; r < iters; ++r) {
                                  for (uint32_t lane = 0u; lane < ws; ++lane) {
                                      v[lane] = micro_input(lane, r, bias);
                                  }
                                  for (uint32_t d = 1u; d < ws; d <<= 1u) {
                                      old = v;
                                      for (uint32_t lane = 0u; lane < ws; ++lane) {
                                          if (lane >= d) { v[lane] = old[lane] + old[lane - d]; }
                                      }
                                  }
                                  for (uint32_t lane = 0u; lane < ws; ++lane) {
                                      acc[lane] = acc[lane] * 73u + v[lane];
                                  }
                              }
                              warp_out = acc;
                          });
    };

    run_micro_u32_case(ctx, "t1_shuffle_up_scan", base_shader, opt_shader,
                       1u, warp_size, block_threads,
                       default_verify_shapes(block_threads, 0u),
                       MicroShape{kMicroTimedN, kMicroTimedIters, 0u, 0u},
                       oracle, base, optimized);
}

// ---------------------------------------------------------------------------
// t1_shuffle_down_reduction
// ---------------------------------------------------------------------------
void case_shuffle_down_reduction(CaseContext &ctx, ArmResult &base, ArmResult &optimized) {
    SubgroupCapabilities caps{};
    auto warp_size = subgroup_warp_size(ctx.device, caps);
    if (warp_size == 0u) {
        mark_skipped(ctx, base, optimized, "subgroup capabilities unavailable");
        return;
    }
    auto block_threads = block_threads_for_warp(warp_size);

    auto base_kernel = Kernel1D([block_threads](BufferUInt out, UInt n, UInt iters,
                                                UInt ws, UInt param, UInt wstride) noexcept {
        (void)param;
        set_block_size(block_threads, 1u, 1u);
        auto i = linear_dispatch_id();
        auto lane = warp_lane_id();
        auto bias = (i / ws) * wstride;
        UInt acc = 0u;
        $for (r, 0u, iters) {
            UInt v = micro_input(lane, r, bias);
            UInt d = ws >> 1u;
            $while (d > 0u) {
                auto src = ite(lane + d < ws, lane + d, lane);
                auto other = warp_read_lane(v, src);
                v = ite(lane + d < ws, v + other, v);
                d = d >> 1u;
            };
            acc = acc * 37u + v;
        };
        $if (i < n) { out.write(i, acc); };
    });
    auto opt_kernel = Kernel1D([block_threads](BufferUInt out, UInt n, UInt iters,
                                               UInt ws, UInt param, UInt wstride) noexcept {
        (void)param;
        set_block_size(block_threads, 1u, 1u);
        auto i = linear_dispatch_id();
        auto lane = warp_lane_id();
        auto bias = (i / ws) * wstride;
        UInt acc = 0u;
        $for (r, 0u, iters) {
            UInt v = micro_input(lane, r, bias);
            UInt d = ws >> 1u;
            $while (d > 0u) {
                auto other = warp_shuffle_down(v, d);
                v = ite(lane + d < ws, v + other, v);
                d = d >> 1u;
            };
            acc = acc * 37u + v;
        };
        $if (i < n) { out.write(i, acc); };
    });
    auto base_shader = ctx.compile("baseline", base_kernel);
    auto opt_shader = ctx.compile("optimized", opt_kernel);

    auto oracle = [](uint32_t n, uint32_t iters, uint32_t ws, uint32_t param,
                     uint32_t wstride, std::vector<uint32_t> &out) {
        (void)param;
        build_warp_oracle(n, ws, wstride, out,
                          [=](uint32_t w, uint32_t bias, std::vector<uint32_t> &warp_out) {
                              (void)w;
                              std::vector<uint32_t> acc(ws, 0u), v(ws), next(ws);
                              for (uint32_t r = 0u; r < iters; ++r) {
                                  for (uint32_t lane = 0u; lane < ws; ++lane) {
                                      v[lane] = micro_input(lane, r, bias);
                                  }
                                  for (uint32_t d = ws >> 1u; d > 0u; d >>= 1u) {
                                      for (uint32_t lane = 0u; lane < ws; ++lane) {
                                          next[lane] = (lane + d < ws) ?
                                                           v[lane] + v[lane + d] :
                                                           v[lane];
                                      }
                                      v.swap(next);
                                  }
                                  for (uint32_t lane = 0u; lane < ws; ++lane) {
                                      acc[lane] = acc[lane] * 37u + v[lane];
                                  }
                              }
                              warp_out = acc;
                          });
    };

    run_micro_u32_case(ctx, "t1_shuffle_down_reduction", base_shader, opt_shader,
                       1u, warp_size, block_threads,
                       default_verify_shapes(block_threads, 0u),
                       MicroShape{kMicroTimedN, kMicroTimedIters, 0u, 0u},
                       oracle, base, optimized);
}

// ---------------------------------------------------------------------------
// t1_prefix_count_bits_incl
// ---------------------------------------------------------------------------
void case_prefix_count_bits_incl(CaseContext &ctx, ArmResult &base, ArmResult &optimized) {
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
        set_block_size(block_threads, 1u, 1u);
        auto i = linear_dispatch_id();
        auto lane = warp_lane_id();
        auto bias = (i / ws) * wstride;
        UInt acc = 0u;
        $for (r, 0u, iters) {
            (void)bias;
            Bool pred = ((lane + r + param) % 3u) == 1u;
            auto excl = warp_prefix_count_bits(pred);
            auto incl = excl + cast<uint>(pred);
            acc = acc * 17u + incl;
        };
        $if (i < n) { out.write(i, acc); };
    });
    auto opt_kernel = Kernel1D([block_threads](BufferUInt out, UInt n, UInt iters,
                                               UInt ws, UInt param, UInt wstride) noexcept {
        (void)ws;
        (void)wstride;
        set_block_size(block_threads, 1u, 1u);
        auto i = linear_dispatch_id();
        auto lane = warp_lane_id();
        UInt acc = 0u;
        $for (r, 0u, iters) {
            Bool pred = ((lane + r + param) % 3u) == 1u;
            auto incl = warp_prefix_count_bits_inclusive(pred);
            acc = acc * 17u + incl;
        };
        $if (i < n) { out.write(i, acc); };
    });
    auto base_shader = ctx.compile("baseline", base_kernel);
    auto opt_shader = ctx.compile("optimized", opt_kernel);

    auto oracle = [](uint32_t n, uint32_t iters, uint32_t ws, uint32_t param,
                     uint32_t wstride, std::vector<uint32_t> &out) {
        build_warp_oracle(n, ws, wstride, out,
                          [=](uint32_t w, uint32_t bias, std::vector<uint32_t> &warp_out) {
                              (void)w;
                              (void)bias;
                              std::vector<uint32_t> acc(ws, 0u);
                              for (uint32_t r = 0u; r < iters; ++r) {
                                  uint32_t count = 0u;
                                  for (uint32_t lane = 0u; lane < ws; ++lane) {
                                      bool pred = ((lane + r + param) % 3u) == 1u;
                                      if (pred) { ++count; }
                                      acc[lane] = acc[lane] * 17u + count;
                                  }
                              }
                              warp_out = acc;
                          });
    };

    run_micro_u32_case(ctx, "t1_prefix_count_bits_incl", base_shader, opt_shader,
                       1u, warp_size, block_threads,
                       default_verify_shapes(block_threads, 0u),
                       MicroShape{kMicroTimedN, kMicroTimedIters, 0u, 0u},
                       oracle, base, optimized);
}

// ---------------------------------------------------------------------------
// t1_prefix_sum_incl
// ---------------------------------------------------------------------------
void case_prefix_sum_incl(CaseContext &ctx, ArmResult &base, ArmResult &optimized) {
    SubgroupCapabilities caps{};
    auto warp_size = subgroup_warp_size(ctx.device, caps);
    if (warp_size == 0u) {
        mark_skipped(ctx, base, optimized, "subgroup capabilities unavailable");
        return;
    }
    auto block_threads = block_threads_for_warp(warp_size);

    auto base_kernel = Kernel1D([block_threads](BufferUInt out, UInt n, UInt iters,
                                                UInt ws, UInt param, UInt wstride) noexcept {
        (void)param;
        set_block_size(block_threads, 1u, 1u);
        auto i = linear_dispatch_id();
        auto lane = warp_lane_id();
        auto bias = (i / ws) * wstride;
        UInt acc = 0u;
        $for (r, 0u, iters) {
            auto v = micro_input(lane, r, bias) & 0xffu;
            auto excl = warp_prefix_sum(v);
            acc = acc * 19u + (excl + v);
        };
        $if (i < n) { out.write(i, acc); };
    });
    auto opt_kernel = Kernel1D([block_threads](BufferUInt out, UInt n, UInt iters,
                                               UInt ws, UInt param, UInt wstride) noexcept {
        (void)param;
        set_block_size(block_threads, 1u, 1u);
        auto i = linear_dispatch_id();
        auto lane = warp_lane_id();
        auto bias = (i / ws) * wstride;
        UInt acc = 0u;
        $for (r, 0u, iters) {
            auto v = micro_input(lane, r, bias) & 0xffu;
            auto incl = warp_prefix_sum_inclusive(v);
            acc = acc * 19u + incl;
        };
        $if (i < n) { out.write(i, acc); };
    });
    auto base_shader = ctx.compile("baseline", base_kernel);
    auto opt_shader = ctx.compile("optimized", opt_kernel);

    auto oracle = [](uint32_t n, uint32_t iters, uint32_t ws, uint32_t param,
                     uint32_t wstride, std::vector<uint32_t> &out) {
        (void)param;
        build_warp_oracle(n, ws, wstride, out,
                          [=](uint32_t w, uint32_t bias, std::vector<uint32_t> &warp_out) {
                              (void)w;
                              std::vector<uint32_t> acc(ws, 0u);
                              for (uint32_t r = 0u; r < iters; ++r) {
                                  uint32_t running = 0u;
                                  for (uint32_t lane = 0u; lane < ws; ++lane) {
                                      auto v = micro_input(lane, r, bias) & 0xffu;
                                      running += v;
                                      acc[lane] = acc[lane] * 19u + running;
                                  }
                              }
                              warp_out = acc;
                          });
    };

    run_micro_u32_case(ctx, "t1_prefix_sum_incl", base_shader, opt_shader,
                       1u, warp_size, block_threads,
                       default_verify_shapes(block_threads, 0u),
                       MicroShape{kMicroTimedN, kMicroTimedIters, 0u, 0u},
                       oracle, base, optimized);
}

// ---------------------------------------------------------------------------
// t1_prefix_product_incl
// ---------------------------------------------------------------------------
void case_prefix_product_incl(CaseContext &ctx, ArmResult &base, ArmResult &optimized) {
    SubgroupCapabilities caps{};
    auto warp_size = subgroup_warp_size(ctx.device, caps);
    if (warp_size == 0u) {
        mark_skipped(ctx, base, optimized, "subgroup capabilities unavailable");
        return;
    }
    auto block_threads = block_threads_for_warp(warp_size);

    auto base_kernel = Kernel1D([block_threads](BufferUInt out, UInt n, UInt iters,
                                                UInt ws, UInt param, UInt wstride) noexcept {
        (void)param;
        set_block_size(block_threads, 1u, 1u);
        auto i = linear_dispatch_id();
        auto lane = warp_lane_id();
        auto bias = (i / ws) * wstride;
        UInt acc = 0u;
        $for (r, 0u, iters) {
            auto v = (micro_input(lane, r, bias) & 3u) + 1u;
            auto excl = warp_prefix_product(v);
            acc = acc * 23u + (excl * v);
        };
        $if (i < n) { out.write(i, acc); };
    });
    auto opt_kernel = Kernel1D([block_threads](BufferUInt out, UInt n, UInt iters,
                                               UInt ws, UInt param, UInt wstride) noexcept {
        (void)param;
        set_block_size(block_threads, 1u, 1u);
        auto i = linear_dispatch_id();
        auto lane = warp_lane_id();
        auto bias = (i / ws) * wstride;
        UInt acc = 0u;
        $for (r, 0u, iters) {
            auto v = (micro_input(lane, r, bias) & 3u) + 1u;
            auto incl = warp_prefix_product_inclusive(v);
            acc = acc * 23u + incl;
        };
        $if (i < n) { out.write(i, acc); };
    });
    auto base_shader = ctx.compile("baseline", base_kernel);
    auto opt_shader = ctx.compile("optimized", opt_kernel);

    auto oracle = [](uint32_t n, uint32_t iters, uint32_t ws, uint32_t param,
                     uint32_t wstride, std::vector<uint32_t> &out) {
        (void)param;
        build_warp_oracle(n, ws, wstride, out,
                          [=](uint32_t w, uint32_t bias, std::vector<uint32_t> &warp_out) {
                              (void)w;
                              std::vector<uint32_t> acc(ws, 0u);
                              for (uint32_t r = 0u; r < iters; ++r) {
                                  uint32_t running = 1u;
                                  for (uint32_t lane = 0u; lane < ws; ++lane) {
                                      auto v = (micro_input(lane, r, bias) & 3u) + 1u;
                                      running *= v;
                                      acc[lane] = acc[lane] * 23u + running;
                                  }
                              }
                              warp_out = acc;
                          });
    };

    run_micro_u32_case(ctx, "t1_prefix_product_incl", base_shader, opt_shader,
                       1u, warp_size, block_threads,
                       default_verify_shapes(block_threads, 0u),
                       MicroShape{kMicroTimedN, kMicroTimedIters, 0u, 0u},
                       oracle, base, optimized);
}

// ---------------------------------------------------------------------------
// t1_last_active_lane
// ---------------------------------------------------------------------------
void case_last_active_lane(CaseContext &ctx, ArmResult &base, ArmResult &optimized) {
    SubgroupCapabilities caps{};
    auto warp_size = subgroup_warp_size(ctx.device, caps);
    if (warp_size == 0u) {
        mark_skipped(ctx, base, optimized, "subgroup capabilities unavailable");
        return;
    }
    auto block_threads = block_threads_for_warp(warp_size);

    auto base_kernel = Kernel1D([block_threads](BufferUInt out, UInt n, UInt iters,
                                                UInt ws, UInt param, UInt wstride) noexcept {
        set_block_size(block_threads, 1u, 1u);
        auto i = linear_dispatch_id();
        auto lane = warp_lane_id();
        auto bias = (i / ws) * wstride;
        UInt acc = 0u;
        $for (r, 0u, iters) {
            (void)bias;
            auto cutoff = (param + r * 3u) % ws;
            UInt last = 0u;
            $if (lane <= cutoff) {
                auto m = warp_active_bit_mask(def(true));
                auto word = ite(m.w != 0u, m.w,
                                ite(m.z != 0u, m.z,
                                    ite(m.y != 0u, m.y, m.x)));
                auto base_word = ite(m.w != 0u, 96u,
                                     ite(m.z != 0u, 64u,
                                         ite(m.y != 0u, 32u, 0u)));
                last = ite(word == 0u, 0u, base_word + 31u - clz(word));
            };
            acc = acc * 29u + last;
        };
        $if (i < n) { out.write(i, acc); };
    });
    auto opt_kernel = Kernel1D([block_threads](BufferUInt out, UInt n, UInt iters,
                                               UInt ws, UInt param, UInt wstride) noexcept {
        (void)wstride;
        set_block_size(block_threads, 1u, 1u);
        auto i = linear_dispatch_id();
        auto lane = warp_lane_id();
        UInt acc = 0u;
        $for (r, 0u, iters) {
            auto cutoff = (param + r * 3u) % ws;
            UInt last = 0u;
            $if (lane <= cutoff) {
                last = warp_last_active_lane();
            };
            acc = acc * 29u + last;
        };
        $if (i < n) { out.write(i, acc); };
    });
    auto base_shader = ctx.compile("baseline", base_kernel);
    auto opt_shader = ctx.compile("optimized", opt_kernel);

    auto oracle = [](uint32_t n, uint32_t iters, uint32_t ws, uint32_t param,
                     uint32_t wstride, std::vector<uint32_t> &out) {
        build_warp_oracle(n, ws, wstride, out,
                          [=](uint32_t w, uint32_t bias, std::vector<uint32_t> &warp_out) {
                              (void)w;
                              (void)bias;
                              std::vector<uint32_t> acc(ws, 0u);
                              for (uint32_t r = 0u; r < iters; ++r) {
                                  auto cutoff = (param + r * 3u) % ws;
                                  for (uint32_t lane = 0u; lane < ws; ++lane) {
                                      uint32_t last = (lane <= cutoff) ? cutoff : 0u;
                                      acc[lane] = acc[lane] * 29u + last;
                                  }
                              }
                              warp_out = acc;
                          });
    };

    run_micro_u32_case(ctx, "t1_last_active_lane", base_shader, opt_shader,
                       1u, warp_size, block_threads,
                       default_verify_shapes(block_threads, 0u),
                       MicroShape{kMicroTimedN, kMicroTimedIters, 0u, 0u},
                       oracle, base, optimized);
}

// ---------------------------------------------------------------------------
// t1_ballot_find_msb
// ---------------------------------------------------------------------------
void case_ballot_find_msb(CaseContext &ctx, ArmResult &base, ArmResult &optimized) {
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
        (void)wstride;
        set_block_size(block_threads, 1u, 1u);
        auto i = linear_dispatch_id();
        auto lane = warp_lane_id();
        UInt acc = 0u;
        $for (r, 0u, iters) {
            Bool pred = (lane == 0u) | (((lane + r + param) % 5u) == 0u);
            auto m = warp_active_bit_mask(pred);
            auto word = ite(m.w != 0u, m.w,
                            ite(m.z != 0u, m.z,
                                ite(m.y != 0u, m.y, m.x)));
            auto base_word = ite(m.w != 0u, 96u,
                                 ite(m.z != 0u, 64u,
                                     ite(m.y != 0u, 32u, 0u)));
            auto msb = ite(word == 0u, 0u, base_word + 31u - clz(word));
            acc = acc * 131u + msb;
        };
        $if (i < n) { out.write(i, acc); };
    });
    auto opt_kernel = Kernel1D([block_threads](BufferUInt out, UInt n, UInt iters,
                                               UInt ws, UInt param, UInt wstride) noexcept {
        (void)ws;
        (void)wstride;
        set_block_size(block_threads, 1u, 1u);
        auto i = linear_dispatch_id();
        auto lane = warp_lane_id();
        UInt acc = 0u;
        $for (r, 0u, iters) {
            Bool pred = (lane == 0u) | (((lane + r + param) % 5u) == 0u);
            auto m = warp_active_bit_mask(pred);
            acc = acc * 131u + warp_ballot_find_msb(m);
        };
        $if (i < n) { out.write(i, acc); };
    });
    auto base_shader = ctx.compile("baseline", base_kernel);
    auto opt_shader = ctx.compile("optimized", opt_kernel);

    auto oracle = [](uint32_t n, uint32_t iters, uint32_t ws, uint32_t param,
                     uint32_t wstride, std::vector<uint32_t> &out) {
        build_warp_oracle(n, ws, wstride, out,
                          [=](uint32_t w, uint32_t bias, std::vector<uint32_t> &warp_out) {
                              (void)w;
                              (void)bias;
                              std::vector<uint32_t> acc(ws, 0u);
                              for (uint32_t r = 0u; r < iters; ++r) {
                                  uint32_t msb = 0u;
                                  for (uint32_t lane = 0u; lane < ws; ++lane) {
                                      bool pred = (lane == 0u) |
                                                  (((lane + r + param) % 5u) == 0u);
                                      if (pred) { msb = (lane == 0u) ? 0u : lane; }
                                  }
                                  // above loop overwrites in ascending order;
                                  // recompute cleanly so lane 0 does not mask later bits
                                  msb = 0u;
                                  for (uint32_t lane = 0u; lane < ws; ++lane) {
                                      bool pred = (lane == 0u) |
                                                  (((lane + r + param) % 5u) == 0u);
                                      if (pred) { msb = lane; }
                                  }
                                  for (uint32_t lane = 0u; lane < ws; ++lane) {
                                      acc[lane] = acc[lane] * 131u + msb;
                                  }
                              }
                              warp_out = acc;
                          });
    };

    run_micro_u32_case(ctx, "t1_ballot_find_msb", base_shader, opt_shader,
                       1u, warp_size, block_threads,
                       default_verify_shapes(block_threads, 0u),
                       MicroShape{kMicroTimedN, kMicroTimedIters, 0u, 0u},
                       oracle, base, optimized);
}

// ---------------------------------------------------------------------------
// t1_ballot_bit_extract
// ---------------------------------------------------------------------------
void case_ballot_bit_extract(CaseContext &ctx, ArmResult &base, ArmResult &optimized) {
    SubgroupCapabilities caps{};
    auto warp_size = subgroup_warp_size(ctx.device, caps);
    if (warp_size == 0u) {
        mark_skipped(ctx, base, optimized, "subgroup capabilities unavailable");
        return;
    }
    auto block_threads = block_threads_for_warp(warp_size);

    auto base_kernel = Kernel1D([block_threads](BufferUInt out, UInt n, UInt iters,
                                                UInt ws, UInt param, UInt wstride) noexcept {
        (void)wstride;
        set_block_size(block_threads, 1u, 1u);
        auto i = linear_dispatch_id();
        auto lane = warp_lane_id();
        UInt acc = 0u;
        $for (r, 0u, iters) {
            Bool pred = ((lane + r + param) % 3u) != 0u;
            auto m = warp_active_bit_mask(pred);
            auto q = (lane + r + param) % ws;
            auto word = ite(q < 32u, m.x,
                            ite(q < 64u, m.y,
                                ite(q < 96u, m.z, m.w)));
            auto bit = (word >> (q & 31u)) & 1u;
            acc = acc * 7u + bit;
        };
        $if (i < n) { out.write(i, acc); };
    });
    auto opt_kernel = Kernel1D([block_threads](BufferUInt out, UInt n, UInt iters,
                                               UInt ws, UInt param, UInt wstride) noexcept {
        (void)wstride;
        set_block_size(block_threads, 1u, 1u);
        auto i = linear_dispatch_id();
        auto lane = warp_lane_id();
        UInt acc = 0u;
        $for (r, 0u, iters) {
            Bool pred = ((lane + r + param) % 3u) != 0u;
            auto m = warp_active_bit_mask(pred);
            auto q = (lane + r + param) % ws;
            auto bit = cast<uint>(warp_ballot_bit_extract(m, q));
            acc = acc * 7u + bit;
        };
        $if (i < n) { out.write(i, acc); };
    });
    auto base_shader = ctx.compile("baseline", base_kernel);
    auto opt_shader = ctx.compile("optimized", opt_kernel);

    auto oracle = [](uint32_t n, uint32_t iters, uint32_t ws, uint32_t param,
                     uint32_t wstride, std::vector<uint32_t> &out) {
        build_warp_oracle(n, ws, wstride, out,
                          [=](uint32_t w, uint32_t bias, std::vector<uint32_t> &warp_out) {
                              (void)w;
                              (void)bias;
                              std::vector<uint32_t> acc(ws, 0u);
                              for (uint32_t r = 0u; r < iters; ++r) {
                                  uint32_t mask = 0u;
                                  for (uint32_t lane = 0u; lane < ws && lane < 32u; ++lane) {
                                      bool pred = ((lane + r + param) % 3u) != 0u;
                                      if (pred) { mask |= 1u << lane; }
                                  }
                                  for (uint32_t lane = 0u; lane < ws; ++lane) {
                                      auto q = (lane + r + param) % ws;
                                      uint32_t bit = (q < 32u && ((mask >> q) & 1u) != 0u) ? 1u : 0u;
                                      acc[lane] = acc[lane] * 7u + bit;
                                  }
                              }
                              warp_out = acc;
                          });
    };

    run_micro_u32_case(ctx, "t1_ballot_bit_extract", base_shader, opt_shader,
                       1u, warp_size, block_threads,
                       default_verify_shapes(block_threads, 0u),
                       MicroShape{kMicroTimedN, kMicroTimedIters, 0u, 0u},
                       oracle, base, optimized);
}

// ---------------------------------------------------------------------------
// t1_inverse_ballot
// ---------------------------------------------------------------------------
void case_inverse_ballot(CaseContext &ctx, ArmResult &base, ArmResult &optimized) {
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
        (void)wstride;
        set_block_size(block_threads, 1u, 1u);
        auto i = linear_dispatch_id();
        auto lane = warp_lane_id();
        UInt acc = 0u;
        $for (r, 0u, iters) {
            Bool pred = ((lane + r + param) % 3u) != 0u;
            auto m = warp_active_bit_mask(pred);
            auto word = ite(lane < 32u, m.x,
                            ite(lane < 64u, m.y,
                                ite(lane < 96u, m.z, m.w)));
            auto bit = (word >> (lane & 31u)) & 1u;
            acc = acc * 11u + bit;
        };
        $if (i < n) { out.write(i, acc); };
    });
    auto opt_kernel = Kernel1D([block_threads](BufferUInt out, UInt n, UInt iters,
                                               UInt ws, UInt param, UInt wstride) noexcept {
        (void)ws;
        (void)wstride;
        set_block_size(block_threads, 1u, 1u);
        auto i = linear_dispatch_id();
        auto lane = warp_lane_id();
        UInt acc = 0u;
        $for (r, 0u, iters) {
            Bool pred = ((lane + r + param) % 3u) != 0u;
            auto m = warp_active_bit_mask(pred);
            auto bit = cast<uint>(warp_inverse_ballot(m));
            acc = acc * 11u + bit;
        };
        $if (i < n) { out.write(i, acc); };
    });
    auto base_shader = ctx.compile("baseline", base_kernel);
    auto opt_shader = ctx.compile("optimized", opt_kernel);

    auto oracle = [](uint32_t n, uint32_t iters, uint32_t ws, uint32_t param,
                     uint32_t wstride, std::vector<uint32_t> &out) {
        build_warp_oracle(n, ws, wstride, out,
                          [=](uint32_t w, uint32_t bias, std::vector<uint32_t> &warp_out) {
                              (void)w;
                              (void)bias;
                              std::vector<uint32_t> acc(ws, 0u);
                              for (uint32_t r = 0u; r < iters; ++r) {
                                  for (uint32_t lane = 0u; lane < ws; ++lane) {
                                      bool pred = ((lane + r + param) % 3u) != 0u;
                                      acc[lane] = acc[lane] * 11u + (pred ? 1u : 0u);
                                  }
                              }
                              warp_out = acc;
                          });
    };

    run_micro_u32_case(ctx, "t1_inverse_ballot", base_shader, opt_shader,
                       1u, warp_size, block_threads,
                       default_verify_shapes(block_threads, 0u),
                       MicroShape{kMicroTimedN, kMicroTimedIters, 0u, 0u},
                       oracle, base, optimized);
}

// ---------------------------------------------------------------------------
// t1_lane_masks
// ---------------------------------------------------------------------------
void case_lane_masks(CaseContext &ctx, ArmResult &base, ArmResult &optimized) {
    SubgroupCapabilities caps{};
    auto warp_size = subgroup_warp_size(ctx.device, caps);
    if (warp_size == 0u) {
        mark_skipped(ctx, base, optimized, "subgroup capabilities unavailable");
        return;
    }
    auto block_threads = block_threads_for_warp(warp_size);

    auto base_kernel = Kernel1D([block_threads](BufferUInt out, UInt n, UInt iters,
                                                UInt ws, UInt param, UInt wstride) noexcept {
        (void)wstride;
        set_block_size(block_threads, 1u, 1u);
        auto i = linear_dispatch_id();
        auto lane = warp_lane_id();
        UInt acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
        $for (r, 0u, iters) {
            auto rel = (param + r) % 5u;
            auto build_eq_word = [&](uint32_t w) {
                const uint32_t lo = w * 32u;
                auto in_word = (lane >= lo) & (lane < lo + 32u);
                return ite(in_word, 1u << (lane - lo), 0u);
            };
            auto build_valid = [&](uint32_t w) {
                const uint32_t lo = w * 32u;
                auto remains = ws - lo;
                auto valid = ite(ws <= lo, 0u,
                                 ite(remains >= 32u, 32u, remains));
                return ite(valid == 0u, 0u,
                           ite(valid == 32u, 0xffffffffu, (1u << valid) - 1u));
            };
            auto build_lt_word = [&](uint32_t w) {
                const uint32_t lo = w * 32u;
                auto valid_count = ite(ws <= lo, 0u,
                                       ite(ws - lo >= 32u, 32u, ws - lo));
                auto local_count = ite(lane <= lo, 0u,
                                       ite(lane >= lo + 32u, 32u, lane - lo));
                auto cnt = ite(local_count >= valid_count, valid_count, local_count);
                return ite(cnt == 0u, 0u,
                           ite(cnt == 32u, 0xffffffffu, (1u << cnt) - 1u));
            };
            $if (rel == 0u) {
                auto m = make_uint4(build_eq_word(0u), build_eq_word(1u),
                                    build_eq_word(2u), build_eq_word(3u));
                acc0 = acc0 * 33u + m.x;
                acc1 = acc1 * 33u + m.y;
                acc2 = acc2 * 33u + m.z;
                acc3 = acc3 * 33u + m.w;
            } $elif (rel == 1u) {
                auto m = make_uint4(build_lt_word(0u), build_lt_word(1u),
                                    build_lt_word(2u), build_lt_word(3u));
                acc0 = acc0 * 33u + m.x;
                acc1 = acc1 * 33u + m.y;
                acc2 = acc2 * 33u + m.z;
                acc3 = acc3 * 33u + m.w;
            } $elif (rel == 2u) {
                auto m = make_uint4(build_lt_word(0u) | build_eq_word(0u),
                                    build_lt_word(1u) | build_eq_word(1u),
                                    build_lt_word(2u) | build_eq_word(2u),
                                    build_lt_word(3u) | build_eq_word(3u));
                acc0 = acc0 * 33u + m.x;
                acc1 = acc1 * 33u + m.y;
                acc2 = acc2 * 33u + m.z;
                acc3 = acc3 * 33u + m.w;
            } $elif (rel == 3u) {
                auto le = make_uint4(build_lt_word(0u) | build_eq_word(0u),
                                     build_lt_word(1u) | build_eq_word(1u),
                                     build_lt_word(2u) | build_eq_word(2u),
                                     build_lt_word(3u) | build_eq_word(3u));
                auto m = make_uint4((~le.x) & build_valid(0u),
                                    (~le.y) & build_valid(1u),
                                    (~le.z) & build_valid(2u),
                                    (~le.w) & build_valid(3u));
                acc0 = acc0 * 33u + m.x;
                acc1 = acc1 * 33u + m.y;
                acc2 = acc2 * 33u + m.z;
                acc3 = acc3 * 33u + m.w;
            } $else {
                auto lt = make_uint4(build_lt_word(0u), build_lt_word(1u),
                                     build_lt_word(2u), build_lt_word(3u));
                auto m = make_uint4((~lt.x) & build_valid(0u),
                                    (~lt.y) & build_valid(1u),
                                    (~lt.z) & build_valid(2u),
                                    (~lt.w) & build_valid(3u));
                acc0 = acc0 * 33u + m.x;
                acc1 = acc1 * 33u + m.y;
                acc2 = acc2 * 33u + m.z;
                acc3 = acc3 * 33u + m.w;
            };
        };
        $if (i < n) {
            auto slot = i * 4u;
            out.write(slot + 0u, acc0);
            out.write(slot + 1u, acc1);
            out.write(slot + 2u, acc2);
            out.write(slot + 3u, acc3);
        };
    });
    auto opt_kernel = Kernel1D([block_threads](BufferUInt out, UInt n, UInt iters,
                                               UInt ws, UInt param, UInt wstride) noexcept {
        (void)ws;
        (void)wstride;
        set_block_size(block_threads, 1u, 1u);
        auto i = linear_dispatch_id();
        UInt acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
        $for (r, 0u, iters) {
            auto rel = (param + r) % 5u;
            $if (rel == 0u) {
                auto m = warp_lane_mask_eq();
                acc0 = acc0 * 33u + m.x;
                acc1 = acc1 * 33u + m.y;
                acc2 = acc2 * 33u + m.z;
                acc3 = acc3 * 33u + m.w;
            } $elif (rel == 1u) {
                auto m = warp_lane_mask_lt();
                acc0 = acc0 * 33u + m.x;
                acc1 = acc1 * 33u + m.y;
                acc2 = acc2 * 33u + m.z;
                acc3 = acc3 * 33u + m.w;
            } $elif (rel == 2u) {
                auto m = warp_lane_mask_le();
                acc0 = acc0 * 33u + m.x;
                acc1 = acc1 * 33u + m.y;
                acc2 = acc2 * 33u + m.z;
                acc3 = acc3 * 33u + m.w;
            } $elif (rel == 3u) {
                auto m = warp_lane_mask_gt();
                acc0 = acc0 * 33u + m.x;
                acc1 = acc1 * 33u + m.y;
                acc2 = acc2 * 33u + m.z;
                acc3 = acc3 * 33u + m.w;
            } $else {
                auto m = warp_lane_mask_ge();
                acc0 = acc0 * 33u + m.x;
                acc1 = acc1 * 33u + m.y;
                acc2 = acc2 * 33u + m.z;
                acc3 = acc3 * 33u + m.w;
            };
        };
        $if (i < n) {
            auto slot = i * 4u;
            out.write(slot + 0u, acc0);
            out.write(slot + 1u, acc1);
            out.write(slot + 2u, acc2);
            out.write(slot + 3u, acc3);
        };
    });
    auto base_shader = ctx.compile("baseline", base_kernel);
    auto opt_shader = ctx.compile("optimized", opt_kernel);

    auto oracle = [](uint32_t n, uint32_t iters, uint32_t ws, uint32_t param,
                     uint32_t wstride, std::vector<uint32_t> &out) {
        build_warp_oracle_multi(n, 4u, ws, wstride, out,
                                [=](uint32_t w, uint32_t bias,
                                    std::vector<uint32_t> &warp_out) {
                                    (void)w;
                                    (void)bias;
                                    warp_out.assign(static_cast<size_t>(ws) * 4u, 0u);
                                    std::vector<uint32_t> acc(static_cast<size_t>(ws) * 4u, 0u);
                                    for (uint32_t r = 0u; r < iters; ++r) {
                                        auto rel = (param + r) % 5u;
                                        for (uint32_t lane = 0u; lane < ws; ++lane) {
                                            uint32_t words[4]{0u, 0u, 0u, 0u};
                                            for (uint32_t w = 0u; w < 4u; ++w) {
                                                uint32_t word = 0u;
                                                for (uint32_t b = 0u; b < 32u; ++b) {
                                                    auto j = w * 32u + b;
                                                    if (j >= ws) { break; }
                                                    bool set = false;
                                                    switch (rel) {
                                                        case 0u: set = (j == lane); break;
                                                        case 1u: set = (j < lane); break;
                                                        case 2u: set = (j <= lane); break;
                                                        case 3u: set = (j > lane); break;
                                                        default: set = (j >= lane); break;
                                                    }
                                                    if (set) { word |= 1u << b; }
                                                }
                                                words[w] = word;
                                                auto idx = static_cast<size_t>(lane) * 4u + w;
                                                acc[idx] = acc[idx] * 33u + word;
                                            }
                                        }
                                    }
                                    warp_out = acc;
                                });
    };

    std::vector<MicroShape> verify_shapes{
        MicroShape{block_threads * 4u, 5u, 0u, 1u},
        MicroShape{block_threads * 4u + 37u, 7u, 2u, 1u}};
    run_micro_u32_case(ctx, "t1_lane_masks", base_shader, opt_shader,
                       4u, warp_size, block_threads, verify_shapes,
                       MicroShape{262144u, 256u, 0u, 0u},
                       oracle, base, optimized);
}

// ---------------------------------------------------------------------------
// t1_sync_subgroup_vs_block
// ---------------------------------------------------------------------------
void case_sync_subgroup_vs_block(CaseContext &ctx, ArmResult &base, ArmResult &optimized) {
    SubgroupCapabilities caps{};
    auto warp_size = subgroup_warp_size(ctx.device, caps);
    if (warp_size == 0u) {
        mark_skipped(ctx, base, optimized, "subgroup capabilities unavailable");
        return;
    }
    auto block_threads = block_threads_for_warp(warp_size);

    auto base_kernel = Kernel1D([block_threads](BufferUInt out, UInt n, UInt iters,
                                                UInt ws, UInt param, UInt wstride) noexcept {
        (void)param;
        set_block_size(block_threads, 1u, 1u);
        auto i = linear_dispatch_id();
        auto lane = warp_lane_id();
        auto bias = (i / ws) * wstride;
        UInt acc = 0u;
        $for (r, 0u, iters) {
            auto v = micro_input(lane, r, bias);
            auto neighbor = warp_read_lane(v, (lane + 1u) & (ws - 1u));
            sync_block();
            acc = acc * 131u + neighbor;
        };
        $if (i < n) { out.write(i, acc); };
    });
    auto opt_kernel = Kernel1D([block_threads](BufferUInt out, UInt n, UInt iters,
                                               UInt ws, UInt param, UInt wstride) noexcept {
        (void)param;
        set_block_size(block_threads, 1u, 1u);
        auto i = linear_dispatch_id();
        auto lane = warp_lane_id();
        auto bias = (i / ws) * wstride;
        UInt acc = 0u;
        $for (r, 0u, iters) {
            auto v = micro_input(lane, r, bias);
            auto neighbor = warp_read_lane(v, (lane + 1u) & (ws - 1u));
            sync_subgroup();
            acc = acc * 131u + neighbor;
        };
        $if (i < n) { out.write(i, acc); };
    });
    auto base_shader = ctx.compile("baseline", base_kernel);
    auto opt_shader = ctx.compile("optimized", opt_kernel);

    auto oracle = [](uint32_t n, uint32_t iters, uint32_t ws, uint32_t param,
                     uint32_t wstride, std::vector<uint32_t> &out) {
        (void)param;
        build_warp_oracle(n, ws, wstride, out,
                          [=](uint32_t w, uint32_t bias, std::vector<uint32_t> &warp_out) {
                              (void)w;
                              std::vector<uint32_t> acc(ws, 0u), v(ws);
                              for (uint32_t r = 0u; r < iters; ++r) {
                                  for (uint32_t lane = 0u; lane < ws; ++lane) {
                                      v[lane] = micro_input(lane, r, bias);
                                  }
                                  for (uint32_t lane = 0u; lane < ws; ++lane) {
                                      auto neighbor = v[(lane + 1u) & (ws - 1u)];
                                      acc[lane] = acc[lane] * 131u + neighbor;
                                  }
                              }
                              warp_out = acc;
                          });
    };

    run_micro_u32_case(ctx, "t1_sync_subgroup_vs_block", base_shader, opt_shader,
                       1u, warp_size, block_threads,
                       default_verify_shapes(block_threads, 0u),
                       MicroShape{kMicroTimedN, kMicroTimedIters, 0u, 0u},
                       oracle, base, optimized);
}

void register_cases() {
    register_case(BenchCase{
        .name = "t1_warp_broadcast_shared",
        .description = "Per-warp broadcast across a block: shared scratch + sync_block staging vs warp_broadcast(v, 0u); also exercises subgroup_id()/subgroup_count()",
        .source_ref = "include/luisa/ast/op.h WARP_BROADCAST + subgroup helpers",
        .expectation = Expectation::Any,
        .run = case_warp_broadcast_shared});
    register_case(BenchCase{
        .name = "t1_warp_broadcast_vs_readlane",
        .description = "Subgroup-uniform runtime lane broadcast: warp_read_lane(v, uniform_lane) vs warp_broadcast(v, uniform_lane)",
        .source_ref = "include/luisa/ast/op.h WARP_BROADCAST",
        .expectation = Expectation::Any,
        .run = case_warp_broadcast_vs_readlane});
    register_case(BenchCase{
        .name = "t1_shuffle_xor_reduction",
        .description = "Compute-looped butterfly reduction: warp_read_lane(v, lane ^ d) vs warp_shuffle_xor(v, d)",
        .source_ref = "include/luisa/ast/op.h WARP_SHUFFLE_XOR",
        .expectation = Expectation::Any,
        .run = case_shuffle_xor_reduction});
    register_case(BenchCase{
        .name = "t1_shuffle_up_scan",
        .description = "Compute-looped Hillis-Steele warp scan: warp_read_lane with clamped index vs warp_shuffle_up(v, d)",
        .source_ref = "include/luisa/ast/op.h WARP_SHUFFLE_UP",
        .expectation = Expectation::Any,
        .run = case_shuffle_up_scan});
    register_case(BenchCase{
        .name = "t1_shuffle_down_reduction",
        .description = "Compute-looped shuffle-down reduction: warp_read_lane with clamped index vs warp_shuffle_down(v, d)",
        .source_ref = "include/luisa/ast/op.h WARP_SHUFFLE_DOWN",
        .expectation = Expectation::Any,
        .run = case_shuffle_down_reduction});
    register_case(BenchCase{
        .name = "t1_prefix_count_bits_incl",
        .description = "Inclusive predicate prefix count: warp_prefix_count_bits(pred) + cast(pred) (exclusive + add) vs warp_prefix_count_bits_inclusive(pred)",
        .source_ref = "include/luisa/ast/op.h WARP_PREFIX_COUNT_BITS_INCLUSIVE",
        .expectation = Expectation::Any,
        .run = case_prefix_count_bits_incl});
    register_case(BenchCase{
        .name = "t1_prefix_sum_incl",
        .description = "Inclusive prefix sum: warp_prefix_sum(v) + v (exclusive + add) vs warp_prefix_sum_inclusive(v)",
        .source_ref = "include/luisa/ast/op.h WARP_PREFIX_SUM_INCLUSIVE",
        .expectation = Expectation::Any,
        .run = case_prefix_sum_incl});
    register_case(BenchCase{
        .name = "t1_prefix_product_incl",
        .description = "Inclusive prefix product (small 1..4 factors, exact uint wrap): warp_prefix_product(v) * v vs warp_prefix_product_inclusive(v)",
        .source_ref = "include/luisa/ast/op.h WARP_PREFIX_PRODUCT_INCLUSIVE",
        .expectation = Expectation::Any,
        .run = case_prefix_product_incl});
    register_case(BenchCase{
        .name = "t1_last_active_lane",
        .description = "Divergent runtime cutoff (lane <= cutoff): manual ballot + clz highest-set-bit vs warp_last_active_lane()",
        .source_ref = "include/luisa/ast/op.h WARP_LAST_ACTIVE_LANE",
        .expectation = Expectation::Any,
        .run = case_last_active_lane});
    register_case(BenchCase{
        .name = "t1_ballot_find_msb",
        .description = "128-bit ballot highest set bit: manual uint4 word select + 31 - clz(word) vs warp_ballot_find_msb(mask)",
        .source_ref = "include/luisa/ast/op.h WARP_BALLOT_FIND_MSB",
        .expectation = Expectation::Any,
        .run = case_ballot_find_msb});
    register_case(BenchCase{
        .name = "t1_ballot_bit_extract",
        .description = "128-bit ballot bit extraction at per-lane runtime source index: manual uint4 word select + shift vs warp_ballot_bit_extract(mask, q)",
        .source_ref = "include/luisa/ast/op.h WARP_BALLOT_BIT_EXTRACT",
        .expectation = Expectation::Any,
        .run = case_ballot_bit_extract});
    register_case(BenchCase{
        .name = "t1_inverse_ballot",
        .description = "Own-lane ballot bit read: manual uint4 word select + shift vs warp_inverse_ballot(mask)",
        .source_ref = "include/luisa/ast/op.h WARP_INVERSE_BALLOT",
        .expectation = Expectation::Any,
        .run = case_inverse_ballot});
    register_case(BenchCase{
        .name = "t1_lane_masks",
        .description = "Subgroup lane-index masks (eq/lt/le/gt/ge sweeping relation each iteration): manual word bit construction vs warp_lane_mask_{eq,lt,le,gt,ge}()",
        .source_ref = "include/luisa/dsl/builtin.h warp_lane_mask_* companion helpers",
        .expectation = Expectation::Any,
        .run = case_lane_masks});
    register_case(BenchCase{
        .name = "t1_sync_subgroup_vs_block",
        .description = "Warp-local register algorithm with a uniform loop barrier: sync_block() vs sync_subgroup() (no shared-memory dependency; DXIL no-op documented)",
        .source_ref = "include/luisa/ast/op.h SYNCHRONIZE_SUBGROUP",
        .expectation = Expectation::Any,
        .run = case_sync_subgroup_vs_block});
}

} // namespace luisa::test::subgroup_expect::tier1

namespace luisa::test::subgroup_expect {

void register_tier1_cases() {
    tier1::register_cases();
}

} // namespace luisa::test::subgroup_expect
