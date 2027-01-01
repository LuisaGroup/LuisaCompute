// Subgroup / warp Tier 2 paired A/B benchmark cases.
//
// All helpers live in `luisa::test::subgroup_expect::tier2` (unique namespace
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
#include <string_view>
#include <vector>

namespace luisa::test::subgroup_expect::tier2 {

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::test::ab;
using namespace luisa::test::subgroup_expect::util;

// ---------------------------------------------------------------------------
// warp_match_any (low / high cardinality)
// ---------------------------------------------------------------------------

template<bool HighCard>
[[nodiscard]] auto match_any_base_kernel(uint32_t block_threads) {
    return Kernel1D([block_threads](BufferUInt out, UInt n, UInt iters,
                                    UInt ws, UInt param, UInt wstride) noexcept {
        (void)param;
        (void)ws;
        set_block_size(block_threads, 1u, 1u);
        auto i = linear_dispatch_id();
        auto lane = warp_lane_id();
        auto bias = (i / ws) * wstride;
        UInt acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
        $for (r, 0u, iters) {
            auto key = [&]() {
                if constexpr (HighCard) {
                    return micro_input(lane, r, bias) & 15u;
                } else {
                    return (lane + r) & 3u;
                }
            }();
            auto remaining = warp_active_bit_mask(def(true));
            UInt z = 0u;
            UInt4 result = make_uint4(z, z, z, z);
            $while (((remaining.x | remaining.y) | (remaining.z | remaining.w)) != 0u) {
                auto rmask = remaining;
                auto word = ite(rmask.x != 0u, rmask.x,
                                ite(rmask.y != 0u, rmask.y,
                                    ite(rmask.z != 0u, rmask.z, rmask.w)));
                auto word_base = ite(rmask.x != 0u, 0u,
                                     ite(rmask.y != 0u, 32u,
                                         ite(rmask.z != 0u, 64u, 96u)));
                auto first = word_base + ctz(word);
                auto cur_key = warp_read_lane(key, first);
                auto pm = warp_active_bit_mask(key == cur_key);
                auto part = make_uint4(pm.x & rmask.x, pm.y & rmask.y,
                                       pm.z & rmask.z, pm.w & rmask.w);
                $if (key == cur_key) {
                    result = make_uint4(part.x, part.y, part.z, part.w);
                };
                remaining = make_uint4(rmask.x & ~part.x, rmask.y & ~part.y,
                                       rmask.z & ~part.z, rmask.w & ~part.w);
            };
            acc0 = acc0 * 33u + result.x;
            acc1 = acc1 * 33u + result.y;
            acc2 = acc2 * 33u + result.z;
            acc3 = acc3 * 33u + result.w;
        };
        $if (i < n) {
            auto slot = i * 4u;
            out.write(slot + 0u, acc0);
            out.write(slot + 1u, acc1);
            out.write(slot + 2u, acc2);
            out.write(slot + 3u, acc3);
        };
    });
}

template<bool HighCard>
[[nodiscard]] auto match_any_opt_kernel(uint32_t block_threads) {
    return Kernel1D([block_threads](BufferUInt out, UInt n, UInt iters,
                                    UInt ws, UInt param, UInt wstride) noexcept {
        (void)param;
        set_block_size(block_threads, 1u, 1u);
        auto i = linear_dispatch_id();
        auto lane = warp_lane_id();
        auto bias = (i / ws) * wstride;
        UInt acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
        $for (r, 0u, iters) {
            auto key = [&]() {
                if constexpr (HighCard) {
                    return micro_input(lane, r, bias) & 15u;
                } else {
                    return (lane + r) & 3u;
                }
            }();
            auto m = warp_match_any(key);
            acc0 = acc0 * 33u + m.x;
            acc1 = acc1 * 33u + m.y;
            acc2 = acc2 * 33u + m.z;
            acc3 = acc3 * 33u + m.w;
        };
        $if (i < n) {
            auto slot = i * 4u;
            out.write(slot + 0u, acc0);
            out.write(slot + 1u, acc1);
            out.write(slot + 2u, acc2);
            out.write(slot + 3u, acc3);
        };
    });
}

template<bool HighCard>
void case_match_any(CaseContext &ctx, ArmResult &base, ArmResult &optimized,
                    std::string_view label) {
    SubgroupCapabilities caps{};
    auto warp_size = subgroup_warp_size(ctx.device, caps);
    auto backend = backend_name(ctx.device);
    if (warp_size == 0u) {
        mark_skipped(ctx, base, optimized, "subgroup capabilities unavailable");
        return;
    }
    if (!has_feature(caps, SubgroupFeatureFlags::Partitioned)) {
        mark_skipped(ctx, base, optimized,
                     "SubgroupFeatureFlags::Partitioned not reported");
        return;
    }
    auto block_threads = block_threads_for_warp(warp_size);
    auto base_shader = ctx.compile("baseline", match_any_base_kernel<HighCard>(block_threads));
    auto opt_shader = ctx.compile("optimized", match_any_opt_kernel<HighCard>(block_threads));

    auto oracle = [](uint32_t n, uint32_t iters, uint32_t ws, uint32_t param,
                     uint32_t wstride, std::vector<uint32_t> &out) {
        (void)param;
        build_warp_oracle_multi(n, 4u, ws, wstride, out,
                                [=](uint32_t w, uint32_t bias,
                                    std::vector<uint32_t> &warp_out) {
                                    (void)w;
                                    warp_out.assign(static_cast<size_t>(ws) * 4u, 0u);
                                    std::vector<uint32_t> acc(static_cast<size_t>(ws) * 4u, 0u);
                                    std::vector<uint32_t> key(ws);
                                    for (uint32_t r = 0u; r < iters; ++r) {
                                        for (uint32_t lane = 0u; lane < ws; ++lane) {
                                            if constexpr (HighCard) {
                                                key[lane] = micro_input(lane, r, bias) & 15u;
                                            } else {
                                                key[lane] = (lane + r) & 3u;
                                            }
                                        }
                                        for (uint32_t lane = 0u; lane < ws; ++lane) {
                                            uint32_t words[4]{0u, 0u, 0u, 0u};
                                            for (uint32_t j = 0u; j < ws; ++j) {
                                                if (key[j] == key[lane]) {
                                                    words[j >> 5u] |= 1u << (j & 31u);
                                                }
                                            }
                                            for (uint32_t f = 0u; f < 4u; ++f) {
                                                auto idx = static_cast<size_t>(lane) * 4u + f;
                                                acc[idx] = acc[idx] * 33u + words[f];
                                            }
                                        }
                                    }
                                    warp_out = acc;
                                });
    };

    std::vector<MicroShape> verify_shapes{
        MicroShape{block_threads * 4u, 3u, 0u, 1u},
        MicroShape{block_threads * 4u + 37u, 4u, 0u, 1u}};
    run_micro_u32_case(ctx, label, base_shader, opt_shader,
                       4u, warp_size, block_threads, verify_shapes,
                       MicroShape{65536u, 32u, 0u, 0u},
                       oracle, base, optimized);
}

// ---------------------------------------------------------------------------
// multi_prefix (6 ops)
// ---------------------------------------------------------------------------

enum class MultiPrefixOp {
    Sum,
    Product,
    BitAnd,
    BitOr,
    BitXor,
    CountBits,
};

template<MultiPrefixOp Op>
[[nodiscard]] auto multi_prefix_base_kernel(uint32_t block_threads) {
    return Kernel1D([block_threads](BufferUInt out, UInt n, UInt iters,
                                    UInt ws, UInt param, UInt wstride) noexcept {
        set_block_size(block_threads, 1u, 1u);
        auto i = linear_dispatch_id();
        auto lane = warp_lane_id();
        auto bias = (i / ws) * wstride;
        UInt acc = 0u;
        $for (r, 0u, iters) {
            auto key = (lane + r + bias) & 3u;
            auto mask = warp_match_any(key);
            if constexpr (Op == MultiPrefixOp::CountBits) {
                Bool pred = ((lane + r + param) % 3u) == 1u;
                auto bm = warp_active_bit_mask(pred);
                auto lt = warp_lane_mask_lt();
                auto c0 = bm.x & mask.x & lt.x;
                auto c1 = bm.y & mask.y & lt.y;
                auto c2 = bm.z & mask.z & lt.z;
                auto c3 = bm.w & mask.w & lt.w;
                auto count = popcount(c0) + popcount(c1) + popcount(c2) + popcount(c3);
                acc = acc * 131u + count;
            } else {
                UInt v = micro_input(lane, r, bias);
                if constexpr (Op == MultiPrefixOp::Product) {
                    v = (v & 3u) + 1u;
                } else if constexpr (Op == MultiPrefixOp::Sum) {
                    v = v & 0xffu;
                }
                UInt excl = 0u;
                if constexpr (Op == MultiPrefixOp::Product) { excl = 1u; }
                if constexpr (Op == MultiPrefixOp::BitAnd) { excl = 0xffffffffu; }
                $for (j, 0u, ws) {
                    auto vj = warp_read_lane(v, j);
                    auto word = ite(j < 32u, mask.x,
                                    ite(j < 64u, mask.y,
                                        ite(j < 96u, mask.z, mask.w)));
                    Bool in_part = ((word >> (j & 31u)) & 1u) != 0u;
                    Bool use = (j < lane) & in_part;
                    UInt combined = excl;
                    if constexpr (Op == MultiPrefixOp::Sum) {
                        combined = excl + vj;
                    } else if constexpr (Op == MultiPrefixOp::Product) {
                        combined = excl * vj;
                    } else if constexpr (Op == MultiPrefixOp::BitAnd) {
                        combined = excl & vj;
                    } else if constexpr (Op == MultiPrefixOp::BitOr) {
                        combined = excl | vj;
                    } else {
                        combined = excl ^ vj;
                    }
                    excl = ite(use, combined, excl);
                };
                acc = acc * 131u + excl;
            }
        };
        $if (i < n) { out.write(i, acc); };
    });
}

template<MultiPrefixOp Op>
[[nodiscard]] auto multi_prefix_opt_kernel(uint32_t block_threads) {
    return Kernel1D([block_threads](BufferUInt out, UInt n, UInt iters,
                                    UInt ws, UInt param, UInt wstride) noexcept {
        set_block_size(block_threads, 1u, 1u);
        auto i = linear_dispatch_id();
        auto lane = warp_lane_id();
        auto bias = (i / ws) * wstride;
        UInt acc = 0u;
        $for (r, 0u, iters) {
            auto key = (lane + r + bias) & 3u;
            auto mask = warp_match_any(key);
            if constexpr (Op == MultiPrefixOp::CountBits) {
                Bool pred = ((lane + r + param) % 3u) == 1u;
                auto count = warp_multi_prefix_count_bits(pred, mask);
                acc = acc * 131u + count;
            } else {
                auto v = micro_input(lane, r, bias);
                UInt res = 0u;
                if constexpr (Op == MultiPrefixOp::Sum) {
                    auto vs = v & 0xffu;
                    res = warp_multi_prefix_sum(vs, mask);
                } else if constexpr (Op == MultiPrefixOp::Product) {
                    auto vp = (v & 3u) + 1u;
                    res = warp_multi_prefix_product(vp, mask);
                } else if constexpr (Op == MultiPrefixOp::BitAnd) {
                    res = warp_multi_prefix_bit_and(v, mask);
                } else if constexpr (Op == MultiPrefixOp::BitOr) {
                    res = warp_multi_prefix_bit_or(v, mask);
                } else {
                    res = warp_multi_prefix_bit_xor(v, mask);
                }
                acc = acc * 131u + res;
            }
        };
        $if (i < n) { out.write(i, acc); };
    });
}

template<MultiPrefixOp Op>
void case_multi_prefix(CaseContext &ctx, ArmResult &base, ArmResult &optimized,
                       std::string_view label) {
    SubgroupCapabilities caps{};
    auto warp_size = subgroup_warp_size(ctx.device, caps);
    auto backend = backend_name(ctx.device);
    if (warp_size == 0u) {
        mark_skipped(ctx, base, optimized, "subgroup capabilities unavailable");
        return;
    }
    if (!supports_multi_prefix(caps, backend)) {
        mark_skipped(ctx, base, optimized,
                     "SubgroupFeatureFlags::MultiPrefix not reported");
        return;
    }
    auto block_threads = block_threads_for_warp(warp_size);
    auto base_shader = ctx.compile("baseline", multi_prefix_base_kernel<Op>(block_threads));
    auto opt_shader = ctx.compile("optimized", multi_prefix_opt_kernel<Op>(block_threads));

    auto oracle = [](uint32_t n, uint32_t iters, uint32_t ws, uint32_t param,
                     uint32_t wstride, std::vector<uint32_t> &out) {
        build_warp_oracle(n, ws, wstride, out,
                          [=](uint32_t w, uint32_t bias, std::vector<uint32_t> &warp_out) {
                              (void)w;
                              std::vector<uint32_t> acc(ws, 0u);
                              std::vector<uint32_t> key(ws), v(ws), pred(ws);
                              for (uint32_t r = 0u; r < iters; ++r) {
                                  for (uint32_t lane = 0u; lane < ws; ++lane) {
                                      key[lane] = (lane + r + bias) & 3u;
                                      v[lane] = micro_input(lane, r, bias);
                                      if constexpr (Op == MultiPrefixOp::Product) {
                                          v[lane] = (v[lane] & 3u) + 1u;
                                      } else if constexpr (Op == MultiPrefixOp::Sum) {
                                          v[lane] = v[lane] & 0xffu;
                                      }
                                      pred[lane] = (((lane + r + param) % 3u) == 1u) ? 1u : 0u;
                                  }
                                  for (uint32_t lane = 0u; lane < ws; ++lane) {
                                      uint32_t acc_op = 0u;
                                      if constexpr (Op == MultiPrefixOp::Product || Op == MultiPrefixOp::CountBits) {
                                          acc_op = (Op == MultiPrefixOp::Product) ? 1u : 0u;
                                      } else if constexpr (Op == MultiPrefixOp::BitAnd) {
                                          acc_op = 0xffffffffu;
                                      }
                                      for (uint32_t j = 0u; j < lane; ++j) {
                                          if (key[j] != key[lane]) { continue; }
                                          if constexpr (Op == MultiPrefixOp::Sum) {
                                              acc_op += v[j];
                                          } else if constexpr (Op == MultiPrefixOp::Product) {
                                              acc_op *= v[j];
                                          } else if constexpr (Op == MultiPrefixOp::BitAnd) {
                                              acc_op &= v[j];
                                          } else if constexpr (Op == MultiPrefixOp::BitOr) {
                                              acc_op |= v[j];
                                          } else if constexpr (Op == MultiPrefixOp::BitXor) {
                                              acc_op ^= v[j];
                                          } else {
                                              acc_op += pred[j];
                                          }
                                      }
                                      acc[lane] = acc[lane] * 131u + acc_op;
                                  }
                              }
                              warp_out = acc;
                          });
    };

    run_micro_u32_case(ctx, label, base_shader, opt_shader,
                       1u, warp_size, block_threads,
                       default_verify_shapes(block_threads, 0u),
                       MicroShape{262144u, 32u, 0u, 0u},
                       oracle, base, optimized);
}

// ---------------------------------------------------------------------------
// clustered reductions (7 ops)
// ---------------------------------------------------------------------------

enum class ClusteredOp {
    Sum,
    Product,
    Min,
    Max,
    BitAnd,
    BitOr,
    BitXor,
};

template<ClusteredOp Op>
[[nodiscard]] uint32_t host_combine_clustered(uint32_t a, uint32_t b) noexcept {
    if constexpr (Op == ClusteredOp::Sum) {
        return a + b;
    } else if constexpr (Op == ClusteredOp::Product) {
        return a * b;
    } else if constexpr (Op == ClusteredOp::Min) {
        return std::min(a, b);
    } else if constexpr (Op == ClusteredOp::Max) {
        return std::max(a, b);
    } else if constexpr (Op == ClusteredOp::BitAnd) {
        return a & b;
    } else if constexpr (Op == ClusteredOp::BitOr) {
        return a | b;
    } else {
        return a ^ b;
    }
}

template<ClusteredOp Op>
[[nodiscard]] auto clustered_base_kernel(uint32_t block_threads) {
    return Kernel1D([block_threads](BufferUInt out, UInt n, UInt iters,
                                    UInt ws, UInt param, UInt wstride) noexcept {
        (void)param;
        set_block_size(block_threads, 1u, 1u);
        auto i = linear_dispatch_id();
        auto lane = warp_lane_id();
        auto bias = (i / ws) * wstride;
        UInt acc = 0u;
        $for (r, 0u, iters) {
            UInt v = micro_input(lane, r, bias);
            for (uint32_t d = 1u; d < 8u; d <<= 1u) {
                auto other = warp_read_lane(v, lane ^ d);
                if constexpr (Op == ClusteredOp::Sum) {
                    v = v + other;
                } else if constexpr (Op == ClusteredOp::Product) {
                    v = v * other;
                } else if constexpr (Op == ClusteredOp::Min) {
                    v = min(v, other);
                } else if constexpr (Op == ClusteredOp::Max) {
                    v = max(v, other);
                } else if constexpr (Op == ClusteredOp::BitAnd) {
                    v = v & other;
                } else if constexpr (Op == ClusteredOp::BitOr) {
                    v = v | other;
                } else {
                    v = v ^ other;
                }
            }
            acc = acc * 131u + v;
        };
        $if (i < n) { out.write(i, acc); };
    });
}

template<ClusteredOp Op>
[[nodiscard]] auto clustered_opt_kernel(uint32_t block_threads) {
    return Kernel1D([block_threads](BufferUInt out, UInt n, UInt iters,
                                    UInt ws, UInt param, UInt wstride) noexcept {
        (void)param;
        set_block_size(block_threads, 1u, 1u);
        auto i = linear_dispatch_id();
        auto lane = warp_lane_id();
        auto bias = (i / ws) * wstride;
        UInt acc = 0u;
        $for (r, 0u, iters) {
            auto v = micro_input(lane, r, bias);
            UInt res = 0u;
            if constexpr (Op == ClusteredOp::Sum) {
                res = warp_clustered_sum(v, 8u);
            } else if constexpr (Op == ClusteredOp::Product) {
                res = warp_clustered_product(v, 8u);
            } else if constexpr (Op == ClusteredOp::Min) {
                res = warp_clustered_min(v, 8u);
            } else if constexpr (Op == ClusteredOp::Max) {
                res = warp_clustered_max(v, 8u);
            } else if constexpr (Op == ClusteredOp::BitAnd) {
                res = warp_clustered_bit_and(v, 8u);
            } else if constexpr (Op == ClusteredOp::BitOr) {
                res = warp_clustered_bit_or(v, 8u);
            } else {
                res = warp_clustered_bit_xor(v, 8u);
            }
            acc = acc * 131u + res;
        };
        $if (i < n) { out.write(i, acc); };
    });
}

template<ClusteredOp Op>
void case_clustered(CaseContext &ctx, ArmResult &base, ArmResult &optimized,
                    std::string_view label) {
    SubgroupCapabilities caps{};
    auto warp_size = subgroup_warp_size(ctx.device, caps);
    if (warp_size == 0u) {
        mark_skipped(ctx, base, optimized, "subgroup capabilities unavailable");
        return;
    }
    if (!has_feature(caps, SubgroupFeatureFlags::Clustered)) {
        mark_skipped(ctx, base, optimized,
                     "SubgroupFeatureFlags::Clustered not reported");
        return;
    }
    if (warp_size < 8u) {
        mark_skipped(ctx, base, optimized, "warp size below 8-lane cluster size");
        return;
    }
    auto block_threads = block_threads_for_warp(warp_size);
    auto base_shader = ctx.compile("baseline", clustered_base_kernel<Op>(block_threads));
    auto opt_shader = ctx.compile("optimized", clustered_opt_kernel<Op>(block_threads));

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
                                  for (uint32_t d = 1u; d < 8u; d <<= 1u) {
                                      for (uint32_t lane = 0u; lane < ws; ++lane) {
                                          next[lane] = host_combine_clustered<Op>(
                                              v[lane], v[lane ^ d]);
                                      }
                                      v.swap(next);
                                  }
                                  for (uint32_t lane = 0u; lane < ws; ++lane) {
                                      acc[lane] = acc[lane] * 131u + v[lane];
                                  }
                              }
                              warp_out = acc;
                          });
    };

    run_micro_u32_case(ctx, label, base_shader, opt_shader,
                       1u, warp_size, block_threads,
                       default_verify_shapes(block_threads, 0u),
                       MicroShape{kMicroTimedN, kMicroTimedIters, 0u, 0u},
                       oracle, base, optimized);
}

// ---------------------------------------------------------------------------
// t2_clustered_vs_shared_tile
// ---------------------------------------------------------------------------
void case_clustered_vs_shared_tile(CaseContext &ctx, ArmResult &base, ArmResult &optimized) {
    SubgroupCapabilities caps{};
    auto warp_size = subgroup_warp_size(ctx.device, caps);
    if (warp_size == 0u) {
        mark_skipped(ctx, base, optimized, "subgroup capabilities unavailable");
        return;
    }
    if (!has_feature(caps, SubgroupFeatureFlags::Clustered)) {
        mark_skipped(ctx, base, optimized,
                     "SubgroupFeatureFlags::Clustered not reported");
        return;
    }
    if (warp_size < 8u) {
        mark_skipped(ctx, base, optimized, "warp size below 8-lane cluster size");
        return;
    }
    auto block_threads = block_threads_for_warp(warp_size);

    auto base_kernel = Kernel1D([block_threads](BufferUInt out, UInt n, UInt iters,
                                                UInt ws, UInt param, UInt wstride) noexcept {
        (void)param;
        set_block_size(block_threads, 1u, 1u);
        Shared<uint> tile{block_threads};
        auto i = linear_dispatch_id();
        auto tid = thread_x();
        auto lane = warp_lane_id();
        auto bias = (i / ws) * wstride;
        auto cluster_thread_base = tid - lane + (lane & ~7u);
        UInt acc = 0u;
        $for (r, 0u, iters) {
            auto v = micro_input(lane, r, bias);
            tile[tid] = v;
            sync_block();
            UInt sum = 0u;
            for (uint32_t k = 0u; k < 8u; ++k) {
                sum = sum + tile[cluster_thread_base + k];
            }
            sync_block();
            acc = acc * 131u + sum;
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
            auto sum = warp_clustered_sum(v, 8u);
            acc = acc * 131u + sum;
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
                                      auto base_lane = lane & ~7u;
                                      uint32_t sum = 0u;
                                      for (uint32_t k = 0u; k < 8u; ++k) {
                                          sum += v[base_lane + k];
                                      }
                                      acc[lane] = acc[lane] * 131u + sum;
                                  }
                              }
                              warp_out = acc;
                          });
    };

    std::vector<MicroShape> verify_shapes{
        MicroShape{block_threads * 4u, 4u, 0u, 1u},
        MicroShape{block_threads * 4u + 37u, 5u, 0u, 1u}};
    run_micro_u32_case(ctx, "t2_clustered_vs_shared_tile", base_shader, opt_shader,
                       1u, warp_size, block_threads, verify_shapes,
                       MicroShape{131072u, 32u, 0u, 0u},
                       oracle, base, optimized);
}

// ---------------------------------------------------------------------------
// Quad operations
// ---------------------------------------------------------------------------

void case_quad_read_lane_at(CaseContext &ctx, ArmResult &base, ArmResult &optimized) {
    SubgroupCapabilities caps{};
    auto warp_size = subgroup_warp_size(ctx.device, caps);
    if (warp_size == 0u) {
        mark_skipped(ctx, base, optimized, "subgroup capabilities unavailable");
        return;
    }
    if (!has_feature(caps, SubgroupFeatureFlags::Quad) || warp_size < 4u ||
        (warp_size % 4u) != 0u) {
        mark_skipped(ctx, base, optimized,
                     "SubgroupFeatureFlags::Quad unavailable or warp not multiple of 4");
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
            auto v = micro_input(lane, r, bias);
            auto q = (param + r) & 3u;
            auto src = (lane & ~3u) | q;
            auto other = warp_read_lane(v, src);
            acc = acc * 131u + other;
        };
        $if (i < n) { out.write(i, acc); };
    });
    auto opt_kernel = Kernel1D([block_threads](BufferUInt out, UInt n, UInt iters,
                                               UInt ws, UInt param, UInt wstride) noexcept {
        set_block_size(block_threads, 1u, 1u);
        auto i = linear_dispatch_id();
        auto lane = warp_lane_id();
        auto bias = (i / ws) * wstride;
        UInt acc = 0u;
        $for (r, 0u, iters) {
            auto v = micro_input(lane, r, bias);
            auto q = (param + r) & 3u;
            auto other = quad_read_lane_at(v, q);
            acc = acc * 131u + other;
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
                              std::vector<uint32_t> acc(ws, 0u), v(ws);
                              for (uint32_t r = 0u; r < iters; ++r) {
                                  for (uint32_t lane = 0u; lane < ws; ++lane) {
                                      v[lane] = micro_input(lane, r, bias);
                                  }
                                  auto q = (param + r) & 3u;
                                  for (uint32_t lane = 0u; lane < ws; ++lane) {
                                      auto src = (lane & ~3u) | q;
                                      acc[lane] = acc[lane] * 131u + v[src];
                                  }
                              }
                              warp_out = acc;
                          });
    };

    run_micro_u32_case(ctx, "t2_quad_read_lane_at", base_shader, opt_shader,
                       1u, warp_size, block_threads,
                       default_verify_shapes(block_threads, 1u),
                       MicroShape{kMicroTimedN, kMicroTimedIters, 1u, 0u},
                       oracle, base, optimized);
}

enum class QuadSwapKind { X, Y, Diagonal };

template<QuadSwapKind Kind>
[[nodiscard]] auto quad_swap_base_kernel(uint32_t block_threads) {
    return Kernel1D([block_threads](BufferUInt out, UInt n, UInt iters,
                                    UInt ws, UInt param, UInt wstride) noexcept {
        (void)param;
        set_block_size(block_threads, 1u, 1u);
        auto i = linear_dispatch_id();
        auto lane = warp_lane_id();
        auto bias = (i / ws) * wstride;
        UInt acc = 0u;
        $for (r, 0u, iters) {
            auto v = micro_input(lane, r, bias);
            constexpr uint32_t mask = (Kind == QuadSwapKind::X) ? 1u :
                                      (Kind == QuadSwapKind::Y) ? 2u : 3u;
            auto other = warp_read_lane(v, lane ^ mask);
            acc = acc * 131u + other;
        };
        $if (i < n) { out.write(i, acc); };
    });
}

template<QuadSwapKind Kind>
[[nodiscard]] auto quad_swap_opt_kernel(uint32_t block_threads) {
    return Kernel1D([block_threads](BufferUInt out, UInt n, UInt iters,
                                    UInt ws, UInt param, UInt wstride) noexcept {
        (void)param;
        set_block_size(block_threads, 1u, 1u);
        auto i = linear_dispatch_id();
        auto lane = warp_lane_id();
        auto bias = (i / ws) * wstride;
        UInt acc = 0u;
        $for (r, 0u, iters) {
            auto v = micro_input(lane, r, bias);
            UInt other = 0u;
            if constexpr (Kind == QuadSwapKind::X) {
                other = quad_swap_x(v);
            } else if constexpr (Kind == QuadSwapKind::Y) {
                other = quad_swap_y(v);
            } else {
                other = quad_swap_diagonal(v);
            }
            acc = acc * 131u + other;
        };
        $if (i < n) { out.write(i, acc); };
    });
}

template<QuadSwapKind Kind>
void case_quad_swap(CaseContext &ctx, ArmResult &base, ArmResult &optimized,
                    std::string_view label) {
    SubgroupCapabilities caps{};
    auto warp_size = subgroup_warp_size(ctx.device, caps);
    if (warp_size == 0u) {
        mark_skipped(ctx, base, optimized, "subgroup capabilities unavailable");
        return;
    }
    if (!has_feature(caps, SubgroupFeatureFlags::Quad) || warp_size < 4u ||
        (warp_size % 4u) != 0u) {
        mark_skipped(ctx, base, optimized,
                     "SubgroupFeatureFlags::Quad unavailable or warp not multiple of 4");
        return;
    }
    auto block_threads = block_threads_for_warp(warp_size);
    auto base_shader = ctx.compile("baseline", quad_swap_base_kernel<Kind>(block_threads));
    auto opt_shader = ctx.compile("optimized", quad_swap_opt_kernel<Kind>(block_threads));

    auto oracle = [](uint32_t n, uint32_t iters, uint32_t ws, uint32_t param,
                     uint32_t wstride, std::vector<uint32_t> &out) {
        (void)param;
        constexpr uint32_t mask = (Kind == QuadSwapKind::X) ? 1u :
                                  (Kind == QuadSwapKind::Y) ? 2u : 3u;
        build_warp_oracle(n, ws, wstride, out,
                          [=](uint32_t w, uint32_t bias, std::vector<uint32_t> &warp_out) {
                              (void)w;
                              std::vector<uint32_t> acc(ws, 0u), v(ws);
                              for (uint32_t r = 0u; r < iters; ++r) {
                                  for (uint32_t lane = 0u; lane < ws; ++lane) {
                                      v[lane] = micro_input(lane, r, bias);
                                  }
                                  for (uint32_t lane = 0u; lane < ws; ++lane) {
                                      acc[lane] = acc[lane] * 131u + v[lane ^ mask];
                                  }
                              }
                              warp_out = acc;
                          });
    };

    run_micro_u32_case(ctx, label, base_shader, opt_shader,
                       1u, warp_size, block_threads,
                       default_verify_shapes(block_threads, 0u),
                       MicroShape{kMicroTimedN, kMicroTimedIters, 0u, 0u},
                       oracle, base, optimized);
}

template<bool IsAll>
[[nodiscard]] auto quad_vote_base_kernel(uint32_t block_threads) {
    return Kernel1D([block_threads](BufferUInt out, UInt n, UInt iters,
                                    UInt ws, UInt param, UInt wstride) noexcept {
        set_block_size(block_threads, 1u, 1u);
        auto i = linear_dispatch_id();
        auto lane = warp_lane_id();
        auto bias = (i / ws) * wstride;
        UInt acc = 0u;
        $for (r, 0u, iters) {
            Bool pred = ((lane + r + param + bias) % 3u) != 0u;
            UInt val = 0u;
            Bool is_dense = (param & 1u) == 0u;
            $if (is_dense | ((lane & 3u) != 0u)) {
                auto bm = warp_active_bit_mask(pred);
                auto am = warp_active_bit_mask(def(true));
                auto quad_base = lane & ~3u;
                auto select_word = [&](UInt4 m) {
                    auto word = m.x;
                    word = ite(quad_base < 32u, m.x, word);
                    word = ite(quad_base >= 32u & quad_base < 64u, m.y, word);
                    word = ite(quad_base >= 64u & quad_base < 96u, m.z, word);
                    word = ite(quad_base >= 96u, m.w, word);
                    return (word >> (quad_base & 31u)) & 0xfu;
                };
                auto votes = select_word(bm) & select_word(am);
                if constexpr (IsAll) {
                    val = cast<uint>(votes == select_word(am));
                } else {
                    val = cast<uint>(votes != 0u);
                }
            };
            acc = acc * 7u + val;
        };
        $if (i < n) { out.write(i, acc); };
    });
}

template<bool IsAll>
[[nodiscard]] auto quad_vote_opt_kernel(uint32_t block_threads) {
    return Kernel1D([block_threads](BufferUInt out, UInt n, UInt iters,
                                    UInt ws, UInt param, UInt wstride) noexcept {
        set_block_size(block_threads, 1u, 1u);
        auto i = linear_dispatch_id();
        auto lane = warp_lane_id();
        auto bias = (i / ws) * wstride;
        UInt acc = 0u;
        $for (r, 0u, iters) {
            Bool pred = ((lane + r + param + bias) % 3u) != 0u;
            UInt val = 0u;
            Bool is_dense = (param & 1u) == 0u;
            $if (is_dense | ((lane & 3u) != 0u)) {
                if constexpr (IsAll) {
                    val = cast<uint>(quad_all(pred));
                } else {
                    val = cast<uint>(quad_any(pred));
                }
            };
            acc = acc * 7u + val;
        };
        $if (i < n) { out.write(i, acc); };
    });
}

template<bool IsAll>
void case_quad_vote(CaseContext &ctx, ArmResult &base, ArmResult &optimized,
                    std::string_view label) {
    SubgroupCapabilities caps{};
    auto warp_size = subgroup_warp_size(ctx.device, caps);
    auto backend = backend_name(ctx.device);
    if (warp_size == 0u) {
        mark_skipped(ctx, base, optimized, "subgroup capabilities unavailable");
        return;
    }
    if (!supports_quad_vote(caps, backend) || warp_size < 4u ||
        (warp_size % 4u) != 0u) {
        mark_skipped(ctx, base, optimized,
                     "SubgroupFeatureFlags::QuadVote unavailable or warp not multiple of 4");
        return;
    }
    auto block_threads = block_threads_for_warp(warp_size);
    auto base_shader = ctx.compile("baseline", quad_vote_base_kernel<IsAll>(block_threads));
    auto opt_shader = ctx.compile("optimized", quad_vote_opt_kernel<IsAll>(block_threads));

    auto oracle = [](uint32_t n, uint32_t iters, uint32_t ws, uint32_t param,
                     uint32_t wstride, std::vector<uint32_t> &out) {
        build_warp_oracle(n, ws, wstride, out,
                          [=](uint32_t w, uint32_t bias, std::vector<uint32_t> &warp_out) {
                              (void)w;
                              std::vector<uint32_t> acc(ws, 0u), pred(ws), active(ws);
                              bool sparse = (param & 1u) != 0u;
                              for (uint32_t r = 0u; r < iters; ++r) {
                                  for (uint32_t lane = 0u; lane < ws; ++lane) {
                                      pred[lane] = (((lane + r + param + bias) % 3u) != 0u) ? 1u : 0u;
                                      active[lane] = (!sparse || ((lane & 3u) != 0u)) ? 1u : 0u;
                                  }
                                  for (uint32_t lane = 0u; lane < ws; ++lane) {
                                      uint32_t val = 0u;
                                      if (active[lane]) {
                                          auto base_lane = lane & ~3u;
                                          uint32_t active_votes = 0u;
                                          uint32_t active_count = 0u;
                                          for (uint32_t k = 0u; k < 4u; ++k) {
                                              auto j = base_lane + k;
                                              if (active[j]) {
                                                  ++active_count;
                                                  if (pred[j]) { ++active_votes; }
                                              }
                                          }
                                          if constexpr (IsAll) {
                                              val = (active_votes == active_count) ? 1u : 0u;
                                          } else {
                                              val = (active_votes != 0u) ? 1u : 0u;
                                          }
                                      }
                                      acc[lane] = acc[lane] * 7u + val;
                                  }
                              }
                              warp_out = acc;
                          });
    };

    std::vector<MicroShape> verify_shapes{
        MicroShape{block_threads * 4u, 4u, 0u, 1u},
        MicroShape{block_threads * 4u + 37u, 5u, 1u, 1u}};
    run_micro_u32_case(ctx, label, base_shader, opt_shader,
                       1u, warp_size, block_threads, verify_shapes,
                       MicroShape{kMicroTimedN, kMicroTimedIters, 0u, 0u},
                       oracle, base, optimized);
}

// ---------------------------------------------------------------------------
// warp_rotate (full-subgroup and clustered)
// ---------------------------------------------------------------------------

template<bool Clustered>
[[nodiscard]] auto warp_rotate_base_kernel(uint32_t block_threads) {
    return Kernel1D([block_threads](BufferUInt out, UInt n, UInt iters,
                                    UInt ws, UInt param, UInt wstride) noexcept {
        set_block_size(block_threads, 1u, 1u);
        auto i = linear_dispatch_id();
        auto lane = warp_lane_id();
        auto bias = (i / ws) * wstride;
        UInt acc = 0u;
        $for (r, 0u, iters) {
            auto v = micro_input(lane, r, bias);
            auto delta = (param + r) & (ws - 1u);
            UInt src = 0u;
            if constexpr (Clustered) {
                src = (lane & ~7u) | ((lane + delta) & 7u);
            } else {
                src = (lane + delta) & (ws - 1u);
            }
            auto other = warp_read_lane(v, src);
            acc = acc * 131u + other;
        };
        $if (i < n) { out.write(i, acc); };
    });
}

template<bool Clustered>
[[nodiscard]] auto warp_rotate_opt_kernel(uint32_t block_threads) {
    return Kernel1D([block_threads](BufferUInt out, UInt n, UInt iters,
                                    UInt ws, UInt param, UInt wstride) noexcept {
        set_block_size(block_threads, 1u, 1u);
        auto i = linear_dispatch_id();
        auto lane = warp_lane_id();
        auto bias = (i / ws) * wstride;
        UInt acc = 0u;
        $for (r, 0u, iters) {
            auto v = micro_input(lane, r, bias);
            auto delta = (param + r) & (ws - 1u);
            UInt other = 0u;
            if constexpr (Clustered) {
                other = warp_rotate(v, delta, 8u);
            } else {
                other = warp_rotate(v, delta);
            }
            acc = acc * 131u + other;
        };
        $if (i < n) { out.write(i, acc); };
    });
}

template<bool Clustered>
void case_warp_rotate(CaseContext &ctx, ArmResult &base, ArmResult &optimized,
                      std::string_view label) {
    SubgroupCapabilities caps{};
    auto warp_size = subgroup_warp_size(ctx.device, caps);
    if (warp_size == 0u) {
        mark_skipped(ctx, base, optimized, "subgroup capabilities unavailable");
        return;
    }
    if (!has_feature(caps, SubgroupFeatureFlags::Rotate)) {
        mark_skipped(ctx, base, optimized,
                     "SubgroupFeatureFlags::Rotate not reported");
        return;
    }
    if (Clustered && warp_size < 8u) {
        mark_skipped(ctx, base, optimized, "warp size below 8-lane cluster size");
        return;
    }
    auto block_threads = block_threads_for_warp(warp_size);
    auto base_shader = ctx.compile("baseline", warp_rotate_base_kernel<Clustered>(block_threads));
    auto opt_shader = ctx.compile("optimized", warp_rotate_opt_kernel<Clustered>(block_threads));

    auto oracle = [](uint32_t n, uint32_t iters, uint32_t ws, uint32_t param,
                     uint32_t wstride, std::vector<uint32_t> &out) {
        build_warp_oracle(n, ws, wstride, out,
                          [=](uint32_t w, uint32_t bias, std::vector<uint32_t> &warp_out) {
                              (void)w;
                              std::vector<uint32_t> acc(ws, 0u), v(ws);
                              for (uint32_t r = 0u; r < iters; ++r) {
                                  for (uint32_t lane = 0u; lane < ws; ++lane) {
                                      v[lane] = micro_input(lane, r, bias);
                                  }
                                  auto delta = (param + r) & (ws - 1u);
                                  for (uint32_t lane = 0u; lane < ws; ++lane) {
                                      uint32_t src = 0u;
                                      if constexpr (Clustered) {
                                          src = (lane & ~7u) | ((lane + delta) & 7u);
                                      } else {
                                          src = (lane + delta) & (ws - 1u);
                                      }
                                      acc[lane] = acc[lane] * 131u + v[src];
                                  }
                              }
                              warp_out = acc;
                          });
    };

    std::vector<MicroShape> verify_shapes{
        MicroShape{block_threads * 4u, 4u, 1u, 1u},
        MicroShape{block_threads * 4u + 37u, 5u, 3u, 1u}};
    run_micro_u32_case(ctx, label, base_shader, opt_shader,
                       1u, warp_size, block_threads, verify_shapes,
                       MicroShape{kMicroTimedN, kMicroTimedIters, 1u, 0u},
                       oracle, base, optimized);
}

void register_cases() {
    register_case(BenchCase{
        .name = "t2_match_any_low_card",
        .description = "WARP_MATCH_ANY with 4 key buckets/warp: manual peeling loop (first active lane + warp_read_lane + warp_active_bit_mask) vs warp_match_any(key)",
        .source_ref = "include/luisa/ast/op.h WARP_MATCH_ANY",
        .expectation = Expectation::Any,
        .run = [](CaseContext &ctx, ArmResult &base, ArmResult &optimized) {
            case_match_any<false>(ctx, base, optimized, "t2_match_any_low_card");
        }});
    register_case(BenchCase{
        .name = "t2_match_any_high_card",
        .description = "WARP_MATCH_ANY with ~16 key buckets/warp: manual peeling loop vs warp_match_any(key)",
        .source_ref = "include/luisa/ast/op.h WARP_MATCH_ANY",
        .expectation = Expectation::Any,
        .run = [](CaseContext &ctx, ArmResult &base, ArmResult &optimized) {
            case_match_any<true>(ctx, base, optimized, "t2_match_any_high_card");
        }});
    register_case(BenchCase{
        .name = "t2_multi_prefix_sum",
        .description = "Partitioned exclusive prefix sum (partition from warp_match_any): explicit per-lane loop with warp_read_lane vs warp_multi_prefix_sum(v, mask)",
        .source_ref = "include/luisa/ast/op.h WARP_MULTI_PREFIX_SUM",
        .expectation = Expectation::Any,
        .run = [](CaseContext &ctx, ArmResult &base, ArmResult &optimized) {
            case_multi_prefix<MultiPrefixOp::Sum>(ctx, base, optimized, "t2_multi_prefix_sum");
        }});
    register_case(BenchCase{
        .name = "t2_multi_prefix_product",
        .description = "Partitioned exclusive prefix product (1..4 factors): explicit warp_read_lane loop vs warp_multi_prefix_product(v, mask)",
        .source_ref = "include/luisa/ast/op.h WARP_MULTI_PREFIX_PRODUCT",
        .expectation = Expectation::Any,
        .run = [](CaseContext &ctx, ArmResult &base, ArmResult &optimized) {
            case_multi_prefix<MultiPrefixOp::Product>(ctx, base, optimized, "t2_multi_prefix_product");
        }});
    register_case(BenchCase{
        .name = "t2_multi_prefix_bit_and",
        .description = "Partitioned exclusive prefix bit-and: explicit warp_read_lane loop vs warp_multi_prefix_bit_and(v, mask)",
        .source_ref = "include/luisa/ast/op.h WARP_MULTI_PREFIX_BIT_AND",
        .expectation = Expectation::Any,
        .run = [](CaseContext &ctx, ArmResult &base, ArmResult &optimized) {
            case_multi_prefix<MultiPrefixOp::BitAnd>(ctx, base, optimized, "t2_multi_prefix_bit_and");
        }});
    register_case(BenchCase{
        .name = "t2_multi_prefix_bit_or",
        .description = "Partitioned exclusive prefix bit-or: explicit warp_read_lane loop vs warp_multi_prefix_bit_or(v, mask)",
        .source_ref = "include/luisa/ast/op.h WARP_MULTI_PREFIX_BIT_OR",
        .expectation = Expectation::Any,
        .run = [](CaseContext &ctx, ArmResult &base, ArmResult &optimized) {
            case_multi_prefix<MultiPrefixOp::BitOr>(ctx, base, optimized, "t2_multi_prefix_bit_or");
        }});
    register_case(BenchCase{
        .name = "t2_multi_prefix_bit_xor",
        .description = "Partitioned exclusive prefix bit-xor: explicit warp_read_lane loop vs warp_multi_prefix_bit_xor(v, mask)",
        .source_ref = "include/luisa/ast/op.h WARP_MULTI_PREFIX_BIT_XOR",
        .expectation = Expectation::Any,
        .run = [](CaseContext &ctx, ArmResult &base, ArmResult &optimized) {
            case_multi_prefix<MultiPrefixOp::BitXor>(ctx, base, optimized, "t2_multi_prefix_bit_xor");
        }});
    register_case(BenchCase{
        .name = "t2_multi_prefix_count_bits",
        .description = "Partitioned exclusive predicate count: popcount(warp_active_bit_mask(pred) & partition & warp_lane_mask_lt()) vs warp_multi_prefix_count_bits(pred, mask)",
        .source_ref = "include/luisa/ast/op.h WARP_MULTI_PREFIX_COUNT_BITS",
        .expectation = Expectation::Any,
        .run = [](CaseContext &ctx, ArmResult &base, ArmResult &optimized) {
            case_multi_prefix<MultiPrefixOp::CountBits>(ctx, base, optimized, "t2_multi_prefix_count_bits");
        }});
    register_case(BenchCase{
        .name = "t2_clustered_sum",
        .description = "8-lane clustered sum: 3-stage warp_read_lane butterfly vs warp_clustered_sum(v, 8u)",
        .source_ref = "include/luisa/ast/op.h WARP_CLUSTERED_SUM",
        .expectation = Expectation::Any,
        .run = [](CaseContext &ctx, ArmResult &base, ArmResult &optimized) {
            case_clustered<ClusteredOp::Sum>(ctx, base, optimized, "t2_clustered_sum");
        }});
    register_case(BenchCase{
        .name = "t2_clustered_product",
        .description = "8-lane clustered product: 3-stage warp_read_lane butterfly vs warp_clustered_product(v, 8u)",
        .source_ref = "include/luisa/ast/op.h WARP_CLUSTERED_PRODUCT",
        .expectation = Expectation::Any,
        .run = [](CaseContext &ctx, ArmResult &base, ArmResult &optimized) {
            case_clustered<ClusteredOp::Product>(ctx, base, optimized, "t2_clustered_product");
        }});
    register_case(BenchCase{
        .name = "t2_clustered_min",
        .description = "8-lane clustered min: 3-stage warp_read_lane butterfly vs warp_clustered_min(v, 8u)",
        .source_ref = "include/luisa/ast/op.h WARP_CLUSTERED_MIN",
        .expectation = Expectation::Any,
        .run = [](CaseContext &ctx, ArmResult &base, ArmResult &optimized) {
            case_clustered<ClusteredOp::Min>(ctx, base, optimized, "t2_clustered_min");
        }});
    register_case(BenchCase{
        .name = "t2_clustered_max",
        .description = "8-lane clustered max: 3-stage warp_read_lane butterfly vs warp_clustered_max(v, 8u)",
        .source_ref = "include/luisa/ast/op.h WARP_CLUSTERED_MAX",
        .expectation = Expectation::Any,
        .run = [](CaseContext &ctx, ArmResult &base, ArmResult &optimized) {
            case_clustered<ClusteredOp::Max>(ctx, base, optimized, "t2_clustered_max");
        }});
    register_case(BenchCase{
        .name = "t2_clustered_bit_and",
        .description = "8-lane clustered bit-and: 3-stage warp_read_lane butterfly vs warp_clustered_bit_and(v, 8u)",
        .source_ref = "include/luisa/ast/op.h WARP_CLUSTERED_BIT_AND",
        .expectation = Expectation::Any,
        .run = [](CaseContext &ctx, ArmResult &base, ArmResult &optimized) {
            case_clustered<ClusteredOp::BitAnd>(ctx, base, optimized, "t2_clustered_bit_and");
        }});
    register_case(BenchCase{
        .name = "t2_clustered_bit_or",
        .description = "8-lane clustered bit-or: 3-stage warp_read_lane butterfly vs warp_clustered_bit_or(v, 8u)",
        .source_ref = "include/luisa/ast/op.h WARP_CLUSTERED_BIT_OR",
        .expectation = Expectation::Any,
        .run = [](CaseContext &ctx, ArmResult &base, ArmResult &optimized) {
            case_clustered<ClusteredOp::BitOr>(ctx, base, optimized, "t2_clustered_bit_or");
        }});
    register_case(BenchCase{
        .name = "t2_clustered_bit_xor",
        .description = "8-lane clustered bit-xor: 3-stage warp_read_lane butterfly vs warp_clustered_bit_xor(v, 8u)",
        .source_ref = "include/luisa/ast/op.h WARP_CLUSTERED_BIT_XOR",
        .expectation = Expectation::Any,
        .run = [](CaseContext &ctx, ArmResult &base, ArmResult &optimized) {
            case_clustered<ClusteredOp::BitXor>(ctx, base, optimized, "t2_clustered_bit_xor");
        }});
    register_case(BenchCase{
        .name = "t2_clustered_vs_shared_tile",
        .description = "Realistic 8-lane reduction tile: shared-memory staging + 2 sync_block per round vs warp_clustered_sum(v, 8u) with no shared memory/barriers",
        .source_ref = "include/luisa/ast/op.h WARP_CLUSTERED_SUM",
        .expectation = Expectation::Any,
        .run = case_clustered_vs_shared_tile});
    register_case(BenchCase{
        .name = "t2_quad_read_lane_at",
        .description = "Quad lane read at runtime q: warp_read_lane(v, (lane & ~3) | q) vs quad_read_lane_at(v, q)",
        .source_ref = "include/luisa/ast/op.h QUAD_READ_LANE_AT",
        .expectation = Expectation::Any,
        .run = case_quad_read_lane_at});
    register_case(BenchCase{
        .name = "t2_quad_swap_x",
        .description = "Quad X swap: warp_read_lane(v, lane ^ 1) vs quad_swap_x(v)",
        .source_ref = "include/luisa/ast/op.h QUAD_SWAP_X",
        .expectation = Expectation::Any,
        .run = [](CaseContext &ctx, ArmResult &base, ArmResult &optimized) {
            case_quad_swap<QuadSwapKind::X>(ctx, base, optimized, "t2_quad_swap_x");
        }});
    register_case(BenchCase{
        .name = "t2_quad_swap_y",
        .description = "Quad Y swap: warp_read_lane(v, lane ^ 2) vs quad_swap_y(v)",
        .source_ref = "include/luisa/ast/op.h QUAD_SWAP_Y",
        .expectation = Expectation::Any,
        .run = [](CaseContext &ctx, ArmResult &base, ArmResult &optimized) {
            case_quad_swap<QuadSwapKind::Y>(ctx, base, optimized, "t2_quad_swap_y");
        }});
    register_case(BenchCase{
        .name = "t2_quad_swap_diagonal",
        .description = "Quad diagonal swap: warp_read_lane(v, lane ^ 3) vs quad_swap_diagonal(v)",
        .source_ref = "include/luisa/ast/op.h QUAD_SWAP_DIAGONAL",
        .expectation = Expectation::Any,
        .run = [](CaseContext &ctx, ArmResult &base, ArmResult &optimized) {
            case_quad_swap<QuadSwapKind::Diagonal>(ctx, base, optimized, "t2_quad_swap_diagonal");
        }});
    register_case(BenchCase{
        .name = "t2_quad_all",
        .description = "Active-quad all vote (dense and sparse active quads verified): manual ballot nibble extract vs quad_all(pred)",
        .source_ref = "include/luisa/ast/op.h QUAD_ALL",
        .expectation = Expectation::Any,
        .run = [](CaseContext &ctx, ArmResult &base, ArmResult &optimized) {
            case_quad_vote<true>(ctx, base, optimized, "t2_quad_all");
        }});
    register_case(BenchCase{
        .name = "t2_quad_any",
        .description = "Active-quad any vote (dense and sparse active quads verified): manual ballot nibble extract vs quad_any(pred)",
        .source_ref = "include/luisa/ast/op.h QUAD_ANY",
        .expectation = Expectation::Any,
        .run = [](CaseContext &ctx, ArmResult &base, ArmResult &optimized) {
            case_quad_vote<false>(ctx, base, optimized, "t2_quad_any");
        }});
    register_case(BenchCase{
        .name = "t2_warp_rotate_full",
        .description = "Full-subgroup rotate: warp_read_lane(v, (lane + delta) & (ws - 1)) (power-of-two mask baseline) vs warp_rotate(v, delta)",
        .source_ref = "include/luisa/ast/op.h WARP_ROTATE",
        .expectation = Expectation::Any,
        .run = [](CaseContext &ctx, ArmResult &base, ArmResult &optimized) {
            case_warp_rotate<false>(ctx, base, optimized, "t2_warp_rotate_full");
        }});
    register_case(BenchCase{
        .name = "t2_warp_rotate_clustered",
        .description = "8-lane clustered rotate: warp_read_lane(v, (lane & ~7) | ((lane + delta) & 7)) vs warp_rotate(v, delta, 8u)",
        .source_ref = "include/luisa/ast/op.h WARP_ROTATE (clustered)",
        .expectation = Expectation::Any,
        .run = [](CaseContext &ctx, ArmResult &base, ArmResult &optimized) {
            case_warp_rotate<true>(ctx, base, optimized, "t2_warp_rotate_clustered");
        }});
}

} // namespace luisa::test::subgroup_expect::tier2

namespace luisa::test::subgroup_expect {

void register_tier2_cases() {
    tier2::register_cases();
}

} // namespace luisa::test::subgroup_expect
