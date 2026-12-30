// Test for the Tier 1 / Tier 2 subgroup and warp surface.
// This test covers:
// - Device subgroup capability queries and string query keys
// - subgroup_count() and subgroup_id()
// - warp_lane_mask_{eq,ge,gt,le,lt} with unused-lane zero guarantee
// - warp_broadcast and warp_shuffle_{xor,up,down} on dense and sparse masks
// - inclusive prefix count/sum/product and prefix ballot helpers
// - warp_last_active_lane, warp_ballot_{find_msb,bit_extract}, warp_inverse_ballot
// - sync_subgroup() under convergent and divergent control flow
// - warp_match_any on integer, float and vector values
// - warp_multi_prefix_{sum,product,bit_and,bit_or,bit_xor,count_bits}
// - warp_clustered_{sum,product,min,max,bit_and,bit_or,bit_xor}
// - quad_read_lane_at, quad_swap_{x,y,diagonal}, quad_all, quad_any
// - warp_rotate (full-subgroup and clustered 4/8)
// - extended value types: 8/16/32/64-bit integers, half, bfloat16,
//   short3/ushort3/half3 48-bit packing, matrices, non-uint32 read-lane indices
// - set_warp_size() hint fallback behavior
// - finite non-negative-zero float warp_active_all_equal parity

#include "ut/ut.hpp"
#include "test_device.h"

#include <luisa/core/logging.h>
#include <luisa/runtime/context.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/rhi/subgroup_capabilities.h>
#include <luisa/dsl/sugar.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <type_traits>

using namespace luisa;
using namespace luisa::compute;
using namespace boost::ut;
using namespace boost::ut::literals;

namespace {

constexpr uint32_t sentinel_u32 = 0xdeadbeefu;
constexpr float sentinel_f32 = -777.25f;

[[nodiscard]] bool finite_approx_eq(float actual, float expected,
                                    float tolerance = 1e-4f) noexcept {
    if (std::isnan(actual) || std::isnan(expected)) { return false; }
    if (actual == expected) { return true; }
    auto scale = std::max(1.0f, std::max(std::abs(actual), std::abs(expected)));
    return std::abs(actual - expected) <= tolerance * scale;
}

[[nodiscard]] std::string query_string(Device &device, const char *key) {
    auto value = device.query(key);
    return std::string{value.c_str(), value.size()};
}

struct WarpConfig {
    uint32_t warp_size{0u};
    uint32_t block_threads{0u};
    uint32_t subgroups_per_block{0u};
    uint32_t slot_capacity{0u};
};

[[nodiscard]] WarpConfig make_warp_config(const SubgroupCapabilities &caps) noexcept {
    WarpConfig config;
    LUISA_ASSERT(caps.supported && caps.default_size != 0u,
                 "Subgroup capabilities must report a supported default size.");
    LUISA_ASSERT(caps.default_size <= 128u && (caps.default_size & (caps.default_size - 1u)) == 0u,
                 "Subgroup default size must be a power of two in [1, 128], got {}.",
                 caps.default_size);
    config.warp_size = caps.default_size;
    config.subgroups_per_block = std::max(2u, (32u + config.warp_size - 1u) / config.warp_size);
    config.block_threads = config.subgroups_per_block * config.warp_size;
    config.slot_capacity = config.block_threads + 512u;
    return config;
}

void check_u32_eq(uint32_t actual, uint32_t expected, uint32_t lane,
                  const char *what, const char *test_name, uint32_t &mismatches) noexcept {
    if (actual != expected) {
        if (mismatches < 8u) {
            LUISA_WARNING("[{}] {} mismatch at lane {}: got {} expected {}",
                          test_name, what, lane, actual, expected);
        }
        ++mismatches;
    }
}

void check_u64_eq(uint64_t actual, uint64_t expected, uint32_t lane,
                  const char *what, const char *test_name, uint32_t &mismatches) noexcept {
    if (actual != expected) {
        if (mismatches < 8u) {
            LUISA_WARNING("[{}] {} mismatch at lane {}: got {} expected {}",
                          test_name, what, lane, actual, expected);
        }
        ++mismatches;
    }
}

void check_f32_eq(float actual, float expected, uint32_t lane,
                  const char *what, const char *test_name, uint32_t &mismatches,
                  float tolerance = 1e-4f) noexcept {
    if (!finite_approx_eq(actual, expected, tolerance)) {
        if (mismatches < 8u) {
            LUISA_WARNING("[{}] {} mismatch at lane {}: got {} expected {}",
                          test_name, what, lane, actual, expected);
        }
        ++mismatches;
    }
}

using Mask128 = std::array<uint32_t, 4u>;

[[nodiscard]] Mask128 empty_mask() noexcept {
    return Mask128{0u, 0u, 0u, 0u};
}

void set_mask_bit(Mask128 &mask, uint32_t bit) noexcept {
    if (bit < 128u) {
        mask[bit >> 5u] |= 1u << (bit & 31u);
    }
}

template<typename Predicate>
[[nodiscard]] Mask128 mask_over_lanes(uint32_t warp_size, Predicate &&predicate) noexcept {
    Mask128 mask = empty_mask();
    for (auto lane = 0u; lane < warp_size && lane < 128u; ++lane) {
        if (predicate(lane)) { set_mask_bit(mask, lane); }
    }
    return mask;
}

[[nodiscard]] Mask128 lane_relation_mask(uint32_t warp_size, uint32_t lane,
                                         uint32_t relation) noexcept {
    // relation: 0=eq, 1=ge, 2=gt, 3=le, 4=lt
    return mask_over_lanes(warp_size, [=](uint32_t i) noexcept {
        switch (relation) {
            case 0u: return i == lane;
            case 1u: return i >= lane;
            case 2u: return i > lane;
            case 3u: return i <= lane;
            default: return i < lane;
        }
    });
}

void check_mask_eq(const Mask128 &actual, const Mask128 &expected, uint32_t lane,
                   const char *what, const char *test_name, uint32_t &mismatches) noexcept {
    if (actual != expected) {
        if (mismatches < 8u) {
            LUISA_WARNING("[{}] {} mismatch at lane {}: got ({},{},{},{}) "
                          "expected ({},{},{},{})",
                          test_name, what, lane,
                          actual[0], actual[1], actual[2], actual[3],
                          expected[0], expected[1], expected[2], expected[3]);
        }
        ++mismatches;
    }
}

[[nodiscard]] Mask128 read_mask(const luisa::vector<uint> &host,
                                size_t base) noexcept {
    return Mask128{host[base + 0u], host[base + 1u],
                   host[base + 2u], host[base + 3u]};
}

void copy_sentinel_u32(Stream &stream, Buffer<uint> &buffer,
                       luisa::vector<uint> &host) noexcept {
    std::fill(host.begin(), host.end(), sentinel_u32);
    stream << buffer.copy_from(luisa::span{host});
}

void test_subgroup_capability_query(Device &device, const SubgroupCapabilities &caps) {
    constexpr auto test_name = "subgroup_capability_query";
    auto backend = std::string{device.backend_name().data(), device.backend_name().size()};
    LUISA_INFO("[{}] backend={} supported={} default={} min={} max={} features=0x{}",
               test_name, backend, caps.supported, caps.default_size,
               caps.min_size, caps.max_size,
               static_cast<uint32_t>(caps.features));

    expect(caps.supported) << "a usable default subgroup size must be reported";
    if (!caps.supported) { return; }
    expect(caps.default_size != 0u);
    expect(caps.min_size != 0u);
    expect(caps.min_size <= caps.default_size);
    expect(caps.default_size <= caps.max_size);

    auto compute_warp_size = static_cast<uint32_t>(device.compute_warp_size());
    auto hip_wave64 = false;
    if (backend == "hip") {
        if (auto env = std::getenv("LUISA_HIP_WAVE64")) {
            hip_wave64 = luisa::string_view{env} == "1";
        }
    }
    if (!hip_wave64) {
        expect(eq(compute_warp_size, caps.default_size))
            << "caps.default_size must match the legacy compute_warp_size()";
    }

    expect(query_string(device, "subgroup_min_size") == std::to_string(caps.min_size))
        << "subgroup_min_size must report the capability minimum";
    expect(query_string(device, "subgroup_max_size") == std::to_string(caps.max_size))
        << "subgroup_max_size must report the capability maximum";
    expect(query_string(device, "subgroup_features") ==
           std::to_string(static_cast<uint32_t>(caps.features)))
        << "subgroup_features must report the persistent feature bit mask";
    expect(query_string(device, "subgroup_size_control") ==
           (has_subgroup_feature(caps.features, SubgroupFeatureFlags::SizeControl) ? "true" : "false"))
        << "subgroup_size_control must reflect the SizeControl flag";
    expect(query_string(device, "subgroup_full_subgroups") ==
           (has_subgroup_feature(caps.features, SubgroupFeatureFlags::FullSubgroups) ? "true" : "false"))
        << "subgroup_full_subgroups must reflect the FullSubgroups flag";
}

void test_subgroup_id_and_count(Device &device, const SubgroupCapabilities &caps,
                                const WarpConfig &cfg) {
    constexpr auto test_name = "subgroup_id_and_count";
    constexpr uint32_t field_count = 4u;
    auto capacity = cfg.slot_capacity;
    auto output = device.create_buffer<uint>(capacity * field_count);
    luisa::vector<uint> host(output.size(), sentinel_u32);
    auto stream = device.create_stream();
    copy_sentinel_u32(stream, output, host);

    Kernel1D kernel = [block_threads = cfg.block_threads](BufferUInt out) noexcept {
        set_block_size(block_threads, 1u, 1u);
        auto tid = thread_x();
        auto lane = warp_lane_id();
        auto sid = subgroup_id();
        auto scount = subgroup_count();
        auto lcount = warp_lane_count();
        out.write(tid * 4u + 0u, lane);
        out.write(tid * 4u + 1u, sid);
        out.write(tid * 4u + 2u, scount);
        out.write(tid * 4u + 3u, lcount);
    };
    auto shader = device.compile(kernel);
    stream << shader(output).dispatch(cfg.block_threads)
           << output.copy_to(luisa::span{host})
           << synchronize();

    uint32_t mismatches = 0u;
    luisa::vector<uint8_t> seen(cfg.subgroups_per_block * cfg.warp_size, 0u);
    for (auto tid = 0u; tid < cfg.block_threads; ++tid) {
        auto lane = host[tid * 4u + 0u];
        auto sid = host[tid * 4u + 1u];
        auto scount = host[tid * 4u + 2u];
        auto lcount = host[tid * 4u + 3u];
        check_u32_eq(lcount, cfg.warp_size, tid, "warp_lane_count", test_name, mismatches);
        check_u32_eq(scount, cfg.subgroups_per_block, tid, "subgroup_count", test_name, mismatches);
        if (sid < scount && lane < lcount) {
            auto index = sid * cfg.warp_size + lane;
            if (index < seen.size()) {
                if (seen[index] != 0u) {
                    check_u32_eq(0u, 1u, tid, "duplicate (subgroup_id, lane)", test_name, mismatches);
                }
                seen[index] = 1u;
            }
        } else {
            check_u32_eq(sid, 0u, tid, "subgroup_id out of range", test_name, mismatches);
        }
    }
    for (auto i = 0u; i < seen.size(); ++i) {
        if (seen[i] == 0u) {
            check_u32_eq(0u, 1u, i, "missing (subgroup_id, lane)", test_name, mismatches);
        }
    }
    expect(mismatches == 0u) << test_name;
    static_cast<void>(caps);
}

void test_warp_lane_masks(Device &device, const WarpConfig &cfg) {
    constexpr auto test_name = "warp_lane_masks";
    constexpr uint32_t mask_count = 5u;
    constexpr uint32_t field_count = mask_count * 4u;
    auto capacity = cfg.slot_capacity;
    auto output = device.create_buffer<uint>(capacity * field_count);
    luisa::vector<uint> host(output.size(), sentinel_u32);
    auto stream = device.create_stream();
    copy_sentinel_u32(stream, output, host);

    Kernel1D kernel = [block_threads = cfg.block_threads,
                       warp_size = cfg.warp_size](BufferUInt out) noexcept {
        set_block_size(block_threads, 1u, 1u);
        auto lane = warp_lane_id();
        auto slot = subgroup_id() * static_cast<uint>(warp_size) + lane;
        auto base = slot * 20u;
        auto write_mask = [&](uint32_t field, auto &&mask) noexcept {
            out.write(base + field * 4u + 0u, mask.x);
            out.write(base + field * 4u + 1u, mask.y);
            out.write(base + field * 4u + 2u, mask.z);
            out.write(base + field * 4u + 3u, mask.w);
        };
        write_mask(0u, warp_lane_mask_eq());
        write_mask(1u, warp_lane_mask_ge());
        write_mask(2u, warp_lane_mask_gt());
        write_mask(3u, warp_lane_mask_le());
        write_mask(4u, warp_lane_mask_lt());
    };
    auto shader = device.compile(kernel);
    stream << shader(output).dispatch(cfg.block_threads)
           << output.copy_to(luisa::span{host})
           << synchronize();

    uint32_t mismatches = 0u;
    for (auto s = 0u; s < cfg.subgroups_per_block; ++s) {
        for (auto lane = 0u; lane < cfg.warp_size; ++lane) {
            auto slot = s * cfg.warp_size + lane;
            for (auto relation = 0u; relation < mask_count; ++relation) {
                auto actual = read_mask(host, slot * field_count + relation * 4u);
                auto expected = lane_relation_mask(cfg.warp_size, lane, relation);
                check_mask_eq(actual, expected, lane,
                              "warp_lane_mask", test_name, mismatches);
            }
        }
    }
    expect(mismatches == 0u) << test_name;
}

void test_broadcast_and_shuffles_dense(Device &device, const WarpConfig &cfg) {
    constexpr auto test_name = "warp_broadcast_and_shuffles_dense";
    constexpr uint32_t field_count = 16u;
    auto capacity = cfg.slot_capacity;
    auto output = device.create_buffer<uint>(capacity * field_count);
    luisa::vector<uint> host(output.size(), sentinel_u32);
    auto stream = device.create_stream();
    copy_sentinel_u32(stream, output, host);
    auto warp_size = cfg.warp_size;

    auto value_of = [](uint32_t lane) noexcept { return lane * 11u + 5u; };
    Kernel1D kernel = [block_threads = cfg.block_threads, warp_size](
                          BufferUInt out, UInt src_lane, UInt delta) noexcept {
        set_block_size(block_threads, 1u, 1u);
        auto lane = warp_lane_id();
        auto slot = subgroup_id() * static_cast<uint>(warp_size) + lane;
        auto v = lane * 11u + 5u;
        auto v3 = make_uint3(v, v + 1u, v + 2u);
        auto base = slot * 16u;
        out.write(base + 0u, warp_broadcast(v, src_lane));
        out.write(base + 1u, warp_shuffle_xor(v, delta));
        out.write(base + 2u, warp_shuffle_up(v, delta));
        out.write(base + 3u, warp_shuffle_down(v, delta));
        auto broadcast_v3 = warp_broadcast(v3, src_lane);
        out.write(base + 4u, broadcast_v3.x);
        out.write(base + 5u, broadcast_v3.y);
        out.write(base + 6u, broadcast_v3.z);
        auto xor_v3 = warp_shuffle_xor(v3, delta);
        out.write(base + 7u, xor_v3.x);
        out.write(base + 8u, xor_v3.y);
        out.write(base + 9u, xor_v3.z);
        auto up_v3 = warp_shuffle_up(v3, delta);
        out.write(base + 10u, up_v3.x);
        out.write(base + 11u, up_v3.y);
        out.write(base + 12u, up_v3.z);
        auto down_v3 = warp_shuffle_down(v3, delta);
        out.write(base + 13u, down_v3.x);
        out.write(base + 14u, down_v3.y);
        out.write(base + 15u, down_v3.z);
    };
    auto shader = device.compile(kernel);
    auto src_lanes = std::array{0u, warp_size - 1u, warp_size / 2u};
    for (auto delta = 0u; delta < warp_size; delta = delta == 0u ? 1u : delta * 2u) {
        for (auto src_lane : src_lanes) {
            stream << shader(output, src_lane, delta).dispatch(cfg.block_threads)
                   << output.copy_to(luisa::span{host})
                   << synchronize();
            uint32_t mismatches = 0u;
            for (auto s = 0u; s < cfg.subgroups_per_block; ++s) {
                for (auto lane = 0u; lane < warp_size; ++lane) {
                    auto slot = s * warp_size + lane;
                    auto base = slot * field_count;
                    auto expect_bcast = value_of(src_lane);
                    auto xor_src = lane ^ delta;
                    auto up_src = lane >= delta ? lane - delta : lane;
                    auto down_src = lane + delta < warp_size ? lane + delta : lane;
                    auto expected_xor = value_of(xor_src);
                    auto expected_up = value_of(up_src);
                    auto expected_down = value_of(down_src);
                    check_u32_eq(host[base + 0u], expect_bcast, lane,
                                 "broadcast scalar", test_name, mismatches);
                    check_u32_eq(host[base + 1u], expected_xor, lane,
                                 "shuffle_xor scalar", test_name, mismatches);
                    check_u32_eq(host[base + 2u], expected_up, lane,
                                 "shuffle_up scalar", test_name, mismatches);
                    check_u32_eq(host[base + 3u], expected_down, lane,
                                 "shuffle_down scalar", test_name, mismatches);
                    check_u32_eq(host[base + 4u], expect_bcast, lane,
                                 "broadcast vec3.x", test_name, mismatches);
                    check_u32_eq(host[base + 5u], expect_bcast + 1u, lane,
                                 "broadcast vec3.y", test_name, mismatches);
                    check_u32_eq(host[base + 6u], expect_bcast + 2u, lane,
                                 "broadcast vec3.z", test_name, mismatches);
                    check_u32_eq(host[base + 7u], expected_xor, lane,
                                 "shuffle_xor vec3.x", test_name, mismatches);
                    check_u32_eq(host[base + 8u], expected_xor + 1u, lane,
                                 "shuffle_xor vec3.y", test_name, mismatches);
                    check_u32_eq(host[base + 9u], expected_xor + 2u, lane,
                                 "shuffle_xor vec3.z", test_name, mismatches);
                    check_u32_eq(host[base + 10u], expected_up, lane,
                                 "shuffle_up vec3.x", test_name, mismatches);
                    check_u32_eq(host[base + 11u], expected_up + 1u, lane,
                                 "shuffle_up vec3.y", test_name, mismatches);
                    check_u32_eq(host[base + 12u], expected_up + 2u, lane,
                                 "shuffle_up vec3.z", test_name, mismatches);
                    check_u32_eq(host[base + 13u], expected_down, lane,
                                 "shuffle_down vec3.x", test_name, mismatches);
                    check_u32_eq(host[base + 14u], expected_down + 1u, lane,
                                 "shuffle_down vec3.y", test_name, mismatches);
                    check_u32_eq(host[base + 15u], expected_down + 2u, lane,
                                 "shuffle_down vec3.z", test_name, mismatches);
                }
            }
            expect(mismatches == 0u)
                << test_name << " delta=" << delta << " src=" << src_lane;
        }
    }
}

void test_broadcast_and_shuffles_sparse(Device &device, const WarpConfig &cfg) {
    if (cfg.warp_size < 4u) {
        LUISA_INFO("[warp_broadcast_and_shuffles_sparse] skipped: warp size {} < 4",
                   cfg.warp_size);
        return;
    }
    constexpr auto test_name = "warp_broadcast_and_shuffles_sparse";
    constexpr uint32_t field_count = 16u;
    auto capacity = cfg.slot_capacity;
    auto output = device.create_buffer<uint>(capacity * field_count);
    luisa::vector<uint> host(output.size(), sentinel_u32);
    auto stream = device.create_stream();
    copy_sentinel_u32(stream, output, host);
    auto warp_size = cfg.warp_size;
    constexpr uint32_t delta = 3u;
    constexpr uint32_t src_lane = 1u;
    auto value_of = [](uint32_t lane) noexcept { return lane * 11u + 5u; };

    Kernel1D kernel = [block_threads = cfg.block_threads, warp_size](
                          BufferUInt out, UInt src) noexcept {
        set_block_size(block_threads, 1u, 1u);
        auto lane = warp_lane_id();
        auto slot = subgroup_id() * static_cast<uint>(warp_size) + lane;
        $if ((lane % 3u) != 0u) {
            auto v = lane * 11u + 5u;
            auto v3 = make_uint3(v, v + 1u, v + 2u);
            auto base = slot * 16u;
            out.write(base + 0u, warp_broadcast(v, src));
            out.write(base + 1u, warp_shuffle_xor(v, 3u));
            out.write(base + 2u, warp_shuffle_up(v, 3u));
            out.write(base + 3u, warp_shuffle_down(v, 3u));
            auto broadcast_v3 = warp_broadcast(v3, src);
            out.write(base + 4u, broadcast_v3.x);
            out.write(base + 5u, broadcast_v3.y);
            out.write(base + 6u, broadcast_v3.z);
            auto xor_v3 = warp_shuffle_xor(v3, 3u);
            out.write(base + 7u, xor_v3.x);
            out.write(base + 8u, xor_v3.y);
            out.write(base + 9u, xor_v3.z);
            auto up_v3 = warp_shuffle_up(v3, 3u);
            out.write(base + 10u, up_v3.x);
            out.write(base + 11u, up_v3.y);
            out.write(base + 12u, up_v3.z);
            auto down_v3 = warp_shuffle_down(v3, 3u);
            out.write(base + 13u, down_v3.x);
            out.write(base + 14u, down_v3.y);
            out.write(base + 15u, down_v3.z);
        };
    };
    auto shader = device.compile(kernel);
    stream << shader(output, src_lane).dispatch(cfg.block_threads)
           << output.copy_to(luisa::span{host})
           << synchronize();

    uint32_t mismatches = 0u;
    for (auto s = 0u; s < cfg.subgroups_per_block; ++s) {
        for (auto lane = 0u; lane < warp_size; ++lane) {
            auto slot = s * warp_size + lane;
            auto base = slot * field_count;
            auto active = (lane % 3u) != 0u;
            if (!active) {
                for (auto field = 0u; field < field_count; ++field) {
                    check_u32_eq(host[base + field], sentinel_u32, lane,
                                 "inactive sparse field", test_name, mismatches);
                }
                continue;
            }
            auto expect_bcast = value_of(src_lane);
            auto xor_src = lane ^ delta;
            auto xor_defined = xor_src < warp_size && (xor_src % 3u) != 0u;
            auto expected_xor = xor_defined ? value_of(xor_src) : 0u;
            auto up_src = lane >= delta ? lane - delta : lane;
            auto down_src = lane + delta < warp_size ? lane + delta : lane;
            auto expected_up = value_of(up_src);
            auto expected_down = value_of(down_src);
            check_u32_eq(host[base + 0u], expect_bcast, lane,
                         "broadcast scalar", test_name, mismatches);
            if (xor_defined) {
                check_u32_eq(host[base + 1u], expected_xor, lane,
                             "shuffle_xor scalar", test_name, mismatches);
                check_u32_eq(host[base + 7u], expected_xor, lane,
                             "shuffle_xor vec3.x", test_name, mismatches);
                check_u32_eq(host[base + 8u], expected_xor + 1u, lane,
                             "shuffle_xor vec3.y", test_name, mismatches);
                check_u32_eq(host[base + 9u], expected_xor + 2u, lane,
                             "shuffle_xor vec3.z", test_name, mismatches);
            } else {
                check_u32_eq(host[base + 1u] != sentinel_u32 ? 0u : 1u, 0u, lane,
                             "shuffle_xor scalar written", test_name, mismatches);
            }
            check_u32_eq(host[base + 2u], expected_up, lane,
                         "shuffle_up scalar", test_name, mismatches);
            check_u32_eq(host[base + 3u], expected_down, lane,
                         "shuffle_down scalar", test_name, mismatches);
            check_u32_eq(host[base + 4u], expect_bcast, lane,
                         "broadcast vec3.x", test_name, mismatches);
            check_u32_eq(host[base + 5u], expect_bcast + 1u, lane,
                         "broadcast vec3.y", test_name, mismatches);
            check_u32_eq(host[base + 6u], expect_bcast + 2u, lane,
                         "broadcast vec3.z", test_name, mismatches);
            check_u32_eq(host[base + 10u], expected_up, lane,
                         "shuffle_up vec3.x", test_name, mismatches);
            check_u32_eq(host[base + 11u], expected_up + 1u, lane,
                         "shuffle_up vec3.y", test_name, mismatches);
            check_u32_eq(host[base + 12u], expected_up + 2u, lane,
                         "shuffle_up vec3.z", test_name, mismatches);
            check_u32_eq(host[base + 13u], expected_down, lane,
                         "shuffle_down vec3.x", test_name, mismatches);
            check_u32_eq(host[base + 14u], expected_down + 1u, lane,
                         "shuffle_down vec3.y", test_name, mismatches);
            check_u32_eq(host[base + 15u], expected_down + 2u, lane,
                         "shuffle_down vec3.z", test_name, mismatches);
        }
    }
    expect(mismatches == 0u) << test_name;
}

void test_prefix_inclusive(Device &device, const WarpConfig &cfg) {
    constexpr auto test_name = "warp_prefix_inclusive";
    constexpr uint32_t field_count = 5u;
    auto capacity = cfg.slot_capacity;
    auto output = device.create_buffer<uint>(capacity * field_count);
    auto float_output = device.create_buffer<float>(capacity * 2u);
    luisa::vector<uint> host(output.size(), sentinel_u32);
    luisa::vector<float> float_host(float_output.size(), sentinel_f32);
    auto stream = device.create_stream();
    copy_sentinel_u32(stream, output, host);
    stream << float_output.copy_from(luisa::span{float_host});

    auto warp_size = cfg.warp_size;
    Kernel1D kernel = [block_threads = cfg.block_threads, warp_size](
                          BufferUInt u_out, BufferFloat f_out) noexcept {
        set_block_size(block_threads, 1u, 1u);
        auto lane = warp_lane_id();
        auto slot = subgroup_id() * static_cast<uint>(warp_size) + lane;
        auto pred = (lane & 1u) == 0u;
        auto uv = (lane % 3u) + 1u;
        auto fv = 1.0f + cast<float>(lane % 4u) * 0.125f;
        auto ubase = slot * 5u;
        auto fbase = slot * 2u;
        u_out.write(ubase + 0u, warp_prefix_count_bits_inclusive(pred));
        u_out.write(ubase + 1u, warp_prefix_sum_inclusive(uv));
        u_out.write(ubase + 2u, warp_prefix_product_inclusive(uv));
        f_out.write(fbase + 0u, warp_prefix_sum_inclusive(fv));
        f_out.write(fbase + 1u, warp_prefix_product_inclusive(fv));
    };
    auto shader = device.compile(kernel);
    stream << shader(output, float_output).dispatch(cfg.block_threads)
           << output.copy_to(luisa::span{host})
           << float_output.copy_to(luisa::span{float_host})
           << synchronize();

    auto check_case = [&](const char *label, bool sparse) {
        uint32_t mismatches = 0u;
        for (auto s = 0u; s < cfg.subgroups_per_block; ++s) {
            for (auto lane = 0u; lane < warp_size; ++lane) {
                if (sparse && (lane % 3u) == 0u) { continue; }
                auto slot = s * warp_size + lane;
                uint32_t expected_count = 0u;
                uint32_t expected_sum = 0u;
                uint32_t expected_product = 1u;
                float expected_fsum = 0.0f;
                float expected_fproduct = 1.0f;
                for (auto j = 0u; j <= lane; ++j) {
                    if (sparse && (j % 3u) == 0u) { continue; }
                    expected_count += ((j & 1u) == 0u) ? 1u : 0u;
                    expected_sum += (j % 3u) + 1u;
                    expected_product *= (j % 3u) + 1u;
                    expected_fsum += 1.0f + static_cast<float>(j % 4u) * 0.125f;
                    expected_fproduct *= 1.0f + static_cast<float>(j % 4u) * 0.125f;
                }
                auto ubase = slot * field_count;
                auto fbase = slot * 2u;
                check_u32_eq(host[ubase + 0u], expected_count, lane,
                             "prefix_count_bits_inclusive", label, mismatches);
                check_u32_eq(host[ubase + 1u], expected_sum, lane,
                             "prefix_sum_inclusive", label, mismatches);
                check_u32_eq(host[ubase + 2u], expected_product, lane,
                             "prefix_product_inclusive", label, mismatches);
                check_f32_eq(float_host[fbase + 0u], expected_fsum, lane,
                             "float prefix_sum_inclusive", label, mismatches);
                check_f32_eq(float_host[fbase + 1u], expected_fproduct, lane,
                             "float prefix_product_inclusive", label, mismatches);
            }
        }
        expect(mismatches == 0u) << test_name << " " << label;
    };
    check_case("dense", false);

    if (warp_size < 4u) { return; }
    Kernel1D sparse_kernel = [block_threads = cfg.block_threads, warp_size](
                                 BufferUInt u_out, BufferFloat f_out) noexcept {
        set_block_size(block_threads, 1u, 1u);
        auto lane = warp_lane_id();
        auto slot = subgroup_id() * static_cast<uint>(warp_size) + lane;
        $if ((lane % 3u) != 0u) {
            auto pred = (lane & 1u) == 0u;
            auto uv = (lane % 3u) + 1u;
            auto fv = 1.0f + cast<float>(lane % 4u) * 0.125f;
            auto ubase = slot * 5u;
            auto fbase = slot * 2u;
            u_out.write(ubase + 0u, warp_prefix_count_bits_inclusive(pred));
            u_out.write(ubase + 1u, warp_prefix_sum_inclusive(uv));
            u_out.write(ubase + 2u, warp_prefix_product_inclusive(uv));
            f_out.write(fbase + 0u, warp_prefix_sum_inclusive(fv));
            f_out.write(fbase + 1u, warp_prefix_product_inclusive(fv));
        };
    };
    auto sparse_shader = device.compile(sparse_kernel);
    stream << sparse_shader(output, float_output).dispatch(cfg.block_threads)
           << output.copy_to(luisa::span{host})
           << float_output.copy_to(luisa::span{float_host})
           << synchronize();
    check_case("sparse", true);
}

void test_ballot_helpers(Device &device, const WarpConfig &cfg) {
    constexpr auto test_name = "warp_ballot_helpers";
    constexpr uint32_t field_count = 12u;
    auto capacity = cfg.slot_capacity;
    auto output = device.create_buffer<uint>(capacity * field_count);
    luisa::vector<uint> host(output.size(), sentinel_u32);
    auto stream = device.create_stream();
    copy_sentinel_u32(stream, output, host);
    auto warp_size = cfg.warp_size;

    auto pred_fn = [](uint32_t lane) noexcept { return (lane % 5u) == 0u; };
    Kernel1D kernel = [block_threads = cfg.block_threads, warp_size](
                          BufferUInt out) noexcept {
        set_block_size(block_threads, 1u, 1u);
        auto lane = warp_lane_id();
        auto slot = subgroup_id() * static_cast<uint>(warp_size) + lane;
        auto pred = (lane % 5u) == 0u;
        auto mask = warp_active_bit_mask(pred);
        auto active_mask = warp_active_bit_mask(def(true));
        auto zero_mask = make_uint4(0u, 0u, 0u, 0u);
        auto all_ones_mask = make_uint4(~0u, ~0u, ~0u, ~0u);
        auto literal_mask = make_uint4(0x00000104u, 0u, 0u, 0u);
        auto high_bit_mask = make_uint4(0x80000000u, 0u, 0u, 0u);
        auto base = slot * 12u;
        out.write(base + 0u, warp_last_active_lane());
        out.write(base + 1u, warp_ballot_find_msb(mask));
        out.write(base + 2u, warp_ballot_find_msb(active_mask));
        out.write(base + 3u, warp_ballot_find_msb(literal_mask));
        out.write(base + 4u, warp_ballot_find_msb(high_bit_mask));
        out.write(base + 5u, cast<uint>(warp_ballot_bit_extract(mask, lane)));
        out.write(base + 6u, cast<uint>(warp_ballot_bit_extract(mask, 0u)));
        out.write(base + 7u, cast<uint>(warp_ballot_bit_extract(mask, 1u)));
        out.write(base + 8u, cast<uint>(warp_ballot_bit_extract(mask, warp_size - 1u)));
        out.write(base + 9u, cast<uint>(warp_inverse_ballot(mask)));
        out.write(base + 10u, cast<uint>(warp_inverse_ballot(zero_mask)));
        out.write(base + 11u, cast<uint>(warp_inverse_ballot(all_ones_mask)));
    };
    auto shader = device.compile(kernel);
    stream << shader(output).dispatch(cfg.block_threads)
           << output.copy_to(luisa::span{host})
           << synchronize();

    int32_t highest_pred = -1;
    for (auto lane = 0u; lane < warp_size; ++lane) {
        if (pred_fn(lane)) { highest_pred = static_cast<int32_t>(lane); }
    }

    uint32_t mismatches = 0u;
    for (auto s = 0u; s < cfg.subgroups_per_block; ++s) {
        for (auto lane = 0u; lane < warp_size; ++lane) {
            auto slot = s * warp_size + lane;
            auto base = slot * field_count;
            check_u32_eq(host[base + 0u], warp_size - 1u, lane,
                         "last_active_lane", test_name, mismatches);
            check_u32_eq(host[base + 1u], highest_pred >= 0 ? static_cast<uint32_t>(highest_pred) : 0u,
                         lane, "ballot_find_msb predicate", test_name, mismatches);
            check_u32_eq(host[base + 2u], warp_size - 1u, lane,
                         "ballot_find_msb active", test_name, mismatches);
            check_u32_eq(host[base + 3u], 8u, lane,
                         "ballot_find_msb literal", test_name, mismatches);
            check_u32_eq(host[base + 4u], 31u, lane,
                         "ballot_find_msb high bit", test_name, mismatches);
            check_u32_eq(host[base + 5u], pred_fn(lane) ? 1u : 0u, lane,
                         "ballot_bit_extract own", test_name, mismatches);
            check_u32_eq(host[base + 6u], pred_fn(0u) ? 1u : 0u, lane,
                         "ballot_bit_extract lane 0", test_name, mismatches);
            check_u32_eq(host[base + 7u], pred_fn(1u) ? 1u : 0u, lane,
                         "ballot_bit_extract lane 1", test_name, mismatches);
            check_u32_eq(host[base + 8u], pred_fn(warp_size - 1u) ? 1u : 0u, lane,
                         "ballot_bit_extract last", test_name, mismatches);
            check_u32_eq(host[base + 9u], pred_fn(lane) ? 1u : 0u, lane,
                         "inverse_ballot predicate", test_name, mismatches);
            check_u32_eq(host[base + 10u], 0u, lane,
                         "inverse_ballot zero", test_name, mismatches);
            check_u32_eq(host[base + 11u], 1u, lane,
                         "inverse_ballot all ones", test_name, mismatches);
        }
    }
    expect(mismatches == 0u) << test_name;

    if (warp_size < 4u) { return; }
    // Sparse active mask: last active lane, active ballot msb, bit extract and
    // inverse ballot.
    constexpr uint32_t sparse_field_count = 5u;
    auto sparse_output = device.create_buffer<uint>(capacity * sparse_field_count);
    luisa::vector<uint> sparse_host(sparse_output.size(), sentinel_u32);
    copy_sentinel_u32(stream, sparse_output, sparse_host);
    Kernel1D sparse_kernel = [block_threads = cfg.block_threads, warp_size](
                                 BufferUInt out) noexcept {
        set_block_size(block_threads, 1u, 1u);
        auto lane = warp_lane_id();
        auto slot = subgroup_id() * static_cast<uint>(warp_size) + lane;
        $if ((lane % 3u) != 0u) {
            auto active_mask = warp_active_bit_mask(def(true));
            auto base = slot * 5u;
            out.write(base + 0u, warp_last_active_lane());
            out.write(base + 1u, warp_ballot_find_msb(active_mask));
            out.write(base + 2u, cast<uint>(warp_ballot_bit_extract(active_mask, lane)));
            out.write(base + 3u, cast<uint>(warp_ballot_bit_extract(active_mask, 0u)));
            out.write(base + 4u, cast<uint>(warp_inverse_ballot(active_mask)));
        };
    };
    auto sparse_shader = device.compile(sparse_kernel);
    stream << sparse_shader(sparse_output).dispatch(cfg.block_threads)
           << sparse_output.copy_to(luisa::span{sparse_host})
           << synchronize();
    uint32_t sparse_last = 0u;
    for (auto lane = 0u; lane < warp_size; ++lane) {
        if ((lane % 3u) != 0u) { sparse_last = lane; }
    }
    uint32_t sparse_mismatches = 0u;
    for (auto s = 0u; s < cfg.subgroups_per_block; ++s) {
        for (auto lane = 0u; lane < warp_size; ++lane) {
            auto slot = s * warp_size + lane;
            auto base = slot * sparse_field_count;
            if ((lane % 3u) == 0u) {
                for (auto field = 0u; field < sparse_field_count; ++field) {
                    check_u32_eq(sparse_host[base + field], sentinel_u32, lane,
                                 "inactive sparse ballot field", test_name, sparse_mismatches);
                }
                continue;
            }
            check_u32_eq(sparse_host[base + 0u], sparse_last, lane,
                         "sparse last_active_lane", test_name, sparse_mismatches);
            check_u32_eq(sparse_host[base + 1u], sparse_last, lane,
                         "sparse ballot_find_msb", test_name, sparse_mismatches);
            check_u32_eq(sparse_host[base + 2u], 1u, lane,
                         "sparse ballot_bit_extract own", test_name, sparse_mismatches);
            check_u32_eq(sparse_host[base + 3u], 0u, lane,
                         "sparse ballot_bit_extract lane 0", test_name, sparse_mismatches);
            check_u32_eq(sparse_host[base + 4u], 1u, lane,
                         "sparse inverse_ballot", test_name, sparse_mismatches);
        }
    }
    expect(sparse_mismatches == 0u) << test_name << " sparse";
}

void test_sync_subgroup(Device &device, const WarpConfig &cfg) {
    constexpr auto test_name = "sync_subgroup";
    constexpr uint32_t field_count = 2u;
    auto capacity = cfg.slot_capacity;
    auto output = device.create_buffer<uint>(capacity * field_count);
    luisa::vector<uint> host(output.size(), sentinel_u32);
    auto stream = device.create_stream();
    auto warp_size = cfg.warp_size;

    // Convergent barrier followed by a collective that must still observe the
    // full subgroup.
    Kernel1D convergent_kernel = [block_threads = cfg.block_threads,
                                  warp_size](BufferUInt out) noexcept {
        set_block_size(block_threads, 1u, 1u);
        auto lane = warp_lane_id();
        auto slot = subgroup_id() * static_cast<uint>(warp_size) + lane;
        sync_subgroup();
        auto count = warp_active_sum(1u);
        out.write(slot * 2u + 0u, count);
        out.write(slot * 2u + 1u, lane);
    };
    auto convergent_shader = device.compile(convergent_kernel);
    copy_sentinel_u32(stream, output, host);
    stream << convergent_shader(output).dispatch(cfg.block_threads)
           << output.copy_to(luisa::span{host})
           << synchronize();
    uint32_t mismatches = 0u;
    for (auto s = 0u; s < cfg.subgroups_per_block; ++s) {
        for (auto lane = 0u; lane < warp_size; ++lane) {
            auto slot = s * warp_size + lane;
            check_u32_eq(host[slot * 2u + 0u], warp_size, lane,
                         "convergent post-sync active count", test_name, mismatches);
            check_u32_eq(host[slot * 2u + 1u], lane, lane,
                         "convergent lane id", test_name, mismatches);
        }
    }
    expect(mismatches == 0u) << test_name << " convergent";

    // Divergent subgroup barrier: only the active subset enters the branch and
    // synchronizes; the reconverged warp collective afterwards must still see
    // the full active mask.
    auto total_lane_sum = warp_size * (warp_size + 1u) / 2u;
    Kernel1D divergent_kernel = [block_threads = cfg.block_threads,
                                 warp_size](BufferUInt out) noexcept {
        set_block_size(block_threads, 1u, 1u);
        auto lane = warp_lane_id();
        auto slot = subgroup_id() * static_cast<uint>(warp_size) + lane;
        out.write(slot * 2u + 0u, 0u);
        $if ((lane % 3u) != 0u) {
            sync_subgroup();
            out.write(slot * 2u + 0u, lane * 5u + 1u);
        };
        out.write(slot * 2u + 1u, warp_active_sum(lane + 1u));
    };
    auto divergent_shader = device.compile(divergent_kernel);
    copy_sentinel_u32(stream, output, host);
    stream << divergent_shader(output).dispatch(cfg.block_threads)
           << output.copy_to(luisa::span{host})
           << synchronize();
    uint32_t divergent_mismatches = 0u;
    for (auto s = 0u; s < cfg.subgroups_per_block; ++s) {
        for (auto lane = 0u; lane < warp_size; ++lane) {
            auto slot = s * warp_size + lane;
            auto expected_branch = (lane % 3u) != 0u ? lane * 5u + 1u : 0u;
            check_u32_eq(host[slot * 2u + 0u], expected_branch, lane,
                         "divergent branch marker", test_name, divergent_mismatches);
            check_u32_eq(host[slot * 2u + 1u], total_lane_sum, lane,
                         "post-divergent active sum", test_name, divergent_mismatches);
        }
    }
    expect(divergent_mismatches == 0u) << test_name << " divergent";
}

void test_warp_match_any(Device &device, const SubgroupCapabilities &caps,
                         const WarpConfig &cfg) {
    constexpr auto test_name = "warp_match_any";
    auto backend = std::string{device.backend_name().data(), device.backend_name().size()};
    if (backend == "dx" &&
        !has_subgroup_feature(caps.features, SubgroupFeatureFlags::Partitioned)) {
        LUISA_INFO("[{}] skipped: DX variant without SM 6.5 WaveMatch support", test_name);
        return;
    }
    auto warp_size = cfg.warp_size;
    constexpr uint32_t field_count = 16u;
    auto capacity = cfg.slot_capacity;
    auto output = device.create_buffer<uint>(capacity * field_count);
    luisa::vector<uint> host(output.size(), sentinel_u32);
    auto stream = device.create_stream();

    auto uint_key = [](uint32_t lane) noexcept { return lane % 3u; };
    auto int_key = [](uint32_t lane) noexcept { return static_cast<int32_t>(lane % 4u) - 2; };
    auto float_key = [](uint32_t lane) noexcept {
        return static_cast<float>(lane % 3u) * 1.5f - 1.5f;
    };
    auto uint2_key = [](uint32_t lane) noexcept {
        return std::array<uint32_t, 2u>{lane & 1u, lane % 3u};
    };

    auto make_expected = [&](uint32_t lane, bool sparse) noexcept {
        auto active = [&](uint32_t j) noexcept { return !sparse || (j % 3u) != 0u; };
        Mask128 mu = empty_mask();
        Mask128 mi = empty_mask();
        Mask128 mf = empty_mask();
        Mask128 mv = empty_mask();
        for (auto j = 0u; j < warp_size; ++j) {
            if (!active(j)) { continue; }
            if (uint_key(j) == uint_key(lane)) { set_mask_bit(mu, j); }
            if (int_key(j) == int_key(lane)) { set_mask_bit(mi, j); }
            if (float_key(j) == float_key(lane)) { set_mask_bit(mf, j); }
            if (uint2_key(j) == uint2_key(lane)) { set_mask_bit(mv, j); }
        }
        return std::array<Mask128, 4u>{mu, mi, mf, mv};
    };

    auto run_case = [&](const char *label, bool sparse) {
        Kernel1D kernel = [block_threads = cfg.block_threads, warp_size](
                              BufferUInt out) noexcept {
            set_block_size(block_threads, 1u, 1u);
            auto lane = warp_lane_id();
            auto slot = subgroup_id() * static_cast<uint>(warp_size) + lane;
            $if ((lane % 3u) != 0u) {
                auto uk = lane % 3u;
                auto ik = cast<int>(lane % 4u) - 2;
                auto fk = cast<float>(lane % 3u) * 1.5f - 1.5f;
                auto vk = make_uint2(lane & 1u, lane % 3u);
                auto mu = warp_match_any(uk);
                auto mi = warp_match_any(ik);
                auto mf = warp_match_any(fk);
                auto mv = warp_match_any(vk);
                auto base = slot * 16u;
                out.write(base + 0u, mu.x);
                out.write(base + 1u, mu.y);
                out.write(base + 2u, mu.z);
                out.write(base + 3u, mu.w);
                out.write(base + 4u, mi.x);
                out.write(base + 5u, mi.y);
                out.write(base + 6u, mi.z);
                out.write(base + 7u, mi.w);
                out.write(base + 8u, mf.x);
                out.write(base + 9u, mf.y);
                out.write(base + 10u, mf.z);
                out.write(base + 11u, mf.w);
                out.write(base + 12u, mv.x);
                out.write(base + 13u, mv.y);
                out.write(base + 14u, mv.z);
                out.write(base + 15u, mv.w);
            };
        };
        auto shader = device.compile(kernel);
        copy_sentinel_u32(stream, output, host);
        stream << shader(output).dispatch(cfg.block_threads)
               << output.copy_to(luisa::span{host})
               << synchronize();
        uint32_t mismatches = 0u;
        for (auto s = 0u; s < cfg.subgroups_per_block; ++s) {
            for (auto lane = 0u; lane < warp_size; ++lane) {
                auto slot = s * warp_size + lane;
                auto base = slot * field_count;
                if (sparse && (lane % 3u) == 0u) {
                    for (auto field = 0u; field < field_count; ++field) {
                        check_u32_eq(host[base + field], sentinel_u32, lane,
                                     "inactive sparse match mask", test_name, mismatches);
                    }
                    continue;
                }
                auto expected = make_expected(lane, sparse);
                for (auto kind = 0u; kind < 4u; ++kind) {
                    auto actual = read_mask(host, base + kind * 4u);
                    check_mask_eq(actual, expected[kind], lane,
                                  "warp_match_any mask", test_name, mismatches);
                }
            }
        }
        expect(mismatches == 0u) << test_name << " " << label;
    };
    // Dense match-any uses a dedicated unguarded shader below.
    {
        Kernel1D dense_kernel = [block_threads = cfg.block_threads, warp_size](
                                    BufferUInt out) noexcept {
            set_block_size(block_threads, 1u, 1u);
            auto lane = warp_lane_id();
            auto slot = subgroup_id() * static_cast<uint>(warp_size) + lane;
            auto uk = lane % 3u;
            auto ik = cast<int>(lane % 4u) - 2;
            auto fk = cast<float>(lane % 3u) * 1.5f - 1.5f;
            auto vk = make_uint2(lane & 1u, lane % 3u);
            auto mu = warp_match_any(uk);
            auto mi = warp_match_any(ik);
            auto mf = warp_match_any(fk);
            auto mv = warp_match_any(vk);
            auto base = slot * 16u;
            out.write(base + 0u, mu.x);
            out.write(base + 1u, mu.y);
            out.write(base + 2u, mu.z);
            out.write(base + 3u, mu.w);
            out.write(base + 4u, mi.x);
            out.write(base + 5u, mi.y);
            out.write(base + 6u, mi.z);
            out.write(base + 7u, mi.w);
            out.write(base + 8u, mf.x);
            out.write(base + 9u, mf.y);
            out.write(base + 10u, mf.z);
            out.write(base + 11u, mf.w);
            out.write(base + 12u, mv.x);
            out.write(base + 13u, mv.y);
            out.write(base + 14u, mv.z);
            out.write(base + 15u, mv.w);
        };
        auto dense_shader = device.compile(dense_kernel);
        copy_sentinel_u32(stream, output, host);
        stream << dense_shader(output).dispatch(cfg.block_threads)
               << output.copy_to(luisa::span{host})
               << synchronize();
        uint32_t mismatches = 0u;
        for (auto s = 0u; s < cfg.subgroups_per_block; ++s) {
            for (auto lane = 0u; lane < warp_size; ++lane) {
                auto slot = s * warp_size + lane;
                auto base = slot * field_count;
                auto expected = make_expected(lane, false);
                for (auto kind = 0u; kind < 4u; ++kind) {
                    auto actual = read_mask(host, base + kind * 4u);
                    check_mask_eq(actual, expected[kind], lane,
                                  "warp_match_any dense mask", test_name, mismatches);
                }
            }
        }
        expect(mismatches == 0u) << test_name << " dense";
    }
    if (warp_size >= 4u) { run_case("sparse", true); }
}

void test_warp_multi_prefix(Device &device, const WarpConfig &cfg) {
    constexpr auto test_name = "warp_multi_prefix";
    auto warp_size = cfg.warp_size;
    constexpr uint32_t field_count = 6u;
    auto capacity = cfg.slot_capacity;
    auto output = device.create_buffer<uint>(capacity * field_count);
    luisa::vector<uint> host(output.size(), sentinel_u32);
    auto stream = device.create_stream();

    auto value_of = [](uint32_t lane) noexcept { return (lane % 5u) + 1u; };
    auto bits_of = [](uint32_t lane) noexcept {
        return (lane * 0x9e3779b1u) ^ (lane << 5u);
    };
    auto pred_of = [](uint32_t lane) noexcept { return (lane % 3u) == 1u; };

    auto run_case = [&](const char *label, bool sparse) {
        Kernel1D kernel = [block_threads = cfg.block_threads, warp_size](
                              BufferUInt out) noexcept {
            set_block_size(block_threads, 1u, 1u);
            auto lane = warp_lane_id();
            auto slot = subgroup_id() * static_cast<uint>(warp_size) + lane;
            $if ((lane % 3u) != 0u) {
                auto even_pred = (lane & 1u) == 0u;
                auto odd_pred = (lane & 1u) != 0u;
                auto even_mask = warp_active_bit_mask(even_pred);
                auto odd_mask = warp_active_bit_mask(odd_pred);
                auto mask = make_uint4(
                    ite(even_pred, even_mask.x, odd_mask.x),
                    ite(even_pred, even_mask.y, odd_mask.y),
                    ite(even_pred, even_mask.z, odd_mask.z),
                    ite(even_pred, even_mask.w, odd_mask.w));
                auto value = (lane % 5u) + 1u;
                auto bits = (lane * 0x9e3779b1u) ^ (lane << 5u);
                auto pred = (lane % 3u) == 1u;
                auto base = slot * 6u;
                out.write(base + 0u, warp_multi_prefix_sum(value, mask));
                out.write(base + 1u, warp_multi_prefix_product(value, mask));
                out.write(base + 2u, warp_multi_prefix_bit_and(bits, mask));
                out.write(base + 3u, warp_multi_prefix_bit_or(bits, mask));
                out.write(base + 4u, warp_multi_prefix_bit_xor(bits, mask));
                out.write(base + 5u, warp_multi_prefix_count_bits(pred, mask));
            };
        };
        auto shader = device.compile(kernel);
        copy_sentinel_u32(stream, output, host);
        stream << shader(output).dispatch(cfg.block_threads)
               << output.copy_to(luisa::span{host})
               << synchronize();
        uint32_t mismatches = 0u;
        for (auto s = 0u; s < cfg.subgroups_per_block; ++s) {
            for (auto lane = 0u; lane < warp_size; ++lane) {
                auto slot = s * warp_size + lane;
                auto base = slot * field_count;
                if (sparse && (lane % 3u) == 0u) {
                    for (auto field = 0u; field < field_count; ++field) {
                        check_u32_eq(host[base + field], sentinel_u32, lane,
                                     "inactive sparse multi_prefix", test_name, mismatches);
                    }
                    continue;
                }
                auto parity = lane & 1u;
                uint32_t expected_sum = 0u;
                uint32_t expected_product = 1u;
                uint32_t expected_and = ~0u;
                uint32_t expected_or = 0u;
                uint32_t expected_xor = 0u;
                uint32_t expected_count = 0u;
                for (auto j = 0u; j < lane; ++j) {
                    if (sparse && (j % 3u) == 0u) { continue; }
                    if ((j & 1u) != parity) { continue; }
                    auto v = value_of(j);
                    auto b = bits_of(j);
                    expected_sum += v;
                    expected_product *= v;
                    expected_and &= b;
                    expected_or |= b;
                    expected_xor ^= b;
                    expected_count += pred_of(j) ? 1u : 0u;
                }
                check_u32_eq(host[base + 0u], expected_sum, lane,
                             "multi_prefix_sum", test_name, mismatches);
                check_u32_eq(host[base + 1u], expected_product, lane,
                             "multi_prefix_product", test_name, mismatches);
                check_u32_eq(host[base + 2u], expected_and, lane,
                             "multi_prefix_bit_and", test_name, mismatches);
                check_u32_eq(host[base + 3u], expected_or, lane,
                             "multi_prefix_bit_or", test_name, mismatches);
                check_u32_eq(host[base + 4u], expected_xor, lane,
                             "multi_prefix_bit_xor", test_name, mismatches);
                check_u32_eq(host[base + 5u], expected_count, lane,
                             "multi_prefix_count_bits", test_name, mismatches);
            }
        }
        expect(mismatches == 0u) << test_name << " " << label;
    };

    // Dense even/odd partition masks: the sparse guard excludes lane 0 which
    // would break dense coverage; use a dedicated dense shader below.
    {
        Kernel1D dense_kernel = [block_threads = cfg.block_threads, warp_size](
                                    BufferUInt out) noexcept {
            set_block_size(block_threads, 1u, 1u);
            auto lane = warp_lane_id();
            auto slot = subgroup_id() * static_cast<uint>(warp_size) + lane;
            auto even_pred = (lane & 1u) == 0u;
            auto odd_pred = (lane & 1u) != 0u;
            auto even_mask = warp_active_bit_mask(even_pred);
            auto odd_mask = warp_active_bit_mask(odd_pred);
            auto mask = make_uint4(
                ite(even_pred, even_mask.x, odd_mask.x),
                ite(even_pred, even_mask.y, odd_mask.y),
                ite(even_pred, even_mask.z, odd_mask.z),
                ite(even_pred, even_mask.w, odd_mask.w));
            auto value = (lane % 5u) + 1u;
            auto bits = (lane * 0x9e3779b1u) ^ (lane << 5u);
            auto pred = (lane % 3u) == 1u;
            auto base = slot * 6u;
            out.write(base + 0u, warp_multi_prefix_sum(value, mask));
            out.write(base + 1u, warp_multi_prefix_product(value, mask));
            out.write(base + 2u, warp_multi_prefix_bit_and(bits, mask));
            out.write(base + 3u, warp_multi_prefix_bit_or(bits, mask));
            out.write(base + 4u, warp_multi_prefix_bit_xor(bits, mask));
            out.write(base + 5u, warp_multi_prefix_count_bits(pred, mask));
        };
        auto dense_shader = device.compile(dense_kernel);
        copy_sentinel_u32(stream, output, host);
        stream << dense_shader(output).dispatch(cfg.block_threads)
               << output.copy_to(luisa::span{host})
               << synchronize();
        uint32_t mismatches = 0u;
        for (auto s = 0u; s < cfg.subgroups_per_block; ++s) {
            for (auto lane = 0u; lane < warp_size; ++lane) {
                auto slot = s * warp_size + lane;
                auto base = slot * field_count;
                auto parity = lane & 1u;
                uint32_t expected_sum = 0u;
                uint32_t expected_product = 1u;
                uint32_t expected_and = ~0u;
                uint32_t expected_or = 0u;
                uint32_t expected_xor = 0u;
                uint32_t expected_count = 0u;
                for (auto j = 0u; j < lane; ++j) {
                    if ((j & 1u) != parity) { continue; }
                    auto v = value_of(j);
                    auto b = bits_of(j);
                    expected_sum += v;
                    expected_product *= v;
                    expected_and &= b;
                    expected_or |= b;
                    expected_xor ^= b;
                    expected_count += pred_of(j) ? 1u : 0u;
                }
                check_u32_eq(host[base + 0u], expected_sum, lane,
                             "multi_prefix_sum", test_name, mismatches);
                check_u32_eq(host[base + 1u], expected_product, lane,
                             "multi_prefix_product", test_name, mismatches);
                check_u32_eq(host[base + 2u], expected_and, lane,
                             "multi_prefix_bit_and", test_name, mismatches);
                check_u32_eq(host[base + 3u], expected_or, lane,
                             "multi_prefix_bit_or", test_name, mismatches);
                check_u32_eq(host[base + 4u], expected_xor, lane,
                             "multi_prefix_bit_xor", test_name, mismatches);
                check_u32_eq(host[base + 5u], expected_count, lane,
                             "multi_prefix_count_bits", test_name, mismatches);
            }
        }
        expect(mismatches == 0u) << test_name << " dense";
    }
    if (warp_size >= 4u) { run_case("sparse", true); }
}

template<uint32_t ClusterSize>
void test_clustered_size(Device &device, const WarpConfig &cfg) {
    LUISA_ASSERT(ClusterSize <= cfg.warp_size,
                 "clustered size {} exceeds warp size {}", ClusterSize, cfg.warp_size);
    constexpr auto test_name = "warp_clustered";
    auto warp_size = cfg.warp_size;
    constexpr uint32_t field_count = 14u;
    auto capacity = cfg.slot_capacity;
    auto output = device.create_buffer<uint>(capacity * field_count);
    luisa::vector<uint> host(output.size(), sentinel_u32);
    auto stream = device.create_stream();
    copy_sentinel_u32(stream, output, host);

    auto value_of = [](uint32_t lane) noexcept { return (lane % 7u) + 1u; };
    auto bits_of = [](uint32_t lane) noexcept {
        return (lane * 0x9e3779b1u) ^ (lane << 5u);
    };
    Kernel1D kernel = [block_threads = cfg.block_threads, warp_size](
                          BufferUInt out) noexcept {
        set_block_size(block_threads, 1u, 1u);
        auto lane = warp_lane_id();
        auto slot = subgroup_id() * static_cast<uint>(warp_size) + lane;
        auto value = (lane % 7u) + 1u;
        auto bits = (lane * 0x9e3779b1u) ^ (lane << 5u);
        auto write_ops = [&](auto base) noexcept {
            out.write(base + 0u, warp_clustered_sum(value, ClusterSize));
            out.write(base + 1u, warp_clustered_product(value, ClusterSize));
            out.write(base + 2u, warp_clustered_min(value, ClusterSize));
            out.write(base + 3u, warp_clustered_max(value, ClusterSize));
            out.write(base + 4u, warp_clustered_bit_and(bits, ClusterSize));
            out.write(base + 5u, warp_clustered_bit_or(bits, ClusterSize));
            out.write(base + 6u, warp_clustered_bit_xor(bits, ClusterSize));
        };
        write_ops(slot * 14u);
        $if ((lane % 3u) != 0u) {
            write_ops(slot * 14u + 7u);
        };
    };
    auto shader = device.compile(kernel);
    stream << shader(output).dispatch(cfg.block_threads)
           << output.copy_to(luisa::span{host})
           << synchronize();

    auto check_cluster = [&](uint32_t lane, uint32_t base, bool sparse,
                             const char *label, uint32_t &mismatches) {
        auto cluster_base = lane & ~(ClusterSize - 1u);
        auto predicate = [&](uint32_t j) noexcept {
            return (j & ~(ClusterSize - 1u)) == cluster_base &&
                   (!sparse || (j % 3u) != 0u);
        };
        uint32_t expected_sum = 0u;
        uint32_t expected_product = 1u;
        uint32_t expected_min = std::numeric_limits<uint32_t>::max();
        uint32_t expected_max = 0u;
        uint32_t expected_and = ~0u;
        uint32_t expected_or = 0u;
        uint32_t expected_xor = 0u;
        for (auto j = 0u; j < warp_size; ++j) {
            if (!predicate(j)) { continue; }
            auto v = value_of(j);
            auto b = bits_of(j);
            expected_sum += v;
            expected_product *= v;
            expected_min = std::min(expected_min, v);
            expected_max = std::max(expected_max, v);
            expected_and &= b;
            expected_or |= b;
            expected_xor ^= b;
        }
        check_u32_eq(host[base + 0u], expected_sum, lane,
                     "clustered_sum", label, mismatches);
        check_u32_eq(host[base + 1u], expected_product, lane,
                     "clustered_product", label, mismatches);
        check_u32_eq(host[base + 2u], expected_min, lane,
                     "clustered_min", label, mismatches);
        check_u32_eq(host[base + 3u], expected_max, lane,
                     "clustered_max", label, mismatches);
        check_u32_eq(host[base + 4u], expected_and, lane,
                     "clustered_bit_and", label, mismatches);
        check_u32_eq(host[base + 5u], expected_or, lane,
                     "clustered_bit_or", label, mismatches);
        check_u32_eq(host[base + 6u], expected_xor, lane,
                     "clustered_bit_xor", label, mismatches);
    };

    for (auto sparse : {false, true}) {
        if (sparse && warp_size < 4u) { continue; }
        auto label = sparse ? "sparse" : "dense";
        auto full_label = std::string{test_name} + "_" + std::to_string(ClusterSize) + "_" + label;
        uint32_t mismatches = 0u;
        for (auto s = 0u; s < cfg.subgroups_per_block; ++s) {
            for (auto lane = 0u; lane < warp_size; ++lane) {
                auto slot = s * warp_size + lane;
                check_cluster(lane, slot * field_count, false, full_label.c_str(), mismatches);
                if (sparse) {
                    if ((lane % 3u) == 0u) {
                        for (auto field = 7u; field < field_count; ++field) {
                            check_u32_eq(host[slot * field_count + field], sentinel_u32,
                                         lane, "inactive sparse clustered field",
                                         full_label.c_str(), mismatches);
                        }
                    } else {
                        check_cluster(lane, slot * field_count + 7u, true,
                                      full_label.c_str(), mismatches);
                    }
                }
            }
        }
        expect(mismatches == 0u) << full_label;
    }
}

void test_clustered_reductions(Device &device, const WarpConfig &cfg) {
    if (cfg.warp_size >= 1u) { test_clustered_size<1u>(device, cfg); }
    if (cfg.warp_size >= 2u) { test_clustered_size<2u>(device, cfg); }
    if (cfg.warp_size >= 4u) { test_clustered_size<4u>(device, cfg); }
    if (cfg.warp_size >= 8u) { test_clustered_size<8u>(device, cfg); }
    if (cfg.warp_size >= 16u) { test_clustered_size<16u>(device, cfg); }
    if (cfg.warp_size >= 32u) { test_clustered_size<32u>(device, cfg); }
}

void test_quad_ops(Device &device, const SubgroupCapabilities &caps,
                   const WarpConfig &cfg) {
    if (cfg.warp_size < 4u || (cfg.warp_size % 4u) != 0u) {
        LUISA_INFO("[quad_ops] skipped: warp size {} is not a multiple of 4",
                   cfg.warp_size);
        return;
    }
    constexpr auto test_name = "quad_ops";
    auto warp_size = cfg.warp_size;
    constexpr uint32_t field_count = 13u;
    auto capacity = cfg.slot_capacity;
    auto output = device.create_buffer<uint>(capacity * field_count);
    luisa::vector<uint> host(output.size(), sentinel_u32);
    auto stream = device.create_stream();
    copy_sentinel_u32(stream, output, host);

    auto value_of = [](uint32_t lane) noexcept { return lane * 13u + 7u; };
    Kernel1D kernel = [block_threads = cfg.block_threads, warp_size](
                          BufferUInt out) noexcept {
        set_block_size(block_threads, 1u, 1u);
        auto lane = warp_lane_id();
        auto slot = subgroup_id() * static_cast<uint>(warp_size) + lane;
        auto value = lane * 13u + 7u;
        auto pred_true = def(true);
        auto pred_false = def(false);
        auto pred_parity = (lane & 1u) == 0u;
        auto base = slot * 13u;
        out.write(base + 0u, quad_read_lane_at(value, 0u));
        out.write(base + 1u, quad_read_lane_at(value, 1u));
        out.write(base + 2u, quad_read_lane_at(value, 2u));
        out.write(base + 3u, quad_read_lane_at(value, 3u));
        out.write(base + 4u, quad_swap_x(value));
        out.write(base + 5u, quad_swap_y(value));
        out.write(base + 6u, quad_swap_diagonal(value));
        out.write(base + 7u, cast<uint>(quad_all(pred_true)));
        out.write(base + 8u, cast<uint>(quad_any(pred_true)));
        out.write(base + 9u, cast<uint>(quad_all(pred_false)));
        out.write(base + 10u, cast<uint>(quad_any(pred_false)));
        out.write(base + 11u, cast<uint>(quad_all(pred_parity)));
        out.write(base + 12u, cast<uint>(quad_any(pred_parity)));
    };
    auto shader = device.compile(kernel);
    stream << shader(output).dispatch(cfg.block_threads)
           << output.copy_to(luisa::span{host})
           << synchronize();

    auto expected_quad_vote = [](uint32_t lane, uint32_t pred_kind) noexcept {
        auto quad_base = lane & ~3u;
        uint32_t active_mask = 0u;
        uint32_t vote_mask = 0u;
        for (auto j = 0u; j < 4u; ++j) {
            auto l = quad_base + j;
            active_mask |= 1u << j;
            auto pred = pred_kind == 0u ? true :
                        (pred_kind == 1u ? false : (l & 1u) == 0u);
            if (pred) { vote_mask |= 1u << j; }
        }
        return std::array<uint32_t, 2u>{
            (vote_mask & active_mask) == active_mask ? 1u : 0u,
            (vote_mask & active_mask) != 0u ? 1u : 0u};
    };

    uint32_t mismatches = 0u;
    for (auto s = 0u; s < cfg.subgroups_per_block; ++s) {
        for (auto lane = 0u; lane < warp_size; ++lane) {
            auto slot = s * warp_size + lane;
            auto base = slot * field_count;
            auto quad_base = lane & ~3u;
            for (auto l = 0u; l < 4u; ++l) {
                check_u32_eq(host[base + l], value_of(quad_base | l), lane,
                             "quad_read_lane_at", test_name, mismatches);
            }
            check_u32_eq(host[base + 4u], value_of(lane ^ 1u), lane,
                         "quad_swap_x", test_name, mismatches);
            check_u32_eq(host[base + 5u], value_of(lane ^ 2u), lane,
                         "quad_swap_y", test_name, mismatches);
            check_u32_eq(host[base + 6u], value_of(lane ^ 3u), lane,
                         "quad_swap_diagonal", test_name, mismatches);
            auto vote_true = expected_quad_vote(lane, 0u);
            auto vote_false = expected_quad_vote(lane, 1u);
            auto vote_parity = expected_quad_vote(lane, 2u);
            check_u32_eq(host[base + 7u], vote_true[0], lane,
                         "quad_all(true)", test_name, mismatches);
            check_u32_eq(host[base + 8u], vote_true[1], lane,
                         "quad_any(true)", test_name, mismatches);
            check_u32_eq(host[base + 9u], vote_false[0], lane,
                         "quad_all(false)", test_name, mismatches);
            check_u32_eq(host[base + 10u], vote_false[1], lane,
                         "quad_any(false)", test_name, mismatches);
            check_u32_eq(host[base + 11u], vote_parity[0], lane,
                         "quad_all(parity)", test_name, mismatches);
            check_u32_eq(host[base + 12u], vote_parity[1], lane,
                         "quad_any(parity)", test_name, mismatches);
        }
    }
    expect(mismatches == 0u) << test_name << " dense";

    // Sparse quad vote: only active lanes of each quad participate.
    auto backend = std::string{device.backend_name().data(), device.backend_name().size()};
    if (backend == "dx" &&
        !has_subgroup_feature(caps.features, SubgroupFeatureFlags::QuadVote)) {
        LUISA_INFO("[quad_ops] sparse quad vote skipped: DX wave fallback lacks "
                   "native active-lane quad vote");
        return;
    }
    constexpr uint32_t sparse_field_count = 6u;
    auto sparse_output = device.create_buffer<uint>(capacity * sparse_field_count);
    luisa::vector<uint> sparse_host(sparse_output.size(), sentinel_u32);
    copy_sentinel_u32(stream, sparse_output, sparse_host);
    Kernel1D sparse_kernel = [block_threads = cfg.block_threads, warp_size](
                                 BufferUInt out) noexcept {
        set_block_size(block_threads, 1u, 1u);
        auto lane = warp_lane_id();
        auto slot = subgroup_id() * static_cast<uint>(warp_size) + lane;
        $if ((lane % 3u) != 0u) {
            auto pred_true = def(true);
            auto pred_false = def(false);
            auto pred_parity = (lane & 1u) == 0u;
            auto base = slot * 6u;
            out.write(base + 0u, cast<uint>(quad_all(pred_true)));
            out.write(base + 1u, cast<uint>(quad_any(pred_true)));
            out.write(base + 2u, cast<uint>(quad_all(pred_false)));
            out.write(base + 3u, cast<uint>(quad_any(pred_false)));
            out.write(base + 4u, cast<uint>(quad_all(pred_parity)));
            out.write(base + 5u, cast<uint>(quad_any(pred_parity)));
        };
    };
    auto sparse_shader = device.compile(sparse_kernel);
    stream << sparse_shader(sparse_output).dispatch(cfg.block_threads)
           << sparse_output.copy_to(luisa::span{sparse_host})
           << synchronize();

    auto expected_sparse_quad_vote = [](uint32_t lane, uint32_t pred_kind) noexcept {
        auto quad_base = lane & ~3u;
        auto any_active = false;
        auto all_true = true;
        auto any_true = false;
        for (auto j = 0u; j < 4u; ++j) {
            auto l = quad_base + j;
            if ((l % 3u) == 0u) { continue; }
            any_active = true;
            auto pred = pred_kind == 0u ? true :
                        (pred_kind == 1u ? false : (l & 1u) == 0u);
            all_true &= pred;
            any_true |= pred;
        }
        return std::array<uint32_t, 2u>{
            (any_active && all_true) ? 1u : 0u,
            (any_active && any_true) ? 1u : 0u};
    };
    uint32_t sparse_mismatches = 0u;
    for (auto s = 0u; s < cfg.subgroups_per_block; ++s) {
        for (auto lane = 0u; lane < warp_size; ++lane) {
            auto slot = s * warp_size + lane;
            auto base = slot * sparse_field_count;
            if ((lane % 3u) == 0u) {
                for (auto field = 0u; field < sparse_field_count; ++field) {
                    check_u32_eq(sparse_host[base + field], sentinel_u32, lane,
                                 "inactive sparse quad field", test_name, sparse_mismatches);
                }
                continue;
            }
            auto vote_true = expected_sparse_quad_vote(lane, 0u);
            auto vote_false = expected_sparse_quad_vote(lane, 1u);
            auto vote_parity = expected_sparse_quad_vote(lane, 2u);
            check_u32_eq(sparse_host[base + 0u], vote_true[0], lane,
                         "sparse quad_all(true)", test_name, sparse_mismatches);
            check_u32_eq(sparse_host[base + 1u], vote_true[1], lane,
                         "sparse quad_any(true)", test_name, sparse_mismatches);
            check_u32_eq(sparse_host[base + 2u], vote_false[0], lane,
                         "sparse quad_all(false)", test_name, sparse_mismatches);
            check_u32_eq(sparse_host[base + 3u], vote_false[1], lane,
                         "sparse quad_any(false)", test_name, sparse_mismatches);
            check_u32_eq(sparse_host[base + 4u], vote_parity[0], lane,
                         "sparse quad_all(parity)", test_name, sparse_mismatches);
            check_u32_eq(sparse_host[base + 5u], vote_parity[1], lane,
                         "sparse quad_any(parity)", test_name, sparse_mismatches);
        }
    }
    expect(sparse_mismatches == 0u) << test_name << " sparse";
}

void test_warp_rotate(Device &device, const WarpConfig &cfg) {
    constexpr auto test_name = "warp_rotate";
    auto warp_size = cfg.warp_size;
    auto capacity = cfg.slot_capacity;
    auto output = device.create_buffer<uint>(capacity);
    auto float_output = device.create_buffer<float>(capacity);
    luisa::vector<uint> host(capacity, sentinel_u32);
    luisa::vector<float> float_host(capacity, sentinel_f32);
    auto stream = device.create_stream();
    copy_sentinel_u32(stream, output, host);
    stream << float_output.copy_from(luisa::span{float_host});

    auto value_of = [](uint32_t lane) noexcept { return lane * 3u + 7u; };
    auto check_unclustered = [&](uint32_t delta) {
        Kernel1D kernel = [block_threads = cfg.block_threads, warp_size](
                              BufferUInt out, BufferFloat fout, UInt d) noexcept {
            set_block_size(block_threads, 1u, 1u);
            auto lane = warp_lane_id();
            auto slot = subgroup_id() * static_cast<uint>(warp_size) + lane;
            auto value = lane * 3u + 7u;
            out.write(slot, warp_rotate(value, d));
            fout.write(slot, warp_rotate(cast<float>(value), d));
        };
        auto shader = device.compile(kernel);
        stream << shader(output, float_output, delta).dispatch(cfg.block_threads)
               << output.copy_to(luisa::span{host})
               << float_output.copy_to(luisa::span{float_host})
               << synchronize();
        uint32_t mismatches = 0u;
        for (auto s = 0u; s < cfg.subgroups_per_block; ++s) {
            for (auto lane = 0u; lane < warp_size; ++lane) {
                auto slot = s * warp_size + lane;
                auto src = (lane + delta) % warp_size;
                check_u32_eq(host[slot], value_of(src), lane,
                             "warp_rotate uint", test_name, mismatches);
                check_f32_eq(float_host[slot],
                             static_cast<float>(value_of(src)), lane,
                             "warp_rotate float", test_name, mismatches);
            }
        }
        expect(mismatches == 0u) << test_name << " unclustered delta=" << delta;
    };
    for (auto delta : std::array{0u, 1u, 3u, warp_size - 1u}) {
        check_unclustered(delta);
    }

    auto check_clustered = [&](auto cluster_tag, uint32_t delta) {
        constexpr uint32_t cluster_size = decltype(cluster_tag)::value;
        if (warp_size < cluster_size) { return; }
        Kernel1D kernel = [block_threads = cfg.block_threads, warp_size,
                           cluster_size](
                              BufferUInt out, BufferFloat fout, UInt d) noexcept {
            set_block_size(block_threads, 1u, 1u);
            auto lane = warp_lane_id();
            auto slot = subgroup_id() * static_cast<uint>(warp_size) + lane;
            auto value = lane * 3u + 7u;
            out.write(slot, warp_rotate(value, d, cluster_size));
            fout.write(slot, warp_rotate(cast<float>(value), d, cluster_size));
        };
        auto shader = device.compile(kernel);
        stream << shader(output, float_output, delta).dispatch(cfg.block_threads)
               << output.copy_to(luisa::span{host})
               << float_output.copy_to(luisa::span{float_host})
               << synchronize();
        uint32_t mismatches = 0u;
        for (auto s = 0u; s < cfg.subgroups_per_block; ++s) {
            for (auto lane = 0u; lane < warp_size; ++lane) {
                auto slot = s * warp_size + lane;
                auto base = lane & ~(cluster_size - 1u);
                auto src = base | ((lane + delta) & (cluster_size - 1u));
                check_u32_eq(host[slot], value_of(src), lane,
                             "warp_rotate clustered uint", test_name, mismatches);
                check_f32_eq(float_host[slot],
                             static_cast<float>(value_of(src)), lane,
                             "warp_rotate clustered float", test_name, mismatches);
            }
        }
        expect(mismatches == 0u)
            << test_name << " clustered" << cluster_size << " delta=" << delta;
    };
    for (auto delta : std::array{0u, 1u, 3u}) {
        check_clustered(std::integral_constant<uint32_t, 4u>{}, delta);
        check_clustered(std::integral_constant<uint32_t, 8u>{}, delta);
    }
}

template<typename T>
[[nodiscard]] uint64_t integral_bits(T value) noexcept {
    if constexpr (std::is_signed_v<T>) {
        return static_cast<uint64_t>(static_cast<int64_t>(value));
    } else {
        return static_cast<uint64_t>(value);
    }
}

template<typename T>
void test_integral_scalar_extended(Device &device, const WarpConfig &cfg,
                                   const char *type_name, T neg_extreme, T pos_extreme) {
    constexpr auto is_signed = std::is_signed_v<T>;
    auto full_name = std::string{"extended_scalar_"} + type_name;
    auto warp_size = cfg.warp_size;
    constexpr uint32_t field_count = 12u;
    auto capacity = cfg.slot_capacity;
    auto output = device.create_buffer<T>(capacity * field_count);
    luisa::vector<T> host(output.size(), T{});
    auto stream = device.create_stream();
    auto xor_mask = warp_size > 1u ? 1u : 0u;

    Kernel1D kernel = [=](BufferVar<T> out) noexcept {
        set_block_size(cfg.block_threads, 1u, 1u);
        auto lane = warp_lane_id();
        auto slot = subgroup_id() * static_cast<uint>(warp_size) + lane;
        auto small_bits = lane % 3u;
        auto fallback = cast<T>(small_bits);
        auto v_extreme = ite(lane == 0u, def<T>(neg_extreme),
                             ite(lane == 1u, def<T>(pos_extreme), fallback));
        auto v_small = [&]() noexcept {
            if constexpr (is_signed) {
                return cast<T>(cast<int>(small_bits) - 1);
            } else {
                return cast<T>(small_bits);
            }
        }();
        auto v_prod = [&]() noexcept {
            if constexpr (is_signed) {
                return ite((lane & 1u) != 0u,
                           def<T>(static_cast<T>(1)),
                           def<T>(static_cast<T>(-1)));
            } else {
                return ite((lane & 1u) != 0u,
                           def<T>(static_cast<T>(2)),
                           def<T>(static_cast<T>(1)));
            }
        }();
        auto v_bits = cast<T>(lane * 37u + 11u);
        auto base = slot * 12u;
        out.write(base + 0u, warp_active_sum(v_small));
        out.write(base + 1u, warp_active_product(v_prod));
        out.write(base + 2u, warp_active_min(v_extreme));
        out.write(base + 3u, warp_active_max(v_extreme));
        out.write(base + 4u, warp_active_bit_and(v_bits));
        out.write(base + 5u, warp_active_bit_or(v_bits));
        out.write(base + 6u, warp_active_bit_xor(v_bits));
        out.write(base + 7u, warp_broadcast(v_extreme, 0u));
        out.write(base + 8u, warp_shuffle_xor(v_extreme, xor_mask));
        out.write(base + 9u, warp_read_lane(v_extreme, (lane + 1u) % static_cast<uint>(warp_size)));
        out.write(base + 10u, warp_prefix_sum_inclusive(v_small));
        out.write(base + 11u, warp_prefix_product_inclusive(v_prod));
    };
    auto shader = device.compile(kernel);
    stream << shader(output).dispatch(cfg.block_threads)
           << output.copy_to(luisa::span{host})
           << synchronize();

    auto host_extreme = [&](uint32_t lane) noexcept -> T {
        if (lane == 0u) { return neg_extreme; }
        if (lane == 1u) { return pos_extreme; }
        return static_cast<T>(lane % 3u);
    };
    auto host_small = [&](uint32_t lane) noexcept -> T {
        if constexpr (is_signed) {
            return static_cast<T>(static_cast<int>(lane % 3u) - 1);
        } else {
            return static_cast<T>(lane % 3u);
        }
    };
    auto host_prod = [&](uint32_t lane) noexcept -> T {
        if constexpr (is_signed) {
            return (lane & 1u) != 0u ? static_cast<T>(1) : static_cast<T>(-1);
        } else {
            return (lane & 1u) != 0u ? static_cast<T>(2) : static_cast<T>(1);
        }
    };
    auto host_bits = [&](uint32_t lane) noexcept -> T {
        return static_cast<T>(lane * 37u + 11u);
    };

    uint32_t mismatches = 0u;
    for (auto s = 0u; s < cfg.subgroups_per_block; ++s) {
        for (auto lane = 0u; lane < warp_size; ++lane) {
            auto slot = s * warp_size + lane;
            auto base = slot * field_count;
            int64_t sum_small = 0;
            int64_t min_value = std::numeric_limits<int64_t>::max();
            int64_t max_value = std::numeric_limits<int64_t>::min();
            int64_t signed_product = 1;
            uint64_t product_bits = 1u;
            using UnsignedT = std::make_unsigned_t<T>;
            UnsignedT bit_and = ~UnsignedT{0u};
            UnsignedT bit_or = 0u;
            UnsignedT bit_xor = 0u;
            int64_t prefix_sum = 0;
            int64_t prefix_signed_product = 1;
            uint64_t prefix_product_bits = 1u;
            for (auto j = 0u; j < warp_size; ++j) {
                auto small = host_small(j);
                auto product = host_prod(j);
                auto extreme = host_extreme(j);
                auto bits = host_bits(j);
                auto widened = static_cast<int64_t>(small);
                sum_small += widened;
                auto ewide = static_cast<int64_t>(extreme);
                min_value = std::min(min_value, ewide);
                max_value = std::max(max_value, ewide);
                if constexpr (is_signed) {
                    signed_product *= static_cast<int64_t>(product);
                } else {
                    product_bits = static_cast<uint64_t>(
                        static_cast<UnsignedT>(static_cast<UnsignedT>(product_bits) *
                                               static_cast<UnsignedT>(product)));
                }
                bit_and &= static_cast<UnsignedT>(bits);
                bit_or |= static_cast<UnsignedT>(bits);
                bit_xor ^= static_cast<UnsignedT>(bits);
                if (j <= lane) {
                    prefix_sum += widened;
                    if constexpr (is_signed) {
                        prefix_signed_product *= static_cast<int64_t>(product);
                    } else {
                        prefix_product_bits = static_cast<uint64_t>(
                            static_cast<UnsignedT>(static_cast<UnsignedT>(prefix_product_bits) *
                                                   static_cast<UnsignedT>(product)));
                    }
                }
            }
            auto expected_sum = static_cast<T>(sum_small);
            auto expected_product = [&]() noexcept {
                if constexpr (is_signed) {
                    return static_cast<T>(signed_product);
                } else {
                    return static_cast<T>(static_cast<UnsignedT>(product_bits));
                }
            }();
            auto expected_min = static_cast<T>(min_value);
            auto expected_max = static_cast<T>(max_value);
            auto expected_and = static_cast<T>(bit_and);
            auto expected_or = static_cast<T>(bit_or);
            auto expected_xor = static_cast<T>(bit_xor);
            auto expected_broadcast = host_extreme(0u);
            auto xor_src = lane ^ xor_mask;
            auto expected_shuffle = host_extreme(xor_src);
            auto expected_read = host_extreme((lane + 1u) % warp_size);
            auto expected_prefix_sum = static_cast<T>(prefix_sum);
            auto expected_prefix_product = [&]() noexcept {
                if constexpr (is_signed) {
                    return static_cast<T>(prefix_signed_product);
                } else {
                    return static_cast<T>(static_cast<UnsignedT>(prefix_product_bits));
                }
            }();
            check_u64_eq(integral_bits(host[base + 0u]), integral_bits(expected_sum),
                         lane, "active_sum", full_name.c_str(), mismatches);
            check_u64_eq(integral_bits(host[base + 1u]), integral_bits(expected_product),
                         lane, "active_product", full_name.c_str(), mismatches);
            check_u64_eq(integral_bits(host[base + 2u]), integral_bits(expected_min),
                         lane, "active_min", full_name.c_str(), mismatches);
            check_u64_eq(integral_bits(host[base + 3u]), integral_bits(expected_max),
                         lane, "active_max", full_name.c_str(), mismatches);
            check_u64_eq(integral_bits(host[base + 4u]), integral_bits(expected_and),
                         lane, "active_bit_and", full_name.c_str(), mismatches);
            check_u64_eq(integral_bits(host[base + 5u]), integral_bits(expected_or),
                         lane, "active_bit_or", full_name.c_str(), mismatches);
            check_u64_eq(integral_bits(host[base + 6u]), integral_bits(expected_xor),
                         lane, "active_bit_xor", full_name.c_str(), mismatches);
            check_u64_eq(integral_bits(host[base + 7u]), integral_bits(expected_broadcast),
                         lane, "broadcast", full_name.c_str(), mismatches);
            check_u64_eq(integral_bits(host[base + 8u]), integral_bits(expected_shuffle),
                         lane, "shuffle_xor", full_name.c_str(), mismatches);
            check_u64_eq(integral_bits(host[base + 9u]), integral_bits(expected_read),
                         lane, "read_lane", full_name.c_str(), mismatches);
            check_u64_eq(integral_bits(host[base + 10u]), integral_bits(expected_prefix_sum),
                         lane, "prefix_sum_inclusive", full_name.c_str(), mismatches);
            check_u64_eq(integral_bits(host[base + 11u]), integral_bits(expected_prefix_product),
                         lane, "prefix_product_inclusive", full_name.c_str(), mismatches);
        }
    }
    expect(mismatches == 0u) << full_name;
}

template<typename T>
void test_real_scalar_extended(Device &device, const WarpConfig &cfg,
                               const char *type_name, float neg_extreme, float pos_extreme) {
    auto full_name = std::string{"extended_scalar_"} + type_name;
    auto warp_size = cfg.warp_size;
    constexpr uint32_t field_count = 9u;
    auto capacity = cfg.slot_capacity;
    auto output = device.create_buffer<T>(capacity * field_count);
    luisa::vector<T> host(output.size());
    auto stream = device.create_stream();
    auto xor_mask = warp_size > 1u ? 1u : 0u;
    auto neg_value = static_cast<T>(neg_extreme);
    auto pos_value = static_cast<T>(pos_extreme);
    auto one_value = static_cast<T>(1.0f);
    auto neg_one_value = static_cast<T>(-1.0f);
    auto quarter_value = static_cast<T>(0.25f);

    Kernel1D kernel = [=](BufferVar<T> out) noexcept {
        set_block_size(cfg.block_threads, 1u, 1u);
        auto lane = warp_lane_id();
        auto slot = subgroup_id() * static_cast<uint>(warp_size) + lane;
        auto extreme = ite(lane == 0u, def<T>(neg_value),
                           ite(lane == 1u, def<T>(pos_value), def<T>(quarter_value)));
        auto small = cast<T>(cast<float>(lane % 3u) * 0.5f - 0.5f);
        auto product = ite((lane & 1u) != 0u, def<T>(one_value), def<T>(neg_one_value));
        auto base = slot * 9u;
        out.write(base + 0u, warp_active_sum(small));
        out.write(base + 1u, warp_active_product(product));
        out.write(base + 2u, warp_active_min(extreme));
        out.write(base + 3u, warp_active_max(extreme));
        out.write(base + 4u, warp_broadcast(extreme, 0u));
        out.write(base + 5u, warp_shuffle_xor(extreme, xor_mask));
        out.write(base + 6u, warp_read_lane(extreme, (lane + 1u) % static_cast<uint>(warp_size)));
        out.write(base + 7u, warp_prefix_sum_inclusive(small));
        out.write(base + 8u, warp_prefix_product_inclusive(product));
    };
    auto shader = device.compile(kernel);
    stream << shader(output).dispatch(cfg.block_threads)
           << output.copy_to(luisa::span{host})
           << synchronize();

    auto host_extreme = [&](uint32_t lane) noexcept -> float {
        if (lane == 0u) { return neg_extreme; }
        if (lane == 1u) { return pos_extreme; }
        return 0.25f;
    };
    auto host_small = [](uint32_t lane) noexcept -> float {
        return static_cast<float>(lane % 3u) * 0.5f - 0.5f;
    };
    auto host_product = [](uint32_t lane) noexcept -> float {
        return (lane & 1u) != 0u ? 1.0f : -1.0f;
    };

    uint32_t mismatches = 0u;
    for (auto s = 0u; s < cfg.subgroups_per_block; ++s) {
        for (auto lane = 0u; lane < warp_size; ++lane) {
            auto slot = s * warp_size + lane;
            auto base = slot * field_count;
            float sum_small = 0.0f;
            float min_value = std::numeric_limits<float>::infinity();
            float max_value = -std::numeric_limits<float>::infinity();
            float product = 1.0f;
            float prefix_sum = 0.0f;
            float prefix_product = 1.0f;
            for (auto j = 0u; j < warp_size; ++j) {
                auto small = host_small(j);
                auto extreme = host_extreme(j);
                sum_small += small;
                min_value = std::min(min_value, extreme);
                max_value = std::max(max_value, extreme);
                product *= host_product(j);
                if (j <= lane) {
                    prefix_sum += small;
                    prefix_product *= host_product(j);
                }
            }
            auto expected_shuffle = host_extreme(lane ^ xor_mask);
            auto expected_read = host_extreme((lane + 1u) % warp_size);
            check_f32_eq(static_cast<float>(host[base + 0u]), sum_small, lane,
                         "active_sum", full_name.c_str(), mismatches, 1e-3f);
            check_f32_eq(static_cast<float>(host[base + 1u]), product, lane,
                         "active_product", full_name.c_str(), mismatches, 1e-3f);
            check_f32_eq(static_cast<float>(host[base + 2u]), min_value, lane,
                         "active_min", full_name.c_str(), mismatches, 1e-3f);
            check_f32_eq(static_cast<float>(host[base + 3u]), max_value, lane,
                         "active_max", full_name.c_str(), mismatches, 1e-3f);
            check_f32_eq(static_cast<float>(host[base + 4u]), host_extreme(0u), lane,
                         "broadcast", full_name.c_str(), mismatches, 1e-3f);
            check_f32_eq(static_cast<float>(host[base + 5u]), expected_shuffle, lane,
                         "shuffle_xor", full_name.c_str(), mismatches, 1e-3f);
            check_f32_eq(static_cast<float>(host[base + 6u]), expected_read, lane,
                         "read_lane", full_name.c_str(), mismatches, 1e-3f);
            check_f32_eq(static_cast<float>(host[base + 7u]), prefix_sum, lane,
                         "prefix_sum_inclusive", full_name.c_str(), mismatches, 1e-3f);
            check_f32_eq(static_cast<float>(host[base + 8u]), prefix_product, lane,
                         "prefix_product_inclusive", full_name.c_str(), mismatches, 1e-3f);
        }
    }
    expect(mismatches == 0u) << full_name;
}

void test_extended_scalar_types(Device &device, const SubgroupCapabilities &caps,
                                const WarpConfig &cfg) {
    auto backend = std::string{device.backend_name().data(), device.backend_name().size()};
    // Native DXIL widens 8-bit integers to 32-bit even when the hardware does
    // not advertise SM 6.9 native 8-bit support, so run the emulated path too.
    auto int8_supported =
        has_subgroup_feature(caps.features, SubgroupFeatureFlags::ExtendedTypesInt8) ||
        backend == "dx";
    if (int8_supported) {
        test_integral_scalar_extended<int8_t>(
            device, cfg, "int8", static_cast<int8_t>(-128), static_cast<int8_t>(127));
        test_integral_scalar_extended<uint8_t>(
            device, cfg, "uint8", static_cast<uint8_t>(1), static_cast<uint8_t>(250));
    } else {
        LUISA_INFO("[extended_scalar_int8] skipped: capability not reported");
    }
    if (has_subgroup_feature(caps.features, SubgroupFeatureFlags::ExtendedTypesInt16)) {
        test_integral_scalar_extended<int16_t>(
            device, cfg, "short", static_cast<int16_t>(-32768), static_cast<int16_t>(32767));
        test_integral_scalar_extended<uint16_t>(
            device, cfg, "ushort", static_cast<uint16_t>(7), static_cast<uint16_t>(65000));
    } else {
        LUISA_INFO("[extended_scalar_int16] skipped: capability not reported");
    }
    if (has_subgroup_feature(caps.features, SubgroupFeatureFlags::ExtendedTypesInt64)) {
        test_integral_scalar_extended<slong>(
            device, cfg, "slong",
            static_cast<slong>(-9000000000ll), static_cast<slong>(9000000000ll));
        test_integral_scalar_extended<luisa::ulong>(
            device, cfg, "ulong", static_cast<luisa::ulong>(3ull), static_cast<luisa::ulong>(9000000000ull));
    } else {
        LUISA_INFO("[extended_scalar_int64] skipped: capability not reported");
    }
    // int32/uint32/float are always representable.
    test_integral_scalar_extended<int>(
        device, cfg, "int",
        std::numeric_limits<int>::min(), std::numeric_limits<int>::max());
    test_integral_scalar_extended<uint>(
        device, cfg, "uint", 5u, std::numeric_limits<uint>::max());
    test_real_scalar_extended<float>(device, cfg, "float", -1.5f, 2.5f);
    if (has_subgroup_feature(caps.features, SubgroupFeatureFlags::ExtendedTypesFloat16)) {
        test_real_scalar_extended<half>(device, cfg, "half", -1.5f, 2.5f);
    } else {
        LUISA_INFO("[extended_scalar_half] skipped: capability not reported");
    }
    // bfloat16 is implemented on every non-Vulkan backend (natively or by
    // widening to fp32). On Vulkan the native SPIR-V route needs the negotiated
    // extended-type bit and Int16 for bit-preserving payload moves; on DX the
    // payload uses the native 16-bit register image.
    auto bfloat16_supported =
        backend == "dx" ?
            has_subgroup_feature(caps.features, SubgroupFeatureFlags::ExtendedTypesInt16) :
        backend == "vk" ?
            (has_subgroup_feature(caps.features, SubgroupFeatureFlags::ExtendedTypesBFloat16) &&
             has_subgroup_feature(caps.features, SubgroupFeatureFlags::ExtendedTypesInt16)) :
            true;
    if (bfloat16_supported) {
        test_real_scalar_extended<bfloat16>(device, cfg, "bfloat16", -1.5f, 2.5f);
    } else {
        LUISA_INFO("[extended_scalar_bfloat16] skipped: capability not reported");
    }
}

template<typename VecType, typename ElemType>
void test_packed_vec3_ops(Device &device, const WarpConfig &cfg, const char *type_name) {
    auto full_name = std::string{"packed_vec3_"} + type_name;
    auto capacity = cfg.slot_capacity;
    auto warp_size = cfg.warp_size;
    constexpr uint32_t field_count = 4u;
    auto output = device.create_buffer<VecType>(capacity * field_count);
    luisa::vector<VecType> host(output.size());
    auto stream = device.create_stream();

    auto make_value = [](UInt l) noexcept {
        if constexpr (std::is_same_v<ElemType, short>) {
            auto lf = cast<int>(l);
            return make_short3(cast<short>(lf * 3 + 11),
                               cast<short>(-(lf * 5 + 2)),
                               cast<short>(lf % 7 - 3));
        } else if constexpr (std::is_same_v<ElemType, ushort>) {
            auto lf = cast<uint>(l);
            return make_ushort3(cast<ushort>(lf * 7u + 21u),
                                cast<ushort>(65535u - lf),
                                cast<ushort>(lf * 2u + 23u));
        } else {
            auto lf = cast<float>(l);
            return make_half3(cast<half>(lf + 1.5f),
                              cast<half>(lf + 2.5f),
                              cast<half>(lf + 3.5f));
        }
    };
    Kernel1D kernel = [make_value, block_threads = cfg.block_threads, warp_size](
                          BufferVar<VecType> out, UInt src_lane, UInt xor_mask) noexcept {
        set_block_size(block_threads, 1u, 1u);
        auto lane = warp_lane_id();
        auto slot = subgroup_id() * static_cast<uint>(warp_size) + lane;
        auto value = make_value(lane);
        auto base = slot * 4u;
        out.write(base + 0u, warp_read_lane(value, src_lane));
        out.write(base + 1u, warp_broadcast(value, src_lane));
        out.write(base + 2u, warp_shuffle_xor(value, xor_mask));
        out.write(base + 3u, warp_read_first_active_lane(value));
    };
    auto shader = device.compile(kernel);
    auto host_elem = [](uint32_t lane, uint32_t component) noexcept {
        if constexpr (std::is_same_v<ElemType, short>) {
            auto li = static_cast<int>(lane);
            switch (component) {
                case 0u: return static_cast<short>(li * 3 + 11);
                case 1u: return static_cast<short>(-(li * 5 + 2));
                default: return static_cast<short>(li % 7 - 3);
            }
        } else if constexpr (std::is_same_v<ElemType, ushort>) {
            auto lu = lane;
            switch (component) {
                case 0u: return static_cast<ushort>(lu * 7u + 21u);
                case 1u: return static_cast<ushort>(65535u - lu);
                default: return static_cast<ushort>(lu * 2u + 23u);
            }
        } else {
            auto lf = static_cast<float>(lane);
            return static_cast<ElemType>(lf + 1.5f + static_cast<float>(component));
        }
    };
    auto src_lanes = std::array{0u, warp_size - 1u, warp_size / 2u};
    auto xor_masks = std::array{warp_size > 1u ? 1u : 0u, warp_size > 3u ? 2u : (warp_size > 1u ? 1u : 0u)};
    uint32_t mismatches = 0u;
    for (auto src_lane : src_lanes) {
        for (auto xor_mask : xor_masks) {
            stream << shader(output, src_lane, xor_mask).dispatch(cfg.block_threads)
                   << output.copy_to(luisa::span{host})
                   << synchronize();
            auto compare_field = [&](uint32_t slot, uint32_t field, uint32_t src,
                                     const char *what) noexcept {
                auto &value = host[slot * field_count + field];
                auto comps = std::array{value.x, value.y, value.z};
                for (auto c = 0u; c < 3u; ++c) {
                    auto expected = host_elem(src, c);
                    if constexpr (std::is_same_v<ElemType, half>) {
                        check_f32_eq(static_cast<float>(comps[c]),
                                     static_cast<float>(expected), src,
                                     what, full_name.c_str(), mismatches, 1e-3f);
                    } else {
                        check_u64_eq(static_cast<uint64_t>(comps[c]),
                                     static_cast<uint64_t>(expected), src,
                                     what, full_name.c_str(), mismatches);
                    }
                }
            };
            for (auto s = 0u; s < cfg.subgroups_per_block; ++s) {
                for (auto lane = 0u; lane < warp_size; ++lane) {
                    auto slot = s * warp_size + lane;
                    compare_field(slot, 0u, src_lane, "read_lane");
                    compare_field(slot, 1u, src_lane, "broadcast");
                    compare_field(slot, 2u, lane ^ xor_mask, "shuffle_xor");
                    compare_field(slot, 3u, 0u, "read_first_active_lane");
                }
            }
        }
    }
    expect(mismatches == 0u) << full_name;
}

void test_vec64_ops(Device &device, const SubgroupCapabilities &caps,
                    const WarpConfig &cfg) {
    if (!has_subgroup_feature(caps.features, SubgroupFeatureFlags::ExtendedTypesInt64)) {
        LUISA_INFO("[extended_vec64] skipped: capability not reported");
        return;
    }
    constexpr auto test_name = "extended_vec64";
    auto capacity = cfg.slot_capacity;
    auto warp_size = cfg.warp_size;
    constexpr uint32_t slong_field_count = 6u;
    constexpr uint32_t ulong_field_count = 7u;
    auto slong_output = device.create_buffer<slong2>(capacity * slong_field_count);
    auto ulong_output = device.create_buffer<ulong2>(capacity * ulong_field_count);
    luisa::vector<slong2> slong_host(slong_output.size());
    luisa::vector<ulong2> ulong_host(ulong_output.size());
    auto stream = device.create_stream();
    auto xor_mask = warp_size > 1u ? 1u : 0u;

    Kernel1D kernel = [block_threads = cfg.block_threads, warp_size](
                          BufferSLong2 s_out, BufferULong2 u_out, UInt xor_mask_arg) noexcept {
        set_block_size(block_threads, 1u, 1u);
        auto lane = warp_lane_id();
        auto slot = subgroup_id() * static_cast<uint>(warp_size) + lane;
        auto li = cast<slong>(lane);
        auto sv = make_slong2(li + static_cast<slong>(1), -li - static_cast<slong>(2));
        auto uv = make_ulong2(cast<luisa::ulong>(lane * 3u + 5u),
                              cast<luisa::ulong>(lane * 7u + 1u));
        auto sbase = slot * 6u;
        s_out.write(sbase + 0u, warp_active_sum(sv));
        s_out.write(sbase + 1u, warp_active_min(sv));
        s_out.write(sbase + 2u, warp_active_max(sv));
        s_out.write(sbase + 3u, warp_broadcast(sv, 0u));
        s_out.write(sbase + 4u, warp_shuffle_xor(sv, xor_mask_arg));
        s_out.write(sbase + 5u, warp_read_lane(sv, (lane + 1u) % static_cast<uint>(warp_size)));
        auto ubase = slot * 7u;
        u_out.write(ubase + 0u, warp_active_sum(uv));
        u_out.write(ubase + 1u, warp_active_bit_and(uv));
        u_out.write(ubase + 2u, warp_active_bit_or(uv));
        u_out.write(ubase + 3u, warp_active_bit_xor(uv));
        u_out.write(ubase + 4u, warp_broadcast(uv, 0u));
        u_out.write(ubase + 5u, warp_shuffle_xor(uv, xor_mask_arg));
        u_out.write(ubase + 6u, warp_read_lane(uv, (lane + 2u) % static_cast<uint>(warp_size)));
    };
    auto shader = device.compile(kernel);
    stream << shader(slong_output, ulong_output, xor_mask).dispatch(cfg.block_threads)
           << slong_output.copy_to(luisa::span{slong_host})
           << ulong_output.copy_to(luisa::span{ulong_host})
           << synchronize();

    auto slong_value = [](uint32_t lane) noexcept {
        auto l = static_cast<slong>(lane);
        return std::array<slong, 2u>{l + 1, -l - 2};
    };
    auto ulong_value = [](uint32_t lane) noexcept {
        return std::array<luisa::ulong, 2u>{
            static_cast<luisa::ulong>(lane * 3u + 5u),
            static_cast<luisa::ulong>(lane * 7u + 1u)};
    };
    uint32_t mismatches = 0u;
    for (auto s = 0u; s < cfg.subgroups_per_block; ++s) {
        for (auto lane = 0u; lane < warp_size; ++lane) {
            auto slot = s * warp_size + lane;
            auto sbase = slot * slong_field_count;
            auto ubase = slot * ulong_field_count;
            slong s_sum[2]{0, 0};
            slong s_min[2]{std::numeric_limits<slong>::max(), std::numeric_limits<slong>::max()};
            slong s_max[2]{std::numeric_limits<slong>::min(), std::numeric_limits<slong>::min()};
            luisa::ulong u_sum[2]{0, 0};
            luisa::ulong u_and[2]{~0ull, ~0ull};
            luisa::ulong u_or[2]{0, 0};
            luisa::ulong u_xor[2]{0, 0};
            for (auto j = 0u; j < warp_size; ++j) {
                auto sv = slong_value(j);
                auto uv = ulong_value(j);
                for (auto c = 0u; c < 2u; ++c) {
                    s_sum[c] += sv[c];
                    s_min[c] = std::min(s_min[c], sv[c]);
                    s_max[c] = std::max(s_max[c], sv[c]);
                    u_sum[c] += uv[c];
                    u_and[c] &= uv[c];
                    u_or[c] |= uv[c];
                    u_xor[c] ^= uv[c];
                }
            }
            auto check_s = [&](uint32_t field, slong2 actual,
                               uint32_t src, const char *what) noexcept {
                auto expected = slong_value(src);
                check_u64_eq(static_cast<uint64_t>(actual.x),
                             static_cast<uint64_t>(expected[0]), lane,
                             what, test_name, mismatches);
                check_u64_eq(static_cast<uint64_t>(actual.y),
                             static_cast<uint64_t>(expected[1]), lane,
                             what, test_name, mismatches);
                static_cast<void>(field);
            };
            check_u64_eq(static_cast<uint64_t>(slong_host[sbase + 0u].x),
                         static_cast<uint64_t>(s_sum[0]), lane, "slong sum.x", test_name, mismatches);
            check_u64_eq(static_cast<uint64_t>(slong_host[sbase + 0u].y),
                         static_cast<uint64_t>(s_sum[1]), lane, "slong sum.y", test_name, mismatches);
            check_u64_eq(static_cast<uint64_t>(slong_host[sbase + 1u].x),
                         static_cast<uint64_t>(s_min[0]), lane, "slong min.x", test_name, mismatches);
            check_u64_eq(static_cast<uint64_t>(slong_host[sbase + 1u].y),
                         static_cast<uint64_t>(s_min[1]), lane, "slong min.y", test_name, mismatches);
            check_u64_eq(static_cast<uint64_t>(slong_host[sbase + 2u].x),
                         static_cast<uint64_t>(s_max[0]), lane, "slong max.x", test_name, mismatches);
            check_u64_eq(static_cast<uint64_t>(slong_host[sbase + 2u].y),
                         static_cast<uint64_t>(s_max[1]), lane, "slong max.y", test_name, mismatches);
            check_s(3u, slong_host[sbase + 3u], 0u, "slong broadcast");
            check_s(4u, slong_host[sbase + 4u], lane ^ xor_mask, "slong shuffle_xor");
            check_s(5u, slong_host[sbase + 5u], (lane + 1u) % warp_size, "slong read_lane");

            check_u64_eq(ulong_host[ubase + 0u].x, u_sum[0], lane, "ulong sum.x", test_name, mismatches);
            check_u64_eq(ulong_host[ubase + 0u].y, u_sum[1], lane, "ulong sum.y", test_name, mismatches);
            check_u64_eq(ulong_host[ubase + 1u].x, u_and[0], lane, "ulong and.x", test_name, mismatches);
            check_u64_eq(ulong_host[ubase + 1u].y, u_and[1], lane, "ulong and.y", test_name, mismatches);
            check_u64_eq(ulong_host[ubase + 2u].x, u_or[0], lane, "ulong or.x", test_name, mismatches);
            check_u64_eq(ulong_host[ubase + 2u].y, u_or[1], lane, "ulong or.y", test_name, mismatches);
            check_u64_eq(ulong_host[ubase + 3u].x, u_xor[0], lane, "ulong xor.x", test_name, mismatches);
            check_u64_eq(ulong_host[ubase + 3u].y, u_xor[1], lane, "ulong xor.y", test_name, mismatches);
            auto check_u = [&](ulong2 actual, uint32_t src, const char *what) noexcept {
                auto expected = ulong_value(src);
                check_u64_eq(actual.x, expected[0], lane, what, test_name, mismatches);
                check_u64_eq(actual.y, expected[1], lane, what, test_name, mismatches);
            };
            check_u(ulong_host[ubase + 4u], 0u, "ulong broadcast");
            check_u(ulong_host[ubase + 5u], lane ^ xor_mask, "ulong shuffle_xor");
            check_u(ulong_host[ubase + 6u], (lane + 2u) % warp_size, "ulong read_lane");
        }
    }
    expect(mismatches == 0u) << test_name;
}

template<typename MatrixType, uint32_t Dimension>
void test_matrix_shuffle_ops(Device &device, const WarpConfig &cfg, const char *type_name) {
    auto full_name = std::string{"matrix_shuffle_"} + type_name;
    auto capacity = cfg.slot_capacity;
    auto warp_size = cfg.warp_size;
    constexpr uint32_t field_count = 3u;
    auto output = device.create_buffer<MatrixType>(capacity * field_count);
    luisa::vector<MatrixType> host(output.size());
    auto stream = device.create_stream();
    auto xor_mask = warp_size > 1u ? 1u : 0u;

    auto make_matrix = [](UInt l) noexcept {
        auto base = cast<float>(l) * 16.0f;
        if constexpr (Dimension == 2u) {
            return make_float2x2(
                make_float2(base + 1.0f, base + 2.0f),
                make_float2(base + 3.0f, base + 4.0f));
        } else if constexpr (Dimension == 3u) {
            return make_float3x3(
                make_float3(base + 1.0f, base + 2.0f, base + 3.0f),
                make_float3(base + 4.0f, base + 5.0f, base + 6.0f),
                make_float3(base + 7.0f, base + 8.0f, base + 9.0f));
        } else {
            return make_float4x4(
                make_float4(base + 1.0f, base + 2.0f, base + 3.0f, base + 4.0f),
                make_float4(base + 5.0f, base + 6.0f, base + 7.0f, base + 8.0f),
                make_float4(base + 9.0f, base + 10.0f, base + 11.0f, base + 12.0f),
                make_float4(base + 13.0f, base + 14.0f, base + 15.0f, base + 16.0f));
        }
    };
    Kernel1D kernel = [make_matrix, block_threads = cfg.block_threads, warp_size](
                          BufferVar<MatrixType> out, UInt src_lane, UInt xor_arg) noexcept {
        set_block_size(block_threads, 1u, 1u);
        auto lane = warp_lane_id();
        auto slot = subgroup_id() * static_cast<uint>(warp_size) + lane;
        auto value = make_matrix(lane);
        auto base = slot * 3u;
        out.write(base + 0u, warp_read_lane(value, src_lane));
        out.write(base + 1u, warp_shuffle_xor(value, xor_arg));
        out.write(base + 2u, warp_broadcast(value, src_lane));
    };
    auto shader = device.compile(kernel);
    auto src_lanes = std::array{0u, warp_size - 1u, warp_size / 2u};
    uint32_t mismatches = 0u;
    for (auto src_lane : src_lanes) {
        stream << shader(output, src_lane, xor_mask).dispatch(cfg.block_threads)
               << output.copy_to(luisa::span{host})
               << synchronize();
        auto check_matrix = [&](const MatrixType &matrix, uint32_t src,
                                uint32_t at_lane, const char *what) noexcept {
            for (auto col = 0u; col < Dimension; ++col) {
                for (auto row = 0u; row < Dimension; ++row) {
                    auto expected = static_cast<float>(src) * 16.0f +
                                    static_cast<float>(col * Dimension + row + 1u);
                    check_f32_eq(matrix[col][row], expected, at_lane,
                                 what, full_name.c_str(), mismatches, 1e-6f);
                }
            }
        };
        for (auto s = 0u; s < cfg.subgroups_per_block; ++s) {
            for (auto lane = 0u; lane < warp_size; ++lane) {
                auto slot = s * warp_size + lane;
                auto base = slot * field_count;
                check_matrix(host[base + 0u], src_lane, lane, "read_lane");
                check_matrix(host[base + 1u], lane ^ xor_mask, lane, "shuffle_xor");
                check_matrix(host[base + 2u], src_lane, lane, "broadcast");
            }
        }
    }
    expect(mismatches == 0u) << full_name;
}

void test_non_uint_read_lane_index(Device &device, const WarpConfig &cfg) {
    constexpr auto test_name = "non_uint_read_lane_index";
    auto capacity = cfg.slot_capacity;
    auto warp_size = cfg.warp_size;
    constexpr uint32_t field_count = 3u;
    auto output = device.create_buffer<uint>(capacity * field_count);
    luisa::vector<uint> host(output.size(), sentinel_u32);
    auto stream = device.create_stream();
    copy_sentinel_u32(stream, output, host);

    auto value_of = [](uint32_t lane) noexcept { return lane * 9u + 4u; };
    Kernel1D kernel = [block_threads = cfg.block_threads, warp_size](
                          BufferUInt out) noexcept {
        set_block_size(block_threads, 1u, 1u);
        auto lane = warp_lane_id();
        auto slot = subgroup_id() * static_cast<uint>(warp_size) + lane;
        auto value = lane * 9u + 4u;
        auto int_index = cast<int>((lane + 1u) % static_cast<uint>(warp_size));
        auto short_index = cast<short>((lane + 2u) % static_cast<uint>(warp_size));
        auto slong_index = cast<slong>((lane + 3u) % static_cast<uint>(warp_size));
        auto base = slot * 3u;
        out.write(base + 0u, warp_read_lane(value, int_index));
        out.write(base + 1u, warp_read_lane(value, short_index));
        out.write(base + 2u, warp_read_lane(value, slong_index));
    };
    auto shader = device.compile(kernel);
    stream << shader(output).dispatch(cfg.block_threads)
           << output.copy_to(luisa::span{host})
           << synchronize();

    uint32_t mismatches = 0u;
    for (auto s = 0u; s < cfg.subgroups_per_block; ++s) {
        for (auto lane = 0u; lane < warp_size; ++lane) {
            auto slot = s * warp_size + lane;
            auto base = slot * field_count;
            check_u32_eq(host[base + 0u], value_of((lane + 1u) % warp_size), lane,
                         "int index", test_name, mismatches);
            check_u32_eq(host[base + 1u], value_of((lane + 2u) % warp_size), lane,
                         "short index", test_name, mismatches);
            check_u32_eq(host[base + 2u], value_of((lane + 3u) % warp_size), lane,
                         "slong index", test_name, mismatches);
        }
    }
    expect(mismatches == 0u) << test_name;
}

void test_float_all_equal_parity(Device &device, const WarpConfig &cfg) {
    constexpr auto test_name = "float_active_all_equal_parity";
    auto capacity = cfg.slot_capacity;
    auto warp_size = cfg.warp_size;
    constexpr uint32_t field_count = 5u;
    auto output = device.create_buffer<uint>(capacity * field_count);
    luisa::vector<uint> host(output.size(), sentinel_u32);
    auto stream = device.create_stream();
    copy_sentinel_u32(stream, output, host);

    Kernel1D dense_kernel = [block_threads = cfg.block_threads, warp_size](
                                BufferUInt out) noexcept {
        set_block_size(block_threads, 1u, 1u);
        auto lane = warp_lane_id();
        auto slot = subgroup_id() * static_cast<uint>(warp_size) + lane;
        auto all_equal_constant = warp_active_all_equal(1.5f);
        auto different_scalar = ite(lane == 0u, -3.5f, 1.25f);
        auto all_equal_different = warp_active_all_equal(different_scalar);
        auto v3 = make_float3(
            1.5f,
            ite(lane == 0u, -2.5f, 1.5f),
            -4.25f);
        auto all_equal_vec = warp_active_all_equal(v3);
        auto base = slot * 5u;
        out.write(base + 0u, cast<uint>(all_equal_constant));
        out.write(base + 1u, cast<uint>(all_equal_different));
        out.write(base + 2u, cast<uint>(all_equal_vec.x));
        out.write(base + 3u, cast<uint>(all_equal_vec.y));
        out.write(base + 4u, cast<uint>(all_equal_vec.z));
    };
    auto dense_shader = device.compile(dense_kernel);
    stream << dense_shader(output).dispatch(cfg.block_threads)
           << output.copy_to(luisa::span{host})
           << synchronize();

    uint32_t mismatches = 0u;
    for (auto s = 0u; s < cfg.subgroups_per_block; ++s) {
        for (auto lane = 0u; lane < warp_size; ++lane) {
            auto slot = s * warp_size + lane;
            auto base = slot * field_count;
            auto expected_different = warp_size > 1u ? 0u : 1u;
            check_u32_eq(host[base + 0u], 1u, lane,
                         "all_equal constant float", test_name, mismatches);
            check_u32_eq(host[base + 1u], expected_different, lane,
                         "all_equal differing float", test_name, mismatches);
            check_u32_eq(host[base + 2u], 1u, lane,
                         "all_equal vec x", test_name, mismatches);
            check_u32_eq(host[base + 3u], expected_different, lane,
                         "all_equal vec y", test_name, mismatches);
            check_u32_eq(host[base + 4u], 1u, lane,
                         "all_equal vec z", test_name, mismatches);
        }
    }
    expect(mismatches == 0u) << test_name << " dense";

    if (warp_size < 4u) { return; }
    constexpr uint32_t sparse_field_count = 2u;
    auto sparse_output = device.create_buffer<uint>(capacity * sparse_field_count);
    luisa::vector<uint> sparse_host(sparse_output.size(), sentinel_u32);
    copy_sentinel_u32(stream, sparse_output, sparse_host);
    Kernel1D sparse_kernel = [block_threads = cfg.block_threads, warp_size](
                                 BufferUInt out) noexcept {
        set_block_size(block_threads, 1u, 1u);
        auto lane = warp_lane_id();
        auto slot = subgroup_id() * static_cast<uint>(warp_size) + lane;
        $if ((lane % 3u) != 0u) {
            auto constant_equal = warp_active_all_equal(2.25f);
            auto value = ite(lane == 1u, -3.5f, 1.25f);
            auto different_equal = warp_active_all_equal(value);
            auto base = slot * 2u;
            out.write(base + 0u, cast<uint>(constant_equal));
            out.write(base + 1u, cast<uint>(different_equal));
        };
    };
    auto sparse_shader = device.compile(sparse_kernel);
    stream << sparse_shader(sparse_output).dispatch(cfg.block_threads)
           << sparse_output.copy_to(luisa::span{sparse_host})
           << synchronize();
    uint32_t sparse_mismatches = 0u;
    for (auto s = 0u; s < cfg.subgroups_per_block; ++s) {
        for (auto lane = 0u; lane < warp_size; ++lane) {
            auto slot = s * warp_size + lane;
            auto base = slot * sparse_field_count;
            if ((lane % 3u) == 0u) {
                for (auto field = 0u; field < sparse_field_count; ++field) {
                    check_u32_eq(sparse_host[base + field], sentinel_u32, lane,
                                 "inactive sparse all_equal", test_name, sparse_mismatches);
                }
                continue;
            }
            check_u32_eq(sparse_host[base + 0u], 1u, lane,
                         "sparse all_equal constant", test_name, sparse_mismatches);
            check_u32_eq(sparse_host[base + 1u], 0u, lane,
                         "sparse all_equal differing", test_name, sparse_mismatches);
        }
    }
    expect(sparse_mismatches == 0u) << test_name << " sparse";
}

void test_set_warp_size_hint(Device &device, const WarpConfig &cfg) {
    constexpr auto test_name = "set_warp_size_hint";
    auto native = cfg.warp_size;
    auto block_threads = std::max(32u, std::max(native, 16u));
    constexpr uint32_t field_count = 5u;
    auto capacity = block_threads + 512u;
    auto output = device.create_buffer<uint>(capacity * field_count);
    luisa::vector<uint> host(output.size(), sentinel_u32);
    auto stream = device.create_stream();
    copy_sentinel_u32(stream, output, host);

    Kernel1D kernel = [block_threads](BufferUInt out) noexcept {
        set_block_size(block_threads, 1u, 1u);
        set_warp_size(static_cast<uint8_t>(16u));
        auto tid = thread_x();
        auto lane = warp_lane_id();
        auto sid = subgroup_id();
        auto scount = subgroup_count();
        auto lcount = warp_lane_count();
        out.write(tid * 5u + 0u, lane);
        out.write(tid * 5u + 1u, sid);
        out.write(tid * 5u + 2u, scount);
        out.write(tid * 5u + 3u, lcount);
        out.write(tid * 5u + 4u, warp_active_sum(1u));
    };
    auto shader = device.compile(kernel);
    stream << shader(output).dispatch(block_threads)
           << output.copy_to(luisa::span{host})
           << synchronize();

    uint32_t mismatches = 0u;
    auto observed = host[3u];
    for (auto tid = 0u; tid < block_threads; ++tid) {
        auto lane = host[tid * field_count + 0u];
        auto sid = host[tid * field_count + 1u];
        auto scount = host[tid * field_count + 2u];
        auto lcount = host[tid * field_count + 3u];
        auto active_sum = host[tid * field_count + 4u];
        check_u32_eq(lcount, observed, tid, "consistent warp_lane_count",
                     test_name, mismatches);
        check_u32_eq(active_sum, observed, tid, "warp_active_sum(1)",
                     test_name, mismatches);
        check_u32_eq(sid < scount ? 1u : 0u, 1u, tid, "subgroup_id range",
                     test_name, mismatches);
        check_u32_eq(lane < lcount ? 1u : 0u, 1u, tid, "lane range",
                     test_name, mismatches);
    }
    expect(observed == 16u || observed == native)
        << "set_warp_size(16) hint must pin to 16 when supported or fall back to native "
        << native << ", observed " << observed;
    expect(block_threads % observed == 0u)
        << "the hint fallback warp size must divide the block";
    expect(mismatches == 0u) << test_name;
}

void test_ballot_helpers_128bit(Device &device, const WarpConfig &cfg) {
    constexpr auto test_name = "ballot_helpers_128bit";
    constexpr uint32_t field_count = 10u;
    auto masks_buf = device.create_buffer<uint4>(5u);
    luisa::vector<uint4> host_masks = {
        make_uint4(0u, 0u, 0u, 0u),
        make_uint4(0x00000104u, 0u, 0u, 0u),
        make_uint4(0u, 0x00000008u, 0u, 0u),      // bit 35
        make_uint4(0u, 0x00000001u, 0x80000000u, 0u), // bit 95
        make_uint4(0x1u, 0u, 0u, 0x00000004u),    // bit 98
    };
    auto output = device.create_buffer<uint>(cfg.block_threads * field_count);
    luisa::vector<uint> host(output.size(), sentinel_u32);
    auto stream = device.create_stream();
    copy_sentinel_u32(stream, output, host);

    Kernel1D kernel = [cfg](BufferUInt4 masks, BufferUInt out) noexcept {
        set_block_size(cfg.block_threads, 1u, 1u);
        auto tid = thread_x();
        auto m0 = masks.read(0u);
        auto m1 = masks.read(1u);
        auto m2 = masks.read(2u);
        auto m3 = masks.read(3u);
        auto m4 = masks.read(4u);
        out.write(tid * 10u + 0u, warp_ballot_find_msb(m0));
        out.write(tid * 10u + 1u, warp_ballot_find_msb(m1));
        out.write(tid * 10u + 2u, warp_ballot_find_msb(m2));
        out.write(tid * 10u + 3u, warp_ballot_find_msb(m3));
        out.write(tid * 10u + 4u, warp_ballot_find_msb(m4));
        out.write(tid * 10u + 5u, ite(warp_ballot_bit_extract(m2, 35u), 1u, 0u));
        out.write(tid * 10u + 6u, ite(warp_ballot_bit_extract(m3, 95u), 1u, 0u));
        out.write(tid * 10u + 7u, ite(warp_ballot_bit_extract(m4, 98u), 1u, 0u));
        out.write(tid * 10u + 8u, ite(warp_ballot_bit_extract(m4, 97u), 1u, 0u));
        out.write(tid * 10u + 9u, ite(warp_ballot_bit_extract(m4, 128u), 1u, 0u));
    };
    auto shader = device.compile(kernel);
    stream << masks_buf.copy_from(luisa::span{host_masks})
           << shader(masks_buf, output).dispatch(cfg.block_threads)
           << output.copy_to(luisa::span{host})
           << synchronize();

    uint32_t mismatches = 0u;
    for (auto tid = 0u; tid < cfg.block_threads; ++tid) {
        check_u32_eq(host[tid * field_count + 0u], 0u, tid, "find_msb(0)", test_name, mismatches);
        check_u32_eq(host[tid * field_count + 1u], 8u, tid, "find_msb(word0)", test_name, mismatches);
        check_u32_eq(host[tid * field_count + 2u], 35u, tid, "find_msb(word1)", test_name, mismatches);
        check_u32_eq(host[tid * field_count + 3u], 95u, tid, "find_msb(word2)", test_name, mismatches);
        check_u32_eq(host[tid * field_count + 4u], 98u, tid, "find_msb(word3)", test_name, mismatches);
        check_u32_eq(host[tid * field_count + 5u], 1u, tid, "extract(35)", test_name, mismatches);
        check_u32_eq(host[tid * field_count + 6u], 1u, tid, "extract(95)", test_name, mismatches);
        check_u32_eq(host[tid * field_count + 7u], 1u, tid, "extract(98)", test_name, mismatches);
        check_u32_eq(host[tid * field_count + 8u], 0u, tid, "extract(97)", test_name, mismatches);
        check_u32_eq(host[tid * field_count + 9u], 0u, tid, "extract(128 OOB)", test_name, mismatches);
    }
    expect(mismatches == 0u) << test_name;
}

void test_warp_match_any_raw_bits(Device &device, const SubgroupCapabilities &caps,
                                  const WarpConfig &cfg) {
    constexpr auto test_name = "warp_match_any_raw_bits";
    auto input_f32 = device.create_buffer<uint>(cfg.block_threads);
    luisa::vector<uint> host_in(cfg.block_threads);
    for (auto tid = 0u; tid < cfg.block_threads; ++tid) {
        auto lane = tid % cfg.warp_size;
        // 0: +0.0f, 1: -0.0f, 2: canonical qNaN, 3: 1.0f
        uint bucket = lane & 3u;
        host_in[tid] = bucket == 0u ? 0x00000000u :
                       (bucket == 1u ? 0x80000000u :
                        (bucket == 2u ? 0x7fc00000u : 0x3f800000u));
    }
    auto output = device.create_buffer<uint4>(cfg.block_threads * 2u);
    luisa::vector<uint4> host_out(output.size(), make_uint4(sentinel_u32));
    auto stream = device.create_stream();
    Kernel1D kernel = [cfg](BufferUInt in_bits, BufferUInt4 out) noexcept {
        set_block_size(cfg.block_threads, 1u, 1u);
        auto tid = thread_x();
        auto f = as<float>(in_bits.read(tid));
        out.write(tid * 2u + 0u, warp_match_any(f));
        auto sparse = def(make_uint4(0u));
        $if ((warp_lane_id() % 3u) != 0u) {
            sparse = warp_match_any(f);
        };
        out.write(tid * 2u + 1u, sparse);
    };
    auto shader = device.compile(kernel);
    stream << input_f32.copy_from(luisa::span{host_in})
           << shader(input_f32, output).dispatch(cfg.block_threads)
           << output.copy_to(luisa::span{host_out})
           << synchronize();

    uint32_t mismatches = 0u;
    for (auto tid = 0u; tid < cfg.block_threads; ++tid) {
        auto lane = tid % cfg.warp_size;
        auto bucket = lane & 3u;
        std::array<uint32_t, 4u> exp_dense{};
        std::array<uint32_t, 4u> exp_sparse{};
        for (auto j = 0u; j < cfg.warp_size; ++j) {
            if ((j & 3u) == bucket) {
                exp_dense[j >> 5u] |= (1u << (j & 31u));
                if ((lane % 3u) != 0u && (j % 3u) != 0u) {
                    exp_sparse[j >> 5u] |= (1u << (j & 31u));
                }
            }
        }
        auto got_d = host_out[tid * 2u + 0u];
        auto got_s = host_out[tid * 2u + 1u];
        for (auto w = 0u; w < 4u; ++w) {
            check_u32_eq(got_d[w], exp_dense[w], tid, "f32 dense raw-bit match", test_name, mismatches);
            check_u32_eq(got_s[w], exp_sparse[w], tid, "f32 sparse raw-bit match", test_name, mismatches);
        }
    }
    expect(mismatches == 0u) << test_name;

    if (has_subgroup_feature(caps.features, SubgroupFeatureFlags::ExtendedTypesFloat16)) {
        auto in_f16 = device.create_buffer<ushort>(cfg.block_threads);
        luisa::vector<ushort> host_h(cfg.block_threads);
        for (auto tid = 0u; tid < cfg.block_threads; ++tid) {
            auto bucket = (tid % cfg.warp_size) & 3u;
            host_h[tid] = static_cast<ushort>(
                bucket == 0u ? 0x0000u :
                (bucket == 1u ? 0x8000u :
                 (bucket == 2u ? 0x7e00u : 0x3c00u)));
        }
        auto out_h = device.create_buffer<uint4>(cfg.block_threads);
        luisa::vector<uint4> host_out_h(out_h.size(), make_uint4(sentinel_u32));
        Kernel1D k_half = [cfg](BufferUShort in_bits, BufferUInt4 out) noexcept {
            set_block_size(cfg.block_threads, 1u, 1u);
            auto tid = thread_x();
            auto h = as<half>(in_bits.read(tid));
            out.write(tid, warp_match_any(h));
        };
        auto sh_half = device.compile(k_half);
        stream << in_f16.copy_from(luisa::span{host_h})
               << sh_half(in_f16, out_h).dispatch(cfg.block_threads)
               << out_h.copy_to(luisa::span{host_out_h})
               << synchronize();
        uint32_t h_mismatches = 0u;
        for (auto tid = 0u; tid < cfg.block_threads; ++tid) {
            auto bucket = (tid % cfg.warp_size) & 3u;
            std::array<uint32_t, 4u> exp{};
            for (auto j = 0u; j < cfg.warp_size; ++j) {
                if ((j & 3u) == bucket) {
                    exp[j >> 5u] |= (1u << (j & 31u));
                }
            }
            for (auto w = 0u; w < 4u; ++w) {
                check_u32_eq(host_out_h[tid][w], exp[w], tid, "f16 raw-bit match", test_name, h_mismatches);
            }
        }
        expect(h_mismatches == 0u) << "warp_match_any_raw_bits_half";
    }
}

void test_warp_multi_prefix_caller_absent(Device &device, const WarpConfig &cfg) {
    constexpr auto test_name = "warp_multi_prefix_caller_absent";
    constexpr uint32_t field_count = 6u;
    auto output = device.create_buffer<uint>(cfg.block_threads * field_count);
    luisa::vector<uint> host(output.size(), sentinel_u32);
    auto stream = device.create_stream();
    copy_sentinel_u32(stream, output, host);

    Kernel1D kernel = [cfg](BufferUInt out) noexcept {
        set_block_size(cfg.block_threads, 1u, 1u);
        auto tid = thread_x();
        auto lane = warp_lane_id();
        auto even_mask = warp_active_bit_mask((lane & 1u) == 0u);
        // Every lane passes even_mask: odd lanes are NOT in mask and must get identity.
        auto v = lane + 1u;
        auto m_sum = warp_multi_prefix_sum(v, even_mask);
        auto m_prod = warp_multi_prefix_product(ite(lane < 6u, 2u, 1u), even_mask);
        auto m_and = warp_multi_prefix_bit_and(v, even_mask);
        auto m_or = warp_multi_prefix_bit_or(v, even_mask);
        auto m_xor = warp_multi_prefix_bit_xor(v, even_mask);
        // Empty mask: every lane is absent and must get identity (0 for sum).
        auto empty_sum = warp_multi_prefix_sum(v, make_uint4(0u));
        out.write(tid * 6u + 0u, m_sum);
        out.write(tid * 6u + 1u, m_prod);
        out.write(tid * 6u + 2u, m_and);
        out.write(tid * 6u + 3u, m_or);
        out.write(tid * 6u + 4u, m_xor);
        out.write(tid * 6u + 5u, empty_sum);
    };
    auto shader = device.compile(kernel);
    stream << shader(output).dispatch(cfg.block_threads)
           << output.copy_to(luisa::span{host})
           << synchronize();

    uint32_t mismatches = 0u;
    for (auto tid = 0u; tid < cfg.block_threads; ++tid) {
        auto lane = tid % cfg.warp_size;
        uint32_t exp_sum = 0u;
        uint32_t exp_prod = 1u;
        uint32_t exp_and = ~0u;
        uint32_t exp_or = 0u;
        uint32_t exp_xor = 0u;
        if ((lane & 1u) == 0u) {
            for (auto j = 0u; j < lane; j += 2u) {
                auto vj = j + 1u;
                exp_sum += vj;
                exp_prod *= (j < 6u ? 2u : 1u);
                exp_and &= vj;
                exp_or |= vj;
                exp_xor ^= vj;
            }
        }
        check_u32_eq(host[tid * field_count + 0u], exp_sum, tid, "caller_absent sum", test_name, mismatches);
        check_u32_eq(host[tid * field_count + 1u], exp_prod, tid, "caller_absent product", test_name, mismatches);
        check_u32_eq(host[tid * field_count + 2u], exp_and, tid, "caller_absent bit_and", test_name, mismatches);
        check_u32_eq(host[tid * field_count + 3u], exp_or, tid, "caller_absent bit_or", test_name, mismatches);
        check_u32_eq(host[tid * field_count + 4u], exp_xor, tid, "caller_absent bit_xor", test_name, mismatches);
        check_u32_eq(host[tid * field_count + 5u], 0u, tid, "empty_mask sum", test_name, mismatches);
    }
    expect(mismatches == 0u) << test_name;
}

void test_cluster_exceeds_warp_and_quad_masking(Device &device, const WarpConfig &cfg) {
    constexpr auto test_name = "cluster_exceeds_warp_and_quad_masking";
    constexpr uint32_t field_count = 8u;
    auto output = device.create_buffer<uint>(cfg.block_threads * field_count);
    luisa::vector<uint> host(output.size(), sentinel_u32);
    auto stream = device.create_stream();
    copy_sentinel_u32(stream, output, host);

    Kernel1D kernel = [cfg](BufferUInt out) noexcept {
        set_block_size(cfg.block_threads, 1u, 1u);
        auto tid = thread_x();
        auto lane = warp_lane_id();
        auto v = lane + 1u;
        out.write(tid * 8u + 0u, warp_clustered_sum(v, 64u));
        out.write(tid * 8u + 1u, warp_clustered_sum(v, 128u));
        out.write(tid * 8u + 2u, warp_clustered_max(v, 64u));
        out.write(tid * 8u + 3u, warp_rotate(v, 3u, 64u));
        out.write(tid * 8u + 4u, warp_rotate(v, 5u, 128u));
        out.write(tid * 8u + 5u, warp_rotate(v, 35u, 0u));
        out.write(tid * 8u + 6u, quad_read_lane_at(v, 4u));
        out.write(tid * 8u + 7u, quad_read_lane_at(v, 7u));
    };
    auto shader = device.compile(kernel);
    stream << shader(output).dispatch(cfg.block_threads)
           << output.copy_to(luisa::span{host})
           << synchronize();

    uint32_t mismatches = 0u;
    for (auto tid = 0u; tid < cfg.block_threads; ++tid) {
        auto lane = tid % cfg.warp_size;
        auto eff64 = std::min<uint32_t>(64u, cfg.warp_size);
        auto eff128 = std::min<uint32_t>(128u, cfg.warp_size);
        auto base64 = lane & ~(eff64 - 1u);
        auto base128 = lane & ~(eff128 - 1u);
        uint32_t sum64 = 0u;
        for (auto j = 0u; j < eff64; ++j) { sum64 += (base64 + j + 1u); }
        uint32_t sum128 = 0u;
        for (auto j = 0u; j < eff128; ++j) { sum128 += (base128 + j + 1u); }
        auto max64 = base64 + eff64;
        auto rot64 = base64 + ((lane + 3u) & (eff64 - 1u)) + 1u;
        auto rot128 = base128 + ((lane + 5u) & (eff128 - 1u)) + 1u;
        auto rot0 = ((lane + 35u) % cfg.warp_size) + 1u;
        auto qbase = lane & ~3u;
        check_u32_eq(host[tid * field_count + 0u], sum64, tid, "clustered_sum(64)", test_name, mismatches);
        check_u32_eq(host[tid * field_count + 1u], sum128, tid, "clustered_sum(128)", test_name, mismatches);
        check_u32_eq(host[tid * field_count + 2u], max64, tid, "clustered_max(64)", test_name, mismatches);
        check_u32_eq(host[tid * field_count + 3u], rot64, tid, "rotate(3, 64)", test_name, mismatches);
        check_u32_eq(host[tid * field_count + 4u], rot128, tid, "rotate(5, 128)", test_name, mismatches);
        check_u32_eq(host[tid * field_count + 5u], rot0, tid, "rotate(35, 0)", test_name, mismatches);
        check_u32_eq(host[tid * field_count + 6u], qbase + 0u + 1u, tid, "quad_read_lane_at(4)", test_name, mismatches);
        check_u32_eq(host[tid * field_count + 7u], qbase + 3u + 1u, tid, "quad_read_lane_at(7)", test_name, mismatches);
    }
    expect(mismatches == 0u) << test_name;
}

void test_subgroup_config_apis(Device &device, const SubgroupCapabilities &caps, const WarpConfig &cfg) {
    constexpr auto test_name = "subgroup_config_apis";
    auto stream = device.create_stream();
    auto output = device.create_buffer<uint>(cfg.block_threads * 3u);
    luisa::vector<uint> host(output.size(), sentinel_u32);

    // 1. set_required_warp_size(native)
    copy_sentinel_u32(stream, output, host);
    Kernel1D req_kernel = [cfg](BufferUInt out) noexcept {
        set_block_size(cfg.block_threads, 1u, 1u);
        set_required_warp_size(static_cast<uint8_t>(cfg.warp_size));
        auto tid = thread_x();
        out.write(tid * 3u + 0u, warp_lane_count());
        out.write(tid * 3u + 1u, warp_lane_id());
        out.write(tid * 3u + 2u, warp_active_sum(1u));
    };
    auto req_shader = device.compile(req_kernel);
    stream << req_shader(output).dispatch(cfg.block_threads)
           << output.copy_to(luisa::span{host})
           << synchronize();
    uint32_t mismatches = 0u;
    for (auto tid = 0u; tid < cfg.block_threads; ++tid) {
        check_u32_eq(host[tid * 3u + 0u], cfg.warp_size, tid, "required warp_lane_count", test_name, mismatches);
        check_u32_eq(host[tid * 3u + 1u], tid % cfg.warp_size, tid, "required warp_lane_id", test_name, mismatches);
        check_u32_eq(host[tid * 3u + 2u], cfg.warp_size, tid, "required active_sum(1)", test_name, mismatches);
    }
    expect(mismatches == 0u) << test_name << " required";

    // 2. set_warp_size_range(min_r, max_r, preferred)
    auto min_r = static_cast<uint8_t>(cfg.warp_size > 16u ? cfg.warp_size / 2u : cfg.warp_size);
    auto max_r = static_cast<uint8_t>(cfg.warp_size < 64u ? cfg.warp_size * 2u : cfg.warp_size);
    if (min_r < max_r) {
        copy_sentinel_u32(stream, output, host);
        Kernel1D range_kernel = [cfg, min_r, max_r](BufferUInt out) noexcept {
            set_block_size(cfg.block_threads, 1u, 1u);
            set_warp_size_range(min_r, max_r, static_cast<uint8_t>(cfg.warp_size));
            auto tid = thread_x();
            out.write(tid * 3u + 0u, warp_lane_count());
            out.write(tid * 3u + 1u, warp_lane_id());
            out.write(tid * 3u + 2u, warp_active_sum(1u));
        };
        auto range_shader = device.compile(range_kernel);
        stream << range_shader(output).dispatch(cfg.block_threads)
               << output.copy_to(luisa::span{host})
               << synchronize();
        uint32_t range_mismatches = 0u;
        auto observed = host[0u];
        expect(observed >= min_r && observed <= max_r)
            << "set_warp_size_range observed " << observed << " outside ["
            << static_cast<uint32_t>(min_r) << ", " << static_cast<uint32_t>(max_r) << "]";
        for (auto tid = 0u; tid < cfg.block_threads; ++tid) {
            check_u32_eq(host[tid * 3u + 0u], observed, tid, "range warp_lane_count", test_name, range_mismatches);
            check_u32_eq(host[tid * 3u + 2u], observed, tid, "range active_sum(1)", test_name, range_mismatches);
        }
        expect(range_mismatches == 0u) << test_name << " range";
    }

    // 3. set_require_full_subgroups(true) on backends that support it by default or report FullSubgroups
    auto backend = device.backend_name();
    if (has_subgroup_feature(caps.features, SubgroupFeatureFlags::FullSubgroups) ||
        backend == "cuda" || backend == "dx") {
        copy_sentinel_u32(stream, output, host);
        Kernel1D full_kernel = [cfg](BufferUInt out) noexcept {
            set_block_size(cfg.block_threads, 1u, 1u);
            set_required_warp_size(static_cast<uint8_t>(cfg.warp_size));
            set_require_full_subgroups(true);
            auto tid = thread_x();
            out.write(tid * 3u + 0u, warp_lane_count());
            out.write(tid * 3u + 1u, warp_active_count_bits(true));
            out.write(tid * 3u + 2u, subgroup_count());
        };
        auto full_shader = device.compile(full_kernel);
        stream << full_shader(output).dispatch(cfg.block_threads)
               << output.copy_to(luisa::span{host})
               << synchronize();
        uint32_t full_mismatches = 0u;
        for (auto tid = 0u; tid < cfg.block_threads; ++tid) {
            check_u32_eq(host[tid * 3u + 0u], cfg.warp_size, tid, "full warp_lane_count", test_name, full_mismatches);
            check_u32_eq(host[tid * 3u + 1u], cfg.warp_size, tid, "full active_count", test_name, full_mismatches);
            check_u32_eq(host[tid * 3u + 2u], cfg.subgroups_per_block, tid, "full subgroup_count", test_name, full_mismatches);
        }
        expect(full_mismatches == 0u) << test_name << " full_subgroups";
    }
}

void test_sync_subgroup_memory_visibility(Device &device, const SubgroupCapabilities &caps, const WarpConfig &cfg) {
    if (!has_subgroup_feature(caps.features, SubgroupFeatureFlags::SubgroupBarrier)) {
        LUISA_INFO("[sync_subgroup_memory_visibility] skipped: SubgroupBarrier not reported on '{}'",
                   device.backend_name());
        return;
    }
    constexpr auto test_name = "sync_subgroup_memory_visibility";
    auto output = device.create_buffer<uint>(cfg.block_threads * 2u);
    luisa::vector<uint> host(output.size(), sentinel_u32);
    auto stream = device.create_stream();
    copy_sentinel_u32(stream, output, host);

    Kernel1D kernel = [cfg](BufferUInt out) noexcept {
        set_block_size(cfg.block_threads, 1u, 1u);
        Shared<uint> scratch{cfg.block_threads};
        auto tid = thread_x();
        auto lane = warp_lane_id();
        auto base = tid - lane;
        auto w = warp_lane_count();
        scratch[tid] = tid * 17u + 3u;
        sync_subgroup();
        auto neighbor_rot = scratch[base + ((lane + 1u) % w)];
        sync_subgroup();
        scratch[tid] = neighbor_rot ^ 0x5a5au;
        sync_subgroup();
        auto neighbor_xor = scratch[base + (lane ^ 1u)];
        out.write(tid * 2u + 0u, neighbor_rot);
        out.write(tid * 2u + 1u, neighbor_xor);
    };
    auto shader = device.compile(kernel);
    stream << shader(output).dispatch(cfg.block_threads)
           << output.copy_to(luisa::span{host})
           << synchronize();

    uint32_t mismatches = 0u;
    for (auto tid = 0u; tid < cfg.block_threads; ++tid) {
        auto lane = tid % cfg.warp_size;
        auto base = tid - lane;
        auto rot_tid = base + ((lane + 1u) % cfg.warp_size);
        auto expected_rot = rot_tid * 17u + 3u;
        auto xor_lane = lane ^ 1u;
        auto xor_rot_tid = base + ((xor_lane + 1u) % cfg.warp_size);
        auto expected_xor = (xor_rot_tid * 17u + 3u) ^ 0x5a5au;
        check_u32_eq(host[tid * 2u + 0u], expected_rot, tid, "shared rot visibility", test_name, mismatches);
        check_u32_eq(host[tid * 2u + 1u], expected_xor, tid, "shared xor visibility", test_name, mismatches);
    }
    expect(mismatches == 0u) << test_name;
}

void test_subgroup_tier12(Device &device) {
    auto caps = device.query_subgroup_capabilities();
    test_subgroup_capability_query(device, caps);
    if (!caps.supported || caps.default_size == 0u) {
        LUISA_WARNING("Subgroup support is unavailable on backend '{}'; skipping the "
                      "Tier 1/Tier 2 GPU tests.",
                      device.backend_name());
        return;
    }
    auto cfg = make_warp_config(caps);
    test_subgroup_id_and_count(device, caps, cfg);
    test_warp_lane_masks(device, cfg);
    test_broadcast_and_shuffles_dense(device, cfg);
    test_broadcast_and_shuffles_sparse(device, cfg);
    test_prefix_inclusive(device, cfg);
    test_ballot_helpers(device, cfg);
    test_sync_subgroup(device, cfg);
    test_warp_match_any(device, caps, cfg);
    test_warp_multi_prefix(device, cfg);
    test_clustered_reductions(device, cfg);
    test_quad_ops(device, caps, cfg);
    test_warp_rotate(device, cfg);
    test_extended_scalar_types(device, caps, cfg);
    if (has_subgroup_feature(caps.features, SubgroupFeatureFlags::ExtendedTypesInt16)) {
        test_packed_vec3_ops<short3, short>(device, cfg, "short3");
        test_packed_vec3_ops<ushort3, ushort>(device, cfg, "ushort3");
    } else {
        LUISA_INFO("[packed_vec3_short] skipped: capability not reported");
    }
    if (has_subgroup_feature(caps.features, SubgroupFeatureFlags::ExtendedTypesFloat16)) {
        test_packed_vec3_ops<half3, half>(device, cfg, "half3");
    } else {
        LUISA_INFO("[packed_vec3_half] skipped: capability not reported");
    }
    test_vec64_ops(device, caps, cfg);
    test_matrix_shuffle_ops<float2x2, 2u>(device, cfg, "float2x2");
    test_matrix_shuffle_ops<float3x3, 3u>(device, cfg, "float3x3");
    test_matrix_shuffle_ops<float4x4, 4u>(device, cfg, "float4x4");
    test_non_uint_read_lane_index(device, cfg);
    test_float_all_equal_parity(device, cfg);
    test_set_warp_size_hint(device, cfg);
    test_ballot_helpers_128bit(device, cfg);
    test_warp_match_any_raw_bits(device, caps, cfg);
    test_warp_multi_prefix_caller_absent(device, cfg);
    test_cluster_exceeds_warp_and_quad_masking(device, cfg);
    test_subgroup_config_apis(device, caps, cfg);
    test_sync_subgroup_memory_visibility(device, caps, cfg);
}

}// namespace

int main(int argc, char *argv[]) {
    auto dc = luisa::test::create_device_from_ut(argc, argv);
    if (!dc) { return 0; }
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char **>(argv));
    test_subgroup_tier12(dc->device);
    return 0;
}
