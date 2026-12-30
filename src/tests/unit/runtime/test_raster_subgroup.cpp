// Raster-stage subgroup verification across vertex and fragment shaders:
// lane masks, active votes, broadcast/shuffle/prefix, sync_subgroup, and quad ops.

#include <array>
#include <type_traits>

#include "ut/ut.hpp"
#include "native_xir_raster.h"
#include <luisa/runtime/rhi/subgroup_capabilities.h>

struct RasterSubgroupVaryings {
    float4 position;
    uint4 vs_info;
    LUISA_RASTER_VARYING_INTERPOLATION(FLAT)
};
LUISA_STRUCT(RasterSubgroupVaryings, position, vs_info) {};

namespace {

[[nodiscard]] Bool check_lane_mask_eq_exact(UInt lane, UInt size, UInt4 mask) noexcept {
    auto ok = def(true);
    for (auto i = 0u; i < 4u; ++i) {
        auto base = i * 32u;
        auto word = mask[i];
        auto in_word = (lane >= base) & (lane < base + 32u);
        auto expected = ite(in_word, 1u << (lane - base), 0u);
        ok = ok & (word == expected);
        // Unused lanes >= size must also be zero.
        auto valid_bits = ite(size >= base + 32u, 0xFFFFFFFFu,
                              ite(size > base, (1u << (size - base)) - 1u, 0u));
        ok = ok & ((word & ~valid_bits) == 0u);
    }
    return ok;
}

[[nodiscard]] Bool check_all_lane_masks_exact(UInt lane, UInt size,
                                              UInt4 m_eq, UInt4 m_ge, UInt4 m_gt,
                                              UInt4 m_le, UInt4 m_lt) noexcept {
    auto ok = check_lane_mask_eq_exact(lane, size, m_eq);
    for (auto i = 0u; i < 4u; ++i) {
        auto base = i * 32u;
        auto valid_bits = ite(size >= base + 32u, 0xFFFFFFFFu,
                              ite(size > base, (1u << (size - base)) - 1u, 0u));
        auto exp_eq = def(0u);
        auto exp_ge = def(0u);
        auto exp_gt = def(0u);
        auto exp_le = def(0u);
        auto exp_lt = def(0u);
        for (auto b = 0u; b < 32u; ++b) {
            auto idx = base + b;
            auto bit = 1u << b;
            exp_eq = exp_eq | ite(idx == lane, bit, 0u);
            exp_ge = exp_ge | ite(idx >= lane, bit, 0u);
            exp_gt = exp_gt | ite(idx > lane, bit, 0u);
            exp_le = exp_le | ite(idx <= lane, bit, 0u);
            exp_lt = exp_lt | ite(idx < lane, bit, 0u);
        }
        ok = ok & (m_eq[i] == (exp_eq & valid_bits));
        ok = ok & (m_ge[i] == (exp_ge & valid_bits));
        ok = ok & (m_gt[i] == (exp_gt & valid_bits));
        ok = ok & (m_le[i] == (exp_le & valid_bits));
        ok = ok & (m_lt[i] == (exp_lt & valid_bits));
    }
    return ok;
}

}// namespace

int main(int argc, char *argv[]) {
    auto dc = luisa::test::create_device_from_ut(argc, argv, nullptr, validation_enabled());
    if (!dc) { return 2; }
    auto &device = dc->device;
    auto backend = luisa::string_view{argc > 1 ? argv[1] : device.backend_name()};
    auto caps = device.query_subgroup_capabilities();
    if (!caps.supported || !has_subgroup_feature(caps.features, SubgroupFeatureFlags::RasterStages)) {
        LUISA_INFO("Skipping test_raster_subgroup on '{}': RasterStages not supported.", backend);
        return 0;
    }

    constexpr auto dim = 16u;
    constexpr auto count = dim * dim;
    auto mesh = position_mesh();
    auto points = screen_triangle(backend);
    auto vertices = device.create_buffer<float4>(3u);
    auto target = device.create_image<float>(PixelStorage::FLOAT4, dim, dim, 1u, false, true);
    auto stream = device.create_stream(StreamTag::GRAPHICS);
    auto ext = device.extension<RasterExt>();
    expect(ext != nullptr);
    if (ext == nullptr) { return 1; }

    RasterStageKernel vertex = [](Var<AppData> v) noexcept {
        auto lane = warp_lane_id();
        auto size = warp_lane_count();
        auto eq_mask = warp_lane_mask_eq();
        auto size_pow2 = (size >= 4u) & (size <= 128u) & ((size & (size - 1u)) == 0u);
        auto ok = size_pow2 & (lane < size) &
                  check_lane_mask_eq_exact(lane, size, eq_mask) &
                  warp_active_all(def(true)) &
                  warp_active_any(def(true)) &
                  (warp_active_bit_mask(def(true)).x | warp_active_bit_mask(def(true)).y |
                   warp_active_bit_mask(def(true)).z | warp_active_bit_mask(def(true)).w) != 0u;
        Var<RasterSubgroupVaryings> out;
        out.position = make_float4(v.position, 1.f);
        out.vs_info = make_uint4(ite(ok, 1u, 0u), lane, size, 1u);
        return out;
    };

    RasterStageKernel fragment = [](Var<RasterSubgroupVaryings> in) noexcept {
        auto lane = warp_lane_id();
        auto size = warp_lane_count();
        auto size_pow2 = (size >= 4u) & (size <= 128u) & ((size & (size - 1u)) == 0u);
        auto ps_ok = size_pow2 & (lane < size) &
                     check_all_lane_masks_exact(lane, size,
                                                warp_lane_mask_eq(),
                                                warp_lane_mask_ge(),
                                                warp_lane_mask_gt(),
                                                warp_lane_mask_le(),
                                                warp_lane_mask_lt()) &
                     warp_active_all(def(true)) &
                     warp_active_any(def(true));
        auto q0 = quad_read_lane_at(lane, 0u);
        auto q0_wrapped = quad_read_lane_at(lane, 4u);
        auto sx = quad_swap_x(lane);
        auto sy = quad_swap_y(lane);
        auto sd = quad_swap_diagonal(lane);
        auto is_q0 = lane == q0;
        sync_subgroup();
        auto shuf_ok = (warp_shuffle_xor(warp_shuffle_xor(lane, 1u), 1u) == lane) &
                       (warp_prefix_sum_inclusive(1u) >= 1u) &
                       (warp_broadcast(lane, warp_first_active_lane()) == warp_first_active_lane());
        // Fullscreen interior quads have 4 distinct lanes; even edge quads satisfy
        // all involution identities and true/false votes.
        auto quad_ok = shuf_ok &
                       (q0_wrapped == q0) &
                       (quad_swap_x(sx) == lane) &
                       (quad_swap_y(sy) == lane) &
                       (quad_swap_diagonal(sd) == lane) &
                       (quad_swap_x(sy) == sd) &
                       ((q0 == lane) | (q0 == sx) | (q0 == sy) | (q0 == sd)) &
                       quad_all(def(true)) &
                       quad_any(def(true)) &
                       !quad_all(def(false)) &
                       !quad_any(def(false)) &
                       quad_any(is_q0);
        return make_float4(cast<float>(in.vs_info.x), ite(ps_ok, 1.f, 0.f),
                           ite(quad_ok, 1.f, 0.f), cast<float>(in.vs_info.w));
    };

    auto shader = device.compile(
        RasterKernel<std::decay_t<decltype(vertex)>, std::decay_t<decltype(fragment)>>{vertex, fragment},
        mesh, ShaderOption{.enable_cache = false});
    std::array<float4, count> pixels{};
    RasterState state{};
    state.cull_mode = CullMode::None;
    stream << vertices.copy_from(luisa::span{points})
           << ext->clear_render_target(target.view(), make_float4(0.f, 0.f, 0.f, 0.f))
           << shader().draw(triangle(vertices), mesh, Viewport{0u, 0u, dim, dim}, state, nullptr, target)
           << target.copy_to(luisa::span{pixels})
           << synchronize();

    uint32_t covered = 0u;
    uint32_t vs_fail = 0u;
    uint32_t ps_fail = 0u;
    uint32_t quad_fail = 0u;
    for (auto px : pixels) {
        if (px.w != 0.f) {
            ++covered;
            if (px.x != 1.f) { ++vs_fail; }
            if (px.y != 1.f) { ++ps_fail; }
            if (px.z != 1.f) { ++quad_fail; }
        }
    }
    expect(covered == count) << "expected all " << count << " pixels covered, got " << covered;
    expect(vs_fail == 0u) << "vertex subgroup check failed on " << vs_fail << " pixels";
    expect(ps_fail == 0u) << "fragment subgroup check failed on " << ps_fail << " pixels";
    expect(quad_fail == 0u) << "fragment quad check failed on " << quad_fail << " pixels";
    LUISA_INFO("test_raster_subgroup '{}' passed: covered={}/{} vs_fail={} ps_fail={} quad_fail={}",
               backend, covered, count, vs_fail, ps_fail, quad_fail);
    return 0;
}
