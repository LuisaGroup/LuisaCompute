#include "fallback_texture.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <type_traits>

#include <luisa/core/logging.h>

#include "../common/env_flag.h"

namespace {

template<size_t Width>
[[nodiscard]] constexpr uint64_t full_lane_mask() noexcept {
    static_assert(Width < 64u);
    return (uint64_t{1u} << Width) - 1u;
}

[[nodiscard]] constexpr uint64_t lane_mask(
    uint32_t lane_count) noexcept {
    return lane_count >= 64u ? ~uint64_t{0u} :
                               (uint64_t{1u} << lane_count) - 1u;
}

using Sampler = luisa::compute::Sampler;
using Address = Sampler::Address;
using Filter = Sampler::Filter;

[[nodiscard]] LUISA_FORCE_INLINE float fast_floor_f32(float x) noexcept {
    if (std::fabs(x) < 8388608.0f) [[likely]] {
        auto i = static_cast<int32_t>(x);
        auto f = static_cast<float>(i);
        return f - static_cast<float>(f > x);
    }
    return std::floor(x);
}

template<Address Mode>
[[nodiscard]] LUISA_FORCE_INLINE float texture_coordinate_point_unchecked(
    float uv, float size) noexcept {
    constexpr auto invalid_coordinate = 65536.0f;
    if constexpr (Mode == Address::EDGE) {
        uv = std::clamp(
            uv, 0.0f, luisa::one_minus_epsilon);
    } else if constexpr (Mode == Address::REPEAT) {
        uv -= fast_floor_f32(uv);
    } else if constexpr (Mode == Address::MIRROR) {
        uv = std::abs(uv);
        // fmod(x, 2) compiled to a serialized x87 fprem sequence on the
        // measured x86 host. The quotient/remainder identity is equivalent
        // for finite non-negative float inputs and vectorizes to ordinary
        // floor/multiply/subtract operations.
        uv -= fast_floor_f32(uv * 0.5f) * 2.0f;
        uv = uv < 1.0f ? uv : 2.0f - uv;
        uv = std::min(uv, luisa::one_minus_epsilon);
    } else {
        static_assert(Mode == Address::ZERO);
        if (uv < 0.0f || uv >= 1.0f) {
            return invalid_coordinate;
        }
    }
    return uv * size;
}

template<Address Mode>
[[nodiscard]] LUISA_FORCE_INLINE float texture_coordinate_point(
    float uv, float size) noexcept {
    return std::isfinite(uv) && size > 0.0f ?
               texture_coordinate_point_unchecked<Mode>(uv, size) :
               65536.0f;
}

template<uint32_t Dimension, Address Mode>
[[nodiscard]] LUISA_FORCE_INLINE luisa::float4 sample_point(
    luisa::compute::fallback::FallbackHostTextureView view,
    float u, float v, float w) noexcept {
    static_assert(Dimension == 2u || Dimension == 3u);
    auto size = view.size3d();
    auto x = static_cast<uint32_t>(
        texture_coordinate_point<Mode>(
            u, static_cast<float>(size.x)));
    auto y = static_cast<uint32_t>(
        texture_coordinate_point<Mode>(
            v, static_cast<float>(size.y)));
    if constexpr (Dimension == 2u) {
        return view.read2d<float>(luisa::make_uint2(x, y));
    } else {
        auto z = static_cast<uint32_t>(
            texture_coordinate_point<Mode>(
                w, static_cast<float>(size.z)));
        return view.read3d<float>(luisa::make_uint3(x, y, z));
    }
}

struct LinearCoordinate {
    uint32_t lo;
    uint32_t hi;
    float t;
};

template<Address Mode>
[[nodiscard]] LUISA_FORCE_INLINE LinearCoordinate
texture_coordinate_linear_precomputed(
    float uv, float size, float) noexcept {
    constexpr auto invalid_coordinate = 65536u;
    if (!(size > 0.0f) || !std::isfinite(size) || !std::isfinite(uv)) {
        return {invalid_coordinate, invalid_coordinate, 0.0f};
    }
    if constexpr (Mode == Address::ZERO) {
        auto position = uv * size - 0.5f;
        if (!std::isfinite(position)) {
            return {invalid_coordinate, invalid_coordinate, 0.0f};
        }
        auto lower = fast_floor_f32(position);
        auto upper = lower + 1.0f;
        auto encode = [size](float index) noexcept {
            return index >= 0.0f && index < size ?
                       static_cast<uint32_t>(index) :
                       invalid_coordinate;
        };
        return {encode(lower), encode(upper), position - lower};
    } else if constexpr (Mode == Address::REPEAT) {
        auto f = uv - fast_floor_f32(uv);
        if (!(f >= 0.0f && f < 1.0f)) { f = 0.0f; }
        auto px = f * size - 0.5f;
        auto fl = fast_floor_f32(px);
        auto t = px - fl;
        auto i0 = static_cast<int32_t>(fl);
        auto i1 = i0 + 1;
        auto isize = static_cast<int32_t>(size);
        auto w0 = i0 < 0 ? (isize - 1) : (i0 >= isize ? (isize - 1) : i0);
        auto w1 = i1 < 0 ? 0 : (i1 >= isize ? 0 : i1);
        return {static_cast<uint32_t>(w0), static_cast<uint32_t>(w1), t};
    } else {
        auto folded = uv;
        if constexpr (Mode == Address::MIRROR) {
            auto raw_a = std::fabs(uv);
            auto a = raw_a - fast_floor_f32(raw_a * 0.5f) * 2.0f;
            if (!(a >= 0.0f && a < 2.0f)) { a = 0.0f; }
            folded = a < 1.0f ? a : (2.0f - a);
        }
        auto px = folded * size - 0.5f;
        auto isize = static_cast<uint32_t>(size);
        if (px <= 0.0f) {
            return {0u, 0u, 0.0f};
        }
        if (px >= size - 1.0f) {
            return {isize - 1u, isize - 1u, 0.0f};
        }
        auto fl = fast_floor_f32(px);
        auto i0 = static_cast<uint32_t>(fl);
        return {
            std::min(i0, isize - 1u),
            std::min(i0 + 1u, isize - 1u),
            px - fl,
        };
    }
}

template<Address Mode>
[[nodiscard]] LUISA_FORCE_INLINE LinearCoordinate
texture_coordinate_linear(float uv, float size) noexcept {
    return texture_coordinate_linear_precomputed<Mode>(
        uv, size, 0.5f / size);
}

template<uint32_t Dimension, Address Mode>
[[nodiscard]] LUISA_FORCE_INLINE luisa::float4 sample_linear(
    luisa::compute::fallback::FallbackHostTextureView view,
    float u, float v, float w) noexcept {
    static_assert(Dimension == 2u || Dimension == 3u);
    auto size = view.size3d();
    auto x = texture_coordinate_linear<Mode>(
        u, static_cast<float>(size.x));
    auto y = texture_coordinate_linear<Mode>(
        v, static_cast<float>(size.y));
    auto lerp = [](luisa::float4 a, luisa::float4 b, float t) noexcept {
        return a + (b - a) * t;
    };
    if constexpr (Dimension == 2u) {
        auto v00 = view.read2d<float>(luisa::make_uint2(x.lo, y.lo));
        auto v01 = view.read2d<float>(luisa::make_uint2(x.hi, y.lo));
        auto v10 = view.read2d<float>(luisa::make_uint2(x.lo, y.hi));
        auto v11 = view.read2d<float>(luisa::make_uint2(x.hi, y.hi));
        return lerp(
            lerp(v00, v01, x.t),
            lerp(v10, v11, x.t), y.t);
    } else {
        auto z = texture_coordinate_linear<Mode>(
            w, static_cast<float>(size.z));
        auto v000 = view.read3d<float>(
            luisa::make_uint3(x.lo, y.lo, z.lo));
        auto v001 = view.read3d<float>(
            luisa::make_uint3(x.hi, y.lo, z.lo));
        auto v010 = view.read3d<float>(
            luisa::make_uint3(x.lo, y.hi, z.lo));
        auto v011 = view.read3d<float>(
            luisa::make_uint3(x.hi, y.hi, z.lo));
        auto v100 = view.read3d<float>(
            luisa::make_uint3(x.lo, y.lo, z.hi));
        auto v101 = view.read3d<float>(
            luisa::make_uint3(x.hi, y.lo, z.hi));
        auto v110 = view.read3d<float>(
            luisa::make_uint3(x.lo, y.hi, z.hi));
        auto v111 = view.read3d<float>(
            luisa::make_uint3(x.hi, y.hi, z.hi));
        return lerp(
            lerp(lerp(v000, v001, x.t),
                 lerp(v010, v011, x.t), y.t),
            lerp(lerp(v100, v101, x.t),
                 lerp(v110, v111, x.t), y.t),
            z.t);
    }
}

template<Filter FilterMode, Address AddressMode>
[[nodiscard]] LUISA_FORCE_INLINE float sample_byte1_2d(
    const uint8_t *data, luisa::uint2 size,
    float u, float v,
    float half_inverse_width,
    float half_inverse_height) noexcept {
    static_assert(
        FilterMode == Filter::POINT ||
        FilterMode == Filter::LINEAR_POINT ||
        FilterMode == Filter::LINEAR_LINEAR ||
        FilterMode == Filter::ANISOTROPIC);
    auto read = [=](uint32_t x, uint32_t y) noexcept {
        if (x >= size.x || y >= size.y) [[unlikely]] { return 0.0f; }
        auto index = static_cast<size_t>(y) * size.x + x;
        return static_cast<float>(data[index]) * (1.0f / 255.0f);
    };
    if constexpr (FilterMode == Filter::POINT) {
        auto x = static_cast<uint32_t>(
            texture_coordinate_point<AddressMode>(
                u, static_cast<float>(size.x)));
        auto y = static_cast<uint32_t>(
            texture_coordinate_point<AddressMode>(
                v, static_cast<float>(size.y)));
        return read(x, y);
    } else {
        auto x = texture_coordinate_linear_precomputed<AddressMode>(
            u, static_cast<float>(size.x), half_inverse_width);
        auto y = texture_coordinate_linear_precomputed<AddressMode>(
            v, static_cast<float>(size.y), half_inverse_height);
        auto v00 = read(x.lo, y.lo);
        auto v01 = read(x.hi, y.lo);
        auto v10 = read(x.lo, y.hi);
        auto v11 = read(x.hi, y.hi);
        auto row0 = v00 + (v01 - v00) * x.t;
        auto row1 = v10 + (v11 - v10) * x.t;
        return row0 + (row1 - row0) * y.t;
    }
}

template<size_t Width, Filter FilterMode, Address AddressMode>
LUISA_FORCE_INLINE void sample_byte1_2d_lane(
    const uint8_t *data, luisa::uint2 size,
    const float *u, const float *v, float *values,
    float half_inverse_width, float half_inverse_height,
    uint32_t lane) noexcept {
    auto value = sample_byte1_2d<FilterMode, AddressMode>(
        data, size, u[lane], v[lane],
        half_inverse_width, half_inverse_height);
    values[lane] = value;
    values[Width + lane] = 0.0f;
    values[2u * Width + lane] = 0.0f;
    values[3u * Width + lane] = 0.0f;
}

template<size_t Width, Filter FilterMode, Address AddressMode>
LUISA_FORCE_INLINE void sample_byte1_2d_packet(
    luisa::compute::fallback::FallbackHostTextureView view,
    uint64_t active_mask_bits,
    const float *u, const float *v, float *values) noexcept {
    auto size = view.size2d();
    auto *data = reinterpret_cast<const uint8_t *>(view.data());
    auto half_inverse_width = 0.5f / static_cast<float>(size.x);
    auto half_inverse_height = 0.5f / static_cast<float>(size.y);
    if (active_mask_bits == full_lane_mask<Width>()) {
#if defined(__GNUC__)
#pragma GCC ivdep
#endif
        for (auto lane = 0u; lane < Width; lane++) {
            sample_byte1_2d_lane<Width, FilterMode, AddressMode>(
                data, size, u, v, values,
                half_inverse_width, half_inverse_height, lane);
        }
    } else {
        for (auto remaining = active_mask_bits; remaining != 0u;
             remaining &= remaining - 1u) {
            auto lane = static_cast<uint32_t>(
                std::countr_zero(remaining));
            sample_byte1_2d_lane<Width, FilterMode, AddressMode>(
                data, size, u, v, values,
                half_inverse_width, half_inverse_height, lane);
        }
    }
}

template<size_t Width, Filter FilterMode, Address AddressMode, typename ReadTexel>
LUISA_FORCE_INLINE void sample_rgba_2d_lane(
    luisa::uint2 size,
    const float *u, const float *v, float *values,
    float half_inverse_width, float half_inverse_height,
    uint32_t lane, ReadTexel &&read_texel) noexcept {
    auto store = [&](luisa::float4 pixel) noexcept {
        values[lane] = pixel.x;
        values[Width + lane] = pixel.y;
        values[2u * Width + lane] = pixel.z;
        values[3u * Width + lane] = pixel.w;
    };
    auto read_checked = [&](uint32_t x, uint32_t y) noexcept -> luisa::float4 {
        if (x >= size.x || y >= size.y) [[unlikely]] {
            return luisa::make_float4(0.0f);
        }
        return read_texel(static_cast<size_t>(y) * size.x + x);
    };
    if constexpr (FilterMode == Filter::POINT) {
        auto x = static_cast<uint32_t>(
            texture_coordinate_point<AddressMode>(
                u[lane], static_cast<float>(size.x)));
        auto y = static_cast<uint32_t>(
            texture_coordinate_point<AddressMode>(
                v[lane], static_cast<float>(size.y)));
        store(read_checked(x, y));
    } else {
        auto x = texture_coordinate_linear_precomputed<AddressMode>(
            u[lane], static_cast<float>(size.x), half_inverse_width);
        auto y = texture_coordinate_linear_precomputed<AddressMode>(
            v[lane], static_cast<float>(size.y), half_inverse_height);
        luisa::float4 v00, v01, v10, v11;
        if ((x.lo < size.x) & (x.hi < size.x) &
            (y.lo < size.y) & (y.hi < size.y)) [[likely]] {
            const auto row0_base = static_cast<size_t>(y.lo) * size.x;
            const auto row1_base = static_cast<size_t>(y.hi) * size.x;
            v00 = read_texel(row0_base + x.lo);
            v01 = read_texel(row0_base + x.hi);
            v10 = read_texel(row1_base + x.lo);
            v11 = read_texel(row1_base + x.hi);
        } else {
            v00 = read_checked(x.lo, y.lo);
            v01 = read_checked(x.hi, y.lo);
            v10 = read_checked(x.lo, y.hi);
            v11 = read_checked(x.hi, y.hi);
        }
        auto row0 = v00 + (v01 - v00) * x.t;
        auto row1 = v10 + (v11 - v10) * x.t;
        store(row0 + (row1 - row0) * y.t);
    }
}

template<size_t Width, Filter FilterMode, Address AddressMode, typename ReadTexel>
LUISA_FORCE_INLINE void sample_rgba_2d_packet(
    luisa::uint2 size, uint64_t active_mask_bits,
    const float *u, const float *v, float *values,
    ReadTexel &&read_texel) noexcept {
    if (size.x == 0u || size.y == 0u) [[unlikely]] {
        for (auto remaining = active_mask_bits; remaining != 0u;
             remaining &= remaining - 1u) {
            auto lane = static_cast<uint32_t>(std::countr_zero(remaining));
            values[lane] = 0.0f;
            values[Width + lane] = 0.0f;
            values[2u * Width + lane] = 0.0f;
            values[3u * Width + lane] = 0.0f;
        }
        return;
    }
    auto half_inverse_width = 0.5f / static_cast<float>(size.x);
    auto half_inverse_height = 0.5f / static_cast<float>(size.y);
    if (active_mask_bits == full_lane_mask<Width>()) {
#if defined(__GNUC__)
#pragma GCC ivdep
#endif
        for (auto lane = 0u; lane < Width; lane++) {
            sample_rgba_2d_lane<Width, FilterMode, AddressMode>(
                size, u, v, values,
                half_inverse_width, half_inverse_height, lane,
                read_texel);
        }
    } else {
        for (auto remaining = active_mask_bits; remaining != 0u;
             remaining &= remaining - 1u) {
            auto lane = static_cast<uint32_t>(
                std::countr_zero(remaining));
            sample_rgba_2d_lane<Width, FilterMode, AddressMode>(
                size, u, v, values,
                half_inverse_width, half_inverse_height, lane,
                read_texel);
        }
    }
}

template<uint32_t Dimension, Filter FilterMode, Address AddressMode>
[[nodiscard]] LUISA_FORCE_INLINE luisa::float4 sample_spatial(
    luisa::compute::fallback::FallbackHostTextureView view,
    float u, float v, float w) noexcept {
    if constexpr (FilterMode == Filter::POINT) {
        return sample_point<Dimension, AddressMode>(view, u, v, w);
    } else {
        return sample_linear<Dimension, AddressMode>(view, u, v, w);
    }
}

template<uint32_t Dimension, Filter FilterMode, Address AddressMode>
[[nodiscard]] LUISA_FORCE_INLINE luisa::float4 sample_texture(
    luisa::compute::fallback::FallbackTexture *texture,
    uint32_t base_level, float u, float v, float w,
    float level) noexcept {
    auto total_mip_levels = texture->mip_levels();
    if (base_level >= total_mip_levels) { return {}; }
    auto mip_levels = total_mip_levels - base_level;
    if (std::isnan(level) || level < 0.0f) { level = 0.0f; }
    if (!std::isfinite(level)) {
        level = static_cast<float>(mip_levels - 1u);
    }
    auto spatial = [&](uint32_t mip) noexcept {
        auto view = texture->view(base_level + mip);
        return sample_spatial<Dimension, FilterMode, AddressMode>(
            view, u, v, w);
    };
    if (level <= 0.0f || mip_levels == 1u) {
        return spatial(0u);
    }
    auto last_level = mip_levels - 1u;
    if (level >= static_cast<float>(last_level)) {
        return spatial(last_level);
    }
    if constexpr (FilterMode == Filter::POINT ||
                  FilterMode == Filter::LINEAR_POINT) {
        auto nearest_level = static_cast<uint32_t>(
            fast_floor_f32(level + 0.5f));
        return spatial(std::min(nearest_level, last_level));
    }
    auto level0 = static_cast<uint32_t>(level);
    auto value0 = spatial(level0);
    auto value1 = spatial(level0 + 1u);
    auto t = level - static_cast<float>(level0);
    return value0 + (value1 - value0) * t;
}

template<size_t Width, uint32_t Dimension,
         Filter FilterMode, Address AddressMode>
LUISA_FORCE_INLINE void sample_packet_fixed_specialized(
    luisa::compute::fallback::FallbackTexture *texture,
    uint32_t base_level, uint64_t active_mask_bits, const float *u,
    const float *v, const float *w, const float *levels,
    float *values) noexcept {
    active_mask_bits &= full_lane_mask<Width>();
    if (active_mask_bits == 0u) { return; }
    auto store_pixel = [&](uint32_t lane, luisa::float4 pixel) noexcept {
        for (auto component = 0u; component < 4u; component++) {
            values[component * Width + lane] = pixel[component];
        }
    };
    auto visit_lanes = [&](auto &&sample_lane) noexcept {
        if (active_mask_bits == full_lane_mask<Width>()) {
            for (auto lane = 0u; lane < Width; lane++) {
                sample_lane(lane);
            }
        } else {
            for (auto remaining = active_mask_bits; remaining != 0u;
                 remaining &= remaining - 1u) {
                auto lane = static_cast<uint32_t>(
                    std::countr_zero(remaining));
                sample_lane(lane);
            }
        }
    };

    // Stored-sampler calls without an explicit level are the common graphics
    // path. The texture, mip and pixel format are packet-invariant after the
    // bindless cohort has been grouped, so resolve them once rather than once
    // per lane. BYTE1 additionally bypasses the generic pixel-format switch
    // for each of the four bilinear taps.
    if (levels == nullptr && base_level < texture->mip_levels()) {
        auto view = texture->view(base_level);
        if constexpr (Dimension == 2u) {
            switch (view.storage()) {
                case luisa::compute::PixelStorage::BYTE1:
                    sample_byte1_2d_packet<
                        Width, FilterMode, AddressMode>(
                        view, active_mask_bits, u, v, values);
                    return;
                case luisa::compute::PixelStorage::BYTE4: {
                    auto *bytes = reinterpret_cast<const uint8_t *>(view.data());
                    constexpr float inv_255 = 1.0f / 255.0f;
                    sample_rgba_2d_packet<Width, FilterMode, AddressMode>(
                        view.size2d(), active_mask_bits, u, v, values,
                        [bytes](size_t idx) noexcept {
                            const auto *p = bytes + idx * 4u;
                            return luisa::make_float4(
                                static_cast<float>(p[0]) * inv_255,
                                static_cast<float>(p[1]) * inv_255,
                                static_cast<float>(p[2]) * inv_255,
                                static_cast<float>(p[3]) * inv_255);
                        });
                    return;
                }
                case luisa::compute::PixelStorage::BYTE4_SRGB: {
                    auto *bytes = reinterpret_cast<const uint8_t *>(view.data());
                    const auto &lut =
                        luisa::compute::fallback::host_texture_detail::srgb_byte_to_linear_lut();
                    constexpr float inv_255 = 1.0f / 255.0f;
                    sample_rgba_2d_packet<Width, FilterMode, AddressMode>(
                        view.size2d(), active_mask_bits, u, v, values,
                        [bytes, &lut](size_t idx) noexcept {
                            const auto *p = bytes + idx * 4u;
                            return luisa::make_float4(
                                lut[p[0]], lut[p[1]], lut[p[2]],
                                static_cast<float>(p[3]) * inv_255);
                        });
                    return;
                }
                case luisa::compute::PixelStorage::FLOAT4: {
                    auto *floats = reinterpret_cast<const float *>(view.data());
                    sample_rgba_2d_packet<Width, FilterMode, AddressMode>(
                        view.size2d(), active_mask_bits, u, v, values,
                        [floats](size_t idx) noexcept {
                            const auto *p = floats + idx * 4u;
                            return luisa::make_float4(p[0], p[1], p[2], p[3]);
                        });
                    return;
                }
                case luisa::compute::PixelStorage::HALF4: {
                    auto *halves = reinterpret_cast<const luisa::half *>(view.data());
                    sample_rgba_2d_packet<Width, FilterMode, AddressMode>(
                        view.size2d(), active_mask_bits, u, v, values,
                        [halves](size_t idx) noexcept {
                            const auto *p = halves + idx * 4u;
                            return luisa::make_float4(
                                static_cast<float>(p[0]),
                                static_cast<float>(p[1]),
                                static_cast<float>(p[2]),
                                static_cast<float>(p[3]));
                        });
                    return;
                }
                default: break;
            }
        }
        visit_lanes([&](uint32_t lane) noexcept {
            store_pixel(
                lane,
                sample_spatial<Dimension, FilterMode, AddressMode>(
                    view, u[lane], v[lane], w[lane]));
        });
        return;
    }

    visit_lanes([&](uint32_t lane) noexcept {
        store_pixel(
            lane,
            sample_texture<Dimension, FilterMode, AddressMode>(
                texture, base_level, u[lane], v[lane], w[lane],
                levels == nullptr ? 0.0f : levels[lane]));
    });
}

template<size_t Width, uint32_t Dimension, Filter FilterMode>
void sample_packet_fixed_address(
    luisa::compute::fallback::FallbackTexture *texture,
    uint32_t base_level, Address address,
    uint64_t active_mask_bits, const float *u,
    const float *v, const float *w, const float *levels,
    float *values) noexcept {
    switch (address) {
        case Address::EDGE:
            sample_packet_fixed_specialized<
                Width, Dimension, FilterMode, Address::EDGE>(
                texture, base_level, active_mask_bits,
                u, v, w, levels, values);
            break;
        case Address::REPEAT:
            sample_packet_fixed_specialized<
                Width, Dimension, FilterMode, Address::REPEAT>(
                texture, base_level, active_mask_bits,
                u, v, w, levels, values);
            break;
        case Address::MIRROR:
            sample_packet_fixed_specialized<
                Width, Dimension, FilterMode, Address::MIRROR>(
                texture, base_level, active_mask_bits,
                u, v, w, levels, values);
            break;
        case Address::ZERO:
            sample_packet_fixed_specialized<
                Width, Dimension, FilterMode, Address::ZERO>(
                texture, base_level, active_mask_bits,
                u, v, w, levels, values);
            break;
    }
}

template<size_t Width, uint32_t Dimension>
void sample_packet_fixed_dimension(
    luisa::compute::fallback::FallbackTexture *texture,
    Sampler sampler, uint32_t base_level, uint64_t active_mask_bits,
    const float *u, const float *v, const float *w,
    const float *levels, float *values) noexcept {
    switch (sampler.filter()) {
        case Filter::POINT:
            sample_packet_fixed_address<Width, Dimension, Filter::POINT>(
                texture, base_level, sampler.address(), active_mask_bits,
                u, v, w, levels, values);
            break;
        case Filter::LINEAR_POINT:
            sample_packet_fixed_address<
                Width, Dimension, Filter::LINEAR_POINT>(
                texture, base_level, sampler.address(), active_mask_bits,
                u, v, w, levels, values);
            break;
        case Filter::LINEAR_LINEAR:
            sample_packet_fixed_address<
                Width, Dimension, Filter::LINEAR_LINEAR>(
                texture, base_level, sampler.address(), active_mask_bits,
                u, v, w, levels, values);
            break;
        case Filter::ANISOTROPIC:
            sample_packet_fixed_address<
                Width, Dimension, Filter::ANISOTROPIC>(
                texture, base_level, sampler.address(), active_mask_bits,
                u, v, w, levels, values);
            break;
    }
}

template<size_t Width>
void sample_packet_fixed(
    luisa::compute::fallback::FallbackTexture *texture,
    Sampler sampler, uint32_t base_level, uint64_t active_mask_bits,
    const float *u, const float *v, const float *w,
    const float *levels, float *values) noexcept {
    if (texture->dimension() == 2u) {
        sample_packet_fixed_dimension<Width, 2u>(
            texture, sampler, base_level, active_mask_bits,
            u, v, w, levels, values);
    } else {
        sample_packet_fixed_dimension<Width, 3u>(
            texture, sampler, base_level, active_mask_bits,
            u, v, w, levels, values);
    }
}

void sample_packet_dynamic(
    luisa::compute::fallback::FallbackTexture *texture,
    Sampler sampler, uint32_t base_level, uint32_t lane_count,
    uint64_t active_mask_bits, const float *u,
    const float *v, const float *w, const float *levels,
    float *values) noexcept {
    active_mask_bits &= lane_mask(lane_count);
    for (auto remaining = active_mask_bits; remaining != 0u;
         remaining &= remaining - 1u) {
        auto lane = static_cast<uint32_t>(std::countr_zero(remaining));
        std::array<float, 4u> pixel{};
        sample_packet_fixed<1u>(
            texture, sampler, base_level, 1u,
            u + lane, v + lane, w + lane,
            levels == nullptr ? nullptr : levels + lane,
            pixel.data());
        for (auto component = 0u; component < 4u; component++) {
            values[component * lane_count + lane] = pixel[component];
        }
    }
}

template<typename T>
[[nodiscard]] auto read_pixel(
    luisa::compute::fallback::FallbackTexture *texture,
    luisa::compute::fallback::FallbackHostTextureView view,
    uint32_t x, uint32_t y, uint32_t z) noexcept {
    return texture->dimension() == 2u ?
               view.read2d<T>(luisa::make_uint2(x, y)) :
               view.read3d<T>(luisa::make_uint3(x, y, z));
}

template<typename T>
[[nodiscard]] constexpr auto native_four_channel_storage() noexcept {
    if constexpr (std::is_same_v<T, float>) {
        return luisa::compute::PixelStorage::FLOAT4;
    } else {
        static_assert(std::is_same_v<T, uint32_t>);
        return luisa::compute::PixelStorage::INT4;
    }
}

template<typename T, size_t Width>
[[nodiscard]] bool read_contiguous_native_four_channel(
    luisa::compute::fallback::FallbackTexture *texture,
    luisa::compute::fallback::FallbackHostTextureView view,
    uint32_t x, uint32_t y, T *values) noexcept {
    static_assert(sizeof(luisa::Vector<T, 4u>) == sizeof(T) * 4u);
    if (!texture->contiguous_packets_enabled() ||
        view.storage() != native_four_channel_storage<T>()) {
        return false;
    }
    auto size = view.size2d();
    if (x >= size.x || y >= size.y || Width > size.x - x) {
        return false;
    }
    auto pixel_index = static_cast<size_t>(y) * size.x + x;
    std::array<luisa::Vector<T, 4u>, Width> pixels{};
    std::memcpy(
        pixels.data(),
        view.data() + pixel_index * sizeof(luisa::Vector<T, 4u>),
        sizeof(pixels));
    for (auto component = 0u; component < 4u; component++) {
        for (auto lane = 0u; lane < Width; lane++) {
            values[component * Width + lane] = pixels[lane][component];
        }
    }
    return true;
}

template<typename T, size_t Width>
[[nodiscard]] bool write_contiguous_native_four_channel(
    luisa::compute::fallback::FallbackTexture *texture,
    luisa::compute::fallback::FallbackHostTextureView view,
    uint32_t x, uint32_t y, const T *values) noexcept {
    static_assert(sizeof(luisa::Vector<T, 4u>) == sizeof(T) * 4u);
    if (!texture->contiguous_packets_enabled() ||
        view.storage() != native_four_channel_storage<T>()) {
        return false;
    }
    auto size = view.size2d();
    if (x >= size.x || y >= size.y || Width > size.x - x) {
        return false;
    }
    auto pixel_index = static_cast<size_t>(y) * size.x + x;
    std::array<luisa::Vector<T, 4u>, Width> pixels{};
    for (auto lane = 0u; lane < Width; lane++) {
        for (auto component = 0u; component < 4u; component++) {
            pixels[lane][component] = values[component * Width + lane];
        }
    }
    std::memcpy(
        view.data() + pixel_index * sizeof(luisa::Vector<T, 4u>),
        pixels.data(), sizeof(pixels));
    return true;
}

template<typename T, size_t Width>
void read_packet_fixed(
    luisa::compute::fallback::FallbackTexture *texture, uint32_t level,
    uint64_t active_mask_bits, const uint32_t *x,
    const uint32_t *y, const uint32_t *z, T *values) noexcept {
    active_mask_bits &= full_lane_mask<Width>();
    if (active_mask_bits == 0u) { return; }
    auto view = texture->view(level);
    auto contiguous = active_mask_bits == full_lane_mask<Width>() &&
                      texture->dimension() == 2u;
    for (auto lane = 1u; lane < Width && contiguous; lane++) {
        contiguous = x[lane] == x[0u] + lane &&
                     y[lane] == y[0u] && z[lane] == z[0u];
    }
    if (contiguous && read_contiguous_native_four_channel<T, Width>(
                          texture, view, x[0u], y[0u], values)) {
        return;
    }
    auto first_lane = static_cast<uint32_t>(
        std::countr_zero(active_mask_bits));
    auto broadcast = true;
    for (auto remaining = active_mask_bits &
                          (active_mask_bits - 1u);
         remaining != 0u; remaining &= remaining - 1u) {
        auto lane = static_cast<uint32_t>(std::countr_zero(remaining));
        broadcast &= x[lane] == x[first_lane] &&
                     y[lane] == y[first_lane] &&
                     z[lane] == z[first_lane];
    }
    if (broadcast) {
        auto pixel = read_pixel<T>(
            texture, view, x[first_lane], y[first_lane], z[first_lane]);
        for (auto remaining = active_mask_bits; remaining != 0u;
             remaining &= remaining - 1u) {
            auto lane = static_cast<uint32_t>(std::countr_zero(remaining));
            for (auto component = 0u; component < 4u; component++) {
                values[component * Width + lane] = pixel[component];
            }
        }
        return;
    }
    if (contiguous) {
        for (auto lane = 0u; lane < Width; lane++) {
            auto pixel = view.read2d<T>(luisa::make_uint2(x[lane], y[lane]));
            for (auto component = 0u; component < 4u; component++) {
                values[component * Width + lane] = pixel[component];
            }
        }
        return;
    }
    for (auto remaining = active_mask_bits; remaining != 0u;
         remaining &= remaining - 1u) {
        auto lane = static_cast<uint32_t>(std::countr_zero(remaining));
        auto pixel = read_pixel<T>(
            texture, view, x[lane], y[lane], z[lane]);
        for (auto component = 0u; component < 4u; component++) {
            values[component * Width + lane] = pixel[component];
        }
    }
}

template<typename T>
void read_packet_dynamic(
    luisa::compute::fallback::FallbackTexture *texture, uint32_t level,
    uint32_t lane_count, uint64_t active_mask_bits,
    const uint32_t *x, const uint32_t *y, const uint32_t *z,
    T *values) noexcept {
    active_mask_bits &= lane_mask(lane_count);
    if (active_mask_bits == 0u) { return; }
    auto view = texture->view(level);
    for (auto remaining = active_mask_bits; remaining != 0u;
         remaining &= remaining - 1u) {
        auto lane = static_cast<uint32_t>(std::countr_zero(remaining));
        auto pixel = read_pixel<T>(
            texture, view, x[lane], y[lane], z[lane]);
        for (auto component = 0u; component < 4u; component++) {
            values[component * lane_count + lane] = pixel[component];
        }
    }
}

template<typename T>
void read_packet(
    luisa::compute::fallback::FallbackTexture *texture, uint32_t level,
    uint32_t lane_count, uint64_t active_mask_bits,
    const uint32_t *x, const uint32_t *y, const uint32_t *z,
    T *values) noexcept {
    switch (lane_count) {
        case 1u:
            read_packet_fixed<T, 1u>(
                texture, level, active_mask_bits, x, y, z, values);
            break;
        case 2u:
            read_packet_fixed<T, 2u>(
                texture, level, active_mask_bits, x, y, z, values);
            break;
        case 4u:
            read_packet_fixed<T, 4u>(
                texture, level, active_mask_bits, x, y, z, values);
            break;
        case 8u:
            read_packet_fixed<T, 8u>(
                texture, level, active_mask_bits, x, y, z, values);
            break;
        case 16u:
            read_packet_fixed<T, 16u>(
                texture, level, active_mask_bits, x, y, z, values);
            break;
        default:
            read_packet_dynamic(
                texture, level, lane_count, active_mask_bits,
                x, y, z, values);
            break;
    }
}

template<typename T, size_t Width>
void write_packet_fixed(
    luisa::compute::fallback::FallbackTexture *texture, uint32_t level,
    uint64_t active_mask_bits, const uint32_t *x,
    const uint32_t *y, const uint32_t *z, const T *values) noexcept {
    active_mask_bits &= full_lane_mask<Width>();
    if (active_mask_bits == 0u) { return; }
    auto view = texture->view(level);
    auto write_lane = [&](uint32_t lane) noexcept {
        auto pixel = luisa::Vector<T, 4u>{
            values[lane], values[Width + lane],
            values[2u * Width + lane], values[3u * Width + lane]};
        if (texture->dimension() == 2u) {
            view.write2d(luisa::make_uint2(x[lane], y[lane]), pixel);
        } else {
            view.write3d(
                luisa::make_uint3(x[lane], y[lane], z[lane]), pixel);
        }
    };
    auto contiguous = active_mask_bits == full_lane_mask<Width>() &&
                      texture->dimension() == 2u;
    for (auto lane = 1u; lane < Width && contiguous; lane++) {
        contiguous = x[lane] == x[0u] + lane &&
                     y[lane] == y[0u] && z[lane] == z[0u];
    }
    if (contiguous) {
        if (write_contiguous_native_four_channel<T, Width>(
                texture, view, x[0u], y[0u], values)) {
            return;
        }
        for (auto lane = 0u; lane < Width; lane++) { write_lane(lane); }
        return;
    }
    for (auto remaining = active_mask_bits; remaining != 0u;
         remaining &= remaining - 1u) {
        write_lane(static_cast<uint32_t>(std::countr_zero(remaining)));
    }
}

template<typename T>
void write_packet_dynamic(
    luisa::compute::fallback::FallbackTexture *texture, uint32_t level,
    uint32_t lane_count, uint64_t active_mask_bits,
    const uint32_t *x, const uint32_t *y, const uint32_t *z,
    const T *values) noexcept {
    active_mask_bits &= lane_mask(lane_count);
    if (active_mask_bits == 0u) { return; }
    auto view = texture->view(level);
    for (auto remaining = active_mask_bits; remaining != 0u;
         remaining &= remaining - 1u) {
        auto lane = static_cast<uint32_t>(std::countr_zero(remaining));
        auto pixel = luisa::Vector<T, 4u>{
            values[lane], values[lane_count + lane],
            values[2u * lane_count + lane],
            values[3u * lane_count + lane]};
        if (texture->dimension() == 2u) {
            view.write2d(luisa::make_uint2(x[lane], y[lane]), pixel);
        } else {
            view.write3d(
                luisa::make_uint3(x[lane], y[lane], z[lane]), pixel);
        }
    }
}

template<typename T>
void write_packet(
    luisa::compute::fallback::FallbackTexture *texture, uint32_t level,
    uint32_t lane_count, uint64_t active_mask_bits,
    const uint32_t *x, const uint32_t *y, const uint32_t *z,
    const T *values) noexcept {
    switch (lane_count) {
        case 1u:
            write_packet_fixed<T, 1u>(
                texture, level, active_mask_bits, x, y, z, values);
            break;
        case 2u:
            write_packet_fixed<T, 2u>(
                texture, level, active_mask_bits, x, y, z, values);
            break;
        case 4u:
            write_packet_fixed<T, 4u>(
                texture, level, active_mask_bits, x, y, z, values);
            break;
        case 8u:
            write_packet_fixed<T, 8u>(
                texture, level, active_mask_bits, x, y, z, values);
            break;
        case 16u:
            write_packet_fixed<T, 16u>(
                texture, level, active_mask_bits, x, y, z, values);
            break;
        default:
            write_packet_dynamic(
                texture, level, lane_count, active_mask_bits,
                x, y, z, values);
            break;
    }
}

}// namespace

namespace luisa::compute::fallback {

FallbackTexture::FallbackTexture(
    PixelStorage storage, uint dimension, uint3 size,
    uint mip_levels) noexcept
    : _texture{storage, dimension, size, mip_levels},
      _dimension{dimension},
      _enable_contiguous_packets{
          !detail::env_flag(
              "LUISA_SIMD_DISABLE_CONTIGUOUS_TEXTURE_PACKETS")},
      _enable_direct_native_packets{
          !detail::env_flag(
              "LUISA_SIMD_DISABLE_DIRECT_NATIVE_TEXTURE_PACKETS")},
      _enable_direct_byte4_packets{
          !detail::env_flag(
              "LUISA_SIMD_DISABLE_DIRECT_BYTE4_TEXTURE_PACKETS")},
      _enable_gathered_native_reads{
          !detail::env_flag(
              "LUISA_SIMD_DISABLE_GATHERED_NATIVE_TEXTURE_READS")},
      _enable_direct_int1_packets{
          !detail::env_flag(
              "LUISA_SIMD_DISABLE_DIRECT_INT1_TEXTURE_PACKETS")},
      _enable_direct_half4_packets{
          !detail::env_flag(
              "LUISA_SIMD_DISABLE_DIRECT_HALF4_TEXTURE_PACKETS")} {}

FallbackTexture::FallbackTexture(
    PixelStorage storage, uint dimension, uint3 size,
    uint mip_levels, std::byte *external_memory) noexcept
    : _texture{storage, dimension, size, mip_levels,
               external_memory},
      _dimension{dimension},
      _enable_contiguous_packets{
          !detail::env_flag(
              "LUISA_SIMD_DISABLE_CONTIGUOUS_TEXTURE_PACKETS")},
      _enable_direct_native_packets{
          !detail::env_flag(
              "LUISA_SIMD_DISABLE_DIRECT_NATIVE_TEXTURE_PACKETS")},
      _enable_direct_byte4_packets{
          !detail::env_flag(
              "LUISA_SIMD_DISABLE_DIRECT_BYTE4_TEXTURE_PACKETS")},
      _enable_gathered_native_reads{
          !detail::env_flag(
              "LUISA_SIMD_DISABLE_GATHERED_NATIVE_TEXTURE_READS")},
      _enable_direct_int1_packets{
          !detail::env_flag(
              "LUISA_SIMD_DISABLE_DIRECT_INT1_TEXTURE_PACKETS")},
      _enable_direct_half4_packets{
          !detail::env_flag(
              "LUISA_SIMD_DISABLE_DIRECT_HALF4_TEXTURE_PACKETS")} {}

[[nodiscard]] uint3 FallbackTexture::size(uint32_t level) const noexcept {
    auto base_size = view(0u).size3d();
    if (level >= 32u) { return make_uint3(1u); }
    return luisa::max(base_size >> level, 1u);
}

void FallbackTexture::_read_float(
    void *texture, uint32_t level, uint32_t lane_count,
    uint64_t active_mask_bits, const uint32_t *x,
    const uint32_t *y, const uint32_t *z, void *values) noexcept {
    auto *self = static_cast<FallbackTexture *>(texture);
    if (lane_count == 1u) {
        if ((active_mask_bits & 1u) != 0u) {
            auto pixel = read_pixel<float>(
                self, self->view(level), x[0u], y[0u], z[0u]);
            auto *output = static_cast<float *>(values);
            for (auto component = 0u; component < 4u; component++) {
                output[component] = pixel[component];
            }
        }
        return;
    }
    read_packet(
        self, level, lane_count,
        active_mask_bits, x, y, z, static_cast<float *>(values));
}

void FallbackTexture::_read_uint(
    void *texture, uint32_t level, uint32_t lane_count,
    uint64_t active_mask_bits, const uint32_t *x,
    const uint32_t *y, const uint32_t *z, void *values) noexcept {
    auto *self = static_cast<FallbackTexture *>(texture);
    if (lane_count == 1u) {
        if ((active_mask_bits & 1u) != 0u) {
            auto pixel = read_pixel<uint>(
                self, self->view(level), x[0u], y[0u], z[0u]);
            auto *output = static_cast<uint *>(values);
            for (auto component = 0u; component < 4u; component++) {
                output[component] = pixel[component];
            }
        }
        return;
    }
    read_packet(
        self, level, lane_count,
        active_mask_bits, x, y, z, static_cast<uint *>(values));
}

void FallbackTexture::_write_float(
    void *texture, uint32_t level, uint32_t lane_count,
    uint64_t active_mask_bits, const uint32_t *x,
    const uint32_t *y, const uint32_t *z,
    const void *values) noexcept {
    auto *self = static_cast<FallbackTexture *>(texture);
    if (lane_count == 1u) {
        if ((active_mask_bits & 1u) != 0u) {
            auto *input = static_cast<const float *>(values);
            auto pixel = make_float4(
                input[0u], input[1u], input[2u], input[3u]);
            auto view = self->view(level);
            if (self->dimension() == 2u) {
                view.write2d(make_uint2(x[0u], y[0u]), pixel);
            } else {
                view.write3d(make_uint3(x[0u], y[0u], z[0u]), pixel);
            }
        }
        return;
    }
    write_packet(
        self, level, lane_count,
        active_mask_bits, x, y, z, static_cast<const float *>(values));
}

void FallbackTexture::_write_uint(
    void *texture, uint32_t level, uint32_t lane_count,
    uint64_t active_mask_bits, const uint32_t *x,
    const uint32_t *y, const uint32_t *z,
    const void *values) noexcept {
    auto *self = static_cast<FallbackTexture *>(texture);
    if (lane_count == 1u) {
        if ((active_mask_bits & 1u) != 0u) {
            auto *input = static_cast<const uint *>(values);
            auto pixel = make_uint4(
                input[0u], input[1u], input[2u], input[3u]);
            auto view = self->view(level);
            if (self->dimension() == 2u) {
                view.write2d(make_uint2(x[0u], y[0u]), pixel);
            } else {
                view.write3d(make_uint3(x[0u], y[0u], z[0u]), pixel);
            }
        }
        return;
    }
    write_packet(
        self, level, lane_count,
        active_mask_bits, x, y, z, static_cast<const uint *>(values));
}

uint32_t FallbackTexture::_size(
    void *texture, uint32_t level, uint32_t axis) noexcept {
    auto size = static_cast<FallbackTexture *>(texture)->view(level).size3d();
    return axis < 3u ? size[axis] : 0u;
}

void FallbackTexture::_sample_float(
    void *texture, uint32_t base_level, uint32_t dimension,
    uint32_t lane_count, uint64_t active_mask_bits,
    const uint32_t *sampler_codes, const float *u,
    const float *v, const float *w, const float *levels,
    float *values) noexcept {
    active_mask_bits &= lane_mask(lane_count);
    if (active_mask_bits == 0u) { return; }
    auto *self = static_cast<FallbackTexture *>(texture);
    LUISA_ASSERT(
        self != nullptr && sampler_codes != nullptr &&
            u != nullptr && v != nullptr && w != nullptr &&
            values != nullptr,
        "Fallback direct texture sample received a null packet field.");
    LUISA_ASSERT(
        dimension == self->dimension(),
        "Fallback direct texture sample dimension mismatch ({} vs {}).",
        dimension, self->dimension());
    LUISA_ASSERT(
        base_level < self->mip_levels(),
        "Fallback direct texture base mip {} is out of range (size {}).",
        base_level, self->mip_levels());
    for (auto remaining = active_mask_bits; remaining != 0u;) {
        auto seed = static_cast<uint32_t>(std::countr_zero(remaining));
        auto sampler_code = sampler_codes[seed];
        LUISA_ASSERT(
            sampler_code < 16u,
            "Invalid Fallback direct sampler code {}.", sampler_code);
        auto group = uint64_t{0u};
        for (auto candidates = remaining; candidates != 0u;
             candidates &= candidates - 1u) {
            auto lane = static_cast<uint32_t>(
                std::countr_zero(candidates));
            if (sampler_codes[lane] == sampler_code) {
                group |= uint64_t{1u} << lane;
            }
        }
        self->sample_float_packet(
            Sampler::decode(sampler_code), base_level,
            lane_count, group, u, v, w, levels, values);
        remaining &= ~group;
    }
}

void FallbackTexture::sample_float_packet(
    Sampler sampler, uint32_t base_level, uint32_t lane_count,
    uint64_t active_mask_bits, const float *u,
    const float *v, const float *w, const float *levels,
    float *values) noexcept {
    switch (lane_count) {
        case 1u:
            sample_packet_fixed<1u>(
                this, sampler, base_level, active_mask_bits,
                u, v, w, levels, values);
            break;
        case 2u:
            sample_packet_fixed<2u>(
                this, sampler, base_level, active_mask_bits,
                u, v, w, levels, values);
            break;
        case 4u:
            sample_packet_fixed<4u>(
                this, sampler, base_level, active_mask_bits,
                u, v, w, levels, values);
            break;
        case 8u:
            sample_packet_fixed<8u>(
                this, sampler, base_level, active_mask_bits,
                u, v, w, levels, values);
            break;
        case 16u:
            sample_packet_fixed<16u>(
                this, sampler, base_level, active_mask_bits,
                u, v, w, levels, values);
            break;
        default:
            sample_packet_dynamic(
                this, sampler, base_level, lane_count, active_mask_bits,
                u, v, w, levels, values);
            break;
    }
}

FallbackHostTextureViewABI FallbackTexture::host_view(uint level) noexcept {
    auto native_view = view(level);
    auto native_size = native_view.size3d();
    return {
        .texture = this,
        .read_float = _read_float,
        .read_uint = _read_uint,
        .write_float = _write_float,
        .write_uint = _write_uint,
        .size = _size,
        .level = level,
        .dimension = _dimension,
        .sample_float = _sample_float,
        .native_data = _enable_contiguous_packets &&
                               _enable_direct_native_packets ?
                           native_view.data() :
                           nullptr,
        .native_width = native_size.x,
        .native_height = native_size.y,
        .native_depth = native_size.z,
        .native_storage = static_cast<uint32_t>(native_view.storage()),
        .native_capabilities =
            _enable_contiguous_packets &&
                    _enable_direct_native_packets ?
                (_enable_direct_byte4_packets ?
                     (fallback_host_texture_capability_byte4_float_write |
                      fallback_host_texture_capability_byte4_float_read) :
                     0u) |
                    (_enable_gathered_native_reads ?
                         fallback_host_texture_capability_gathered_native_read :
                         0u) |
                    (_enable_direct_int1_packets ?
                         fallback_host_texture_capability_int1_packet :
                         0u) |
                    (_enable_direct_half4_packets ?
                         fallback_host_texture_capability_half4_float_packet :
                         0u) :
                0u,
    };
}

}// namespace luisa::compute::fallback
