#ifdef LUISA_ENABLE_XIR

#include "dx_tex_compress_native.h"

#include <algorithm>
#include <utility>
#include <luisa/core/logging.h>
#include <luisa/core/stl/format.h>
#include <luisa/dsl/sugar.h>
#include <DXApi/LCDevice.h>

namespace lc::dx {

using namespace luisa;
using namespace luisa::compute;

namespace {

// ===========================================================================
// Block-compression tables (BC7 / BC6H)
//
// These are the tables of the D3D12 block-compression specification, spelled as
// plain compile-time data. They are not HLSL source, an include file or a
// precompiled blob: the kernels below embed them as module constants, which is the
// only form the native XIR -> DXIL profile accepts.
// ===========================================================================

// BC7, 2-subset partitions: `k_bc7_section_bits[part]` holds the subset of every
// pixel of the 4x4 block as *one bit per pixel* (pixel `k` in bit `k`), exactly
// like the BC6H table below - the two tables share their first 32 entries. Only
// the three-subset table of the format would need two-bit lanes, and this encoder
// never emits a three-subset mode.
constexpr uint k_bc7_section_bits[64] = {
    0xCCCC, 0x8888, 0xEEEE, 0xECC8, 0xC880, 0xFEEC, 0xFEC8, 0xEC80,
    0xC800, 0xFFEC, 0xFE80, 0xE800, 0xFFE8, 0xFF00, 0xFFF0, 0xF000,
    0xF710, 0x008E, 0x7100, 0x08CE, 0x008C, 0x7310, 0x3100, 0x8CCE,
    0x088C, 0x3110, 0x6666, 0x366C, 0x17E8, 0x0FF0, 0x718E, 0x399C,
    0xAAAA, 0xF0F0, 0x5A5A, 0x33CC, 0x3C3C, 0x55AA, 0x9696, 0xA55A,
    0x73CE, 0x13C8, 0x324C, 0x3BDC, 0x6996, 0xC33C, 0x9966, 0x0660,
    0x0272, 0x04E4, 0x4E40, 0x2720, 0xC936, 0x936C, 0x39C6, 0x639C,
    0x9336, 0x9CC6, 0x817E, 0xE718, 0xCCF0, 0x0FCC, 0x7744, 0xEE22};

// BC7, 2-subset partitions: the anchor pixel of subset 1. It shares the anchor
// rule with pixel 0 (subset 0's anchor): its index is stored with one bit less
// because its highest index bit is known to be zero.
constexpr uint k_bc7_fixup[64] = {
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 2, 8, 2, 2, 8, 8, 15, 2, 8, 2, 2, 8, 8, 2, 2,
    15, 15, 6, 8, 2, 8, 15, 15, 2, 8, 2, 2, 2, 15, 15, 6,
    6, 2, 6, 8, 15, 15, 2, 2, 15, 15, 15, 15, 15, 2, 2, 15};

// BC6H, 2-subset partitions: one bit per pixel (pixel `k` in bit `k`), and the
// anchor pixel of subset 1.
constexpr uint k_bc6h_section_bits[32] = {
    0xCCCC, 0x8888, 0xEEEE, 0xECC8, 0xC880, 0xFEEC, 0xFEC8, 0xEC80,
    0xC800, 0xFFEC, 0xFE80, 0xE800, 0xFFE8, 0xFF00, 0xFFF0, 0xF000,
    0xF710, 0x008E, 0x7100, 0x08CE, 0x008C, 0x7310, 0x3100, 0x8CCE,
    0x088C, 0x3110, 0x6666, 0x366C, 0x17E8, 0x0FF0, 0x718E, 0x399C};

constexpr uint k_bc6h_fixup[32] = {
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
    15, 2, 8, 2, 2, 8, 8, 15, 2, 8, 2, 2, 8, 8, 2, 2};

// Bit position of every endpoint field bit of BC6H mode 10. The mode interleaves
// its four endpoints (subset low/high) with the partition index in a *scattered*
// layout, so the positions are listed explicitly: the first index selects the
// endpoint (0 subset 0 low, 1 subset 0 high, 2 subset 1 low, 3 subset 1 high), the
// second the colour channel and the third the bit inside the field (LSB first).
constexpr uint k_bc6h_mode10_bits[4][3][6] = {
    {{5, 6, 7, 8, 9, 10}, {15, 16, 17, 18, 19, 20}, {25, 26, 27, 28, 29, 30}},
    {{35, 36, 37, 38, 39, 40}, {45, 46, 47, 48, 49, 50}, {55, 56, 57, 58, 59, 60}},
    {{65, 66, 67, 68, 69, 70}, {41, 42, 43, 44, 24, 21}, {61, 62, 63, 64, 14, 22}},
    {{71, 72, 73, 74, 75, 76}, {51, 52, 53, 54, 11, 31}, {12, 13, 23, 32, 34, 33}}};

// Largest representable unsigned half-float value (65504.0f) as its bit pattern:
// every BC6H_UF16 endpoint and every interpolated value stays inside
// [0, k_bc6h_half_max], which is exactly the range the format covers.
constexpr uint k_bc6h_half_max = 0x7BFFu;

// ---- shared helpers -------------------------------------------------------
// Ordinary C++ functions that build DSL expressions: they run once per kernel
// record, so every decision taken on a host value folds into a constant.

// The exact interpolation weight of index `i` over `2^bits - 1` levels:
// `round(64 * i / (2^bits - 1))`, i.e. the format's weight table
// ({0,21,43,64}, {0,9,18,27,37,46,55,64}, {0,4,9,...,60,64}).
[[nodiscard]] inline auto weight_of(UInt const &index, uint bits) noexcept {
    auto levels = (1u << bits) - 1u;
    return (64u * index + (levels / 2u)) / levels;
}

// One 8-bit channel -> `bits`-wide endpoint field. The endpoint's full precision
// is `bits + 1` bits whose lowest bit is the shared p-bit, so the reconstruction
// is `expand_endpoint(field, p, bits)`.
[[nodiscard]] inline auto quantize_channel(Float const &value, UInt const &p, uint bits) noexcept {
    auto target_bits = bits + 1u;
    auto levels = (1u << target_bits) - 1u;
    auto target = min(cast<uint>(clamp(value, 0.0f, 255.0f) * (cast<float>(levels) / 255.0f) + 0.5f), levels);
    return min((target + 1u - p) >> 1u, (1u << bits) - 1u);
}

// One 8-bit channel -> `bits`-wide endpoint field without a p-bit (mode 5 RGB).
[[nodiscard]] inline auto quantize_unorm_bits(Float const &value, uint bits) noexcept {
    auto levels = (1u << bits) - 1u;
    return min(cast<uint>(clamp(value, 0.0f, 255.0f) * (cast<float>(levels) / 255.0f) + 0.5f), levels);
}

// Replicates a `value_bits`-bit value to 8 bits, exactly like the BC7 decoder
// does ((e << 1) | (e >> 6) for a 7-bit value, (e << 2) | (e >> 4) for a 6-bit one).
[[nodiscard]] inline auto replicate_to_8(UInt const &value, uint value_bits) noexcept {
    return (value << (8u - value_bits)) | (value >> (2u * value_bits - 8u));
}

// `bits`-wide endpoint field -> 8-bit level. The field and the p-bit together are
// a `bits + 1`-bit value (`(field << 1) | p`), which is then replicated to 8 bits:
// that is the reconstruction of every endpoint that carries a shared p-bit
// (modes 1, 6 and 7).
[[nodiscard]] inline auto expand_endpoint(UInt const &field, UInt const &p, uint bits) noexcept {
    return replicate_to_8((field << 1u) | p, bits + 1u);
}

// Unsigned BC6H half conversion of a non-negative float, in integer math and with
// round-to-nearest-even. NaN and infinity fold onto the largest finite half, which
// is what the format does for a value outside its range.
[[nodiscard]] inline auto to_half_bits(Float const &value) noexcept {
    auto v = clamp(value, 0.0f, 65504.0f);
    auto u = as<uint>(v);
    UInt half;
    $if (u >= 0x7F800000u) {
        half = k_bc6h_half_max;// NaN or infinity
    }
    $elif (u > 0x477FEFFFu) {
        half = k_bc6h_half_max;// finite but above the half range
    }
    $elif (u < 0x38800000u) {
        // Below 2^-14 the half value is subnormal: its mantissa is the value
        // scaled by 2^24, which is exactly what the format encodes.
        half = min(cast<uint>(v * 16777216.0f + 0.5f), 0x3FFu);
    }
    $else {
        auto exponent = (u >> 23u) & 0xFFu;
        auto mantissa = u & 0x7FFFFFu;
        // Round-to-nearest-even on the 13 dropped mantissa bits. The carry of the
        // addition propagates into the exponent field, which is exactly the
        // increment that rounding into the next binade needs.
        auto rounded = mantissa + 0x0FFFu + ((mantissa >> 13u) & 1u);
        half = ((exponent - 112u) << 10u) + (rounded >> 13u);
    };
    return half;
}

// Unsigned BC6H unquantization of a `bits`-wide endpoint (D3D12 definition).
[[nodiscard]] inline auto unquantize_half(UInt const &q, uint bits) noexcept {
    auto max_q = (1u << bits) - 1u;
    return select(select(((q << 16u) + 32768u) >> bits, 0xFFFFu, q == max_q),
                  0u, q == 0u);
}

// Compile-time bit writer: writes `nbits` bits of `value` at the constant bit
// `offset`. Every mode/endpoint field sits at a constant offset, so the word and
// the in-word shift are resolved on the host.
template<typename Value>
inline void put_bits(Local<uint> &words, uint offset, uint nbits, Value const &value) noexcept {
    for (auto word = 0u; word < 4u; ++word) {
        auto word_begin = 32u * word;
        auto begin = std::max(offset, word_begin);
        auto end = std::min(offset + nbits, word_begin + 32u);
        if (begin >= end) { continue; }
        auto first_bit = begin - offset;
        auto count = end - begin;
        auto mask = count >= 32u ? 0xFFFFFFFFu : ((1u << count) - 1u);
        auto field = cast<uint>(value) >> first_bit;
        words[word] = words[word] | ((field & mask) << (begin - word_begin));
    }
}

// Dynamic bit writer: writes the already-masked `value` at the runtime bit
// `offset`. Only the partition-dependent index streams of the two-subset modes
// need it, because the anchor pixel of a subset stores one bit less and therefore
// shifts every following index by one bit.
inline void put_bits_at(Local<uint> &words, UInt const &offset, UInt const &value) noexcept {
    auto word = offset >> 5u;
    auto shift = offset & 31u;
    // `value >> (32 - shift)`, without ever shifting a 32-bit value by 32.
    auto carry = (value >> (31u - shift)) >> 1u;
    words[word] = words[word] | (value << shift);
    $if (carry != 0u) { words[word + 1u] = words[word + 1u] | carry; };
}

// Packs the index stream of a two-subset block: pixel 0 and the `fixup` pixel of
// subset 1 are anchors and store one bit less than every other pixel.
inline void put_index_stream(Local<uint> &words, Local<uint> const &indices,
                             UInt const &fixup, uint bits, uint base) noexcept {
    auto offset = def<uint>(base);
    put_bits_at(words, offset, indices[0] & ((1u << (bits - 1u)) - 1u));
    offset = offset + (bits - 1u);
    auto narrow = (1u << (bits - 1u)) - 1u;
    auto wide = (1u << bits) - 1u;
    for (auto k = 1u; k < 16u; ++k) {
        auto is_fixup = fixup == k;
        put_bits_at(words, offset, indices[k] & select(UInt{wide}, UInt{narrow}, is_fixup));
        offset = offset + select(UInt{bits}, UInt{bits - 1u}, is_fixup);
    }
}

}// namespace

// ===========================================================================
// DxNativeTexCompressor
// ===========================================================================

DxNativeTexCompressor::DxNativeTexCompressor(LCDevice *device) noexcept
    // A non-owning alias over the backend interface: the interface outlives this
    // object (see the header).
    : _device{luisa::compute::Device::Handle{device, [](DeviceInterface *) noexcept {}}} {
}

namespace {

// ---------------------------------------------------------------------------
// BC7_UNORM: one thread per 4x4 block, four 32-bit words per block.
//
// Each block is evaluated in four modes - 6 (one subset, RGBA, 4-bit indices), 5
// (one subset, 2-bit rotation, independent colour/alpha index streams), 1 (two
// subsets, opaque, 3-bit indices, all 64 partitions) and 7 (two subsets, RGBA,
// 2-bit indices, all 64 partitions) - and the candidate with the lowest weighted
// squared error wins. Blocks of a natural image are dominated by mode 6 and mode
// 1; mode 5 and mode 7 are what keep an independently varying alpha accurate.
// ---------------------------------------------------------------------------
[[nodiscard]] auto make_bc7_kernel() noexcept {
    return Kernel2D{[](ImageFloat src, BufferUInt result, UInt width, UInt height,
                       Float alpha_importance) noexcept {
        set_block_size(8u, 8u, 1u);

        auto block = dispatch_id().xy();
        auto x_blocks = (width + 3u) >> 2u;
        auto block_id = block.y * x_blocks + block.x;

        // Alpha participates in the error metric with a squared importance, so
        // `alphaImportance == 0` optimizes RGB only and `1` weighs alpha as much
        // as one colour channel.
        auto alpha_weight = clamp(alpha_importance, 0.0f, 1.0f);
        auto alpha_scale = alpha_weight * alpha_weight;

        Constant<uint> section_bits{k_bc7_section_bits, 64u};
        Constant<uint> fixup_of{k_bc7_fixup, 64u};

        // ---- the decoded 8-bit RGBA block --------------------------------
        Local<uint4> pixels{16u};
        // Mode 5 evaluates the block in a rotated colour space; `work` holds that
        // view so the shared fit/index helpers can be reused unchanged.
        Local<uint4> work{16u};
        Local<float> sel{16u}; // 1.0 for the pixels of the subset being fit
        Local<uint> idx{16u};  // colour index stream of the current candidate
        Local<uint> idx2{16u}; // the independent alpha index stream of mode 5
        Local<uint4> ql{2u};   // quantized low endpoints: [0] subset 0, [1] subset 1
        Local<uint4> qh{2u};   // quantized high endpoints
        Local<uint> qp{4u};    // p-bits (mode-dependent meaning)
        Local<uint> words{5u}; // candidate block (the 5th word holds the carry)
        Local<uint> best{4u};  // best block so far

        for (auto k = 0u; k < 16u; ++k) {
            auto cx = min(block.x * 4u + (k & 3u), width - 1u);
            auto cy = min(block.y * 4u + (k >> 2u), height - 1u);
            auto texel = clamp(src.read(make_uint2(cx, cy)), 0.0f, 1.0f) * 255.0f + 0.5f;
            pixels[k] = make_uint4(cast<uint>(texel.x), cast<uint>(texel.y),
                                   cast<uint>(texel.z), cast<uint>(texel.w));
        }

        // ---- host-side helpers -------------------------------------------
        auto value_of = [&](Local<uint4> const &source, UInt const &k) noexcept {
            auto p = source[k];
            return make_float4(cast<float>(p.x), cast<float>(p.y),
                               cast<float>(p.z), cast<float>(p.w));
        };
        auto channel_of = [](auto const &v, uint c) noexcept {
            if (c == 0u) { return v.x; }
            if (c == 1u) { return v.y; }
            if (c == 2u) { return v.z; }
            return v.w;
        };
        auto dot4 = [](Float4 const &a, Float4 const &b) noexcept {
            return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        };
        auto clear_words = [&]() noexcept {
            for (auto i = 0u; i < 5u; ++i) { words[i] = 0u; }
        };
        auto best_error = def<float>(1.0e30f);
        // Per-channel weights of the error metric: RGB only, RGB plus the
        // importance-weighted alpha, and alpha only.
        auto rgb_scale = def<float4>(make_float4(1.0f, 1.0f, 1.0f, 0.0f));
        auto rgba_scale = def<float4>(make_float4(1.0f, 1.0f, 1.0f, 0.0f)) +
                          def<float4>(make_float4(0.0f, 0.0f, 0.0f, 1.0f)) * alpha_scale;
        auto alpha_only_scale = def<float4>(make_float4(0.0f, 0.0f, 0.0f, 1.0f));
        auto commit = [&](Float const &error) noexcept {
            $if (error < best_error) {
                best_error = error;
                for (auto i = 0u; i < 4u; ++i) { best[i] = words[i]; }
            };
        };
        // Weighted squared error of one decoded pixel against the original. Mode
        // 1 has no alpha endpoints (the format forces 255), so its caller adds
        // that deviation itself instead of measuring a decoded alpha.
        auto error_of = [&](UInt const &k, Float4 const &decoded, bool with_alpha) noexcept {
            auto d = decoded - value_of(pixels, k);
            auto error = d.x * d.x + d.y * d.y + d.z * d.z;
            if (with_alpha) { error = error + alpha_scale * d.w * d.w; }
            return error;
        };
        // Marks the pixels of one subset of a two-subset partition; `subset == 2`
        // selects the whole block (the one-subset modes). The two-subset partition
        // table stores one bit per pixel (`candidateSectionBit`); only the
        // three-subset table would use two-bit lanes, and this encoder never emits
        // a three-subset mode.
        auto select_subset = [&](UInt const &entry, uint subset) noexcept {
            for (auto k = 0u; k < 16u; ++k) {
                if (subset == 2u) {
                    sel[k] = 1.0f;
                } else {
                    sel[k] = select(0.0f, 1.0f, ((entry >> k) & 1u) == subset);
                }
            }
        };
        // Bounding-box endpoints of the selected pixels, refined twice by a
        // least-squares fit against the index grid the decoder will use.
        auto fit_endpoints = [&](Local<uint4> const &source, Float4 const &mask, uint bits,
                                 Float const &ceiling) noexcept {
            auto high_bound = def<float4>(make_float4(1.0e30f, 1.0e30f, 1.0e30f, 1.0e30f));
            auto low_bound = def<float4>(make_float4(-1.0e30f, -1.0e30f, -1.0e30f, -1.0e30f));
            auto mn = high_bound;
            auto mx = low_bound;
            $for (k, 16u) {
                auto p = value_of(source, k);
                auto inside = sel[k] > 0.5f;
                mn = min(mn, select(high_bound, p, inside));
                mx = max(mx, select(low_bound, p, inside));
            };
            auto e0 = mn;
            auto e1 = mx;
            auto levels = (1u << bits) - 1u;
            $for (iteration, 2u) {
                auto dir = (e1 - e0) * mask;
                auto length2 = max(dot4(dir, dir), 1.0e-6f);
                auto a = def<float>(0.0f);
                auto b = def<float>(0.0f);
                auto c = def<float>(0.0f);
                auto d = def<float4>(make_float4(0.0f, 0.0f, 0.0f, 0.0f));
                auto e = def<float4>(make_float4(0.0f, 0.0f, 0.0f, 0.0f));
                $for (k, 16u) {
                    auto p = value_of(source, k);
                    auto inside = sel[k];
                    auto t = clamp(dot4((p - e0) * mask, dir) / length2, 0.0f, 1.0f);
                    // Snap the projection onto the exact index-weight grid so the
                    // fit optimizes what the decoder actually reconstructs.
                    auto idx_snap = min(cast<uint>(t * cast<float>(levels) + 0.5f), levels);
                    auto weight = cast<float>(weight_of(idx_snap, bits));
                    auto alpha = (64.0f - weight) * (1.0f / 64.0f);
                    auto beta = weight * (1.0f / 64.0f);
                    a = a + inside * alpha * alpha;
                    b = b + inside * alpha * beta;
                    c = c + inside * beta * beta;
                    d = d + p * (inside * alpha);
                    e = e + p * (inside * beta);
                };
                auto determinant = a * c - b * b;
                $if (abs(determinant) > 1.0e-6f) {
                    e0 = (d * c - e * b) / determinant;
                    e1 = (e * a - d * b) / determinant;
                };
            };
            auto zero = def<float4>(make_float4(0.0f, 0.0f, 0.0f, 0.0f));
            auto high = make_float4(ceiling, ceiling, ceiling, ceiling);
            return std::make_pair(clamp(e0, zero, high), clamp(e1, zero, high));
        };
        // Index of one pixel against decoded 8-bit endpoints. `scale` carries the
        // per-channel weight of the error metric, so one routine serves the colour
        // stream (RGB only), the alpha stream of mode 5 (alpha only) and the RGBA
        // streams of modes 6 and 7 (RGB plus the importance-weighted alpha).
        auto find_index = [&](Local<uint4> const &source, UInt const &k,
                             Float4 const &v0, Float4 const &v1, uint bits,
                             Float4 const &scale) noexcept {
            auto levels = (1u << bits) - 1u;
            auto chosen = def<uint>(0u);
            auto error = def<float>(1.0e30f);
            auto p = value_of(source, k);
            $for (j, levels + 1u) {
                auto weight = weight_of(j, bits);
                auto v = (v0 * cast<float>(64u - weight) + v1 * cast<float>(weight) + 32.0f) *
                         (1.0f / 64.0f);
                auto d = v - p;
                auto candidate = d.x * d.x * scale.x + d.y * d.y * scale.y +
                                 d.z * d.z * scale.z + d.w * d.w * scale.w;
                $if (candidate < error) {
                    error = candidate;
                    chosen = j;
                };
            };
            return chosen;
        };

        for (auto i = 0u; i < 4u; ++i) { best[i] = 0u; }

        // ===================================================================
        // Mode 6: one subset, 7-bit RGBA endpoints with two p-bits, 4-bit
        // indices. The workhorse for smooth blocks and for alpha.
        // ===================================================================
        {
            select_subset(0u, 2u);
            auto [e0, e1] = fit_endpoints(pixels, def<float4>(make_float4(1.0f, 1.0f, 1.0f, 1.0f)), 4u, 255.0f);
            // The p-bit pair is chosen by endpoint reconstruction error: it only
            // decides the least significant bit of each 8-bit endpoint.
            auto p0 = def<uint>(0u);
            auto p1 = def<uint>(0u);
            auto p_error = def<float>(1.0e30f);
            for (auto candidate0 = 0u; candidate0 < 2u; ++candidate0) {
                for (auto candidate1 = 0u; candidate1 < 2u; ++candidate1) {
                    auto error = def<float>(0.0f);
                    auto accumulate = [&](Float const &value, uint p) noexcept {
                        auto level = expand_endpoint(quantize_channel(value, p, 7u), p, 7u);
                        auto d = cast<float>(level) - value;
                        error = error + d * d;
                    };
                    for (auto c = 0u; c < 4u; ++c) {
                        accumulate(channel_of(e0, c), candidate0);
                        accumulate(channel_of(e1, c), candidate1);
                    }
                    $if (error < p_error) {
                        p_error = error;
                        p0 = candidate0;
                        p1 = candidate1;
                    };
                }
            }
            auto f0 = make_uint4(quantize_channel(e0.x, p0, 7u), quantize_channel(e0.y, p0, 7u),
                                 quantize_channel(e0.z, p0, 7u), quantize_channel(e0.w, p0, 7u));
            auto f1 = make_uint4(quantize_channel(e1.x, p1, 7u), quantize_channel(e1.y, p1, 7u),
                                 quantize_channel(e1.z, p1, 7u), quantize_channel(e1.w, p1, 7u));
            auto r0 = make_float4(cast<float>(expand_endpoint(f0.x, p0, 7u)),
                                  cast<float>(expand_endpoint(f0.y, p0, 7u)),
                                  cast<float>(expand_endpoint(f0.z, p0, 7u)),
                                  cast<float>(expand_endpoint(f0.w, p0, 7u)));
            auto r1 = make_float4(cast<float>(expand_endpoint(f1.x, p1, 7u)),
                                  cast<float>(expand_endpoint(f1.y, p1, 7u)),
                                  cast<float>(expand_endpoint(f1.z, p1, 7u)),
                                  cast<float>(expand_endpoint(f1.w, p1, 7u)));
            auto error = def<float>(0.0f);
            $for (k, 16u) {
                idx[k] = find_index(pixels, k, r0, r1, 4u, rgba_scale);
                auto weight = weight_of(idx[k], 4u);
                auto decoded = (r0 * cast<float>(64u - weight) + r1 * cast<float>(weight) + 32.0f) *
                               (1.0f / 64.0f);
                error = error + error_of(k, decoded, true);
            };
            // The anchor index of a 4-bit stream is stored with 3 bits, so it must
            // stay in the low half: swap the endpoints and invert the indices when
            // it does not.
            $if (idx[0] >= 8u) {
                auto swapped = make_uint4(f0.x, f0.y, f0.z, f0.w);
                f0 = f1;
                f1 = swapped;
                auto reversed = p0;
                p0 = p1;
                p1 = reversed;
                $for (k, 16u) { idx[k] = 15u - idx[k]; };
            };
            clear_words();
            put_bits(words, 0u, 7u, 0x40u);
            put_bits(words, 7u, 7u, f0.x);
            put_bits(words, 14u, 7u, f1.x);
            put_bits(words, 21u, 7u, f0.y);
            put_bits(words, 28u, 7u, f1.y);
            put_bits(words, 35u, 7u, f0.z);
            put_bits(words, 42u, 7u, f1.z);
            put_bits(words, 49u, 7u, f0.w);
            put_bits(words, 56u, 7u, f1.w);
            put_bits(words, 63u, 1u, p0);
            put_bits(words, 64u, 1u, p1);
            put_bits(words, 65u, 3u, idx[0]);
            for (auto k = 1u; k < 16u; ++k) {
                put_bits(words, 68u + 4u * (k - 1u), 4u, idx[k]);
            }
            commit(error);
        }

        // ===================================================================
        // Mode 5: one subset, 2-bit rotation, 7-bit RGB and 8-bit alpha with
        // independent 2-bit colour/alpha index streams. The rotation is what
        // makes an independently varying alpha cheap to represent.
        // ===================================================================
        for (auto rotation = 0u; rotation < 4u; ++rotation) {
            // Move the alpha channel onto colour channel `rotation - 1`; the
            // decoder undoes the swap with the same permutation.
            for (auto k = 0u; k < 16u; ++k) {
                auto p = pixels[k];
                if (rotation == 0u) {
                    work[k] = p;
                } else if (rotation == 1u) {
                    work[k] = make_uint4(p.w, p.y, p.z, p.x);
                } else if (rotation == 2u) {
                    work[k] = make_uint4(p.x, p.w, p.z, p.y);
                } else {
                    work[k] = make_uint4(p.x, p.y, p.w, p.z);
                }
            }
            select_subset(0u, 2u);
            // The colour endpoints come from the rotated RGB triple and the alpha
            // endpoints from the rotated alpha lane: the index streams are
            // independent, so the two pairs are fit independently on `work`.
            auto [c0, c1] = fit_endpoints(work, def<float4>(make_float4(1.0f, 1.0f, 1.0f, 0.0f)), 2u, 255.0f);
            auto [a0, a1] = fit_endpoints(work, def<float4>(make_float4(0.0f, 0.0f, 0.0f, 1.0f)), 2u, 255.0f);
            auto c0f = make_uint4(quantize_unorm_bits(c0.x, 7u), quantize_unorm_bits(c0.y, 7u),
                                  quantize_unorm_bits(c0.z, 7u), 0u);
            auto c1f = make_uint4(quantize_unorm_bits(c1.x, 7u), quantize_unorm_bits(c1.y, 7u),
                                  quantize_unorm_bits(c1.z, 7u), 0u);
            auto a0f = min(cast<uint>(clamp(a0.w, 0.0f, 255.0f) + 0.5f), 255u);
            auto a1f = min(cast<uint>(clamp(a1.w, 0.0f, 255.0f) + 0.5f), 255u);
            auto v0 = make_float4(cast<float>(replicate_to_8(c0f.x, 7u)),
                                  cast<float>(replicate_to_8(c0f.y, 7u)),
                                  cast<float>(replicate_to_8(c0f.z, 7u)),
                                  cast<float>(a0f));
            auto v1 = make_float4(cast<float>(replicate_to_8(c1f.x, 7u)),
                                  cast<float>(replicate_to_8(c1f.y, 7u)),
                                  cast<float>(replicate_to_8(c1f.z, 7u)),
                                  cast<float>(a1f));
            auto alpha_low = make_float4(0.0f, 0.0f, 0.0f, cast<float>(a0f));
            auto alpha_high = make_float4(0.0f, 0.0f, 0.0f, cast<float>(a1f));
            auto error = def<float>(0.0f);
            $for (k, 16u) {
                idx[k] = find_index(work, k, v0, v1, 2u, rgb_scale);
                idx2[k] = find_index(work, k, alpha_low, alpha_high, 2u, alpha_only_scale);
                auto color_weight = weight_of(idx[k], 2u);
                auto alpha_index_weight = weight_of(idx2[k], 2u);
                auto interpolate = [&](Float const &a, Float const &b, UInt const &w) noexcept {
                    return (a * cast<float>(64u - w) + b * cast<float>(w) + 32.0f) * (1.0f / 64.0f);
                };
                auto rotated = make_float4(
                    interpolate(v0.x, v1.x, color_weight),
                    interpolate(v0.y, v1.y, color_weight),
                    interpolate(v0.z, v1.z, color_weight),
                    interpolate(v0.w, v1.w, alpha_index_weight));
                // Undo the rotation so the metric always measures the original
                // colour and alpha channels.
                auto decoded = rotated;
                if (rotation == 1u) {
                    decoded = make_float4(rotated.w, rotated.y, rotated.z, rotated.x);
                } else if (rotation == 2u) {
                    decoded = make_float4(rotated.x, rotated.w, rotated.z, rotated.y);
                } else if (rotation == 3u) {
                    decoded = make_float4(rotated.x, rotated.y, rotated.w, rotated.z);
                }
                error = error + error_of(k, decoded, true);
            };
            // Each stream has its own anchor: pixel 0 of both must stay in the low
            // half of the 2-bit range.
            $if (idx[0] >= 2u) {
                auto swapped = make_uint4(c0f.x, c0f.y, c0f.z, 0u);
                c0f = make_uint4(c1f.x, c1f.y, c1f.z, 0u);
                c1f = swapped;
                auto swapped_low = make_float4(v0.x, v0.y, v0.z, v0.w);
                v0 = make_float4(v1.x, v1.y, v1.z, v0.w);
                v1 = make_float4(swapped_low.x, swapped_low.y, swapped_low.z, v1.w);
                $for (k, 16u) { idx[k] = 3u - idx[k]; };
            };
            $if (idx2[0] >= 2u) {
                auto swapped_alpha = a0f;
                a0f = a1f;
                a1f = swapped_alpha;
                auto swapped_low = v0.w;
                v0 = make_float4(v0.x, v0.y, v0.z, v1.w);
                v1 = make_float4(v1.x, v1.y, v1.z, swapped_low);
                $for (k, 16u) { idx2[k] = 3u - idx2[k]; };
            };
            clear_words();
            put_bits(words, 0u, 6u, 0x20u);
            put_bits(words, 6u, 2u, rotation);
            put_bits(words, 8u, 7u, c0f.x);
            put_bits(words, 15u, 7u, c1f.x);
            put_bits(words, 22u, 7u, c0f.y);
            put_bits(words, 29u, 7u, c1f.y);
            put_bits(words, 36u, 7u, c0f.z);
            put_bits(words, 43u, 7u, c1f.z);
            put_bits(words, 50u, 8u, a0f);
            put_bits(words, 58u, 8u, a1f);
            put_bits(words, 66u, 1u, idx[0]);
            for (auto k = 1u; k < 16u; ++k) {
                put_bits(words, 67u + 2u * (k - 1u), 2u, idx[k]);
            }
            put_bits(words, 97u, 1u, idx2[0]);
            for (auto k = 1u; k < 16u; ++k) {
                put_bits(words, 98u + 2u * (k - 1u), 2u, idx2[k]);
            }
            commit(error);
        }

        // ===================================================================
        // The two-subset modes (1 and 7): every partition is fitted and scored,
        // and the best partition is packed. Mode 1 has 6-bit RGB endpoints with
        // one shared p-bit per subset, 3-bit indices and an opaque alpha; mode 7
        // has 5-bit RGBA endpoints with one p-bit per endpoint and 2-bit indices.
        // ===================================================================
        auto evaluate_two_subset = [&](UInt const &part, UInt const &entry, UInt const &fixup,
                                       uint field_bits, uint index_bits,
                                       bool with_alpha, uint channel_base,
                                       uint marker_bits, uint marker_bits_value,
                                       uint p_base, uint index_base) noexcept {
            auto error = def<float>(0.0f);
            auto channels = with_alpha ? 4u : 3u;
            for (auto s = 0u; s < 2u; ++s) {
                select_subset(entry, s);
                auto [lo, hi] = fit_endpoints(pixels,
                                              with_alpha ? def<float4>(make_float4(1.0f, 1.0f, 1.0f, 1.0f)) :
                                                           def<float4>(make_float4(1.0f, 1.0f, 1.0f, 0.0f)),
                                              index_bits, 255.0f);
                // p-bit selection by endpoint reconstruction error. Mode 1 shares
                // one p-bit between both endpoints of the subset, mode 7 gives each
                // endpoint its own.
                auto p_low = def<uint>(0u);
                auto p_high = def<uint>(0u);
                auto endpoint_error = [&](Float const &value, uint candidate) noexcept {
                    auto level = expand_endpoint(quantize_channel(value, candidate, field_bits),
                                                candidate, field_bits);
                    auto d = cast<float>(level) - value;
                    return d * d;
                };
                if (!with_alpha) {
                    // Mode 1: evaluate the shared p-bit against *both* endpoints.
                    auto chosen = def<uint>(0u);
                    auto p_error = def<float>(1.0e30f);
                    for (auto candidate = 0u; candidate < 2u; ++candidate) {
                        auto candidate_error = def<float>(0.0f);
                        for (auto c = 0u; c < channels; ++c) {
                            candidate_error = candidate_error +
                                              endpoint_error(channel_of(lo, c), candidate) +
                                              endpoint_error(channel_of(hi, c), candidate);
                        }
                        $if (candidate_error < p_error) {
                            p_error = candidate_error;
                            chosen = candidate;
                        };
                    }
                    p_low = chosen;
                    p_high = chosen;
                } else {
                    for (auto endpoint = 0u; endpoint < 2u; ++endpoint) {
                        auto chosen = def<uint>(0u);
                        auto p_error = def<float>(1.0e30f);
                        for (auto candidate = 0u; candidate < 2u; ++candidate) {
                            auto candidate_error = def<float>(0.0f);
                            for (auto c = 0u; c < channels; ++c) {
                                auto value = endpoint == 0u ? channel_of(lo, c) : channel_of(hi, c);
                                candidate_error = candidate_error + endpoint_error(value, candidate);
                            }
                            $if (candidate_error < p_error) {
                                p_error = candidate_error;
                                chosen = candidate;
                            };
                        }
                        if (endpoint == 0u) { p_low = chosen; } else { p_high = chosen; }
                    }
                }
                auto low_fields = make_uint4(quantize_channel(lo.x, p_low, field_bits),
                                             quantize_channel(lo.y, p_low, field_bits),
                                             quantize_channel(lo.z, p_low, field_bits),
                                             with_alpha ? quantize_channel(lo.w, p_low, field_bits) : 0u);
                auto high_fields = make_uint4(quantize_channel(hi.x, p_high, field_bits),
                                              quantize_channel(hi.y, p_high, field_bits),
                                              quantize_channel(hi.z, p_high, field_bits),
                                              with_alpha ? quantize_channel(hi.w, p_high, field_bits) : 0u);
                ql[s] = low_fields;
                qh[s] = high_fields;
                qp[2u * s] = p_low;
                qp[2u * s + 1u] = p_high;
                auto v0 = make_float4(cast<float>(expand_endpoint(low_fields.x, p_low, field_bits)),
                                      cast<float>(expand_endpoint(low_fields.y, p_low, field_bits)),
                                      cast<float>(expand_endpoint(low_fields.z, p_low, field_bits)),
                                      with_alpha ?
                                          cast<float>(expand_endpoint(low_fields.w, p_low, field_bits)) :
                                          255.0f);
                auto v1 = make_float4(cast<float>(expand_endpoint(high_fields.x, p_high, field_bits)),
                                      cast<float>(expand_endpoint(high_fields.y, p_high, field_bits)),
                                      cast<float>(expand_endpoint(high_fields.z, p_high, field_bits)),
                                      with_alpha ?
                                          cast<float>(expand_endpoint(high_fields.w, p_high, field_bits)) :
                                          255.0f);
                $for (k, 16u) {
                    auto inside = sel[k] > 0.5f;
                    auto index = find_index(pixels, k, v0, v1, index_bits,
                                            with_alpha ? rgba_scale : rgb_scale);
                    auto weight = weight_of(index, index_bits);
                    auto decoded = (v0 * cast<float>(64u - weight) + v1 * cast<float>(weight) + 32.0f) *
                                   (1.0f / 64.0f);
                    auto candidate_error = error_of(k, decoded, with_alpha);
                    if (!with_alpha) {
                        // Mode 1 cannot represent alpha: the format forces 255, so
                        // a non-opaque pixel costs the full weighted deviation.
                        auto alpha = cast<float>(pixels[k].w);
                        auto deviation = 255.0f - alpha;
                        candidate_error = candidate_error + alpha_scale * deviation * deviation;
                    }
                    error = error + select(0.0f, candidate_error, inside);
                    $if (inside) { idx[k] = index; };
                };
                // Anchor normalization for this subset's index stream.
                auto anchor = s == 0u ? def<uint>(0u) : fixup;
                auto anchor_index = idx[anchor];
                auto inverted_low = make_uint4(low_fields.x, low_fields.y, low_fields.z, low_fields.w);
                auto inverted_p = p_low;
                $if (anchor_index >= (1u << (index_bits - 1u))) {
                    ql[s] = make_uint4(high_fields.x, high_fields.y, high_fields.z, high_fields.w);
                    qh[s] = make_uint4(inverted_low.x, inverted_low.y, inverted_low.z, inverted_low.w);
                    qp[2u * s] = p_high;
                    qp[2u * s + 1u] = inverted_p;
                    $for (k, 16u) {
                        auto inside = sel[k] > 0.5f;
                        $if (inside) { idx[k] = ((1u << index_bits) - 1u) - idx[k]; };
                    };
                };
            }
            // ---- packing --------------------------------------------------
            clear_words();
            put_bits(words, 0u, marker_bits, marker_bits_value);
            put_bits(words, marker_bits, 6u, part);
            for (auto c = 0u; c < channels; ++c) {
                for (auto endpoint = 0u; endpoint < 4u; ++endpoint) {
                    auto subset = endpoint / 2u;
                    auto fields = endpoint % 2u == 0u ? ql[subset] : qh[subset];
                    put_bits(words, channel_base + c * (4u * field_bits) + endpoint * field_bits,
                             field_bits, channel_of(fields, c));
                }
            }
            // Mode 7 gives every endpoint its own p-bit (P0..P3); mode 1 shares one
            // p-bit between the two endpoints of a subset, so only the two *low*
            // endpoint bits are stored.
            if (with_alpha) {
                for (auto i = 0u; i < 4u; ++i) { put_bits(words, p_base + i, 1u, qp[i]); }
            } else {
                put_bits(words, p_base + 0u, 1u, qp[0]);
                put_bits(words, p_base + 1u, 1u, qp[2]);
            }
            put_index_stream(words, idx, fixup, index_bits, index_base);
            commit(error);
        };

        $for (part, 64u) {
            evaluate_two_subset(part, section_bits[part], fixup_of[part],
                                6u, 3u, false, 8u, 2u, 0x02u, 80u, 82u);
        };
        $if (alpha_scale > 0.0f) {
            $for (part, 64u) {
                evaluate_two_subset(part, section_bits[part], fixup_of[part],
                                    5u, 2u, true, 14u, 8u, 0x80u, 94u, 98u);
            };
        };
        result.write(block_id * 4u + 0u, best[0]);
        result.write(block_id * 4u + 1u, best[1]);
        result.write(block_id * 4u + 2u, best[2]);
        result.write(block_id * 4u + 3u, best[3]);
    }};
}

// ---------------------------------------------------------------------------
// BC6H_UF16: one thread per 4x4 block, four 32-bit words per block.
//
// The format interpolates the *bit pattern* of an unsigned half float, so every
// endpoint, every interpolation and every error is computed in "half-integer"
// space: `h` in [0, 0x7BFF] is the half pattern of the pixel, and the decoder
// reconstructs `((interp * 31) >> 6)` from the unquantized endpoints. The fit
// itself runs in the normalized space `h / 0x7BFF` so the least-squares sums stay
// inside float precision.
//
// Two modes are evaluated: 11 (one subset, 10-bit endpoints, 4-bit indices) for
// smooth blocks and 10 (two subsets, 6-bit endpoints, 3-bit indices, all 32
// partitions) for the blocks with a two-tone edge.
// ---------------------------------------------------------------------------
[[nodiscard]] auto make_bc6h_kernel() noexcept {
    return Kernel2D{[](ImageFloat src, BufferUInt result, UInt width, UInt height) noexcept {
        set_block_size(8u, 8u, 1u);

        auto block = dispatch_id().xy();
        auto x_blocks = (width + 3u) >> 2u;
        auto block_id = block.y * x_blocks + block.x;
        auto normalizer = 1.0f / cast<float>(k_bc6h_half_max);

        Constant<uint> section_bits{k_bc6h_section_bits, 32u};
        Constant<uint> fixup_of{k_bc6h_fixup, 32u};

        Local<uint4> pixels{16u};    // half patterns of the block
        Local<float4> normalised{16u};// the same values in [0, 1], for the fit
        Local<float> sel{16u};       // 1.0 for the pixels of the subset being fit
        Local<uint> idx{16u};        // index stream of the current candidate
        Local<uint4> ql{2u};         // quantized low endpoints of both subsets
        Local<uint4> qh{2u};         // quantized high endpoints of both subsets
        Local<uint> words{5u};       // candidate block (the 5th word holds the carry)
        Local<uint> best{4u};        // best block so far

        for (auto k = 0u; k < 16u; ++k) {
            auto cx = min(block.x * 4u + (k & 3u), width - 1u);
            auto cy = min(block.y * 4u + (k >> 2u), height - 1u);
            auto texel = clamp(src.read(make_uint2(cx, cy)), 0.0f, 65504.0f);
            auto hr = to_half_bits(texel.x);
            auto hg = to_half_bits(texel.y);
            auto hb = to_half_bits(texel.z);
            pixels[k] = make_uint4(hr, hg, hb, 0u);
            normalised[k] = make_float4(cast<float>(hr) * normalizer,
                                        cast<float>(hg) * normalizer,
                                        cast<float>(hb) * normalizer, 0.0f);
        }

        // ---- host-side helpers -------------------------------------------
        auto channel_of = [](auto const &v, uint c) noexcept {
            if (c == 0u) { return v.x; }
            if (c == 1u) { return v.y; }
            return v.z;
        };
        auto dot3 = [](Float4 const &a, Float4 const &b) noexcept {
            return a.x * b.x + a.y * b.y + a.z * b.z;
        };
        auto clear_words = [&]() noexcept {
            for (auto i = 0u; i < 5u; ++i) { words[i] = 0u; }
        };
        auto best_error = def<float>(1.0e30f);
        auto commit = [&](Float const &error) noexcept {
            $if (error < best_error) {
                best_error = error;
                for (auto i = 0u; i < 4u; ++i) { best[i] = words[i]; }
            };
        };
        // Marks the pixels of one subset; `subset == 2` selects the whole block.
        auto select_subset = [&](UInt const &entry, uint subset) noexcept {
            for (auto k = 0u; k < 16u; ++k) {
                if (subset == 2u) {
                    sel[k] = 1.0f;
                } else {
                    sel[k] = select(0.0f, 1.0f, ((entry >> k) & 1u) == subset);
                }
            }
        };
        // Bounding-box endpoints in the normalized space, refined twice against
        // the actual index grid of the mode.
        auto fit_endpoints = [&](uint bits) noexcept {
            auto high_bound = def<float4>(make_float4(1.0e30f, 1.0e30f, 1.0e30f, 1.0e30f));
            auto low_bound = def<float4>(make_float4(-1.0e30f, -1.0e30f, -1.0e30f, -1.0e30f));
            auto mn = high_bound;
            auto mx = low_bound;
            $for (k, 16u) {
                auto p = normalised[k];
                auto inside = sel[k] > 0.5f;
                mn = min(mn, select(high_bound, p, inside));
                mx = max(mx, select(low_bound, p, inside));
            };
            auto e0 = mn;
            auto e1 = mx;
            auto levels = (1u << bits) - 1u;
            $for (iteration, 2u) {
                auto dir = e1 - e0;
                auto length2 = max(dot3(dir, dir), 1.0e-9f);
                auto a = def<float>(0.0f);
                auto b = def<float>(0.0f);
                auto c = def<float>(0.0f);
                auto d = def<float4>(make_float4(0.0f, 0.0f, 0.0f, 0.0f));
                auto e = def<float4>(make_float4(0.0f, 0.0f, 0.0f, 0.0f));
                $for (k, 16u) {
                    auto p = normalised[k];
                    auto inside = sel[k];
                    auto t = clamp(dot3(p - e0, dir) / length2, 0.0f, 1.0f);
                    auto idx_snap = min(cast<uint>(t * cast<float>(levels) + 0.5f), levels);
                    auto weight = cast<float>(weight_of(idx_snap, bits));
                    auto alpha = (64.0f - weight) * (1.0f / 64.0f);
                    auto beta = weight * (1.0f / 64.0f);
                    a = a + inside * alpha * alpha;
                    b = b + inside * alpha * beta;
                    c = c + inside * beta * beta;
                    d = d + p * (inside * alpha);
                    e = e + p * (inside * beta);
                };
                auto determinant = a * c - b * b;
                $if (abs(determinant) > 1.0e-9f) {
                    e0 = (d * c - e * b) / determinant;
                    e1 = (e * a - d * b) / determinant;
                };
            };
            auto zero = def<float4>(make_float4(0.0f, 0.0f, 0.0f, 0.0f));
            auto one = def<float4>(make_float4(1.0f, 1.0f, 1.0f, 1.0f));
            return std::make_pair(clamp(e0, zero, one), clamp(e1, zero, one));
        };
        // The D3D12 quantization of a normalized value onto a `bits`-wide field.
        auto quantize = [](Float const &value, uint bits) noexcept {
            auto h = min(cast<uint>(clamp(value, 0.0f, 1.0f) * 31743.0f + 0.5f), k_bc6h_half_max);
            auto s = min((h * 64u + 15u) / 31u, 65535u);
            auto max_q = (1u << bits) - 1u;
            return min((s * max_q + 32768u) >> 16u, max_q);
        };
        // Best index of one pixel: the candidate value is the *decoded* half
        // pattern, which is what the error is measured on.
        auto find_index = [&](UInt const &k, UInt4 const &u0, UInt4 const &u1,
                             uint bits) noexcept {
            auto levels = (1u << bits) - 1u;
            auto chosen = def<uint>(0u);
            auto error = def<float>(1.0e30f);
            auto h = pixels[k];
            $for (j, levels + 1u) {
                auto weight = weight_of(j, bits);
                auto interpolate = [&](UInt const &a, UInt const &b) noexcept {
                    auto interp = (a * (64u - weight) + b * weight + 32u) >> 6u;
                    return (interp * 31u) >> 6u;
                };
                auto dr = cast<float>(interpolate(u0.x, u1.x)) - cast<float>(h.x);
                auto dg = cast<float>(interpolate(u0.y, u1.y)) - cast<float>(h.y);
                auto db = cast<float>(interpolate(u0.z, u1.z)) - cast<float>(h.z);
                auto candidate = dr * dr + dg * dg + db * db;
                $if (candidate < error) {
                    error = candidate;
                    chosen = j;
                };
            };
            return chosen;
        };
        // Squared error of the block: every channel is measured on the half
        // pattern, which is exactly the space the format interpolates in.
        auto error_of = [&](UInt const &k, Float4 const &decoded) noexcept {
            auto h = pixels[k];
            auto dr = decoded.x - cast<float>(h.x);
            auto dg = decoded.y - cast<float>(h.y);
            auto db = decoded.z - cast<float>(h.z);
            return dr * dr + dg * dg + db * db;
        };
        // Unquantizes the three colour channels of one endpoint pair.
        auto unquantized = [&](UInt4 const &q, uint bits) noexcept {
            return make_uint4(unquantize_half(q.x, bits), unquantize_half(q.y, bits),
                              unquantize_half(q.z, bits), 0u);
        };
        // Interpolated (decoded) value of each channel for one index.
        auto decode = [](UInt4 const &u0, UInt4 const &u1, UInt const &weight) noexcept {
            auto interpolate = [&](UInt const &a, UInt const &b) noexcept {
                auto interp = (a * (64u - weight) + b * weight + 32u) >> 6u;
                return cast<float>((interp * 31u) >> 6u);
            };
            return make_float4(interpolate(u0.x, u1.x), interpolate(u0.y, u1.y),
                               interpolate(u0.z, u1.z), 0.0f);
        };

        for (auto i = 0u; i < 4u; ++i) { best[i] = 0u; }

        // ===================================================================
        // Mode 11: one subset, 10-bit endpoints, 4-bit indices.
        // ===================================================================
        {
            select_subset(0u, 2u);
            auto [e0, e1] = fit_endpoints(4u);
            auto q0 = make_uint4(quantize(e0.x, 10u), quantize(e0.y, 10u),
                                 quantize(e0.z, 10u), 0u);
            auto q1 = make_uint4(quantize(e1.x, 10u), quantize(e1.y, 10u),
                                 quantize(e1.z, 10u), 0u);
            auto u0 = unquantized(q0, 10u);
            auto u1 = unquantized(q1, 10u);
            auto error = def<float>(0.0f);
            $for (k, 16u) {
                idx[k] = find_index(k, u0, u1, 4u);
                error = error + error_of(k, decode(u0, u1, weight_of(idx[k], 4u)));
            };
            // The anchor index of a 4-bit stream is stored with 3 bits, so it must
            // stay in the low half.
            $if (idx[0] >= 8u) {
                auto swapped = make_uint4(q0.x, q0.y, q0.z, 0u);
                auto swapped_high = make_uint4(q1.x, q1.y, q1.z, 0u);
                q0 = swapped_high;
                q1 = swapped;
                $for (k, 16u) { idx[k] = 15u - idx[k]; };
            };
            clear_words();
            put_bits(words, 0u, 5u, 0x03u);
            put_bits(words, 5u, 10u, q0.x);
            put_bits(words, 15u, 10u, q0.y);
            put_bits(words, 25u, 10u, q0.z);
            put_bits(words, 35u, 10u, q1.x);
            put_bits(words, 45u, 10u, q1.y);
            put_bits(words, 55u, 10u, q1.z);
            put_bits(words, 65u, 3u, idx[0]);
            for (auto k = 1u; k < 16u; ++k) {
                put_bits(words, 68u + 4u * (k - 1u), 4u, idx[k]);
            }
            commit(error);
        }

        // ===================================================================
        // Mode 10: two subsets, 6-bit endpoints, 3-bit indices, all 32
        // partitions. The endpoint fields are scattered over the block, so the
        // packing walks the position table of the format.
        // ===================================================================
        $for (part, 32u) {
            auto entry = section_bits[part];
            auto fixup = fixup_of[part];
            auto error = def<float>(0.0f);
            for (auto s = 0u; s < 2u; ++s) {
                select_subset(entry, s);
                auto [lo, hi] = fit_endpoints(3u);
                auto low_fields = make_uint4(quantize(lo.x, 6u), quantize(lo.y, 6u),
                                             quantize(lo.z, 6u), 0u);
                auto high_fields = make_uint4(quantize(hi.x, 6u), quantize(hi.y, 6u),
                                              quantize(hi.z, 6u), 0u);
                ql[s] = low_fields;
                qh[s] = high_fields;
                auto u0 = unquantized(low_fields, 6u);
                auto u1 = unquantized(high_fields, 6u);
                $for (k, 16u) {
                    auto inside = sel[k] > 0.5f;
                    auto index = find_index(k, u0, u1, 3u);
                    auto candidate_error = error_of(k, decode(u0, u1, weight_of(index, 3u)));
                    error = error + select(0.0f, candidate_error, inside);
                    $if (inside) { idx[k] = index; };
                };
                // Anchor normalization of this subset's index stream.
                auto anchor = s == 0u ? def<uint>(0u) : fixup;
                auto anchor_index = idx[anchor];
                auto inverted_low = make_uint4(low_fields.x, low_fields.y, low_fields.z, 0u);
                $if (anchor_index >= 4u) {
                    ql[s] = make_uint4(high_fields.x, high_fields.y, high_fields.z, 0u);
                    qh[s] = inverted_low;
                    $for (k, 16u) {
                        auto inside = sel[k] > 0.5f;
                        $if (inside) { idx[k] = 7u - idx[k]; };
                    };
                };
            }
            clear_words();
            put_bits(words, 0u, 5u, 0x1Eu);
            for (auto endpoint = 0u; endpoint < 4u; ++endpoint) {
                auto fields = endpoint % 2u == 0u ? ql[endpoint / 2u] : qh[endpoint / 2u];
                for (auto c = 0u; c < 3u; ++c) {
                    for (auto bit = 0u; bit < 6u; ++bit) {
                        put_bits(words, k_bc6h_mode10_bits[endpoint][c][bit], 1u,
                                 (channel_of(fields, c) >> bit) & 1u);
                    }
                }
            }
            put_bits(words, 77u, 5u, part);
            put_index_stream(words, idx, fixup, 3u, 82u);
            commit(error);
        };
        result.write(block_id * 4u + 0u, best[0]);
        result.write(block_id * 4u + 1u, best[1]);
        result.write(block_id * 4u + 2u, best[2]);
        result.write(block_id * 4u + 3u, best[3]);
    }};
}

}// namespace

// ---- entry points ---------------------------------------------------------

bool DxNativeTexCompressor::ensure_bc7() noexcept {
    std::lock_guard lock{_mutex};
    if (_bc7_shader) { return true; }
    // `enable_cache` makes a later device pick the artifact out of the native
    // `XIR_DXIL` cache instead of compiling again; `enable_fast_math` matches the
    // compression kernels' use of pure integer and multiply-add arithmetic.
    _bc7_shader = _device.compile(make_bc7_kernel(),
                                  luisa::compute::ShaderOption{.enable_cache = true,
                                                              .enable_fast_math = true});
    if (!_bc7_shader) {
        LUISA_WARNING_WITH_LOCATION("The native BC7 compressor kernel is unavailable.");
        return false;
    }
    return true;
}

bool DxNativeTexCompressor::ensure_bc6h() noexcept {
    std::lock_guard lock{_mutex};
    if (_bc6h_shader) { return true; }
    _bc6h_shader = _device.compile(make_bc6h_kernel(),
                                   luisa::compute::ShaderOption{.enable_cache = true,
                                                                .enable_fast_math = true});
    if (!_bc6h_shader) {
        LUISA_WARNING_WITH_LOCATION("The native BC6H compressor kernel is unavailable.");
        return false;
    }
    return true;
}

DxNativeTexCompressor::Result DxNativeTexCompressor::check_builtin_shader() noexcept {
    auto bc6h_ok = ensure_bc6h();
    auto bc7_ok = ensure_bc7();
    if (!bc6h_ok || !bc7_ok) { return Result::Failed; }
    return static_cast<bool>(_bc6h_shader) && static_cast<bool>(_bc7_shader) ?
               Result::Success :
               Result::Failed;
}

DxNativeTexCompressor::Result DxNativeTexCompressor::compress_bc6h(
    luisa::compute::Stream &stream, luisa::compute::ImageView<float> const &src,
    luisa::compute::BufferView<uint> const &result) noexcept {
    auto width = std::max<uint>(1u, src.size().x);
    auto height = std::max<uint>(1u, src.size().y);
    auto x_blocks = (width + 3u) >> 2u;
    auto y_blocks = (height + 3u) >> 2u;
    auto required_bytes = size_t{16u} * x_blocks * y_blocks;
    if (result.size_bytes() < required_bytes) {
        LUISA_WARNING_WITH_LOCATION(
            "BC6H compression needs {} bytes but the destination buffer only "
            "provides {} bytes.",
            required_bytes, result.size_bytes());
        return Result::Failed;
    }
    if (!ensure_bc6h()) { return Result::Failed; }
    stream << _bc6h_shader(src, result, width, height).dispatch(x_blocks, y_blocks);
    return Result::Success;
}

DxNativeTexCompressor::Result DxNativeTexCompressor::compress_bc7(
    luisa::compute::Stream &stream, luisa::compute::ImageView<float> const &src,
    luisa::compute::BufferView<uint> const &result, float alpha_importance) noexcept {
    auto width = std::max<uint>(1u, src.size().x);
    auto height = std::max<uint>(1u, src.size().y);
    auto x_blocks = (width + 3u) >> 2u;
    auto y_blocks = (height + 3u) >> 2u;
    auto required_bytes = size_t{16u} * x_blocks * y_blocks;
    if (result.size_bytes() < required_bytes) {
        LUISA_WARNING_WITH_LOCATION(
            "BC7 compression needs {} bytes but the destination buffer only "
            "provides {} bytes.",
            required_bytes, result.size_bytes());
        return Result::Failed;
    }
    auto alpha_weight = std::clamp(alpha_importance, 0.0f, 1.0f);
    if (!ensure_bc7()) { return Result::Failed; }
    stream << _bc7_shader(src, result, width, height, alpha_weight)
                  .dispatch(x_blocks, y_blocks);
    return Result::Success;
}

}// namespace lc::dx

#endif// LUISA_ENABLE_XIR