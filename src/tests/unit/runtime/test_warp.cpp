#include "ut/ut.hpp"
#include "test_device.h"
// Test for warp-level matrix multiplication.
//
// This test demonstrates optimized matrix multiplication using warp-level
// primitives for efficient GPU utilization. The kernel uses:
// - Warp-level collective operations (warp_active_sum)
// - Coalesced memory access patterns
// - Tiled computation for cache efficiency
//
// The implementation targets GPUs supporting Shader Model 6.6 or CUDA.

#include <luisa/core/logging.h>
#include <luisa/runtime/context.h>
#include <luisa/runtime/stream.h>
#include <luisa/runtime/device.h>
#include <luisa/dsl/sugar.h>
#include <algorithm>
#include <random>

using namespace luisa;
using namespace luisa::compute;
using namespace boost::ut;
using namespace boost::ut::literals;

void test_warp_lane_id_multidimensional(Device &device) {
    auto warp_size = device.compute_warp_size();
    // A one-lane fallback warp uses one column; GPU warps retain the original
    // eight-column fixture and dispatch shape.
    auto block_size_x = std::min(8u, std::max(warp_size, 1u));
    expect(warp_size != 0u && warp_size % block_size_x == 0u) << "warp size must be a non-zero multiple of the test block width";
    if (warp_size == 0u || warp_size % block_size_x != 0u) { return; }

    auto dispatch_size_y = 2u * warp_size / block_size_x;
    auto block_thread_count = std::max(32u, 2u * warp_size);
    auto block_size_y = block_thread_count / block_size_x;
    auto thread_count = block_size_x * dispatch_size_y;
    auto lane_ids = device.create_buffer<uint>(thread_count);
    auto shader = device.compile<2>([=](BufferUInt output) noexcept {
        set_block_size(block_size_x, block_size_y, 1u);
        set_warp_size(warp_size);
        auto index = dispatch_id().y * block_size_x + dispatch_id().x;
        output.write(index, warp_lane_id());
    });

    luisa::vector<uint> host_lane_ids(thread_count);
    auto stream = device.create_stream();
    stream << shader(lane_ids).dispatch(block_size_x, dispatch_size_y)
           << lane_ids.copy_to(luisa::span{host_lane_ids})
           << synchronize();

    luisa::vector<uint> lane_counts(warp_size);
    auto all_in_range = true;
    for (auto lane_id : host_lane_ids) {
        if (lane_id < warp_size) {
            lane_counts[lane_id]++;
        } else {
            all_in_range = false;
        }
    }
    auto every_lane_seen_twice = std::all_of(
        lane_counts.cbegin(), lane_counts.cend(),
        [](auto count) noexcept { return count == 2u; });
    expect(all_in_range) << "warp lane IDs must be smaller than the native warp size";
    expect(every_lane_seen_twice) << "two complete multidimensional warps must each contain every lane ID exactly once";
}

void test_warp(Device &device) {
    auto stream = device.create_stream();

    // Helper lambdas for matrix element access in row-major layout
    // buffer[y * size.x + x] stores element at (x, y)
    auto get_matrix = [&](BufferVar<float> const &buffer, UInt2 const &size, UInt2 const &idx) {
        return buffer.read(size.x * idx.y + idx.x);
    };
    auto set_matrix = [&](BufferVar<float> const &buffer, UInt2 const &size, UInt2 const &idx, Float const &value) {
        return buffer.write(size.x * idx.y + idx.x, value);
    };

    // Use the backend's native warp/subgroup width. Vulkan on AMD commonly
    // exposes 64-lane subgroups, while CUDA/DX paths usually use 32.
    auto warp_size = device.compute_warp_size();

    // Warp-level matrix multiplication kernel
    // Computes: result = lhs * rhs where lhs is [M x K] and rhs is [K x N]
    // Each warp computes a tile of the output matrix
    auto mat_mul_kernel = [&](BufferVar<float> lhs_buffer,
                              BufferVar<float> rhs_buffer,
                              BufferVar<float> result_buffer,
                              UInt lhs_row_size) {
        set_block_size(128, 1, 1);
        // Note: Requires Shader Model 6.6 (DirectX) or CUDA
        // The warp size is implementation-defined for modern GPUs
        set_warp_size(warp_size);

        // Calculate matrix dimensions from dispatch size
        UInt2 lhs_matrix_size = make_uint2(lhs_row_size, dispatch_size().y);
        UInt2 rhs_matrix_size = make_uint2(dispatch_size().x / warp_size, lhs_row_size);

        // Each warp processes one output tile
        UInt lhs_y = dispatch_id().x / warp_size;// Row in output
        UInt rhs_x = dispatch_id().y;              // Column in output
        UInt warp_local_id = warp_lane_id();       // Thread index within warp (0-31)

        // Calculate number of tiles along K dimension
        UInt lhs_row_batch_count = (lhs_matrix_size.x + warp_size - 1) / warp_size;
        Float curr_lane_value = 0.f;

        Float local_v;
        // Process K dimension in tiles of warp_size
        for (auto lhs_row_batch : dynamic_range(lhs_row_batch_count)) {
            // Index within current tile
            UInt lhs_x = lhs_row_batch * warp_size + warp_local_id;

            // Load and multiply if within bounds
            $if (lhs_x < lhs_matrix_size.x) {
                local_v = get_matrix(lhs_buffer, lhs_matrix_size, make_uint2(lhs_x, lhs_y));
                local_v *= get_matrix(rhs_buffer, rhs_matrix_size, make_uint2(rhs_x, lhs_x));
            }
            $else {
                local_v = 0.f;
            };

            // Warp-level sum reduction: all 32 threads contribute
            // This is more efficient than shared memory reduction
            curr_lane_value += warp_active_sum(local_v);
        }

        // Only thread 0 in each warp writes the result
        $if (warp_local_id == 0) {
            set_matrix(result_buffer, make_uint2(rhs_matrix_size.x, lhs_matrix_size.y), make_uint2(rhs_x, lhs_y), curr_lane_value);
        };
    };

    // Compile the kernel
    auto mat_mul_shader = device.compile<2>(std::move(mat_mul_kernel));

    // Initialize random data for testing
    std::mt19937 gen{42u};
    std::uniform_real_distribution<float> dist(0.5, 1.5);

    // Matrix dimensions
    constexpr uint k_matrix_size = 256;
    luisa::vector<float> lhs_matrix;
    luisa::vector<float> rhs_matrix;
    luisa::vector<float> result_matrix;
    lhs_matrix.resize(k_matrix_size * k_matrix_size);
    rhs_matrix.resize(k_matrix_size * k_matrix_size);
    result_matrix.resize(k_matrix_size * k_matrix_size);

    // Helper for row-major index calculation
    auto idx = [](auto x, auto y) {
        return y * k_matrix_size + x;
    };

    // Fill matrices with random values
    for (int x = 0; x < k_matrix_size; ++x)
        for (int y = 0; y < k_matrix_size; ++y) {
            lhs_matrix[idx(x, y)] = dist(gen);
            rhs_matrix[idx(x, y)] = dist(gen);
        }

    // Create GPU buffers
    auto lhs_buffer = device.create_buffer<float>(lhs_matrix.size());
    auto rhs_buffer = device.create_buffer<float>(rhs_matrix.size());
    auto result_buffer = device.create_buffer<float>(result_matrix.size());

    // Execute kernel
    stream
        << lhs_buffer.copy_from(luisa::span{lhs_matrix})
        << rhs_buffer.copy_from(luisa::span{rhs_matrix})
        // Dispatch: x dimension accounts for warp grouping, y is matrix rows
        << mat_mul_shader(lhs_buffer, rhs_buffer, result_buffer, k_matrix_size).dispatch(k_matrix_size * warp_size, k_matrix_size)
        << result_buffer.copy_to(luisa::span{result_matrix})
        << synchronize();

    // Host-side validation
    auto mismatch_count = 0u;
    for (int x = 0; x < k_matrix_size; ++x) {
        for (int y = 0; y < k_matrix_size; ++y) {
            float result = 0.f;
            // Standard matrix multiplication: C[y][x] = sum(A[y][k] * B[k][x])
            for (int row = 0; row < k_matrix_size; ++row) {
                result += lhs_matrix[idx(row, y)] * rhs_matrix[idx(x, row)];
            }
            // Validate with tolerance for floating point errors
            if (abs(result - result_matrix[idx(x, y)]) > 1e-2f) {
                if (mismatch_count < 16u) {
                    LUISA_WARNING("Warp matmul mismatch at ({},{}): expected {} got {}",
                                  x, y, result, result_matrix[idx(x, y)]);
                }
                mismatch_count++;
            }
        }
    }
    if (mismatch_count > 16u) {
        LUISA_WARNING("Warp matmul had {} mismatches (only the first 16 are shown).", mismatch_count);
    }
    expect(mismatch_count == 0u) << "warp_matmul_correctness";
}

namespace {

constexpr uint32_t kActiveMaskCaseCount = 5u;

[[nodiscard]] bool active_mask_lane(uint32_t mask_kind, uint32_t lane,
                                    uint32_t warp_size) noexcept {
    if (lane >= warp_size) { return false; }
    switch (mask_kind) {
        case 0u: return true;
        case 1u: return lane != 0u;
        case 2u: return lane == 17u;
        case 3u: return lane % 3u != 0u;
        case 4u: return lane == 2u || lane == 5u || lane == 19u;
        default: return false;
    }
}

[[nodiscard]] float float_value(uint32_t lane) noexcept {
    return static_cast<float>(1u << (lane & 3u));
}

[[nodiscard]] int32_t int_value(uint32_t lane) noexcept {
    return static_cast<int32_t>(lane) - 7;
}

[[nodiscard]] int32_t int_product_value(uint32_t lane) noexcept {
    return (lane & 1u) != 0u ? 1 : -1;
}

[[nodiscard]] uint32_t uint_value(uint32_t lane) noexcept {
    return (lane * 7u + 3u) & 0xffu;
}

[[nodiscard]] uint32_t uint_product_value(uint32_t lane) noexcept {
    return (lane & 1u) + 1u;
}

[[nodiscard]] uint32_t bits_value(uint32_t lane) noexcept {
    return ((lane + 1u) * 0x9e3779b9u) ^ (lane << 9u);
}

[[nodiscard]] float float_vec_value(uint32_t lane, uint32_t component) noexcept {
    return static_cast<float>(1u << ((lane + component) & 3u));
}

[[nodiscard]] uint32_t uint2_value(uint32_t lane, uint32_t component) noexcept {
    return component == 0u ? lane * 5u + 1u : lane * 3u + 11u;
}

[[nodiscard]] uint32_t uint2_product_value(uint32_t lane, uint32_t component) noexcept {
    return component == 0u ? ((lane & 1u) + 1u) : ((lane % 3u) + 1u);
}

[[nodiscard]] uint32_t uint2_bits_value(uint32_t lane, uint32_t component) noexcept {
    return component == 0u ? bits_value(lane) :
                             (0x12345678u ^ (lane * 0x01010101u));
}

[[nodiscard]] int32_t int4_value(uint32_t lane, uint32_t component) noexcept {
    switch (component) {
        case 0u: return static_cast<int32_t>(lane) - 7;
        case 1u: return 3 - static_cast<int32_t>(lane);
        case 2u: return static_cast<int32_t>(lane) * 2 - 5;
        default: return 5 - static_cast<int32_t>(lane) * 3;
    }
}

[[nodiscard]] int32_t int4_product_value(uint32_t lane, uint32_t component) noexcept {
    return (((lane + component) & 1u) != 0u) ? 1 : -1;
}

[[nodiscard]] int32_t int4_bits_value(uint32_t lane, uint32_t component) noexcept {
    return static_cast<int32_t>(
        ((lane + 1u + component * 17u) * 0x9e3779b9u) ^
        (lane << (component + 5u)));
}

void test_warp_active_reductions_partial_masks(Device &device) {
    auto warp_size = device.compute_warp_size();
    if (warp_size < 32u) {
        LUISA_INFO("Partial-warp active reduction test requires warp size >= 32; "
                   "the device warp size is {}; skipping.",
                   warp_size);
        return;
    }
    auto block_threads = std::max(32u, warp_size);
    auto total_slots = kActiveMaskCaseCount * warp_size;

    auto f_out = device.create_buffer<float>(total_slots * 4u);
    auto i_out = device.create_buffer<int32_t>(total_slots * 4u);
    auto u_out = device.create_buffer<uint32_t>(total_slots * 7u);
    auto f3_out = device.create_buffer<float3>(total_slots * 4u);
    auto f4_out = device.create_buffer<float4>(total_slots * 4u);
    auto u2_out = device.create_buffer<uint2>(total_slots * 7u);
    auto i4_out = device.create_buffer<int4>(total_slots * 7u);

    Kernel1D kernel = [warp_size, block_threads](
                          BufferFloat f_out, BufferInt i_out, BufferUInt u_out,
                          BufferFloat3 f3_out, BufferFloat4 f4_out,
                          BufferUInt2 u2_out, BufferInt4 i4_out,
                          UInt mask_kind) noexcept {
        set_block_size(block_threads, 1u, 1u);
        set_warp_size(warp_size);
        auto lane = warp_lane_id();
        UInt active = 0u;
        $if (mask_kind == 0u) {
            active = 1u;
        } $elif (mask_kind == 1u) {
            active = ite(lane != 0u, 1u, 0u);
        } $elif (mask_kind == 2u) {
            active = ite(lane == 17u, 1u, 0u);
        } $elif (mask_kind == 3u) {
            active = ite(lane % 3u != 0u, 1u, 0u);
        } $else {
            active = ite((lane == 2u) | (lane == 5u) | (lane == 19u), 1u, 0u);
        };
        $if (active != 0u) {
            auto base = mask_kind * warp_size + lane;
            // Scalar float reductions.
            Float fv = cast<float>(1u << (lane & 3u));
            f_out.write(base * 4u + 0u, warp_active_sum(fv));
            f_out.write(base * 4u + 1u, warp_active_product(fv));
            f_out.write(base * 4u + 2u, warp_active_min(fv));
            f_out.write(base * 4u + 3u, warp_active_max(fv));
            // Scalar signed integer reductions.
            Int iv = cast<int>(lane) - 7;
            Int ivp = ite((lane & 1u) != 0u, 1, -1);
            i_out.write(base * 4u + 0u, warp_active_sum(iv));
            i_out.write(base * 4u + 1u, warp_active_product(ivp));
            i_out.write(base * 4u + 2u, warp_active_min(iv));
            i_out.write(base * 4u + 3u, warp_active_max(iv));
            // Scalar unsigned integer reductions and bitwise reductions.
            UInt uv = (lane * 7u + 3u) & 0xffu;
            UInt uvp = (lane & 1u) + 1u;
            UInt ubits = ((lane + 1u) * 0x9e3779b9u) ^ (lane << 9u);
            u_out.write(base * 7u + 0u, warp_active_sum(uv));
            u_out.write(base * 7u + 1u, warp_active_product(uvp));
            u_out.write(base * 7u + 2u, warp_active_min(uv));
            u_out.write(base * 7u + 3u, warp_active_max(uv));
            u_out.write(base * 7u + 4u, warp_active_bit_and(ubits));
            u_out.write(base * 7u + 5u, warp_active_bit_or(ubits));
            u_out.write(base * 7u + 6u, warp_active_bit_xor(ubits));
            // float3 and float4 arithmetic reductions.
            auto f3v = make_float3(
                cast<float>(1u << ((lane + 0u) & 3u)),
                cast<float>(1u << ((lane + 1u) & 3u)),
                cast<float>(1u << ((lane + 2u) & 3u)));
            f3_out.write(base * 4u + 0u, warp_active_sum(f3v));
            f3_out.write(base * 4u + 1u, warp_active_product(f3v));
            f3_out.write(base * 4u + 2u, warp_active_min(f3v));
            f3_out.write(base * 4u + 3u, warp_active_max(f3v));
            auto f4v = make_float4(
                cast<float>(1u << ((lane + 0u) & 3u)),
                cast<float>(1u << ((lane + 1u) & 3u)),
                cast<float>(1u << ((lane + 2u) & 3u)),
                cast<float>(1u << ((lane + 3u) & 3u)));
            f4_out.write(base * 4u + 0u, warp_active_sum(f4v));
            f4_out.write(base * 4u + 1u, warp_active_product(f4v));
            f4_out.write(base * 4u + 2u, warp_active_min(f4v));
            f4_out.write(base * 4u + 3u, warp_active_max(f4v));
            // uint2 arithmetic and bitwise reductions.
            auto u2v = make_uint2(lane * 5u + 1u, lane * 3u + 11u);
            auto u2p = make_uint2((lane & 1u) + 1u, (lane % 3u) + 1u);
            auto u2b = make_uint2(
                ((lane + 1u) * 0x9e3779b9u) ^ (lane << 9u),
                0x12345678u ^ (lane * 0x01010101u));
            u2_out.write(base * 7u + 0u, warp_active_sum(u2v));
            u2_out.write(base * 7u + 1u, warp_active_product(u2p));
            u2_out.write(base * 7u + 2u, warp_active_min(u2v));
            u2_out.write(base * 7u + 3u, warp_active_max(u2v));
            u2_out.write(base * 7u + 4u, warp_active_bit_and(u2b));
            u2_out.write(base * 7u + 5u, warp_active_bit_or(u2b));
            u2_out.write(base * 7u + 6u, warp_active_bit_xor(u2b));
            // int4 arithmetic and bitwise reductions.
            auto i4v = make_int4(
                cast<int>(lane) - 7,
                3 - cast<int>(lane),
                cast<int>(lane) * 2 - 5,
                5 - cast<int>(lane) * 3);
            auto i4p = make_int4(
                ite(((lane + 0u) & 1u) != 0u, 1, -1),
                ite(((lane + 1u) & 1u) != 0u, 1, -1),
                ite(((lane + 2u) & 1u) != 0u, 1, -1),
                ite(((lane + 3u) & 1u) != 0u, 1, -1));
            auto i4b = make_int4(
                cast<int>(((lane + 1u + 0u * 17u) * 0x9e3779b9u) ^ (lane << 5u)),
                cast<int>(((lane + 1u + 1u * 17u) * 0x9e3779b9u) ^ (lane << 6u)),
                cast<int>(((lane + 1u + 2u * 17u) * 0x9e3779b9u) ^ (lane << 7u)),
                cast<int>(((lane + 1u + 3u * 17u) * 0x9e3779b9u) ^ (lane << 8u)));
            i4_out.write(base * 7u + 0u, warp_active_sum(i4v));
            i4_out.write(base * 7u + 1u, warp_active_product(i4p));
            i4_out.write(base * 7u + 2u, warp_active_min(i4v));
            i4_out.write(base * 7u + 3u, warp_active_max(i4v));
            i4_out.write(base * 7u + 4u, warp_active_bit_and(i4b));
            i4_out.write(base * 7u + 5u, warp_active_bit_or(i4b));
            i4_out.write(base * 7u + 6u, warp_active_bit_xor(i4b));
        };
    };

    constexpr auto float_sentinel = -777.25f;
    constexpr auto int_sentinel = int32_t{-999999};
    constexpr auto uint_sentinel = 0xdeadbeefu;
    auto sentinel_f3 = make_float3(float_sentinel);
    auto sentinel_f4 = make_float4(float_sentinel);
    auto sentinel_u2 = make_uint2(uint_sentinel);
    auto sentinel_i4 = make_int4(int_sentinel);

    luisa::vector<float> h_f(total_slots * 4u);
    luisa::vector<int32_t> h_i(total_slots * 4u);
    luisa::vector<uint32_t> h_u(total_slots * 7u);
    luisa::vector<float3> h_f3(total_slots * 4u);
    luisa::vector<float4> h_f4(total_slots * 4u);
    luisa::vector<uint2> h_u2(total_slots * 7u);
    luisa::vector<int4> h_i4(total_slots * 7u);

    auto stream = device.create_stream();
    for (auto fast_math : {false, true}) {
        auto shader = device.compile(
            kernel, ShaderOption{.enable_cache = false,
                                 .enable_fast_math = fast_math});
        expect(bool(shader)) << "partial-warp active reduction shader must compile";
        std::fill(h_f.begin(), h_f.end(), float_sentinel);
        std::fill(h_i.begin(), h_i.end(), int_sentinel);
        std::fill(h_u.begin(), h_u.end(), uint_sentinel);
        std::fill(h_f3.begin(), h_f3.end(), sentinel_f3);
        std::fill(h_f4.begin(), h_f4.end(), sentinel_f4);
        std::fill(h_u2.begin(), h_u2.end(), sentinel_u2);
        std::fill(h_i4.begin(), h_i4.end(), sentinel_i4);
        stream << f_out.copy_from(luisa::span{h_f})
               << i_out.copy_from(luisa::span{h_i})
               << u_out.copy_from(luisa::span{h_u})
               << f3_out.copy_from(luisa::span{h_f3})
               << f4_out.copy_from(luisa::span{h_f4})
               << u2_out.copy_from(luisa::span{h_u2})
               << i4_out.copy_from(luisa::span{h_i4});
        for (uint32_t mask_kind = 0u; mask_kind < kActiveMaskCaseCount; ++mask_kind) {
            stream << shader(f_out, i_out, u_out, f3_out, f4_out,
                             u2_out, i4_out, mask_kind)
                          .dispatch(block_threads);
        }
        stream << f_out.copy_to(luisa::span{h_f})
               << i_out.copy_to(luisa::span{h_i})
               << u_out.copy_to(luisa::span{h_u})
               << f3_out.copy_to(luisa::span{h_f3})
               << f4_out.copy_to(luisa::span{h_f4})
               << u2_out.copy_to(luisa::span{h_u2})
               << i4_out.copy_to(luisa::span{h_i4})
               << synchronize();

        for (uint32_t mask_kind = 0u; mask_kind < kActiveMaskCaseCount; ++mask_kind) {
            luisa::vector<uint32_t> active_lanes;
            for (uint32_t lane = 0u; lane < warp_size; ++lane) {
                if (active_mask_lane(mask_kind, lane, warp_size)) {
                    active_lanes.emplace_back(lane);
                }
            }
            expect(!active_lanes.empty())
                << "active mask case must select at least one lane";
            if (active_lanes.empty()) { continue; }

            // Scalar references.
            float expected_f_sum = 0.0f;
            float expected_f_product = 1.0f;
            float expected_f_min = std::numeric_limits<float>::infinity();
            float expected_f_max = -std::numeric_limits<float>::infinity();
            int32_t expected_i_sum = 0;
            int32_t expected_i_product = 1;
            int32_t expected_i_min = std::numeric_limits<int32_t>::max();
            int32_t expected_i_max = std::numeric_limits<int32_t>::min();
            uint32_t expected_u_sum = 0u;
            uint32_t expected_u_product = 1u;
            uint32_t expected_u_min = std::numeric_limits<uint32_t>::max();
            uint32_t expected_u_max = 0u;
            uint32_t expected_u_and = ~0u;
            uint32_t expected_u_or = 0u;
            uint32_t expected_u_xor = 0u;
            // Vector references.
            float expected_fv_sum[3][4]{};
            float expected_fv_product[3][4]{};
            float expected_fv_min[3][4]{};
            float expected_fv_max[3][4]{};
            uint32_t expected_u2_sum[2]{};
            uint32_t expected_u2_product[2]{1u, 1u};
            uint32_t expected_u2_min[2]{std::numeric_limits<uint32_t>::max(),
                                        std::numeric_limits<uint32_t>::max()};
            uint32_t expected_u2_max[2]{};
            uint32_t expected_u2_and[2]{~0u, ~0u};
            uint32_t expected_u2_or[2]{};
            uint32_t expected_u2_xor[2]{};
            int32_t expected_i4_sum[4]{};
            int32_t expected_i4_product[4]{1, 1, 1, 1};
            int32_t expected_i4_min[4]{std::numeric_limits<int32_t>::max(),
                                       std::numeric_limits<int32_t>::max(),
                                       std::numeric_limits<int32_t>::max(),
                                       std::numeric_limits<int32_t>::max()};
            int32_t expected_i4_max[4]{std::numeric_limits<int32_t>::min(),
                                       std::numeric_limits<int32_t>::min(),
                                       std::numeric_limits<int32_t>::min(),
                                       std::numeric_limits<int32_t>::min()};
            int32_t expected_i4_and[4]{-1, -1, -1, -1};
            int32_t expected_i4_or[4]{};
            int32_t expected_i4_xor[4]{};
            // Initialize per-component vector references.
            for (auto d = 0u; d < 3u; ++d) {
                for (auto c = 0u; c < 4u; ++c) {
                    expected_fv_sum[d][c] = 0.0f;
                    expected_fv_product[d][c] = 1.0f;
                    expected_fv_min[d][c] = std::numeric_limits<float>::infinity();
                    expected_fv_max[d][c] = -std::numeric_limits<float>::infinity();
                }
            }
            for (auto lane : active_lanes) {
                auto fv = float_value(lane);
                expected_f_sum += fv;
                expected_f_product *= fv;
                expected_f_min = std::min(expected_f_min, fv);
                expected_f_max = std::max(expected_f_max, fv);
                auto iv = int_value(lane);
                auto ivp = int_product_value(lane);
                expected_i_sum += iv;
                expected_i_product *= ivp;
                expected_i_min = std::min(expected_i_min, iv);
                expected_i_max = std::max(expected_i_max, iv);
                auto uv = uint_value(lane);
                auto uvp = uint_product_value(lane);
                auto ub = bits_value(lane);
                expected_u_sum += uv;
                expected_u_product *= uvp;
                expected_u_min = std::min(expected_u_min, uv);
                expected_u_max = std::max(expected_u_max, uv);
                expected_u_and &= ub;
                expected_u_or |= ub;
                expected_u_xor ^= ub;
                for (auto c = 0u; c < 3u; ++c) {
                    auto v3 = float_vec_value(lane, c);
                    expected_fv_sum[0][c] += v3;
                    expected_fv_product[0][c] *= v3;
                    expected_fv_min[0][c] = std::min(expected_fv_min[0][c], v3);
                    expected_fv_max[0][c] = std::max(expected_fv_max[0][c], v3);
                }
                for (auto c = 0u; c < 4u; ++c) {
                    auto v4 = float_vec_value(lane, c);
                    expected_fv_sum[1][c] += v4;
                    expected_fv_product[1][c] *= v4;
                    expected_fv_min[1][c] = std::min(expected_fv_min[1][c], v4);
                    expected_fv_max[1][c] = std::max(expected_fv_max[1][c], v4);
                }
                for (auto c = 0u; c < 2u; ++c) {
                    auto v2 = uint2_value(lane, c);
                    auto p2 = uint2_product_value(lane, c);
                    auto b2 = uint2_bits_value(lane, c);
                    expected_u2_sum[c] += v2;
                    expected_u2_product[c] *= p2;
                    expected_u2_min[c] = std::min(expected_u2_min[c], v2);
                    expected_u2_max[c] = std::max(expected_u2_max[c], v2);
                    expected_u2_and[c] &= b2;
                    expected_u2_or[c] |= b2;
                    expected_u2_xor[c] ^= b2;
                }
                for (auto c = 0u; c < 4u; ++c) {
                    auto v4 = int4_value(lane, c);
                    auto p4 = int4_product_value(lane, c);
                    auto b4 = int4_bits_value(lane, c);
                    expected_i4_sum[c] += v4;
                    expected_i4_product[c] *= p4;
                    expected_i4_min[c] = std::min(expected_i4_min[c], v4);
                    expected_i4_max[c] = std::max(expected_i4_max[c], v4);
                    expected_i4_and[c] &= b4;
                    expected_i4_or[c] |= b4;
                    expected_i4_xor[c] ^= b4;
                }
            }

            uint32_t mismatches = 0u;
            auto report_mismatch = [&](luisa::string_view what, uint32_t lane) noexcept {
                if (mismatches < 8u) {
                    LUISA_WARNING("Partial-warp mismatch [fast_math={}, mask={}, lane={}]: {}",
                                  fast_math ? 1 : 0, mask_kind, lane, what);
                }
                ++mismatches;
            };
            for (auto lane = 0u; lane < warp_size; ++lane) {
                auto slot = mask_kind * warp_size + lane;
                auto active = active_mask_lane(mask_kind, lane, warp_size);
                if (!active) {
                    for (auto field = 0u; field < 4u; ++field) {
                        if (h_f[slot * 4u + field] != float_sentinel) { report_mismatch("f sentinel", lane); }
                        if (h_i[slot * 4u + field] != int_sentinel) { report_mismatch("i sentinel", lane); }
                    }
                    for (auto field = 0u; field < 7u; ++field) {
                        if (h_u[slot * 7u + field] != uint_sentinel) { report_mismatch("u sentinel", lane); }
                    }
                    for (auto field = 0u; field < 4u; ++field) {
                        auto v3 = h_f3[slot * 4u + field];
                        auto v4 = h_f4[slot * 4u + field];
                        if (v3.x != float_sentinel || v3.y != float_sentinel || v3.z != float_sentinel) { report_mismatch("f3 sentinel", lane); }
                        if (v4.x != float_sentinel || v4.y != float_sentinel || v4.z != float_sentinel || v4.w != float_sentinel) { report_mismatch("f4 sentinel", lane); }
                    }
                    for (auto field = 0u; field < 7u; ++field) {
                        auto v2 = h_u2[slot * 7u + field];
                        auto v4 = h_i4[slot * 7u + field];
                        if (v2.x != uint_sentinel || v2.y != uint_sentinel) { report_mismatch("u2 sentinel", lane); }
                        if (v4.x != int_sentinel || v4.y != int_sentinel || v4.z != int_sentinel || v4.w != int_sentinel) { report_mismatch("i4 sentinel", lane); }
                    }
                    continue;
                }
                auto *f = &h_f[slot * 4u];
                auto *i = &h_i[slot * 4u];
                auto *u = &h_u[slot * 7u];
                if (f[0] != expected_f_sum) { report_mismatch("float sum", lane); }
                if (f[1] != expected_f_product) { report_mismatch("float product", lane); }
                if (f[2] != expected_f_min) { report_mismatch("float min", lane); }
                if (f[3] != expected_f_max) { report_mismatch("float max", lane); }
                if (i[0] != expected_i_sum) { report_mismatch("int sum", lane); }
                if (i[1] != expected_i_product) { report_mismatch("int product", lane); }
                if (i[2] != expected_i_min) { report_mismatch("int min", lane); }
                if (i[3] != expected_i_max) { report_mismatch("int max", lane); }
                if (u[0] != expected_u_sum) { report_mismatch("uint sum", lane); }
                if (u[1] != expected_u_product) { report_mismatch("uint product", lane); }
                if (u[2] != expected_u_min) { report_mismatch("uint min", lane); }
                if (u[3] != expected_u_max) { report_mismatch("uint max", lane); }
                if (u[4] != expected_u_and) { report_mismatch("uint and", lane); }
                if (u[5] != expected_u_or) { report_mismatch("uint or", lane); }
                if (u[6] != expected_u_xor) { report_mismatch("uint xor", lane); }
                for (auto c = 0u; c < 3u; ++c) {
                    auto v = h_f3[slot * 4u + 0u][c];
                    if (v != expected_fv_sum[0][c]) { report_mismatch("float3 sum", lane); }
                    if (h_f3[slot * 4u + 1u][c] != expected_fv_product[0][c]) { report_mismatch("float3 product", lane); }
                    if (h_f3[slot * 4u + 2u][c] != expected_fv_min[0][c]) { report_mismatch("float3 min", lane); }
                    if (h_f3[slot * 4u + 3u][c] != expected_fv_max[0][c]) { report_mismatch("float3 max", lane); }
                }
                for (auto c = 0u; c < 4u; ++c) {
                    if (h_f4[slot * 4u + 0u][c] != expected_fv_sum[1][c]) { report_mismatch("float4 sum", lane); }
                    if (h_f4[slot * 4u + 1u][c] != expected_fv_product[1][c]) { report_mismatch("float4 product", lane); }
                    if (h_f4[slot * 4u + 2u][c] != expected_fv_min[1][c]) { report_mismatch("float4 min", lane); }
                    if (h_f4[slot * 4u + 3u][c] != expected_fv_max[1][c]) { report_mismatch("float4 max", lane); }
                }
                for (auto c = 0u; c < 2u; ++c) {
                    if (h_u2[slot * 7u + 0u][c] != expected_u2_sum[c]) { report_mismatch("uint2 sum", lane); }
                    if (h_u2[slot * 7u + 1u][c] != expected_u2_product[c]) { report_mismatch("uint2 product", lane); }
                    if (h_u2[slot * 7u + 2u][c] != expected_u2_min[c]) { report_mismatch("uint2 min", lane); }
                    if (h_u2[slot * 7u + 3u][c] != expected_u2_max[c]) { report_mismatch("uint2 max", lane); }
                    if (h_u2[slot * 7u + 4u][c] != expected_u2_and[c]) { report_mismatch("uint2 and", lane); }
                    if (h_u2[slot * 7u + 5u][c] != expected_u2_or[c]) { report_mismatch("uint2 or", lane); }
                    if (h_u2[slot * 7u + 6u][c] != expected_u2_xor[c]) { report_mismatch("uint2 xor", lane); }
                }
                for (auto c = 0u; c < 4u; ++c) {
                    if (h_i4[slot * 7u + 0u][c] != expected_i4_sum[c]) { report_mismatch("int4 sum", lane); }
                    if (h_i4[slot * 7u + 1u][c] != expected_i4_product[c]) { report_mismatch("int4 product", lane); }
                    if (h_i4[slot * 7u + 2u][c] != expected_i4_min[c]) { report_mismatch("int4 min", lane); }
                    if (h_i4[slot * 7u + 3u][c] != expected_i4_max[c]) { report_mismatch("int4 max", lane); }
                    if (h_i4[slot * 7u + 4u][c] != expected_i4_and[c]) { report_mismatch("int4 and", lane); }
                    if (h_i4[slot * 7u + 5u][c] != expected_i4_or[c]) { report_mismatch("int4 or", lane); }
                    if (h_i4[slot * 7u + 6u][c] != expected_i4_xor[c]) { report_mismatch("int4 xor", lane); }
                }
            }
            expect(mismatches == 0u)
                << "partial-warp active reduction mismatch (fast_math="
                << fast_math << ", mask_case=" << mask_kind << ")";
        }
    }
}

void test_warp_packed_decode_reference(Device &device) {
    auto warp_size = device.compute_warp_size();
    if (warp_size < 8u || (warp_size & (warp_size - 1u)) != 0u) {
        LUISA_INFO("Packed decode warp reference test requires a power-of-two "
                   "warp size >= 8; the device warp size is {}; skipping.",
                   warp_size);
        return;
    }
    auto block_size = warp_size;
    auto thread_count = warp_size * 8u;
    auto inv_warp_size = 1.0f / static_cast<float>(warp_size);

    static constexpr int8_t signed_bytes[8] = {
        0, 1, -1, 127, -128, 42, -42, -7};
    luisa::vector<float> h_in(thread_count);
    luisa::vector<uint32_t> h_words(thread_count);
    for (uint32_t i = 0u; i < thread_count; ++i) {
        h_in[i] = static_cast<float>(static_cast<int32_t>(i % 9u) - 4) * 0.25f;
        auto byte_index = i & 3u;
        auto raw = static_cast<uint8_t>(signed_bytes[i % 8u]);
        uint32_t word = 0u;
        for (uint32_t b = 0u; b < 4u; ++b) {
            auto byte = b == byte_index ? raw : uint8_t{0x5au};
            word |= static_cast<uint32_t>(byte) << (b * 8u);
        }
        h_words[i] = word;
    }
    luisa::vector<float> h_sum_out(thread_count);
    luisa::vector<float> h_decoded_sum_out(thread_count);

    auto in_buffer = device.create_buffer<float>(thread_count);
    auto word_buffer = device.create_buffer<uint32_t>(thread_count);
    auto sum_out_buffer = device.create_buffer<float>(thread_count);
    auto decoded_sum_out_buffer = device.create_buffer<float>(thread_count);

    Kernel1D kernel = [warp_size, block_size, inv_warp_size](
                          BufferFloat sum_out, BufferFloat decoded_sum_out,
                          BufferFloat in, BufferUInt words) noexcept {
        set_block_size(block_size, 1u, 1u);
        set_warp_size(warp_size);
        auto i = dispatch_x();
        Float v = in.read(i);
        Float normalized = warp_active_sum(v) * inv_warp_size;
        UInt word = words.read(i);
        UInt shift = (i & 3u) * 8u;
        UInt decoded = (word >> shift) & 0xffu;
        Int signed_decoded = cast<Int>(decoded);
        signed_decoded = (signed_decoded << 24) >> 24;
        Float decoded_f = cast<float>(signed_decoded);
        Float decoded_sum = warp_active_sum(decoded_f);
        sum_out.write(i, normalized + decoded_f);
        decoded_sum_out.write(i, decoded_sum);
    };

    auto stream = device.create_stream();
    stream << in_buffer.copy_from(luisa::span{h_in})
           << word_buffer.copy_from(luisa::span{h_words});
    for (auto fast_math : {false, true}) {
        auto shader = device.compile(
            kernel, ShaderOption{.enable_cache = false,
                                 .enable_fast_math = fast_math});
        expect(bool(shader)) << "warp packed decode shader must compile";
        stream << shader(sum_out_buffer, decoded_sum_out_buffer,
                         in_buffer, word_buffer)
                      .dispatch(thread_count)
               << sum_out_buffer.copy_to(luisa::span{h_sum_out})
               << decoded_sum_out_buffer.copy_to(luisa::span{h_decoded_sum_out})
               << synchronize();

        uint32_t mismatches = 0u;
        for (uint32_t base = 0u; base < thread_count; base += warp_size) {
            float sum = 0.0f;
            float decoded_sum = 0.0f;
            for (uint32_t j = 0u; j < warp_size; ++j) {
                auto idx = base + j;
                sum += h_in[idx];
                auto shift = (idx & 3u) * 8u;
                auto raw = static_cast<int8_t>(
                    static_cast<uint8_t>((h_words[idx] >> shift) & 0xffu));
                decoded_sum += static_cast<float>(raw);
            }
            auto normalized = sum * inv_warp_size;
            for (uint32_t j = 0u; j < warp_size; ++j) {
                auto idx = base + j;
                auto shift = (idx & 3u) * 8u;
                auto raw = static_cast<int8_t>(
                    static_cast<uint8_t>((h_words[idx] >> shift) & 0xffu));
                auto decoded_f = static_cast<float>(raw);
                auto expected_sum = normalized + decoded_f;
                if (h_sum_out[idx] != expected_sum ||
                    h_decoded_sum_out[idx] != decoded_sum) {
                    if (mismatches < 8u) {
                        LUISA_WARNING(
                            "Packed decode mismatch [fast_math={}, idx={}]: "
                            "sum expected {} got {}, decoded sum expected {} got {}",
                            fast_math ? 1 : 0, idx, expected_sum,
                            h_sum_out[idx], decoded_sum,
                            h_decoded_sum_out[idx]);
                    }
                    ++mismatches;
                }
            }
        }
        expect(mismatches == 0u)
            << "warp packed decode reference mismatch (fast_math="
            << fast_math << ")";
    }
}

}// namespace

int main(int argc, char *argv[]) {
    auto dc = luisa::test::create_device_from_ut(argc, argv);
    if (!dc) {
        return 0;
    }
    boost::ut::detail::cfg::parse_arg_with_fallback(argc, const_cast<const char **>(argv));

    auto &device = dc->device;
    test_warp_lane_id_multidimensional(device);
    test_warp(device);
    test_warp_active_reductions_partial_masks(device);
    test_warp_packed_decode_reference(device);
}
