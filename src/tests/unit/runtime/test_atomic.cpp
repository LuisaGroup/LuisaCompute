// Test for atomic operations on buffers and shared memory.
//
// This test verifies various atomic operation types:
// - exchange and compare-exchange
// - integer add, subtract, and bitwise operations
// - signed, unsigned, and floating-point min/max
// - returned old values and final stored values
//
// Atomic operations ensure thread-safe concurrent access to memory
// locations from multiple threads.

#include "ut/ut.hpp"
#include "test_device.h"
#include <luisa/core/clock.h>
#include <luisa/core/logging.h>
#include <luisa/runtime/context.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>
#include <luisa/dsl/syntax.h>
#include <luisa/dsl/sugar.h>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>

using namespace luisa;
using namespace luisa::compute;
using namespace boost::ut;
using namespace boost::ut::literals;

// Custom struct for testing atomic operations on complex types
struct Something {
    uint x;
    float3 v;
};

LUISA_STRUCT(Something, x, v) {};

constexpr auto cross_dispatch_atomic_element_count = 4096u;

void test_shared_atomic_address_after_divergent_loop(Device &device) {
    // Every lane leaves the dispatcher through its own return arm. The bucket
    // used by the atomic must agree with the ordinary per-lane value store.
    // Apple Metal previously sent all increments to bucket one after inlining
    // this loop, despite recording the correct bucket for each lane.
    Callable<void(uint &, uint)> choose_bucket = [](UInt &bucket, UInt lane) {
        UInt pc = 0u;
        $loop {
            $switch (pc) {
                $case (0u) {
                    pc = ite(lane % 32u < 20u, 1u, 2u);
                    $break;
                };
                $case (1u) {
                    bucket = 1u;
                    $return();
                };
                $case (2u) {
                    bucket = 0xffffffffu;
                    $return();
                };
            };
        };
    };
    for (auto block_size : {64u, 128u}) {
        constexpr auto block_count = 4u;
        auto output = device.create_buffer<uint>(block_count * 2u);
        auto selected = device.create_buffer<uint>(block_size * block_count);
        Kernel1D kernel = [&](BufferUInt counts, BufferUInt buckets) {
            set_block_size(block_size);
            Shared<uint> histogram{2u};
            $if (thread_x() < 2u) { histogram[thread_x()] = 0u; };
            sync_block();
            UInt bucket = 0u;
            choose_bucket(bucket, thread_x());
            auto index = cast<uint>(bucket != 0xffffffffu);
            buckets.write(dispatch_x(), index);
            histogram.atomic(index).fetch_add(1u);
            sync_block();
            $if (thread_x() < 2u) {
                counts.write(block_x() * 2u + thread_x(), histogram[thread_x()]);
            };
        };
        auto shader = device.compile(kernel, {.enable_cache = false});
        std::array<uint, block_count * 2u> counts{};
        luisa::vector<uint> buckets(block_size * block_count);
        auto stream = device.create_stream();
        stream << shader(output, selected).dispatch(block_size * block_count)
               << output.copy_to(luisa::span{counts})
               << selected.copy_to(luisa::span{buckets})
               << synchronize();
        for (auto i = 0u; i < buckets.size(); ++i) {
            expect(buckets[i] == (i % 32u < 20u ? 1u : 0u));
        }
        for (auto i = 0u; i < block_count; ++i) {
            expect(counts[i * 2u] == block_size / 32u * 12u)
                << "divergent atomic bucket zero in block " << i;
            expect(counts[i * 2u + 1u] == block_size / 32u * 20u)
                << "divergent atomic bucket one in block " << i;
        }
    }
}

void test_raw_buffer_atomic_matrix(Device &device) {

    constexpr size_t uint_value_count = 10u;
    constexpr size_t int_value_count = 2u;
    constexpr size_t float_value_count = 7u;

    std::array<uint32_t, uint_value_count> uint_values{
        0x10203040u,
        17u,
        23u,
        10u,
        10u,
        0xf0ccaa55u,
        0x10010010u,
        0xffff0000u,
        0xfffffff0u,
        17u};
    std::array<int32_t, int_value_count> int_values{7, -4};
    std::array<float, float_value_count> float_values{
        8.5f, -3.5f, 7.0f, 1.5f, 5.5f, 8.5f, -3.5f};

    auto uint_buffer = device.create_buffer<uint32_t>(uint_value_count);
    auto int_buffer = device.create_buffer<int32_t>(int_value_count);
    auto float_buffer = device.create_buffer<float>(float_value_count);
    auto uint_old_buffer = device.create_buffer<uint32_t>(uint_value_count);
    auto int_old_buffer = device.create_buffer<int32_t>(int_value_count);
    auto float_old_buffer = device.create_buffer<float>(float_value_count);

    Kernel1D atomic_matrix_kernel = [](BufferUInt uint_buffer,
                                       BufferInt int_buffer,
                                       BufferFloat float_buffer,
                                       BufferUInt uint_old_buffer,
                                       BufferInt int_old_buffer,
                                       BufferFloat float_old_buffer) noexcept {
        uint_old_buffer.write(0u, uint_buffer.atomic(0u).exchange(0xa0b0c0d0u));
        uint_old_buffer.write(1u, uint_buffer.atomic(1u).compare_exchange(17u, 99u));
        uint_old_buffer.write(2u, uint_buffer.atomic(2u).compare_exchange(24u, 100u));
        uint_old_buffer.write(3u, uint_buffer.atomic(3u).fetch_add(7u));
        uint_old_buffer.write(4u, uint_buffer.atomic(4u).fetch_sub(3u));
        uint_old_buffer.write(5u, uint_buffer.atomic(5u).fetch_and(0x0ff00ff0u));
        uint_old_buffer.write(6u, uint_buffer.atomic(6u).fetch_or(0x01101001u));
        uint_old_buffer.write(7u, uint_buffer.atomic(7u).fetch_xor(0x0ff00ff0u));
        uint_old_buffer.write(8u, uint_buffer.atomic(8u).fetch_min(17u));
        uint_old_buffer.write(9u, uint_buffer.atomic(9u).fetch_max(0xfffffff0u));

        int_old_buffer.write(0u, int_buffer.atomic(0u).fetch_min(-4));
        int_old_buffer.write(1u, int_buffer.atomic(1u).fetch_max(7));

        float_old_buffer.write(0u, float_buffer.atomic(0u).exchange(-1.25f));
        float_old_buffer.write(
            1u, float_buffer.atomic(1u).compare_exchange(-3.5f, 4.25f));
        float_old_buffer.write(
            2u, float_buffer.atomic(2u).compare_exchange(8.0f, 9.0f));
        float_old_buffer.write(3u, float_buffer.atomic(3u).fetch_add(2.25f));
        float_old_buffer.write(4u, float_buffer.atomic(4u).fetch_sub(1.25f));
        float_old_buffer.write(5u, float_buffer.atomic(5u).fetch_min(-2.25f));
        float_old_buffer.write(6u, float_buffer.atomic(6u).fetch_max(6.75f));
    };
    auto atomic_matrix_shader = device.compile(atomic_matrix_kernel);

    std::array<uint32_t, uint_value_count> uint_old_values{};
    std::array<int32_t, int_value_count> int_old_values{};
    std::array<float, float_value_count> float_old_values{};
    auto stream = device.create_stream();
    stream << uint_buffer.copy_from(luisa::span{uint_values})
           << int_buffer.copy_from(luisa::span{int_values})
           << float_buffer.copy_from(luisa::span{float_values})
           << atomic_matrix_shader(
                  uint_buffer, int_buffer, float_buffer,
                  uint_old_buffer, int_old_buffer, float_old_buffer)
                  .dispatch(1u)
           << uint_buffer.copy_to(luisa::span{uint_values})
           << int_buffer.copy_to(luisa::span{int_values})
           << float_buffer.copy_to(luisa::span{float_values})
           << uint_old_buffer.copy_to(luisa::span{uint_old_values})
           << int_old_buffer.copy_to(luisa::span{int_old_values})
           << float_old_buffer.copy_to(luisa::span{float_old_values})
           << synchronize();

    constexpr std::array<uint32_t, uint_value_count> expected_uint_values{
        0xa0b0c0d0u,
        99u,
        23u,
        17u,
        7u,
        0xf0ccaa55u & 0x0ff00ff0u,
        0x10010010u | 0x01101001u,
        0xffff0000u ^ 0x0ff00ff0u,
        17u,
        0xfffffff0u};
    constexpr std::array<uint32_t, uint_value_count> expected_uint_old_values{
        0x10203040u,
        17u,
        23u,
        10u,
        10u,
        0xf0ccaa55u,
        0x10010010u,
        0xffff0000u,
        0xfffffff0u,
        17u};
    constexpr std::array<int32_t, int_value_count> expected_int_values{-4, 7};
    constexpr std::array<int32_t, int_value_count> expected_int_old_values{7, -4};
    constexpr std::array<float, float_value_count> expected_float_values{
        -1.25f, 4.25f, 7.0f, 3.75f, 4.25f, -2.25f, 6.75f};
    constexpr std::array<float, float_value_count> expected_float_old_values{
        8.5f, -3.5f, 7.0f, 1.5f, 5.5f, 8.5f, -3.5f};

    for (size_t i = 0u; i < uint_value_count; ++i) {
        expect(uint_old_values[i] == expected_uint_old_values[i])
            << "Unexpected uint atomic old value at operation " << i;
        expect(uint_values[i] == expected_uint_values[i])
            << "Unexpected uint atomic final value at operation " << i;
    }
    for (size_t i = 0u; i < int_value_count; ++i) {
        expect(int_old_values[i] == expected_int_old_values[i])
            << "Unexpected signed atomic old value at operation " << i;
        expect(int_values[i] == expected_int_values[i])
            << "Unexpected signed atomic final value at operation " << i;
    }
    for (size_t i = 0u; i < float_value_count; ++i) {
        expect(std::abs(float_old_values[i] -
                        expected_float_old_values[i]) < 1e-6f)
            << "Unexpected float atomic old value at operation " << i;
        expect(std::abs(float_values[i] - expected_float_values[i]) < 1e-6f)
            << "Unexpected float atomic final value at operation " << i;
    }
}

void test_shared_compare_exchange(Device &device) {
    constexpr auto thread_count = 64u;
    auto old_values_buffer = device.create_buffer<uint>(thread_count);
    auto final_value_buffer = device.create_buffer<uint>(1u);

    Kernel1D shared_compare_exchange = [](BufferUInt old_values,
                                          BufferUInt final_value) noexcept {
        set_block_size(thread_count, 1u, 1u);
        Shared<uint> shared_value{1u};
        auto lane = thread_id().x;
        $if (lane == 0u) {
            shared_value.write(0u, 0u);
        };
        sync_block();

        // Exactly one lane may replace zero. All losing lanes must observe the
        // winning lane's nonzero value as the returned old value.
        auto old = shared_value.atomic(0u).compare_exchange(0u, lane + 1u);
        old_values.write(lane, old);
        sync_block();
        $if (lane == 0u) {
            final_value.write(0u, shared_value.read(0u));
        };
    };

    auto shader = device.compile(shared_compare_exchange);
    std::array<uint, thread_count> old_values{};
    uint final_value = 0u;
    auto stream = device.create_stream();
    stream << shader(old_values_buffer, final_value_buffer).dispatch(thread_count)
           << old_values_buffer.copy_to(luisa::span{old_values})
           << final_value_buffer.copy_to(luisa::span{&final_value, 1u})
           << synchronize();

    auto winner_count = 0u;
    auto winner_value = 0u;
    for (auto lane = 0u; lane < thread_count; lane++) {
        if (old_values[lane] == 0u) {
            winner_count++;
            winner_value = lane + 1u;
        }
    }
    expect(winner_count == 1u)
        << "shared compare-exchange must have exactly one successful lane";
    expect(final_value == winner_value)
        << "shared compare-exchange final value must come from the winning lane";
    for (auto old : old_values) {
        expect(old == 0u || old == winner_value)
            << "losing shared compare-exchange lanes must observe the winner";
    }
}

void test_float_atomic_cross_dispatch_visibility(Device &device) {
    // Each floating-point location has exactly one writer per dispatch, while
    // an unrelated integer counter is highly contended at the start of every
    // dispatch. This is the scheduler/film pattern which exposed the HIP
    // lowering bug: the old float CAS loop started with a non-atomic raw load,
    // so its initial observation did not belong to the same device-wide
    // modification order as its compare-exchange.
    constexpr auto element_count = cross_dispatch_atomic_element_count;
    constexpr auto stage_count = 8u;
    constexpr auto initial_value = 64.0f;

    auto values = device.create_buffer<float>(element_count);
    auto old_values =
        device.create_buffer<float>(element_count * stage_count);
    auto counters = device.create_buffer<uint>(stage_count);

    Kernel1D add_stage = [](BufferFloat values,
                            BufferFloat old_values,
                            BufferUInt counters,
                            UInt stage) noexcept {
        const auto index = dispatch_x();
        counters.atomic(stage).fetch_add(1u);
        const auto delta = cast<float>(1u << stage);
        const auto old = values.atomic(index).fetch_add(delta);
        old_values.write(
            stage * cross_dispatch_atomic_element_count + index, old);
    };
    Kernel1D subtract_stage = [](BufferFloat values,
                                 BufferFloat old_values,
                                 BufferUInt counters,
                                 UInt stage) noexcept {
        const auto index = dispatch_x();
        counters.atomic(stage).fetch_add(1u);
        const auto delta = cast<float>(1u << stage);
        const auto old = values.atomic(index).fetch_sub(delta);
        old_values.write(
            stage * cross_dispatch_atomic_element_count + index, old);
    };
    auto add_shader = device.compile(add_stage);
    auto subtract_shader = device.compile(subtract_stage);

    luisa::vector<float> host_values(element_count, initial_value);
    luisa::vector<float> host_old_values(element_count * stage_count);
    luisa::vector<uint> host_counters(stage_count, 0u);
    auto stream = device.create_stream();
    stream << values.copy_from(luisa::span{host_values.data(), element_count})
           << counters.copy_from(luisa::span{host_counters.data(), stage_count});
    for (auto stage = 0u; stage < stage_count; stage++) {
        auto &&shader = (stage & 1u) == 0u ? add_shader : subtract_shader;
        stream << shader(values, old_values, counters, stage)
                      .dispatch(element_count);
    }
    stream << values.copy_to(luisa::span{host_values.data(), element_count})
           << old_values.copy_to(luisa::span{host_old_values.data(), element_count * stage_count})
           << counters.copy_to(luisa::span{host_counters.data(), stage_count})
           << synchronize();

    auto expected = initial_value;
    for (auto stage = 0u; stage < stage_count; stage++) {
        for (auto index = 0u; index < element_count; index++) {
            expect(host_old_values[stage * element_count + index] == expected)
                << "float atomic at stage " << stage << ", element " << index
                << " did not observe the preceding dispatch";
        }
        const auto delta = static_cast<float>(1u << stage);
        expected += (stage & 1u) == 0u ? delta : -delta;
        expect(host_counters[stage] == element_count)
            << "integer scheduler counter did not record every invocation";
    }
    for (auto index = 0u; index < element_count; index++) {
        expect(host_values[index] == expected)
            << "cross-dispatch float atomic sequence lost an update at element "
            << index;
    }
}

void test_atomic(Device &device) {

    // Enable verbose logging
    log_level_verbose();

    // Create buffer for atomic counter test
    Buffer<uint> buffer = device.create_buffer<uint>(4u);

    // Create a buffer to hold the constant value (1u)
    Buffer<uint> constant_buffer = device.create_buffer<uint>(1);
    uint host_value = 1u;
    Stream stream = device.create_stream();
    stream << constant_buffer.copy_from(luisa::span{&host_value, 1}) << synchronize();

    // Kernel demonstrating atomic fetch_add and conditional write
    // This pattern can be used for counting unique events
    Kernel1D count_kernel = [&](BufferUInt counter_buffer) noexcept {
        // Atomically add 1 to buffer[3], returns old value
        Var x = buffer->atomic(3u).fetch_add(counter_buffer.read(0));

        // Only the first thread to increment writes 1 to buffer[0]
        // This demonstrates atomic counting with flag setting
        if_(x == 0u, [&] {
            buffer->write(0u, 1u);
        });
    };
    auto count = device.compile(count_kernel);

    // Initialize host buffer to zeros
    uint4 host_buffer = make_uint4(0u);

    // Performance test for atomic operations
    Clock clock;
    clock.tic();
    stream << buffer.copy_from(luisa::span{&host_buffer, 1})
           << count(constant_buffer).dispatch(102400u)// Launch many threads
           << buffer.copy_to(luisa::span{&host_buffer, 1})
           << synchronize();
    double time = clock.toc();

    // Validate results:
    // - buffer[0] should be 1 (set by first thread)
    // - buffer[3] should be 102400 (total atomic increments)
    LUISA_INFO("Count: {} {}, Time: {} ms", host_buffer.x, host_buffer.w, time);
    boost::ut::expect(static_cast<bool>(host_buffer.x == 1u && host_buffer.w == 102400u))
        << "Atomic operation failed.";

    // Test atomic operations on float buffers
    Buffer<float> atomic_float_buffer = device.create_buffer<float>(1u);

    // Kernel with atomic subtraction (via negative add)
    Kernel1D add_kernel = [&](BufferFloat buffer) noexcept {
        buffer.atomic(0u).fetch_sub(-1.f);// fetch_sub with negative = addition
    };
    auto add_shader = device.compile(add_kernel);

    // Test atomic operations on vector components
    Kernel1D vector_atomic_kernel = [](BufferFloat3 buffer) noexcept {
        buffer.atomic(0u).x.fetch_add(1.f);// Atomic add to x component
    };

    // Test atomic operations on matrix elements
    Kernel1D matrix_atomic_kernel = [](BufferFloat2x2 buffer) noexcept {
        buffer.atomic(0u)[1].x.fetch_add(1.f);// Atomic add to [1][0] element
    };

    // Test atomic operations on nested array elements
    Kernel1D array_atomic_kernel = [](BufferVar<std::array<std::array<float4, 3u>, 5u>> buffer) noexcept {
        buffer.atomic(0u)[1][2][3].fetch_add(1.f);// Atomic add to specific array element
    };

    // Test atomic operations on struct members
    Kernel1D struct_atomic_kernel = [](BufferVar<Something> buffer) noexcept {
        auto a = buffer.atomic(0u);
        a.v.x.fetch_max(1.f);// Atomic max on struct member
    };

    // Validate float atomic addition
    float result = 0.f;
    stream << atomic_float_buffer.copy_from(luisa::span{&result, 1})
           << add_shader(atomic_float_buffer).dispatch(1024u)
           << atomic_float_buffer.copy_to(luisa::span{&result, 1})
           << synchronize();
    LUISA_INFO("Atomic float result: {}.", result);
    boost::ut::expect(static_cast<bool>(result == 1024.f))
        << "Atomic float operation failed.";

    {
        constexpr auto n = 512u;
        auto vec_buf = device.create_buffer<float3>(1u);
        float3 vec_init = make_float3(0.f);
        auto vec_shader = device.compile(vector_atomic_kernel);
        float3 vec_result{};
        stream << vec_buf.copy_from(luisa::span{&vec_init, 1})
               << vec_shader(vec_buf).dispatch(n)
               << vec_buf.copy_to(luisa::span{&vec_result, 1})
               << synchronize();
        LUISA_INFO("Vector atomic result: x={}, y={}, z={}", vec_result.x, vec_result.y, vec_result.z);
        boost::ut::expect(static_cast<bool>(vec_result.x == static_cast<float>(n)))
            << "Vector atomic fetch_add on .x failed: expected " << n << " got " << vec_result.x;
        boost::ut::expect(static_cast<bool>(vec_result.y == 0.f))
            << "Vector atomic .y should remain 0";
        boost::ut::expect(static_cast<bool>(vec_result.z == 0.f))
            << "Vector atomic .z should remain 0";
    }

    {
        constexpr auto n = 256u;
        auto mat_buf = device.create_buffer<float2x2>(1u);
        float2x2 mat_init = float2x2::fill(0.f);
        auto mat_shader = device.compile(matrix_atomic_kernel);
        float2x2 mat_result{};
        stream << mat_buf.copy_from(luisa::span{&mat_init, 1})
               << mat_shader(mat_buf).dispatch(n)
               << mat_buf.copy_to(luisa::span{&mat_result, 1})
               << synchronize();
        LUISA_INFO("Matrix atomic result: [0]=({},{}), [1]=({},{})",
                   mat_result.cols[0].x, mat_result.cols[0].y,
                   mat_result.cols[1].x, mat_result.cols[1].y);
        boost::ut::expect(static_cast<bool>(mat_result.cols[1].x == static_cast<float>(n)))
            << "Matrix atomic fetch_add on [1].x failed: expected " << n;
        boost::ut::expect(static_cast<bool>(mat_result.cols[0].x == 0.f && mat_result.cols[0].y == 0.f))
            << "Matrix atomic: col 0 should remain zero";
        boost::ut::expect(static_cast<bool>(mat_result.cols[1].y == 0.f))
            << "Matrix atomic: [1].y should remain zero";
    }

    {
        constexpr auto n = 128u;
        using ArrayT = std::array<std::array<float4, 3u>, 5u>;
        auto arr_buf = device.create_buffer<ArrayT>(1u);
        ArrayT arr_init{};
        std::memset(&arr_init, 0, sizeof(ArrayT));
        auto arr_shader = device.compile(array_atomic_kernel);
        ArrayT arr_result{};
        stream << arr_buf.copy_from(luisa::span{&arr_init, 1})
               << arr_shader(arr_buf).dispatch(n)
               << arr_buf.copy_to(luisa::span{&arr_result, 1})
               << synchronize();
        float target = arr_result[1][2].w;
        LUISA_INFO("Array atomic result [1][2].w: {}", target);
        boost::ut::expect(static_cast<bool>(target == static_cast<float>(n)))
            << "Array atomic fetch_add on [1][2][3] failed: expected " << n;
        boost::ut::expect(static_cast<bool>(arr_result[0][0].x == 0.f))
            << "Array atomic: [0][0].x should remain zero";
        boost::ut::expect(static_cast<bool>(arr_result[1][2].x == 0.f))
            << "Array atomic: [1][2].x should remain zero";
    }

    {
        constexpr auto n = 64u;
        auto struct_buf = device.create_buffer<Something>(1u);
        Something s_init{};
        s_init.x = 0u;
        s_init.v = make_float3(0.f);
        auto struct_shader = device.compile(struct_atomic_kernel);
        Something s_result{};
        stream << struct_buf.copy_from(luisa::span{&s_init, 1})
               << struct_shader(struct_buf).dispatch(n)
               << struct_buf.copy_to(luisa::span{&s_result, 1})
               << synchronize();
        LUISA_INFO("Struct atomic result: x={}, v=({},{},{})", s_result.x, s_result.v.x, s_result.v.y, s_result.v.z);
        boost::ut::expect(static_cast<bool>(s_result.v.x == 1.f))
            << "Struct atomic fetch_max on .v.x failed: expected 1.0";
        boost::ut::expect(static_cast<bool>(s_result.v.y == 0.f && s_result.v.z == 0.f))
            << "Struct atomic: .v.y and .v.z should remain zero";
    }
}

void test_partial_warp_wave_aggregated_atomics(Device &device) {
    // Verifies wave-aggregated atomics under partial-warp active masks where
    // lane 0 is inactive (`tid % 3 != 0`): every active lane must receive a
    // disjoint slot from `fetch_add`/`fetch_sub`, unused-return reductions
    // (`fetch_max`, `fetch_or`) must match the exact active-lane set, and
    // fast-math float `fetch_add` must aggregate only active lanes.
    constexpr uint32_t thread_count = 256u;
    constexpr uint32_t initial_sub = 100000u;

    auto counters = device.create_buffer<uint32_t>(5u);
    auto slots = device.create_buffer<uint32_t>(thread_count);
    auto add_bases = device.create_buffer<uint32_t>(thread_count);
    auto sub_olds = device.create_buffer<uint32_t>(thread_count);
    auto float_sum = device.create_buffer<float>(1u);

    Kernel1D int_kernel = [](BufferUInt counters_buf,
                             BufferUInt slots_buf,
                             BufferUInt add_bases_buf,
                             BufferUInt sub_olds_buf) noexcept {
        set_block_size(64u);
        auto tid = dispatch_x();
        slots_buf.write(tid, 0xffffffffu);
        add_bases_buf.write(tid, 0xffffffffu);
        sub_olds_buf.write(tid, 0xffffffffu);
        $if (tid % 3u != 0u) {
            auto slot = counters_buf.atomic(0u).fetch_add(1u);
            slots_buf.write(tid, slot);

            auto weight = (tid % 7u) + 1u;
            auto add_old = counters_buf.atomic(1u).fetch_add(weight);
            add_bases_buf.write(tid, add_old);

            auto sub_old = counters_buf.atomic(2u).fetch_sub(weight);
            sub_olds_buf.write(tid, sub_old);

            counters_buf.atomic(3u).fetch_max(tid + 10u);
            counters_buf.atomic(4u).fetch_or(1u << (tid % 16u));
        };
    };

    Kernel1D fast_float_kernel = [](BufferFloat sum_buf) noexcept {
        set_block_size(64u);
        auto tid = dispatch_x();
        $if (tid % 3u != 0u) {
            sum_buf.atomic(0u).fetch_add(1.0f);
        };
    };

    auto int_shader = device.compile(int_kernel, {.enable_cache = false});
    auto fast_float_shader = device.compile(
        fast_float_kernel,
        {.enable_cache = false, .enable_fast_math = true});

    std::array<uint32_t, 5u> host_counters{0u, 0u, initial_sub, 0u, 0u};
    luisa::vector<uint32_t> host_slots(thread_count, 0u);
    luisa::vector<uint32_t> host_add_bases(thread_count, 0u);
    luisa::vector<uint32_t> host_sub_olds(thread_count, 0u);
    float host_float_sum = 0.0f;

    auto stream = device.create_stream();
    stream << counters.copy_from(luisa::span{host_counters})
           << float_sum.copy_from(luisa::span{&host_float_sum, 1u})
           << int_shader(counters, slots, add_bases, sub_olds).dispatch(thread_count)
           << fast_float_shader(float_sum).dispatch(thread_count)
           << counters.copy_to(luisa::span{host_counters})
           << slots.copy_to(luisa::span{host_slots})
           << add_bases.copy_to(luisa::span{host_add_bases})
           << sub_olds.copy_to(luisa::span{host_sub_olds})
           << float_sum.copy_to(luisa::span{&host_float_sum, 1u})
           << synchronize();

    uint32_t expected_active = 0u;
    uint32_t expected_weight_sum = 0u;
    uint32_t expected_max = 0u;
    uint32_t expected_or = 0u;
    for (uint32_t tid = 0u; tid < thread_count; ++tid) {
        if (tid % 3u != 0u) {
            ++expected_active;
            expected_weight_sum += (tid % 7u) + 1u;
            expected_max = std::max(expected_max, tid + 10u);
            expected_or |= (1u << (tid % 16u));
        }
    }

    expect(host_counters[0] == expected_active);
    expect(host_counters[1] == expected_weight_sum);
    expect(host_counters[2] == initial_sub - expected_weight_sum);
    expect(host_counters[3] == expected_max);
    expect(host_counters[4] == expected_or);
    expect(host_float_sum == static_cast<float>(expected_active));

    luisa::vector<uint8_t> slot_seen(expected_active, 0u);
    luisa::vector<uint8_t> add_covered(expected_weight_sum, 0u);
    luisa::vector<uint8_t> sub_covered(expected_weight_sum, 0u);
    for (uint32_t tid = 0u; tid < thread_count; ++tid) {
        if (tid % 3u == 0u) {
            expect(host_slots[tid] == 0xffffffffu);
            expect(host_add_bases[tid] == 0xffffffffu);
            expect(host_sub_olds[tid] == 0xffffffffu);
            continue;
        }
        const uint32_t weight = (tid % 7u) + 1u;
        expect(host_slots[tid] < expected_active);
        if (host_slots[tid] < expected_active) {
            expect(slot_seen[host_slots[tid]] == 0u);
            slot_seen[host_slots[tid]] = 1u;
        }
        expect(host_add_bases[tid] + weight <= expected_weight_sum);
        if (host_add_bases[tid] + weight <= expected_weight_sum) {
            for (uint32_t k = 0u; k < weight; ++k) {
                expect(add_covered[host_add_bases[tid] + k] == 0u);
                add_covered[host_add_bases[tid] + k] = 1u;
            }
        }
        expect(host_sub_olds[tid] <= initial_sub &&
               host_sub_olds[tid] >= initial_sub - expected_weight_sum + weight);
        if (host_sub_olds[tid] <= initial_sub &&
            host_sub_olds[tid] >= initial_sub - expected_weight_sum + weight) {
            const uint32_t lo =
                host_sub_olds[tid] - weight - (initial_sub - expected_weight_sum);
            for (uint32_t k = 0u; k < weight; ++k) {
                expect(sub_covered[lo + k] == 0u);
                sub_covered[lo + k] = 1u;
            }
        }
    }
    for (auto seen : slot_seen) { expect(seen == 1u); }
    for (auto cov : add_covered) { expect(cov == 1u); }
    for (auto cov : sub_covered) { expect(cov == 1u); }
}

void test_divergent_warp_aggregated_slot_compaction(Device &device) {
    // Regression test for SM70+ Independent Thread Scheduling reconvergence
    // around single-leader warp-aggregated atomics: both wave-atomic-optimizer
    // rewrites (plain `atomic.fetch_add(1u)` inside a divergent loop with a
    // NoInline call) and hand-written `if (warp_is_first_active_lane())` +
    // `warp_read_first_active_lane` compaction must assign every emitted slot
    // uniquely with zero overwrites and zero unwritten holes.
    constexpr uint32_t thread_count = 32768u;
    constexpr uint32_t max_steps = 8u;
    constexpr uint32_t max_slots = thread_count * 4u;
    constexpr uint32_t sentinel = 0xffffffffu;

    Callable<uint(uint, uint)> eval_step = [](UInt tid, UInt step) noexcept {
        luisa::compute::detail::FunctionBuilder::current()->mark_noinline();
        UInt h = tid * 747796405u + step * 2891336453u + 1u;
        h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
        h = (h >> 22u) ^ h;
        return h;
    };

    auto auto_counter = device.create_buffer<uint32_t>(1u);
    auto auto_slots = device.create_buffer<uint32_t>(max_slots);
    auto manual_counter = device.create_buffer<uint32_t>(1u);
    auto manual_slots = device.create_buffer<uint32_t>(max_slots);

    Kernel1D kernel = [&](BufferUInt ac, BufferUInt as, BufferUInt mc, BufferUInt ms) noexcept {
        set_block_size(256u, 1u, 1u);
        auto tid = dispatch_x();
        UInt steps = (tid % max_steps) + 1u;
        $for (s, steps) {
            UInt h = eval_step(tid, s);
            $if ((h & 3u) == 0u) {
                auto slot = ac.atomic(0u).fetch_add(1u);
                $if (slot < max_slots) {
                    as.write(slot, (tid << 4u) | s);
                };
            };
            $if ((h & 3u) == 1u) {
                auto n = warp_active_count_bits(true);
                auto rank = warp_prefix_count_bits(true);
                UInt base = 0u;
                $if (warp_is_first_active_lane()) {
                    base = mc.atomic(0u).fetch_add(n);
                };
                auto slot = warp_read_first_active_lane(base) + rank;
                $if (slot < max_slots) {
                    ms.write(slot, (tid << 4u) | s);
                };
            };
        };
    };

    auto shader = device.compile(kernel, {.enable_cache = false});
    uint32_t expected_auto = 0u;
    uint32_t expected_manual = 0u;
    for (uint32_t tid = 0u; tid < thread_count; ++tid) {
        const uint32_t steps = (tid % max_steps) + 1u;
        for (uint32_t s = 0u; s < steps; ++s) {
            uint32_t h = tid * 747796405u + s * 2891336453u + 1u;
            h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
            h = (h >> 22u) ^ h;
            if ((h & 3u) == 0u) { ++expected_auto; }
            if ((h & 3u) == 1u) { ++expected_manual; }
        }
    }
    expect(expected_auto > 0u && expected_auto <= max_slots);
    expect(expected_manual > 0u && expected_manual <= max_slots);

    const uint32_t zero = 0u;
    luisa::vector<uint32_t> init_slots(max_slots, sentinel);
    luisa::vector<uint32_t> host_auto_slots(max_slots, sentinel);
    luisa::vector<uint32_t> host_manual_slots(max_slots, sentinel);
    uint32_t host_auto_count = 0u;
    uint32_t host_manual_count = 0u;

    auto stream = device.create_stream();
    for (uint32_t round = 0u; round < 4u; ++round) {
        stream << auto_counter.copy_from(&zero)
               << manual_counter.copy_from(&zero)
               << auto_slots.copy_from(init_slots.data())
               << manual_slots.copy_from(init_slots.data())
               << shader(auto_counter, auto_slots, manual_counter, manual_slots).dispatch(thread_count)
               << auto_counter.copy_to(&host_auto_count)
               << manual_counter.copy_to(&host_manual_count)
               << auto_slots.copy_to(host_auto_slots.data())
               << manual_slots.copy_to(host_manual_slots.data())
               << synchronize();

        expect(host_auto_count == expected_auto);
        expect(host_manual_count == expected_manual);

        auto verify_compaction = [&](const luisa::vector<uint32_t> &slots, uint32_t count, const char *label) {
            luisa::vector<uint8_t> seen(thread_count * 16u, 0u);
            uint32_t unwritten = 0u;
            uint32_t duplicates = 0u;
            uint32_t out_of_range = 0u;
            for (uint32_t i = 0u; i < count; ++i) {
                const uint32_t v = slots[i];
                if (v == sentinel) {
                    ++unwritten;
                } else if (v >= seen.size()) {
                    ++out_of_range;
                } else if (seen[v]) {
                    ++duplicates;
                } else {
                    seen[v] = 1u;
                }
            }
            expect(unwritten == 0u) << label << " round " << round << " had unwritten slots";
            expect(duplicates == 0u) << label << " round " << round << " had duplicate writes";
            expect(out_of_range == 0u) << label << " round " << round << " had out-of-range payload";
        };
        verify_compaction(host_auto_slots, host_auto_count, "wave_atomic_optimizer");
        verify_compaction(host_manual_slots, host_manual_count, "manual_warp_compact");
    }
}

int main(int argc, char *argv[]) {
    auto dc = luisa::test::create_device_from_ut(argc, argv);
    if (!dc) {
        return 0;
    }
    luisa::vector<const char *> test_args{argv[0]};
    for (auto i = 2; i < argc; ++i) { test_args.emplace_back(argv[i]); }
    boost::ut::detail::cfg::parse_arg_with_fallback(
        static_cast<int>(test_args.size()), test_args.data());

    auto &device = dc->device;
    "shared_atomic_address_after_divergent_loop"_test = [&] { test_shared_atomic_address_after_divergent_loop(device); };
    "raw_buffer_atomic_matrix"_test = [&] { test_raw_buffer_atomic_matrix(device); };
    "shared_compare_exchange"_test = [&] { test_shared_compare_exchange(device); };
    "float_atomic_cross_dispatch_visibility"_test = [&] { test_float_atomic_cross_dispatch_visibility(device); };
    "atomic_aggregate_access"_test = [&] { test_atomic(device); };
    "partial_warp_wave_aggregated_atomics"_test = [&] { test_partial_warp_wave_aggregated_atomics(device); };
    "divergent_warp_aggregated_slot_compaction"_test = [&] { test_divergent_warp_aggregated_slot_compaction(device); };
}
