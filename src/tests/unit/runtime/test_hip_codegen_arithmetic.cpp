// Cross-backend arithmetic-lowering regression tests. The historical target
// name mentions HIP, but the executable intentionally accepts any backend so
// the same XIR arithmetic contract can be checked on HIP, CUDA, and Vulkan.
// This test covers:
// - Scalar operands broadcast into vector lerp, step, and smoothstep
// - Primitive floating-point remainder under precise and fast math
// - Signed, unsigned-wide, scalar-broadcast, and per-lane integer powers
// - Matrix-vector, vector-matrix, and matrix-determinant lowering

#include "ut/ut.hpp"
#include "test_device.h"

#include <luisa/runtime/buffer.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>
#include <luisa/dsl/sugar.h>

#include <array>
#include <cmath>
#include <limits>

using namespace luisa;
using namespace luisa::compute;
using namespace boost::ut;

namespace {

[[nodiscard]] bool approx(float actual, float expected,
                          float epsilon = 1e-5f) noexcept {
    return std::isfinite(actual) &&
           std::abs(actual - expected) <= epsilon;
}

void test_scalar_vector_broadcast(Device &device) {
    auto stream = device.create_stream();
    auto lower = device.create_buffer<float2>(1u);
    auto upper = device.create_buffer<float2>(1u);
    auto edge0 = device.create_buffer<float>(1u);
    auto edge1 = device.create_buffer<float>(1u);
    auto nan_input = device.create_buffer<float2>(1u);
    auto lerp_output = device.create_buffer<float2>(1u);
    auto step_output = device.create_buffer<float2>(1u);
    auto nan_step_output = device.create_buffer<float2>(1u);
    auto smoothstep_output = device.create_buffer<float2>(1u);

    Kernel1D kernel = [](BufferFloat2 lower_buffer,
                         BufferFloat2 upper_buffer,
                         BufferFloat edge0_buffer,
                         BufferFloat edge1_buffer,
                         BufferFloat2 nan_input_buffer,
                         BufferFloat2 lerp_out,
                         BufferFloat2 step_out,
                         BufferFloat2 nan_step_out,
                         BufferFloat2 smoothstep_out) noexcept {
        auto lower_value = lower_buffer.read(0u);
        auto upper_value = upper_buffer.read(0u);
        auto edge0_value = edge0_buffer.read(0u);
        auto edge1_value = edge1_buffer.read(0u);
        auto nan_input_value = nan_input_buffer.read(0u);
        auto builder = luisa::compute::detail::FunctionBuilder::current();
        auto lerp_value = def<float2>(builder->call(
            Type::of<float2>(), CallOp::LERP,
            {lower_value.expression(), upper_value.expression(),
             edge0_value.expression()}));
        auto step_value = def<float2>(builder->call(
            Type::of<float2>(), CallOp::STEP,
            {edge0_value.expression(), lower_value.expression()}));
        auto smoothstep_value = def<float2>(builder->call(
            Type::of<float2>(), CallOp::SMOOTHSTEP,
            {edge0_value.expression(), edge1_value.expression(),
             lower_value.expression()}));
        auto nan_step_value = def<float2>(builder->call(
            Type::of<float2>(), CallOp::STEP,
            {edge0_value.expression(), nan_input_value.expression()}));
        lerp_out.write(0u, lerp_value);
        step_out.write(0u, step_value);
        nan_step_out.write(0u, nan_step_value);
        smoothstep_out.write(0u, smoothstep_value);
    };

    std::array lower_source{float2{0.1f, 0.5f}};
    std::array upper_source{float2{2.1f, 2.5f}};
    std::array edge0_source{0.25f};
    std::array edge1_source{0.75f};
    std::array nan_input_source{
        float2{std::numeric_limits<float>::quiet_NaN(), 0.1f}};
    std::array<float2, 1u> lerp_result{};
    std::array<float2, 1u> step_result{};
    std::array<float2, 1u> nan_step_result{};
    std::array<float2, 1u> smoothstep_result{};
    auto shader = device.compile(kernel, ShaderOption{.enable_cache = false, .enable_fast_math = false});
    stream << lower.copy_from(luisa::span{lower_source})
           << upper.copy_from(luisa::span{upper_source})
           << edge0.copy_from(luisa::span{edge0_source})
           << edge1.copy_from(luisa::span{edge1_source})
           << nan_input.copy_from(luisa::span{nan_input_source})
           << shader(lower, upper, edge0, edge1, nan_input,
                     lerp_output, step_output, nan_step_output,
                     smoothstep_output)
                  .dispatch(1u)
           << lerp_output.copy_to(luisa::span{lerp_result})
           << step_output.copy_to(luisa::span{step_result})
           << nan_step_output.copy_to(luisa::span{nan_step_result})
           << smoothstep_output.copy_to(luisa::span{smoothstep_result})
           << synchronize();

    expect(approx(lerp_result[0].x, 0.6f));
    expect(approx(lerp_result[0].y, 1.0f));
    expect(approx(step_result[0].x, 0.0f));
    expect(approx(step_result[0].y, 1.0f));
    expect(approx(nan_step_result[0].x, 1.0f));
    expect(approx(nan_step_result[0].y, 0.0f));
    expect(approx(smoothstep_result[0].x, 0.0f));
    expect(approx(smoothstep_result[0].y, 0.5f));
}

void test_float_remainder(Device &device) {
    auto stream = device.create_stream();
    auto dividend = device.create_buffer<float>(4u);
    auto divisor = device.create_buffer<float>(4u);
    auto output = device.create_buffer<float>(4u);

    Kernel1D kernel = [](BufferFloat dividend_buffer,
                         BufferFloat divisor_buffer,
                         BufferFloat output_buffer) noexcept {
        auto i = dispatch_x();
        output_buffer.write(
            i, luisa::compute::fmod(
                   dividend_buffer.read(i), divisor_buffer.read(i)));
    };

    // A quotient-based approximation loses all remainder bits for the first
    // two inputs. Keep both operands dynamic so this exercises the backend's
    // primitive remainder lowering instead of host constant folding.
    constexpr std::array dividend_source{
        1.0e17f, -1.0e17f, 5.75f, -5.75f};
    constexpr std::array divisor_source{
        6.28318530717958647692f, 6.28318530717958647692f, 2.0f, 2.0f};
    std::array<float, 4u> expected{};
    for (auto i = 0u; i < expected.size(); i++) {
        expected[i] = std::fmod(dividend_source[i], divisor_source[i]);
    }

    stream << dividend.copy_from(luisa::span{dividend_source})
           << divisor.copy_from(luisa::span{divisor_source});
    for (auto fast_math : {false, true}) {
        auto shader = device.compile(
            kernel, ShaderOption{
                        .enable_cache = false,
                        .enable_fast_math = fast_math});
        std::array<float, 4u> actual{};
        stream << shader(dividend, divisor, output).dispatch(4u)
               << output.copy_to(luisa::span{actual})
               << synchronize();
        for (auto i = 0u; i < actual.size(); i++) {
            expect(approx(actual[i], expected[i], 2.0e-6f))
                << "floating remainder mismatch in "
                << (fast_math ? "fast" : "precise")
                << " mode at lane " << i << ": expected "
                << expected[i] << ", got " << actual[i];
        }
    }
}

void test_integer_power(Device &device) {
    auto stream = device.create_stream();
    auto scalar_base = device.create_buffer<float>(2u);
    auto signed_exponent = device.create_buffer<int32_t>(1u);
    auto unsigned_exponent = device.create_buffer<luisa::ulong>(1u);
    auto vector_base = device.create_buffer<float2>(2u);
    auto vector_exponent = device.create_buffer<int2>(1u);
    auto scalar_output = device.create_buffer<float>(2u);
    auto vector_output = device.create_buffer<float2>(2u);

    Kernel1D kernel = [](BufferFloat scalar_base_buffer,
                         BufferInt signed_exponent_buffer,
                         BufferULong unsigned_exponent_buffer,
                         BufferFloat2 vector_base_buffer,
                         BufferInt2 vector_exponent_buffer,
                         BufferFloat scalar_out,
                         BufferFloat2 vector_out) noexcept {
        auto builder = luisa::compute::detail::FunctionBuilder::current();
        auto scalar_signed_base = scalar_base_buffer.read(0u);
        auto scalar_unsigned_base = scalar_base_buffer.read(1u);
        auto signed_value = signed_exponent_buffer.read(0u);
        auto unsigned_value = unsigned_exponent_buffer.read(0u);
        auto broadcast_base = vector_base_buffer.read(0u);
        auto per_lane_base = vector_base_buffer.read(1u);
        auto per_lane_exponent = vector_exponent_buffer.read(0u);

        auto scalar_signed_result = def<float>(builder->call(
            Type::of<float>(), CallOp::POW,
            {scalar_signed_base.expression(), signed_value.expression()}));
        auto scalar_unsigned_result = def<float>(builder->call(
            Type::of<float>(), CallOp::POW,
            {scalar_unsigned_base.expression(), unsigned_value.expression()}));
        auto broadcast_result = def<float2>(builder->call(
            Type::of<float2>(), CallOp::POW,
            {broadcast_base.expression(), signed_value.expression()}));
        auto per_lane_result = def<float2>(builder->call(
            Type::of<float2>(), CallOp::POW,
            {per_lane_base.expression(), per_lane_exponent.expression()}));
        scalar_out.write(0u, scalar_signed_result);
        scalar_out.write(1u, scalar_unsigned_result);
        vector_out.write(0u, broadcast_result);
        vector_out.write(1u, per_lane_result);
    };

    // 0.5^(2^32) underflows to zero. A backend that illegally truncates the
    // uint64 exponent to i32 instead computes 0.5^0 == 1.
    std::array scalar_base_source{2.0f, 0.5f};
    std::array signed_exponent_source{int32_t{-3}};
    std::array unsigned_exponent_source{luisa::ulong{1} << 32u};
    std::array vector_base_source{
        float2{2.0f, -2.0f},
        float2{2.0f, 3.0f}};
    std::array vector_exponent_source{int2{-2, 3}};
    std::array<float, 2u> scalar_result{};
    std::array<float2, 2u> vector_result{};
    auto shader = device.compile(kernel, ShaderOption{.enable_cache = false, .enable_fast_math = false});
    stream << scalar_base.copy_from(luisa::span{scalar_base_source})
           << signed_exponent.copy_from(luisa::span{signed_exponent_source})
           << unsigned_exponent.copy_from(luisa::span{unsigned_exponent_source})
           << vector_base.copy_from(luisa::span{vector_base_source})
           << vector_exponent.copy_from(luisa::span{vector_exponent_source})
           << shader(scalar_base, signed_exponent, unsigned_exponent,
                     vector_base, vector_exponent,
                     scalar_output, vector_output)
                  .dispatch(1u)
           << scalar_output.copy_to(luisa::span{scalar_result})
           << vector_output.copy_to(luisa::span{vector_result})
           << synchronize();

    expect(approx(scalar_result[0], 0.125f));
    expect(approx(scalar_result[1], 0.0f));
    expect(approx(vector_result[0].x, 0.125f));
    expect(approx(vector_result[0].y, -0.125f));
    expect(approx(vector_result[1].x, 0.25f));
    expect(approx(vector_result[1].y, 27.0f));

    // The expected result is normal and finite. Computing the positive power
    // before taking its reciprocal can flush 2^-127 to zero on GPU backends.
    // Inverting the base first keeps every intermediate value normal.
    scalar_base_source[0] = 0.5f;
    signed_exponent_source[0] = -127;
    vector_base_source[0] = float2{0.5f, -0.5f};
    stream << scalar_base.copy_from(luisa::span{scalar_base_source})
           << signed_exponent.copy_from(luisa::span{signed_exponent_source})
           << vector_base.copy_from(luisa::span{vector_base_source})
           << shader(scalar_base, signed_exponent, unsigned_exponent,
                     vector_base, vector_exponent,
                     scalar_output, vector_output)
                  .dispatch(1u)
           << scalar_output.copy_to(luisa::span{scalar_result})
           << vector_output.copy_to(luisa::span{vector_result})
           << synchronize();
    auto finite_power = std::ldexp(1.0f, 127);
    expect(scalar_result[0] == finite_power) << "scalar negative power: " << scalar_result[0];
    expect(vector_result[0].x == finite_power) << "positive vector power: " << vector_result[0].x;
    expect(vector_result[0].y == -finite_power) << "negative vector power: " << vector_result[0].y;
}

void test_matrix_operations(Device &device) {
    auto stream = device.create_stream();
    auto matrix_input = device.create_buffer<float2x2>(1u);
    auto vector_input = device.create_buffer<float2>(1u);
    auto vector_output = device.create_buffer<float2>(2u);
    auto scalar_output = device.create_buffer<float>(1u);

    Kernel1D kernel = [](BufferFloat2x2 matrix_buffer,
                         BufferFloat2 vector_buffer,
                         BufferFloat2 vector_out,
                         BufferFloat scalar_out) noexcept {
        auto matrix = matrix_buffer.read(0u);
        auto vector = vector_buffer.read(0u);
        auto builder = luisa::compute::detail::FunctionBuilder::current();
        auto vector_times_matrix = def<float2>(builder->binary(
            Type::of<float2>(), BinaryOp::MUL,
            vector.expression(), matrix.expression()));
        vector_out.write(0u, matrix * vector);
        vector_out.write(1u, vector_times_matrix);
        scalar_out.write(0u, determinant(matrix));
    };

    std::array matrix_source{
        make_float2x2(1.0f, 2.0f, 3.0f, 4.0f)};
    std::array vector_source{float2{5.0f, 6.0f}};
    std::array<float2, 2u> vector_result{};
    std::array<float, 1u> scalar_result{};
    auto shader = device.compile(kernel, ShaderOption{.enable_cache = false, .enable_fast_math = false});
    stream << matrix_input.copy_from(luisa::span{matrix_source})
           << vector_input.copy_from(luisa::span{vector_source})
           << shader(matrix_input, vector_input,
                     vector_output, scalar_output)
                  .dispatch(1u)
           << vector_output.copy_to(luisa::span{vector_result})
           << scalar_output.copy_to(luisa::span{scalar_result})
           << synchronize();

    expect(approx(vector_result[0].x, 23.0f));
    expect(approx(vector_result[0].y, 34.0f));
    expect(approx(vector_result[1].x, 17.0f));
    expect(approx(vector_result[1].y, 39.0f));
    expect(approx(scalar_result[0], -2.0f));
}

void test_fast_math_subnormal_and_extreme_division(Device &device) {
    auto stream = device.create_stream();
    constexpr size_t count = 6u;
    auto a_buf = device.create_buffer<float>(count);
    auto b_buf = device.create_buffer<float>(count);
    auto out_buf = device.create_buffer<float4>(count);

    Kernel1D kernel = [](BufferFloat a_in,
                         BufferFloat b_in,
                         BufferFloat4 out) noexcept {
        auto idx = dispatch_x();
        auto a = a_in.read(idx);
        auto b = b_in.read(idx);
        auto raw_div = a / b;
        auto guarded_div = select(0.0f, a / b, b != 0.0f);
        auto residual = (1.0f - guarded_div) * 0.0f;
        auto safe_const_div = a / 3.0f;
        out.write(idx, make_float4(raw_div, guarded_div, residual, safe_const_div));
    };

    std::array<float, count> a_src{
        5.92345256e-39f,
        1.11422944e-38f,
        1.40129846e-45f,
        0.0f,
        1.0f,
        3.0e38f,
    };
    std::array<float, count> b_src{
        5.92345256e-39f,
        1.11422944e-38f,
        1.40129846e-45f,
        5.92345256e-39f,
        5.92345256e-39f,
        3.0e38f,
    };
    std::array<float4, count> result{};
    auto shader = device.compile(
        kernel, ShaderOption{.enable_cache = false, .enable_fast_math = true});
    stream << a_buf.copy_from(luisa::span{a_src})
           << b_buf.copy_from(luisa::span{b_src})
           << shader(a_buf, b_buf, out_buf).dispatch(count)
           << out_buf.copy_to(luisa::span{result})
           << synchronize();

    const bool is_hip = device.backend_name() == "hip";
    const bool preserves_denorm =
        is_hip || device.backend_name() == "vk" || device.backend_name() == "dx";

    for (size_t i = 0u; i < count; ++i) {
        const auto raw = result[i].x;
        const auto guarded = result[i].y;
        const auto residual = result[i].z;
        const auto const_div = result[i].w;

        expect(std::isfinite(guarded)) << "guarded_div nonfinite at " << i << ": " << guarded;
        expect(std::isfinite(residual)) << "residual nonfinite at " << i << ": " << residual;
        expect(std::isfinite(const_div)) << "const_div nonfinite at " << i << ": " << const_div;
        if (preserves_denorm || i == 5u) {
            expect(std::isfinite(raw)) << "raw_div nonfinite at " << i << ": " << raw;
        }
    }

    // Exercise safe constant division on normal input using a separate buffer read.
    std::array<float, count> c_a{1.5f, 3.0f, -6.0f, 0.0f, 9.0f, 12.0f};
    std::array<float, count> c_b{1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    std::array<float4, count> c_res{};
    stream << a_buf.copy_from(luisa::span{c_a})
           << b_buf.copy_from(luisa::span{c_b})
           << shader(a_buf, b_buf, out_buf).dispatch(count)
           << out_buf.copy_to(luisa::span{c_res})
           << synchronize();
    expect(approx(c_res[0].w, 0.5f));
    expect(approx(c_res[1].w, 1.0f));
    expect(approx(c_res[2].w, -2.0f));

    if (is_hip) {
        for (size_t i : {size_t{0u}, size_t{1u}, size_t{2u}, size_t{5u}}) {
            expect(approx(result[i].x, 1.0f, 1e-4f)) << "hip raw_div at " << i << ": " << result[i].x;
            expect(approx(result[i].y, 1.0f, 1e-4f)) << "hip guarded_div at " << i << ": " << result[i].y;
            expect(approx(result[i].z, 0.0f, 1e-5f)) << "hip residual at " << i << ": " << result[i].z;
        }
        expect(approx(result[3].x, 0.0f)) << "hip 0/subnormal raw: " << result[3].x;
        expect(approx(result[3].y, 0.0f)) << "hip 0/subnormal guarded: " << result[3].y;
        expect(approx(result[3].z, 0.0f)) << "hip 0/subnormal residual: " << result[3].z;

        const double expected_rcp = 1.0 / static_cast<double>(b_src[4]);
        const double rel_err = std::abs(static_cast<double>(result[4].x) - expected_rcp) / expected_rcp;
        expect(rel_err < 1e-4) << "hip 1/subnormal rel_err=" << rel_err << " got=" << result[4].x;
    }
}

}// namespace

int main(int argc, char *argv[]) {
    auto dc = luisa::test::create_device_from_ut(argc, argv);
    if (!dc) { return 0; }
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char **>(argv));
    test_scalar_vector_broadcast(dc->device);
    test_float_remainder(dc->device);
    test_integer_power(dc->device);
    test_matrix_operations(dc->device);
    test_fast_math_subnormal_and_extreme_division(dc->device);
}
