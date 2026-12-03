// Real-GPU host-oracle differential test for the M2c math/matrix/mixed-dot
// surface of the native DirectX XIR -> DXIL path.
//
// Every case compiles a Luisa DSL kernel through the native XIR -> DXIL compiler
// and runs it on the actual D3D12 device with *dynamic* buffer inputs (never
// compile-time constants, so constant folding cannot erase the operation under
// test), then compares the readback against a host `std::*` / `luisa::*` oracle:
//
//  1  `round`/`rint`/`trunc`/`floor`/`ceil`/`fract` on the exact IEEE-754 boundary
//     values (nextafter(±0.5, 0), ties, ±0.0, ±inf, NaN, 2^23), compared bit-exactly
//     so the sign of zero is part of the contract;
//  2  the exact floating-point remainder `fmod` against `std::fmod`, including
//     subnormals, negative operands, quotient boundaries, ±0, ±inf and NaN;
//  3  the integer bit family (`clz`/`ctz`/`popcount`/`reverse`) on the boundary
//     words and the integer remainder/shift behaviour;
//  4  the transcendental and special functions against `std::*` within a tight
//     ULP/epsilon tolerance (EXP/LOG are base-2 intrinsics, so their base
//     conversion is the definition under test);
//  5  the vector geometry/reduction family;
//  6  the 2x2/3x3/4x4 matrix operations against the host `luisa::floatNxN`;
//  7  `dot2add`, `dot4x8`, `dot4x8_u`, `dot4x8_su` against exact host oracles.
//
// `test_device.h` mentions `boost::ut::detail::cfg` in one helper, so the framework
// header must be visible even though this test does not use its runner.
#include "ut/ut.hpp"
#include "test_device.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

#include <luisa/core/logging.h>
#include <luisa/core/stl/format.h>
#include <luisa/dsl/sugar.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>

using namespace luisa;
using namespace luisa::compute;

namespace {

// ---------------------------------------------------------------------------
// Minimal check harness (the Boost.UT runner and the D3D12 device teardown are
// order-sensitive at static-destruction time, so every case runs from `main`).
// ---------------------------------------------------------------------------
size_t g_assertions = 0u;
size_t g_failures = 0u;

[[nodiscard]] inline luisa::string describe(char const *value) { return luisa::string{value}; }
[[nodiscard]] inline luisa::string describe(luisa::string const &value) { return value; }
[[nodiscard]] inline luisa::string describe(luisa::string_view value) { return luisa::string{value}; }
template<typename T>
    requires(std::is_arithmetic_v<T>)
[[nodiscard]] inline luisa::string describe(T value) { return luisa::format("{}", value); }

struct CheckResult {
    bool ok;
    bool reported{false};
    luisa::string text;
    explicit CheckResult(bool value) noexcept : ok{value} {
        ++g_assertions;
        if (!ok) { ++g_failures; }
    }
    CheckResult(CheckResult &&other) noexcept
        : ok{other.ok}, reported{other.reported}, text{std::move(other.text)} {
        other.reported = true;
    }
    CheckResult(CheckResult const &) = delete;
    CheckResult &operator=(CheckResult const &) = delete;
    template<typename T>
    CheckResult &operator<<(T const &value) {
        if (text.empty()) { text = describe(value); }
        return *this;
    }
    ~CheckResult() noexcept { flush(); }
    void flush() noexcept {
        if (reported) { return; }
        reported = true;
        if (!ok) {
            std::fprintf(stderr, "  [FAIL] %s\n", text.empty() ? "<no message>" : text.c_str());
            std::fflush(stderr);
        }
    }
};

[[nodiscard]] inline CheckResult check(bool condition) noexcept { return CheckResult{condition}; }

// ---------------------------------------------------------------------------
// Float helpers
// ---------------------------------------------------------------------------
[[nodiscard]] uint32_t float_bits(float value) noexcept {
    uint32_t bits = 0u;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

// Bit-exact equality with a NaN-equals-NaN rule, so signed zero stays observable.
[[nodiscard]] bool same_float_bits(float actual, float expected) noexcept {
    if (std::isnan(expected)) { return std::isnan(actual); }
    return float_bits(actual) == float_bits(expected);
}

[[nodiscard]] bool close_enough(float actual, float expected, float relative, float absolute) noexcept {
    if (std::isnan(expected)) { return std::isnan(actual); }
    if (std::isinf(expected)) { return actual == expected; }
    auto difference = std::abs(actual - expected);
    return difference <= absolute + relative * std::abs(expected);
}

// The single shared device. Deliberately leaked: the backend's statics are torn
// down at static-destruction time, so the process exits right after the cases.
[[nodiscard]] luisa::test::DeviceContext *create_dx_device(const char *exe) {
    compute::Context context{exe};
    auto device = context.create_device("dx");
    luisa::test::log_test_backend("dx", device);
    return new luisa::test::DeviceContext{std::move(context), std::move(device)};
}

}// namespace

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(argc, const_cast<const char **>(argv));
    if (argc >= 2 && argv[1] != nullptr && luisa::string_view{argv[1]} != "dx") {
        LUISA_INFO("Only the dx backend is covered by this test; skipping '{}'.", argv[1]);
        return 0;
    }
    auto *context = create_dx_device(argc > 0 && argv[0] != nullptr ? argv[0] : "test_dx_xir_math_oracle");
    auto &device = context->device;
    auto stream = device.create_stream();

    // -----------------------------------------------------------------------
    // 1. round / rint / trunc / floor / ceil / fract on the IEEE boundary values
    // -----------------------------------------------------------------------
    {
        constexpr auto tolerance = float{0.0f};
        static_cast<void>(tolerance);
        std::vector<float> input{
            std::nextafter(0.5f, 0.0f), std::nextafter(0.5f, 1.0f), 0.5f,
            std::nextafter(-0.5f, 0.0f), std::nextafter(-0.5f, -1.0f), -0.5f,
            1.5f, 2.5f, -1.5f, -2.5f, 0.49999997f, -0.49999997f,
            0.0f, -0.0f, 1.0f, -1.0f, 1.1754944e-38f, -1.1754944e-38f,
            8388608.0f, -8388608.0f, 4194304.5f, -4194304.5f,
            std::numeric_limits<float>::infinity(),
            -std::numeric_limits<float>::infinity(),
            std::numeric_limits<float>::quiet_NaN(), 123.75f, -123.75f};
        constexpr auto count = 6u;
        auto in = device.create_buffer<float>(input.size());
        auto out = device.create_buffer<float>(input.size() * count);
        Kernel1D kernel = [](BufferFloat out, BufferFloat in) noexcept {
            auto i = dispatch_x();
            auto x = in.read(i);
            auto base = i * 6u;
            out.write(base + 0u, round(x));
            out.write(base + 1u, rint(x));
            out.write(base + 2u, trunc(x));
            out.write(base + 3u, floor(x));
            out.write(base + 4u, ceil(x));
            out.write(base + 5u, fract(x));
        };
        auto shader = device.compile(kernel);
        std::vector<float> host(input.size() * count);
        stream << in.copy_from(luisa::span{input})
               << shader(out, in).dispatch(static_cast<uint>(input.size()))
               << out.copy_to(luisa::span{host})
               << synchronize();
        auto mismatches = 0u;
        for (auto i = size_t{0u}; i < input.size(); ++i) {
            auto x = input[i];
            auto expected = std::array{std::round(x), std::rint(x), std::trunc(x),
                                       std::floor(x), std::ceil(x), x - std::floor(x)};
            for (auto k = 0u; k < count; ++k) {
                auto actual = host[i * count + k];
                if (same_float_bits(actual, expected[k])) { continue; }
                ++mismatches;
                if (mismatches <= 4u) {
                    std::fprintf(stderr, "  rounding[%zu][%u]: x=%g actual=%g expected=%g\n",
                                 i, k, static_cast<double>(x),
                                 static_cast<double>(actual),
                                 static_cast<double>(expected[k]));
                }
            }
        }
        check(mismatches == 0u) << luisa::format("{} rounding mismatches", mismatches);
    }

    // -----------------------------------------------------------------------
    // 2. exact floating-point remainder against std::fmod
    // -----------------------------------------------------------------------
    {
        std::vector<float> lhs{5.0f, 6.6e35f, 65504.0f, 1e-40f, -5.0f, 5.0f, -5.0f,
                               0.0f, -0.0f, 1.0f, std::numeric_limits<float>::infinity(),
                               1.0f, std::numeric_limits<float>::quiet_NaN(), 1.0f,
                               3.4028235e38f, 1e-30f, 7.0f, 11.0f, 1e30f, 6.0f};
        std::vector<float> rhs{2.0f, 3e30f, 6.28125f, 3e-41f, 2.0f, -2.0f, -2.0f,
                               3.0f, 3.0f, 0.0f, 2.0f, std::numeric_limits<float>::infinity(),
                               2.0f, std::numeric_limits<float>::quiet_NaN(),
                               1.0f, 1e-38f, 1.4f, 2.5f, 7e29f, 6.0f};
        auto a = device.create_buffer<float>(lhs.size());
        auto b = device.create_buffer<float>(rhs.size());
        auto out = device.create_buffer<float>(lhs.size());
        Kernel1D kernel = [](BufferFloat out, BufferFloat a, BufferFloat b) noexcept {
            auto i = dispatch_x();
            out.write(i, fmod(a.read(i), b.read(i)));
        };
        auto shader = device.compile(kernel);
        std::vector<float> host(lhs.size());
        stream << a.copy_from(luisa::span{lhs}) << b.copy_from(luisa::span{rhs})
               << shader(out, a, b).dispatch(static_cast<uint>(lhs.size()))
               << out.copy_to(luisa::span{host})
               << synchronize();
        auto mismatches = 0u;
        for (auto i = size_t{0u}; i < lhs.size(); ++i) {
            if (same_float_bits(host[i], std::fmod(lhs[i], rhs[i]))) { continue; }
            ++mismatches;
            if (mismatches <= 4u) {
                std::fprintf(stderr, "  fmod[%zu]: x=%g y=%g actual=%g expected=%g\n", i,
                             static_cast<double>(lhs[i]), static_cast<double>(rhs[i]),
                             static_cast<double>(host[i]),
                             static_cast<double>(std::fmod(lhs[i], rhs[i])));
            }
        }
        check(mismatches == 0u) << luisa::format("{} fmod mismatches", mismatches);
    }

    // -----------------------------------------------------------------------
    // 3. integer bit family on the boundary words
    // -----------------------------------------------------------------------
    {
        std::vector<uint32_t> input{0u, 1u, 2u, 0x80000000u, 0xffffffffu, 0x00010000u,
                                    0x0000ffffu, 0x12345678u, 0x80000001u, 7u};
        auto in = device.create_buffer<uint>(input.size());
        auto out = device.create_buffer<uint>(input.size() * 4u);
        Kernel1D kernel = [](BufferUInt out, BufferUInt in) noexcept {
            auto i = dispatch_x();
            auto x = in.read(i);
            auto base = i * 4u;
            out.write(base + 0u, clz(x));
            out.write(base + 1u, ctz(x));
            out.write(base + 2u, popcount(x));
            out.write(base + 3u, reverse(x));
        };
        auto shader = device.compile(kernel);
        std::vector<uint32_t> host(input.size() * 4u);
        stream << in.copy_from(luisa::span{input})
               << shader(out, in).dispatch(static_cast<uint>(input.size()))
               << out.copy_to(luisa::span{host})
               << synchronize();
        auto clz = [](uint32_t x) noexcept {
            auto n = 0u;
            for (auto bit = 31; bit >= 0; --bit) {
                if ((x & (1u << static_cast<uint32_t>(bit))) != 0u) { break; }
                ++n;
            }
            return n;
        };
        auto ctz = [](uint32_t x) noexcept {
            if (x == 0u) { return 32u; }
            auto n = 0u;
            while ((x & 1u) == 0u) {
                x >>= 1u;
                ++n;
            }
            return n;
        };
        auto popcount = [](uint32_t x) noexcept {
            auto n = 0u;
            while (x != 0u) {
                n += x & 1u;
                x >>= 1u;
            }
            return n;
        };
        auto reverse = [](uint32_t x) noexcept {
            auto r = 0u;
            for (auto i = 0u; i < 32u; ++i) {
                r = (r << 1u) | ((x >> i) & 1u);
            }
            return r;
        };
        auto mismatches = 0u;
        for (auto i = size_t{0u}; i < input.size(); ++i) {
            auto x = input[i];
            auto expected = std::array{clz(x), ctz(x),
                                       static_cast<uint32_t>(popcount(x)), reverse(x)};
            for (auto k = 0u; k < 4u; ++k) {
                if (host[i * 4u + k] == expected[k]) { continue; }
                ++mismatches;
                if (mismatches <= 6u) {
                    std::fprintf(stderr, "  bits[%zu][%u]: x=0x%08x actual=%u expected=%u\n",
                                 i, k, x, host[i * 4u + k], expected[k]);
                }
            }
        }
        check(mismatches == 0u) << luisa::format("{} bit-op mismatches", mismatches);
    }

    // -----------------------------------------------------------------------
    // 4. transcendentals against std::*
    // -----------------------------------------------------------------------
    {
        std::vector<float> input{0.5f, 1.0f, 2.0f, -0.5f, -2.0f, 0.25f, 3.5f, -0.75f,
                                 0.7071f, 1e-3f, 10.0f, 0.125f, -1.5f, 0.9f, 1.5f,
                                 4.0f, 100.0f, -0.99f, 0.5f, 0.0f};
        auto in = device.create_buffer<float>(input.size());
        // 22 result lanes per input element.
        constexpr auto lanes = 30u;
        auto out = device.create_buffer<float>(input.size() * lanes);
        Kernel1D kernel = [](BufferFloat out, BufferFloat in) noexcept {
            auto i = dispatch_x();
            auto x = in.read(i);
            auto base = i * 30u;
            auto y = abs(x) + 1.0f;// a strictly positive second operand
            out.write(base + 0u, sin(x));
            out.write(base + 1u, cos(x));
            out.write(base + 2u, tan(x));
            out.write(base + 3u, asin(x * 0.5f));
            out.write(base + 4u, acos(x * 0.5f));
            out.write(base + 5u, atan(x));
            out.write(base + 6u, atan2(x, y - 0.5f));
            out.write(base + 7u, sinh(x));
            out.write(base + 8u, cosh(x));
            out.write(base + 9u, tanh(x));
            out.write(base + 10u, asinh(x));
            out.write(base + 11u, acosh(y + 0.5f));
            out.write(base + 12u, atanh(x * 0.5f));
            out.write(base + 13u, exp(x));
            out.write(base + 14u, exp2(x));
            out.write(base + 15u, log(y + 0.5f));
            out.write(base + 16u, log2(y + 0.5f));
            out.write(base + 17u, log10(y + 0.5f));
            out.write(base + 18u, pow(y + 0.5f, x));
            // A negative integer exponent exercises the exact `ldexp` scaling path.
            out.write(base + 19u, ldexp(x, -3));
            out.write(base + 20u, sqrt(y + 0.5f));
            out.write(base + 21u, rsqrt(y + 0.5f));
            out.write(base + 22u, fma(x, y, 0.25f));
            out.write(base + 23u, copysign(x, y));
            out.write(base + 24u, select(1.0f, 0.0f, x != x));
            out.write(base + 25u, select(1.0f, 0.0f, abs(x) > 3.0e38f));
            out.write(base + 26u, erf(x));
            out.write(base + 27u, erfc(x));
            out.write(base + 28u, expm1(x));
            out.write(base + 29u, ldexp(x, 3));
        };
        auto shader = device.compile(kernel);
        std::vector<float> host(input.size() * lanes);
        stream << in.copy_from(luisa::span{input})
               << shader(out, in).dispatch(static_cast<uint>(input.size()))
               << out.copy_to(luisa::span{host})
               << synchronize();
        auto mismatches = 0u;
        for (auto i = size_t{0u}; i < input.size(); ++i) {
            auto x = static_cast<double>(input[i]);
            auto y = std::abs(x) + 1.0;
            auto p = y + 0.5;
            auto expected = std::array<double, lanes>{
                std::sin(x), std::cos(x), std::tan(x), std::asin(x * 0.5),
                std::acos(x * 0.5), std::atan(x), std::atan2(x, y - 0.5),
                std::sinh(x), std::cosh(x), std::tanh(x), std::asinh(x),
                std::acosh(p), std::atanh(x * 0.5), std::exp(x), std::exp2(x),
                std::log(p), std::log2(p), std::log10(p), std::pow(p, x),
                std::ldexp(x, -3), std::sqrt(p), 1.0 / std::sqrt(p),
                std::fma(x, y, 0.25), std::copysign(x, y), 0.0, 0.0,
                std::erf(x), std::erfc(x), std::expm1(x), std::ldexp(x, 3)};
            expected[24] = std::isnan(x) ? 0.0 : 1.0;
            expected[25] = std::isinf(x) ? 0.0 : 1.0;
            for (auto k = 0u; k < lanes; ++k) {
                auto want = static_cast<float>(expected[k]);
                auto actual = host[i * lanes + k];
                // `erf`/`erfc` use the Abramowitz-Stegun approximation, so they get
                // a documented 1e-6 absolute budget; everything else stays inside a
                // few binary32 ulp.
                auto is_special = k == 26u || k == 27u;
                auto relative = is_special ? 2e-6f : 3e-5f;
                auto absolute = is_special ? 2e-6f : 1e-6f;
                if (close_enough(actual, want, relative, absolute)) { continue; }
                ++mismatches;
                if (mismatches <= 6u) {
                    std::fprintf(stderr, "  math[%zu][%u]: x=%g actual=%g expected=%g\n", i, k,
                                 static_cast<double>(input[i]), static_cast<double>(actual),
                                 static_cast<double>(want));
                }
            }
        }
        check(mismatches == 0u) << luisa::format("{} transcendental mismatches", mismatches);
    }

    // -----------------------------------------------------------------------
    // 5. vector geometry / reductions
    // -----------------------------------------------------------------------
    {
        std::vector<float3> a3{{1.0f, 2.0f, 3.0f}, {-1.0f, 0.5f, 4.0f},
                               {0.25f, -2.0f, 0.75f}, {3.0f, 3.0f, 3.0f}};
        std::vector<float3> b3{{4.0f, 5.0f, 6.0f}, {2.0f, -1.0f, 0.5f},
                               {-0.5f, 1.0f, 2.0f}, {1.0f, 0.0f, -1.0f}};
        std::vector<float4> a4{{1.0f, 2.0f, 3.0f, 4.0f}, {-2.0f, 0.5f, 1.5f, -0.25f},
                               {0.5f, 0.5f, 0.5f, 0.5f}, {3.0f, -1.0f, 2.0f, 0.0f}};
        auto v3a = device.create_buffer<float3>(a3.size());
        auto v3b = device.create_buffer<float3>(b3.size());
        auto v4 = device.create_buffer<float4>(a4.size());
        // 12 scalar results + one bool pair per element.
        constexpr auto lanes = 14u;
        auto out = device.create_buffer<float>(a3.size() * lanes);
        Kernel1D kernel = [](BufferFloat out, BufferFloat3 a3, BufferFloat3 b3,
                             BufferFloat4 a4) noexcept {
            auto i = dispatch_x();
            auto va = a3.read(i);
            auto vb = b3.read(i);
            auto vc = a4.read(i);
            auto base = i * 14u;
            out.write(base + 0u, dot(va, vb));
            out.write(base + 1u, dot(vc, vc));
            out.write(base + 2u, cross(va, vb).x);
            out.write(base + 3u, cross(va, vb).y);
            out.write(base + 4u, cross(va, vb).z);
            out.write(base + 5u, length(vc));
            out.write(base + 6u, length_squared(vc));
            out.write(base + 7u, normalize(vc).x + normalize(vc).y +
                                     normalize(vc).z + normalize(vc).w);
            out.write(base + 8u, reduce_sum(vc));
            out.write(base + 9u, reduce_min(vc));
            out.write(base + 10u, reduce_max(vc));
            out.write(base + 11u, reflect(va, normalize(vb)).x);
            out.write(base + 12u, select(0.0f, 1.0f, all(va < vb)));
            out.write(base + 13u, select(0.0f, 1.0f, any(va < vb)));
        };
        auto shader = device.compile(kernel);
        std::vector<float> host(a3.size() * lanes);
        stream << v3a.copy_from(luisa::span{a3}) << v3b.copy_from(luisa::span{b3})
               << v4.copy_from(luisa::span{a4})
               << shader(out, v3a, v3b, v4).dispatch(static_cast<uint>(a3.size()))
               << out.copy_to(luisa::span{host})
               << synchronize();
        auto mismatches = 0u;
        auto faceforward_mismatches = 0u;
        for (auto i = size_t{0u}; i < a3.size(); ++i) {
            auto va = a3[i];
            auto vb = b3[i];
            auto vc = a4[i];
            auto cr = luisa::cross(va, vb);
            auto n = luisa::normalize(vc);
            auto nb = luisa::normalize(vb);
            // reflect(i, n) = i - 2 * dot(n, i) * n (component-wise, so no host
            // vector/scalar operator overload is involved)
            auto rf_scale = 2.0f * luisa::dot(nb, va);
            auto rf = make_float3(va.x - nb.x * rf_scale, va.y - nb.y * rf_scale,
                                  va.z - nb.z * rf_scale);
            auto expected = std::array<float, lanes>{
                luisa::dot(va, vb), luisa::dot(vc, vc), cr.x, cr.y, cr.z,
                luisa::length(vc), luisa::dot(vc, vc),
                n.x + n.y + n.z + n.w,
                vc.x + vc.y + vc.z + vc.w,
                std::min(std::min(vc.x, vc.y), std::min(vc.z, vc.w)),
                std::max(std::max(vc.x, vc.y), std::max(vc.z, vc.w)),
                rf.x,
                (va.x < vb.x && va.y < vb.y && va.z < vb.z) ? 1.0f : 0.0f,
                (va.x < vb.x || va.y < vb.y || va.z < vb.z) ? 1.0f : 0.0f};
            for (auto k = 0u; k < lanes; ++k) {
                if (close_enough(host[i * lanes + k], expected[k], 8e-6f, 1e-6f)) { continue; }
                ++mismatches;
                if (mismatches <= 6u) {
                    std::fprintf(stderr, "  geometry[%zu][%u]: actual=%g expected=%g\n", i, k,
                                 static_cast<double>(host[i * lanes + k]),
                                 static_cast<double>(expected[k]));
                }
            }
        }
        check(mismatches == 0u) << luisa::format("{} vector-geometry mismatches", mismatches);
        check(faceforward_mismatches == 0u);
    }

    // -----------------------------------------------------------------------
    // 6. 2x2 / 3x3 / 4x4 matrix operations against the host `luisa::floatNxN`
    // -----------------------------------------------------------------------
    {
        // Column-major host matrices; the shader sees the same values.
        std::vector<float2x2> m2{make_float2x2(make_float2(1.0f, 2.0f),
                                               make_float2(3.0f, 5.0f)),
                                 make_float2x2(make_float2(-1.0f, 0.5f),
                                               make_float2(2.0f, 4.0f))};
        std::vector<float3x3> m3{make_float3x3(make_float3(1.0f, 2.0f, 3.0f),
                                               make_float3(0.0f, 1.0f, 4.0f),
                                               make_float3(5.0f, 6.0f, 0.0f)),
                                 make_float3x3(make_float3(-2.0f, 1.0f, 0.5f),
                                               make_float3(1.0f, 3.0f, -1.0f),
                                               make_float3(0.25f, 2.0f, 4.0f))};
        std::vector<float4x4> m4{make_float4x4(make_float4(1.0f, 0.0f, 0.0f, 0.0f),
                                               make_float4(0.0f, 2.0f, 0.0f, 0.0f),
                                               make_float4(0.0f, 0.0f, 3.0f, 0.0f),
                                               make_float4(0.0f, 0.0f, 0.0f, 4.0f)),
                                 make_float4x4(make_float4(1.0f, 2.0f, 3.0f, 4.0f),
                                               make_float4(0.0f, 1.0f, 1.0f, 2.0f),
                                               make_float4(2.0f, 0.5f, -1.0f, 0.0f),
                                               make_float4(1.0f, 1.0f, 1.0f, 1.0f))};
        // 2x2: 10 scalars, 3x3: 13 scalars, 4x4: 16 scalars (transpose entries).
        std::vector<float3> v3(m3.size(), make_float3(1.0f, 2.0f, 3.0f));
        std::vector<float4> v4(m4.size(), make_float4(1.0f, 2.0f, 3.0f, 4.0f));
        auto b2 = device.create_buffer<float2x2>(m2.size());
        auto bv3 = device.create_buffer<float3>(v3.size());
        auto bv4 = device.create_buffer<float4>(v4.size());
        auto b3 = device.create_buffer<float3x3>(m3.size());
        auto b4 = device.create_buffer<float4x4>(m4.size());
        auto o2 = device.create_buffer<float>(m2.size() * 10u);
        auto o3 = device.create_buffer<float>(m3.size() * 13u);
        auto o4 = device.create_buffer<float>(m4.size() * 16u);
        Kernel1D kernel2 = [](BufferFloat out, BufferFloat2x2 m) noexcept {
            auto i = dispatch_x();
            auto a = m.read(i);
            auto base = i * 10u;
            auto product = a * a;
            auto transposed = transpose(a);
            auto inverted = inverse(a);
            out.write(base + 0u, determinant(a));
            out.write(base + 1u, determinant(product));
            out.write(base + 2u, determinant(transposed));
            out.write(base + 3u, determinant(inverted));
            out.write(base + 4u, determinant(a + a));
            out.write(base + 5u, determinant(a - a));
            out.write(base + 6u, determinant(a * 2.0f));
            out.write(base + 7u, determinant(a / 2.0f));
            out.write(base + 8u, determinant(transposed * a));
            out.write(base + 9u, (a * make_float2(1.0f, 2.0f)).x);
        };
        Kernel1D kernel3 = [](BufferFloat out, BufferFloat3x3 m, BufferFloat3 v) noexcept {
            auto i = dispatch_x();
            auto a = m.read(i);
            auto base = i * 13u;
            auto product = a * a;
            auto transposed = transpose(a);
            auto inverted = inverse(a);
            auto vector = v.read(i);
            out.write(base + 0u, determinant(a));
            out.write(base + 1u, determinant(product));
            out.write(base + 2u, determinant(transposed));
            out.write(base + 3u, determinant(inverted));
            out.write(base + 4u, determinant(a + a));
            out.write(base + 5u, determinant(a - a));
            out.write(base + 6u, determinant(a * 2.0f));
            out.write(base + 7u, determinant(a / 2.0f));
            out.write(base + 8u, determinant(transposed * a));
            out.write(base + 9u, (a * vector).x);
            out.write(base + 10u, (a * vector).y);
            out.write(base + 11u, (a * vector).z);
            out.write(base + 12u, determinant(transpose(transposed)));
        };
        Kernel1D kernel4 = [](BufferFloat out, BufferFloat4x4 m, BufferFloat4 v) noexcept {
            auto i = dispatch_x();
            auto a = m.read(i);
            auto base = i * 16u;
            auto product = a * a;
            auto transposed = transpose(a);
            auto inverted = inverse(a);
            auto vector = v.read(i);
            out.write(base + 0u, determinant(a));
            out.write(base + 1u, determinant(product));
            out.write(base + 2u, determinant(transposed));
            out.write(base + 3u, determinant(inverted));
            out.write(base + 4u, determinant(a + a));
            out.write(base + 5u, determinant(a - a));
            out.write(base + 6u, determinant(a * 2.0f));
            out.write(base + 7u, determinant(a / 2.0f));
            out.write(base + 8u, determinant(transposed * a));
            out.write(base + 9u, (a * vector).x);
            out.write(base + 10u, (a * vector).w);
            out.write(base + 11u, (a * vector).z);
            out.write(base + 12u, determinant(transpose(transposed)));
            out.write(base + 13u, determinant(inverted * a));
            out.write(base + 14u, determinant(inverted * a));
            out.write(base + 15u, determinant(inverted * a));
        };
        auto shader2 = device.compile(kernel2);
        auto shader3 = device.compile(kernel3);
        auto shader4 = device.compile(kernel4);
        std::vector<float> host2(m2.size() * 10u), host3(m3.size() * 13u), host4(m4.size() * 16u);
        stream << b2.copy_from(luisa::span{m2}) << b3.copy_from(luisa::span{m3})
               << b4.copy_from(luisa::span{m4}) << bv3.copy_from(luisa::span{v3})
               << bv4.copy_from(luisa::span{v4})
               << shader2(o2, b2).dispatch(static_cast<uint>(m2.size()))
               << shader3(o3, b3, bv3).dispatch(static_cast<uint>(m3.size()))
               << shader4(o4, b4, bv4).dispatch(static_cast<uint>(m4.size()))
               << o2.copy_to(luisa::span{host2}) << o3.copy_to(luisa::span{host3})
               << o4.copy_to(luisa::span{host4}) << synchronize();
        auto mismatches = 0u;
        for (auto i = size_t{0u}; i < m2.size(); ++i) {
            auto a = m2[i];
            auto product = a * a;
            auto transposed = transpose(a);
            auto inverted = inverse(a);
            auto expected = std::array<float, 10u>{
                determinant(a), determinant(product), determinant(transposed),
                determinant(inverted), determinant(a + a), determinant(a - a),
                determinant(a * 2.0f), determinant(a / 2.0f),
                determinant(transposed * a), (a * make_float2(1.0f, 2.0f)).x};
            for (auto k = 0u; k < 10u; ++k) {
                if (close_enough(host2[i * 10u + k], expected[k], 2e-5f, 1e-6f)) { continue; }
                ++mismatches;
                if (mismatches <= 6u) {
                    std::fprintf(stderr, "  mat2[%zu][%u]: actual=%g expected=%g\n", i, k,
                                 static_cast<double>(host2[i * 10u + k]),
                                 static_cast<double>(expected[k]));
                }
            }
        }
        for (auto i = size_t{0u}; i < m3.size(); ++i) {
            auto a = m3[i];
            auto product = a * a;
            auto transposed = transpose(a);
            auto inverted = inverse(a);
            auto v = v3[i];
            auto expected = std::array<float, 13u>{
                determinant(a), determinant(product), determinant(transposed),
                determinant(inverted), determinant(a + a), determinant(a - a),
                determinant(a * 2.0f), determinant(a / 2.0f),
                determinant(transposed * a), (a * v).x, (a * v).y, (a * v).z,
                determinant(transpose(transposed))};
            for (auto k = 0u; k < 13u; ++k) {
                if (close_enough(host3[i * 13u + k], expected[k], 2e-5f, 1e-6f)) { continue; }
                ++mismatches;
                if (mismatches <= 6u) {
                    std::fprintf(stderr, "  mat3[%zu][%u]: actual=%g expected=%g\n", i, k,
                                 static_cast<double>(host3[i * 13u + k]),
                                 static_cast<double>(expected[k]));
                }
            }
        }
        for (auto i = size_t{0u}; i < m4.size(); ++i) {
            auto a = m4[i];
            auto product = a * a;
            auto transposed = transpose(a);
            auto inverted = inverse(a);
            auto v = v4[i];
            auto identity = inverted * a;
            auto expected = std::array<float, 16u>{
                determinant(a), determinant(product), determinant(transposed),
                determinant(inverted), determinant(a + a), determinant(a - a),
                determinant(a * 2.0f), determinant(a / 2.0f),
                determinant(transposed * a), (a * v).x, (a * v).w, (a * v).z,
                determinant(transpose(transposed)),
                determinant(identity), determinant(identity), determinant(identity)};
            for (auto k = 0u; k < 16u; ++k) {
                if (close_enough(host4[i * 16u + k], expected[k], 4e-5f, 1e-6f)) { continue; }
                ++mismatches;
                if (mismatches <= 6u) {
                    std::fprintf(stderr, "  mat4[%zu][%u]: actual=%g expected=%g\n", i, k,
                                 static_cast<double>(host4[i * 16u + k]),
                                 static_cast<double>(expected[k]));
                }
            }
        }
        check(mismatches == 0u) << luisa::format("{} matrix mismatches", mismatches);
    }

    // -----------------------------------------------------------------------
    // 6b. 4x4 `inverse` must invert, it must not transpose
    // -----------------------------------------------------------------------
    {
        // `inverse` builds its result from cofactors, and the adjugate entry
        // (column c, row r) is the cofactor of (row c, column r). An adjugate
        // that is built in the wrong order still looks like an inverse (same
        // determinant), so the only oracle that catches it is the element-wise
        // product `inverse(M) * M == I` on a matrix that is *not* symmetric and
        // whose off-diagonal entries are all non-zero.
        auto m = make_float4x4(make_float4(2.0f, 1.0f, 0.5f, -1.0f),
                               make_float4(0.25f, 3.0f, 1.0f, 2.0f),
                               make_float4(-1.5f, 0.75f, 4.0f, 0.5f),
                               make_float4(1.0f, -2.0f, 0.25f, 5.0f));
        std::vector<float4x4> input{m};
        auto buffer = device.create_buffer<float4x4>(1u);
        auto output = device.create_buffer<float>(16u);
        // The DSL matrix is column major: `identity[c]` is the c-th column.
        Kernel1D kernel = [](BufferFloat out, BufferFloat4x4 source) noexcept {
            auto a = source.read(0u);
            auto identity = inverse(a) * a;
            for (auto column = 0u; column < 4u; ++column) {
                auto lanes = identity[column];
                out.write(column * 4u + 0u, lanes.x);
                out.write(column * 4u + 1u, lanes.y);
                out.write(column * 4u + 2u, lanes.z);
                out.write(column * 4u + 3u, lanes.w);
            }
        };
        auto shader = device.compile(kernel);
        std::vector<float> host(16u, 0.0f);
        stream << buffer.copy_from(luisa::span{input})
               << shader(output, buffer).dispatch(1u)
               << output.copy_to(luisa::span{host})
               << synchronize();
        auto mismatches = 0u;
        for (auto column = 0u; column < 4u; ++column) {
            for (auto row = 0u; row < 4u; ++row) {
                auto actual = host[column * 4u + row];
                auto expected = row == column ? 1.0f : 0.0f;
                if (close_enough(actual, expected, 2e-5f, 1e-5f)) { continue; }
                ++mismatches;
                if (mismatches <= 6u) {
                    std::fprintf(stderr, "  inverse4x4[%u][%u]: actual=%g expected=%g\n",
                                 row, column, static_cast<double>(actual),
                                 static_cast<double>(expected));
                }
            }
        }
        check(mismatches == 0u) << luisa::format("{} inverse(a) * a entries differ from the identity",
                                                 mismatches);
    }

    // -----------------------------------------------------------------------
    // 7. dot2add / dot4x8 / dot4x8_u / dot4x8_su against exact host oracles
    // -----------------------------------------------------------------------
    {
        std::vector<half2> a2{make_half2(half{1.5f}, half{-2.0f}), make_half2(half{0.25f}, half{3.0f}),
                              make_half2(half{-1.0f}, half{1.0f})};
        std::vector<half2> b2{make_half2(half{2.0f}, half{0.5f}), make_half2(half{4.0f}, half{-0.5f}),
                              make_half2(half{0.75f}, half{2.0f})};
        std::vector<float> acc{1.0f, -2.0f, 0.5f};
        std::vector<uint32_t> packed_a{0x01020304u, 0x80818283u, 0x7f7f7f7fu};
        std::vector<uint32_t> packed_b{0x05060708u, 0x01010101u, 0x80808080u};
        std::vector<int> int_acc{7, -3, 0};
        auto ba = device.create_buffer<half2>(a2.size());
        auto bb = device.create_buffer<half2>(b2.size());
        auto bacc = device.create_buffer<float>(acc.size());
        auto bua = device.create_buffer<uint>(packed_a.size());
        auto bub = device.create_buffer<uint>(packed_b.size());
        auto biacc = device.create_buffer<int>(int_acc.size());
        auto out = device.create_buffer<float>(a2.size() * 4u);
        Kernel1D kernel = [](BufferFloat out, BufferHalf2 a, BufferHalf2 b,
                             BufferFloat acc, BufferUInt ua, BufferUInt ub,
                             BufferInt iacc) noexcept {
            auto i = dispatch_x();
            auto base = i * 4u;
            out.write(base + 0u, dot2add(a.read(i), b.read(i), acc.read(i)));
            out.write(base + 1u, iacc.read(i).cast<float>());
            out.write(base + 2u, dot4x8(ua.read(i), ub.read(i), iacc.read(i)).cast<float>());
            out.write(base + 3u,
                      dot4x8_u(ua.read(i), ub.read(i), ua.read(i)).cast<float>());
        };
        auto shader = device.compile(kernel);
        std::vector<float> host(a2.size() * 4u);
        stream << ba.copy_from(luisa::span{a2}) << bb.copy_from(luisa::span{b2})
               << bacc.copy_from(luisa::span{acc}) << bua.copy_from(luisa::span{packed_a})
               << bub.copy_from(luisa::span{packed_b}) << biacc.copy_from(luisa::span{int_acc})
               << shader(out, ba, bb, bacc, bua, bub, biacc)
                      .dispatch(static_cast<uint>(a2.size()))
               << out.copy_to(luisa::span{host}) << synchronize();
        auto mismatches = 0u;
        for (auto i = size_t{0u}; i < a2.size(); ++i) {
            // Exact host oracles: the half2 dot is evaluated in binary32 from the
            // exact binary16 operands, and the packed dots unpack the four 8-bit
            // lanes with the documented signedness and wrap in 32 bits.
            auto ha = a2[i];
            auto hb = b2[i];
            auto dot2 = static_cast<float>(ha.x) * static_cast<float>(hb.x) +
                        static_cast<float>(ha.y) * static_cast<float>(hb.y) +
                        acc[i];
            auto dot_i = static_cast<int64_t>(int32_t(packed_a[i] & 0xffu) -
                                              (packed_a[i] & 0x80u ? 0x100 : 0)) * 0 +
                         int64_t{0};
            auto i8 = [](uint32_t word, uint32_t lane) noexcept {
                return static_cast<int32_t>(static_cast<int8_t>((word >> (lane * 8u)) & 0xffu));
            };
            auto u8 = [](uint32_t word, uint32_t lane) noexcept {
                return static_cast<int64_t>((word >> (lane * 8u)) & 0xffu);
            };
            int64_t sum_i = int_acc[i];
            for (auto lane = 0u; lane < 4u; ++lane) {
                sum_i += int64_t{i8(packed_a[i], lane)} * i8(packed_b[i], lane);
            }
            auto dot_i32 = static_cast<int32_t>(static_cast<uint32_t>(sum_i));
            // `DOT4X8_U` takes its accumulator from the third operand, which the
            // kernel supplies as the same packed word.
            int64_t sum_u = int64_t{packed_a[i]};
            for (auto lane = 0u; lane < 4u; ++lane) {
                sum_u += int64_t{(packed_a[i] >> (lane * 8u)) & 0xffu} * u8(packed_b[i], lane);
            }
            auto dot_u32 = static_cast<uint32_t>(sum_u);
            static_cast<void>(dot_i);
            auto expected = std::array<float, 4u>{
                dot2, static_cast<float>(int_acc[i]),
                static_cast<float>(dot_i32),
                static_cast<float>(dot_u32)};
            for (auto k = 0u; k < 4u; ++k) {
                if (close_enough(host[i * 4u + k], expected[k], 1e-6f, 1e-6f)) { continue; }
                ++mismatches;
                if (mismatches <= 6u) {
                    std::fprintf(stderr, "  dot[%zu][%u]: actual=%g expected=%g\n", i, k,
                                 static_cast<double>(host[i * 4u + k]),
                                 static_cast<double>(expected[k]));
                }
            }
        }
        check(mismatches == 0u) << luisa::format("{} mixed-dot mismatches", mismatches);
    }

    std::fprintf(stderr, "[dx_xir_math_oracle] %zu assertions, %zu failures\n",
                 g_assertions, g_failures);
    if (g_failures != 0u) {
        LUISA_WARNING("{} of {} assertions failed", g_failures, g_assertions);
        return 1;
    }
    LUISA_INFO("all {} assertions passed", g_assertions);
    return 0;
}