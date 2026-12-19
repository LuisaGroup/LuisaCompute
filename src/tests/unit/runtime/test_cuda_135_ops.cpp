// CUDA 13.5 CUDA-only device operation runtime test.
//
// Covers the real CUDA AST/NVRTC lowering of:
//   - sin_2pi / cos_2pi (float and float4)
//   - sincos_2pi (float -> float2)
//   - prefetch_l2 (inline PTX prefetch.global.L2)
//   - warp_is_first_active_lane (elect.sync on sm_90+, __ffs(activemask)-1 below)
//
// Run with: test_cuda_135_ops cuda
#include "ut/ut.hpp"
#include "test_device.h"
#include <cmath>
#include <cstring>
#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>
#include <luisa/runtime/buffer.h>
#include <luisa/dsl/sugar.h>
using namespace luisa;
using namespace luisa::compute;
using namespace boost::ut;
using namespace boost::ut::literals;

namespace {

constexpr auto kPi = 3.14159265358979323846;

[[nodiscard]] float expected_sin_2pi(float x) noexcept {
    return static_cast<float>(std::sin(2.0 * kPi * static_cast<double>(x)));
}

[[nodiscard]] float expected_cos_2pi(float x) noexcept {
    return static_cast<float>(std::cos(2.0 * kPi * static_cast<double>(x)));
}

void test_cyclic_trig(Device &device) {
    constexpr auto N = 1024u;
    luisa::vector<float> host_in(N);
    constexpr float specials[] = {
        0.0f, 0.25f, 0.5f, -0.25f, -0.5f, 0.125f, 0.375f, -0.125f,
        0.3f, -0.3f, 100.25f, -37.125f, 1000.375f, -0.75f, 1.25f, -100.5f,
        0.0001f, 123.456f, -987.654f, 0.9999f, -0.0001f, 3.5f, -2.75f, 42.0f};
    for (auto i = 0u; i < N; ++i) {
        host_in[i] = specials[i % (sizeof(specials) / sizeof(specials[0]))];
    }

    Buffer<float> in = device.create_buffer<float>(N);
    Buffer<float> out_sin = device.create_buffer<float>(N);
    Buffer<float> out_cos = device.create_buffer<float>(N);
    Buffer<float2> out_sincos = device.create_buffer<float2>(N);
    Buffer<float4> out_sin4 = device.create_buffer<float4>(N);
    Buffer<float4> out_cos4 = device.create_buffer<float4>(N);

    Kernel1D kernel = [](BufferFloat in,
                         BufferFloat out_sin,
                         BufferFloat out_cos,
                         BufferFloat2 out_sincos,
                         BufferFloat4 out_sin4,
                         BufferFloat4 out_cos4) noexcept {
        set_block_size(256u, 1u, 1u);
        auto idx = dispatch_id().x;
        auto x = in.read(idx);
        auto s = sin_2pi(x);
        auto c = cos_2pi(x);
        auto sc = sincos_2pi(x);
        auto v = make_float4(x, x * 0.5f, x - 0.25f, -x);
        auto sv = sin_2pi(v);
        auto cv = cos_2pi(v);
        out_sin.write(idx, s);
        out_cos.write(idx, c);
        out_sincos.write(idx, sc);
        out_sin4.write(idx, sv);
        out_cos4.write(idx, cv);
    };

    auto stream = device.create_stream();
    stream << in.copy_from(luisa::span{host_in});
    for (auto fast_math : {false, true}) {
        auto shader = device.compile(
            kernel, ShaderOption{.enable_cache = false,
                                 .enable_fast_math = fast_math});
        expect(bool(shader)) << "CUDA 13.5 cyclic trig shader must compile";
        stream << shader(in, out_sin, out_cos, out_sincos, out_sin4, out_cos4)
                      .dispatch(N)
               << synchronize();
        // dispatch(N) launches ceil(N/256) blocks = N threads; wait, 1024/256=4
        // blocks * 256 = 1024 threads.
        // Verify accuracy against the double-precision reference.
        luisa::vector<float> h_sin(N), h_cos(N);
        luisa::vector<float2> h_sincos(N);
        luisa::vector<float4> h_sin4(N), h_cos4(N);
        stream << out_sin.copy_to(luisa::span{h_sin})
               << out_cos.copy_to(luisa::span{h_cos})
               << out_sincos.copy_to(luisa::span{h_sincos})
               << out_sin4.copy_to(luisa::span{h_sin4})
               << out_cos4.copy_to(luisa::span{h_cos4})
               << synchronize();
        // __sin2pif/__cos2pif are fast device approximations (MUFU.* with
        // cycle-based range reduction): allow a small ulp-scale tolerance but
        // reject range-reduction failures on large inputs.
        constexpr auto tolerance = 2e-4f;
        auto max_error = 0.0f;
        auto mismatches = 0u;
        auto check = [&](float got, float expected, const char *what, uint32_t idx) noexcept {
            auto error = std::abs(got - expected);
            max_error = std::max(max_error, error);
            if (error > tolerance) {
                if (mismatches < 8u) {
                    LUISA_WARNING("{} mismatch [fast_math={}, idx={}]: got {}, "
                                  "expected {}, error {}",
                                  what, fast_math ? 1 : 0, idx, got, expected,
                                  error);
                }
                ++mismatches;
            }
        };
        for (auto i = 0u; i < N; ++i) {
            auto x = host_in[i];
            check(h_sin[i], expected_sin_2pi(x), "sin_2pi", i);
            check(h_cos[i], expected_cos_2pi(x), "cos_2pi", i);
            check(h_sincos[i].x, expected_sin_2pi(x), "sincos_2pi.sin", i);
            check(h_sincos[i].y, expected_cos_2pi(x), "sincos_2pi.cos", i);
            auto ex = x;
            auto ey = x * 0.5f;
            auto ez = x - 0.25f;
            auto ew = -x;
            check(h_sin4[i].x, expected_sin_2pi(ex), "sin_2pi(float4)", i);
            check(h_sin4[i].y, expected_sin_2pi(ey), "sin_2pi(float4)", i);
            check(h_sin4[i].z, expected_sin_2pi(ez), "sin_2pi(float4)", i);
            check(h_sin4[i].w, expected_sin_2pi(ew), "sin_2pi(float4)", i);
            check(h_cos4[i].x, expected_cos_2pi(ex), "cos_2pi(float4)", i);
            check(h_cos4[i].y, expected_cos_2pi(ey), "cos_2pi(float4)", i);
            check(h_cos4[i].z, expected_cos_2pi(ez), "cos_2pi(float4)", i);
            check(h_cos4[i].w, expected_cos_2pi(ew), "cos_2pi(float4)", i);
        }
        expect(mismatches == 0u)
            << "CUDA 13.5 cyclic trig reference mismatch (fast_math="
            << fast_math << ", max_error=" << max_error << ")";
        LUISA_INFO("CUDA 13.5 cyclic trig max error = {} (fast_math={})",
                   max_error, fast_math ? 1 : 0);
    }
}

void test_prefetch_l2(Device &device) {
    constexpr auto N = 512u;
    luisa::vector<float> host_in(N);
    for (auto i = 0u; i < N; ++i) {
        host_in[i] = static_cast<float>(i) * 0.5f;
    }
    Buffer<float> in = device.create_buffer<float>(N);
    Buffer<float> out = device.create_buffer<float>(N);
    Kernel1D kernel = [](BufferFloat in, BufferFloat out) noexcept {
        set_block_size(256u, 1u, 1u);
        auto idx = dispatch_id().x;
        prefetch_l2(in.device_address() + cast<uint64_t>(idx * 4u));
        out.write(idx, in.read(idx));
    };
    auto stream = device.create_stream();
    stream << in.copy_from(luisa::span{host_in});
    auto shader = device.compile(kernel, ShaderOption{.enable_cache = false});
    expect(bool(shader)) << "prefetch_l2 shader must compile on CUDA";
    stream << shader(in, out).dispatch(N) << synchronize();
    luisa::vector<float> host_out(N);
    stream << out.copy_to(luisa::span{host_out}) << synchronize();
    auto mismatches = 0u;
    for (auto i = 0u; i < N; ++i) {
        if (host_out[i] != host_in[i]) { ++mismatches; }
    }
    expect(mismatches == 0u) << "prefetch_l2 must not disturb buffer reads";
}

void test_warp_first_active_lane(Device &device) {
    auto warp_size = device.compute_warp_size();
    if (warp_size < 5u) {
        LUISA_INFO("Skipping warp_is_first_active_lane test: warp size {} < 5",
                   warp_size);
        return;
    }
    // One full warp (CUDA warp size 32).
    constexpr auto block_size = 32u;
    Buffer<uint> flags = device.create_buffer<uint>(2u * block_size);
    Kernel1D kernel = [](BufferUInt flags) noexcept {
        set_block_size(32u, 1u, 1u);
        auto lane = warp_lane_id();
        auto full_first = def(0u);
        $if (warp_is_first_active_lane()) { full_first = 1u; };
        flags.write(lane, full_first);
        auto divergent_first = def(0u);
        $if (lane < 5u) {
            $if (warp_is_first_active_lane()) { divergent_first = 1u; };
        };
        flags.write(32u + lane, divergent_first);
    };
    auto stream = device.create_stream();
    auto shader = device.compile(kernel, ShaderOption{.enable_cache = false});
    expect(bool(shader)) << "warp_is_first_active_lane shader must compile";
    stream << shader(flags).dispatch(block_size) << synchronize();
    luisa::vector<uint> host_flags(2u * block_size);
    stream << flags.copy_to(luisa::span{host_flags}) << synchronize();
    auto ok = true;
    for (auto lane = 0u; lane < block_size; ++lane) {
        auto expected_full = lane == 0u ? 1u : 0u;
        auto expected_divergent = lane == 0u ? 1u : 0u;
        if (host_flags[lane] != expected_full ||
            host_flags[block_size + lane] != expected_divergent) {
            if (ok) {
                LUISA_WARNING("warp_is_first_active_lane mismatch at lane {}: "
                              "full={}, divergent={}",
                              lane, host_flags[lane],
                              host_flags[block_size + lane]);
            }
            ok = false;
        }
    }
    expect(ok) << "only lane 0 may be the first active lane in a full or "
                  "partially active (lanes 0..4) warp";
}

}// namespace

int main(int argc, char *argv[]) {
    if (argc <= 1 || argv == nullptr || argv[1] == nullptr ||
        std::strcmp(argv[1], "cuda") != 0) {
        LUISA_INFO("test_cuda_135_ops is a CUDA-only runtime test; run with "
                   "'test_cuda_135_ops cuda'");
        return 0;
    }
    auto dc = luisa::test::create_device_from_ut(argc, argv);
    if (!dc) { return 0; }
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char **>(argv));
    auto &device = dc->device;
    test_cyclic_trig(device);
    test_prefetch_l2(device);
    test_warp_first_active_lane(device);
    return 0;
}
