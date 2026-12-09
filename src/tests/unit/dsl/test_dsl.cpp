// Test for Domain-Specific Language (DSL) features including:
// - Struct definitions with LUISA_STRUCT macro
// - Template struct definitions with LUISA_TEMPLATE_STRUCT macro
// - Callable functions and kernel definitions
// - Buffer operations (read, write, volatile operations)
// - Control flow constructs (if, switch, loop, for)
// - Variable declarations and type casting
// - Constant values and shared memory
// - Bindless array access
// - Direct 2D/3D texture sampling with an explicit sampler filter and address mode

#include "luisa/dsl/struct.h"
#include "ut/ut.hpp"
#include "test_device.h"
#include <array>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <chrono>
#include <numeric>

#include <luisa/core/clock.h>
#include <luisa/core/dynamic_module.h>
#include <luisa/core/logging.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/context.h>
#include <luisa/runtime/stream.h>
#include <luisa/ast/interface.h>
#include <luisa/dsl/sugar.h>
#include <luisa/runtime/bindless_array.h>
#include <luisa/runtime/stream.h>

using namespace luisa;
using namespace luisa::compute;
using namespace boost::ut;
using namespace boost::ut::literals;

// Test structure with int3 vector and float member
struct Test1 {
    int3 something;
    float a;
};

// Test structure with int3 vector and bool member
struct Test2 {
    int3 a;
    bool b;
};

// Test structure with mixed scalar and vector types
struct Test3 {
    int a;
    bool2 b;
    bool c;
};

// Simple 3D point structure wrapping a float3
struct Point3D {
    float3 v;
};

// Structure containing a fixed-size array
struct TriArray {
    int v[3];
};

// Structure containing a multi-dimensional array
struct MDArray {
    int v[2][3][4];
};

// Register structures with the DSL using LUISA_STRUCT macro
LUISA_STRUCT(TriArray, v) {};
LUISA_STRUCT(Test1, something, a) {};
LUISA_STRUCT(Test2, a, b) {};
LUISA_STRUCT(Test3, a, b, c) {};
LUISA_STRUCT(Point3D, v) {};
LUISA_STRUCT(MDArray, v) {};

// Structure with bool vector fields for testing
struct BoolVecTest {
    bool2 b;
    bool c;
};
LUISA_STRUCT(BoolVecTest, b, c) {};

// Template structure for key-value pairs
template<typename IndexType, typename ValueType>
struct KeyValuePair {
    IndexType key;
    ValueType value;
};

// Define template macros for LUISA_TEMPLATE_STRUCT
#define LUISA_KEY_VALUE_PAIR_TEMPLATE() \
    template<typename IndexType, typename ValueType>
#define LUISA_KEY_VALUE_PAIR() KeyValuePair<IndexType, ValueType>

// Register template structure with the DSL
LUISA_TEMPLATE_STRUCT(LUISA_KEY_VALUE_PAIR_TEMPLATE, LUISA_KEY_VALUE_PAIR, key, value){};

[[nodiscard]] int test_dsl(Device &device) {

    luisa::log_level_verbose();

    // Create buffers for testing
    auto buffer = device.create_buffer<float4>(1024u);
    auto float_buffer = device.create_buffer<float>(1024u);

    // Callable that accesses bindless array buffer
    Callable bb = [&](BindlessVar a) noexcept {
        return a.buffer<TriArray>(0u).read(0u);
    };
    bb.function_builder()->set_name("my_function_bb");

    // Callable demonstrating struct variables and buffer capture
    Callable c1 = [&](UInt a) noexcept {
        Var<Point3D> p1;
        Var<Point3D> p2{make_float3(1.f)};
        Var<Test1> t1;
        Var<Test2> t2;
        Var<Test3> t3;
        Var<KeyValuePair<int, float>> kvp1;
        return buffer->read(a + thread_x());// captures buffer
    };
    c1.function_builder()->set_name("my_function_c1");

    // Callable that calls another callable (c1) and captures additional buffer
    Callable c2 = [&](UInt b) noexcept {
        // captures buffer (propagated from c1) and float_buffer
        return c1(b) + make_float4(float_buffer->read(b));
    };
    c2.function_builder()->set_name("my_function_c2");

    // Kernel that uses callable c2 and writes to buffer
    Kernel1D k1 = [&] {
        // captures buffer and float_buffer (propagated from c2)
        auto v = c2(dispatch_x());
        auto z = sign(v);
        float_buffer->write(dispatch_x(), z.x + z.y + z.z);
    };

    // Create constant vector for testing
    std::vector<int> const_vector(128u);
    std::iota(const_vector.begin(), const_vector.end(), 0);

    // Callable demonstrating type casting and tuple composition
    Callable add_mul = [&](Var<int> a, Var<int> b) noexcept {
        a.set_name("a");
        b.set_name("b");
        return compose(cast<int>(float_buffer->read(a + b)), a * b);
    };
    add_mul.function_builder()->set_name("my_function_add_mul");

    // Callable with constant array access and type casting
    Callable callable = [&](Var<int> a, Var<int> b, Var<float> c) noexcept {
        a.set_name("a");
        b.set_name("b");
        c.set_name("c");
        Constant int_consts = const_vector;
        return cast<float>(a) + int_consts[b].cast<float>() * c;
    };
    callable.function_builder()->set_name("my_function_callable");

    // Callable binding to template lambdas
    Callable<int(int, int)> add = [&]<typename T>(Var<T> a, Var<T> b) noexcept {
        a.set_name("a");
        b.set_name("b");
        return cast<int>(c1(cast<uint>(a + b)).x);
    };
    add.function_builder()->set_name("my_function_add");

    Clock clock;
    Constant float_consts = {1.0f, 2.0f};
    Constant int_consts = const_vector;

    // Main kernel definition demonstrating various DSL features
    auto kernel_def = [&](BufferVar<float> buffer_float, Var<uint> count, Var<BindlessArray> heap, BufferVar<int3> b0, ImageVar<float> img2d, BufferVar<float4x4> b1, Var<ByteBuffer> bb, VolumeVar<float> vol3d, ImageVar<float> img2d_sampled, VolumeVar<float> vol3d_sampled) noexcept -> void {
        using namespace dsl_literals;

        // Test volatile read/write operations on different buffer types
        b0.volatile_write(1, b0.volatile_read(0));
        b1.volatile_write(1, b1.volatile_read(0));
        bb.volatile_write(16, bb.volatile_read<float3>(1));
        bb.volatile_write(16, bb.volatile_read<float3x3>(1));

        // Test literal suffixes for type specification
        auto lx = 0._half;
        auto ly = 0._float;
        auto lz = 0_ulong2;
        lx.set_name("lx");
        ly.set_name("ly");
        lz.set_name("lz");

        // Shared memory allocation
        Shared<float4> shared_floats{16};

        // Constant array access
        Constant float_consts = {1.0f, 2.0f};
        auto ff = float_consts.read(0);

        // Variable declarations with different initialization methods
        Var v_int = 10;
        Var t = make_int3(1, 2, 3);
        Var vv = ite(t == 10, 1, 2);

        Var vvv = min(vv, 10);
        Var xxx = make_uint4(5);
        Var vvvv = min(xxx, 1u);

        // Tuple unpacking from callable result
        Var am = add_mul(v_int, v_int);
        Var a_copy = am.get<0>();
        Var m_copy = am.get<1>();

        // Loop with break statement
        loop([] {
            if_(true, break_);
        });

        // Dynamic range loop
        for (auto v : dynamic_range(v_int)) {
            v_int += v;
        }

        // Various operations testing
        Var v_int_add_one = add(v_int, 1);
        Var vv_int = int_consts[v_int];
        Var v_float = buffer_float.read(count + thread_id().x);
        Var vv_float = float_consts[0];
        Var call_ret = callable(10, v_int, v_float);

        Var v_float_copy = v_float;

        // Arithmetic operations with automatic type promotion
        Var z = -1.0f + v_int * v_float + 1.0f;
        z += 1.0f;
        Var v_vec = float3{1.0f};
        Var v2 = float3{2.0f} - v_vec * 2.0f;
        v2 *= 5.0f + v_float;

        Var<float2> w{cast<float>(v_int), v_float};
        w *= float2{1.2f};

        // Conditional statement
        if_(v_int == v_int, [] {
            Var a = 0.0f;
        }).else_([] {
            Var c = 2.0f;
        });

        // Switch statement
        switch_(123)
            .case_(1, [] {

            })
            .case_(2, [] {

            })
            .default_([] {

            });

        Var x = w.x;

        // Struct variable initialization and member access
        Var<int3> s;
        Var<Test1> vvt{s, v_float_copy};
        Var<Test1> vt{vvt};

        Var vt_copy = vt;
        Var c = 0.5f + vt.a * 1.0f;

        // Template struct variable
        Var<KeyValuePair<int, float>> kvp2{vt.a, 0.5f};

        // Buffer operations: indexing with literal and variable
        Var vec4 = buffer->read(10);           // indexing into captured buffer (with literal)
        Var another_vec4 = buffer->read(v_int);// indexing into captured buffer (with Var)
        another_vec4 += heap.buffer<float4>(0).read(0);
        buffer->write(v_int + 1, float4(123.0f));

        // Volatile buffer operations
        auto test_volatile = buffer_float.volatile_read(v_int + 1);
        buffer_float.volatile_write(v_int + 1, test_volatile);
        buffer->volatile_write(v_int + 1, float4(123.0f));

        // Texture operations: read 2D image
        Var img_coord = make_uint2(dispatch_x() % 1024u, dispatch_x() % 1024u);
        Var<float4> tex_val = img2d->read(img_coord);
        img2d->write(img_coord, tex_val + make_float4(0.1f));

        // Texture operations: direct sampling with an explicit sampler filter and
        // address mode (CallOp::TEXTURE2D_SAMPLE*). All four flavours are
        // exercised: plain, explicit mip level, explicit gradients, and explicit
        // gradients with a mip-level clamp. A dedicated sample-only texture is
        // used because some backends refuse to bind one texture as both a
        // sampled SRV and a storage UAV.
        Var img_uv = make_float2(0.5f, 0.5f) + cast<float2>(img_coord) * 1.0e-4f;
        Var img_dpdx = make_float2(1.0e-3f, 0.0f);
        Var img_dpdy = make_float2(0.0f, 1.0e-3f);
        Var sampled2d = img2d_sampled->sample(img_uv, SamplerFilter::POINT, SamplerAddress::EDGE);
        sampled2d += img2d_sampled->sample(img_uv, cast<float>(dispatch_x() % 3u), SamplerFilter::LINEAR_POINT, SamplerAddress::REPEAT);
        sampled2d += img2d_sampled->sample(img_uv, img_dpdx, img_dpdy, SamplerFilter::LINEAR_LINEAR, SamplerAddress::MIRROR);
        sampled2d += img2d_sampled->sample(img_uv, img_dpdx, img_dpdy, 2.0f, SamplerFilter::POINT, SamplerAddress::ZERO);
        tex_val += sampled2d;
        img2d->write(img_coord, tex_val + make_float4(0.1f));

        // Texture operations: read 3D volume
        Var vol_coord = make_uint3(dispatch_x() % 256u, 0u, 0u);
        Var<float4> vol_val = vol3d->read(vol_coord);

        // Texture operations: direct sampling of a volume (CallOp::TEXTURE3D_SAMPLE*)
        Var vol_uvw = make_float3(0.5f) + cast<float3>(vol_coord) * 1.0e-4f;
        Var vol_dpdx = make_float3(1.0e-3f, 0.0f, 0.0f);
        Var vol_dpdy = make_float3(0.0f, 1.0e-3f, 0.0f);
        Var sampled3d = vol3d_sampled->sample(vol_uvw, SamplerFilter::POINT, SamplerAddress::ZERO);
        sampled3d += vol3d_sampled->sample(vol_uvw, cast<float>(dispatch_x() % 3u), SamplerFilter::LINEAR_POINT, SamplerAddress::EDGE);
        sampled3d += vol3d_sampled->sample(vol_uvw, vol_dpdx, vol_dpdy, SamplerFilter::LINEAR_LINEAR, SamplerAddress::MIRROR);
        sampled3d += vol3d_sampled->sample(vol_uvw, vol_dpdx, vol_dpdy, 2.0f, SamplerFilter::POINT, SamplerAddress::REPEAT);
        vol_val += sampled3d;
        vol3d->write(vol_coord, vol_val + make_float4(0.1f));
    };
    auto t1 = clock.toc();

    auto complex_shader = device.compile<2>(kernel_def);
    auto complex_shader_valid = static_cast<bool>(complex_shader);
    expect(complex_shader_valid) << "the broad DSL feature kernel must compile to a valid shader";
    LUISA_INFO("Broad DSL AST construction took {:.3f} ms.", t1);

    // Test Bool + ite kernel
    {
        auto result_buffer = device.create_buffer<uint>(1u);
        Stream test_stream = device.create_stream();

        Kernel1D k_bool_ite = [](Var<bool> value, BufferVar<uint> result) noexcept {
            result.write(0u, ite(value, 1u, 0u));
        };

        auto bool_ite_shader = device.compile(k_bool_ite);

        // Test with true
        test_stream << bool_ite_shader(true, result_buffer).dispatch(1u) << synchronize();

        std::array<uint, 1> result_data{};
        test_stream << result_buffer.copy_to(luisa::span{result_data}) << synchronize();

        expect(result_data[0] == 1u) << "ite(true, 1, 0) should be 1";

        // Test with false
        test_stream << bool_ite_shader(false, result_buffer).dispatch(1u) << synchronize();
        test_stream << result_buffer.copy_to(luisa::span{result_data}) << synchronize();

        expect(result_data[0] == 0u) << "ite(false, 1, 0) should be 0";
    }
    // Test struct with bool vector fields as local variable (non-aliased InitAsStruct path)
    {
        auto result_buffer = device.create_buffer<uint>(3u);
        Stream test_stream = device.create_stream();

        Kernel1D k_bool_vec = [](BufferUInt result) noexcept {
            Var<BoolVecTest> s;
            s.c = true;
            s.b = make_bool2(true, false);
            result.write(0u, cast<uint>(s.c));
            result.write(1u, cast<uint>(s.b.x));
            result.write(2u, cast<uint>(s.b.y));
        };

        auto shader = device.compile(k_bool_vec);
        test_stream << shader(result_buffer).dispatch(1u) << synchronize();

        std::array<uint, 3> result_data{};
        test_stream << result_buffer.copy_to(luisa::span{result_data}) << synchronize();

        expect(result_data[0] == 1u) << "local bool c should be 1 (true)";
        expect(result_data[1] == 1u) << "local bool2.x should be 1 (true)";
        expect(result_data[2] == 0u) << "local bool2.y should be 0 (false)";
    }
    // Test kernel with multiple bool arguments (exercises cbuffer GenerateCBuffer bool codegen)
    {
        auto result_buffer = device.create_buffer<uint>(3u);
        Stream test_stream = device.create_stream();

        // Multiple bool arguments exercise GenerateCBuffer which emits int l<uid>:8 for each
        Kernel1D k_multi_bool = [](Var<bool> a, Var<bool> b, BufferUInt result) noexcept {
            result.write(0u, cast<uint>(a));
            result.write(1u, cast<uint>(b));
            result.write(2u, cast<uint>(a & b));
        };

        auto shader = device.compile(k_multi_bool);
        test_stream << shader(true, false, result_buffer).dispatch(1u) << synchronize();

        std::array<uint, 3> result_data{};
        test_stream << result_buffer.copy_to(luisa::span{result_data}) << synchronize();

        expect(result_data[0] == 1u) << "cbuffer bool a should be 1 (true)";
        expect(result_data[1] == 0u) << "cbuffer bool b should be 0 (false)";
        expect(result_data[2] == 0u) << "cbuffer bool a & b should be 0 (false)";
    }
    // Test kernel with bool2 kernel argument (exercises cbuffer GenerateCBuffer bool-vector codegen)
    {
        auto result_buffer = device.create_buffer<uint>(2u);
        Stream test_stream = device.create_stream();

        Kernel1D k_bool2_arg = [](Var<bool2> v, BufferUInt result) noexcept {
            result.write(0u, cast<uint>(v.x));
            result.write(1u, cast<uint>(v.y));
        };

        auto shader = device.compile(k_bool2_arg);
        test_stream << shader(make_bool2(true, false), result_buffer).dispatch(1u) << synchronize();

        std::array<uint, 2> result_data{};
        test_stream << result_buffer.copy_to(luisa::span{result_data}) << synchronize();

        expect(result_data[0] == 1u) << "cbuffer bool2.x should be 1 (true)";
        expect(result_data[1] == 0u) << "cbuffer bool2.y should be 0 (false)";
    }

    // The broad kernel above deliberately exercises resource signatures that are
    // impractical to bind together in a focused unit test. Execute a compact
    // kernel covering the same core DSL constructs and compare every lane with
    // an independently computed integer oracle.
    constexpr auto validation_count = 31u;
    const luisa::vector<int> validation_constants{4, -3, 7, 11, 2};
    Callable validation_add_mul = [](Int a, Int b) noexcept {
        return compose(a + b, a * b);
    };
    Kernel1D validation_kernel = [&](BufferVar<int4> output) noexcept {
        auto index = dispatch_x();
        Constant constants = validation_constants;
        Int a = cast<int>(index % 7u) - 3;
        Int b = constants[index % static_cast<uint>(validation_constants.size())];
        Var add_mul_result = validation_add_mul(a, b);

        Int loop_sum = 0;
        Int loop_count = cast<int>(index % 4u) + 1;
        for (auto i : dynamic_range(loop_count)) {
            loop_sum += i;
        }

        Int branch = 0;
        if_(a < 0, [&] {
            branch = -10;
        }).else_([&] {
            if_(a == 0, [&] {
                branch = 0;
            }).else_([&] {
                branch = 10;
            });
        });
        switch_(cast<int>(index % 3u))
            .case_(0, [&] { branch += 100; })
            .case_(1, [&] { branch += 200; })
            .default_([&] { branch -= 300; });

        Var<Test1> value{make_int3(a, b, loop_sum), cast<float>(branch)};
        Var<KeyValuePair<int, int>> pair{value.something.x + value.something.y,
                                         cast<int>(value.a)};
        output.write(index,
                     make_int4(add_mul_result.get<0>(),
                               add_mul_result.get<1>(),
                               value.something.z,
                               pair.key + pair.value));
    };

    auto validation_output = device.create_buffer<int4>(validation_count);
    auto validation_shader = device.compile(validation_kernel);
    luisa::vector<int4> host_output(validation_count);
    auto stream = device.create_stream();
    stream << validation_shader(validation_output).dispatch(validation_count)
           << validation_output.copy_to(luisa::span{host_output})
           << synchronize();

    auto all_correct = complex_shader_valid;
    for (auto i = 0u; i < validation_count; ++i) {
        auto a = static_cast<int>(i % 7u) - 3;
        auto b = validation_constants[i % validation_constants.size()];
        auto loop_count = static_cast<int>(i % 4u) + 1;
        auto loop_sum = loop_count * (loop_count - 1) / 2;
        auto branch = a < 0 ? -10 : a == 0 ? 0 :
                                             10;
        switch (i % 3u) {
            case 0u: branch += 100; break;
            case 1u: branch += 200; break;
            default: branch -= 300; break;
        }
        auto expected = make_int4(a + b, a * b, loop_sum, a + b + branch);
        auto actual = host_output[i];
        if (actual.x != expected.x || actual.y != expected.y ||
            actual.z != expected.z || actual.w != expected.w) {
            LUISA_WARNING(
                "DSL validation mismatch at {}: got ({}, {}, {}, {}), expected ({}, {}, {}, {}).",
                i, actual.x, actual.y, actual.z, actual.w,
                expected.x, expected.y, expected.z, expected.w);
            all_correct = false;
            break;
        }
    }
    expect(all_correct) << "DSL callable, constant, struct, loop, branch, and switch results must match the host oracle";

    // Direct texture sampling exposed by the image / volume expression API
    // (`sample` with an explicit SamplerFilter + SamplerAddress, i.e.
    // CallOp::TEXTURE2D_SAMPLE* / CallOp::TEXTURE3D_SAMPLE*). The 2D and 3D
    // payloads are affine in texel coordinates, so hardware POINT fetches must
    // reproduce the exact texel while hardware bilinear/trilinear filtering must
    // reproduce the affine function evaluated at the texel-space position
    // `uv * size - 0.5`. Gradients are only asserted on single-mip textures,
    // where every backend must resolve to level 0.
    {
        constexpr uint32_t side = 4u;
        constexpr float tolerance = 1.0e-3f;

        auto texel2d = [](uint32_t x, uint32_t y) noexcept {
            return make_float4(static_cast<float>(x + 1u) * 0.125f,
                               static_cast<float>(y + 1u) * 0.125f,
                               static_cast<float>((x << 2u) + y + 1u) * (1.0f / 64.0f),
                               1.0f);
        };
        auto texel3d = [](uint32_t x, uint32_t y, uint32_t z) noexcept {
            return make_float4(static_cast<float>(x + 1u) * 0.125f,
                               static_cast<float>(y + 1u) * 0.125f,
                               static_cast<float>(z + 1u) * 0.125f,
                               1.0f);
        };
        // Affine payloads: bilinear/trilinear filtering equals the payload at
        // the fractional texel-space position.
        auto bilinear2d = [](float2 st) noexcept {
            return make_float4((st.x + 1.0f) * 0.125f,
                               (st.y + 1.0f) * 0.125f,
                               (st.x * 4.0f + st.y + 1.0f) * (1.0f / 64.0f),
                               1.0f);
        };
        auto trilinear3d = [](float3 st) noexcept {
            return make_float4((st.x + 1.0f) * 0.125f,
                               (st.y + 1.0f) * 0.125f,
                               (st.z + 1.0f) * 0.125f,
                               1.0f);
        };

        luisa::vector<float4> pixels2d(static_cast<size_t>(side) * side);
        for (uint32_t y = 0u; y < side; ++y) {
            for (uint32_t x = 0u; x < side; ++x) {
                pixels2d[y * side + x] = texel2d(x, y);
            }
        }
        luisa::vector<float4> voxels3d(static_cast<size_t>(side) * side * side);
        for (uint32_t z = 0u; z < side; ++z) {
            for (uint32_t y = 0u; y < side; ++y) {
                for (uint32_t x = 0u; x < side; ++x) {
                    voxels3d[(z * side + y) * side + x] = texel3d(x, y, z);
                }
            }
        }
        // Solid per-level colours make the selected mip level unambiguous.
        const std::array<float4, 3u> mip_colors{
            make_float4(0.9f, 0.1f, 0.1f, 1.0f),
            make_float4(0.1f, 0.9f, 0.1f, 1.0f),
            make_float4(0.1f, 0.1f, 0.9f, 1.0f)};

        auto image = device.create_image<float>(PixelStorage::FLOAT4, make_uint2(side), 1u);
        auto mip_image = device.create_image<float>(PixelStorage::FLOAT4, make_uint2(side), 3u);
        auto volume = device.create_volume<float>(PixelStorage::FLOAT4, make_uint3(side), 1u);
        // Sampled through the captured-resource proxy instead of a kernel argument.
        auto captured_image = device.create_image<float>(PixelStorage::FLOAT4, make_uint2(side), 1u);

        // POINT at 0.375 * 4 == 1.5 fetches texel 1; -0.125 * 4 == -0.5 and
        // 1.125 * 4 == 4.5 fall outside the image and exercise the address mode.
        constexpr auto point_uv = make_float2(0.375f, 0.375f);
        constexpr auto border_uv = make_float2(-0.125f, 1.125f);
        constexpr auto linear_uv = make_float2(0.3125f, 0.3125f);// texel space (0.75, 0.75)
        constexpr auto center_uv = make_float2(0.5f, 0.5f);
        constexpr auto point_uvw = make_float3(0.375f);
        constexpr auto linear_uvw = make_float3(0.3125f);
        constexpr auto grad_uv_dx = make_float2(0.125f, 0.0f);
        constexpr auto grad_uv_dy = make_float2(0.0f, 0.125f);
        constexpr auto grad_uvw_dx = make_float3(0.125f, 0.0f, 0.0f);
        constexpr auto grad_uvw_dy = make_float3(0.0f, 0.125f, 0.0f);

        constexpr auto output_count = 15u;
        Kernel1D sample_kernel = [&](ImageFloat img, ImageFloat mip_img, VolumeFloat vol,
                                     BufferFloat4 out) noexcept {
            // 2D: plain sample, explicit level, explicit gradients, gradients + level
            out.write(0u, img.sample(point_uv, SamplerFilter::POINT, SamplerAddress::EDGE));
            out.write(1u, img.sample(linear_uv, SamplerFilter::LINEAR_LINEAR, SamplerAddress::EDGE));
            out.write(2u, img.sample(border_uv, SamplerFilter::POINT, SamplerAddress::EDGE));
            out.write(3u, img.sample(border_uv, SamplerFilter::POINT, SamplerAddress::REPEAT));
            out.write(4u, img.sample(point_uv, 0.0f, SamplerFilter::POINT, SamplerAddress::EDGE));
            out.write(5u, img.sample(point_uv, grad_uv_dx, grad_uv_dy, SamplerFilter::POINT, SamplerAddress::EDGE));
            out.write(6u, img.sample(point_uv, grad_uv_dx, grad_uv_dy, 0.0f, SamplerFilter::POINT, SamplerAddress::EDGE));
            // 2D mip chain: explicit level selection
            out.write(7u, mip_img.sample(center_uv, 1.0f, SamplerFilter::POINT, SamplerAddress::EDGE));
            out.write(8u, mip_img.sample(center_uv, 2.0f, SamplerFilter::POINT, SamplerAddress::EDGE));
            // 3D: plain sample, explicit level, explicit gradients, gradients + level
            out.write(9u, vol.sample(point_uvw, SamplerFilter::POINT, SamplerAddress::EDGE));
            out.write(10u, vol.sample(linear_uvw, SamplerFilter::LINEAR_LINEAR, SamplerAddress::EDGE));
            out.write(11u, vol.sample(point_uvw, 0.0f, SamplerFilter::POINT, SamplerAddress::EDGE));
            out.write(12u, vol.sample(point_uvw, grad_uvw_dx, grad_uvw_dy, SamplerFilter::POINT, SamplerAddress::EDGE));
            out.write(13u, vol.sample(point_uvw, grad_uvw_dx, grad_uvw_dy, 0.0f, SamplerFilter::POINT, SamplerAddress::EDGE));
            // The same API is reachable on a captured host resource through the
            // `Image<T>::operator->` proxy.
            out.write(14u, captured_image->sample(point_uv, SamplerFilter::POINT, SamplerAddress::EDGE));
        };

        luisa::vector<float4> mip1(4u, mip_colors[1u]);
        luisa::vector<float4> mip2(1u, mip_colors[2u]);

        auto out = device.create_buffer<float4>(output_count);
        std::array<float4, output_count> host{};
        auto shader = device.compile(sample_kernel);
        stream << image.copy_from(luisa::span{pixels2d})
               << captured_image.copy_from(luisa::span{pixels2d})
               << mip_image.view(0u).copy_from(luisa::span{pixels2d})
               << mip_image.view(1u).copy_from(luisa::span{mip1})
               << mip_image.view(2u).copy_from(luisa::span{mip2})
               << volume.copy_from(luisa::span{voxels3d})
               << shader(image, mip_image, volume, out).dispatch(1u)
               << out.copy_to(luisa::span{host})
               << synchronize();

        const auto texel_1_1 = texel2d(1u, 1u);
        std::array<float4, output_count> expected{};
        expected[0u] = texel_1_1;
        expected[1u] = bilinear2d(make_float2(linear_uv.x * static_cast<float>(side) - 0.5f,
                                              linear_uv.y * static_cast<float>(side) - 0.5f));
        expected[2u] = texel2d(0u, 3u);// EDGE clamps (-1, 4) to (0, 3)
        expected[3u] = texel2d(3u, 0u);// REPEAT wraps (-1, 4) to (3, 0)
        expected[4u] = texel_1_1;
        expected[5u] = texel_1_1;
        expected[6u] = texel_1_1;
        expected[7u] = mip_colors[1u];
        expected[8u] = mip_colors[2u];
        expected[9u] = texel3d(1u, 1u, 1u);
        expected[10u] = trilinear3d(make_float3(linear_uvw.x * static_cast<float>(side) - 0.5f));
        expected[11u] = texel3d(1u, 1u, 1u);
        expected[12u] = texel3d(1u, 1u, 1u);
        expected[13u] = texel3d(1u, 1u, 1u);
        expected[14u] = texel_1_1;// captured-resource proxy path

        for (auto i = 0u; i < output_count; ++i) {
            auto d = host[i] - expected[i];
            auto error = std::max(std::max(std::abs(d.x), std::abs(d.y)),
                                  std::max(std::abs(d.z), std::abs(d.w)));
            if (error > tolerance) {
                LUISA_WARNING("Texture sample mismatch at {}: "
                              "got ({}, {}, {}, {}), "
                              "expected ({}, {}, {}, {}).",
                              i, host[i].x, host[i].y, host[i].z, host[i].w,
                              expected[i].x, expected[i].y, expected[i].z, expected[i].w);
                all_correct = false;
            }
        }
        expect(all_correct) << "image/volume `sample` must honor the sampler filter, address mode, mip level, and gradients";
    }
    return all_correct ? 0 : 1;
}
int main(int argc, char *argv[]) {
    auto dc = luisa::test::create_device_from_ut(argc, argv);
    if (!dc) {
        return 0;
    }
    boost::ut::detail::cfg::parse_arg_with_fallback(argc, const_cast<const char **>(argv));

    auto &device = dc->device;
    return test_dsl(device);
}
