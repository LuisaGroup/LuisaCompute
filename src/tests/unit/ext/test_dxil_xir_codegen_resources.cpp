// Boost.UT host test for the M3a resource surface of the native XIR -> DXIL
// compiler (plan 06 §2, plan 07 M3a): direct textures, the 16-entry sampler heap,
// bindless arrays with mixed and typed slot tables, and the native
// `bindless_upload` internal builtin. Section 5 adds the two M4c-1 RTX builtins,
// `accel_process` and `cluster_build_info`.
//
// The test is host-only: it needs no D3D12 device, no DXC compiler/validator and
// no HLSL text (plan 08 §1/§8). Every produced container is validated with the
// builder's own internal validator, and the emitted forms are checked against the
// annotated disassembly.
#include "ut/ut.hpp"

#include <cstring>

#include <luisa/ast/function_builder.h>
#include <luisa/core/stl/string.h>
#include <luisa/dsl/sugar.h>
#include <luisa/vstl/md5.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/function.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/instructions/return.h>
#include <luisa/xir/module.h>

#include "dxil_codegen/builtins.h"
#include "dxil_codegen/entry.h"
#include "dxil_codegen/target.h"
#include "dxil_test_utils.h"

using namespace boost::ut;
using namespace boost::ut::literals;
using namespace luisa;
using namespace luisa::compute;
using namespace lc::dxil;
using namespace lc::dxil::test;

namespace {

namespace xir = luisa::compute::xir;
using FuncBuilder = luisa::compute::detail::FunctionBuilder;

constexpr auto k_block_size = luisa::uint3{256u, 1u, 1u};

// One test case: the AST kernel the ABI check validates against, the hand-built
// XIR module the emitter consumes, and the builder that keeps the AST alive.
struct Case {
    luisa::shared_ptr<const FuncBuilder> ast_builder;
    Function ast_kernel;
    luisa::unique_ptr<xir::Module> module;
    xir::KernelFunction *kernel{nullptr};
    xir::XIRBuilder builder;
    luisa::vector<xir::Value *> arguments;
};

// Builds the AST kernel and the matching XIR kernel in one step: every argument
// type appears in both, in the same order, which is exactly what
// `validate_dxil_xir_kernel_abi` requires.
void make_case(Case &test_case, luisa::span<const Type *const> argument_types) noexcept {
    test_case.ast_builder = FuncBuilder::define_kernel([&] {
        auto &cur = *FuncBuilder::current();
        cur.set_block_size(k_block_size);
        for (auto *type : argument_types) {
            if (type->is_buffer()) {
                cur.buffer(type);
            } else if (type->is_texture()) {
                cur.texture(type);
            } else if (type->is_bindless_array()) {
                cur.bindless_array();
            } else {
                cur.argument(type);
            }
        }
        cur.return_();
    });
    test_case.ast_kernel = Function{test_case.ast_builder.get()};
    test_case.module = luisa::make_unique<xir::Module>();
    test_case.kernel = test_case.module->create_kernel();
    test_case.kernel->set_block_size(k_block_size);
    for (auto *type : argument_types) {
        test_case.arguments.emplace_back(test_case.kernel->create_resource_argument(type));
    }
    auto *body = test_case.kernel->create_body_block();
    test_case.builder.set_insertion_point(body);
}

// `dispatch_x()`: the `x` lane of the dispatch id, as a `uint`.
[[nodiscard]] xir::Value *dispatch_index(Case &test_case) noexcept {
    static constexpr auto zero = uint32_t{0u};
    auto *id = test_case.module->create_dispatch_id();
    auto *index = test_case.module->create_constant(Type::of<uint32_t>(), &zero);
    return test_case.builder.call(Type::of<uint32_t>(), xir::ArithmeticOp::EXTRACT, {id, index});
}

[[nodiscard]] xir::Value *u32_constant(Case &test_case, uint32_t value) noexcept {
    return test_case.module->create_constant(Type::of<uint32_t>(), &value);
}

[[nodiscard]] xir::Value *f32_constant(Case &test_case, float value) noexcept {
    return test_case.module->create_constant(Type::of<float>(), &value);
}

struct CompileOutcome {
    bool succeeded{false};
    luisa::string diagnostics;
    luisa::string disassembly;
    vstd::vector<lc::shader_abi::Property> properties;
    bool use_buffer_bindless{false};
    bool use_tex2d_bindless{false};
    bool use_tex3d_bindless{false};
};

[[nodiscard]] CompileOutcome
compile(Case &test_case, uint32_t sm_minor, bool enable_bindless = true) noexcept {
    auto target = make_default_test_target(sm_minor);
    target.enable_bindless = enable_bindless;
    auto option = ShaderOption{.enable_cache = false};
    auto result = compile_dxil_xir(test_case.ast_kernel, test_case.module.get(), option, target);
    CompileOutcome outcome;
    outcome.succeeded = result.succeeded();
    outcome.diagnostics = result.format_diagnostics();
    outcome.properties = result.properties;
    outcome.use_buffer_bindless = result.use_buffer_bindless;
    outcome.use_tex2d_bindless = result.use_tex2d_bindless;
    outcome.use_tex3d_bindless = result.use_tex3d_bindless;
    if (outcome.succeeded) {
        expect(!result.dxil_container.empty());
        auto bytes = luisa::span<const std::byte>{result.dxil_container.data(),
                                                 result.dxil_container.size()};
        expect(is_dxbc_container(bytes));
        auto error = luisa::string{};
        expect(validate_dxil_container(bytes, &error)) << error;
        outcome.disassembly = disassemble_dxil_container(bytes, &error);
        expect(!outcome.disassembly.empty()) << error;
    }
    return outcome;
}

[[nodiscard]] luisa::string expect_compile(Case &test_case, uint32_t sm_minor,
                                          bool enable_bindless = true) noexcept {
    auto outcome = compile(test_case, sm_minor, enable_bindless);
    expect(outcome.succeeded) << outcome.diagnostics;
    return std::move(outcome.disassembly);
}

void expect_compile_failure(Case &test_case, uint32_t sm_minor, luisa::string_view needle,
                            bool enable_bindless = true) noexcept {
    auto outcome = compile(test_case, sm_minor, enable_bindless);
    expect(!outcome.succeeded) << outcome.diagnostics;
    expect(outcome.diagnostics.find(needle) != luisa::string::npos)
        << "expected '" << needle << "' in:\n"
        << outcome.diagnostics;
}

[[nodiscard]] bool contains(luisa::string_view text, luisa::string_view needle) noexcept {
    return text.find(needle) != luisa::string_view::npos;
}

// A descriptor-heap handle is created by `createHandle` on SM 6.0-6.5 and by
// `createHandleFromBinding` from SM 6.6 on (`DxilLowerCreateHandleForLib`).
[[nodiscard]] bool has_create_handle(luisa::string_view text) noexcept {
    return contains(text, "dx.op.createHandle");
}

[[nodiscard]] auto bindless_type() noexcept {
    static auto type = Type::from("bindless_array");
    return type;
}

// Argument lists used by several cases.
// 0 texture, 1 uint2 coords, 2 float4 output, 3 uint2 size output, 4 float2 uv.
[[nodiscard]] auto texture2d_float_args() noexcept {
    static luisa::vector<const Type *> types{Type::texture(Type::of<float>(), 2u),
                                             Type::buffer(Type::of<uint2>()),
                                             Type::buffer(Type::of<float4>()),
                                             Type::buffer(Type::of<uint2>()),
                                             Type::buffer(Type::of<float2>())};
    return luisa::span<const Type *const>{types.data(), types.size()};
}

[[nodiscard]] auto bindless_args() noexcept {
    // 0 bindless array, 1 uint index, 2 uint2 coords, 3 float2 uv,
    // 4 float4 output, 5 float output, 6 uint3 coords, 7 uint output,
    // 8 uint64 output, 9 uint2 output, 10 uint3 output.
    static luisa::vector<const Type *> types{bindless_type(),
                                             Type::buffer(Type::of<uint>()),
                                             Type::buffer(Type::of<uint2>()),
                                             Type::buffer(Type::of<float2>()),
                                             Type::buffer(Type::of<float4>()),
                                             Type::buffer(Type::of<float>()),
                                             Type::buffer(Type::of<uint3>()),
                                             Type::buffer(Type::of<uint>()),
                                             Type::buffer(Type::of<uint64_t>()),
                                             Type::buffer(Type::of<uint2>()),
                                             Type::buffer(Type::of<uint3>())};
    return luisa::span<const Type *const>{types.data(), types.size()};
}

// ---------------------------------------------------------------------------
// 1 - direct textures
// ---------------------------------------------------------------------------
void check_direct_texture_reads() noexcept {
    Case test_case;
    make_case(test_case, texture2d_float_args());
    auto *index = dispatch_index(test_case);
    auto *coords = test_case.builder.call(Type::of<uint2>(), xir::ResourceReadOp::BUFFER_READ,
                                         {test_case.arguments[1], index});
    auto *value = test_case.builder.call(Type::of<float4>(), xir::ResourceReadOp::TEXTURE2D_READ,
                                         {test_case.arguments[0], coords});
    auto *size = test_case.builder.call(Type::of<uint2>(), xir::ResourceQueryOp::TEXTURE2D_SIZE,
                                        {test_case.arguments[0]});
    auto *sum = test_case.builder.call(Type::of<float4>(), xir::ArithmeticOp::BINARY_ADD,
                                       {value, value});
    test_case.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                           {test_case.arguments[2], index, sum});
    test_case.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                           {test_case.arguments[3], index, size});
    test_case.builder.return_void();
    for (auto sm : {5u, 6u, 9u}) {
        auto text = expect_compile(test_case, sm);
        expect(contains(text, "dx.op.textureLoad")) << text;
        expect(contains(text, "dx.op.getDimensions")) << text;
        if (sm >= 6u) {
            // SM 6.6+ charges every handle with its physical properties.
            expect(contains(text, "dx.op.annotateHandle")) << text;
        }
    }
}

void check_direct_texture3d_reads() noexcept {
    static luisa::vector<const Type *> types{Type::texture(Type::of<float>(), 3u),
                                             Type::buffer(Type::of<uint3>()),
                                             Type::buffer(Type::of<float4>()),
                                             Type::buffer(Type::of<uint3>())};
    Case test_case;
    make_case(test_case, luisa::span<const Type *const>{types.data(), types.size()});
    auto *index = dispatch_index(test_case);
    auto *coords = test_case.builder.call(Type::of<uint3>(), xir::ResourceReadOp::BUFFER_READ,
                                         {test_case.arguments[1], index});
    auto *value = test_case.builder.call(Type::of<float4>(), xir::ResourceReadOp::TEXTURE3D_READ,
                                         {test_case.arguments[0], coords});
    auto *size = test_case.builder.call(Type::of<uint3>(), xir::ResourceQueryOp::TEXTURE3D_SIZE,
                                        {test_case.arguments[0]});
    test_case.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                           {test_case.arguments[2], index, value});
    test_case.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                           {test_case.arguments[3], index, size});
    test_case.builder.return_void();
    for (auto sm : {5u, 6u, 9u}) {
        auto text = expect_compile(test_case, sm);
        expect(contains(text, "dx.op.textureLoad")) << text;
        expect(contains(text, "dx.op.getDimensions")) << text;
    }
}

void check_direct_texture_channel_types() noexcept {
    {
        Case test_case;
    make_case(test_case, 
            luisa::span<const Type *const>{std::array<const Type *, 3u>{
                Type::texture(Type::of<int>(), 2u), Type::buffer(Type::of<uint2>()),
                Type::buffer(Type::of<int4>())}.data(),
                                           3u});
        auto *index = dispatch_index(test_case);
        auto *coords = test_case.builder.call(Type::of<uint2>(),
                                             xir::ResourceReadOp::BUFFER_READ,
                                             {test_case.arguments[1], index});
        auto *value = test_case.builder.call(Type::of<int4>(),
                                            xir::ResourceReadOp::TEXTURE2D_READ,
                                            {test_case.arguments[0], coords});
        test_case.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                               {test_case.arguments[2], index, value});
        test_case.builder.return_void();
        auto text = expect_compile(test_case, 6u);
        expect(contains(text, "dx.op.textureLoad")) << text;
    }
    {
        Case test_case;
    make_case(test_case, 
            luisa::span<const Type *const>{std::array<const Type *, 3u>{
                Type::texture(Type::of<uint>(), 2u), Type::buffer(Type::of<uint2>()),
                Type::buffer(Type::of<uint4>())}.data(),
                                           3u});
        auto *index = dispatch_index(test_case);
        auto *coords = test_case.builder.call(Type::of<uint2>(),
                                             xir::ResourceReadOp::BUFFER_READ,
                                             {test_case.arguments[1], index});
        auto *value = test_case.builder.call(Type::of<uint4>(),
                                            xir::ResourceReadOp::TEXTURE2D_READ,
                                            {test_case.arguments[0], coords});
        test_case.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                               {test_case.arguments[2], index, value});
        test_case.builder.return_void();
        auto text = expect_compile(test_case, 6u);
        expect(contains(text, "dx.op.textureLoad")) << text;
    }
}

void check_direct_texture_write() noexcept {
    Case test_case;
    make_case(test_case, texture2d_float_args());
    auto *index = dispatch_index(test_case);
    auto *coords = test_case.builder.call(Type::of<uint2>(), xir::ResourceReadOp::BUFFER_READ,
                                         {test_case.arguments[1], index});
    auto *value = test_case.builder.call(Type::of<float4>(), xir::ResourceReadOp::BUFFER_READ,
                                        {test_case.arguments[2], index});
    test_case.builder.call(xir::ResourceWriteOp::TEXTURE2D_WRITE,
                           {test_case.arguments[0], coords, value});
    test_case.builder.return_void();
    for (auto sm : {5u, 6u, 9u}) {
        auto text = expect_compile(test_case, sm);
        expect(contains(text, "dx.op.textureStore")) << text;
    }
}

void check_direct_texture_sampling() noexcept {
    // `TEXTURE2D_SAMPLE` (implicit derivative in the DSL) must map to an explicit
    // `SampleLevel(..., 0)` in a compute shader.
    {
        Case test_case;
    make_case(test_case, texture2d_float_args());
        auto *index = dispatch_index(test_case);
        auto *uv = test_case.builder.call(Type::of<float2>(), xir::ResourceReadOp::BUFFER_READ,
                                         {test_case.arguments[4], index});
        auto *value = test_case.builder.call(
            Type::of<float4>(), xir::ResourceQueryOp::TEXTURE2D_SAMPLE,
            {test_case.arguments[0], uv, u32_constant(test_case, 1u),
             u32_constant(test_case, 2u)});
        test_case.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                               {test_case.arguments[2], index, value});
        test_case.builder.return_void();
        auto text = expect_compile(test_case, 6u);
        expect(contains(text, "dx.op.sampleLevel")) << text;
        expect(!contains(text, "dx.op.sampleBias")) << text;
    }
    // Explicit level.
    {
        Case test_case;
    make_case(test_case, texture2d_float_args());
        auto *index = dispatch_index(test_case);
        auto *uv = test_case.builder.call(Type::of<float2>(), xir::ResourceReadOp::BUFFER_READ,
                                         {test_case.arguments[4], index});
        auto *value = test_case.builder.call(
            Type::of<float4>(), xir::ResourceQueryOp::TEXTURE2D_SAMPLE_LEVEL,
            {test_case.arguments[0], uv, f32_constant(test_case, 1.5f),
             u32_constant(test_case, 0u), u32_constant(test_case, 3u)});
        test_case.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                               {test_case.arguments[2], index, value});
        test_case.builder.return_void();
        auto text = expect_compile(test_case, 6u);
        expect(contains(text, "dx.op.sampleLevel")) << text;
    }
    // Gradients, with and without an LOD clamp.
    for (auto clamp : {false, true}) {
        static luisa::vector<const Type *> types{
            Type::texture(Type::of<float>(), 2u), Type::buffer(Type::of<float2>()),
            Type::buffer(Type::of<float2>()), Type::buffer(Type::of<float2>()),
            Type::buffer(Type::of<float4>())};
        // 0 texture, 1 uv, 2 ddx, 3 ddy, 4 float4 output
        Case test_case;
    make_case(test_case, luisa::span<const Type *const>{types.data(), types.size()});
        auto *index = dispatch_index(test_case);
        auto load = [&](size_t i) noexcept {
            return test_case.builder.call(Type::of<float2>(),
                                          xir::ResourceReadOp::BUFFER_READ,
                                          {test_case.arguments[i], index});
        };
        auto *value = clamp ?
                          test_case.builder.call(
                              Type::of<float4>(),
                              xir::ResourceQueryOp::TEXTURE2D_SAMPLE_GRAD_LEVEL,
                              {test_case.arguments[0], load(1u), load(2u), load(3u),
                               f32_constant(test_case, 2.0f), u32_constant(test_case, 0u),
                               u32_constant(test_case, 0u)}) :
                          test_case.builder.call(
                              Type::of<float4>(), xir::ResourceQueryOp::TEXTURE2D_SAMPLE_GRAD,
                              {test_case.arguments[0], load(1u), load(2u), load(3u),
                               u32_constant(test_case, 0u), u32_constant(test_case, 0u)});
        test_case.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                               {test_case.arguments[4], index, value});
        test_case.builder.return_void();
        auto text = expect_compile(test_case, 6u);
        expect(contains(text, "dx.op.sampleGrad")) << text;
    }
}

// ---------------------------------------------------------------------------
// 2 - bindless arrays
// ---------------------------------------------------------------------------
void check_bindless_buffer_reads(bool typed) noexcept {
    Case test_case;
    make_case(test_case, bindless_args());
    auto *index = dispatch_index(test_case);
    auto access = xir::BindlessResourceAccess{.typed = typed, .uniform = false};
    auto *buffer_value = test_case.builder.call(
        Type::of<float>(), xir::ResourceReadOp::BINDLESS_BUFFER_READ,
        {test_case.arguments[0], index, index}, access);
    auto *byte_value = test_case.builder.call(
        Type::of<float>(), xir::ResourceReadOp::BINDLESS_BYTE_BUFFER_READ,
        {test_case.arguments[0], index, index}, access);
    auto *buffer_size = test_case.builder.call(
        Type::of<uint>(), xir::ResourceQueryOp::BINDLESS_BUFFER_SIZE,
        {test_case.arguments[0], index, u32_constant(test_case, 4u)}, access);
    auto *byte_size = test_case.builder.call(
        Type::of<uint64_t>(), xir::ResourceQueryOp::BINDLESS_BYTE_BUFFER_SIZE,
        {test_case.arguments[0], index}, access);
    auto *sum = test_case.builder.call(Type::of<float>(), xir::ArithmeticOp::BINARY_ADD,
                                       {buffer_value, byte_value});
    test_case.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                           {test_case.arguments[7], index, buffer_size});
    test_case.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                           {test_case.arguments[8], index, byte_size});
    test_case.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                           {test_case.arguments[5], index, sum});
    test_case.builder.return_void();
    for (auto sm : {5u, 6u, 9u}) {
        auto text = expect_compile(test_case, sm);
        expect(has_create_handle(text)) << text;
        expect(contains(text, "dx.op.bufferLoad")) << text;
        expect(contains(text, "dx.op.getDimensions")) << text;
        if (sm >= 6u) { expect(contains(text, "dx.op.annotateHandle")) << text; }
    }
}

void check_bindless_texture_reads(bool typed) noexcept {
    Case test_case;
    make_case(test_case, bindless_args());
    auto *index = dispatch_index(test_case);
    auto *coords = test_case.builder.call(Type::of<uint2>(), xir::ResourceReadOp::BUFFER_READ,
                                         {test_case.arguments[2], index});
    auto access = xir::BindlessResourceAccess{.typed = typed, .uniform = false};
    auto *loaded = test_case.builder.call(
        Type::of<float4>(), xir::ResourceReadOp::BINDLESS_TEXTURE2D_READ,
        {test_case.arguments[0], index, coords}, access);
    auto *loaded_level = test_case.builder.call(
        Type::of<float4>(), xir::ResourceReadOp::BINDLESS_TEXTURE2D_READ_LEVEL,
        {test_case.arguments[0], index, coords, index}, access);
    auto *size = test_case.builder.call(
        Type::of<uint2>(), xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SIZE,
        {test_case.arguments[0], index}, access);
    auto *size_level = test_case.builder.call(
        Type::of<uint2>(), xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SIZE_LEVEL,
        {test_case.arguments[0], index, index}, access);
    auto *sum = test_case.builder.call(Type::of<float4>(), xir::ArithmeticOp::BINARY_ADD,
                                       {loaded, loaded_level});
    test_case.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                           {test_case.arguments[4], index, sum});
    test_case.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                           {test_case.arguments[9], index, size});
    test_case.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                           {test_case.arguments[9], index, size_level});
    test_case.builder.return_void();
    for (auto sm : {5u, 6u, 9u}) {
        auto text = expect_compile(test_case, sm);
        expect(contains(text, "dx.op.textureLoad")) << text;
        expect(contains(text, "dx.op.getDimensions")) << text;
    }
}

void check_bindless_3d_texture_reads(bool typed) noexcept {
    Case test_case;
    make_case(test_case, bindless_args());
    auto *index = dispatch_index(test_case);
    auto *coords = test_case.builder.call(Type::of<uint3>(), xir::ResourceReadOp::BUFFER_READ,
                                         {test_case.arguments[6], index});
    auto access = xir::BindlessResourceAccess{.typed = typed, .uniform = false};
    auto *loaded = test_case.builder.call(
        Type::of<float4>(), xir::ResourceReadOp::BINDLESS_TEXTURE3D_READ,
        {test_case.arguments[0], index, coords}, access);
    auto *loaded_level = test_case.builder.call(
        Type::of<float4>(), xir::ResourceReadOp::BINDLESS_TEXTURE3D_READ_LEVEL,
        {test_case.arguments[0], index, coords, index}, access);
    auto *size = test_case.builder.call(
        Type::of<uint3>(), xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SIZE,
        {test_case.arguments[0], index}, access);
    auto *size_level = test_case.builder.call(
        Type::of<uint3>(), xir::ResourceQueryOp::BINDLESS_TEXTURE3D_SIZE_LEVEL,
        {test_case.arguments[0], index, index}, access);
    auto *sum = test_case.builder.call(Type::of<float4>(), xir::ArithmeticOp::BINARY_ADD,
                                       {loaded, loaded_level});
    test_case.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                           {test_case.arguments[4], index, sum});
    test_case.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                           {test_case.arguments[10], index, size});
    test_case.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                           {test_case.arguments[10], index, size_level});
    test_case.builder.return_void();
    auto text = expect_compile(test_case, 6u);
    expect(contains(text, "dx.op.textureLoad")) << text;
    expect(contains(text, "dx.op.getDimensions")) << text;
}

void check_bindless_sampling(bool typed) noexcept {
    Case test_case;
    make_case(test_case, bindless_args());
    auto *index = dispatch_index(test_case);
    auto *uv = test_case.builder.call(Type::of<float2>(), xir::ResourceReadOp::BUFFER_READ,
                                     {test_case.arguments[3], index});
    auto access = xir::BindlessResourceAccess{.typed = typed, .uniform = false};
    // A *typed* slot table carries no packed sampler selector (the DX runtime stores
    // one base descriptor index per array), so a typed sample must name its sampler
    // explicitly; the slot-authored variants only exist for a mixed layout.
    auto *sampled = test_case.builder.call(
        Type::of<float4>(), xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_SAMPLER,
        {test_case.arguments[0], index, uv, u32_constant(test_case, 1u),
         u32_constant(test_case, 2u)},
        access);
    auto *sampled_level = test_case.builder.call(
        Type::of<float4>(), xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_LEVEL_SAMPLER,
        {test_case.arguments[0], index, uv, f32_constant(test_case, 1.0f),
         u32_constant(test_case, 0u), u32_constant(test_case, 3u)},
        access);
    auto *sampled_grad = test_case.builder.call(
        Type::of<float4>(), xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD_SAMPLER,
        {test_case.arguments[0], index, uv, uv, uv, u32_constant(test_case, 0u),
         u32_constant(test_case, 0u)},
        access);
    auto *sampled_grad_level = test_case.builder.call(
        Type::of<float4>(), xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD_LEVEL_SAMPLER,
        {test_case.arguments[0], index, uv, uv, uv, f32_constant(test_case, 2.0f),
         u32_constant(test_case, 3u), u32_constant(test_case, 1u)},
        access);
    auto *sum = test_case.builder.call(Type::of<float4>(), xir::ArithmeticOp::BINARY_ADD,
                                       {sampled, sampled_level});
    auto *sum2 = test_case.builder.call(Type::of<float4>(), xir::ArithmeticOp::BINARY_ADD,
                                        {sampled_grad, sampled_grad_level});
    auto *sum4 = test_case.builder.call(Type::of<float4>(), xir::ArithmeticOp::BINARY_ADD,
                                        {sum, sum2});
    test_case.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                           {test_case.arguments[4], index, sum4});
    if (!typed) {
        // The mixed layout additionally carries a slot-authored sampler selector.
        auto *slot_sampled = test_case.builder.call(
            Type::of<float4>(), xir::ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE,
            {test_case.arguments[0], index, uv}, access);
        test_case.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                               {test_case.arguments[4], index, slot_sampled});
    }
    test_case.builder.return_void();
    auto text = expect_compile(test_case, 6u);
    expect(contains(text, "dx.op.sampleLevel")) << text;
    expect(contains(text, "dx.op.sampleGrad")) << text;
}

// A wave-uniform slot index must not be marked non-uniform; a divergent one must.
void check_bindless_uniformity() noexcept {
    Case divergent_case;
    make_case(divergent_case, bindless_args());
    {
        auto *index = dispatch_index(divergent_case);
        auto access = xir::BindlessResourceAccess{};
        auto *value = divergent_case.builder.call(
            Type::of<float>(), xir::ResourceReadOp::BINDLESS_BUFFER_READ,
            {divergent_case.arguments[0], index, index}, access);
        divergent_case.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                                    {divergent_case.arguments[5], index, value});
        divergent_case.builder.return_void();
    }
    Case uniform_case;
    make_case(uniform_case, bindless_args());
    {
        auto *index = dispatch_index(uniform_case);
        auto access = xir::BindlessResourceAccess{};
        // The slot is a kernel argument, which the uniformity analysis proves
        // workgroup-uniform.
        // A literal slot index is provably workgroup-uniform.
        auto *value = uniform_case.builder.call(
            Type::of<float>(), xir::ResourceReadOp::BINDLESS_BUFFER_READ,
            {uniform_case.arguments[0], u32_constant(uniform_case, 3u), index}, access);
        uniform_case.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                                  {uniform_case.arguments[5], index, value});
        uniform_case.builder.return_void();
    }
    auto divergent = expect_compile(divergent_case, 5u);
    auto uniform = expect_compile(uniform_case, 5u);
    expect(has_create_handle(divergent)) << divergent;
    expect(has_create_handle(uniform)) << uniform;
    expect(contains(divergent, "i1 true")) << divergent;
    expect(contains(uniform, "i1 false")) << uniform;
}

// The descriptor plan must reproduce the exact DX property order.
void check_property_order() noexcept {
    Case test_case;
    make_case(test_case, texture2d_float_args());
    auto *index = dispatch_index(test_case);
    auto *coords = test_case.builder.call(Type::of<uint2>(), xir::ResourceReadOp::BUFFER_READ,
                                         {test_case.arguments[1], index});
    auto *value = test_case.builder.call(Type::of<float4>(), xir::ResourceReadOp::TEXTURE2D_READ,
                                         {test_case.arguments[0], coords});
    test_case.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                           {test_case.arguments[2], index, value});
    test_case.builder.return_void();
    auto outcome = compile(test_case, 6u);
    expect(outcome.succeeded) << outcome.diagnostics;
    if (!outcome.succeeded) { return; }
    // [0] dispatch metadata, [1] sampler heap, then one property per resource
    // argument in AST order: texture SRV (t0), coords SRV (t1), output UAV (u0),
    // size-output SRV (t2) and uv SRV (t3).
    expect(outcome.properties.size() == 7u) << outcome.properties.size();
    expect(outcome.properties[0].type == lc::shader_abi::ShaderVariableType::ConstantValue);
    expect(outcome.properties[0].space_index == 4u);
    expect(outcome.properties[1].type == lc::shader_abi::ShaderVariableType::SamplerHeap);
    expect(outcome.properties[1].space_index == 1u);
    expect(outcome.properties[1].register_index == 0u);
    expect(outcome.properties[1].array_size == 16u);
    expect(outcome.properties[2].type == lc::shader_abi::ShaderVariableType::SRVTextureHeap);
    expect(outcome.properties[2].register_index == 0u);
    expect(outcome.properties[2].space_index == 0u);
    expect(outcome.properties[2].array_size == 1u);
    expect(outcome.properties[3].type == lc::shader_abi::ShaderVariableType::StructuredBuffer);
    expect(outcome.properties[3].register_index == 1u);
    expect(outcome.properties[4].type == lc::shader_abi::ShaderVariableType::RWStructuredBuffer);
    expect(outcome.properties[4].register_index == 0u);
    expect(!outcome.use_buffer_bindless);
    expect(!outcome.use_tex2d_bindless);
    expect(!outcome.use_tex3d_bindless);
}

// The global bindless heaps must follow `_Global` and use space 1, 2, 3 in the
// buffer/2D/3D order `CommandBuffer.cpp` binds.
void check_bindless_heap_order() noexcept {
    Case test_case;
    make_case(test_case, bindless_args());
    auto *index = dispatch_index(test_case);
    auto *coords = test_case.builder.call(Type::of<uint2>(), xir::ResourceReadOp::BUFFER_READ,
                                         {test_case.arguments[2], index});
    auto access = xir::BindlessResourceAccess{};
    auto *buffer_value = test_case.builder.call(
        Type::of<float>(), xir::ResourceReadOp::BINDLESS_BUFFER_READ,
        {test_case.arguments[0], index, index}, access);
    auto *tex2d = test_case.builder.call(
        Type::of<float4>(), xir::ResourceReadOp::BINDLESS_TEXTURE2D_READ,
        {test_case.arguments[0], index, coords}, access);
    auto *coords3 = test_case.builder.call(Type::of<uint3>(), xir::ResourceReadOp::BUFFER_READ,
                                          {test_case.arguments[6], index});
    auto *tex3d = test_case.builder.call(
        Type::of<float4>(), xir::ResourceReadOp::BINDLESS_TEXTURE3D_READ,
        {test_case.arguments[0], index, coords3}, access);
    auto *sum = test_case.builder.call(Type::of<float4>(), xir::ArithmeticOp::BINARY_ADD,
                                       {tex2d, tex3d});
    test_case.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                           {test_case.arguments[4], index, sum});
    static_cast<void>(buffer_value);
    test_case.builder.return_void();
    auto outcome = compile(test_case, 6u);
    expect(outcome.succeeded) << outcome.diagnostics;
    if (!outcome.succeeded) { return; }
    expect(outcome.use_buffer_bindless);
    expect(outcome.use_tex2d_bindless);
    expect(outcome.use_tex3d_bindless);
    // [0] dsp_c, [1] sampler heap, then - because this kernel has no uniform
    // argument - the three global heaps in space 1/2/3, followed by the per-argument
    // properties in AST order (the bindless slot table first).
    expect(outcome.properties.size() == 16u) << outcome.properties.size();
    auto heap_start = size_t{0u};
    for (auto i = 0u; i < outcome.properties.size(); ++i) {
        if (outcome.properties[i].array_size == ~0u) {
            heap_start = i;
            break;
        }
    }
    expect(heap_start == 2u) << heap_start;
    expect(outcome.properties[heap_start].type ==
           lc::shader_abi::ShaderVariableType::SRVBufferHeap);
    expect(outcome.properties[heap_start].space_index == 1u);
    expect(outcome.properties[heap_start + 1u].type ==
           lc::shader_abi::ShaderVariableType::SRVTextureHeap);
    expect(outcome.properties[heap_start + 1u].space_index == 2u);
    expect(outcome.properties[heap_start + 2u].type ==
           lc::shader_abi::ShaderVariableType::SRVTextureHeap);
    expect(outcome.properties[heap_start + 2u].space_index == 3u);
    expect(outcome.properties[heap_start].register_index == 0u);
}

// ---------------------------------------------------------------------------
// 3 - negative cases
// ---------------------------------------------------------------------------
void check_negative_cases() noexcept {
    // 3.1 bindless on a target without descriptor heaps
    {
        Case test_case;
    make_case(test_case, bindless_args());
        auto *index = dispatch_index(test_case);
        auto access = xir::BindlessResourceAccess{};
        auto *value = test_case.builder.call(
            Type::of<float>(), xir::ResourceReadOp::BINDLESS_BUFFER_READ,
            {test_case.arguments[0], index, index}, access);
        test_case.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                               {test_case.arguments[5], index, value});
        test_case.builder.return_void();
        expect_compile_failure(test_case, 6u, "enable_bindless", false);
    }
    // 3.2 bindless buffer writes stay rejected (no UAV-capable descriptor ABI)
    {
        Case test_case;
    make_case(test_case, bindless_args());
        auto *index = dispatch_index(test_case);
        auto access = xir::BindlessResourceAccess{};
        test_case.builder.call(xir::ResourceWriteOp::BINDLESS_BUFFER_WRITE,
                               {test_case.arguments[0], index, index, index}, access);
        test_case.builder.return_void();
        expect_compile_failure(test_case, 6u, "bindless buffer writes are rejected");
    }
    // 3.3 sampling and writing one direct texture in the same kernel
    {
        Case test_case;
    make_case(test_case, texture2d_float_args());
        auto *index = dispatch_index(test_case);
        auto *uv = test_case.builder.call(Type::of<float2>(), xir::ResourceReadOp::BUFFER_READ,
                                         {test_case.arguments[4], index});
        auto *coords = test_case.builder.call(Type::of<uint2>(), xir::ResourceReadOp::BUFFER_READ,
                                             {test_case.arguments[1], index});
        auto *value = test_case.builder.call(
            Type::of<float4>(), xir::ResourceQueryOp::TEXTURE2D_SAMPLE_LEVEL,
            {test_case.arguments[0], uv, f32_constant(test_case, 0.0f),
             u32_constant(test_case, 0u), u32_constant(test_case, 0u)});
        test_case.builder.call(xir::ResourceWriteOp::TEXTURE2D_WRITE,
                               {test_case.arguments[0], coords, value});
        test_case.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                               {test_case.arguments[2], index, value});
        test_case.builder.return_void();
        expect_compile_failure(test_case, 6u, "both sampled and written");
    }
    // 3.4 a constant sampler selector outside [0, 4)
    {
        Case test_case;
    make_case(test_case, texture2d_float_args());
        auto *index = dispatch_index(test_case);
        auto *uv = test_case.builder.call(Type::of<float2>(), xir::ResourceReadOp::BUFFER_READ,
                                         {test_case.arguments[4], index});
        auto *value = test_case.builder.call(
            Type::of<float4>(), xir::ResourceQueryOp::TEXTURE2D_SAMPLE,
            {test_case.arguments[0], uv, u32_constant(test_case, 4u),
             u32_constant(test_case, 0u)});
        test_case.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                               {test_case.arguments[2], index, value});
        test_case.builder.return_void();
        expect_compile_failure(test_case, 6u, "outside");
    }
    // 3.5 a UAV read + UAV write of one texture stays legal
    {
        Case test_case;
    make_case(test_case, texture2d_float_args());
        auto *index = dispatch_index(test_case);
        auto *coords = test_case.builder.call(Type::of<uint2>(), xir::ResourceReadOp::BUFFER_READ,
                                             {test_case.arguments[1], index});
        auto *loaded = test_case.builder.call(Type::of<float4>(),
                                             xir::ResourceReadOp::TEXTURE2D_READ,
                                             {test_case.arguments[0], coords});
        test_case.builder.call(xir::ResourceWriteOp::TEXTURE2D_WRITE,
                               {test_case.arguments[0], coords, loaded});
        test_case.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                               {test_case.arguments[2], index, loaded});
        test_case.builder.return_void();
        auto text = expect_compile(test_case, 6u);
        expect(contains(text, "dx.op.textureLoad")) << text;
        expect(contains(text, "dx.op.textureStore")) << text;
    }
}

// ---------------------------------------------------------------------------
// 4 - the native `bindless_upload` builtin
// ---------------------------------------------------------------------------
void check_bindless_upload_builtin() noexcept {
    for (auto sm : {5u, 6u, 9u}) {
        auto target = make_default_test_target(sm);
        auto artifact = build_native_builtin_bindless_upload(target);
        auto diagnostics = luisa::string{};
        for (auto &&diagnostic : artifact.diagnostics) {
            diagnostics += luisa::format("[{}] {}\n", diagnostic.stage, diagnostic.message);
        }
        expect(artifact.succeeded()) << diagnostics;
        if (!artifact.succeeded()) { continue; }
        expect(artifact.builtin_id.size() == 15u);
        expect(luisa::string_view{artifact.builtin_id.data(), artifact.builtin_id.size()} ==
               luisa::string_view{"bindless_upload"});
        expect(artifact.block_size.x == 256u);
        expect(artifact.block_size.y == 1u);
        expect(artifact.block_size.z == 1u);
        expect(artifact.codegen_abi_version == kDxilCodegenAbiVersion);
        expect(artifact.required_shader_model.major == 6u);
        expect(artifact.required_shader_model.minor == static_cast<uint32_t>(sm));
        // Exact manifest: `b0` constant buffer, `t0` sources, `u0` slot table.
        expect(artifact.properties.size() == 3u);
        expect(artifact.properties[0].type ==
               lc::shader_abi::ShaderVariableType::ConstantBuffer);
        expect(artifact.properties[0].register_index == 0u);
        expect(artifact.properties[0].space_index == 0u);
        expect(artifact.properties[0].array_size == 1u);
        expect(artifact.properties[1].type ==
               lc::shader_abi::ShaderVariableType::StructuredBuffer);
        expect(artifact.properties[1].register_index == 0u);
        expect(artifact.properties[1].space_index == 0u);
        expect(artifact.properties[2].type ==
               lc::shader_abi::ShaderVariableType::RWStructuredBuffer);
        expect(artifact.properties[2].register_index == 0u);
        expect(artifact.properties[2].space_index == 0u);
        auto bytes = luisa::span<const std::byte>{artifact.dxil_bytes.data(),
                                                 artifact.dxil_bytes.size()};
        expect(is_dxbc_container(bytes));
        auto error = luisa::string{};
        expect(validate_dxil_container(bytes, &error)) << error;
        auto text = disassemble_dxil_container(bytes, &error);
        expect(!text.empty()) << error;
        expect(contains(text, "dx.op.threadId")) << text;
        expect(contains(text, "dx.op.bufferLoad")) << text;
        expect(contains(text, "dx.op.bufferStore")) << text;
        expect(!contains(text, "dx.op.rawBufferStore")) << text;
        if (sm >= 6u) { expect(contains(text, "dx.op.annotateHandle")) << text; }
        // Determinism: a second compile is byte-identical with the same digest.
        auto again = build_native_builtin_bindless_upload(target);
        expect(again.succeeded());
        expect(again.dxil_bytes.size() == artifact.dxil_bytes.size());
        expect(again.digest.to_string(false) == artifact.digest.to_string(false));
        expect(std::memcmp(again.dxil_bytes.data(), artifact.dxil_bytes.data(),
                           artifact.dxil_bytes.size()) == 0);
    }
    // An invalid target is rejected instead of producing bytes.
    auto invalid = DxilTarget{};
    invalid.max_shader_model = luisa::dxil::ShaderModel::cs(5u, 0u);
    invalid.min_shader_model = luisa::dxil::ShaderModel::cs(5u, 0u);
    auto rejected = build_native_builtin_bindless_upload(invalid);
    expect(!rejected.succeeded());
    expect(!rejected.diagnostics.empty());
}

// ---------------------------------------------------------------------------
// 5 - the native `accel_process` and `cluster_build_info` builtins (M4c-1)
// ---------------------------------------------------------------------------

// One expected manifest entry. Every internal builtin declares all of its
// properties in space 0 with `array_size == 1`, so only the variable type and the
// shader register vary between them.
struct ExpectedProperty {
    lc::shader_abi::ShaderVariableType type;
    uint32_t register_index;
};

[[nodiscard]] bool matches_manifest(const DxilBuiltinArtifact &artifact,
                                   luisa::span<const ExpectedProperty> expected) noexcept {
    if (artifact.properties.size() != expected.size()) { return false; }
    for (auto i = 0u; i < static_cast<uint32_t>(expected.size()); ++i) {
        auto &&property = artifact.properties[i];
        if (property.type != expected[i].type ||
            property.register_index != expected[i].register_index ||
            property.space_index != 0u || property.array_size != 1u) {
            return false;
        }
    }
    return true;
}

// Formats every diagnostic of one artifact so a failing expectation reports the
// native reason instead of only `false`.
[[nodiscard]] luisa::string format_artifact_diagnostics(
    const DxilBuiltinArtifact &artifact) noexcept {
    auto text = luisa::string{};
    for (auto &&diagnostic : artifact.diagnostics) {
        text += luisa::format("[{}] {}\n", diagnostic.stage, diagnostic.message);
    }
    return text;
}

// The ABI of `accel_process` is fixed by `TopAccel::Build()`: `b0` the dispatch
// size/capacity block, `t0` the pending `InputInst` records, `u0` the instance
// buffer. The kernel only ever moves `i32` words, so it must not require any
// optional target feature.
void check_accel_process_builtin() noexcept {
    const ExpectedProperty manifest[] = {
        {lc::shader_abi::ShaderVariableType::ConstantBuffer, 0u},
        {lc::shader_abi::ShaderVariableType::StructuredBuffer, 0u},
        {lc::shader_abi::ShaderVariableType::RWStructuredBuffer, 0u},
    };
    for (auto sm : {5u, 6u, 9u}) {
        auto target = make_default_test_target(sm);
        auto artifact = build_native_builtin_accel_process(target);
        expect(artifact.succeeded()) << format_artifact_diagnostics(artifact);
        if (!artifact.succeeded()) { continue; }
        expect(luisa::string_view{artifact.builtin_id.data(), artifact.builtin_id.size()} ==
               luisa::string_view{"accel_process"});
        expect(artifact.codegen_abi_version == kDxilCodegenAbiVersion);
        expect(artifact.required_shader_model.major == 6u);
        expect(artifact.required_shader_model.minor == static_cast<uint32_t>(sm));
        expect(artifact.required_target_features == DxilTargetFeatureMask::None);
        expect(artifact.block_size.x == 256u);
        expect(artifact.block_size.y == 1u);
        expect(artifact.block_size.z == 1u);
        // Exact manifest: `b0` constants, `t0` records, `u0` instance buffer.
        expect(matches_manifest(
            artifact, luisa::span<const ExpectedProperty>{manifest, 3u}))
            << "properties: " << static_cast<uint32_t>(artifact.properties.size());
        auto bytes = luisa::span<const std::byte>{artifact.dxil_bytes.data(),
                                                 artifact.dxil_bytes.size()};
        expect(is_dxbc_container(bytes));
        auto error = luisa::string{};
        expect(validate_dxil_container(bytes, &error)) << error;
        auto text = disassemble_dxil_container(bytes, &error);
        expect(!text.empty()) << error;
        expect(contains(text, "dx.op.threadId")) << text;
        expect(contains(text, "dx.op.cbufferLoadLegacy")) << text;
        expect(contains(text, "dx.op.bufferLoad")) << text;
        expect(contains(text, "dx.op.bufferStore")) << text;
        if (sm >= 6u) { expect(contains(text, "dx.op.annotateHandle")) << text; }
        // Determinism: a second compile is byte-identical with the same digest.
        auto again = build_native_builtin_accel_process(target);
        expect(again.succeeded()) << format_artifact_diagnostics(again);
        expect(again.dxil_bytes.size() == artifact.dxil_bytes.size());
        expect(again.digest.to_string(false) == artifact.digest.to_string(false));
        expect(std::memcmp(again.dxil_bytes.data(), artifact.dxil_bytes.data(),
                           artifact.dxil_bytes.size()) == 0);
    }
    // An invalid target is rejected instead of producing bytes.
    auto invalid = DxilTarget{};
    invalid.max_shader_model = luisa::dxil::ShaderModel::cs(5u, 0u);
    invalid.min_shader_model = luisa::dxil::ShaderModel::cs(5u, 0u);
    auto rejected = build_native_builtin_accel_process(invalid);
    expect(!rejected.succeeded());
    expect(!rejected.diagnostics.empty());
}

// The ABI of `cluster_build_info` is fixed by `ClusterAccel`: `b0` the conversion
// constants, `t0` the `ClusterBuildInfo` records and the eight UAVs `u0..u7`. The
// producer must express every 64-bit value as two `i32` words, so the artifact
// needs no `Int64Ops`/`Native16Bit` and validates from SM 6.5 to SM 6.9.
void check_cluster_build_info_builtin() noexcept {
    const ExpectedProperty manifest[] = {
        {lc::shader_abi::ShaderVariableType::ConstantBuffer, 0u},
        {lc::shader_abi::ShaderVariableType::StructuredBuffer, 0u},
        {lc::shader_abi::ShaderVariableType::RWStructuredBuffer, 0u},
        {lc::shader_abi::ShaderVariableType::RWStructuredBuffer, 1u},
        {lc::shader_abi::ShaderVariableType::RWStructuredBuffer, 2u},
        {lc::shader_abi::ShaderVariableType::RWStructuredBuffer, 3u},
        {lc::shader_abi::ShaderVariableType::RWStructuredBuffer, 4u},
        {lc::shader_abi::ShaderVariableType::RWStructuredBuffer, 5u},
        {lc::shader_abi::ShaderVariableType::RWStructuredBuffer, 6u},
        {lc::shader_abi::ShaderVariableType::RWStructuredBuffer, 7u},
    };
    for (auto sm : {5u, 6u, 9u}) {
        auto target = make_default_test_target(sm);
        auto artifact = build_native_builtin_cluster_build_info(target);
        expect(artifact.succeeded()) << format_artifact_diagnostics(artifact);
        if (!artifact.succeeded()) { continue; }
        expect(luisa::string_view{artifact.builtin_id.data(), artifact.builtin_id.size()} ==
               luisa::string_view{"cluster_build_info"});
        expect(artifact.codegen_abi_version == kDxilCodegenAbiVersion);
        expect(artifact.required_shader_model.major == 6u);
        expect(artifact.required_shader_model.minor == static_cast<uint32_t>(sm));
        // No 64-bit or 16-bit type is emitted, so nothing optional is required.
        expect(artifact.required_target_features == DxilTargetFeatureMask::None);
        expect(artifact.block_size.x == 256u);
        expect(artifact.block_size.y == 1u);
        expect(artifact.block_size.z == 1u);
        // Exact manifest: `b0`, `t0` and the eight UAVs `u0..u7`.
        expect(matches_manifest(
            artifact, luisa::span<const ExpectedProperty>{manifest, 10u}))
            << "properties: " << static_cast<uint32_t>(artifact.properties.size());
        auto bytes = luisa::span<const std::byte>{artifact.dxil_bytes.data(),
                                                 artifact.dxil_bytes.size()};
        expect(is_dxbc_container(bytes));
        auto error = luisa::string{};
        expect(validate_dxil_container(bytes, &error)) << error;
        auto text = disassemble_dxil_container(bytes, &error);
        expect(!text.empty()) << error;
        expect(contains(text, "dx.op.threadId")) << text;
        expect(contains(text, "dx.op.cbufferLoadLegacy")) << text;
        expect(contains(text, "dx.op.bufferLoad")) << text;
        expect(contains(text, "dx.op.bufferStore")) << text;
        expect(contains(text, "dx.op.atomicBinOp")) << text;
        if (sm >= 6u) { expect(contains(text, "dx.op.annotateHandle")) << text; }
        // Determinism: a second compile is byte-identical with the same digest.
        auto again = build_native_builtin_cluster_build_info(target);
        expect(again.succeeded()) << format_artifact_diagnostics(again);
        expect(again.dxil_bytes.size() == artifact.dxil_bytes.size());
        expect(again.digest.to_string(false) == artifact.digest.to_string(false));
        expect(std::memcmp(again.dxil_bytes.data(), artifact.dxil_bytes.data(),
                           artifact.dxil_bytes.size()) == 0);
    }
    // An invalid target is rejected instead of producing bytes.
    auto invalid = DxilTarget{};
    invalid.max_shader_model = luisa::dxil::ShaderModel::cs(5u, 0u);
    invalid.min_shader_model = luisa::dxil::ShaderModel::cs(5u, 0u);
    auto rejected = build_native_builtin_cluster_build_info(invalid);
    expect(!rejected.succeeded());
    expect(!rejected.diagnostics.empty());
}

// The ABI of `accel_archive_checksum` is fixed by `DxAccelArchiveExt`: `b0` the
// five root constants, `t0` the raw archive payload and `u0` the four-lane hash
// accumulator. The kernel is a pure 32-bit permutation plus one thread-group tree
// reduction, so it must validate from SM 6.5 to SM 6.9 and require no optional
// target feature (in particular the 64-bit, 16-bit and wave feature bits).
void check_accel_archive_checksum_builtin() noexcept {
    const ExpectedProperty manifest[] = {
        {lc::shader_abi::ShaderVariableType::ConstantBuffer, 0u},
        {lc::shader_abi::ShaderVariableType::StructuredBuffer, 0u},
        {lc::shader_abi::ShaderVariableType::RWStructuredBuffer, 0u},
    };
    for (auto sm : {5u, 6u, 9u}) {
        auto target = make_default_test_target(sm);
        auto artifact = build_native_builtin_accel_archive_checksum(target);
        expect(artifact.succeeded()) << format_artifact_diagnostics(artifact);
        if (!artifact.succeeded()) { continue; }
        expect(luisa::string_view{artifact.builtin_id.data(), artifact.builtin_id.size()} ==
               luisa::string_view{"accel_archive_checksum"});
        expect(artifact.codegen_abi_version == kDxilCodegenAbiVersion);
        expect(artifact.required_shader_model.major == 6u);
        expect(artifact.required_shader_model.minor == static_cast<uint32_t>(sm));
        expect(artifact.required_target_features == DxilTargetFeatureMask::None);
        expect(artifact.block_size.x == 256u);
        expect(artifact.block_size.y == 1u);
        expect(artifact.block_size.z == 1u);
        // Exact manifest: `b0` constants, `t0` raw payload, `u0` hash accumulator.
        expect(matches_manifest(
            artifact, luisa::span<const ExpectedProperty>{manifest, 3u}))
            << "properties: " << static_cast<uint32_t>(artifact.properties.size());
        auto bytes = luisa::span<const std::byte>{artifact.dxil_bytes.data(),
                                                 artifact.dxil_bytes.size()};
        expect(is_dxbc_container(bytes));
        auto error = luisa::string{};
        expect(validate_dxil_container(bytes, &error)) << error;
        auto text = disassemble_dxil_container(bytes, &error);
        expect(!text.empty()) << error;
        expect(contains(text, "dx.op.threadId")) << text;
        expect(contains(text, "dx.op.threadIdInGroup")) << text;
        expect(contains(text, "dx.op.cbufferLoadLegacy")) << text;
        // A raw byte-addressed load, not a structured `bufferLoad`.
        expect(contains(text, "dx.op.rawBufferLoad")) << text;
        expect(contains(text, "dx.op.barrier")) << text;
        expect(contains(text, "dx.op.atomicBinOp")) << text;
        // The reduction lives in thread-group memory (address space 3).
        expect(contains(text, "addrspace(3)")) << text;
        if (sm >= 6u) { expect(contains(text, "dx.op.annotateHandle")) << text; }
        // Determinism: a second compile is byte-identical with the same digest.
        auto again = build_native_builtin_accel_archive_checksum(target);
        expect(again.succeeded()) << format_artifact_diagnostics(again);
        expect(again.dxil_bytes.size() == artifact.dxil_bytes.size());
        expect(again.digest.to_string(false) == artifact.digest.to_string(false));
        expect(std::memcmp(again.dxil_bytes.data(), artifact.dxil_bytes.data(),
                           artifact.dxil_bytes.size()) == 0);
    }
    // An invalid target is rejected instead of producing bytes.
    auto invalid = DxilTarget{};
    invalid.max_shader_model = luisa::dxil::ShaderModel::cs(5u, 0u);
    invalid.min_shader_model = luisa::dxil::ShaderModel::cs(5u, 0u);
    auto rejected = build_native_builtin_accel_archive_checksum(invalid);
    expect(!rejected.succeeded());
    expect(!rejected.diagnostics.empty());
}

// ---------------------------------------------------------------------------
// 6 - bindless buffer alignment proofs, per-BB CSE, and branch dominance
// ---------------------------------------------------------------------------
[[nodiscard]] size_t count_dxil_lines_containing(luisa::string_view text,
                                                 luisa::string_view needle,
                                                 luisa::string_view also_required = {}) noexcept {
    size_t count = 0u;
    bool in_function = false;
    size_t pos = 0u;
    while (pos < text.size()) {
        auto nl = text.find('\n', pos);
        auto end = nl == luisa::string_view::npos ? text.size() : nl;
        auto line = text.substr(pos, end - pos);
        if (!line.empty() && line.back() == '\r') { line.remove_suffix(1u); }
        pos = nl == luisa::string_view::npos ? text.size() : nl + 1u;
        if (line.starts_with("define ")) { in_function = true; continue; }
        if (in_function && line == "}") { in_function = false; continue; }
        if (!in_function) { continue; }
        if (line.find(needle) != luisa::string_view::npos &&
            (also_required.empty() || line.find(also_required) != luisa::string_view::npos)) {
            ++count;
        }
    }
    return count;
}

void check_bindless_buffer_alignment_and_cse() noexcept {
    Kernel1D typed_uint4_kernel = [](BindlessVar pages, BufferUInt4 out) noexcept {
        set_block_size(64u);
        UInt tid = dispatch_id().x;
        UInt slot = (tid >> 6u) & 255u;
        UInt base = tid * 4u;
        auto buf = pages.buffer<uint4>(slot);
        auto a = buf.read(base);
        auto b = buf.read(base + 1u);
        auto c = buf.read(base + 2u);
        auto d = buf.read(base + 3u);
        out.write(tid, (a ^ b) + (c ^ d));
    };
    Kernel1D byte_aligned16_kernel = [](BindlessVar pages, BufferUInt4 out) noexcept {
        set_block_size(64u);
        UInt tid = dispatch_id().x;
        UInt slot = (tid >> 6u) & 255u;
        UInt base = tid * 4u;
        auto bb = pages.byte_buffer(slot);
        auto a = bb.read<uint4>(base * 16u);
        auto b = bb.read<uint4>((base + 1u) * 16u);
        auto c = bb.read<uint4>((base + 2u) * 16u);
        auto d = bb.read<uint4>((base + 3u) * 16u);
        out.write(tid, (a ^ b) + (c ^ d));
    };

    for (auto kernel_fn : {typed_uint4_kernel.function()->function(),
                           byte_aligned16_kernel.function()->function()}) {
        for (auto sm : {5u, 6u}) {
            for (auto optimize : {false, true}) {
                auto target = make_default_test_target(sm);
                target.enable_bindless = true;
                ShaderOption opt{.enable_cache = false, .enable_driver_optimization = optimize};
                auto result = compile_dxil(kernel_fn, opt, target);
                expect(result.succeeded()) << result.format_diagnostics();
                if (!result) { continue; }
                auto bytes = luisa::span<const std::byte>{
                    result.dxil_container.data(), result.dxil_container.size()};
                luisa::string error;
                expect(validate_dxil_container(bytes, &error)) << error;
                auto text = disassemble_dxil_container(bytes, &error);
                expect(!text.empty()) << error;

                // All 4 uint4 reads must carry 16-byte alignment (no i32 1 degradation).
                auto raw_loads = count_dxil_lines_containing(text, "@dx.op.rawBufferLoad");
                auto raw_align16 = count_dxil_lines_containing(text, "@dx.op.rawBufferLoad", "i8 15, i32 16)");
                auto raw_align1 = count_dxil_lines_containing(text, "@dx.op.rawBufferLoad", "i32 1)");
                expect(raw_loads == 4u) << "sm=6." << sm << " opt=" << optimize << " raw_loads=" << raw_loads << "\n" << text;
                expect(raw_align16 == 4u) << "sm=6." << sm << " opt=" << optimize << " raw_align16=" << raw_align16 << "\n" << text;
                expect(raw_align1 == 0u) << "sm=6." << sm << " opt=" << optimize << " raw_align1=" << raw_align1 << "\n" << text;

                // Same-block CSE: 4 consecutive accesses to the same (array, slot) must emit
                // exactly 1 bdls_table bufferLoad and 1 non-uniform createHandle*.
                auto table_loads = count_dxil_lines_containing(text, "@dx.op.bufferLoad");
                auto non_uniform_handles = count_dxil_lines_containing(text, "@dx.op.createHandle", "i1 true)");
                expect(table_loads == 1u) << "sm=6." << sm << " opt=" << optimize << " table_loads=" << table_loads << "\n" << text;
                expect(non_uniform_handles == 1u) << "sm=6." << sm << " opt=" << optimize << " non_uniform_handles=" << non_uniform_handles << "\n" << text;
            }
        }
    }
}

void check_bindless_buffer_branch_dominance() noexcept {
    Kernel1D if_else_merge = [](BindlessVar pages, BufferUInt4 out) noexcept {
        set_block_size(64u);
        UInt tid = dispatch_id().x;
        UInt slot = (tid >> 4u) & 255u;
        UInt base = tid * 4u;
        UInt4 acc = make_uint4(0u);
        $if ((tid & 1u) == 0u) {
            acc = pages.buffer<uint4>(slot).read(base);
        } $else {
            acc = pages.buffer<uint4>(slot).read(base + 1u);
        };
        auto tail = pages.buffer<uint4>(slot).read(base + 2u);
        out.write(tid, acc + tail);
    };
    Kernel1D if_only_merge = [](BindlessVar pages, BufferUInt4 out) noexcept {
        set_block_size(64u);
        UInt tid = dispatch_id().x;
        UInt slot = (tid >> 4u) & 255u;
        UInt base = tid * 4u;
        UInt4 acc = make_uint4(7u);
        $if ((tid & 3u) != 0u) {
            acc = pages.buffer<uint4>(slot).read(base);
        };
        auto tail = pages.buffer<uint4>(slot).read(base + 1u);
        out.write(tid, acc ^ tail);
    };

    for (auto kernel_fn : {if_else_merge.function()->function(),
                           if_only_merge.function()->function()}) {
        for (auto sm : {5u, 6u}) {
            for (auto optimize : {false, true}) {
                auto target = make_default_test_target(sm);
                target.enable_bindless = true;
                ShaderOption opt{.enable_cache = false, .enable_driver_optimization = optimize};
                auto result = compile_dxil(kernel_fn, opt, target);
                expect(result.succeeded()) << "sm=6." << sm << " opt=" << optimize << "\n"
                                           << result.format_diagnostics();
                if (!result) { continue; }
                auto bytes = luisa::span<const std::byte>{
                    result.dxil_container.data(), result.dxil_container.size()};
                luisa::string error;
                expect(validate_dxil_container(bytes, &error))
                    << "dominance validation failed for sm=6." << sm << " opt=" << optimize << ": " << error;
                auto text = disassemble_dxil_container(bytes, &error);
                expect(!text.empty()) << error;
                expect(count_dxil_lines_containing(text, "@dx.op.rawBufferLoad", "i32 1)") == 0u) << text;
            }
        }
    }
}

}// namespace

int main() {
    "dxil_xir_direct_texture_reads"_test = [] { check_direct_texture_reads(); };
    "dxil_xir_direct_texture3d_reads"_test = [] { check_direct_texture3d_reads(); };
    "dxil_xir_direct_texture_channel_types"_test = [] { check_direct_texture_channel_types(); };
    "dxil_xir_direct_texture_write"_test = [] { check_direct_texture_write(); };
    "dxil_xir_direct_texture_sampling"_test = [] { check_direct_texture_sampling(); };
    "dxil_xir_bindless_buffer_reads"_test = [] { check_bindless_buffer_reads(false); };
    "dxil_xir_bindless_typed_buffer_reads"_test = [] { check_bindless_buffer_reads(true); };
    "dxil_xir_bindless_texture_reads"_test = [] { check_bindless_texture_reads(false); };
    "dxil_xir_bindless_typed_texture_reads"_test = [] { check_bindless_texture_reads(true); };
    "dxil_xir_bindless_3d_texture_reads"_test = [] { check_bindless_3d_texture_reads(false); };
    "dxil_xir_bindless_typed_3d_texture_reads"_test = [] {
        check_bindless_3d_texture_reads(true);
    };
    "dxil_xir_bindless_sampling"_test = [] { check_bindless_sampling(false); };
    "dxil_xir_bindless_typed_sampling"_test = [] { check_bindless_sampling(true); };
    "dxil_xir_bindless_uniformity"_test = [] { check_bindless_uniformity(); };
    "dxil_xir_resource_property_order"_test = [] { check_property_order(); };
    "dxil_xir_bindless_heap_order"_test = [] { check_bindless_heap_order(); };
    "dxil_xir_resource_negative_cases"_test = [] { check_negative_cases(); };
    "dxil_native_builtin_bindless_upload"_test = [] { check_bindless_upload_builtin(); };
    "dxil_native_builtin_accel_process"_test = [] { check_accel_process_builtin(); };
    "dxil_native_builtin_cluster_build_info"_test = [] { check_cluster_build_info_builtin(); };
    "dxil_native_builtin_accel_archive_checksum"_test = [] {
        check_accel_archive_checksum_builtin();
    };
    "dxil_xir_bindless_buffer_alignment_and_cse"_test = [] {
        check_bindless_buffer_alignment_and_cse();
    };
    "dxil_xir_bindless_buffer_branch_dominance"_test = [] {
        check_bindless_buffer_branch_dominance();
    };
    return 0;
}