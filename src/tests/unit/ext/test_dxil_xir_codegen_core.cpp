// Boost.UT host test for the M1 executable compute vertical slice of the native
// XIR -> DXIL compiler (`src/backends/common/dxil/dxil_codegen`), target
// `test_dxil_xir_codegen_core` of plan 06 §2.
//
// Coverage:
//  1  exact-XIR `out[i] = i * scale + bias` (float32 and uint32) through the
//     no-normalization entry `compile_dxil_xir`, including a full container
//     validation with the builder's own validator;
//  2  the same kernels through the AST entry `compile_dxil`, which is the whole
//     AST -> XIR -> normalized XIR -> DXIL pipeline;
//  3  element-wise vector kernels (`float4`, `uint3`, `int2`) reading a vector
//     buffer and adding a vector uniform, i.e. the `rawBufferLoad` mask/lane
//     assembly path plus the vector uniform load from `_Global`;
//  4  dispatch-bounds guard and raw buffer access verification through the
//     O0 disassembly (`threadId`, `cbufferLoadLegacy`, `icmp uge`, `br`,
//     `rawBufferLoad`, `rawBufferStore`);
//  5  container validation at every optimization level O0..O3;
//  6  a parallel determinism test: 16 threads compiling the same kernel must
//     produce byte-identical containers and identical 16-byte hashes.
//
// The translation unit includes only public project headers: no HLSL header, no
// DXC SDK, no LLVM header and no Win32 header is visible (plan 08 §1).
#include "ut/ut.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#include <luisa/core/platform.h>
#include <luisa/core/stl/format.h>
#include <luisa/core/stl/string.h>
#include <luisa/dsl/sugar.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/instructions/return.h>
#include <luisa/xir/passes/cost_model.h>
#include <luisa/xir/verifier.h>
#include "dxil_codegen/dump_dxil.h"
#include "dxil_codegen/entry.h"
#include "dxil_codegen/layout.h"
#include "dxil_codegen/normalize.h"
#include "dxil_codegen/resource_plan.h"
#include "dxil_codegen/target.h"
#include "dxil_test_utils.h"

using namespace boost::ut;
using namespace boost::ut::literals;
using namespace luisa;
using namespace luisa::compute;
using namespace lc::dxil;
using namespace lc::dxil::test;

namespace {

// `Kernel1D` records [numthreads(256, 1, 1)], so every hand-written XIR module
// that is compiled together with a `Kernel1D` must agree with that block size.
constexpr auto k_kernel_block_size = luisa::uint3{256u, 1u, 1u};

[[nodiscard]] luisa::uint3 kernel_block_size() noexcept {
    return k_kernel_block_size;
}

[[nodiscard]] const Type *scalar_type_of(bool is_float) noexcept {
    return is_float ? Type::of<float>() : Type::of<uint32_t>();
}

// Exact XIR for `out[i] = i * scale + bias` (or the uint32 form, which needs no
// int-to-float cast). This is exactly the raw-CFG shape the AST path produces
// after normalization, which makes it a real handoff fixture instead of a
// hand-written "easier" module.
[[nodiscard]] luisa::unique_ptr<xir::Module> make_scale_bias_module(bool is_float) noexcept {
    auto module = luisa::make_unique<xir::Module>();
    auto *kernel = module->create_kernel();
    kernel->set_block_size(kernel_block_size());
    auto *scalar = scalar_type_of(is_float);
    auto *buffer_arg = kernel->create_resource_argument(Type::buffer(scalar));
    auto *scale_arg = kernel->create_value_argument(scalar);
    auto *bias_arg = kernel->create_value_argument(scalar);
    auto *body = kernel->create_body_block();
    xir::XIRBuilder builder;
    builder.set_insertion_point(body);
    auto *dispatch_id = module->create_dispatch_id();
    auto zero_value = uint32_t{0u};
    auto *zero = module->create_constant(Type::of<uint32_t>(), &zero_value);
    auto *index = builder.call(Type::of<uint32_t>(), xir::ArithmeticOp::EXTRACT,
                               {dispatch_id, zero});
    luisa::compute::xir::Value *coerced = index;
    if (is_float) { coerced = builder.static_cast_(Type::of<float>(), index); }
    auto *product = builder.call(scalar, xir::ArithmeticOp::BINARY_MUL,
                                 {coerced, scale_arg});
    auto *sum = builder.call(scalar, xir::ArithmeticOp::BINARY_ADD,
                             {product, bias_arg});
    builder.call(xir::ResourceWriteOp::BUFFER_WRITE, {buffer_arg, index, sum});
    builder.return_void();
    return module;
}

// Exact XIR for `out[i] = in[i] + uniform` with a vector element type.
[[nodiscard]] luisa::unique_ptr<xir::Module> make_vector_add_module(const Type *vector) noexcept {
    auto module = luisa::make_unique<xir::Module>();
    auto *kernel = module->create_kernel();
    kernel->set_block_size(kernel_block_size());
    auto *output_arg = kernel->create_resource_argument(Type::buffer(vector));
    auto *input_arg = kernel->create_resource_argument(Type::buffer(vector));
    auto *uniform_arg = kernel->create_value_argument(vector);
    auto *body = kernel->create_body_block();
    xir::XIRBuilder builder;
    builder.set_insertion_point(body);
    auto *dispatch_id = module->create_dispatch_id();
    auto zero_value = uint32_t{0u};
    auto *zero = module->create_constant(Type::of<uint32_t>(), &zero_value);
    auto *index = builder.call(Type::of<uint32_t>(), xir::ArithmeticOp::EXTRACT,
                               {dispatch_id, zero});
    auto *loaded = builder.call(vector, xir::ResourceReadOp::BUFFER_READ,
                                {input_arg, index});
    auto *sum = builder.call(vector, xir::ArithmeticOp::BINARY_ADD,
                             {loaded, uniform_arg});
    builder.call(xir::ResourceWriteOp::BUFFER_WRITE, {output_arg, index, sum});
    builder.return_void();
    return module;
}

[[nodiscard]] bool contains_case_insensitive(luisa::string_view haystack,
                                             luisa::string_view needle) noexcept {
    if (needle.empty()) { return true; }
    auto lowercase = [](char c) noexcept {
        return static_cast<char>((c >= 'A' && c <= 'Z') ? (c - 'A' + 'a') : c);
    };
    for (auto i = size_t{0u}; i + needle.size() <= haystack.size(); ++i) {
        auto matched = true;
        for (auto j = size_t{0u}; j < needle.size(); ++j) {
            if (lowercase(haystack[i + j]) != lowercase(needle[j])) {
                matched = false;
                break;
            }
        }
        if (matched) { return true; }
    }
    return false;
}

// Compiles an exact-XIR module and asserts the complete success contract.
void expect_exact_xir_success(luisa::unique_ptr<xir::Module> module,
                              Function ast_kernel,
                              bool expect_uniform_block) noexcept {
    auto target = make_default_test_target(5u);
    auto result = compile_dxil_xir(ast_kernel, module.get(),
                                   ShaderOption{.enable_cache = false}, target);
    expect(result.succeeded()) << result.format_diagnostics().c_str();
    expect(!result.dxil_container.empty());
    expect(is_dxbc_container(luisa::span<const std::byte>{result.dxil_container.data(),
                                                          result.dxil_container.size()}));
    auto error = luisa::string{};
    expect(validate_dxil_container(
        luisa::span<const std::byte>{result.dxil_container.data(),
                                     result.dxil_container.size()},
        &error))
        << error.c_str();
    expect(result.validation_count == 0u);
    expect(result.shader_model == target.max_shader_model);
    expect(result.block_size.x == kernel_block_size().x);
    expect(result.block_size.y == kernel_block_size().y);
    expect(result.block_size.z == kernel_block_size().z);
    // Property [0] is the dispatch metadata root constant, [1] is the sampler
    // heap, [2] (optional) is `_Global`, then one entry per buffer argument.
    expect(result.properties.size() >= 2u);
    if (result.properties.size() >= 2u) {
        expect(result.properties[0].type ==
               lc::shader_abi::ShaderVariableType::ConstantValue);
        expect(result.properties[0].space_index == 4u)
            << "space_index holds the root-constant dword count";
        expect(result.properties[0].register_index == 0u);
        expect(result.properties[1].type ==
               lc::shader_abi::ShaderVariableType::SamplerHeap);
        expect(result.properties[1].space_index == 1u);
        expect(result.properties[1].array_size == 16u);
    }
    auto has_uniform_block = result.properties.size() >= 3u &&
                             result.properties[2].type ==
                                 lc::shader_abi::ShaderVariableType::StructuredBuffer &&
                             result.properties[2].space_index == 0u &&
                             result.properties[2].register_index == 0u;
    expect(has_uniform_block == expect_uniform_block)
        << "the `_Global` property must be present only when the argument block "
           "carries bytes";
    // The argument usage table is parallel to the AST arguments.
    expect(result.argument_usages.size() == ast_kernel.arguments().size());
    auto hash_is_zero = true;
    for (auto byte : result.shader_hash) {
        if (byte != 0u) {
            hash_is_zero = false;
            break;
        }
    }
    expect(!hash_is_zero) << "a validated container must carry a HASH digest";
}

// Compiles an AST kernel and asserts the complete success contract.
void expect_ast_success(Function ast_kernel, bool expect_uniform_block) noexcept {
    auto target = make_default_test_target(5u);
    auto result = compile_dxil(ast_kernel, ShaderOption{.enable_cache = false}, target);
    expect(result.succeeded()) << result.format_diagnostics().c_str();
    expect(!result.dxil_container.empty());
    auto error = luisa::string{};
    expect(validate_dxil_container(
        luisa::span<const std::byte>{result.dxil_container.data(),
                                     result.dxil_container.size()},
        &error))
        << error.c_str();
    expect(result.properties.size() >= 2u);
    auto has_uniform_block = result.properties.size() >= 3u &&
                             result.properties[2].type ==
                                 lc::shader_abi::ShaderVariableType::StructuredBuffer;
    expect(has_uniform_block == expect_uniform_block);
    expect(result.argument_usages.size() == ast_kernel.arguments().size());
}

// Disassembles a produced container through the public facade.
[[nodiscard]] luisa::string disassemble(const DxilResult &result) noexcept {
    auto error = luisa::string{};
    auto text = disassemble_dxil_container(
        luisa::span<const std::byte>{result.dxil_container.data(),
                                     result.dxil_container.size()},
        &error);
    (void)error;
    return text;
}

#if defined(_MSC_VER)
// Sets/clears `LUISA_DXIL_OPT_LEVEL` for the current process (the native opt
// level is an environment policy, so this is the only public way to force it).
struct DxilOptLevelGuard {
    explicit DxilOptLevelGuard(luisa::string_view level) noexcept {
        _putenv_s("LUISA_DXIL_OPT_LEVEL", luisa::string{level}.c_str());
    }
    ~DxilOptLevelGuard() noexcept { _putenv_s("LUISA_DXIL_OPT_LEVEL", ""); }
    DxilOptLevelGuard(const DxilOptLevelGuard &) = delete;
    DxilOptLevelGuard &operator=(const DxilOptLevelGuard &) = delete;
};
#else
struct DxilOptLevelGuard {
    explicit DxilOptLevelGuard(luisa::string_view) noexcept {}
};
#endif

// On-error dump fixtures: a fresh directory per test plus a scoped
// `LUISA_DUMP_SOURCE` so a dump can never escape into the machine temp
// directory or leak between tests. `LUISA_DUMP_ON_ERROR` alone must not enable
// dumping, so the fixture never sets it.
[[nodiscard]] std::filesystem::path make_fresh_dump_directory() noexcept {
    static std::atomic<uint64_t> counter{0u};
    std::error_code error;
    auto base = std::filesystem::temp_directory_path(error);
    if (error || base.empty()) { base = std::filesystem::path{"."}; }
    auto name = luisa::format(
        "luisa_dxil_dump_{}_{:x}",
        std::chrono::steady_clock::now().time_since_epoch().count(),
        counter.fetch_add(1u, std::memory_order_relaxed));
    auto directory = base / luisa::platform::path_from_narrow(name);
    error.clear();
    std::filesystem::remove_all(directory, error);
    error.clear();
    std::filesystem::create_directories(directory, error);
    return error ? std::filesystem::path{} : directory;
}

[[nodiscard]] std::vector<luisa::string> dump_file_names(
    const std::filesystem::path &directory) noexcept {
    std::vector<luisa::string> names;
    std::error_code error;
    std::filesystem::directory_iterator entry{directory, error};
    const std::filesystem::directory_iterator end;
    for (; !error && entry != end; entry.increment(error)) {
        std::error_code status_error;
        if (entry->is_regular_file(status_error) && !status_error) {
            names.emplace_back(luisa::platform::path_to_narrow(
                entry->path().filename()));
        }
    }
    std::sort(names.begin(), names.end());
    return names;
}

[[nodiscard]] luisa::string read_text_file(
    const std::filesystem::path &path) noexcept {
    std::ifstream file{path, std::ios::binary};
    if (!file) { return {}; }
    luisa::string text;
    char buffer[4096];
    while (file.read(buffer, sizeof(buffer)) || file.gcount() > 0) {
        text.append(buffer, static_cast<size_t>(file.gcount()));
        if (!file) { break; }
    }
    return text;
}

void remove_dump_directory(const std::filesystem::path &directory) noexcept {
    std::error_code error;
    std::filesystem::remove_all(directory, error);
}

#if defined(_MSC_VER)
struct ScopedDumpDirectory {
    explicit ScopedDumpDirectory(luisa::string_view directory) noexcept {
        _putenv_s("LUISA_DUMP_SOURCE", luisa::string{directory}.c_str());
    }
    ~ScopedDumpDirectory() noexcept { _putenv_s("LUISA_DUMP_SOURCE", ""); }
    ScopedDumpDirectory(const ScopedDumpDirectory &) = delete;
    ScopedDumpDirectory &operator=(const ScopedDumpDirectory &) = delete;
};
#else
struct ScopedDumpDirectory {
    explicit ScopedDumpDirectory(luisa::string_view directory) noexcept {
        setenv("LUISA_DUMP_SOURCE", luisa::string{directory}.c_str(), 1);
    }
    ~ScopedDumpDirectory() noexcept { unsetenv("LUISA_DUMP_SOURCE"); }
    ScopedDumpDirectory(const ScopedDumpDirectory &) = delete;
    ScopedDumpDirectory &operator=(const ScopedDumpDirectory &) = delete;
};
#endif

// Exact XIR for `out[i] = in[i][(i & 3u)]`, i.e. a *dynamic* vector-lane
// extract. DXIL forbids surviving vector instructions and LLVM's Scalarizer
// cannot scalarize a dynamic `extractelement` index, so the emitter has to lower
// the lane selection to a bounded constant-index extract + select chain.
[[nodiscard]] luisa::unique_ptr<xir::Module> make_dynamic_lane_extract_module() noexcept {
    auto module = luisa::make_unique<xir::Module>();
    auto *kernel = module->create_kernel();
    kernel->set_block_size(kernel_block_size());
    auto *output = kernel->create_resource_argument(Type::buffer(Type::of<float>()));
    auto *input = kernel->create_resource_argument(Type::buffer(Type::of<float4>()));
    auto *body = kernel->create_body_block();
    xir::XIRBuilder builder;
    builder.set_insertion_point(body);
    auto *dispatch_id = module->create_dispatch_id();
    auto zero_value = uint32_t{0u};
    auto three_value = uint32_t{3u};
    auto *zero = module->create_constant(Type::of<uint32_t>(), &zero_value);
    auto *three = module->create_constant(Type::of<uint32_t>(), &three_value);
    auto *index = builder.call(Type::of<uint32_t>(), xir::ArithmeticOp::EXTRACT,
                               {dispatch_id, zero});
    auto *vector = builder.call(Type::of<float4>(), xir::ResourceReadOp::BUFFER_READ,
                                {input, index});
    auto *lane = builder.call(Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_BIT_AND,
                              {index, three});
    auto *value = builder.call(Type::of<float>(), xir::ArithmeticOp::EXTRACT,
                               {vector, lane});
    builder.call(xir::ResourceWriteOp::BUFFER_WRITE, {output, index, value});
    builder.return_void();
    return module;
}

// Exact XIR with a local that is only assigned on one branch and a `float3`
// local whose fourth (padding) word is never written. DXIL validation rejects
// both `Assignment of undefined values to UAV.` and
// `Instructions should not read uninitialized value.`, so every local alloca
// word is zero-initialized in the function prologue.
[[nodiscard]] luisa::unique_ptr<xir::Module> make_partially_initialized_local_module() noexcept {
    auto module = luisa::make_unique<xir::Module>();
    auto *kernel = module->create_kernel();
    kernel->set_block_size(kernel_block_size());
    auto *output_vector = kernel->create_resource_argument(
        Type::buffer(Type::of<float3>()));
    auto *output_scalar = kernel->create_resource_argument(
        Type::buffer(Type::of<float>()));
    auto *input = kernel->create_resource_argument(Type::buffer(Type::of<float>()));
    auto *body = kernel->create_body_block();
    auto *taken = kernel->create_basic_block();
    auto *merge = kernel->create_basic_block();
    xir::XIRBuilder builder;
    builder.set_insertion_point(body);
    auto *dispatch_id = module->create_dispatch_id();
    auto zero_value = uint32_t{0u};
    auto *zero = module->create_constant(Type::of<uint32_t>(), &zero_value);
    auto *index = builder.call(Type::of<uint32_t>(), xir::ArithmeticOp::EXTRACT,
                               {dispatch_id, zero});
    auto *loaded = builder.call(Type::of<float>(), xir::ResourceReadOp::BUFFER_READ,
                                {input, index});
    // `scalar` is written by exactly one branch; `vector` is written in full but
    // its padding word (bytes 12..15) never is.
    auto *scalar = builder.alloca_local(Type::of<float>());
    auto *vector = builder.alloca_local(Type::of<float3>());
    auto one_value_uint = uint32_t{1u};
    auto *one_uint = module->create_constant(Type::of<uint32_t>(), &one_value_uint);
    auto *condition = builder.call(Type::of<bool>(),
                                   xir::ArithmeticOp::BINARY_GREATER,
                                   {index, one_uint});
    builder.cond_br(condition, taken, merge);
    builder.set_insertion_point(taken);
    auto one_value = float{1.5f};
    auto *one = module->create_constant(Type::of<float>(), &one_value);
    builder.store(scalar, one);
    auto *packed = builder.call(Type::of<float3>(), xir::ArithmeticOp::AGGREGATE,
                                {one, one, one});
    builder.store(vector, packed);
    builder.br(merge);
    builder.set_insertion_point(merge);
    auto *scalar_value = builder.load(Type::of<float>(), scalar);
    auto *vector_value = builder.load(Type::of<float3>(), vector);
    builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                 {output_scalar, index, scalar_value});
    builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                 {output_vector, index, vector_value});
    builder.return_void();
    return module;
}

}// namespace

int main(int argc, char *argv[]) {

    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char **>(argv));

    // -----------------------------------------------------------------------
    // Plan/ABI unit checks that must not depend on a full compile.
    // -----------------------------------------------------------------------
    "dxil_argument_block_layout_places_scalars_and_vectors"_test = [] {
        Kernel1D kernel = [](BufferFloat out, Float scale, Float3 offset) noexcept {
            auto i = dispatch_x();
            out.write(i, scale + offset.x);
        };
        auto plan = plan_argument_block(kernel.function()->function());
        expect(plan.valid);
        expect(plan.placements.size() == 2u)
            << "a resource argument must not occupy argument-block bytes";
        expect(plan.placements[0].ast_arg_index == 1u);
        expect(plan.placements[0].byte_offset == 0u);
        expect(plan.placements[0].type == Type::of<float>());
        expect(plan.placements[1].ast_arg_index == 2u);
        expect(plan.placements[1].byte_offset == 16u)
            << "float3 is 16-byte aligned and 16 bytes wide in the Luisa layout";
        expect(plan.total_size_bytes == 32u);
        // A kernel without uniform arguments must not reserve an SRV slot.
        Kernel1D resource_only = [](BufferFloat out) noexcept {
            out.write(dispatch_x(), 1.0f);
        };
        auto empty_plan = plan_argument_block(resource_only.function()->function());
        expect(empty_plan.valid);
        expect(empty_plan.empty());
        expect(empty_plan.total_size_bytes == 0u);
    };

    "dxil_resource_plan_matches_the_dx_register_contract"_test = [] {
        Kernel1D kernel = [](BufferFloat out, BufferFloat in, Float scale) noexcept {
            auto i = dispatch_x();
            out.write(i, in.read(i) * scale);
        };
        auto uniforms = plan_argument_block(kernel.function()->function());
        expect(uniforms.valid);
        expect(uniforms.total_size_bytes == 4u);
        auto plan = plan_resources(kernel.function()->function(), nullptr, uniforms,
                                   make_default_test_target(5u));
        expect(plan.valid);
        // ConstantValue, SamplerHeap, `_Global`, read-only SRV, write UAV.
        expect(plan.properties.size() == 5u);
        expect(static_cast<uint32_t>(plan.properties[0].type) ==
               static_cast<uint32_t>(lc::shader_abi::ShaderVariableType::ConstantValue));
        expect(static_cast<uint32_t>(plan.properties[1].type) ==
               static_cast<uint32_t>(lc::shader_abi::ShaderVariableType::SamplerHeap));
        expect(static_cast<uint32_t>(plan.properties[2].type) ==
               static_cast<uint32_t>(lc::shader_abi::ShaderVariableType::StructuredBuffer));
        // Properties follow the AST argument order: `out` (written) is the first
        // kernel buffer, so it owns u0, while `_Global` already owns t0 and the
        // read-only `in` buffer therefore starts at t1.
        expect(static_cast<uint32_t>(plan.properties[3].type) ==
               static_cast<uint32_t>(lc::shader_abi::ShaderVariableType::RWStructuredBuffer));
        expect(plan.properties[3].register_index == 0u);
        expect(static_cast<uint32_t>(plan.properties[4].type) ==
               static_cast<uint32_t>(lc::shader_abi::ShaderVariableType::StructuredBuffer));
        expect(plan.properties[4].register_index == 1u);
        expect(plan.srv_count == 2u);
        expect(plan.uav_count == 1u);
        // The write-only argument is a UAV even though it is never read.
        expect(plan.argument_usages.size() == 3u);
    };

    // -----------------------------------------------------------------------
    // 1. Exact-XIR vertical slice
    // -----------------------------------------------------------------------
    "dxil_exact_xir_float32_scale_bias_compiles"_test = [] {
        Kernel1D ast = [](BufferFloat out, Float scale, Float bias) noexcept {
            auto i = dispatch_x();
            out.write(i, i.cast<float>() * scale + bias);
        };
        expect_exact_xir_success(make_scale_bias_module(true),
                                 ast.function()->function(), true);
    };

    "dxil_exact_xir_uint32_scale_bias_compiles"_test = [] {
        Kernel1D ast = [](BufferUInt out, UInt scale, UInt bias) noexcept {
            auto i = dispatch_x();
            out.write(i, i * scale + bias);
        };
        expect_exact_xir_success(make_scale_bias_module(false),
                                 ast.function()->function(), true);
    };

    // -----------------------------------------------------------------------
    // 2. AST-driven vertical slice (full pipeline)
    // -----------------------------------------------------------------------
    "dxil_ast_float32_scale_bias_compiles"_test = [] {
        Kernel1D ast = [](BufferFloat out, Float scale, Float bias) noexcept {
            auto i = dispatch_x();
            out.write(i, i.cast<float>() * scale + bias);
        };
        expect_ast_success(ast.function()->function(), true);
    };

    "dxil_ast_uint32_scale_bias_compiles"_test = [] {
        Kernel1D ast = [](BufferUInt out, UInt scale, UInt bias) noexcept {
            auto i = dispatch_x();
            out.write(i, i * scale + bias);
        };
        expect_ast_success(ast.function()->function(), true);
    };

    "dxil_ast_if_else_raw_cfg_compiles"_test = [] {
        // Branch + PHI through the normalizer: the M1 slice supports raw
        // conditional branches, so a simple if/else must already work.
        Kernel1D ast = [](BufferFloat out, Float scale) noexcept {
            auto i = dispatch_x();
            auto value = def<float>(0.0f);
            $if (i % 2u == 0u) {
                value = scale;
            }
            $else {
                value = -scale;
            };
            out.write(i, value);
        };
        expect_ast_success(ast.function()->function(), true);
    };

    // -----------------------------------------------------------------------
    // 3. Vector buffers and vector uniforms
    // -----------------------------------------------------------------------
    "dxil_exact_xir_float4_buffer_and_uniform_compiles"_test = [] {
        Kernel1D ast = [](BufferFloat4 out, BufferFloat4 in, Float4 offset) noexcept {
            auto i = dispatch_x();
            out.write(i, in.read(i) + offset);
        };
        expect_exact_xir_success(make_vector_add_module(Type::of<float4>()),
                                 ast.function()->function(), true);
    };

    "dxil_ast_float4_buffer_and_uniform_compiles"_test = [] {
        Kernel1D ast = [](BufferFloat4 out, BufferFloat4 in, Float4 offset) noexcept {
            auto i = dispatch_x();
            out.write(i, in.read(i) + offset);
        };
        expect_ast_success(ast.function()->function(), true);
    };

    "dxil_ast_uint3_buffer_and_uniform_compiles"_test = [] {
        Kernel1D ast = [](BufferUInt3 out, BufferUInt3 in, UInt3 offset) noexcept {
            auto i = dispatch_x();
            out.write(i, in.read(i) + offset);
        };
        expect_ast_success(ast.function()->function(), true);
    };

    "dxil_ast_int2_buffer_and_uniform_compiles"_test = [] {
        Kernel1D ast = [](BufferInt2 out, BufferInt2 in, Int2 offset) noexcept {
            auto i = dispatch_x();
            out.write(i, in.read(i) * offset);
        };
        expect_ast_success(ast.function()->function(), true);
    };

    "dxil_exact_xir_scalar_buffer_read_compiles"_test = [] {
        Kernel1D ast = [](BufferFloat out, BufferUInt in) noexcept {
            auto i = dispatch_x();
            out.write(i, in.read(i).cast<float>());
        };
        auto module = luisa::make_unique<xir::Module>();
        auto *kernel = module->create_kernel();
        kernel->set_block_size(kernel_block_size());
        auto *output_arg = kernel->create_resource_argument(Type::buffer(Type::of<float>()));
        auto *input_arg = kernel->create_resource_argument(Type::buffer(Type::of<uint32_t>()));
        auto *body = kernel->create_body_block();
        xir::XIRBuilder builder;
        builder.set_insertion_point(body);
        auto *dispatch_id = module->create_dispatch_id();
        auto zero_value = uint32_t{0u};
        auto *zero = module->create_constant(Type::of<uint32_t>(), &zero_value);
        auto *index = builder.call(Type::of<uint32_t>(), xir::ArithmeticOp::EXTRACT,
                                   {dispatch_id, zero});
        auto *loaded = builder.call(Type::of<uint32_t>(), xir::ResourceReadOp::BUFFER_READ,
                                    {input_arg, index});
        auto *converted = builder.static_cast_(Type::of<float>(), loaded);
        builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                     {output_arg, index, converted});
        builder.return_void();
        expect_exact_xir_success(std::move(module), ast.function()->function(), false);
    };

    // -----------------------------------------------------------------------
    // 4. Prologue/instruction verification through the O0 disassembly
    // -----------------------------------------------------------------------
    "dxil_o0_disassembly_contains_the_dispatch_guard_and_raw_buffer_access"_test = [] {
        Kernel1D ast = [](BufferFloat out, BufferFloat in, Float scale) noexcept {
            auto i = dispatch_x();
            out.write(i, in.read(i) * scale);
        };
        auto option = ShaderOption{.enable_cache = false,
                                   .enable_driver_optimization = false};// O0
        auto result = compile_dxil(ast.function()->function(), option,
                                   make_default_test_target(5u));
        expect(result.succeeded());
        auto text = disassemble(result);
        expect(!text.empty());
        // Dispatch metadata + bounds guard.
        expect(contains_case_insensitive(text, "threadId"))
            << "the prologue must materialize the global thread id";
        expect(contains_case_insensitive(text, "cbufferLoadLegacy"))
            << "dsp_c must be read through cbufferLoadLegacy";
        expect(contains_case_insensitive(text, "icmp uge"))
            << "the bounds guard must compare with an unsigned >=";
        expect(contains_case_insensitive(text, "br i1"))
            << "the bounds guard must be a conditional branch";
        // Buffer access.
        expect(contains_case_insensitive(text, "rawBufferLoad"))
            << "structured buffer reads lower to dx.op.rawBufferLoad";
        expect(contains_case_insensitive(text, "rawBufferStore"))
            << "structured buffer writes lower to dx.op.rawBufferStore";
        // Every declared resource (dsp_c, `_Global`, the kernel buffers) must be
        // materialized through a createHandle call.
        expect(contains_case_insensitive(text, "createHandle"))
            << "each declared resource must be materialized with dx.op.createHandle";
    };

    "dxil_vector_kernel_disassembly_shows_masked_lane_access"_test = [] {
        Kernel1D ast = [](BufferFloat4 out, BufferFloat4 in, Float4 offset) noexcept {
            auto i = dispatch_x();
            out.write(i, in.read(i) + offset);
        };
        auto option = ShaderOption{.enable_cache = false,
                                   .enable_driver_optimization = false};
        auto result = compile_dxil(ast.function()->function(), option,
                                   make_default_test_target(5u));
        expect(result.succeeded()) << result.format_diagnostics().c_str();
        auto text = disassemble(result);
        expect(!text.empty());
        expect(contains_case_insensitive(text, "rawBufferLoad"));
        expect(contains_case_insensitive(text, "rawBufferStore"));
        // A 4-lane access must use the full write mask and a 16-byte alignment.
        expect(contains_case_insensitive(text, "i8 15"))
            << "a float4 store must use the full 0b1111 write mask";
        expect(contains_case_insensitive(text, "i32 16"))
            << "a float4 access must be 16-byte aligned";
    };

    // -----------------------------------------------------------------------
    // 5. Validation at every optimization level
    // -----------------------------------------------------------------------
    "dxil_container_validates_at_all_optimization_levels"_test = [] {
        Kernel1D ast = [](BufferFloat out, BufferFloat in, Float scale) noexcept {
            auto i = dispatch_x();
            auto value = in.read(i) * scale + 1.5f;
            $if (value > 0.0f) {
                value = value * 2.0f;
            };
            out.write(i, value);
        };
        auto target = make_default_test_target(5u);
        // O0 through the explicit bounded-compilation option.
        auto o0 = compile_dxil(ast.function()->function(),
                               ShaderOption{.enable_cache = false,
                                            .enable_driver_optimization = false},
                               target);
        expect(o0.succeeded()) << o0.format_diagnostics().c_str();
        expect(validate_dxil_container(
            luisa::span<const std::byte>{o0.dxil_container.data(),
                                         o0.dxil_container.size()}));
        for (auto level : {1u, 2u, 3u}) {
            DxilOptLevelGuard guard{luisa::format("{}", level)};
            auto result = compile_dxil(ast.function()->function(),
                                       ShaderOption{.enable_cache = false}, target);
            expect(result.succeeded()) << "optimization level O" << level;
            auto error = luisa::string{};
            expect(validate_dxil_container(
                luisa::span<const std::byte>{result.dxil_container.data(),
                                             result.dxil_container.size()},
                &error))
                << error.c_str();
        }
    };

    // -----------------------------------------------------------------------
    // 6. SM 6.6 and SM 6.9 handle annotation (`createHandleFromBinding` + `annotateHandle`)
    // -----------------------------------------------------------------------
    "dxil_sm66_and_sm69_annotate_handles_and_validate"_test = [] {
        Kernel1D ast = [](BufferFloat out, BufferFloat in, Float scale, Float bias) noexcept {
            auto i = dispatch_x();
            out.write(i, in.read(i) * scale + bias);
        };
        auto kernel = ast.function()->function();
        for (uint32_t minor : {6u, 9u}) {
            auto target = make_default_test_target(minor);
            target.enable_bindless = false;
            auto result = compile_dxil(kernel,
                                       ShaderOption{.enable_cache = false,
                                                    .enable_driver_optimization = false},
                                       target);
            expect(result.succeeded()) << result.format_diagnostics().c_str();
            luisa::string error;
            expect(validate_dxil_container(
                luisa::span<const std::byte>{result.dxil_container.data(),
                                             result.dxil_container.size()},
                &error))
                << error.c_str();
            auto disasm = disassemble_dxil_container(
                luisa::span<const std::byte>{result.dxil_container.data(),
                                             result.dxil_container.size()},
                &error);
            expect(!disasm.empty()) << error.c_str();
            expect(luisa::string_view{disasm}.find("createHandleFromBinding") !=
                   luisa::string_view::npos);
            expect(luisa::string_view{disasm}.find("annotateHandle") !=
                   luisa::string_view::npos);
        }
    };

    // -----------------------------------------------------------------------
    // 7. Parallel determinism
    // -----------------------------------------------------------------------
    "dxil_parallel_compilation_is_deterministic"_test = [] {
        Kernel1D ast = [](BufferFloat out, BufferFloat in, Float scale) noexcept {
            auto i = dispatch_x();
            out.write(i, in.read(i) * scale + 1.0f);
        };
        auto kernel = ast.function()->function();
        auto target = make_default_test_target(5u);
        constexpr auto thread_count = 16u;
        std::vector<DxilResult> results(thread_count);
        std::vector<std::thread> threads;
        threads.reserve(thread_count);
        std::atomic<uint32_t> failed{0u};
        for (auto i = 0u; i < thread_count; ++i) {
            threads.emplace_back([&, i] {
                results[i] = compile_dxil(kernel,
                                          ShaderOption{.enable_cache = false},
                                          target);
                if (!results[i].succeeded()) { failed.fetch_add(1u); }
            });
        }
        for (auto &thread : threads) { thread.join(); }
        expect(failed.load() == 0u) << "every parallel compile must succeed";
        auto &first = results.front();
        for (auto i = 1u; i < thread_count; ++i) {
            // `std::byte` is not stream-insertable, so containers are compared
            // byte by byte and only a plain bool reaches the assertion reporter.
            auto identical = results[i].dxil_container.size() ==
                             first.dxil_container.size();
            if (identical) {
                for (auto b = size_t{0u}; b < first.dxil_container.size(); ++b) {
                    if (results[i].dxil_container[b] != first.dxil_container[b]) {
                        identical = false;
                        break;
                    }
                }
            }
            expect(identical) << "containers must be byte-identical";
            auto hash_identical = true;
            for (auto b = 0u; b < first.shader_hash.size(); ++b) {
                if (results[i].shader_hash[b] != first.shader_hash[b]) {
                    hash_identical = false;
                    break;
                }
            }
            expect(hash_identical) << "hashes must be identical";
        }
    };

    // -----------------------------------------------------------------------
    // 8. Register-independent DXIL contracts: dynamic lane extracts, vector call
    //    ABI inlining and partially initialized locals
    // -----------------------------------------------------------------------
    "dxil_dynamic_vector_lane_extract_compiles"_test = [] {
        Kernel1D ast = [](BufferFloat out, BufferFloat4 in) noexcept {
            auto i = dispatch_x();
            out.write(i, in.read(i).x);
        };
        auto target = make_default_test_target(5u);
        for (auto level : {0u, 3u}) {
            DxilOptLevelGuard guard{luisa::format("{}", level)};
            auto module = make_dynamic_lane_extract_module();
            auto result = compile_dxil_xir(
                ast.function()->function(), module.get(),
                ShaderOption{.enable_cache = false,
                             .enable_driver_optimization = level != 0u},
                target);
            expect(result.succeeded())
                << "O" << level << ": " << result.format_diagnostics().c_str();
            if (!result.succeeded()) { continue; }
            auto error = luisa::string{};
            // A validated container is already proof that no vector instruction
            // survived: DXIL validation rejects `<4 x float>` operations in a
            // body ("Instructions must be of an allowed type"). The printed
            // resource-global *type* (`%class.srv_0 = type { <4 x float> }`) is
            // metadata, so the instruction spellings are checked separately.
            expect(validate_dxil_container(
                luisa::span<const std::byte>{result.dxil_container.data(),
                                             result.dxil_container.size()},
                &error))
                << "O" << level << ": " << error.c_str();
            auto text = disassemble(result);
            expect(!text.empty());
            auto view = luisa::string_view{text};
            expect(view.find("extractelement") == luisa::string_view::npos)
                << "O" << level
                << ": a dynamic vector lane must lower to a constant-index extract "
                   "plus a select chain";
            expect(view.find("insertelement") == luisa::string_view::npos)
                << "O" << level << ": no vector insert may survive into the DXIL";
            expect(view.find("<4 x float> undef") == luisa::string_view::npos)
                << "O" << level << ": no vector value may survive into the DXIL";
        }
    };

    "dxil_vector_callable_is_forced_inline"_test = [] {
        // A `float4` value parameter and return type have no DXIL register
        // representation on an internal function, so the normalizer has to inline
        // the callable into the kernel at every optimization level.
        Callable<float4(float4)> doubled = [](Float4 v) noexcept { return v + v; };
        Kernel1D ast = [&](BufferFloat4 out, BufferFloat4 in) noexcept {
            auto i = dispatch_x();
            out.write(i, doubled(in.read(i)));
        };
        auto target = make_default_test_target(5u);
        for (auto level : {0u, 3u}) {
            DxilOptLevelGuard guard{luisa::format("{}", level)};
            auto result = compile_dxil(
                ast.function()->function(),
                ShaderOption{.enable_cache = false,
                             .enable_driver_optimization = level != 0u},
                target);
            expect(result.succeeded())
                << "O" << level << ": " << result.format_diagnostics().c_str();
            if (!result.succeeded()) { continue; }
            auto error = luisa::string{};
            expect(validate_dxil_container(
                luisa::span<const std::byte>{result.dxil_container.data(),
                                             result.dxil_container.size()},
                &error))
                << "O" << level << ": " << error.c_str();
            auto text = disassemble(result);
            expect(!text.empty());
            auto view = luisa::string_view{text};
            // Only the entry point may remain: a `float4` parameter or return type
            // cannot be passed to or returned from an internal DXIL function.
            expect(view.find("\ndefine ") == view.rfind("\ndefine "))
                << "O" << level << ": the vector-ABI callable must be inlined";
            expect(view.find("insertelement <4 x float> undef") ==
                   luisa::string_view::npos)
                << "O" << level << ": no vector value may survive into the DXIL";
        }
    };

    "dxil_partially_initialized_locals_validate"_test = [] {
        Kernel1D ast = [](BufferFloat3 out_vector, BufferFloat out_scalar,
                          BufferFloat in) noexcept {
            auto i = dispatch_x();
            out_vector.write(i, make_float3(in.read(i)));
            out_scalar.write(i, in.read(i));
        };
        auto target = make_default_test_target(5u);
        for (auto level : {0u, 3u}) {
            DxilOptLevelGuard guard{luisa::format("{}", level)};
            auto module = make_partially_initialized_local_module();
            auto result = compile_dxil_xir(
                ast.function()->function(), module.get(),
                ShaderOption{.enable_cache = false,
                             .enable_driver_optimization = level != 0u},
                target);
            expect(result.succeeded())
                << "O" << level << ": " << result.format_diagnostics().c_str();
            if (!result.succeeded()) { continue; }
            auto error = luisa::string{};
            expect(validate_dxil_container(
                luisa::span<const std::byte>{result.dxil_container.data(),
                                             result.dxil_container.size()},
                &error))
                << "O" << level << ": " << error.c_str();
            expect(!has_diagnostic_containing(
                result, "Assignment of undefined values to UAV."))
                << "O" << level << ": a partially written local must be zero-filled";
            expect(!has_diagnostic_containing(
                result, "Instructions should not read uninitialized value."))
                << "O" << level << ": a conditionally initialized local must be zero-filled";
        }
    };

      // -----------------------------------------------------------------------
      // SSA optimization wiring on the raw-CFG DXIL pre-opt IR
      // -----------------------------------------------------------------------
      // Before plan 01 the DXIL normalizer stopped after mem2reg and only ran
      // post-inline cleanup + simplify_cfg, so plain-CFG-only XIR passes never
      // ran before the scalarized DXIL handoff. This test drives the AST entry
      // normalization and checks the actual normalized XIR plus the recorded pass
      // trace: the integer remainder is eliminated by div-rem-pairs, no dead or
      // duplicate value survives, and the SSA-only passes are observed.
      "dxil_ssa_optimization_rewrites_pre_opt_xir"_test = [] {
          Kernel1D ast = [](BufferUInt out, UInt a, UInt b) noexcept {
              auto i = dispatch_x();
              auto acc = def(0u);
              $for (j, 8u) {
                  auto d = b | 1u;
                  auto q = a / d;
                  auto r = a % d;
                  acc += q + r;
              };
              out.write(i, acc);
          };
          auto target = make_default_test_target(5u);
          auto option = ShaderOption{.enable_cache = false,
                                     .enable_fast_math = true,
                                     .stats_file_path = "plan01_dxil_ssa_stats.json"};
          auto normalized = normalize_ast_to_dxil_xir(
              ast.function()->function(), option, target);
          auto diagnostics_text = luisa::string{};
          for (auto &&diagnostic : normalized.diagnostics) {
              diagnostics_text.append(diagnostic.message).append("\n");
          }
          expect(normalized.succeeded()) << diagnostics_text.c_str();
          if (!normalized.succeeded()) { return; }
          expect(xir_verify_module(normalized.module.get()).succeeded());

          auto saw_div_rem_pairs = false;
          auto saw_cvp = false;
          auto saw_gvn = false;
          auto saw_if_conversion = false;
          auto saw_loop_rotation = false;
          for (auto &&entry : normalized.pass_trace) {
              saw_div_rem_pairs |= entry.pass_name == "div-rem-pairs";
              saw_cvp |= entry.pass_name == "cvp";
              saw_gvn |= entry.pass_name == "gvn";
              saw_if_conversion |= entry.pass_name == "if-conversion";
              saw_loop_rotation |= entry.pass_name == "loop-rotation";
          }
          expect(saw_div_rem_pairs) << "SSA div-rem-pairs pass must run on DXIL pre-opt IR";
          expect(saw_cvp) << "SSA correlated-value propagation must run on DXIL pre-opt IR";
          expect(saw_gvn) << "SSA GVN must run on DXIL pre-opt IR";
          expect(saw_if_conversion) << "SSA if-conversion must run on DXIL pre-opt IR";
          expect(saw_loop_rotation) << "SSA loop rotation must run on DXIL pre-opt IR";

          auto remainder_count = size_t{0u};
          for (auto *function : normalized.module->function_list()) {
              if (auto *definition = function->definition();
                  definition != nullptr) {
                  definition->traverse_instructions(
                      [&remainder_count](xir::Instruction *inst) noexcept {
                          if (inst->isa<xir::ArithmeticInst>()) {
                              auto *arith = static_cast<xir::ArithmeticInst *>(inst);
                              if (arith->op() == xir::ArithmeticOp::BINARY_MOD) {
                                  ++remainder_count;
                              }
                          }
                      });
              }
          }
          expect(remainder_count == 0u)
              << "div-rem-pairs must eliminate the integer remainder from the DXIL pre-opt IR";

          auto metrics = xir::analyze_xir_module_cost(
              normalized.module.get(), {.enable_fast_math = true});
          expect(metrics.dead_pure_instructions == 0u);
          expect(metrics.same_block_cse_duplicates == 0u);
          expect(metrics.constant_foldable_ops == 0u);
          // Only the non-speculatable integer division (a / d) may remain as a
          // loop-invariant pure operation in the loop; every other invariant is
          // hoisted by the shared LICM.
          expect(metrics.loop_invariant_pure_ops <= 1u);
      };

      // -----------------------------------------------------------------------
      // On-error dump
      // -----------------------------------------------------------------------
      // A failing DXIL compile writes its disassembly (or the raw container) through
    // `dump_dxil_assembly`, gated by `LUISA_DUMP_SOURCE` (`LUISA_DUMP_ON_ERROR`
    // only suppresses). The
    // helper is exercised directly on a validated container so the dump contract
    // is checked without needing a genuinely failing compile: the container is
    // exactly what the failure paths of `compile_dxil_xir_impl` hand over.
    "dxil_failure_dump_writes_the_disassembly"_test = [] {
        Kernel1D ast = [](BufferFloat out, BufferFloat in) noexcept {
            auto i = dispatch_x();
            out.write(i, in.read(i) + 1.0f);
        };
        auto directory = make_fresh_dump_directory();
        expect(!directory.empty()) << "the test needs a writable temp directory";
        auto directory_text = luisa::platform::path_to_narrow(directory);
        auto guard = ScopedDumpDirectory{directory_text};
        auto target = make_default_test_target(5u);
        auto result = compile_dxil(ast.function()->function(),
                                   ShaderOption{.enable_cache = false}, target);
        expect(result.succeeded()) << result.format_diagnostics().c_str();
        if (!result.succeeded()) { return; }
        // A successful compile must stay dump-free even with the on-error knob
        // pointing at a directory: the dump belongs to the failure paths only.
        expect(dump_file_names(directory).empty())
            << "a successful compile must not write an on-error dump";
        auto path = dump_dxil_assembly(
            luisa::span<const std::byte>{result.dxil_container.data(),
                                         result.dxil_container.size()},
            "dxil_dump_test", 0x0123456789abcdefull, "test", result);
        expect(!path.empty())
            << "LUISA_DUMP_SOURCE must write the failing DXIL assembly";
        auto names = dump_file_names(directory);
        expect(names.size() == 1u)
            << "expected exactly the disassembly artifact";
        if (!names.empty()) {
            auto &name = names.front();
            expect(name.starts_with("dxil_error_dxil_dump_test.")) << name;
            expect(name.find(".0123456789abcdef.test.ll") != luisa::string::npos)
                << name;
            auto text = read_text_file(
                directory / luisa::platform::path_from_narrow(name));
            expect(!text.empty()) << "the dumped disassembly must not be empty";
            expect(text.find("target triple") != luisa::string::npos)
                << "expected DXIL LLVM assembly, found:\n"
                << text.substr(0u, 256u);
            expect(text.find("define ") != luisa::string::npos) << text;
        }
        // The in-process result keeps the same text, so a failed compile is
        // readable through `DxilResult::disassembly` too.
        expect(!result.disassembly.empty());
        expect(has_diagnostic_containing(result, "dumped to")) << "the dump path "
                                                                  "must be named "
                                                                  "in a diagnostic";
        remove_dump_directory(directory);
    };

    "dxil_dynamic_local_array_skips_bulk_zero_init"_test = [] {
        Kernel1D ast = [](BufferUInt out, BufferUInt idx_in, BufferUInt val_in) noexcept {
            auto tid = dispatch_x();
            Local<uint4> pool{40u};
            auto w = idx_in.read(tid) % 40u;
            auto r = (w + 1u) % 40u;
            auto v = val_in.read(tid);
            pool.write(w, make_uint4(v, v + 1u, v + 2u, v + 3u));
            pool.write(r, make_uint4(v + 4u, v + 5u, v + 6u, v + 7u));
            auto loaded = pool.read(r);
            out.write(tid, loaded.x + loaded.y + loaded.z + loaded.w);
        };
        auto target = make_default_test_target(5u);
        auto result = compile_dxil(ast.function()->function(),
                                   ShaderOption{.enable_cache = false}, target);
        expect(result.succeeded()) << result.format_diagnostics().c_str();
        if (!result.succeeded()) { return; }
        // Count `store i32 0,` in disassembled DXIL: must NOT contain the 160-word
        // bulk zero-fill prologue or `store(alloca, Undefined)` zero-fill.
        auto dis = disassemble(result);
        expect(!dis.empty());
        size_t zero_stores = 0u;
        for (size_t pos = 0u;
             (pos = dis.find("store i32 0,", pos)) != luisa::string::npos;
             pos += 12u) {
            ++zero_stores;
        }
        expect(zero_stores < 8u)
            << "expected no bulk zero-init stores for dynamically-indexed Local<uint4>(40), got "
            << zero_stores;
    };

    "dxil_dynamic_local_array_conditional_write_validates"_test = [] {
        Kernel1D ast = [](BufferFloat out, BufferUInt idx_in, BufferUInt cond_in) noexcept {
            auto tid = dispatch_x();
            Local<float> arr{16u};
            auto i = idx_in.read(tid) & 15u;
            $if (cond_in.read(tid) != 0u) {
                arr.write(i, 1.5f);
            };
            out.write(tid, arr.read(i));
        };
        auto target = make_default_test_target(5u);
        auto result = compile_dxil(ast.function()->function(),
                                   ShaderOption{.enable_cache = false}, target);
        expect(result.succeeded()) << result.format_diagnostics().c_str();
    };

    return 0;
}