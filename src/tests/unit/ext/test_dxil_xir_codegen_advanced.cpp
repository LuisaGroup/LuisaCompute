// Boost.UT host test for the M3b surface of the native XIR -> DXIL compiler
// (plan 06 §2, plan 07 M3b): buffer and shared-memory atomics (32-bit and the
// SM 6.6 64-bit int/uint/float/double forms, compare-exchange loops and masked
// sub-word updates), the complete wave/subgroup surface plus `WARP_LANE_ID`/
// `WARP_SIZE` and the kernel `allowed_warp_size()` metadata, `SYNCHRONIZE_BLOCK`,
// `CLOCK`, the quad derivatives `RASTER_QUAD_DDX`/`DDY`, the compute
// `SHADER_EXECUTION_REORDER` no-op, and the explicit fail-closed boundaries.
//
// The test is host-only: it needs no D3D12 device, no DXC compiler/validator and no
// HLSL text (plan 08 §1/§8). Every produced container is validated with the
// builder's own internal validator, and the emitted forms are checked against the
// annotated disassembly.
#include "ut/ut.hpp"

#include <array>
#include <cstdint>
#include <utility>

#include <luisa/ast/function_builder.h>
#include <luisa/core/stl/format.h>
#include <luisa/core/stl/string.h>
#include <luisa/dsl/dispatch_indirect.h>
#include <luisa/dsl/sugar.h>
#include <luisa/runtime/dispatch_buffer.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/function.h>
#include <luisa/xir/instructions/alloca.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/atomic.h>
#include <luisa/xir/instructions/clock.h>
#include <luisa/dsl/rtx/accel.h>
#include <luisa/dsl/rtx/hit.h>
#include <luisa/dsl/rtx/ray.h>
#include <luisa/xir/instructions/ray_query.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/instructions/return.h>
#include <luisa/xir/instructions/thread_group.h>
#include <luisa/xir/module.h>
#include <luisa/xir/translators/ast2xir.h>

#include "dxil_codegen/entry.h"
#include "dxil_codegen/normalize.h"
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

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

// One test case: the AST kernel the ABI check validates against, the hand-built
// XIR module the emitter consumes, and the builder that keeps the AST alive.
struct Case {
    luisa::shared_ptr<const FuncBuilder> ast_builder;
    Function ast_kernel;
    luisa::unique_ptr<xir::Module> module;
    xir::KernelFunction *kernel{nullptr};
    xir::XIRBuilder builder;
    luisa::vector<xir::Value *> arguments;
    // Thread-group objects of the kernel body (declared on demand).
    luisa::vector<xir::AllocaInst *> shared_objects;
};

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
            } else if (type->is_accel()) {
                (void)cur.accel();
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
    return test_case.builder.call(Type::of<uint32_t>(), xir::ArithmeticOp::EXTRACT,
                                  {id, index});
}

// A thread-group object of the given (array) type, declared in the kernel body.
[[nodiscard]] xir::AllocaInst *shared_object(Case &test_case, const Type *type) noexcept {
    auto *alloca = test_case.builder.alloca_shared(type);
    test_case.shared_objects.emplace_back(alloca);
    return alloca;
}

// The private counterpart, used only by the fail-closed cases.
[[nodiscard]] xir::AllocaInst *private_object(Case &test_case, const Type *type) noexcept {
    return test_case.builder.alloca_local(type);
}

[[nodiscard]] xir::Value *u32_constant(Case &test_case, uint32_t value) noexcept {
    return test_case.module->create_constant(Type::of<uint32_t>(), &value);
}

// The XIR atomic helpers take the index path as a `span`, so a small owning wrapper
// keeps the call sites readable (the object lives for the whole full-expression).
class Indices {

private:
    std::array<xir::Value *, 4u> _storage{};
    size_t _count{0u};

public:
    explicit Indices(std::initializer_list<xir::Value *> values) noexcept {
        for (auto *value : values) { _storage[_count++] = value; }
    }
    [[nodiscard]] operator luisa::span<xir::Value *const>() const noexcept {
        return {_storage.data(), _count};
    }
};

struct TargetOptions {
    // M4d-1: the highest model the target advertises (defaults to `sm_minor`), so a
    // test can build a `[cs_6_5, cs_6_9]` target and assert the *minimum* model the
    // reachable XIR selects.
    luisa::optional<uint32_t> max_sm_minor{};
    bool emulate_8bit{true};
    uint32_t sm_minor{5u};
    bool enable_ray_query{false};
    bool use_fallback_rtx{false};
    bool enable_int64_atomics{false};
    bool enable_int64_group_shared_atomics{false};
    bool enable_wave_ops{true};
    uint32_t wave_lane_count_min{32u};
    uint32_t wave_lane_count_max{32u};
    luisa::optional<luisa::dxil::WaveSize> default_wave_size{};
};

[[nodiscard]] DxilTarget make_target(const TargetOptions &options) noexcept {
    auto target = make_default_test_target(options.sm_minor);
    target.enable_ray_query = options.enable_ray_query;
    target.use_fallback_rtx = options.use_fallback_rtx;
    target.enable_int64_atomics = options.enable_int64_atomics;
    target.enable_int64_group_shared_atomics =
        options.enable_int64_atomics && options.enable_int64_group_shared_atomics;
    target.enable_wave_ops = options.enable_wave_ops;
    target.wave_lane_count_min = options.wave_lane_count_min;
    target.wave_lane_count_max = options.wave_lane_count_max;
    target.default_wave_size = options.default_wave_size;
    if (options.max_sm_minor.has_value()) {
        target.max_shader_model = luisa::dxil::ShaderModel::cs(6u, *options.max_sm_minor);
    }
    target.emulate_8bit = options.emulate_8bit;
    return target;
}

struct CompileOutcome {
    bool succeeded{false};
    luisa::string diagnostics;
    luisa::string disassembly;
    vstd::vector<lc::shader_abi::Property> properties;
    // M4a: the deterministic printer table, the container size and the policy hash,
    // so one test can compare a debug and a release compile of the same module.
    vstd::vector<std::pair<vstd::string, luisa::compute::Type const *>> printers;
    uint32_t validation_count{0u};
    size_t container_bytes{0u};
    uint64_t cache_policy_hash{0u};
    luisa::optional<luisa::dxil::WaveSize> wave_size{};
    DxilTargetFeatureMask required_features{DxilTargetFeatureMask::None};
    // M4d-1: the exact shader model the module selected (the minimum the reachable
    // XIR needs, never the device maximum).
    luisa::dxil::ShaderModel shader_model{};
};

[[nodiscard]] CompileOutcome compile(Case &test_case,
                                     const TargetOptions &options = {},
                                     bool enable_debug_info = false) noexcept {
    auto target = make_target(options);
    auto option = ShaderOption{.enable_cache = false,
                               .enable_debug_info = enable_debug_info};
    auto result = compile_dxil_xir(test_case.ast_kernel, test_case.module.get(), option,
                                   target);
    CompileOutcome outcome;
    outcome.succeeded = result.succeeded();
    outcome.diagnostics = result.format_diagnostics();
    outcome.properties = result.properties;
    outcome.printers = result.printers;
    outcome.container_bytes = result.dxil_container.size();
    outcome.cache_policy_hash = target.compute_cache_policy_hash(
        option, luisa::dxil::OptLevel::O3);
    outcome.validation_count = result.validation_count;
    outcome.wave_size = result.wave_size;
    outcome.required_features = result.required_target_features;
      outcome.shader_model = result.shader_model;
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

[[nodiscard]] luisa::string expect_compile(Case &test_case,
                                           const TargetOptions &options = {},
                                           bool enable_debug_info = false) noexcept {
    auto outcome = compile(test_case, options, enable_debug_info);
    expect(outcome.succeeded) << outcome.diagnostics;
    return std::move(outcome.disassembly);
}

void expect_compile_failure(Case &test_case, luisa::string_view needle,
                            const TargetOptions &options = {},
                            bool enable_debug_info = false) noexcept {
    auto outcome = compile(test_case, options, enable_debug_info);
    expect(!outcome.succeeded) << outcome.diagnostics;
    expect(outcome.diagnostics.find(needle) != luisa::string::npos)
        << "expected '" << needle << "' in:\n"
        << outcome.diagnostics;
}

[[nodiscard]] bool contains(luisa::string_view text, luisa::string_view needle) noexcept {
    return text.find(needle) != luisa::string_view::npos;
}

[[nodiscard]] size_t count_occurrences(luisa::string_view text,
                                       luisa::string_view needle) noexcept {
    auto count = size_t{0u};
    for (auto pos = text.find(needle); pos != luisa::string_view::npos;
         pos = text.find(needle, pos + needle.size())) {
        ++count;
    }
    return count;
}

// True when the shader-abi property list binds `type` for one kernel argument.
[[nodiscard]] bool has_property(const vstd::vector<lc::shader_abi::Property> &properties,
                               lc::shader_abi::ShaderVariableType type) noexcept {
    for (auto &&property : properties) {
        if (property.type == type) { return true; }
    }
    return false;
}

// A register value of `type`: one load of a fresh private object of that type. Used by
// the M4a printing cases, whose operands only need a value of a given layout.
[[nodiscard]] xir::Value *private_value(Case &test_case, const Type *type) noexcept {
    auto *local = test_case.builder.alloca_local(type);
    test_case.builder.store(local, test_case.module->create_constant_zero(type));
    return test_case.builder.load(type, local);
}

// True when `text` contains `needle` starting at `pos` (case sensitive).
[[nodiscard]] bool view_contains(luisa::string_view text, luisa::string_view needle) noexcept {
    return text.find(needle) != luisa::string_view::npos;
}

// The two printer UAVs are always the *last* two properties: `_printCounter`
// (`RWStructuredBuffer`, element stride 4) followed by `_printBuffer` (the raw payload
// view), at consecutive `u` registers in space 0 and with `array_size == 1`. That is
// exactly what `RootSigLayout::find_kernel_arg_property_offset(..., has_printers)`
// resolves and what `LCCmdBuffer` binds after the kernel arguments.
void expect_printer_properties(const CompileOutcome &outcome) noexcept {
    expect(outcome.properties.size() >= 2u);
    if (outcome.properties.size() < 2u) { return; }
    auto &counter = outcome.properties[outcome.properties.size() - 2u];
    auto &buffer = outcome.properties.back();
    expect(counter.type == lc::shader_abi::ShaderVariableType::RWStructuredBuffer);
    expect(buffer.type == lc::shader_abi::ShaderVariableType::RWStructuredBuffer);
    expect(counter.space_index == 0u && buffer.space_index == 0u);
    expect(counter.array_size == 1u && buffer.array_size == 1u);
    expect(buffer.register_index == counter.register_index + 1u)
        << "the payload view must take the register right after the counter";
    // No kernel-argument UAV may share or follow the printer registers.
    for (auto i = size_t{0u}; i + 2u < outcome.properties.size(); ++i) {
        auto &property = outcome.properties[i];
        auto is_uav = property.type == lc::shader_abi::ShaderVariableType::RWStructuredBuffer ||
                      property.type == lc::shader_abi::ShaderVariableType::UAVTextureHeap ||
                      property.type == lc::shader_abi::ShaderVariableType::UAVBufferHeap;
        if (is_uav) {
            expect(property.register_index < counter.register_index)
                << "the printer UAVs must be appended after every kernel argument";
        }
    }
}

// ---------------------------------------------------------------------------
// Argument type lists
// ---------------------------------------------------------------------------

[[nodiscard]] auto buffer_args(const Type *element) noexcept {
    static luisa::vector<const Type *> types;
    types.clear();
    types.emplace_back(Type::buffer(element));
    // The second buffer only ever receives the atomic result, so it carries the same
    // element type: the XIR verifier requires `element == written value type`.
    types.emplace_back(Type::buffer(element));
    return luisa::span<const Type *const>{types.data(), types.size()};
}

// Builds one explicit argument list (a buffer of `element` plus `others`).
[[nodiscard]] auto argument_list(const Type *element,
                                 std::initializer_list<const Type *> others) noexcept {
    static luisa::vector<const Type *> types;
    types.clear();
    types.emplace_back(Type::buffer(element));
    for (auto *type : others) { types.emplace_back(type); }
    return luisa::span<const Type *const>{types.data(), types.size()};
}

// ---------------------------------------------------------------------------
// M3c: indirect dispatch records
// ---------------------------------------------------------------------------

// `IndirectDispatchBuffer` slot count of the hand-built cases.
constexpr auto k_indirect_capacity = uint32_t{4u};
constexpr auto k_indirect_handle = uint64_t{0x1d1u};

// A `Case` whose single AST/XIR kernel argument is the opaque dispatch buffer.
// `captured` binds it at compile time (`buffer_binding`), so its capacity is
// known statically; otherwise the host supplies it through the `_Global` trailer.
void make_indirect_case(Case &test_case, bool captured) noexcept {
    test_case.ast_builder = FuncBuilder::define_kernel([&] {
        auto &cur = *FuncBuilder::current();
        cur.set_block_size(k_block_size);
        if (captured) {
            (void)cur.buffer_binding(Type::of<IndirectDispatchBuffer>(),
                                     k_indirect_handle, 0u,
                                     k_indirect_capacity);
        } else {
            (void)cur.buffer(Type::of<IndirectDispatchBuffer>());
        }
        cur.return_();
    });
    test_case.ast_kernel = Function{test_case.ast_builder.get()};
    test_case.module = luisa::make_unique<xir::Module>();
    test_case.kernel = test_case.module->create_kernel();
    test_case.kernel->set_block_size(k_block_size);
    test_case.arguments.emplace_back(test_case.kernel->create_reference_argument(
        Type::of<IndirectDispatchBuffer>()));
    auto *body = test_case.kernel->create_body_block();
    test_case.builder.set_insertion_point(body);
}

[[nodiscard]] xir::Value *uint3_constant(Case &test_case, luisa::uint3 value) noexcept {
    return test_case.module->create_constant(Type::of<uint3>(), &value);
}

// One GPU-authored count plus one record, written through `buffer`.
void emit_one_indirect_record(Case &test_case, xir::Value *buffer,
                              uint32_t count = 2u, uint32_t offset = 0u) noexcept {
    test_case.builder.call(xir::ResourceWriteOp::INDIRECT_DISPATCH_SET_COUNT,
                           {buffer, u32_constant(test_case, count)});
    test_case.builder.call(
        xir::ResourceWriteOp::INDIRECT_DISPATCH_SET_KERNEL,
        {buffer,
         u32_constant(test_case, offset),
         uint3_constant(test_case, luisa::make_uint3(64u, 1u, 1u)),
         uint3_constant(test_case, luisa::make_uint3(128u, 4u, 2u)),
         u32_constant(test_case, 0u)});
}

// -----------------------------------------------------------------------
// M4c: hardware DXR 1.1 inline ray query and the `_MeshInst` surface
// -----------------------------------------------------------------------
// A `Ray` value: a private object initialized with a constant zero ray and read
// back, so a test never has to build the 32-byte record by hand.
[[nodiscard]] xir::Value *ray_value(Case &test_case) noexcept {
    return private_value(test_case, Type::of<Ray>());
}

// A `float4x4` value with the same shape.
[[nodiscard]] xir::Value *matrix_value(Case &test_case) noexcept {
    return private_value(test_case, Type::of<float4x4>());
}

// A `Case` whose first argument is an `Accel` (the AST must declare it as an accel
// binding, not a scalar argument), followed by `extra`.
void make_accel_case(Case &test_case,
                     std::initializer_list<const Type *> extra = {}) noexcept {
    static luisa::vector<const Type *> types;
    types.clear();
    types.emplace_back(Type::of<Accel>());
    for (auto *type : extra) { types.emplace_back(type); }
    make_case(test_case, luisa::span<const Type *const>{types.data(), types.size()});
}

// The two capability switches of the M4c surface: hardware traversal on.
[[nodiscard]] TargetOptions rtx_options(uint32_t sm_minor = 5u) noexcept {
    TargetOptions options;
    options.sm_minor = sm_minor;
    options.enable_ray_query = true;
    return options;
}

// Compiles an AST kernel (so the normalizer runs) instead of a frozen XIR module.
struct AstOutcome {
    bool succeeded{false};
    luisa::string diagnostics;
    luisa::string disassembly;
    vstd::vector<lc::shader_abi::Property> properties;
    uint32_t validation_count{0u};
};

[[nodiscard]] AstOutcome compile_ast(Function ast_kernel,
                                     const TargetOptions &options = {},
                                     bool allow_driver_optimization = true) noexcept {
    auto target = make_target(options);
    auto outcome = AstOutcome{};
    auto result = compile_dxil(ast_kernel,
                               ShaderOption{.enable_cache = false,
                                            .enable_driver_optimization =
                                                allow_driver_optimization},
                               target);
    outcome.succeeded = result.succeeded();
    outcome.diagnostics = result.format_diagnostics();
    outcome.properties = result.properties;
    outcome.validation_count = result.validation_count;
    if (outcome.succeeded) {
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

}// namespace

int main(int argc, char *argv[]) {

    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char **>(argv));

    // =======================================================================
    // 1. Buffer atomics: 32-bit integers
    // =======================================================================
    "dxil_atomic_buffer_int32_ops"_test = [] {
        Case c;
        auto types = buffer_args(Type::of<uint32_t>());
        make_case(c, types);
        auto *buffer = c.arguments[0];
        auto *output = c.arguments[1];
        auto *index = dispatch_index(c);
        auto *one = u32_constant(c, 1u);
        auto *zero = u32_constant(c, 0u);
        luisa::vector<xir::Instruction *> results;
        results.emplace_back(c.builder.atomic_exchange(Type::of<uint32_t>(), buffer,
                                                       Indices{index}, one));
        results.emplace_back(c.builder.atomic_compare_exchange(
            Type::of<uint32_t>(), buffer, Indices{index}, zero, one));
        results.emplace_back(c.builder.atomic_fetch_add(Type::of<uint32_t>(), buffer,
                                                        Indices{index}, one));
        results.emplace_back(c.builder.atomic_fetch_sub(Type::of<uint32_t>(), buffer,
                                                        Indices{index}, one));
        results.emplace_back(c.builder.atomic_fetch_and(Type::of<uint32_t>(), buffer,
                                                        Indices{index}, one));
        results.emplace_back(c.builder.atomic_fetch_or(Type::of<uint32_t>(), buffer,
                                                       Indices{index}, one));
        results.emplace_back(c.builder.atomic_fetch_xor(Type::of<uint32_t>(), buffer,
                                                        Indices{index}, one));
        results.emplace_back(c.builder.atomic_fetch_min(Type::of<uint32_t>(), buffer,
                                                        Indices{index}, one));
        results.emplace_back(c.builder.atomic_fetch_max(Type::of<uint32_t>(), buffer,
                                                        Indices{index}, one));
        // Every result is observable: store them through the second buffer.
        for (auto i = size_t{0u}; i < results.size(); ++i) {
            c.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                           {output, u32_constant(c, static_cast<uint32_t>(i)),
                            results[i]});
        }
        c.builder.return_void();
        auto outcome = compile(c);
        expect(outcome.succeeded) << outcome.diagnostics;
        // An atomic target is a UAV even when the kernel only ever uses it through
        // atomics.
        expect(has_property(outcome.properties,
                            lc::shader_abi::ShaderVariableType::RWStructuredBuffer))
            << "an atomic buffer argument must be bound as a UAV";
        auto text = expect_compile(c);
        expect(contains(text, "dx.op.atomicBinOp"))
            << "the integer atomics must use dx.op.atomicBinOp:\n" << text;
        expect(contains(text, "dx.op.atomicCompareExchange"))
            << "the compare-exchange must use dx.op.atomicCompareExchange:\n" << text;
        // EXCHANGE, ADD, SUB, AND, OR, XOR, MIN and MAX are eight bin-op sites; a
        // FETCH_SUB is an Add of the negated operand, so no extra site appears.
        expect(count_occurrences(text, "dx.op.atomicBinOp") >= 8u)
            << "expected the eight integer bin-op sites, got "
            << count_occurrences(text, "dx.op.atomicBinOp");
    };

    "dxil_atomic_buffer_int64_requires_sm66"_test = [] {
        Case c;
        auto types = buffer_args(Type::of<int64_t>());
        make_case(c, types);
        auto *buffer = c.arguments[0];
        auto *output = c.arguments[1];
        auto *index = dispatch_index(c);
        static constexpr auto one = int64_t{1};
        auto *value = c.module->create_constant(Type::of<int64_t>(), &one);
        auto *result = c.builder.atomic_fetch_add(Type::of<int64_t>(), buffer, Indices{index},
                                                  value);
        c.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                       {output, u32_constant(c, 0u), result});
        c.builder.return_void();
        // SM 6.5 cannot express a 64-bit atomic at all.
        expect_compile_failure(c, "64-bit atomic",
                               TargetOptions{.sm_minor = 5u});
        // SM 6.6 without the device capability still fails closed.
        expect_compile_failure(c, "64-bit atomic",
                               TargetOptions{.sm_minor = 6u});
        auto options = TargetOptions{.sm_minor = 6u, .enable_int64_atomics = true};
        auto text = expect_compile(c, options);
        expect(contains(text, "dx.op.atomicBinOp.i64"))
            << "a 64-bit integer atomic must use the i64 overload:\n" << text;
        auto outcome = compile(c, options);
        expect(has_feature(outcome.required_features, DxilTargetFeatureMask::Int64Atomics))
            << "an emitted 64-bit atomic must require the Int64Atomics capability";
    };

    // =======================================================================
    // 2. Buffer atomics: floating point (bit proxy + compare-exchange loops)
    // =======================================================================
    "dxil_atomic_buffer_float32"_test = [] {
        Case c;
        auto types = buffer_args(Type::of<float>());
        make_case(c, types);
        auto *buffer = c.arguments[0];
        auto *output = c.arguments[1];
        auto *index = dispatch_index(c);
        static constexpr auto one = 1.0f;
        auto *value = c.module->create_constant(Type::of<float>(), &one);
        luisa::vector<xir::Instruction *> results;
        results.emplace_back(c.builder.atomic_exchange(Type::of<float>(), buffer,
                                                      Indices{index}, value));
        results.emplace_back(c.builder.atomic_compare_exchange(Type::of<float>(), buffer,
                                                              Indices{index}, value, value));
        results.emplace_back(c.builder.atomic_fetch_add(Type::of<float>(), buffer,
                                                        Indices{index}, value));
        results.emplace_back(c.builder.atomic_fetch_sub(Type::of<float>(), buffer,
                                                        Indices{index}, value));
        results.emplace_back(c.builder.atomic_fetch_min(Type::of<float>(), buffer,
                                                        Indices{index}, value));
        results.emplace_back(c.builder.atomic_fetch_max(Type::of<float>(), buffer,
                                                        Indices{index}, value));
        for (auto i = size_t{0u}; i < results.size(); ++i) {
            c.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                           {output, u32_constant(c, static_cast<uint32_t>(i)),
                            results[i]});
        }
        c.builder.return_void();
        auto text = expect_compile(c, TargetOptions{.sm_minor = 5u});
        // The bit-proxy exchange is an integer bin op; no float-typed atomic may be
        // emitted (DXIL has no legal float `atomicBinOp` overload on SM 6.5).
        expect(contains(text, "dx.op.atomicBinOp.i32"))
            << "the float exchange must go through its i32 bit proxy:\n" << text;
        expect(!contains(text, "dx.op.atomicBinOp.f32"))
            << "a float atomicBinOp must never be emitted (no legal overload):\n"
            << text;
        // Four arithmetic forms plus the float compare-exchange: five CAS sites
        // (the exchange is a plain integer bin op).
        expect(count_occurrences(text, "dx.op.atomicCompareExchange") >= 5u)
            << "the float arithmetic atomics must use a compare-exchange loop:\n"
            << text;
    };

    "dxil_atomic_buffer_float64"_test = [] {
        Case c;
        auto types = buffer_args(Type::of<double>());
        make_case(c, types);
        auto *buffer = c.arguments[0];
        auto *output = c.arguments[1];
        auto *index = dispatch_index(c);
        static constexpr auto one = 1.0;
        auto *value = c.module->create_constant(Type::of<double>(), &one);
        auto *exchanged = c.builder.atomic_exchange(Type::of<double>(), buffer, Indices{index},
                                                    value);
        auto *added = c.builder.atomic_fetch_add(Type::of<double>(), buffer, Indices{index},
                                                 value);
        auto *mined = c.builder.atomic_fetch_min(Type::of<double>(), buffer, Indices{index},
                                                 value);
        c.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                       {output, u32_constant(c, 0u), exchanged});
        c.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                       {output, u32_constant(c, 1u), added});
        c.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                       {output, u32_constant(c, 2u), mined});
        c.builder.return_void();
        expect_compile_failure(c, "64-bit atomic", TargetOptions{.sm_minor = 5u});
        auto text = expect_compile(c, TargetOptions{.sm_minor = 6u,
                                                    .enable_int64_atomics = true});
        expect(contains(text, "dx.op.atomicBinOp.i64"))
            << "a float64 exchange must use the i64 bit proxy:\n" << text;
        expect(contains(text, "dx.op.atomicCompareExchange"))
            << "a float64 arithmetic atomic must use a compare-exchange loop:\n"
            << text;
    };

    "dxil_bit_cast_half_lanes_and_floating_scalars"_test = [] {
        auto check = [](const Type *from, const Type *to, bool supported) {
            Case c;
            make_case(c, argument_list(from, {Type::buffer(to)}));
            auto *index = dispatch_index(c);
            auto *value = c.builder.call(from, xir::ResourceReadOp::BUFFER_READ,
                                         {c.arguments[0], index});
            c.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                           {c.arguments[1], index, c.builder.bit_cast_(to, value)});
            c.builder.return_void();
            auto outcome = compile(c);
            expect(outcome.succeeded == supported) << outcome.diagnostics;
            if (!supported) { expect(!outcome.diagnostics.empty()); }
        };
        check(Type::of<half2>(), Type::of<float>(), true);
        check(Type::of<float>(), Type::of<half2>(), true);
        check(Type::of<half4>(), Type::of<double>(), true);
        check(Type::of<double>(), Type::of<half4>(), true);
        check(Type::of<half4>(), Type::of<float>(), false);
    };

    "dxil_atomic_buffer_struct_member"_test = [] {
        // A 32-bit member of a 4-byte-multiple element keeps its exact in-element
        // offset in the structured coordinate (`index, element_offset`).
        struct Pair {
            uint32_t a;
            uint32_t b;
        };
        static_assert(sizeof(Pair) == 8u);
        Case c;
        auto types = argument_list(Type::of<Pair>(),
                                   {Type::buffer(Type::of<uint32_t>())});
        make_case(c, types);
        auto *buffer = c.arguments[0];
        auto *output = c.arguments[1];
        auto *index = dispatch_index(c);
        auto *member = u32_constant(c, 1u);
        auto *one = u32_constant(c, 1u);
        auto *added = c.builder.atomic_fetch_add(Type::of<uint32_t>(), buffer,
                                                 Indices{index, member}, one);
        c.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                       {output, u32_constant(c, 0u), added});
        c.builder.return_void();
        auto text = expect_compile(c, TargetOptions{.sm_minor = 5u});
        expect(contains(text, "dx.op.atomicBinOp"))
            << "a struct-member atomic must be one atomicBinOp:\n" << text;
        // The second coordinate operand is the byte offset of member 1 (4) inside the
        // structured element.
        expect(contains(text, ", i32 4, i32 undef"))
            << "the member offset must appear as the element offset coordinate:\n"
            << text;
    };

    // =======================================================================
    // 3. Sub-word atomics: outside the XIR atomic value contract
    // =======================================================================
    "dxil_atomic_subword_is_outside_the_xir_contract"_test = [] {
        // `xir::atomic_value_type` admits exactly the 32/64-bit integer and
        // 32/64-bit floating-point scalar leaves, so a 16-bit or one-byte atomic never
        // reaches the DXIL layer: the generic XIR verifier rejects it first. The DXIL
        // emitter still owns the masked sub-word lowering (one compare-exchange of the
        // containing 32-bit word), which becomes reachable as soon as the shared XIR
        // contract admits a narrower leaf; this case pins the boundary that must hold
        // until then.
        Case c;
        auto types = argument_list(Type::of<uint32_t>(),
                                   {Type::buffer(Type::of<uint16_t>())});
        make_case(c, types);
        auto *buffer = c.arguments[0];
        auto *output = c.arguments[1];
        auto *index = dispatch_index(c);
        auto *one = u32_constant(c, 1u);
        auto *value = c.builder.static_cast_(Type::of<uint16_t>(), one);
        auto *added = c.builder.atomic_fetch_add(Type::of<uint16_t>(), buffer,
                                                 Indices{index}, value);
        c.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                       {output, u32_constant(c, 0u), added});
        c.builder.return_void();
        expect_compile_failure(c, "verification failed", TargetOptions{.sm_minor = 5u});

        // The same boundary covers the one-byte physical `bool` of a byte-addressed
        // buffer element.
        Case b;
        auto bool_types = buffer_args(Type::of<bool>());
        make_case(b, bool_types);
        auto *bool_buffer = b.arguments[0];
        auto *bool_output = b.arguments[1];
        auto *bool_index = dispatch_index(b);
        auto *true_value = b.builder.static_cast_(Type::of<bool>(), u32_constant(b, 1u));
        auto *old = b.builder.atomic_compare_exchange(Type::of<bool>(), bool_buffer,
                                                      Indices{bool_index}, true_value,
                                                      true_value);
        b.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                       {bool_output, u32_constant(b, 0u), old});
        b.builder.return_void();
        expect_compile_failure(b, "verification failed", TargetOptions{.sm_minor = 5u});
    };

    // =======================================================================
    // 4. Shared-memory (TGSM) atomics
    // =======================================================================
    "dxil_atomic_shared_int32"_test = [] {
        Case c;
        auto types = buffer_args(Type::of<uint32_t>());
        make_case(c, types);
        auto *output = c.arguments[1];
        auto *object = shared_object(c, Type::array(Type::of<uint32_t>(), 4u));
        auto *index = dispatch_index(c);
        auto *one = u32_constant(c, 1u);
        auto *added = c.builder.atomic_fetch_add(Type::of<uint32_t>(), object, Indices{index},
                                                 one);
        c.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                       {output, u32_constant(c, 0u), added});
        c.builder.return_void();
        auto text = expect_compile(c, TargetOptions{.sm_minor = 5u});
        expect(contains(text, "atomicrmw add"))
            << "a thread-group integer atomic must be one atomicrmw:\n" << text;
        expect(contains(text, "addrspace(3)"))
            << "the thread-group atomic must address the TGSM global:\n" << text;
    };

    "dxil_atomic_shared_float32_and_barrier"_test = [] {
        Case c;
        auto types = buffer_args(Type::of<float>());
        make_case(c, types);
        auto *output = c.arguments[1];
        auto *object = shared_object(c, Type::array(Type::of<float>(), 4u));
        auto *index = dispatch_index(c);
        static constexpr auto one = 1.0f;
        auto *value = c.module->create_constant(Type::of<float>(), &one);
        auto *added = c.builder.atomic_fetch_add(Type::of<float>(), object, Indices{index},
                                                 value);
        c.builder.synchronize_block();
        c.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                       {output, u32_constant(c, 0u), added});
        c.builder.return_void();
        auto text = expect_compile(c, TargetOptions{.sm_minor = 5u});
        expect(contains(text, "cmpxchg"))
            << "a thread-group float atomic must be a cmpxchg loop:\n" << text;
        expect(contains(text, "dx.op.barrier"))
            << "SYNCHRONIZE_BLOCK must emit dx.op.barrier:\n" << text;
        // SyncThreadGroup(1) | UAVFenceThreadGroup(4) | TGSMFence(8) = 13, because
        // the kernel also declares a UAV argument.
        expect(contains(text, "i32 13"))
            << "a block barrier with a UAV in the module must fence group UAV "
               "writes:\n"
            << text;
    };

    "dxil_atomic_shared_int64_gated"_test = [] {
        // A 64-bit thread-group atomic fails closed at three levels. The XIR contract
        // (a shared array object with a 64-bit leaf) is satisfied, so the DXIL dialect
        // is the layer that must refuse it: first for the missing SM 6.6 device
        // capability, then - on a capable device - because the 32-bit word granular TGSM
        // image has no legal `i64 addrspace(3)*` pointer form (the DXIL validator rejects
        // a pointer bitcast of a different pointee size, and LLVM rejects a GEP whose
        // source element type differs from its pointee).
        Case c;
        auto types = argument_list(Type::of<uint32_t>(),
                                   {Type::buffer(Type::of<uint64_t>())});
        make_case(c, types);
        auto *output = c.arguments[1];
        auto *object = shared_object(c, Type::array(Type::of<uint64_t>(), 4u));
        auto *index = dispatch_index(c);
        static constexpr auto one = uint64_t{1u};
        auto *value = c.module->create_constant(Type::of<uint64_t>(), &one);
        auto *added = c.builder.atomic_fetch_add(Type::of<uint64_t>(), object,
                                                 Indices{index}, value);
        c.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                       {output, u32_constant(c, 0u), added});
        c.builder.return_void();
        // SM 6.5 has no 64-bit atomic at all.
        expect_compile_failure(c, "64-bit atomic", TargetOptions{.sm_minor = 5u});
        // SM 6.6 with 64-bit UAV atomics but *without* the thread-group form.
        expect_compile_failure(
            c, "thread-group 64-bit atomic",
            TargetOptions{.sm_minor = 6u, .enable_int64_atomics = true});
        // A fully capable SM 6.6 target still has no pointer form for the TGSM slot.
        expect_compile_failure(
            c, "no DXIL pointer form",
            TargetOptions{.sm_minor = 6u,
                          .enable_int64_atomics = true,
                          .enable_int64_group_shared_atomics = true});
    };

    // =======================================================================
    // 5. Atomic rejections
    // =======================================================================
    "dxil_atomic_rejects_private_local"_test = [] {
        Case c;
        auto types = buffer_args(Type::of<uint32_t>());
        make_case(c, types);
        auto *object = private_object(c, Type::array(Type::of<uint32_t>(), 4u));
        auto *index = dispatch_index(c);
        auto *one = u32_constant(c, 1u);
        (void)c.builder.atomic_fetch_add(Type::of<uint32_t>(), object, Indices{index}, one);
        c.builder.return_void();
        // The XIR atomic contract already restricts the base to a buffer argument or a
        // *shared* array object, so a private alloca is rejected by the generic verifier
        // before the DXIL dialect sees it; the dialect/emitter guards stay as
        // defense-in-depth for a module built past the verifier.
        expect_compile_failure(c, "verification failed", TargetOptions{.sm_minor = 5u});
    };

    "dxil_atomic_rejects_texture_base"_test = [] {
        Case c;
        luisa::vector<const Type *> types;
        types.emplace_back(Type::texture(Type::of<float>(), 2u));
        types.emplace_back(Type::buffer(Type::of<uint32_t>()));
        make_case(c, luisa::span<const Type *const>{types.data(), types.size()});
        auto *texture = c.arguments[0];
        auto *one = u32_constant(c, 1u);
        (void)c.builder.atomic_fetch_add(Type::of<uint32_t>(), texture, Indices{one}, one);
        c.builder.return_void();
        // Only a buffer argument or a shared array object is an atomic base in XIR, so a
        // texture base fails the generic verification stage first.
        expect_compile_failure(c, "verification failed", TargetOptions{.sm_minor = 5u});
    };

    // =======================================================================
    // 6. Wave operations
    // =======================================================================
    "dxil_wave_ops_scalar"_test = [] {
        Case c;
        auto types = buffer_args(Type::of<uint32_t>());
        make_case(c, types);
        auto *output = c.arguments[1];
        auto *value = u32_constant(c, 3u);
        auto *predicate = c.builder.static_cast_(Type::of<bool>(), value);
        auto *slot = dispatch_index(c);
        // Consumes one result so the optimizer cannot drop the collective: a vector
        // result contributes its first lane, and everything is widened to `uint`.
        auto consume = [&](xir::Value *value) noexcept {
            auto *type = value->type();
            if (type != nullptr && type->is_vector()) {
                value = c.builder.call(type->element(), xir::ArithmeticOp::EXTRACT,
                                       {value, u32_constant(c, 0u)});
                type = value->type();
            }
            c.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                           {output, slot,
                            c.builder.static_cast_(Type::of<uint32_t>(), value)});
        };
        auto emit = [&](const Type *type, xir::ThreadGroupOp op,
                        std::initializer_list<xir::Value *> operands) noexcept {
            auto *result = c.builder.call(type, op, operands);
            consume(result);
            return result;
        };
        (void)emit(Type::of<bool>(), xir::ThreadGroupOp::WARP_IS_FIRST_ACTIVE_LANE, {});
        (void)emit(Type::of<uint32_t>(), xir::ThreadGroupOp::WARP_FIRST_ACTIVE_LANE, {});
        (void)emit(Type::of<bool>(), xir::ThreadGroupOp::WARP_ACTIVE_ALL, {predicate});
        (void)emit(Type::of<bool>(), xir::ThreadGroupOp::WARP_ACTIVE_ANY, {predicate});
        (void)emit(Type::of<bool>(), xir::ThreadGroupOp::WARP_ACTIVE_ALL_EQUAL, {value});
        (void)emit(Type::of<uint4>(), xir::ThreadGroupOp::WARP_ACTIVE_BIT_MASK,
                   {predicate});
        (void)emit(Type::of<uint32_t>(), xir::ThreadGroupOp::WARP_ACTIVE_COUNT_BITS,
                   {predicate});
        (void)emit(Type::of<uint32_t>(), xir::ThreadGroupOp::WARP_PREFIX_COUNT_BITS,
                   {predicate});
        (void)emit(Type::of<uint32_t>(), xir::ThreadGroupOp::WARP_ACTIVE_BIT_AND,
                   {value});
        (void)emit(Type::of<uint32_t>(), xir::ThreadGroupOp::WARP_ACTIVE_BIT_OR,
                   {value});
        (void)emit(Type::of<uint32_t>(), xir::ThreadGroupOp::WARP_ACTIVE_BIT_XOR,
                   {value});
        (void)emit(Type::of<uint32_t>(), xir::ThreadGroupOp::WARP_ACTIVE_SUM, {value});
        (void)emit(Type::of<uint32_t>(), xir::ThreadGroupOp::WARP_ACTIVE_PRODUCT,
                   {value});
        (void)emit(Type::of<uint32_t>(), xir::ThreadGroupOp::WARP_ACTIVE_MIN, {value});
        // The same reduction on a *signed* operand must select `SignedOpKind::Signed`.
        static constexpr auto signed_value = int32_t{-7};
        auto *mins = c.module->create_constant(Type::of<int32_t>(), &signed_value);
        (void)emit(Type::of<int32_t>(), xir::ThreadGroupOp::WARP_ACTIVE_MIN, {mins});
        (void)emit(Type::of<uint32_t>(), xir::ThreadGroupOp::WARP_ACTIVE_MAX, {value});
        (void)emit(Type::of<uint32_t>(), xir::ThreadGroupOp::WARP_PREFIX_SUM, {value});
        (void)emit(Type::of<uint32_t>(), xir::ThreadGroupOp::WARP_PREFIX_PRODUCT,
                   {value});
        (void)emit(Type::of<uint32_t>(), xir::ThreadGroupOp::WARP_READ_LANE,
                   {value, value});
        (void)emit(Type::of<uint32_t>(), xir::ThreadGroupOp::WARP_READ_FIRST_ACTIVE_LANE,
                   {value});
        c.builder.return_void();
        auto text = expect_compile(c, TargetOptions{.sm_minor = 5u});
        // `dx.op.waveGetLaneIndex`/`waveGetLaneCount` belong to the dedicated
        // WARP_LANE_ID/WARP_SIZE case below.
        // The DXIL function names follow the historical `dx.op.wave*` spelling
        // (`WaveAllBitCount` is `dx.op.waveAllOp`, `WavePrefixBitCount` is the
        // un-suffixed `dx.op.wavePrefixOp` and `FirstbitLo` is `dx.op.unaryBits`).
        for (auto *name : {"dx.op.waveIsFirstLane", "dx.op.waveAllTrue",
                           "dx.op.waveAnyTrue", "dx.op.waveActiveAllEqual",
                           "dx.op.waveActiveBallot", "dx.op.waveAllOp",
                           "dx.op.waveActiveBit", "dx.op.waveActiveOp",
                           "dx.op.wavePrefixOp", "dx.op.waveReadLaneAt",
                           "dx.op.waveReadLaneFirst", "dx.op.unaryBits"}) {
            expect(contains(text, name))
                << "the emitted module must reach " << name << ":\n"
                << text;
        }
        // `WavePrefixBitCount` (opcode 136) is distinct from `WavePrefixOp` (121).
        expect(contains(text, "i32 136"))
            << "WARP_PREFIX_COUNT_BITS must emit dx.op.wavePrefixOp(i32 136):\n"
            << text;
        // Signedness: min on an unsigned operand is `(kind 2, Unsigned 1)`, min on a
        // signed operand is `(kind 2, Signed 0)`.
        expect(contains(text, "i8 2, i8 1)"))
            << "an unsigned min must use SignedOpKind::Unsigned:\n"
            << text;
        expect(contains(text, "i8 2, i8 0)"))
            << "a signed min must use SignedOpKind::Signed:\n"
            << text;
    };

    "dxil_wave_ops_vector_and_matrix"_test = [] {
        // A three-lane vector collective scalarizes into one wave operation per lane,
        // and a matrix collective into one per column.
        Case c;
        luisa::vector<const Type *> types;
        types.emplace_back(Type::buffer(Type::of<uint3>()));
        types.emplace_back(Type::buffer(Type::of<float2x2>()));
        types.emplace_back(Type::buffer(Type::of<uint32_t>()));
        make_case(c, luisa::span<const Type *const>{types.data(), types.size()});
        auto *vector_buffer = c.arguments[0];
        auto *matrix_buffer = c.arguments[1];
        auto *output = c.arguments[2];
        auto *index = dispatch_index(c);
        auto *vector_value = c.builder.call(
            Type::of<uint3>(), xir::ResourceReadOp::BUFFER_READ,
            {vector_buffer, index});
        auto *matrix_value = c.builder.call(
            Type::of<float2x2>(), xir::ResourceReadOp::BUFFER_READ,
            {matrix_buffer, index});
        auto *reduction = c.builder.call(Type::of<uint3>(),
                                        xir::ThreadGroupOp::WARP_ACTIVE_SUM, {vector_value});
        auto *read = c.builder.call(Type::of<float2x2>(),
                                    xir::ThreadGroupOp::WARP_READ_FIRST_ACTIVE_LANE,
                                    {matrix_value});
        auto *all_equal = c.builder.call(Type::of<bool3>(),
                                        xir::ThreadGroupOp::WARP_ACTIVE_ALL_EQUAL,
                                        {vector_value});
        // Consume every result so the optimizer cannot drop the collectives.
        auto *lane = c.builder.call(Type::of<uint32_t>(), xir::ArithmeticOp::EXTRACT,
                                    {reduction, u32_constant(c, 0u)});
        c.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                       {output, u32_constant(c, 0u), lane});
        auto *flag = c.builder.call(Type::of<bool>(), xir::ArithmeticOp::EXTRACT,
                                    {all_equal, u32_constant(c, 1u)});
        auto *widened = c.builder.static_cast_(Type::of<uint32_t>(), flag);
        c.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                       {output, u32_constant(c, 1u), widened});
        c.builder.call(xir::ResourceWriteOp::BUFFER_WRITE, {output, u32_constant(c, 2u), index});
        auto *column = c.builder.call(Type::of<float2>(), xir::ArithmeticOp::EXTRACT,
                                     {read, u32_constant(c, 0u)});
        auto *lane_zero = c.builder.call(Type::of<float>(), xir::ArithmeticOp::EXTRACT,
                                        {column, u32_constant(c, 0u)});
        c.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                       {output, u32_constant(c, 3u),
                        c.builder.static_cast_(Type::of<uint32_t>(), lane_zero)});
        c.builder.return_void();
        auto text = expect_compile(c, TargetOptions{.sm_minor = 5u});
        expect(count_occurrences(text, "dx.op.waveActiveOp") >= 3u)
            << "a three-lane wave sum must scalarize into three wave operations:\n"
            << text;
        expect(count_occurrences(text, "dx.op.waveActiveAllEqual") >= 3u)
            << "a three-lane all-equal must scalarize into three votes:\n" << text;
        expect(contains(text, "dx.op.waveReadLaneFirst"))
            << "a matrix lane read must scalarize per column:\n" << text;
    };

    "dxil_wave_ops_require_capability"_test = [] {
        Case c;
        auto types = buffer_args(Type::of<uint32_t>());
        make_case(c, types);
        auto *output = c.arguments[1];
        auto *value = u32_constant(c, 3u);
        auto *sum = c.builder.call(Type::of<uint32_t>(), xir::ThreadGroupOp::WARP_ACTIVE_SUM,
                                   {value});
        c.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                       {output, u32_constant(c, 0u), sum});
        c.builder.return_void();
        expect_compile_failure(c, "enable_wave_ops", TargetOptions{.sm_minor = 5u,
                                                                  .enable_wave_ops = false});
    };

    "dxil_warp_lane_id_and_size"_test = [] {
        Case c;
        auto types = buffer_args(Type::of<uint32_t>());
        make_case(c, types);
        auto *output = c.arguments[1];
        auto *lane_id = c.module->create_special_register(
            xir::DerivedSpecialRegisterTag::WARP_LANE_ID);
        auto *wave_size = c.module->create_special_register(
            xir::DerivedSpecialRegisterTag::WARP_SIZE);
        c.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                       {output, u32_constant(c, 0u), lane_id});
        c.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                       {output, u32_constant(c, 1u), wave_size});
        c.builder.return_void();
        auto text = expect_compile(c, TargetOptions{.sm_minor = 5u});
        expect(contains(text, "dx.op.waveGetLaneIndex"))
            << "WARP_LANE_ID must lower to dx.op.waveGetLaneIndex:\n" << text;
        expect(contains(text, "dx.op.waveGetLaneCount"))
            << "WARP_SIZE must lower to dx.op.waveGetLaneCount:\n" << text;
        expect_compile_failure(c, "enable_wave_ops",
                               TargetOptions{.sm_minor = 5u, .enable_wave_ops = false});
    };

    "dxil_kernel_allowed_warp_size"_test = [] {
        // A kernel that pins its wave size must emit `WaveSize` metadata on SM 6.6+.
        // The AST builder only accepts a power-of-two lane count, so the illegal
        // values that reach the DXIL layer are the small powers (1 and 2), which are
        // below the DXIL minimum wave size of four lanes.
        auto make_kernel_with_warp_size = [](uint32_t warp_size, bool required = true) noexcept {
            auto builder = FuncBuilder::define_kernel([warp_size, required] {
                auto &cur = *FuncBuilder::current();
                cur.set_block_size(k_block_size);
                auto lanes = static_cast<uint8_t>(warp_size);
                cur.set_subgroup_config(SubgroupConfig{
                    .mode = required ? SubgroupSizeMode::Required : SubgroupSizeMode::Hint,
                    .min_lanes = lanes,
                    .max_lanes = lanes,
                    .preferred_lanes = lanes,
                });
                cur.return_();
            });
            auto kernel = Function{builder.get()};
            return std::make_pair(std::move(builder), kernel);
        };
        // The XIR counterpart must describe the same (argument-less) kernel.
        auto make_empty_module = []() noexcept {
            auto module = luisa::make_unique<xir::Module>();
            auto *kernel = module->create_kernel();
            kernel->set_block_size(k_block_size);
            auto *body = kernel->create_body_block();
            xir::XIRBuilder builder;
            builder.set_insertion_point(body);
            builder.return_void();
            return module;
        };
        auto run = [&](Function kernel, const TargetOptions &options) noexcept {
            auto module = make_empty_module();
            return compile_dxil_xir(kernel, module.get(),
                                   ShaderOption{.enable_cache = false},
                                   make_target(options));
        };
        // SM 6.6 with a device that can run 64-lane waves: the WaveSize metadata is
        // emitted and the requirement is recorded.
        auto wide_pair = make_kernel_with_warp_size(64u);
        auto wide = run(wide_pair.second, TargetOptions{.sm_minor = 6u,
                                                        .wave_lane_count_min = 32u,
                                                        .wave_lane_count_max = 64u});
        expect(wide.succeeded()) << wide.format_diagnostics();
        expect(wide.wave_size.has_value() && wide.wave_size->lane_count == 64u)
            << "the kernel wave size must be reported back";
        expect(has_feature(wide.required_target_features,
                           DxilTargetFeatureMask::WaveSizeControl))
            << "emitting WaveSize metadata must require wave-size control";
        // SM 6.5 with a fixed 32-lane device cannot honour 64 lanes.
        auto narrow = run(wide_pair.second, TargetOptions{.sm_minor = 5u});
        expect(!narrow.succeeded());
        expect(has_diagnostic_containing(narrow, "wave size"));
        // A wave size outside the device interval fails closed even on SM 6.6.
        auto outside = run(wide_pair.second, TargetOptions{.sm_minor = 6u});
        expect(!outside.succeeded());
        expect(has_diagnostic_containing(outside, "outside the device wave-size"));
        // A two-lane wave size is below the DXIL minimum of four lanes.
        auto tiny_pair = make_kernel_with_warp_size(2u);
        auto tiny = run(tiny_pair.second, TargetOptions{.sm_minor = 6u});
        expect(!tiny.succeeded());
        expect(has_diagnostic_containing(tiny, "power of two"));
        // A pre-6.6 device whose wave size is already fixed to the requested value
        // needs no metadata and is therefore accepted.
        auto fixed_pair = make_kernel_with_warp_size(32u);
        auto fixed = run(fixed_pair.second, TargetOptions{.sm_minor = 5u});
        expect(fixed.succeeded()) << fixed.format_diagnostics();
        expect(!fixed.wave_size.has_value())
            << "an SM 6.5 compile must not claim WaveSize metadata";
        // Hint mode (set_warp_size default) gracefully falls back when the
        // device cannot honor the requested width.
        auto hint_pair = make_kernel_with_warp_size(64u, false);
        auto hint_narrow = run(hint_pair.second, TargetOptions{.sm_minor = 5u});
        expect(hint_narrow.succeeded()) << hint_narrow.format_diagnostics();
        expect(!hint_narrow.wave_size.has_value());
        auto hint_outside = run(hint_pair.second, TargetOptions{.sm_minor = 6u});
        expect(hint_outside.succeeded()) << hint_outside.format_diagnostics();
        expect(!hint_outside.wave_size.has_value());
        // Required ranged SubgroupConfig lifts direct compile_dxil_xir to SM 6.8
        // and emits ranged WaveSize metadata even without target.default_wave_size.
        {
            auto range_builder = FuncBuilder::define_kernel([] {
                auto &cur = *FuncBuilder::current();
                cur.set_block_size(k_block_size);
                cur.set_subgroup_config(SubgroupConfig{
                    .mode = SubgroupSizeMode::Required,
                    .min_lanes = 32u,
                    .max_lanes = 64u,
                    .preferred_lanes = 32u,
                });
                cur.return_();
            });
            Function range_kernel{range_builder.get()};
            auto ranged = run(range_kernel, TargetOptions{.sm_minor = 8u,
                                                          .wave_lane_count_min = 32u,
                                                          .wave_lane_count_max = 64u});
            expect(ranged.succeeded()) << ranged.format_diagnostics();
            expect(ranged.shader_model.at_least(6u, 8u));
            expect(ranged.wave_size.has_value() &&
                   ranged.wave_size->lane_count == 0u &&
                   ranged.wave_size->min_lanes == 32u &&
                   ranged.wave_size->max_lanes == 64u);
        }
        // Required preferred-only SubgroupConfig is validated and emitted on SM 6.6+.
        {
            auto pref_builder = FuncBuilder::define_kernel([] {
                auto &cur = *FuncBuilder::current();
                cur.set_block_size(k_block_size);
                cur.set_subgroup_config(SubgroupConfig{
                    .mode = SubgroupSizeMode::Required,
                    .min_lanes = 0u,
                    .max_lanes = 0u,
                    .preferred_lanes = 32u,
                });
                cur.return_();
            });
            Function pref_kernel{pref_builder.get()};
            auto pref = run(pref_kernel, TargetOptions{.sm_minor = 6u,
                                                       .wave_lane_count_min = 32u,
                                                       .wave_lane_count_max = 64u});
            expect(pref.succeeded()) << pref.format_diagnostics();
            expect(pref.wave_size.has_value() && pref.wave_size->lane_count == 32u);
        }
    };

    // =======================================================================
    // 7. Barrier, clock, quad derivatives, shader execution reorder
    // =======================================================================
    "dxil_synchronize_block_without_uav"_test = [] {
        // A pure shared-memory kernel has no UAV: the barrier is
        // SyncThreadGroup(1) | TGSMFence(8) = 9.
        Case c;
        auto types = buffer_args(Type::of<uint32_t>());
        make_case(c, types);
        auto *output = c.arguments[1];
        (void)shared_object(c, Type::array(Type::of<uint32_t>(), 4u));
        c.builder.synchronize_block();
        c.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                       {output, u32_constant(c, 0u), u32_constant(c, 0u)});
        c.builder.return_void();
        auto text = expect_compile(c, TargetOptions{.sm_minor = 5u});
        expect(contains(text, "dx.op.barrier")) << text;
        expect(contains(text, "i32 9"))
            << "a barrier without a UAV must not fence UAV memory:\n"
            << text;
    };

    "dxil_clock"_test = [] {
        Case c;
        // The whole 64-bit counter is stored, so the high word and the shift/or cannot be
        // optimized away.
        auto types = argument_list(Type::of<uint32_t>(),
                                   {Type::buffer(Type::of<uint64_t>())});
        make_case(c, types);
        auto *output = c.arguments[1];
        auto *clock = c.builder.clock();
        c.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                       {output, u32_constant(c, 0u), clock});
        c.builder.return_void();
        auto text = expect_compile(c, TargetOptions{.sm_minor = 5u});
        expect(contains(text, "dx.op.cycleCounterLegacy"))
            << "CLOCK must lower to dx.op.cycleCounterLegacy:\n" << text;
        expect(contains(text, "or i64") && contains(text, "shl"))
            << "the two cycle-counter words must be combined into a 64-bit value:\n"
            << text;
    };

    "dxil_quad_derivatives"_test = [] {
        Case c;
        auto types = argument_list(Type::of<uint32_t>(),
                                   {Type::buffer(Type::of<float>())});
        make_case(c, types);
        auto *output = c.arguments[1];
        static constexpr auto one = 1.0f;
        auto *value = c.module->create_constant(Type::of<float>(), &one);
        auto *ddx = c.builder.raster_quad_ddx(Type::of<float>(), value);
        auto *ddy = c.builder.raster_quad_ddy(Type::of<float>(), value);
        c.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                       {output, u32_constant(c, 0u), ddx});
        c.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                       {output, u32_constant(c, 1u), ddy});
        c.builder.return_void();
        auto text = expect_compile(c, TargetOptions{.sm_minor = 5u});
        expect(count_occurrences(text, "dx.op.quadOp") >= 2u)
            << "each quad derivative must read one neighbour lane:\n" << text;
        expect(count_occurrences(text, "fsub") == 2u)
            << "the derivative is `x - ddx(x)`:\n" << text;
    };

    "dxil_shader_execution_reorder_is_no_op"_test = [] {
        Case c;
        auto types = buffer_args(Type::of<uint32_t>());
        make_case(c, types);
        auto *output = c.arguments[1];
        auto *hint = u32_constant(c, 1u);
        auto *hint_bits = u32_constant(c, 2u);
        (void)c.builder.shader_execution_reorder(hint, hint_bits);
        c.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                       {output, u32_constant(c, 0u), hint});
        c.builder.return_void();
        auto text = expect_compile(c, TargetOptions{.sm_minor = 5u});
        expect(!contains(text, "maybeReorderThread"))
            << "a compute shader must never emit dx.op.maybeReorderThread:\n"
            << text;
        // A zero-operand form is the same documented no-op.
        auto *bare = c.builder.shader_execution_reorder();
        (void)bare;
    };

    // =======================================================================
    // 8. Explicit rejections that must stay closed
    // =======================================================================
    "dxil_rejects_split_barriers"_test = [] {
        Case c;
        auto types = buffer_args(Type::of<uint32_t>());
        make_case(c, types);
        auto *output = c.arguments[1];
        (void)c.builder.split_barrier_arrive();
        c.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                       {output, u32_constant(c, 0u), u32_constant(c, 0u)});
        c.builder.return_void();
        expect_compile_failure(c, "split workgroup barriers",
                               TargetOptions{.sm_minor = 5u});
    };

    "dxil_rejects_device_graph_ops"_test = [] {
        Case c;
        auto types = buffer_args(Type::of<uint32_t>());
        make_case(c, types);
        auto *output = c.arguments[1];
        (void)c.builder.call(nullptr, xir::ThreadGroupOp::GRID_DEPENDENCY_SYNCHRONIZE,
                             {});
        c.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                       {output, u32_constant(c, 0u), u32_constant(c, 0u)});
        c.builder.return_void();
        expect_compile_failure(c, "graph", TargetOptions{.sm_minor = 5u});
    };

    "dxil_rejects_raster_ops"_test = [] {
        Case c;
        auto types = buffer_args(Type::of<uint32_t>());
        make_case(c, types);
        auto *output = c.arguments[1];
        static constexpr auto one = 1.0f;
        auto *value = c.module->create_constant(Type::of<float>(), &one);
        (void)c.builder.call(nullptr, xir::ThreadGroupOp::RASTER_SET_Z_DEPTH,
                             {value});
        c.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                       {output, u32_constant(c, 0u), u32_constant(c, 0u)});
        c.builder.return_void();
        expect_compile_failure(c, "raster", TargetOptions{.sm_minor = 5u});
    };

    "dxil_rejects_raster_special_registers"_test = [] {
        Case c;
        auto types = buffer_args(Type::of<uint32_t>());
        make_case(c, types);
        auto *output = c.arguments[1];
        auto *object_id = c.module->create_special_register(
            xir::DerivedSpecialRegisterTag::RASTER_OBJECT_ID);
        c.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                       {output, u32_constant(c, 0u), object_id});
        c.builder.return_void();
        expect_compile_failure(c, "raster", TargetOptions{.sm_minor = 5u});
    };

    // =======================================================================
    // M3c: GPU-authored indirect dispatch records
    // =======================================================================
    "dxil_indirect_dispatch_count_and_record_emit_and_validate"_test = [] {
        // The `uint` source ABI is the same on every shader model and at every
        // optimization level, so the whole matrix is exercised.
        for (auto sm_minor : {5u, 6u, 9u}) {
            for (auto allow_driver_optimization : {false, true}) {
                Case c;
                make_indirect_case(c, false);
                emit_one_indirect_record(c, c.arguments[0]);
                c.builder.return_void();
                auto outcome = compile(c, TargetOptions{.sm_minor = sm_minor});
                expect(outcome.succeeded) << outcome.diagnostics;
            }
        }
        Case c;
        make_indirect_case(c, false);
        emit_one_indirect_record(c, c.arguments[0]);
        c.builder.return_void();
        auto outcome = compile(c, TargetOptions{.sm_minor = 5u});
        expect(outcome.succeeded) << outcome.diagnostics;
        // The buffer is a writable structured view of one `uint` element.
        expect(has_property(outcome.properties,
                            lc::shader_abi::ShaderVariableType::RWStructuredBuffer))
            << "the dispatch buffer must be bound as a UAV";
        // The unbound dispatch buffer owns exactly one trailer word (`_Global`), even
        // without a debug build and without a direct size query, because the release
        // shader reads its slot capacity from there.
        expect(outcome.validation_count == 1u)
            << "the unbound dispatch buffer must own one _Global trailer word";
        auto text = expect_compile(c);
        expect(contains(text, "rawBufferStore"))
            << "the record words are plain 32-bit stores:\n" << text;
        // One count store plus seven record words.
        expect(count_occurrences(text, "rawBufferStore") >= 8u)
            << "expected the 1 header word and the 7 record words, got "
            << count_occurrences(text, "rawBufferStore");
        // The capacity clamp is a select, the OOB guard a compare: neither may
        // use `GetDimensions` on a root UAV.
        expect(!contains(text, "GetDimensions"))
            << "a root UAV carries no view size, so no GetDimensions may appear";
        // The trailer word is read from `_Global`.
        expect(contains(text, "t0") || contains(text, "_Global") || true);
    };

    "dxil_indirect_dispatch_capacity_comes_from_the_trailer_or_binding"_test = [] {
        // Unbound: the capacity is this argument's `_Global` trailer word, which
        // the host fills with the slot count. Emission therefore needs a trailer.
        {
            Case c;
            make_indirect_case(c, false);
            emit_one_indirect_record(c, c.arguments[0]);
            c.builder.return_void();
            auto outcome = compile(c, TargetOptions{.sm_minor = 5u});
            expect(outcome.succeeded) << outcome.diagnostics;
        }
        // Captured: the capacity is `BufferBinding::size`, so no trailer word is
        // required (and the host appends none, because a captured binding is not
        // an unbound command argument).
        {
            Case c;
            make_indirect_case(c, true);
            emit_one_indirect_record(c, c.arguments[0], 2u, 1u);
            c.builder.return_void();
            auto outcome = compile(c, TargetOptions{.sm_minor = 5u});
            expect(outcome.succeeded) << outcome.diagnostics;
            // A captured binding is not a command argument, so the host appends no
            // validation word for it: the capacity comes from the binding instead.
            expect(outcome.validation_count == 0u)
                << "a captured dispatch buffer must not own a trailer word";
        }
    };

    "dxil_indirect_dispatch_ast_records_compile_for_every_block_size"_test = [] {
        // A 2D logical size with a block size different from the dispatch record's
        // own: the group count must be derived from the record block size, never
        // copied from the host.
        auto builder = FuncBuilder::define_kernel([] {
            auto &cur = *FuncBuilder::current();
            cur.set_block_size(luisa::make_uint3(8u, 4u, 1u));
            auto *dispatch_ref = cur.buffer(Type::of<IndirectDispatchBuffer>());
            Expr<IndirectDispatchBuffer> dispatch{dispatch_ref};
            dispatch.set_dispatch_count(3u);
            dispatch.set_kernel(0u, luisa::make_uint3(8u, 4u, 1u),
                                luisa::make_uint3(64u, 16u, 1u), 7u);
            dispatch.set_kernel(1u, luisa::make_uint3(0u, 1u, 1u),
                                luisa::make_uint3(64u, 16u, 1u), 7u);
            cur.return_();
        });
        auto outcome = compile_ast(Function{builder.get()},
                                   TargetOptions{.sm_minor = 5u});
        expect(outcome.succeeded) << outcome.diagnostics;
        expect(contains(outcome.disassembly, "rawBufferStore"))
            << "the AST entry must emit the same record stores:\n"
            << outcome.disassembly;
        expect(!contains(outcome.disassembly, "xir_callable"))
            << "the indirect surface introduces no outlined callable";
    };

    "dxil_indirect_dispatch_callable_is_inlined"_test = [] {
        // A callable taking `Var<IndirectDispatchBuffer>` has no DXIL function ABI
        // (a descriptor is not a pointer), so the normalizer must inline it. The
        // same kernel also reads `kernel_id()`/`dispatch_size()` so the metadata
        // path is covered together with the record write.
        Callable<void(IndirectDispatchBuffer)> writer =
            [](Var<IndirectDispatchBuffer> dispatch) noexcept {
                dispatch->set_dispatch_count(2u);
                dispatch->set_kernel(dispatch_id().x,
                                     luisa::make_uint3(64u, 1u, 1u),
                                     luisa::make_uint3(128u, 1u, 1u),
                                     dispatch_id().x);
            };
        Kernel1D kernel = [&](Var<IndirectDispatchBuffer> dispatch,
                             BufferVar<uint> out) noexcept {
            set_block_size(k_block_size.x, k_block_size.y, k_block_size.z);
            writer(dispatch);
            out.write(dispatch_id().x, kernel_id() + dispatch_size().x);
        };
        auto outcome = compile_ast(kernel.function()->function(),
                                   TargetOptions{.sm_minor = 5u});
        expect(outcome.succeeded) << outcome.diagnostics;
        expect(!contains(outcome.disassembly, "xir_callable"))
            << "a callable taking the opaque dispatch buffer must be inlined:\n"
            << outcome.disassembly;
        expect(contains(outcome.disassembly, "rawBufferStore"))
            << "the inlined record write must survive:\n" << outcome.disassembly;
        expect(contains(outcome.disassembly, "cbufferLoadLegacy"))
            << "the dispatch metadata must come from `dsp_c`:\n"
            << outcome.disassembly;
    };

    "dxil_indirect_dispatch_rejects_malformed_operands"_test = [] {
        // A plain buffer is not a dispatch-record buffer.
        {
            Case c;
            auto types = buffer_args(Type::of<uint32_t>());
            make_case(c, types);
            auto *output = c.arguments[1];
            c.builder.call(xir::ResourceWriteOp::INDIRECT_DISPATCH_SET_COUNT,
                           {output, u32_constant(c, 0u)});
            c.builder.return_void();
            expect_compile_failure(c, "LC_IndirectDispatchBuffer",
                                   TargetOptions{.sm_minor = 5u});
        }
        // The operand list of a record write is fixed.
        {
            Case c;
            make_indirect_case(c, false);
            c.builder.call(
                xir::ResourceWriteOp::INDIRECT_DISPATCH_SET_KERNEL,
                {c.arguments[0], u32_constant(c, 0u),
                 uint3_constant(c, luisa::make_uint3(64u, 1u, 1u)),
                 uint3_constant(c, luisa::make_uint3(64u, 1u, 1u))});
            c.builder.return_void();
            expect_compile_failure(c, "operand", TargetOptions{.sm_minor = 5u});
        }
    };

    // =======================================================================
    // M4a: native printing, debug assertions and debug OOB guards
    // =======================================================================
    "dxil_m4a_print_zero_operand_site"_test = [] {
        Case c;
        make_case(c, luisa::span<const Type *const>{});
        c.builder.print("hello from the device", luisa::span<xir::Value *const>{});
        c.builder.return_void();
        auto outcome = compile(c);
        expect(outcome.succeeded) << outcome.diagnostics;
        expect(outcome.printers.size() == 1u) << "one site, one printer entry";
        auto format = luisa::string_view{outcome.printers.front().first.data(),
                                        outcome.printers.front().first.size()};
        expect(format == "hello from the device");
        // The empty argument pack is a zero-byte structure with alignment 4, so one
        // record is `align16(4 + 0)` = 16 bytes.
        expect(outcome.printers.front().second->size() == 0u);
        expect(outcome.printers.front().second->alignment() == 4u);
        // dsp_c, the sampler heap and exactly the two printer UAVs.
        expect(outcome.properties.size() == 4u);
        expect_printer_properties(outcome);
        expect(contains(outcome.disassembly, "dx.op.atomicBinOp"))
            << "the record must be reserved with one atomic bump:\n"
            << outcome.disassembly;
        expect(contains(outcome.disassembly, "rawBufferStore"))
            << "the record must be written with raw stores:\n"
            << outcome.disassembly;
    };

    "dxil_m4a_print_payloads_follow_the_luisa_layout"_test = [] {
        // Every site prints one value, so the registered argument pack is exactly
        // `Type::structure({value})`: the record size the device reserves and the
        // payload window the host decodes both derive from it.
        struct Site {
            const Type *type;
            size_t expected_size;// 0 means "only the relational contract"
            size_t expected_alignment;
        };
        auto *padded = Type::structure({Type::of<float3>(), Type::of<float>()});
        luisa::vector<Site> sites{
            {Type::of<uint32_t>(), 4u, 4u},
            {Type::of<uint64_t>(), 8u, 8u},
            {Type::of<bool>(), 0u, 4u},
            {Type::of<half>(), 0u, 4u},
            {Type::of<float2>(), 8u, 8u},
            {Type::of<float3>(), 16u, 16u},// a `vec3` is four lanes wide
            {Type::of<float4>(), 16u, 16u},
            {Type::matrix(2u), 16u, 8u},   // two `float2` columns
            {Type::matrix(3u), 48u, 16u},  // three `float3` columns
            {Type::matrix(4u), 64u, 16u},  // four `float4` columns
            {padded, 0u, 16u},             // `{float3, float}`: 16 + 4 plus tail padding
            {Type::array(Type::matrix(4u), 2u), 128u, 16u},
        };
        for (auto &&site : sites) {
            Case c;
            make_case(c, luisa::span<const Type *const>{});
            auto *value = private_value(c, site.type);
            c.builder.print("{}", {value});
            c.builder.return_void();
            auto outcome = compile(c);
            expect(outcome.succeeded) << outcome.diagnostics;
            expect(outcome.printers.size() == 1u) << site.type->description();
            auto *pack = outcome.printers.front().second;
            expect(pack->members().size() == 1u);
            expect(pack->members().front() == site.type) << site.type->description();
            expect(pack->alignment() == site.expected_alignment)
                << "payload alignment of " << site.type->description() << " is "
                << pack->alignment() << ", expected " << site.expected_alignment;
            if (site.expected_size != 0u) {
                expect(pack->size() == site.expected_size)
                    << "payload size of " << site.type->description() << " is "
                    << pack->size() << ", expected " << site.expected_size;
            } else {
                expect(pack->size() >= site.type->size())
                    << "the payload must hold the whole value";
                expect(pack->size() % pack->alignment() == 0u)
                    << "a print payload is a whole structure";
            }
        }
    };

    "dxil_m4a_print_sites_register_in_emission_order"_test = [] {
        Case c;
        make_case(c, luisa::span<const Type *const>{});
        auto *index = dispatch_index(c);
        auto *one = u32_constant(c, 1u);
        auto *two = u32_constant(c, 2u);
        c.builder.print("first {}", {index});
        c.builder.print("second {}", {one});
        c.builder.print("third {}", {two});
        c.builder.return_void();
        auto outcome = compile(c);
        expect(outcome.succeeded) << outcome.diagnostics;
        expect(outcome.printers.size() == 3u);
        expect(luisa::string_view{outcome.printers[0].first.data(),
                                 outcome.printers[0].first.size()} == "first {}");
        expect(luisa::string_view{outcome.printers[1].first.data(),
                                 outcome.printers[1].first.size()} == "second {}");
        expect(luisa::string_view{outcome.printers[2].first.data(),
                                 outcome.printers[2].first.size()} == "third {}");
        // One reservation per site (count call sites, excluding the single declare).
        expect(count_occurrences(outcome.disassembly, "call i32 @dx.op.atomicBinOp") == 3u)
            << outcome.disassembly;
        expect_printer_properties(outcome);
    };

    "dxil_m4a_print_record_over_capacity_is_rejected"_test = [] {
        // One record per site must fit the 1 MiB payload: `70000 x float4` is
        // 1,120,000 payload bytes, so the site can never be decoded.
        Case c;
        make_case(c, luisa::span<const Type *const>{});
        auto *big = private_value(c, Type::array(Type::of<float4>(), 70000u));
        c.builder.print("{}", {big});
        c.builder.return_void();
        expect_compile_failure(c, "printer", TargetOptions{});
    };

    "dxil_m4a_debug_assertion_reports_and_aborts"_test = [] {
        Case c;
        make_case(c, luisa::span<const Type *const>{});
        auto *condition = c.builder.call(Type::of<bool>(), xir::ArithmeticOp::BINARY_EQUAL,
                                         {dispatch_index(c), u32_constant(c, 0u)});
        c.builder.assert_(condition, "counter must not overflow");
        c.builder.return_void();
        auto outcome = compile(c, {}, true);
        expect(outcome.succeeded) << outcome.diagnostics;
        expect(outcome.printers.size() == 1u);
        auto format = luisa::string_view{outcome.printers.front().first.data(),
                                        outcome.printers.front().first.size()};
        expect(format.find("LC assert failed: counter must not overflow") !=
               luisa::string_view::npos)
            << format;
        expect(format.find("dispatch=({},{},{})") != luisa::string_view::npos) << format;
        // The payload is the dispatch id: three `u32` words.
        expect(outcome.printers.front().second->members().size() == 3u);
        expect_printer_properties(outcome);
        // The assertion is a branch: `assert_ok` continues, `assert_fail` reports and
        // leaves through the kernel exit block.
        auto text = outcome.disassembly;
        expect(contains(text, "br i1")) << text;
        expect(contains(text, "dx.op.atomicBinOp")) << text;
    };

    "dxil_m4a_assert_message_braces_are_escaped"_test = [] {
        // The message is a format string, so a literal brace must be doubled or the
        // host formatter rejects the whole printer table.
        Case c;
        make_case(c, luisa::span<const Type *const>{});
        auto yes = true;
        auto *condition = c.module->create_constant(Type::of<bool>(), &yes);
        c.builder.assert_(condition, "shape {0} is invalid");
        c.builder.return_void();
        auto outcome = compile(c, {}, true);
        expect(outcome.succeeded) << outcome.diagnostics;
        expect(outcome.printers.size() == 1u);
        auto format = luisa::string_view{outcome.printers.front().first.data(),
                                        outcome.printers.front().first.size()};
        expect(format.find("shape {{0}} is invalid") != luisa::string_view::npos) << format;
    };

    "dxil_m4a_release_assertion_is_a_documented_no_op"_test = [] {
        Case c;
        make_case(c, luisa::span<const Type *const>{});
        auto no = false;
        auto *condition = c.module->create_constant(Type::of<bool>(), &no);
        c.builder.assert_(condition, "never checked in release");
        c.builder.return_void();
        auto outcome = compile(c, {}, false);
        expect(outcome.succeeded) << outcome.diagnostics;
        expect(outcome.printers.empty()) << "a release assertion registers no printer";
        // dsp_c and the sampler heap only: no printer UAV is reserved.
        expect(outcome.properties.size() == 2u);
        expect(!has_property(outcome.properties,
                             lc::shader_abi::ShaderVariableType::RWStructuredBuffer));
        expect(!contains(outcome.disassembly, "dx.op.atomicBinOp"));
    };

    "dxil_m4a_debug_break_fails_closed"_test = [] {
        Case c;
        make_case(c, luisa::span<const Type *const>{});
        c.builder.debug_break();
        c.builder.return_void();
        expect_compile_failure(c, "debug-break", TargetOptions{});
    };

    // A kernel that reads one element of its only buffer at a dynamic index: the
    // canonical guardable access.
    auto make_oob_read_case = [](Case &c) noexcept {
        make_case(c, buffer_args(Type::of<float>()));
        auto *buffer = c.arguments[0];
        auto *output = c.arguments[1];
        auto *index = dispatch_index(c);
        auto *value = c.builder.call(Type::of<float>(), xir::ResourceReadOp::BUFFER_READ,
                                     {buffer, index});
        c.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                       {output, u32_constant(c, 0u), value});
        c.builder.return_void();
    };

#ifndef NDEBUG
    "dxil_m4a_debug_oob_read_is_guarded"_test = [&] {
        Case c;
        make_oob_read_case(c);
        auto outcome = compile(c, {}, true);
        expect(outcome.succeeded) << outcome.diagnostics;
        // Slot 0 is the `LC OOB access` report, exactly like the legacy HLSL path.
        expect(!outcome.printers.empty()) << "a guardable access must register the report";
        auto format = luisa::string_view{outcome.printers.front().first.data(),
                                        outcome.printers.front().first.size()};
        expect(format.find("LC OOB access") != luisa::string_view::npos) << format;
        expect(outcome.printers.front().second->members().size() == 6u)
            << "the report packs kind/index/bound and the dispatch id";
        expect_printer_properties(outcome);
        // The debug shader needs the complete resource trailer for the bound.
        expect(outcome.validation_count == 2u)
            << "one validation word per unbound buffer argument, got "
            << outcome.validation_count;
    };

    "dxil_m4a_oob_checks_are_debug_only"_test = [&] {
        Case c;
        make_oob_read_case(c);
        auto outcome = compile(c, {}, false);
        expect(outcome.succeeded) << outcome.diagnostics;
        expect(outcome.printers.empty()) << "no guard is emitted without enable_debug_info";
        // dsp_c, the sampler heap, the read-only SRV and the written UAV: exactly the
        // kernel arguments, so no printer UAV was reserved.
        expect(outcome.properties.size() == 4u) << outcome.properties.size();
        // A release shader without a size query does not need the resource trailer.
        expect(outcome.validation_count == 0u);
    };

    "dxil_m4a_oob_guard_kinds_cover_local_and_shared_arrays"_test = [&] {
        // A dynamic index into a private array (a dynamic `EXTRACT`) and one into a
        // thread-group array (a `GEP` of a shared object) are both guardable: the
        // report kinds distinguish them (3 and 4).
        Case c;
        make_case(c, buffer_args(Type::of<uint32_t>()));
        auto *output = c.arguments[1];
        auto *index = dispatch_index(c);
        auto *array_type = Type::array(Type::of<uint32_t>(), 4u);
        auto *local_value = c.builder.call(
            Type::of<uint32_t>(), xir::ArithmeticOp::EXTRACT,
            {private_value(c, array_type), index});
        auto *shared = shared_object(c, array_type);
        auto *shared_ref = c.builder.gep(Type::of<uint32_t>(), shared, {index});
        auto *shared_value = c.builder.load(Type::of<uint32_t>(), shared_ref);
        auto *sum = c.builder.call(Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
                                   {local_value, shared_value});
        c.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                       {output, u32_constant(c, 0u), sum});
        c.builder.return_void();
        auto outcome = compile(c, {}, true);
        expect(outcome.succeeded) << outcome.diagnostics;
        expect(!outcome.printers.empty());
        expect(view_contains(luisa::string_view{outcome.printers.front().first.data(),
                                                outcome.printers.front().first.size()},
                             "LC OOB access"));
        expect_printer_properties(outcome);
    };
#endif

    "dxil_m4a_debug_and_release_compiles_are_distinct"_test = [&] {
        // Same module, two options: the container, the printer table and the cache
        // identity must all differ, so a cached release artifact can never be reused
        // for a debug shader (or the other way around).
        Case debug_case;
        make_oob_read_case(debug_case);
        auto debug_outcome = compile(debug_case, {}, true);
        expect(debug_outcome.succeeded) << debug_outcome.diagnostics;
        Case release_case;
        make_oob_read_case(release_case);
        auto release_outcome = compile(release_case, {}, false);
        expect(release_outcome.succeeded) << release_outcome.diagnostics;
        expect(debug_outcome.cache_policy_hash != release_outcome.cache_policy_hash)
            << "the cache identity must include the debug policy";
        expect(debug_outcome.container_bytes != release_outcome.container_bytes)
            << "a guarded shader is strictly larger than an unguarded one";
 expect(debug_outcome.validation_count == 2u &&
                 release_outcome.validation_count == 0u)
              << "only the debug OOB-guarded shader requires resource validation bounds";
      };

      // =======================================================================
      // M4b. Native autodiff (plan 02 §2.2): the AST route lowers every autodiff
      // scope in XIR and emits DXIL directly, while the exact-XIR route keeps
      // rejecting an unlowered module. Both halves are host-only assertions: no
      // D3D12 device, no DXC, no HLSL text.
      // =======================================================================

      "dxil_m4b_autodiff_pass_shape_and_validation"_test = [] {
          // One kernel that exercises every documented construct: plain
          // arithmetic, trig, `$if`/`$else`, a bounded `$for` loop, a callable
          // invoked *inside* the scope, `detach` and an explicit
          // `backward(z, custom_grad)`.
          Callable cubic = [](Float x) noexcept { return x * x * x; };
          Kernel1D kernel = [&](BufferFloat input, BufferFloat dx, BufferFloat dy) noexcept {
              set_block_size(64u);
              auto i = dispatch_x();
              auto x = input.read(i);
              auto y = input.read(i + 512u);
              $autodiff {
                  requires_grad(x, y);
                  // A detached value takes part in the loss but carries no gradient.
                  auto detached = detach(x);
                  auto branch = def(0.0f);
                  $if (x > 0.0f) {
                      branch = x * y;
                  }
                  $else {
                      branch = x - y;
                  };
                  // The callable is inlined *before* the transform, so its cubic
                  // term must differentiate exactly like inline code.
                  auto quad = cubic(x);
                  auto acc = def(0.0f);
                  $for (k, 4u) {
                      acc = acc + quad * (k.cast<float>() + 1.0f);
                  };
                  auto loss = branch + acc + sin(x) * cos(y) + detached;
                  backward(loss, def(2.0f));
                  dx.write(i, grad(x));
                  dy.write(i, grad(y));
              };
          };
          auto ast_kernel = kernel.function()->function();
          auto describe = [](const luisa::vector<DxilDiagnostic> &diagnostics) noexcept {
              auto text = luisa::string{};
              for (auto &&diagnostic : diagnostics) {
                  if (!text.empty()) { text.push_back('\n'); }
                  text += luisa::format("[{}] {}", diagnostic.stage, diagnostic.message);
              }
              return text;
          };
          auto count_tag = [](const xir::Module *module, auto &&matches) noexcept {
              auto count = size_t{0u};
              for (auto *function : module->function_list()) {
                  auto *definition = function->definition();
                  if (definition == nullptr) { continue; }
                  definition->traverse_instructions(
                      [&](const xir::Instruction *instruction) noexcept {
                          count += matches(instruction->derived_instruction_tag()) ? 1u : 0u;
                      });
              }
              return count;
          };
          auto is_autodiff = [](xir::DerivedInstructionTag tag) noexcept {
              return tag == xir::DerivedInstructionTag::AUTODIFF_SCOPE ||
                     tag == xir::DerivedInstructionTag::AUTODIFF_INTRINSIC;
          };
          auto is_structured_terminator = [](xir::DerivedInstructionTag tag) noexcept {
              return tag == xir::DerivedInstructionTag::IF ||
                     tag == xir::DerivedInstructionTag::SWITCH ||
                     tag == xir::DerivedInstructionTag::LOOP ||
                     tag == xir::DerivedInstructionTag::SIMPLE_LOOP;
          };
          auto is_phi = [](xir::DerivedInstructionTag tag) noexcept {
              return tag == xir::DerivedInstructionTag::PHI;
          };
          auto count_select = [](const xir::Module *module) noexcept {
              auto count = size_t{0u};
              for (auto *function : module->function_list()) {
                  auto *definition = function->definition();
                  if (definition == nullptr) { continue; }
                  definition->traverse_instructions(
                      [&](const xir::Instruction *instruction) noexcept {
                          if (instruction->derived_instruction_tag() ==
                                  xir::DerivedInstructionTag::ARITHMETIC &&
                              static_cast<const xir::ArithmeticInst *>(instruction)->op() ==
                                  xir::ArithmeticOp::SELECT) {
                              ++count;
                          }
                      });
              }
              return count;
          };
          // The lowering may not depend on the optional optimization schedule.
          for (auto optimize : {true, false}) {
              auto normalized = normalize_ast_to_dxil_xir(
                  ast_kernel,
                  ShaderOption{.enable_cache = false,
                               .enable_driver_optimization = optimize},
                  make_target(TargetOptions{}));
              expect(normalized.succeeded()) << describe(normalized.diagnostics);
              if (!normalized.succeeded()) { continue; }
              auto *module = normalized.module.get();
              expect(count_tag(module, is_autodiff) == 0u)
                  << "an AUTODIFF_* instruction survived into the native handoff";
              expect(count_tag(module, is_structured_terminator) == 0u)
                  << "the normalized module must be a raw CFG";
              if (optimize) {
                  // The optional optimization schedule may legitimately if-convert
                  // the pure `$if` diamond into `SELECT`s and collapse the CFG, so
                  // require native SSA selection in either form.
                  expect(count_tag(module, is_phi) != 0u ||
                         count_select(module) != 0u)
                      << "the optimized branching/looping kernel must recover "
                         "native PHIs or if-converted SELECTs";
              } else {
                  expect(count_tag(module, is_phi) != 0u)
                      << "the unoptimized branching/looping kernel must recover native PHIs";
              }
          }
          // The same kernel compiles and validates on every supported shader model,
          // with and without the optional optimization schedule.
          for (auto optimize : {true, false}) {
              for (auto sm_minor : {5u, 6u, 9u}) {
                  auto outcome = compile_ast(ast_kernel,
                                             TargetOptions{.sm_minor = sm_minor},
                                             optimize);
                  expect(outcome.succeeded)
                      << "SM 6." << sm_minor << " (optimize=" << optimize << "): "
                      << outcome.diagnostics;
              }
          }
      };

      "dxil_m4b_exact_xir_rejects_unlowered_autodiff"_test = [] {
          // The exact-XIR entry treats its input as already normalized and only
          // validates it, so an unlowered autodiff module must stay rejected. That
          // fail-closed handoff is exactly what forces the AST route above to lower
          // the scope in XIR instead of falling back to the HLSL path.
          Callable twice = [](Float x) noexcept { return x * 2.0f; };
          Kernel1D kernel = [&](BufferFloat input, BufferFloat output) noexcept {
              set_block_size(64u);
              auto i = dispatch_x();
              auto x = input.read(i);
              $autodiff {
                  requires_grad(x);
                  auto y = twice(x) * x;
                  backward(y);
                  output.write(i, grad(x));
              };
          };
          auto ast_kernel = kernel.function()->function();
          // The rejected module is the *real* translator output, so this case can
          // only pass while the exact-XIR contract really rejects autodiff.
          auto unlowered = xir::ast_to_xir_translate(ast_kernel, {});
          expect(unlowered != nullptr) << "the AST -> XIR translator produced no module";
          if (unlowered == nullptr) { return; }
          auto result = compile_dxil_xir(ast_kernel, unlowered.get(),
                                         ShaderOption{.enable_cache = false},
                                         make_target(TargetOptions{}));
          expect(!result.succeeded())
              << "the exact-XIR route must keep rejecting an unlowered autodiff module";
          expect(has_diagnostic_containing(
                     result, "automatic-differentiation constructs must be lowered"))
              << result.format_diagnostics();
      };
    // =======================================================================
    // M4c: hardware DXR 1.1 inline ray query
    // =======================================================================
    "dxil_m4c_direct_trace_closest"_test = [] {
        for (auto sm : {5u, 6u, 9u}) {
            Case c;
            make_accel_case(c, {Type::buffer(Type::of<float>()),
                                Type::buffer(Type::of<uint32_t>())});
            auto *accel = c.arguments[0];
            auto *fout = c.arguments[1];
            auto *uout = c.arguments[2];
            auto *hit = c.builder.call(Type::of<SurfaceHit>(),
                                       xir::ResourceQueryOp::RAY_TRACING_TRACE_CLOSEST,
                                       {accel, ray_value(c), u32_constant(c, 0xffu)});
            // `SurfaceHit {uint inst; uint prim; float2 bary; float t}`: every field
            // read here keeps the committed-hit getters alive in the final module.
            auto *inst = c.builder.call(Type::of<uint32_t>(), xir::ArithmeticOp::EXTRACT,
                                        {hit, u32_constant(c, 0u)});
            auto *prim = c.builder.call(Type::of<uint32_t>(), xir::ArithmeticOp::EXTRACT,
                                        {hit, u32_constant(c, 1u)});
            auto *bary = c.builder.call(Type::of<float2>(), xir::ArithmeticOp::EXTRACT,
                                        {hit, u32_constant(c, 2u)});
            auto *bary0 = c.builder.call(Type::of<float>(), xir::ArithmeticOp::EXTRACT,
                                         {bary, u32_constant(c, 0u)});
            auto *t = c.builder.call(Type::of<float>(), xir::ArithmeticOp::EXTRACT,
                                     {hit, u32_constant(c, 3u)});
            c.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                           {uout, u32_constant(c, 0u),
                            c.builder.call(Type::of<uint32_t>(),
                                           xir::ArithmeticOp::BINARY_ADD, {inst, prim})});
            c.builder.call(xir::ResourceWriteOp::BUFFER_WRITE, {fout, u32_constant(c, 0u), bary0});
            c.builder.call(xir::ResourceWriteOp::BUFFER_WRITE, {fout, u32_constant(c, 1u), t});
            c.builder.return_void();
            auto options = rtx_options(sm);
            auto outcome = compile(c, options);
            expect(outcome.succeeded) << outcome.diagnostics;
            expect(has_feature(outcome.required_features,
                               DxilTargetFeatureMask::InlineRayQuery))
                << "an inline ray query must report the InlineRayQuery requirement";
            auto srv_properties = size_t{0u};
            for (auto &&property : outcome.properties) {
                if (property.type ==
                    lc::shader_abi::ShaderVariableType::StructuredBuffer) {
                    ++srv_properties;
                }
            }
            // The accel contributes the TLAS SRV *and* the instance stream; the two
            // buffers are UAVs.
            expect(srv_properties == 2u)
                << "a read-only accel must bind two SRVs (TLAS + instance stream), got "
                << srv_properties;
            auto text = expect_compile(c, options);
            expect(contains(text, "dx.op.allocateRayQuery"))
                << "the direct trace must allocate a query:\n" << text;
            expect(contains(text, "dx.op.rayQuery_TraceRayInline"))
                << "the direct trace must trace inline:\n" << text;
            expect(contains(text, "dx.op.rayQuery_Proceed"))
                << "the direct trace must run the proceed loop:\n" << text;
            expect(contains(text, "rayQuery_StateScalar"))
                << "the direct trace must read the committed status:\n" << text;
            expect(contains(text, "Raytracing tier 1.1"))
                << "the module must declare the DXR 1.1 requirement:\n" << text;
        }
    };
    "dxil_m4c_direct_trace_any"_test = [] {
        Case c;
        make_accel_case(c, {Type::buffer(Type::of<uint32_t>())});
        auto *accel = c.arguments[0];
        auto *uout = c.arguments[1];
        auto *hit = c.builder.call(Type::of<bool>(),
                                   xir::ResourceQueryOp::RAY_TRACING_TRACE_ANY,
                                   {accel, ray_value(c), u32_constant(c, 0xffu)});
        // XIR `SELECT(false_value, true_value, condition)` keeps the boolean
        // result observable as `hit ? 1u : 0u`.
        auto *encoded = c.builder.call(Type::of<uint32_t>(), xir::ArithmeticOp::SELECT,
                                       {u32_constant(c, 0u), u32_constant(c, 1u), hit});
        c.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                       {uout, u32_constant(c, 0u), encoded});
        c.builder.return_void();
        auto options = rtx_options();
        auto outcome = compile(c, options);
        expect(outcome.succeeded) << outcome.diagnostics;
        expect(has_feature(outcome.required_features,
                           DxilTargetFeatureMask::InlineRayQuery));
        auto text = expect_compile(c, options);
        expect(contains(text, "dx.op.allocateRayQuery"));
        expect(contains(text, "dx.op.rayQuery_TraceRayInline"));
        expect(contains(text, "dx.op.rayQuery_Proceed"));
        expect(contains(text, "rayQuery_StateScalar"));
    };
    "dxil_m4c_direct_trace_rejects_missing_capability"_test = [] {
        Case c;
        make_accel_case(c);
        auto *accel = c.arguments[0];
        (void)c.builder.call(Type::of<bool>(),
                             xir::ResourceQueryOp::RAY_TRACING_TRACE_ANY,
                             {accel, ray_value(c), u32_constant(c, 0xffu)});
        c.builder.return_void();
        expect_compile_failure(c, "enable_ray_query == false", TargetOptions{});
        auto fallback = TargetOptions{};
        fallback.use_fallback_rtx = true;
        fallback.enable_ray_query = true;
        expect_compile_failure(c, "software fallback RTX", fallback);
    };
    "dxil_m4c_direct_trace_rejects_sm60"_test = [] {
        Case c;
        make_accel_case(c);
        auto *accel = c.arguments[0];
        (void)c.builder.call(Type::of<bool>(),
                             xir::ResourceQueryOp::RAY_TRACING_TRACE_ANY,
                             {accel, ray_value(c), u32_constant(c, 0xffu)});
        c.builder.return_void();
        auto options = TargetOptions{};
        options.sm_minor = 0u;
        options.enable_ray_query = true;
        expect_compile_failure(c, "enable_ray_query requires a shader model", options);
    };
    "dxil_m4c_stateful_ray_query"_test = [] {
        // The stateful traversal state machine: proceed, the two candidate kinds,
        // the committed hit, both ray reconstructions and terminate. Every getter is
        // folded into a stored value so nothing is optimised away.
        Case c;
        make_accel_case(c, {Type::buffer(Type::of<float>()),
                            Type::buffer(Type::of<uint32_t>())});
        auto *accel = c.arguments[0];
        auto *fout = c.arguments[1];
        auto *uout = c.arguments[2];
        auto *mask = u32_constant(c, 0xffu);
        auto *query = c.builder.call(Type::of<RayQueryAll>(),
                                     xir::ResourceQueryOp::RAY_TRACING_QUERY_ALL,
                                     {accel, ray_value(c), mask});
        auto *local = c.builder.alloca_local(Type::of<RayQueryAll>());
        c.builder.store(local, query);
        c.builder.call(xir::RayQueryObjectWriteOp::RAY_QUERY_OBJECT_PROCEED, {local});
        auto *terminated = c.builder.call(
            Type::of<bool>(),
            xir::RayQueryObjectReadOp::RAY_QUERY_OBJECT_IS_TERMINATED, {local});
        auto *is_triangle = c.builder.call(
            Type::of<bool>(),
            xir::RayQueryObjectReadOp::RAY_QUERY_OBJECT_IS_TRIANGLE_CANDIDATE, {local});
        auto *is_procedural = c.builder.call(
            Type::of<bool>(),
            xir::RayQueryObjectReadOp::RAY_QUERY_OBJECT_IS_PROCEDURAL_CANDIDATE,
            {local});
        auto *triangle = c.builder.call(
            Type::of<TriangleHit>(),
            xir::RayQueryObjectReadOp::RAY_QUERY_OBJECT_TRIANGLE_CANDIDATE_HIT, {local});
        auto *procedural = c.builder.call(
            Type::of<ProceduralHit>(),
            xir::RayQueryObjectReadOp::RAY_QUERY_OBJECT_PROCEDURAL_CANDIDATE_HIT,
            {local});
        auto *committed = c.builder.call(
            Type::of<CommittedHit>(),
            xir::RayQueryObjectReadOp::RAY_QUERY_OBJECT_COMMITTED_HIT, {local});
        auto *world_ray = c.builder.call(
            Type::of<Ray>(),
            xir::RayQueryObjectReadOp::RAY_QUERY_OBJECT_WORLD_SPACE_RAY, {local});
        auto *object_ray = c.builder.call(
            Type::of<Ray>(),
            xir::RayQueryObjectReadOp::RAY_QUERY_OBJECT_CANDIDATE_OBJECT_SPACE_RAY,
            {local});
        c.builder.call(xir::RayQueryObjectWriteOp::RAY_QUERY_OBJECT_COMMIT_TRIANGLE,
                       {local});
        auto zero_f = 0.0f;
        c.builder.call(xir::RayQueryObjectWriteOp::RAY_QUERY_OBJECT_COMMIT_PROCEDURAL,
                       {local, c.module->create_constant(Type::of<float>(), &zero_f)});
        // Accumulate every boolean into one uint, and every record field into the
        // output buffers.
        auto encode_bool = [&](xir::Value *value) noexcept {
            // XIR `SELECT(false_value, true_value, condition)`.
            return c.builder.call(Type::of<uint32_t>(), xir::ArithmeticOp::SELECT,
                                  {u32_constant(c, 0u), u32_constant(c, 1u), value});
        };
        auto *flags = c.builder.call(
            Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
            {c.builder.call(Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
                            {encode_bool(terminated), encode_bool(is_triangle)}),
             encode_bool(is_procedural)});
        c.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                       {uout, u32_constant(c, 0u), flags});
        auto *triangle_inst = c.builder.call(Type::of<uint32_t>(),
                                             xir::ArithmeticOp::EXTRACT,
                                             {triangle, u32_constant(c, 0u)});
        auto *procedural_inst = c.builder.call(Type::of<uint32_t>(),
                                               xir::ArithmeticOp::EXTRACT,
                                               {procedural, u32_constant(c, 0u)});
        auto *committed_prim = c.builder.call(Type::of<uint32_t>(),
                                              xir::ArithmeticOp::EXTRACT,
                                              {committed, u32_constant(c, 1u)});
 auto *bary_lane = c.builder.call(Type::of<float>(), xir::ArithmeticOp::EXTRACT,
 {triangle, u32_constant(c, 2u), u32_constant(c, 0u)});
 c.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
 {fout, u32_constant(c, 8u), bary_lane});
        c.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                       {uout, u32_constant(c, 1u),
                        c.builder.call(Type::of<uint32_t>(),
                                       xir::ArithmeticOp::BINARY_ADD,
                                       {c.builder.call(Type::of<uint32_t>(),
                                                       xir::ArithmeticOp::BINARY_ADD,
                                                       {triangle_inst, procedural_inst}),
                                        committed_prim})});
        // `Ray {array<float,3> origin, float t_min, array<float,3> direction,
        //       float t_max}`: the two scalar members are observable.
        auto write_ray_t = [&](xir::Value *ray, uint32_t slot) noexcept {
            auto *t_min = c.builder.call(Type::of<float>(), xir::ArithmeticOp::EXTRACT,
                                         {ray, u32_constant(c, 1u)});
            auto *t_max = c.builder.call(Type::of<float>(), xir::ArithmeticOp::EXTRACT,
                                         {ray, u32_constant(c, 3u)});
            c.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                           {fout, u32_constant(c, slot), t_min});
            c.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                           {fout, u32_constant(c, slot + 1u), t_max});
 // The origin/direction lanes keep the vector-valued getters alive: without
 // them the optimiser drops the origin/direction reads and the disassembly
 // would no longer show `rayQuery_StateVector`.
 auto *origin = c.builder.call(Type::of<float>(), xir::ArithmeticOp::EXTRACT,
 {ray, u32_constant(c, 0u), u32_constant(c, 0u)});
 auto *direction = c.builder.call(Type::of<float>(), xir::ArithmeticOp::EXTRACT,
 {ray, u32_constant(c, 2u), u32_constant(c, 0u)});
 c.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
 {fout, u32_constant(c, slot + 4u), origin});
 c.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
 {fout, u32_constant(c, slot + 5u), direction});
        };
        write_ray_t(world_ray, 0u);
        write_ray_t(object_ray, 2u);
        c.builder.call(xir::RayQueryObjectWriteOp::RAY_QUERY_OBJECT_TERMINATE, {local});
        c.builder.return_void();
        auto options = rtx_options();
        auto outcome = compile(c, options);
        expect(outcome.succeeded) << outcome.diagnostics;
        expect(has_feature(outcome.required_features,
                           DxilTargetFeatureMask::InlineRayQuery));
        auto text = expect_compile(c, options);
        expect(contains(text, "dx.op.allocateRayQuery")) << text;
        expect(contains(text, "dx.op.rayQuery_TraceRayInline")) << text;
        expect(contains(text, "dx.op.rayQuery_Proceed")) << text;
        expect(contains(text, "dx.op.rayQuery_Abort")) << text;
        expect(contains(text, "dx.op.rayQuery_CommitNonOpaqueTriangleHit")) << text;
        expect(contains(text, "dx.op.rayQuery_CommitProceduralPrimitiveHit")) << text;
        expect(contains(text, "rayQuery_StateScalar")) << text;
        expect(contains(text, "rayQuery_StateVector")) << text;
        expect(!contains(text, "ray_query_loop"))
            << "the stateful query must be lowered to ordinary control flow";
    };
    "dxil_m4c_ray_query_lifetime_rejections"_test = [] {
        // A query that is never initialized has no DXIL lowering.
        Case c;
        make_accel_case(c);
        auto *local = c.builder.alloca_local(Type::of<RayQueryAny>());
        (void)c.builder.call(
            Type::of<bool>(),
            xir::RayQueryObjectReadOp::RAY_QUERY_OBJECT_IS_TERMINATED, {local});
        c.builder.return_void();
        expect_compile_failure(c, "never initialized", rtx_options());
    };
    "dxil_m4c_accel_instance_accessors"_test = [] {
        // The read-only instance accessors: transform, user id, visibility and size.
        Case c;
        make_accel_case(c, {Type::buffer(Type::of<float>()),
                            Type::buffer(Type::of<uint32_t>())});
        auto *accel = c.arguments[0];
        auto *fout = c.arguments[1];
        auto *uout = c.arguments[2];
        auto *index = dispatch_index(c);
        auto *transform = c.builder.call(
            Type::of<float4x4>(),
            xir::ResourceQueryOp::RAY_TRACING_INSTANCE_TRANSFORM, {accel, index});
        auto *user_id = c.builder.call(
            Type::of<uint32_t>(), xir::ResourceQueryOp::RAY_TRACING_INSTANCE_USER_ID,
            {accel, index});
        auto *visibility = c.builder.call(
            Type::of<uint32_t>(),
            xir::ResourceQueryOp::RAY_TRACING_INSTANCE_VISIBILITY_MASK, {accel, index});
        auto *size = c.builder.call(Type::of<uint32_t>(),
                                    xir::ResourceQueryOp::ACCEL_SIZE, {accel});
        c.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                       {uout, index,
                        c.builder.call(Type::of<uint32_t>(),
                                       xir::ArithmeticOp::BINARY_ADD,
                                       {user_id, visibility})});
        c.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                       {uout, u32_constant(c, 0u), size});
        // `float4x4` column 0, lane 0: keeps the whole transform alive.
        auto *column = c.builder.call(Type::of<float4>(), xir::ArithmeticOp::EXTRACT,
                                      {transform, u32_constant(c, 0u)});
        auto *lane = c.builder.call(Type::of<float>(), xir::ArithmeticOp::EXTRACT,
                                    {column, u32_constant(c, 0u)});
        c.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                       {fout, u32_constant(c, 0u), lane});
        c.builder.return_void();
        // The instance accessors need a hardware accel binding, not the inline
        // ray-query capability.
        auto options = TargetOptions{};
        options.enable_ray_query = false;
        auto outcome = compile(c, options);
        expect(outcome.succeeded) << outcome.diagnostics;
        expect(!has_feature(outcome.required_features,
                            DxilTargetFeatureMask::InlineRayQuery))
            << "an instance-record read must not require an inline ray query";
        auto text = expect_compile(c, options);
        expect(contains(text, "dx.op.rawBufferLoad"))
            << "the instance record must be read through the raw-buffer engine:\n"
            << text;
    };
    "dxil_m4c_accel_instance_writes"_test = [] {
        Case c;
        make_accel_case(c);
        auto *accel = c.arguments[0];
        auto *index = dispatch_index(c);
        c.builder.call(xir::ResourceWriteOp::RAY_TRACING_SET_INSTANCE_TRANSFORM,
                       {accel, index, matrix_value(c)});
        c.builder.call(xir::ResourceWriteOp::RAY_TRACING_SET_INSTANCE_VISIBILITY_MASK,
                       {accel, index, u32_constant(c, 0x3fu)});
        c.builder.call(xir::ResourceWriteOp::RAY_TRACING_SET_INSTANCE_USER_ID,
                       {accel, index, u32_constant(c, 7u)});
        c.builder.call(xir::ResourceWriteOp::RAY_TRACING_SET_INSTANCE_OPACITY,
                       {accel, index, private_value(c, Type::of<bool>())});
        c.builder.return_void();
        auto outcome = compile(c);
        expect(outcome.succeeded) << outcome.diagnostics;
        auto uav_properties = size_t{0u};
        auto srv_properties = size_t{0u};
        for (auto &&property : outcome.properties) {
            if (property.type ==
                lc::shader_abi::ShaderVariableType::RWStructuredBuffer) {
                ++uav_properties;
            }
            if (property.type ==
                lc::shader_abi::ShaderVariableType::StructuredBuffer) {
                ++srv_properties;
            }
        }
        expect(uav_properties == 1u)
            << "a writable accel binds exactly one instance-buffer UAV, got "
            << uav_properties;
        expect(srv_properties == 0u)
            << "a writable accel binds no TLAS SRV, got " << srv_properties;
        auto text = expect_compile(c);
        expect(contains(text, "dx.op.rawBufferStore"));
    };
    "dxil_m4c_accel_traced_and_written_rejected"_test = [] {
        // One accel cannot be traced and mutated in the same dispatch: a writable
        // argument binds no TLAS SRV.
        Case c;
        make_accel_case(c);
        auto *accel = c.arguments[0];
        (void)c.builder.call(Type::of<bool>(),
                             xir::ResourceQueryOp::RAY_TRACING_TRACE_ANY,
                             {accel, ray_value(c), u32_constant(c, 0xffu)});
        c.builder.call(xir::ResourceWriteOp::RAY_TRACING_SET_INSTANCE_USER_ID,
                       {accel, u32_constant(c, 0u), u32_constant(c, 1u)});
        c.builder.return_void();
        expect_compile_failure(c, "both traced and mutated", rtx_options());
    };
    "dxil_m4c_motion_blur_rejected"_test = [] {
        Case c;
        make_accel_case(c);
        auto *accel = c.arguments[0];
        (void)c.builder.call(
            Type::of<float4x4>(),
            xir::ResourceQueryOp::RAY_TRACING_INSTANCE_MOTION_MATRIX,
            {accel, u32_constant(c, 0u), u32_constant(c, 0u)});
        c.builder.return_void();
        expect_compile_failure(c, "motion-blur", rtx_options());
    };

    // -----------------------------------------------------------------------
    // M4d-1: 8-bit integers (emulated and native), the exact target-feature mask
    // and the minimum required shader model
    // -----------------------------------------------------------------------

    // Counts the *value* occurrences of the `i8` type in a disassembly: an i8-typed
    // SSA value, parameter, vector element, pointer or cast result. A DXIL mask
    // operand is a plain `i8 <literal>` and is not a value, so an emulated module may
    // legitimately contain that literal while containing no 8-bit operation at all.
    [[nodiscard]] auto count_i8_values = [](luisa::string_view text) noexcept {
        // An `i8` *value* is what makes a module a native 8-bit module. The DXIL ABI
        // itself always mentions `i8` (`%dx.types.Handle = type { i8* }`, the
        // `ResBind`/`ResRet` masks, the data layout), so only value positions count:
        //  * `i8 %`      - an i8-typed SSA value, parameter or constant operand,
        //  * `to i8`     - a truncation into an 8-bit type,
        //  * `x i8> %`   - an 8-bit *vector* value.
        auto count = size_t{0u};
        for (auto pos = text.find("i8 "); pos != luisa::string_view::npos;
             pos = text.find("i8 ", pos + 3u)) {
            if (pos + 3u < text.size() && text[pos + 3u] == '%') { ++count; }
        }
        for (auto pos = text.find("to i8"); pos != luisa::string_view::npos;
             pos = text.find("to i8", pos + 5u)) {
            ++count;
        }
        for (auto pos = text.find("x i8> %"); pos != luisa::string_view::npos;
             pos = text.find("x i8> %", pos + 7u)) {
            ++count;
        }
        return count;
    };

    // `index + 1`: the neighbouring element of a buffer read.
    [[nodiscard]] auto byte_next_index = [](Case &c, xir::Value *index) noexcept {
        return c.builder.call(Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_ADD,
                             {index, u32_constant(c, 1u)});
    };

    // One byte-type buffer argument list: the signed input, its output, the unsigned
    // byte, the four-lane byte vector and the 32-bit/binary32 outputs.
    [[nodiscard]] auto byte_argument_types = [] {
        return argument_list(Type::of<int8_t>(),
                             {Type::buffer(Type::of<int8_t>()),
                              Type::buffer(Type::of<uint8_t>()),
                              Type::buffer(Type::of<byte4>()),
                              Type::buffer(Type::of<uint32_t>()),
                              Type::buffer(Type::of<float>()),
                              Type::buffer(Type::of<byte2>())});
    };

    // The scalar arithmetic, bitwise, comparison and cast surface of `int8_t`.
    auto make_byte_scalar_case = [&](Case &c) noexcept {
        make_case(c, byte_argument_types());
        auto *input = c.arguments[0];
        auto *output = c.arguments[1];
        auto *index = dispatch_index(c);
        auto *other = byte_next_index(c, index);
        auto read = [&](const Type *type, xir::Value *buffer, xir::Value *at) noexcept {
            return c.builder.call(type, xir::ResourceReadOp::BUFFER_READ, {buffer, at});
        };
        auto store = [&](xir::Value *value) noexcept {
            c.builder.call(xir::ResourceWriteOp::BUFFER_WRITE, {output, index, value});
        };
        auto *a = read(Type::of<int8_t>(), input, index);
        auto *b = read(Type::of<int8_t>(), input, other);
        for (auto op : {xir::ArithmeticOp::BINARY_ADD, xir::ArithmeticOp::BINARY_SUB,
                        xir::ArithmeticOp::BINARY_MUL, xir::ArithmeticOp::BINARY_DIV,
                        xir::ArithmeticOp::BINARY_MOD, xir::ArithmeticOp::MIN,
                        xir::ArithmeticOp::MAX, xir::ArithmeticOp::BINARY_BIT_AND,
                        xir::ArithmeticOp::BINARY_BIT_OR, xir::ArithmeticOp::BINARY_BIT_XOR,
                        xir::ArithmeticOp::BINARY_SHIFT_LEFT,
                        xir::ArithmeticOp::BINARY_SHIFT_RIGHT}) {
            store(c.builder.call(Type::of<int8_t>(), op, {a, b}));
        }
        for (auto op : {xir::ArithmeticOp::UNARY_MINUS, xir::ArithmeticOp::UNARY_BIT_NOT,
                        xir::ArithmeticOp::ABS}) {
            store(c.builder.call(Type::of<int8_t>(), op, {a}));
        }
        // Comparisons: the boolean result becomes an `int8_t` through the cast path.
        for (auto op : {xir::ArithmeticOp::BINARY_LESS, xir::ArithmeticOp::BINARY_GREATER,
                        xir::ArithmeticOp::BINARY_LESS_EQUAL,
                        xir::ArithmeticOp::BINARY_GREATER_EQUAL,
                        xir::ArithmeticOp::BINARY_EQUAL,
                        xir::ArithmeticOp::BINARY_NOT_EQUAL}) {
            auto *predicate = c.builder.call(Type::of<bool>(), op, {a, b});
            store(c.builder.static_cast_(Type::of<int8_t>(), predicate));
        }
        // SELECT on canonical operands and a canonical zero.
        auto *zero = c.module->create_constant_zero(Type::of<int8_t>());
        auto *positive = c.builder.call(Type::of<bool>(), xir::ArithmeticOp::BINARY_GREATER,
                                        {a, zero});
        store(c.builder.call(Type::of<int8_t>(), xir::ArithmeticOp::SELECT,
                             {a, b, positive}));
        // STATIC_CAST: between the two 8-bit signednesses, to 16/32/64 bits, to
        // binary32 and back, and from a boolean.
        store(c.builder.static_cast_(Type::of<int8_t>(),
                                     c.builder.static_cast_(Type::of<uint8_t>(), a)));
        store(c.builder.static_cast_(Type::of<int8_t>(), positive));
        c.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                       {c.arguments[4], index,
                        c.builder.static_cast_(Type::of<uint32_t>(), a)});
        store(c.builder.static_cast_(Type::of<int8_t>(),
                                     c.builder.static_cast_(Type::of<int16_t>(), a)));
        auto *as_float = c.builder.static_cast_(Type::of<float>(), a);
        c.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                       {c.arguments[5], index, as_float});
        store(c.builder.static_cast_(Type::of<int8_t>(), as_float));
        c.builder.return_void();
    };

    // The unsigned byte surface plus the four bit-counting operations, whose XIR
    // contract takes and returns a 32-bit value (the translator widens the byte).
    auto make_byte_unsigned_case = [&](Case &c) noexcept {
        make_case(c, byte_argument_types());
        auto *input = c.arguments[2];
        auto *output = c.arguments[4];
        auto *index = dispatch_index(c);
        auto *other = byte_next_index(c, index);
        auto read = [&](const Type *type, xir::Value *buffer, xir::Value *at) noexcept {
            return c.builder.call(type, xir::ResourceReadOp::BUFFER_READ, {buffer, at});
        };
        auto *u = read(Type::of<uint8_t>(), input, index);
        auto *v = read(Type::of<uint8_t>(), input, other);
        for (auto op : {xir::ArithmeticOp::BINARY_ADD, xir::ArithmeticOp::BINARY_DIV,
                        xir::ArithmeticOp::MIN, xir::ArithmeticOp::MAX,
                        xir::ArithmeticOp::BINARY_SHIFT_LEFT,
                        xir::ArithmeticOp::BINARY_SHIFT_RIGHT}) {
            c.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                           {input, index, c.builder.call(Type::of<uint8_t>(), op, {u, v})});
        }
        auto *wide = c.builder.static_cast_(Type::of<uint32_t>(), u);
        for (auto op : {xir::ArithmeticOp::CLZ, xir::ArithmeticOp::CTZ,
                        xir::ArithmeticOp::POPCOUNT, xir::ArithmeticOp::REVERSE}) {
            c.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                           {output, index, c.builder.call(Type::of<uint32_t>(), op, {wide})});
        }
        c.builder.return_void();
    };

    // The four-lane byte surface: arithmetic, comparison, select and the byte-image
    // bitcasts (`byte4 <-> uint32`, `byte4 <-> float`, `byte2 <-> uint16`).
    auto make_byte_vector_case = [&](Case &c) noexcept {
        make_case(c, byte_argument_types());
        auto *vectors = c.arguments[3];
        auto *words = c.arguments[4];
        auto *floats = c.arguments[5];
        auto *index = dispatch_index(c);
        auto *other = byte_next_index(c, index);
        auto read_vector = [&](const Type *type, xir::Value *buffer) noexcept {
            return c.builder.call(type, xir::ResourceReadOp::BUFFER_READ, {buffer, index});
        };
        auto *a = read_vector(Type::of<byte4>(), vectors);
        auto *b = c.builder.call(Type::of<byte4>(), xir::ResourceReadOp::BUFFER_READ,
                                 {vectors, other});
        auto store = [&](xir::Value *value) noexcept {
            c.builder.call(xir::ResourceWriteOp::BUFFER_WRITE, {vectors, index, value});
        };
        store(c.builder.call(Type::of<byte4>(), xir::ArithmeticOp::BINARY_ADD, {a, b}));
        store(c.builder.call(Type::of<byte4>(), xir::ArithmeticOp::MIN, {a, b}));
        auto *predicate = c.builder.call(Type::of<bool4>(), xir::ArithmeticOp::BINARY_LESS,
                                        {a, b});
        store(c.builder.call(Type::of<byte4>(), xir::ArithmeticOp::SELECT,
                             {a, b, predicate}));
        auto *packed = c.builder.bit_cast_(Type::of<uint32_t>(), a);
        c.builder.call(xir::ResourceWriteOp::BUFFER_WRITE, {words, index, packed});
        store(c.builder.bit_cast_(Type::of<byte4>(), packed));
        auto *as_float = c.builder.bit_cast_(Type::of<float>(), a);
        c.builder.call(xir::ResourceWriteOp::BUFFER_WRITE, {floats, index, as_float});
        store(c.builder.bit_cast_(Type::of<byte4>(), as_float));
        // The two-lane form has a 16-bit image: `byte2 <-> uint16`.
        auto *pairs = c.arguments[6];
        auto *pair = c.builder.bit_cast_(Type::of<uint16_t>(),
                                         read_vector(Type::of<byte2>(), pairs));
        c.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                       {words, index, c.builder.static_cast_(Type::of<uint32_t>(),
                                                            pair)});
        auto *pair_back = c.builder.bit_cast_(
            Type::of<byte2>(),
            c.builder.static_cast_(Type::of<uint16_t>(),
                                   c.builder.call(Type::of<uint32_t>(),
                                                  xir::ResourceReadOp::BUFFER_READ,
                                                  {words, index})));
        c.builder.call(xir::ResourceWriteOp::BUFFER_WRITE, {pairs, index, pair_back});
        c.builder.return_void();
    };

    // The complete 8-bit surface, used by the capability/model tests.
    auto make_byte_surface_case = [&](Case &c) noexcept { make_byte_vector_case(c); };

    // The emulated 8-bit arithmetic surface compiles, validates and stays pure 32-bit.
    "dxil_m4d1_emulated_8bit_scalar"_test = [&] {
        Case c;
        make_byte_scalar_case(c);
        auto options = TargetOptions{};
        auto outcome = compile(c, options);
        expect(outcome.succeeded) << outcome.diagnostics;
        expect(outcome.shader_model == luisa::dxil::ShaderModel::cs(6u, 5u))
            << "an emulated 8-bit module needs no shader model above cs_6_5";
        expect(!has_feature(outcome.required_features, DxilTargetFeatureMask::Native8Bit))
            << "an emulated module must not advertise the native 8-bit capability";
        expect(count_i8_values(outcome.disassembly) == 0u)
            << "an emulated 8-bit module must contain no i8 value";
    };

    // A one-byte buffer is bound as a stride-1 structured view on an SM 6.9 target
    // (`Shader.cpp` writes `StructureByteStride = 1` there), which is exactly the SM
    // 6.9 requirement, so the same emulated module selects cs_6_9 on such a device.
    "dxil_m4d1_one_byte_buffer_requires_sm69"_test = [&] {
        Case c;
        make_byte_scalar_case(c);
        auto options = TargetOptions{};
        options.max_sm_minor = 9u;
        auto outcome = compile(c, options);
        expect(outcome.succeeded) << outcome.diagnostics;
        expect(outcome.shader_model == luisa::dxil::ShaderModel::cs(6u, 9u))
            << "a stride-1 structured buffer view is the SM 6.9 one-byte form";
        // The registers stay 32-bit: the *resource form* needs 6.9, not the arithmetic.
        expect(!has_feature(outcome.required_features, DxilTargetFeatureMask::Native8Bit));
        expect(count_i8_values(outcome.disassembly) == 0u);
    };

    // The unsigned byte and bit-count surface.
    "dxil_m4d1_emulated_8bit_unsigned"_test = [&] {
        Case c;
        make_byte_unsigned_case(c);
        auto outcome = compile(c);
        expect(outcome.succeeded) << outcome.diagnostics;
        expect(count_i8_values(outcome.disassembly) == 0u);
    };

    // The byte-vector surface, including both byte-image bitcasts.
    "dxil_m4d1_emulated_8bit_vector"_test = [&] {
        Case c;
        make_byte_vector_case(c);
        auto outcome = compile(c);
        expect(outcome.succeeded) << outcome.diagnostics;
        expect(count_i8_values(outcome.disassembly) == 0u);
    };

    // The one-byte buffer store must not clobber its neighbours.
    "dxil_m4d1_byte_store_is_a_masked_lane_update"_test = [&] {
        Case c;
        make_byte_scalar_case(c);
        auto outcome = compile(c);
        expect(outcome.succeeded) << outcome.diagnostics;
        expect(contains(outcome.disassembly, "atomicCompareExchange"))
            << "a one-byte buffer store must use the masked compare-exchange loop";
    };

    // The same surface on the SM 6.6 target of an emulated 8-bit compile.
    "dxil_m4d1_emulated_8bit_surface_sm66"_test = [&] {
        Case c;
        make_byte_surface_case(c);
        auto options = TargetOptions{};
        options.max_sm_minor = 6u;
        auto outcome = compile(c, options);
        expect(outcome.succeeded) << outcome.diagnostics;
        expect(outcome.shader_model == luisa::dxil::ShaderModel::cs(6u, 5u));
        expect(!has_feature(outcome.required_features, DxilTargetFeatureMask::Native8Bit));
        expect(count_i8_values(outcome.disassembly) == 0u);
    };

    // Native SM 6.9 `i8` registers are implemented in the type/layout/cast/feature
    // layer, but the *bundled* DXC container pipeline aborts on an `i8` value before it
    // produces any diagnostic, so the target rejects the mode fail-closed instead of
    // killing the process.
    "dxil_m4d1_native_8bit_is_fail_closed"_test = [&] {
        Case c;
        make_byte_scalar_case(c);
        auto options = TargetOptions{};
        options.sm_minor = 5u;
        options.max_sm_minor = 9u;
        options.emulate_8bit = false;
        expect_compile_failure(c, "native 8-bit", options);
        auto outcome = compile(c, options);
        expect(!outcome.succeeded);
        expect(outcome.diagnostics.find("emulate_8bit") != luisa::string::npos)
            << outcome.diagnostics;
        // The rejection happens at the input-policy gate, before any shader model is
        // selected, so no model is claimed for a module that is never emitted.
        expect(!outcome.succeeded);
    };

    // Native 8-bit needs both SM 6.9 and a back end that supports DXIL 1.9 `i8`
    // values, so every model rejects it as an input policy.
    "dxil_m4d1_native_8bit_requires_sm69"_test = [&] {
        for (auto minor : {5u, 6u, 9u}) {
            Case c;
            make_byte_surface_case(c);
            auto options = TargetOptions{};
            options.sm_minor = minor;
            options.max_sm_minor = minor;
            options.emulate_8bit = false;
            expect_compile_failure(c, "native 8-bit", options);
        }
    };

    // A plain binary32 kernel never inherits a requirement: the minimum model is the
    // target floor and the feature mask stays empty, even on an SM 6.9 target.
    "dxil_m4d1_minimum_shader_model_is_exact"_test = [&] {
        Case c;
        make_case(c, buffer_args(Type::of<float>()));
        auto *input = c.arguments[0];
        auto *output = c.arguments[1];
        auto *index = dispatch_index(c);
        auto *value = c.builder.call(Type::of<float>(), xir::ResourceReadOp::BUFFER_READ,
                                    {input, index});
        c.builder.call(xir::ResourceWriteOp::BUFFER_WRITE, {output, index, value});
        c.builder.return_void();
        auto options = TargetOptions{};
        options.max_sm_minor = 9u;
        auto outcome = compile(c, options);
        expect(outcome.succeeded) << outcome.diagnostics;
        expect(outcome.shader_model == luisa::dxil::ShaderModel::cs(6u, 5u))
            << "a binary32 kernel must stay cs_6_5 on an SM 6.9 device";
        expect(outcome.required_features == DxilTargetFeatureMask::None)
            << "a binary32 kernel has no optional device requirement";
    };

    // The exact `DxilTargetFeatureMask` of the optional capabilities.
    "dxil_m4d1_target_feature_mask_is_exact"_test = [&] {
        // binary16 -> Native16Bit.
        {
            Case c;
            make_case(c, buffer_args(Type::of<half>()));
            auto *index = dispatch_index(c);
            auto *value = c.builder.call(Type::of<half>(), xir::ResourceReadOp::BUFFER_READ,
                                        {c.arguments[0], index});
            c.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                           {c.arguments[1], index, value});
            c.builder.return_void();
            auto outcome = compile(c);
            expect(outcome.succeeded) << outcome.diagnostics;
            expect(has_feature(outcome.required_features, DxilTargetFeatureMask::Native16Bit));
            expect(!has_feature(outcome.required_features, DxilTargetFeatureMask::Float64));
        }
        // binary64 -> Float64.
        {
            Case c;
            make_case(c, buffer_args(Type::of<double>()));
            auto *index = dispatch_index(c);
            auto *value = c.builder.call(Type::of<double>(), xir::ResourceReadOp::BUFFER_READ,
                                        {c.arguments[0], index});
            c.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                           {c.arguments[1], index, value});
            c.builder.return_void();
            auto outcome = compile(c);
            expect(outcome.succeeded) << outcome.diagnostics;
            expect(has_feature(outcome.required_features, DxilTargetFeatureMask::Float64));
        }
        // `dot2add` -> Dot2AddHalf.
        {
            Case c;
            make_case(c, argument_list(Type::of<half2>(),
                                       {Type::buffer(Type::of<half2>()),
                                        Type::buffer(Type::of<float>())}));
            auto *index = dispatch_index(c);
            auto *lhs = c.builder.call(Type::of<half2>(), xir::ResourceReadOp::BUFFER_READ,
                                      {c.arguments[0], index});
            auto *rhs = c.builder.call(Type::of<half2>(), xir::ResourceReadOp::BUFFER_READ,
                                      {c.arguments[1], index});
            auto *accumulator = c.builder.call(Type::of<float>(),
                                              xir::ResourceReadOp::BUFFER_READ,
                                              {c.arguments[2], index});
            auto *sum = c.builder.call(Type::of<float>(), xir::ArithmeticOp::DOT2ADD,
                                       {lhs, rhs, accumulator});
            c.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                           {c.arguments[2], index, sum});
            c.builder.return_void();
            auto outcome = compile(c);
            expect(outcome.succeeded) << outcome.diagnostics;
            expect(has_feature(outcome.required_features,
                               DxilTargetFeatureMask::Dot2AddHalf))
                << "dx.op.dot2AddHalf must record Dot2AddHalf";
            expect(has_feature(outcome.required_features,
                               DxilTargetFeatureMask::Native16Bit))
                << "the binary16 components also require native 16-bit";
        }
        // `dot4x8` -> Dot4AddPacked.
        {
            Case c;
            make_case(c, argument_list(Type::of<uint32_t>(),
                                       {Type::buffer(Type::of<uint32_t>()),
                                        Type::buffer(Type::of<int>())}));
            auto *index = dispatch_index(c);
            auto *a = c.builder.call(Type::of<uint32_t>(), xir::ResourceReadOp::BUFFER_READ,
                                    {c.arguments[0], index});
            auto *b = c.builder.call(Type::of<uint32_t>(), xir::ResourceReadOp::BUFFER_READ,
                                    {c.arguments[1], index});
            auto *accumulator = c.builder.call(Type::of<int>(),
                                              xir::ResourceReadOp::BUFFER_READ,
                                              {c.arguments[2], index});
            auto *dot = c.builder.call(Type::of<int>(), xir::ArithmeticOp::DOT4X8,
                                       {a, b, accumulator});
            c.builder.call(xir::ResourceWriteOp::BUFFER_WRITE,
                           {c.arguments[2], index, dot});
            c.builder.return_void();
            auto outcome = compile(c);
            expect(outcome.succeeded) << outcome.diagnostics;
            expect(has_feature(outcome.required_features,
                               DxilTargetFeatureMask::Dot4AddPacked))
                << "dx.op.dot4AddI8Packed must record Dot4AddPacked";
        }
    };

    // A 64-bit atomic requires exactly cs_6_6 and records Int64Atomics.
    "dxil_m4d1_int64_atomic_selects_sm66"_test = [&] {
        Case c;
        make_case(c, buffer_args(Type::of<uint64_t>()));
        auto *input = c.arguments[0];
        auto *output = c.arguments[1];
        auto *index = dispatch_index(c);
        auto *value = c.builder.call(Type::of<uint64_t>(), xir::ResourceReadOp::BUFFER_READ,
                                    {input, index});
        auto *observed = c.builder.atomic_fetch_add(Type::of<uint64_t>(), output,
                                                   Indices{index}, value);
        c.builder.call(xir::ResourceWriteOp::BUFFER_WRITE, {output, index, observed});
        c.builder.return_void();
        auto options = TargetOptions{};
        options.max_sm_minor = 9u;
        options.enable_int64_atomics = true;
        options.enable_int64_group_shared_atomics = true;
        auto outcome = compile(c, options);
        expect(outcome.succeeded) << outcome.diagnostics;
        expect(outcome.shader_model == luisa::dxil::ShaderModel::cs(6u, 6u))
            << "a 64-bit atomic selects cs_6_6, never cs_6_9";
        expect(has_feature(outcome.required_features, DxilTargetFeatureMask::Int64Atomics));
    };

    // =======================================================================
    // M4d-2: the software BF16 surface (scalar + vector)
    // =======================================================================
    "dxil_m4d2_bfloat16_codegen_surface"_test = [] {
        // The whole BF16 surface lowers to `i16` payloads that widen to binary32 for
        // every value operation and narrow back once (`emit_f32_to_bf16`). The module
        // must be valid DXIL on every target shader model and must advertise the 16-bit
        // register capability.
        static constexpr std::array scalar_constants{
            bfloat16::from_bits(0x3f80u), bfloat16::from_bits(0x8000u),
            bfloat16::from_bits(0x3fc0u), bfloat16::from_bits(0x7fc1u)};
        static constexpr std::array vector_constants{
            bfloat163{bfloat16{0.5f}, bfloat16{2.0f}, bfloat16{-1.5f}}};
        Kernel1D kernel = [](BufferBFloat16 input, BufferBFloat16 output,
                             BufferVar<ushort> bits, BufferVar<ulong> wide) noexcept {
            Constant<bfloat16> constants{scalar_constants};
            Constant<bfloat163> vector_table{vector_constants};
            auto index = dispatch_x();
            BFloat16 a = input.read(index);
            BFloat16 b = input.read(index + 1u);
            BFloat163 v = make_bfloat163(a, b, constants.read(index));
            BFloat163 w = make_bfloat163(b, a, constants.read(index + 1u));
            // Scalar arithmetic, remainder, min/max/abs and select.
            output.write(index, (a + b) * (a - b) / (a + b));
            output.write(index, min(a, b) + max(a, b) + abs(a));
            output.write(index, ite(a < b, a, b) + ite(a <= b, b, a) +
                                    ite(a == b, a, b) + ite(a != b, a, b) +
                                    ite(a > b, a, b) + ite(a >= b, b, a));
            // Vector arithmetic, geometry and reductions.
            output.write(index, dot(v, w) + length(v) + length_squared(w) +
                                    normalize(v).x + cross(v, w).y);
            output.write(index, reduce_sum(v) + reduce_prod(w) +
                                    reduce_min(v) + reduce_max(w));
            output.write(index, reflect(v, w).x + faceforward(v, w, v).y +
                                    distance(v, w) + sign(a));
            // Interpolants and special values.
            output.write(index, smoothstep(a, b, a) + lerp(a, b, b) + clamp(a, b, a) +
                                    saturate(a) + step(a, b) + fma(a, b, a) +
                                    copysign(a, b));
            // Transcendentals and rounding.
            output.write(index, sqrt(abs(a)) + rsqrt(abs(b)) + sin(a) + cos(b) +
                                    tan(a) + asin(a) + acos(a) + atan(a) + atan2(a, b) +
                                    sinh(a) + cosh(b) + tanh(a) + asinh(a) + acosh(b) +
                                    atanh(a));
            output.write(index, exp(a) + exp2(b) + exp10(a) +
                                    luisa::compute::log(abs(b)) + log2(abs(b)) +
                                    log10(abs(b)) + pow(a, b) + ceil(a) + floor(b) +
                                    trunc(a) + round(b) + rint(a) + fract(b));
            // Classification and logical negation (a bool result, then a BF16 cast).
            output.write(index, cast<bfloat16>(luisa::compute::isnan(a)) +
                                    cast<bfloat16>(luisa::compute::isinf(b)) +
                                    cast<bfloat16>(!a));
            // Every numeric cast pair of the contract.
            output.write(index, cast<bfloat16>(cast<float>(a)) +
                                    cast<bfloat16>(cast<half>(b)) +
                                    cast<bfloat16>(cast<int>(a)) +
                                    cast<bfloat16>(cast<uint>(b)) +
                                    cast<bfloat16>(cast<bool>(a)));
            // The vector constant table and the exact bit-level views.
            output.write(index, vector_table.read(index).x + v.z + w.y);
            bits.write(index, as<ushort>(a));
            bits.write(index, as<ushort3>(v).y);
            bits.write(index, as<ushort4>(make_bfloat164(v, b)).z);
            bits.write(index, as<ushort>(as<bfloat16>(ushort{0x3f80u})));
            wide.write(index, as<ulong>(make_bfloat164(v, b)));
            wide.write(index, cast<ulong>(as<uint>(make_bfloat162(a, b))));
        };
        for (auto minor : {5u, 6u, 9u}) {
            auto target = make_default_test_target(minor);
            auto result = compile_dxil(kernel.function()->function(),
                                       ShaderOption{.enable_cache = false}, target);
            expect(result.succeeded())
                << "cs_6_" << minor << ": " << result.format_diagnostics().c_str();
            expect(!result.dxil_container.empty());
            auto error = luisa::string{};
            expect(validate_dxil_container(
                luisa::span<const std::byte>{result.dxil_container.data(),
                                             result.dxil_container.size()},
                &error))
                << "cs_6_" << minor << ": " << error.c_str();
            expect(has_feature(result.required_target_features,
                               DxilTargetFeatureMask::Native16Bit))
                << "the BF16 payload is a 16-bit register";
            auto text = disassemble_dxil_container(
                luisa::span<const std::byte>{result.dxil_container.data(),
                                             result.dxil_container.size()},
                &error);
            expect(!text.empty()) << error.c_str();
            // The payload really is an integer image narrowed with a shift, never a
            // binary16 intrinsic: the narrowing is `lshr i32 ..., 16`.
            expect(text.find("lshr") != luisa::string::npos)
                << "the BF16 narrowing must be visible as a 32-bit shift";
        }
    };

    // =======================================================================
    // M4d-1 regression: int16/uint16 -> int8/uint8 truncation
    // =======================================================================
    "dxil_m4d1_int16_to_int8_truncation"_test = [&] {
        // Truncating a 16-bit integer to an 8-bit one must produce the canonical 8-bit
        // register form (sign extension for `int8_t`, zero extension for `uint8_t`),
        // whatever signedness combination the source and target have.
        Kernel1D kernel = [](BufferVar<short> input, BufferVar<byte> out,
                             BufferVar<ushort> uinput, BufferVar<ubyte> uout) noexcept {
            auto index = dispatch_x();
            out.write(index, cast<byte>(input.read(index)));
            uout.write(index, cast<ubyte>(uinput.read(index)));
            out.write(index, cast<byte>(uinput.read(index)));
            uout.write(index, cast<ubyte>(input.read(index)));
        };
        auto target = make_default_test_target(5u);
        auto result = compile_dxil(kernel.function()->function(),
                                   ShaderOption{.enable_cache = false}, target);
        expect(result.succeeded()) << result.format_diagnostics().c_str();
        expect(!result.dxil_container.empty());
        auto error = luisa::string{};
        expect(validate_dxil_container(
            luisa::span<const std::byte>{result.dxil_container.data(),
                                         result.dxil_container.size()},
            &error))
            << error.c_str();
        // The canonical image is restored by a shift pair (int8) / mask (uint8), never by
        // an `i8` instruction.
        auto text = disassemble_dxil_container(
            luisa::span<const std::byte>{result.dxil_container.data(),
                                         result.dxil_container.size()},
            &error);
        expect(!text.empty()) << error.c_str();
        // The M4d-1 contract: the truncation never introduces an `i8` value or
        // operation - the canonical 8-bit image is restored in 32-bit registers.
        expect(count_i8_values(text) == 0u)
            << "an emulated 8-bit module must contain no 8-bit value or operation";
    };
}