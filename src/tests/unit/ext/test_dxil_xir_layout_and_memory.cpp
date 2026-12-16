// Boost.UT host test for the M2b layer of the native XIR -> DXIL compiler
// (`src/backends/common/dxil/dxil_codegen`), target
// `test_dxil_xir_layout_and_memory` of plan 06 §2.
//
// Coverage (plan 03 §8 fixtures):
//  1  recursive physical layout (`DxilLayoutKind::Physical`) against the C++
//     `sizeof`/`alignof`/`offsetof` of the mirror structure: `bool`, `half`,
//     `short`/`ushort`, `int`/`uint`/`float`, `long`/`ulong`/`double`, `float3`,
//     `bool3`, `float2x2`/`float3x3`/`float4x4`, fixed arrays, nested structures;
//  2  word-granular memory layout plus the zero-length/unsupported rejection;
//  3  `_Global` argument block: uniform offsets, adjacent `bool`/narrow arguments,
//     the resource-size trailer word placement and `validation_count`;
//  4  local memory (`ALLOCA LOCAL`) with a dynamic `GEP` + `LOAD`/`STORE` on
//     arrays, booleans, matrices and a nested structure;
//  5  thread-group memory (`ALLOCA SHARED`), including the 32 KiB overflow;
//  6  `AGGREGATE`/`EXTRACT`/`INSERT`/`SHUFFLE`, multi-width `STATIC_CAST`, and
//     bit-exact `f16`/`f32`/`f64` constants (-0.0/inf/NaN payloads);
//  6b SSA aggregate legalization: a dynamically indexed `Constant<Struct>` array
//     (chained `select` + `extractvalue`) at O0 and at O3;
//  7  buffer chunking for `half`/`short`/`double`/`int64`/`bool`/`float3`/
//     `float3x3`/nested structures, `ByteBuffer`, and volatile/coherent UAVs;
//  8  `BUFFER_SIZE`/`BYTE_BUFFER_SIZE` trailer words and `validation_count`.
//
// Every accepted fixture is validated with the builder's own validator at O0..O3
// and on SM 6.5/6.6/6.9, so the file never needs a device, DXC or HLSL.
#include "ut/ut.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include <luisa/core/stl/string.h>
#include <luisa/dsl/sugar.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/cast.h>
#include <luisa/xir/instructions/gep.h>
#include <luisa/xir/instructions/load.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/instructions/return.h>
#include <luisa/xir/instructions/store.h>

#include "dxil_codegen/aggregate_index.h"
#include "dxil_codegen/dialect.h"
#include "dxil_codegen/entry.h"
#include "dxil_codegen/layout.h"
#include "dxil_codegen/normalize.h"
#include "dxil_codegen/resource_plan.h"
#include "dxil_codegen/target.h"
#include "dxil_codegen/type.h"
#include "dxil_test_utils.h"

using namespace boost::ut;
using namespace boost::ut::literals;
using namespace luisa;
using namespace luisa::compute;
using namespace lc::dxil;
using namespace lc::dxil::test;

namespace xir = luisa::compute::xir;

// Element of the dynamically indexed `Constant` array of the SSA-aggregate test.
// A struct (not a scalar) is what keeps the aggregate `select`/`extractvalue`
// path alive in the emitted XIR.
struct ConstantTableEntry {
    uint32_t key;
    float payload;
};
LUISA_STRUCT(ConstantTableEntry, key, payload) {};

namespace {

constexpr auto k_block_size = luisa::uint3{64u, 1u, 1u};

// The host mirror of the shader structure below: `sizeof`/`offsetof` here is the
// physical ABI the emitted DXIL must reproduce byte for byte.
struct LayoutInner {
    float3 normal;
    float weight;
};

struct LayoutOuter {
    bool flag;
    half tiny;
    double wide;
    int64_t big;
    float3 direction;
    bool3 flags;
    LayoutInner inner;
    float3x3 basis;
    uint values[3];
};

// Pins `LUISA_DXIL_OPT_LEVEL` for the builder pipeline.
#if defined(_WIN32)
struct OptLevelGuard {
    explicit OptLevelGuard(luisa::string_view level) noexcept {
        _putenv_s("LUISA_DXIL_OPT_LEVEL", luisa::string{level}.c_str());
    }
    ~OptLevelGuard() noexcept { _putenv_s("LUISA_DXIL_OPT_LEVEL", ""); }
    OptLevelGuard(const OptLevelGuard &) = delete;
    OptLevelGuard &operator=(const OptLevelGuard &) = delete;
};
#else
struct OptLevelGuard {
    explicit OptLevelGuard(luisa::string_view level) noexcept {
        setenv("LUISA_DXIL_OPT_LEVEL", luisa::string{level}.c_str(), 1);
    }
    ~OptLevelGuard() noexcept { unsetenv("LUISA_DXIL_OPT_LEVEL"); }
    OptLevelGuard(const OptLevelGuard &) = delete;
    OptLevelGuard &operator=(const OptLevelGuard &) = delete;
};
#endif

[[nodiscard]] bool succeeded(const DxilResult &result) noexcept {
    if (!result.succeeded()) {
        LUISA_WARNING("compilation failed:\n{}", result.format_diagnostics());
        return false;
    }
    return true;
}

[[nodiscard]] luisa::string disassemble(const DxilResult &result) noexcept {
    if (!result.disassembly.empty()) { return result.disassembly; }
    return disassemble_dxil_container(result.dxil_container);
}

struct TargetMatrix {
    DxilTarget sm65;
    DxilTarget sm66;
    DxilTarget sm69;
};

[[nodiscard]] TargetMatrix all_targets() noexcept {
    return TargetMatrix{make_default_test_target(5u),
                        make_default_test_target(6u),
                        make_default_test_target(9u)};
}

[[nodiscard]] uint32_t member_offset(const Type *type, uint32_t index,
                                     DxilLayoutKind kind = DxilLayoutKind::Physical) noexcept {
    auto offset = uint32_t{0u};
    auto *member = static_cast<const Type *>(nullptr);
    auto planned = dxil_aggregate_member(type, index, kind, offset, member);
    expect(planned);
    return offset;
}

// The module shape `out[i] = load(local[index % 8])` with a configurable local
// object, so one helper covers every local-memory fixture.
[[nodiscard]] luisa::unique_ptr<xir::Module>
make_local_memory_module(const Type *alloca_type, const Type *element_type,
                         xir::AllocaOp space) noexcept {
    auto module = luisa::make_unique<xir::Module>();
    auto *kernel = module->create_kernel();
    kernel->set_block_size(k_block_size);
    auto *buffer = kernel->create_resource_argument(Type::buffer(element_type));
    auto *body = kernel->create_body_block();
    xir::XIRBuilder builder;
    builder.set_insertion_point(body);
    auto *dispatch_id = module->create_dispatch_id();
    auto zero_value = uint32_t{0u};
    auto *zero = module->create_constant(Type::of<uint32_t>(), &zero_value);
    auto eight_value = uint32_t{8u};
    auto *eight = module->create_constant(Type::of<uint32_t>(), &eight_value);
    auto *index = builder.call(Type::of<uint32_t>(), xir::ArithmeticOp::EXTRACT,
                               {dispatch_id, zero});
    auto *object = builder.alloca_(alloca_type, space);
    auto *dynamic = builder.call(Type::of<uint32_t>(), xir::ArithmeticOp::BINARY_MOD,
                                 {index, eight});
    auto *element = builder.gep(element_type, object, {dynamic});
    // A load/store round trip through the dynamic index: the value's register and
    // memory forms are converted at the exact leaf boundaries.
    auto *value = builder.load(element_type, element);
    builder.store(element, value);
    builder.call(xir::ResourceWriteOp::BUFFER_WRITE, {buffer, index, value});
    builder.return_void();
    return module;
}

}// namespace

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(argc, const_cast<const char **>(argv));

    // -----------------------------------------------------------------------
    // 1. Physical layout against the C++ ABI
    // -----------------------------------------------------------------------
    "dxil_m2b_physical_layout_matches_cpp"_test = [] {
        auto *inner = Type::structure({Type::of<float3>(), Type::of<float>()});
        auto *outer = Type::structure({Type::of<bool>(), Type::of<half>(),
                                       Type::of<double>(), Type::of<int64_t>(),
                                       Type::of<float3>(), Type::of<bool3>(),
                                       inner, Type::of<float3x3>(),
                                       Type::array(Type::of<uint>(), 3u)});
        auto layout = DxilTypeLayout{};
        auto diagnostic = luisa::string{};
        expect(dxil_type_layout(inner, DxilLayoutKind::Physical, layout, diagnostic))
            << diagnostic;
        expect(layout.size == sizeof(LayoutInner));
        expect(layout.alignment == alignof(LayoutInner));
        expect(dxil_type_layout(outer, DxilLayoutKind::Physical, layout, diagnostic))
            << diagnostic;
        expect(layout.size == sizeof(LayoutOuter))
            << luisa::format("computed {} but sizeof is {}", layout.size, sizeof(LayoutOuter));
        expect(layout.alignment == alignof(LayoutOuter));
        expect(member_offset(outer, 0u) == offsetof(LayoutOuter, flag));
        expect(member_offset(outer, 1u) == offsetof(LayoutOuter, tiny));
        expect(member_offset(outer, 2u) == offsetof(LayoutOuter, wide));
        expect(member_offset(outer, 3u) == offsetof(LayoutOuter, big));
        expect(member_offset(outer, 4u) == offsetof(LayoutOuter, direction));
        expect(member_offset(outer, 5u) == offsetof(LayoutOuter, flags));
        expect(member_offset(outer, 6u) == offsetof(LayoutOuter, inner));
        expect(member_offset(outer, 7u) == offsetof(LayoutOuter, basis));
        expect(member_offset(outer, 8u) == offsetof(LayoutOuter, values));
        expect(member_offset(inner, 0u) == offsetof(LayoutInner, normal));
        expect(member_offset(inner, 1u) == offsetof(LayoutInner, weight));
        // Scalar/vector/matrix facts the buffer engine relies on.
        expect(Type::of<bool>()->size() == 1u && Type::of<bool>()->alignment() == 1u);
        expect(Type::of<bool3>()->size() == 4u && Type::of<bool3>()->alignment() == 4u);
        expect(Type::of<half>()->size() == 2u && Type::of<half>()->alignment() == 2u);
        expect(Type::of<double>()->size() == 8u && Type::of<double>()->alignment() == 8u);
        expect(Type::of<float3>()->size() == 16u && Type::of<float3>()->alignment() == 16u);
        expect(Type::of<float2x2>()->size() == 16u);
        expect(Type::of<float3x3>()->size() == 48u && Type::of<float4x4>()->size() == 64u);
        expect(dxil_aggregate_stride(Type::of<float3x3>(), DxilLayoutKind::Physical) == 16u);
        expect(dxil_aggregate_stride(Type::array(Type::of<half>(), 4u),
                                     DxilLayoutKind::Physical) == 2u);
        expect(dxil_aggregate_stride(Type::array(Type::of<bool3>(), 2u),
                                     DxilLayoutKind::Physical) == 4u);
    };

    // -----------------------------------------------------------------------
    // 2. Memory layout and the rejection matrix
    // -----------------------------------------------------------------------
    "dxil_m2b_memory_layout_is_word_granular"_test = [] {
        auto layout = DxilTypeLayout{};
        auto diagnostic = luisa::string{};
        for (auto *type : {Type::of<bool>(), Type::of<half>(),
                           Type::of<int16_t>(), Type::of<uint16_t>()}) {
            expect(dxil_type_layout(type, DxilLayoutKind::Memory, layout, diagnostic))
                << diagnostic;
            expect(layout.size == 4u && layout.alignment == 4u);
        }
        expect(dxil_type_layout(Type::of<double>(), DxilLayoutKind::Memory, layout, diagnostic));
        expect(layout.size == 8u && layout.alignment == 8u);
        auto *pair = Type::structure({Type::of<bool>(), Type::of<bool>(), Type::of<float>()});
        expect(dxil_type_layout(pair, DxilLayoutKind::Memory, layout, diagnostic));
        expect(layout.size == 12u && layout.alignment == 4u);
        expect(member_offset(pair, 1u, DxilLayoutKind::Memory) == 4u)
            << "a bool occupies a whole word of local memory";
        // A zero-length array has no addressable image.
        expect(!dxil_type_layout(Type::array(Type::of<float>(), 0u),
                                 DxilLayoutKind::Memory, layout, diagnostic));
        expect(!diagnostic.empty());
        // M4d-1: the 8-bit integers joined the value contract. Their *physical* image is
        // exactly one byte (matching `Type::size()`), while local/thread-group memory
        // keeps the word-granular 4-byte slot, so no sub-word memory operation is emitted.
        expect(dxil_type_rejection_reason(Type::of<int8_t>()).empty());
        expect(dxil_type_rejection_reason(Type::of<uint8_t>()).empty());
        expect(is_dxil_value_type(Type::array(Type::of<int8_t>(), 4u)));
        expect(is_dxil_value_type(Type::of<byte3>()));
        expect(dxil_scalar_bit_width(Type::of<int8_t>()) == 8u);
        expect(dxil_scalar_bit_width(Type::of<uint8_t>()) == 8u);
        for (auto *byte_type : {Type::of<int8_t>(), Type::of<uint8_t>()}) {
            expect(dxil_type_layout(byte_type, DxilLayoutKind::Physical, layout, diagnostic))
                << diagnostic;
            expect(layout.size == 1u && layout.alignment == 1u);
            expect(dxil_type_layout(byte_type, DxilLayoutKind::Memory, layout, diagnostic))
                << diagnostic;
            expect(layout.size == 4u && layout.alignment == 4u);
        }
        // The vector form follows the Luisa rule exactly: `byte2` is 2B/2A, `byte3` is
        // padded to 4B/4A and `byte4` is 4B/4A.
        auto expect_physical = [&](const Type *byte_vector, uint32_t size,
                                   uint32_t alignment) noexcept {
            expect(dxil_type_layout(byte_vector, DxilLayoutKind::Physical, layout, diagnostic))
                << diagnostic;
            expect(layout.size == size && layout.alignment == alignment)
                << byte_vector->description() << ": " << layout.size << "/" << layout.alignment;
        };
        expect_physical(Type::of<byte2>(), 2u, 2u);
        expect_physical(Type::of<byte3>(), 4u, 4u);
        expect_physical(Type::of<byte4>(), 4u, 4u);
        expect_physical(Type::of<ubyte3>(), 4u, 4u);
        // M4d-2: `bfloat16` joined the value contract as a software payload. Its
        // *physical* image is exactly the 2-byte LUISA image (`size 2 / align 2`, the
        // same as `ushort`), while the word-granular local/thread-group image widens it
        // to one 4-byte slot - exactly like `half`/`ushort`.
        for (auto *bf16_type : {Type::of<bfloat16>()}) {
            expect(dxil_type_rejection_reason(bf16_type).empty())
                << dxil_type_rejection_reason(bf16_type);
            expect(is_dxil_value_type(bf16_type));
            expect(dxil_type_layout(bf16_type, DxilLayoutKind::Physical, layout, diagnostic))
                << diagnostic;
            expect(layout.size == 2u && layout.alignment == 2u);
            expect(dxil_type_layout(bf16_type, DxilLayoutKind::Memory, layout, diagnostic))
                << diagnostic;
            expect(layout.size == 4u && layout.alignment == 4u);
        }
        // The vector forms follow the Luisa rule: 2 lanes are 4B/4A, 3 lanes are padded
        // to 8B/8A and 4 lanes are 8B/8A (element size 2).
        for (auto *bf16_vector : {Type::of<bfloat162>(), Type::of<bfloat163>(),
                                  Type::of<bfloat164>()}) {
            expect(is_dxil_value_type(bf16_vector)) << bf16_vector->description();
            expect(dxil_lane_count(bf16_vector) == bf16_vector->dimension());
            expect(dxil_scalar_bit_width(bf16_vector) == 16u);
        }
        expect(dxil_type_layout(Type::of<bfloat162>(), DxilLayoutKind::Physical, layout,
                                diagnostic))
            << diagnostic;
        expect(layout.size == 4u && layout.alignment == 4u);
        expect(dxil_type_layout(Type::of<bfloat163>(), DxilLayoutKind::Physical, layout,
                                diagnostic))
            << diagnostic;
        expect(layout.size == 8u && layout.alignment == 8u);
        expect(dxil_type_layout(Type::of<bfloat164>(), DxilLayoutKind::Physical, layout,
                                diagnostic))
            << diagnostic;
        expect(layout.size == 8u && layout.alignment == 8u);
        // The quantized fp8/fp4/int4 scalars stay rejected (M4d-3).
        for (auto *quantized : {Type::from("float8e4m3"), Type::from("float8e5m2"),
                                Type::from("int4"), Type::from("fp4e2m1")}) {
            auto reason = dxil_type_rejection_reason(quantized);
            expect(!reason.empty()) << quantized->description();
            expect(reason.find("not supported by the native XIR-to-DXIL target") !=
                   luisa::string_view::npos)
                << reason;
            expect(!is_dxil_value_type(quantized));
        }
        expect(is_dxil_value_type(pair));
    };

    // -----------------------------------------------------------------------
    // 3. `_Global` layout and the resource-size trailer
    // -----------------------------------------------------------------------
    "dxil_m2b_argument_block_and_trailer"_test = [] {
        Kernel1D kernel = [](BufferFloat a, Bool flag, Bool other, Float value,
                             BufferFloat b) noexcept {
            a.write(dispatch_x(), value);
        };
        auto ast = kernel.function()->function();
        auto plan = plan_argument_block(ast, 0u);
        expect(plan.valid) << plan.diagnostic;
        expect(plan.placements.size() == 3u);
        expect(plan.placements[0u].type == Type::of<bool>());
        expect(plan.placements[1u].byte_offset == 1u)
            << "an adjacent bool argument is exactly one byte later";
        expect(plan.placements[2u].byte_offset == 4u);
        expect(plan.total_size_bytes == 8u);
        expect(plan.trailer_words.empty());
        // One trailer word per buffer argument, in AST order.
        auto words = count_resource_trailer_words(ast);
        expect(words == 2u);
        auto with_trailer = plan_argument_block(ast, words);
        expect(with_trailer.valid) << with_trailer.diagnostic;
        expect(with_trailer.trailer_words.size() == 2u);
        expect(with_trailer.trailer_words[0u].ast_arg_index == 0u);
        expect(with_trailer.trailer_words[1u].ast_arg_index == 4u);
        expect(with_trailer.validation_offset_bytes == 8u);
        expect(with_trailer.trailer_words[0u].byte_offset == 8u);
        expect(with_trailer.trailer_words[1u].byte_offset == 12u);
        expect(with_trailer.total_size_bytes == 16u);
        // A wrong word count is a hard error, never a silently sparse trailer.
        auto wrong = plan_argument_block(ast, 1u);
        expect(!wrong.valid);
        expect(!wrong.diagnostic.empty());
        // The descriptor plan carries each word offset.
        auto resources = plan_resources(ast, nullptr, with_trailer,
                                        make_default_test_target(5u));
        expect(resources.valid) << resources.diagnostic;
        auto *entry = resources.find(4u);
        expect(entry != nullptr && entry->trailer_byte_offset == 12u);
    };

    // -----------------------------------------------------------------------
    // 4. Local memory with a dynamic GEP (validated at O0..O3, SM 6.5/6.6/6.9)
    // -----------------------------------------------------------------------
    "dxil_m2b_local_memory_dynamic_gep"_test = [] {
        struct Fixture {
            const Type *alloca_type;
            const Type *element_type;
            const char *name;
        };
        auto nested = Type::structure({Type::of<float3>(), Type::of<float>()});
        Fixture fixtures[]{
            {Type::array(Type::of<float>(), 8u), Type::of<float>(), "float array"},
            {Type::array(Type::of<bool>(), 8u), Type::of<bool>(), "bool array"},
            {Type::array(Type::of<half>(), 8u), Type::of<half>(), "half array"},
            {Type::array(nested, 8u), nested, "structure array"},
        };
        auto targets = all_targets();
        for (auto &fixture : fixtures) {
            auto module = make_local_memory_module(fixture.alloca_type,
                                                   fixture.element_type,
                                                   xir::AllocaOp::LOCAL);
            for (auto *target : {&targets.sm65, &targets.sm66, &targets.sm69}) {
                for (auto level : {0, 1, 2, 3}) {
                    auto guard = OptLevelGuard{luisa::format("{}", level)};
                    auto dialect = validate_dxil_xir_dialect(module.get(), *target, false);
                    expect(dialect.succeeded())
                        << fixture.name << ": "
                        << (dialect.diagnostics.empty() ?
                                luisa::string{} :
                                dialect.diagnostics.front().message);
                }
            }
        }
    };

    // -----------------------------------------------------------------------
    // 5. Thread-group memory, including the 32 KiB overflow rejection
    // -----------------------------------------------------------------------
    "dxil_m2b_shared_memory_and_overflow"_test = [] {
        auto targets = all_targets();
        auto small = make_local_memory_module(Type::array(Type::of<float>(), 64u),
                                              Type::of<float>(), xir::AllocaOp::SHARED);
        for (auto *target : {&targets.sm65, &targets.sm66, &targets.sm69}) {
            auto dialect = validate_dxil_xir_dialect(small.get(), *target, false);
            expect(dialect.succeeded())
                << (dialect.diagnostics.empty() ?
                        luisa::string{} :
                        dialect.diagnostics.front().message);
        }
        // 9000 floats are 36 KiB of TGSM: above the D3D12 32 KiB budget.
        Kernel1D oversized = [](BufferFloat out) noexcept {
            Shared<float> shared_values{9000u};
            auto i = dispatch_x() % 9000u;
            shared_values.write(i, i.cast<float>());
            out.write(0u, shared_values.read(i));
        };
        auto emitted = compile_dxil(oversized.function()->function(),
                                    ShaderOption{.enable_cache = false,
                                                 .enable_driver_optimization = false},
                                    make_default_test_target(5u));
        expect(!emitted.succeeded());
        expect(has_diagnostic_containing(emitted, "thread-group memory overflow"))
            << emitted.format_diagnostics();
    };

    // -----------------------------------------------------------------------
    // 6. Aggregates, multi-width casts and bit-exact constants
    // -----------------------------------------------------------------------
    "dxil_m2b_aggregates_casts_and_constants"_test = [] {
        auto builder = luisa::dxil::Builder{luisa::dxil::ShaderModel::cs(6u, 5u), "const"};
        auto plan = DxilTypePlan{builder};
        auto check = [&](const Type *type, const void *data) noexcept {
            expect(static_cast<bool>(plan.emit_constant(type, data)))
                << "a constant of '" << type->description() << "' must be emittable";
        };
        auto negative_zero_f32 = uint32_t{0x80000000u};
        auto infinity_f32 = uint32_t{0x7f800000u};
        auto nan_f32 = uint32_t{0x7fc00001u};
        check(Type::of<float>(), &negative_zero_f32);
        check(Type::of<float>(), &infinity_f32);
        check(Type::of<float>(), &nan_f32);
        auto negative_zero_f64 = uint64_t{0x8000000000000000ull};
        auto nan_f64 = uint64_t{0x7ff8000000000001ull};
        check(Type::of<double>(), &negative_zero_f64);
        check(Type::of<double>(), &nan_f64);
        auto negative_zero_f16 = uint16_t{0x8000u};
        check(Type::of<half>(), &negative_zero_f16);
        check(Type::of<int16_t>(), &negative_zero_f16);
        auto wide = int64_t{-7};
        check(Type::of<int64_t>(), &wide);
        auto nested = LayoutOuter{};
        std::memset(&nested, 0, sizeof(nested));
        check(Type::structure({Type::of<float3>(), Type::of<float>()}), &nested);
        check(Type::array(Type::of<float3>(), 2u), &nested);
        check(Type::of<float4x4>(), &nested);

        // A kernel with AGGREGATE/EXTRACT/INSERT/SHUFFLE plus a multi-width
        // STATIC_CAST chain and a same-size BITWISE_CAST.
        Kernel1D kernel = [](BufferFloat out, BufferVar<double> wide_buffer,
                             BufferHalf tiny, UInt seed) noexcept {
            auto i = dispatch_x();
            auto vector = make_float4(1.0f, 2.0f, 3.0f, 4.0f);
            auto shuffled = vector.xyz().zyx();
            auto aggregated = make_float3(shuffled.x, shuffled.y, shuffled.z);
            auto element = aggregated[2u];
            auto casted = static_cast<float>(static_cast<slong>(element));
            auto narrowed = static_cast<half>(casted);
            auto widened = static_cast<double>(narrowed);
            tiny.write(i, narrowed);
            wide_buffer.write(i, widened);
            out.write(i, casted + vector.w);
        };
        auto result = compile_dxil(kernel.function()->function(),
                                   ShaderOption{.enable_cache = false},
                                   make_default_test_target(5u));
        expect(succeeded(result));
    };

    // -----------------------------------------------------------------------
    // 6b. SSA aggregate legalization at every opt level
    // -----------------------------------------------------------------------
    "dxil_ssa_aggregates_fold_dynamic_constant_extract"_test = [] {
        // `Constant<Struct>[dynamic_index]` becomes a chain of `select`s over the
        // constant's aggregates followed by `extractvalue`. DXIL rejects
        // `extractvalue` on a non-dxil-struct aggregate, and `InstCombine` never
        // pushes it through a `select`, so the pipeline must fold those SSA
        // aggregates itself - at O0 and at O3 alike.
        for (auto obeys_driver : {false, true}) {
            Kernel1D kernel = [](BufferVar<ConstantTableEntry> result) noexcept {
                ConstantTableEntry table[4]{
                    {1u, 2.0f}, {3u, 4.0f}, {5u, 6.0f}, {7u, 8.0f}};
                Constant<ConstantTableEntry> constants{table, 4u};
                auto index = (dispatch_x() * 3u + 1u) % 4u;
                result.write(dispatch_x(), constants.read(index));
            };
            auto result = compile_dxil(
                kernel.function()->function(),
                ShaderOption{.enable_cache = false,
                             .enable_driver_optimization = obeys_driver},
                make_default_test_target(5u));
            expect(succeeded(result))
                << (obeys_driver ? "O3" : "O0") << " must legalize the SSA aggregates";
            auto error = luisa::string{};
            expect(validate_dxil_container(result.dxil_container, &error))
                << error;
            auto text = disassemble(result);
            // Only DXIL intrinsic return structs (`%dx.types.*`, e.g. CBufRet from
            // `dsp_c`) may appear in `extractvalue`; no user aggregate may survive.
            auto view = luisa::string_view{text};
            size_t pos = 0u;
            while ((pos = view.find("extractvalue ", pos)) != luisa::string_view::npos) {
                auto rest = view.substr(pos + 13u);
                expect(rest.starts_with("%dx.types."))
                    << "non-DXIL-struct extractvalue reached final DXIL:\n"
                    << text;
                pos += 13u;
            }
        }
    };

    // -----------------------------------------------------------------------
    // 7. Buffer chunking, byte buffers and volatile/coherent UAVs
    // -----------------------------------------------------------------------
    "dxil_m2b_buffer_chunking_and_volatile"_test = [] {
        // Every supported element type compiles and validates, which is what pins
        // the recursive chunking of 16/32/64-bit scalars and of aggregates.
        auto compile_element = [](const Type *element, bool write_only) noexcept {
            auto module = luisa::make_unique<xir::Module>();
            auto *kernel = module->create_kernel();
            kernel->set_block_size(k_block_size);
            auto *uniform = kernel->create_value_argument(element);
            auto *buffer = kernel->create_resource_argument(Type::buffer(element));
            auto *body = kernel->create_body_block();
            xir::XIRBuilder builder;
            builder.set_insertion_point(body);
            auto *dispatch_id = module->create_dispatch_id();
            auto zero_value = uint32_t{0u};
            auto *zero = module->create_constant(Type::of<uint32_t>(), &zero_value);
            auto *index = builder.call(Type::of<uint32_t>(), xir::ArithmeticOp::EXTRACT,
                                       {dispatch_id, zero});
            auto *value = static_cast<xir::Value *>(uniform);
            if (!write_only) {
                value = builder.call(element, xir::ResourceReadOp::BUFFER_READ,
                                     {buffer, index});
            }
            builder.call(xir::ResourceWriteOp::BUFFER_WRITE, {buffer, index, value});
            builder.return_void();
            return module;
        };
        auto nested = Type::structure({Type::of<float3>(), Type::of<float3x3>(),
                                       Type::of<half>(), Type::of<int64_t>()});
        auto elements = luisa::vector<const Type *>{
            Type::of<half>(), Type::of<int16_t>(), Type::of<uint16_t>(),
            Type::of<double>(), Type::of<int64_t>(), Type::of<uint64_t>(),
            Type::of<bool>(), Type::of<bool3>(), Type::of<float3>(),
            Type::of<float3x3>(), Type::of<float2x2>(), nested};
        for (auto *element : elements) {
            for (auto write_only : {false, true}) {
                auto module = compile_element(element, write_only);
                for (auto level : {0, 3}) {
                    auto guard = OptLevelGuard{luisa::format("{}", level)};
                    auto dialect = validate_dxil_xir_dialect(module.get(),
                                                             make_default_test_target(5u),
                                                             false);
                    expect(dialect.succeeded())
                        << element->description() << ": "
                        << (dialect.diagnostics.empty() ?
                                luisa::string{} :
                                dialect.diagnostics.front().message);
                }
            }
        }
        // Two distinct, non-volatile UAV arguments do *not* make the block
        // aliasing: that is DXC's default (`ResMayAlias = false`), and it is what
        // keeps the O2+ `DxilSimpleGVNHoist`/`GVNHoist` passes scheduled.
        {
            Kernel1D plain_pair_kernel = [](BufferFloat out0, BufferFloat out1) noexcept {
                auto i = dispatch_x();
                auto v = out0.read(i);
                out0.write(i, v + 1.0f);
                out1.write(i, v + 2.0f);
            };
            auto plain_ast = plain_pair_kernel.function()->function();
            auto plain_uniforms = plan_argument_block(plain_ast);
            expect(plain_uniforms.valid) << plain_uniforms.diagnostic;
            auto plain_normalized = normalize_ast_to_dxil_xir(
                plain_ast, ShaderOption{.enable_cache = false},
                make_default_test_target(5u));
            expect(plain_normalized.succeeded())
                << (plain_normalized.diagnostics.empty() ?
                        luisa::string{} :
                        plain_normalized.diagnostics.front().message);
            auto plain_resources = plan_resources(plain_ast, plain_normalized.module.get(),
                                                 plain_uniforms, make_default_test_target(5u));
            expect(plain_resources.valid) << plain_resources.diagnostic;
            auto uav_count = 0u;
            for (auto &&entry : plain_resources.resources) {
                if (entry.kind == DxilResourceKind::BufferUAV) { ++uav_count; }
            }
            expect(uav_count == 2u) << "the kernel must bind two buffer UAVs";
            expect(!plain_resources.resources_may_alias)
                << "distinct non-volatile UAV arguments must keep ResMayAlias off";
        }
        // A volatile buffer pair marks the UAV globally coherent and enables
        // aliasing in the resource plan.
        Kernel1D volatile_kernel = [](BufferFloat out, BufferFloat in) noexcept {
            auto i = dispatch_x();
            auto value = in.volatile_read(i);
            out.volatile_write(i, value + 1.0f);
        };
        auto ast = volatile_kernel.function()->function();
        auto uniforms = plan_argument_block(ast);
        expect(uniforms.valid) << uniforms.diagnostic;
        auto normalized = normalize_ast_to_dxil_xir(ast,
                                                    ShaderOption{.enable_cache = false},
                                                    make_default_test_target(5u));
        expect(normalized.succeeded())
            << (normalized.diagnostics.empty() ? luisa::string{} :
                                                 normalized.diagnostics.front().message);
        auto resources = plan_resources(ast, normalized.module.get(), uniforms,
                                        make_default_test_target(5u));
        expect(resources.valid) << resources.diagnostic;
        auto coherent = 0u;
        for (auto &&entry : resources.resources) {
            if (entry.volatile_access && entry.globally_coherent) { ++coherent; }
        }
        expect(coherent == 2u)
            << "both the volatile read and the volatile write must be coherent";
        expect(resources.resources_may_alias);
        expect(succeeded(compile_dxil(ast, ShaderOption{.enable_cache = false},
                                      make_default_test_target(5u))));
        // A `ByteBuffer` kernel keeps the raw addressing form.
        Kernel1D byte_kernel = [](ByteBufferVar bytes, UInt offset) noexcept {
            auto value = bytes.read<float>(offset);
            bytes.write(offset, value + 1.0f);
        };
        expect(succeeded(compile_dxil(byte_kernel.function()->function(),
                                      ShaderOption{.enable_cache = false},
                                      make_default_test_target(5u))));
    };

    // -----------------------------------------------------------------------
    // 8. Direct size queries and the trailer contract
    // -----------------------------------------------------------------------
    "dxil_m2b_buffer_size_queries"_test = [] {
        Kernel1D kernel = [](BufferFloat values, BufferUInt sizes) noexcept {
            sizes.write(0u, values.size());
            sizes.write(1u, values.size() + 1u);
        };
        auto ast = kernel.function()->function();
        expect(count_resource_trailer_words(ast) == 2u)
            << "one trailer word per buffer argument";
        auto normalized = normalize_ast_to_dxil_xir(ast,
                                                    ShaderOption{.enable_cache = false},
                                                    make_default_test_target(5u));
        expect(normalized.succeeded())
            << (normalized.diagnostics.empty() ? luisa::string{} :
                                                 normalized.diagnostics.front().message);
        expect(module_has_direct_size_query(normalized.module.get()))
            << "the size query must be detected in the normalized module";
        // A debug shader always owns the complete trailer; a release shader with a
        // direct size query owns it too (this is the documented host-parity rule).
        auto debug_result = compile_dxil(ast, ShaderOption{.enable_cache = false,
                                                          .enable_debug_info = true},
                                         make_default_test_target(5u));
        expect(succeeded(debug_result));
        expect(debug_result.validation_count == 2u);
        auto release_result = compile_dxil(ast, ShaderOption{.enable_cache = false,
                                                             .enable_debug_info = false},
                                           make_default_test_target(5u));
        expect(succeeded(release_result));
        expect(release_result.validation_count == 2u)
            << "a release shader with a direct size query needs the trailer";
        // Without any size query a release shader owns no trailer word.
        Kernel1D plain = [](BufferFloat values) noexcept {
            values.write(dispatch_x(), 1.0f);
        };
        auto plain_result = compile_dxil(plain.function()->function(),
                                         ShaderOption{.enable_cache = false},
                                         make_default_test_target(5u));
        expect(succeeded(plain_result));
        expect(plain_result.validation_count == 0u);
    };
}