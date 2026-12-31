// Boost.UT host test for the native XIR -> DXIL compiler
// (src/backends/common/dxil), target `test_dxil_xir_dialect` of plan 06 §2.
//
// Coverage:
//  1  DxilTarget validation: valid cs_6_0/6_5/6_6/6_9 snapshots, invalid
//     non-compute/inverted/unknown shader models, invalid wave bounds and
//     feature/model pairs;
//  2  DxilTargetFeatureMask bitwise contract and single-bit invariants;
//  3  compile_dxil_xir fails closed on a null XIR module;
//  4  compile_dxil fails closed on ShaderOption::native_include;
//  5  compile_dxil fails closed on an invalid DxilTarget;
//  6  the AST entry really compiles a simple kernel to a validated container;
//  7  the reusable container helpers accept an empty span without throwing;
//  8  complete contiguous enum coverage of every XIR enum domain: every known
//     enumerator is classified (never UNKNOWN) and the first out-of-range value
//     is UNKNOWN;
//  9  AST/XIR kernel ABI mismatch matrix (null module, non-kernel, missing
//     kernel, block size, argument count/type/kind);
// 10  an exact-XIR module that still contains a structured `IF` is rejected by
//     the raw-CFG handoff contract;
// 11  an unused (but valid) callable plus an orphan block in the kernel neither
//     create a descriptor nor a dialect error, while an *invalid* unused
//     definition still fails whole-module verification.
//
// The translation unit includes only public project headers: no HLSL, DXC, LLVM
// or Win32 header is visible, and no external dxil.dll is probed (plan 08 §1).
#include "ut/ut.hpp"

#include <array>
#include <cstddef>
#include <cstdint>

#include <luisa/core/stl/format.h>
#include <luisa/core/stl/string.h>
#include <luisa/dsl/dispatch_indirect.h>
#include <luisa/dsl/sugar.h>
#include <luisa/runtime/dispatch_buffer.h>
#include <luisa/runtime/rhi/resource.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/instructions/arithmetic.h>
#include <luisa/xir/instructions/if.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/instructions/return.h>

#include "dxil_codegen/dialect.h"
#include "dxil_codegen/entry.h"
#include "dxil_codegen/type.h"
#include "dxil_codegen/target.h"
#include "dxil_test_utils.h"

using namespace boost::ut;
using namespace boost::ut::literals;
using namespace luisa;
using namespace luisa::compute;
using namespace lc::dxil;
using namespace lc::dxil::test;

namespace xir = luisa::compute::xir;

namespace {

// `Kernel1D` records [numthreads(256, 1, 1)].
constexpr auto k_ast_block_size = luisa::uint3{256u, 1u, 1u};

// Walks the complete contiguous enum range [first, last], asserts that every
// enumerator is classified (i.e. never UNKNOWN) and that the first value past
// the end is UNKNOWN, so a forged/out-of-range enum can never inherit a support
// decision.
template<typename Enum>
void expect_contiguous_enum_coverage(Enum first, Enum last,
                                     DxilDialectClassification (*classify)(Enum) noexcept,
                                     luisa::string_view family) noexcept {
    auto first_value = static_cast<uint32_t>(first);
    auto last_value = static_cast<uint32_t>(last);
    expect(first_value <= last_value) << "the enum range must be ordered";
    for (auto value = first_value; value <= last_value; ++value) {
        auto info = classify(static_cast<Enum>(value));
        expect(info.support != DxilDialectSupport::UNKNOWN)
            << family << " enumerator " << value << " must be classified";
        expect(!info.accepted() || info.reason.empty() || info.support ==
                                                            DxilDialectSupport::SEMANTIC_NO_OP)
            << family << " enumerator " << value
            << " must not carry a rejection reason when it is accepted";
        expect(info.accepted() || !info.reason.empty())
            << family << " enumerator " << value
            << " must carry an actionable rejection reason";
    }
    auto beyond = classify(static_cast<Enum>(last_value + 1u));
    expect(beyond.support == DxilDialectSupport::UNKNOWN)
        << family << " must reject an out-of-range value as UNKNOWN";
    expect(!beyond.known());
    expect(!beyond.accepted());
}

// A minimal module with one kernel, a body block that returns, and the given
// block size. Used by the ABI mismatch matrix.
[[nodiscard]] luisa::unique_ptr<xir::Module> make_minimal_kernel_module(
    luisa::uint3 block_size, bool with_float_buffer_argument = true) noexcept {
    auto module = luisa::make_unique<xir::Module>();
    auto *kernel = module->create_kernel();
    kernel->set_block_size(block_size);
    if (with_float_buffer_argument) {
        (void)kernel->create_resource_argument(Type::buffer(Type::of<float>()));
    }
    auto *body = kernel->create_body_block();
    xir::XIRBuilder builder;
    builder.set_insertion_point(body);
    builder.return_void();
    return module;
}

// Exact XIR for `out[i] = 1.0f`, optionally followed by an unused callable
// definition and an unused (orphan) kernel block.
[[nodiscard]] luisa::unique_ptr<xir::Module> make_kernel_with_unused_definition(
    bool callable_block_is_terminated) noexcept {
    auto module = luisa::make_unique<xir::Module>();
    auto *kernel = module->create_kernel();
    kernel->set_block_size(k_ast_block_size);
    auto *buffer_arg = kernel->create_resource_argument(Type::buffer(Type::of<float>()));
    auto *body = kernel->create_body_block();
    xir::XIRBuilder builder;
    builder.set_insertion_point(body);
    auto *dispatch_id = module->create_dispatch_id();
    auto zero_value = uint32_t{0u};
    auto *zero = module->create_constant(Type::of<uint32_t>(), &zero_value);
    auto *index = builder.call(Type::of<uint32_t>(), xir::ArithmeticOp::EXTRACT,
                               {dispatch_id, zero});
    auto one = 1.0f;
    auto *value = module->create_constant(Type::of<float>(), &one);
    builder.call(xir::ResourceWriteOp::BUFFER_WRITE, {buffer_arg, index, value});
    builder.return_void();

    // A reachable-from-nowhere kernel block: valid XIR, never emitted.
    auto *orphan = kernel->create_basic_block();
    builder.set_insertion_point(orphan);
    builder.return_void();

    // An unused callable definition that the native pipeline never touches.
    auto *callable = module->create_callable(Type::of<float>());
    auto *argument = callable->create_value_argument(Type::of<float>());
    auto *callable_body = callable->create_body_block();
    builder.set_insertion_point(callable_body);
    builder.return_(argument);
    if (!callable_block_is_terminated) {
        // A second, unterminated block makes the unused definition invalid
        // without changing anything the kernel reaches.
        (void)callable->create_basic_block();
    }
    return module;
}

// First XIR module whose kernel still contains a structured `IF` terminator.
[[nodiscard]] luisa::unique_ptr<xir::Module> make_structured_if_module() noexcept {
    auto module = luisa::make_unique<xir::Module>();
    auto *kernel = module->create_kernel();
    kernel->set_block_size(k_ast_block_size);
    auto *buffer_arg = kernel->create_resource_argument(Type::buffer(Type::of<float>()));
    auto *body = kernel->create_body_block();
    auto *then_block = kernel->create_basic_block();
    auto *merge_block = kernel->create_basic_block();
    xir::XIRBuilder builder;
    builder.set_insertion_point(body);
    auto *dispatch_id = module->create_dispatch_id();
    auto zero_value = uint32_t{0u};
    auto *zero = module->create_constant(Type::of<uint32_t>(), &zero_value);
    auto *index = builder.call(Type::of<uint32_t>(), xir::ArithmeticOp::EXTRACT,
                               {dispatch_id, zero});
    auto *condition = builder.call(Type::of<bool>(), xir::ArithmeticOp::BINARY_NOT_EQUAL,
                                   {index, zero});
    auto *if_inst = builder.if_(condition);
    if_inst->set_true_target(then_block);
    if_inst->set_false_target(merge_block);
    if_inst->set_merge_block(merge_block);
    builder.set_insertion_point(then_block);
    auto one = 1.0f;
    auto *value = module->create_constant(Type::of<float>(), &one);
    builder.call(xir::ResourceWriteOp::BUFFER_WRITE, {buffer_arg, index, value});
    builder.br(merge_block);
    builder.set_insertion_point(merge_block);
    builder.return_void();
    return module;
}

// M4a: a kernel with one body block, filled by `build`. Used by the printing and
// assertion validation cases, which all build their own reachable instruction.
template<typename Build>
[[nodiscard]] luisa::unique_ptr<xir::Module> make_kernel_module(Build &&build) noexcept {
    auto module = luisa::make_unique<xir::Module>();
    auto *kernel = module->create_kernel();
    kernel->set_block_size(k_ast_block_size);
    auto *body = kernel->create_body_block();
    xir::XIRBuilder builder;
    builder.set_insertion_point(body);
    build(*module, *kernel, builder);
    if (!body->is_terminated()) { builder.return_void(); }
    return module;
}

// Flat text of a dialect validation result, so a test can assert on wording.
[[nodiscard]] luisa::string format_dialect_diagnostics(
    const DxilDialectValidationResult &result) noexcept {
    auto text = luisa::string{};
    for (auto &&diagnostic : result.diagnostics) {
        if (!text.empty()) { text.push_back('\n'); }
        text += diagnostic.message;
    }
    return text;
}

// A raw-CFG module whose kernel writes one indirect dispatch count and one record.
// `valid_base == false` binds a plain `uint` buffer instead of the opaque dispatch
// buffer; `record_operands` shortens the record write so the operand-count rule can
// be exercised.
[[nodiscard]] luisa::unique_ptr<xir::Module> make_indirect_dispatch_module(
    bool valid_base, uint32_t record_operands = 5u) noexcept {
    auto module = luisa::make_unique<xir::Module>();
    auto *kernel = module->create_kernel();
    kernel->set_block_size(k_ast_block_size);
    xir::Value *dispatch_buffer = valid_base ?
                                      static_cast<xir::Value *>(kernel->create_reference_argument(
                                          Type::of<IndirectDispatchBuffer>())) :
                                      static_cast<xir::Value *>(kernel->create_resource_argument(
                                          Type::buffer(Type::of<uint32_t>())));
    auto *body = kernel->create_body_block();
    xir::XIRBuilder builder;
    builder.set_insertion_point(body);
    auto zero = uint32_t{0u};
    auto one3 = luisa::make_uint3(1u);
    auto *count = module->create_constant(Type::of<uint32_t>(), &zero);
    builder.call(xir::ResourceWriteOp::INDIRECT_DISPATCH_SET_COUNT,
                 {dispatch_buffer, count});
    luisa::vector<xir::Value *> record;
    record.emplace_back(dispatch_buffer);
    for (auto i = 1u; i < record_operands; ++i) {
        // Operands 2 and 3 are the two `uint3` values; the rest are `uint`.
        auto is_vector = i == 2u || i == 3u;
        record.emplace_back(is_vector ?
                                module->create_constant(Type::of<uint3>(), &one3) :
                                module->create_constant(Type::of<uint32_t>(), &zero));
    }
    builder.call(xir::ResourceWriteOp::INDIRECT_DISPATCH_SET_KERNEL, record);
    builder.return_void();
    return module;
}

}// namespace

int main(int argc, char *argv[]) {

    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char **>(argv));

    // -----------------------------------------------------------------------
    // 1. Target snapshot validation
    // -----------------------------------------------------------------------
    "dxil_target_validation_accepts_valid_compute_models"_test = [] {
        for (auto minor : {0u, 5u, 6u, 9u}) {
            auto target = make_default_test_target(minor);
            expect(target.validate())
                << "cs_6_" << minor << " must be a valid native DXIL target";
            expect(target.validate_reason().empty());
        }
        // One over the highest recognized minor version.
        auto too_new = make_default_test_target(luisa::dxil::ShaderModel::kHighestMinor + 1u);
        expect(!too_new.validate()) << "an unknown shader model must fail closed";
        expect(!too_new.validate_reason().empty());
    };

    "dxil_target_validation_rejects_non_compute_models"_test = [] {
        // A graphics shader model is never a valid DXIL compute target.
        auto pixel = make_default_test_target();
        pixel.max_shader_model = luisa::dxil::ShaderModel::ps(6u, 5u);
        expect(!pixel.validate());
        expect(pixel.validate_reason().find("max_shader_model") != luisa::string_view::npos)
            << "the rejection must name the offending field";

        auto library = make_default_test_target();
        library.min_shader_model = luisa::dxil::ShaderModel::lib(6u, 3u);
        expect(!library.validate());
        expect(library.validate_reason().find("min_shader_model") != luisa::string_view::npos);

        // SM < 6.0 and an inverted model interval are both rejected.
        auto legacy = make_default_test_target();
        legacy.max_shader_model = luisa::dxil::ShaderModel::cs(5u, 1u);
        expect(!legacy.validate());

        auto inverted = make_default_test_target(5u);
        inverted.min_shader_model = luisa::dxil::ShaderModel::cs(6u, 6u);
        expect(!inverted.validate());
        expect(inverted.validate_reason().find("must not exceed") != luisa::string_view::npos);

        // A target built for another codegen ABI is not reinterpreted.
        auto foreign_abi = make_default_test_target();
        foreign_abi.policy_version = kDxilCodegenAbiVersion + 1u;
        expect(!foreign_abi.validate());
        expect(foreign_abi.validate_reason().find("policy_version") != luisa::string_view::npos);
    };

    "dxil_target_validation_rejects_invalid_wave_policy"_test = [] {
        auto not_a_power_of_two = make_default_test_target();
        not_a_power_of_two.wave_lane_count_min = 48u;
        expect(!not_a_power_of_two.validate());

        auto lane_count_out_of_range = make_default_test_target();
        lane_count_out_of_range.wave_lane_count_max = 256u;
        expect(!lane_count_out_of_range.validate());

        auto inverted = make_default_test_target();
        inverted.wave_lane_count_min = 64u;
        inverted.wave_lane_count_max = 32u;
        expect(!inverted.validate());
        expect(inverted.validate_reason().find("wave_lane_count") != luisa::string_view::npos);

        // A required wave size must stay inside the device lane-count interval
        // and requires SM 6.6+ metadata support.
        auto single_on_65 = make_default_test_target(5u);
        single_on_65.default_wave_size = luisa::dxil::WaveSize{.lane_count = 32u};
        expect(!single_on_65.validate());
        expect(single_on_65.validate_reason().find("6.6") != luisa::string_view::npos);

        auto outside_interval = make_default_test_target(6u);// 32..32
        outside_interval.default_wave_size = luisa::dxil::WaveSize{.lane_count = 64u};
        expect(!outside_interval.validate());
        expect(outside_interval.validate_reason().find("default_wave_size") != luisa::string_view::npos);

        auto inside_interval = make_default_test_target(6u);
        inside_interval.default_wave_size = luisa::dxil::WaveSize{.lane_count = 32u};
        expect(inside_interval.validate());

        auto invalid_wave_size = make_default_test_target(6u);
        invalid_wave_size.wave_lane_count_min = 4u;
        invalid_wave_size.wave_lane_count_max = 128u;
        invalid_wave_size.default_wave_size = luisa::dxil::WaveSize{.lane_count = 3u};
        expect(!invalid_wave_size.validate());
    };

    "dxil_target_validation_rejects_features_above_the_shader_model"_test = [] {
        // Hardware inline ray query needs SM 6.5+.
        auto ray_query_on_60 = make_default_test_target(0u);
        ray_query_on_60.enable_ray_query = true;
        expect(!ray_query_on_60.validate());
        expect(ray_query_on_60.validate_reason().find("enable_ray_query") != luisa::string_view::npos);

        auto ray_query_on_65 = make_default_test_target(5u);
        ray_query_on_65.enable_ray_query = true;
        expect(ray_query_on_65.validate());

        // 64-bit atomics need SM 6.6+, SER needs SM 6.9+.
        auto int64_atomics_on_65 = make_default_test_target(5u);
        int64_atomics_on_65.enable_int64_atomics = true;
        expect(!int64_atomics_on_65.validate());

        auto ser_on_68 = make_default_test_target(8u);
        ser_on_68.enable_ser = true;
        expect(!ser_on_68.validate());

        auto ser_on_69 = make_default_test_target(9u);
        ser_on_69.enable_ser = true;
        expect(ser_on_69.validate());

        // M4d-1: native 8-bit types need SM 6.9+, and even then the bundled DXIL
        // container pipeline cannot emit `i8` values, so the mode fails closed with the
        // exact reason on every model while the canonical emulation stays valid.
        auto native_8bit_on_68 = make_default_test_target(8u);
        native_8bit_on_68.emulate_8bit = false;
        expect(!native_8bit_on_68.validate());
        expect(native_8bit_on_68.validate_reason().find(">= 6.9") !=
               luisa::string_view::npos);
        auto native_8bit_on_69 = make_default_test_target(9u);
        native_8bit_on_69.emulate_8bit = false;
        expect(!native_8bit_on_69.validate());
        expect(native_8bit_on_69.validate_reason().find("native 8-bit") !=
               luisa::string_view::npos);
        auto default_8bit_emulation = make_default_test_target(0u);
        expect(default_8bit_emulation.emulate_8bit);
        expect(default_8bit_emulation.validate());
    };

    // -----------------------------------------------------------------------
    // 2. Feature mask contract
    // -----------------------------------------------------------------------
    "dxil_target_feature_mask_bitwise_contract"_test = [] {
        using Mask = DxilTargetFeatureMask;
        constexpr auto none = Mask::None;
        constexpr auto wave = Mask::WaveOps;
        constexpr auto bindless = Mask::Bindless;
        static_assert(!has_feature(none, none),
                      "the empty mask never satisfies a requirement");
        static_assert(!has_feature(wave, none),
                      "requesting no bit is not a satisfied requirement");
        static_assert(has_feature(wave, Mask::WaveOps));
        static_assert(!has_feature(wave, bindless));
        static_assert((wave & bindless) == Mask::None);
        static_assert(((wave | bindless) & Mask::WaveOps) == Mask::WaveOps);
          static_assert(((wave | bindless) & Mask::Bindless) == Mask::Bindless);
          static_assert(has_feature(wave | bindless, Mask::WaveOps | Mask::Bindless));
          // The persisted feature mask keeps bits 0..11 stable and appends the
          // Milestone 1 wave/quad capabilities in bits 12..16.
          static_assert(static_cast<uint64_t>(Mask::Dot4AddPacked) == (1ull << 11ull));
          static_assert(static_cast<uint64_t>(Mask::WaveMatch) == (1ull << 12ull));
          static_assert(static_cast<uint64_t>(Mask::WaveMultiPrefix) == (1ull << 13ull));
          static_assert(static_cast<uint64_t>(Mask::QuadVote) == (1ull << 14ull));
          static_assert(static_cast<uint64_t>(Mask::GroupWaveId) == (1ull << 15ull));
          static_assert(static_cast<uint64_t>(Mask::WaveSizeRangeSM68) == (1ull << 16ull));

          // Every named bit is distinct so no two requirements alias.
          constexpr std::array<Mask, 17u> named_bits{
              Mask::Native16Bit,
              Mask::Int64Atomics,
              Mask::WaveOps,
              Mask::WaveSizeControl,
              Mask::Bindless,
              Mask::InlineRayQuery,
              Mask::ShaderExecutionReorder,
              Mask::Native8Bit,
              Mask::Float64,
              Mask::CooperativeVector,
              Mask::Dot2AddHalf,
              Mask::Dot4AddPacked,
              Mask::WaveMatch,
              Mask::WaveMultiPrefix,
              Mask::QuadVote,
              Mask::GroupWaveId,
              Mask::WaveSizeRangeSM68,
          };
        for (auto i = 0u; i < named_bits.size(); ++i) {
            expect(static_cast<uint64_t>(named_bits[i]) != 0ull)
                << "a named feature bit must be nonempty";
            expect((static_cast<uint64_t>(named_bits[i]) &
                    (static_cast<uint64_t>(named_bits[i]) - 1ull)) == 0ull)
                << "a named feature must be exactly one bit";
            for (auto j = i + 1u; j < named_bits.size(); ++j) {
                expect(named_bits[i] != named_bits[j])
                    << "two named feature bits must not alias";
            }
        }

        // `|=` accumulates requirements without clearing earlier ones.
        auto requirements = Mask::None;
        requirements |= Mask::Native16Bit;
        requirements |= Mask::Float64;
        expect(has_feature(requirements, Mask::Native16Bit));
        expect(has_feature(requirements, Mask::Float64));
        expect(!has_feature(requirements, Mask::Bindless));
    };

    // -----------------------------------------------------------------------
    // 3./4./5. Input-policy rejection of both entries
    // -----------------------------------------------------------------------
    "compile_dxil_xir_fails_closed_on_null_module"_test = [] {
        Kernel1D kernel = [](BufferFloat output) noexcept {
            auto index = dispatch_x();
            output.write(index, 1.0f);
        };
        auto target = make_default_test_target(5u);
        auto result = compile_dxil_xir(kernel.function()->function(), nullptr,
                                       ShaderOption{.enable_cache = false}, target);
        expect(!result.succeeded());
        expect(result.has_errors());
        expect(result.dxil_container.empty());
        expect(has_diagnostic_containing(result, "null"))
            << "the diagnostic must say the module is null";
        expect(has_diagnostic_containing(result, "module"))
            << "the diagnostic must name the module argument";
        // Input policy is checked before any emission, so no later stage ran.
        expect(!has_diagnostic_containing(result, "dialect"))
            << "an input-policy rejection must preempt the dialect stage";
        expect(!has_diagnostic_containing(result, "codegen"))
            << "an input-policy rejection must preempt the codegen stage";
        // Every message must carry the stage that produced it.
        for (auto &&diagnostic : result.diagnostics) {
            expect(!diagnostic.stage.empty()) << "diagnostics must be stage-tagged";
            expect(!diagnostic.message.empty());
        }
    };

    "compile_dxil_fails_closed_on_native_include"_test = [] {
        Kernel1D kernel = [](BufferFloat output) noexcept {
            auto index = dispatch_x();
            output.write(index, 1.0f);
        };
        auto option = ShaderOption{.enable_cache = false};
        option.native_include = "// hand-written source must never be injected";
        auto result = compile_dxil(kernel.function()->function(), option,
                                   make_default_test_target(5u));
        expect(!result.succeeded());
        expect(result.has_errors());
        expect(result.dxil_container.empty());
        expect(has_diagnostic_containing(result, "native_include"))
            << "the rejection must name ShaderOption::native_include";
        expect(!has_diagnostic_containing(result, "codegen"))
            << "an input-policy rejection must preempt the codegen stage";
    };

    "compile_dxil_fails_closed_on_invalid_target"_test = [] {
        Kernel1D kernel = [](BufferFloat output) noexcept {
            auto index = dispatch_x();
            output.write(index, 1.0f);
        };
        auto invalid_target = make_default_test_target(5u);
        invalid_target.max_shader_model = luisa::dxil::ShaderModel::vs(6u, 5u);
        auto result = compile_dxil(kernel.function()->function(),
                                   ShaderOption{.enable_cache = false},
                                   invalid_target);
        expect(!result.succeeded());
        expect(result.has_errors());
        expect(has_diagnostic_containing(result, "invalid DxilTarget"))
            << "the rejection must identify the invalid target snapshot";
        expect(has_diagnostic_containing(result, "max_shader_model"))
            << "the rejection must name the violated target rule";
    };

    "compile_dxil_fails_closed_on_non_kernel_function"_test = [] {
        // The AST entry only accepts Function::Tag::KERNEL.
        Callable<float(float)> callable = [](Float x) noexcept {
            return x + 1.0f;
        };
        expect(callable.function().tag() == Function::Tag::CALLABLE);
        auto result = compile_dxil(callable.function(),
                                   ShaderOption{.enable_cache = false},
                                   make_default_test_target(5u));
        expect(!result.succeeded());
        expect(result.has_errors());
        expect(has_diagnostic_containing(result, "kernel"))
            << "the rejection must explain that only kernels are compiled";
    };

    // -----------------------------------------------------------------------
    // 6b. M4d-1: the 8-bit integer dialect contract
    // -----------------------------------------------------------------------
    "dxil_dialect_accepts_8bit_kernels"_test = [] {
        // The complete 8-bit AST surface compiles through normalization and the
        // dialect: buffer traffic, arithmetic, comparisons, casts and a local object.
        Kernel1D kernel = [](BufferVar<int8_t> input, BufferVar<int8_t> output,
                             BufferInt wide) noexcept {
            auto index = dispatch_x();
            auto value = input.read(index);
            Var<int8_t> local = value;
            auto other = input.read(index + 1u);
            local = cast<int8_t>(local + other);
            local = cast<int8_t>(local * cast<int8_t>(2));
            local = cast<int8_t>(local >> cast<int8_t>(1));
            output.write(index, local);
            auto unsigned_value = cast<uint8_t>(input.read(index));
            auto folded = ~unsigned_value;
            output.write(index, cast<int8_t>(folded));
            wide.write(index, cast<int>(local) + cast<int>(folded));
            $if (local > other) { output.write(index, cast<int8_t>(1)); }
            $else { output.write(index, cast<int8_t>(-1)); };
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
        // The canonical 32-bit register form needs no optional device capability.
        expect(!has_feature(result.required_target_features,
                            DxilTargetFeatureMask::Native8Bit));
        expect(result.shader_model == target.max_shader_model);
    };

    "dxil_dialect_accepts_bfloat16_and_rejects_quantized_types"_test = [] {
        // M4d-2: `bfloat16` joined the value contract as a software payload (its DXIL
        // register image is `i16`, never a half). The quantized fp8/fp4/int4 scalars
        // stay explicitly rejected (M4d-3) with an actionable message.
        auto *bfloat = Type::of<bfloat16>();
        expect(dxil_type_rejection_reason(bfloat).empty())
            << dxil_type_rejection_reason(bfloat);
        expect(is_dxil_value_type(bfloat));
        expect(dxil_is_bfloat16(bfloat));
        expect(dxil_has_bfloat16_element(bfloat));
        // A buffer *handle* is never a value, but its element is: the BF16 buffer
        // ABI is the 2-byte strided (or scalar) resource view.
        expect(Type::buffer(bfloat)->element() == bfloat);
        expect(dxil_type_rejection_reason(Type::buffer(bfloat)->element()).empty());
        // The 2/3/4-lane vectors are part of the contract too.
        for (auto *vector_type : {Type::of<bfloat162>(), Type::of<bfloat163>(),
                                  Type::of<bfloat164>()}) {
            expect(dxil_type_rejection_reason(vector_type).empty())
                << vector_type->description();
            expect(is_dxil_value_type(vector_type));
            expect(dxil_has_bfloat16_element(vector_type));
            expect(!dxil_is_bfloat16(vector_type))
                << "only the scalar is `dxil_is_bfloat16`";
        }
        // The register image is an integer, so a `BitCast` is never needed for it and a
        // `f16` intrinsic overload must never be selected for it.
        expect(!dxil_has_float_register(bfloat));
        expect(!dxil_has_float_register(Type::of<bfloat164>()));
        expect(dxil_has_float_register(Type::of<half>()));
        expect(dxil_has_float_register(Type::of<float4>()));
        expect(dxil_scalar_bit_width(bfloat) == 16u);
        // M4d-1 scalars keep their place in the contract.
        expect(dxil_type_rejection_reason(Type::of<int8_t>()).empty());
        expect(dxil_type_rejection_reason(Type::of<uint8_t>()).empty());
        // The quantized set is exactly the fp8/fp4/int4 scalars.
        for (auto *quantized : {Type::from("float8e4m3"), Type::from("float8e5m2"),
                                Type::from("int4"), Type::from("fp4e2m1")}) {
            auto reason = dxil_type_rejection_reason(quantized);
            expect(!reason.empty()) << quantized->description();
            expect(reason.find("not supported by the native XIR-to-DXIL target") !=
                   luisa::string_view::npos)
                << reason;
            expect(!is_dxil_value_type(quantized));
            expect(!is_dxil_value_type(Type::buffer(quantized)));
        }
    };

    "dxil_dialect_widens_8bit_wave_collectives"_test = [] {
        // 8-bit integers are widened to the canonical 32-bit image before the DXIL
        // wave intrinsic and narrowed back afterwards, so an int8 collective now
        // compiles to a validated container instead of being rejected.
        Kernel1D ast = [](BufferVar<int8_t> output) noexcept {
            output.write(dispatch_x(), cast<int8_t>(0));
        };
        auto module = luisa::make_unique<xir::Module>();
        auto *kernel = module->create_kernel();
        kernel->set_block_size(luisa::uint3{256u, 1u, 1u});
        xir::XIRBuilder builder;
        auto *body = kernel->create_body_block();
        builder.set_insertion_point(body);
        auto *source = kernel->create_resource_argument(Type::buffer(Type::of<int8_t>()));
        auto *index = module->create_constant(Type::of<uint32_t>(),
                                              std::array<uint32_t, 1u>{0u}.data());
        auto *value = builder.call(Type::of<int8_t>(), xir::ResourceReadOp::BUFFER_READ,
                                   {source, index});
        auto *sum = builder.call(Type::of<int8_t>(),
                                 xir::ThreadGroupOp::WARP_PREFIX_SUM, {value});
        builder.call(xir::ResourceWriteOp::BUFFER_WRITE, {source, index, sum});
        builder.return_void();
        auto result = compile_dxil_xir(ast.function()->function(), module.get(),
                                       ShaderOption{.enable_cache = false},
                                       make_default_test_target(5u));
        expect(result.succeeded()) << result.format_diagnostics().c_str();
        expect(!result.dxil_container.empty());
        expect(has_feature(result.required_target_features,
                           DxilTargetFeatureMask::WaveOps));
        auto error = luisa::string{};
        expect(validate_dxil_container(
            luisa::span<const std::byte>{result.dxil_container.data(),
                                         result.dxil_container.size()},
            &error))
            << error.c_str();
        expect(!has_diagnostic_containing(result, "HLSL"));
    };
    "dxil_dialect_accepts_bfloat16_arithmetic_and_math"_test = [] {
        // M4d-2: the complete BF16 surface compiles. Every operation widens to
        // binary32, computes there and narrows back once, so the module is a plain
        // i16 payload module that only needs the 16-bit register capability.
        Kernel1D kernel = [](BufferBFloat16 input, BufferBFloat16 output) noexcept {
            auto index = dispatch_x();
            BFloat16 a = input.read(index);
            BFloat16 b = input.read(index + 1u);
            BFloat163 v = make_bfloat163(a, b, a);
            BFloat163 w = make_bfloat163(b, a, b);
            output.write(index, (a + b) * (a - b) / (a + b));
            output.write(index, abs(a) + min(a, b) + max(a, b));
            output.write(index, ite(a < b, a, b));
            output.write(index, cast<bfloat16>(sqrt(abs(a))) +
                                    cast<bfloat16>(rsqrt(abs(b))));
            output.write(index, sin(a) + cos(b) + exp(a) + luisa::compute::log(abs(b)));
            output.write(index, dot(v, w) + length(v) + normalize(v).x + cross(v, w).y);
            output.write(index, reduce_sum(v) + reduce_min(v) + reflect(v, w).z);
            output.write(index, cast<bfloat16>(cast<float>(a)) +
                                    cast<bfloat16>(cast<half>(b)));
            output.write(index, cast<bfloat16>(cast<int>(a)) +
                                    cast<bfloat16>(cast<uint>(b)));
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
        expect(has_feature(result.required_target_features,
                           DxilTargetFeatureMask::Native16Bit))
            << "the software BF16 payload is a 16-bit register, so the module must "
               "advertise that capability";
    };

    "dxil_dialect_rejects_bfloat16_atomics_and_waves"_test = [] {
        // There is no DXIL atomic or wave intrinsic that takes a BF16 payload, so both
        // fail closed with an actionable message instead of being reinterpreted as
        // uint16 (M4d-2).
        Kernel1D ast = [](BufferBFloat16 output) noexcept {
            output.write(dispatch_x(), cast<bfloat16>(0.0f));
        };
        auto module = luisa::make_unique<xir::Module>();
        auto *kernel = module->create_kernel();
        kernel->set_block_size(luisa::uint3{256u, 1u, 1u});
        xir::XIRBuilder builder;
        auto *body = kernel->create_body_block();
        builder.set_insertion_point(body);
        auto *source = kernel->create_resource_argument(Type::buffer(Type::of<bfloat16>()));
        auto *index = module->create_constant(Type::of<uint32_t>(),
                                              std::array<uint32_t, 1u>{0u}.data());
        auto *one = module->create_constant(Type::of<bfloat16>(),
                                            std::array<uint16_t, 1u>{0x3f80u}.data());
        auto indices = std::array<xir::Value *, 1u>{index};
        (void)builder.atomic_fetch_add(
            Type::of<bfloat16>(), source,
            luisa::span<xir::Value *const>{indices.data(), indices.size()}, one);
        builder.return_void();
        auto result = compile_dxil_xir(ast.function()->function(), module.get(),
                                       ShaderOption{.enable_cache = false},
                                       make_default_test_target(5u));
        expect(!result.succeeded());
        expect(has_diagnostic_containing(result, "atomic"))
            << "the rejection must name the atomic operation:\n"
            << result.format_diagnostics().c_str();
        expect(!has_diagnostic_containing(result, "HLSL"));
    };

    "dxil_dialect_widens_bfloat16_wave_collectives"_test = [] {
        // BF16 arithmetic collectives widen the 16-bit payload to binary32, run the
        // f32 wave intrinsic and round-to-nearest-even back to the payload, so the
        // module now compiles and validates (it still needs Native16Bit).
        Kernel1D ast = [](BufferBFloat16 output) noexcept {
            output.write(dispatch_x(), cast<bfloat16>(0.0f));
        };
        auto module = luisa::make_unique<xir::Module>();
        auto *kernel = module->create_kernel();
        kernel->set_block_size(luisa::uint3{256u, 1u, 1u});
        xir::XIRBuilder builder;
        auto *body = kernel->create_body_block();
        builder.set_insertion_point(body);
        auto *source = kernel->create_resource_argument(Type::buffer(Type::of<bfloat16>()));
        auto *index = module->create_constant(Type::of<uint32_t>(),
                                              std::array<uint32_t, 1u>{0u}.data());
        auto *value = builder.call(Type::of<bfloat16>(), xir::ResourceReadOp::BUFFER_READ,
                                   {source, index});
        auto *sum = builder.call(Type::of<bfloat16>(),
                                 xir::ThreadGroupOp::WARP_PREFIX_SUM, {value});
        builder.call(xir::ResourceWriteOp::BUFFER_WRITE, {source, index, sum});
        builder.return_void();
        auto result = compile_dxil_xir(ast.function()->function(), module.get(),
                                       ShaderOption{.enable_cache = false},
                                       make_default_test_target(5u));
        expect(result.succeeded()) << result.format_diagnostics().c_str();
        expect(!result.dxil_container.empty());
        expect(has_feature(result.required_target_features,
                           DxilTargetFeatureMask::Native16Bit));
        auto error = luisa::string{};
        expect(validate_dxil_container(
            luisa::span<const std::byte>{result.dxil_container.data(),
                                         result.dxil_container.size()},
            &error))
            << error.c_str();
        expect(!has_diagnostic_containing(result, "HLSL"));
    };

    "dxil_dialect_rejects_bfloat16_quad_derivatives"_test = [] {
        // D-X6: RASTER_QUAD_DDX/DDY remain float16/float32/float64 only; the
        // software BF16 payload (`i16`) has no `QuadOp` subtraction semantics.
        Kernel1D ast = [](BufferBFloat16 output) noexcept {
            output.write(dispatch_x(), cast<bfloat16>(0.0f));
        };
        auto module = luisa::make_unique<xir::Module>();
        auto *kernel = module->create_kernel();
        kernel->set_block_size(luisa::uint3{256u, 1u, 1u});
        xir::XIRBuilder builder;
        auto *body = kernel->create_body_block();
        builder.set_insertion_point(body);
        auto *source = kernel->create_resource_argument(Type::buffer(Type::of<bfloat16>()));
        auto *index = module->create_constant(Type::of<uint32_t>(),
                                              std::array<uint32_t, 1u>{0u}.data());
        auto *value = builder.call(Type::of<bfloat16>(), xir::ResourceReadOp::BUFFER_READ,
                                   {source, index});
        auto *delta = builder.call(Type::of<bfloat16>(),
                                   xir::ThreadGroupOp::RASTER_QUAD_DDX, {value});
        builder.call(xir::ResourceWriteOp::BUFFER_WRITE, {source, index, delta});
        builder.return_void();
        auto result = compile_dxil_xir(ast.function()->function(), module.get(),
                                       ShaderOption{.enable_cache = false},
                                       make_default_test_target(5u));
        expect(!result.succeeded());
        expect(has_diagnostic_containing(result, "quad derivative operand"))
            << result.format_diagnostics().c_str();
    };

    "dxil_dialect_matrix_element_stays_a_native_float"_test = [] {
        // Luisa has no BF16 matrix type at all (`Type::matrix(n)` is always a binary32
        // matrix), and the dialect's element rule keeps it that way: a matrix must be a
        // *native* DXIL float, never a BF16 software payload (M4d-2).
        auto *matrix_type = Type::matrix(2u);
        expect(matrix_type->element() == Type::of<float>());
        expect(is_dxil_value_type(matrix_type));
    };

    // -----------------------------------------------------------------------
    // 6. The AST entry really emits a validated container
    // -----------------------------------------------------------------------
    "compile_dxil_emits_a_validated_container"_test = [] {
        Kernel1D kernel = [](BufferFloat output) noexcept {
            auto index = dispatch_x();
            output.write(index, 1.0f);
        };
        auto target = make_default_test_target(5u);
        auto result = compile_dxil(kernel.function()->function(),
                                   ShaderOption{.enable_cache = false}, target);
        expect(result.succeeded()) << result.format_diagnostics().c_str();
        expect(static_cast<bool>(result));
        expect(!result.has_errors());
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
        expect(result.codegen_abi_version == kDxilCodegenAbiVersion);
        expect(result.shader_model == target.max_shader_model)
            << "the result must record the emitted shader model";
        expect(result.block_size.x == kernel.function()->function().block_size().x &&
               result.block_size.y == kernel.function()->function().block_size().y &&
               result.block_size.z == kernel.function()->function().block_size().z)
            << "the result must record the emitted block size";
        // Two mandatory properties plus the writable buffer argument.
        expect(result.properties.size() == 3u);
        expect(result.properties[0].type ==
               lc::shader_abi::ShaderVariableType::ConstantValue);
        expect(result.properties[1].type ==
               lc::shader_abi::ShaderVariableType::SamplerHeap);
        expect(result.properties[2].type ==
               lc::shader_abi::ShaderVariableType::RWStructuredBuffer);
        expect(result.properties[2].register_index == 0u);
        // No HLSL text is ever produced by this path.
        expect(!has_diagnostic_containing(result, "HLSL"));
        expect(!has_diagnostic_containing(result, "scaffold"));
    };

    // -----------------------------------------------------------------------
    // 8. Complete contiguous enum coverage of every XIR enum domain
    // -----------------------------------------------------------------------
    "dxil_dialect_classifies_every_alloca_op"_test = [] {
        expect_contiguous_enum_coverage(xir::AllocaOp::LOCAL, xir::AllocaOp::SHARED,
                                        &classify_alloca_op, "AllocaOp");
        expect(classify_alloca_op(xir::AllocaOp::LOCAL).support ==
               DxilDialectSupport::SUPPORTED);
        expect(classify_alloca_op(xir::AllocaOp::SHARED).support ==
               DxilDialectSupport::SUPPORTED);
    };

    "dxil_dialect_classifies_every_arithmetic_op"_test = [] {
        expect_contiguous_enum_coverage(xir::ArithmeticOp::UNARY_MINUS,
                                        xir::ArithmeticOp::EXPECT,
                                        &classify_arithmetic_op, "ArithmeticOp");
        // M2c completes the arithmetic surface: every declared enumerator is now
        // owned by the native profile. The op-level classification is a *support*
        // decision only; the per-shape rules (element type, lane count, exact
        // mixed-dot signature, no binary64 transcendental) live in the dialect
        // validator, so a forged shape is still rejected there.
        for (auto value = static_cast<uint32_t>(xir::ArithmeticOp::UNARY_MINUS);
             value <= static_cast<uint32_t>(xir::ArithmeticOp::DOT4X8_SU); ++value) {
            auto op = static_cast<xir::ArithmeticOp>(value);
            expect(classify_arithmetic_op(op).support == DxilDialectSupport::SUPPORTED)
                << "arithmetic op " << value << " must be in the supported set";
        }
        // Spot checks over the families that used to be deferred, so a regression
        // names the family instead of only the numeric enumerator.
        for (auto op : {xir::ArithmeticOp::ALL,
                        xir::ArithmeticOp::ANY,
                        xir::ArithmeticOp::BINARY_ROTATE_LEFT,
                        xir::ArithmeticOp::BINARY_ROTATE_RIGHT,
                        xir::ArithmeticOp::CLZ,
                        xir::ArithmeticOp::CTZ,
                        xir::ArithmeticOp::POPCOUNT,
                        xir::ArithmeticOp::REVERSE,
                        xir::ArithmeticOp::ISNAN,
                        xir::ArithmeticOp::ISINF,
                        xir::ArithmeticOp::COPYSIGN,
                        xir::ArithmeticOp::CLAMP,
                        xir::ArithmeticOp::SATURATE,
                        xir::ArithmeticOp::LERP,
                        xir::ArithmeticOp::STEP,
                        xir::ArithmeticOp::SMOOTHSTEP,
                        xir::ArithmeticOp::ROUND,
                        xir::ArithmeticOp::RINT,
                        xir::ArithmeticOp::TRUNC,
                        xir::ArithmeticOp::FLOOR,
                        xir::ArithmeticOp::CEIL,
                        xir::ArithmeticOp::FRACT,
                        xir::ArithmeticOp::FMA,
                        xir::ArithmeticOp::SQRT,
                        xir::ArithmeticOp::RSQRT,
                        xir::ArithmeticOp::EXP,
                        xir::ArithmeticOp::EXP2,
                        xir::ArithmeticOp::EXP10,
                        xir::ArithmeticOp::LOG,
                        xir::ArithmeticOp::LOG2,
                        xir::ArithmeticOp::LOG10,
                        xir::ArithmeticOp::POW,
                        xir::ArithmeticOp::POW_INT,
                        xir::ArithmeticOp::ATAN2,
                        xir::ArithmeticOp::SINH,
                        xir::ArithmeticOp::COSH,
                        xir::ArithmeticOp::TANH,
                        xir::ArithmeticOp::ASINH,
                        xir::ArithmeticOp::ACOSH,
                        xir::ArithmeticOp::ATANH,
                        xir::ArithmeticOp::ERF,
                        xir::ArithmeticOp::ERFC,
                        xir::ArithmeticOp::EXPM1,
                        xir::ArithmeticOp::LDEXP,
                        xir::ArithmeticOp::CROSS,
                        xir::ArithmeticOp::DOT,
                        xir::ArithmeticOp::LENGTH,
                        xir::ArithmeticOp::LENGTH_SQUARED,
                        xir::ArithmeticOp::NORMALIZE,
                        xir::ArithmeticOp::FACEFORWARD,
                        xir::ArithmeticOp::REFLECT,
                        xir::ArithmeticOp::REDUCE_SUM,
                        xir::ArithmeticOp::REDUCE_PRODUCT,
                        xir::ArithmeticOp::REDUCE_MIN,
                        xir::ArithmeticOp::REDUCE_MAX,
                        xir::ArithmeticOp::OUTER_PRODUCT,
                        xir::ArithmeticOp::MATRIX_COMP_NEG,
                        xir::ArithmeticOp::MATRIX_COMP_ADD,
                        xir::ArithmeticOp::MATRIX_COMP_SUB,
                        xir::ArithmeticOp::MATRIX_COMP_MUL,
                        xir::ArithmeticOp::MATRIX_COMP_DIV,
                        xir::ArithmeticOp::MATRIX_LINALG_MUL,
                        xir::ArithmeticOp::MATRIX_TRANSPOSE,
                        xir::ArithmeticOp::MATRIX_DETERMINANT,
                        xir::ArithmeticOp::MATRIX_INVERSE,
                        xir::ArithmeticOp::DOT2ADD,
                        xir::ArithmeticOp::DOT4X8,
                        xir::ArithmeticOp::DOT4X8_U,
                        xir::ArithmeticOp::DOT4X8_SU}) {
            expect(classify_arithmetic_op(op).support == DxilDialectSupport::SUPPORTED)
                << "arithmetic op " << static_cast<uint32_t>(op)
                << " belongs to the M2c supported set";
        }
        // An out-of-range enumerator must never inherit a support decision.
        expect(classify_arithmetic_op(
                   static_cast<xir::ArithmeticOp>(
                       static_cast<uint32_t>(xir::ArithmeticOp::EXPECT) + 1u))
                   .support == DxilDialectSupport::UNKNOWN);
        // Cyclic trig (sin/cos of an angle in turns) is portable: DXIL has no 2pi
        // unary form, so every target lowers the same `sin/cos(2*pi*x)` sequence
        // and the dialect must classify all three as supported.
        for (auto op : {xir::ArithmeticOp::SIN_2PI,
                        xir::ArithmeticOp::COS_2PI,
                        xir::ArithmeticOp::SINCOS_2PI,
                        xir::ArithmeticOp::EXPECT}) {
            auto info = classify_arithmetic_op(op);
            expect(info.support == DxilDialectSupport::SUPPORTED);
            expect(info.accepted());
        }
    };

    "dxil_dialect_classifies_every_atomic_op"_test = [] {
        expect_contiguous_enum_coverage(xir::AtomicOp::EXCHANGE, xir::AtomicOp::FETCH_MAX,
                                        &classify_atomic_op, "AtomicOp");
        // M3b: every atomic operation has a DXIL lowering; the type/resource/shader
        // model requirements are per-instruction checks, not op-table rejections.
        for (auto op : {xir::AtomicOp::EXCHANGE, xir::AtomicOp::COMPARE_EXCHANGE,
                        xir::AtomicOp::FETCH_ADD, xir::AtomicOp::FETCH_SUB,
                        xir::AtomicOp::FETCH_AND, xir::AtomicOp::FETCH_OR,
                        xir::AtomicOp::FETCH_XOR, xir::AtomicOp::FETCH_MIN,
                        xir::AtomicOp::FETCH_MAX}) {
            expect(classify_atomic_op(op).support == DxilDialectSupport::SUPPORTED)
                << "atomic op " << static_cast<uint32_t>(op)
                << " belongs to the M3b supported set";
        }
    };

    "dxil_dialect_classifies_every_cast_op"_test = [] {
        expect_contiguous_enum_coverage(xir::CastOp::STATIC_CAST, xir::CastOp::BITWISE_CAST,
                                        &classify_cast_op, "CastOp");
        expect(classify_cast_op(xir::CastOp::STATIC_CAST).support ==
               DxilDialectSupport::SUPPORTED);
        expect(classify_cast_op(xir::CastOp::BITWISE_CAST).support ==
               DxilDialectSupport::SUPPORTED);
    };

    "dxil_dialect_classifies_every_resource_query_op"_test = [] {
        expect_contiguous_enum_coverage(xir::ResourceQueryOp::BUFFER_SIZE,
                                        xir::ResourceQueryOp::LOCAL_DEVICE_ADDRESS,
                                        &classify_resource_query_op, "ResourceQueryOp");
    };

    "dxil_dialect_classifies_every_resource_read_op"_test = [] {
        expect_contiguous_enum_coverage(xir::ResourceReadOp::BUFFER_READ,
                                        xir::ResourceReadOp::COOPERATIVE_VECTOR_NOT_EQUAL,
                                        &classify_resource_read_op, "ResourceReadOp");
        expect(classify_resource_read_op(xir::ResourceReadOp::BUFFER_READ).support ==
               DxilDialectSupport::SUPPORTED);
        expect(classify_resource_read_op(xir::ResourceReadOp::BYTE_BUFFER_READ).support ==
               DxilDialectSupport::SUPPORTED);
        expect(classify_resource_read_op(xir::ResourceReadOp::BUFFER_VOLATILE_READ).support ==
               DxilDialectSupport::SUPPORTED);
               expect(classify_resource_read_op(
                          xir::ResourceReadOp::BYTE_BUFFER_VOLATILE_READ)
                          .support == DxilDialectSupport::SUPPORTED);
        expect(classify_resource_read_op(xir::ResourceReadOp::TEXTURE2D_READ).support ==
               DxilDialectSupport::SUPPORTED);
        // M3a: bindless reads are supported; the target/ABI checks live in the
        // instruction validator, not in the op classification.
        expect(classify_resource_read_op(xir::ResourceReadOp::BINDLESS_BUFFER_READ).support ==
               DxilDialectSupport::SUPPORTED);
        expect(classify_resource_read_op(xir::ResourceReadOp::BINDLESS_TEXTURE2D_READ).support ==
               DxilDialectSupport::SUPPORTED);
        expect(classify_resource_read_op(xir::ResourceReadOp::BINDLESS_TEXTURE3D_READ_LEVEL)
                   .support == DxilDialectSupport::SUPPORTED);
    };

    "dxil_dialect_classifies_every_resource_write_op"_test = [] {
        expect_contiguous_enum_coverage(xir::ResourceWriteOp::BUFFER_WRITE,
                                        xir::ResourceWriteOp::COOPERATIVE_VECTOR_WORKGROUP_STORE,
                                        &classify_resource_write_op, "ResourceWriteOp");
        expect(classify_resource_write_op(xir::ResourceWriteOp::BUFFER_WRITE).support ==
               DxilDialectSupport::SUPPORTED);
        expect(classify_resource_write_op(xir::ResourceWriteOp::BYTE_BUFFER_WRITE).support ==
               DxilDialectSupport::SUPPORTED);
        expect(classify_resource_write_op(xir::ResourceWriteOp::TEXTURE2D_WRITE).support ==
               DxilDialectSupport::SUPPORTED);
        // The runtime has no UAV-capable bindless descriptor ABI: bindless buffer
        // writes stay explicitly rejected (plan 04 §6.3).
        expect(classify_resource_write_op(xir::ResourceWriteOp::BINDLESS_BUFFER_WRITE)
                   .support == DxilDialectSupport::UNSUPPORTED);
        expect(classify_resource_write_op(xir::ResourceWriteOp::BINDLESS_BYTE_BUFFER_WRITE)
                   .support == DxilDialectSupport::UNSUPPORTED);
        // M3c: GPU-authored indirect dispatch records are ordinary structured-word
        // stores on DX (`ExecuteIndirect` consumes the host's `uint` layout).
        expect(classify_resource_write_op(
                   xir::ResourceWriteOp::INDIRECT_DISPATCH_SET_COUNT)
                   .support == DxilDialectSupport::SUPPORTED);
        expect(classify_resource_write_op(
                   xir::ResourceWriteOp::INDIRECT_DISPATCH_SET_KERNEL)
                   .support == DxilDialectSupport::SUPPORTED);
        // Device addresses still have no DXIL pointer contract.
        expect(classify_resource_write_op(xir::ResourceWriteOp::DEVICE_ADDRESS_WRITE)
                   .support == DxilDialectSupport::UNSUPPORTED);
    };

    "dxil_dialect_classifies_every_thread_group_op"_test = [] {
        expect_contiguous_enum_coverage(xir::ThreadGroupOp::SHADER_EXECUTION_REORDER,
                                        xir::ThreadGroupOp::WARP_ROTATE,
                                        &classify_thread_group_op, "ThreadGroupOp");
        // CUDA-only thread-group hardware hints: classify as UNSUPPORTED with a
        // reason naming the op and the CUDA-only boundary.
        for (auto op : {xir::ThreadGroupOp::PREFETCH_L2,
                        xir::ThreadGroupOp::SET_MAX_NREG}) {
            auto info = classify_thread_group_op(op);
            expect(info.support == DxilDialectSupport::UNSUPPORTED);
            expect(!info.accepted());
            expect(info.reason.find(xir::to_string(op)) != luisa::string_view::npos);
            expect(info.reason.find("CUDA-only") != luisa::string_view::npos);
        }
    };

    "dxil_dialect_classifies_every_ray_query_object_read_op"_test = [] {
        expect_contiguous_enum_coverage(
            xir::RayQueryObjectReadOp::RAY_QUERY_OBJECT_WORLD_SPACE_RAY,
            xir::RayQueryObjectReadOp::RAY_QUERY_OBJECT_IS_TERMINATED,
            &classify_ray_query_object_read_op, "RayQueryObjectReadOp");
    };

    "dxil_dialect_classifies_every_ray_query_object_write_op"_test = [] {
        expect_contiguous_enum_coverage(
            xir::RayQueryObjectWriteOp::RAY_QUERY_OBJECT_COMMIT_TRIANGLE,
            xir::RayQueryObjectWriteOp::RAY_QUERY_OBJECT_PROCEED,
            &classify_ray_query_object_write_op, "RayQueryObjectWriteOp");
    };

    "dxil_dialect_classifies_every_autodiff_intrinsic_op"_test = [] {
        expect_contiguous_enum_coverage(
            xir::AutodiffIntrinsicOp::AUTODIFF_REQUIRES_GRADIENT,
            xir::AutodiffIntrinsicOp::AUTODIFF_OUTPUT_GRADIENT,
            &classify_autodiff_intrinsic_op, "AutodiffIntrinsicOp");
        // Autodiff must be lowered before the native handoff: never a no-op.
        expect(classify_autodiff_intrinsic_op(
                   xir::AutodiffIntrinsicOp::AUTODIFF_DETACH)
                   .support == DxilDialectSupport::UNSUPPORTED);
    };

    "dxil_dialect_classifies_every_special_register_tag"_test = [] {
        expect_contiguous_enum_coverage(
            xir::DerivedSpecialRegisterTag::THREAD_ID,
            xir::DerivedSpecialRegisterTag::WARP_LANE_MASK_LT,
            &classify_special_register_tag, "DerivedSpecialRegisterTag");
        for (auto tag : {xir::DerivedSpecialRegisterTag::THREAD_ID,
                         xir::DerivedSpecialRegisterTag::BLOCK_ID,
                         xir::DerivedSpecialRegisterTag::DISPATCH_ID,
                         xir::DerivedSpecialRegisterTag::KERNEL_ID,
                         xir::DerivedSpecialRegisterTag::BLOCK_SIZE,
                         xir::DerivedSpecialRegisterTag::DISPATCH_SIZE}) {
            expect(classify_special_register_tag(tag).support ==
                   DxilDialectSupport::SUPPORTED);
        }
        // M3b: the wave builtins are `dx.op.waveGetLaneIndex`/`waveGetLaneCount`; the
        // `enable_wave_ops` requirement is a target check in the element validator.
        expect(classify_special_register_tag(
                   xir::DerivedSpecialRegisterTag::WARP_LANE_ID)
                   .support == DxilDialectSupport::SUPPORTED);
        expect(classify_special_register_tag(
                   xir::DerivedSpecialRegisterTag::WARP_SIZE)
                   .support == DxilDialectSupport::SUPPORTED);
        expect(classify_special_register_tag(
                   xir::DerivedSpecialRegisterTag::RASTER_OBJECT_ID)
                   .support == DxilDialectSupport::UNSUPPORTED)
            << "raster builtins have no compute entry point";
    };

    "dxil_dialect_classifies_every_instruction_tag"_test = [] {
        expect_contiguous_enum_coverage(xir::DerivedInstructionTag::IF,
                                        xir::DerivedInstructionTag::JOIN,
                                        &classify_instruction_tag, "DerivedInstructionTag");
        for (auto tag : {xir::DerivedInstructionTag::ALLOCA,
                           // M2b: validated aggregate pointer arithmetic and the
                           // trailer-backed direct resource-size queries.
                           xir::DerivedInstructionTag::GEP,
                           xir::DerivedInstructionTag::RESOURCE_QUERY,
                         xir::DerivedInstructionTag::LOAD,
                         xir::DerivedInstructionTag::STORE,
                         xir::DerivedInstructionTag::ARITHMETIC,
                         xir::DerivedInstructionTag::CAST,
                         xir::DerivedInstructionTag::RESOURCE_READ,
                         xir::DerivedInstructionTag::RESOURCE_WRITE,
                         xir::DerivedInstructionTag::BRANCH,
                         xir::DerivedInstructionTag::CONDITIONAL_BRANCH,
                         xir::DerivedInstructionTag::RETURN,
xir::DerivedInstructionTag::UNREACHABLE,
                           xir::DerivedInstructionTag::PHI,
                           // M2a raw CFG: the multi-way branch produced by
                           // `destructure_cfg`, and outlined callables whose
                           // signature/argument ABI the dialect validator checks
                           // instruction by instruction.
                           xir::DerivedInstructionTag::INDEXED_BRANCH,
// M3b: atomics, the thread-group surface (waves, barrier,
                             // quad derivatives, the SER no-op) and the kernel clock.
                             xir::DerivedInstructionTag::ATOMIC,
                             xir::DerivedInstructionTag::THREAD_GROUP,
                             xir::DerivedInstructionTag::CLOCK,
                             // M4a: native printing and debug assertions. Both are
                             // side effects with an exact device-side contract (one
                             // printer record per site), and an assertion aborts the
                             // invocation when `enable_debug_info` is set.
                             xir::DerivedInstructionTag::PRINT,
                             xir::DerivedInstructionTag::ASSERT,
                             xir::DerivedInstructionTag::CALL}) {
              expect(classify_instruction_tag(tag).support == DxilDialectSupport::SUPPORTED)
                  << "instruction tag " << static_cast<uint32_t>(tag)
                  << " belongs to the supported native subset";
          }
        // Structured control flow must be destructured before the handoff.
        for (auto tag : {xir::DerivedInstructionTag::IF,
                         xir::DerivedInstructionTag::SWITCH,
                         xir::DerivedInstructionTag::LOOP,
                         xir::DerivedInstructionTag::SIMPLE_LOOP,
                         xir::DerivedInstructionTag::BREAK,
                         xir::DerivedInstructionTag::CONTINUE,
                         xir::DerivedInstructionTag::RAY_QUERY_LOOP,
xir::DerivedInstructionTag::AUTODIFF_SCOPE,
                           xir::DerivedInstructionTag::AUTODIFF_INTRINSIC,
                           xir::DerivedInstructionTag::AWAIT,
                           xir::DerivedInstructionTag::ASYNC,
                           xir::DerivedInstructionTag::SPAWN,
                           xir::DerivedInstructionTag::JOIN}) {
              auto info = classify_instruction_tag(tag);
            expect(info.support == DxilDialectSupport::UNSUPPORTED);
            expect(!info.reason.empty()) << "a rejection must be actionable";
        }
// ASSUME is the only documented semantic no-op.
          expect(classify_instruction_tag(xir::DerivedInstructionTag::ASSUME).support ==
                 DxilDialectSupport::SEMANTIC_NO_OP);
          // M4a: assertions are supported in both modes; the release policy is a
          // lowering decision, not a support decision.
          expect(classify_instruction_tag(xir::DerivedInstructionTag::ASSERT).support ==
                 DxilDialectSupport::SUPPORTED);
          expect(classify_instruction_tag(xir::DerivedInstructionTag::PRINT).support ==
                 DxilDialectSupport::SUPPORTED);
          // A debug break has no device-side contract at all, so it stays rejected
          // with an actionable reason.
          auto debug_break =
              classify_instruction_tag(xir::DerivedInstructionTag::DEBUG_BREAK);
          expect(debug_break.support == DxilDialectSupport::UNSUPPORTED)
              << "a debug break has no DXIL instruction contract";
          expect(!debug_break.reason.empty());
      };

    // -----------------------------------------------------------------------
    // 9. AST/XIR ABI mismatch matrix
    // -----------------------------------------------------------------------
    "dxil_xir_kernel_abi_rejects_null_module"_test = [] {
        Kernel1D kernel = [](BufferFloat output) noexcept {
            output.write(dispatch_x(), 1.0f);
        };
        auto abi = validate_dxil_xir_kernel_abi(kernel.function()->function(), nullptr);
        expect(!abi.succeeded());
        expect(abi.status == DxilXirKernelAbiStatus::NULL_MODULE);
        expect(!abi.diagnostic.empty());
    };

    "dxil_xir_kernel_abi_rejects_non_kernel_function"_test = [] {
        Callable<float(float)> callable = [](Float x) noexcept {
            return x + 1.0f;
        };
        auto module = make_minimal_kernel_module(k_ast_block_size);
        auto abi = validate_dxil_xir_kernel_abi(callable.function(), module.get());
        expect(!abi.succeeded());
        expect(abi.status == DxilXirKernelAbiStatus::AST_FUNCTION_IS_NOT_A_KERNEL);
    };

    "dxil_xir_kernel_abi_rejects_missing_kernel_definition"_test = [] {
        Kernel1D kernel = [](BufferFloat output) noexcept {
            output.write(dispatch_x(), 1.0f);
        };
        auto module = luisa::make_unique<xir::Module>();
        auto abi = validate_dxil_xir_kernel_abi(kernel.function()->function(), module.get());
        expect(!abi.succeeded());
        expect(abi.status == DxilXirKernelAbiStatus::KERNEL_DEFINITION_COUNT_MISMATCH);
        expect(abi.diagnostic.find("exactly one") != luisa::string::npos);
    };

    "dxil_xir_kernel_abi_rejects_block_size_mismatch"_test = [] {
        Kernel1D kernel = [](BufferFloat output) noexcept {
            output.write(dispatch_x(), 1.0f);
        };
        auto module = make_minimal_kernel_module(luisa::make_uint3(128u, 1u, 1u));
        auto abi = validate_dxil_xir_kernel_abi(kernel.function()->function(), module.get());
        expect(!abi.succeeded());
        expect(abi.status == DxilXirKernelAbiStatus::BLOCK_SIZE_MISMATCH);
        expect(abi.diagnostic.find("block size") != luisa::string::npos);
    };

    "dxil_xir_kernel_abi_rejects_argument_mismatches"_test = [] {
        // Argument count: the XIR kernel has no argument at all.
        Kernel1D count_kernel = [](BufferFloat output, Float scale) noexcept {
            output.write(dispatch_x(), scale);
        };
        auto count_module = make_minimal_kernel_module(k_ast_block_size, false);
        auto count_abi = validate_dxil_xir_kernel_abi(count_kernel.function()->function(),
                                                     count_module.get());
        expect(!count_abi.succeeded());
        expect(count_abi.status == DxilXirKernelAbiStatus::ARGUMENT_COUNT_MISMATCH);

        // Argument type: the XIR kernel takes a uint buffer, the AST a float one.
        Kernel1D type_kernel = [](BufferFloat output) noexcept {
            output.write(dispatch_x(), 1.0f);
        };
        auto type_module = luisa::make_unique<xir::Module>();
        auto *type_xir_kernel = type_module->create_kernel();
        type_xir_kernel->set_block_size(k_ast_block_size);
        (void)type_xir_kernel->create_resource_argument(Type::buffer(Type::of<uint32_t>()));
        auto *type_body = type_xir_kernel->create_body_block();
        {
            xir::XIRBuilder builder;
            builder.set_insertion_point(type_body);
            builder.return_void();
        }
        auto type_abi = validate_dxil_xir_kernel_abi(type_kernel.function()->function(),
                                                    type_module.get());
        expect(!type_abi.succeeded());
        expect(type_abi.status == DxilXirKernelAbiStatus::ARGUMENT_TYPE_MISMATCH);
        expect(type_abi.argument_index == 0u);

        // Argument kind: the AST kernel takes a value argument while the XIR
        // kernel declares a reference argument of the same type.
        Kernel1D scalar_kernel = [](BufferFloat output, Float scale) noexcept {
            output.write(dispatch_x(), scale);
        };
        auto kind_module = luisa::make_unique<xir::Module>();
        auto *kind_xir_kernel = kind_module->create_kernel();
        kind_xir_kernel->set_block_size(k_ast_block_size);
        (void)kind_xir_kernel->create_resource_argument(Type::buffer(Type::of<float>()));
        (void)kind_xir_kernel->create_reference_argument(Type::of<float>());
        auto *kind_body = kind_xir_kernel->create_body_block();
        {
            xir::XIRBuilder builder;
            builder.set_insertion_point(kind_body);
            builder.return_void();
        }
        auto kind_abi = validate_dxil_xir_kernel_abi(scalar_kernel.function()->function(),
                                                    kind_module.get());
        expect(!kind_abi.succeeded());
        expect(kind_abi.status == DxilXirKernelAbiStatus::ARGUMENT_KIND_MISMATCH);
        expect(kind_abi.argument_index == 1u);
        expect(kind_abi.diagnostic.find("kind") != luisa::string::npos);
    };

    // -----------------------------------------------------------------------
    // 9b. M3c: the opaque `IndirectDispatchBuffer` kernel argument
    // -----------------------------------------------------------------------
    "dxil_xir_kernel_abi_accepts_indirect_dispatch_buffer_argument"_test = [] {
        Kernel1D ast = [](Var<IndirectDispatchBuffer> dispatch_buffer) noexcept {
            dispatch_buffer.set_dispatch_count(1u);
        };
        auto module = luisa::make_unique<xir::Module>();
        auto *kernel = module->create_kernel();
        kernel->set_block_size(k_ast_block_size);
        // XIR models the opaque handle as a reference argument (there is no
        // resource argument tag for a custom type).
        (void)kernel->create_reference_argument(Type::of<IndirectDispatchBuffer>());
        auto *body = kernel->create_body_block();
        {
            xir::XIRBuilder builder;
            builder.set_insertion_point(body);
            builder.return_void();
        }
        auto abi = validate_dxil_xir_kernel_abi(ast.function()->function(),
                                                module.get());
        expect(abi.succeeded()) << abi.diagnostic;
    };

    "dxil_dialect_accepts_the_indirect_dispatch_record_surface"_test = [] {
        auto module = make_indirect_dispatch_module(true);
        auto result = validate_dxil_xir_dialect(module.get(),
                                                make_default_test_target(5u), false);
        expect(result.succeeded()) << format_dialect_diagnostics(result);
    };

    "dxil_dialect_rejects_non_indirect_custom_kernel_argument"_test = [] {
        auto module = luisa::make_unique<xir::Module>();
        auto *kernel = module->create_kernel();
        kernel->set_block_size(k_ast_block_size);
        (void)kernel->create_reference_argument(
            Type::custom("LC_NotAnIndirectDispatchBuffer"));
        auto *body = kernel->create_body_block();
        {
            xir::XIRBuilder builder;
            builder.set_insertion_point(body);
            builder.return_void();
        }
        auto result = validate_dxil_xir_dialect(module.get(),
                                                make_default_test_target(5u), false);
        expect(!result.succeeded())
            << "every other custom type has no kernel-entry-point contract";
        expect(format_dialect_diagnostics(result).find(
                   "LC_IndirectDispatchBuffer") != luisa::string::npos)
            << "the rejection must name the one accepted opaque type";
    };

    "dxil_dialect_rejects_malformed_indirect_dispatch_writes"_test = [] {
        // The base operand must be the opaque dispatch buffer.
        auto wrong_base = make_indirect_dispatch_module(false);
        auto wrong_base_result = validate_dxil_xir_dialect(
            wrong_base.get(), make_default_test_target(5u), false);
        expect(!wrong_base_result.succeeded())
            << "a plain buffer is not a dispatch-record buffer";
        expect(format_dialect_diagnostics(wrong_base_result).find(
                   "LC_IndirectDispatchBuffer") != luisa::string::npos);

        // A record write needs exactly five operands. Whole-module XIR
        // verification owns the arity rule (`ResourceWriteOp` shapes), so the
        // rejection may arrive from that earlier phase; either way the module must
        // never reach codegen.
        auto wrong_arity = make_indirect_dispatch_module(true, 4u);
        auto wrong_arity_result = validate_dxil_xir_dialect(
            wrong_arity.get(), make_default_test_target(5u), false);
        expect(!wrong_arity_result.succeeded())
            << "an indirect record write has a fixed operand count";
        expect(format_dialect_diagnostics(wrong_arity_result).find("operand") !=
               luisa::string::npos)
            << "the rejection must name the offending operand list";
    };

// -----------------------------------------------------------------------
  // 9b. M4a: native printing and debug assertions
  // -----------------------------------------------------------------------
  "dxil_dialect_accepts_well_formed_print_sites"_test = [] {
      // A documented numeric operand pack: scalars and a vector.
      auto module = make_kernel_module(
          [](xir::Module &module, xir::KernelFunction &, xir::XIRBuilder &builder) noexcept {
              auto seven = uint32_t{7u};
              auto one_half = 1.5f;
              auto yes = true;
              auto *u = module.create_constant(Type::of<uint32_t>(), &seven);
              auto *f = module.create_constant(Type::of<float>(), &one_half);
              auto *b = module.create_constant(Type::of<bool>(), &yes);
              auto *v = builder.call(Type::of<uint2>(), xir::ArithmeticOp::AGGREGATE, {u, u});
              builder.print("{}, {}, {}, ({}, {})", {u, f, b, v});
          });
      auto result = validate_dxil_xir_dialect(module.get(), make_default_test_target(5u), false);
      expect(result.succeeded()) << format_dialect_diagnostics(result);
  };

  "dxil_dialect_accepts_a_zero_operand_print_site"_test = [] {
      // The argument pack of a literal message is an empty structure: the record is
      // still `align16(max(4, struct_alignment) + 0)` bytes.
      auto module = make_kernel_module(
          [](xir::Module &, xir::KernelFunction &, xir::XIRBuilder &builder) noexcept {
              builder.print("hello from the device",
                            luisa::span<xir::Value *const>{});
          });
      auto result = validate_dxil_xir_dialect(module.get(), make_default_test_target(5u), false);
      expect(result.succeeded()) << format_dialect_diagnostics(result);
  };

  "dxil_dialect_rejects_unrepresentable_print_operands"_test = [] {
      // A resource handle is not a printable value: it has no payload layout.
      auto module = make_kernel_module(
          [](xir::Module &, xir::KernelFunction &kernel, xir::XIRBuilder &builder) noexcept {
              auto *buffer = kernel.create_resource_argument(Type::buffer(Type::of<float>()));
              builder.print("{}", {buffer});
          });
      auto result = validate_dxil_xir_dialect(module.get(), make_default_test_target(5u), false);
      expect(!result.succeeded()) << "a resource operand must be rejected";
      auto text = format_dialect_diagnostics(result);
      expect(text.find("print operand") != luisa::string::npos ||
             text.find("Operation: 'print'") != luisa::string::npos)
          << "the rejection must name the print instruction or operand, got:\n"
          << text;
  };

  "dxil_dialect_rejects_a_print_record_larger_than_the_payload"_test = [] {
      // One record per site, so a payload over the 1 MiB capacity can never be
      // decoded: `70000 x float4` is 1,120,000 bytes.
      auto module = make_kernel_module(
          [](xir::Module &, xir::KernelFunction &, xir::XIRBuilder &builder) noexcept {
              auto *big_array = Type::array(Type::of<float4>(), 70000u);
              auto *local = builder.alloca_local(big_array);
              auto *value = builder.load(big_array, local);
              builder.print("{}", {value});
          });
      auto result = validate_dxil_xir_dialect(module.get(), make_default_test_target(5u), false);
      expect(!result.succeeded()) << "an oversized print payload must be rejected";
      auto text = format_dialect_diagnostics(result);
      expect(text.find("printer") != luisa::string::npos ||
             text.find("print record") != luisa::string::npos)
          << "the rejection must name the printer payload, got:\n"
          << text;
  };

  "dxil_dialect_validates_assertion_conditions_in_both_modes"_test = [] {
      auto valid = make_kernel_module(
          [](xir::Module &module, xir::KernelFunction &, xir::XIRBuilder &builder) noexcept {
              auto yes = true;
              auto *condition = module.create_constant(Type::of<bool>(), &yes);
              builder.assert_(condition, "counter must not overflow");
          });
      // Debug: the assertion is emitted (checked, reported, aborts the invocation).
      auto debug_result = validate_dxil_xir_dialect(valid.get(),
                                                    make_default_test_target(5u), false);
      expect(debug_result.succeeded()) << format_dialect_diagnostics(debug_result);
      // Release: the same instruction is the documented no-op, but it is still
      // well-formed and therefore still accepted.
      auto release_result = validate_dxil_xir_dialect(valid.get(),
                                                      make_default_test_target(5u), true);
      expect(release_result.succeeded()) << format_dialect_diagnostics(release_result);

      // A non-`bool` condition is malformed XIR and must be rejected in *both* modes:
      // the release lowering policy never makes an invalid instruction legal.
      auto invalid = make_kernel_module(
          [](xir::Module &module, xir::KernelFunction &, xir::XIRBuilder &builder) noexcept {
              auto one = uint32_t{1u};
              auto *condition = module.create_constant(Type::of<uint32_t>(), &one);
              builder.assert_(condition);
          });
      for (auto release : {false, true}) {
          auto result = validate_dxil_xir_dialect(invalid.get(),
                                                  make_default_test_target(5u), release);
          expect(!result.succeeded()) << "a non-bool assertion condition must be rejected";
          auto text = format_dialect_diagnostics(result);
          expect(text.find("scalar bool") != luisa::string::npos ||
                 text.find("Operation: 'assert'") != luisa::string::npos)
              << "the rejection must name the assertion condition requirement, got:\n"
              << text;
      }
  };

  // -----------------------------------------------------------------------
  // 10. Exact-XIR raw-CFG handoff rejection
  // -----------------------------------------------------------------------
    "compile_dxil_xir_rejects_structured_if_terminator"_test = [] {
        Kernel1D ast = [](BufferFloat output) noexcept {
            auto index = dispatch_x();
            $if(index != 0u) {
                output.write(index, 1.0f);
            };
        };
        auto module = make_structured_if_module();
        auto result = compile_dxil_xir(ast.function()->function(), module.get(),
                                       ShaderOption{.enable_cache = false},
                                       make_default_test_target(5u));
        expect(!result.succeeded());
        expect(result.dxil_container.empty());
        expect(has_diagnostic_containing(result, "structured control flow"))
            << "the rejection must name the raw-CFG handoff contract";
        expect(has_diagnostic_containing(result, "destructure_cfg"))
            << "the rejection must name the pass that has to run first";
        // No container is produced for a rejected module.
        expect(result.validation_count == 0u);
    };

    // -----------------------------------------------------------------------
    // 11. Unused definitions and orphan blocks
    // -----------------------------------------------------------------------
    "compile_dxil_xir_ignores_valid_unused_definitions"_test = [] {
        Kernel1D ast = [](BufferFloat output) noexcept {
            output.write(dispatch_x(), 1.0f);
        };
        auto module = make_kernel_with_unused_definition(true);
        auto result = compile_dxil_xir(ast.function()->function(), module.get(),
                                       ShaderOption{.enable_cache = false},
                                       make_default_test_target(5u));
        expect(result.succeeded()) << result.format_diagnostics().c_str();
        // Only ConstantValue, SamplerHeap and the writable kernel buffer are
        // described: the unused callable creates no descriptor at all.
        expect(result.properties.size() == 3u);
        expect(result.properties[2].type ==
               lc::shader_abi::ShaderVariableType::RWStructuredBuffer);
        expect(validate_dxil_container(
            luisa::span<const std::byte>{result.dxil_container.data(),
                                         result.dxil_container.size()}));
    };

    "compile_dxil_xir_rejects_invalid_unused_definitions"_test = [] {
        Kernel1D ast = [](BufferFloat output) noexcept {
            output.write(dispatch_x(), 1.0f);
        };
        // The same fixture, but the unused callable owns an unterminated block:
        // whole-module generic verification must still catch it.
        auto module = make_kernel_with_unused_definition(false);
        auto result = compile_dxil_xir(ast.function()->function(), module.get(),
                                       ShaderOption{.enable_cache = false},
                                       make_default_test_target(5u));
        expect(!result.succeeded());
        expect(result.dxil_container.empty());
        expect(has_diagnostic_containing(result, "verification"))
            << "the failure must be attributed to whole-module verification";
    };

    // -----------------------------------------------------------------------
    // 7. Reusable container helpers
    // -----------------------------------------------------------------------
    "dxil_container_helpers_are_strict_and_throw_free"_test = [] {
        std::array<std::byte, 4u> four_cc{
            static_cast<std::byte>('D'),
            static_cast<std::byte>('X'),
            static_cast<std::byte>('B'),
            static_cast<std::byte>('C')};
        expect(is_dxbc_container(luisa::span<const std::byte>{four_cc.data(), four_cc.size()}));
        expect(!is_dxbc_container(luisa::span<const std::byte>{four_cc.data(), 3u}));

        // An empty container must fail cleanly, with no external validator and
        // no exception escaping the public facade.
        auto empty = luisa::span<const std::byte>{};
        expect(!is_dxbc_container(empty));
        auto error = luisa::string{};
        expect(!validate_dxil_container(empty, &error));
        expect(!error.empty()) << "validation of an empty container must explain why";
        error.clear();
        auto text = disassemble_dxil_container(empty, &error);
        expect(text.empty());
        expect(!error.empty()) << "disassembly of an empty container must explain why";
    };

    return 0;
}
