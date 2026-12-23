// Cross-layer tests for native XIR-to-SPIR-V handoff boundaries that must be
// rejected before the emitter mutates a SPIR-V module.

#include "ut/ut.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

#include <spirv-tools/libspirv.hpp>
#include <spirv/unified1/GLSL.std.450.h>

#include <luisa/ast/type.h>
#include <luisa/dsl/sugar.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/module.h>
#include <luisa/xir/verifier.h>
#include <luisa/core/stl/optional.h>
#include <luisa/core/stl/string.h>

#include "spirv_codegen/atomic_buffer_plan.h"
#include "spirv_codegen/atomic_target_contract.h"
#include "spirv_codegen/call_graph_validation.h"
#include "spirv_codegen/dialect.h"
#include "spirv_codegen/entry.h"
#include "spirv_codegen/kernel_argument_layout.h"
#include "spirv_codegen/texture_sampling.h"

using namespace luisa;
using namespace luisa::compute;
using namespace luisa::compute::xir;
using namespace boost::ut;
using namespace boost::ut::literals;

namespace {

[[nodiscard]] bool has_instruction_diagnostic(
    const lc::spirv::SpirvXIRDialectValidationResult &validation,
    const Instruction *instruction,
    luisa::string_view needle) noexcept {
    for (auto &&diagnostic : validation.diagnostics) {
        if (diagnostic.instruction == instruction &&
            diagnostic.message.find(needle) != luisa::string::npos) {
            return true;
        }
    }
    return false;
}

void set_environment_variable(const char *name,
                              const char *value) noexcept {
#ifdef _WIN32
    _putenv_s(name, value == nullptr ? "" : value);
#else
    if (value == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, value, 1);
    }
#endif
}

class ScopedEnvironmentVariable {
private:
    const char *_name;
    luisa::optional<std::string> _previous;

public:
    ScopedEnvironmentVariable(const char *name,
                              const char *value) noexcept
        : _name{name} {
        if (auto previous = std::getenv(name)) {
            _previous.emplace(previous);
        }
        set_environment_variable(name, value);
    }
    ~ScopedEnvironmentVariable() noexcept {
        set_environment_variable(
            _name, _previous ? _previous->c_str() : nullptr);
    }
    ScopedEnvironmentVariable(
        const ScopedEnvironmentVariable &) = delete;
    ScopedEnvironmentVariable &operator=(
        const ScopedEnvironmentVariable &) = delete;
};

[[nodiscard]] std::string decode_spirv_literal_string(
    const std::vector<uint32_t> &words, size_t begin,
    size_t end) {
    std::string text;
    for (auto index = begin; index < end; ++index) {
        auto word = words[index];
        for (auto byte = 0u; byte < 4u; ++byte) {
            auto c = static_cast<char>((word >> (byte * 8u)) & 0xffu);
            if (c == '\0') { return text; }
            text.push_back(c);
        }
    }
    return text;
}

[[nodiscard]] bool has_exact_f64_glsl_sqrt(
    const std::vector<uint32_t> &words) {
    std::unordered_set<uint32_t> f64_types;
    std::unordered_set<uint32_t> glsl450_imports;
    for (auto offset = size_t{5u}; offset < words.size();) {
        auto word_count = static_cast<size_t>(words[offset] >> 16u);
        if (word_count == 0u || word_count > words.size() - offset) {
            return false;
        }
        auto op = static_cast<spv::Op>(words[offset] & 0xffffu);
        if (op == spv::Op::OpTypeFloat && word_count == 3u &&
            words[offset + 2u] == 64u) {
            f64_types.emplace(words[offset + 1u]);
        } else if (op == spv::Op::OpExtInstImport &&
                   word_count >= 3u &&
                   decode_spirv_literal_string(
                       words, offset + 2u,
                       offset + word_count) == "GLSL.std.450") {
            glsl450_imports.emplace(words[offset + 1u]);
        }
        offset += word_count;
    }
    for (auto offset = size_t{5u}; offset < words.size();) {
        auto word_count = static_cast<size_t>(words[offset] >> 16u);
        if (word_count == 0u || word_count > words.size() - offset) {
            return false;
        }
        auto op = static_cast<spv::Op>(words[offset] & 0xffffu);
        if (op == spv::Op::OpExtInst && word_count >= 6u &&
            f64_types.contains(words[offset + 1u]) &&
            glsl450_imports.contains(words[offset + 3u]) &&
            words[offset + 4u] ==
                static_cast<uint32_t>(GLSLstd450Sqrt)) {
            return true;
        }
        offset += word_count;
    }
    return false;
}

[[nodiscard]] bool has_spirv_opcode(
    const std::vector<uint32_t> &words, spv::Op opcode) {
    for (auto offset = size_t{5u}; offset < words.size();) {
        auto word_count = static_cast<size_t>(words[offset] >> 16u);
        if (word_count == 0u || word_count > words.size() - offset) {
            return false;
        }
        if ((words[offset] & 0xffffu) == static_cast<uint32_t>(opcode)) {
            return true;
        }
        offset += word_count;
    }
    return false;
}

[[nodiscard]] bool has_spirv_capability(
    const std::vector<uint32_t> &words, spv::Capability capability) {
    for (auto offset = size_t{5u}; offset < words.size();) {
        auto word_count = static_cast<size_t>(words[offset] >> 16u);
        if (word_count == 0u || word_count > words.size() - offset) { return false; }
        if (static_cast<spv::Op>(words[offset] & 0xffffu) == spv::Op::OpCapability &&
            word_count == 2u &&
            words[offset + 1u] == static_cast<uint32_t>(capability)) {
            return true;
        }
        offset += word_count;
    }
    return false;
}

[[nodiscard]] bool has_spirv_extension(
    const std::vector<uint32_t> &words, std::string_view name) {
    for (auto offset = size_t{5u}; offset < words.size();) {
        auto word_count = static_cast<size_t>(words[offset] >> 16u);
        if (word_count == 0u || word_count > words.size() - offset) { return false; }
        if (static_cast<spv::Op>(words[offset] & 0xffffu) == spv::Op::OpExtension &&
            word_count >= 2u &&
            decode_spirv_literal_string(words, offset + 1u, offset + word_count) == name) {
            return true;
        }
        offset += word_count;
    }
    return false;
}

[[nodiscard]] bool has_spirv_vector_component_count(
    const std::vector<uint32_t> &words, uint32_t component_count) {
    for (auto offset = size_t{5u}; offset < words.size();) {
        auto word_count = static_cast<size_t>(words[offset] >> 16u);
        if (word_count == 0u || word_count > words.size() - offset) { return false; }
        if (static_cast<spv::Op>(words[offset] & 0xffffu) == spv::Op::OpTypeVector &&
            word_count == 4u && words[offset + 3u] == component_count) {
            return true;
        }
        offset += word_count;
    }
    return false;
}

[[nodiscard]] bool validates_spirv_vulkan_1_2(
    const std::vector<uint32_t> &words, std::string &diagnostics) {
    spvtools::SpirvTools tools{SPV_ENV_VULKAN_1_2};
    diagnostics.clear();
    tools.SetMessageConsumer(
        [&diagnostics](spv_message_level_t, const char *, const spv_position_t &,
                        const char *message) {
            if (!diagnostics.empty()) { diagnostics.push_back('\n'); }
            diagnostics.append(message);
        });
    return tools.Validate(words.data(), words.size());
}

[[nodiscard]] std::optional<uint32_t> resolve_spirv_int32_constant(
    const std::vector<uint32_t> &words, uint32_t id) {
    std::unordered_set<uint32_t> int32_types;
    for (auto offset = size_t{5u}; offset < words.size();) {
        auto word_count = static_cast<size_t>(words[offset] >> 16u);
        if (word_count == 0u || word_count > words.size() - offset) { return std::nullopt; }
        auto op = static_cast<spv::Op>(words[offset] & 0xffffu);
        if (op == spv::Op::OpTypeInt && word_count == 4u && words[offset + 2u] == 32u) {
            int32_types.emplace(words[offset + 1u]);
        }
        offset += word_count;
    }
    for (auto offset = size_t{5u}; offset < words.size();) {
        auto word_count = static_cast<size_t>(words[offset] >> 16u);
        if (word_count == 0u || word_count > words.size() - offset) { return std::nullopt; }
        auto op = static_cast<spv::Op>(words[offset] & 0xffffu);
        if (op == spv::Op::OpConstant && word_count == 4u &&
            int32_types.contains(words[offset + 1u]) && words[offset + 2u] == id) {
            return words[offset + 3u];
        }
        offset += word_count;
    }
    return std::nullopt;
}

struct CoopVectorMatrixMulMaskFacts {
    bool found{false};
    bool valid_shape{false};
    uint32_t mask{0u};
};

[[nodiscard]] CoopVectorMatrixMulMaskFacts inspect_coop_vector_matrix_mul_mask(
    const std::vector<uint32_t> &words, spv::Op opcode) {
    CoopVectorMatrixMulMaskFacts facts;
    auto mul_add = opcode == spv::Op::OpCooperativeVectorMatrixMulAddEXT;
    auto base_words = mul_add ? size_t{7u} : size_t{6u};
    for (auto offset = size_t{5u}; offset < words.size();) {
        auto word_count = static_cast<size_t>(words[offset] >> 16u);
        if (word_count == 0u || word_count > words.size() - offset) { break; }
        if (static_cast<spv::Op>(words[offset] & 0xffffu) == opcode) {
            facts.found = true;
            if (word_count == base_words) {
                facts.valid_shape = true;
                facts.mask = 0u;
            } else if (word_count == base_words + 1u) {
                facts.valid_shape = true;
                facts.mask = words[offset + base_words];
            }
            break;
        }
        offset += word_count;
    }
    return facts;
}

struct CoopVectorAccumulateFacts {
    bool found{false};
    size_t word_count{0u};
    std::optional<uint32_t> layout_constant;
};

[[nodiscard]] CoopVectorAccumulateFacts inspect_coop_vector_accumulate_ext(
    const std::vector<uint32_t> &words) {
    CoopVectorAccumulateFacts facts;
    for (auto offset = size_t{5u}; offset < words.size();) {
        auto word_count = static_cast<size_t>(words[offset] >> 16u);
        if (word_count == 0u || word_count > words.size() - offset) { break; }
        if (static_cast<spv::Op>(words[offset] & 0xffffu) ==
            spv::Op::OpCooperativeVectorMatrixAccumulateEXT) {
            facts.found = true;
            facts.word_count = word_count;
            if (word_count >= 4u) {
                facts.layout_constant = resolve_spirv_int32_constant(words, words[offset + 3u]);
            }
            break;
        }
        offset += word_count;
    }
    return facts;
}

void expect_no_nv_cooperative_vector(
    const std::vector<uint32_t> &words) {
    expect(!has_spirv_opcode(words, spv::Op::OpTypeCooperativeVectorNV));
    expect(!has_spirv_opcode(words, spv::Op::OpCooperativeVectorLoadNV));
    expect(!has_spirv_opcode(words, spv::Op::OpCooperativeVectorStoreNV));
    expect(!has_spirv_opcode(words, spv::Op::OpCooperativeVectorMatrixMulNV));
    expect(!has_spirv_opcode(words, spv::Op::OpCooperativeVectorMatrixMulAddNV));
    expect(!has_spirv_opcode(words, spv::Op::OpCooperativeVectorOuterProductAccumulateNV));
    expect(!has_spirv_opcode(words, spv::Op::OpCooperativeVectorReduceSumAccumulateNV));
    expect(!has_spirv_capability(words, spv::Capability::CooperativeVectorNV));
    expect(!has_spirv_capability(words, spv::Capability::CooperativeVectorTrainingNV));
    expect(!has_spirv_extension(words, "SPV_NV_cooperative_vector"));
}

[[nodiscard]] lc::spirv::SpirvAtomicBufferModulePlan
plan_atomic_buffers(
    const Module &module,
    const lc::spirv::SpirvTargetFeatures *features) noexcept {
    auto graph = lc::spirv::validate_spirv_reachable_call_graph(
        &module);
    expect(graph.succeeded());
    return lc::spirv::plan_spirv_atomic_buffers(
        luisa::span<const xir::Function *const>{
            graph.functions_post_order.data(),
            graph.functions_post_order.size()},
        {.target_features = features});
}

[[nodiscard]] lc::spirv::SpirvAtomicTargetContractResult
validate_atomic_target(
    const Module &module,
    const lc::spirv::SpirvTargetFeatures &features) noexcept {
    auto graph = lc::spirv::validate_spirv_reachable_call_graph(
        &module);
    expect(graph.succeeded());
    return lc::spirv::validate_spirv_atomic_target_contract(
        luisa::span<const xir::Function *const>{
            graph.functions_post_order.data(),
            graph.functions_post_order.size()},
        features);
}

[[nodiscard]] const Type *make_bool_int64_atomic_element() noexcept {
    return Type::structure(
        {Type::of<bool>(), Type::of<int64_t>()});
}

[[nodiscard]] const Type *make_float_int64_atomic_element() noexcept {
    return Type::structure(
        {Type::of<float>(), Type::of<int64_t>()});
}

}// namespace

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char **>(argv));

    "spirv_texture_sample_operation_shapes_are_exhaustive"_test = [] {
        enum class ExpectedLod : uint8_t {
            IMPLICIT,
            EXPLICIT,
            GRADIENT,
            GRADIENT_WITH_MIN_LOD,
        };
        struct ExpectedShape {
            ResourceQueryOp op;
            bool direct;
            bool is_2d;
            ExpectedLod lod;
            bool configured_sampler;
        };
        constexpr std::array cases{
            ExpectedShape{ResourceQueryOp::TEXTURE2D_SAMPLE, true, true,
                          ExpectedLod::IMPLICIT, true},
            ExpectedShape{ResourceQueryOp::TEXTURE2D_SAMPLE_LEVEL, true, true,
                          ExpectedLod::EXPLICIT, true},
            ExpectedShape{ResourceQueryOp::TEXTURE2D_SAMPLE_GRAD, true, true,
                          ExpectedLod::GRADIENT, true},
            ExpectedShape{ResourceQueryOp::TEXTURE2D_SAMPLE_GRAD_LEVEL, true,
                          true, ExpectedLod::GRADIENT_WITH_MIN_LOD, true},
            ExpectedShape{ResourceQueryOp::TEXTURE3D_SAMPLE, true, false,
                          ExpectedLod::IMPLICIT, true},
            ExpectedShape{ResourceQueryOp::TEXTURE3D_SAMPLE_LEVEL, true, false,
                          ExpectedLod::EXPLICIT, true},
            ExpectedShape{ResourceQueryOp::TEXTURE3D_SAMPLE_GRAD, true, false,
                          ExpectedLod::GRADIENT, true},
            ExpectedShape{ResourceQueryOp::TEXTURE3D_SAMPLE_GRAD_LEVEL, true,
                          false, ExpectedLod::GRADIENT_WITH_MIN_LOD, true},

            ExpectedShape{ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE, false,
                          true, ExpectedLod::IMPLICIT, false},
            ExpectedShape{ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_LEVEL,
                          false, true, ExpectedLod::EXPLICIT, false},
            ExpectedShape{ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD,
                          false, true, ExpectedLod::GRADIENT, false},
            ExpectedShape{
                ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD_LEVEL, false,
                true, ExpectedLod::GRADIENT_WITH_MIN_LOD, false},
            ExpectedShape{ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE, false,
                          false, ExpectedLod::IMPLICIT, false},
            ExpectedShape{ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_LEVEL,
                          false, false, ExpectedLod::EXPLICIT, false},
            ExpectedShape{ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD,
                          false, false, ExpectedLod::GRADIENT, false},
            ExpectedShape{
                ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD_LEVEL, false,
                false, ExpectedLod::GRADIENT_WITH_MIN_LOD, false},

            ExpectedShape{ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_SAMPLER,
                          false, true, ExpectedLod::IMPLICIT, true},
            ExpectedShape{
                ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_LEVEL_SAMPLER,
                false, true, ExpectedLod::EXPLICIT, true},
            ExpectedShape{
                ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD_SAMPLER,
                false, true, ExpectedLod::GRADIENT, true},
            ExpectedShape{
                ResourceQueryOp::BINDLESS_TEXTURE2D_SAMPLE_GRAD_LEVEL_SAMPLER,
                false, true, ExpectedLod::GRADIENT_WITH_MIN_LOD, true},
            ExpectedShape{ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_SAMPLER,
                          false, false, ExpectedLod::IMPLICIT, true},
            ExpectedShape{
                ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_LEVEL_SAMPLER,
                false, false, ExpectedLod::EXPLICIT, true},
            ExpectedShape{
                ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD_SAMPLER,
                false, false, ExpectedLod::GRADIENT, true},
            ExpectedShape{
                ResourceQueryOp::BINDLESS_TEXTURE3D_SAMPLE_GRAD_LEVEL_SAMPLER,
                false, false, ExpectedLod::GRADIENT_WITH_MIN_LOD, true},
        };

        std::unordered_set<uint32_t> seen;
        for (auto expected : cases) {
            auto key = static_cast<uint32_t>(expected.op);
            expect(seen.emplace(key).second)
                << "sampling operation appears more than once in the shape table";
            auto actual =
                lc::spirv::spirv_texture_sample_op_info(expected.op);
            expect(actual.valid);
            expect(eq(actual.direct, expected.direct));
            expect(eq(actual.is_2d, expected.is_2d));
            expect(eq(actual.explicit_lod,
                      expected.lod == ExpectedLod::EXPLICIT));
            expect(eq(
                actual.gradients,
                expected.lod == ExpectedLod::GRADIENT ||
                    expected.lod == ExpectedLod::GRADIENT_WITH_MIN_LOD));
            expect(eq(actual.lod_clamp,
                      expected.lod ==
                          ExpectedLod::GRADIENT_WITH_MIN_LOD));
            expect(eq(actual.sampler_operands,
                      expected.configured_sampler));
        }
        expect(eq(seen.size(), cases.size()));
        expect(!lc::spirv::spirv_texture_sample_op_info(
                    ResourceQueryOp::TEXTURE2D_SIZE)
                    .valid);
    };

    "spirv_float64_transcendental_table_fails_at_dialect_handoff"_test = [] {
        constexpr std::array operations{
            ArithmeticOp::ACOS,
            ArithmeticOp::ACOSH,
            ArithmeticOp::ASIN,
            ArithmeticOp::ASINH,
            ArithmeticOp::ATAN,
            ArithmeticOp::ATAN2,
            ArithmeticOp::ATANH,
            ArithmeticOp::COS,
            ArithmeticOp::COSH,
            ArithmeticOp::SIN,
            ArithmeticOp::SINH,
            ArithmeticOp::TAN,
            ArithmeticOp::TANH,
            ArithmeticOp::EXP,
            ArithmeticOp::EXP2,
            ArithmeticOp::EXP10,
            ArithmeticOp::LOG,
            ArithmeticOp::LOG2,
            ArithmeticOp::LOG10,
            ArithmeticOp::POW,
            ArithmeticOp::LDEXP};
        for (auto op : operations) {
            Module module;
            auto *kernel = module.create_kernel();
            auto *value =
                kernel->create_value_argument(Type::of<double>());
            auto *exponent =
                kernel->create_value_argument(Type::of<int32_t>());
            XIRBuilder builder;
            builder.set_insertion_point(
                kernel->create_body_block());
            auto *instruction =
                op == ArithmeticOp::LDEXP ?
                    builder.call(Type::of<double>(), op,
                                  {value, exponent}) :
                op == ArithmeticOp::ATAN2 ||
                        op == ArithmeticOp::POW ?
                    builder.call(Type::of<double>(), op,
                                  {value, value}) :
                    builder.call(Type::of<double>(), op, {value});
            builder.return_void();

            auto generic = xir_verify_module(&module);
            expect(generic.succeeded())
                << "float64 transcendental fixture must be valid generic XIR";
            auto dialect =
                lc::spirv::validate_spirv_xir_codegen_dialect(
                    &module);
            expect(!dialect.succeeded());
            expect(has_instruction_diagnostic(
                dialect, instruction, "GLSL.std.450"));
            expect(has_instruction_diagnostic(
                dialect, instruction, "float64"));
        }
    };

    "spirv_dot2add_requires_the_exact_signature_at_dialect_handoff"_test = [] {
        // The op-level classification accepts DOT2ADD, but the per-instruction
        // handoff must reject every shape other than (half2, half2, float) ->
        // float. The generic verifier rejects these modules too; the dialect
        // must fail closed on its own for exact-XIR input.
        auto float_type = Type::of<float>();
        auto half_type = Type::of<half>();
        auto half2_type = Type::of<half2>();
        auto float2_type = Type::of<float2>();
        struct ShapeCase {
            const Type *result;
            const Type *a;
            const Type *b;
            const Type *acc;
        };
        constexpr auto case_count = 4u;
        const ShapeCase cases[case_count]{
            {float_type, float2_type, float2_type, float_type},
            {float_type, half2_type, half2_type, half_type},
            {half_type, half2_type, half2_type, float_type},
            {float2_type, half2_type, half2_type, float_type}};
        for (auto &&shape : cases) {
            Module module;
            auto *kernel = module.create_kernel();
            auto *a = kernel->create_value_argument(shape.a);
            auto *b = kernel->create_value_argument(shape.b);
            auto *acc = kernel->create_value_argument(shape.acc);
            XIRBuilder builder;
            builder.set_insertion_point(kernel->create_body_block());
            auto *instruction = builder.call(
                shape.result, ArithmeticOp::DOT2ADD, {a, b, acc});
            builder.return_void();
            auto dialect =
                lc::spirv::validate_spirv_xir_codegen_dialect(&module);
            expect(!dialect.succeeded());
            expect(has_instruction_diagnostic(
                dialect, instruction,
                "dot2add requires the exact (half2 a, half2 b, float acc) -> float signature"));
        }
        // The exact shape passes the handoff without any VALVE target feature.
        Module module;
        auto *kernel = module.create_kernel();
        auto *a = kernel->create_value_argument(half2_type);
        auto *b = kernel->create_value_argument(half2_type);
        auto *acc = kernel->create_value_argument(float_type);
        XIRBuilder builder;
        builder.set_insertion_point(kernel->create_body_block());
        auto *instruction = builder.call(
            float_type, ArithmeticOp::DOT2ADD, {a, b, acc});
        builder.return_void();
        expect(xir_verify_module(&module).succeeded());
        auto dialect =
            lc::spirv::validate_spirv_xir_codegen_dialect(&module);
        expect(dialect.succeeded());
        expect(instruction != nullptr);
    };

    "spirv_integer_dot_product_requires_exact_shapes_at_dialect_handoff"_test = [] {
        // dsl::dot4x8 / dot4x8_u / dot4x8_su have exactly one legal XIR shape
        // each, and the native handoff must fail closed on every other shape for
        // exact-XIR input (the generic verifier rejects them as well).
        auto uint_type = Type::of<uint32_t>();
        auto int_type = Type::of<int32_t>();
        struct ShapeCase {
            ArithmeticOp op;
            const Type *result;
            const Type *a;
            const Type *b;
            const Type *acc;
        };
        constexpr auto case_count = 6u;
        const ShapeCase cases[case_count]{
            {ArithmeticOp::DOT4X8, int_type, uint_type, uint_type, uint_type},
            {ArithmeticOp::DOT4X8, int_type, int_type, uint_type, int_type},
            {ArithmeticOp::DOT4X8, uint_type, uint_type, uint_type, int_type},
            {ArithmeticOp::DOT4X8_U, uint_type, int_type, uint_type, uint_type},
            {ArithmeticOp::DOT4X8_U, int_type, uint_type, uint_type, uint_type},
            {ArithmeticOp::DOT4X8_SU, int_type, uint_type, int_type, int_type}};
        for (auto &&shape : cases) {
            Module module;
            auto *kernel = module.create_kernel();
            auto *a = kernel->create_value_argument(shape.a);
            auto *b = kernel->create_value_argument(shape.b);
            auto *acc = kernel->create_value_argument(shape.acc);
            XIRBuilder builder;
            builder.set_insertion_point(kernel->create_body_block());
            auto *instruction = builder.call(shape.result, shape.op, {a, b, acc});
            builder.return_void();
            auto dialect = lc::spirv::validate_spirv_xir_codegen_dialect(&module);
            expect(!dialect.succeeded());
            expect(has_instruction_diagnostic(
                dialect, instruction, "requires the exact shape"));
        }
        // The exact shapes pass the handoff without the device feature: the
        // portable bitfield lowering is a legal target for them.
        for (auto op : {ArithmeticOp::DOT4X8, ArithmeticOp::DOT4X8_U,
                        ArithmeticOp::DOT4X8_SU}) {
            Module module;
            auto *kernel = module.create_kernel();
            auto *a = kernel->create_value_argument(uint_type);
            auto *b = kernel->create_value_argument(uint_type);
            auto unsigned_dot = op == ArithmeticOp::DOT4X8_U;
            auto *acc = kernel->create_value_argument(
                unsigned_dot ? uint_type : int_type);
            XIRBuilder builder;
            builder.set_insertion_point(kernel->create_body_block());
            auto *instruction = builder.call(
                unsigned_dot ? uint_type : int_type, op, {a, b, acc});
            builder.return_void();
            expect(xir_verify_module(&module).succeeded());
            auto dialect = lc::spirv::validate_spirv_xir_codegen_dialect(&module);
            expect(dialect.succeeded());
            expect(instruction != nullptr);
        }
    };

    "spirv_split_barrier_requires_zero_operands_and_void_at_dialect_handoff"_test = [] {
        // The op-level classification accepts the split barrier halves, but
        // the per-instruction handoff must reject operands and non-void
        // results on its own for exact-XIR input.
        for (auto op : {ThreadGroupOp::SPLIT_BARRIER_ARRIVE,
                        ThreadGroupOp::SPLIT_BARRIER_WAIT}) {
            {
                Module module;
                auto *kernel = module.create_kernel();
                auto *value = kernel->create_value_argument(Type::of<uint32_t>());
                XIRBuilder builder;
                builder.set_insertion_point(kernel->create_body_block());
                auto *instruction = builder.call(nullptr, op, {value});
                builder.return_void();
                auto dialect =
                    lc::spirv::validate_spirv_xir_codegen_dialect(&module);
                expect(!dialect.succeeded());
                expect(has_instruction_diagnostic(
                    dialect, instruction, "no operands and no result"));
            }
            {
                Module module;
                auto *kernel = module.create_kernel();
                XIRBuilder builder;
                builder.set_insertion_point(kernel->create_body_block());
                auto *instruction = builder.call(Type::of<uint32_t>(), op, {});
                builder.return_void();
                auto dialect =
                    lc::spirv::validate_spirv_xir_codegen_dialect(&module);
                expect(!dialect.succeeded());
                expect(has_instruction_diagnostic(
                    dialect, instruction, "no operands and no result"));
            }
        }
        // The exact zero-operand void shape passes the handoff in a kernel
        // and in a callable reached from that kernel; the target-feature
        // availability check belongs to emission, not to the dialect.
        Module module;
        auto *callable = module.create_callable(nullptr);
        XIRBuilder builder;
        builder.set_insertion_point(callable->create_body_block());
        builder.split_barrier_wait();
        builder.return_void();
        auto *kernel = module.create_kernel();
        builder.set_insertion_point(kernel->create_body_block());
        auto *arrive = builder.split_barrier_arrive();
        builder.call(nullptr, callable, {});
        builder.synchronize_block();
        builder.return_void();
        expect(xir_verify_module(&module).succeeded());
        expect(lc::spirv::validate_spirv_xir_codegen_dialect(&module)
                   .succeeded());
        expect(arrive != nullptr);
    };

    "spirv_float64_sqrt_remains_supported_at_dialect_handoff"_test = [] {
        ScopedEnvironmentVariable disable_spirv_optimization{
            "LUISA_SPIRV_OPT_LEVEL", "0"};
        ScopedEnvironmentVariable clear_spirv_pass_override{
            "LUISA_SPIRV_OPT_PASSES", nullptr};
        Module module;
        auto *kernel = module.create_kernel();
        auto *value = kernel->create_value_argument(Type::of<double>());
        XIRBuilder builder;
        builder.set_insertion_point(kernel->create_body_block());
        auto *sqrt = builder.call(
            Type::of<double>(), ArithmeticOp::SQRT, {value});
        builder.return_void();

        expect(xir_verify_module(&module).succeeded());
        expect(lc::spirv::validate_spirv_xir_codegen_dialect(&module)
                   .succeeded());
        Kernel1D ast_kernel = [](Var<double>) noexcept {};
        kernel->set_block_size(
            ast_kernel.function()->function().block_size());
        auto compiled = lc::spirv::SpirvCodegenEntry::compile_spirv_xir(
            ast_kernel.function()->function(), &module,
            ShaderOption{.enable_cache = false},
            {.shader_float64 = true});
        spvtools::SpirvTools tools{SPV_ENV_VULKAN_1_2};
        std::string diagnostics;
        tools.SetMessageConsumer(
            [&diagnostics](spv_message_level_t, const char *,
                           const spv_position_t &,
                           const char *message) {
                if (!diagnostics.empty()) {
                    diagnostics.push_back('\n');
                }
                diagnostics.append(message);
            });
        expect(tools.Validate(compiled.spv_bin.data(),
                              compiled.spv_bin.size()))
            << "float64 sqrt exact-XIR output failed Vulkan 1.2 validation: "
            << diagnostics;
        expect(has_exact_f64_glsl_sqrt(compiled.spv_bin))
            << "the accepted XIR instruction must emit a float64 "
               "GLSL.std.450 Sqrt, not merely pass dialect validation";
        expect(eq(
            compiled.required_target_features,
            lc::spirv::target_feature::shader_float64));
        expect(sqrt != nullptr);
    };

    "spirv_cooperative_vector_workgroup_access_emits_nv_load_store"_test = [] {
        ScopedEnvironmentVariable disable_spirv_optimization{
            "LUISA_SPIRV_OPT_LEVEL", "0"};
        ScopedEnvironmentVariable clear_spirv_pass_override{
            "LUISA_SPIRV_OPT_PASSES", nullptr};
        Module module;
        auto *kernel = module.create_kernel();
        XIRBuilder builder;
        builder.set_insertion_point(kernel->create_body_block());
        constexpr auto n = 8u;
        auto *shared = builder.alloca_shared(
            Type::array(Type::of<float>(), n));
        auto *index = module.create_constant_zero(
            Type::of<uint32_t>());
        const float one = 1.0f;
        auto *one_constant = module.create_constant(
            Type::of<float>(), &one);
        auto *splat = builder.call(
            Type::cooperative_vector(Type::of<float>(), n),
            ResourceReadOp::COOPERATIVE_VECTOR_SPLAT,
            {one_constant});
        builder.call(
            ResourceWriteOp::COOPERATIVE_VECTOR_WORKGROUP_STORE,
            {shared, index, splat});
        auto *loaded = builder.call(
            Type::cooperative_vector(Type::of<float>(), n),
            ResourceReadOp::COOPERATIVE_VECTOR_WORKGROUP_LOAD,
            {shared, index});
        builder.return_void();

        expect(xir_verify_module(&module).succeeded())
            << "cooperative-vector workgroup access fixture must be valid "
               "generic XIR";
        expect(lc::spirv::validate_spirv_xir_codegen_dialect(&module)
                   .succeeded())
            << "cooperative-vector workgroup load/store must pass the native "
               "SPIR-V dialect handoff";
        Kernel1D ast_kernel = []() noexcept {};
        kernel->set_block_size(
            ast_kernel.function()->function().block_size());
        auto compiled = lc::spirv::SpirvCodegenEntry::compile_spirv_xir(
            ast_kernel.function()->function(), &module,
            ShaderOption{.enable_cache = false},
            // A cooperative-vector module also needs the replicated-composite
            // feature: glslang builds a cooperative-vector splat with
            // OpCompositeConstructReplicateEXT, and the Vulkan backend only
            // enables cooperative vectors when that feature was negotiated.
            {.cooperative_vector = true,
             .shader_replicated_composites = true});
        spvtools::SpirvTools tools{SPV_ENV_VULKAN_1_2};
        std::string diagnostics;
        tools.SetMessageConsumer(
            [&diagnostics](spv_message_level_t, const char *,
                           const spv_position_t &,
                           const char *message) {
                if (!diagnostics.empty()) {
                    diagnostics.push_back('\n');
                }
                diagnostics.append(message);
            });
        expect(tools.Validate(compiled.spv_bin.data(),
                              compiled.spv_bin.size()))
            << "cooperative-vector workgroup access exact-XIR output failed "
               "Vulkan 1.2 validation: "
            << diagnostics;
        expect(splat != nullptr);
        expect(loaded != nullptr);
        expect(has_spirv_opcode(
                  compiled.spv_bin,
                  spv::Op::OpCooperativeVectorStoreNV))
            << "cooperative-vector workgroup store must emit "
               "OpCooperativeVectorStoreNV on the Workgroup allocation";
        expect(has_spirv_opcode(
                  compiled.spv_bin,
                  spv::Op::OpCooperativeVectorLoadNV))
            << "cooperative-vector workgroup load must emit "
               "OpCooperativeVectorLoadNV on the Workgroup allocation";
        expect(eq(
            compiled.required_target_features,
            lc::spirv::target_feature::cooperative_vector |
            lc::spirv::target_feature::shader_replicated_composites));
    };

    "spirv_cooperative_outer_product_accumulate_emits_nv_instruction"_test = [] {
        ScopedEnvironmentVariable disable_spirv_optimization{
            "LUISA_SPIRV_OPT_LEVEL", "0"};
        ScopedEnvironmentVariable clear_spirv_pass_override{
            "LUISA_SPIRV_OPT_PASSES", nullptr};
        Module module;
        auto *kernel = module.create_kernel();
        auto *matrix_buffer = kernel->create_resource_argument(
            Type::buffer(Type::of<void>()));
        XIRBuilder builder;
        builder.set_insertion_point(kernel->create_body_block());
        constexpr auto n = 8u;
        const float one = 1.0f;
        auto *one_constant = module.create_constant(
            Type::of<float>(), &one);
        auto *vector_type =
            Type::cooperative_vector(Type::of<float>(), n);
        auto *a = builder.call(
            vector_type, ResourceReadOp::COOPERATIVE_VECTOR_SPLAT,
            {one_constant});
        auto *b = builder.call(
            vector_type, ResourceReadOp::COOPERATIVE_VECTOR_SPLAT,
            {one_constant});
        auto *offset = module.create_constant_zero(
            Type::of<uint32_t>());
        auto interpretation =
            static_cast<uint32_t>(CoopRefVecType::FLOAT32);
        auto *interp = module.create_constant(
            Type::of<uint32_t>(), &interpretation);
        auto *outer = builder.call(
            ResourceWriteOp::COOPERATIVE_OUTER_PRODUCT_ACCUMULATE,
            {matrix_buffer, offset, a, b, interp});
        builder.return_void();

        expect(xir_verify_module(&module).succeeded())
            << "cooperative outer-product accumulate fixture must be valid "
               "generic XIR";
        expect(lc::spirv::validate_spirv_xir_codegen_dialect(&module)
                   .succeeded())
            << "cooperative outer-product accumulate must pass the native "
               "SPIR-V dialect handoff";
        Kernel1D ast_kernel = [](ByteBufferVar) noexcept {};
        kernel->set_block_size(
            ast_kernel.function()->function().block_size());
        auto compiled = lc::spirv::SpirvCodegenEntry::compile_spirv_xir(
            ast_kernel.function()->function(), &module,
            ShaderOption{.enable_cache = false},
            // A cooperative-vector module also needs the replicated-composite
            // feature: glslang builds a cooperative-vector splat with
            // OpCompositeConstructReplicateEXT, and the Vulkan backend only
            // enables cooperative vectors when that feature was negotiated.
            {.cooperative_vector = true,
             .shader_replicated_composites = true});
        spvtools::SpirvTools tools{SPV_ENV_VULKAN_1_2};
        std::string diagnostics;
        tools.SetMessageConsumer(
            [&diagnostics](spv_message_level_t, const char *,
                           const spv_position_t &,
                           const char *message) {
                if (!diagnostics.empty()) {
                    diagnostics.push_back('\n');
                }
                diagnostics.append(message);
            });
        expect(tools.Validate(compiled.spv_bin.data(),
                              compiled.spv_bin.size()))
            << "cooperative outer-product accumulate exact-XIR output failed "
               "Vulkan 1.2 validation: "
            << diagnostics;
        expect(outer != nullptr);
        expect(has_spirv_opcode(
                  compiled.spv_bin,
                  spv::Op::OpCooperativeVectorOuterProductAccumulateNV))
            << "cooperative outer-product accumulate must emit "
               "OpCooperativeVectorOuterProductAccumulateNV";
        expect(eq(
            compiled.required_target_features,
            lc::spirv::target_feature::cooperative_vector |
            lc::spirv::target_feature::shader_replicated_composites));
    };

    "spirv_sampler_constant_range_is_a_backend_only_boundary"_test = [] {
        for (auto invalid_filter : {true, false}) {
            Module module;
            auto *kernel = module.create_kernel();
            auto *texture = kernel->create_resource_argument(
                Type::texture(Type::of<float>(), 2u));
            auto *uv = module.create_constant_zero(
                Type::of<float2>());
            auto *valid = module.create_constant_zero(
                Type::of<uint32_t>());
            const uint32_t invalid_selector = 4u;
            auto *invalid = module.create_constant(
                Type::of<uint32_t>(), &invalid_selector);
            XIRBuilder builder;
            builder.set_insertion_point(
                kernel->create_body_block());
            auto *sample = builder.call(
                Type::of<float4>(),
                ResourceQueryOp::TEXTURE2D_SAMPLE,
                {texture, uv,
                 invalid_filter ? invalid : valid,
                 invalid_filter ? valid : invalid});
            builder.return_void();

            expect(xir_verify_module(&module).succeeded())
                << "sampler enum range is a backend/runtime contract, not a generic XIR shape rule";
            auto dialect =
                lc::spirv::validate_spirv_xir_codegen_dialect(
                    &module);
            expect(!dialect.succeeded());
            expect(has_instruction_diagnostic(
                dialect, sample,
                invalid_filter ? "filter selector 4" :
                                 "address selector 4"));
            expect(has_instruction_diagnostic(
                dialect, sample, "outside [0, 4)"));
        }
    };

    "spirv_sampler_selector_type_is_exactly_uint32"_test = [] {
        expect(lc::spirv::spirv_sampler_selector_type_supported(
            Type::of<uint32_t>()));
        const std::array invalid_types{
            Type::of<int32_t>(),
            Type::of<uint16_t>(),
            Type::of<uint64_t>()};
        for (auto *invalid_type : invalid_types) {
            expect(!lc::spirv::spirv_sampler_selector_type_supported(
                invalid_type));
            for (auto invalid_filter : {true, false}) {
                Module module;
                auto *kernel = module.create_kernel();
                auto *texture = kernel->create_resource_argument(
                    Type::texture(Type::of<float>(), 2u));
                auto *uv = module.create_constant_zero(
                    Type::of<float2>());
                auto *invalid = kernel->create_value_argument(
                    invalid_type);
                auto *valid = module.create_constant_zero(
                    Type::of<uint32_t>());
                XIRBuilder builder;
                builder.set_insertion_point(
                    kernel->create_body_block());
                luisa::compute::xir::Value *filter =
                    invalid_filter ?
                        static_cast<luisa::compute::xir::Value *>(invalid) :
                        static_cast<luisa::compute::xir::Value *>(valid);
                luisa::compute::xir::Value *address =
                    invalid_filter ?
                        static_cast<luisa::compute::xir::Value *>(valid) :
                        static_cast<luisa::compute::xir::Value *>(invalid);
                auto *sample = builder.call(
                    Type::of<float4>(),
                    ResourceQueryOp::TEXTURE2D_SAMPLE,
                    {texture, uv, filter, address});
                builder.return_void();

                expect(!xir_verify_module(&module).succeeded())
                    << "generic XIR must reject configured-sampler selectors that are not uint32";
                auto dialect =
                    lc::spirv::validate_spirv_xir_codegen_dialect(
                        &module);
                expect(!dialect.succeeded());
                expect(has_instruction_diagnostic(
                    dialect, sample,
                    invalid_filter ?
                        "filter selector must be uint32" :
                        "address selector must be uint32"));
            }
        }
    };

    "spirv_sampler_anisotropy_is_checked_at_target_preflight"_test = [] {
        using lc::spirv::SpirvSamplerFilterPlan;
        using lc::spirv::plan_spirv_sampler_filter;
        expect(plan_spirv_sampler_filter(true, 0u, false) ==
               SpirvSamplerFilterPlan::SUPPORTED);
        expect(plan_spirv_sampler_filter(true, 3u, false) ==
               SpirvSamplerFilterPlan::REQUIRES_ANISOTROPY);
        expect(plan_spirv_sampler_filter(false, 0u, false) ==
               SpirvSamplerFilterPlan::REQUIRES_ANISOTROPY);
        expect(plan_spirv_sampler_filter(true, 4u, true) ==
               SpirvSamplerFilterPlan::INVALID_SELECTOR);
        expect(plan_spirv_sampler_filter(true, 3u, true) ==
               SpirvSamplerFilterPlan::SUPPORTED);

        Module module;
        auto *kernel = module.create_kernel();
        auto *texture = kernel->create_resource_argument(
            Type::texture(Type::of<float>(), 2u));
        auto *uv = module.create_constant_zero(Type::of<float2>());
        const uint32_t anisotropic_selector = 3u;
        auto *anisotropic = module.create_constant(
            Type::of<uint32_t>(), &anisotropic_selector);
        auto *address =
            module.create_constant_zero(Type::of<uint32_t>());
        XIRBuilder builder;
        builder.set_insertion_point(kernel->create_body_block());
        auto *sample = builder.call(
            Type::of<float4>(),
            ResourceQueryOp::TEXTURE2D_SAMPLE,
            {texture, uv, anisotropic, address});
        builder.return_void();

        expect(xir_verify_module(&module).succeeded());
        expect(lc::spirv::validate_spirv_xir_codegen_dialect(
                   &module)
                   .succeeded())
            << "selector 3 is semantically valid independent of target features";
        auto graph =
            lc::spirv::validate_spirv_reachable_call_graph(
                &module);
        expect(graph.succeeded());
        auto functions = luisa::span<const xir::Function *const>{
            graph.functions_post_order.data(),
            graph.functions_post_order.size()};
        auto unavailable =
            lc::spirv::validate_spirv_sampler_target_contract(
                functions, false);
        expect(!unavailable.succeeded());
        expect(eq(unavailable.diagnostics.size(), 1u));
        if (!unavailable.diagnostics.empty()) {
            expect(unavailable.diagnostics.front().instruction ==
                   sample);
            expect(unavailable.diagnostics.front().message.find(
                       "samplerAnisotropy") != luisa::string::npos);
        }
        expect(lc::spirv::validate_spirv_sampler_target_contract(
                   functions, true)
                   .succeeded());
    };

    "spirv_kernel_argument_layout_rejects_direct_buffer_metadata_capacity_overflow"_test = [] {
        constexpr auto uint32_limit =
            std::numeric_limits<uint32_t>::max();
        auto *huge = Type::array(
            Type::of<uint8_t>(), uint32_limit - 7u);
        expect(eq(huge->size(),
                  static_cast<size_t>(uint32_limit - 7u)));

        Module module;
        auto *kernel = module.create_kernel();
        kernel->create_value_argument(huge);
        kernel->create_resource_argument(
            Type::buffer(Type::of<uint32_t>()));
        XIRBuilder builder;
        builder.set_insertion_point(kernel->create_body_block());
        builder.return_void();

        expect(xir_verify_module(&module).succeeded())
            << "the array and direct buffer are valid generic XIR; only the native argument-block ABI is too small for the metadata record";
        auto layout =
            lc::spirv::plan_spirv_kernel_argument_layout(
                kernel);
        expect(!layout.succeeded());
        expect(layout.status ==
                   lc::ArgumentBlockLayoutStatus::LIMIT_EXCEEDED ||
               layout.status ==
                   lc::ArgumentBlockLayoutStatus::ADDITION_OVERFLOW);
        expect(layout.diagnostic.find(
                   "direct-buffer metadata") != luisa::string::npos);
        auto dialect =
            lc::spirv::validate_spirv_xir_codegen_dialect(
                &module);
        expect(!dialect.succeeded());
        expect(std::ranges::any_of(
            dialect.diagnostics, [](auto &&diagnostic) noexcept {
                return diagnostic.message.find(
                           "direct-buffer metadata") !=
                       luisa::string::npos;
            }));
    };

    "spirv_kernel_argument_layout_matches_runtime_metadata_abi"_test = [] {
        Module module;
        auto *kernel = module.create_kernel();
        auto *first = kernel->create_value_argument(
            Type::of<uint8_t>());
        auto *second = kernel->create_value_argument(
            Type::of<double>());
        kernel->create_resource_argument(
            Type::buffer(Type::of<uint32_t>()));
        XIRBuilder builder;
        builder.set_insertion_point(kernel->create_body_block());
        builder.return_void();

        auto layout =
            lc::spirv::plan_spirv_kernel_argument_layout(
                kernel);
        expect(layout.succeeded());
        expect(eq(layout.value_arguments.size(), 2u));
        if (layout.value_arguments.size() == 2u) {
            expect(layout.value_arguments[0u].argument == first);
            expect(eq(layout.value_arguments[0u].byte_offset, 0u));
            expect(layout.value_arguments[1u].argument == second);
            expect(eq(layout.value_arguments[1u].byte_offset, 8u));
        }
        expect(eq(layout.buffer_metadata_count, 1u));
        expect(eq(layout.buffer_metadata_offset, 16u));
        expect(eq(layout.final_size,
                  16u + sizeof(lc::StorageBufferMetadata)));
    };

    "spirv_kernel_argument_layout_without_buffers_only_word_aligns"_test = [] {
        Module module;
        auto *kernel = module.create_kernel();
        kernel->create_value_argument(Type::of<uint8_t>());
        XIRBuilder builder;
        builder.set_insertion_point(kernel->create_body_block());
        builder.return_void();

        auto layout =
            lc::spirv::plan_spirv_kernel_argument_layout(kernel);
        expect(layout.succeeded());
        expect(eq(layout.buffer_metadata_count, 0u));
        expect(eq(layout.buffer_metadata_offset, 1u));
        expect(eq(layout.final_size, 4u));
    };

    "spirv_bool_and_int64_atomic_buffer_conflict_fails_in_dialect"_test = [] {
        Module module;
        auto *kernel = module.create_kernel();
        auto *element = make_bool_int64_atomic_element();
        auto *buffer = kernel->create_resource_argument(
            Type::buffer(element));
        auto *zero =
            module.create_constant_zero(Type::of<uint32_t>());
        auto *member =
            module.create_constant_one(Type::of<uint32_t>());
        auto *one =
            module.create_constant_one(Type::of<int64_t>());
        XIRBuilder builder;
        builder.set_insertion_point(kernel->create_body_block());
        std::array<Value *, 2u> indices{zero, member};
        auto *atomic = builder.atomic_fetch_add(
            Type::of<int64_t>(), buffer,
            luisa::span<Value *const>{indices.data(), indices.size()}, one);
        builder.return_void();

        expect(xir_verify_module(&module).succeeded())
            << "logical bool layout and int64 atomics are independently valid generic XIR features";
        auto dialect =
            lc::spirv::validate_spirv_xir_codegen_dialect(
                &module);
        expect(!dialect.succeeded());
        expect(has_instruction_diagnostic(
            dialect, atomic, "logical-bool member"));
        expect(has_instruction_diagnostic(
            dialect, atomic, "one SPIR-V Logical pointer type"));
    };

    "spirv_float_fallback_and_int64_atomic_conflict_is_target_dependent"_test = [] {
        Module module;
        auto *kernel = module.create_kernel();
        auto *buffer = kernel->create_resource_argument(
            Type::buffer(make_float_int64_atomic_element()));
        auto *zero =
            module.create_constant_zero(Type::of<uint32_t>());
        auto *member_one =
            module.create_constant_one(Type::of<uint32_t>());
        auto *float_one =
            module.create_constant_one(Type::of<float>());
        auto *int64_one =
            module.create_constant_one(Type::of<int64_t>());
        XIRBuilder builder;
        builder.set_insertion_point(kernel->create_body_block());
        std::array<Value *, 2u> float_indices{zero, zero};
        std::array<Value *, 2u> int64_indices{zero, member_one};
        auto *float_atomic = builder.atomic_fetch_add(
            Type::of<float>(), buffer,
            luisa::span<Value *const>{float_indices.data(),
                                      float_indices.size()},
            float_one);
        auto *int64_atomic = builder.atomic_fetch_add(
            Type::of<int64_t>(), buffer,
            luisa::span<Value *const>{int64_indices.data(),
                                      int64_indices.size()},
            int64_one);
        builder.return_void();

        expect(xir_verify_module(&module).succeeded());
        expect(lc::spirv::validate_spirv_xir_codegen_dialect(
                   &module)
                   .succeeded())
            << "native float32 atomic availability is a target, not dialect, property";

        constexpr lc::spirv::SpirvTargetFeatures no_float_atomics{};
        auto fallback = plan_atomic_buffers(
            module, &no_float_atomics);
        expect(!fallback.succeeded());
        expect(eq(fallback.diagnostics.size(), 1u));
        if (!fallback.diagnostics.empty()) {
            expect(fallback.diagnostics.front().instruction ==
                   float_atomic)
                << "the diagnostic should identify the float operation that forces word storage";
            expect(fallback.diagnostics.front().instruction !=
                   int64_atomic);
            expect(fallback.diagnostics.front().message.find(
                       "uint32 word fallback") !=
                   luisa::string::npos);
        }

        constexpr lc::spirv::SpirvTargetFeatures native_add{
            .shader_buffer_float32_atomic_add = true};
        auto native = plan_atomic_buffers(module, &native_add);
        expect(native.succeeded());
        expect(eq(native.assignments.size(), 1u));
        if (!native.assignments.empty()) {
            expect(native.assignments.front().storage ==
                   lc::spirv::SpirvAtomicBufferStoragePlan::TYPED);
        }
    };

    "spirv_shared_float_atomic_feature_is_checked_before_emission"_test = [] {
        Module module;
        auto *kernel = module.create_kernel();
        auto *zero =
            module.create_constant_zero(Type::of<uint32_t>());
        auto *one = module.create_constant_one(Type::of<float>());
        XIRBuilder builder;
        builder.set_insertion_point(kernel->create_body_block());
        auto *shared = builder.alloca_shared(
            Type::array(Type::of<float>(), 1u));
        std::array<Value *, 1u> indices{zero};
        auto *atomic = builder.atomic_fetch_add(
            Type::of<float>(), shared,
            luisa::span<Value *const>{indices.data(), indices.size()}, one);
        builder.return_void();

        expect(xir_verify_module(&module).succeeded());
        expect(lc::spirv::validate_spirv_xir_codegen_dialect(
                   &module)
                   .succeeded());
        auto unavailable = validate_atomic_target(
            module, lc::spirv::SpirvTargetFeatures{});
        expect(!unavailable.succeeded());
        expect(eq(unavailable.diagnostics.size(), 1u));
        if (!unavailable.diagnostics.empty()) {
            expect(unavailable.diagnostics.front().instruction ==
                   atomic);
            expect(unavailable.diagnostics.front().message.find(
                       "shaderSharedFloat32AtomicAdd") !=
                   luisa::string::npos);
        }
        constexpr lc::spirv::SpirvTargetFeatures supported{
            .shader_shared_float32_atomic_add = true};
        expect(validate_atomic_target(module, supported).succeeded());
    };

    "spirv_int64_atomic_storage_features_are_checked_before_emission"_test = [] {
        for (auto shared_storage : {false, true}) {
            Module module;
            auto *kernel = module.create_kernel();
            auto *zero =
                module.create_constant_zero(Type::of<uint32_t>());
            auto *one =
                module.create_constant_one(Type::of<int64_t>());
            XIRBuilder builder;
            builder.set_insertion_point(kernel->create_body_block());
            Value *base = nullptr;
            if (shared_storage) {
                base = builder.alloca_shared(
                    Type::array(Type::of<int64_t>(), 1u));
            } else {
                base = kernel->create_resource_argument(
                    Type::buffer(Type::of<int64_t>()));
            }
            std::array<Value *, 1u> indices{zero};
            auto *atomic = builder.atomic_exchange(
                Type::of<int64_t>(), base,
                luisa::span<Value *const>{indices.data(), indices.size()}, one);
            builder.return_void();

            expect(xir_verify_module(&module).succeeded());
            expect(lc::spirv::validate_spirv_xir_codegen_dialect(
                       &module)
                       .succeeded());
            auto unavailable = validate_atomic_target(
                module, lc::spirv::SpirvTargetFeatures{});
            expect(!unavailable.succeeded());
            expect(eq(unavailable.diagnostics.size(), 1u));
            if (!unavailable.diagnostics.empty()) {
                expect(unavailable.diagnostics.front().instruction ==
                       atomic);
                expect(unavailable.diagnostics.front().message.find(
                           shared_storage ?
                               "shaderSharedInt64Atomics" :
                               "shaderBufferInt64Atomics") !=
                       luisa::string::npos);
            }
            auto supported = lc::spirv::SpirvTargetFeatures{};
            supported.shader_shared_int64_atomics = shared_storage;
            supported.shader_buffer_int64_atomics = !shared_storage;
            expect(validate_atomic_target(module, supported)
                       .succeeded());
        }
    };

    "spirv_cyclic_trig_lowers_to_the_portable_2pi_sequence"_test = [] {
        ScopedEnvironmentVariable disable_spirv_optimization{
            "LUISA_SPIRV_OPT_LEVEL", "0"};
        ScopedEnvironmentVariable clear_spirv_pass_override{
            "LUISA_SPIRV_OPT_PASSES", nullptr};
        Module module;
        auto *kernel = module.create_kernel();
        auto *value = kernel->create_value_argument(Type::of<float>());
        XIRBuilder builder;
        builder.set_insertion_point(kernel->create_body_block());
        auto *sin_2pi = builder.call(
            Type::of<float>(), ArithmeticOp::SIN_2PI, {value});
        auto *cos_2pi = builder.call(
            Type::of<float>(), ArithmeticOp::COS_2PI, {value});
        auto *sincos_2pi = builder.call(
            Type::of<float2>(), ArithmeticOp::SINCOS_2PI, {value});
        auto *sum = builder.call(
            Type::of<float>(), ArithmeticOp::BINARY_ADD,
            {sin_2pi, cos_2pi});
        auto *extracted = builder.call(
            Type::of<float>(), ArithmeticOp::EXTRACT,
            {sincos_2pi, module.create_constant_zero(Type::of<uint32_t>())});
        builder.call(Type::of<float>(), ArithmeticOp::BINARY_ADD,
                     {sum, extracted});
        builder.return_void();

        expect(xir_verify_module(&module).succeeded());
        expect(lc::spirv::validate_spirv_xir_codegen_dialect(&module)
                   .succeeded())
            << "the cyclic trig ops are portable and must pass the dialect "
               "handoff on every target";
        Kernel1D ast_kernel = [](Var<float>) noexcept {};
        kernel->set_block_size(
            ast_kernel.function()->function().block_size());
        auto compiled = lc::spirv::SpirvCodegenEntry::compile_spirv_xir(
            ast_kernel.function()->function(), &module,
            ShaderOption{.enable_cache = false}, {});
        spvtools::SpirvTools tools{SPV_ENV_VULKAN_1_2};
        std::string diagnostics;
        tools.SetMessageConsumer(
            [&diagnostics](spv_message_level_t, const char *,
                           const spv_position_t &,
                           const char *message) {
                if (!diagnostics.empty()) {
                    diagnostics.push_back('\n');
                }
                diagnostics.append(message);
            });
        expect(tools.Validate(compiled.spv_bin.data(),
                              compiled.spv_bin.size()))
            << "cyclic trig output failed Vulkan 1.2 validation: "
            << diagnostics;
        expect(has_spirv_opcode(compiled.spv_bin, spv::Op::OpCompositeConstruct))
            << "sincos_2pi must assemble a float2 {sin, cos}";
    };

    "spirv_ext_cooperative_vector_buffer_load_store_is_exact"_test = [] {
        ScopedEnvironmentVariable disable_spirv_optimization{"LUISA_SPIRV_OPT_LEVEL", "0"};
        ScopedEnvironmentVariable clear_spirv_pass_override{"LUISA_SPIRV_OPT_PASSES", nullptr};
        constexpr auto bindless_features =
            lc::spirv::target_feature::descriptor_indexing |
            lc::spirv::target_feature::runtime_descriptor_array |
            lc::spirv::target_feature::descriptor_binding_partially_bound |
            lc::spirv::target_feature::descriptor_binding_storage_buffer_update_after_bind |
            lc::spirv::target_feature::storage_buffer_array_dynamic_indexing;
        struct Case {
            bool bindless;
            uint32_t n;
            bool long_vector;
        };
        constexpr std::array cases{
            Case{false, 4u, false},
            Case{false, 8u, true},
            Case{true, 4u, false},
            Case{true, 8u, true}};
        auto compile_and_validate = [&](xir::KernelFunction *kernel, const Module &module,
                                        auto &&ast_kernel,
                                        const lc::spirv::SpirvTargetFeatures &features) {
            kernel->set_block_size(ast_kernel.function()->function().block_size());
            auto compiled = lc::spirv::SpirvCodegenEntry::compile_spirv_xir(
                ast_kernel.function()->function(), &module,
                ShaderOption{.enable_cache = false}, features);
            std::string diagnostics;
            expect(validates_spirv_vulkan_1_2(compiled.spv_bin, diagnostics))
                << diagnostics;
            return compiled;
        };
        for (auto test_case : cases) {
            Module module;
            auto *kernel = module.create_kernel();
            xir::ResourceArgument *resource = nullptr;
            if (test_case.bindless) {
                resource = kernel->create_resource_argument(Type::of<BindlessArray>());
            } else {
                resource = kernel->create_resource_argument(Type::buffer(Type::of<void>()));
            }
            XIRBuilder builder;
            builder.set_insertion_point(kernel->create_body_block());
            const float one = 1.0f;
            auto *one_constant = module.create_constant(Type::of<float>(), &one);
            auto *value = builder.call(
                Type::cooperative_vector(Type::of<float>(), test_case.n),
                ResourceReadOp::COOPERATIVE_VECTOR_SPLAT, {one_constant});
            auto *offset = module.create_constant_zero(Type::of<uint32_t>());
            auto *slot = module.create_constant_zero(Type::of<uint32_t>());
            if (test_case.bindless) {
                builder.call(ResourceWriteOp::BINDLESS_COOPERATIVE_VECTOR_STORE,
                            {resource, slot, offset, value});
                auto *loaded = builder.call(
                    Type::cooperative_vector(Type::of<float>(), test_case.n),
                    ResourceReadOp::BINDLESS_COOPERATIVE_VECTOR_LOAD,
                    {resource, slot, offset});
                static_cast<void>(loaded);
            } else {
                builder.call(ResourceWriteOp::COOPERATIVE_VECTOR_STORE,
                            {resource, offset, value});
                auto *loaded = builder.call(
                    Type::cooperative_vector(Type::of<float>(), test_case.n),
                    ResourceReadOp::COOPERATIVE_VECTOR_LOAD,
                    {resource, offset});
                static_cast<void>(loaded);
            }
            builder.return_void();
            expect(xir_verify_module(&module).succeeded());
            expect(lc::spirv::validate_spirv_xir_codegen_dialect(&module).succeeded());
            lc::spirv::SpirvTargetFeatures features{};
            features.cooperative_vector_ext = true;
            features.shader_long_vector = test_case.long_vector;
            if (test_case.bindless) {
                features.descriptor_indexing = true;
                features.runtime_descriptor_array = true;
                features.descriptor_binding_partially_bound = true;
                features.descriptor_binding_storage_buffer_update_after_bind = true;
                features.storage_buffer_array_dynamic_indexing = true;
            }
            auto compiled = [&]() -> lc::spirv::SpirvResult {
                if (test_case.bindless) {
                    Kernel1D ast_kernel = [](BindlessVar) noexcept {};
                    return compile_and_validate(kernel, module, ast_kernel, features);
                }
                Kernel1D ast_kernel = [](ByteBufferVar) noexcept {};
                return compile_and_validate(kernel, module, ast_kernel, features);
            }();
            auto words = compiled.spv_bin;
            auto expected = lc::spirv::target_feature::cooperative_vector_ext;
            if (test_case.long_vector) {
                expected |= lc::spirv::target_feature::shader_long_vector;
            }
            if (test_case.bindless) { expected |= bindless_features; }
            expect(eq(compiled.required_target_features, expected));
            expect(has_spirv_capability(words, spv::Capability::CooperativeVectorEXT));
            expect(has_spirv_extension(words, "SPV_EXT_cooperative_vector"));
            expect(eq(has_spirv_capability(words, spv::Capability::LongVectorEXT),
                        test_case.long_vector));
            expect(eq(has_spirv_extension(words, "SPV_EXT_long_vector"),
                        test_case.long_vector));
            expect(has_spirv_vector_component_count(words, test_case.n));
            expect(!has_spirv_capability(words, spv::Capability::ReplicatedCompositesEXT));
            expect_no_nv_cooperative_vector(words);
        }
    };
    "spirv_ext_cooperative_vector_workgroup_load_store_is_exact"_test = [] {
        ScopedEnvironmentVariable disable_spirv_optimization{"LUISA_SPIRV_OPT_LEVEL", "0"};
        ScopedEnvironmentVariable clear_spirv_pass_override{"LUISA_SPIRV_OPT_PASSES", nullptr};
        Module module;
        auto *kernel = module.create_kernel();
        XIRBuilder builder;
        builder.set_insertion_point(kernel->create_body_block());
        constexpr auto n = 8u;
        auto *shared = builder.alloca_shared(Type::array(Type::of<float>(), n));
        auto *index = module.create_constant_zero(Type::of<uint32_t>());
        const float one = 1.0f;
        auto *one_constant = module.create_constant(Type::of<float>(), &one);
        auto *splat = builder.call(
            Type::cooperative_vector(Type::of<float>(), n),
            ResourceReadOp::COOPERATIVE_VECTOR_SPLAT, {one_constant});
        builder.call(ResourceWriteOp::COOPERATIVE_VECTOR_WORKGROUP_STORE, {shared, index, splat});
        auto *loaded = builder.call(
            Type::cooperative_vector(Type::of<float>(), n),
            ResourceReadOp::COOPERATIVE_VECTOR_WORKGROUP_LOAD, {shared, index});
        builder.return_void();
        expect(xir_verify_module(&module).succeeded());
        expect(lc::spirv::validate_spirv_xir_codegen_dialect(&module).succeeded());
        Kernel1D ast_kernel = []() noexcept {};
        kernel->set_block_size(ast_kernel.function()->function().block_size());
        auto compiled = lc::spirv::SpirvCodegenEntry::compile_spirv_xir(
            ast_kernel.function()->function(), &module,
            ShaderOption{.enable_cache = false},
            {.cooperative_vector_ext = true, .shader_long_vector = true});
        std::string diagnostics;
        expect(validates_spirv_vulkan_1_2(compiled.spv_bin, diagnostics)) << diagnostics;
        expect(eq(compiled.required_target_features,
            lc::spirv::target_feature::cooperative_vector_ext |
            lc::spirv::target_feature::shader_long_vector));
        expect(has_spirv_capability(compiled.spv_bin, spv::Capability::CooperativeVectorEXT));
        expect(has_spirv_capability(compiled.spv_bin, spv::Capability::LongVectorEXT));
        expect(has_spirv_extension(compiled.spv_bin, "SPV_EXT_cooperative_vector"));
        expect(has_spirv_extension(compiled.spv_bin, "SPV_EXT_long_vector"));
        expect_no_nv_cooperative_vector(compiled.spv_bin);
        expect(loaded != nullptr && splat != nullptr);
    };
    "spirv_ext_cooperative_vector_splat_and_cast_is_exact"_test = [] {
        ScopedEnvironmentVariable disable_spirv_optimization{"LUISA_SPIRV_OPT_LEVEL", "0"};
        ScopedEnvironmentVariable clear_spirv_pass_override{"LUISA_SPIRV_OPT_PASSES", nullptr};
        struct Case {
            uint32_t n;
            bool long_vector;
            bool replicated;
        };
        constexpr std::array cases{
            Case{4u, false, false},
            Case{4u, false, true},
            Case{8u, true, false},
            Case{8u, true, true}};
        for (auto test_case : cases) {
            Module module;
            auto *kernel = module.create_kernel();
            XIRBuilder builder;
            builder.set_insertion_point(kernel->create_body_block());
            const float one = 1.0f;
            auto *one_constant = module.create_constant(Type::of<float>(), &one);
            auto *splat = builder.call(
                Type::cooperative_vector(Type::of<float>(), test_case.n),
                ResourceReadOp::COOPERATIVE_VECTOR_SPLAT, {one_constant});
            auto *cast = builder.call(
                Type::cooperative_vector(Type::of<int32_t>(), test_case.n),
                ResourceReadOp::COOPERATIVE_VECTOR_CAST, {splat});
            builder.return_void();
            expect(xir_verify_module(&module).succeeded());
            expect(lc::spirv::validate_spirv_xir_codegen_dialect(&module).succeeded());
            Kernel1D ast_kernel = []() noexcept {};
            kernel->set_block_size(ast_kernel.function()->function().block_size());
            lc::spirv::SpirvTargetFeatures features{};
            features.cooperative_vector_ext = true;
            features.shader_long_vector = test_case.long_vector;
            features.shader_replicated_composites = test_case.replicated;
            auto compiled = lc::spirv::SpirvCodegenEntry::compile_spirv_xir(
                ast_kernel.function()->function(), &module,
                ShaderOption{.enable_cache = false}, features);
            std::string diagnostics;
            expect(validates_spirv_vulkan_1_2(compiled.spv_bin, diagnostics)) << diagnostics;
            auto expected = lc::spirv::target_feature::cooperative_vector_ext;
            if (test_case.long_vector) { expected |= lc::spirv::target_feature::shader_long_vector; }
            if (test_case.replicated) { expected |= lc::spirv::target_feature::shader_replicated_composites; }
            expect(eq(compiled.required_target_features, expected));
            expect(has_spirv_capability(compiled.spv_bin, spv::Capability::CooperativeVectorEXT));
            expect(has_spirv_extension(compiled.spv_bin, "SPV_EXT_cooperative_vector"));
            expect(eq(has_spirv_capability(compiled.spv_bin, spv::Capability::LongVectorEXT), test_case.long_vector));
            expect(eq(has_spirv_extension(compiled.spv_bin, "SPV_EXT_long_vector"), test_case.long_vector));
            expect(eq(has_spirv_capability(compiled.spv_bin, spv::Capability::ReplicatedCompositesEXT), test_case.replicated));
            expect(eq(has_spirv_extension(compiled.spv_bin, "SPV_EXT_replicated_composites"), test_case.replicated));
            expect(eq(has_spirv_opcode(compiled.spv_bin, spv::Op::OpCompositeConstructReplicateEXT), test_case.replicated));
            expect(has_spirv_opcode(compiled.spv_bin, spv::Op::OpConvertFToS));
            expect(has_spirv_vector_component_count(compiled.spv_bin, test_case.n));
            expect_no_nv_cooperative_vector(compiled.spv_bin);
            expect(cast != nullptr && splat != nullptr);
        }
    };
    "spirv_ext_cooperative_matrix_mul_and_mul_add_are_exact"_test = [] {
        ScopedEnvironmentVariable disable_spirv_optimization{"LUISA_SPIRV_OPT_LEVEL", "0"};
        ScopedEnvironmentVariable clear_spirv_pass_override{"LUISA_SPIRV_OPT_PASSES", nullptr};
        constexpr auto bindless_features =
            lc::spirv::target_feature::descriptor_indexing |
            lc::spirv::target_feature::runtime_descriptor_array |
            lc::spirv::target_feature::descriptor_binding_partially_bound |
            lc::spirv::target_feature::descriptor_binding_storage_buffer_update_after_bind |
            lc::spirv::target_feature::storage_buffer_array_dynamic_indexing;
        struct Case {
            bool bindless;
            bool mul_add;
            bool signed_int;
            uint32_t expected_mask;
        };
        constexpr auto signed_mul_mask =
            static_cast<uint32_t>(spv::CooperativeMatrixOperandsMask::MatrixBSignedComponentsKHR) |
            static_cast<uint32_t>(spv::CooperativeMatrixOperandsMask::MatrixResultSignedComponentsKHR);
        constexpr auto signed_mul_add_mask =
            signed_mul_mask |
            static_cast<uint32_t>(spv::CooperativeMatrixOperandsMask::MatrixCSignedComponentsKHR);
        constexpr std::array cases{
            Case{false, false, false, 0u},
            Case{true, false, false, 0u},
            Case{false, true, false, 0u},
            Case{true, true, false, 0u},
            Case{false, false, true, signed_mul_mask},
            Case{true, false, true, signed_mul_mask},
            Case{false, true, true, signed_mul_add_mask},
            Case{true, true, true, signed_mul_add_mask}};
        for (auto test_case : cases) {
            Module module;
            auto *kernel = module.create_kernel();
            auto *matrix_resource = test_case.bindless ?
                kernel->create_resource_argument(Type::of<BindlessArray>()) :
                kernel->create_resource_argument(Type::buffer(Type::of<void>()));
            auto *bias_resource = (!test_case.bindless && test_case.mul_add) ?
                kernel->create_resource_argument(Type::buffer(Type::of<void>())) : nullptr;
            XIRBuilder builder;
            builder.set_insertion_point(kernel->create_body_block());
            constexpr auto n = 4u;
            const float float_one = 1.0f;
            const int32_t int_one = 1;
            auto *scalar_constant = test_case.signed_int ?
                module.create_constant(Type::of<int32_t>(), &int_one) :
                module.create_constant(Type::of<float>(), &float_one);
            auto *element_type = test_case.signed_int ? Type::of<int32_t>() : Type::of<float>();
            auto *coop_type = Type::cooperative_vector(element_type, n);
            auto *input = builder.call(
                coop_type, ResourceReadOp::COOPERATIVE_VECTOR_SPLAT, {scalar_constant});
            auto *offset = module.create_constant_zero(Type::of<uint32_t>());
            const uint32_t one_u32 = 1u;
            auto *slot_one = module.create_constant(Type::of<uint32_t>(), &one_u32);
            const uint32_t interp_raw = static_cast<uint32_t>(
                test_case.signed_int ? CoopRefVecType::INT32 : CoopRefVecType::FLOAT32);
            auto *interp = module.create_constant(Type::of<uint32_t>(), &interp_raw);
            xir::ResourceReadInst *mul = nullptr;
            if (test_case.bindless) {
                if (test_case.mul_add) {
                    mul = builder.call(coop_type, ResourceReadOp::BINDLESS_COOPERATIVE_MUL_ADD,
                                    {matrix_resource, offset, offset, slot_one, offset, input, interp, interp});
                } else {
                    mul = builder.call(coop_type, ResourceReadOp::BINDLESS_COOPERATIVE_MUL,
                                    {matrix_resource, offset, offset, input, interp});
                }
            } else if (test_case.mul_add) {
                mul = builder.call(coop_type, ResourceReadOp::COOPERATIVE_MUL_ADD,
                                {matrix_resource, offset, bias_resource, offset, input, interp, interp});
            } else {
                mul = builder.call(coop_type, ResourceReadOp::COOPERATIVE_MUL,
                                {matrix_resource, offset, input, interp});
            }
            builder.return_void();
            expect(xir_verify_module(&module).succeeded());
            expect(lc::spirv::validate_spirv_xir_codegen_dialect(&module).succeeded());
            lc::spirv::SpirvTargetFeatures features{};
            features.cooperative_vector_ext = true;
            if (test_case.bindless) {
                features.descriptor_indexing = true;
                features.runtime_descriptor_array = true;
                features.descriptor_binding_partially_bound = true;
                features.descriptor_binding_storage_buffer_update_after_bind = true;
                features.storage_buffer_array_dynamic_indexing = true;
            }
            auto compiled = [&]() -> lc::spirv::SpirvResult {
                if (test_case.bindless) {
                    Kernel1D ast_kernel = [](BindlessVar) noexcept {};
                    kernel->set_block_size(ast_kernel.function()->function().block_size());
                    return lc::spirv::SpirvCodegenEntry::compile_spirv_xir(
                        ast_kernel.function()->function(), &module,
                        ShaderOption{.enable_cache = false}, features);
                }
                if (test_case.mul_add) {
                    Kernel1D ast_kernel = [](ByteBufferVar, ByteBufferVar) noexcept {};
                    kernel->set_block_size(ast_kernel.function()->function().block_size());
                    return lc::spirv::SpirvCodegenEntry::compile_spirv_xir(
                        ast_kernel.function()->function(), &module,
                        ShaderOption{.enable_cache = false}, features);
                }
                Kernel1D ast_kernel = [](ByteBufferVar) noexcept {};
                kernel->set_block_size(ast_kernel.function()->function().block_size());
                return lc::spirv::SpirvCodegenEntry::compile_spirv_xir(
                    ast_kernel.function()->function(), &module,
                    ShaderOption{.enable_cache = false}, features);
            }();
            std::string diagnostics;
            expect(validates_spirv_vulkan_1_2(compiled.spv_bin, diagnostics)) << diagnostics;
            auto expected = lc::spirv::target_feature::cooperative_vector_ext;
            if (test_case.bindless) { expected |= bindless_features; }
            expect(eq(compiled.required_target_features, expected));
            expect(has_spirv_capability(compiled.spv_bin, spv::Capability::CooperativeVectorEXT));
            expect(has_spirv_extension(compiled.spv_bin, "SPV_EXT_cooperative_vector"));
            expect(!has_spirv_capability(compiled.spv_bin, spv::Capability::CooperativeVectorTrainingEXT));
            expect(has_spirv_opcode(compiled.spv_bin, spv::Op::OpTypeCooperativeVectorMatrixEXT));
            expect(has_spirv_opcode(compiled.spv_bin, spv::Op::OpCooperativeVectorMatrixLoadEXT));
            auto expected_opcode = test_case.mul_add ?
                spv::Op::OpCooperativeVectorMatrixMulAddEXT :
                spv::Op::OpCooperativeVectorMatrixMulEXT;
            auto other_opcode = test_case.mul_add ?
                spv::Op::OpCooperativeVectorMatrixMulEXT :
                spv::Op::OpCooperativeVectorMatrixMulAddEXT;
            expect(has_spirv_opcode(compiled.spv_bin, expected_opcode));
            expect(!has_spirv_opcode(compiled.spv_bin, other_opcode));
            auto mask_facts = inspect_coop_vector_matrix_mul_mask(compiled.spv_bin, expected_opcode);
            expect(mask_facts.found);
            expect(mask_facts.valid_shape);
            expect(eq(mask_facts.mask, test_case.expected_mask));
            expect_no_nv_cooperative_vector(compiled.spv_bin);
            expect(mul != nullptr);
        }
    };
    "spirv_ext_cooperative_outer_product_accumulate_is_exact"_test = [] {
        ScopedEnvironmentVariable disable_spirv_optimization{"LUISA_SPIRV_OPT_LEVEL", "0"};
        ScopedEnvironmentVariable clear_spirv_pass_override{"LUISA_SPIRV_OPT_PASSES", nullptr};
        for (auto accumulator : {CoopRefVecType::FLOAT16, CoopRefVecType::FLOAT32}) {
            Module module;
            auto *kernel = module.create_kernel();
            auto *matrix_buffer = kernel->create_resource_argument(Type::buffer(Type::of<void>()));
            XIRBuilder builder;
            builder.set_insertion_point(kernel->create_body_block());
            const uint16_t half_one_bits = 0x3c00u;
            auto *half_one = module.create_constant(Type::of<half>(), &half_one_bits);
            auto *a = builder.call(Type::cooperative_vector(Type::of<half>(), 4u),
                            ResourceReadOp::COOPERATIVE_VECTOR_SPLAT, {half_one});
            auto *b = builder.call(Type::cooperative_vector(Type::of<half>(), 8u),
                            ResourceReadOp::COOPERATIVE_VECTOR_SPLAT, {half_one});
            auto *offset = module.create_constant_zero(Type::of<uint32_t>());
            const uint32_t interp_raw = static_cast<uint32_t>(accumulator);
            auto *interp = module.create_constant(Type::of<uint32_t>(), &interp_raw);
            builder.call(ResourceWriteOp::COOPERATIVE_OUTER_PRODUCT_ACCUMULATE,
                            {matrix_buffer, offset, a, b, interp});
            builder.return_void();
            expect(xir_verify_module(&module).succeeded());
            expect(lc::spirv::validate_spirv_xir_codegen_dialect(&module).succeeded());
            Kernel1D ast_kernel = [](ByteBufferVar) noexcept {};
            kernel->set_block_size(ast_kernel.function()->function().block_size());
            lc::spirv::SpirvTargetFeatures features{};
            features.cooperative_vector_ext = true;
            features.shader_long_vector = true;
            features.shader_float16 = true;
            auto compiled = lc::spirv::SpirvCodegenEntry::compile_spirv_xir(
                ast_kernel.function()->function(), &module,
                ShaderOption{.enable_cache = false}, features);
            std::string diagnostics;
            expect(validates_spirv_vulkan_1_2(compiled.spv_bin, diagnostics)) << diagnostics;
            expect(eq(compiled.required_target_features,
                lc::spirv::target_feature::cooperative_vector_ext |
                lc::spirv::target_feature::shader_long_vector |
                lc::spirv::target_feature::shader_float16));
            expect(has_spirv_capability(compiled.spv_bin, spv::Capability::CooperativeVectorEXT));
            expect(has_spirv_capability(compiled.spv_bin, spv::Capability::CooperativeVectorTrainingEXT));
            expect(has_spirv_extension(compiled.spv_bin, "SPV_EXT_cooperative_vector"));
            expect(has_spirv_capability(compiled.spv_bin, spv::Capability::LongVectorEXT));
            expect(has_spirv_extension(compiled.spv_bin, "SPV_EXT_long_vector"));
            expect(has_spirv_vector_component_count(compiled.spv_bin, 8u));
            expect(has_spirv_opcode(compiled.spv_bin, spv::Op::OpTypeCooperativeVectorMatrixEXT));
            expect(has_spirv_opcode(compiled.spv_bin, spv::Op::OpCooperativeVectorOuterProductEXT));
            expect(has_spirv_opcode(compiled.spv_bin, spv::Op::OpCooperativeVectorMatrixAccumulateEXT));
            auto accumulate_facts = inspect_coop_vector_accumulate_ext(compiled.spv_bin);
            expect(accumulate_facts.found);
            expect(eq(accumulate_facts.word_count, 4u));
            expect(accumulate_facts.layout_constant.has_value());
            if (accumulate_facts.layout_constant) {
                expect(eq(*accumulate_facts.layout_constant,
                            static_cast<uint32_t>(spv::CooperativeVectorMatrixLayout::TrainingOptimalEXT)));
            }
            expect_no_nv_cooperative_vector(compiled.spv_bin);
        }
    };
    "spirv_cooperative_vector_nv_takes_precedence_over_ext"_test = [] {
        ScopedEnvironmentVariable disable_spirv_optimization{"LUISA_SPIRV_OPT_LEVEL", "0"};
        ScopedEnvironmentVariable clear_spirv_pass_override{"LUISA_SPIRV_OPT_PASSES", nullptr};
        Module module;
        auto *kernel = module.create_kernel();
        XIRBuilder builder;
        builder.set_insertion_point(kernel->create_body_block());
        constexpr auto n = 8u;
        auto *shared = builder.alloca_shared(Type::array(Type::of<float>(), n));
        auto *index = module.create_constant_zero(Type::of<uint32_t>());
        const float one = 1.0f;
        auto *one_constant = module.create_constant(Type::of<float>(), &one);
        auto *splat = builder.call(
            Type::cooperative_vector(Type::of<float>(), n),
            ResourceReadOp::COOPERATIVE_VECTOR_SPLAT, {one_constant});
        builder.call(ResourceWriteOp::COOPERATIVE_VECTOR_WORKGROUP_STORE, {shared, index, splat});
        auto *loaded = builder.call(
            Type::cooperative_vector(Type::of<float>(), n),
            ResourceReadOp::COOPERATIVE_VECTOR_WORKGROUP_LOAD, {shared, index});
        builder.return_void();
        expect(xir_verify_module(&module).succeeded());
        expect(lc::spirv::validate_spirv_xir_codegen_dialect(&module).succeeded());
        Kernel1D ast_kernel = []() noexcept {};
        kernel->set_block_size(ast_kernel.function()->function().block_size());
        lc::spirv::SpirvTargetFeatures features{};
        features.cooperative_vector = true;
        features.cooperative_vector_ext = true;
        features.shader_replicated_composites = true;
        auto compiled = lc::spirv::SpirvCodegenEntry::compile_spirv_xir(
            ast_kernel.function()->function(), &module,
            ShaderOption{.enable_cache = false}, features);
        std::string diagnostics;
        expect(validates_spirv_vulkan_1_2(compiled.spv_bin, diagnostics)) << diagnostics;
        expect(eq(compiled.required_target_features,
            lc::spirv::target_feature::cooperative_vector |
            lc::spirv::target_feature::shader_replicated_composites));
        expect(has_spirv_capability(compiled.spv_bin, spv::Capability::CooperativeVectorNV));
        expect(has_spirv_extension(compiled.spv_bin, "SPV_NV_cooperative_vector"));
        expect(has_spirv_opcode(compiled.spv_bin, spv::Op::OpTypeCooperativeVectorNV));
        expect(has_spirv_opcode(compiled.spv_bin, spv::Op::OpCooperativeVectorLoadNV));
        expect(has_spirv_opcode(compiled.spv_bin, spv::Op::OpCooperativeVectorStoreNV));
        expect(!has_spirv_capability(compiled.spv_bin, spv::Capability::CooperativeVectorEXT));
        expect(!has_spirv_extension(compiled.spv_bin, "SPV_EXT_cooperative_vector"));
        expect(!has_spirv_extension(compiled.spv_bin, "SPV_EXT_long_vector"));
        expect(!has_spirv_capability(compiled.spv_bin, spv::Capability::LongVectorEXT));
        expect(!has_spirv_opcode(compiled.spv_bin, spv::Op::OpTypeCooperativeVectorMatrixEXT));
        expect(!has_spirv_opcode(compiled.spv_bin, spv::Op::OpCooperativeVectorMatrixLoadEXT));
        expect(loaded != nullptr && splat != nullptr);
    };
    "spirv_ext_cooperative_vector_survives_spirv_opt_levels_0_to_3"_test = [] {
        // Build live side-effecting EXT cooperative-vector kernels once, then
        // compile them through every spirv-opt preset. Direct load -> mul_add ->
        // store and splat -> cast -> store force DCE to keep the EXT matrix and
        // replicated-composite lowering paths alive.
        Module mul_module;
        auto *mul_kernel = mul_module.create_kernel();
        auto *matrix_buffer = mul_kernel->create_resource_argument(Type::buffer(Type::of<void>()));
        auto *bias_buffer = mul_kernel->create_resource_argument(Type::buffer(Type::of<void>()));
        auto *input_buffer = mul_kernel->create_resource_argument(Type::buffer(Type::of<void>()));
        auto *output_buffer = mul_kernel->create_resource_argument(Type::buffer(Type::of<void>()));
        XIRBuilder mul_builder;
        mul_builder.set_insertion_point(mul_kernel->create_body_block());
        constexpr auto n = 8u;
        auto *float_coop = Type::cooperative_vector(Type::of<float>(), n);
        auto *int_coop = Type::cooperative_vector(Type::of<int32_t>(), n);
        auto *offset = mul_module.create_constant_zero(Type::of<uint32_t>());
        const uint32_t offset64_raw = 64u;
        auto *offset64 = mul_module.create_constant(Type::of<uint32_t>(), &offset64_raw);
        const uint32_t interp_raw = static_cast<uint32_t>(CoopRefVecType::FLOAT32);
        auto *interp = mul_module.create_constant(Type::of<uint32_t>(), &interp_raw);
        auto *loaded = mul_builder.call(float_coop, ResourceReadOp::COOPERATIVE_VECTOR_LOAD, {input_buffer, offset});
        auto *mul_add = mul_builder.call(float_coop, ResourceReadOp::COOPERATIVE_MUL_ADD,
                            {matrix_buffer, offset, bias_buffer, offset, loaded, interp, interp});
        mul_builder.call(ResourceWriteOp::COOPERATIVE_VECTOR_STORE, {output_buffer, offset, mul_add});
        const float one = 1.0f;
        auto *one_constant = mul_module.create_constant(Type::of<float>(), &one);
        auto *splat = mul_builder.call(float_coop, ResourceReadOp::COOPERATIVE_VECTOR_SPLAT, {one_constant});
        auto *cast = mul_builder.call(int_coop, ResourceReadOp::COOPERATIVE_VECTOR_CAST, {splat});
        mul_builder.call(ResourceWriteOp::COOPERATIVE_VECTOR_STORE, {output_buffer, offset64, cast});
        mul_builder.return_void();
        expect(xir_verify_module(&mul_module).succeeded());
        expect(lc::spirv::validate_spirv_xir_codegen_dialect(&mul_module).succeeded());
        Kernel1D mul_ast_kernel = [](ByteBufferVar, ByteBufferVar, ByteBufferVar, ByteBufferVar) noexcept {};
        mul_kernel->set_block_size(mul_ast_kernel.function()->function().block_size());
        Module outer_module;
        auto *outer_kernel = outer_module.create_kernel();
        auto *outer_matrix_buffer = outer_kernel->create_resource_argument(Type::buffer(Type::of<void>()));
        XIRBuilder outer_builder;
        outer_builder.set_insertion_point(outer_kernel->create_body_block());
        const uint16_t half_one_bits = 0x3c00u;
        auto *half_one = outer_module.create_constant(Type::of<half>(), &half_one_bits);
        auto *half_coop = Type::cooperative_vector(Type::of<half>(), n);
        auto *a = outer_builder.call(half_coop, ResourceReadOp::COOPERATIVE_VECTOR_SPLAT, {half_one});
        auto *b = outer_builder.call(half_coop, ResourceReadOp::COOPERATIVE_VECTOR_SPLAT, {half_one});
        auto *outer_offset = outer_module.create_constant_zero(Type::of<uint32_t>());
        auto *outer_interp = outer_module.create_constant(Type::of<uint32_t>(), &interp_raw);
        outer_builder.call(ResourceWriteOp::COOPERATIVE_OUTER_PRODUCT_ACCUMULATE, {outer_matrix_buffer, outer_offset, a, b, outer_interp});
        outer_builder.return_void();
        expect(xir_verify_module(&outer_module).succeeded());
        expect(lc::spirv::validate_spirv_xir_codegen_dialect(&outer_module).succeeded());
        Kernel1D outer_ast_kernel = [](ByteBufferVar) noexcept {};
        outer_kernel->set_block_size(outer_ast_kernel.function()->function().block_size());
        for (auto level : {"0", "1", "2", "3"}) {
            ScopedEnvironmentVariable optimization_level{"LUISA_SPIRV_OPT_LEVEL", level};
            ScopedEnvironmentVariable clear_spirv_pass_override{"LUISA_SPIRV_OPT_PASSES", nullptr};
            lc::spirv::SpirvTargetFeatures features{};
            features.cooperative_vector_ext = true;
            features.shader_long_vector = true;
            features.shader_replicated_composites = true;
            auto mul_compiled = lc::spirv::SpirvCodegenEntry::compile_spirv_xir(
                mul_ast_kernel.function()->function(), &mul_module,
                ShaderOption{.enable_cache = false}, features);
            std::string mul_diagnostics;
            expect(validates_spirv_vulkan_1_2(mul_compiled.spv_bin, mul_diagnostics))
                << "opt level " << level << ": " << mul_diagnostics;
            expect(has_spirv_capability(mul_compiled.spv_bin, spv::Capability::CooperativeVectorEXT))
                << "opt level " << level;
            expect(has_spirv_capability(mul_compiled.spv_bin, spv::Capability::LongVectorEXT))
                << "opt level " << level;
            expect(has_spirv_extension(mul_compiled.spv_bin, "SPV_EXT_cooperative_vector"))
                << "opt level " << level;
            expect(has_spirv_extension(mul_compiled.spv_bin, "SPV_EXT_long_vector"))
                << "opt level " << level;
            expect(has_spirv_opcode(mul_compiled.spv_bin, spv::Op::OpTypeCooperativeVectorMatrixEXT))
                << "opt level " << level;
            expect(has_spirv_opcode(mul_compiled.spv_bin, spv::Op::OpCooperativeVectorMatrixLoadEXT))
                << "opt level " << level;
            expect(has_spirv_opcode(mul_compiled.spv_bin, spv::Op::OpCooperativeVectorMatrixMulAddEXT))
                << "opt level " << level;
            expect_no_nv_cooperative_vector(mul_compiled.spv_bin);
            features.shader_float16 = true;
            auto outer_compiled = lc::spirv::SpirvCodegenEntry::compile_spirv_xir(
                outer_ast_kernel.function()->function(), &outer_module,
                ShaderOption{.enable_cache = false}, features);
            std::string outer_diagnostics;
            expect(validates_spirv_vulkan_1_2(outer_compiled.spv_bin, outer_diagnostics))
                << "opt level " << level << ": " << outer_diagnostics;
            expect(has_spirv_capability(outer_compiled.spv_bin, spv::Capability::CooperativeVectorEXT))
                << "opt level " << level;
            expect(has_spirv_capability(outer_compiled.spv_bin, spv::Capability::CooperativeVectorTrainingEXT))
                << "opt level " << level;
            expect(has_spirv_capability(outer_compiled.spv_bin, spv::Capability::LongVectorEXT))
                << "opt level " << level;
            expect(has_spirv_opcode(outer_compiled.spv_bin, spv::Op::OpTypeCooperativeVectorMatrixEXT))
                << "opt level " << level;
            expect(has_spirv_opcode(outer_compiled.spv_bin, spv::Op::OpCooperativeVectorOuterProductEXT))
                << "opt level " << level;
            expect(has_spirv_opcode(outer_compiled.spv_bin, spv::Op::OpCooperativeVectorMatrixAccumulateEXT))
                << "opt level " << level;
            expect_no_nv_cooperative_vector(outer_compiled.spv_bin);
        }
        expect(loaded != nullptr && mul_add != nullptr && splat != nullptr && cast != nullptr && a != nullptr && b != nullptr);
    };
    return 0;
}
