#include "ut/ut.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <spirv-tools/libspirv.hpp>
#include <spirv-tools/optimizer.hpp>
#include <spirv/unified1/spirv.hpp11>

#include "spirv_codegen/optimizer.h"
#include <luisa/core/platform.h>
#include <luisa/core/stl/format.h>
#include <luisa/core/stl/optional.h>
#include <luisa/core/stl/string.h>

using namespace boost::ut;
using namespace boost::ut::literals;

namespace {

constexpr auto dead_arithmetic_module = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main"
OpExecutionMode %main LocalSize 1 1 1
%void = OpTypeVoid
%function = OpTypeFunction %void
%uint = OpTypeInt 32 0
%one = OpConstant %uint 1
%main = OpFunction %void None %function
%entry = OpLabel
%dead = OpIAdd %uint %one %one
OpReturn
OpFunctionEnd
)";

constexpr auto dead_subgroup_arithmetic_module = R"(
OpCapability Shader
OpCapability GroupNonUniformArithmetic
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main"
OpExecutionMode %main LocalSize 1 1 1
%void = OpTypeVoid
%function = OpTypeFunction %void
%uint = OpTypeInt 32 0
%subgroup = OpConstant %uint 3
%one = OpConstant %uint 1
%main = OpFunction %void None %function
%entry = OpLabel
%dead = OpGroupNonUniformIAdd %uint %subgroup Reduce %one
OpReturn
OpFunctionEnd
)";

constexpr auto dead_float64_arithmetic_module = R"(
OpCapability Shader
OpCapability Float64
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main"
OpExecutionMode %main LocalSize 1 1 1
%void = OpTypeVoid
%function = OpTypeFunction %void
%double = OpTypeFloat 64
%one = OpConstant %double 1
%main = OpFunction %void None %function
%entry = OpLabel
%dead = OpFAdd %double %one %one
OpReturn
OpFunctionEnd
)";

constexpr auto storage_only_uniform_16_module = R"(
OpCapability Shader
OpCapability UniformAndStorageBuffer16BitAccess
OpExtension "SPV_KHR_16bit_storage"
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %ubo
OpExecutionMode %main LocalSize 1 1 1
OpDecorate %block Block
OpMemberDecorate %block 0 Offset 0
OpDecorate %ubo DescriptorSet 0
OpDecorate %ubo Binding 0
%void = OpTypeVoid
%function = OpTypeFunction %void
%short = OpTypeInt 16 1
%block = OpTypeStruct %short
%uniform_block_ptr = OpTypePointer Uniform %block
%ubo = OpVariable %uniform_block_ptr Uniform
%main = OpFunction %void None %function
%entry = OpLabel
OpReturn
OpFunctionEnd
)";

constexpr auto unsupported_mixed_capability_module = R"(
OpCapability Shader
OpCapability GroupNonUniform
OpCapability GroupNonUniformArithmetic
OpCapability GroupNonUniformShuffle
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main"
OpExecutionMode %main LocalSize 1 1 1
%void = OpTypeVoid
%function = OpTypeFunction %void
%uint = OpTypeInt 32 0
%subgroup = OpConstant %uint 3
%one = OpConstant %uint 1
%main = OpFunction %void None %function
%entry = OpLabel
%collective = OpGroupNonUniformIAdd %uint %subgroup Reduce %one
%dead = OpIAdd %uint %one %one
OpReturn
OpFunctionEnd
)";

// A loop-local floating-point definition may be referenced by a module-scope
// annotation while an independent loop-local definition escapes through the
// merge. The annotation is present in def-use, but is not an executable CFG
// use and therefore must neither invalidate LCSSA nor be rewritten by LCSSA
// construction.
constexpr auto annotated_loop_lcssa_module = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %condition_buffer
OpExecutionMode %main LocalSize 1 1 1
OpDecorate %condition_block Block
OpMemberDecorate %condition_block 0 Offset 0
OpDecorate %condition_buffer DescriptorSet 0
OpDecorate %condition_buffer Binding 0
OpDecorate %sum NoContraction
%void = OpTypeVoid
%bool = OpTypeBool
%float = OpTypeFloat 32
%uint = OpTypeInt 32 0
%function = OpTypeFunction %void
%condition_block = OpTypeStruct %uint
%condition_block_ptr = OpTypePointer Uniform %condition_block
%condition_uint_ptr = OpTypePointer Uniform %uint
%condition_buffer = OpVariable %condition_block_ptr Uniform
%zero = OpConstant %uint 0
%one = OpConstant %uint 1
%limit = OpConstant %uint 4
%float_zero = OpConstant %float 0
%float_one = OpConstant %float 1
%main = OpFunction %void None %function
%entry = OpLabel
%condition_address = OpAccessChain %condition_uint_ptr %condition_buffer %zero
%condition_value = OpLoad %uint %condition_address
%condition = OpINotEqual %bool %condition_value %zero
OpBranch %header
%header = OpLabel
%index = OpPhi %uint %zero %entry %next %continue
%accumulator = OpPhi %float %float_zero %entry %sum %continue
OpLoopMerge %merge %continue None
OpBranch %body
%body = OpLabel
%sum = OpFAdd %float %accumulator %float_one
OpSelectionMerge %selection_merge None
OpBranchConditional %condition %selection_true %selection_false
%selection_true = OpLabel
OpBranch %selection_merge
%selection_false = OpLabel
OpBranch %selection_merge
%selection_merge = OpLabel
OpBranch %continue
%continue = OpLabel
%next = OpIAdd %uint %index %one
%more = OpULessThan %bool %next %limit
OpBranchConditional %more %header %merge
%merge = OpLabel
%final = OpFAdd %float %accumulator %float_one
OpReturn
OpFunctionEnd
)";

[[nodiscard]] std::string replace_placeholder(
    std::string text, luisa::string_view placeholder,
    luisa::string_view replacement) {
    auto offset = text.find(placeholder.data(), 0u, placeholder.size());
    expect(offset != std::string::npos)
        << "the SPIR-V optimizer fixture template must contain its placeholder";
    if (offset != std::string::npos) {
        text.replace(offset, placeholder.size(),
                     replacement.data(), replacement.size());
    }
    return text;
}

// ---------------------------------------------------------------------------
// DXC-parity transformation fixtures
//
// Every fixture below is assembled and validated before optimization. The
// shared prologue declares one StorageBuffer block and loads its inputs; the
// body under test writes its result back into that block so the arithmetic
// cannot be removed by dead-code elimination and the assertion therefore
// observes a live transformation instead of registration bookkeeping.
// ---------------------------------------------------------------------------

// One StorageBuffer block of four float32 slots: three inputs and one output.
constexpr auto float_storage_module_prefix = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %out
OpExecutionMode %main LocalSize 1 1 1
OpDecorate %block Block
OpMemberDecorate %block 0 Offset 0
OpMemberDecorate %block 1 Offset 4
OpMemberDecorate %block 2 Offset 8
OpMemberDecorate %block 3 Offset 12
OpDecorate %out DescriptorSet 0
OpDecorate %out Binding 0
$extra_decorations
%void = OpTypeVoid
%bool = OpTypeBool
%float = OpTypeFloat 32
%uint = OpTypeInt 32 0
%function = OpTypeFunction %void
%block = OpTypeStruct %float %float %float %float
%block_ptr = OpTypePointer StorageBuffer %block
%float_ptr = OpTypePointer StorageBuffer %float
%out = OpVariable %block_ptr StorageBuffer
%zero = OpConstant %uint 0
%one = OpConstant %uint 1
%two = OpConstant %uint 2
%three = OpConstant %uint 3
$extra_declarations
%main = OpFunction %void None %function
%entry = OpLabel
%a_ptr = OpAccessChain %float_ptr %out %zero
%a = OpLoad %float %a_ptr
%b_ptr = OpAccessChain %float_ptr %out %one
%b = OpLoad %float %b_ptr
%c_ptr = OpAccessChain %float_ptr %out %two
%c = OpLoad %float %c_ptr
%dst_ptr = OpAccessChain %float_ptr %out %three
)";

// One StorageBuffer block of two uint32 slots: one input and one output.
constexpr auto uint_storage_module_prefix = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %out
OpExecutionMode %main LocalSize 1 1 1
OpDecorate %block Block
OpMemberDecorate %block 0 Offset 0
OpMemberDecorate %block 1 Offset 4
OpDecorate %out DescriptorSet 0
OpDecorate %out Binding 0
$extra_decorations
%void = OpTypeVoid
%bool = OpTypeBool
%uint = OpTypeInt 32 0
%function = OpTypeFunction %void
%block = OpTypeStruct %uint %uint
%block_ptr = OpTypePointer StorageBuffer %block
%uint_ptr = OpTypePointer StorageBuffer %uint
%out = OpVariable %block_ptr StorageBuffer
%zero = OpConstant %uint 0
%one = OpConstant %uint 1
%four = OpConstant %uint 4
%seven = OpConstant %uint 7
%eight = OpConstant %uint 8
%nine = OpConstant %uint 9
%false = OpConstantFalse %bool
%main = OpFunction %void None %function
%entry = OpLabel
%value_ptr = OpAccessChain %uint_ptr %out %zero
%value = OpLoad %uint %value_ptr
%dst_ptr = OpAccessChain %uint_ptr %out %one
)";

constexpr auto storage_module_suffix = R"(
OpReturn
OpFunctionEnd
)";

// %sum = %a * %b + %c, stored live.
constexpr auto fma_contraction_body = R"(
%product = OpFMul %float %a %b
%sum = OpFAdd %float %product %c
OpStore %dst_ptr %sum
)";

// Null constants must become negative zero when FSub is rewritten as FMA.
// Reusing positive zero changes cases such as -0 - (+0 * b) from -0 to +0.
constexpr auto fma_null_multiplicand_subtraction_body = R"(
%product = OpFMul %float %positive_zero %b
%difference = OpFSub %float %a %product
OpStore %dst_ptr %difference
)";

constexpr auto fma_null_vector_subtrahend_module = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %out
OpExecutionMode %main LocalSize 1 1 1
OpDecorate %block Block
OpMemberDecorate %block 0 Offset 0
OpMemberDecorate %block 1 Offset 8
OpMemberDecorate %block 2 Offset 16
OpDecorate %out DescriptorSet 0
OpDecorate %out Binding 0
%void = OpTypeVoid
%float = OpTypeFloat 32
%v2float = OpTypeVector %float 2
%uint = OpTypeInt 32 0
%function = OpTypeFunction %void
%block = OpTypeStruct %v2float %v2float %v2float
%block_ptr = OpTypePointer StorageBuffer %block
%v2float_ptr = OpTypePointer StorageBuffer %v2float
%out = OpVariable %block_ptr StorageBuffer
%zero = OpConstant %uint 0
%one = OpConstant %uint 1
%two = OpConstant %uint 2
%positive_zero = OpConstantNull %v2float
%main = OpFunction %void None %function
%entry = OpLabel
%a_ptr = OpAccessChain %v2float_ptr %out %zero
%a = OpLoad %v2float %a_ptr
%b_ptr = OpAccessChain %v2float_ptr %out %one
%b = OpLoad %v2float %b_ptr
%dst_ptr = OpAccessChain %v2float_ptr %out %two
%product = OpFMul %v2float %a %b
%difference = OpFSub %v2float %product %positive_zero
OpStore %dst_ptr %difference
OpReturn
OpFunctionEnd
)";

// Nested division (a / b) / c, stored live.
constexpr auto nested_division_body = R"(
%inner = OpFDiv %float %a %b
%outer = OpFDiv %float %inner %c
OpStore %dst_ptr %outer
)";

// Two quotients sharing one denominator, both stored live.
constexpr auto common_denominator_division_body = R"(
%first = OpFDiv %float %a %c
OpStore %dst_ptr %first
%second = OpFDiv %float %b %c
OpStore %b_ptr %second
)";

// Integer multiply by a power of two, stored live.
constexpr auto strength_reduction_body = R"(
%product = OpIMul %uint %value %eight
OpStore %dst_ptr %product
)";

// Boolean select consumed by a live uint select so neither the condition nor
// the result can be discarded. select(cond, x, false) is rewritten into
// OpLogicalAnd by BooleanSimplifyPass; the constant-arm forms are already
// folded by the shared instruction-folding rules, which is why this fixture
// uses a non-constant left arm to keep the BooleanSimplify-specific rewrite
// observable in the whole-pipeline result.
constexpr auto boolean_simplify_body = R"(
%zero_value = OpINotEqual %bool %value %zero
%one_value = OpINotEqual %bool %value %one
%selected = OpSelect %bool %zero_value %one_value %false
%picked = OpSelect %uint %selected %seven %nine
OpStore %dst_ptr %picked
)";

// Small eligible counted loop whose accumulator escapes through the storage
// block, so a folded trip count remains observable in the final binary.
constexpr auto accumulator_loop_body = R"(
OpBranch %header
%header = OpLabel
%index = OpPhi %uint %zero %entry %next %continue
%accumulator = OpPhi %uint %zero %entry %accumulated %continue
%condition = OpULessThan %bool %index %four
OpLoopMerge %merge %continue $loop_control
OpBranchConditional %condition %body %merge
%body = OpLabel
%accumulated = OpIAdd %uint %accumulator %index
OpBranch %continue
%continue = OpLabel
%next = OpIAdd %uint %index %one
OpBranch %header
%merge = OpLabel
OpStore %dst_ptr %accumulator
)";

[[nodiscard]] std::string float_storage_module(
    luisa::string_view body, luisa::string_view extra_decorations = {},
    luisa::string_view extra_declarations = {}) {
    auto module = replace_placeholder(
        std::string{float_storage_module_prefix},
        "$extra_decorations", extra_decorations);
    module = replace_placeholder(
        std::move(module), "$extra_declarations", extra_declarations);
    module += std::string{body};
    module += std::string{storage_module_suffix};
    return module;
}

[[nodiscard]] std::string uint_storage_module(
    luisa::string_view body, luisa::string_view extra_decorations = {}) {
    auto module = replace_placeholder(
        std::string{uint_storage_module_prefix},
        "$extra_decorations", extra_decorations);
    module += std::string{body};
    module += std::string{storage_module_suffix};
    return module;
}

[[nodiscard]] std::string make_accumulator_loop_module(
    luisa::string_view loop_control) {
    return uint_storage_module(replace_placeholder(
        std::string{accumulator_loop_body}, "$loop_control", loop_control));
}

// Native `compute` preset sequence (mirrors DXC RegisterPerformancePasses minus
// WrapOpKill/MergeReturn/InlineExhaustive/EliminateDeadFunctions which XIR
// already handles, plus bounded tail passes). Note `loop-unroll` is conditional
// on input explicit `Unroll` loop control, and `float-div-opt` on fast-math.
constexpr std::string_view compute_prefix_before_unroll[] = {
    "dead-branch-elim",
    "adce",
    "private-to-local",
    "local-single-block-load-store-elim",
    "local-single-store-elim",
    "adce",
    "scalar-replacement",
    "local-access-chain-convert",
    "local-single-block-load-store-elim",
    "local-single-store-elim",
    "adce",
    "local-multi-store-elim",
    "adce",
    "ccp",
    "adce",
};

constexpr std::string_view compute_suffix_after_unroll[] = {
    "dead-branch-elim",
    "redundancy-elimination",
    "combine-access-chains",
    "simplification",
    "scalar-replacement",
    "local-access-chain-convert",
    "local-single-block-load-store-elim",
    "local-single-store-elim",
    "adce",
    "ssa-rewrite",
    "adce",
    "vector-dce",
    "dead-insert-elim",
    "dead-branch-elim",
    "simplification",
    "if-conversion",
    "copy-propagate-arrays",
    "reduce-load-size",
    "adce",
    "block-merge",
    "redundancy-elimination",
    "dead-branch-elim",
    "block-merge",
    "simplification",
    "cfg-cleanup",
    "strength-reduction",
    "boolean-simplify",
};

constexpr std::string_view compute_tail_after_float_div_opt[] = {
    "insert-extract-elim",
    "eliminate-dead-members",
    "eliminate-dead-constant",
    "dead-variable-elimination",
    "spread-volatile-semantics",
    "compact-ids",
};

// The complete stock spvtools::Optimizer::RegisterPerformancePasses(false)
// pipeline at the vendored revision
// (src/ext/SPIRV-Tools/source/opt/optimizer.cpp L185-230), flattened in
// registration order for the `full` preset. 44 passes.
constexpr std::string_view stock_performance_passes[] = {
    // structural normalization
    "wrap-op-kill",
    "dead-branch-elim",
    "merge-return",
    "inline-exhaustive",
    "eliminate-dead-functions",
    "adce",
    "private-to-local",
    // local memory, aggregates, and scalar SSA
    "local-single-block-load-store-elim",
    "local-single-store-elim",
    "adce",
    "scalar-replacement",
    "local-access-chain-convert",
    "local-single-block-load-store-elim",
    "local-single-store-elim",
    "adce",
    "local-multi-store-elim",
    "adce",
    "ccp",
    "adce",
    "loop-unroll",
    "dead-branch-elim",
    "redundancy-elimination",
    "combine-access-chains",
    "simplification",
    "scalar-replacement",
    "local-access-chain-convert",
    "local-single-block-load-store-elim",
    "local-single-store-elim",
    "adce",
    "ssa-rewrite",
    "adce",
    "vector-dce",
    "dead-insert-elim",
    "dead-branch-elim",
    "simplification",
    "if-conversion",
    "copy-propagate-arrays",
    "reduce-load-size",
    "adce",
    "block-merge",
    "redundancy-elimination",
    "dead-branch-elim",
    "block-merge",
    "simplification",
};

constexpr std::string_view full_safe_tail_before_fdiv[] = {
    "private-to-local",
    "copy-propagate-arrays",
    "strength-reduction",
    "boolean-simplify",
};

constexpr std::string_view full_safe_tail_after_fdiv[] = {
    "insert-extract-elim",
    "spread-volatile-semantics",
    "compact-ids",
};

// The lightweight preset is the intentionally minimal native chain.
constexpr std::string_view lightweight_passes[] = {
    "adce",
    "block-merge",
    "simplification",
    "dead-branch-elim",
};

constexpr std::string_view native_capability_trim_pass = "trim-capabilities";

template<size_t N>
void append_pass_names(std::vector<std::string> &out,
                       const std::string_view (&names)[N]) {
    for (auto name : names) { out.emplace_back(name); }
}

static_assert(std::size(stock_performance_passes) == 44u);
static_assert(std::size(lightweight_passes) == 4u);

[[nodiscard]] std::vector<std::string> expected_compute_pass_sequence(
    bool has_explicit_unroll, bool enable_fast_math) {
    std::vector<std::string> expected;
    append_pass_names(expected, compute_prefix_before_unroll);
    if (has_explicit_unroll) { expected.emplace_back("loop-unroll"); }
    append_pass_names(expected, compute_suffix_after_unroll);
    if (enable_fast_math) { expected.emplace_back("float-div-opt"); }
    append_pass_names(expected, compute_tail_after_float_div_opt);
    expected.emplace_back(native_capability_trim_pass);
    return expected;
}

[[nodiscard]] std::vector<std::string> expected_full_pass_sequence(
    bool enable_fast_math) {
    std::vector<std::string> expected;
    append_pass_names(expected, stock_performance_passes);
    append_pass_names(expected, full_safe_tail_before_fdiv);
    if (enable_fast_math) { expected.emplace_back("float-div-opt"); }
    append_pass_names(expected, full_safe_tail_after_fdiv);
    expected.emplace_back(native_capability_trim_pass);
    return expected;
}

[[nodiscard]] std::vector<std::string> expected_lightweight_pass_sequence() {
    std::vector<std::string> expected;
    append_pass_names(expected, lightweight_passes);
    expected.emplace_back(native_capability_trim_pass);
    return expected;
}

void expect_exact_pass_sequence(
    const lc::spirv::SpirvOptimizerReport &report,
    const std::vector<std::string> &expected) {
    expect(report.registered_passes.size() == expected.size())
        << "registered pass count mismatch (got "
        << report.registered_passes.size()
        << ", expected " << expected.size() << ")";
    auto shared = std::min<size_t>(report.registered_passes.size(),
                                   expected.size());
    for (auto index = 0u; index < shared; ++index) {
        expect(report.registered_passes[index] == expected[index].c_str())
            << "registered pass #" << index << " must be '"
            << expected[index].c_str() << "', found '"
            << report.registered_passes[index].c_str() << "'";
    }
}

void expect_optimizer_report_ok(const lc::spirv::SpirvOptimizerReport &report) {
    expect(report.attempted);
    expect(report.succeeded)
        << "the SPIR-V optimizer must succeed: "
        << report.diagnostics.c_str();
    expect(report.output_validated);
    expect(report.diagnostics.find("failed") == luisa::string::npos)
        << "a successful run must not report a failure diagnostic";
}

// ---------------------------------------------------------------------------
// SPIR-V inspection helpers (test-local)
// ---------------------------------------------------------------------------

constexpr size_t kSpirvHeaderWordCount = 5u;

struct SpirvInstructionRef {
    spv::Op opcode{spv::Op::OpNop};
    size_t offset{0u};
};

// Returns the first instruction with |opcode|, or nothing when the module has
// none.
[[nodiscard]] std::optional<SpirvInstructionRef> find_instruction(
    const std::vector<uint32_t> &words, spv::Op opcode) {
    for (size_t offset = kSpirvHeaderWordCount; offset < words.size();) {
        auto word_count = static_cast<size_t>(words[offset] >> 16u);
        if (word_count == 0u || word_count > words.size() - offset) { break; }
        if (static_cast<spv::Op>(words[offset] & 0xffffu) == opcode) {
            return SpirvInstructionRef{opcode, offset};
        }
        offset += word_count;
    }
    return std::nullopt;
}

[[nodiscard]] size_t count_instructions(const std::vector<uint32_t> &words,
                                        spv::Op opcode) {
    size_t count = 0u;
    for (size_t offset = kSpirvHeaderWordCount; offset < words.size();) {
        auto word_count = static_cast<size_t>(words[offset] >> 16u);
        if (word_count == 0u || word_count > words.size() - offset) { break; }
        if (static_cast<spv::Op>(words[offset] & 0xffffu) == opcode) { ++count; }
        offset += word_count;
    }
    return count;
}

[[nodiscard]] bool declares_capability(const std::vector<uint32_t> &words,
                                       spv::Capability capability) {
    for (size_t offset = kSpirvHeaderWordCount; offset < words.size();) {
        auto word_count = static_cast<size_t>(words[offset] >> 16u);
        if (word_count == 0u || word_count > words.size() - offset) { break; }
        if (static_cast<spv::Op>(words[offset] & 0xffffu) ==
                spv::Op::OpCapability &&
            word_count == 2u &&
            static_cast<spv::Capability>(words[offset + 1u]) == capability) {
            return true;
        }
        offset += word_count;
    }
    return false;
}

// |literal| is compared against the NUL-terminated operand of OpExtension.
[[nodiscard]] bool declares_extension(const std::vector<uint32_t> &words,
                                      std::string_view literal) {
    for (size_t offset = kSpirvHeaderWordCount; offset < words.size();) {
        auto word_count = static_cast<size_t>(words[offset] >> 16u);
        if (word_count == 0u || word_count > words.size() - offset) { break; }
        if (static_cast<spv::Op>(words[offset] & 0xffffu) ==
            spv::Op::OpExtension) {
            auto *bytes = reinterpret_cast<const char *>(words.data() + offset + 1u);
            auto byte_count = (word_count - 1u) * sizeof(uint32_t);
            auto length = size_t{0u};
            while (length < byte_count && bytes[length] != '\0') { ++length; }
            if (length < byte_count &&
                std::string_view{bytes, length} == literal) {
                return true;
            }
        }
        offset += word_count;
    }
    return false;
}

// Counts GLSL.std.450 Fma extended instructions (opcode 50) without depending
// on how a disassembler renders the extended-instruction literal.
[[nodiscard]] size_t count_glsl_fma(const std::vector<uint32_t> &words) {
    constexpr auto glsl_std_450_fma = 50u;
    size_t count = 0u;
    for (size_t offset = kSpirvHeaderWordCount; offset < words.size();) {
        auto word_count = static_cast<size_t>(words[offset] >> 16u);
        if (word_count == 0u || word_count > words.size() - offset) { break; }
        // OpExtInst: word 3 is the instruction set, word 4 the literal.
        if (static_cast<spv::Op>(words[offset] & 0xffffu) ==
                spv::Op::OpExtInst &&
            word_count >= 5u && words[offset + 4u] == glsl_std_450_fma) {
            ++count;
        }
        offset += word_count;
    }
    return count;
}

// Resolves the definition of |result_id| for the instruction kinds this test
// file inspects. Each listed instruction encodes a result type in word 2 and a
// result id in word 3.
[[nodiscard]] std::optional<SpirvInstructionRef> find_definition(
    const std::vector<uint32_t> &words, uint32_t result_id) {
    constexpr spv::Op result_defining_opcodes[] = {
        spv::Op::OpConstant,
        spv::Op::OpConstantComposite,
        spv::Op::OpConstantNull,
        spv::Op::OpLoad,
        spv::Op::OpAccessChain,
        spv::Op::OpPhi,
        spv::Op::OpFAdd,
        spv::Op::OpFSub,
        spv::Op::OpFMul,
        spv::Op::OpFDiv,
        spv::Op::OpIAdd,
        spv::Op::OpIMul,
        spv::Op::OpShiftLeftLogical,
        spv::Op::OpSelect,
        spv::Op::OpLogicalNot,
        spv::Op::OpULessThan,
        spv::Op::OpINotEqual,
        spv::Op::OpExtInst,
        spv::Op::OpFmaKHR,
        spv::Op::OpLogicalAnd,
    };
    for (size_t offset = kSpirvHeaderWordCount; offset < words.size();) {
        auto word_count = static_cast<size_t>(words[offset] >> 16u);
        if (word_count == 0u || word_count > words.size() - offset) { break; }
        auto opcode = static_cast<spv::Op>(words[offset] & 0xffffu);
        for (auto candidate : result_defining_opcodes) {
            if (opcode == candidate && word_count >= 3u &&
                words[offset + 2u] == result_id) {
                return SpirvInstructionRef{opcode, offset};
            }
        }
        offset += word_count;
    }
    return std::nullopt;
}

// Returns the declaring opcode of a type id.
[[nodiscard]] spv::Op type_declaration_opcode(
    const std::vector<uint32_t> &words, uint32_t result_id) {
    for (size_t offset = kSpirvHeaderWordCount; offset < words.size();) {
        auto word_count = static_cast<size_t>(words[offset] >> 16u);
        if (word_count == 0u || word_count > words.size() - offset) { break; }
        auto opcode = static_cast<spv::Op>(words[offset] & 0xffffu);
        if ((opcode == spv::Op::OpTypeBool || opcode == spv::Op::OpTypeInt ||
             opcode == spv::Op::OpTypeFloat || opcode == spv::Op::OpTypeVector) &&
            word_count >= 2u && words[offset + 1u] == result_id) {
            return opcode;
        }
        offset += word_count;
    }
    return spv::Op::OpNop;
}

// Returns the stored object id of the module's single OpStore so a test can
// prove that the transformation it exercises reaches live memory.
[[nodiscard]] std::optional<uint32_t> single_store_object_id(
    const std::vector<uint32_t> &words) {
    auto instruction = find_instruction(words, spv::Op::OpStore);
    if (!instruction) { return std::nullopt; }
    return words[instruction->offset + 2u];
}

// Returns the OpFDiv denominator (in operand 1) of |ref|.
[[nodiscard]] uint32_t fdiv_denominator(const std::vector<uint32_t> &words,
                                        const SpirvInstructionRef &ref) {
    return words[ref.offset + 4u];
}

void set_environment_variable(const char *name, const char *value) noexcept {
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
    ScopedEnvironmentVariable(const char *name, const char *value) noexcept
        : _name{name} {
        if (auto previous = std::getenv(name)) { _previous.emplace(previous); }
        set_environment_variable(name, value);
    }
    ~ScopedEnvironmentVariable() noexcept {
        set_environment_variable(_name, _previous ? _previous->c_str() : nullptr);
    }
    ScopedEnvironmentVariable(const ScopedEnvironmentVariable &) = delete;
    ScopedEnvironmentVariable &operator=(const ScopedEnvironmentVariable &) = delete;
};

// On-error dump fixtures. Every dump test owns a fresh directory so a leftover
// artifact from another test can neither satisfy nor invalidate a file count.
[[nodiscard]] std::filesystem::path make_fresh_dump_directory() noexcept {
    static std::atomic<uint64_t> counter{0u};
    std::error_code error;
    auto base = std::filesystem::temp_directory_path(error);
    if (error || base.empty()) { base = std::filesystem::path{"."}; }
    auto name = luisa::format(
        "luisa_spirv_dump_{}_{:x}",
        std::chrono::steady_clock::now().time_since_epoch().count(),
        counter.fetch_add(1u, std::memory_order_relaxed));
    auto directory = base / luisa::platform::path_from_narrow(name);
    error.clear();
    std::filesystem::remove_all(directory, error);
    error.clear();
    std::filesystem::create_directories(directory, error);
    return error ? std::filesystem::path{} : directory;
}

// Relative file names of every regular file in `directory`, sorted so an
// assertion reports a stable list.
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

// Removes the optimizer environment knobs that would otherwise change the
// registered sequence, the iteration cap, or the optimizer options behind a
// test's back.
class ScopedDefaultOptimizerEnvironment {
private:
    ScopedEnvironmentVariable _pass_flags{"LUISA_SPIRV_OPT_PASS_FLAGS", nullptr};
    ScopedEnvironmentVariable _max_iterations{
        "LUISA_SPIRV_OPT_MAX_ITERATIONS", nullptr};
    ScopedEnvironmentVariable _sroa_limit{
        "LUISA_SPIRV_OPT_SROA_LIMIT", nullptr};
    ScopedEnvironmentVariable _max_id_bound{
        "LUISA_SPIRV_OPT_MAX_ID_BOUND", nullptr};
    ScopedEnvironmentVariable _preserve_bindings{
        "LUISA_SPIRV_OPT_PRESERVE_BINDINGS", nullptr};

public:
    ScopedDefaultOptimizerEnvironment() noexcept = default;
};

[[nodiscard]] std::vector<uint32_t> assemble_test_module(
    luisa::string_view assembly = dead_arithmetic_module) {
    spvtools::SpirvTools tools{SPV_ENV_VULKAN_1_2};
    std::vector<uint32_t> words;
    expect(tools.Assemble(std::string{assembly}, &words))
        << "failed to assemble the SPIR-V optimizer fixture";
    expect(tools.Validate(words))
        << "SPIR-V optimizer fixture must validate before optimization";
    return words;
}

[[nodiscard]] std::string disassemble(const std::vector<uint32_t> &words) {
    spvtools::SpirvTools tools{SPV_ENV_VULKAN_1_2};
    std::string text;
    expect(tools.Disassemble(words.data(), words.size(), &text))
        << "failed to disassemble optimized SPIR-V";
    return text;
}

[[nodiscard]] bool validates(const std::vector<uint32_t> &words) {
    spvtools::SpirvTools tools{SPV_ENV_VULKAN_1_2};
    return tools.Validate(words.data(), words.size());
}

[[nodiscard]] std::vector<uint32_t> run_fma_contraction_pass(
    luisa::string_view assembly) {
    auto input = assemble_test_module(assembly);
    spvtools::Optimizer optimizer{SPV_ENV_VULKAN_1_2};
    optimizer.RegisterPass(spvtools::CreateFmaContractionPass());
    std::vector<uint32_t> output;
    expect(optimizer.Run(input.data(), input.size(), &output))
        << "the isolated FMA contraction pass must succeed";
    expect(validates(output))
        << "the isolated FMA contraction result must validate";
    return output;
}

}// namespace

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char **>(argv));

    "spirv_optimizer_none_is_byte_exact"_test = [] {
        auto words = assemble_test_module();
        auto original = words;
        auto report = lc::spirv::optimize_spirv(
            words, {.level = 3, .preset = "none"});
        expect(!report.attempted);
        expect(report.succeeded);
        expect(!report.changed);
        expect(report.effective_preset == "none");
        expect(words == original)
            << "preset=none must not rewrite or renumber the module";
    };

    "spirv_validation_contract_rejects_malformed_modules"_test = [] {
        auto words = assemble_test_module();
        auto valid = lc::spirv::validate_spirv(words.data(), words.size());
        expect(valid.valid);

        auto malformed = words;
        malformed[0] = 0u;
        auto invalid = lc::spirv::validate_spirv(
            malformed.data(), malformed.size());
        expect(!invalid.valid);
        expect(!invalid.diagnostics.empty())
            << "validation failure must retain actionable diagnostics";

        auto empty = lc::spirv::validate_spirv(nullptr, 0u);
        expect(!empty.valid);
        expect(!empty.diagnostics.empty());
    };

    "spirv_optimizer_failure_retains_input_byte_exactly"_test = [] {
        auto words = assemble_test_module();
        words[0] = 0u;
        auto original = words;
        auto report = lc::spirv::optimize_spirv(
            words, {.level = 1, .preset = "lightweight"});
        expect(report.attempted);
        expect(!report.succeeded);
        expect(!report.output_validated);
        expect(!report.changed);
        expect(!report.diagnostics.empty())
            << "optimizer failure must retain actionable diagnostics";
        expect(eq(report.input_word_count, original.size()));
        expect(eq(report.output_word_count, original.size()));
        expect(words == original)
            << "optimizer failure must retain the caller's input byte-exactly";
    };

    // `LUISA_DUMP_SOURCE` is the single enable switch: a failed stage must leave
    // the rejected module on disk only when it is set. The directory spelling of
    // the flag also proves the non-boolean value is treated as a path.
    "spirv_optimizer_failure_dumps_the_failing_module"_test = [] {
        auto directory = make_fresh_dump_directory();
        expect(!directory.empty()) << "the test needs a writable temp directory";
        auto directory_text = luisa::platform::path_to_narrow(directory);
        ScopedEnvironmentVariable dump_source{
            "LUISA_DUMP_SOURCE", directory_text.c_str()};
        ScopedEnvironmentVariable dump_on_error{"LUISA_DUMP_ON_ERROR", nullptr};
        auto words = assemble_test_module();
        // Destroying the magic word makes every optimizer stage fail, i.e. the
        // same failure the byte-exactness test above uses.
        words[0] = 0u;
        auto report = lc::spirv::optimize_spirv(
            words, {.level = 1, .preset = "lightweight"});
        expect(!report.succeeded);
        auto names = dump_file_names(directory);
        expect(!names.empty())
            << "a failed SPIR-V optimization must dump the failing module";
        expect(report.diagnostics.find("dumped to") != luisa::string::npos)
            << report.diagnostics;
        expect(report.diagnostics.find(directory_text) != luisa::string::npos)
            << "the diagnostic must name the written path:\n"
            << report.diagnostics;
        auto has_disassembly = false;
        auto has_binary = false;
        for (auto &&name : names) {
            expect(name.starts_with("spv_error_")) << name;
            has_disassembly |= name.find(".spvasm") != luisa::string::npos;
            has_binary |= name.find(".spv") != luisa::string::npos;
            if (name.find(".spvasm") != luisa::string::npos) {
                // A malformed module is written as a hex listing, but the
                // self-describing header must always be there.
                auto text = read_text_file(directory / luisa::platform::path_from_narrow(name));
                expect(text.starts_with("; === label=")) << text;
            }
        }
        expect(has_disassembly || has_binary)
            << "expected a spv_error_*.spvasm/.spv artifact in '"
            << directory_text << "'";
        remove_dump_directory(directory);
    };

    // No `LUISA_DUMP_SOURCE` means no dump at all: `LUISA_DUMP_ON_ERROR`, even
    // with a directory value, must never enable the failure artifact.
    "spirv_optimizer_failure_writes_no_dump_when_disabled"_test = [] {
        auto directory = make_fresh_dump_directory();
        expect(!directory.empty()) << "the test needs a writable temp directory";
        auto directory_text = luisa::platform::path_to_narrow(directory);
        ScopedEnvironmentVariable dump_source{"LUISA_DUMP_SOURCE", nullptr};
        ScopedEnvironmentVariable dump_on_error{
            "LUISA_DUMP_ON_ERROR", directory_text.c_str()};
        expect(dump_file_names(directory).empty())
            << "the dump directory must start clean";
        auto words = assemble_test_module();
        words[0] = 0u;
        auto report = lc::spirv::optimize_spirv(
            words, {.level = 1, .preset = "lightweight"});
        expect(!report.succeeded);
        expect(report.diagnostics.find("dumped to") == luisa::string::npos)
            << "a disabled dump must not be named in the diagnostics:\n"
            << report.diagnostics;
        auto names = dump_file_names(directory);
        expect(names.empty())
            << "no LUISA_DUMP_SOURCE must keep the dump directory empty, found '"
            << (names.empty() ? luisa::string{} : names.front()) << "'";
        remove_dump_directory(directory);
    };

    // `LUISA_DUMP_ON_ERROR=0` is a secondary suppression switch: even with
    // `LUISA_DUMP_SOURCE` set and directory-valued, it suppresses the failure
    // artifact and its diagnostic.
    "spirv_optimizer_error_dump_on_error_zero_suppresses"_test = [] {
        auto directory = make_fresh_dump_directory();
        expect(!directory.empty()) << "the test needs a writable temp directory";
        auto directory_text = luisa::platform::path_to_narrow(directory);
        ScopedEnvironmentVariable dump_on_error{"LUISA_DUMP_ON_ERROR", "0"};
        ScopedEnvironmentVariable dump_source{
            "LUISA_DUMP_SOURCE", directory_text.c_str()};
        auto words = assemble_test_module();
        words[0] = 0u;
        auto report = lc::spirv::optimize_spirv(
            words, {.level = 1, .preset = "lightweight"});
        expect(!report.succeeded);
        expect(dump_file_names(directory).empty())
            << "LUISA_DUMP_ON_ERROR=0 must override a directory-valued "
               "LUISA_DUMP_SOURCE";
        expect(report.diagnostics.find("dumped to") == luisa::string::npos)
            << report.diagnostics;
        remove_dump_directory(directory);
    };

    // `LUISA_DUMP_SOURCE` names the output directory. `LUISA_DUMP_ON_ERROR` is
    // only a suppression switch now, so its directory-valued setting must not
    // redirect the artifact away from `LUISA_DUMP_SOURCE`.
    "spirv_optimizer_error_dump_uses_the_dump_source_directory"_test = [] {
        auto primary = make_fresh_dump_directory();
        auto secondary = make_fresh_dump_directory();
        expect(!primary.empty() && !secondary.empty())
            << "the test needs two writable temp directories";
        auto primary_text = luisa::platform::path_to_narrow(primary);
        auto secondary_text = luisa::platform::path_to_narrow(secondary);
        ScopedEnvironmentVariable dump_source{
            "LUISA_DUMP_SOURCE", primary_text.c_str()};
        ScopedEnvironmentVariable dump_on_error{
            "LUISA_DUMP_ON_ERROR", secondary_text.c_str()};
        auto words = assemble_test_module();
        words[0] = 0u;
        auto report = lc::spirv::optimize_spirv(
            words, {.level = 1, .preset = "lightweight"});
        expect(!report.succeeded);
        expect(!dump_file_names(primary).empty())
            << "the LUISA_DUMP_SOURCE directory must receive the artifact";
        expect(dump_file_names(secondary).empty())
            << "LUISA_DUMP_ON_ERROR must not redirect the artifact";
        expect(report.diagnostics.find(primary_text) != luisa::string::npos)
            << report.diagnostics;
        remove_dump_directory(primary);
        remove_dump_directory(secondary);
    };

    "spirv_transform_rejects_successful_invalid_candidate_transactionally"_test = [] {
        auto words = assemble_test_module();
        auto original = words;
        auto invalid_candidate = words;
        invalid_candidate.pop_back();
        auto candidate_word_count = invalid_candidate.size();

        auto report = lc::spirv::validate_and_commit_spirv_transform(
            words, std::move(invalid_candidate));

        expect(!report.succeeded);
        expect(!report.output_validated);
        expect(!report.changed);
        expect(!report.diagnostics.empty())
            << "a rejected transform candidate must retain validator diagnostics";
        expect(eq(report.input_word_count, original.size()));
        expect(eq(report.candidate_word_count, candidate_word_count));
        expect(eq(report.output_word_count, original.size()));
        expect(words == original)
            << "a successful transform that produces invalid SPIR-V must not "
               "partially commit or mutate the caller's artifact";
    };

    "spirv_optimizer_lightweight_removes_dead_code"_test = [] {
        auto words = assemble_test_module();
        auto original = words;
        auto report = lc::spirv::optimize_spirv(
            words, {.level = 1, .preset = "lightweight"});
        expect(report.attempted);
        expect(report.succeeded);
        expect(report.output_validated);
        expect(report.changed);
        expect(words != original);
        expect(validates(words))
            << "SPIR-V must remain valid after the lightweight preset";
        expect(disassemble(words).find("OpIAdd") == std::string::npos)
            << "the deliberately dead arithmetic must be eliminated";
    };

    "spirv_lightweight_preset_stays_minimal"_test = [] {
        ScopedDefaultOptimizerEnvironment defaults;
        auto words = assemble_test_module();
        auto report = lc::spirv::optimize_spirv(
            words, {.level = 1, .preset = "lightweight"});
        expect_optimizer_report_ok(report);
        expect(report.effective_preset == "lightweight");
        expect(report.capability_trim_registered)
            << "a Shader-only module is inside the audited trim contract";
        expect(!report.loop_unroll_registered)
            << "lightweight must not run loop-unroll";
        expect(!report.fma_contraction_attempted)
            << "lightweight must not run the post-convergence FMA stage";
        expect(report.max_iterations == 5u);
        expect_exact_pass_sequence(
            report, expected_lightweight_pass_sequence());
        expect(validates(words));
    };

    "spirv_compute_and_full_pass_sequences_are_exact"_test = [] {
        ScopedDefaultOptimizerEnvironment defaults;
        for (auto enable_fast_math : {false, true}) {
            auto compute_words = assemble_test_module();
            auto compute_report = lc::spirv::optimize_spirv(
                compute_words,
                {.level = 2,
                 .preset = "compute",
                 .enable_fast_math = enable_fast_math});
            expect_optimizer_report_ok(compute_report);
            expect(compute_report.effective_preset == "compute");
            expect(!compute_report.loop_unroll_registered);
            expect(compute_report.capability_trim_registered);
            expect(compute_report.max_iterations == 5u);
            expect(compute_report.fma_contraction_attempted == enable_fast_math);
            expect_exact_pass_sequence(
                compute_report,
                expected_compute_pass_sequence(false, enable_fast_math));
            for (const auto &pass : compute_report.registered_passes) {
                expect(pass != "inline-exhaustive" &&
                       pass != "merge-return" &&
                       pass != "wrap-op-kill" &&
                       pass != "eliminate-dead-functions" &&
                       pass != "loop-unswitch" &&
                       pass != "licm")
                    << "compute preset must not register " << pass.c_str();
            }
            expect(validates(compute_words));

            auto full_words = assemble_test_module();
            auto full_report = lc::spirv::optimize_spirv(
                full_words,
                {.level = 3,
                 .preset = "full",
                 .enable_fast_math = enable_fast_math});
            expect_optimizer_report_ok(full_report);
            expect(full_report.effective_preset == "full");
            expect(full_report.loop_unroll_registered);
            expect(full_report.capability_trim_registered);
            expect(full_report.max_iterations == 5u);
            expect(full_report.fma_contraction_attempted == enable_fast_math);
            expect_exact_pass_sequence(
                full_report, expected_full_pass_sequence(enable_fast_math));
            expect(validates(full_words));
        }
    };

    "spirv_compute_optimizer_only_analyzes_requested_unrolls"_test = [] {
        ScopedDefaultOptimizerEnvironment defaults;
        auto ordinary = assemble_test_module(
            make_accumulator_loop_module("None"));
        auto ordinary_report = lc::spirv::optimize_spirv(
            ordinary, {.level = 2, .preset = "compute"});
        expect_optimizer_report_ok(ordinary_report);
        expect(!ordinary_report.loop_unroll_registered)
            << "a LoopControl None loop must not trigger loop-unroll";
        expect(count_instructions(ordinary, spv::Op::OpLoopMerge) == 1u)
            << "a LoopControl None loop must stay compact and un-unrolled: "
            << disassemble(ordinary);
        expect(validates(ordinary));

        auto requested = assemble_test_module(
            make_accumulator_loop_module("Unroll"));
        auto requested_report = lc::spirv::optimize_spirv(
            requested, {.level = 2, .preset = "compute"});
        expect_optimizer_report_ok(requested_report);
        expect(requested_report.loop_unroll_registered)
            << "explicit Unroll control must enable explicit loop-unroll";
        expect(count_instructions(requested, spv::Op::OpLoopMerge) == 0u)
            << "explicit Unroll control must unroll eligible loops: "
            << disassemble(requested);
        auto stored = single_store_object_id(requested);
        expect(stored.has_value());
        auto stored_def = stored ? find_definition(requested, *stored) : std::nullopt;
        expect(stored_def.has_value() &&
               stored_def->opcode == spv::Op::OpConstant &&
               requested[stored_def->offset + 3u] == 6u);
        expect(validates(requested));
    };

    "spirv_loop_unswitch_ignores_non_cfg_annotation_uses"_test = [] {
        auto words = assemble_test_module(annotated_loop_lcssa_module);
        spvtools::Optimizer optimizer{SPV_ENV_VULKAN_1_2};
        optimizer.RegisterPass(spvtools::CreateLoopUnswitchPass());
        std::vector<uint32_t> optimized;
        expect(optimizer.Run(words.data(), words.size(), &optimized))
            << "loop unswitch must accept annotations of loop-local values";
        expect(validates(optimized))
            << "loop unswitch and LCSSA construction must preserve valid SPIR-V";
        expect(disassemble(optimized).find("NoContraction") != std::string::npos)
            << "the non-semantic annotation must survive the CFG transform";
    };

    "spirv_native_presets_require_explicit_loop_unswitch"_test = [] {
        ScopedDefaultOptimizerEnvironment defaults;
        for (auto level : {2, 3}) {
            auto words = assemble_test_module(annotated_loop_lcssa_module);
            auto report = lc::spirv::optimize_spirv(
                words, {.level = level});
            expect_optimizer_report_ok(report);
            auto registered = false;
            for (const auto &pass : report.registered_passes) {
                registered |= pass == "loop-unswitch";
            }
            expect(!registered)
                << "an uncosted whole-loop cloning pass must not be native-default";
            expect(validates(words));
        }
        {
            ScopedEnvironmentVariable custom_unswitch{
                "LUISA_SPIRV_OPT_PASS_FLAGS", "--loop-unswitch"};
            auto words = assemble_test_module(annotated_loop_lcssa_module);
            auto report = lc::spirv::optimize_spirv(
                words, {.level = 2, .preset = "compute"});
            expect_optimizer_report_ok(report);
            auto has_custom = false;
            for (const auto &pass : report.registered_passes) {
                if (pass.find("loop-unswitch") != luisa::string::npos) {
                    has_custom = true;
                }
            }
            expect(has_custom);
            expect(validates(words));
        }
    };

    "spirv_optimizer_fixed_point_cap_and_sroa_limit"_test = [] {
        ScopedDefaultOptimizerEnvironment defaults;
        {
            auto words = assemble_test_module();
            auto report = lc::spirv::optimize_spirv(
                words, {.level = 2, .preset = "compute"});
            expect_optimizer_report_ok(report);
            expect(report.max_iterations == 5u)
                << "native fixed-point iteration default must remain five";
            expect(report.iterations >= 1u);
            expect(report.iterations <= report.max_iterations);
        }
        {
            ScopedEnvironmentVariable cap{
                "LUISA_SPIRV_OPT_MAX_ITERATIONS", "3"};
            ScopedEnvironmentVariable sroa{
                "LUISA_SPIRV_OPT_SROA_LIMIT", "0"};
            auto words = assemble_test_module();
            auto report = lc::spirv::optimize_spirv(
                words, {.level = 2, .preset = "compute"});
            expect_optimizer_report_ok(report);
            expect(report.max_iterations == 3u)
                << "LUISA_SPIRV_OPT_MAX_ITERATIONS must bound the fixed point";
            expect(report.iterations >= 1u);
            expect(report.iterations <= 3u);
        }
        {
            ScopedEnvironmentVariable cap{
                "LUISA_SPIRV_OPT_MAX_ITERATIONS", "1"};
            auto words = assemble_test_module();
            auto report = lc::spirv::optimize_spirv(
                words, {.level = 2, .preset = "compute"});
            expect_optimizer_report_ok(report);
            expect(report.max_iterations == 1u);
            expect(report.iterations == 1u)
                << "a cap of one must run the pipeline exactly once";
        }
        for (auto text : {"0", "11", "-1", "abc", "3trailing", ""}) {
            ScopedEnvironmentVariable cap{
                "LUISA_SPIRV_OPT_MAX_ITERATIONS", text};
            auto words = assemble_test_module();
            auto report = lc::spirv::optimize_spirv(
                words, {.level = 2, .preset = "compute"});
            expect_optimizer_report_ok(report);
            expect(report.max_iterations == 5u)
                << "an invalid LUISA_SPIRV_OPT_MAX_ITERATIONS value must keep "
                   "the default of five";
        }
    };

    "spirv_fast_math_post_fma_stage_is_gated_by_preset_and_policy"_test = [] {
        ScopedDefaultOptimizerEnvironment defaults;
        auto fixture = float_storage_module(fma_contraction_body);
        // Strict math: the stage must not even be attempted, and the unfused
        // multiply/add must survive in the final binary.
        for (auto preset : {"compute", "full"}) {
            auto words = assemble_test_module(fixture);
            auto report = lc::spirv::optimize_spirv(
                words, {.level = 2, .preset = preset});
            expect_optimizer_report_ok(report);
            expect(!report.fma_contraction_attempted)
                << "strict math must never run DXC's post-convergence stage";
            expect(!report.fma_contraction_applied);
            expect(count_instructions(words, spv::Op::OpFMul) == 1u)
                << disassemble(words);
            expect(count_instructions(words, spv::Op::OpFAdd) == 1u);
            expect(count_glsl_fma(words) == 0u);
            expect(count_instructions(words, spv::Op::OpFmaKHR) == 0u);
            expect(validates(words));
        }
        // The lightweight preset has no DXC pipeline at all.
        {
            auto words = assemble_test_module(fixture);
            auto report = lc::spirv::optimize_spirv(
                words, {.level = 1, .preset = "lightweight"});
            expect_optimizer_report_ok(report);
            expect(!report.fma_contraction_attempted)
                << "lightweight must never run DXC's post-convergence stage";
            expect(!report.fma_contraction_applied);
            expect(count_instructions(words, spv::Op::OpFMul) == 1u);
            expect(count_instructions(words, spv::Op::OpFAdd) == 1u);
            expect(count_glsl_fma(words) == 0u);
            expect(validates(words));
        }
        // Fast math: the stage runs once after convergence and the final
        // binary really contains a contracted GLSL.std.450 Fma.
        for (auto preset : {"compute", "full"}) {
            auto words = assemble_test_module(fixture);
            auto report = lc::spirv::optimize_spirv(
                words,
                {.level = 2, .preset = preset, .enable_fast_math = true});
            expect_optimizer_report_ok(report);
            expect(report.fma_contraction_attempted)
                << "fast math enables DXC's post-convergence contraction stage";
            expect(report.fma_contraction_applied)
                << "a real contraction must report applied, not merely "
                   "attempted";
            expect(report.changed);
            expect(count_instructions(words, spv::Op::OpFMul) == 0u)
                << disassemble(words);
            expect(count_instructions(words, spv::Op::OpFAdd) == 0u);
            expect(count_glsl_fma(words) == 1u)
                << "use_khr_fma=false must contract to GLSL.std.450 Fma";
            expect(count_instructions(words, spv::Op::OpFmaKHR) == 0u);
            expect(!declares_capability(words, spv::Capability::FMAKHR));
            // The contracted value is the live store operand.
            auto stored = single_store_object_id(words);
            expect(stored.has_value());
            auto definition = stored ? find_definition(words, *stored) : std::nullopt;
            expect(definition.has_value() &&
                   definition->opcode == spv::Op::OpExtInst)
                << "the stored value must be the contracted instruction";
            expect(validates(words))
                << "the contracted module must still validate for Vulkan 1.2";
            // The final disassembly must show the contracted instruction, not
            // merely a successful report.
            auto text = disassemble(words);
            expect(text.find(" Fma ") != std::string::npos)
                << "the final disassembly must contain GLSL.std.450 Fma: "
                << text;
            expect(text.find("OpFMul") == std::string::npos)
                << "the contracted multiply must be gone from the disassembly";
        }
    };

    "spirv_fast_math_emits_khr_fma_when_selected"_test = [] {
        ScopedDefaultOptimizerEnvironment defaults;
        for (auto preset : {"compute", "full"}) {
            auto words = assemble_test_module(
                float_storage_module(fma_contraction_body));
            auto report = lc::spirv::optimize_spirv(
                words,
                {.level = 2,
                 .preset = preset,
                 .enable_fast_math = true,
                 .use_khr_fma = true});
            expect_optimizer_report_ok(report);
            expect(report.fma_contraction_attempted);
            expect(report.fma_contraction_applied)
                << "selecting OpFmaKHR is a real contraction, so the stage must "
                   "report applied";
            expect(count_instructions(words, spv::Op::OpFmaKHR) == 1u)
                << "use_khr_fma=true must select OpFmaKHR instead of "
                   "GLSL.std.450 Fma";
            expect(count_glsl_fma(words) == 0u);
            expect(count_instructions(words, spv::Op::OpFMul) == 0u);
            expect(declares_capability(words, spv::Capability::FMAKHR))
                << "OpFmaKHR requires the FMAKHR capability";
            expect(declares_extension(words, "SPV_KHR_fma"))
                << "OpFmaKHR requires the SPV_KHR_fma extension";
            expect(validates(words))
                << "the SPV_KHR_fma result must validate for Vulkan 1.2";
            auto validation =
                lc::spirv::validate_spirv(words.data(), words.size());
            expect(validation.valid) << validation.diagnostics.c_str();
            constexpr auto fma_requirement =
                lc::spirv::target_feature::shader_fma_float32;
            expect(lc::spirv::reconcile_spirv_target_features(
                       words.data(), words.size(), 0u) == fma_requirement)
                << "the emitted capability must be observable as the float32 "
                   "FMA target requirement";
            auto stored = single_store_object_id(words);
            expect(stored.has_value());
            auto definition = stored ? find_definition(words, *stored) :
                                       std::nullopt;
            expect(definition.has_value() &&
                   definition->opcode == spv::Op::OpFmaKHR);
            auto text = disassemble(words);
            expect(text.find("OpFmaKHR") != std::string::npos)
                << "the final disassembly must contain OpFmaKHR: " << text;
            expect(text.find("OpCapability FMAKHR") != std::string::npos);
            expect(text.find("OpExtension \"SPV_KHR_fma\"") !=
                   std::string::npos);
        }
    };

    "spirv_fast_math_respects_nocontraction"_test = [] {
        ScopedDefaultOptimizerEnvironment defaults;
        // A NoContraction decoration is a per-instruction veto that stays
        // effective even when the numeric policy enables fast math, on either
        // the multiply or the add. The stage is attempted (the policy asks for
        // it) but must report that it applied nothing: a successful no-op has
        // to be distinguishable from a real contraction.
        for (auto decoration : {"OpDecorate %sum NoContraction",
                                "OpDecorate %product NoContraction"}) {
            auto words = assemble_test_module(
                float_storage_module(fma_contraction_body, decoration));
            auto report = lc::spirv::optimize_spirv(
                words,
                {.level = 2, .preset = "compute", .enable_fast_math = true});
            expect_optimizer_report_ok(report);
            expect(report.fma_contraction_attempted)
                << "fast math must still attempt DXC's post-convergence stage";
            expect(!report.fma_contraction_applied)
                << "a vetoed contraction is a successful no-op, not an applied "
                   "transformation";
            expect(count_glsl_fma(words) == 0u)
                << "NoContraction must veto contraction in fast-math mode: "
                << disassemble(words);
            expect(count_instructions(words, spv::Op::OpFmaKHR) == 0u);
            expect(count_instructions(words, spv::Op::OpFMul) == 1u);
            expect(count_instructions(words, spv::Op::OpFAdd) == 1u);
            expect(validates(words));
        }
    };

    "spirv_fma_contraction_negates_null_constants"_test = [] {
        // a - (+0 * b) must contract to fma(-0, b, a), not fma(+0, b, a).
        // With a = -0 and an ordinary positive b, the latter returns +0 while
        // the original subtraction returns -0.
        {
            auto words = run_fma_contraction_pass(float_storage_module(
                fma_null_multiplicand_subtraction_body, {},
                "%positive_zero = OpConstantNull %float"));
            expect(count_glsl_fma(words) == 1u);
            expect(count_instructions(words, spv::Op::OpFMul) == 0u);
            expect(count_instructions(words, spv::Op::OpFSub) == 0u);
            auto stored = single_store_object_id(words);
            expect(stored.has_value());
            auto fma = stored ? find_definition(words, *stored) : std::nullopt;
            expect(fma.has_value() && fma->opcode == spv::Op::OpExtInst);
            if (fma && fma->opcode == spv::Op::OpExtInst) {
                // OpExtInst operands start at word 5: multiplicand, multiplier,
                // then addend. The null multiplicand must become negative zero.
                auto factor = find_definition(words, words[fma->offset + 5u]);
                auto is_negative_zero =
                    factor && factor->opcode == spv::Op::OpConstant &&
                    words[factor->offset + 3u] == 0x80000000u;
                expect(is_negative_zero)
                    << "FMA must negate OpConstantNull instead of reusing +0: "
                    << disassemble(words);
            }
        }
        // The vector form needs an OpConstantComposite whose every lane is
        // negative zero; reusing OpConstantNull has the same signed-zero bug.
        {
            auto words = run_fma_contraction_pass(
                fma_null_vector_subtrahend_module);
            expect(count_glsl_fma(words) == 1u);
            auto stored = single_store_object_id(words);
            expect(stored.has_value());
            auto fma = stored ? find_definition(words, *stored) : std::nullopt;
            expect(fma.has_value() && fma->opcode == spv::Op::OpExtInst);
            if (fma && fma->opcode == spv::Op::OpExtInst) {
                auto addend = find_definition(words, words[fma->offset + 7u]);
                expect(addend.has_value() &&
                       addend->opcode == spv::Op::OpConstantComposite)
                    << "vector null must become a negative-zero composite: "
                    << disassemble(words);
                if (addend && addend->opcode == spv::Op::OpConstantComposite) {
                    for (auto lane = 0u; lane < 2u; ++lane) {
                        auto component = find_definition(
                            words, words[addend->offset + 3u + lane]);
                        auto is_negative_zero =
                            component &&
                            component->opcode == spv::Op::OpConstant &&
                            words[component->offset + 3u] == 0x80000000u;
                        expect(is_negative_zero)
                            << "every vector null lane must become -0";
                    }
                }
            }
        }
    };

    "spirv_float_div_opt_is_fast_math_only"_test = [] {
        ScopedDefaultOptimizerEnvironment defaults;
        // Strict math must leave the nested division intact: two live OpFDiv
        // instructions and no reassociation product.
        auto strict_words = assemble_test_module(
            float_storage_module(nested_division_body));
        auto strict_report = lc::spirv::optimize_spirv(
            strict_words, {.level = 2, .preset = "compute"});
        expect_optimizer_report_ok(strict_report);
        expect(count_instructions(strict_words, spv::Op::OpFDiv) == 2u)
            << disassemble(strict_words);
        expect(count_instructions(strict_words, spv::Op::OpFMul) == 0u)
            << "strict math must not reassociate floating-point division";
        expect(validates(strict_words));

        // Fast math rewrites (a / b) / c into a / (b * c) and stores the
        // rewritten quotient, so the transformation is live rather than dead.
        auto fast_words = assemble_test_module(
            float_storage_module(nested_division_body));
        auto fast_report = lc::spirv::optimize_spirv(
            fast_words,
            {.level = 2, .preset = "compute", .enable_fast_math = true});
        expect_optimizer_report_ok(fast_report);
        expect(count_instructions(fast_words, spv::Op::OpFDiv) == 1u)
            << disassemble(fast_words);
        expect(count_instructions(fast_words, spv::Op::OpFMul) == 1u);
        auto stored = single_store_object_id(fast_words);
        expect(stored.has_value());
        auto definition = stored ? find_definition(fast_words, *stored) : std::nullopt;
        expect(definition.has_value() &&
               definition->opcode == spv::Op::OpFDiv)
            << "the surviving quotient must be the live stored value";
        auto denominator = definition ? find_definition(
                                            fast_words,
                                            fdiv_denominator(fast_words, *definition)) :
                                        std::nullopt;
        expect(denominator.has_value() &&
               denominator->opcode == spv::Op::OpFMul)
            << "the rewrite must divide by the product of both denominators";
        expect(validates(fast_words));
    };

    "spirv_float_div_opt_factors_common_denominator"_test = [] {
        ScopedDefaultOptimizerEnvironment defaults;
        // Two quotients sharing one non-constant denominator stay untouched
        // under strict math and are factored into one reciprocal under fast
        // math (FloatDivOptPass common-denominator pattern).
        auto strict_words = assemble_test_module(
            float_storage_module(common_denominator_division_body));
        auto strict_report = lc::spirv::optimize_spirv(
            strict_words, {.level = 2, .preset = "compute"});
        expect_optimizer_report_ok(strict_report);
        expect(count_instructions(strict_words, spv::Op::OpFDiv) == 2u)
            << disassemble(strict_words);
        expect(count_instructions(strict_words, spv::Op::OpFMul) == 0u);
        expect(validates(strict_words));

        auto fast_words = assemble_test_module(
            float_storage_module(common_denominator_division_body));
        auto fast_report = lc::spirv::optimize_spirv(
            fast_words,
            {.level = 2, .preset = "compute", .enable_fast_math = true});
        expect_optimizer_report_ok(fast_report);
        expect(count_instructions(fast_words, spv::Op::OpFDiv) == 1u)
            << disassemble(fast_words);
        expect(count_instructions(fast_words, spv::Op::OpFMul) == 2u)
            << "both quotients must be rewritten as products with the "
               "reciprocal";
        expect(validates(fast_words));
    };

    "spirv_strength_reduction_rewrites_live_power_of_two_multiply"_test = [] {
        ScopedDefaultOptimizerEnvironment defaults;
        auto fixture = uint_storage_module(strength_reduction_body);
        // The lightweight preset has no strength reduction.
        auto minimal_words = assemble_test_module(fixture);
        auto minimal_report = lc::spirv::optimize_spirv(
            minimal_words, {.level = 1, .preset = "lightweight"});
        expect_optimizer_report_ok(minimal_report);
        expect(count_instructions(minimal_words, spv::Op::OpIMul) == 1u);
        expect(count_instructions(
                   minimal_words, spv::Op::OpShiftLeftLogical) == 0u);

        // The DXC tail rewrites the multiply by a power of two into a shift,
        // and the rewritten value is what the module stores.
        auto words = assemble_test_module(fixture);
        auto report = lc::spirv::optimize_spirv(
            words, {.level = 2, .preset = "compute"});
        expect_optimizer_report_ok(report);
        expect(count_instructions(words, spv::Op::OpIMul) == 0u)
            << disassemble(words);
        expect(count_instructions(words, spv::Op::OpShiftLeftLogical) == 1u);
        auto stored = single_store_object_id(words);
        expect(stored.has_value());
        auto definition = stored ? find_definition(words, *stored) : std::nullopt;
        expect(definition.has_value() &&
               definition->opcode == spv::Op::OpShiftLeftLogical)
            << "the strength-reduced value must be the live stored value";
        expect(validates(words));
    };

    "spirv_boolean_simplify_canonicalizes_bool_select"_test = [] {
        ScopedDefaultOptimizerEnvironment defaults;
        auto fixture = uint_storage_module(boolean_simplify_body);
        expect(count_instructions(assemble_test_module(fixture),
                                  spv::Op::OpSelect) == 2u)
            << "the fixture must contain both selects before optimization";
        // The lightweight preset keeps the redundant bool select.
        auto minimal_words = assemble_test_module(fixture);
        auto minimal_report = lc::spirv::optimize_spirv(
            minimal_words, {.level = 1, .preset = "lightweight"});
        expect_optimizer_report_ok(minimal_report);
        expect(count_instructions(minimal_words, spv::Op::OpSelect) == 2u)
            << disassemble(minimal_words);
        expect(count_instructions(minimal_words, spv::Op::OpLogicalAnd) == 0u);

        // BooleanSimplifyPass rewrites select(cond, x, false) into
        // OpLogicalAnd, leaving only the live uint select.
        auto words = assemble_test_module(fixture);
        auto report = lc::spirv::optimize_spirv(
            words, {.level = 2, .preset = "compute"});
        expect_optimizer_report_ok(report);
        expect(count_instructions(words, spv::Op::OpSelect) == 1u)
            << disassemble(words);
        expect(count_instructions(words, spv::Op::OpLogicalAnd) == 1u)
            << "the bool select must become a logical-and";
        auto select = find_instruction(words, spv::Op::OpSelect);
        expect(select.has_value());
        auto result_type = select ? words[select->offset + 1u] : 0u;
        expect(select && type_declaration_opcode(words, result_type) ==
                             spv::Op::OpTypeInt)
            << "the surviving select must be the uint select, not a bool select";
        auto condition = select ? words[select->offset + 3u] : 0u;
        auto condition_definition = select ? find_definition(words, condition) : std::nullopt;
        expect(condition_definition.has_value() &&
               condition_definition->opcode == spv::Op::OpLogicalAnd)
            << "the uint select must be driven by the canonicalized condition";
        auto stored = single_store_object_id(words);
        expect(stored.has_value());
        auto definition = stored ? find_definition(words, *stored) : std::nullopt;
        expect(definition.has_value() &&
               definition->opcode == spv::Op::OpSelect)
            << "the surviving select must be the live stored value";
        expect(validates(words));
    };

    // Keep the regression fixture test below isolated cleanly (skipping duplicate
    // auto-unroll test since explicit-only vs Unroll control is tested above).

    "spirv_capability_reconciliation_expands_implicit_subgroup_parent"_test = [] {
        // This fixture starts at the already-emitted SPIR-V boundary. It does
        // not claim that every feature-dependent lowering can emit when its
        // target feature is disabled; it verifies that a child capability also
        // recovers its implicit Vulkan subgroup-basic requirement.
        auto words = assemble_test_module(dead_subgroup_arithmetic_module);
        constexpr auto capability_requirements =
            lc::spirv::target_feature::subgroup_basic |
            lc::spirv::target_feature::subgroup_arithmetic;
        constexpr auto runtime_requirement =
            lc::spirv::target_feature::sampler_anisotropy;
        constexpr auto emitted_requirements =
            capability_requirements | runtime_requirement;
        expect(lc::spirv::spirv_target_feature_is_capability_owned(
            capability_requirements));
        expect(!lc::spirv::spirv_target_feature_is_capability_owned(
            runtime_requirement));
        expect(eq(
            lc::spirv::reconcile_spirv_target_features(
                words.data(), words.size(), emitted_requirements),
            emitted_requirements))
            << "an implicitly required subgroup parent capability must retain "
               "the complete Vulkan operation requirement";
    };

    "spirv_optimizer_reconciles_optimized_away_capabilities"_test = [] {
        // SPIRV-Tools deliberately does not classify group collectives as
        // safe-to-delete just because their SSA result is unused. Use ordinary
        // floating-point arithmetic here so the test really proves the DCE ->
        // capability-trim -> feature-reconciliation handoff.
        auto words = assemble_test_module(dead_float64_arithmetic_module);
        constexpr auto capability_requirement =
            lc::spirv::target_feature::shader_float64;
        constexpr auto runtime_requirement =
            lc::spirv::target_feature::sampler_anisotropy;
        constexpr auto emitted_requirements =
            capability_requirement | runtime_requirement;
        expect(lc::spirv::spirv_target_feature_is_capability_owned(
            capability_requirement));
        expect(!lc::spirv::spirv_target_feature_is_capability_owned(
            runtime_requirement));
        expect(eq(
            lc::spirv::reconcile_spirv_target_features(
                words.data(), words.size(), emitted_requirements),
            emitted_requirements));

        auto report = lc::spirv::optimize_spirv(
            words, {.level = 1, .preset = "lightweight"});
        expect(report.attempted);
        expect(report.succeeded);
        expect(report.capability_trim_registered);
        expect(report.output_validated);
        expect(validates(words))
            << "capability-trimmed SPIR-V must validate for Vulkan 1.2";
        auto text = disassemble(words);
        expect(text.find("OpCapability Shader") != std::string::npos)
            << "the mandatory compute capability must remain";
        expect(text.find("OpFAdd") == std::string::npos)
            << "the deliberately dead scalar arithmetic must be eliminated";
        expect(text.find("OpCapability Float64") == std::string::npos)
            << "the final artifact must not retain a dead float capability";
        expect(eq(
            lc::spirv::reconcile_spirv_target_features(
                words.data(), words.size(), emitted_requirements),
            runtime_requirement))
            << "dead capability requirements must be removed without "
               "guessing away emission-owned runtime requirements";
    };

    "spirv_optimizer_preserves_storage_only_uniform_16_capability"_test = [] {
        auto words = assemble_test_module(storage_only_uniform_16_module);
        auto report = lc::spirv::optimize_spirv(
            words, {.level = 1, .preset = "lightweight"});
        expect(report.attempted);
        expect(report.succeeded);
        expect(!report.capability_trim_registered)
            << "the vendored trim pass cannot prove storage-only Uniform "
               "16-bit capability liveness";
        expect(report.output_validated);
        expect(validates(words));
        auto text = disassemble(words);
        expect(text.find(
                   "OpCapability UniformAndStorageBuffer16BitAccess") !=
               std::string::npos)
            << "a live storage-only capability must not be trimmed";
        expect(text.find("OpCapability Int16") == std::string::npos)
            << "storage-only 16-bit access must not acquire arithmetic support";
    };

    "spirv_native_artifact_detects_capability_mask_tampering"_test = [] {
        auto words = assemble_test_module(storage_only_uniform_16_module);
        constexpr auto capability_requirement =
            lc::spirv::target_feature::uniform_storage_buffer_16bit_access;
        constexpr auto emission_owned_requirement =
            lc::spirv::target_feature::sampler_anisotropy;
        constexpr auto persisted =
            capability_requirement | emission_owned_requirement;

        expect(eq(
            lc::spirv::reconcile_spirv_target_features(
                words.data(), words.size(), persisted),
            persisted));

        constexpr auto omitted_capability = emission_owned_requirement;
        expect(neq(
            lc::spirv::reconcile_spirv_target_features(
                words.data(), words.size(), omitted_capability),
            omitted_capability))
            << "clearing a capability-owned bit in a persisted native mask "
               "must be detectable from the validated binary";

        constexpr auto fabricated_capability =
            persisted | lc::spirv::target_feature::shader_int64;
        expect(neq(
            lc::spirv::reconcile_spirv_target_features(
                words.data(), words.size(), fabricated_capability),
            fabricated_capability))
            << "injecting a capability-owned bit must also be rejected";

        constexpr auto changed_emission_owned = capability_requirement;
        expect(eq(
            lc::spirv::reconcile_spirv_target_features(
                words.data(), words.size(), changed_emission_owned),
            changed_emission_owned))
            << "requirements with no authoritative capability mapping remain "
               "owned by the serialized emission contract";
    };

    "spirv_native_multistage_artifact_unions_capability_requirements"_test = [] {
        auto subgroup = assemble_test_module(
            dead_subgroup_arithmetic_module);
        auto uniform_16 = assemble_test_module(
            storage_only_uniform_16_module);
        std::array<luisa::span<const uint32_t>, 2u> modules{
            luisa::span<const uint32_t>{subgroup},
            luisa::span<const uint32_t>{uniform_16}};
        constexpr auto emission_owned =
            lc::spirv::target_feature::sampler_anisotropy;
        constexpr auto provisional =
            emission_owned |
            lc::spirv::target_feature::shader_int64;
        constexpr auto expected =
            emission_owned |
            lc::spirv::target_feature::subgroup_basic |
            lc::spirv::target_feature::subgroup_arithmetic |
            lc::spirv::target_feature::uniform_storage_buffer_16bit_access;
        expect(eq(
            lc::spirv::reconcile_spirv_target_features(
                luisa::span<const luisa::span<const uint32_t>>{modules},
                provisional),
            expected))
            << "a multi-stage artifact must retain the union of every module's "
               "capability-owned requirements and the shared emission-owned mask";
    };

    "spirv_optimizer_skips_trim_for_unsupported_mixed_capabilities"_test = [] {
        auto words = assemble_test_module(
            unsupported_mixed_capability_module);
        auto report = lc::spirv::optimize_spirv(
            words, {.level = 1, .preset = "lightweight"});
        expect(report.attempted);
        expect(report.succeeded);
        expect(!report.capability_trim_registered)
            << "an unsupported capability must conservatively disable trimming";
        expect(report.output_validated);
        expect(validates(words));
        auto text = disassemble(words);
        expect(text.find("OpIAdd") == std::string::npos)
            << "ordinary DCE should remain enabled when capability trim is skipped";
        expect(text.find("OpGroupNonUniformIAdd") != std::string::npos)
            << "an unused subgroup collective is not classified as safe-to-delete";
        expect(text.find("OpCapability GroupNonUniformArithmetic") !=
               std::string::npos);
        expect(text.find("OpCapability GroupNonUniformShuffle") !=
               std::string::npos);
    };

    "spirv_optimizer_unknown_preset_is_explicit"_test = [] {
        auto words = assemble_test_module();
        auto report = lc::spirv::optimize_spirv(
            words, {.level = 2, .preset = "definitely-not-a-preset"});
        expect(report.attempted);
        expect(report.succeeded);
        expect(report.effective_preset == "compute");
        expect(!report.diagnostics.empty())
            << "falling back from an unknown preset must be observable";
        expect(validates(words));
    };

    "spirv_optimizer_invalid_custom_pass_flag_is_a_reported_failure"_test = [] {
        ScopedDefaultOptimizerEnvironment defaults;
        ScopedEnvironmentVariable invalid_flag{
            "LUISA_SPIRV_OPT_PASS_FLAGS", "--definitely-not-a-real-pass"};
        auto words = assemble_test_module();
        auto original = words;
        auto report = lc::spirv::optimize_spirv(
            words, {.level = 2, .preset = "compute"});
        // entry.cpp uses these flags to decide between a normal skip and the
        // warning path. A registration failure must not look like a successful
        // skip, or its diagnostic is silently discarded.
        expect(report.attempted)
            << "invalid custom pass registration must enter the failure path";
        expect(!report.succeeded)
            << "invalid custom pass registration must not report success";
        expect(!report.output_validated);
        expect(!report.changed);
        expect(report.iterations == 0u)
            << "an invalid flag must stop before any optimizer iteration";
        expect(report.diagnostics.find("invalid pass flag") !=
               luisa::string::npos)
            << "the failure must retain its actionable diagnostic";
        expect(words == original)
            << "invalid custom pass registration must retain the input exactly";
        expect(validates(words));
    };

    "spirv_optimizer_environment_is_not_cached"_test = [] {
        ScopedEnvironmentVariable clear_preset{"LUISA_SPIRV_OPT_PASSES", nullptr};
        {
            ScopedEnvironmentVariable level{"LUISA_SPIRV_OPT_LEVEL", "0"};
            auto options = lc::spirv::spirv_optimizer_options_from_environment();
            expect(options.level == 0);
            expect(options.preset.empty());
        }
        {
            ScopedEnvironmentVariable level{"LUISA_SPIRV_OPT_LEVEL", "1"};
            ScopedEnvironmentVariable preset{"LUISA_SPIRV_OPT_PASSES", "lightweight"};
            auto options = lc::spirv::spirv_optimizer_options_from_environment();
            expect(options.level == 1);
            expect(options.preset == "lightweight");
        }
    };

    "spirv_optimizer_environment_level_parse_is_bounded"_test = [] {
        ScopedEnvironmentVariable clear_preset{
            "LUISA_SPIRV_OPT_PASSES", nullptr};
        auto above_int_max = std::to_string(
            std::numeric_limits<int>::max());
        above_int_max.push_back('0');
        auto below_int_min = std::to_string(
            std::numeric_limits<int>::lowest());
        below_int_min.push_back('0');
        std::vector<std::string> rejected{
            "999999999999999999999999999999999999999999999999",
            "-999999999999999999999999999999999999999999999999",
            std::move(above_int_max), std::move(below_int_min),
            "1trailing"};
        for (auto &&text : rejected) {
            ScopedEnvironmentVariable level{
                "LUISA_SPIRV_OPT_LEVEL", text.c_str()};
            auto options =
                lc::spirv::spirv_optimizer_options_from_environment();
            expect(options.level == 2)
                << "an invalid or out-of-int-range optimization level must preserve the default";
        }

        auto lowest = std::to_string(
            std::numeric_limits<int>::lowest());
        {
            ScopedEnvironmentVariable level{
                "LUISA_SPIRV_OPT_LEVEL", lowest.c_str()};
            auto options =
                lc::spirv::spirv_optimizer_options_from_environment();
            expect(options.level ==
                   std::numeric_limits<int>::lowest());
        }
        auto highest = std::to_string(
            std::numeric_limits<int>::max());
        {
            ScopedEnvironmentVariable level{
                "LUISA_SPIRV_OPT_LEVEL", highest.c_str()};
            auto options =
                lc::spirv::spirv_optimizer_options_from_environment();
            expect(options.level ==
                   std::numeric_limits<int>::max());
        }
    };

    "spirv_compute_omits_licm_and_keeps_it_as_an_opt_in_pass_flag"_test = [] {
        ScopedDefaultOptimizerEnvironment defaults;
        // Loop with a loop-invariant OpFDiv inside a conditional block (safe to
        // hoist) and a loop-invariant NonWritable OpLoad inside the same
        // conditional block (must NOT be hoisted out of the branch).
        constexpr auto licm_module = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %buf %ro_buf
OpExecutionMode %main LocalSize 1 1 1
OpDecorate %block Block
OpMemberDecorate %block 0 Offset 0
OpMemberDecorate %block 1 Offset 4
OpMemberDecorate %block 2 Offset 8
OpDecorate %buf DescriptorSet 0
OpDecorate %buf Binding 0
OpDecorate %ro_block Block
OpMemberDecorate %ro_block 0 Offset 0
OpDecorate %ro_buf DescriptorSet 0
OpDecorate %ro_buf Binding 1
OpDecorate %ro_buf NonWritable
%void = OpTypeVoid
%bool = OpTypeBool
%uint = OpTypeInt 32 0
%float = OpTypeFloat 32
%function = OpTypeFunction %void
%block = OpTypeStruct %uint %float %float
%block_ptr = OpTypePointer StorageBuffer %block
%uint_ptr = OpTypePointer StorageBuffer %uint
%float_ptr = OpTypePointer StorageBuffer %float
%buf = OpVariable %block_ptr StorageBuffer
%ro_block = OpTypeStruct %float
%ro_block_ptr = OpTypePointer StorageBuffer %ro_block
%ro_buf = OpVariable %ro_block_ptr StorageBuffer
%zero = OpConstant %uint 0
%one = OpConstant %uint 1
%two = OpConstant %uint 2
%fzero = OpConstant %float 0
%fone = OpConstant %float 1
%main = OpFunction %void None %function
%entry = OpLabel
%n_ptr = OpAccessChain %uint_ptr %buf %zero
%n = OpLoad %uint %n_ptr
%d_ptr = OpAccessChain %float_ptr %buf %one
%d = OpLoad %float %d_ptr
%out_ptr = OpAccessChain %float_ptr %buf %two
%ro_ptr = OpAccessChain %float_ptr %ro_buf %zero
OpBranch %header
%header = OpLabel
%i = OpPhi %uint %zero %entry %next %cont
%acc = OpPhi %float %fzero %entry %acc_next %cont
%cond = OpULessThan %bool %i %n
OpLoopMerge %merge %cont None
OpBranchConditional %cond %body %merge
%body = OpLabel
%take = OpUGreaterThan %bool %i %zero
OpSelectionMerge %if_merge None
OpBranchConditional %take %then %if_merge
%then = OpLabel
%inv = OpFDiv %float %fone %d
%ro_val = OpLoad %float %ro_ptr
%term = OpFMul %float %inv %ro_val
%added = OpFAdd %float %acc %term
OpBranch %if_merge
%if_merge = OpLabel
%acc_next = OpPhi %float %acc %body %added %then
OpBranch %cont
%cont = OpLabel
%next = OpIAdd %uint %i %one
OpBranch %header
%merge = OpLabel
OpStore %out_ptr %acc
OpReturn
OpFunctionEnd
)";
        auto words = assemble_test_module(licm_module);
        auto report = lc::spirv::optimize_spirv(
            words, {.level = 2, .preset = "compute", .enable_fast_math = false});
        expect_optimizer_report_ok(report);
        expect(validates(words));
        auto text = disassemble(words);
        auto loop_merge_pos = text.find("OpLoopMerge");
        auto fdiv_pos = text.find("OpFDiv");
        auto cond_branch_pos = text.find("OpSelectionMerge");
        expect(loop_merge_pos != std::string::npos);
        // LICM is deliberately absent from the default `compute` preset: SPIR-V
        // LICM has no GPU register-pressure model and lengthens live ranges
        // across GPU loops, which is 1.7-2.0x slower on the Vulkan bf16 GEMM.
        // The loop-invariant OpFDiv must therefore stay inside the loop, and no
        // LICM pass may be registered.
        for (const auto &pass : report.registered_passes) {
            expect(pass != "licm")
                << "the compute preset must not register LICM";
        }
        expect(fdiv_pos != std::string::npos && fdiv_pos > loop_merge_pos)
            << "the compute preset must leave the loop-invariant OpFDiv in the "
               "loop body (LICM is opt-in):\n"
            << text;
        // The conditional NonWritable OpLoad must remain after OpSelectionMerge.
        auto ro_load_pos = text.rfind("OpLoad");
        expect(cond_branch_pos != std::string::npos &&
               ro_load_pos != std::string::npos &&
               ro_load_pos > cond_branch_pos)
            << "conditional OpLoad must not be speculatively hoisted out of branch:\n"
            << text;
        // The same module with LICM requested through the explicit pass flag must
        // still hoist, so the opt-in escape hatch keeps working.
        ScopedEnvironmentVariable opt_in_licm{
            "LUISA_SPIRV_OPT_PASS_FLAGS", "--loop-invariant-code-motion"};
        auto opt_in_words = assemble_test_module(licm_module);
        auto opt_in_report = lc::spirv::optimize_spirv(
            opt_in_words,
            {.level = 2, .preset = "compute", .enable_fast_math = false});
        expect_optimizer_report_ok(opt_in_report);
        auto has_custom_licm = false;
        for (const auto &pass : opt_in_report.registered_passes) {
            has_custom_licm |= pass.find("loop-invariant-code-motion") !=
                               luisa::string::npos;
        }
        expect(has_custom_licm)
            << "LUISA_SPIRV_OPT_PASS_FLAGS=--loop-invariant-code-motion must "
               "still register the LICM pass";
        expect(validates(opt_in_words));
        auto opt_in_text = disassemble(opt_in_words);
        auto opt_in_loop_merge_pos = opt_in_text.find("OpLoopMerge");
        auto opt_in_fdiv_pos = opt_in_text.find("OpFDiv");
        auto opt_in_cond_branch_pos = opt_in_text.find("OpSelectionMerge");
        expect(opt_in_loop_merge_pos != std::string::npos);
        expect(opt_in_fdiv_pos != std::string::npos &&
               opt_in_fdiv_pos < opt_in_loop_merge_pos)
            << "opt-in LICM must hoist the loop-invariant OpFDiv before "
               "OpLoopMerge:\n"
            << opt_in_text;
        // The conditional NonWritable OpLoad must remain after OpSelectionMerge.
        auto opt_in_ro_load_pos = opt_in_text.rfind("OpLoad");
        expect(opt_in_cond_branch_pos != std::string::npos &&
               opt_in_ro_load_pos != std::string::npos &&
               opt_in_ro_load_pos > opt_in_cond_branch_pos)
            << "conditional OpLoad must not be speculatively hoisted out of branch:\n"
            << opt_in_text;
    };
}
