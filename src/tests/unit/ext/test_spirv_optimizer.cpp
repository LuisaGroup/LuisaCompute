#include "ut/ut.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <spirv-tools/libspirv.hpp>
#include <spirv-tools/optimizer.hpp>
#include <spirv/unified1/spirv.hpp11>

#include "spirv_codegen/optimizer.h"
#include "../../../backends/common/spirv_fma_rewrite.h"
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
%glsl = OpExtInstImport "GLSL.std.450"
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
%int = OpTypeInt 32 1
%v2float = OpTypeVector %float 2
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
%glsl = OpExtInstImport "GLSL.std.450"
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
$extra_declarations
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
      luisa::string_view body, luisa::string_view extra_decorations = {},
      luisa::string_view extra_declarations = {}) {
      auto module = replace_placeholder(
          std::string{uint_storage_module_prefix},
          "$extra_decorations", extra_decorations);
      module = replace_placeholder(
          std::move(module), "$extra_declarations", extra_declarations);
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
    // Wave 2a / B01: reuse a dominating load before the value-level cleanup so
    // the redundant loads never reach it.
    "load-cse",
    "simplification",
    // Wave 2a / A13: drop the integer computations whose demanded bits are all
    // known to be zero, after `simplification` folded the masks and shifts.
    "bit-tracking-dce",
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
    "gvn-hoist",
    "load-store-motion",
    "gvn-hoist",
    "if-conversion",
    "copy-propagate-arrays",
    // Wave 2a / A08: a store that a later same-type store in the same block
    // completely overwrites is dead. Runs right after the pass that materializes
    // most of those stores.
    "dead-store-elim",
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

// W0.1 value-level and cleanup tail. `eliminate-dead-functions` (B11) removes a
// function whose last call site died earlier in the same iteration,
// `strip-dead-prototypes` (A16) removes a declaration that nothing calls,
// `unify-const` (B10) merges structurally identical constants and
// `nonwritable-propagation` (B09) moves an all-members-NonWritable proof onto
// the OpVariable.
constexpr std::string_view compute_tail_after_float_div_opt[] = {
    "insert-extract-elim",
    "eliminate-dead-functions",
    "strip-dead-prototypes",
    "eliminate-dead-members",
    "unify-const",
    "eliminate-dead-constant",
    "dead-variable-elimination",
    "nonwritable-propagation",
    "spread-volatile-semantics",
    // Wave 2b / B04: only rewrites the literal `Aligned` operand of an existing
    // OpLoad/OpStore, so it runs once every load/store of this iteration exists
    // and before compact-ids renumbers the ids.
    "infer-alignment",
    "compact-ids",
};

// The `full` preset is the stock
// spvtools::Optimizer::RegisterPerformancePasses(false) pipeline
// (src/ext/SPIRV-Tools/source/opt/optimizer.cpp L185-230) minus the three
// passes that break spirv_codegen's invocation-convergence contract:
// `wrap-op-kill`, `merge-return` and `inline-exhaustive`. The remaining 43
// passes keep their stock order, plus W1.3/W1.4's `load-store-motion` and
// `gvn-hoist` right before `if-conversion`, plus W2a's `load-cse`,
// `bit-tracking-dce` and `dead-store-elim` (see the `compute` suffix above for
// why each one sits where it does); `loop-unroll` is split out because W0.3
// gates it on the input carrying explicit `Unroll` loop control instead of
// running the stock unconditional LoopUnrollPass(true).
constexpr std::string_view full_pipeline_before_unroll[] = {
    // structural normalization, minus wrap-op-kill/merge-return/inline-exhaustive
    "dead-branch-elim",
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
};

constexpr std::string_view full_pipeline_after_unroll[] = {
    "dead-branch-elim",
    "redundancy-elimination",
    "combine-access-chains",
    // Wave 2a / B01 (see the `compute` suffix above).
    "load-cse",
    "simplification",
    // Wave 2a / A13.
    "bit-tracking-dce",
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
    "gvn-hoist",
    "load-store-motion",
    "gvn-hoist",
    "if-conversion",
    "copy-propagate-arrays",
    // Wave 2a / A08 (see the `compute` suffix above).
    "dead-store-elim",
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

// Mirrors the compute tail's W0.1 value-level passes.
constexpr std::string_view full_safe_tail_after_fdiv[] = {
    "insert-extract-elim",
    "eliminate-dead-functions",
    "strip-dead-prototypes",
    "unify-const",
    "eliminate-dead-constant",
    "nonwritable-propagation",
    "spread-volatile-semantics",
    "infer-alignment",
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

// 44 stock passes minus wrap-op-kill/merge-return/inline-exhaustive, plus the
// three W1 passes (`gvn-hoist`, `load-store-motion`, `gvn-hoist`) before
// `if-conversion`, plus the three W2a passes (`load-cse`, `bit-tracking-dce`,
// `dead-store-elim`).
static_assert(std::size(compute_suffix_after_unroll) == 33u);
static_assert(std::size(full_pipeline_before_unroll) == 16u);
static_assert(std::size(full_pipeline_after_unroll) == 30u);
static_assert(std::size(full_pipeline_before_unroll) + 1u +
                  std::size(full_pipeline_after_unroll) ==
              47u);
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
    bool has_explicit_unroll, bool enable_fast_math) {
    std::vector<std::string> expected;
    append_pass_names(expected, full_pipeline_before_unroll);
    if (has_explicit_unroll) { expected.emplace_back("loop-unroll"); }
    append_pass_names(expected, full_pipeline_after_unroll);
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
    expect(report.output_validated)
        << "the optimized module must validate: " << report.diagnostics.c_str();
    expect(report.diagnostics.find("failed") == luisa::string::npos)
        << "a successful run must not report a failure diagnostic: "
        << report.diagnostics.c_str();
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

// Formats exact IEEE-754 float32 bits as a SPIR-V assembly hex-float literal.
// Using this instead of a decimal literal keeps NaN payloads and signed zero
// bits exact through the assembler.
[[nodiscard]] std::string hex_float_literal(uint32_t bits) {
    const bool negative = (bits >> 31u) != 0u;
    const auto exponent = (bits >> 23u) & 0xffu;
    const auto mantissa = bits & 0x7fffffu;
    std::string out = negative ? "-" : "";
    char buffer[48];
    if (exponent == 0xffu) {
        if (mantissa == 0u) {
            out += "0x1p+128";
        } else {
            std::snprintf(buffer, sizeof(buffer), "0x1.%06xp+128",
                          mantissa << 1u);
            out += buffer;
        }
        return out;
    }
    if (exponent == 0u) {
        if (mantissa == 0u) {
            out += "0x0p+0";
        } else {
            auto normalized = mantissa;
            auto shift = 0;
            while ((normalized & 0x800000u) == 0u) {
                normalized <<= 1u;
                ++shift;
            }
            normalized &= 0x7fffffu;
            std::snprintf(buffer, sizeof(buffer), "0x1.%06xp%d",
                          normalized << 1u, -126 - shift);
            out += buffer;
        }
        return out;
    }
    std::snprintf(buffer, sizeof(buffer), "0x1.%06xp%+d",
                  mantissa << 1u,
                  static_cast<int>(exponent) - 127);
    out += buffer;
    return out;
}

// Collects the constituent uint32 words of a constant result tree.
void collect_uint_constant_words(const std::vector<uint32_t> &words,
                                 uint32_t id,
                                 std::vector<uint32_t> &out,
                                 uint32_t depth = 0u) {
    if (depth > 8u) { return; }
    auto definition = find_definition(words, id);
    if (!definition) { return; }
    if (definition->opcode == spv::Op::OpConstant) {
        auto word_count =
            static_cast<size_t>(words[definition->offset] >> 16u);
        if (word_count >= 4u) {
            out.push_back(words[definition->offset + 3u]);
        }
    } else if (definition->opcode == spv::Op::OpConstantComposite) {
        auto word_count =
            static_cast<size_t>(words[definition->offset] >> 16u);
        for (uint32_t index = 3u; index < word_count; ++index) {
            collect_uint_constant_words(
                words, words[definition->offset + index], out, depth + 1u);
        }
    } else if (definition->opcode == spv::Op::OpConstantNull) {
        out.push_back(0u);
    }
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

[[nodiscard]] std::optional<uint32_t> stored_uint32_constant(
    const std::vector<uint32_t> &words) {
    auto stored = single_store_object_id(words);
    if (!stored) { return std::nullopt; }
    auto definition = find_definition(words, *stored);
    if (!definition || definition->opcode != spv::Op::OpConstant) {
        return std::nullopt;
    }
    return words[definition->offset + 3u];
}

[[nodiscard]] std::optional<uint64_t> stored_uint64_constant(
    const std::vector<uint32_t> &words) {
    auto stored = single_store_object_id(words);
    if (!stored) { return std::nullopt; }
    auto definition = find_definition(words, *stored);
    if (!definition || definition->opcode != spv::Op::OpConstant) {
        return std::nullopt;
    }
    return static_cast<uint64_t>(words[definition->offset + 3u]) |
           (static_cast<uint64_t>(words[definition->offset + 4u]) << 32u);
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
    // Backend-owned loop-control knobs. `LUISA_SPIRV_LOOP_HINTS` disables the
    // whole loop-control plan and `LUISA_SPIRV_LOOP_UNROLL_MAX_TRIP` changes the
    // exact trip-count ceiling, so both would silently change the emitted
    // OpLoopMerge literals (and therefore the optimized module a test inspects).
    ScopedEnvironmentVariable _loop_hints{"LUISA_SPIRV_LOOP_HINTS", nullptr};
    ScopedEnvironmentVariable _loop_unroll_max_trip{
        "LUISA_SPIRV_LOOP_UNROLL_MAX_TRIP", nullptr};

public:
    ScopedDefaultOptimizerEnvironment() noexcept = default;
};

[[nodiscard]] std::vector<uint32_t> assemble_test_module(
    luisa::string_view assembly = dead_arithmetic_module) {
    spvtools::SpirvTools tools{SPV_ENV_VULKAN_1_2};
    std::string diagnostics;
    tools.SetMessageConsumer(
        [&diagnostics](spv_message_level_t, const char *,
                       const spv_position_t &, const char *message) {
            if (!diagnostics.empty()) { diagnostics.push_back('\n'); }
            diagnostics.append(message);
        });
    std::vector<uint32_t> words;
    expect(tools.Assemble(std::string{assembly}, &words))
        << "failed to assemble the SPIR-V optimizer fixture: "
        << diagnostics << "\n" << assembly;
    expect(tools.Validate(words))
        << "SPIR-V optimizer fixture must validate before optimization: "
        << diagnostics << "\n" << assembly;
    return words;
}

// A minimal valid compute module that only declares one optional capability
// (and its SPIR-V extension, when the capability needs one). Used to pin the
// capability -> target-feature mapping without depending on any emitter.
[[nodiscard]] std::string capability_only_module(
    std::string_view capability, std::string_view extension) {
    std::string assembly = "OpCapability Shader\n";
    if (!capability.empty()) {
        assembly += "OpCapability ";
        assembly += capability;
        assembly += "\n";
    }
    if (!extension.empty()) {
        assembly += "OpExtension \"";
        assembly += extension;
        assembly += "\"\n";
    }
    assembly += R"(
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main"
OpExecutionMode %main LocalSize 1 1 1
%void = OpTypeVoid
%function = OpTypeFunction %void
%main = OpFunction %void None %function
%entry = OpLabel
OpReturn
OpFunctionEnd
)";
    return assembly;
}

struct CapabilityReconciliationExpectation {
    const char *capability;
    const char *extension;
    lc::spirv::SpirvTargetFeatureMask feature;
    bool capability_owned;
};

constexpr CapabilityReconciliationExpectation
    capability_reconciliation_expectations[] = {
        {"CooperativeVectorEXT", "SPV_EXT_cooperative_vector",
         lc::spirv::target_feature::cooperative_vector_ext, true},
        {"CooperativeVectorTrainingEXT", "SPV_EXT_cooperative_vector",
         lc::spirv::target_feature::cooperative_vector_ext, true},
        {"LongVectorEXT", "SPV_EXT_long_vector",
         lc::spirv::target_feature::shader_long_vector, true},
        {"Shader64BitIndexingEXT", "SPV_EXT_shader_64bit_indexing",
         lc::spirv::target_feature::shader_64bit_indexing, false},
        {"GroupNonUniformPartitionedEXT",
         "SPV_EXT_shader_subgroup_partitioned",
         lc::spirv::target_feature::shader_subgroup_partitioned, true},
        {"Float4EXT", "SPV_EXT_ocp_microscaling_types",
         lc::spirv::target_feature::shader_ocp_microscaling_types, true},
        {"Float6EXT", "SPV_EXT_ocp_microscaling_types",
         lc::spirv::target_feature::shader_ocp_microscaling_types, true},
        {"Float8UnsignedE8M0EXT", "SPV_EXT_ocp_microscaling_types",
         lc::spirv::target_feature::shader_ocp_microscaling_types, true},
        {"MXInt8EXT", "SPV_EXT_ocp_microscaling_types",
         lc::spirv::target_feature::shader_ocp_microscaling_types, true},
        {"BitcastExtractEXT", "SPV_EXT_ocp_microscaling_types",
         lc::spirv::target_feature::shader_ocp_microscaling_types, true},
        {"ConstantDataKHR", "SPV_KHR_constant_data",
         lc::spirv::target_feature::shader_constant_data, true},
        {"AbortKHR", "SPV_KHR_abort",
         lc::spirv::target_feature::shader_abort, true}};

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

// ---------------------------------------------------------------------------
// W0 decoration, variable and environment probes
// ---------------------------------------------------------------------------

// Counts OpDecorate (member_form = false) or OpMemberDecorate (member_form =
// true) instructions that carry `decoration`. `compact-ids` renumbers every id
// at the end of the pipeline, so a test must never look for a literal id.
[[nodiscard]] size_t count_decoration_instructions(
    const std::vector<uint32_t> &words, spv::Decoration decoration,
    bool member_form) {
    size_t count = 0u;
    for (size_t offset = kSpirvHeaderWordCount; offset < words.size();) {
        auto word_count = static_cast<size_t>(words[offset] >> 16u);
        if (word_count == 0u || word_count > words.size() - offset) { break; }
        auto opcode = static_cast<spv::Op>(words[offset] & 0xffffu);
        // OpDecorate:    target, decoration, [extra operands]
        // OpMemberDecorate: struct, member, decoration, [extra operands]
        if (!member_form && opcode == spv::Op::OpDecorate && word_count >= 3u &&
            static_cast<spv::Decoration>(words[offset + 2u]) == decoration) {
            ++count;
        } else if (member_form && opcode == spv::Op::OpMemberDecorate &&
                   word_count >= 4u &&
                   static_cast<spv::Decoration>(words[offset + 3u]) ==
                       decoration) {
            ++count;
        }
        offset += word_count;
    }
    return count;
}

// True when `target` carries `OpDecorate <target> <decoration> <value>`.
[[nodiscard]] bool has_decoration_operand(const std::vector<uint32_t> &words,
                                          uint32_t target,
                                          spv::Decoration decoration,
                                          uint32_t value) {
    for (size_t offset = kSpirvHeaderWordCount; offset < words.size();) {
        auto word_count = static_cast<size_t>(words[offset] >> 16u);
        if (word_count == 0u || word_count > words.size() - offset) { break; }
        if (static_cast<spv::Op>(words[offset] & 0xffffu) ==
                spv::Op::OpDecorate &&
            word_count >= 4u && words[offset + 1u] == target &&
            static_cast<spv::Decoration>(words[offset + 2u]) == decoration &&
            words[offset + 3u] == value) {
            return true;
        }
        offset += word_count;
    }
    return false;
}

// Target id of the first `OpDecorate <target> <decoration> ...` instruction, or
// nothing when the module has none.
[[nodiscard]] std::optional<uint32_t> first_decoration_target(
    const std::vector<uint32_t> &words, spv::Decoration decoration) {
    for (size_t offset = kSpirvHeaderWordCount; offset < words.size();) {
        auto word_count = static_cast<size_t>(words[offset] >> 16u);
        if (word_count == 0u || word_count > words.size() - offset) { break; }
        if (static_cast<spv::Op>(words[offset] & 0xffffu) ==
                spv::Op::OpDecorate &&
            word_count >= 3u &&
            static_cast<spv::Decoration>(words[offset + 2u]) == decoration) {
            return words[offset + 1u];
        }
        offset += word_count;
    }
    return std::nullopt;
}

// Result id of the StorageBuffer OpVariable bound at descriptor set 0 with
// `binding`, or nothing when the module has no such variable.
[[nodiscard]] std::optional<uint32_t> storage_buffer_variable_with_binding(
    const std::vector<uint32_t> &words, uint32_t binding) {
    for (size_t offset = kSpirvHeaderWordCount; offset < words.size();) {
        auto word_count = static_cast<size_t>(words[offset] >> 16u);
        if (word_count == 0u || word_count > words.size() - offset) { break; }
        // OpVariable: result type, result id, storage class, [initializer]
        if (static_cast<spv::Op>(words[offset] & 0xffffu) ==
                spv::Op::OpVariable &&
            word_count >= 4u &&
            static_cast<spv::StorageClass>(words[offset + 3u]) ==
                spv::StorageClass::StorageBuffer) {
            auto id = words[offset + 2u];
            if (has_decoration_operand(words, id, spv::Decoration::DescriptorSet,
                                       0u) &&
                has_decoration_operand(words, id, spv::Decoration::Binding,
                                       binding)) {
                return id;
            }
        }
        offset += word_count;
    }
    return std::nullopt;
}

// Value of an on-error dump knob, or an empty string when it is unset.
[[nodiscard]] std::string dump_knob(const char *name) {
    if (auto value = std::getenv(name)) { return std::string{value}; }
    return {};
}

// The documented boolean spellings of `LUISA_DUMP_SOURCE`
// (src/backends/common/dump_artifact.h). A boolean spelling selects the current
// working directory; any other non-empty value names a directory; the falsey
// spellings disable dumping.
[[nodiscard]] bool dump_knob_is_true(std::string_view text) {
    return text == "1" || text == "true" || text == "TRUE" || text == "on" ||
           text == "ON";
}

[[nodiscard]] bool dump_knob_is_false(std::string_view text) {
    return text == "0" || text == "false" || text == "FALSE" || text == "off" ||
           text == "OFF";
}

// A per-run suffix so an artifact written into a shared ambient directory can
// never be confused with the previous run's file.
[[nodiscard]] luisa::string unique_dump_label() {
    static std::atomic<uint64_t> counter{0u};
    return luisa::format(
        "luisa_v6_ambient_{:x}_{:x}",
        std::chrono::steady_clock::now().time_since_epoch().count(),
        counter.fetch_add(1u, std::memory_order_relaxed));
}

// Assembles a fixture that is structurally interesting but deliberately not
// Vulkan-1.2 valid (the declaration case below); the caller asserts why.
[[nodiscard]] std::vector<uint32_t>
assemble_unvalidated_module(luisa::string_view assembly) {
    spvtools::SpirvTools tools{SPV_ENV_VULKAN_1_2};
    std::vector<uint32_t> words;
    expect(tools.Assemble(std::string{assembly}, &words))
        << "failed to assemble the fixture";
    return words;
}

// ---------------------------------------------------------------------------
// W0 fixtures
// ---------------------------------------------------------------------------

// Two byte-identical OpConstantComposite vectors, both stored live so neither
// can be removed by dead-code elimination. `unify-const` must collapse them and
// `eliminate-dead-constant` must then remove the orphan.
constexpr auto unify_const_module = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %out
OpExecutionMode %main LocalSize 1 1 1
OpDecorate %block Block
OpMemberDecorate %block 0 Offset 0
OpMemberDecorate %block 1 Offset 16
OpDecorate %out DescriptorSet 0
OpDecorate %out Binding 0
%void = OpTypeVoid
%uint = OpTypeInt 32 0
%v4uint = OpTypeVector %uint 4
%function = OpTypeFunction %void
%block = OpTypeStruct %v4uint %v4uint
%block_ptr = OpTypePointer StorageBuffer %block
%v4uint_ptr = OpTypePointer StorageBuffer %v4uint
%out = OpVariable %block_ptr StorageBuffer
%zero = OpConstant %uint 0
%one = OpConstant %uint 1
%two = OpConstant %uint 2
%first = OpConstantComposite %v4uint %one %two %one %two
%second = OpConstantComposite %v4uint %one %two %one %two
%main = OpFunction %void None %function
%entry = OpLabel
%first_ptr = OpAccessChain %v4uint_ptr %out %zero
%second_ptr = OpAccessChain %v4uint_ptr %out %one
OpStore %first_ptr %first
OpStore %second_ptr %second
OpReturn
OpFunctionEnd
)";

// Every member of the input block is NonWritable and nothing writes it, so
// `nonwritable-propagation` must move the proof onto the OpVariable.
constexpr auto nonwritable_all_members_module = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %in %out
OpExecutionMode %main LocalSize 1 1 1
OpDecorate %in_block Block
OpMemberDecorate %in_block 0 Offset 0
OpMemberDecorate %in_block 1 Offset 4
OpMemberDecorate %in_block 0 NonWritable
OpMemberDecorate %in_block 1 NonWritable
OpDecorate %out_block Block
OpMemberDecorate %out_block 0 Offset 0
OpDecorate %in DescriptorSet 0
OpDecorate %in Binding 0
OpDecorate %out DescriptorSet 0
OpDecorate %out Binding 1
%void = OpTypeVoid
%uint = OpTypeInt 32 0
%function = OpTypeFunction %void
%in_block = OpTypeStruct %uint %uint
%out_block = OpTypeStruct %uint
%in_block_ptr = OpTypePointer StorageBuffer %in_block
%out_block_ptr = OpTypePointer StorageBuffer %out_block
%uint_ptr = OpTypePointer StorageBuffer %uint
%in = OpVariable %in_block_ptr StorageBuffer
%out = OpVariable %out_block_ptr StorageBuffer
%zero = OpConstant %uint 0
%one = OpConstant %uint 1
%main = OpFunction %void None %function
%entry = OpLabel
%a_ptr = OpAccessChain %uint_ptr %in %zero
%a = OpLoad %uint %a_ptr
%b_ptr = OpAccessChain %uint_ptr %in %one
%b = OpLoad %uint %b_ptr
%sum = OpIAdd %uint %a %b
%dst_ptr = OpAccessChain %uint_ptr %out %zero
OpStore %dst_ptr %sum
OpReturn
OpFunctionEnd
)";

// Member 1 is writable (no NonWritable decoration) and really is written, so
// the struct-level proof does not hold and the variable must stay undecorated.
constexpr auto nonwritable_one_writable_member_module = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %in %out
OpExecutionMode %main LocalSize 1 1 1
OpDecorate %in_block Block
OpMemberDecorate %in_block 0 Offset 0
OpMemberDecorate %in_block 1 Offset 4
OpMemberDecorate %in_block 0 NonWritable
OpDecorate %out_block Block
OpMemberDecorate %out_block 0 Offset 0
OpDecorate %in DescriptorSet 0
OpDecorate %in Binding 0
OpDecorate %out DescriptorSet 0
OpDecorate %out Binding 1
%void = OpTypeVoid
%uint = OpTypeInt 32 0
%function = OpTypeFunction %void
%in_block = OpTypeStruct %uint %uint
%out_block = OpTypeStruct %uint
%in_block_ptr = OpTypePointer StorageBuffer %in_block
%out_block_ptr = OpTypePointer StorageBuffer %out_block
%uint_ptr = OpTypePointer StorageBuffer %uint
%in = OpVariable %in_block_ptr StorageBuffer
%out = OpVariable %out_block_ptr StorageBuffer
%zero = OpConstant %uint 0
%one = OpConstant %uint 1
%main = OpFunction %void None %function
%entry = OpLabel
%a_ptr = OpAccessChain %uint_ptr %in %zero
%a = OpLoad %uint %a_ptr
%b_ptr = OpAccessChain %uint_ptr %in %one
%dst_ptr = OpAccessChain %uint_ptr %out %zero
OpStore %dst_ptr %a
OpStore %b_ptr %a
OpReturn
OpFunctionEnd
)";

// `%callee` is only called from a block guarded by a constant-false branch, so
// `dead-branch-elim` removes the call site and the tail
// `eliminate-dead-functions` must remove the function.
constexpr auto dead_branch_callee_module = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %out
OpExecutionMode %main LocalSize 1 1 1
OpDecorate %block Block
OpMemberDecorate %block 0 Offset 0
OpDecorate %out DescriptorSet 0
OpDecorate %out Binding 0
%void = OpTypeVoid
%bool = OpTypeBool
%uint = OpTypeInt 32 0
%function = OpTypeFunction %void
%block = OpTypeStruct %uint
%block_ptr = OpTypePointer StorageBuffer %block
%uint_ptr = OpTypePointer StorageBuffer %uint
%out = OpVariable %block_ptr StorageBuffer
%zero = OpConstant %uint 0
%one = OpConstant %uint 1
%false = OpConstantFalse %bool
%main = OpFunction %void None %function
%entry = OpLabel
OpSelectionMerge %merge None
OpBranchConditional %false %dead %live
%dead = OpLabel
%call = OpFunctionCall %void %callee
OpBranch %merge
%live = OpLabel
OpBranch %merge
%merge = OpLabel
%dst_ptr = OpAccessChain %uint_ptr %out %zero
OpStore %dst_ptr %one
OpReturn
OpFunctionEnd
%callee = OpFunction %void None %function
%callee_entry = OpLabel
OpReturn
OpFunctionEnd
)";

// A function declaration. `OpCapability Linkage` (mandatory for a declaration)
// is outside the Vulkan 1.2 capability allowlist, so this module is
// deliberately not Vulkan valid; the preset test asserts that boundary.
constexpr auto linkage_declaration_module = R"(
OpCapability Shader
OpCapability Linkage
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main"
OpExecutionMode %main LocalSize 1 1 1
OpDecorate %callee LinkageAttributes "external_callee" Import
%void = OpTypeVoid
%function = OpTypeFunction %void
%callee = OpFunction %void None %function
OpFunctionEnd
%main = OpFunction %void None %function
%entry = OpLabel
OpReturn
OpFunctionEnd
)";

// An outlined callable invoked from the body of a loop that also carries an
// OpControlBarrier and a subgroup collective. Exhaustively inlining it would
// move the barrier into a different invocation-convergence domain, which is
// exactly what the `full` preset must not do.
constexpr auto outlined_callable_in_barrier_loop_module = R"(
OpCapability Shader
OpCapability GroupNonUniformArithmetic
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %out
OpExecutionMode %main LocalSize 1 1 1
OpDecorate %block Block
OpMemberDecorate %block 0 Offset 0
OpDecorate %out DescriptorSet 0
OpDecorate %out Binding 0
%void = OpTypeVoid
%bool = OpTypeBool
%uint = OpTypeInt 32 0
%function = OpTypeFunction %void
%block = OpTypeStruct %uint
%block_ptr = OpTypePointer StorageBuffer %block
%uint_ptr = OpTypePointer StorageBuffer %uint
%out = OpVariable %block_ptr StorageBuffer
%zero = OpConstant %uint 0
%one = OpConstant %uint 1
%four = OpConstant %uint 4
%workgroup_scope = OpConstant %uint 2
%subgroup_scope = OpConstant %uint 3
%acquire_release_workgroup_memory = OpConstant %uint 264
%main = OpFunction %void None %function
%entry = OpLabel
OpBranch %header
%header = OpLabel
%index = OpPhi %uint %zero %entry %next %continue
%more = OpULessThan %bool %index %four
OpLoopMerge %merge %continue None
OpBranchConditional %more %body %merge
%body = OpLabel
%outlined_call = OpFunctionCall %void %outlined
OpBranch %continue
%continue = OpLabel
%next = OpIAdd %uint %index %one
OpBranch %header
%merge = OpLabel
%dst_ptr = OpAccessChain %uint_ptr %out %zero
OpStore %dst_ptr %one
OpReturn
OpFunctionEnd
%outlined = OpFunction %void None %function
%outlined_entry = OpLabel
OpControlBarrier %workgroup_scope %workgroup_scope %acquire_release_workgroup_memory
%collective = OpGroupNonUniformIAdd %uint %subgroup_scope Reduce %one
OpReturn
OpFunctionEnd
)";


// ---------------------------------------------------------------------------
// W1 load-store-motion / gvn-hoist preset fixtures
// ---------------------------------------------------------------------------

// A structured diamond whose two arms load the same StorageBuffer slot, add the
// same constant, and store the result back to the same slot. Running
// `load-store-motion` then `gvn-hoist` before `if-conversion` collapses this into
// one load, one add, and one store, which is what lets `if-conversion` fold the
// (then empty) diamond.
//
// Counts in the input: 3 x OpLoad (the flag plus the two arm loads) and
// 2 x OpStore (one per arm). Counts in a fully folded output: 2 x OpLoad (the
// flag plus the hoisted slot load) and 1 x OpStore (the sunk store).
constexpr auto diamond_load_store_module = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %out
OpExecutionMode %main LocalSize 1 1 1
OpDecorate %block Block
OpMemberDecorate %block 0 Offset 0
OpMemberDecorate %block 1 Offset 4
OpMemberDecorate %block 2 Offset 8
OpDecorate %out DescriptorSet 0
OpDecorate %out Binding 0
%void = OpTypeVoid
%bool = OpTypeBool
%float = OpTypeFloat 32
%uint = OpTypeInt 32 0
%function = OpTypeFunction %void
%block = OpTypeStruct %float %float %uint
%block_ptr = OpTypePointer StorageBuffer %block
%float_ptr = OpTypePointer StorageBuffer %float
%uint_ptr = OpTypePointer StorageBuffer %uint
%out = OpVariable %block_ptr StorageBuffer
%zero = OpConstant %uint 0
%one = OpConstant %uint 1
%two = OpConstant %uint 2
%step = OpConstant %float 1
%main = OpFunction %void None %function
%entry = OpLabel
%src_ptr = OpAccessChain %float_ptr %out %zero
%dst_ptr = OpAccessChain %float_ptr %out %one
%flag_ptr = OpAccessChain %uint_ptr %out %two
%flag_value = OpLoad %uint %flag_ptr
%cond = OpINotEqual %bool %flag_value %zero
OpSelectionMerge %merge_block None
OpBranchConditional %cond %then_block %else_block
%then_block = OpLabel
%then_loaded = OpLoad %float %src_ptr
%then_sum = OpFAdd %float %then_loaded %step
OpStore %dst_ptr %then_sum
OpBranch %merge_block
%else_block = OpLabel
%else_loaded = OpLoad %float %src_ptr
%else_sum = OpFAdd %float %else_loaded %step
OpStore %dst_ptr %else_sum
OpBranch %merge_block
%merge_block = OpLabel
OpReturn
OpFunctionEnd
)";

// BM-2b: two `Aliased` StorageBuffer bindings over the same layout may address
// the same bytes, so a store through one followed by a load through the other in
// the same arm is a read-after-write dependency. Hoisting that load to the
// diamond header (or sinking the store past it) would read the stale value, so
// both must keep their counts and their order.
constexpr auto aliased_raw_diamond_module = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %view_a %view_b %flags %out
OpExecutionMode %main LocalSize 1 1 1
OpDecorate %block Block
OpMemberDecorate %block 0 Offset 0
OpDecorate %flag_block Block
OpMemberDecorate %flag_block 0 Offset 0
OpDecorate %view_a DescriptorSet 0
OpDecorate %view_a Binding 0
OpDecorate %view_a Aliased
OpDecorate %view_b DescriptorSet 0
OpDecorate %view_b Binding 1
OpDecorate %view_b Aliased
OpDecorate %flags DescriptorSet 0
OpDecorate %flags Binding 2
OpDecorate %out DescriptorSet 0
OpDecorate %out Binding 3
%void = OpTypeVoid
%bool = OpTypeBool
%float = OpTypeFloat 32
%uint = OpTypeInt 32 0
%function = OpTypeFunction %void
%block = OpTypeStruct %float
%flag_block = OpTypeStruct %uint
%block_ptr = OpTypePointer StorageBuffer %block
%flag_block_ptr = OpTypePointer StorageBuffer %flag_block
%float_ptr = OpTypePointer StorageBuffer %float
%uint_ptr = OpTypePointer StorageBuffer %uint
%view_a = OpVariable %block_ptr StorageBuffer
%view_b = OpVariable %block_ptr StorageBuffer
%flags = OpVariable %flag_block_ptr StorageBuffer
%out = OpVariable %block_ptr StorageBuffer
%zero = OpConstant %uint 0
%one_value = OpConstant %float 1
%two_value = OpConstant %float 2
%main = OpFunction %void None %function
%entry = OpLabel
%a_ptr = OpAccessChain %float_ptr %view_a %zero
%b_ptr = OpAccessChain %float_ptr %view_b %zero
%dst_ptr = OpAccessChain %float_ptr %out %zero
%flag_ptr = OpAccessChain %uint_ptr %flags %zero
%flag_value = OpLoad %uint %flag_ptr
%cond = OpINotEqual %bool %flag_value %zero
OpSelectionMerge %merge_block None
OpBranchConditional %cond %then_block %else_block
%then_block = OpLabel
OpStore %a_ptr %one_value
%then_loaded = OpLoad %float %b_ptr
OpBranch %merge_block
%else_block = OpLabel
OpStore %a_ptr %two_value
%else_loaded = OpLoad %float %b_ptr
OpBranch %merge_block
%merge_block = OpLabel
%merged_value = OpPhi %float %then_loaded %then_block %else_loaded %else_block
OpStore %dst_ptr %merged_value
OpReturn
OpFunctionEnd
)";

// The two arms compute the same product with plain `OpFMul`, and only the
// then-arm's instruction carries `NoContraction`. Strict-math mode must keep the
// constraint on whichever `OpFMul` survives the hoist.
constexpr auto no_contraction_diamond_module = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %lhs %rhs %flags %out
OpExecutionMode %main LocalSize 1 1 1
OpDecorate %block Block
OpMemberDecorate %block 0 Offset 0
OpDecorate %flag_block Block
OpMemberDecorate %flag_block 0 Offset 0
OpDecorate %lhs DescriptorSet 0
OpDecorate %lhs Binding 0
OpDecorate %rhs DescriptorSet 0
OpDecorate %rhs Binding 1
OpDecorate %flags DescriptorSet 0
OpDecorate %flags Binding 2
OpDecorate %out DescriptorSet 0
OpDecorate %out Binding 3
OpDecorate %then_product NoContraction
%void = OpTypeVoid
%bool = OpTypeBool
%float = OpTypeFloat 32
%uint = OpTypeInt 32 0
%function = OpTypeFunction %void
%block = OpTypeStruct %float
%flag_block = OpTypeStruct %uint
%block_ptr = OpTypePointer StorageBuffer %block
%flag_block_ptr = OpTypePointer StorageBuffer %flag_block
%float_ptr = OpTypePointer StorageBuffer %float
%uint_ptr = OpTypePointer StorageBuffer %uint
%lhs = OpVariable %block_ptr StorageBuffer
%rhs = OpVariable %block_ptr StorageBuffer
%flags = OpVariable %flag_block_ptr StorageBuffer
%out = OpVariable %block_ptr StorageBuffer
%zero = OpConstant %uint 0
%main = OpFunction %void None %function
%entry = OpLabel
%lhs_ptr = OpAccessChain %float_ptr %lhs %zero
%rhs_ptr = OpAccessChain %float_ptr %rhs %zero
%dst_ptr = OpAccessChain %float_ptr %out %zero
%flag_ptr = OpAccessChain %uint_ptr %flags %zero
%lhs_value = OpLoad %float %lhs_ptr
%rhs_value = OpLoad %float %rhs_ptr
%flag_value = OpLoad %uint %flag_ptr
%cond = OpINotEqual %bool %flag_value %zero
OpSelectionMerge %merge_block None
OpBranchConditional %cond %then_block %else_block
%then_block = OpLabel
%then_product = OpFMul %float %lhs_value %rhs_value
OpBranch %merge_block
%else_block = OpLabel
%else_product = OpFMul %float %lhs_value %rhs_value
OpBranch %merge_block
%merge_block = OpLabel
%merged_product = OpPhi %float %then_product %then_block %else_product %else_block
OpStore %dst_ptr %merged_product
OpReturn
OpFunctionEnd
)";

// ---------------------------------------------------------------------------
// Wave 2a preset fixtures
// ---------------------------------------------------------------------------

// A03 + A13 in one shader: `(x & 0xFF) | (y << 8)` is observed only through
// `& 0xFF`, the comparison of the result has its constant on the left, and the
// front value is shifted twice in the same direction.
//
// Counts in the input: 1 x OpBitwiseOr, 3 x OpShiftLeftLogical
// (`y << 8`, `%mid`, `%chained`) and 1 x OpULessThan (constant left operand).
// Counts in a fully optimized output: 0 x OpBitwiseOr (the dead OR is removed),
// 1 x OpShiftLeftLogical (the dead `y << 8` is removed and the `<< 3` / `<< 5`
// chain merges into one `<< 8`) and 1 x OpUGreaterThan (the flipped relation).
constexpr auto wave2a_arith_module = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %out
OpExecutionMode %main LocalSize 1 1 1
OpDecorate %block Block
OpMemberDecorate %block 0 Offset 0
OpMemberDecorate %block 1 Offset 4
OpMemberDecorate %block 2 Offset 8
OpDecorate %out DescriptorSet 0
OpDecorate %out Binding 0
%void = OpTypeVoid
%bool = OpTypeBool
%uint = OpTypeInt 32 0
%function = OpTypeFunction %void
%block = OpTypeStruct %uint %uint %uint
%block_ptr = OpTypePointer StorageBuffer %block
%uint_ptr = OpTypePointer StorageBuffer %uint
%out = OpVariable %block_ptr StorageBuffer
%zero = OpConstant %uint 0
%one = OpConstant %uint 1
%two = OpConstant %uint 2
%three = OpConstant %uint 3
%five = OpConstant %uint 5
%eight = OpConstant %uint 8
%mask = OpConstant %uint 255
%main = OpFunction %void None %function
%entry = OpLabel
%x_ptr = OpAccessChain %uint_ptr %out %zero
%x = OpLoad %uint %x_ptr
%y_ptr = OpAccessChain %uint_ptr %out %one
%y = OpLoad %uint %y_ptr
%dst_ptr = OpAccessChain %uint_ptr %out %two
%lo = OpBitwiseAnd %uint %x %mask
%hi = OpShiftLeftLogical %uint %y %eight
%combined = OpBitwiseOr %uint %lo %hi
%masked = OpBitwiseAnd %uint %combined %mask
%cmp = OpULessThan %bool %mask %masked
%front = OpSelect %uint %cmp %masked %zero
%mid = OpShiftLeftLogical %uint %front %three
%chained = OpShiftLeftLogical %uint %mid %five
OpStore %dst_ptr %chained
OpReturn
OpFunctionEnd
)";

// B01: three loads of the same address. The first two are separated by nothing
// but pure arithmetic, so `load-cse` merges them; the third is separated by a
// store through an `Aliased` view of the same layout, so it must survive.
//
// Counts in the input: 3 x OpLoad and 3 x OpStore. Counts in the output:
// 2 x OpLoad and 3 x OpStore, and the surviving load keeps its place after the
// aliased store.
constexpr auto wave2a_load_cse_module = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %src %view %out
OpExecutionMode %main LocalSize 1 1 1
OpDecorate %block Block
OpMemberDecorate %block 0 Offset 0
OpDecorate %out_block Block
OpMemberDecorate %out_block 0 Offset 0
OpMemberDecorate %out_block 1 Offset 4
OpDecorate %src DescriptorSet 0
OpDecorate %src Binding 0
OpDecorate %view DescriptorSet 0
OpDecorate %view Binding 1
OpDecorate %view Aliased
OpDecorate %out DescriptorSet 0
OpDecorate %out Binding 2
%void = OpTypeVoid
%float = OpTypeFloat 32
%uint = OpTypeInt 32 0
%function = OpTypeFunction %void
%block = OpTypeStruct %float
%out_block = OpTypeStruct %float %float
%block_ptr = OpTypePointer StorageBuffer %block
%out_block_ptr = OpTypePointer StorageBuffer %out_block
%float_ptr = OpTypePointer StorageBuffer %float
%src = OpVariable %block_ptr StorageBuffer
%view = OpVariable %block_ptr StorageBuffer
%out = OpVariable %out_block_ptr StorageBuffer
%zero = OpConstant %uint 0
%one = OpConstant %uint 1
%one_value = OpConstant %float 1
%main = OpFunction %void None %function
%entry = OpLabel
%src_ptr = OpAccessChain %float_ptr %src %zero
%view_ptr = OpAccessChain %float_ptr %view %zero
%dst0_ptr = OpAccessChain %float_ptr %out %zero
%dst1_ptr = OpAccessChain %float_ptr %out %one
%a = OpLoad %float %src_ptr
%b = OpLoad %float %src_ptr
%sum = OpFAdd %float %a %b
OpStore %dst0_ptr %sum
OpStore %view_ptr %one_value
%c = OpLoad %float %src_ptr
%difference = OpFSub %float %sum %c
OpStore %dst1_ptr %difference
OpReturn
OpFunctionEnd
)";

// A08: the first store to the slot is overwritten by the second one in the same
// block, with no read of that address in between.
//
// Counts in the input: 3 x OpStore and 1 x OpLoad. Counts in the output:
// 2 x OpStore (the overwritten one is gone) and 1 x OpLoad.
constexpr auto wave2a_dead_store_module = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %out
OpExecutionMode %main LocalSize 1 1 1
OpDecorate %block Block
OpMemberDecorate %block 0 Offset 0
OpMemberDecorate %block 1 Offset 4
OpMemberDecorate %block 2 Offset 8
OpDecorate %out DescriptorSet 0
OpDecorate %out Binding 0
%void = OpTypeVoid
%uint = OpTypeInt 32 0
%function = OpTypeFunction %void
%block = OpTypeStruct %uint %uint %uint
%block_ptr = OpTypePointer StorageBuffer %block
%uint_ptr = OpTypePointer StorageBuffer %uint
%out = OpVariable %block_ptr StorageBuffer
%zero = OpConstant %uint 0
%one = OpConstant %uint 1
%two = OpConstant %uint 2
%main = OpFunction %void None %function
%entry = OpLabel
%dst_ptr = OpAccessChain %uint_ptr %out %zero
%alt_ptr = OpAccessChain %uint_ptr %out %one
%src_ptr = OpAccessChain %uint_ptr %out %two
OpStore %dst_ptr %one
OpStore %dst_ptr %two
%value = OpLoad %uint %dst_ptr
OpStore %alt_ptr %value
OpReturn
OpFunctionEnd
)";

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
                       pass != "loop-unswitch" &&
                       pass != "licm")
                    << "compute preset must not register " << pass.c_str();
            }
            // W0.1/B11: the tail now runs the reachability-based dead-function
            // pass, so this name must be present (and only inside the tail).
            expect(std::count(compute_report.registered_passes.begin(),
                              compute_report.registered_passes.end(),
                              luisa::string{"eliminate-dead-functions"}) == 1)
                << "compute must register exactly one tail "
                   "eliminate-dead-functions";
            expect(validates(compute_words));

            auto full_words = assemble_test_module();
            auto full_report = lc::spirv::optimize_spirv(
                full_words,
                {.level = 3,
                 .preset = "full",
                 .enable_fast_math = enable_fast_math});
            expect_optimizer_report_ok(full_report);
            expect(full_report.effective_preset == "full");
            // W0.3: `full` no longer unrolls unconditionally. The fixture has
            // no explicit `Unroll` loop control, so the pass must not be
            // registered (the positive case is
            // spirv_w0_full_preset_gates_loop_unroll_on_explicit_control).
            expect(!full_report.loop_unroll_registered)
                << "`full` must gate loop-unroll on explicit Unroll control";
            expect(full_report.capability_trim_registered);
            expect(full_report.max_iterations == 5u);
            expect(full_report.fma_contraction_attempted == enable_fast_math);
            expect_exact_pass_sequence(
                full_report,
                expected_full_pass_sequence(false, enable_fast_math));
            // W0.3: the convergence-unsafe structural passes must be gone from
            // the `full` preset as well.
            for (const auto &pass : full_report.registered_passes) {
                expect(pass != "inline-exhaustive" &&
                       pass != "inline-entry-points-exhaustive" &&
                       pass != "merge-return" &&
                       pass != "wrap-op-kill")
                    << "full preset must not register the convergence-unsafe "
                    << pass.c_str();
            }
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

    "spirv_capability_reconciliation_maps_ext_and_shader_capabilities"_test = [] {
        using namespace lc::spirv;
        auto plain = assemble_test_module();
        for (auto const &expectation : capability_reconciliation_expectations) {
            auto words = assemble_test_module(capability_only_module(
                expectation.capability, expectation.extension));
            expect(spirv_target_feature_is_capability_owned(expectation.feature) ==
                   expectation.capability_owned)
                << "capability ownership mismatch for " << expectation.capability;
            // A present declaration always recovers the bit, even when the
            // emission contract omitted it.
            expect(eq(reconcile_spirv_target_features(
                          words.data(), words.size(), 0u),
                      expectation.feature))
                << "capability not mapped to its target feature: "
                << expectation.capability;
            // A present declaration retains the bit when it was already
            // recorded.
            expect(eq(reconcile_spirv_target_features(
                          words.data(), words.size(), expectation.feature),
                      expectation.feature));
            // Absence of a capability-owned declaration drops the provisional
            // bit; a runtime-owned requirement survives absence.
            auto absent = reconcile_spirv_target_features(
                plain.data(), plain.size(), expectation.feature);
            expect(eq(absent,
                      expectation.capability_owned ? 0u : expectation.feature))
                << "absence reconciliation mismatch for "
                << expectation.capability;
        }
    };

    "spirv_capability_reconciliation_does_not_collapse_nv_and_ext_cooperative_vector"_test = [] {
        using namespace lc::spirv;
        constexpr auto nv = target_feature::cooperative_vector;
        constexpr auto ext = target_feature::cooperative_vector_ext;
        auto ext_module = assemble_test_module(capability_only_module(
            "CooperativeVectorEXT", "SPV_EXT_cooperative_vector"));
        auto ext_training = assemble_test_module(capability_only_module(
            "CooperativeVectorTrainingEXT", "SPV_EXT_cooperative_vector"));
        auto nv_module = assemble_test_module(capability_only_module(
            "CooperativeVectorNV", "SPV_NV_cooperative_vector"));
        auto nv_training = assemble_test_module(capability_only_module(
            "CooperativeVectorTrainingNV", "SPV_NV_cooperative_vector"));
        expect(eq(reconcile_spirv_target_features(
                      ext_module.data(), ext_module.size(), 0u),
                  ext));
        expect(eq(reconcile_spirv_target_features(
                      ext_training.data(), ext_training.size(), 0u),
                  ext));
        expect(eq(reconcile_spirv_target_features(
                      nv_module.data(), nv_module.size(), 0u),
                  nv));
        expect(eq(reconcile_spirv_target_features(
                      nv_training.data(), nv_training.size(), 0u),
                  nv));
        for (auto const &words : {ext_module, ext_training}) {
            auto reconciled = reconcile_spirv_target_features(
                words.data(), words.size(), nv);
            expect(eq(reconciled, ext));
            expect(eq(reconciled & nv, 0u))
                << "an EXT artifact must not acquire the NV feature bit";
        }
        for (auto const &words : {nv_module, nv_training}) {
            auto reconciled = reconcile_spirv_target_features(
                words.data(), words.size(), ext);
            expect(eq(reconciled, nv));
            expect(eq(reconciled & ext, 0u))
                << "an NV artifact must not acquire the EXT feature bit";
        }
    };

    "spirv_optimizer_skips_trim_for_ext_and_shader_extension_capabilities"_test = [] {
        for (auto const &expectation : capability_reconciliation_expectations) {
            auto words = assemble_test_module(capability_only_module(
                expectation.capability, expectation.extension));
            auto report = lc::spirv::optimize_spirv(
                words, {.level = 1, .preset = "lightweight"});
            expect(report.attempted) << expectation.capability;
            expect(report.succeeded)
                << "optimizer rejected " << expectation.capability << ": "
                << report.diagnostics;
            expect(!report.capability_trim_registered)
                << "capability trim must refuse unknown capability "
                << expectation.capability;
            expect(report.output_validated) << report.diagnostics;
            expect(validates(words));
            auto text = disassemble(words);
            std::string declaration = "OpCapability ";
            declaration += expectation.capability;
            expect(text.find(declaration) != std::string::npos)
                << "a module declaring " << expectation.capability
                << " must not have its capability trimmed\n"
                << text;
        }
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
    // --- W0.1: unify-const (B10) ------------------------------------------
    "spirv_w0_unify_const_collapses_identical_composites"_test = [] {
        ScopedDefaultOptimizerEnvironment defaults;
        auto words = assemble_test_module(unify_const_module);
        expect(eq(count_instructions(words, spv::Op::OpConstantComposite), 2u))
            << "the fixture must start with two identical composite constants";
        auto original = words;
        auto report = lc::spirv::optimize_spirv(
            words, {.level = 2, .preset = "compute"});
        expect_optimizer_report_ok(report);
        expect(report.changed);
        expect(words != original);
        expect(validates(words));
        expect(eq(count_instructions(words, spv::Op::OpConstantComposite), 1u))
            << "unify-const must collapse the two identical composites:\n"
            << disassemble(words);
        // Both stores are live side effects, so the collapse cannot be an
        // accident of dead-code elimination.
        expect(eq(count_instructions(words, spv::Op::OpStore), 2u))
            << "both stores must survive the preset";
        // Fixed point: the optimized module must not move again.
        auto second = lc::spirv::optimize_spirv(
            words, {.level = 2, .preset = "compute"});
        expect_optimizer_report_ok(second);
        expect(!second.changed)
            << "the optimized module must be a fixed point of `compute`:\n"
            << second.diagnostics;
        expect(eq(second.output_word_count, second.input_word_count));
        expect(validates(words));
    };

    // --- W0.1: nonwritable-propagation (B09) ------------------------------
    "spirv_w0_nonwritable_propagation_promotes_all_readonly_struct"_test = [] {
        ScopedDefaultOptimizerEnvironment defaults;
        auto readonly_words =
            assemble_test_module(nonwritable_all_members_module);
        expect(eq(count_decoration_instructions(
                      readonly_words, spv::Decoration::NonWritable, false),
                  0u))
            << "the fixture must not decorate the OpVariable yet";
        expect(eq(count_decoration_instructions(
                      readonly_words, spv::Decoration::NonWritable, true),
                  2u));
        auto report = lc::spirv::optimize_spirv(
            readonly_words, {.level = 2, .preset = "compute"});
        expect_optimizer_report_ok(report);
        expect(validates(readonly_words));
        expect(eq(count_decoration_instructions(
                      readonly_words, spv::Decoration::NonWritable, false),
                  1u))
            << "the all-members proof must be promoted to the OpVariable:\n"
            << disassemble(readonly_words);
        expect(eq(count_decoration_instructions(
                      readonly_words, spv::Decoration::NonWritable, true),
                  0u))
            << "the redundant per-member decorations must be removed:\n"
            << disassemble(readonly_words);
        // The promoted decoration must target the read-only *input* variable
        // (binding 0), not the written output variable (binding 1).
        auto readonly_variable =
            storage_buffer_variable_with_binding(readonly_words, 0u);
        auto written_variable =
            storage_buffer_variable_with_binding(readonly_words, 1u);
        expect(readonly_variable.has_value());
        expect(written_variable.has_value());
        auto promoted = first_decoration_target(
            readonly_words, spv::Decoration::NonWritable);
        expect(promoted.has_value());
        expect(promoted.has_value() && readonly_variable.has_value() &&
               *promoted == *readonly_variable)
            << "NonWritable must be promoted onto the read-only input variable";
        expect(promoted.has_value() && written_variable.has_value() &&
               *promoted != *written_variable)
            << "the written output variable must stay writable";

        // Negative case: one writable member means no struct-level proof.
        auto writable_words =
            assemble_test_module(nonwritable_one_writable_member_module);
        expect(eq(count_decoration_instructions(
                      writable_words, spv::Decoration::NonWritable, true),
                  1u))
            << "the fixture must decorate exactly one member";
        auto writable_report = lc::spirv::optimize_spirv(
            writable_words, {.level = 2, .preset = "compute"});
        expect_optimizer_report_ok(writable_report);
        expect(validates(writable_words));
        expect(eq(count_decoration_instructions(
                      writable_words, spv::Decoration::NonWritable, false),
                  0u))
            << "a struct with a writable member must not be promoted:\n"
            << disassemble(writable_words);
        expect(eq(count_decoration_instructions(
                      writable_words, spv::Decoration::NonWritable, true),
                  1u))
            << "the read-only member keeps its own decoration:\n"
            << disassemble(writable_words);
    };

    // --- W0.1: tail eliminate-dead-functions (B11) ------------------------
    "spirv_w0_eliminate_dead_functions_removes_dead_branch_callee"_test = [] {
        ScopedDefaultOptimizerEnvironment defaults;
        auto words = assemble_test_module(dead_branch_callee_module);
        expect(eq(count_instructions(words, spv::Op::OpFunction), 2u));
        expect(eq(count_instructions(words, spv::Op::OpFunctionCall), 1u));
        auto report = lc::spirv::optimize_spirv(
            words, {.level = 2, .preset = "compute"});
        expect_optimizer_report_ok(report);
        expect(report.changed);
        expect(validates(words))
            << "the surviving entry point must stay Vulkan 1.2 valid:\n"
            << report.diagnostics;
        expect(eq(count_instructions(words, spv::Op::OpFunction), 1u))
            << "the callee whose only call site sat in a dead branch must be "
               "removed:\n"
            << disassemble(words);
        expect(eq(count_instructions(words, spv::Op::OpFunctionCall), 0u))
            << disassemble(words);
        expect(disassemble(words).find("\"main\"") != std::string::npos)
            << "the entry point must survive";
    };

    // --- W0.2: strip-dead-prototypes (A16) at preset level ----------------
    "spirv_w0_strip_dead_prototypes_removes_unused_decl_in_preset"_test = [] {
        ScopedDefaultOptimizerEnvironment defaults;
        // (a) Both native presets register the pass immediately after the
        // tail dead-function pass, at the documented position. The neighbour
        // assertion is by index, not by name lookup, so a reordering fails.
        auto check_registration = [](int level, luisa::string_view preset,
                                     luisa::string_view anchor_after) {
            auto words = assemble_test_module();
            auto report = lc::spirv::optimize_spirv(
                words, {.level = level, .preset = luisa::string{preset}});
            expect_optimizer_report_ok(report);
            auto position = report.registered_passes.size();
            for (auto index = 0u; index < report.registered_passes.size();
                 ++index) {
                if (report.registered_passes[index] ==
                    "strip-dead-prototypes") {
                    position = index;
                    break;
                }
            }
            expect(position < report.registered_passes.size())
                << preset.data() << " must register strip-dead-prototypes";
            expect(position > 0u &&
                   position < report.registered_passes.size() &&
                   report.registered_passes[position - 1u] ==
                       "eliminate-dead-functions")
                << "strip-dead-prototypes must directly follow "
                   "eliminate-dead-functions in "
                << preset.data();
            expect(position + 1u < report.registered_passes.size() &&
                   report.registered_passes[position + 1u] == anchor_after)
                << "strip-dead-prototypes must be followed by "
                << anchor_after.data() << " in " << preset.data();
            expect(validates(words));
        };
        check_registration(2, "compute", "eliminate-dead-members");
        check_registration(3, "full", "unify-const");

        // (b) The behavioural half of the contract cannot be observed through
        // optimize_spirv: a function declaration requires
        // `LinkageAttributes ... Import`, which requires `OpCapability Linkage`,
        // and that capability is outside the Vulkan 1.2 allowlist
        // (src/ext/SPIRV-Tools/source/val/validate_capability.cpp). The
        // declaration is therefore stripped by the pass, the module still
        // declares Linkage, and the transactional boundary must reject the
        // candidate and keep the caller's bytes. The removal itself is proved
        // in test_spirv_opt_passes.cpp under SPV_ENV_UNIVERSAL_1_3.
        auto declaration_words =
            assemble_unvalidated_module(linkage_declaration_module);
        auto validation = lc::spirv::validate_spirv(declaration_words.data(),
                                                   declaration_words.size());
        expect(!validation.valid);
        expect(validation.diagnostics.find("Linkage") != luisa::string::npos)
            << "the Vulkan 1.2 gate must reject OpCapability Linkage:\n"
            << validation.diagnostics.c_str();
        for (auto level : {2, 3}) {
            auto words = declaration_words;
            auto original = words;
            auto report = lc::spirv::optimize_spirv(words, {.level = level});
            expect(report.attempted);
            expect(!report.succeeded)
                << "a declaration-bearing module is not Vulkan 1.2 valid, so "
                   "the candidate must be rejected";
            expect(!report.changed);
            expect(words == original)
                << "a rejected candidate must leave the caller's module "
                   "byte-exact";
            expect(eq(report.output_word_count, report.input_word_count));
            expect(!report.diagnostics.empty())
                << "the rejection must retain actionable diagnostics";
            auto registered = false;
            for (const auto &pass : report.registered_passes) {
                registered |= pass == "strip-dead-prototypes";
            }
            expect(registered)
                << "the pass must still be part of the rejected pipeline";
        }
    };

    // --- W0.3: `full` gates loop-unroll on explicit control ---------------
    "spirv_w0_full_preset_gates_loop_unroll_on_explicit_control"_test = [] {
        ScopedDefaultOptimizerEnvironment defaults;
        // A `LoopControl None` loop must not register the unroller: native
        // loop expansion requires an explicit kernel request.
        auto ordinary = assemble_test_module(
            make_accumulator_loop_module("None"));
        auto ordinary_report = lc::spirv::optimize_spirv(
            ordinary, {.level = 3, .preset = "full"});
        expect_optimizer_report_ok(ordinary_report);
        expect(!ordinary_report.loop_unroll_registered)
            << "`full` must not analyze loops the kernel did not mark Unroll";
        expect(eq(count_instructions(ordinary, spv::Op::OpLoopMerge), 1u))
            << "`full` must keep a LoopControl None loop compact:\n"
            << disassemble(ordinary);
        expect(validates(ordinary));

        // Explicit `Unroll` control still unrolls, so the gate did not disable
        // the pass for kernels that ask for it.
        auto requested = assemble_test_module(
            make_accumulator_loop_module("Unroll"));
        auto requested_report = lc::spirv::optimize_spirv(
            requested, {.level = 3, .preset = "full"});
        expect_optimizer_report_ok(requested_report);
        expect(requested_report.loop_unroll_registered)
            << "explicit Unroll control must register loop-unroll in `full`";
        expect(eq(count_instructions(requested, spv::Op::OpLoopMerge), 0u))
            << "explicit Unroll control must unroll under `full`:\n"
            << disassemble(requested);
        auto stored = single_store_object_id(requested);
        expect(stored.has_value());
        auto stored_def =
            stored ? find_definition(requested, *stored) : std::nullopt;
        expect(stored_def.has_value() &&
               stored_def->opcode == spv::Op::OpConstant &&
               requested[stored_def->offset + 3u] == 6u)
            << "the unrolled accumulator must still fold to 0+1+2+3";
        expect(validates(requested));
    };

    // --- W0.3: full preset convergence (B12) ------------------------------
    "spirv_w0_full_preset_preserves_outlined_callable_for_convergence"_test = [] {
        ScopedDefaultOptimizerEnvironment defaults;
        auto words =
            assemble_test_module(outlined_callable_in_barrier_loop_module);
        expect(eq(count_instructions(words, spv::Op::OpFunction), 2u));
        auto report = lc::spirv::optimize_spirv(
            words, {.level = 3, .preset = "full"});
        expect_optimizer_report_ok(report);
        expect(report.effective_preset == "full");
        expect(!report.loop_unroll_registered)
            << "the fixture has no explicit Unroll control";
        expect(validates(words));
        expect(eq(count_instructions(words, spv::Op::OpFunction), 2u))
            << "`full` must not exhaustively inline the outlined callable:\n"
            << disassemble(words);
        expect(eq(count_instructions(words, spv::Op::OpFunctionCall), 1u))
            << "the call must stay outlined:\n"
            << disassemble(words);
        expect(eq(count_instructions(words, spv::Op::OpControlBarrier), 1u))
            << "the barrier must survive in the loop body:\n"
            << disassemble(words);
        expect(eq(count_instructions(words, spv::Op::OpGroupNonUniformIAdd), 1u))
            << disassemble(words);

        // The escape hatch must still work, which proves the retained callable
        // above is a consequence of the omitted pass and not of an inliner that
        // silently refuses to run.
        {
            ScopedEnvironmentVariable exhaustive{
                "LUISA_SPIRV_OPT_PASS_FLAGS",
                "--inline-entry-points-exhaustive"};
            auto inlined_words =
                assemble_test_module(outlined_callable_in_barrier_loop_module);
            auto inlined_report = lc::spirv::optimize_spirv(
                inlined_words, {.level = 3, .preset = "full"});
            expect_optimizer_report_ok(inlined_report);
            expect(validates(inlined_words));
            expect(eq(count_instructions(inlined_words,
                                         spv::Op::OpFunctionCall),
                      0u))
                << "the explicit opt-in must still inline the call:\n"
                << disassemble(inlined_words);
            // Inlining orphans the callee only near the end of the first
            // pipeline. A genuine fixed point must run a freshly registered
            // pipeline again so eliminate-dead-functions can remove that callee
            // in the same optimize_spirv() call.
            expect(inlined_report.converged);
            expect(inlined_report.iterations >= 2u)
                << "the inlining iteration must be followed by a cleanup iteration";
            expect(eq(count_instructions(inlined_words, spv::Op::OpFunction),
                      1u))
                << "the fixed point must remove the unreferenced callee:\n"
                << disassemble(inlined_words);
            expect(eq(count_instructions(inlined_words,
                                         spv::Op::OpControlBarrier),
                      1u))
                << "only the inlined barrier must remain:\n"
                << disassemble(inlined_words);
            auto second = lc::spirv::optimize_spirv(
                inlined_words, {.level = 3, .preset = "full"});
            expect_optimizer_report_ok(second);
            expect(!second.changed)
                << "the result must already be a fixed point of the same preset";
        }
    };

    // --- V6 (IMPLEMENTATION_PLAN §6.7): ambient failure dump --------------
    "spirv_optimizer_failure_dumps_into_the_ambient_directory"_test = [] {
        ScopedDefaultOptimizerEnvironment defaults;
        // This test owns no directory: when the harness pinned
        // LUISA_DUMP_SOURCE (V6 exports it), the artifact must land in that
        // ambient directory and stay there as evidence. Only a standalone run
        // (unset/falsey LUISA_DUMP_SOURCE) creates, and then removes, its own
        // temp directory so the working directory is never polluted.
        auto run_case = [](const std::filesystem::path &directory,
                           bool dump_expected) {
            auto directory_text = luisa::platform::path_to_narrow(directory);
            auto before = dump_file_names(directory);
            auto label = unique_dump_label();
            auto words = assemble_test_module();
            // Destroying the magic word makes the optimizer fail (the same
            // failure spirv_optimizer_failure_retains_input_byte_exactly uses).
            words[0] = 0u;
            auto original = words;
            auto report = lc::spirv::optimize_spirv(
                words, {.level = 1,
                        .preset = "lightweight",
                        .debug_name = label});
            expect(!report.succeeded);
            expect(words == original)
                << "the failed optimization must keep the input byte-exact";
            auto after = dump_file_names(directory);
            std::string artifact;
            for (const auto &name : after) {
                if (std::string{name.c_str()}.find(label.c_str()) !=
                    std::string::npos) {
                    artifact = name.c_str();
                }
            }
            if (!dump_expected) {
                expect(after == before)
                    << "a suppressed error dump must write nothing into '"
                    << directory_text << "'";
                expect(report.diagnostics.find("dumped to") ==
                       luisa::string::npos)
                    << "a suppressed error dump must not be named:\n"
                    << report.diagnostics;
                return;
            }
            expect(!artifact.empty())
                << "a failed optimization must write spv_error_* into '"
                << directory_text << "', found "
                << (after.empty() ? 0u : after.size()) << " file(s)";
            expect(artifact.starts_with("spv_error_")) << artifact.c_str();
            expect(artifact.find(".spvasm") != std::string::npos)
                << artifact.c_str();
            auto text = read_text_file(
                directory / luisa::platform::path_from_narrow(artifact));
            expect(text.starts_with("; === label=")) << text;
            expect(report.diagnostics.find(artifact.c_str()) !=
                   luisa::string::npos)
                << "the diagnostic must name the written artifact:\n"
                << report.diagnostics;
            // The binary form is written next to the disassembly.
            auto binary_name =
                artifact.substr(0u, artifact.size() - 7u) + ".spv";
            std::error_code error;
            expect(std::filesystem::exists(
                       directory / luisa::platform::path_from_narrow(binary_name),
                       error) &&
                   !error)
                << "the .spv form must be written next to the .spvasm";
        };

        auto ambient_source = dump_knob("LUISA_DUMP_SOURCE");
        auto ambient_error = dump_knob("LUISA_DUMP_ON_ERROR");
        auto source_enabled =
            !ambient_source.empty() && !dump_knob_is_false(ambient_source);
        auto dump_expected =
            source_enabled &&
            (ambient_error.empty() || !dump_knob_is_false(ambient_error));
        if (source_enabled) {
            // Ambient mode: never redirect, never clean up.
            auto directory = dump_knob_is_true(ambient_source)
                                 ? std::filesystem::current_path()
                                 : luisa::platform::path_from_narrow(
                                       ambient_source.c_str());
            std::error_code error;
            std::filesystem::create_directories(directory, error);
            run_case(directory, dump_expected);
        } else {
            auto directory = make_fresh_dump_directory();
            expect(!directory.empty())
                << "the test needs a writable temp directory";
            auto directory_text = luisa::platform::path_to_narrow(directory);
            ScopedEnvironmentVariable dump_source{
                "LUISA_DUMP_SOURCE", directory_text.c_str()};
            ScopedEnvironmentVariable dump_on_error{"LUISA_DUMP_ON_ERROR",
                                                    nullptr};
            run_case(directory, true);
            remove_dump_directory(directory);
        }
    };

    // --- W1 load-store-motion / gvn-hoist in the default presets -------------
    "spirv_compute_preset_hoists_diamond_load_and_sinks_diamond_store"_test = [] {
        ScopedDefaultOptimizerEnvironment defaults;
        auto input = assemble_test_module(diamond_load_store_module);
        // The fixture really is a diamond: 3 loads (flag + one per arm) and 2
        // stores (one per arm).
        expect(eq(count_instructions(input, spv::Op::OpLoad), 3u));
        expect(eq(count_instructions(input, spv::Op::OpStore), 2u));
        expect(eq(count_instructions(input, spv::Op::OpSelectionMerge), 1u));

        auto words = input;
        auto report = lc::spirv::optimize_spirv(
            words, {.level = 2, .preset = "compute", .enable_fast_math = false});
        expect_optimizer_report_ok(report);
        expect(report.effective_preset == "compute");
        expect(validates(words)) << disassemble(words);

        // The whole diamond collapses: `load-store-motion` hoists the slot load
        // and sinks the slot store, `gvn-hoist` hoists the arm arithmetic, and
        // `if-conversion` then folds the now-empty arms, after which the flag
        // load and the branch condition are dead and `adce` removes them.
        expect(eq(count_instructions(words, spv::Op::OpLoad), 1u))
            << "the diamond's two slot loads must collapse into one: "
            << disassemble(words);
        expect(eq(count_instructions(words, spv::Op::OpStore), 1u))
            << "the diamond's two slot stores must sink into a single store: "
            << disassemble(words);
        expect(eq(count_instructions(words, spv::Op::OpSelectionMerge), 0u))
            << "the diamond must be folded once both arms are empty: "
            << disassemble(words);
        expect(eq(count_instructions(words, spv::Op::OpFAdd), 1u))
            << "the shared arm arithmetic must be hoisted exactly once: "
            << disassemble(words);
        expect(eq(count_instructions(words, spv::Op::OpBranchConditional), 0u))
            << "the branch must be gone: " << disassemble(words);
    };

    "spirv_compute_preset_preserves_aliased_store_then_load_order"_test = [] {
        ScopedDefaultOptimizerEnvironment defaults;
        auto input = assemble_test_module(aliased_raw_diamond_module);
        expect(eq(count_instructions(input, spv::Op::OpLoad), 3u));
        expect(eq(count_instructions(input, spv::Op::OpStore), 3u));

        auto words = input;
        auto report = lc::spirv::optimize_spirv(
            words, {.level = 2, .preset = "compute", .enable_fast_math = false});
        expect_optimizer_report_ok(report);
        expect(validates(words)) << disassemble(words);

        // `Aliased` buffers may overlap, so the store-then-load pair inside each
        // arm is a read-after-write dependency: neither the loads nor the stores
        // may move across it.
        expect(eq(count_instructions(words, spv::Op::OpLoad), 3u))
            << "an aliased store-then-load pair must pin both loads in place: "
            << disassemble(words);
        expect(eq(count_instructions(words, spv::Op::OpStore), 3u))
            << "an aliased store-then-load pair must pin both stores in place: "
            << disassemble(words);

        // Program order is the observable property: every store that precedes a
        // load in the input must still precede it in the output.
        std::vector<spv::Op> memory_order;
        for (size_t offset = kSpirvHeaderWordCount; offset < words.size();) {
            auto word_count = static_cast<size_t>(words[offset] >> 16u);
            if (word_count == 0u || word_count > words.size() - offset) { break; }
            auto opcode = static_cast<spv::Op>(words[offset] & 0xffffu);
            if (opcode == spv::Op::OpLoad || opcode == spv::Op::OpStore) {
                memory_order.push_back(opcode);
            }
            offset += word_count;
        }
        expect(memory_order.size() >= 6u);
        // The flag load comes first, then a (store, load) pair per arm, then the
        // final output store.
        const std::vector<spv::Op> expected_order{
            spv::Op::OpLoad, spv::Op::OpStore, spv::Op::OpLoad,
            spv::Op::OpStore, spv::Op::OpLoad, spv::Op::OpStore};
        expect(memory_order == expected_order)
            << "the aliased RAW order must survive the compute preset: "
            << disassemble(words);
    };

    "spirv_compute_preset_preserves_no_contraction_when_hoisting"_test = [] {
        ScopedDefaultOptimizerEnvironment defaults;
        auto input = assemble_test_module(no_contraction_diamond_module);
        expect(eq(count_instructions(input, spv::Op::OpFMul), 2u));
        expect(eq(count_decoration_instructions(
                      input, spv::Decoration::NoContraction, false),
                  1u));

        auto words = input;
        auto report = lc::spirv::optimize_spirv(
            words, {.level = 2, .preset = "compute", .enable_fast_math = false});
        expect_optimizer_report_ok(report);
        expect(validates(words)) << disassemble(words);

        // Strict-math mode: exactly one `OpFMul` survives the hoist and it is
        // the one that carried `NoContraction`.
        expect(eq(count_instructions(words, spv::Op::OpFMul), 1u))
            << "the duplicated arm product must be merged into one: "
            << disassemble(words);
        auto target =
            first_decoration_target(words, spv::Decoration::NoContraction);
        expect(target.has_value())
            << "hoisting must not drop the `NoContraction` requirement: "
            << disassemble(words);
        if (target) {
            auto definition = find_definition(words, *target);
            expect(definition.has_value());
            if (definition) {
                expect(definition->opcode == spv::Op::OpFMul)
                    << "`NoContraction` must land on the surviving OpFMul: "
                    << disassemble(words);
            }
        }
    };

    // --- W2a: bit-tracking-dce (A13) and the A03 folds in `compute` ---------
    "spirv_compute_preset_runs_a03_and_bit_tracking_dce"_test = [] {
        ScopedDefaultOptimizerEnvironment defaults;
        auto input = assemble_test_module(wave2a_arith_module);
        expect(eq(count_instructions(input, spv::Op::OpBitwiseOr), 1u));
        expect(eq(count_instructions(input, spv::Op::OpShiftLeftLogical), 3u));
        expect(eq(count_instructions(input, spv::Op::OpULessThan), 1u));

        auto words = input;
        auto report = lc::spirv::optimize_spirv(
            words, {.level = 2, .preset = "compute", .enable_fast_math = false});
        expect_optimizer_report_ok(report);
        expect(report.effective_preset == "compute");
        expect(validates(words)) << disassemble(words);

        // A13: `(x & 0xFF) | (y << 8)` observed through `& 0xFF` can never see
        // the high bits, so the shift and the OR are both removed.
        expect(eq(count_instructions(words, spv::Op::OpBitwiseOr), 0u))
            << "bit-tracking-dce must remove the dead OR: " << disassemble(words);
        expect(eq(count_instructions(words, spv::Op::OpShiftLeftLogical), 1u))
            << "the dead `y << 8` must go and the `<< 3` / `<< 5` chain must "
               "merge into one shift: "
            << disassemble(words);
        // A03: the constant-left comparison is canonicalized, so no
        // `OpULessThan` may survive.
        expect(eq(count_instructions(words, spv::Op::OpULessThan), 0u))
            << "the constant-left comparison must be flipped: "
            << disassemble(words);
        expect(eq(count_instructions(words, spv::Op::OpUGreaterThan), 1u))
            << "the flipped relation must be `OpUGreaterThan`: "
            << disassemble(words);
    };

    // --- W2a: load-cse (B01) in `compute` ----------------------------------
    "spirv_compute_preset_runs_load_cse_and_preserves_aliased_store"_test = [] {
        ScopedDefaultOptimizerEnvironment defaults;
        auto input = assemble_test_module(wave2a_load_cse_module);
        expect(eq(count_instructions(input, spv::Op::OpLoad), 3u));
        expect(eq(count_instructions(input, spv::Op::OpStore), 3u));

        auto words = input;
        auto report = lc::spirv::optimize_spirv(
            words, {.level = 2, .preset = "compute", .enable_fast_math = false});
        expect_optimizer_report_ok(report);
        expect(validates(words)) << disassemble(words);

        // The two back-to-back loads collapse; the one behind the `Aliased`
        // store survives.
        expect(eq(count_instructions(words, spv::Op::OpLoad), 2u))
            << "load-cse must merge the two redundant loads and keep the "
               "aliased one: "
            << disassemble(words);
        expect(eq(count_instructions(words, spv::Op::OpStore), 3u))
            << "no store may be removed: " << disassemble(words);

        // Program order is the observable property: the surviving load must
        // still come *after* the store through the `Aliased` view.
        std::vector<spv::Op> memory_order;
        for (size_t offset = kSpirvHeaderWordCount; offset < words.size();) {
            auto word_count = static_cast<size_t>(words[offset] >> 16u);
            if (word_count == 0u || word_count > words.size() - offset) { break; }
            auto opcode = static_cast<spv::Op>(words[offset] & 0xffffu);
            if (opcode == spv::Op::OpLoad || opcode == spv::Op::OpStore) {
                memory_order.push_back(opcode);
            }
            offset += word_count;
        }
        const std::vector<spv::Op> expected_order{
            spv::Op::OpLoad, spv::Op::OpStore, spv::Op::OpStore, spv::Op::OpLoad,
            spv::Op::OpStore};
        expect(memory_order == expected_order)
            << "the load behind the aliased store must not be reused: "
            << disassemble(words);
    };

    // --- W2a: dead-store-elim (A08) in `compute`, and the three CLI flags ---
    "spirv_compute_preset_runs_dead_store_elim_and_registers_cli_flags"_test = [] {
        ScopedDefaultOptimizerEnvironment defaults;
        auto input = assemble_test_module(wave2a_dead_store_module);
        expect(eq(count_instructions(input, spv::Op::OpStore), 3u));
        expect(eq(count_instructions(input, spv::Op::OpLoad), 1u));

        auto words = input;
        auto report = lc::spirv::optimize_spirv(
            words, {.level = 2, .preset = "compute", .enable_fast_math = false});
        expect_optimizer_report_ok(report);
        expect(validates(words)) << disassemble(words);
        expect(eq(count_instructions(words, spv::Op::OpStore), 2u))
            << "the block-locally overwritten store must be removed: "
            << disassemble(words);
        expect(eq(count_instructions(words, spv::Op::OpLoad), 1u))
            << "the read of the slot must be preserved: " << disassemble(words);

        // The three Wave 2a passes must be reachable through the documented
        // `--pass` escape hatch; an unknown flag is a reported failure, so a
        // successful run proves all three names registered.
        ScopedEnvironmentVariable wave2a_flags{
            "LUISA_SPIRV_OPT_PASS_FLAGS",
            "--bit-tracking-dce,--load-cse,--dead-store-elim"};
        auto flagged_words = assemble_test_module(dead_arithmetic_module);
        auto flagged_report = lc::spirv::optimize_spirv(
            flagged_words, {.level = 1, .preset = "lightweight"});
        expect_optimizer_report_ok(flagged_report);
        auto has_wave2a_flags = false;
        for (const auto &pass : flagged_report.registered_passes) {
            has_wave2a_flags |=
                pass.find("--bit-tracking-dce") != luisa::string::npos &&
                pass.find("--load-cse") != luisa::string::npos &&
                pass.find("--dead-store-elim") != luisa::string::npos;
        }
        expect(has_wave2a_flags)
            << "LUISA_SPIRV_OPT_PASS_FLAGS must register `--bit-tracking-dce`, "
               "`--load-cse` and `--dead-store-elim`: "
            << flagged_report.diagnostics;
        expect(validates(flagged_words));
    };

    // ---- Wave 2b / B04: infer-alignment inside the shipped presets --------
    //
    // `infer-alignment` is the only pass that may write the `Aligned` literal of
    // a memory-access operand. The fixture is the shipping shape (Logical
    // addressing, one `StorageBuffer` block holding a runtime array of 32-byte
    // particles), where every resolved address is provably 16-byte aligned, so
    // `Aligned 16` is the exact answer and `Aligned 4` would be an under-claim.
    "spirv_infer_alignment_emits_exact_literals_in_presets"_test = [] {
        ScopedDefaultOptimizerEnvironment defaults;
        constexpr std::string_view aligned_particle_module = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %buf
OpExecutionMode %main LocalSize 1 1 1
OpDecorate %runtime_array ArrayStride 32
OpMemberDecorate %particle 0 Offset 0
OpMemberDecorate %particle 1 Offset 16
OpMemberDecorate %block 0 Offset 0
OpDecorate %block Block
OpDecorate %buf DescriptorSet 0
OpDecorate %buf Binding 0
%void = OpTypeVoid
%fn = OpTypeFunction %void
%float = OpTypeFloat 32
%uint = OpTypeInt 32 0
%v4float = OpTypeVector %float 4
%uint_0 = OpConstant %uint 0
%uint_1 = OpConstant %uint 1
%particle = OpTypeStruct %v4float %v4float
%runtime_array = OpTypeRuntimeArray %particle
%block = OpTypeStruct %runtime_array
%ptr_block = OpTypePointer StorageBuffer %block
%ptr_v4float = OpTypePointer StorageBuffer %v4float
%buf = OpVariable %ptr_block StorageBuffer
%main = OpFunction %void None %fn
%entry = OpLabel
%src = OpAccessChain %ptr_v4float %buf %uint_0 %uint_0 %uint_0
%dst = OpAccessChain %ptr_v4float %buf %uint_0 %uint_1 %uint_0
%value = OpLoad %v4float %src
OpStore %dst %value
OpReturn
OpFunctionEnd
)";
        // Both access chains resolve to a 16-byte-aligned particle field, so every
        // surviving load/store of the final binary must carry `Aligned 16`.
        auto expect_aligned_16_accesses = [](const std::vector<uint32_t> &words) {
            auto ir = disassemble(words);
            std::istringstream stream{ir};
            auto load_count = size_t{0u};
            auto store_count = size_t{0u};
            for (std::string line; std::getline(stream, line);) {
                if (line.find("OpLoad ") != std::string::npos) {
                    expect(line.find("Aligned 16") != std::string::npos)
                        << "a proven 16-byte-aligned load must carry `Aligned "
                           "16`, found: "
                        << line;
                    ++load_count;
                }
                if (line.find("OpStore ") != std::string::npos) {
                    expect(line.find("Aligned 16") != std::string::npos)
                        << "a proven 16-byte-aligned store must carry `Aligned "
                           "16`, found: "
                        << line;
                    ++store_count;
                }
            }
            expect(load_count >= 1u) << "the fixture load must survive: " << ir;
            expect(store_count >= 1u) << "the fixture store must survive: " << ir;
            // Never emit an `Alignment` decoration: it is only legal on a
            // physical-storage-buffer pointer, so decorating a Logical
            // `StorageBuffer` variable would invalidate the module.
            expect(count_decoration_instructions(
                       words, spv::Decoration::Alignment, false) == 0u)
                << "infer-alignment must never add an Alignment decoration: "
                << ir;
        };
        struct PresetCase {
            const char *name;
            int level;
        };
        for (auto preset_case : {PresetCase{"compute", 2}, PresetCase{"full", 3}}) {
            auto words = assemble_test_module(aligned_particle_module);
            auto report = lc::spirv::optimize_spirv(
                words, {.level = preset_case.level,
                        .preset = preset_case.name});
            expect_optimizer_report_ok(report);
            expect(report.effective_preset == preset_case.name);
            expect(std::count(report.registered_passes.begin(),
                              report.registered_passes.end(),
                              luisa::string{"infer-alignment"}) == 1)
                << preset_case.name
                << " must register infer-alignment exactly once";
            expect(validates(words))
                << "the " << preset_case.name
                << " preset output must validate under Vulkan 1.2";
            expect_aligned_16_accesses(words);
        }
        // The `--pass` escape hatch must reach the same pass; an unknown flag is
        // a reported failure, so a successful run proves `--infer-alignment`
        // resolves to InferAlignmentPass (and not to freeze-spec-const through
        // the duplicated CLI branch this wave fixed).
        {
            ScopedEnvironmentVariable infer_alignment_flag{
                "LUISA_SPIRV_OPT_PASS_FLAGS", "--infer-alignment"};
            auto words = assemble_test_module(aligned_particle_module);
            auto report = lc::spirv::optimize_spirv(
                words, {.level = 1, .preset = "lightweight"});
            expect_optimizer_report_ok(report);
            auto registered = false;
            for (const auto &pass : report.registered_passes) {
                registered |= pass.find("--infer-alignment") != luisa::string::npos;
            }
            expect(registered)
                << "LUISA_SPIRV_OPT_PASS_FLAGS=--infer-alignment must register "
                   "the pass: "
                << report.diagnostics;
          expect(validates(words));
          expect_aligned_16_accesses(words);
      }
  };

  "spirv_find_msb_and_lsb_fold_to_exact_reference_values"_test = [] {
      ScopedDefaultOptimizerEnvironment defaults;
      struct ScalarCase {
          uint32_t input;
          uint32_t msb;
          uint32_t lsb;
      };
      constexpr ScalarCase scalar_cases[] = {
          {0u, 0xffffffffu, 0xffffffffu},
          {1u, 0u, 0u},
          {16u, 4u, 4u},
          {0x80000000u, 31u, 31u},
          {0xffffffffu, 31u, 0u},
      };
      for (auto const &test_case : scalar_cases) {
          for (auto level : {2, 3}) {
              auto check = [&](const char *op, uint32_t expected) {
                  auto declarations =
 std::string{"%arg = OpConstant %uint "} +
                      std::to_string(test_case.input);
                  auto body = std::string{"%result = OpExtInst %uint %glsl "} +
                              op + " %arg\nOpStore %dst_ptr %result";
                  auto words = assemble_test_module(
                      uint_storage_module(body, {}, declarations));
                  auto report = lc::spirv::optimize_spirv(
                      words, {.level = level,
                              .preset = level == 2 ? "compute" : "full"});
                  expect_optimizer_report_ok(report);
                  auto stored = stored_uint32_constant(words);
                  expect(stored.has_value())
                      << op << " must fold to a live constant";
                  if (stored) {
                      expect(eq(*stored, expected))
                          << op << " folded input " << test_case.input
                          << " to " << *stored << ", expected " << expected;
                  }
                  expect(validates(words));
              };
              check("FindUMsb", test_case.msb);
              check("FindILsb", test_case.lsb);
          }
      }
      constexpr std::string_view vector_prefix = R"(
OpCapability Shader
%glsl = OpExtInstImport "GLSL.std.450"
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %out
OpExecutionMode %main LocalSize 1 1 1
OpDecorate %block Block
OpMemberDecorate %block 0 Offset 0
OpDecorate %out DescriptorSet 0
OpDecorate %out Binding 0
%void = OpTypeVoid
%fn = OpTypeFunction %void
%uint = OpTypeInt 32 0
%v4 = OpTypeVector %uint 4
%block = OpTypeStruct %v4
%block_ptr = OpTypePointer StorageBuffer %block
%v4_ptr = OpTypePointer StorageBuffer %v4
%out = OpVariable %block_ptr StorageBuffer
%zero = OpConstant %uint 0
%c0 = OpConstant %uint 0
%c1 = OpConstant %uint 1
%chigh = OpConstant %uint 2147483648
%call = OpConstant %uint 4294967295
%arg = OpConstantComposite %v4 %c0 %c1 %chigh %call
%main = OpFunction %void None %fn
%entry = OpLabel
%dst = OpAccessChain %v4_ptr %out %zero
%result = OpExtInst %v4 %glsl $op %arg
OpStore %dst %result
OpReturn
OpFunctionEnd
)";
      for (auto level : {2, 3}) {
          auto check_vector = [&](const char *op,
                                  std::array<uint32_t, 4u> expected) {
              auto module = replace_placeholder(
                  std::string{vector_prefix}, "$op", op);
              auto words = assemble_test_module(module);
              auto report = lc::spirv::optimize_spirv(
                  words, {.level = level,
                          .preset = level == 2 ? "compute" : "full"});
              expect_optimizer_report_ok(report);
              auto stored = single_store_object_id(words);
              expect(stored.has_value());
              if (stored) {
                  std::vector<uint32_t> constituents;
                  collect_uint_constant_words(words, *stored, constituents);
                  expect(eq(constituents.size(), 4u))
                      << op << " vector result must be a constant composite";
                  if (constituents.size() == 4u) {
                      for (size_t lane = 0u; lane < 4u; ++lane) {
                          expect(eq(constituents[lane], expected[lane]))
                              << op << " lane " << lane << " folded to "
                              << constituents[lane] << ", expected "
                              << expected[lane];
                      }
                  }
              }
              expect(validates(words));
          };
          check_vector("FindUMsb", {0xffffffffu, 0u, 31u, 31u});
          check_vector("FindILsb", {0xffffffffu, 0u, 31u, 0u});
      }
  };

  "spirv_ldexp_folding_preserves_exact_float_bits_and_boundaries"_test = [] {
      ScopedDefaultOptimizerEnvironment defaults;
      struct LdexpCase {
          const char *label;
          uint32_t x_bits;
          bool unsigned_exponent;
          int64_t exponent;
          bool should_fold;
          uint32_t expected_bits;
      };
      constexpr LdexpCase cases[] = {
          {"min normal exponent", 0x3f800000u, false, -126, true, 0x00800000u},
          {"below min exponent", 0x3f800000u, false, -127, false, 0u},
          {"finite 2^127", 0x3f000000u, false, 128, true, 0x7f000000u},
          {"overflow exponent 128", 0x3f800000u, false, 128, false, 0u},
          {"above max exponent", 0x3f800000u, false, 129, false, 0u},
          {"unsigned exponent 4", 0x3f800000u, true, 4, true, 0x41800000u},
          {"unsigned exponent high bit", 0x3f800000u, true, 0x80000000ll, false, 0u},
          {"unsigned max exponent", 0x3f800000u, true, 0x7fffffffll, false, 0u},
          {"signed INT32_MIN exponent", 0x3f800000u, false, -2147483648ll, false, 0u},
          {"positive zero", 0x00000000u, false, 4, true, 0x00000000u},
          {"negative zero", 0x80000000u, false, 4, true, 0x80000000u},
          {"nan payload", 0x7fc12345u, false, 4, true, 0x7fc12345u},
          {"negative nan payload", 0xffc01234u, false, -3, true, 0xffc01234u},
          {"positive infinity", 0x7f800000u, false, 128, true, 0x7f800000u},
          {"negative infinity", 0xff800000u, false, 128, true, 0xff800000u},
          {"smallest subnormal shift", 0x00000001u, false, 1, true, 0x00000002u},
      };
      for (auto const &test_case : cases) {
          for (auto level : {2, 3}) {
 std::string declarations = "";
              declarations += "%x = OpConstant %float ";
              declarations += hex_float_literal(test_case.x_bits);
              declarations += "\n";
              if (test_case.unsigned_exponent) {
                  declarations += "%e = OpConstant %uint ";
                  declarations += std::to_string(
                      static_cast<uint32_t>(test_case.exponent));
              } else {
                                   declarations += "%e = OpConstant %int ";
                  declarations += std::to_string(test_case.exponent);
              }
              declarations += "\n";
              auto body =
                  std::string{"%r = OpExtInst %float %glsl Ldexp %x %e\n"
                              "OpStore %dst_ptr %r"};
              auto words = assemble_test_module(
                  float_storage_module(body, {}, declarations));
              auto report = lc::spirv::optimize_spirv(
                  words, {.level = level,
                          .preset = level == 2 ? "compute" : "full"});
              expect_optimizer_report_ok(report);
              expect(validates(words))
                  << test_case.label << " output must validate";
              auto stored = stored_uint32_constant(words);
              if (test_case.should_fold) {
                  expect(stored.has_value())
                      << test_case.label << " must fold to a constant";
                  if (stored) {
                      expect(eq(*stored, test_case.expected_bits))
                          << test_case.label << " folded to 0x" << std::hex
                          << *stored << ", expected 0x"
                          << test_case.expected_bits << std::dec;
                  }
              } else {
                  expect(!stored.has_value())
                      << test_case.label
                      << " must remain unfolded but was folded to 0x"
                      << std::hex << (stored ? *stored : 0u) << std::dec;
                  expect(disassemble(words).find("Ldexp") !=
                         std::string::npos)
                      << test_case.label
                      << " must retain the Ldexp instruction";
              }
          }
      }
      // A module declaring the float-control denormal capability suppresses
      // floating-point folding entirely (IsFloatingPointFoldingAllowed()).
      {
          auto declarations = std::string{
              "%x = OpConstant %float "} +
              hex_float_literal(0x7fc12345u) +
              "\n%int_4 = OpConstant %int 4";
          auto body = std::string{
              "%r = OpExtInst %float %glsl Ldexp %x %int_4\n"
              "OpStore %dst_ptr %r"};
          auto module = float_storage_module(body, {}, declarations);
          module = replace_placeholder(
              std::move(module), "OpCapability Shader\n",
              "OpCapability Shader\nOpCapability DenormPreserve\n");
          module = replace_placeholder(
              std::move(module),
              "OpExecutionMode %main LocalSize 1 1 1\n",
              "OpExecutionMode %main LocalSize 1 1 1\n"
              "OpExecutionMode %main DenormPreserve 32\n");
          auto words = assemble_test_module(module);
          auto report = lc::spirv::optimize_spirv(
              words, {.level = 2, .preset = "compute"});
          expect_optimizer_report_ok(report);
          expect(!stored_uint32_constant(words).has_value())
              << "DenormPreserve must disable floating-point folding";
          expect(disassemble(words).find("Ldexp") != std::string::npos);
          expect(validates(words));
      }
    };

    "spirv_narrow_and_64bit_integer_conversions_fold_from_type_width"_test = [] {
        ScopedDefaultOptimizerEnvironment defaults;
        constexpr std::string_view conversion_template = R"(
OpCapability Shader
  OpCapability Int8
  OpCapability Int16
  OpCapability Int64
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %out
OpExecutionMode %main LocalSize 1 1 1
OpDecorate %block Block
OpMemberDecorate %block 0 Offset 0
OpDecorate %out DescriptorSet 0
OpDecorate %out Binding 0
%void = OpTypeVoid
%fn = OpTypeFunction %void
%uint = OpTypeInt 32 0
%int = OpTypeInt 32 1
%u64 = OpTypeInt 64 0
%s64 = OpTypeInt 64 1
%u8 = OpTypeInt 8 0
%s8 = OpTypeInt 8 1
%u16 = OpTypeInt 16 0
%s16 = OpTypeInt 16 1
%block = OpTypeStruct $result_type
%block_ptr = OpTypePointer StorageBuffer %block
%result_ptr = OpTypePointer StorageBuffer $result_type
%out = OpVariable %block_ptr StorageBuffer
%zero = OpConstant %uint 0
$extra_constants
%main = OpFunction %void None %fn
%entry = OpLabel
%dst = OpAccessChain %result_ptr %out %zero
  $expression
  OpStore %dst %result
OpReturn
OpFunctionEnd
)";
        struct ConversionCase {
            const char *label;
            const char *result_type;
            const char *extra_constants;
            const char *expression;
            bool is_64bit;
            uint64_t expected;
        };
constexpr ConversionCase cases[] = {
 {"u8 zero extension", "%uint",
  "%v = OpConstant %u8 255",
  "%result = OpUConvert %uint %v", false, 255u},
 {"s8 unsigned interpretation", "%uint",
  "%v = OpConstant %s8 -1",
  "%result = OpUConvert %uint %v", false, 255u},
 {"s8 sign extension", "%int",
  "%v = OpConstant %s8 -128",
  "%result = OpSConvert %int %v", false, 0xffffff80u},
 {"u16 zero extension", "%uint",
  "%v = OpConstant %u16 65535",
  "%result = OpUConvert %uint %v", false, 0x0000ffffu},
 {"s16 sign extension", "%int",
  "%v = OpConstant %s16 -32768",
  "%result = OpSConvert %int %v", false, 0xffff8000u},
 {"s16 unsigned interpretation", "%uint",
  "%v = OpConstant %s16 -1",
  "%result = OpUConvert %uint %v", false, 0x0000ffffu},
 {"s16 to u64 zero extends width", "%u64",
  "%v = OpConstant %s16 -1",
  "%result = OpUConvert %u64 %v", true, 0x000000000000ffffull},
 {"s16 to s64 sign extends width", "%s64",
  "%v = OpConstant %s16 -32768",
  "%result = OpSConvert %s64 %v", true, 0xffffffffffff8000ull},
 {"u16 to s64 sign extends width", "%s64",
  "%v = OpConstant %u16 65535",
  "%result = OpSConvert %s64 %v", true, 0xffffffffffffffffull},
 {"s8 to u64 zero extends width", "%u64",
  "%v = OpConstant %s8 -1",
  "%result = OpUConvert %u64 %v", true, 0x00000000000000ffull},
 };
        auto replace_all = [](std::string text,
                              luisa::string_view placeholder,
                              luisa::string_view replacement) {
            auto offset = size_t{0u};
            while ((offset = text.find(placeholder.data(), offset,
                                       placeholder.size())) != std::string::npos) {
                text.replace(offset, placeholder.size(), replacement.data(),
                             replacement.size());
                offset += replacement.size();
            }
            return text;
        };
        for (auto const &test_case : cases) {
            auto module = replace_all(
                std::string{conversion_template}, "$result_type",
                test_case.result_type);
            module = replace_placeholder(
                std::move(module), "$extra_constants",
                test_case.extra_constants);
            module = replace_placeholder(
                std::move(module), "$expression", test_case.expression);
            for (auto level : {2, 3}) {
                auto words = assemble_test_module(module);
                auto report = lc::spirv::optimize_spirv(
                    words, {.level = level,
                            .preset = level == 2 ? "compute" : "full"});
                expect_optimizer_report_ok(report);
                expect(validates(words));
                if (test_case.is_64bit) {
                    auto stored = stored_uint64_constant(words);
                    expect(stored.has_value())
                        << test_case.label << " must fold to a 64-bit constant";
                    if (stored) {
                        expect(eq(*stored, test_case.expected))
                            << test_case.label << " folded to 0x" << std::hex
                            << *stored << ", expected 0x" << test_case.expected
                            << std::dec;
                    }
                } else {
                    auto stored = stored_uint32_constant(words);
                    expect(stored.has_value())
                        << test_case.label << " must fold to a 32-bit constant";
                    if (stored) {
                        expect(eq(static_cast<uint64_t>(*stored),
                                  test_case.expected))
                            << test_case.label << " folded to 0x" << std::hex
                            << *stored << ", expected 0x" << test_case.expected
                            << std::dec;
                    }
                }
            }
        }
    };

    "spirv_composite_extract_invalid_index_is_rejected_and_safe"_test = [] {
        ScopedDefaultOptimizerEnvironment defaults;
        auto declarations = std::string{
            "%fone = OpConstant %float 1\n"
            "%vec = OpConstantComposite %v2float %fone %fone"};
        auto body = std::string{
            "%r = OpCompositeExtract %float %vec 4294967295\n"
            "OpStore %dst_ptr %r"};
 auto words = std::vector<uint32_t>{};
 {
 spvtools::SpirvTools tools{SPV_ENV_VULKAN_1_2};
 std::string diagnostics;
 tools.SetMessageConsumer(
              [&diagnostics](spv_message_level_t, const char *,
                             const spv_position_t &, const char *message) {
                  if (message != nullptr) {
                      if (!diagnostics.empty()) { diagnostics.push_back('\n'); }
                      diagnostics.append(message);
                  }
              });
 expect(tools.Assemble(float_storage_module(body, {}, declarations),
 &words))
 << "failed to assemble invalid composite extract fixture: "
 << diagnostics;
 }
        auto validation = lc::spirv::validate_spirv(words.data(), words.size());
        expect(!validation.valid)
            << "an out-of-range (negative wrapped) composite extract index may "
               "not validate";
        expect(validation.diagnostics.find("index") !=
               luisa::string::npos ||
               validation.diagnostics.find("Index") != luisa::string::npos)
            << validation.diagnostics.c_str();
        // Optimizing an already-invalid module must fail transactionally
        // rather than crash inside ScalarReplacementPass.
        auto original = words;
        auto report = lc::spirv::optimize_spirv(
            words, {.level = 2, .preset = "compute"});
        expect(!report.succeeded || !report.output_validated ||
               !validates(words));
        if (!report.succeeded) {
            expect(words == original)
                << "a failed optimization must retain the input byte exactly";
        }
    };

    "spirv_bitwise_vector_folding_handles_null_components"_test = [] {
        ScopedDefaultOptimizerEnvironment defaults;
        constexpr std::string_view module_template = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %out
OpExecutionMode %main LocalSize 1 1 1
OpDecorate %block Block
OpMemberDecorate %block 0 Offset 0
OpDecorate %out DescriptorSet 0
OpDecorate %out Binding 0
%void = OpTypeVoid
%fn = OpTypeFunction %void
%uint = OpTypeInt 32 0
%v2 = OpTypeVector %uint 2
%block = OpTypeStruct %v2
%block_ptr = OpTypePointer StorageBuffer %block
%v2_ptr = OpTypePointer StorageBuffer %v2
%out = OpVariable %block_ptr StorageBuffer
%zero = OpConstant %uint 0
%one = OpConstant %uint 1
%null = OpConstantNull %uint
%c11 = OpConstant %uint 11
%c7 = OpConstant %uint 7
%v_null_component = OpConstantComposite %v2 %one %null
%v_other = OpConstantComposite %v2 %c11 %c7
%main = OpFunction %void None %fn
%entry = OpLabel
%dst = OpAccessChain %v2_ptr %out %zero
%result = $operation
OpStore %dst %result
OpReturn
OpFunctionEnd
)";
        struct VectorFoldCase {
            const char *operation;
            uint32_t expected_lane0;
        };
        constexpr VectorFoldCase vector_cases[] = {
            {"OpBitwiseOr %v2 %v_null_component %v_other", 11u},
            {"OpBitwiseXor %v2 %v_other %v_null_component", 10u}};
        for (auto const &test_case : vector_cases) {
            auto module = replace_placeholder(
                std::string{module_template}, "$operation", test_case.operation);
            for (auto level : {2, 3}) {
                auto words = assemble_test_module(module);
                auto report = lc::spirv::optimize_spirv(
                    words, {.level = level,
                            .preset = level == 2 ? "compute" : "full"});
                expect_optimizer_report_ok(report);
                expect(validates(words));
                auto stored = single_store_object_id(words);
                expect(stored.has_value());
                if (stored) {
                    std::vector<uint32_t> words_out;
                    collect_uint_constant_words(words, *stored, words_out);
                    expect(eq(words_out.size(), 2u))
                        << "vector null-component folding must yield a "
                           "constant composite:"
                        << disassemble(words);
                    if (words_out.size() == 2u) {
                        expect(eq(words_out[0], test_case.expected_lane0))
                            << test_case.operation;
                        expect(eq(words_out[1], 7u)) << test_case.operation;
                    }
                }
            }
        }
    };

    "spirv_half_fdiv_with_negate_is_not_rewritten"_test = [] {
        ScopedDefaultOptimizerEnvironment defaults;
        constexpr std::string_view half_module = R"(
OpCapability Shader
OpCapability Float16
OpCapability StorageBuffer16BitAccess
OpExtension "SPV_KHR_16bit_storage"
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %out
OpExecutionMode %main LocalSize 1 1 1
OpDecorate %block Block
OpMemberDecorate %block 0 Offset 0
OpMemberDecorate %block 1 Offset 2
OpDecorate %out DescriptorSet 0
OpDecorate %out Binding 0
%void = OpTypeVoid
%fn = OpTypeFunction %void
%uint = OpTypeInt 32 0
%half = OpTypeFloat 16
%block = OpTypeStruct %half %half
%block_ptr = OpTypePointer StorageBuffer %block
%half_ptr = OpTypePointer StorageBuffer %half
%out = OpVariable %block_ptr StorageBuffer
%zero = OpConstant %uint 0
%one = OpConstant %uint 1
%two = OpConstant %half 0x1p+1
%main = OpFunction %void None %fn
%entry = OpLabel
%src = OpAccessChain %half_ptr %out %zero
%dst = OpAccessChain %half_ptr %out %one
%x = OpLoad %half %src
%neg = OpFNegate %half %x
%div = OpFDiv %half %two %neg
OpStore %dst %div
OpReturn
OpFunctionEnd
)";
        for (auto level : {2, 3}) {
            auto words = assemble_test_module(half_module);
            auto report = lc::spirv::optimize_spirv(
                words, {.level = level,
                        .preset = level == 2 ? "compute" : "full"});
            expect_optimizer_report_ok(report);
            expect(validates(words));
            auto text = disassemble(words);
            expect(text.find("OpFNegate %half") != std::string::npos)
                << "16-bit OpFDiv must not be rewritten through its negate:\n"
                << text;
            expect(text.find("OpFDiv %half") != std::string::npos) << text;
        }
    };

    "spirv_local_size_dimension_boundaries_validate_individually"_test = [] {
        auto assemble_local_size = [](const char *x, const char *y,
                                      const char *z) {
            auto assembly = std::string{
                "OpCapability Shader\n"
                "OpMemoryModel Logical GLSL450\n"
                "OpEntryPoint GLCompute %main \"main\"\n"
                "OpExecutionMode %main LocalSize "} +
                x + " " + y + " " + z +
                "\n%void = OpTypeVoid\n"
                "%fn = OpTypeFunction %void\n"
                "%main = OpFunction %void None %fn\n"
                "%entry = OpLabel\n"
                "OpReturn\n"
                "OpFunctionEnd\n";
            spvtools::SpirvTools tools{SPV_ENV_VULKAN_1_2};
            std::vector<uint32_t> words;
            expect(tools.Assemble(assembly, &words))
                << "failed to assemble LocalSize fixture: " << assembly;
            return words;
        };
        for (auto zero_case : {std::array{"0", "1", "1"},
                               std::array{"1", "0", "1"},
                               std::array{"1", "1", "0"}}) {
            auto words = assemble_local_size(
                zero_case[0], zero_case[1], zero_case[2]);
            auto validation = lc::spirv::validate_spirv(words.data(), words.size());
            expect(!validation.valid)
                << "LocalSize with a zero dimension must be rejected: "
                << zero_case[0] << " " << zero_case[1] << " " << zero_case[2]
                << "\n" << validation.diagnostics.c_str();
        }
        // 65536 * 65536 wraps to zero in 32 bits, but every dimension is
        // non-zero, so the validator must accept it (5a794526).
        {
            auto words = assemble_local_size("65536", "65536", "1");
            auto validation = lc::spirv::validate_spirv(words.data(), words.size());
            expect(validation.valid)
                << "non-zero LocalSize dimensions must validate even when the "
                   "32-bit product wraps: "
                << validation.diagnostics.c_str();
        }
    };

    "spirv_loop_unroll_with_continue_after_merge_stays_valid"_test = [] {
        ScopedDefaultOptimizerEnvironment defaults;
        ScopedEnvironmentVariable loop_hints{"LUISA_SPIRV_LOOP_HINTS", "1"};
        auto module = replace_placeholder(
            std::string{uint_storage_module_prefix}, "$extra_decorations", "");
        module = replace_placeholder(
            std::move(module), "$extra_declarations", "");
        module += R"(
  OpBranch %header
  %header = OpLabel
  %i = OpPhi %uint %zero %entry %next %continue
  %cond = OpULessThan %bool %i %four
  OpLoopMerge %merge %continue Unroll
  OpBranchConditional %cond %continue %merge
  %merge = OpLabel
  OpStore %dst_ptr %i
  OpReturn
  %continue = OpLabel
  %next = OpIAdd %uint %i %one
  OpStore %dst_ptr %next
  OpBranch %header
  OpFunctionEnd
)";
        for (auto level : {2, 3}) {
            auto words = assemble_test_module(module);
            auto report = lc::spirv::optimize_spirv(
                words, {.level = level,
                        .preset = level == 2 ? "compute" : "full"});
            expect_optimizer_report_ok(report);
            expect(report.loop_unroll_registered)
                << "explicit Unroll must register loop-unroll";
            expect(count_instructions(words, spv::Op::OpLoopMerge) == 0u)
                << "the continue-after-merge loop must fully unroll: "
                << disassemble(words);
            expect(validates(words))
                << "unrolling a continue-after-merge loop must validate: "
                << disassemble(words);
        }
    };

    "spirv_loop_unroll_with_selection_header_condition_stays_valid"_test = [] {
        ScopedDefaultOptimizerEnvironment defaults;
        ScopedEnvironmentVariable loop_hints{"LUISA_SPIRV_LOOP_HINTS", "1"};
        auto module = replace_placeholder(
            std::string{uint_storage_module_prefix}, "$extra_decorations", "");
        module = replace_placeholder(
            std::move(module), "$extra_declarations", "");
        module += R"(
  OpBranch %header
  %header = OpLabel
  %i = OpPhi %uint %zero %entry %next %continue
  OpLoopMerge %merge %continue Unroll
  OpBranch %cond_block
  %cond_block = OpLabel
  %cond = OpULessThan %bool %i %four
  OpSelectionMerge %sel_merge None
  OpBranchConditional %cond %body %merge
  %body = OpLabel
  %next_body = OpIAdd %uint %i %one
  OpStore %dst_ptr %next_body
  OpBranch %work
  %work = OpLabel
  OpBranch %sel_merge
  %sel_merge = OpLabel
  OpBranch %continue
  %continue = OpLabel
  %next = OpIAdd %uint %i %one
  OpBranch %header
  %merge = OpLabel
  OpReturn
  OpFunctionEnd
)";
        for (auto level : {2, 3}) {
            auto words = assemble_test_module(module);
            auto report = lc::spirv::optimize_spirv(
                words, {.level = level,
                        .preset = level == 2 ? "compute" : "full"});
            expect_optimizer_report_ok(report);
            expect(report.loop_unroll_registered)
                << "explicit Unroll must register loop-unroll";
            expect(count_instructions(words, spv::Op::OpLoopMerge) == 0u)
                << "the selection-header condition loop must fully unroll: "
                << disassemble(words);
            expect(count_instructions(words, spv::Op::OpSelectionMerge) == 0u)
                << "folding the unroll condition must remove the leftover "
                   "OpSelectionMerge: "
                << disassemble(words);
            expect(validates(words))
                << "unrolling a selection-header condition loop must validate: "
                << disassemble(words);
        }
    };

    "spirv_fast_math_folding_preserves_nan_payload_and_signed_zero"_test = [] {
        ScopedDefaultOptimizerEnvironment defaults;
        auto run = [](const std::string &body,
                      const std::string &declarations,
                      bool fast_math, int level) {
            auto words = assemble_test_module(
                float_storage_module(body, {}, declarations));
            auto report = lc::spirv::optimize_spirv(
                words, {.level = level,
                        .preset = level == 2 ? "compute" : "full",
                        .enable_fast_math = fast_math});
            expect_optimizer_report_ok(report);
            expect(validates(words));
            return words;
        };
        for (auto fast : {false, true}) {
            for (auto level : {2, 3}) {
                // Ldexp with NaN payload must not canonicalize the payload.
                {
                    auto declarations = std::string{"%x = OpConstant %float "} +
                                        hex_float_literal(0x7fc12345u) +
                                        "\n%int_4 = OpConstant %int 4";
                    auto words = run(
                        "%r = OpExtInst %float %glsl Ldexp %x %int_4\n"
                        "OpStore %dst_ptr %r",
                        declarations, fast, level);
                    auto stored = stored_uint32_constant(words);
                    expect(stored.has_value());
                    if (stored) {
                        expect(eq(*stored, 0x7fc12345u))
                            << "fast_math=" << fast << " level=" << level
                            << " Ldexp NaN payload changed to 0x" << std::hex
                            << *stored << std::dec;
                    }
                }
                // RoundEven with negative NaN payload and -0.5 -> -0.0.
                for (auto test_case : {std::pair{0x7fc12345u, 0x7fc12345u},
                                       std::pair{0xffc01234u, 0xffc01234u},
                                       std::pair{0xbf000000u, 0x80000000u}}) {
                    auto declarations = std::string{"%x = OpConstant %float "} +
                                        hex_float_literal(test_case.first);
                    auto words = run(
                        "%r = OpExtInst %float %glsl RoundEven %x\n"
                        "OpStore %dst_ptr %r",
                        declarations, fast, level);
                    auto stored = stored_uint32_constant(words);
                    expect(stored.has_value());
                    if (stored) {
                        expect(eq(*stored, test_case.second))
                            << "fast_math=" << fast << " level=" << level
                            << " RoundEven(0x" << std::hex << test_case.first
                            << ") changed to 0x" << *stored << std::dec;
                    }
                }
            }
        }
    };
      "spirv_target_feature2_reflects_op_fma_khr_widths_and_bf16_dot"_test = [] {
          auto make_fma_module = [](int width) {
              auto type = width == 16 ? "%half" : (width == 32 ? "%float" : "%double");
              std::string assembly = "OpCapability Shader\n";
              assembly += "OpCapability FMAKHR\n";
              if (width == 16) { assembly += "OpCapability Float16\n"; }
              if (width == 64) { assembly += "OpCapability Float64\n"; }
              assembly += "OpExtension \"SPV_KHR_fma\"\n";
              assembly += R"(
  OpMemoryModel Logical GLSL450
  OpEntryPoint GLCompute %main "main" %out
  OpExecutionMode %main LocalSize 1 1 1
  OpDecorate %block Block
  OpMemberDecorate %block 0 Offset 0
  OpDecorate %out DescriptorSet 0
  OpDecorate %out Binding 0
  %void = OpTypeVoid
  %uint = OpTypeInt 32 0
  %function = OpTypeFunction %void
  %type = OpTypeFloat )";
              assembly += std::to_string(width);
              assembly += R"(
  %block = OpTypeStruct %type
  %block_ptr = OpTypePointer StorageBuffer %block
  %type_ptr = OpTypePointer StorageBuffer %type
  %out = OpVariable %block_ptr StorageBuffer
  %zero = OpConstant %uint 0
  %main = OpFunction %void None %function
  %entry = OpLabel
  %ptr = OpAccessChain %type_ptr %out %zero
  %value = OpLoad %type %ptr
  %fused = OpFmaKHR %type %value %value %value
  OpStore %ptr %fused
  OpReturn
  OpFunctionEnd
  )";
              return assembly;
          };
          constexpr auto f16_bit = lc::spirv::target_feature_v2::shader_fma_float16;
          constexpr auto f64_bit = lc::spirv::target_feature_v2::shader_fma_float64;
          constexpr auto bf16_dot_bit =
              lc::spirv::target_feature_v2::shader_bfloat16_dot_product;
          {
              auto words = assemble_test_module(make_fma_module(16));
              expect(eq(lc::spirv::reconcile_spirv_target_features2(
                            words.data(), words.size(), 0u),
                        f16_bit));
              expect(eq(lc::spirv::reconcile_spirv_target_features(
                            words.data(), words.size(), 0u) &
                            lc::spirv::target_feature::shader_fma_float32,
                        0u))
                  << "a float16 OpFmaKHR must not report the v1 float32 FMA bit";
          }
          {
              auto words = assemble_test_module(make_fma_module(32));
              expect(eq(lc::spirv::reconcile_spirv_target_features2(
                            words.data(), words.size(), 0u),
                        0u));
              expect(eq(lc::spirv::reconcile_spirv_target_features(
                            words.data(), words.size(), 0u),
                        lc::spirv::target_feature::shader_fma_float32));
          }
          {
              auto words = assemble_test_module(make_fma_module(64));
              expect(eq(lc::spirv::reconcile_spirv_target_features2(
                            words.data(), words.size(), 0u),
                        f64_bit));
              expect(eq(lc::spirv::reconcile_spirv_target_features(
                            words.data(), words.size(), 0u) &
                            lc::spirv::target_feature::shader_fma_float32,
                        0u));
          }
          // Capability alone must not claim any FMA width without an OpFmaKHR.
          {
              auto words = assemble_test_module(
                  "OpCapability Shader\nOpCapability FMAKHR\n"
                  "OpExtension \"SPV_KHR_fma\"\n"
                  "OpMemoryModel Logical GLSL450\n"
                  "OpEntryPoint GLCompute %main \"main\"\n"
                  "OpExecutionMode %main LocalSize 1 1 1\n"
                  "%void = OpTypeVoid\n%function = OpTypeFunction %void\n"
                  "%main = OpFunction %void None %function\n"
                  "%entry = OpLabel\nOpReturn\nOpFunctionEnd\n");
              expect(eq(lc::spirv::reconcile_spirv_target_features2(
                            words.data(), words.size(), 0u),
                        0u));
              expect(eq(lc::spirv::reconcile_spirv_target_features(
                            words.data(), words.size(), 0u),
                        0u));
          }
          // BFloat16DotProductKHR is capability-owned in the v2 mask.
          {
              auto words = assemble_test_module(
                  "OpCapability Shader\n"
                  "OpCapability BFloat16TypeKHR\n"
                  "OpCapability BFloat16DotProductKHR\n"
                  "OpExtension \"SPV_KHR_bfloat16\"\n"
                  "OpMemoryModel Logical GLSL450\n"
                  "OpEntryPoint GLCompute %main \"main\"\n"
                  "OpExecutionMode %main LocalSize 1 1 1\n"
                  "%void = OpTypeVoid\n%function = OpTypeFunction %void\n"
                  "%main = OpFunction %void None %function\n"
                  "%entry = OpLabel\nOpReturn\nOpFunctionEnd\n");
              expect(eq(lc::spirv::reconcile_spirv_target_features2(
                            words.data(), words.size(), 0u),
                        bf16_dot_bit));
              expect(eq(lc::spirv::reconcile_spirv_target_features2(
                            words.data(), words.size(), bf16_dot_bit),
                        bf16_dot_bit));
          }
      };

      "spirv_optimizer_preserves_expect_and_assume"_test = [] {
          constexpr auto module = R"(
  OpCapability Shader
  OpCapability ExpectAssumeKHR
  OpExtension "SPV_KHR_expect_assume"
  OpMemoryModel Logical GLSL450
  OpEntryPoint GLCompute %main "main" %out
  OpExecutionMode %main LocalSize 1 1 1
  OpDecorate %block Block
  OpMemberDecorate %block 0 Offset 0
  OpMemberDecorate %block 1 Offset 4
  OpDecorate %out DescriptorSet 0
  OpDecorate %out Binding 0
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
  %seven = OpConstant %uint 7
  %main = OpFunction %void None %function
  %entry = OpLabel
  %value_ptr = OpAccessChain %uint_ptr %out %zero
  %cond_ptr = OpAccessChain %uint_ptr %out %one
  %value = OpLoad %uint %value_ptr
  %cond_bits = OpLoad %uint %cond_ptr
  %cond = OpINotEqual %bool %cond_bits %zero
  %expected = OpExpectKHR %uint %value %seven
  OpAssumeTrueKHR %cond
  OpStore %value_ptr %expected
  OpReturn
  OpFunctionEnd
  )";
          auto input = assemble_test_module(module);
          // Isolated AggressiveDCE must retain OpAssumeTrueKHR.
          {
              spvtools::Optimizer optimizer{SPV_ENV_VULKAN_1_2};
              optimizer.RegisterPass(spvtools::CreateAggressiveDCEPass());
              std::vector<uint32_t> output;
              expect(optimizer.Run(input.data(), input.size(), &output));
              expect(validates(output));
              auto text = disassemble(output);
              expect(text.find("OpAssumeTrueKHR") != std::string::npos)
                  << "AggressiveDCE must not delete OpAssumeTrueKHR";
              expect(text.find("OpExpectKHR") != std::string::npos);
          }
          // The main optimizer path must not demote/promote around spirv-opt.
          for (auto level : {1, 2}) {
              auto words = input;
              lc::spirv::SpirvOptimizerOptions options;
              options.level = level;
              auto report = lc::spirv::optimize_spirv(words, options);
              expect_optimizer_report_ok(report);
              expect(validates(words)) << report.diagnostics;
              auto text = disassemble(words);
              expect(text.find("OpAssumeTrueKHR") != std::string::npos)
                  << "level " << level << " lost OpAssumeTrueKHR";
              expect(text.find("OpExpectKHR") != std::string::npos)
                  << "level " << level << " lost OpExpectKHR";
              expect(eq(lc::spirv::reconcile_spirv_target_features(
                            words.data(), words.size(), 0u) &
                            lc::spirv::target_feature::shader_expect_assume,
                            lc::spirv::target_feature::shader_expect_assume))
                  << "ExpectAssumeKHR capability is an exact requirement";
          }
      };


    "spirv_fma_promote_widths_only_promote_enabled_widths"_test = [] {
        constexpr auto module_text = R"(
OpCapability Shader
OpCapability Float16
OpCapability Float64
%glsl = OpExtInstImport "GLSL.std.450"
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main"
OpExecutionMode %main LocalSize 1 1 1
%void = OpTypeVoid
%fn = OpTypeFunction %void
%half = OpTypeFloat 16
%float = OpTypeFloat 32
%double = OpTypeFloat 64
%v2half = OpTypeVector %half 2
%v2float = OpTypeVector %float 2
%h = OpConstant %half 1
%f = OpConstant %float 1
%d = OpConstant %double 1
%main = OpFunction %void None %fn
%entry = OpLabel
%rh = OpExtInst %half %glsl Fma %h %h %h
%rvh = OpExtInst %v2half %glsl Fma %v2half_undef %v2half_undef %v2half_undef
%rf = OpExtInst %float %glsl Fma %f %f %f
%rvf = OpExtInst %v2float %glsl Fma %v2float_undef %v2float_undef %v2float_undef
%rd = OpExtInst %double %glsl Fma %d %d %d
OpReturn
OpFunctionEnd
)";
        // Replace undef placeholders with real OpUndef declarations before
        // assembling: raw string cannot declare before function body easily.
        auto text = std::string{module_text};
        auto undef_pos = text.find("%main = OpFunction");
        expect(undef_pos != std::string::npos);
        text.insert(undef_pos,
                    "%v2half_undef = OpUndef %v2half\n"
                    "%v2float_undef = OpUndef %v2float\n");
        auto words = assemble_test_module(text);
        expect(validates(words));

        auto all = words;
        auto promoted = luisa::compute::detail::promote_glsl_fma_to_op_fma_khr(
            all, {.f16 = true, .f32 = true, .f64 = true});
        expect(promoted == 5u);
        expect(validates(all));
        auto all_text = disassemble(all);
        expect(all_text.find("OpExtension \"SPV_KHR_fma\"") != std::string::npos);
        expect(all_text.find("OpCapability FMAKHR") != std::string::npos);
        expect(all_text.find("OpFmaKHR") != std::string::npos);
        expect(all_text.find(" Fma %") == std::string::npos);

        auto widths = words;
        auto promoted_widths = luisa::compute::detail::promote_glsl_fma_to_op_fma_khr(
            widths, {.f16 = true, .f32 = false, .f64 = true});
        expect(promoted_widths == 3u);
        expect(validates(widths));
        auto widths_text = disassemble(widths);
        expect(widths_text.find("OpFmaKHR %half") != std::string::npos);
        expect(widths_text.find("OpFmaKHR %v2half") != std::string::npos);
        expect(widths_text.find("OpFmaKHR %double") != std::string::npos);
        expect(widths_text.find("OpFmaKHR %float") == std::string::npos);
        expect(widths_text.find("OpFmaKHR %v2float") == std::string::npos);
        expect(widths_text.find("Fma") != std::string::npos);

        auto def = words;
        auto promoted_default = luisa::compute::detail::promote_glsl_fma_to_op_fma_khr(def);
        expect(promoted_default == 2u);
        expect(validates(def));
        auto def_text = disassemble(def);
        expect(def_text.find("OpFmaKHR %float") != std::string::npos);
        expect(def_text.find("OpFmaKHR %v2float") != std::string::npos);

        auto none = words;
        auto promoted_none = luisa::compute::detail::promote_glsl_fma_to_op_fma_khr(
            none, {.f16 = false, .f32 = false, .f64 = false});
        expect(promoted_none == 0u);
        expect(none == words);
        expect(validates(none));
    };


  "spirv_min_version_for_module_tracks_required_extensions"_test = [] {
      auto base = assemble_test_module(
          "OpCapability Shader\n"
          "OpMemoryModel Logical GLSL450\n"
          "OpEntryPoint GLCompute %main \"main\"\n"
          "OpExecutionMode %main LocalSize 1 1 1\n"
          "%void = OpTypeVoid\n%fn = OpTypeFunction %void\n"
          "%main = OpFunction %void None %fn\n"
          "%entry = OpLabel\nOpReturn\nOpFunctionEnd\n");
      base[1] = lc::spirv::spirv_version_1_2;
      expect(eq(lc::spirv::spirv_min_version_for_module(
                    base.data(), base.size()),
                lc::spirv::spirv_version_1_2));
      expect(lc::spirv::spv_target_env_for_spirv_min_version(
                 lc::spirv::spirv_version_1_2) == SPV_ENV_VULKAN_1_2);
      auto qcom = assemble_test_module(
          "OpCapability Shader\n"
          "OpExtension \"SPV_QCOM_cooperative_matrix_conversion\"\n"
          "OpMemoryModel Logical GLSL450\n"
          "OpEntryPoint GLCompute %main \"main\"\n"
          "OpExecutionMode %main LocalSize 1 1 1\n"
          "%void = OpTypeVoid\n%fn = OpTypeFunction %void\n"
          "%main = OpFunction %void None %fn\n"
          "%entry = OpLabel\nOpReturn\nOpFunctionEnd\n");
      qcom[1] = lc::spirv::spirv_version_1_2;
        expect(eq(lc::spirv::spirv_min_version_for_module(
                      qcom.data(), qcom.size()),
                  lc::spirv::spirv_version_1_3));
        auto maintenance1 = assemble_test_module(
            "OpCapability Shader\n"
            "OpExtension \"SPV_EXT_cooperative_matrix_maintenance1\"\n"
            "OpMemoryModel Logical GLSL450\n"
            "OpEntryPoint GLCompute %main \"main\"\n"
            "OpExecutionMode %main LocalSize 1 1 1\n"
            "%void = OpTypeVoid\n%fn = OpTypeFunction %void\n"
            "%main = OpFunction %void None %fn\n"
            "%entry = OpLabel\nOpReturn\nOpFunctionEnd\n");
        maintenance1[1] = lc::spirv::spirv_version_1_2;
        expect(eq(lc::spirv::spirv_min_version_for_module(
                      maintenance1.data(), maintenance1.size()),
                  lc::spirv::spirv_version_1_3));
        auto nv = assemble_test_module(
          "OpCapability Shader\n"
          "OpExtension \"SPV_NV_cooperative_matrix2\"\n"
          "OpMemoryModel Logical GLSL450\n"
          "OpEntryPoint GLCompute %main \"main\"\n"
          "OpExecutionMode %main LocalSize 1 1 1\n"
          "%void = OpTypeVoid\n%fn = OpTypeFunction %void\n"
          "%main = OpFunction %void None %fn\n"
          "%entry = OpLabel\nOpReturn\nOpFunctionEnd\n");
      nv[1] = lc::spirv::spirv_version_1_2;
      expect(eq(lc::spirv::spirv_min_version_for_module(
                    nv.data(), nv.size()),
                lc::spirv::spirv_version_1_6));
      expect(lc::spirv::spv_target_env_for_spirv_min_version(
                 lc::spirv::spirv_version_1_6) == SPV_ENV_VULKAN_1_3);
  };

  "spirv_round_even_folding_preserves_exact_ieee_bits"_test = [] {
      ScopedDefaultOptimizerEnvironment defaults;
      struct RoundCase {
          const char *label;
          uint32_t input_bits;
          uint32_t expected_bits;
      };
      constexpr RoundCase cases[] = {
          {"+0.5", 0x3f000000u, 0x00000000u},
          {"-0.5", 0xbf000000u, 0x80000000u},
          {"+1.5", 0x3fc00000u, 0x40000000u},
          {"-1.5", 0xbfc00000u, 0xc0000000u},
          {"+2.5", 0x40200000u, 0x40000000u},
          {"-2.5", 0xc0200000u, 0xc0000000u},
          {"+3.5", 0x40600000u, 0x40800000u},
          {"-3.5", 0xc0600000u, 0xc0800000u},
          {"+0.0", 0x00000000u, 0x00000000u},
          {"-0.0", 0x80000000u, 0x80000000u},
          {"8388608.0", 0x4b000000u, 0x4b000000u},
          {"1e20", 0x60ad78ecu, 0x60ad78ecu},
          {"positive infinity", 0x7f800000u, 0x7f800000u},
          {"negative infinity", 0xff800000u, 0xff800000u},
          {"nan payload", 0x7fc12345u, 0x7fc12345u},
          {"negative nan payload", 0xffc01234u, 0xffc01234u},
      };
      for (auto const &test_case : cases) {
          for (auto level : {2, 3}) {
              auto declarations = std::string{
                  "%x = OpConstant %float "} +
                  hex_float_literal(test_case.input_bits);
              auto body = std::string{
                  "%r = OpExtInst %float %glsl RoundEven %x\n"
                  "OpStore %dst_ptr %r"};
              auto words = assemble_test_module(
                  float_storage_module(body, {}, declarations));
              auto report = lc::spirv::optimize_spirv(
                  words, {.level = level,
                          .preset = level == 2 ? "compute" : "full"});
              expect_optimizer_report_ok(report);
              expect(validates(words))
                  << test_case.label << " output must validate";
              auto stored = stored_uint32_constant(words);
              expect(stored.has_value())
                  << test_case.label << " must fold to a constant";
              if (stored) {
                  expect(eq(*stored, test_case.expected_bits))
                      << test_case.label << " folded to 0x" << std::hex
                      << *stored << ", expected 0x"
                      << test_case.expected_bits << std::dec;
              }
          }
      }
      // NoContraction must veto the RoundEven fold.
      {
          auto declarations = std::string{
              "%x = OpConstant %float "} +
              hex_float_literal(0x7fc12345u);
          auto body = std::string{
              "%r = OpExtInst %float %glsl RoundEven %x\n"
              "OpStore %dst_ptr %r"};
          auto words = assemble_test_module(
              float_storage_module(body, "OpDecorate %r NoContraction",
                                   declarations));
          auto report = lc::spirv::optimize_spirv(
              words, {.level = 2, .preset = "compute"});
          expect_optimizer_report_ok(report);
            expect(!stored_uint32_constant(words).has_value())
                << "NoContraction must prevent floating-point folding";
            expect(disassemble(words).find("RoundEven") !=
                   std::string::npos);
            expect(validates(words));
        }
    };
}
