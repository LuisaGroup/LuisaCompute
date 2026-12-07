// Single-pass unit gate for the SPIRV-Tools passes that LuisaCompute adds to
// the vendored SPIRV-Tools (`src/ext/SPIRV-Tools/source/opt`).
//
// The harness here is deliberately a plain Boost.UT executable rather than the
// upstream gtest/PassTest fixture: the vendored tree's `test/` directory is not
// part of any LuisaCompute build target, so a pass would otherwise be "unit
// tested" only through a whole backend compile. It implements the exact-IR
// contract from `opt_passes/IMPLEMENTATION_PLAN.md` §5.3-5.4:
//
//  R1 - every case that must transform asserts `Pass::Status::SuccessWithChange`
//       and every case that must not transform asserts
//       `Pass::Status::SuccessWithoutChange`, never an inferred value;
//  R2 - the observed disassembly is compared against an exact expected module,
//       not against a delta of the input;
//  R3 - every output is validated under the environment the case documents
//       (`SPV_ENV_VULKAN_1_2` for everything that can live in a shipping
//       module; see `declaration_env` below for the one documented exception);
//  R4 - the "must not transform" cases are separate tests with byte-identical
//       assertions;
//  R5 - `IRContext::IsConsistent()` is asserted, and the def-use manager of the
//       rewritten module is probed so a stale analysis cannot hide behind the
//       release-build `IsConsistent()` fast path;
//  R6 - the result of the transforming case is re-run and must be a
//       `SuccessWithoutChange` fixed point;
//  R9 - two independent runs from the same input must produce identical words.

#include "ut/ut.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "source/opt/build_module.h"
#include "source/opt/constants.h"
#include "source/opt/decoration_manager.h"
#include "source/opt/fp_decoration_util.h"
#include "source/opt/gvn_hoist_pass.h"
#include "source/opt/ir_context.h"
#include "source/opt/load_store_motion_pass.h"
#include "source/opt/mem_dependence_util.h"
#include "source/opt/pass.h"
#include "source/opt/propagate_no_contraction_pass.h"
#include "source/opt/strip_dead_prototypes_pass.h"

#include <spirv-tools/libspirv.hpp>
#include <spirv-tools/optimizer.hpp>
#include <spirv/unified1/spirv.hpp11>

using namespace boost::ut;
using namespace boost::ut::literals;

namespace {

using spvtools::opt::Pass;

// The shipping target environment: every module LuisaCompute emits or accepts
// is validated for Vulkan 1.2.
constexpr auto vulkan_env = SPV_ENV_VULKAN_1_2;

// A function declaration (`OpFunction` ... `OpFunctionEnd` without a body) must
// be decorated with `LinkageAttributes ... Import`
// (source/val/validate_decorations.cpp:CheckLinkageAttrOfFunctions), which
// requires `OpCapability Linkage`. `Linkage` is absent from both Vulkan 1.2
// capability allowlists (source/val/validate_capability.cpp:
// IsSupportGuaranteedVulkan_1_2 / IsSupportOptionalVulkan_1_2), so *no*
// Vulkan-1.2-valid module can contain a declaration at all. The declaration
// fixtures therefore use the universal environment - the same environment the
// upstream `eliminate_dead_functions` tests need for their declaration cases -
// and every non-declaration case still validates under Vulkan 1.2.
constexpr auto declaration_env = SPV_ENV_UNIVERSAL_1_3;

// `alias_overlap_module` needs two struct members at the same `Offset`, which
// only the Vulkan block-layout rules forbid. The alias analysis must answer
// "they may overlap" there, so the fixture is validated in the universal
// environment like the declaration fixtures above.
constexpr auto overlap_env = SPV_ENV_UNIVERSAL_1_3;

// ---------------------------------------------------------------------------
// Assembly / disassembly helpers
// ---------------------------------------------------------------------------

void append_message(std::string &out, const char *message) noexcept {
    if (message == nullptr) { return; }
    out.append(message);
    out.push_back('\n');
}

[[nodiscard]] std::vector<uint32_t> assemble_words(std::string_view assembly,
                                                   spv_target_env env) {
    spvtools::SpirvTools tools{env};
    std::string diagnostics;
    tools.SetMessageConsumer(
        [&diagnostics](spv_message_level_t, const char *, const spv_position_t &,
                       const char *message) {
            append_message(diagnostics, message);
        });
    std::vector<uint32_t> words;
    expect(tools.Assemble(std::string{assembly}, &words,
                          SPV_TEXT_TO_BINARY_OPTION_PRESERVE_NUMERIC_IDS))
        << "failed to assemble the fixture:\n"
        << diagnostics << assembly;
    return words;
}

[[nodiscard]] std::string disassemble(const std::vector<uint32_t> &words,
                                      spv_target_env env) {
    spvtools::SpirvTools tools{env};
    std::string diagnostics;
    tools.SetMessageConsumer(
        [&diagnostics](spv_message_level_t, const char *, const spv_position_t &,
                       const char *message) {
            append_message(diagnostics, message);
        });
    std::string text;
    expect(tools.Disassemble(words.data(), words.size(), &text,
                             SPV_BINARY_TO_TEXT_OPTION_NO_HEADER))
        << "failed to disassemble the pass output:\n" << diagnostics;
    return text;
}

// Collapses the disassembler's blank lines and trailing spaces so the exact-IR
// comparison is about the instruction stream (order and operands), not about
// the disassembler's whitespace. Nothing else is normalized: a missing, added,
// reordered, or renumbered instruction still fails the comparison.
[[nodiscard]] std::string normalize_ir(std::string_view text) {
    std::string out;
    size_t begin = 0u;
    while (begin <= text.size()) {
        auto end = text.find('\n', begin);
        if (end == std::string_view::npos) { end = text.size(); }
        auto line = text.substr(begin, end - begin);
        while (!line.empty() && (line.back() == ' ' || line.back() == '\t' ||
                                 line.back() == '\r')) {
            line.remove_suffix(1u);
        }
        while (!line.empty() && (line.front() == ' ' || line.front() == '\t')) {
            line.remove_prefix(1u);
        }
        if (!line.empty()) {
            out.append(line);
            out.push_back('\n');
        }
        if (end == text.size()) { break; }
        begin = end + 1u;
    }
    return out;
}

// Number of lines of an already normalized IR that contain `needle`; used to
// assert structural counts (OpFunction, OpLabel, ...) without depending on the
// disassembler's formatting.
[[nodiscard]] size_t count_lines_containing(std::string_view ir,
                                            std::string_view needle) {
    size_t count = 0u;
    size_t begin = 0u;
    while (begin < ir.size()) {
        auto end = ir.find('\n', begin);
        if (end == std::string_view::npos) { end = ir.size(); }
        if (ir.substr(begin, end - begin).find(needle) !=
            std::string_view::npos) {
            ++count;
        }
        begin = end + 1u;
    }
    return count;
}

[[nodiscard]] bool validates(const std::vector<uint32_t> &words,
                             spv_target_env env, std::string *diagnostics) {
    spvtools::SpirvTools tools{env};
    tools.SetMessageConsumer(
        [diagnostics](spv_message_level_t, const char *, const spv_position_t &,
                      const char *message) {
            if (diagnostics != nullptr) { append_message(*diagnostics, message); }
        });
    return tools.Validate(words.data(), words.size());
}

// The module was structurally well formed before the pass and the pass printed
// nothing; a fixture bug must not be reported as a pass bug.
void expect_fixture_valid(const std::vector<uint32_t> &words,
                          spv_target_env env) {
    std::string diagnostics;
    expect(validates(words, env, &diagnostics))
        << "the fixture must validate before the pass runs:\n" << diagnostics;
}

void expect_ir(const std::vector<uint32_t> &words, std::string_view expected,
               spv_target_env env, std::string_view label) {
    auto actual_ir = normalize_ir(disassemble(words, env));
    auto expected_ir =
        normalize_ir(disassemble(assemble_words(expected, env), env));
    expect(actual_ir == expected_ir)
        << label << "\n--- actual ---\n"
        << actual_ir << "--- expected ---\n"
        << expected_ir;
}

// ---------------------------------------------------------------------------
// Single-pass harness
// ---------------------------------------------------------------------------

struct PassOutcome {
    Pass::Status status{Pass::Status::SuccessWithoutChange};
    bool context_consistent{false};
    bool output_validates{false};
    std::string validation_diagnostics;
    std::vector<uint32_t> words;
    // Def-use probe for `probe_id`: how many users survive, and whether the id
    // is still defined. Both are read through the (rebuilt) def-use analysis of
    // the rewritten module, so they catch an analysis that the pass left stale.
    size_t probe_users{0u};
    bool probe_defined{false};
};

// Runs `pass` on a binary module from a fresh IRContext and returns everything a
// test needs to assert the contract. `probe_id` is optional (0 disables it).
[[nodiscard]] PassOutcome run_pass(Pass &pass,
                                   const std::vector<uint32_t> &input,
                                   spv_target_env env, uint32_t probe_id = 0u) {
    expect_fixture_valid(input, env);

    std::string diagnostics;
    auto context = spvtools::BuildModule(
        env,
        [&diagnostics](spv_message_level_t, const char *, const spv_position_t &,
                       const char *message) {
            append_message(diagnostics, message);
        },
        input.data(), input.size());
    expect(context != nullptr)
        << "BuildModule must accept a validated fixture:\n" << diagnostics;
    if (context == nullptr) { return {}; }

    PassOutcome outcome;
    outcome.status = pass.Run(context.get());
    outcome.context_consistent = context->IsConsistent();
    context->module()->ToBinary(&outcome.words, /* skip_nop = */ false);
    outcome.output_validates =
        validates(outcome.words, env, &outcome.validation_diagnostics);
    if (probe_id != 0u) {
        // Read through the def-use analysis of the rewritten module: the pass
        // does not preserve kAnalysisDefUse, so this rebuilds it from scratch
        // and therefore proves the module (not just the pass) is coherent.
        // `NumUsers(uint32_t)` forwards to `NumUsers(GetDef(id))`, which
        // dereferences a null definition when the id was removed, so resolve
        // the definition first.
        auto *def_use = context->get_def_use_mgr();
        auto *definition = def_use->GetDef(probe_id);
        outcome.probe_defined = definition != nullptr;
        outcome.probe_users =
            definition == nullptr ? 0u : def_use->NumUsers(definition);
    }
    return outcome;
}

// Assembly entry point of the same harness. Every case below uses this one
// except the idempotence case, which must feed the pass the exact bytes it
// produced.
template<typename PassT>
[[nodiscard]] PassOutcome run_pass(std::string_view assembly, spv_target_env env,
                                   uint32_t probe_id = 0u) {
    PassT pass;
    return run_pass(pass, assemble_words(assembly, env), env, probe_id);
}

void expect_status(const PassOutcome &outcome, Pass::Status expected,
                   std::string_view label) {
    expect(outcome.status == expected)
        << label << ": expected "
        << (expected == Pass::Status::SuccessWithChange
                ? "SuccessWithChange"
                : (expected == Pass::Status::SuccessWithoutChange
                       ? "SuccessWithoutChange"
                       : "Failure"));
}

// Everything every case asserts about the module the pass produced.
void expect_preserved_contract(const PassOutcome &outcome) {
    expect(outcome.context_consistent)
        << "IRContext::IsConsistent() must hold after the pass";
    expect(outcome.output_validates)
        << "the pass output must validate:\n"
        << outcome.validation_diagnostics;
}

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

// One live entry point plus one unused function declaration. The declaration
// carries an OpName and a LinkageAttributes decoration that must disappear with
// it, and it shares its OpTypeFunction with the entry point, which must stay.
constexpr std::string_view dead_declaration_module = R"(
OpCapability Shader
OpCapability Linkage
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %10 "main"
OpExecutionMode %10 LocalSize 1 1 1
OpName %11 "dead_proto"
OpDecorate %11 LinkageAttributes "dead_proto" Import
%1 = OpTypeVoid
%2 = OpTypeFunction %1
%11 = OpFunction %1 None %2
OpFunctionEnd
%10 = OpFunction %1 None %2
%12 = OpLabel
OpReturn
OpFunctionEnd
)";

// The exact module `dead_declaration_module` must become: the declaration, its
// OpName, its decoration and its OpFunction/OpFunctionEnd pair are gone, and
// nothing else moved.
constexpr std::string_view dead_declaration_module_expected = R"(
OpCapability Shader
OpCapability Linkage
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %10 "main"
OpExecutionMode %10 LocalSize 1 1 1
%1 = OpTypeVoid
%2 = OpTypeFunction %1
%10 = OpFunction %1 None %2
%12 = OpLabel
OpReturn
OpFunctionEnd
)";

// The same module without the declaration machinery: this is what a shipping
// (Vulkan 1.2) module looks like, and it is already canonical for the pass.
constexpr std::string_view canonical_module = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %10 "main"
OpExecutionMode %10 LocalSize 1 1 1
%1 = OpTypeVoid
%2 = OpTypeFunction %1
%10 = OpFunction %1 None %2
%12 = OpLabel
OpReturn
OpFunctionEnd
)";

// The declaration is called, so it is not dead: removing it would dangle the
// OpFunctionCall.
constexpr std::string_view called_declaration_module = R"(
OpCapability Shader
OpCapability Linkage
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %10 "main"
OpExecutionMode %10 LocalSize 1 1 1
OpDecorate %11 LinkageAttributes "ext_func" Import
%1 = OpTypeVoid
%2 = OpTypeFunction %1
%11 = OpFunction %1 None %2
OpFunctionEnd
%10 = OpFunction %1 None %2
%12 = OpLabel
%13 = OpFunctionCall %1 %11
OpReturn
OpFunctionEnd
)";

// An unreachable function *definition*. Its body is not a prototype, so this
// pass must leave it alone (eliminate-dead-functions owns that case).
constexpr std::string_view defined_unused_function_module = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %10 "main"
OpExecutionMode %10 LocalSize 1 1 1
%1 = OpTypeVoid
%2 = OpTypeFunction %1
%10 = OpFunction %1 None %2
%12 = OpLabel
OpReturn
OpFunctionEnd
%20 = OpFunction %1 None %2
%21 = OpLabel
OpReturn
OpFunctionEnd
)";

// The declaration that must survive every negative and idempotence case.
constexpr auto dead_declaration_id = 11u;


// ---------------------------------------------------------------------------
// W1.1 alias-analysis harness (A17)
// ---------------------------------------------------------------------------

// Builds the module into an IRContext and hands it to the caller. The alias
// helpers read the def-use, constant, type and decoration analyses of the
// context, so every probe must run against the same analyses the passes see.
[[nodiscard]] std::unique_ptr<spvtools::opt::IRContext> build_context(
    std::string_view assembly, spv_target_env env) {
    auto words = assemble_words(assembly, env);
    expect_fixture_valid(words, env);
    std::string diagnostics;
    auto context = spvtools::BuildModule(
        env,
        [&diagnostics](spv_message_level_t, const char *, const spv_position_t &,
                       const char *message) {
            append_message(diagnostics, message);
        },
        words.data(), words.size());
    expect(context != nullptr)
        << "BuildModule must accept a validated fixture:\n" << diagnostics;
    return context;
}

// Same as `build_context`, but the module is not validated first. Only the pure
// analysis probes use this: the Vulkan "logical pointer operand" rule forbids
// `OpBitcast` between two logical pointers, so no producer can emit that shape,
// yet the analysis must stay conservative if some other front end hands it one.
[[nodiscard]] std::unique_ptr<spvtools::opt::IRContext> build_context_unchecked(
    std::string_view assembly, spv_target_env env) {
    spvtools::SpirvTools tools{env};
    std::string diagnostics;
    tools.SetMessageConsumer(
        [&diagnostics](spv_message_level_t, const char *, const spv_position_t &,
                       const char *message) {
            append_message(diagnostics, message);
        });
    std::vector<uint32_t> words;
    expect(tools.Assemble(std::string{assembly}, &words,
                          SPV_TEXT_TO_BINARY_OPTION_PRESERVE_NUMERIC_IDS))
        << "failed to assemble the fixture: " << diagnostics << assembly;
    auto context = spvtools::BuildModule(
        env,
        [&diagnostics](spv_message_level_t, const char *, const spv_position_t &,
                       const char *message) {
            append_message(diagnostics, message);
        },
        words.data(), words.size());
    expect(context != nullptr)
        << "BuildModule must accept the fixture: " << diagnostics;
    return context;
}

[[nodiscard]] std::string_view alias_name(
    spvtools::opt::AliasResult result) {
    switch (result) {
        case spvtools::opt::AliasResult::NoAlias: return "NoAlias";
        case spvtools::opt::AliasResult::MayAlias: return "MayAlias";
        case spvtools::opt::AliasResult::MustAlias: return "MustAlias";
    }
    return "<unknown>";
}

void expect_alias(uint32_t a, uint32_t b, spvtools::opt::AliasResult expected,
                  spvtools::opt::IRContext *ctx, std::string_view label) {
    auto actual = spvtools::opt::QueryAlias(a, b, ctx);
    expect(actual == expected)
        << label << ": QueryAlias(" << a << ", " << b << ") expected "
        << alias_name(expected) << ", got " << alias_name(actual);
    // Aliasing is symmetric: a disagreement means the analysis is unsound in one
    // direction, so assert the mirror image too.
    auto mirrored = spvtools::opt::QueryAlias(b, a, ctx);
    expect(mirrored == expected)
        << label << ": QueryAlias(" << b << ", " << a << ") expected "
        << alias_name(expected) << ", got " << alias_name(mirrored);
}

[[nodiscard]] uint32_t index_operand_count(
    const spvtools::opt::CanonicalPointer *pointer) {
    return pointer == nullptr
               ? 0u
               : static_cast<uint32_t>(pointer->index_ids.size());
}

// A single module holding every pointer shape the alias analysis distinguishes.
// Ids are numeric on purpose: each assertion names the exact pointer it means.
//
//   %1000  StorageBuffer, plain writable block of three int32
//   %1001  StorageBuffer, same block type, Restrict
//   %1002  StorageBuffer, same block type, Aliased
//   %1003  StorageBuffer, single-member block with a NonWritable member
//   %1005  Uniform, Block (UBO)
//   %1006  StorageBuffer, same block type, Coherent
//   %1007  Private, single-member struct
//   %1008  Workgroup, single-member struct
//   %1009  Workgroup, single-member struct (second variable)
//   %300  Function, struct of two int32 (no layout decorations)
//   %301  Function, array[2] of that struct
//   %1051, %1052  two pointer function parameters
constexpr std::string_view alias_analysis_module = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %100 "main" %1000 %1001 %1002 %1003 %1005 %1006 %1007 %1008 %1009 %1010 %1011 %1013
OpExecutionMode %100 LocalSize 1 1 1
OpDecorate %10 Block
OpMemberDecorate %10 0 Offset 0
OpMemberDecorate %10 1 Offset 4
OpMemberDecorate %10 2 Offset 8
OpMemberDecorate %10 2 Volatile
OpDecorate %13 Block
OpMemberDecorate %13 0 Offset 0
OpMemberDecorate %13 0 NonWritable
OpDecorate %15 Block
OpMemberDecorate %15 0 Offset 0
OpDecorate %1000 DescriptorSet 0
OpDecorate %1000 Binding 0
OpDecorate %1001 DescriptorSet 0
OpDecorate %1001 Binding 1
OpDecorate %1001 Restrict
OpDecorate %1002 DescriptorSet 0
OpDecorate %1002 Binding 2
OpDecorate %1002 Aliased
OpDecorate %1003 DescriptorSet 0
OpDecorate %1003 Binding 3
OpDecorate %1003 NonWritable
OpDecorate %1005 DescriptorSet 0
OpDecorate %1005 Binding 4
OpDecorate %1006 DescriptorSet 0
OpDecorate %1006 Binding 5
OpDecorate %1006 Coherent
OpDecorate %1010 DescriptorSet 0
OpDecorate %1010 Binding 6
OpDecorate %1010 Restrict
OpDecorate %1011 DescriptorSet 0
OpDecorate %1011 Binding 7
OpDecorate %1011 NonWritable
%1 = OpTypeVoid
%2 = OpTypeFunction %1
%3 = OpTypeInt 32 1
%4 = OpTypePointer Function %3
%5 = OpConstant %3 0
%6 = OpConstant %3 1
%7 = OpConstant %3 2
%9 = OpConstant %3 42
%32 = OpTypeStruct %3
%10 = OpTypeStruct %3 %3 %3
%11 = OpTypePointer StorageBuffer %10
%12 = OpTypePointer StorageBuffer %3
%13 = OpTypeStruct %3
%14 = OpTypePointer StorageBuffer %13
%15 = OpTypeStruct %3
%16 = OpTypePointer Uniform %15
%17 = OpTypePointer Uniform %3
%18 = OpTypePointer Workgroup %32
%19 = OpTypePointer Private %32
%30 = OpTypePointer Private %3
%31 = OpTypePointer Workgroup %3
%40 = OpTypeStruct %3 %3
%41 = OpTypePointer Function %40
%42 = OpTypePointer Function %3
%43 = OpTypeArray %40 %7
%44 = OpTypePointer Function %43
%90 = OpConstant %3 264
%1000 = OpVariable %11 StorageBuffer
%1001 = OpVariable %11 StorageBuffer
%1002 = OpVariable %11 StorageBuffer
%1003 = OpVariable %14 StorageBuffer
%1005 = OpVariable %16 Uniform
%1006 = OpVariable %11 StorageBuffer
%1007 = OpVariable %19 Private
%1008 = OpVariable %18 Workgroup
%1009 = OpVariable %18 Workgroup
%1010 = OpVariable %11 StorageBuffer
%1011 = OpVariable %14 StorageBuffer
%1013 = OpVariable %19 Private
%20 = OpTypeFunction %1 %4 %4
%100 = OpFunction %1 None %2
%101 = OpLabel
%300 = OpVariable %41 Function
%301 = OpVariable %44 Function
%320 = OpVariable %41 Function
%310 = OpUndef %3
%200 = OpAccessChain %12 %1000 %5
%201 = OpAccessChain %12 %1000 %6
%202 = OpAccessChain %12 %1000 %5
%203 = OpAccessChain %12 %1001 %5
%204 = OpAccessChain %12 %1002 %5
%205 = OpAccessChain %12 %1003 %5
%206 = OpAccessChain %17 %1005 %5
%207 = OpAccessChain %12 %1006 %5
%208 = OpAccessChain %30 %1007 %5
%209 = OpAccessChain %31 %1008 %5
%210 = OpAccessChain %31 %1009 %5
%211 = OpAccessChain %30 %1013 %5
%212 = OpAccessChain %12 %1000 %7
%213 = OpAccessChain %12 %1010 %5
%214 = OpAccessChain %12 %1011 %5
%302 = OpAccessChain %42 %300 %5
%303 = OpAccessChain %42 %300 %6
%304 = OpAccessChain %42 %300 %5
%305 = OpAccessChain %41 %301 %5
%306 = OpAccessChain %42 %305 %5
%307 = OpAccessChain %42 %301 %5 %5
%308 = OpAccessChain %42 %301 %6 %5
%309 = OpAccessChain %42 %301 %310 %5
%321 = OpAccessChain %42 %320 %5
OpStore %200 %9
%400 = OpLoad %3 %200
OpStore %201 %9
%401 = OpLoad %3 %200
OpControlBarrier %7 %7 %90
%402 = OpLoad %3 %200
OpMemoryBarrier %7 %90
%403 = OpLoad %3 %200
%420 = OpFunctionCall %1 %1060
%404 = OpLoad %3 %200
OpStore %200 %9 Volatile
%405 = OpLoad %3 %200
%406 = OpLoad %3 %207
%407 = OpLoad %3 %207
%408 = OpLoad %3 %212
OpReturn
OpFunctionEnd
%1050 = OpFunction %1 None %20
%1051 = OpFunctionParameter %4
%1052 = OpFunctionParameter %4
%1053 = OpLabel
OpReturn
OpFunctionEnd
%1060 = OpFunction %1 None %2
%1061 = OpLabel
OpReturn
OpFunctionEnd
)";

// Vulkan forbids bitcasting a logical pointer, so the OpCopyObject / OpBitcast
// peeling rules are exercised in the universal environment. Both instructions
// still exist in real LuisaCompute modules (helper-function parameters and
// type-punned views), and the analysis must handle them.
constexpr std::string_view alias_punning_module = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %100 "main"
OpExecutionMode %100 LocalSize 1 1 1
%1 = OpTypeVoid
%2 = OpTypeFunction %1
%3 = OpTypeInt 32 1
%5 = OpConstant %3 0
%6 = OpConstant %3 1
%40 = OpTypeStruct %3 %3
%41 = OpTypePointer Function %40
%42 = OpTypePointer Function %3
%100 = OpFunction %1 None %2
%101 = OpLabel
%300 = OpVariable %41 Function
%302 = OpAccessChain %42 %300 %5
%303 = OpAccessChain %42 %300 %6
%311 = OpCopyObject %42 %302
%312 = OpBitcast %42 %302
OpReturn
OpFunctionEnd
)";

// `MakePointerAvailable` / `MakePointerVisible` / `NonPrivatePointer` are only
// legal with the Vulkan memory model, so they need their own fixture.
constexpr std::string_view vulkan_memory_model_module = R"(
OpCapability Shader
OpCapability VulkanMemoryModel
OpCapability VulkanMemoryModelDeviceScope
OpExtension "SPV_KHR_vulkan_memory_model"
OpMemoryModel Logical Vulkan
OpEntryPoint GLCompute %100 "main" %1000
OpExecutionMode %100 LocalSize 1 1 1
OpDecorate %5 Block
OpMemberDecorate %5 0 Offset 0
OpDecorate %1000 DescriptorSet 0
OpDecorate %1000 Binding 0
%1 = OpTypeVoid
%2 = OpTypeFunction %1
%3 = OpTypeFloat 32
%4 = OpTypeInt 32 1
%5 = OpTypeStruct %3
%6 = OpTypePointer StorageBuffer %5
%7 = OpTypePointer StorageBuffer %3
%8 = OpConstant %4 0
%9 = OpConstant %4 1
%10 = OpConstant %3 1
%1000 = OpVariable %6 StorageBuffer
%100 = OpFunction %1 None %2
%101 = OpLabel
%102 = OpAccessChain %7 %1000 %8
OpStore %102 %10 MakePointerAvailable|NonPrivatePointer %9
%103 = OpLoad %3 %102 MakePointerVisible|NonPrivatePointer %9
%104 = OpLoad %3 %102 NonPrivatePointer
OpStore %102 %10
OpReturn
OpFunctionEnd
)";

// `BufferBlock` is deprecated after SPIR-V 1.3, so the "a UBO and a BufferBlock
// view cannot overlap" rule needs a module that still declares the older
// version (see `declaration_env`).
constexpr std::string_view alias_buffer_block_module = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %100 "main"
OpExecutionMode %100 LocalSize 1 1 1
OpDecorate %10 Block
OpMemberDecorate %10 0 Offset 0
OpDecorate %70 BufferBlock
OpMemberDecorate %70 0 Offset 0
%1 = OpTypeVoid
%2 = OpTypeFunction %1
%3 = OpTypeInt 32 1
%5 = OpConstant %3 0
%10 = OpTypeStruct %3
%11 = OpTypePointer Uniform %10
%12 = OpTypePointer Uniform %3
%70 = OpTypeStruct %3
%71 = OpTypePointer Uniform %70
%1005 = OpVariable %11 Uniform
%1012 = OpVariable %71 Uniform
%100 = OpFunction %1 None %2
%101 = OpLabel
%206 = OpAccessChain %12 %1005 %5
%215 = OpAccessChain %12 %1012 %5
OpReturn
OpFunctionEnd
)";

// Two members of one block deliberately share `Offset 0`. Only the Vulkan
// block-layout rules reject that overlap; the universal environment accepts it,
// and it is the only way to observe the conservative "the two members may
// overlap" answer of the alias analysis (see `overlap_env`).
constexpr std::string_view alias_overlap_module = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %100 "main"
OpExecutionMode %100 LocalSize 1 1 1
OpDecorate %10 Block
OpMemberDecorate %10 0 Offset 0
OpMemberDecorate %10 1 Offset 0
%1 = OpTypeVoid
%2 = OpTypeFunction %1
%3 = OpTypeInt 32 1
%5 = OpConstant %3 0
%6 = OpConstant %3 1
%10 = OpTypeStruct %3 %3
%11 = OpTypePointer StorageBuffer %10
%12 = OpTypePointer StorageBuffer %3
%1000 = OpVariable %11 StorageBuffer
%100 = OpFunction %1 None %2
%101 = OpLabel
%220 = OpAccessChain %12 %1000 %5
%221 = OpAccessChain %12 %1000 %6
OpReturn
OpFunctionEnd
)";


// ---------------------------------------------------------------------------
// W1.2 floating-point decoration harness (A18)
// ---------------------------------------------------------------------------

// Every id targeted by `OpDecorate <id> <decoration>`, sorted. `compact-ids` is
// not part of a single-pass run, so the ids of these fixtures are stable.
[[nodiscard]] std::vector<uint32_t> decorated_targets(
    const std::vector<uint32_t> &words, spv::Decoration decoration) {
    std::vector<uint32_t> targets;
    for (size_t offset = 5u; offset < words.size();) {
        auto word_count = static_cast<size_t>(words[offset] >> 16u);
        if (word_count == 0u || word_count > words.size() - offset) { break; }
        if (static_cast<spv::Op>(words[offset] & 0xffffu) ==
                spv::Op::OpDecorate &&
            word_count >= 3u &&
            static_cast<spv::Decoration>(words[offset + 2u]) == decoration) {
            targets.push_back(words[offset + 1u]);
        }
        offset += word_count;
    }
    std::sort(targets.begin(), targets.end());
    return targets;
}

// A chain of floating-point arithmetic that ends in a `NoContraction` OpFAdd:
//
//   %104 = OpLoad            (stops the walk: it is not contractible)
//   %105 = OpConvertSToF     (stops the walk: it is not contractible)
//   %106 = OpFMul     
//   %107 = OpFSub     
//   %108 = OpExtInst GLSL.std.450 Fma
//   %109 = OpFAdd            (the `NoContraction` seed)
//
// The pass must decorate %106..%109 and must leave %104/%105 alone.
constexpr std::string_view no_contraction_chain_module = R"(
OpCapability Shader
%14 = OpExtInstImport "GLSL.std.450"
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %100 "main" %1000
OpExecutionMode %100 LocalSize 1 1 1
OpDecorate %5 Block
OpMemberDecorate %5 0 Offset 0
OpMemberDecorate %5 1 Offset 4
OpDecorate %1000 DescriptorSet 0
OpDecorate %1000 Binding 0
OpDecorate %109 NoContraction
%1 = OpTypeVoid
%2 = OpTypeFunction %1
%3 = OpTypeFloat 32
%4 = OpTypeInt 32 1
%5 = OpTypeStruct %3 %3
%6 = OpTypePointer StorageBuffer %5
%7 = OpTypePointer StorageBuffer %3
%8 = OpConstant %4 0
%9 = OpConstant %4 1
%11 = OpConstant %3 1
%12 = OpConstant %3 2
%13 = OpConstant %4 7
%1000 = OpVariable %6 StorageBuffer
%100 = OpFunction %1 None %2
%101 = OpLabel
%102 = OpAccessChain %7 %1000 %8
%103 = OpAccessChain %7 %1000 %9
%104 = OpLoad %3 %102
%105 = OpConvertSToF %3 %13
%106 = OpFMul %3 %104 %11
%107 = OpFSub %3 %106 %12
%108 = OpExtInst %3 %14 Fma %107 %11 %12
%109 = OpFAdd %3 %108 %12
%110 = OpFAdd %3 %105 %12
OpStore %103 %109
OpReturn
OpFunctionEnd
)";

// The same module without any `NoContraction`: the pass must be a no-op.
constexpr std::string_view no_contraction_absent_module = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %100 "main" %1000
OpExecutionMode %100 LocalSize 1 1 1
OpDecorate %5 Block
OpMemberDecorate %5 0 Offset 0
OpDecorate %1000 DescriptorSet 0
OpDecorate %1000 Binding 0
%1 = OpTypeVoid
%2 = OpTypeFunction %1
%3 = OpTypeFloat 32
%4 = OpTypeInt 32 1
%5 = OpTypeStruct %3
%6 = OpTypePointer StorageBuffer %5
%7 = OpTypePointer StorageBuffer %3
%8 = OpConstant %4 0
%11 = OpConstant %3 1
%12 = OpConstant %3 2
%1000 = OpVariable %6 StorageBuffer
%100 = OpFunction %1 None %2
%101 = OpLabel
%102 = OpAccessChain %7 %1000 %8
%104 = OpLoad %3 %102
%106 = OpFMul %3 %104 %11
%107 = OpFAdd %3 %106 %12
OpStore %102 %107
OpReturn
OpFunctionEnd
)";

// The decoration-manager helpers under test. %40 and %41 are floating-point
// sources, %43 is an integer source and %44 is a strict-precision float source.
constexpr std::string_view fp_decoration_probe_module = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %100 "main"
OpExecutionMode %100 LocalSize 1 1 1
OpDecorate %40 NoContraction
OpDecorate %40 RelaxedPrecision
OpDecorate %41 RelaxedPrecision
%1 = OpTypeVoid
%2 = OpTypeFunction %1
%3 = OpTypeFloat 32
%4 = OpTypeInt 32 1
%5 = OpTypeVector %3 4
%6 = OpTypeMatrix %5 4
%7 = OpTypeVector %4 2
%30 = OpConstant %3 1
%31 = OpConstant %4 1
%100 = OpFunction %1 None %2
%101 = OpLabel
%40 = OpFMul %3 %30 %30
%41 = OpFAdd %3 %30 %30
%42 = OpFMul %3 %30 %30
%43 = OpIAdd %4 %31 %31
%44 = OpFSub %3 %30 %30
OpReturn
OpFunctionEnd
)";


// ---------------------------------------------------------------------------
// W1.3 GVNHoist harness (B02)
// ---------------------------------------------------------------------------

// Counts the instructions with |opcode| in a binary module.
[[nodiscard]] size_t count_opcodes(const std::vector<uint32_t> &words,
                                   spv::Op opcode) {
    size_t count = 0u;
    for (size_t offset = 5u; offset < words.size();) {
        auto word_count = static_cast<size_t>(words[offset] >> 16u);
        if (word_count == 0u || word_count > words.size() - offset) { break; }
        if (static_cast<spv::Op>(words[offset] & 0xffffu) == opcode) { ++count; }
        offset += word_count;
    }
    return count;
}

[[nodiscard]] std::string substitute(std::string text,
                                     std::string_view placeholder,
                                     std::string_view replacement) {
    auto offset = text.find(placeholder.data(), 0u, placeholder.size());
    expect(offset != std::string::npos)
        << "the fixture template must contain its placeholder";
    if (offset != std::string::npos) {
        text.replace(offset, placeholder.size(), replacement.data(),
                     replacement.size());
    }
    return text;
}

// A structured diamond whose header loads an int flag (%103), a float input
// (%105) and the float output pointer (%106). Every GVNHoist case below supplies
// only the two arm bodies, so the fixture cannot drift from the expectation.
constexpr std::string_view gvn_hoist_diamond_template = R"(
OpCapability Shader
$extra_capabilities
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %100 "main" %1000
OpExecutionMode %100 LocalSize 1 1 1
OpDecorate %14 Block
OpMemberDecorate %14 0 Offset 0
OpMemberDecorate %14 1 Offset 4
OpMemberDecorate %14 2 Offset 8
OpDecorate %1000 DescriptorSet 0
OpDecorate %1000 Binding 0
$extra_decorations
%1 = OpTypeVoid
%2 = OpTypeFunction %1
%3 = OpTypeInt 32 1
%4 = OpTypeFloat 32
%5 = OpTypeBool
%6 = OpConstant %3 0
%7 = OpConstant %3 1
%8 = OpConstant %3 2
%9 = OpConstant %3 4
%11 = OpConstant %4 2
%12 = OpConstant %3 3
%13 = OpConstant %3 264
%14 = OpTypeStruct %3 %4 %4
%15 = OpTypePointer StorageBuffer %14
%16 = OpTypePointer StorageBuffer %3
%17 = OpTypePointer StorageBuffer %4
$extra_types
%1000 = OpVariable %15 StorageBuffer
%100 = OpFunction %1 None %2
%101 = OpLabel
%102 = OpAccessChain %16 %1000 %6
%103 = OpLoad %3 %102
%104 = OpAccessChain %17 %1000 %7
%105 = OpLoad %4 %104
%106 = OpAccessChain %17 %1000 %8
%107 = OpINotEqual %5 %103 %6
$extra_header
OpSelectionMerge %110 None
OpBranchConditional %107 %111 %112
%111 = OpLabel
$body_then
OpBranch %110
%112 = OpLabel
$body_else
OpBranch %110
%110 = OpLabel
OpReturn
OpFunctionEnd
$extra_functions
)";

[[nodiscard]] std::string make_gvn_hoist_module(
    std::string_view body_then, std::string_view body_else,
    std::string_view extra_decorations = {},
    std::string_view extra_types = {},
    std::string_view extra_capabilities = {},
    std::string_view extra_header = {},
    std::string_view extra_functions = {}) {
    auto text = substitute(std::string{gvn_hoist_diamond_template},
                           "$extra_capabilities", extra_capabilities);
    text = substitute(std::move(text), "$extra_decorations", extra_decorations);
    text = substitute(std::move(text), "$extra_types", extra_types);
    text = substitute(std::move(text), "$body_then", body_then);
    text = substitute(std::move(text), "$body_else", body_else);
    text = substitute(std::move(text), "$extra_header", extra_header);
    text = substitute(std::move(text), "$extra_functions", extra_functions);
    return text;
}

// The pure-ALU diamond: both arms compute the same product and the same sum.
constexpr std::string_view gvn_alu_body_then = R"(
%120 = OpFMul %4 %105 %105
%121 = OpFAdd %4 %120 %11
OpStore %106 %121
)";

constexpr std::string_view gvn_alu_body_else = R"(
%122 = OpFMul %4 %105 %105
%123 = OpFAdd %4 %122 %11
OpStore %106 %123
)";

// The module `gvn_alu_body_*` must become: the two pure instructions move into the
// header (just before the `OpSelectionMerge`) and the second copy disappears, so
// both arms keep only their store.
constexpr std::string_view gvn_alu_expected_then = R"(
OpStore %106 %121
)";

constexpr std::string_view gvn_alu_expected_else = R"(
OpStore %106 %121
)";

constexpr std::string_view gvn_alu_expected_header = R"(
%120 = OpFMul %4 %105 %105
%121 = OpFAdd %4 %120 %11
)";


// ---------------------------------------------------------------------------
// W1.4 LoadStoreMotion harness (B03)
// ---------------------------------------------------------------------------

// A structured diamond over one StorageBuffer block of
//   { int flag, float in, float out }.
// `%104` is the access chain of `in` and `%106` the access chain of `out`, both
// defined in the header. The arms and the merge block are supplied by the test.
constexpr std::string_view lsm_diamond_template = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %100 "main" %1000
OpExecutionMode %100 LocalSize 1 1 1
OpDecorate %14 Block
OpMemberDecorate %14 0 Offset 0
OpMemberDecorate %14 1 Offset 4
OpMemberDecorate %14 2 Offset 8
OpDecorate %1000 DescriptorSet 0
OpDecorate %1000 Binding 0
$extra_decorations
%1 = OpTypeVoid
%2 = OpTypeFunction %1
%3 = OpTypeInt 32 1
%4 = OpTypeFloat 32
%5 = OpTypeBool
%6 = OpConstant %3 0
%7 = OpConstant %3 1
%8 = OpConstant %3 2
%9 = OpConstant %3 4
%10 = OpConstant %4 1
%11 = OpConstant %4 2
%12 = OpConstant %3 3
%14 = OpTypeStruct %3 %4 %4
%15 = OpTypePointer StorageBuffer %14
%16 = OpTypePointer StorageBuffer %3
%17 = OpTypePointer StorageBuffer %4
$extra_types
%1000 = OpVariable %15 StorageBuffer
%100 = OpFunction %1 None %2
%101 = OpLabel
%102 = OpAccessChain %16 %1000 %6
%103 = OpLoad %3 %102
%104 = OpAccessChain %17 %1000 %7
%105 = OpLoad %4 %104
%106 = OpAccessChain %17 %1000 %8
%107 = OpINotEqual %5 %103 %6
$extra_header
OpSelectionMerge %110 None
OpBranchConditional %107 %111 %112
%111 = OpLabel
$body_then
OpBranch %110
%112 = OpLabel
$body_else
OpBranch %110
%110 = OpLabel
$body_merge
OpReturn
OpFunctionEnd
)";

[[nodiscard]] std::string make_lsm_module(std::string_view body_then,
                                          std::string_view body_else,
                                          std::string_view body_merge,
                                          std::string_view extra_decorations = {},
                                          std::string_view extra_types = {},
                                          std::string_view extra_header = {}) {
    auto text = substitute(std::string{lsm_diamond_template},
                           "$extra_decorations", extra_decorations);
    text = substitute(std::move(text), "$extra_types", extra_types);
    text = substitute(std::move(text), "$extra_header", extra_header);
    text = substitute(std::move(text), "$body_then", body_then);
    text = substitute(std::move(text), "$body_else", body_else);
    text = substitute(std::move(text), "$body_merge", body_merge);
    return text;
}

// Two `Aliased` StorageBuffer views over the same layout plus one flag block.
// A store through `%104` and a load through `%105` may touch the same bytes.
constexpr std::string_view lsm_aliased_template = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %100 "main" %1000 %1001 %1002
OpExecutionMode %100 LocalSize 1 1 1
OpDecorate %14 Block
OpMemberDecorate %14 0 Offset 0
OpDecorate %20 Block
OpMemberDecorate %20 0 Offset 0
OpDecorate %1000 DescriptorSet 0
OpDecorate %1000 Binding 0
OpDecorate %1000 Aliased
OpDecorate %1001 DescriptorSet 0
OpDecorate %1001 Binding 1
OpDecorate %1001 Aliased
OpDecorate %1002 DescriptorSet 0
OpDecorate %1002 Binding 2
%1 = OpTypeVoid
%2 = OpTypeFunction %1
%3 = OpTypeInt 32 1
%4 = OpTypeFloat 32
%5 = OpTypeBool
%6 = OpConstant %3 0
%9 = OpConstant %4 1
%10 = OpConstant %4 2
%14 = OpTypeStruct %4
%15 = OpTypePointer StorageBuffer %14
%16 = OpTypePointer StorageBuffer %4
%20 = OpTypeStruct %3
%21 = OpTypePointer StorageBuffer %20
%22 = OpTypePointer StorageBuffer %3
%1000 = OpVariable %15 StorageBuffer
%1001 = OpVariable %15 StorageBuffer
%1002 = OpVariable %21 StorageBuffer
%100 = OpFunction %1 None %2
%101 = OpLabel
%102 = OpAccessChain %22 %1002 %6
%103 = OpLoad %3 %102
%104 = OpAccessChain %16 %1000 %6
%105 = OpAccessChain %16 %1001 %6
%107 = OpINotEqual %5 %103 %6
OpSelectionMerge %110 None
OpBranchConditional %107 %111 %112
%111 = OpLabel
$body_then
OpBranch %110
%112 = OpLabel
$body_else
OpBranch %110
%110 = OpLabel
$body_merge
OpReturn
OpFunctionEnd
)";

[[nodiscard]] std::string make_lsm_aliased_module(
    std::string_view body_then, std::string_view body_else,
    std::string_view body_merge) {
    auto text = substitute(std::string{lsm_aliased_template}, "$body_then",
                           body_then);
    text = substitute(std::move(text), "$body_else", body_else);
    text = substitute(std::move(text), "$body_merge", body_merge);
    return text;
}

// A block of { int flag, float[2] data, float out } for the dynamic-index case.
constexpr std::string_view lsm_dynamic_index_module = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %100 "main" %1000
OpExecutionMode %100 LocalSize 1 1 1
OpDecorate %14 Block
OpMemberDecorate %14 0 Offset 0
OpMemberDecorate %14 1 Offset 4
OpMemberDecorate %14 2 Offset 12
OpDecorate %18 ArrayStride 4
OpDecorate %1000 DescriptorSet 0
OpDecorate %1000 Binding 0
%1 = OpTypeVoid
%2 = OpTypeFunction %1
%3 = OpTypeInt 32 1
%4 = OpTypeFloat 32
%5 = OpTypeBool
%6 = OpConstant %3 0
%7 = OpConstant %3 1
%8 = OpConstant %3 2
%9 = OpConstant %3 4
%10 = OpConstant %4 1
%11 = OpConstant %4 2
%18 = OpTypeArray %4 %8
%14 = OpTypeStruct %3 %18 %4
%15 = OpTypePointer StorageBuffer %14
%16 = OpTypePointer StorageBuffer %3
%17 = OpTypePointer StorageBuffer %4
%1000 = OpVariable %15 StorageBuffer
%100 = OpFunction %1 None %2
%101 = OpLabel
%102 = OpAccessChain %16 %1000 %6
%103 = OpLoad %3 %102
%108 = OpAccessChain %17 %1000 %7 %6
%107 = OpINotEqual %5 %103 %6
OpSelectionMerge %110 None
OpBranchConditional %107 %111 %112
%111 = OpLabel
%120 = OpAccessChain %17 %1000 %7 %103
OpStore %120 %10
%121 = OpLoad %4 %108
OpBranch %110
%112 = OpLabel
%122 = OpAccessChain %17 %1000 %7 %103
OpStore %122 %11
%123 = OpLoad %4 %108
OpBranch %110
%110 = OpLabel
OpReturn
OpFunctionEnd
)";

}// namespace

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char **>(argv));

    // --- 1. the transforming case, exact IR -------------------------------
    "strip_dead_prototypes_removes_unused_declaration_exact_ir"_test = [] {
        // The dead-declaration fixture needs `OpCapability Linkage`, which no
        // Vulkan 1.2 module may declare; see `declaration_env`.
        auto outcome = run_pass<spvtools::opt::StripDeadPrototypesPass>(
            dead_declaration_module, declaration_env, dead_declaration_id);
        expect_status(outcome, Pass::Status::SuccessWithChange,
                      "an unused declaration must be stripped");
        expect_preserved_contract(outcome);
        expect_ir(outcome.words, dead_declaration_module_expected,
                  declaration_env,
                  "the stripped module must match the expected module exactly");
        // The OpName and the LinkageAttributes decoration on the dead id must
        // be gone with it, and the def-use analysis must not still know the id.
        auto ir = normalize_ir(disassemble(outcome.words, declaration_env));
        expect(ir.find("dead_proto") == std::string::npos)
            << "the dead declaration's OpName and decoration must be removed:\n"
            << ir;
        expect(ir.find("LinkageAttributes") == std::string::npos) << ir;
        expect(eq(outcome.probe_users, 0u))
            << "no user of the removed declaration may survive";
        expect(!outcome.probe_defined)
            << "the removed declaration must no longer be defined";
        // The shared OpTypeFunction is still used by the entry point.
        expect(ir.find("OpTypeFunction") != std::string::npos) << ir;
    };

    // --- 2. the canonical module is untouched -----------------------------
    "strip_dead_prototypes_keeps_canonical_module_unchanged"_test = [] {
        // (a) The output of case 1 is the pass's own fixed point.
        auto stripped = run_pass<spvtools::opt::StripDeadPrototypesPass>(
            dead_declaration_module, declaration_env);
        expect_status(stripped, Pass::Status::SuccessWithChange,
                      "the fixture must be transformed once");
        spvtools::opt::StripDeadPrototypesPass again_pass;
        auto again = run_pass(again_pass, stripped.words, declaration_env);
        expect_status(again, Pass::Status::SuccessWithoutChange,
                      "the stripped module is the pass's fixed point");
        expect_preserved_contract(again);
        expect(again.words == stripped.words)
            << "the fixed point must return byte-identical words";

        // (b) A module that never had a prototype is byte-identical, in the
        // shipping environment.
        auto canonical = assemble_words(canonical_module, vulkan_env);
        auto outcome = run_pass<spvtools::opt::StripDeadPrototypesPass>(
            canonical_module, vulkan_env);
        expect_status(outcome, Pass::Status::SuccessWithoutChange,
                      "a canonical module must not change");
        expect_preserved_contract(outcome);
        expect(outcome.words == canonical)
            << "a canonical module must stay byte-identical";
        expect_ir(outcome.words, canonical_module, vulkan_env,
                  "a canonical module must keep its exact IR");
    };

    // --- 3. a called declaration is live ----------------------------------
    "strip_dead_prototypes_preserves_called_declaration"_test = [] {
        auto original = assemble_words(called_declaration_module, declaration_env);
        auto outcome = run_pass<spvtools::opt::StripDeadPrototypesPass>(
            called_declaration_module, declaration_env, dead_declaration_id);
        expect_status(outcome, Pass::Status::SuccessWithoutChange,
                      "a called declaration must be preserved");
        expect_preserved_contract(outcome);
        expect(outcome.words == original)
            << "the module must stay byte-identical";
        expect(outcome.probe_defined)
            << "the called declaration must still be defined";
        expect(outcome.probe_users > 0u)
            << "the OpFunctionCall must still be a user";
        auto ir = normalize_ir(disassemble(outcome.words, declaration_env));
        expect(ir.find("OpFunctionCall") != std::string::npos) << ir;
        expect(ir.find("LinkageAttributes") != std::string::npos) << ir;
    };

    // --- 4. an unreachable definition is not a prototype ------------------
    "strip_dead_prototypes_preserves_defined_unused_function"_test = [] {
        auto original =
            assemble_words(defined_unused_function_module, vulkan_env);
        auto outcome = run_pass<spvtools::opt::StripDeadPrototypesPass>(
            defined_unused_function_module, vulkan_env, 20u);
        expect_status(outcome, Pass::Status::SuccessWithoutChange,
                      "a function definition is never a prototype");
        expect_preserved_contract(outcome);
        expect(outcome.words == original)
            << "an unreachable definition must stay byte-identical";
        expect(outcome.probe_defined)
            << "the unreachable definition must still be defined";
        expect(eq(outcome.probe_users, 0u))
            << "it really is unreachable, so it has no user";
        auto ir = normalize_ir(disassemble(outcome.words, vulkan_env));
        expect(eq(count_lines_containing(ir, "= OpFunction "), 2u))
            << "both OpFunction bodies must survive:\n" << ir;
        expect(eq(count_lines_containing(ir, "OpLabel"), 2u)) << ir;
    };

    // --- 5. idempotence and determinism -----------------------------------
    "strip_dead_prototypes_is_idempotent_and_deterministic"_test = [] {
        auto first = run_pass<spvtools::opt::StripDeadPrototypesPass>(
            dead_declaration_module, declaration_env);
        expect_status(first, Pass::Status::SuccessWithChange,
                      "the fixture must be transformed once");
        expect_preserved_contract(first);

        spvtools::opt::StripDeadPrototypesPass second_pass;
        auto second = run_pass(second_pass, first.words, declaration_env);
        expect_status(second, Pass::Status::SuccessWithoutChange,
                      "the second run must be a no-op");
        expect_preserved_contract(second);
        expect(second.words == first.words)
            << "the second run must return byte-identical words";

        // Two independent runs from the same input must agree (R9).
        auto third = run_pass<spvtools::opt::StripDeadPrototypesPass>(
            dead_declaration_module, declaration_env);
        expect_status(third, Pass::Status::SuccessWithChange,
                      "a fresh run must transform again");
        expect(third.words == first.words)
            << "two fresh runs must produce byte-identical words";
    };

    // --- 6. the CLI flag reaches the same pass ----------------------------
    "strip_dead_prototypes_via_cli_flag"_test = [] {
        std::string diagnostics;
        spvtools::Optimizer optimizer{declaration_env};
        optimizer.SetMessageConsumer(
            [&diagnostics](spv_message_level_t, const char *, const spv_position_t &,
                           const char *message) {
                append_message(diagnostics, message);
            });
        expect(optimizer.RegisterPassesFromFlags({"--strip-dead-prototypes"}))
            << "`--strip-dead-prototypes` must be a registered flag";
        // A misspelled flag is still rejected, so the assertion above proves
        // the new name is what registered the pass.
        spvtools::Optimizer unknown{declaration_env};
        unknown.SetMessageConsumer(
            [](spv_message_level_t, const char *, const spv_position_t &,
               const char *) {});
        expect(!unknown.RegisterPassesFromFlags({"--strip-dead-prototype"}))
            << "an unknown flag must still fail registration";

        auto input = assemble_words(dead_declaration_module, declaration_env);
        expect_fixture_valid(input, declaration_env);
        std::vector<uint32_t> output;
        expect(optimizer.Run(input.data(), input.size(), &output))
            << "the CLI-flag pipeline must succeed:\n" << diagnostics;
        expect_ir(output, dead_declaration_module_expected, declaration_env,
                  "the CLI flag must strip the same declaration");
        std::string validation_diagnostics;
        expect(validates(output, declaration_env, &validation_diagnostics))
            << validation_diagnostics;
        expect(output.size() < input.size())
            << "the CLI flag must actually remove the declaration";
    };

    // --- 7. A17: QueryAlias identity, access chains, copy/bitcast -----------
    "mem_dependence_query_alias_identity_and_chains"_test = [] {
        using spvtools::opt::AliasResult;
        auto ctx = build_context(alias_analysis_module, vulkan_env);
        expect(ctx != nullptr);
        if (!ctx) { return; }

        expect_alias(200u, 200u, AliasResult::MustAlias, ctx.get(),
                     "the same pointer id must must-alias");
        expect_alias(200u, 202u, AliasResult::MustAlias, ctx.get(),
                     "two structurally identical access chains must must-alias");
        expect_alias(307u, 306u, AliasResult::MustAlias, ctx.get(),
                     "a flat access chain and its nested spelling must "
                     "must-alias");
        auto punned = build_context_unchecked(alias_punning_module, declaration_env);
        expect(punned != nullptr);
        if (punned) {
            expect_alias(311u, 302u, AliasResult::MustAlias, punned.get(),
                         "OpCopyObject must be peeled");
            expect_alias(312u, 302u, AliasResult::MayAlias, punned.get(),
                         "a pointer that crossed an OpBitcast may alias");
        }
        expect_alias(300u, 302u, AliasResult::MayAlias, ctx.get(),
                     "a whole aggregate and one of its members may alias");
        expect_alias(309u, 307u, AliasResult::MayAlias, ctx.get(),
                     "a dynamic array index may alias any constant index");

        // Unknown roots are always MayAlias.
        expect_alias(310u, 302u, AliasResult::MayAlias, ctx.get(),
                     "an OpUndef root is unknown");
        expect_alias(0u, 302u, AliasResult::MayAlias, ctx.get(),
                     "a null pointer id is unknown");
    };

    // --- 8. A17: storage-class and base-variable rules ----------------------
    "mem_dependence_query_alias_storage_classes"_test = [] {
        using spvtools::opt::AliasResult;
        auto ctx = build_context(alias_analysis_module, vulkan_env);
        expect(ctx != nullptr);
        if (!ctx) { return; }

        expect_alias(302u, 200u, AliasResult::NoAlias, ctx.get(),
                     "Function and StorageBuffer storage classes are disjoint");
        expect_alias(209u, 200u, AliasResult::NoAlias, ctx.get(),
                     "Workgroup and StorageBuffer storage classes are disjoint");
        expect_alias(302u, 321u, AliasResult::NoAlias, ctx.get(),
                     "two distinct Function variables are disjoint");
        expect_alias(208u, 211u, AliasResult::NoAlias, ctx.get(),
                     "two distinct Private variables are disjoint");
        expect_alias(209u, 210u, AliasResult::NoAlias, ctx.get(),
                     "two distinct Workgroup variables are disjoint");
        expect_alias(1051u, 1052u, AliasResult::MayAlias, ctx.get(),
                     "two pointer function parameters may alias");
    };

    // --- 9. A17: buffer decorations ---------------------------------------
    "mem_dependence_query_alias_buffer_decorations"_test = [] {
        using spvtools::opt::AliasResult;
        auto ctx = build_context(alias_analysis_module, vulkan_env);
        expect(ctx != nullptr);
        if (!ctx) { return; }

        expect(spvtools::opt::IsAliasedVariable(1002u, ctx.get()));
        expect(!spvtools::opt::IsAliasedVariable(1000u, ctx.get()));

        expect_alias(200u, 203u, AliasResult::MayAlias, ctx.get(),
                     "a buffer without Restrict may alias another buffer");
        expect_alias(203u, 213u, AliasResult::NoAlias, ctx.get(),
                     "two Restrict buffers are disjoint");
        expect_alias(203u, 204u, AliasResult::MayAlias, ctx.get(),
                     "an Aliased buffer may alias a Restrict buffer");
        expect_alias(205u, 214u, AliasResult::NoAlias, ctx.get(),
                     "two NonWritable buffers cannot alias observably");
        auto buffer_block =
            build_context(alias_buffer_block_module, declaration_env);
        expect(buffer_block != nullptr);
        if (buffer_block) {
            expect_alias(206u, 215u, AliasResult::NoAlias, buffer_block.get(),
                         "a Block UBO and a BufferBlock SSBO are disjoint");
        }

        expect(spvtools::opt::IsNonWritableBuffer(1003u, ctx.get()))
            << "a buffer whose only member is NonWritable is read-only";
        expect(spvtools::opt::IsNonWritableBuffer(1011u, ctx.get()));
        expect(spvtools::opt::IsNonWritableBuffer(1005u, ctx.get()))
            << "a Block-decorated Uniform variable is a read-only UBO";
        expect(!spvtools::opt::IsNonWritableBuffer(1000u, ctx.get()));
        expect(!spvtools::opt::IsNonWritableBuffer(1006u, ctx.get()));
        expect(!spvtools::opt::IsNonWritableBuffer(0u, ctx.get()));
    };

    // --- 10. A17: struct/array member separation ---------------------------
    "mem_dependence_query_alias_struct_and_array_members"_test = [] {
        using spvtools::opt::AliasResult;
        auto ctx = build_context(alias_analysis_module, vulkan_env);
        expect(ctx != nullptr);
        if (!ctx) { return; }

        // `%10` is a Block with Offset 0/4/8 and 4-byte members, so members 0
        // and 1 do not overlap.
        expect_alias(200u, 201u, AliasResult::NoAlias, ctx.get(),
                     "two non-overlapping Offset members are disjoint");
        // `%40` is a Function-storage struct without Offset decorations, so two
        // distinct members are still disjoint.
        expect_alias(302u, 303u, AliasResult::NoAlias, ctx.get(),
                     "two members of an undecorated local struct are disjoint");
        // `%43` is a local array[2] of `%40` with no ArrayStride.
        expect_alias(307u, 308u, AliasResult::NoAlias, ctx.get(),
                     "distinct constant array indices are disjoint");

        auto overlap = build_context(alias_overlap_module, overlap_env);
        expect(overlap != nullptr);
        if (!overlap) { return; }
        expect_alias(220u, 221u, AliasResult::MayAlias, overlap.get(),
                     "two members sharing an Offset may overlap");
    };

    // --- 11. A17: DecomposePointer ---------------------------------------
    "mem_dependence_decompose_pointer"_test = [] {
        auto ctx = build_context(alias_analysis_module, vulkan_env);
        expect(ctx != nullptr);
        if (!ctx) { return; }

        auto buffer = spvtools::opt::DecomposePointer(200u, ctx.get());
        expect(buffer.base_var_id == 1000u);
        expect(buffer.storage_class == spv::StorageClass::StorageBuffer);
        expect(!buffer.crossed_bitcast);
        expect(eq(index_operand_count(&buffer), 1u));
        expect(buffer.index_ids.size() == 1u && buffer.index_ids[0] == 5u);

        auto local = spvtools::opt::DecomposePointer(307u, ctx.get());
        expect(local.base_var_id == 301u);
        expect(local.storage_class == spv::StorageClass::Function);
        expect(eq(index_operand_count(&local), 2u));

        auto punned = build_context_unchecked(alias_punning_module, declaration_env);
        expect(punned != nullptr);
        if (punned) {
            auto copied = spvtools::opt::DecomposePointer(311u, punned.get());
            expect(copied.base_var_id == 300u);
            expect(!copied.crossed_bitcast)
                << "OpCopyObject must not count as a type pun";

            auto bitcast = spvtools::opt::DecomposePointer(312u, punned.get());
            expect(bitcast.base_var_id == 300u);
            expect(bitcast.crossed_bitcast)
                << "crossing an OpBitcast must be recorded";
        }

        auto parameter = spvtools::opt::DecomposePointer(1051u, ctx.get());
        expect(parameter.base_var_id == 1051u);
        expect(parameter.storage_class == spv::StorageClass::Function);
        expect(parameter.index_ids.empty());

        expect(spvtools::opt::DecomposePointer(310u, ctx.get()).base_var_id == 0u)
            << "an OpUndef root is unknown";
        expect(spvtools::opt::DecomposePointer(0u, ctx.get()).base_var_id == 0u);
    };

    // --- 12. A17: volatile / coherent -------------------------------------
    "mem_dependence_volatile_and_coherent"_test = [] {
        auto ctx = build_context(alias_analysis_module, vulkan_env);
        expect(ctx != nullptr);
        if (!ctx) { return; }
        auto *def_use = ctx->get_def_use_mgr();

        // %400 is a plain OpLoad from a plain buffer.
        expect(!spvtools::opt::IsVolatileOrCoherentAccess(def_use->GetDef(400u),
                                                         ctx.get()));
        // %405 is a plain OpLoad from a buffer whose base variable is Coherent.
        expect(spvtools::opt::IsVolatileOrCoherentAccess(def_use->GetDef(406u),
                                                         ctx.get()))
            << "a Coherent variable makes every access through it observable";
        // %408 loads the Volatile-decorated member 2 of %10.
        expect(spvtools::opt::IsVolatileOrCoherentAccess(def_use->GetDef(408u),
                                                         ctx.get()))
            << "a Volatile-decorated member makes the access observable";

        // The Volatile memory operand on the store is found by scanning the
        // instruction that follows %404.
        const spvtools::opt::Instruction *volatile_store = nullptr;
        for (const auto *inst = def_use->GetDef(404u);
             inst != nullptr && inst->opcode() != spv::Op::OpReturn;
             inst = inst->NextNode()) {
            if (inst->opcode() == spv::Op::OpStore) { volatile_store = inst; }
        }
        expect(volatile_store != nullptr);
        expect(spvtools::opt::IsVolatileOrCoherentAccess(volatile_store,
                                                        ctx.get()))
            << "the Volatile memory access operand must be honoured";

        // Conservative defaults.
        expect(spvtools::opt::IsVolatileOrCoherentAccess(nullptr, ctx.get()));
        expect(spvtools::opt::IsVolatileOrCoherentAccess(def_use->GetDef(400u),
                                                         nullptr));

        // The Vulkan-memory-model scoping operands are observable accesses too.
        auto memory_model =
            build_context(vulkan_memory_model_module, vulkan_env);
        expect(memory_model != nullptr);
        if (!memory_model) { return; }
        auto *model_def_use = memory_model->get_def_use_mgr();
        expect(spvtools::opt::IsVolatileOrCoherentAccess(
            model_def_use->GetDef(103u), memory_model.get()))
            << "MakePointerVisible is an observable load";
        expect(spvtools::opt::IsVolatileOrCoherentAccess(
            model_def_use->GetDef(104u), memory_model.get()))
            << "NonPrivatePointer is an observable load";
        auto *available_store = model_def_use->GetDef(103u);
        expect(available_store != nullptr &&
               available_store->PreviousNode() != nullptr);
        if (available_store != nullptr &&
            available_store->PreviousNode() != nullptr) {
            expect(spvtools::opt::IsVolatileOrCoherentAccess(
                available_store->PreviousNode(), memory_model.get()))
                << "MakePointerAvailable is an observable store";
        }
        auto *plain_store = model_def_use->GetDef(104u) == nullptr
                               ? nullptr
                               : model_def_use->GetDef(104u)->NextNode();
        expect(plain_store != nullptr);
        if (plain_store != nullptr) {
            expect(!spvtools::opt::IsVolatileOrCoherentAccess(
                plain_store, memory_model.get()))
                << "a plain store stays plain";
        }
    };

    // --- 13. A17: HasMemoryHazardBetween ----------------------------------
    "mem_dependence_hazard_scan"_test = [] {
        auto ctx = build_context(alias_analysis_module, vulkan_env);
        expect(ctx != nullptr);
        if (!ctx) { return; }
        auto *def_use = ctx->get_def_use_mgr();

        auto hazard = [&](const spvtools::opt::Instruction *from,
                          const spvtools::opt::Instruction *to, uint32_t ptr,
                          bool loads) {
            return spvtools::opt::HasMemoryHazardBetween(from, to, ptr, loads,
                                                         ctx.get());
        };
        // The store immediately preceding `load_id`.
        auto store_before = [&](uint32_t load_id)
            -> const spvtools::opt::Instruction * {
            const auto *load = def_use->GetDef(load_id);
            if (load == nullptr) { return nullptr; }
            const auto *previous = load->PreviousNode();
            if (previous == nullptr || previous->opcode() != spv::Op::OpStore) {
                return nullptr;
            }
            return previous;
        };
        // The first load strictly after `from_id`, stopping at `OpReturn`.
        auto first_load_after = [&](uint32_t from_id)
            -> const spvtools::opt::Instruction * {
            const auto *from = def_use->GetDef(from_id);
            if (from == nullptr) { return nullptr; }
            for (const auto *inst = from->NextNode(); inst != nullptr;
                 inst = inst->NextNode()) {
                if (inst->opcode() == spv::Op::OpLoad) { return inst; }
                if (inst->opcode() == spv::Op::OpReturn) { return nullptr; }
            }
            return nullptr;
        };

        // Body order: store %200 ; %400 = load %200 ; store %201 ;
        //             %401 = load %200 ; OpControlBarrier ; %402 = load %200 ;
        //             OpMemoryBarrier ; %403 = load %200 ; call ; %404 = load ;
        //             volatile store %200 ; volatile load %200 ; ...
        const auto *store_200 = store_before(400u);
        const auto *store_201 = store_before(401u);
        const auto *load_200 = def_use->GetDef(400u);
        const auto *second_load_200 = def_use->GetDef(401u);
        expect(store_200 != nullptr && store_201 != nullptr &&
               load_200 != nullptr && second_load_200 != nullptr);
        if (store_200 == nullptr || store_201 == nullptr ||
            load_200 == nullptr || second_load_200 == nullptr) {
            return;
        }

        expect(hazard(store_200, load_200, 200u, false))
            << "an aliasing OpStore is a hazard";
        expect(hazard(store_200, load_200, 200u, true))
            << "an aliasing OpStore is a hazard for reads too";
        expect(!hazard(store_201, second_load_200, 200u, false))
            << "a NoAlias OpStore is not a hazard";
        expect(!hazard(load_200, second_load_200, 200u, false))
            << "an aliasing OpLoad is not a hazard while only writes matter";
        expect(hazard(load_200, second_load_200, 200u, true))
            << "an aliasing OpLoad is a hazard while reads matter";
        expect(!hazard(load_200, second_load_200, 302u, true))
            << "a NoAlias OpLoad is not a hazard";

        // Barriers and calls end the straight-line region.
        const auto *after_barrier = first_load_after(401u);
        expect(after_barrier != nullptr);
        if (after_barrier != nullptr) {
            expect(hazard(second_load_200, after_barrier, 201u, false))
                << "OpControlBarrier is a hazard";
        }
        const auto *after_memory_barrier = first_load_after(402u);
        expect(after_memory_barrier != nullptr);
        if (after_memory_barrier != nullptr) {
            expect(hazard(def_use->GetDef(402u), after_memory_barrier, 201u,
                          false))
                << "OpMemoryBarrier is a hazard";
        }
        const auto *after_call = first_load_after(403u);
        expect(after_call != nullptr);
        if (after_call != nullptr) {
            expect(hazard(def_use->GetDef(403u), after_call, 201u, false))
                << "OpFunctionCall is a hazard";
        }

        // A volatile access is a hazard even for a NoAlias pointer.
        const auto *volatile_store = store_before(405u);
        expect(volatile_store != nullptr);
        if (volatile_store != nullptr) {
            expect(hazard(volatile_store, def_use->GetDef(405u), 201u, false))
                << "a Volatile store is a hazard even for a NoAlias pointer";
        }
        expect(hazard(def_use->GetDef(406u), def_use->GetDef(407u), 201u, false))
            << "a Coherent load is a hazard even for a NoAlias pointer";
    };

    // --- 14. A18: NoContraction propagates backwards ----------------------
    "propagate_no_contraction_backward_transitive"_test = [] {
        auto input = assemble_words(no_contraction_chain_module, vulkan_env);
        expect_fixture_valid(input, vulkan_env);
        expect(decorated_targets(input, spv::Decoration::NoContraction) ==
               std::vector<uint32_t>{109u})
            << "the fixture must start with exactly one NoContraction";

        auto outcome = run_pass<spvtools::opt::PropagateNoContractionPass>(
            no_contraction_chain_module, vulkan_env);
        expect_status(outcome, Pass::Status::SuccessWithChange,
                      "a NoContraction seed must pull the decoration backwards");
        expect_preserved_contract(outcome);
        // %106 = OpFMul, %107 = OpFSub, %108 = GLSL.std.450 Fma, %109 = OpFAdd.
        // %104 = OpLoad and %105 = OpConvertSToF stop the walk, and %110 is a
        // sibling consumer that is not part of the decorated expression.
        expect(decorated_targets(outcome.words,
                                 spv::Decoration::NoContraction) ==
               (std::vector<uint32_t>{106u, 107u, 108u, 109u}))
            << "the whole arithmetic chain must be decorated:\n"
            << normalize_ir(disassemble(outcome.words, vulkan_env));

        // Idempotence: the fixed point is a no-op with identical bytes.
        spvtools::opt::PropagateNoContractionPass again_pass;
        auto again = run_pass(again_pass, outcome.words, vulkan_env);
        expect_status(again, Pass::Status::SuccessWithoutChange,
                      "the propagated module is the pass's fixed point");
        expect_preserved_contract(again);
        expect(again.words == outcome.words)
            << "the fixed point must return byte-identical words";

        // Determinism: a second fresh run agrees byte for byte.
        auto second = run_pass<spvtools::opt::PropagateNoContractionPass>(
            no_contraction_chain_module, vulkan_env);
        expect_status(second, Pass::Status::SuccessWithChange,
                      "a fresh run must transform again");
        expect(second.words == outcome.words)
            << "two fresh runs must produce byte-identical words";
    };

    // --- 15. A18: no seed means no change ---------------------------------
    "propagate_no_contraction_is_noop_without_seed"_test = [] {
        auto input = assemble_words(no_contraction_absent_module, vulkan_env);
        expect_fixture_valid(input, vulkan_env);
        expect(decorated_targets(input, spv::Decoration::NoContraction).empty());

        auto outcome = run_pass<spvtools::opt::PropagateNoContractionPass>(
            no_contraction_absent_module, vulkan_env);
        expect_status(outcome, Pass::Status::SuccessWithoutChange,
                      "a module without a NoContraction seed must not change");
        expect_preserved_contract(outcome);
        expect(outcome.words == input)
            << "a no-op run must return byte-identical words";
        expect(decorated_targets(outcome.words, spv::Decoration::NoContraction)
                   .empty())
            << "no decoration may appear out of nowhere";
    };

    // --- 16. A18: the CLI flag reaches the same pass ----------------------
    "propagate_no_contraction_via_cli_flag"_test = [] {
        std::string diagnostics;
        spvtools::Optimizer optimizer{vulkan_env};
        optimizer.SetMessageConsumer(
            [&diagnostics](spv_message_level_t, const char *, const spv_position_t &,
                           const char *message) {
                append_message(diagnostics, message);
            });
        expect(optimizer.RegisterPassesFromFlags(
            {"--propagate-no-contraction"}))
            << "`--propagate-no-contraction` must be a registered flag";
        spvtools::Optimizer unknown{vulkan_env};
        unknown.SetMessageConsumer(
            [](spv_message_level_t, const char *, const spv_position_t &,
               const char *) {});
        expect(!unknown.RegisterPassesFromFlags({"--propagate-no-contract"}))
            << "an unknown flag must still fail registration";

        auto input = assemble_words(no_contraction_chain_module, vulkan_env);
        expect_fixture_valid(input, vulkan_env);
        std::vector<uint32_t> output;
        expect(optimizer.Run(input.data(), input.size(), &output))
            << "the CLI-flag pipeline must succeed:\n" << diagnostics;
        expect(decorated_targets(output, spv::Decoration::NoContraction) ==
               (std::vector<uint32_t>{106u, 107u, 108u, 109u}));
        std::string validation_diagnostics;
        expect(validates(output, vulkan_env, &validation_diagnostics))
            << validation_diagnostics;
    };

    // --- 17. A18: fp_decoration_util helpers ------------------------------
    "fp_decoration_util_reconcile_and_propagate"_test = [] {
        using namespace spvtools::opt;
        // (a) `ReconcileHoistedDecorations` unions NoContraction and intersects
        // RelaxedPrecision. Starting from a `kept` without any decoration, the
        // removed instruction's NoContraction must survive and the removed
        // instruction's missing RelaxedPrecision must win.
        {
            auto ctx = build_context(fp_decoration_probe_module, vulkan_env);
            expect(ctx != nullptr);
            if (!ctx) { return; }
            auto *def_use = ctx->get_def_use_mgr();
            auto *kept = def_use->GetDef(42u);
            const auto *removed = def_use->GetDef(40u);
            expect(kept != nullptr && removed != nullptr);
            if (kept == nullptr || removed == nullptr) { return; }
            expect(!HasNoContraction(ctx.get(), 42u));
            ReconcileHoistedDecorations(ctx.get(), kept, removed);
            expect(HasNoContraction(ctx.get(), 42u))
                << "NoContraction of the removed instruction must be kept";
        }
        // (b) A kept instruction that carries RelaxedPrecision loses it when the
        // removed instruction did not.
        {
            auto ctx = build_context(fp_decoration_probe_module, vulkan_env);
            expect(ctx != nullptr);
            if (!ctx) { return; }
            auto *def_use = ctx->get_def_use_mgr();
            auto *kept = def_use->GetDef(40u);
            const auto *removed = def_use->GetDef(43u);
            expect(kept != nullptr && removed != nullptr);
            if (kept == nullptr || removed == nullptr) { return; }
            expect(HasRelaxedPrecision(ctx.get(), 40u));
            ReconcileHoistedDecorations(ctx.get(), kept, removed);
            expect(!HasRelaxedPrecision(ctx.get(), 40u))
                << "RelaxedPrecision must be dropped when only one side has it";
            expect(HasNoContraction(ctx.get(), 40u))
                << "NoContraction must never be dropped";
        }
        // (c) `PropagateFPDecorations` adds both when every FP source agrees.
        {
            auto ctx = build_context(fp_decoration_probe_module, vulkan_env);
            expect(ctx != nullptr);
            if (!ctx) { return; }
            auto *def_use = ctx->get_def_use_mgr();
            auto *replacement = def_use->GetDef(42u);
            expect(replacement != nullptr);
            if (replacement == nullptr) { return; }
            PropagateFPDecorations(ctx.get(), replacement, {40u, 41u});
            expect(HasNoContraction(ctx.get(), 42u));
            expect(HasRelaxedPrecision(ctx.get(), 42u));
        }
        // (d) One strict-precision float source keeps the result precise.
        {
            auto ctx = build_context(fp_decoration_probe_module, vulkan_env);
            expect(ctx != nullptr);
            if (!ctx) { return; }
            auto *def_use = ctx->get_def_use_mgr();
            auto *replacement = def_use->GetDef(42u);
            expect(replacement != nullptr);
            if (replacement == nullptr) { return; }
            PropagateFPDecorations(ctx.get(), replacement, {40u, 44u});
            expect(HasNoContraction(ctx.get(), 42u));
            expect(!HasRelaxedPrecision(ctx.get(), 42u))
                << "a single strict float source must keep the result precise";
        }
        // (e) A non-floating-point source contributes nothing.
        {
            auto ctx = build_context(fp_decoration_probe_module, vulkan_env);
            expect(ctx != nullptr);
            if (!ctx) { return; }
            auto *def_use = ctx->get_def_use_mgr();
            auto *replacement = def_use->GetDef(42u);
            expect(replacement != nullptr);
            if (replacement == nullptr) { return; }
            PropagateFPDecorations(ctx.get(), replacement, {43u});
            expect(!HasNoContraction(ctx.get(), 42u));
            expect(!HasRelaxedPrecision(ctx.get(), 42u));
        }
        // (f) Vector/matrix-of-float detection.
        {
            auto ctx = build_context(fp_decoration_probe_module, vulkan_env);
            expect(ctx != nullptr);
            if (!ctx) { return; }
            expect(IsFloatingPointType(ctx.get(), 3u)) << "scalar float";
            expect(!IsFloatingPointType(ctx.get(), 4u)) << "scalar int";
            expect(IsFloatingPointType(ctx.get(), 5u)) << "vector of float";
            expect(IsFloatingPointType(ctx.get(), 6u)) << "matrix of float";
            expect(!IsFloatingPointType(ctx.get(), 7u)) << "vector of int";
            expect(!IsFloatingPointType(ctx.get(), 0u));
        }
    };


    // --- 18. B02: the pure-ALU diamond is hoisted, exact IR ---------------
    "gvn_hoist_pure_alu_diamond_exact_ir"_test = [] {
        auto fixture = make_gvn_hoist_module(gvn_alu_body_then,
                                             gvn_alu_body_else);
        auto outcome = run_pass<spvtools::opt::GVNHoistPass>(fixture, vulkan_env);
        expect_status(outcome, Pass::Status::SuccessWithChange,
                      "identical pure expressions must be hoisted");
        expect_preserved_contract(outcome);
        expect_ir(outcome.words,
                  make_gvn_hoist_module(gvn_alu_expected_then,
                                        gvn_alu_expected_else, {}, {}, {},
                                        gvn_alu_expected_header),
                  vulkan_env,
                  "the hoisted diamond must match the expected module exactly");
        expect(eq(count_opcodes(outcome.words, spv::Op::OpFMul), 1u))
            << "the duplicated product must be merged into one";
        expect(eq(count_opcodes(outcome.words, spv::Op::OpFAdd), 1u))
            << "the duplicated sum must be merged into one";

        // Idempotence: the hoisted module is the pass's fixed point.
        spvtools::opt::GVNHoistPass again_pass;
        auto again = run_pass(again_pass, outcome.words, vulkan_env);
        expect_status(again, Pass::Status::SuccessWithoutChange,
                      "the hoisted module is the pass's fixed point");
        expect_preserved_contract(again);
        expect(again.words == outcome.words)
            << "the fixed point must return byte-identical words";

        // Determinism (R9): a second fresh run agrees byte for byte.
        auto second = run_pass<spvtools::opt::GVNHoistPass>(fixture, vulkan_env);
        expect_status(second, Pass::Status::SuccessWithChange,
                      "a fresh run must transform again");
        expect(second.words == outcome.words)
            << "two fresh runs must produce byte-identical words";
    };

    // --- 19. B02: a literal operand is not an SSA id ----------------------
    "gvn_hoist_literal_operand_is_not_an_ssa_id"_test = [] {
        // `%3` is defined only in the merge block, so it does not dominate the
        // header. The composite-extract literal index `3` collides with it; a
        // pass that walked raw operand words instead of `ForEachInId` would
        // refuse to hoist.
        constexpr std::string_view fixture = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %100 "main" %1000
OpExecutionMode %100 LocalSize 1 1 1
OpDecorate %60 Block
OpMemberDecorate %60 0 Offset 0
OpMemberDecorate %60 1 Offset 16
OpDecorate %1000 DescriptorSet 0
OpDecorate %1000 Binding 0
%1 = OpTypeVoid
%2 = OpTypeFunction %1
%40 = OpTypeInt 32 1
%41 = OpTypeFloat 32
%42 = OpTypeBool
%4 = OpTypeVector %41 4
%5 = OpConstant %40 0
%6 = OpConstant %40 1
%60 = OpTypeStruct %40 %4
%61 = OpTypePointer StorageBuffer %60
%62 = OpTypePointer StorageBuffer %40
%63 = OpTypePointer StorageBuffer %4
%1000 = OpVariable %61 StorageBuffer
%100 = OpFunction %1 None %2
%101 = OpLabel
%102 = OpAccessChain %62 %1000 %5
%103 = OpLoad %40 %102
%104 = OpAccessChain %63 %1000 %6
%105 = OpLoad %4 %104
%107 = OpINotEqual %42 %103 %5
OpSelectionMerge %110 None
OpBranchConditional %107 %111 %112
%111 = OpLabel
%120 = OpCompositeExtract %41 %105 3
OpBranch %110
%112 = OpLabel
%121 = OpCompositeExtract %41 %105 3
OpBranch %110
%110 = OpLabel
%3 = OpIAdd %40 %103 %103
OpReturn
OpFunctionEnd
)";
        constexpr std::string_view expected = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %100 "main" %1000
OpExecutionMode %100 LocalSize 1 1 1
OpDecorate %60 Block
OpMemberDecorate %60 0 Offset 0
OpMemberDecorate %60 1 Offset 16
OpDecorate %1000 DescriptorSet 0
OpDecorate %1000 Binding 0
%1 = OpTypeVoid
%2 = OpTypeFunction %1
%40 = OpTypeInt 32 1
%41 = OpTypeFloat 32
%42 = OpTypeBool
%4 = OpTypeVector %41 4
%5 = OpConstant %40 0
%6 = OpConstant %40 1
%60 = OpTypeStruct %40 %4
%61 = OpTypePointer StorageBuffer %60
%62 = OpTypePointer StorageBuffer %40
%63 = OpTypePointer StorageBuffer %4
%1000 = OpVariable %61 StorageBuffer
%100 = OpFunction %1 None %2
%101 = OpLabel
%102 = OpAccessChain %62 %1000 %5
%103 = OpLoad %40 %102
%104 = OpAccessChain %63 %1000 %6
%105 = OpLoad %4 %104
%107 = OpINotEqual %42 %103 %5
%120 = OpCompositeExtract %41 %105 3
OpSelectionMerge %110 None
OpBranchConditional %107 %111 %112
%111 = OpLabel
OpBranch %110
%112 = OpLabel
OpBranch %110
%110 = OpLabel
%3 = OpIAdd %40 %103 %103
OpReturn
OpFunctionEnd
)";
        auto outcome = run_pass<spvtools::opt::GVNHoistPass>(fixture, vulkan_env);
        expect_status(outcome, Pass::Status::SuccessWithChange,
                      "a literal operand must not block hoisting");
        expect_preserved_contract(outcome);
        expect_ir(outcome.words, expected, vulkan_env,
                  "the literal-index diamond must match the expected module");
        expect(eq(count_opcodes(outcome.words, spv::Op::OpCompositeExtract), 1u));
    };

    // --- 20. B02: NoContraction must survive a one-sided hoist ------------
    "gvn_hoist_keeps_no_contraction_from_one_arm"_test = [] {
        auto fixture = make_gvn_hoist_module(
            gvn_alu_body_then, gvn_alu_body_else,
            "OpDecorate %120 NoContraction");
        auto input = assemble_words(fixture, vulkan_env);
        expect_fixture_valid(input, vulkan_env);
        expect(decorated_targets(input, spv::Decoration::NoContraction) ==
               std::vector<uint32_t>{120u});

        auto outcome = run_pass<spvtools::opt::GVNHoistPass>(fixture, vulkan_env);
        expect_status(outcome, Pass::Status::SuccessWithChange,
                      "the diamond must be hoisted");
        expect_preserved_contract(outcome);
        expect(decorated_targets(outcome.words,
                                 spv::Decoration::NoContraction) ==
               std::vector<uint32_t>{120u})
            << "the hoisted instruction must keep the NoContraction of the arm "
               "it replaced:\n"
            << normalize_ir(disassemble(outcome.words, vulkan_env));
        expect(eq(count_opcodes(outcome.words, spv::Op::OpFMul), 1u));
    };

    // --- 21. B02: RelaxedPrecision is intersected, not unioned -----------
    "gvn_hoist_intersects_relaxed_precision"_test = [] {
        // (a) Only the then-arm product is relaxed: the hoisted instruction must
        // become strict.
        auto one_sided = make_gvn_hoist_module(
            gvn_alu_body_then, gvn_alu_body_else,
            "OpDecorate %120 RelaxedPrecision");
        auto one_sided_outcome =
            run_pass<spvtools::opt::GVNHoistPass>(one_sided, vulkan_env);
        expect_status(one_sided_outcome, Pass::Status::SuccessWithChange,
                      "the diamond must be hoisted");
        expect_preserved_contract(one_sided_outcome);
        expect(decorated_targets(one_sided_outcome.words,
                                 spv::Decoration::RelaxedPrecision)
                   .empty())
            << "a one-sided RelaxedPrecision must not survive the hoist:\n"
            << normalize_ir(
                   disassemble(one_sided_outcome.words, vulkan_env));

        // (b) Both products are relaxed: the hoisted instruction stays relaxed.
        auto both = make_gvn_hoist_module(
            gvn_alu_body_then, gvn_alu_body_else,
            "OpDecorate %120 RelaxedPrecision\n"
            "OpDecorate %122 RelaxedPrecision");
        auto both_outcome =
            run_pass<spvtools::opt::GVNHoistPass>(both, vulkan_env);
        expect_status(both_outcome, Pass::Status::SuccessWithChange,
                      "the diamond must be hoisted");
        expect_preserved_contract(both_outcome);
        expect(decorated_targets(both_outcome.words,
                                 spv::Decoration::RelaxedPrecision) ==
               std::vector<uint32_t>{120u})
            << "a two-sided RelaxedPrecision must survive the hoist:\n"
            << normalize_ir(disassemble(both_outcome.words, vulkan_env));
    };

    // --- 22. B02: division needs a provably non-zero divisor -------------
    "gvn_hoist_requires_nonzero_constant_divisor"_test = [] {
        // (a) Dynamic divisors: nothing may be hoisted, because moving the
        // division out of the branch would make it execute on a path that never
        // did.
        constexpr std::string_view dynamic_then = R"(
%120 = OpSDiv %3 %103 %103
%121 = OpFDiv %4 %105 %105
)";
        constexpr std::string_view dynamic_else = R"(
%122 = OpSDiv %3 %103 %103
%123 = OpFDiv %4 %105 %105
)";
        auto dynamic = make_gvn_hoist_module(dynamic_then, dynamic_else);
        auto dynamic_outcome =
            run_pass<spvtools::opt::GVNHoistPass>(dynamic, vulkan_env);
        expect_status(dynamic_outcome, Pass::Status::SuccessWithoutChange,
                      "a dynamic divisor must not be hoisted");
        expect_preserved_contract(dynamic_outcome);

        // (b) `-1` is rejected for signed division even though it is constant.
        constexpr std::string_view neg_one_then = R"(
%120 = OpSDiv %3 %103 %18
)";
        constexpr std::string_view neg_one_else = R"(
%122 = OpSDiv %3 %103 %18
)";
        auto neg_one = make_gvn_hoist_module(neg_one_then, neg_one_else, {},
                                             "%18 = OpConstant %3 -1");
        auto neg_one_outcome =
            run_pass<spvtools::opt::GVNHoistPass>(neg_one, vulkan_env);
        expect_status(neg_one_outcome, Pass::Status::SuccessWithoutChange,
                      "a -1 divisor is undefined for signed integer min");

        // (c) Constant non-zero divisors: hoisted.
        constexpr std::string_view constant_then = R"(
%120 = OpSDiv %3 %103 %9
%121 = OpFDiv %4 %105 %11
)";
        constexpr std::string_view constant_else = R"(
%122 = OpSDiv %3 %103 %9
%123 = OpFDiv %4 %105 %11
)";
        auto constant = make_gvn_hoist_module(constant_then, constant_else);
        auto constant_outcome =
            run_pass<spvtools::opt::GVNHoistPass>(constant, vulkan_env);
        expect_status(constant_outcome, Pass::Status::SuccessWithChange,
                      "a non-zero constant divisor must be hoisted");
        expect_preserved_contract(constant_outcome);
        expect(eq(count_opcodes(constant_outcome.words, spv::Op::OpSDiv), 1u));
        expect(eq(count_opcodes(constant_outcome.words, spv::Op::OpFDiv), 1u));
    };

    // --- 23. B02: impure instructions are never hoisted ------------------
    "gvn_hoist_rejects_impure_instructions"_test = [] {
        constexpr std::string_view unsafe_then = R"(
%120 = OpLoad %4 %106
%121 = OpGroupNonUniformIAdd %3 %12 Reduce %103
OpControlBarrier %12 %12 %13
%122 = OpFunctionCall %3 %130
)";
        constexpr std::string_view unsafe_else = R"(
%123 = OpLoad %4 %106
%124 = OpGroupNonUniformIAdd %3 %12 Reduce %103
OpControlBarrier %12 %12 %13
%125 = OpFunctionCall %3 %130
)";
        constexpr std::string_view callee = R"(
%130 = OpFunction %3 None %19
%131 = OpLabel
OpReturnValue %6
OpFunctionEnd
)";
        auto fixture = make_gvn_hoist_module(
            unsafe_then, unsafe_else, {},
            "%19 = OpTypeFunction %3", "OpCapability GroupNonUniformArithmetic",
            {}, callee);
        auto outcome = run_pass<spvtools::opt::GVNHoistPass>(fixture, vulkan_env);
        expect_status(outcome, Pass::Status::SuccessWithoutChange,
                      "loads, subgroup ops, barriers, and calls must not be "
                      "hoisted");
        expect_preserved_contract(outcome);
    };

    // --- 24. B02: one-sided `if` has no diamond -------------------------
    "gvn_hoist_rejects_one_sided_if"_test = [] {
        constexpr std::string_view fixture = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %100 "main" %1000
OpExecutionMode %100 LocalSize 1 1 1
OpDecorate %14 Block
OpMemberDecorate %14 0 Offset 0
OpMemberDecorate %14 1 Offset 4
OpMemberDecorate %14 2 Offset 8
OpDecorate %1000 DescriptorSet 0
OpDecorate %1000 Binding 0
%1 = OpTypeVoid
%2 = OpTypeFunction %1
%3 = OpTypeInt 32 1
%5 = OpTypeBool
%6 = OpConstant %3 0
%14 = OpTypeStruct %3 %3 %3
%15 = OpTypePointer StorageBuffer %14
%16 = OpTypePointer StorageBuffer %3
%1000 = OpVariable %15 StorageBuffer
%100 = OpFunction %1 None %2
%101 = OpLabel
%102 = OpAccessChain %16 %1000 %6
%103 = OpLoad %3 %102
%107 = OpINotEqual %5 %103 %6
OpSelectionMerge %110 None
OpBranchConditional %107 %111 %110
%111 = OpLabel
%120 = OpIAdd %3 %103 %103
OpBranch %110
%110 = OpLabel
%121 = OpIAdd %3 %103 %103
OpReturn
OpFunctionEnd
)";
        auto outcome = run_pass<spvtools::opt::GVNHoistPass>(fixture, vulkan_env);
        expect_status(outcome, Pass::Status::SuccessWithoutChange,
                      "a one-sided `if` (false arm == merge block) must not be "
                      "treated as a diamond");
        expect_preserved_contract(outcome);
    };

    // --- 25. B02: per-diamond hoist cap ---------------------------------
    "gvn_hoist_caps_hoists_per_diamond"_test = [] {
        // 20 distinct pure pairs, but `kMaxHoistsPerDiamond` is 16.
        std::string constants;
        std::string then_body;
        std::string else_body;
        for (uint32_t i = 0; i < 20u; ++i) {
            constants += "%" + std::to_string(400u + i) + " = OpConstant %3 " +
                         std::to_string(100u + i) + "\n";
            then_body += "%" + std::to_string(500u + i) + " = OpIAdd %3 %103 %" +
                         std::to_string(400u + i) + "\n";
            else_body += "%" + std::to_string(600u + i) + " = OpIAdd %3 %103 %" +
                         std::to_string(400u + i) + "\n";
        }
        auto fixture =
            make_gvn_hoist_module(then_body, else_body, {}, constants);
        auto input = assemble_words(fixture, vulkan_env);
        expect_fixture_valid(input, vulkan_env);
        expect(eq(count_opcodes(input, spv::Op::OpIAdd), 40u));

        auto outcome = run_pass<spvtools::opt::GVNHoistPass>(fixture, vulkan_env);
        expect_status(outcome, Pass::Status::SuccessWithChange,
                      "the capped diamond must still be hoisted partially");
        expect_preserved_contract(outcome);
        // 16 pairs collapse into one instruction each; the remaining 4 pairs
        // stay duplicated in both arms: 16 + 4 + 4 == 24.
        expect(eq(count_opcodes(outcome.words, spv::Op::OpIAdd), 24u))
            << "the per-diamond hoist cap must bound the transformation:\n"
            << normalize_ir(disassemble(outcome.words, vulkan_env));
    };


    // --- 26. B03: MergeLoads with a header-defined pointer ----------------
    "load_store_motion_merge_loads_exact_ir"_test = [] {
        constexpr std::string_view then_body = "%120 = OpLoad %4 %104";
        constexpr std::string_view else_body = "%121 = OpLoad %4 %104";
        constexpr std::string_view merge_body =
            "%130 = OpPhi %4 %120 %111 %121 %112\nOpStore %106 %130";
        constexpr std::string_view expected_header = "%1001 = OpLoad %4 %104";
        constexpr std::string_view expected_merge =
            "%130 = OpPhi %4 %1001 %111 %1001 %112\nOpStore %106 %130";
        auto fixture = make_lsm_module(then_body, else_body, merge_body);
        auto outcome =
            run_pass<spvtools::opt::LoadStoreMotionPass>(fixture, vulkan_env);
        expect_status(outcome, Pass::Status::SuccessWithChange,
                      "identical arm loads must be hoisted into the header");
        expect_preserved_contract(outcome);
        expect_ir(outcome.words,
                  make_lsm_module({}, {}, expected_merge, {}, {},
                                  expected_header),
                  vulkan_env,
                  "the hoisted load diamond must match the expected module");

        // Idempotence.
        spvtools::opt::LoadStoreMotionPass again_pass;
        auto again = run_pass(again_pass, outcome.words, vulkan_env);
        expect_status(again, Pass::Status::SuccessWithoutChange,
                      "the hoisted module is the pass's fixed point");
        expect_preserved_contract(again);
        expect(again.words == outcome.words);
    };

    // --- 27. B03: MergeLoads materializes an arm-local access chain ------
    "load_store_motion_materializes_arm_access_chain"_test = [] {
        constexpr std::string_view then_body =
            "%120 = OpAccessChain %17 %1000 %8\n%121 = OpLoad %4 %120";
        constexpr std::string_view else_body =
            "%122 = OpAccessChain %17 %1000 %8\n%123 = OpLoad %4 %122";
        constexpr std::string_view merge_body =
            "%130 = OpPhi %4 %121 %111 %123 %112\nOpStore %106 %130";
        constexpr std::string_view expected_header =
            "%1001 = OpAccessChain %17 %1000 %8\n%1002 = OpLoad %4 %1001";
        constexpr std::string_view expected_merge =
            "%130 = OpPhi %4 %1002 %111 %1002 %112\nOpStore %106 %130";
        auto fixture = make_lsm_module(then_body, else_body, merge_body);
        auto outcome =
            run_pass<spvtools::opt::LoadStoreMotionPass>(fixture, vulkan_env);
        expect_status(outcome, Pass::Status::SuccessWithChange,
                      "an arm-local access chain must be rebuilt in the header");
        expect_preserved_contract(outcome);
        // The arm access chains stay behind (they are simply dead now); only the
        // loads move.
        expect_ir(outcome.words,
                  make_lsm_module("%120 = OpAccessChain %17 %1000 %8",
                                  "%122 = OpAccessChain %17 %1000 %8",
                                  expected_merge, {}, {}, expected_header),
                  vulkan_env,
                  "the materialized pointer diamond must match the expected "
                  "module");
    };

    // --- 28. B03: MergeStores with identical values ---------------------
    "load_store_motion_merge_stores_same_value"_test = [] {
        constexpr std::string_view then_body = "OpStore %106 %105";
        constexpr std::string_view else_body = "OpStore %106 %105";
        constexpr std::string_view expected_merge = "OpStore %106 %105";
        auto fixture = make_lsm_module(then_body, else_body, {});
        auto outcome =
            run_pass<spvtools::opt::LoadStoreMotionPass>(fixture, vulkan_env);
        expect_status(outcome, Pass::Status::SuccessWithChange,
                      "identical arm stores must be sunk into the merge block");
        expect_preserved_contract(outcome);
        expect_ir(outcome.words,
                  make_lsm_module({}, {}, expected_merge), vulkan_env,
                  "the sunk store must match the expected module");
        expect(eq(count_opcodes(outcome.words, spv::Op::OpStore), 1u));
        expect(eq(count_opcodes(outcome.words, spv::Op::OpPhi), 0u))
            << "identical values need no OpPhi";

        spvtools::opt::LoadStoreMotionPass again_pass;
        auto again = run_pass(again_pass, outcome.words, vulkan_env);
        expect_status(again, Pass::Status::SuccessWithoutChange,
                      "the sunk module is the pass's fixed point");
        expect_preserved_contract(again);
    };

    // --- 29. B03: MergeStores with different values ---------------------
    "load_store_motion_merge_stores_different_values_inserts_phi"_test = [] {
        constexpr std::string_view then_body = "OpStore %106 %105";
        constexpr std::string_view else_body = "OpStore %106 %10";
        constexpr std::string_view expected_merge =
            "%1001 = OpPhi %4 %105 %111 %10 %112\nOpStore %106 %1001";
        auto fixture = make_lsm_module(then_body, else_body, {});
        auto outcome =
            run_pass<spvtools::opt::LoadStoreMotionPass>(fixture, vulkan_env);
        expect_status(outcome, Pass::Status::SuccessWithChange,
                      "differing arm values must be merged through an OpPhi");
        expect_preserved_contract(outcome);
        expect_ir(outcome.words,
                  make_lsm_module({}, {}, expected_merge), vulkan_env,
                  "the OpPhi-carrying merge block must match the expected "
                  "module");
        expect(eq(count_opcodes(outcome.words, spv::Op::OpPhi), 1u));
        expect(eq(count_opcodes(outcome.words, spv::Op::OpStore), 1u));
    };

    // --- 30. B03: multiple sunk stores keep phi/store order -------------
    "load_store_motion_merge_stores_preserve_order"_test = [] {
        constexpr std::string_view then_body =
            "OpStore %106 %105\nOpStore %104 %10";
        constexpr std::string_view else_body =
            "OpStore %106 %11\nOpStore %104 %11";
        constexpr std::string_view expected_merge =
            "%1001 = OpPhi %4 %10 %111 %11 %112\n"
            "%1002 = OpPhi %4 %105 %111 %11 %112\n"
            "OpStore %106 %1002\n"
            "OpStore %104 %1001";
        auto fixture = make_lsm_module(then_body, else_body, {});
        auto outcome =
            run_pass<spvtools::opt::LoadStoreMotionPass>(fixture, vulkan_env);
        expect_status(outcome, Pass::Status::SuccessWithChange,
                      "both store pairs must be sunk");
        expect_preserved_contract(outcome);
        expect_ir(outcome.words,
                  make_lsm_module({}, {}, expected_merge), vulkan_env,
                  "every OpPhi must precede every OpStore and the store order "
                  "must be preserved");
        expect(eq(count_opcodes(outcome.words, spv::Op::OpPhi), 2u));
        expect(eq(count_opcodes(outcome.words, spv::Op::OpStore), 2u));
    };

    // --- 31. B03: an `Aliased` store before a load blocks both motions ---
    "load_store_motion_rejects_aliased_raw"_test = [] {
        constexpr std::string_view then_body =
            "OpStore %104 %9\n%120 = OpLoad %4 %105";
        constexpr std::string_view else_body =
            "OpStore %104 %10\n%121 = OpLoad %4 %105";
        constexpr std::string_view merge_body =
            "%130 = OpPhi %4 %120 %111 %121 %112\nOpStore %105 %130";
        auto fixture = make_lsm_aliased_module(then_body, else_body, merge_body);
        auto input = assemble_words(fixture, vulkan_env);
        expect_fixture_valid(input, vulkan_env);

        auto outcome =
            run_pass<spvtools::opt::LoadStoreMotionPass>(fixture, vulkan_env);
        expect_status(outcome, Pass::Status::SuccessWithoutChange,
                      "an `Aliased` store-then-load pair must pin both "
                      "instructions in place");
        expect_preserved_contract(outcome);
        expect(outcome.words == input)
            << "the aliased module must stay byte-identical";
    };

    // --- 32. B03: an aliasing store after a store blocks sinking --------
    "load_store_motion_rejects_aliased_waw"_test = [] {
        constexpr std::string_view then_body =
            "OpStore %104 %9\nOpStore %105 %10";
        constexpr std::string_view else_body = "OpStore %104 %9";
        auto fixture = make_lsm_aliased_module(then_body, else_body, {});
        auto input = assemble_words(fixture, vulkan_env);
        expect_fixture_valid(input, vulkan_env);

        auto outcome =
            run_pass<spvtools::opt::LoadStoreMotionPass>(fixture, vulkan_env);
        expect_status(outcome, Pass::Status::SuccessWithoutChange,
                      "a following aliasing store must block sinking");
        expect_preserved_contract(outcome);
        expect(outcome.words == input);
    };

    // --- 33. B03: a dynamic index cannot be separated from a constant one
    "load_store_motion_rejects_dynamic_index_raw"_test = [] {
        auto input = assemble_words(lsm_dynamic_index_module, vulkan_env);
        expect_fixture_valid(input, vulkan_env);
        auto outcome = run_pass<spvtools::opt::LoadStoreMotionPass>(
            lsm_dynamic_index_module, vulkan_env);
        expect_status(outcome, Pass::Status::SuccessWithoutChange,
                      "a store through a dynamic index must block both the arm "
                      "load hoist and the arm store sink");
        expect_preserved_contract(outcome);
        expect(outcome.words == input);
    };

    // --- 34. B03: volatile / coherent accesses are never moved ----------
    "load_store_motion_rejects_volatile_and_coherent"_test = [] {
        constexpr std::string_view merge_body =
            "%130 = OpPhi %4 %120 %111 %121 %112\nOpStore %106 %130";

        // (a) A `Volatile` memory operand.
        auto volatile_fixture = make_lsm_module(
            "%120 = OpLoad %4 %104 Volatile",
            "%121 = OpLoad %4 %104 Volatile", merge_body);
        auto volatile_input = assemble_words(volatile_fixture, vulkan_env);
        expect_fixture_valid(volatile_input, vulkan_env);
        auto volatile_outcome = run_pass<spvtools::opt::LoadStoreMotionPass>(
            volatile_fixture, vulkan_env);
        expect_status(volatile_outcome, Pass::Status::SuccessWithoutChange,
                      "a Volatile load must not be hoisted");
        expect_preserved_contract(volatile_outcome);
        expect(volatile_outcome.words == volatile_input);

        // (b) A `Coherent` buffer variable (plain loads).
        auto coherent_fixture =
            make_lsm_module("%120 = OpLoad %4 %104", "%121 = OpLoad %4 %104",
                            merge_body, "OpDecorate %1000 Coherent");
        auto coherent_input = assemble_words(coherent_fixture, vulkan_env);
        expect_fixture_valid(coherent_input, vulkan_env);
        auto coherent_outcome = run_pass<spvtools::opt::LoadStoreMotionPass>(
            coherent_fixture, vulkan_env);
        expect_status(coherent_outcome, Pass::Status::SuccessWithoutChange,
                      "an access through a Coherent variable must not move");
        expect_preserved_contract(coherent_outcome);
        expect(coherent_outcome.words == coherent_input);

        // (c) A volatile store is rejected as well.
        auto volatile_store_fixture =
            make_lsm_module("OpStore %106 %105 Volatile",
                            "OpStore %106 %105 Volatile", {});
        auto volatile_store_input =
            assemble_words(volatile_store_fixture, vulkan_env);
        expect_fixture_valid(volatile_store_input, vulkan_env);
        auto volatile_store_outcome = run_pass<spvtools::opt::LoadStoreMotionPass>(
            volatile_store_fixture, vulkan_env);
        expect_status(volatile_store_outcome,
                      Pass::Status::SuccessWithoutChange,
                      "a Volatile store must not be sunk");
        expect_preserved_contract(volatile_store_outcome);
        expect(volatile_store_outcome.words == volatile_store_input);
    };

    // --- 35. B03: Aligned operand merging ------------------------------
    "load_store_motion_merges_aligned_operands"_test = [] {
        // (a) Both arms request an alignment: the weaker one survives.
        constexpr std::string_view merge_body =
            "%130 = OpPhi %4 %120 %111 %121 %112\nOpStore %106 %130";
        auto both_aligned = make_lsm_module(
            "%120 = OpLoad %4 %104 Aligned 16",
            "%121 = OpLoad %4 %104 Aligned 8", merge_body);
        auto both_outcome = run_pass<spvtools::opt::LoadStoreMotionPass>(
            both_aligned, vulkan_env);
        expect_status(both_outcome, Pass::Status::SuccessWithChange,
                      "the loads must be hoisted");
        expect_preserved_contract(both_outcome);
        expect_ir(both_outcome.words,
                  make_lsm_module({}, {},
                                  "%130 = OpPhi %4 %1001 %111 %1001 %112\n"
                                  "OpStore %106 %130",
                                  {}, {}, "%1001 = OpLoad %4 %104 Aligned 8"),
                  vulkan_env,
                  "the merged alignment must be the weaker of the two");

        // (b) Only one arm requests an alignment: the result is unaligned.
        auto one_aligned = make_lsm_module(
            "%120 = OpLoad %4 %104 Aligned 16", "%121 = OpLoad %4 %104",
            merge_body);
        auto one_outcome = run_pass<spvtools::opt::LoadStoreMotionPass>(
            one_aligned, vulkan_env);
        expect_status(one_outcome, Pass::Status::SuccessWithChange,
                      "the loads must be hoisted");
        expect_preserved_contract(one_outcome);
        expect_ir(one_outcome.words,
                  make_lsm_module({}, {},
                                  "%130 = OpPhi %4 %1001 %111 %1001 %112\n"
                                  "OpStore %106 %130",
                                  {}, {}, "%1001 = OpLoad %4 %104"),
                  vulkan_env,
                  "a one-sided alignment must be dropped");

        // (c) Both arms request an alignment on the sunk store.
        auto store_aligned = make_lsm_module(
            "OpStore %106 %105 Aligned 16",
            "OpStore %106 %105 Aligned 8", {});
        auto store_outcome = run_pass<spvtools::opt::LoadStoreMotionPass>(
            store_aligned, vulkan_env);
        expect_status(store_outcome, Pass::Status::SuccessWithChange,
                      "the stores must be sunk");
        expect_preserved_contract(store_outcome);
        expect_ir(store_outcome.words,
                  make_lsm_module({}, {},
                                  "OpStore %106 %105 Aligned 8"),
                  vulkan_env,
                  "the sunk store must keep the weaker alignment");
    };


}
