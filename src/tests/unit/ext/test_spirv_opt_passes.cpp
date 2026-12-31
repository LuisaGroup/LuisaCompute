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
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

#include "source/opt/aggressive_dead_code_elim_pass.h"
#include "source/opt/bit_tracking_dce_pass.h"
#include "source/opt/build_module.h"
#include "source/opt/constants.h"
#include "source/opt/dead_store_elim_pass.h"
#include "source/opt/decoration_manager.h"
#include "source/opt/fp_decoration_util.h"
#include "source/opt/gvn_hoist_pass.h"
#include "source/opt/infer_alignment_pass.h"
#include "source/opt/ir_context.h"
#include "source/opt/load_cse_pass.h"
#include "source/opt/load_store_motion_pass.h"
#include "source/opt/local_access_chain_convert_pass.h"
#include "source/opt/local_single_block_elim_pass.h"
#include "source/opt/local_single_store_elim_pass.h"
#include "source/opt/mem_dependence_util.h"
#include "source/opt/pass.h"
#include "source/opt/propagate_no_contraction_pass.h"
#include "source/opt/simplification_pass.h"
#include "source/opt/ssa_rewrite_pass.h"
#include "source/opt/strip_dead_prototypes_pass.h"

#include <spirv-tools/libspirv.hpp>
#include <spirv-tools/optimizer.hpp>
#include <spirv/unified1/spirv.hpp11>

#include "spirv_codegen/optimizer.h"
#include "spirv_codegen/spirv_opt_ext_rewrite.h"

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
    bool _had_previous{false};
    std::string _previous;

public:
    ScopedEnvironmentVariable(const char *name, const char *value) noexcept
        : _name{name} {
        if (auto previous = std::getenv(name)) {
            _previous = previous;
            _had_previous = true;
        }
        set_environment_variable(name, value);
    }
    ~ScopedEnvironmentVariable() noexcept {
        set_environment_variable(_name, _had_previous ? _previous.c_str() : nullptr);
    }
    ScopedEnvironmentVariable(const ScopedEnvironmentVariable &) = delete;
    ScopedEnvironmentVariable &operator=(const ScopedEnvironmentVariable &) = delete;
};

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
// infer-alignment (B04) harness
// ---------------------------------------------------------------------------

// `infer-alignment` only ever rewrites the literal `Aligned` operand of an
// existing `OpLoad`/`OpStore`. It must never emit an `Alignment` decoration:
// that decoration is only valid on a `PhysicalStorageBuffer` pointer, so
// decorating a `StorageBuffer`/`Uniform`/`Workgroup`/`Function`/`Private`
// variable would make the module invalid.
void expect_no_alignment_decoration(const std::vector<uint32_t> &words,
                                    spv_target_env env,
                                    std::string_view label) {
    auto ir = normalize_ir(disassemble(words, env));
    expect(ir.find("Alignment") == std::string::npos)
        << label
        << ": infer-alignment must never emit an Alignment decoration:\n"
        << ir;
}

// R5 (consistency + rebuilt def-use probe) and R3 (validation) of every case,
// plus the fixed-point (R6) and determinism (R9) obligations of the pass.
void expect_infer_alignment_contract(const std::vector<uint32_t> &input,
                                     const PassOutcome &outcome,
                                     spv_target_env env,
                                     std::string_view label) {
    expect_preserved_contract(outcome);
    expect_no_alignment_decoration(outcome.words, env, label);
    // R6: the output is a fixed point of the same pass.
    spvtools::opt::InferAlignmentPass rerun_pass;
    auto rerun = run_pass(rerun_pass, outcome.words, env);
    expect(rerun.status == Pass::Status::SuccessWithoutChange)
        << label << ": a second run must be SuccessWithoutChange";
    expect(rerun.words == outcome.words)
        << label << ": a second run must be byte-identical";
    // R9: two independent runs from the same input agree.
    spvtools::opt::InferAlignmentPass repeated_pass;
    auto repeated = run_pass(repeated_pass, input, env);
    expect(repeated.words == outcome.words)
        << label << ": two independent runs must produce identical words";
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


    // =====================================================================
    // Wave 2a (A03 / A13 / B01 / A08)
    //
    // Every case below follows the same contract as the Wave 1 cases above:
    //  R1 - the expected `Pass::Status` is asserted explicitly, never inferred;
    //  R2 - a transforming case asserts the exact expected module;
    //  R3 - every output validates under `SPV_ENV_VULKAN_1_2`;
    //  R4 - every "must not transform" case is its own test and asserts
    //       byte-identical words (not merely an equal status);
    //  R5 - `IRContext::IsConsistent()` holds after every run;
    //  R6 - the output of a transforming case is re-run and must be a
    //       `SuccessWithoutChange` fixed point;
    //  R9 - two independent runs from the same input produce identical words.
    // =====================================================================

    // The A03/A13 fixture. The fixed prologue gives every case the same inputs
    // so an expected module can never disagree with its input about anything the
    // case does not change:
    //   %103 = %1000.member0 (int32 `x`)      %104 = &%1000.member1 (int32 out)
    //   %106 = %1000.member2 (int32 `y`)      %108 = %1000.member3 (float32)
    // The placeholders are ordered capabilities, extensions, imports,
    // interfaces, decorations, types, constants, locals, header, body,
    // functions; a call site only names the ones it fills in.
    constexpr std::string_view w2a_alu_module_template = R"(
OpCapability Shader
$extra_capabilities
$extra_extensions
$extra_imports
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %100 "main" %1000$extra_interfaces
OpExecutionMode %100 LocalSize 1 1 1
OpDecorate %14 Block
OpMemberDecorate %14 0 Offset 0
OpMemberDecorate %14 1 Offset 4
OpMemberDecorate %14 2 Offset 8
OpMemberDecorate %14 3 Offset 12
OpDecorate %1000 DescriptorSet 0
OpDecorate %1000 Binding 0
$extra_decorations
%1 = OpTypeVoid
%2 = OpTypeFunction %1
%3 = OpTypeInt 32 0
%4 = OpTypeFloat 32
%5 = OpTypeBool
%6 = OpConstant %3 0
%7 = OpConstant %3 1
%8 = OpConstant %3 2
%9 = OpConstant %3 3
%10 = OpConstant %4 1
%11 = OpConstant %4 2
%14 = OpTypeStruct %3 %3 %3 %4
%15 = OpTypePointer StorageBuffer %14
%16 = OpTypePointer StorageBuffer %3
%17 = OpTypePointer StorageBuffer %4
$extra_types
$extra_constants
%1000 = OpVariable %15 StorageBuffer
$extra_globals
%100 = OpFunction %1 None %2
%101 = OpLabel
$extra_locals
%102 = OpAccessChain %16 %1000 %6
%103 = OpLoad %3 %102
%104 = OpAccessChain %16 %1000 %7
%105 = OpAccessChain %16 %1000 %8
%106 = OpLoad %3 %105
%107 = OpAccessChain %17 %1000 %9
%108 = OpLoad %4 %107
$extra_header
$body
OpReturn
OpFunctionEnd
$extra_functions
)";

    // The B01/A08 fixture: two `StorageBuffer` blocks of two int32 slots with
    // the four access chains materialized, so a case only spells the loads and
    // stores it needs. `%1000`'s members are `%102` (member 0) and `%103`
    // (member 1); `%1001`'s members are `%104` and `%105`.
    constexpr std::string_view w2a_memory_module_template = R"(
OpCapability Shader
$extra_capabilities
$extra_extensions
$extra_imports
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %100 "main" %1000 %1001$extra_interfaces
OpExecutionMode %100 LocalSize 1 1 1
OpDecorate %14 Block
OpMemberDecorate %14 0 Offset 0
OpMemberDecorate %14 1 Offset 4
OpDecorate %1000 DescriptorSet 0
OpDecorate %1000 Binding 0
OpDecorate %1001 DescriptorSet 0
OpDecorate %1001 Binding 1
$extra_decorations
%1 = OpTypeVoid
%2 = OpTypeFunction %1
%3 = OpTypeInt 32 1
%4 = OpTypeFloat 32
%5 = OpTypeBool
%6 = OpConstant %3 0
%7 = OpConstant %3 1
%14 = OpTypeStruct %3 %3
%15 = OpTypePointer StorageBuffer %14
%16 = OpTypePointer StorageBuffer %3
$extra_types
$extra_constants
%1000 = OpVariable %15 StorageBuffer
%1001 = OpVariable %15 StorageBuffer
$extra_globals
%100 = OpFunction %1 None %2
%101 = OpLabel
$extra_locals
%102 = OpAccessChain %16 %1000 %6
%103 = OpAccessChain %16 %1000 %7
%104 = OpAccessChain %16 %1001 %6
%105 = OpAccessChain %16 %1001 %7
$extra_header
$body
OpReturn
OpFunctionEnd
$extra_functions
)";

    struct W2aModuleParts {
        std::string_view capabilities{};
        std::string_view extensions{};
        std::string_view imports{};
        std::string_view interfaces{};
        std::string_view decorations{};
        std::string_view types{};
        std::string_view constants{};
        std::string_view globals{};
        std::string_view locals{};
        std::string_view header{};
        std::string_view body{};
        std::string_view functions{};
    };

    [[nodiscard]] std::string build_w2a_module(
        std::string_view module_template, const W2aModuleParts &parts) {
        auto text = substitute(std::string{module_template},
                              "$extra_capabilities", parts.capabilities);
        text = substitute(std::move(text), "$extra_extensions",
                         parts.extensions);
        text = substitute(std::move(text), "$extra_imports", parts.imports);
        text = substitute(std::move(text), "$extra_interfaces", parts.interfaces);
        text = substitute(std::move(text), "$extra_decorations",
                         parts.decorations);
        text = substitute(std::move(text), "$extra_types", parts.types);
        text = substitute(std::move(text), "$extra_constants", parts.constants);
        text = substitute(std::move(text), "$extra_globals", parts.globals);
        text = substitute(std::move(text), "$extra_locals", parts.locals);
        text = substitute(std::move(text), "$extra_header", parts.header);
        text = substitute(std::move(text), "$body", parts.body);
        return substitute(std::move(text), "$extra_functions", parts.functions);
    }

    // The `GLSL.std.450` import id used by the A03 min/max cases. It is fixed so
    // an expected module can name the instruction set.
    constexpr std::string_view w2a_glsl_import =
        "%30 = OpExtInstImport \"GLSL.std.450\"";

    [[nodiscard]] std::string make_w2a_alu_module(
        const W2aModuleParts &parts) {
        return build_w2a_module(w2a_alu_module_template, parts);
    }

    [[nodiscard]] std::string make_w2a_memory_module(
        const W2aModuleParts &parts) {
        return build_w2a_module(w2a_memory_module_template, parts);
    }

    // A cooperative-vector view of storage that may alias the scalar SSBO in
    // the ordinary memory fixture. Both declarations are deliberately Aliased:
    // a memory pass may not assume that distinct descriptor numbers make their
    // backing ranges disjoint.
    [[nodiscard]] std::string make_cooperative_vector_memory_module(
        std::string_view body) {
        return make_w2a_memory_module(
            {.capabilities = "OpCapability CooperativeVectorNV\n"
                             "OpCapability CooperativeVectorTrainingNV",
             .extensions = "OpExtension \"SPV_NV_cooperative_vector\"",
             .interfaces = " %1002",
             .decorations = "OpDecorate %1000 Aliased\n"
                            "OpDecorate %1002 Aliased\n"
                            "OpDecorate %24 ArrayStride 4\n"
                            "OpDecorate %25 Block\n"
                            "OpMemberDecorate %25 0 Offset 0\n"
                            "OpDecorate %1002 DescriptorSet 0\n"
                            "OpDecorate %1002 Binding 2",
             .types = "%20 = OpTypeInt 32 0\n"
                      "%21 = OpConstant %20 1\n"
                      "%22 = OpConstant %20 0\n"
                      "%23 = OpTypeCooperativeVectorNV %4 %21\n"
                      "%24 = OpTypeRuntimeArray %4\n"
                      "%25 = OpTypeStruct %24\n"
                      "%26 = OpTypePointer StorageBuffer %25\n"
                      "%27 = OpTypePointer StorageBuffer %24\n"
                      "%28 = OpConstantFalse %5",
             .globals = "%1002 = OpVariable %26 StorageBuffer",
             .header = "%110 = OpAccessChain %27 %1002 %6\n"
                       "%111 = OpUndef %23",
             .body = body});
    }

    // R6 + R9 for a single-pass case: the output must be the pass's own fixed
    // point and a fresh run from the same input must reproduce it byte for byte.
    template<typename PassT>
    void expect_fixed_point_and_deterministic(const std::string &fixture,
                                              const PassOutcome &first,
                                              std::string_view label) {
        PassT again_pass;
        auto again = run_pass(again_pass, first.words, vulkan_env);
        expect_status(again, Pass::Status::SuccessWithoutChange, label);
        expect_preserved_contract(again);
        expect(again.words == first.words)
            << label << ": the fixed point must return byte-identical words";
        auto fresh = run_pass<PassT>(fixture, vulkan_env);
        expect_status(fresh, first.status, label);
        expect(fresh.words == first.words)
            << label << ": two fresh runs must produce byte-identical words";
    }

    // A valid module that declares both SPV_EXT_long_vector (an 8-component
    // vector) and SPV_EXT_replicated_composites. It contains a dead arithmetic
    // instruction, an unused replicated construct, a Function-scope
    // store/load pair, and a Function-scope access chain so all four previously
    // blocking passes have something to optimize.
    constexpr std::string_view long_vector_replicated_composites_module = R"(
OpCapability Shader
OpCapability LongVectorEXT
OpCapability ReplicatedCompositesEXT
OpExtension "SPV_EXT_long_vector"
OpExtension "SPV_EXT_replicated_composites"
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %out
OpExecutionMode %main LocalSize 1 1 1
OpDecorate %out_block Block
OpMemberDecorate %out_block 0 Offset 0
OpDecorate %out DescriptorSet 0
OpDecorate %out Binding 0
%void = OpTypeVoid
%fn = OpTypeFunction %void
%uint = OpTypeInt 32 0
%float = OpTypeFloat 32
%c0 = OpConstant %uint 0
%one = OpConstant %float 1
%v8 = OpTypeVector %float 8
%out_block = OpTypeStruct %v8
%out_block_ptr = OpTypePointer StorageBuffer %out_block
%out_vec_ptr = OpTypePointer StorageBuffer %v8
%v8_fn_ptr = OpTypePointer Function %v8
%float_fn_ptr = OpTypePointer Function %float
%splat = OpConstantCompositeReplicateEXT %v8 %one
%out = OpVariable %out_block_ptr StorageBuffer
%main = OpFunction %void None %fn
%entry = OpLabel
%single_local = OpVariable %v8_fn_ptr Function
%chain_local = OpVariable %v8_fn_ptr Function
OpStore %single_local %splat
%loaded = OpLoad %v8 %single_local
OpStore %chain_local %splat
%elem_ptr = OpAccessChain %float_fn_ptr %chain_local %c0
%elem = OpLoad %float %elem_ptr
%dead = OpFAdd %float %elem %elem
%unused_construct = OpCompositeConstructReplicateEXT %v8 %one
%out_ptr = OpAccessChain %out_vec_ptr %out %c0
OpStore %out_ptr %loaded
OpReturn
OpFunctionEnd
)";

    constexpr std::string_view ext_cooperative_vector_capability_module = R"(
OpCapability Shader
OpCapability CooperativeVectorEXT
OpExtension "SPV_EXT_cooperative_vector"
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main"
OpExecutionMode %main LocalSize 1 1 1
%void = OpTypeVoid
%fn = OpTypeFunction %void
%main = OpFunction %void None %fn
%entry = OpLabel
OpReturn
OpFunctionEnd
)";
}// namespace

int main(int argc, char *argv[]) {
    boost::ut::detail::cfg::parse_arg_with_fallback(
        argc, const_cast<const char **>(argv));

    // SPIRV-Tools' own gtests are outside this build. Keep this regression
    // at the Luisa dependency boundary so a submodule update exercises it.
    "ssa_rewrite_resolves_trivial_phis_across_consecutive_inner_loops"_test = [] {
        // The first inner loop has no loads. Replacing the loads in the
        // second and after the outer loop must follow the entire phi chain.
        const auto module = [](bool rewritten) {
            std::string text = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint Fragment %1 "main" %2
OpExecutionMode %1 OriginUpperLeft
OpDecorate %2 Location 0
%3 = OpTypeVoid
%4 = OpTypeFunction %3
%5 = OpTypeBool
%6 = OpUndef %5
%7 = OpTypeInt 32 0
%8 = OpConstant %7 7
%9 = OpTypePointer Function %7
%10 = OpTypePointer Output %7
%2 = OpVariable %10 Output
%1 = OpFunction %3 None %4
%11 = OpLabel
%12 = OpVariable %9 Function
OpStore %12 %8
OpBranch %13
%13 = OpLabel
)";
            if (rewritten) { text += "%26 = OpPhi %7 %8 %11 %26 %15\n"; }
            text += R"(
OpLoopMerge %14 %15 None
OpBranch %16
%16 = OpLabel
OpLoopMerge %17 %18 None
OpBranchConditional %6 %18 %17
%18 = OpLabel
OpBranch %16
%17 = OpLabel
OpBranchConditional %6 %19 %14
%19 = OpLabel
OpLoopMerge %20 %21 None
OpBranchConditional %6 %21 %20
%21 = OpLabel
)";
            text += rewritten ? "OpStore %2 %26\n" : "%22 = OpLoad %7 %12\nOpStore %2 %22\n";
            text += R"(
OpBranch %19
%20 = OpLabel
OpBranchConditional %6 %14 %15
%15 = OpLabel
OpBranch %13
%14 = OpLabel
)";
            text += rewritten ? "%24 = OpPhi %7 %26 %17 %26 %20\nOpStore %2 %24\n" :
                                "%23 = OpLoad %7 %12\nOpStore %2 %23\n";
            text += "OpReturn\nOpFunctionEnd\n";
            return text;
        };
        using PassT = spvtools::opt::SSARewritePass;
        const auto input = module(false);
        const auto first = run_pass<PassT>(input, vulkan_env, 26u);
        expect_status(first, Pass::Status::SuccessWithChange, "promote loop loads");
        expect_preserved_contract(first);
        expect_ir(first.words, module(true), vulkan_env, "the second loop reads the outer phi and the exit merges live values");
        expect(first.probe_defined && first.probe_users == 3u);
        if (!first.output_validates) { return; }
        const auto fresh = run_pass<PassT>(input, vulkan_env);
        expect(first.words == fresh.words);
        PassT pass;
        const auto repeat = run_pass(pass, first.words, vulkan_env);
        expect_status(repeat, Pass::Status::SuccessWithoutChange, "no loads remain");
        expect_preserved_contract(repeat);
        expect(repeat.words == first.words);
    };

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

    "strip_dead_prototypes_invalidates_function_keyed_analyses"_test = [] {
        spvtools::opt::StripDeadPrototypesPass pass;
        const auto actual = static_cast<int>(pass.GetPreservedAnalyses());
        const auto expected = static_cast<int>(
            spvtools::opt::IRContext::kAnalysisDefUse |
            spvtools::opt::IRContext::kAnalysisConstants |
            spvtools::opt::IRContext::kAnalysisTypes);
        expect(eq(actual, expected))
            << "deleting Function objects must invalidate CFG, dominator and "
               "loop analyses keyed by Function* while retaining the analyses "
               "that EliminateFunction explicitly maintains";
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


    // ---------------------------------------------------------------------
    // W2.1 (A03): `SimplificationPass` folding rules
    // ---------------------------------------------------------------------

    // --- 36. A03: a constant left operand moves to the right -------------
    "a03_canonicalizes_comparison_constant_rhs"_test = [] {
        // The block input is loaded into `%103`/`%106` and the result is stored
        // through `%104`, so every comparison below feeds a live `OpSelect` and
        // cannot be removed as dead code. The fixture deliberately declares no
        // `GLSL.std.450` import and its `OpSelect` never carries the
        // `SelectMinMax` shape (`false` is always `%6`), so
        // `CanonicalizeComparisonConstantRhs` is the only rule that can fire.
        auto check = [](std::string_view label, std::string_view body,
                        std::string_view expected_body) {
            auto fixture = make_w2a_alu_module({.body = body});
            auto outcome = run_pass<spvtools::opt::SimplificationPass>(
                fixture, vulkan_env);
            expect_status(outcome, Pass::Status::SuccessWithChange, label);
            expect_preserved_contract(outcome);
            expect_ir(outcome.words,
                      make_w2a_alu_module({.body = expected_body}), vulkan_env,
                      label);
            expect_fixed_point_and_deterministic<
                spvtools::opt::SimplificationPass>(fixture, outcome, label);
        };

        check("OpULessThan %c %x must flip to OpUGreaterThan %x %c",
              "%120 = OpULessThan %5 %8 %103\n"
              "%121 = OpSelect %3 %120 %103 %6\n"
              "OpStore %104 %121",
              "%120 = OpUGreaterThan %5 %103 %8\n"
              "%121 = OpSelect %3 %120 %103 %6\n"
              "OpStore %104 %121");
        check("OpSLessThanEqual %c %x must flip to OpSGreaterThanEqual %x %c",
              "%120 = OpSLessThanEqual %5 %8 %103\n"
              "%121 = OpSelect %3 %120 %103 %6\n"
              "OpStore %104 %121",
              "%120 = OpSGreaterThanEqual %5 %103 %8\n"
              "%121 = OpSelect %3 %120 %103 %6\n"
              "OpStore %104 %121");
        check("OpFOrdLessThan %c %x must flip to OpFOrdGreaterThan %x %c",
              "%120 = OpFOrdLessThan %5 %10 %108\n"
              "%121 = OpSelect %3 %120 %103 %6\n"
              "OpStore %104 %121",
              "%120 = OpFOrdGreaterThan %5 %108 %10\n"
              "%121 = OpSelect %3 %120 %103 %6\n"
              "OpStore %104 %121");
        check("OpIEqual %c %x must keep its opcode and swap the operands",
              "%120 = OpIEqual %5 %8 %103\n"
              "%121 = OpSelect %3 %120 %103 %6\n"
              "OpStore %104 %121",
              "%120 = OpIEqual %5 %103 %8\n"
              "%121 = OpSelect %3 %120 %103 %6\n"
              "OpStore %104 %121");
    };

    // --- 37. A03: the canonical form is a fixed point --------------------
    "a03_comparison_canonicalization_negative_cases"_test = [] {
        // (a) The constant is already on the right-hand side.
        auto rhs_constant = make_w2a_alu_module(
            {.body = "%120 = OpSLessThan %5 %103 %8\n"
                     "%121 = OpSelect %3 %120 %103 %6\n"
                     "OpStore %104 %121"});
        auto rhs_input = assemble_words(rhs_constant, vulkan_env);
        auto rhs_outcome = run_pass<spvtools::opt::SimplificationPass>(
            rhs_constant, vulkan_env);
        expect_status(rhs_outcome, Pass::Status::SuccessWithoutChange,
                      "a comparison that already has its constant on the right "
                      "must not be reordered");
        expect_preserved_contract(rhs_outcome);
        expect(rhs_outcome.words == rhs_input)
            << "an already canonical comparison must stay byte-identical";
        expect_ir(rhs_outcome.words, rhs_constant, vulkan_env,
                  "an already canonical comparison must keep its exact IR");

        // (b) Neither operand is a constant: the rule must not invent one.
        auto no_constant = make_w2a_alu_module(
            {.body = "%120 = OpConvertUToF %4 %106\n"
                     "%121 = OpFOrdLessThan %5 %108 %120\n"
                     "%122 = OpSelect %3 %121 %103 %6\n"
                     "OpStore %104 %122"});
        auto no_constant_input = assemble_words(no_constant, vulkan_env);
        auto no_constant_outcome = run_pass<spvtools::opt::SimplificationPass>(
            no_constant, vulkan_env);
        expect_status(no_constant_outcome,
                      Pass::Status::SuccessWithoutChange,
                      "a comparison of two non-constants must not be reordered");
        expect_preserved_contract(no_constant_outcome);
        expect(no_constant_outcome.words == no_constant_input)
            << "two non-constants must stay byte-identical";
    };

    // --- 38. A03: OpSelect patterns (LogicalNot, SMin/UMax/SMax) ---------
    "a03_select_logical_not_and_minmax"_test = [] {
        auto check = [](std::string_view label, std::string_view body,
                        std::string_view expected_body) {
            auto fixture = make_w2a_alu_module(
                {.imports = w2a_glsl_import, .body = body});
            auto outcome = run_pass<spvtools::opt::SimplificationPass>(
                fixture, vulkan_env);
            expect_status(outcome, Pass::Status::SuccessWithChange, label);
            expect_preserved_contract(outcome);
            expect_ir(outcome.words,
                      make_w2a_alu_module({.imports = w2a_glsl_import,
                                           .body = expected_body}),
                      vulkan_env, label);
            expect_fixed_point_and_deterministic<
                spvtools::opt::SimplificationPass>(fixture, outcome, label);
        };

        // (a) `OpSelect (OpLogicalNot %c) %a %b` swaps its arms. The negated
        // operand is an `OpLogicalAnd`, which `FoldLogicalNotComparison` does
        // not rewrite, so the observed change can only come from the select
        // rule. `%121` (the `OpLogicalNot`) stays behind as dead code: the
        // folder never removes an instruction it did not rewrite.
        check("OpSelect (OpLogicalNot %c) %a %b must swap its arms",
              "%120 = OpINotEqual %5 %103 %6\n"
              "%121 = OpINotEqual %5 %106 %6\n"
              "%122 = OpLogicalAnd %5 %120 %121\n"
              "%123 = OpLogicalNot %5 %122\n"
              "%124 = OpSelect %3 %123 %103 %8\n"
              "OpStore %104 %124",
              "%120 = OpINotEqual %5 %103 %6\n"
              "%121 = OpINotEqual %5 %106 %6\n"
              "%122 = OpLogicalAnd %5 %120 %121\n"
              "%123 = OpLogicalNot %5 %122\n"
              "%124 = OpSelect %3 %122 %8 %103\n"
              "OpStore %104 %124");
        // (b) `OpSelect (OpSLessThan %a %b) %a %b` is the signed minimum.
        check("OpSelect (OpSLessThan %a %b) %a %b must become SMin",
              "%120 = OpSLessThan %5 %103 %106\n"
              "%121 = OpSelect %3 %120 %103 %106\n"
              "OpStore %104 %121",
              "%120 = OpSLessThan %5 %103 %106\n"
              "%121 = OpExtInst %3 %30 SMin %103 %106\n"
              "OpStore %104 %121");
        // (c) `OpSelect (OpUGreaterThanEqual %a %b) %a %b` is the unsigned
        // maximum.
        check("OpSelect (OpUGreaterThanEqual %a %b) %a %b must become UMax",
              "%120 = OpUGreaterThanEqual %5 %103 %106\n"
              "%121 = OpSelect %3 %120 %103 %106\n"
              "OpStore %104 %121",
              "%120 = OpUGreaterThanEqual %5 %103 %106\n"
              "%121 = OpExtInst %3 %30 UMax %103 %106\n"
              "OpStore %104 %121");
        // (d) `OpSelect (OpSLessThan %a %b) %b %a` is the signed maximum.
        check("OpSelect (OpSLessThan %a %b) %b %a must become SMax",
              "%120 = OpSLessThan %5 %103 %106\n"
              "%121 = OpSelect %3 %120 %106 %103\n"
              "OpStore %104 %121",
              "%120 = OpSLessThan %5 %103 %106\n"
              "%121 = OpExtInst %3 %30 SMax %103 %106\n"
              "OpStore %104 %121");
    };

    // --- 39. A03: min/max must not change floating-point semantics -------
    "a03_select_minmax_negative_cases"_test = [] {
        // (a) `min(a, b)` as written by `OpSelect (OpFOrdLessThan) %a %b`
        // returns `b` when either operand is NaN, while `GLSL.std.450 FMin`
        // returns the non-NaN operand, so the rewrite is not sound for floats
        // and must not happen. `%108`/`%109` are both floating-point and the
        // result is stored into the float member, so nothing here can be
        // constant-folded.
        auto float_select = make_w2a_alu_module(
            {.imports = w2a_glsl_import,
             .body = "%120 = OpConvertUToF %4 %106\n"
                     "%121 = OpFOrdLessThan %5 %108 %120\n"
                     "%122 = OpSelect %4 %121 %108 %120\n"
                     "OpStore %107 %122"});
        auto float_input = assemble_words(float_select, vulkan_env);
        expect_fixture_valid(float_input, vulkan_env);
        auto float_outcome = run_pass<spvtools::opt::SimplificationPass>(
            float_select, vulkan_env);
        expect_status(float_outcome, Pass::Status::SuccessWithoutChange,
                      "a float select must not become SMin/FMin");
        expect_preserved_contract(float_outcome);
        expect(float_outcome.words == float_input)
            << "the float select must stay byte-identical";
        expect(eq(count_opcodes(float_outcome.words, spv::Op::OpExtInst), 0u))
            << "no GLSL.std.450 min/max may appear for a float comparison";

        // (b) Without the `GLSL.std.450` import the integer rewrite has no
        // instruction set to emit into, so the select must be left alone.
        auto no_import = make_w2a_alu_module(
            {.body = "%120 = OpSLessThan %5 %103 %106\n"
                     "%121 = OpSelect %3 %120 %103 %106\n"
                     "OpStore %104 %121"});
        auto no_import_input = assemble_words(no_import, vulkan_env);
        auto no_import_outcome = run_pass<spvtools::opt::SimplificationPass>(
            no_import, vulkan_env);
        expect_status(no_import_outcome, Pass::Status::SuccessWithoutChange,
                      "an integer min/max pattern without the GLSL.std.450 "
                      "import must not be rewritten");
        expect_preserved_contract(no_import_outcome);
        expect(no_import_outcome.words == no_import_input)
            << "a select without the GLSL.std.450 import must stay "
               "byte-identical";
    };

    // --- 40. A03: cast chains and chained logical shifts -----------------
    "a03_cast_chain_and_shift_folds"_test = [] {
        // (a) `OpUConvert u16 (OpUConvert u32 %x_u16)` truncates a
        // zero-extended value, which is `%x_u16` itself. `Int16` is a Vulkan
        // 1.2 capability and the 16-bit value only lives in Function storage,
        // so the fixture validates in the shipping environment.
        auto round_trip = make_w2a_alu_module(
            {.capabilities = "OpCapability Int16",
             .types = "%20 = OpTypeInt 16 0",
             .body = "%120 = OpUConvert %20 %103\n"
                     "%121 = OpUConvert %3 %120\n"
                     "%122 = OpUConvert %20 %121\n"
                     "%123 = OpUConvert %3 %122\n"
                     "OpStore %104 %123"});
        auto round_trip_outcome = run_pass<spvtools::opt::SimplificationPass>(
            round_trip, vulkan_env);
        expect_status(round_trip_outcome, Pass::Status::SuccessWithChange,
                      "the truncating round trip must collapse onto %x_u16");
        expect_preserved_contract(round_trip_outcome);
        // The surviving `%121` is dead, but no DCE runs inside the folder, and
        // `%123` is a legitimate zero extension of the 16-bit value.
        expect_ir(round_trip_outcome.words,
                  make_w2a_alu_module(
                      {.capabilities = "OpCapability Int16",
                       .types = "%20 = OpTypeInt 16 0",
                       .body = "%120 = OpUConvert %20 %103\n"
                               "%121 = OpUConvert %3 %120\n"
                               "%123 = OpUConvert %3 %120\n"
                               "OpStore %104 %123"}),
                  vulkan_env,
                  "the round-tripped conversion must fold onto the u16 value");
        expect_fixed_point_and_deterministic<
            spvtools::opt::SimplificationPass>(round_trip, round_trip_outcome,
                                               "the u16 round trip");

        // (b) A mask that keeps every bit of the narrow type is a no-op.
        auto wide_mask = make_w2a_alu_module(
            {.capabilities = "OpCapability Int16",
             .types = "%20 = OpTypeInt 16 0",
             .constants = "%31 = OpConstant %3 65535",
             .body = "%120 = OpUConvert %20 %103\n"
                     "%121 = OpUConvert %3 %120\n"
                     "%122 = OpBitwiseAnd %3 %121 %31\n"
                     "OpStore %104 %122"});
        auto wide_mask_outcome = run_pass<spvtools::opt::SimplificationPass>(
            wide_mask, vulkan_env);
        expect_status(wide_mask_outcome, Pass::Status::SuccessWithChange,
                      "0xFFFF keeps every bit of a zero-extended u16");
        expect_preserved_contract(wide_mask_outcome);
        expect_ir(wide_mask_outcome.words,
                  make_w2a_alu_module(
                      {.capabilities = "OpCapability Int16",
                       .types = "%20 = OpTypeInt 16 0",
                       .constants = "%31 = OpConstant %3 65535",
                       .body = "%120 = OpUConvert %20 %103\n"
                               "%121 = OpUConvert %3 %120\n"
                               "OpStore %104 %121"}),
                  vulkan_env,
                  "the fully covering mask must be folded away");
        expect_fixed_point_and_deterministic<
            spvtools::opt::SimplificationPass>(wide_mask, wide_mask_outcome,
                                               "the u16 mask");

        // (c) Two chained logical shifts of the same direction merge into one
        // when the sum of the amounts is still in range.
        auto shift_left = make_w2a_alu_module(
            {.constants = "%31 = OpConstant %3 3\n"
                          "%32 = OpConstant %3 5\n"
                          "%33 = OpConstant %3 8",
             .body = "%120 = OpShiftLeftLogical %3 %103 %31\n"
                     "%121 = OpShiftLeftLogical %3 %120 %32\n"
                     "OpStore %104 %121"});
        auto shift_left_outcome = run_pass<spvtools::opt::SimplificationPass>(
            shift_left, vulkan_env);
        expect_status(shift_left_outcome, Pass::Status::SuccessWithChange,
                      "x << 3 << 5 must merge into x << 8");
        expect_preserved_contract(shift_left_outcome);
        expect_ir(shift_left_outcome.words,
                  make_w2a_alu_module(
                      {.constants = "%31 = OpConstant %3 3\n"
                                    "%32 = OpConstant %3 5\n"
                                    "%33 = OpConstant %3 8",
                       .body = "%120 = OpShiftLeftLogical %3 %103 %31\n"
                               "%121 = OpShiftLeftLogical %3 %103 %33\n"
                               "OpStore %104 %121"}),
                  vulkan_env, "the merged left shift must use the sum");
        expect_fixed_point_and_deterministic<
            spvtools::opt::SimplificationPass>(shift_left, shift_left_outcome,
                                               "the merged left shift");

        // (d) The same rule covers `OpShiftRightLogical`.
        auto shift_right = make_w2a_alu_module(
            {.constants = "%31 = OpConstant %3 3\n"
                          "%32 = OpConstant %3 5\n"
                          "%33 = OpConstant %3 8",
             .body = "%120 = OpShiftRightLogical %3 %103 %31\n"
                     "%121 = OpShiftRightLogical %3 %120 %32\n"
                     "OpStore %104 %121"});
        auto shift_right_outcome = run_pass<spvtools::opt::SimplificationPass>(
            shift_right, vulkan_env);
        expect_status(shift_right_outcome, Pass::Status::SuccessWithChange,
                      "x >> 3 >> 5 must merge into x >> 8");
        expect_preserved_contract(shift_right_outcome);
        expect_ir(shift_right_outcome.words,
                  make_w2a_alu_module(
                      {.constants = "%31 = OpConstant %3 3\n"
                                    "%32 = OpConstant %3 5\n"
                                    "%33 = OpConstant %3 8",
                       .body = "%120 = OpShiftRightLogical %3 %103 %31\n"
                               "%121 = OpShiftRightLogical %3 %103 %33\n"
                               "OpStore %104 %121"}),
                  vulkan_env, "the merged right shift must use the sum");
    };

    // --- 41. A03: the shift and mask folds must stay in range ------------
    "a03_shift_overflow_and_narrow_mask_negative_cases"_test = [] {
        // (a) 20 + 16 == 36 has shifted every bit out already, so the two-step
        // form and a single `<< 36` are not the same value: the merge must not
        // happen.
        auto overflow = make_w2a_alu_module(
            {.constants = "%31 = OpConstant %3 20\n"
                          "%32 = OpConstant %3 16",
             .body = "%120 = OpShiftLeftLogical %3 %103 %31\n"
                     "%121 = OpShiftLeftLogical %3 %120 %32\n"
                     "OpStore %104 %121"});
        auto overflow_input = assemble_words(overflow, vulkan_env);
        auto overflow_outcome = run_pass<spvtools::opt::SimplificationPass>(
            overflow, vulkan_env);
        expect_status(overflow_outcome, Pass::Status::SuccessWithoutChange,
                      "a merged shift amount of 36 is out of range and must "
                      "not be folded");
        expect_preserved_contract(overflow_outcome);
        expect(overflow_outcome.words == overflow_input)
            << "an out-of-range shift chain must stay byte-identical";
        expect_ir(overflow_outcome.words, overflow, vulkan_env,
                  "an out-of-range shift chain must keep its exact IR");

        // (b) `0xFF` drops bits 8..15 of the zero-extended value, so the mask
        // is not redundant and must survive.
        auto narrow_mask = make_w2a_alu_module(
            {.capabilities = "OpCapability Int16",
             .types = "%20 = OpTypeInt 16 0",
             .constants = "%31 = OpConstant %3 255",
             .body = "%120 = OpUConvert %20 %103\n"
                     "%121 = OpUConvert %3 %120\n"
                     "%122 = OpBitwiseAnd %3 %121 %31\n"
                     "OpStore %104 %122"});
        auto narrow_mask_input = assemble_words(narrow_mask, vulkan_env);
        auto narrow_mask_outcome = run_pass<spvtools::opt::SimplificationPass>(
            narrow_mask, vulkan_env);
        expect_status(narrow_mask_outcome, Pass::Status::SuccessWithoutChange,
                      "0xFF does not keep every bit of a zero-extended u16, so "
                      "the mask must not be folded away");
        expect_preserved_contract(narrow_mask_outcome);
        expect(narrow_mask_outcome.words == narrow_mask_input)
            << "a partially covering mask must stay byte-identical";
        expect_ir(narrow_mask_outcome.words, narrow_mask, vulkan_env,
                  "a partially covering mask must keep its exact IR");
    };

    // --- 42. A03: an extract is hoisted through a select -----------------
    "a03_composite_extract_through_select"_test = [] {
        // The condition is a scalar `OpTypeBool` and both composites are built
        // literally with one in-operand per element, so element 1 of the
        // selected value is `%106` or `%103` depending on the condition.
        constexpr std::string_view body =
            "%120 = OpINotEqual %5 %103 %6\n"
            "%121 = OpCompositeConstruct %20 %103 %106\n"
            "%122 = OpCompositeConstruct %20 %106 %103\n"
            "%123 = OpSelect %20 %120 %121 %122\n"
            "%124 = OpCompositeExtract %3 %123 1\n"
            "OpStore %104 %124";
        constexpr std::string_view expected_body =
            "%120 = OpINotEqual %5 %103 %6\n"
            "%121 = OpCompositeConstruct %20 %103 %106\n"
            "%122 = OpCompositeConstruct %20 %106 %103\n"
            "%123 = OpSelect %20 %120 %121 %122\n"
            "%124 = OpSelect %3 %120 %106 %103\n"
            "OpStore %104 %124";
        constexpr std::string_view vector2 = "%20 = OpTypeVector %3 2";

        auto fixture = make_w2a_alu_module({.types = vector2, .body = body});
        auto outcome = run_pass<spvtools::opt::SimplificationPass>(
            fixture, vulkan_env);
        expect_status(outcome, Pass::Status::SuccessWithChange,
                      "a scalar element extract must be hoisted through a "
                      "select of two composites");
        expect_preserved_contract(outcome);
        expect_ir(outcome.words,
                  make_w2a_alu_module({.types = vector2,
                                       .body = expected_body}),
                  vulkan_env,
                  "the hoisted extract must become a scalar select");
        expect_fixed_point_and_deterministic<
            spvtools::opt::SimplificationPass>(fixture, outcome,
                                               "the hoisted extract");

        // R8: the select carries `NoContraction` (a requirement, so it must be
        // unioned onto the rewritten instruction) while the extract carries
        // `RelaxedPrecision` (a permission, so it must be intersected away
        // because the select never had it).
        auto decorated = make_w2a_alu_module(
            {.decorations = "OpDecorate %123 NoContraction\n"
                            "OpDecorate %124 RelaxedPrecision",
             .types = vector2,
             .body = body});
        expect(decorated_targets(assemble_words(decorated, vulkan_env),
                                 spv::Decoration::NoContraction) ==
               std::vector<uint32_t>{123u});
        auto decorated_outcome = run_pass<spvtools::opt::SimplificationPass>(
            decorated, vulkan_env);
        expect_status(decorated_outcome, Pass::Status::SuccessWithChange,
                      "the decorated extract must still be hoisted");
        expect_preserved_contract(decorated_outcome);
        // `%123` is dead but is never removed by the folder, so it keeps its
        // own decoration; the requirement is *added* to the rewritten select.
        expect_ir(decorated_outcome.words,
                  make_w2a_alu_module(
                      {.decorations = "OpDecorate %123 NoContraction\n"
                                      "OpDecorate %124 NoContraction",
                       .types = vector2,
                       .body = expected_body}),
                  vulkan_env,
                  "the rewritten select must carry NoContraction and must not "
                  "carry RelaxedPrecision");
        expect(decorated_targets(decorated_outcome.words,
                                 spv::Decoration::NoContraction) ==
               (std::vector<uint32_t>{123u, 124u}))
            << "NoContraction must be added to the rewritten scalar select";
        expect(decorated_targets(decorated_outcome.words,
                                 spv::Decoration::RelaxedPrecision)
                   .empty())
            << "RelaxedPrecision must never be widened by the rewrite";
    };

    // --- 43. A03: shapes the extract hoist must refuse -------------------
    "a03_composite_extract_through_select_negative_cases"_test = [] {
        // (a) A vector-of-bool condition selects component-wise, so a single
        // scalar element cannot be hoisted through it.
        auto vector_condition = make_w2a_alu_module(
            {.types = "%20 = OpTypeVector %3 2\n"
                      "%21 = OpTypeVector %5 2",
             .body = "%120 = OpINotEqual %5 %103 %6\n"
                     "%121 = OpINotEqual %5 %106 %6\n"
                     "%122 = OpCompositeConstruct %21 %120 %121\n"
                     "%123 = OpCompositeConstruct %20 %103 %106\n"
                     "%124 = OpCompositeConstruct %20 %106 %103\n"
                     "%125 = OpSelect %20 %122 %123 %124\n"
                     "%126 = OpCompositeExtract %3 %125 1\n"
                     "OpStore %104 %126"});
        auto vector_condition_input = assemble_words(vector_condition, vulkan_env);
        auto vector_condition_outcome =
            run_pass<spvtools::opt::SimplificationPass>(vector_condition,
                                                        vulkan_env);
        expect_status(vector_condition_outcome,
                      Pass::Status::SuccessWithoutChange,
                      "a vector-of-bool condition must not hoist a scalar "
                      "element");
        expect_preserved_contract(vector_condition_outcome);
        expect(vector_condition_outcome.words == vector_condition_input)
            << "the vector-condition select must stay byte-identical";

        // (b) A concatenated `OpCompositeConstruct` (two vec2 into a vec4) has
        // fewer in-operands than the result has elements, so the literal index
        // does not address an in-operand and the extract must not be hoisted.
        auto concatenated = make_w2a_alu_module(
            {.types = "%20 = OpTypeVector %3 2\n"
                      "%21 = OpTypeVector %3 4",
             .body = "%120 = OpINotEqual %5 %103 %6\n"
                     "%121 = OpCompositeConstruct %20 %103 %106\n"
                     "%122 = OpCompositeConstruct %20 %106 %103\n"
                     "%123 = OpCompositeConstruct %21 %121 %122\n"
                     "%124 = OpCompositeConstruct %21 %122 %121\n"
                     "%125 = OpSelect %21 %120 %123 %124\n"
                     "%126 = OpCompositeExtract %3 %125 1\n"
                     "OpStore %104 %126"});
        auto concatenated_input = assemble_words(concatenated, vulkan_env);
        auto concatenated_outcome = run_pass<spvtools::opt::SimplificationPass>(
            concatenated, vulkan_env);
        expect_status(concatenated_outcome,
                      Pass::Status::SuccessWithoutChange,
                      "a concatenated composite construct must not resolve an "
                      "element by index");
        expect_preserved_contract(concatenated_outcome);
        expect(concatenated_outcome.words == concatenated_input)
            << "the concatenated composite must stay byte-identical";
    };

    // ---------------------------------------------------------------------
    // W2.2 (A13): `BitTrackingDCEPass`
    // ---------------------------------------------------------------------

    // --- 44. A13: dead high bits remove the whole OR ---------------------
    "bit_tracking_dce_eliminates_dead_high_bits_in_or_and_shift"_test = [] {
        // `(x & 0xFF) | (y << 8)` masked by `& 0xFF`: the only bits any consumer
        // can observe are 0..7, which `y << 8` can never drive, so the shift
        // and the surrounding `OpBitwiseOr` are both dead.
        auto fixture = make_w2a_alu_module(
            {.constants = "%31 = OpConstant %3 255\n"
                          "%32 = OpConstant %3 8",
             .body = "%120 = OpBitwiseAnd %3 %103 %31\n"
                     "%121 = OpShiftLeftLogical %3 %106 %32\n"
                     "%122 = OpBitwiseOr %3 %120 %121\n"
                     "%123 = OpBitwiseAnd %3 %122 %31\n"
                     "OpStore %104 %123"});
        auto outcome = run_pass<spvtools::opt::BitTrackingDCEPass>(
            fixture, vulkan_env);
        expect_status(outcome, Pass::Status::SuccessWithChange,
                      "the dead high-bit shift and the OR must be eliminated");
        expect_preserved_contract(outcome);
        expect_ir(outcome.words,
                  make_w2a_alu_module(
                      {.constants = "%31 = OpConstant %3 255\n"
                                    "%32 = OpConstant %3 8",
                       .body = "%120 = OpBitwiseAnd %3 %103 %31\n"
                               "%123 = OpBitwiseAnd %3 %120 %31\n"
                               "OpStore %104 %123"}),
                  vulkan_env,
                  "only the `x & 0xFF` computation may survive");
        expect(eq(count_opcodes(outcome.words, spv::Op::OpShiftLeftLogical), 0u))
            << "the dead shift must be removed";
        expect(eq(count_opcodes(outcome.words, spv::Op::OpBitwiseOr), 0u))
            << "the dead OR must be removed";
        expect_fixed_point_and_deterministic<spvtools::opt::BitTrackingDCEPass>(
            fixture, outcome, "the dead high bits");
    };

    // --- 45. A13: a fully dead bit-field insert collapses to its base ----
    "bit_tracking_dce_eliminates_dead_bitfield_insert"_test = [] {
        // `OpBitFieldInsert %base %ins 16 8` writes bits 16..23, and only bits
        // 0..7 are demanded, so the whole insert is the base value. The insert
        // value (`%119`, a pure integer computation) then has no demanded bit
        // left and is replaced by zero and removed.
        auto fixture = make_w2a_alu_module(
            {.constants = "%31 = OpConstant %3 255\n"
                          "%32 = OpConstant %3 16\n"
                          "%33 = OpConstant %3 8",
             .body = "%119 = OpIAdd %3 %106 %106\n"
                     "%120 = OpBitFieldInsert %3 %103 %119 %32 %33\n"
                     "%121 = OpBitwiseAnd %3 %120 %31\n"
                     "OpStore %104 %121"});
        auto outcome = run_pass<spvtools::opt::BitTrackingDCEPass>(
            fixture, vulkan_env);
        expect_status(outcome, Pass::Status::SuccessWithChange,
                      "an insert whose field is never demanded must collapse");
        expect_preserved_contract(outcome);
        expect_ir(outcome.words,
                  make_w2a_alu_module(
                      {.constants = "%31 = OpConstant %3 255\n"
                                    "%32 = OpConstant %3 16\n"
                                    "%33 = OpConstant %3 8",
                       .body = "%121 = OpBitwiseAnd %3 %103 %31\n"
                               "OpStore %104 %121"}),
                  vulkan_env,
                  "the insert and its dead insert value must be removed");
        expect(eq(count_opcodes(outcome.words, spv::Op::OpBitFieldInsert), 0u));
        expect(eq(count_opcodes(outcome.words, spv::Op::OpIAdd), 0u))
            << "the insert value computation must be removed";
        expect_fixed_point_and_deterministic<spvtools::opt::BitTrackingDCEPass>(
            fixture, outcome, "the dead bit-field insert");
    };

    // --- 46. A13: demand propagates through add, SRA and phi ------------
    "bit_tracking_dce_propagates_through_add_sra_and_phi"_test = [] {
        auto check = [](std::string_view label, const W2aModuleParts &input,
                        const W2aModuleParts &expected) {
            auto fixture = make_w2a_alu_module(input);
            auto outcome = run_pass<spvtools::opt::BitTrackingDCEPass>(
                fixture, vulkan_env);
            expect_status(outcome, Pass::Status::SuccessWithChange, label);
            expect_preserved_contract(outcome);
            expect_ir(outcome.words, make_w2a_alu_module(expected), vulkan_env,
                      label);
            expect_fixed_point_and_deterministic<
                spvtools::opt::BitTrackingDCEPass>(fixture, outcome, label);
        };

        // (a) Only the low byte of `(x << 8) + y` is observed, so the carry
        // chain above bit 7 is irrelevant and `x << 8` (whose known-zero mask
        // covers every demanded bit) is replaced by the zero constant.
        check("an OpIAdd only carries up to the highest demanded bit",
              {.constants = "%31 = OpConstant %3 8\n"
                            "%32 = OpConstant %3 255",
               .body = "%120 = OpShiftLeftLogical %3 %103 %31\n"
                       "%121 = OpIAdd %3 %120 %106\n"
                       "%122 = OpBitwiseAnd %3 %121 %32\n"
                       "OpStore %104 %122"},
              {.constants = "%31 = OpConstant %3 8\n"
                            "%32 = OpConstant %3 255",
               .body = "%121 = OpIAdd %3 %6 %106\n"
                       "%122 = OpBitwiseAnd %3 %121 %32\n"
                       "OpStore %104 %122"});

        // (b) `(x << 16) >>s 8` observed through `& 0xFF` never needs the
        // replicated sign bit, so the shift chain's operand is replaced by
        // zero.
        check("an SRA with no demanded sign bit drops its operand",
              {.constants = "%31 = OpConstant %3 16\n"
                            "%32 = OpConstant %3 8\n"
                            "%33 = OpConstant %3 255",
               .body = "%120 = OpShiftLeftLogical %3 %103 %31\n"
                       "%121 = OpShiftRightArithmetic %3 %120 %32\n"
                       "%122 = OpBitwiseAnd %3 %121 %33\n"
                       "OpStore %104 %122"},
              {.constants = "%31 = OpConstant %3 16\n"
                            "%32 = OpConstant %3 8\n"
                            "%33 = OpConstant %3 255",
               .body = "%121 = OpShiftRightArithmetic %3 %6 %32\n"
                       "%122 = OpBitwiseAnd %3 %121 %33\n"
                       "OpStore %104 %122"});

        // (c) The demand reaches the values feeding an `OpPhi` across a merge
        // point: both incoming values are only observed in bits 0..7, so the
        // arm-local `x << 8` collapses onto the zero constant and the phi keeps
        // two identical zero inputs.
        check("demand propagates into the incoming values of an OpPhi",
              {.constants = "%31 = OpConstant %3 8\n"
                            "%32 = OpConstant %3 255",
               .body = "%120 = OpINotEqual %5 %103 %6\n"
                       "OpSelectionMerge %123 None\n"
                       "OpBranchConditional %120 %122 %123\n"
                       "%122 = OpLabel\n"
                       "%121 = OpShiftLeftLogical %3 %103 %31\n"
                       "OpBranch %123\n"
                       "%123 = OpLabel\n"
                       "%124 = OpPhi %3 %6 %101 %121 %122\n"
                       "%125 = OpBitwiseAnd %3 %124 %32\n"
                       "OpStore %104 %125"},
              {.constants = "%31 = OpConstant %3 8\n"
                            "%32 = OpConstant %3 255",
               .body = "%120 = OpINotEqual %5 %103 %6\n"
                       "OpSelectionMerge %123 None\n"
                       "OpBranchConditional %120 %122 %123\n"
                       "%122 = OpLabel\n"
                       "OpBranch %123\n"
                       "%123 = OpLabel\n"
                       "%124 = OpPhi %3 %6 %101 %6 %122\n"
                       "%125 = OpBitwiseAnd %3 %124 %32\n"
                       "OpStore %104 %125"});

        // (d) A constant operand that already forces every demanded bit to one
        // makes the other operand irrelevant: `0xFF | x` observed through
        // `& 0xFF` is the constant.
        check("an OR covered by a constant operand collapses onto it",
              {.constants = "%31 = OpConstant %3 255",
               .body = "%120 = OpBitwiseOr %3 %31 %103\n"
                       "%121 = OpBitwiseAnd %3 %120 %31\n"
                       "OpStore %104 %121"},
              {.constants = "%31 = OpConstant %3 255",
               .body = "%121 = OpBitwiseAnd %3 %31 %31\n"
                       "OpStore %104 %121"});
    };

    // --- 47. A13: a demanded bit or an unmodelled shift keeps the code --
    "bit_tracking_dce_negative_preserves_demanded_and_side_effects"_test = [] {
        constexpr std::string_view shift_by_eight = "%31 = OpConstant %3 8";

        // (a) The shift result is stored directly, so every bit is observed.
        auto stored = make_w2a_alu_module(
            {.constants = shift_by_eight,
             .body = "%120 = OpShiftLeftLogical %3 %103 %31\n"
                     "OpStore %104 %120"});
        auto stored_input = assemble_words(stored, vulkan_env);
        auto stored_outcome = run_pass<spvtools::opt::BitTrackingDCEPass>(
            stored, vulkan_env);
        expect_status(stored_outcome, Pass::Status::SuccessWithoutChange,
                      "a directly stored value has every bit demanded");
        expect_preserved_contract(stored_outcome);
        expect(stored_outcome.words == stored_input)
            << "a directly stored shift must stay byte-identical";

        // (b) A bool comparison observes every bit of its operands.
        auto compared = make_w2a_alu_module(
            {.constants = "%31 = OpConstant %3 8\n"
                          "%32 = OpConstant %3 255",
             .body = "%120 = OpShiftLeftLogical %3 %103 %31\n"
                     "%121 = OpIEqual %5 %120 %32\n"
                     "%122 = OpSelect %3 %121 %103 %6\n"
                     "OpStore %104 %122"});
        auto compared_input = assemble_words(compared, vulkan_env);
        auto compared_outcome = run_pass<spvtools::opt::BitTrackingDCEPass>(
            compared, vulkan_env);
        expect_status(compared_outcome, Pass::Status::SuccessWithoutChange,
                      "an OpIEqual operand has every bit demanded");
        expect_preserved_contract(compared_outcome);
        expect(compared_outcome.words == compared_input)
            << "a compared shift must stay byte-identical";

        // (b2) The counterpart of the sign-bit propagation case: when the high
        // bits of an arithmetic right shift *are* observed, the replicated sign
        // bit becomes a demanded bit of the source, so the `x << 8` feeding it
        // must not be replaced by zero even though its known-zero mask covers
        // everything the low bits would need.
        auto sign_bit_demanded = make_w2a_alu_module(
            {.constants = "%31 = OpConstant %3 8\n"
                          "%32 = OpConstant %3 8\n"
                          "%33 = OpConstant %3 4278190080",
             .body = "%120 = OpShiftLeftLogical %3 %103 %31\n"
                     "%121 = OpShiftRightArithmetic %3 %120 %32\n"
                     "%122 = OpBitwiseAnd %3 %121 %33\n"
                     "OpStore %104 %122"});
        auto sign_bit_input = assemble_words(sign_bit_demanded, vulkan_env);
        expect_fixture_valid(sign_bit_input, vulkan_env);
        auto sign_bit_outcome = run_pass<spvtools::opt::BitTrackingDCEPass>(
            sign_bit_demanded, vulkan_env);
        expect_status(sign_bit_outcome, Pass::Status::SuccessWithoutChange,
                      "a demanded sign bit must keep the arithmetic shift's "
                      "operand alive");
        expect_preserved_contract(sign_bit_outcome);
        expect(sign_bit_outcome.words == sign_bit_input)
            << "a sign-bit-demanding SRA must stay byte-identical";
        expect(eq(count_opcodes(sign_bit_outcome.words,
                                spv::Op::OpShiftLeftLogical),
                  1u))
            << "the operand of the sign-filling shift must not be replaced by "
               "zero";

        // (c) An `OpAccessChain` index observes every bit as well.
        auto indexed = make_w2a_alu_module(
            {.types = "%20 = OpConstant %3 32\n"
                      "%21 = OpTypeArray %3 %20\n"
                      "%22 = OpTypePointer Function %21\n"
                      "%23 = OpTypePointer Function %3",
             .constants = shift_by_eight,
             .locals = "%110 = OpVariable %22 Function",
             .body = "%120 = OpShiftLeftLogical %3 %103 %31\n"
                     "%121 = OpAccessChain %23 %110 %120\n"
                     "%122 = OpLoad %3 %121\n"
                     "OpStore %104 %122"});
        auto indexed_input = assemble_words(indexed, vulkan_env);
        auto indexed_outcome = run_pass<spvtools::opt::BitTrackingDCEPass>(
            indexed, vulkan_env);
        expect_status(indexed_outcome, Pass::Status::SuccessWithoutChange,
                      "an access-chain index has every bit demanded");
        expect_preserved_contract(indexed_outcome);
        expect(indexed_outcome.words == indexed_input)
            << "an indexed shift must stay byte-identical";

        // (d) A shift amount the pass cannot model (`40 >= 32`) leaves the
        // whole expression alone instead of guessing.
        auto out_of_range = make_w2a_alu_module(
            {.constants = "%31 = OpConstant %3 40\n"
                          "%32 = OpConstant %3 255",
             .body = "%120 = OpShiftLeftLogical %3 %103 %31\n"
                     "%121 = OpBitwiseAnd %3 %120 %32\n"
                     "OpStore %104 %121"});
        auto out_of_range_input = assemble_words(out_of_range, vulkan_env);
        auto out_of_range_outcome = run_pass<spvtools::opt::BitTrackingDCEPass>(
            out_of_range, vulkan_env);
        expect_status(out_of_range_outcome,
                      Pass::Status::SuccessWithoutChange,
                      "an out-of-range shift amount must not be modelled");
        expect_preserved_contract(out_of_range_outcome);
        expect(out_of_range_outcome.words == out_of_range_input)
            << "an out-of-range shift must stay byte-identical";
    };

    // --- 48. A13: operand forwarding reconciles the surviving decorations -
    "bit_tracking_dce_reconciles_relaxed_precision"_test = [] {
        // `%120` (the OR) is not decorated, `%119` (its left operand) carries
        // `RelaxedPrecision`. Forwarding the OR onto `%119` must remove
        // `RelaxedPrecision` from `%119` instead of silently degrading the
        // precision the author asked for.
        constexpr std::string_view constants = "%31 = OpConstant %3 8\n"
                                              "%32 = OpConstant %3 255";
        auto fixture = make_w2a_alu_module(
            {.decorations = "OpDecorate %119 RelaxedPrecision",
             .constants = constants,
             .body = "%119 = OpIAdd %3 %103 %106\n"
                     "%122 = OpShiftLeftLogical %3 %106 %31\n"
                     "%120 = OpBitwiseOr %3 %119 %122\n"
                     "%121 = OpBitwiseAnd %3 %120 %32\n"
                     "OpStore %104 %121"});
        expect(decorated_targets(assemble_words(fixture, vulkan_env),
                                 spv::Decoration::RelaxedPrecision) ==
               std::vector<uint32_t>{119u});
        auto outcome = run_pass<spvtools::opt::BitTrackingDCEPass>(
            fixture, vulkan_env);
        expect_status(outcome, Pass::Status::SuccessWithChange,
                      "the covered OR must be forwarded onto its operand");
        expect_preserved_contract(outcome);
        expect_ir(outcome.words,
                  make_w2a_alu_module(
                      {.constants = constants,
                       .body = "%119 = OpIAdd %3 %103 %106\n"
                               "%121 = OpBitwiseAnd %3 %119 %32\n"
                               "OpStore %104 %121"}),
                  vulkan_env,
                  "the forwarded OR must leave the operand arithmetic intact");
        expect(decorated_targets(outcome.words,
                                 spv::Decoration::RelaxedPrecision)
                   .empty())
            << "the surviving operand must lose RelaxedPrecision";
        expect_fixed_point_and_deterministic<spvtools::opt::BitTrackingDCEPass>(
            fixture, outcome, "the forwarded OR");
    };

    // ---------------------------------------------------------------------
    // W2.3 (B01): `LoadCSEPass`
    // ---------------------------------------------------------------------

    // --- 49. B01: same-block and dominated duplicate loads ----------------
    "load_cse_eliminates_redundant_same_block_and_dominated_loads"_test = [] {
        // (a) Three storage classes, one block. The `OpStore` to the *other*
        // struct member (`%103`, `Offset 4`) is provably disjoint from the
        // cached `Offset 0` load, so it must not invalidate it.
        constexpr std::string_view types =
            "%20 = OpTypeStruct %3\n"
            "%21 = OpTypePointer Uniform %20\n"
            "%22 = OpTypePointer Uniform %3\n"
            "%23 = OpTypePointer Function %3";
        constexpr std::string_view decorations =
            "OpDecorate %20 Block\n"
            "OpMemberDecorate %20 0 Offset 0\n"
            "OpDecorate %1002 DescriptorSet 1\n"
            "OpDecorate %1002 Binding 0";
        constexpr std::string_view globals = "%1002 = OpVariable %21 Uniform";
        constexpr std::string_view locals = "%110 = OpVariable %23 Function";
        constexpr std::string_view body =
            "%120 = OpLoad %3 %102\n"
            "%121 = OpIAdd %3 %120 %120\n"
            "OpStore %103 %121\n"
            "%122 = OpLoad %3 %102\n"
            "%123 = OpIAdd %3 %121 %122\n"
            "%124 = OpLoad %3 %112\n"
            "%125 = OpLoad %3 %112\n"
            "%126 = OpIAdd %3 %123 %125\n"
            "%127 = OpLoad %3 %110\n"
            "%128 = OpLoad %3 %110\n"
            "%129 = OpIAdd %3 %126 %128\n"
            "OpStore %104 %129";
        constexpr std::string_view expected_body =
            "%120 = OpLoad %3 %102\n"
            "%121 = OpIAdd %3 %120 %120\n"
            "OpStore %103 %121\n"
            "%123 = OpIAdd %3 %121 %120\n"
            "%124 = OpLoad %3 %112\n"
            "%126 = OpIAdd %3 %123 %124\n"
            "%127 = OpLoad %3 %110\n"
            "%129 = OpIAdd %3 %126 %127\n"
            "OpStore %104 %129";
        auto same_block = make_w2a_memory_module({.interfaces = " %1002",
                                                 .decorations = decorations,
                                                 .types = types,
                                                 .globals = globals,
                                                 .locals = locals,
                                                 .header =
                                                     "%112 = OpAccessChain "
                                                     "%22 %1002 %6",
                                                 .body = body});
        auto same_block_outcome = run_pass<spvtools::opt::LoadCSEPass>(
            same_block, vulkan_env);
        expect_status(same_block_outcome, Pass::Status::SuccessWithChange,
                      "the duplicate StorageBuffer/Uniform/Function loads must "
                      "be eliminated");
        expect_preserved_contract(same_block_outcome);
        expect_ir(same_block_outcome.words,
                  make_w2a_memory_module({.interfaces = " %1002",
                                          .decorations = decorations,
                                          .types = types,
                                          .globals = globals,
                                          .locals = locals,
                                          .header = "%112 = OpAccessChain "
                                                    "%22 %1002 %6",
                                          .body = expected_body}),
                  vulkan_env,
                  "a store to a disjoint struct member must not invalidate the "
                  "cached load");
        expect(eq(count_opcodes(same_block_outcome.words, spv::Op::OpLoad), 3u))
            << "exactly one load per storage class may survive";
        expect_fixed_point_and_deterministic<spvtools::opt::LoadCSEPass>(
            same_block, same_block_outcome, "the same-block duplicates");

        // (b) The same load repeated in a block that has a single predecessor
        // dominated by the load's block must reuse the dominating load.
        auto dominated = make_w2a_memory_module(
            {.body = "%120 = OpLoad %3 %102\n"
                     "%121 = OpINotEqual %5 %120 %6\n"
                     "OpSelectionMerge %123 None\n"
                     "OpBranchConditional %121 %122 %123\n"
                     "%122 = OpLabel\n"
                     "%124 = OpLoad %3 %102\n"
                     "%125 = OpIAdd %3 %120 %124\n"
                     "OpBranch %123\n"
                     "%123 = OpLabel\n"
                     "%126 = OpPhi %3 %6 %101 %125 %122\n"
                     "OpStore %104 %126"});
        auto dominated_outcome = run_pass<spvtools::opt::LoadCSEPass>(
            dominated, vulkan_env);
        expect_status(dominated_outcome, Pass::Status::SuccessWithChange,
                      "a load in a single-pred dominated block must reuse the "
                      "dominating load");
        expect_preserved_contract(dominated_outcome);
        expect_ir(dominated_outcome.words,
                  make_w2a_memory_module(
                      {.body = "%120 = OpLoad %3 %102\n"
                               "%121 = OpINotEqual %5 %120 %6\n"
                               "OpSelectionMerge %123 None\n"
                               "OpBranchConditional %121 %122 %123\n"
                               "%122 = OpLabel\n"
                               "%125 = OpIAdd %3 %120 %120\n"
                               "OpBranch %123\n"
                               "%123 = OpLabel\n"
                               "%126 = OpPhi %3 %6 %101 %125 %122\n"
                               "OpStore %104 %126"}),
                  vulkan_env,
                  "the dominated duplicate load must be replaced by the "
                  "dominating one");
        expect_fixed_point_and_deterministic<spvtools::opt::LoadCSEPass>(
            dominated, dominated_outcome, "the dominated duplicate");
    };

    // --- 50. B01: an aliased write and a merge point stop the CSE --------
    "load_cse_preserves_aliased_ssbo_write_and_merge"_test = [] {
        // (a) Both views are `Aliased`, so a store through `%1001` may write
        // the bytes the second load of `%1000` reads: that load must stay.
        auto aliased = make_w2a_memory_module(
            {.decorations = "OpDecorate %1000 Aliased\n"
                            "OpDecorate %1001 Aliased",
             .body = "%120 = OpLoad %3 %102\n"
                     "OpStore %104 %120\n"
                     "%121 = OpLoad %3 %102\n"
                     "%122 = OpIAdd %3 %120 %121\n"
                     "OpStore %103 %122"});
        auto aliased_input = assemble_words(aliased, vulkan_env);
        expect_fixture_valid(aliased_input, vulkan_env);
        auto aliased_outcome = run_pass<spvtools::opt::LoadCSEPass>(
            aliased, vulkan_env);
        expect_status(aliased_outcome, Pass::Status::SuccessWithoutChange,
                      "a store through an Aliased view must invalidate the "
                      "cached load");
        expect_preserved_contract(aliased_outcome);
        expect(aliased_outcome.words == aliased_input)
            << "an aliased store between two loads must leave the module "
               "byte-identical";

        // (b) A writable load before a diamond merge must not be reused after
        // the merge: without MemorySSA the only sound answer is "the merge may
        // have written it".
        auto merge = make_w2a_memory_module(
            {.body = "%120 = OpLoad %3 %102\n"
                     "%121 = OpINotEqual %5 %120 %6\n"
                     "OpSelectionMerge %123 None\n"
                     "OpBranchConditional %121 %122 %123\n"
                     "%122 = OpLabel\n"
                     "OpBranch %123\n"
                     "%123 = OpLabel\n"
                     "%124 = OpLoad %3 %102\n"
                     "OpStore %104 %124"});
        auto merge_input = assemble_words(merge, vulkan_env);
        auto merge_outcome = run_pass<spvtools::opt::LoadCSEPass>(
            merge, vulkan_env);
        expect_status(merge_outcome, Pass::Status::SuccessWithoutChange,
                      "a writable load must not be reused across a merge "
                      "point");
        expect_preserved_contract(merge_outcome);
        expect(merge_outcome.words == merge_input)
            << "a load across a merge point must stay byte-identical";
    };

    // --- 51. B01: a read-only buffer survives a merge and a call ---------
    "load_cse_reuses_non_aliased_nonwritable_across_merge_and_call"_test = [] {
        // (a) A `NonWritable` buffer that nothing may alias is unchanged by
        // every unknown write, so the load survives the merge point.
        auto across_merge = make_w2a_memory_module(
            {.decorations = "OpDecorate %1000 NonWritable",
             .body = "%120 = OpLoad %3 %102\n"
                     "%121 = OpINotEqual %5 %120 %6\n"
                     "OpSelectionMerge %123 None\n"
                     "OpBranchConditional %121 %122 %123\n"
                     "%122 = OpLabel\n"
                     "OpBranch %123\n"
                     "%123 = OpLabel\n"
                     "%124 = OpLoad %3 %102\n"
                     "OpStore %104 %124"});
        auto across_merge_outcome = run_pass<spvtools::opt::LoadCSEPass>(
            across_merge, vulkan_env);
        expect_status(across_merge_outcome, Pass::Status::SuccessWithChange,
                      "a NonWritable load must survive a merge point");
        expect_preserved_contract(across_merge_outcome);
        expect_ir(across_merge_outcome.words,
                  make_w2a_memory_module(
                      {.decorations = "OpDecorate %1000 NonWritable",
                       .body = "%120 = OpLoad %3 %102\n"
                               "%121 = OpINotEqual %5 %120 %6\n"
                               "OpSelectionMerge %123 None\n"
                               "OpBranchConditional %121 %122 %123\n"
                               "%122 = OpLabel\n"
                               "OpBranch %123\n"
                               "%123 = OpLabel\n"
                               "OpStore %104 %120"}),
                  vulkan_env,
                  "the post-merge load must be replaced by the dominating one");
        expect_fixed_point_and_deterministic<spvtools::opt::LoadCSEPass>(
            across_merge, across_merge_outcome, "the NonWritable merge");

        // (b) The same buffer also survives an `OpFunctionCall`, which may
        // write every writable pointer but no read-only buffer.
        auto across_call = make_w2a_memory_module(
            {.decorations = "OpDecorate %1000 NonWritable",
             .types = "%20 = OpTypeFunction %3",
             .body = "%120 = OpLoad %3 %102\n"
                     "%121 = OpFunctionCall %3 %130\n"
                     "%122 = OpLoad %3 %102\n"
                     "%123 = OpIAdd %3 %120 %122\n"
                     "OpStore %104 %123",
             .functions = "%130 = OpFunction %3 None %20\n"
                          "%131 = OpLabel\n"
                          "OpReturnValue %6\n"
                          "OpFunctionEnd"});
        auto across_call_outcome = run_pass<spvtools::opt::LoadCSEPass>(
            across_call, vulkan_env);
        expect_status(across_call_outcome, Pass::Status::SuccessWithChange,
                      "a NonWritable load must survive an OpFunctionCall");
        expect_preserved_contract(across_call_outcome);
        expect_ir(across_call_outcome.words,
                  make_w2a_memory_module(
                      {.decorations = "OpDecorate %1000 NonWritable",
                       .types = "%20 = OpTypeFunction %3",
                       .body = "%120 = OpLoad %3 %102\n"
                               "%121 = OpFunctionCall %3 %130\n"
                               "%123 = OpIAdd %3 %120 %120\n"
                               "OpStore %104 %123",
                       .functions = "%130 = OpFunction %3 None %20\n"
                                    "%131 = OpLabel\n"
                                    "OpReturnValue %6\n"
                                    "OpFunctionEnd"}),
                  vulkan_env,
                  "the post-call load must be replaced by the dominating one");

        // (c) `NonWritable` alone is not enough when the view is also
        // `Aliased`: a writable view may share its bytes, so the load must not
        // survive the merge.
        auto aliased_readonly = make_w2a_memory_module(
            {.decorations = "OpDecorate %1000 NonWritable\n"
                            "OpDecorate %1000 Aliased",
             .body = "%120 = OpLoad %3 %102\n"
                     "%121 = OpINotEqual %5 %120 %6\n"
                     "OpSelectionMerge %123 None\n"
                     "OpBranchConditional %121 %122 %123\n"
                     "%122 = OpLabel\n"
                     "OpBranch %123\n"
                     "%123 = OpLabel\n"
                     "%124 = OpLoad %3 %102\n"
                     "OpStore %104 %124"});
        auto aliased_readonly_input =
            assemble_words(aliased_readonly, vulkan_env);
        expect_fixture_valid(aliased_readonly_input, vulkan_env);
        auto aliased_readonly_outcome = run_pass<spvtools::opt::LoadCSEPass>(
            aliased_readonly, vulkan_env);
        expect_status(aliased_readonly_outcome,
                      Pass::Status::SuccessWithoutChange,
                      "a NonWritable but Aliased load must not survive a merge "
                      "point");
        expect_preserved_contract(aliased_readonly_outcome);
        expect(aliased_readonly_outcome.words == aliased_readonly_input)
            << "an aliased read-only view must stay byte-identical";
    };

    // --- 52. B01: loops, barriers and observed loads stop the CSE --------
    "load_cse_blocks_cross_loop_hoisting_and_volatile_barriers"_test = [] {
        // (a) A load before a loop and the identical load in the loop body must
        // not be merged: that would carry a live range into the loop and cost
        // the driver its memory-level parallelism.
        auto loop = make_w2a_memory_module(
            {.body = "%120 = OpLoad %3 %102\n"
                     "OpBranch %121\n"
                     "%121 = OpLabel\n"
                     "%122 = OpPhi %3 %6 %101 %123 %124\n"
                     "%126 = OpULessThan %5 %122 %7\n"
                     "OpLoopMerge %125 %124 None\n"
                     "OpBranchConditional %126 %127 %125\n"
                     "%127 = OpLabel\n"
                     "%123 = OpLoad %3 %102\n"
                     "OpBranch %124\n"
                     "%124 = OpLabel\n"
                     "OpBranch %121\n"
                     "%125 = OpLabel\n"
                     "OpStore %104 %122"});
        auto loop_input = assemble_words(loop, vulkan_env);
        expect_fixture_valid(loop_input, vulkan_env);
        auto loop_outcome = run_pass<spvtools::opt::LoadCSEPass>(loop,
                                                                vulkan_env);
        expect_status(loop_outcome, Pass::Status::SuccessWithoutChange,
                      "a load must never be extended across a loop boundary");
        expect_preserved_contract(loop_outcome);
        expect(loop_outcome.words == loop_input)
            << "a cross-loop duplicate load must stay byte-identical";

        // (b) `OpControlBarrier` and (c) `OpMemoryBarrier` make every cached
        // load observable, so the second load must stay.
        constexpr std::string_view barrier_types =
            "%20 = OpTypeInt 32 0\n"
            "%21 = OpConstant %20 2\n"
            "%22 = OpConstant %20 264";
        auto control_barrier = make_w2a_memory_module(
            {.types = barrier_types,
             .body = "%120 = OpLoad %3 %102\n"
                     "OpControlBarrier %21 %21 %22\n"
                     "%121 = OpLoad %3 %102\n"
                     "%122 = OpIAdd %3 %120 %121\n"
                     "OpStore %104 %122"});
        auto control_barrier_input =
            assemble_words(control_barrier, vulkan_env);
        expect_fixture_valid(control_barrier_input, vulkan_env);
        auto control_barrier_outcome = run_pass<spvtools::opt::LoadCSEPass>(
            control_barrier, vulkan_env);
        expect_status(control_barrier_outcome,
                      Pass::Status::SuccessWithoutChange,
                      "an OpControlBarrier must invalidate every cached load");
        expect_preserved_contract(control_barrier_outcome);
        expect(control_barrier_outcome.words == control_barrier_input)
            << "a load around a control barrier must stay byte-identical";

        auto memory_barrier = make_w2a_memory_module(
            {.types = barrier_types,
             .body = "%120 = OpLoad %3 %102\n"
                     "OpMemoryBarrier %21 %22\n"
                     "%121 = OpLoad %3 %102\n"
                     "%122 = OpIAdd %3 %120 %121\n"
                     "OpStore %104 %122"});
        auto memory_barrier_input = assemble_words(memory_barrier, vulkan_env);
        expect_fixture_valid(memory_barrier_input, vulkan_env);
        auto memory_barrier_outcome = run_pass<spvtools::opt::LoadCSEPass>(
            memory_barrier, vulkan_env);
        expect_status(memory_barrier_outcome,
                      Pass::Status::SuccessWithoutChange,
                      "an OpMemoryBarrier must invalidate every cached load");
        expect_preserved_contract(memory_barrier_outcome);
        expect(memory_barrier_outcome.words == memory_barrier_input)
            << "a load around a memory barrier must stay byte-identical";

        // (d) Two indistinguishable `Volatile` loads are two observations.
        auto volatile_pair = make_w2a_memory_module(
            {.body = "%120 = OpLoad %3 %102 Volatile\n"
                     "%121 = OpLoad %3 %102 Volatile\n"
                     "%122 = OpIAdd %3 %120 %121\n"
                     "OpStore %104 %122"});
        auto volatile_input = assemble_words(volatile_pair, vulkan_env);
        expect_fixture_valid(volatile_input, vulkan_env);
        auto volatile_outcome = run_pass<spvtools::opt::LoadCSEPass>(
            volatile_pair, vulkan_env);
        expect_status(volatile_outcome, Pass::Status::SuccessWithoutChange,
                      "two Volatile loads must never be merged");
        expect_preserved_contract(volatile_outcome);
        expect(volatile_outcome.words == volatile_input)
            << "a volatile load pair must stay byte-identical";

        // (e) A `Coherent` variable makes every access an ordering point.
        auto coherent_pair = make_w2a_memory_module(
            {.decorations = "OpDecorate %1000 Coherent",
             .body = "%120 = OpLoad %3 %102\n"
                     "%121 = OpLoad %3 %102\n"
                     "%122 = OpIAdd %3 %120 %121\n"
                     "OpStore %104 %122"});
        auto coherent_input = assemble_words(coherent_pair, vulkan_env);
        expect_fixture_valid(coherent_input, vulkan_env);
        auto coherent_outcome = run_pass<spvtools::opt::LoadCSEPass>(
            coherent_pair, vulkan_env);
        expect_status(coherent_outcome, Pass::Status::SuccessWithoutChange,
                      "a Coherent load must never be reused");
        expect_preserved_contract(coherent_outcome);
        expect(coherent_outcome.words == coherent_input)
            << "a coherent load pair must stay byte-identical";
    };

    // --- 53. B01: the surviving load loses a widened precision -----------
    "load_cse_reconciles_relaxed_precision"_test = [] {
        constexpr std::string_view body =
            "%120 = OpLoad %3 %102\n"
            "%121 = OpLoad %3 %102\n"
            "%122 = OpIAdd %3 %120 %121\n"
            "OpStore %104 %122";
        constexpr std::string_view expected_body =
            "%120 = OpLoad %3 %102\n"
            "%122 = OpIAdd %3 %120 %120\n"
            "OpStore %104 %122";

        // (a) The dominating load carries `RelaxedPrecision` and the redundant
        // one does not, so the surviving load must lose it: the redundant load
        // was a strict-precision read of the same location.
        auto dominating_relaxed = make_w2a_memory_module(
            {.decorations = "OpDecorate %120 RelaxedPrecision", .body = body});
        expect(decorated_targets(assemble_words(dominating_relaxed, vulkan_env),
                                 spv::Decoration::RelaxedPrecision) ==
               std::vector<uint32_t>{120u});
        auto dominating_outcome = run_pass<spvtools::opt::LoadCSEPass>(
            dominating_relaxed, vulkan_env);
        expect_status(dominating_outcome, Pass::Status::SuccessWithChange,
                      "the redundant load must still be eliminated");
        expect_preserved_contract(dominating_outcome);
        expect_ir(dominating_outcome.words,
                  make_w2a_memory_module({.body = expected_body}), vulkan_env,
                  "the surviving load must lose RelaxedPrecision");
        expect(decorated_targets(dominating_outcome.words,
                                 spv::Decoration::RelaxedPrecision)
                   .empty())
            << "RelaxedPrecision must be removed from the surviving load";
        expect_fixed_point_and_deterministic<spvtools::opt::LoadCSEPass>(
            dominating_relaxed, dominating_outcome, "the relaxed dominating load");

        // (b) The opposite direction must never *widen* precision: a
        // `RelaxedPrecision` on the redundant load must not spread onto the
        // strict-precision load that survives.
        auto dominated_relaxed = make_w2a_memory_module(
            {.decorations = "OpDecorate %121 RelaxedPrecision", .body = body});
        auto dominated_outcome = run_pass<spvtools::opt::LoadCSEPass>(
            dominated_relaxed, vulkan_env);
        expect_status(dominated_outcome, Pass::Status::SuccessWithChange,
                      "the redundant relaxed load must still be eliminated");
        expect_preserved_contract(dominated_outcome);
        expect(decorated_targets(dominated_outcome.words,
                                 spv::Decoration::RelaxedPrecision)
                   .empty())
            << "RelaxedPrecision must never be widened onto the surviving load";
    };

    // ---------------------------------------------------------------------
    // W2.4 (A08): `DeadStoreElimPass`
    // ---------------------------------------------------------------------

    // --- 54. A08: an overwritten store is dead ----------------------------
    "dead_store_elim_removes_overwritten_same_block_store"_test = [] {
        // (a) A `StorageBuffer` store overwritten in the same block, with a load
        // of the *disjoint* second struct member in between. The load cannot
        // observe `Offset 0`, so the first store is still dead.
        auto ssbo = make_w2a_memory_module(
            {.body = "OpStore %102 %6\n"
                     "%110 = OpLoad %3 %103\n"
                     "OpStore %102 %7\n"
                     "OpStore %104 %110"});
        auto ssbo_outcome = run_pass<spvtools::opt::DeadStoreElimPass>(
            ssbo, vulkan_env);
        expect_status(ssbo_outcome, Pass::Status::SuccessWithChange,
                      "a store overwritten in the same block must be removed");
        expect_preserved_contract(ssbo_outcome);
        expect_ir(ssbo_outcome.words,
                  make_w2a_memory_module(
                      {.body = "%110 = OpLoad %3 %103\n"
                               "OpStore %102 %7\n"
                               "OpStore %104 %110"}),
                  vulkan_env,
                  "a load from a disjoint struct member must not save the store");
        expect(eq(count_opcodes(ssbo_outcome.words, spv::Op::OpStore), 2u));
        expect_fixed_point_and_deterministic<spvtools::opt::DeadStoreElimPass>(
            ssbo, ssbo_outcome, "the overwritten SSBO store");

        // (b) The same rule for a `Function` aggregate slot, which is where the
        // scalarized spills the pass is meant for live.
        auto function_slot = make_w2a_memory_module(
            {.types = "%20 = OpTypePointer Function %3",
             .locals = "%110 = OpVariable %20 Function",
             .body = "OpStore %110 %6\n"
                     "OpStore %110 %7\n"
                     "%111 = OpLoad %3 %110\n"
                     "OpStore %104 %111"});
        auto function_outcome = run_pass<spvtools::opt::DeadStoreElimPass>(
            function_slot, vulkan_env);
        expect_status(function_outcome, Pass::Status::SuccessWithChange,
                      "an overwritten Function store must be removed");
        expect_preserved_contract(function_outcome);
        expect_ir(function_outcome.words,
                  make_w2a_memory_module(
                      {.types = "%20 = OpTypePointer Function %3",
                       .locals = "%110 = OpVariable %20 Function",
                       .body = "OpStore %110 %7\n"
                               "%111 = OpLoad %3 %110\n"
                               "OpStore %104 %111"}),
                  vulkan_env,
                  "the first of two Function stores must be removed");
        expect_fixed_point_and_deterministic<spvtools::opt::DeadStoreElimPass>(
            function_slot, function_outcome, "the overwritten Function store");
    };

    // --- 55. A08: a read, an alias or a barrier saves the store ----------
    "dead_store_elim_negative_preserves_intervening_read_and_alias"_test = [] {
        // (a) A load of the very same address between the stores observes the
        // earlier value.
        auto same_address = make_w2a_memory_module(
            {.body = "OpStore %102 %6\n"
                     "%110 = OpLoad %3 %102\n"
                     "OpStore %102 %7\n"
                     "OpStore %104 %110"});
        auto same_address_input = assemble_words(same_address, vulkan_env);
        expect_fixture_valid(same_address_input, vulkan_env);
        auto same_address_outcome = run_pass<spvtools::opt::DeadStoreElimPass>(
            same_address, vulkan_env);
        expect_status(same_address_outcome,
                      Pass::Status::SuccessWithoutChange,
                      "a read of the same address between the stores must keep "
                      "both");
        expect_preserved_contract(same_address_outcome);
        expect(same_address_outcome.words == same_address_input)
            << "a read between two stores must stay byte-identical";

        // (b) An `Aliased` view of a different block may read the same bytes.
        auto aliased_read = make_w2a_memory_module(
            {.decorations = "OpDecorate %1000 Aliased\n"
                            "OpDecorate %1001 Aliased",
             .body = "OpStore %102 %6\n"
                     "%110 = OpLoad %3 %104\n"
                     "OpStore %102 %7\n"
                     "OpStore %105 %110"});
        auto aliased_read_input = assemble_words(aliased_read, vulkan_env);
        expect_fixture_valid(aliased_read_input, vulkan_env);
        auto aliased_read_outcome = run_pass<spvtools::opt::DeadStoreElimPass>(
            aliased_read, vulkan_env);
        expect_status(aliased_read_outcome, Pass::Status::SuccessWithoutChange,
                      "an aliased read between the stores must keep both");
        expect_preserved_contract(aliased_read_outcome);
        expect(aliased_read_outcome.words == aliased_read_input)
            << "an aliased read between two stores must stay byte-identical";

        // (c) A barrier, a call, a volatile store and a type-punned store all
        // end the straight-line region: every one of them must keep both
        // stores.
        auto barrier = make_w2a_memory_module(
            {.types = "%20 = OpTypeInt 32 0\n"
                      "%21 = OpConstant %20 2\n"
                      "%22 = OpConstant %20 264",
             .body = "OpStore %102 %6\n"
                     "OpControlBarrier %21 %21 %22\n"
                     "OpStore %102 %7\n"
                     "OpStore %104 %6"});
        auto barrier_input = assemble_words(barrier, vulkan_env);
        expect_fixture_valid(barrier_input, vulkan_env);
        auto barrier_outcome = run_pass<spvtools::opt::DeadStoreElimPass>(
            barrier, vulkan_env);
        expect_status(barrier_outcome, Pass::Status::SuccessWithoutChange,
                      "an OpControlBarrier between the stores must keep both");
        expect_preserved_contract(barrier_outcome);
        expect(barrier_outcome.words == barrier_input)
            << "a barrier between two stores must stay byte-identical";

        auto call = make_w2a_memory_module(
            {.types = "%20 = OpTypeFunction %1 %3",
             .body = "OpStore %102 %6\n"
                     "%120 = OpFunctionCall %1 %130 %6\n"
                     "OpStore %102 %7\n"
                     "OpStore %104 %6",
             .functions = "%130 = OpFunction %1 None %20\n"
                          "%132 = OpFunctionParameter %3\n"
                          "%131 = OpLabel\n"
                          "OpReturn\n"
                          "OpFunctionEnd"});
        auto call_input = assemble_words(call, vulkan_env);
        expect_fixture_valid(call_input, vulkan_env);
        auto call_outcome = run_pass<spvtools::opt::DeadStoreElimPass>(
            call, vulkan_env);
        expect_status(call_outcome, Pass::Status::SuccessWithoutChange,
                      "an OpFunctionCall between the stores must keep both");
        expect_preserved_contract(call_outcome);
        expect(call_outcome.words == call_input)
            << "a call between two stores must stay byte-identical";

        auto volatile_store = make_w2a_memory_module(
            {.body = "OpStore %102 %6\n"
                     "OpStore %105 %7 Volatile\n"
                     "OpStore %102 %7\n"
                     "OpStore %104 %6"});
        auto volatile_store_input = assemble_words(volatile_store, vulkan_env);
        expect_fixture_valid(volatile_store_input, vulkan_env);
        auto volatile_store_outcome =
            run_pass<spvtools::opt::DeadStoreElimPass>(volatile_store,
                                                      vulkan_env);
        expect_status(volatile_store_outcome,
                      Pass::Status::SuccessWithoutChange,
                      "a Volatile store between the stores must keep both");
        expect_preserved_contract(volatile_store_outcome);
        expect(volatile_store_outcome.words == volatile_store_input)
            << "a volatile store between two stores must stay byte-identical";

        // A type-punned `Aliased` view: storing a float through `%1001` may
        // write the very int32 slot `%1000` holds, so the int32 store keeps its
        // value alive. (A *must*-aliasing pointer pair can never disagree about
        // the stored type in a valid module, so the value-type guard of the pass
        // is exercised through the punned view it also protects.)
        //
        // A read through a *differently typed* view of the same bytes is the
        // reachable form of that hazard: `%1000` holds int32 slots, `%1002` is
        // an `Aliased` float32 block that may cover them, so the int32 store
        // must be kept even though the two pointers do not must-alias.
        auto punned_read = make_w2a_memory_module(
            {.interfaces = " %1002",
             .decorations = "OpDecorate %1000 Aliased\n"
                            "OpDecorate %1001 Aliased\n"
                            "OpDecorate %20 Block\n"
                            "OpMemberDecorate %20 0 Offset 0\n"
                            "OpMemberDecorate %20 1 Offset 4\n"
                            "OpDecorate %1002 DescriptorSet 0\n"
                            "OpDecorate %1002 Binding 2",
             .types = "%20 = OpTypeStruct %4 %4\n"
                      "%21 = OpTypePointer StorageBuffer %20\n"
                      "%22 = OpTypePointer StorageBuffer %4",
             .globals = "%1002 = OpVariable %21 StorageBuffer",
             .header = "%112 = OpAccessChain %22 %1002 %6",
             .body = "OpStore %102 %6\n"
                     "%110 = OpLoad %4 %112\n"
                     "OpStore %102 %7\n"
                     "OpStore %104 %6"});
        auto punned_read_input = assemble_words(punned_read, vulkan_env);
        expect_fixture_valid(punned_read_input, vulkan_env);
        auto punned_read_outcome = run_pass<spvtools::opt::DeadStoreElimPass>(
            punned_read, vulkan_env);
        expect_status(punned_read_outcome,
                      Pass::Status::SuccessWithoutChange,
                      "a read through a type-punned aliased view between the "
                      "stores must keep both");
        expect_preserved_contract(punned_read_outcome);
        expect(punned_read_outcome.words == punned_read_input)
            << "a punned read between two stores must stay byte-identical";

        // (d) The pass is strictly block-local: a later block that overwrites
        // the same address must not remove the earlier block's store.
        auto two_blocks = make_w2a_memory_module(
            {.body = "OpStore %102 %6\n"
                     "OpBranch %110\n"
                     "%110 = OpLabel\n"
                     "OpStore %102 %7\n"
                     "%111 = OpLoad %3 %102\n"
                     "OpStore %104 %111"});
        auto two_blocks_input = assemble_words(two_blocks, vulkan_env);
        expect_fixture_valid(two_blocks_input, vulkan_env);
        auto two_blocks_outcome = run_pass<spvtools::opt::DeadStoreElimPass>(
            two_blocks, vulkan_env);
        expect_status(two_blocks_outcome, Pass::Status::SuccessWithoutChange,
                      "a store in another block must never remove this block's "
                      "store");
        expect_preserved_contract(two_blocks_outcome);
        expect(two_blocks_outcome.words == two_blocks_input)
            << "a store overwritten in a later block must stay byte-identical";
    };

    // =====================================================================
    // Wave 2b (B04): infer-alignment
    //
    // The pass only ever upgrades the literal `Aligned` operand of an existing
    // `OpLoad`/`OpStore`. Every case below asserts:
    //  R1 - the exact `Pass::Status`, never an inferred value;
    //  R2 - the exact expected disassembly of a transforming case;
    //  R3 - the output validates under `SPV_ENV_VULKAN_1_2`;
    //  R4 - a "must not transform" case is its own test and asserts
    //       byte-identical words;
    //  R5 - `IRContext::IsConsistent()` and a rebuilt def-use manager;
    //  R6 - the output of a transforming case is a `SuccessWithoutChange` fixed
    //       point;
    //  R9 - two runs from the same input produce identical words;
    // plus the pass-specific invariant that no case may ever emit an
    // `Alignment` decoration (`expect_infer_alignment_contract`).
    // =====================================================================

    // Positive 1: `struct Buffer { BmParticle data[]; }` with
    // `BmParticle { float4 pos (Offset 0); float4 vel (Offset 16); }` and
    // `ArrayStride 32`. Every address below `data[i]` is 16-byte aligned, so the
    // exact literal is `Aligned 16` on both the load and the store.
    "infer_alignment_logical_ssbo_particle_load_store_exact_ir"_test = [] {
        constexpr std::string_view before = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %100 "main" %1000
OpExecutionMode %100 LocalSize 1 1 1
OpDecorate %20 ArrayStride 32
OpMemberDecorate %21 0 Offset 0
OpMemberDecorate %21 1 Offset 16
OpMemberDecorate %22 0 Offset 0
OpDecorate %22 Block
OpDecorate %1000 DescriptorSet 0
OpDecorate %1000 Binding 0
%1 = OpTypeVoid
%2 = OpTypeFunction %1
%3 = OpTypeFloat 32
%4 = OpTypeVector %3 4
%5 = OpTypeInt 32 0
%6 = OpConstant %5 0
%7 = OpConstant %5 1
%21 = OpTypeStruct %4 %4
%20 = OpTypeRuntimeArray %21
%22 = OpTypeStruct %20
%23 = OpTypePointer StorageBuffer %22
%24 = OpTypePointer StorageBuffer %4
%1000 = OpVariable %23 StorageBuffer
%100 = OpFunction %1 None %2
%101 = OpLabel
%102 = OpAccessChain %24 %1000 %6 %6 %6
%103 = OpAccessChain %24 %1000 %6 %7 %6
%104 = OpLoad %4 %102
OpStore %103 %104
OpReturn
OpFunctionEnd
)";
        constexpr std::string_view after = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %100 "main" %1000
OpExecutionMode %100 LocalSize 1 1 1
OpDecorate %20 ArrayStride 32
OpMemberDecorate %21 0 Offset 0
OpMemberDecorate %21 1 Offset 16
OpMemberDecorate %22 0 Offset 0
OpDecorate %22 Block
OpDecorate %1000 DescriptorSet 0
OpDecorate %1000 Binding 0
%1 = OpTypeVoid
%2 = OpTypeFunction %1
%3 = OpTypeFloat 32
%4 = OpTypeVector %3 4
%5 = OpTypeInt 32 0
%6 = OpConstant %5 0
%7 = OpConstant %5 1
%21 = OpTypeStruct %4 %4
%20 = OpTypeRuntimeArray %21
%22 = OpTypeStruct %20
%23 = OpTypePointer StorageBuffer %22
%24 = OpTypePointer StorageBuffer %4
%1000 = OpVariable %23 StorageBuffer
%100 = OpFunction %1 None %2
%101 = OpLabel
%102 = OpAccessChain %24 %1000 %6 %6 %6
%103 = OpAccessChain %24 %1000 %6 %7 %6
%104 = OpLoad %4 %102 Aligned 16
OpStore %103 %104 Aligned 16
OpReturn
OpFunctionEnd
)";
        auto input = assemble_words(before, vulkan_env);
        auto outcome = run_pass<spvtools::opt::InferAlignmentPass>(
            before, vulkan_env);
        expect_status(outcome, Pass::Status::SuccessWithChange,
                      "a provable 16-byte-aligned access must be annotated");
        expect_infer_alignment_contract(input, outcome, vulkan_env,
                                        "particle block");
        expect_ir(outcome.words, after, vulkan_env,
                  "exact `Aligned 16` on the particle block load and store");
    };

    // Positive 2: the exact `std::gcd` arithmetic of one block.
    //  - `block0 = struct { uint words[]; }` with `ArrayStride 4` is the word-ABI
    //    SSBO shape: the proof can never exceed 4.
    //  - `block1 = struct { float4 header (Offset 0); Item data[4] (Offset 16,
    //    ArrayStride 16); }` with `Item = struct { uint v[4] }` and
    //    `v` `ArrayStride 4`. `header` is 16-aligned, `data[i].v[2]` is aligned
    //    to `gcd(16, 2 * 4) = 8` and `data[i].v[j]` for a dynamic `j` only proves
    //    `gcd(16, 4) = 4`.
    "infer_alignment_logical_ssbo_gcd_literals_exact_ir"_test = [] {
        constexpr std::string_view before = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %100 "main" %1000 %1001 %1002
OpExecutionMode %100 LocalSize 1 1 1
OpDecorate %30 ArrayStride 4
OpMemberDecorate %31 0 Offset 0
OpDecorate %31 Block
OpDecorate %40 ArrayStride 4
OpDecorate %41 ArrayStride 16
OpMemberDecorate %42 0 Offset 0
OpMemberDecorate %43 0 Offset 0
OpMemberDecorate %43 1 Offset 16
OpDecorate %43 Block
OpDecorate %1000 DescriptorSet 0
OpDecorate %1000 Binding 0
OpDecorate %1001 DescriptorSet 0
OpDecorate %1001 Binding 1
%1 = OpTypeVoid
%2 = OpTypeFunction %1
%3 = OpTypeFloat 32
%4 = OpTypeVector %3 4
%5 = OpTypeInt 32 0
%6 = OpConstant %5 0
%7 = OpConstant %5 1
%8 = OpConstant %5 2
%9 = OpConstant %5 4
%32 = OpTypePointer Private %5
%1002 = OpVariable %32 Private %7
%30 = OpTypeRuntimeArray %5
%31 = OpTypeStruct %30
%33 = OpTypePointer StorageBuffer %31
%34 = OpTypePointer StorageBuffer %5
%40 = OpTypeArray %5 %9
%42 = OpTypeStruct %40
%41 = OpTypeArray %42 %9
%43 = OpTypeStruct %4 %41
%44 = OpTypePointer StorageBuffer %43
%45 = OpTypePointer StorageBuffer %4
%1000 = OpVariable %33 StorageBuffer
%1001 = OpVariable %44 StorageBuffer
%100 = OpFunction %1 None %2
%101 = OpLabel
%50 = OpAccessChain %34 %1000 %6 %6
%51 = OpAccessChain %34 %1000 %6 %8
%52 = OpLoad %5 %1002
%53 = OpAccessChain %34 %1000 %6 %52
%54 = OpLoad %5 %50
%55 = OpLoad %5 %51
%56 = OpLoad %5 %53
%60 = OpAccessChain %45 %1001 %6
%61 = OpAccessChain %34 %1001 %7 %52 %6 %8
%62 = OpAccessChain %34 %1001 %7 %52 %6 %52
%63 = OpLoad %4 %60
%64 = OpLoad %5 %61
%65 = OpLoad %5 %62
%66 = OpIAdd %5 %64 %65
%67 = OpIAdd %5 %66 %54
%68 = OpIAdd %5 %67 %55
%69 = OpIAdd %5 %68 %56
OpReturn
OpFunctionEnd
)";
        constexpr std::string_view after = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %100 "main" %1000 %1001 %1002
OpExecutionMode %100 LocalSize 1 1 1
OpDecorate %30 ArrayStride 4
OpMemberDecorate %31 0 Offset 0
OpDecorate %31 Block
OpDecorate %40 ArrayStride 4
OpDecorate %41 ArrayStride 16
OpMemberDecorate %42 0 Offset 0
OpMemberDecorate %43 0 Offset 0
OpMemberDecorate %43 1 Offset 16
OpDecorate %43 Block
OpDecorate %1000 DescriptorSet 0
OpDecorate %1000 Binding 0
OpDecorate %1001 DescriptorSet 0
OpDecorate %1001 Binding 1
%1 = OpTypeVoid
%2 = OpTypeFunction %1
%3 = OpTypeFloat 32
%4 = OpTypeVector %3 4
%5 = OpTypeInt 32 0
%6 = OpConstant %5 0
%7 = OpConstant %5 1
%8 = OpConstant %5 2
%9 = OpConstant %5 4
%32 = OpTypePointer Private %5
%1002 = OpVariable %32 Private %7
%30 = OpTypeRuntimeArray %5
%31 = OpTypeStruct %30
%33 = OpTypePointer StorageBuffer %31
%34 = OpTypePointer StorageBuffer %5
%40 = OpTypeArray %5 %9
%42 = OpTypeStruct %40
%41 = OpTypeArray %42 %9
%43 = OpTypeStruct %4 %41
%44 = OpTypePointer StorageBuffer %43
%45 = OpTypePointer StorageBuffer %4
%1000 = OpVariable %33 StorageBuffer
%1001 = OpVariable %44 StorageBuffer
%100 = OpFunction %1 None %2
%101 = OpLabel
%50 = OpAccessChain %34 %1000 %6 %6
%51 = OpAccessChain %34 %1000 %6 %8
%52 = OpLoad %5 %1002 Aligned 4
%53 = OpAccessChain %34 %1000 %6 %52
%54 = OpLoad %5 %50 Aligned 4
%55 = OpLoad %5 %51 Aligned 4
%56 = OpLoad %5 %53 Aligned 4
%60 = OpAccessChain %45 %1001 %6
%61 = OpAccessChain %34 %1001 %7 %52 %6 %8
%62 = OpAccessChain %34 %1001 %7 %52 %6 %52
%63 = OpLoad %4 %60 Aligned 16
%64 = OpLoad %5 %61 Aligned 8
%65 = OpLoad %5 %62 Aligned 4
%66 = OpIAdd %5 %64 %65
%67 = OpIAdd %5 %66 %54
%68 = OpIAdd %5 %67 %55
%69 = OpIAdd %5 %68 %56
OpReturn
OpFunctionEnd
)";
        auto input = assemble_words(before, vulkan_env);
        auto outcome = run_pass<spvtools::opt::InferAlignmentPass>(
            before, vulkan_env);
        expect_status(outcome, Pass::Status::SuccessWithChange,
                      "the gcd of the layout offsets must be annotated");
        expect_infer_alignment_contract(input, outcome, vulkan_env,
                                        "gcd layout block");
        expect_ir(outcome.words, after, vulkan_env,
                  "exact gcd literals: 16 / 8 / 4, and never 16 for the "
                  "word-ABI SSBO");
    };

    // Positive 3: a `Uniform` block with an explicit `MatrixStride`, plus the
    // implicit natural alignment of `Workgroup`, `Function` and `Private`
    // variables.
    "infer_alignment_uniform_workgroup_function_private_exact_ir"_test = [] {
        constexpr std::string_view before = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %100 "main" %1000 %1001 %1002
OpExecutionMode %100 LocalSize 1 1 1
OpMemberDecorate %20 0 Offset 0
OpMemberDecorate %20 1 Offset 64
OpMemberDecorate %21 0 Offset 0
OpMemberDecorate %21 0 MatrixStride 16
OpMemberDecorate %21 0 ColMajor
OpDecorate %20 Block
OpDecorate %1000 DescriptorSet 0
OpDecorate %1000 Binding 0
%1 = OpTypeVoid
%2 = OpTypeFunction %1
%3 = OpTypeFloat 32
%4 = OpTypeVector %3 4
%5 = OpTypeInt 32 0
%6 = OpConstant %5 0
%7 = OpConstant %5 1
%8 = OpConstant %5 2
%9 = OpTypeMatrix %4 4
%21 = OpTypeStruct %9
%20 = OpTypeStruct %21 %5
%22 = OpTypePointer Uniform %20
%23 = OpTypePointer Uniform %4
%24 = OpTypePointer Uniform %5
%25 = OpTypePointer Workgroup %4
%26 = OpTypePointer Function %4
%27 = OpTypePointer Private %5
%1000 = OpVariable %22 Uniform
%1001 = OpVariable %25 Workgroup
%1002 = OpVariable %27 Private %6
%100 = OpFunction %1 None %2
%101 = OpLabel
%1003 = OpVariable %26 Function
%102 = OpAccessChain %23 %1000 %6 %6 %8
%103 = OpAccessChain %24 %1000 %7
%104 = OpLoad %4 %102
%105 = OpLoad %4 %1001
%106 = OpLoad %5 %1002
%107 = OpLoad %4 %1003
%108 = OpFAdd %4 %104 %105
%109 = OpFAdd %4 %108 %107
%110 = OpCompositeExtract %3 %109 0
%111 = OpBitcast %5 %110
%112 = OpIAdd %5 %111 %106
%113 = OpIAdd %5 %112 %106
OpReturn
OpFunctionEnd
)";
        constexpr std::string_view after = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %100 "main" %1000 %1001 %1002
OpExecutionMode %100 LocalSize 1 1 1
OpMemberDecorate %20 0 Offset 0
OpMemberDecorate %20 1 Offset 64
OpMemberDecorate %21 0 Offset 0
OpMemberDecorate %21 0 MatrixStride 16
OpMemberDecorate %21 0 ColMajor
OpDecorate %20 Block
OpDecorate %1000 DescriptorSet 0
OpDecorate %1000 Binding 0
%1 = OpTypeVoid
%2 = OpTypeFunction %1
%3 = OpTypeFloat 32
%4 = OpTypeVector %3 4
%5 = OpTypeInt 32 0
%6 = OpConstant %5 0
%7 = OpConstant %5 1
%8 = OpConstant %5 2
%9 = OpTypeMatrix %4 4
%21 = OpTypeStruct %9
%20 = OpTypeStruct %21 %5
%22 = OpTypePointer Uniform %20
%23 = OpTypePointer Uniform %4
%24 = OpTypePointer Uniform %5
%25 = OpTypePointer Workgroup %4
%26 = OpTypePointer Function %4
%27 = OpTypePointer Private %5
%1000 = OpVariable %22 Uniform
%1001 = OpVariable %25 Workgroup
%1002 = OpVariable %27 Private %6
%100 = OpFunction %1 None %2
%101 = OpLabel
%1003 = OpVariable %26 Function
%102 = OpAccessChain %23 %1000 %6 %6 %8
%103 = OpAccessChain %24 %1000 %7
%104 = OpLoad %4 %102 Aligned 16
%105 = OpLoad %4 %1001 Aligned 16
%106 = OpLoad %5 %1002 Aligned 4
%107 = OpLoad %4 %1003 Aligned 16
%108 = OpFAdd %4 %104 %105
%109 = OpFAdd %4 %108 %107
%110 = OpCompositeExtract %3 %109 0
%111 = OpBitcast %5 %110
%112 = OpIAdd %5 %111 %106
%113 = OpIAdd %5 %112 %106
OpReturn
OpFunctionEnd
)";
        auto input = assemble_words(before, vulkan_env);
        auto outcome = run_pass<spvtools::opt::InferAlignmentPass>(
            before, vulkan_env);
        expect_status(outcome, Pass::Status::SuccessWithChange,
                      "matrix-stride and natural alignments must be annotated");
        expect_infer_alignment_contract(input, outcome, vulkan_env,
                                        "uniform/workgroup/function/private");
        expect_ir(outcome.words, after, vulkan_env,
                  "exact literals for MatrixStride 16 and the natural "
                  "alignment of workgroup/function/private variables");
    };

    // Positive 4: an existing (weaker) literal is only ever upgraded. `Aligned 4`
    // on a load whose address is provably 16-byte aligned becomes `Aligned 16`.
    "infer_alignment_upgrades_a_weaker_literal_only"_test = [] {
        constexpr std::string_view before = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %100 "main" %1000
OpExecutionMode %100 LocalSize 1 1 1
OpDecorate %20 ArrayStride 32
OpMemberDecorate %21 0 Offset 0
OpMemberDecorate %21 1 Offset 16
OpMemberDecorate %22 0 Offset 0
OpDecorate %22 Block
OpDecorate %1000 DescriptorSet 0
OpDecorate %1000 Binding 0
%1 = OpTypeVoid
%2 = OpTypeFunction %1
%3 = OpTypeFloat 32
%4 = OpTypeVector %3 4
%5 = OpTypeInt 32 0
%6 = OpConstant %5 0
%21 = OpTypeStruct %4 %4
%20 = OpTypeRuntimeArray %21
%22 = OpTypeStruct %20
%23 = OpTypePointer StorageBuffer %22
%24 = OpTypePointer StorageBuffer %4
%1000 = OpVariable %23 StorageBuffer
%100 = OpFunction %1 None %2
%101 = OpLabel
%102 = OpAccessChain %24 %1000 %6 %6 %6
%103 = OpAccessChain %24 %1000 %6 %6 %6
%104 = OpLoad %4 %102 Aligned 4
OpStore %103 %104 Aligned 4
OpReturn
OpFunctionEnd
)";
        constexpr std::string_view after = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %100 "main" %1000
OpExecutionMode %100 LocalSize 1 1 1
OpDecorate %20 ArrayStride 32
OpMemberDecorate %21 0 Offset 0
OpMemberDecorate %21 1 Offset 16
OpMemberDecorate %22 0 Offset 0
OpDecorate %22 Block
OpDecorate %1000 DescriptorSet 0
OpDecorate %1000 Binding 0
%1 = OpTypeVoid
%2 = OpTypeFunction %1
%3 = OpTypeFloat 32
%4 = OpTypeVector %3 4
%5 = OpTypeInt 32 0
%6 = OpConstant %5 0
%21 = OpTypeStruct %4 %4
%20 = OpTypeRuntimeArray %21
%22 = OpTypeStruct %20
%23 = OpTypePointer StorageBuffer %22
%24 = OpTypePointer StorageBuffer %4
%1000 = OpVariable %23 StorageBuffer
%100 = OpFunction %1 None %2
%101 = OpLabel
%102 = OpAccessChain %24 %1000 %6 %6 %6
%103 = OpAccessChain %24 %1000 %6 %6 %6
%104 = OpLoad %4 %102 Aligned 16
OpStore %103 %104 Aligned 16
OpReturn
OpFunctionEnd
)";
        auto input = assemble_words(before, vulkan_env);
        auto outcome = run_pass<spvtools::opt::InferAlignmentPass>(
            before, vulkan_env);
        expect_status(outcome, Pass::Status::SuccessWithChange,
                      "a weaker literal must be upgraded to the exact proof");
        expect_infer_alignment_contract(input, outcome, vulkan_env,
                                        "aligned upgrade");
        expect_ir(outcome.words, after, vulkan_env,
                  "`Aligned 4` must be upgraded to `Aligned 16` in place");
    };

    // Negative 1: `Volatile`, `Nontemporal` and `NonPrivatePointerKHR` carry
    // semantics this pass must not disturb. The module uses the Vulkan memory
    // model because `NonPrivatePointerKHR` is only legal there.
    "infer_alignment_negative_preserves_semantic_memory_masks"_test = [] {
        constexpr std::string_view fixture = R"(
OpCapability Shader
OpCapability VulkanMemoryModel
OpExtension "SPV_KHR_vulkan_memory_model"
OpMemoryModel Logical VulkanKHR
OpEntryPoint GLCompute %100 "main" %1000
OpExecutionMode %100 LocalSize 1 1 1
OpDecorate %20 ArrayStride 32
OpMemberDecorate %21 0 Offset 0
OpMemberDecorate %21 1 Offset 16
OpMemberDecorate %22 0 Offset 0
OpDecorate %22 Block
OpDecorate %1000 DescriptorSet 0
OpDecorate %1000 Binding 0
%1 = OpTypeVoid
%2 = OpTypeFunction %1
%3 = OpTypeFloat 32
%4 = OpTypeVector %3 4
%5 = OpTypeInt 32 0
%6 = OpConstant %5 0
%21 = OpTypeStruct %4 %4
%20 = OpTypeRuntimeArray %21
%22 = OpTypeStruct %20
%23 = OpTypePointer StorageBuffer %22
%24 = OpTypePointer StorageBuffer %4
%1000 = OpVariable %23 StorageBuffer
%100 = OpFunction %1 None %2
%101 = OpLabel
%102 = OpAccessChain %24 %1000 %6 %6 %6
%103 = OpAccessChain %24 %1000 %6 %6 %6
%104 = OpAccessChain %24 %1000 %6 %6 %6
%105 = OpLoad %4 %102 Volatile
%106 = OpLoad %4 %103 Nontemporal
OpStore %104 %105 Volatile
OpStore %104 %106 NonPrivatePointerKHR
OpReturn
OpFunctionEnd
)";
        auto input = assemble_words(fixture, vulkan_env);
        auto outcome = run_pass<spvtools::opt::InferAlignmentPass>(
            fixture, vulkan_env);
        expect_status(outcome, Pass::Status::SuccessWithoutChange,
                      "a Volatile/Nontemporal/NonPrivate access must never be "
                      "annotated");
        expect_infer_alignment_contract(input, outcome, vulkan_env,
                                        "semantic memory masks");
        expect(outcome.words == input)
            << "a semantic memory access must stay byte-identical";
    };

    // Negative 2: an existing literal that is already at or above the proven
    // alignment is never rewritten (no downgrade, no rewrite of an equal value).
    "infer_alignment_negative_never_downgrades_an_existing_literal"_test = [] {
        constexpr std::string_view fixture = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %100 "main" %1000
OpExecutionMode %100 LocalSize 1 1 1
OpDecorate %20 ArrayStride 32
OpMemberDecorate %21 0 Offset 0
OpMemberDecorate %21 1 Offset 16
OpMemberDecorate %22 0 Offset 0
OpDecorate %22 Block
OpDecorate %1000 DescriptorSet 0
OpDecorate %1000 Binding 0
%1 = OpTypeVoid
%2 = OpTypeFunction %1
%3 = OpTypeFloat 32
%4 = OpTypeVector %3 4
%5 = OpTypeInt 32 0
%6 = OpConstant %5 0
%21 = OpTypeStruct %4 %4
%20 = OpTypeRuntimeArray %21
%22 = OpTypeStruct %20
%23 = OpTypePointer StorageBuffer %22
%24 = OpTypePointer StorageBuffer %4
%1000 = OpVariable %23 StorageBuffer
%100 = OpFunction %1 None %2
%101 = OpLabel
%102 = OpAccessChain %24 %1000 %6 %6 %6
%103 = OpAccessChain %24 %1000 %6 %6 %6
%104 = OpLoad %4 %102 Aligned 16
OpStore %103 %104 Aligned 32
OpReturn
OpFunctionEnd
)";
        auto input = assemble_words(fixture, vulkan_env);
        auto outcome = run_pass<spvtools::opt::InferAlignmentPass>(
            fixture, vulkan_env);
        expect_status(outcome, Pass::Status::SuccessWithoutChange,
                      "an equal or stronger literal must be left alone");
        expect_infer_alignment_contract(input, outcome, vulkan_env,
                                        "no downgrade");
        expect(outcome.words == input)
            << "a sufficient existing literal must stay byte-identical";
    };

    // Negative 3: a `bool` access and a pointer the pass cannot model
    // (`OpFunctionParameter`, which falls through the switch's default arm) are
    // both left alone.
    // The vendored `RegisterPassFromFlag` table used to carry a *second*
    // `"infer-alignment"` branch that constructed `FreezeSpecConstantValuePass`,
    // which made `--freeze-spec-const` unreachable. Both flags must now resolve
    // to their own pass, and the behavioural proof is that
    // `--freeze-spec-const` really freezes a spec constant.
    "infer_alignment_cli_flags_are_not_shadowed"_test = [] {
        constexpr std::string_view spec_constant_module = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %100 "main"
OpExecutionMode %100 LocalSize 1 1 1
%1 = OpTypeVoid
%2 = OpTypeFunction %1
%3 = OpTypeInt 32 0
%4 = OpSpecConstant %3 7
%100 = OpFunction %1 None %2
%101 = OpLabel
OpReturn
OpFunctionEnd
)";
        auto input = assemble_words(spec_constant_module, vulkan_env);
        expect_fixture_valid(input, vulkan_env);
        auto silence = [](spv_message_level_t, const char *,
                          const spv_position_t &, const char *) {};
        for (auto flag : {std::string{"--freeze-spec-const"},
                          std::string{"--infer-alignment"}}) {
            spvtools::Optimizer optimizer{vulkan_env};
            optimizer.SetMessageConsumer(silence);
            expect(optimizer.RegisterPassesFromFlags({flag}))
                << "the vendored CLI table must accept " << flag.c_str();
        }
        // An unknown flag must still be rejected, so the check above really goes
        // through the flag registry instead of accepting anything.
        {
            spvtools::Optimizer rejecting{vulkan_env};
            rejecting.SetMessageConsumer(silence);
            expect(!rejecting.RegisterPassesFromFlags({"--not-a-real-pass"}));
        }
        spvtools::Optimizer freeze{vulkan_env};
        freeze.SetMessageConsumer(silence);
        expect(freeze.RegisterPassesFromFlags({"--freeze-spec-const"}));
        std::vector<uint32_t> frozen;
        expect(freeze.Run(input.data(), input.size(), &frozen));
        expect(validates(frozen, vulkan_env, nullptr));
        auto ir = normalize_ir(disassemble(frozen, vulkan_env));
        expect(ir.find("OpSpecConstant") == std::string::npos)
            << "`--freeze-spec-const` must freeze the spec constant instead of "
               "running infer-alignment:\n"
            << ir;
        expect(ir.find("OpConstant %3 7") != std::string::npos) << ir;
    };

    "infer_alignment_negative_preserves_unproven_types_and_producers"_test = [] {
        constexpr std::string_view fixture = R"(
OpCapability Shader
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %100 "main"
OpExecutionMode %100 LocalSize 1 1 1
%1 = OpTypeVoid
%2 = OpTypeFunction %1
%7 = OpTypeBool
%8 = OpTypePointer Function %7
%100 = OpFunction %1 None %2
%101 = OpLabel
%102 = OpVariable %8 Function
%104 = OpLoad %7 %102
OpSelectionMerge %105 None
OpBranchConditional %104 %106 %107
%106 = OpLabel
OpBranch %105
%107 = OpLabel
OpBranch %105
%105 = OpLabel
OpReturn
OpFunctionEnd
)";
        auto input = assemble_words(fixture, vulkan_env);
        auto outcome = run_pass<spvtools::opt::InferAlignmentPass>(
            fixture, vulkan_env);
        expect_status(outcome, Pass::Status::SuccessWithoutChange,
                      "a bool access has no scalar to align");
        expect_infer_alignment_contract(input, outcome, vulkan_env,
                                        "bool access");
        expect(outcome.words == input)
            << "a bool access must stay byte-identical";
    };

    "mem_dependence_hazard_scan_models_cooperative_vector_accesses"_test = [] {
        {
            auto fixture = make_cooperative_vector_memory_module(
                "%112 = OpLoad %3 %102\n"
                "OpCooperativeVectorStoreNV %110 %6 %111\n"
                "%113 = OpLoad %3 %102\n"
                "OpStore %104 %113");
            auto context = build_context(fixture, vulkan_env);
            expect(context != nullptr);
            if (!context) { return; }
            auto *def_use = context->get_def_use_mgr();
            expect(spvtools::opt::HasMemoryHazardBetween(
                def_use->GetDef(112u), def_use->GetDef(113u), 102u,
                false, context.get()))
                << "a cooperative-vector store is a write hazard";
        }
        {
            auto fixture = make_cooperative_vector_memory_module(
                "%112 = OpCooperativeVectorLoadNV %23 %110 %6\n"
                "%113 = OpLoad %3 %102\n"
                "OpStore %104 %113");
            auto context = build_context(fixture, vulkan_env);
            expect(context != nullptr);
            if (!context) { return; }
            auto *def_use = context->get_def_use_mgr();
            expect(spvtools::opt::HasMemoryHazardBetween(
                def_use->GetDef(112u), def_use->GetDef(113u), 102u,
                true, context.get()))
                << "a cooperative-vector load is a read hazard";
        }
        {
            auto fixture = make_cooperative_vector_memory_module(
                "%112 = OpCooperativeVectorMatrixMulAddNV %23 %111 %22 %110 "
                "%6 %22 %110 %6 %22 %21 %21 %22 %28\n"
                "%113 = OpLoad %3 %102\n"
                "OpStore %104 %113");
            auto context = build_context(fixture, vulkan_env);
            expect(context != nullptr);
            if (!context) { return; }
            auto *def_use = context->get_def_use_mgr();
            expect(spvtools::opt::HasMemoryHazardBetween(
                def_use->GetDef(112u), def_use->GetDef(113u), 102u,
                true, context.get()))
                << "matrix and bias storage are read hazards";
        }
    };

    "load_cse_preserves_loads_across_cooperative_vector_writes"_test = [] {
        const std::string operations[] = {
            "OpCooperativeVectorStoreNV %110 %6 %111",
            "OpCooperativeVectorReduceSumAccumulateNV %110 %6 %111",
            "OpCooperativeVectorOuterProductAccumulateNV "
            "%110 %6 %111 %111 %22 %22"};
        for (const auto &operation : operations) {
            auto body = std::string{"%112 = OpLoad %3 %102\n"} +
                        operation +
                        "\n%113 = OpLoad %3 %102\n"
                        "%114 = OpIAdd %3 %112 %113\n"
                        "OpStore %104 %114";
            auto fixture = make_cooperative_vector_memory_module(body);
            auto input = assemble_words(fixture, vulkan_env);
            auto outcome = run_pass<spvtools::opt::LoadCSEPass>(
                fixture, vulkan_env);
            expect_status(outcome, Pass::Status::SuccessWithoutChange,
                          operation);
            expect_preserved_contract(outcome);
            expect(outcome.words == input)
                << operation
                << " must invalidate the cached scalar load byte-for-byte";
        }
    };

    "dead_store_elim_preserves_store_observed_by_cooperative_vector_load"_test = [] {
        auto fixture = make_cooperative_vector_memory_module(
            "OpStore %102 %6\n"
            "%112 = OpCooperativeVectorLoadNV %23 %110 %6\n"
            "OpStore %102 %7\n"
            "OpStore %104 %6");
        auto input = assemble_words(fixture, vulkan_env);
        auto outcome = run_pass<spvtools::opt::DeadStoreElimPass>(
            fixture, vulkan_env);
        expect_status(outcome, Pass::Status::SuccessWithoutChange,
                      "cooperative-vector load between two stores");
        expect_preserved_contract(outcome);
        expect(outcome.words == input)
            << "an intervening cooperative-vector read must keep both stores";
    };

    "dead_store_elim_preserves_stores_observed_by_matrix_products"_test = [] {
        const std::string operations[] = {
            "%112 = OpCooperativeVectorMatrixMulNV %23 %111 %22 %110 %6 %22 "
            "%21 %21 %22 %28",
            "%112 = OpCooperativeVectorMatrixMulAddNV %23 %111 %22 %110 %6 "
            "%22 %110 %6 %22 %21 %21 %22 %28"};
        for (const auto &operation : operations) {
            auto fixture = make_cooperative_vector_memory_module(
                std::string{"OpStore %102 %6\n"} + operation +
                "\nOpStore %102 %7\nOpStore %104 %6");
            auto input = assemble_words(fixture, vulkan_env);
            auto outcome = run_pass<spvtools::opt::DeadStoreElimPass>(
                fixture, vulkan_env);
            expect_status(outcome, Pass::Status::SuccessWithoutChange,
                          operation);
            expect_preserved_contract(outcome);
            expect(outcome.words == input)
                << "matrix/bias storage reads must preserve the first store";
        }
    };

    "memory_passes_respect_split_barrier_semantics"_test = [] {
        auto make_fixture = [](std::string_view body) {
            auto fixture = make_w2a_memory_module(
                {.capabilities = "OpCapability VulkanMemoryModelKHR\n"
                                 "OpCapability SplitBarrierEXT",
                 .extensions = "OpExtension \"SPV_KHR_vulkan_memory_model\"\n"
                               "OpExtension \"SPV_EXT_split_barrier\"",
                 .types = "%20 = OpTypeInt 32 0\n"
                          "%21 = OpConstant %20 2\n"
                          "%22 = OpConstant %20 324\n"
                          "%23 = OpConstant %20 322",
                 .body = body});
            return substitute(std::move(fixture),
                              "OpMemoryModel Logical GLSL450",
                              "OpMemoryModel Logical VulkanKHR");
        };
        constexpr std::string_view barriers =
            "OpControlBarrierArriveEXT %21 %21 %22\n"
            "OpControlBarrierWaitEXT %21 %21 %23\n";
        {
            auto fixture = make_fixture(
                std::string{"OpStore %102 %6\n"} + std::string{barriers} +
                "OpStore %102 %7\nOpStore %104 %6");
            auto input = assemble_words(fixture, vulkan_env);
            auto outcome = run_pass<spvtools::opt::DeadStoreElimPass>(
                fixture, vulkan_env);
            expect_status(outcome, Pass::Status::SuccessWithoutChange,
                          "split barrier between two stores");
            expect_preserved_contract(outcome);
            expect(outcome.words == input)
                << "release/acquire split barriers must preserve the first store";
        }
        {
            auto fixture = make_fixture(
                std::string{"%112 = OpLoad %3 %102\n"} + std::string{barriers} +
                "%113 = OpLoad %3 %102\n"
                "%114 = OpIAdd %3 %112 %113\n"
                "OpStore %104 %114");
            auto input = assemble_words(fixture, vulkan_env);
            auto outcome = run_pass<spvtools::opt::LoadCSEPass>(
                fixture, vulkan_env);
            expect_status(outcome, Pass::Status::SuccessWithoutChange,
                          "split barrier between two loads");
            expect_preserved_contract(outcome);
            expect(outcome.words == input)
                << "release/acquire split barriers must invalidate cached loads";
        }
    };

    "long_vector_and_replicated_composites_core_passes_do_not_noop"_test = [] {
        auto input = assemble_words(
            long_vector_replicated_composites_module, vulkan_env);
        expect_fixture_valid(input, vulkan_env);
        std::string diagnostics;
        {
            auto outcome =
                run_pass<spvtools::opt::LocalAccessChainConvertPass>(
                    long_vector_replicated_composites_module, vulkan_env);
            expect_status(
                outcome, Pass::Status::SuccessWithChange,
                "LocalAccessChainConvertPass must not no-op with "
                "SPV_EXT_long_vector and SPV_EXT_replicated_composites");
            expect_preserved_contract(outcome);
            expect(outcome.words != input);
        }
        {
            auto outcome =
                run_pass<spvtools::opt::LocalSingleBlockLoadStoreElimPass>(
                    long_vector_replicated_composites_module, vulkan_env);
            expect_status(
                outcome, Pass::Status::SuccessWithChange,
                "LocalSingleBlockLoadStoreElimPass must not no-op with "
                "SPV_EXT_long_vector and SPV_EXT_replicated_composites");
            expect_preserved_contract(outcome);
            expect(outcome.words != input);
        }
        {
            auto outcome =
                run_pass<spvtools::opt::LocalSingleStoreElimPass>(
                    long_vector_replicated_composites_module, vulkan_env);
            expect_status(
                outcome, Pass::Status::SuccessWithChange,
                "LocalSingleStoreElimPass must not no-op with "
                "SPV_EXT_long_vector and SPV_EXT_replicated_composites");
            expect_preserved_contract(outcome);
            expect(outcome.words != input);
        }
        {
            auto outcome = run_pass<spvtools::opt::AggressiveDCEPass>(
                long_vector_replicated_composites_module, vulkan_env);
            expect_status(
                outcome, Pass::Status::SuccessWithChange,
                "AggressiveDCEPass must not no-op with SPV_EXT_long_vector "
                "and SPV_EXT_replicated_composites");
            expect_preserved_contract(outcome);
            expect(outcome.words != input);
        }

        // The same four passes in one spvtools::Optimizer run, without Luisa's
        // replicated-composite demotion, mirroring hlsl_spirv_opt.cpp.
        std::vector<uint32_t> optimized;
        {
            spvtools::Optimizer optimizer{vulkan_env};
            std::string optimizer_diagnostics;
            optimizer.SetMessageConsumer(
                [&optimizer_diagnostics](spv_message_level_t, const char *,
                                          const spv_position_t &,
                                          const char *message) {
                    append_message(optimizer_diagnostics, message);
                });
            optimizer.RegisterPass(
                spvtools::CreateLocalAccessChainConvertPass());
            optimizer.RegisterPass(
                spvtools::CreateLocalSingleBlockLoadStoreElimPass());
            optimizer.RegisterPass(
                spvtools::CreateLocalSingleStoreElimPass());
            optimizer.RegisterPass(spvtools::CreateAggressiveDCEPass());
            expect(optimizer.Run(input.data(), input.size(), &optimized))
                << "the four previously blocking passes must accept the "
                   "long-vector/replicated-composite module: "
                << optimizer_diagnostics;
        }
        expect(validates(optimized, vulkan_env, &diagnostics))
            << "the four-pass output must validate: " << diagnostics;
        expect(optimized != input);
        auto before_ir = normalize_ir(disassemble(input, vulkan_env));
        auto after_ir = normalize_ir(disassemble(optimized, vulkan_env));
        expect(count_lines_containing(after_ir, "OpFAdd") == 0u)
            << "the dead arithmetic must be eliminated:\n" << after_ir;
        expect(count_lines_containing(before_ir, "OpVariable") >
               count_lines_containing(after_ir, "OpVariable"))
            << "the Function-scope local variables must be eliminated:\n"
            << after_ir;
        expect(count_lines_containing(after_ir, "OpAccessChain") <
               count_lines_containing(before_ir, "OpAccessChain"))
            << "the Function-scope access chain must be eliminated:\n"
            << after_ir;
        expect(after_ir.find("OpCapability LongVectorEXT") !=
               std::string::npos)
            << after_ir;
        expect(after_ir.find("OpCapability ReplicatedCompositesEXT") !=
               std::string::npos)
            << after_ir;
    };

    "long_vector_and_replicated_composites_native_optimizer_levels"_test = [] {
        auto input = assemble_words(
            long_vector_replicated_composites_module, vulkan_env);
        expect_fixture_valid(input, vulkan_env);
        ScopedEnvironmentVariable no_pass_flags{
            "LUISA_SPIRV_OPT_PASS_FLAGS", nullptr};
        for (auto level : {0, 1, 2, 3}) {
            auto words = input;
            lc::spirv::SpirvOptimizerOptions options;
            options.level = level;
            auto report = lc::spirv::optimize_spirv(words, options);
            std::string diagnostics;
            expect(validates(words, vulkan_env, &diagnostics))
                << "level " << level << " output must validate: "
                << diagnostics;
            if (level == 0) {
                expect(!report.attempted);
                expect(report.effective_preset == "none");
                expect(words == input);
                continue;
            }
            expect(report.attempted);
            expect(report.succeeded)
                << "level " << level << ": " << report.diagnostics.c_str();
            expect(report.output_validated)
                << "level " << level << ": " << report.diagnostics.c_str();
            expect(report.changed)
                << "level " << level << " must change the module";
            expect(!report.capability_trim_registered)
                << "level " << level
                << " must not register trim-capabilities";
            auto ir = normalize_ir(disassemble(words, vulkan_env));
            expect(count_lines_containing(ir, "OpCapability LongVectorEXT") == 1u)
                << "level " << level << " must retain LongVectorEXT:\n"
                << ir;
            expect(count_lines_containing(
                       ir, "OpCapability ReplicatedCompositesEXT") == 1u)
                << "level " << level
                << " must retain ReplicatedCompositesEXT:\n"
                << ir;
            expect(ir.find("SPV_EXT_long_vector") != std::string::npos)
                << "level " << level << " must retain SPV_EXT_long_vector:\n"
                << ir;
            expect(ir.find("SPV_EXT_replicated_composites") !=
                   std::string::npos)
                << "level " << level
                << " must retain SPV_EXT_replicated_composites:\n"
                << ir;
            expect(count_lines_containing(ir, "OpFAdd") == 0u)
                << "level " << level << " must eliminate the dead OpFAdd:\n"
                << ir;
        }
        // A custom pass flag must remain accepted and preserve the contract.
        {
            ScopedEnvironmentVariable custom_flags{
                "LUISA_SPIRV_OPT_PASS_FLAGS",
                "--eliminate-dead-code-aggressive"};
            auto words = input;
            auto report = lc::spirv::optimize_spirv(
                words, {.level = 2, .preset = "compute"});
            expect(report.attempted);
            expect(report.succeeded) << report.diagnostics.c_str();
            expect(report.output_validated) << report.diagnostics.c_str();
            expect(!report.capability_trim_registered);
            auto custom_registered = false;
            for (auto const &pass : report.registered_passes) {
                if (pass.find("custom-pass-flags") != luisa::string::npos) {
                    custom_registered = true;
                }
            }
            expect(custom_registered)
                << "LUISA_SPIRV_OPT_PASS_FLAGS must register its custom pass";
            std::string diagnostics;
            expect(validates(words, vulkan_env, &diagnostics)) << diagnostics;
            auto ir = normalize_ir(disassemble(words, vulkan_env));
            expect(count_lines_containing(ir, "OpFAdd") == 0u) << ir;
        }
    };

    "replicated_composite_rewrite_leaves_ext_cooperative_types_untouched"_test = [] {
        constexpr std::string_view vector_id_fixture = R"(
OpCapability Shader
OpCapability LongVectorEXT
OpCapability CooperativeVectorEXT
OpCapability ReplicatedCompositesEXT
OpExtension "SPV_EXT_long_vector"
OpExtension "SPV_EXT_cooperative_vector"
OpExtension "SPV_EXT_replicated_composites"
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main"
OpExecutionMode %main LocalSize 1 1 1
%void = OpTypeVoid
%fn = OpTypeFunction %void
%uint = OpTypeInt 32 0
%float = OpTypeFloat 32
%u0 = OpConstant %uint 0
%u1 = OpConstant %uint 1
%u4 = OpConstant %uint 4
%u8 = OpConstant %uint 8
%one = OpConstant %float 1
%v_id = OpTypeVectorIdEXT %float %u8
%mat = OpTypeCooperativeVectorMatrixEXT %u1 %u4 %u8 %u0
%rep_const = OpConstantCompositeReplicateEXT %v_id %one
%main = OpFunction %void None %fn
%entry = OpLabel
%vec_id_construct = OpCompositeConstruct %v_id %one %one %one %one %one %one %one %one
%rep_construct = OpCompositeConstructReplicateEXT %v_id %one
OpReturn
OpFunctionEnd
)";
        auto words = assemble_words(vector_id_fixture, vulkan_env);
        expect_fixture_valid(words, vulkan_env);
        auto original = words;
        expect(!luisa::compute::detail::demote_replicated_composites_for_spirv_opt(
            words))
            << "demotion must be skipped when EXT cooperative-vector types "
               "(including OpTypeVectorIdEXT at opcode 5288) are present";
        expect(words == original);
        expect(eq(luisa::compute::detail::
                      promote_replicated_composites_after_spirv_opt(words),
                  0u))
            << "promotion must not rewrite EXT cooperative-vector types";
        expect(words == original);

        // OpTypeCooperativeVectorMatrixEXT (5387) alone must also make
        // demotion conservative even when an otherwise rewritable long-vector
        // replicated composite is present.
        constexpr std::string_view matrix_fixture = R"(
OpCapability Shader
OpCapability LongVectorEXT
OpCapability CooperativeVectorEXT
OpCapability ReplicatedCompositesEXT
OpExtension "SPV_EXT_long_vector"
OpExtension "SPV_EXT_cooperative_vector"
OpExtension "SPV_EXT_replicated_composites"
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main"
OpExecutionMode %main LocalSize 1 1 1
%void = OpTypeVoid
%fn = OpTypeFunction %void
%uint = OpTypeInt 32 0
%float = OpTypeFloat 32
%u0 = OpConstant %uint 0
%u1 = OpConstant %uint 1
%u4 = OpConstant %uint 4
%u8 = OpConstant %uint 8
%one = OpConstant %float 1
%v8 = OpTypeVector %float 8
%mat = OpTypeCooperativeVectorMatrixEXT %u1 %u4 %u8 %u0
%rep_const = OpConstantCompositeReplicateEXT %v8 %one
%main = OpFunction %void None %fn
%entry = OpLabel
%rep_construct = OpCompositeConstructReplicateEXT %v8 %one
OpReturn
OpFunctionEnd
)";
        auto matrix_words = assemble_words(matrix_fixture, vulkan_env);
        expect_fixture_valid(matrix_words, vulkan_env);
        auto matrix_original = matrix_words;
        expect(!luisa::compute::detail::demote_replicated_composites_for_spirv_opt(
            matrix_words))
            << "an OpTypeCooperativeVectorMatrixEXT declaration must keep "
               "demotion conservative";
        expect(matrix_words == matrix_original);
    };

    "capability_trim_refuses_long_vector_replicated_composites_and_ext_coop_vector"_test = [] {
        for (auto level : {1, 2, 3}) {
            auto words = assemble_words(
                long_vector_replicated_composites_module, vulkan_env);
            expect_fixture_valid(words, vulkan_env);
            lc::spirv::SpirvOptimizerOptions options;
            options.level = level;
            auto report = lc::spirv::optimize_spirv(words, options);
            expect(report.attempted);
            expect(report.succeeded) << report.diagnostics.c_str();
            expect(!report.capability_trim_registered)
                << "trim-capabilities must remain unregistered for "
                   "LongVectorEXT/ReplicatedCompositesEXT at level "
                << level;
            std::string diagnostics;
            expect(validates(words, vulkan_env, &diagnostics))
                << diagnostics;
            auto ir = normalize_ir(disassemble(words, vulkan_env));
            expect(ir.find("OpCapability LongVectorEXT") != std::string::npos)
                << ir;
            expect(ir.find("OpCapability ReplicatedCompositesEXT") !=
                   std::string::npos)
                << ir;
        }
        {
            auto words = assemble_words(
                ext_cooperative_vector_capability_module, vulkan_env);
            expect_fixture_valid(words, vulkan_env);
            auto report = lc::spirv::optimize_spirv(
                words, {.level = 1, .preset = "lightweight"});
            expect(report.attempted);
            expect(report.succeeded) << report.diagnostics.c_str();
            expect(!report.capability_trim_registered)
                << "trim-capabilities must remain unregistered for "
                   "CooperativeVectorEXT";
            std::string diagnostics;
            expect(validates(words, vulkan_env, &diagnostics))
                << diagnostics;
            auto ir = normalize_ir(disassemble(words, vulkan_env));
            expect(ir.find("OpCapability CooperativeVectorEXT") !=
                   std::string::npos)
                << ir;
        }
    };

    "subgroup_barrier_and_feature2_reconciliation"_test = [] {
        constexpr std::string_view barrier_module = R"(
OpCapability Shader
OpCapability GroupNonUniform
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main"
OpExecutionMode %main LocalSize 64 1 1
%void = OpTypeVoid
%fn = OpTypeFunction %void
%uint = OpTypeInt 32 0
%scope_subgroup = OpConstant %uint 3
%sem = OpConstant %uint 328
%main = OpFunction %void None %fn
%entry = OpLabel
OpControlBarrier %scope_subgroup %scope_subgroup %sem
OpReturn
OpFunctionEnd
)";
        auto words = assemble_words(barrier_module, vulkan_env);
        expect_fixture_valid(words, vulkan_env);
        auto report = lc::spirv::optimize_spirv(
            words, {.level = 1, .preset = "compute"});
        expect(report.attempted);
        expect(report.succeeded) << report.diagnostics.c_str();
        expect(!report.capability_trim_registered)
            << "trim-capabilities must not strip GroupNonUniform backing a subgroup barrier";
        auto ir = normalize_ir(disassemble(words, vulkan_env));
        expect(ir.find("OpCapability GroupNonUniform") != std::string::npos) << ir;
        auto reconciled = lc::spirv::reconcile_spirv_target_features(
            words.data(), words.size(), 0u);
        expect((reconciled & lc::spirv::target_feature::subgroup_basic) != 0u);

        constexpr std::string_view ext_part_module = R"(
OpCapability Shader
OpCapability GroupNonUniform
OpCapability GroupNonUniformShuffleRelative
OpCapability GroupNonUniformClustered
OpCapability GroupNonUniformQuad
OpCapability GroupNonUniformPartitionedEXT
OpExtension "SPV_EXT_shader_subgroup_partitioned"
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main"
OpExecutionMode %main LocalSize 64 1 1
%void = OpTypeVoid
%fn = OpTypeFunction %void
%main = OpFunction %void None %fn
%entry = OpLabel
OpReturn
OpFunctionEnd
)";
        auto ext_words = assemble_words(ext_part_module, vulkan_env);
        auto reconciled2 = lc::spirv::reconcile_spirv_target_features2(
            ext_words.data(), ext_words.size(),
            lc::spirv::target_feature_v2::subgroup_clock);
        expect((reconciled2 & lc::spirv::target_feature_v2::subgroup_shuffle_relative) != 0u);
        expect((reconciled2 & lc::spirv::target_feature_v2::subgroup_clustered) != 0u);
        expect((reconciled2 & lc::spirv::target_feature_v2::subgroup_quad) != 0u);
        expect((reconciled2 & lc::spirv::target_feature_v2::subgroup_partitioned_ext) != 0u);
        expect((reconciled2 & lc::spirv::target_feature_v2::subgroup_clock) != 0u);
    };
}