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
#include "source/opt/ir_context.h"
#include "source/opt/pass.h"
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
}
