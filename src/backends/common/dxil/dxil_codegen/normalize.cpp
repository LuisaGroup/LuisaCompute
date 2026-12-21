#include "normalize.h"
#include "../../xir/read_only_projection.h"
#include "../../xir/raster_stage.h"

#include <utility>

#include <luisa/core/stl/format.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/xir/argument.h>
#include <luisa/xir/basic_block.h>
#include <luisa/xir/function.h>
#include <luisa/xir/instruction.h>
#include <luisa/xir/instructions/alloca.h>
#include <luisa/xir/instructions/call.h>
#include <luisa/xir/instructions/gep.h>
#include <luisa/xir/passes/autodiff.h>
#include <luisa/xir/passes/dead_arg_elim.h>
#include <luisa/xir/passes/destructure_cfg.h>
#include <luisa/xir/passes/fix_self_referential.h>
#include <luisa/xir/passes/inline.h>
#include <luisa/xir/passes/mem2reg.h>
#include <luisa/xir/passes/pass_pipeline.h>
#include <luisa/xir/passes/lower_ray_query_to_loop.h>
#include <luisa/xir/passes/reconstruct_ray_query_loop.h>
#include <luisa/xir/passes/promote_ref_arg.h>
#include <luisa/xir/passes/reg2mem.h>
#include <luisa/xir/passes/restructure_cfg.h>
#include <luisa/xir/passes/scalarizer.h>
#include <luisa/xir/passes/simplify_cfg.h>
#include <luisa/xir/passes/sroa.h>
#include <luisa/xir/passes/unused_callable_removal.h>
#include <luisa/xir/translators/ast2xir.h>
#include <luisa/xir/translators/xir2text.h>
#include <luisa/xir/verifier.h>

#include "../../shader_cost/cost_report_serializer.h"
#include "../../shader_cost/xir_cost_bridge.h"

#include "dialect.h"
#include "type.h"

namespace lc::dxil {

using namespace luisa;
using namespace luisa::compute;

namespace {

// A bounded fixed point: inlining one layer can expose a resource, shared-memory
// pointer or opaque type at the next one, and every round must make progress.
constexpr size_t k_max_legalization_rounds = 64u;

void normalize_add_diagnostic(DxilNormalizeResult &result,
                    DxilDiagnosticSeverity severity,
                    luisa::string_view stage,
                    luisa::string message) noexcept {
    result.diagnostics.emplace_back(DxilDiagnostic{
        .severity = severity,
        .stage = luisa::string{stage},
        .message = std::move(message)});
}

// Reports the first whole-module verification failure with the exact node that
// violated the contract, so a rejected shader can be attributed without a
// debugger.
[[nodiscard]] bool verify_and_report(DxilNormalizeResult &result,
                                     const xir::Module *module,
                                     luisa::string_view phase) noexcept {
    auto verification = xir::xir_verify_module(module);
    if (verification.succeeded()) { return true; }
    for (auto &&error : verification.errors) {
        auto message = luisa::format("{} verification failed: {}", phase, error.message);
        normalize_add_diagnostic(result, DxilDiagnosticSeverity::Error, "normalize", std::move(message));
    }
    return false;
}

// Same report as `verify_and_report`, for a boundary that has its own structural
// contract: for example the Phi-free structured form autodiff consumes.
[[nodiscard]] bool verify_and_report_with_options(DxilNormalizeResult &result,
                                                  const xir::Module *module,
                                                  luisa::string_view phase,
                                                  const xir::XIRVerificationOptions &options) noexcept {
    auto verification = xir::xir_verify_module(module, options);
    if (verification.succeeded()) { return true; }
    for (auto &&error : verification.errors) {
        auto message = luisa::format("{} verification failed: {}", phase, error.message);
        normalize_add_diagnostic(result, DxilDiagnosticSeverity::Error, "normalize", std::move(message));
    }
    return false;
}

// True when any function definition of the module still holds an autodiff
// construct. The AST entry uses this to select the autodiff schedule, and the
// autodiff schedule uses the same scan to prove the lowering is complete. The
// exact-XIR entry never runs that schedule, so an unlowered module handed to
// `compile_dxil_xir` stays rejected by the dialect validator.
[[nodiscard]] bool module_has_autodiff_construct(const xir::Module *module) noexcept {
    if (module == nullptr) { return false; }
    for (auto *function : module->function_list()) {
        auto *definition = function->definition();
        if (definition == nullptr) { continue; }
        auto found = false;
        definition->traverse_instructions(
            [&found](const xir::Instruction *instruction) noexcept {
                auto tag = instruction->derived_instruction_tag();
                found = found ||
                        tag == xir::DerivedInstructionTag::AUTODIFF_SCOPE ||
                        tag == xir::DerivedInstructionTag::AUTODIFF_INTRINSIC;
            });
        if (found) { return true; }
    }
    return false;
}

// Constructs that own a milestone of their own are rejected *before* the CFG
// passes, so the rejection names the milestone instead of surfacing as an
// anonymous structuring failure. Autodiff is no longer rejected here: the AST
// entry lowers it in XIR (`lower_autodiff_in_xir`), while the exact-XIR entry
// keeps rejecting it through the native dialect validator.
[[nodiscard]] bool reject_unlowered_constructs(DxilNormalizeResult &result,
                                               const xir::Module *module) noexcept {
    for (auto *function : module->function_list()) {
        auto *definition = function->definition();
        if (definition == nullptr) { continue; }
        for (auto *block : definition->basic_blocks()) {
            for (auto *instruction : block->instructions()) {
                switch (instruction->derived_instruction_tag()) {
                    // M4c: a ray-query *loop* is lowered to ordinary control flow by step
                    // 2b below, while a ray-query *pipeline* has no compute-shader DXIL
                    // contract at all, so only the pipeline stays a hard fail-closed
                    // rejection here.
                    case xir::DerivedInstructionTag::RAY_QUERY_PIPELINE:
                        normalize_add_diagnostic(
                            result, DxilDiagnosticSeverity::Error, "normalize",
                            luisa::format(
                                "the kernel contains '{}', a ray-query pipeline; the native "
                                "XIR-to-DXIL profile lowers the DXR 1.1 inline ray query only "
                                "and has no pipeline contract",
                                xir::to_string(instruction->derived_instruction_tag())));
                        return false;
                    default: break;
                }
            }
        }
    }
    return true;
}

// True when any function definition still holds a structured ray-query loop.
// The lowering below is the only producer of the raw-CFG form the emitter
// consumes, so a surviving loop is a hard handoff error.
[[nodiscard]] bool module_has_ray_query_loop(const xir::Module *module) noexcept {
    if (module == nullptr) { return false; }
    for (auto *function : module->function_list()) {
        auto *definition = function->definition();
        if (definition == nullptr) { continue; }
        auto found = false;
        definition->traverse_instructions(
            [&found](const xir::Instruction *instruction) noexcept {
                auto tag = instruction->derived_instruction_tag();
                found = found ||
                        tag == xir::DerivedInstructionTag::RAY_QUERY_LOOP ||
                        tag == xir::DerivedInstructionTag::RAY_QUERY_DISPATCH;
            });
        if (found) { return true; }
    }
    return false;
}

// M4c step 2b: ray-query loop lowering.
//
// The native DXIL handoff emits the DXR 1.1 inline state machine explicitly, so
// every structured ray query must become ordinary control flow first:
//
//  * `reconstruct_ray_query_loop` turns the canonical
//    `$while (query.proceed()) { ... }` shell (and the equivalent manual
//    `$loop { if (!query.proceed()) break; ... }`) back into a
//    `RayQueryLoopInst`, so both spellings reach the emitter in one form;
//  * `lower_ray_query_to_loop` rewrites that structured loop into a plain
//    `LoopInst` plus the `RAY_QUERY_OBJECT_*` state machine.
//
// Running it *before* the structured optimization pipeline (and therefore
// before mem2reg, autodiff and destructuring) is deliberate: AST -> XIR hands
// over a structured, Phi-free form, so the lowering never meets a PHI-carrying
// handler (which it must reject), and the lowered loop then participates in
// `basic_opt` and survives autodiff exactly like any other loop.
[[nodiscard]] bool lower_ray_query_loops_in_xir(DxilNormalizeResult &result,
                                               xir::Module *module) noexcept {
    auto reconstruct = xir::reconstruct_ray_query_loop_pass_run_on_module(module);
    if (!reconstruct.succeeded()) {
        normalize_add_diagnostic(result, DxilDiagnosticSeverity::Error, "normalize",
                       luisa::format("ray-query loop reconstruction reported {} "
                                     "error(s): an explicit traversal loop has no "
                                     "canonical ray-query form (a nested query, an "
                                     "inner proceed, an early return or a candidate "
                                     "kind conflict)",
                                     reconstruct.error_count));
        return false;
    }
    if (reconstruct.reconstructed_ray_query_loop_count != 0u) {
        normalize_add_diagnostic(result, DxilDiagnosticSeverity::Info, "normalize",
                       luisa::format("reconstructed {} structured ray-query loop(s) "
                                     "from explicit traversal loops",
                                     reconstruct.reconstructed_ray_query_loop_count));
    }
    auto lower = xir::lower_ray_query_to_loop_pass_run_on_module(module);
    if (!lower.succeeded()) {
        normalize_add_diagnostic(result, DxilDiagnosticSeverity::Error, "normalize",
                       luisa::format("ray-query loop lowering reported {} error(s): "
                                     "the dispatch/handler region has no ordinary "
                                     "control-flow form that keeps the structured "
                                     "semantics",
                                     lower.error_count));
        return false;
    }
    if (lower.lowered_ray_query_loop_count != 0u) {
        normalize_add_diagnostic(result, DxilDiagnosticSeverity::Info, "normalize",
                       luisa::format("lowered {} structured ray-query loop(s) to "
                                     "ordinary control flow",
                                     lower.lowered_ray_query_loop_count));
    }
    if (module_has_ray_query_loop(module)) {
        normalize_add_diagnostic(result, DxilDiagnosticSeverity::Error, "normalize",
                       "ray-query loop lowering left a RAY_QUERY_LOOP or a "
                       "RAY_QUERY_DISPATCH instruction in the module; the native "
                       "DXIL handoff emits the DXR 1.1 inline state machine only");
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// DXIL callable legalization on the raw CFG (plan 02 §5.1/§5.2)
// ---------------------------------------------------------------------------

// Every callable reachable from `definition` through a *reachable* call site, in
// callee-before-caller order. The traversal is exactly the one the emitter uses,
// so "reachable callable" means the same thing in both phases.
void collect_reachable_functions(const xir::FunctionDefinition *definition,
                                 luisa::unordered_set<const xir::Function *> &visited,
                                 luisa::vector<const xir::FunctionDefinition *> &post_order) noexcept {
    if (definition == nullptr) { return; }
    struct Frame {
        const xir::FunctionDefinition *definition{nullptr};
        luisa::vector<const xir::CallableFunction *> callees;
        size_t next{0u};
    };
    auto gather = [](const xir::FunctionDefinition *function) noexcept {
        luisa::vector<const xir::CallableFunction *> result;
        if (function == nullptr) { return result; }
        function->traverse_basic_blocks(
            xir::BasicBlockTraversalOrder::REVERSE_POST_ORDER,
            [&result](const xir::BasicBlock *block) noexcept {
                for (auto *instruction : block->instructions()) {
                    if (instruction->derived_instruction_tag() !=
                        xir::DerivedInstructionTag::CALL) {
                        continue;
                    }
                    auto *call = static_cast<const xir::CallInst *>(instruction);
                    auto *callee = call->callee();
                    if (callee == nullptr ||
                        callee->derived_function_tag() !=
                            xir::DerivedFunctionTag::CALLABLE) {
                        continue;
                    }
                    result.emplace_back(
                        static_cast<const xir::CallableFunction *>(callee));
                }
            });
        return result;
    };
    luisa::vector<Frame> stack;
    visited.emplace(definition);
    stack.emplace_back(Frame{definition, gather(definition), 0u});
    while (!stack.empty()) {
        auto &frame = stack.back();
        if (frame.next < frame.callees.size()) {
            auto *callee = frame.callees[frame.next++];
            if (visited.emplace(callee).second) {
                stack.emplace_back(Frame{callee, gather(callee), 0u});
            }
            continue;
        }
        auto *current = frame.definition;
        stack.pop_back();
        post_order.emplace_back(current);
    }
}

// `Function::definition()` has a non-const definition in `FunctionDefinition`
// that hides the const overload, so a const-safe wrapper is used everywhere a
// callable body must be inspected from a `const Function *`.
[[nodiscard]] const xir::FunctionDefinition *
normalize_function_definition(const xir::Function *function) noexcept {
    return function == nullptr ? nullptr :
                                 const_cast<xir::Function *>(function)->definition();
}

[[nodiscard]] const xir::Value *normalize_root_lvalue(const xir::Value *value) noexcept {
    while (value != nullptr && value->isa<xir::GEPInst>()) {
        value = static_cast<const xir::GEPInst *>(value)->base();
    }
    return value;
}

// True when any reachable instruction of `definition` uses a special register.
// Such a register is materialized from the kernel entry prologue, so a callable
// that reads one cannot be outlined: it must be specialized into its call site.
[[nodiscard]] bool uses_special_register(const xir::FunctionDefinition *definition) noexcept {
    auto found = false;
    definition->traverse_basic_blocks(
        xir::BasicBlockTraversalOrder::REVERSE_POST_ORDER,
        [&found](const xir::BasicBlock *block) noexcept {
            if (found) { return; }
            for (auto *instruction : block->instructions()) {
                for (auto i = 0u; i < instruction->operand_count(); ++i) {
                    auto *operand = instruction->operand(i);
                    if (operand != nullptr &&
                        operand->derived_value_tag() ==
                            xir::DerivedValueTag::SPECIAL_REGISTER) {
                        found = true;
                        return;
                    }
                }
            }
        });
    return found;
}

// True when any reachable instruction of `definition` is one of the two inline
// ray-query state-machine instructions. Such a callable is always specialized
// into its call site for the same reason a `PRINT` site is: the debug
// instance-index guard must abort the *whole* invocation, which an outlined
// callee cannot do. A query created inside an outlined function would also be a
// second, independent DXIL query object, which the native profile does not model.
[[nodiscard]] bool contains_ray_query_object_op(
    const xir::FunctionDefinition *definition) noexcept {
    if (definition == nullptr) { return false; }
    auto found = false;
    definition->traverse_basic_blocks(
        xir::BasicBlockTraversalOrder::REVERSE_POST_ORDER,
        [&found](const xir::BasicBlock *block) noexcept {
            if (found) { return; }
            for (auto *instruction : block->instructions()) {
                auto tag = instruction->derived_instruction_tag();
                if (tag == xir::DerivedInstructionTag::RAY_QUERY_OBJECT_READ ||
                    tag == xir::DerivedInstructionTag::RAY_QUERY_OBJECT_WRITE) {
                    found = true;
                    return;
                }
            }
        });
    return found;
}

// These effects belong to the entry's reporting, termination or output ABI.
// Ordinary arithmetic and quad derivatives can stay inside an outlined call.
[[nodiscard]] bool contains_entry_effect(const xir::FunctionDefinition *definition) noexcept {
    if (definition == nullptr) { return false; }
    auto found = false;
    definition->traverse_basic_blocks(
        xir::BasicBlockTraversalOrder::REVERSE_POST_ORDER,
        [&found](const xir::BasicBlock *block) noexcept {
            if (found) { return; }
            for (auto *instruction : block->instructions()) {
                auto tag = instruction->derived_instruction_tag();
                if (tag == xir::DerivedInstructionTag::PRINT ||
                    tag == xir::DerivedInstructionTag::ASSERT ||
                    tag == xir::DerivedInstructionTag::RASTER_DISCARD ||
                    (tag == xir::DerivedInstructionTag::THREAD_GROUP &&
                     raster::depth_mode(static_cast<const xir::ThreadGroupInst *>(instruction)->op()) != raster::Depth::none)) {
                    found = true;
                    return;
                }
            }
        });
    return found;
}

// The exact DXIL callable boundary of M2a. A call is kept outlined only when the
// callee's whole signature is a legal DXIL internal-function ABI:
// * value parameters of a representable SSA type;
// * reference parameters bound to a *plain function-local typed pointer* (a
//   LOCAL alloca or an incoming local reference parameter);
// * no resource, shared-memory or opaque argument;
// * no special register read inside the callee.
// Everything else is inlined into the call site. This is a real ABI rule, not a
// workaround: DXIL has no resource-handle or TGSM function-parameter ABI.
//
// M4a adds one *policy* rule: a callable that prints, asserts, or can hit a debug
// out-of-range guard is always specialized into its call site. A guard aborts the
// whole invocation by branching to the kernel exit block, which an outlined callee
// cannot reach, and `enable_debug_info` therefore makes every callable inline.
[[nodiscard]] bool call_must_be_inlined(xir::CallInst *call,
                                        bool force_inline_for_debug,
                                        bool &must_inline,
                                        luisa::string &reason) noexcept {
    must_inline = false;
    auto *callee = call->callee();
    if (callee == nullptr) {
        reason = "a call has no callee";
        return false;
    }
    auto *definition = normalize_function_definition(callee);
    if (callee->derived_function_tag() == xir::DerivedFunctionTag::EXTERNAL ||
        definition == nullptr) {
        reason = "a call targets a bodyless external callable declaration; the native "
                 "DXIL compiler needs an in-module definition (external callable "
                 "linkage is not part of the M2a ABI)";
        return false;
    }
    if (callee->derived_function_tag() != xir::DerivedFunctionTag::CALLABLE) {
        reason = luisa::format("a call targets '{}', which is not a callable function",
                               xir::to_string(callee->derived_function_tag()));
        return false;
    }
    if (definition->body_block() == nullptr) {
        reason = "a call targets a callable definition without a body block; the "
                 "native DXIL compiler cannot outline a bodyless definition";
        return false;
    }
    luisa::vector<const xir::Argument *> formals;
    for (auto *formal : callee->arguments()) { formals.emplace_back(formal); }
    if (formals.size() != call->argument_count()) {
        reason = luisa::format("a call passes {} argument(s) but its callee declares {}",
                               call->argument_count(), formals.size());
        return false;
    }
    for (auto i = size_t{0u}; i < formals.size(); ++i) {
        auto *formal = formals[i];
        auto *actual = call->argument(i);
        auto *type = formal->type();
        if (actual == nullptr || type == nullptr) {
            reason = luisa::format("call argument {} has no type", i);
            return false;
        }
        switch (formal->derived_argument_tag()) {
            case xir::DerivedArgumentTag::RESOURCE:
                must_inline = true;
                reason = luisa::format(
                    "the callable takes a resource argument ('{}'); a resource handle "
                    "has no DXIL function-parameter ABI",
                    type->description());
                break;
            case xir::DerivedArgumentTag::REFERENCE: {
                // M3c: an `IndirectDispatchBuffer` is an opaque *resource*
                // handle that XIR models as a `REFERENCE` argument. There is no
                // DXIL reference-parameter form for a descriptor, so every call
                // that takes one is specialized into its call site; the record
                // write then names the kernel argument directly.
                if (type->is_custom()) {
                    must_inline = true;
                    reason = luisa::format(
                        "the callable takes the opaque argument '{}'; a resource "
                        "handle has no DXIL function-parameter ABI",
                        type->description());
                    break;
                }
                auto *root = normalize_root_lvalue(actual);
                auto is_local_alloca =
                    root != nullptr && root->isa<xir::AllocaInst>() &&
                    static_cast<const xir::AllocaInst *>(root)->is_local();
                auto is_incoming_reference =
                    root != nullptr && root->isa<xir::ReferenceArgument>() &&
                    static_cast<const xir::ReferenceArgument *>(root)->parent_function() ==
                        call->parent_function();
                if (!is_local_alloca && !is_incoming_reference) {
                    must_inline = true;
                    reason = luisa::format(
                        "call argument {} is not a plain function-local typed pointer "
                        "(LOCAL alloca or incoming reference parameter)",
                        i);
                } else if (actual != root) {
                    // A reference parameter carries the caller's whole word image:
                    // a sub-object reference (a GEP path) has no DXIL pointer form
                    // that stays inside the object, so such a call is specialized.
                    must_inline = true;
                    reason = luisa::format(
                        "call argument {} is a sub-object reference; a DXIL reference "
                        "parameter must name a whole private object",
                        i);
                }
                break;
            }
            case xir::DerivedArgumentTag::VALUE:
                if (!is_dxil_value_type(type)) {
                    must_inline = true;
                    reason = luisa::format("call argument {} has type '{}', which has no "
                                           "DXIL register representation: {}",
                                           i, type->description(),
                                           dxil_type_rejection_reason(type));
                } else if (type->is_vector() || type->is_matrix() ||
                           type->is_array() || type->is_cooperative_vector() || type->is_structure()) {
                    // DXIL validator forbids vector and aggregate parameters on
                    // internal functions (`Instructions must be of an allowed
                    // type` / `DeclFnFlattenParam`): a vector/matrix/array/struct
                    // value parameter has no DXIL call ABI and must be specialized
                    // into its call site.
                    must_inline = true;
                    reason = luisa::format(
                        "call argument {} has the non-scalar type '{}'; DXIL cannot "
                        "pass a vector or aggregate value to an internal function",
                        i, type->description());
                }
                break;
        }
        if (must_inline) { break; }
    }
    if (!must_inline) {
        if (auto *ret_type = callee->type(); ret_type != nullptr) {
            if (!is_dxil_value_type(ret_type)) {
                must_inline = true;
                reason = luisa::format(
                    "the callable returns type '{}', which has no DXIL register representation: {}",
                    ret_type->description(), dxil_type_rejection_reason(ret_type));
            } else if (ret_type->is_vector() || ret_type->is_matrix() ||
                       ret_type->is_array() || ret_type->is_cooperative_vector() || ret_type->is_structure()) {
                // DXIL forbids vector and aggregate return types on internal
                // functions; inline the call into its caller so the value stays
                // local and can be scalarized.
                must_inline = true;
                reason = luisa::format(
                    "the callable returns the non-scalar type '{}'; DXIL cannot return "
                    "a vector or aggregate from an internal function",
                    ret_type->description());
            }
        }
    }
    if (!must_inline && uses_special_register(definition)) {
        must_inline = true;
        reason = "the callable reads a dispatch/thread special register, which is "
                 "materialized once in the kernel entry prologue";
    }
    if (!must_inline && force_inline_for_debug) {
        must_inline = true;
        reason = "the shader is compiled with enable_debug_info, so every debug "
                 "assertion and every debug out-of-range check must run in the kernel "
                 "entry point and abort the whole invocation";
    }
    if (!must_inline && contains_entry_effect(definition)) {
        must_inline = true;
        reason = "the callable reports, terminates the invocation or writes an entry output";
    }
    if (!must_inline && contains_ray_query_object_op(definition)) {
        must_inline = true;
        reason = "the callable runs the inline-ray-query state machine; the query, "
                 "its debug instance-index guard and its abort contract all belong "
                 "to the kernel entry point";
    }
    return true;
}

// Collects the call sites that must be inlined *now* and reports the calls that
// can never be legalized (external declarations). Recursion is rejected once,
// before the loop, because inlining cannot remove a cycle.
[[nodiscard]] bool collect_required_inline_sites(DxilNormalizeResult &result,
                                                 xir::Module *module,
                                                 luisa::vector<xir::CallInst *> &sites,
                                                 bool force_inline_for_debug,
                                                 const xir::CallableFunction *discard_helper) noexcept {
    luisa::unordered_set<const xir::Function *> visited;
    luisa::vector<const xir::FunctionDefinition *> definitions;
    for (auto *function : module->function_list()) {
        if (function->derived_function_tag() == xir::DerivedFunctionTag::KERNEL ||
            function->derived_function_tag() == xir::DerivedFunctionTag::RASTER_STAGE) {
            collect_reachable_functions(function->definition(),
                                        visited, definitions);
            break;
        }
    }
    for (auto *definition : definitions) {
        definition->traverse_basic_blocks(
            xir::BasicBlockTraversalOrder::REVERSE_POST_ORDER,
            [&](const xir::BasicBlock *block) noexcept {
                for (auto *instruction : block->instructions()) {
                    if (instruction->derived_instruction_tag() !=
                        xir::DerivedInstructionTag::CALL) {
                        continue;
                    }
                    auto *call = static_cast<xir::CallInst *>(
                        const_cast<xir::Instruction *>(instruction));
                    auto must_inline = false;
                    auto reason = luisa::string{};
                    if (!call_must_be_inlined(call, force_inline_for_debug, must_inline, reason)) {
                        normalize_add_diagnostic(result, DxilDiagnosticSeverity::Error,
                                       "normalize",
                                       luisa::format("callable legalization failed: {}",
                                                     reason));
                        continue;
                    }
                    // Keep the generated void discard helper separate. Inlining
                    // its terminator would drop the edge to the quad merge.
                    if (must_inline && call->callee() != discard_helper) {
                        sites.emplace_back(call);
                    }
                }
            });
    }
    return !result.has_errors();
}

// Detects a cycle in the reachable call graph. DXIL has no recursive or indirect
// call ABI, so recursion is a hard error naming the offending callable.
[[nodiscard]] bool reject_recursive_calls(DxilNormalizeResult &result,
                                          xir::Module *module) noexcept {
    struct Frame {
        const xir::FunctionDefinition *definition{nullptr};
        luisa::vector<const xir::CallableFunction *> callees;
        size_t next{0u};
    };
    const xir::FunctionDefinition *kernel = nullptr;
    for (auto *function : module->function_list()) {
        if (function->derived_function_tag() == xir::DerivedFunctionTag::KERNEL ||
            function->derived_function_tag() == xir::DerivedFunctionTag::RASTER_STAGE) {
            kernel = function->definition();
            break;
        }
    }
    if (kernel == nullptr) { return true; }
    auto gather = [](const xir::FunctionDefinition *function) noexcept {
        luisa::vector<const xir::CallableFunction *> result;
        function->traverse_basic_blocks(
            xir::BasicBlockTraversalOrder::REVERSE_POST_ORDER,
            [&result](const xir::BasicBlock *block) noexcept {
                for (auto *instruction : block->instructions()) {
                    if (instruction->derived_instruction_tag() !=
                        xir::DerivedInstructionTag::CALL) {
                        continue;
                    }
                    auto *callee =
                        static_cast<const xir::CallInst *>(instruction)->callee();
                    if (callee == nullptr ||
                        callee->derived_function_tag() !=
                            xir::DerivedFunctionTag::CALLABLE ||
                        normalize_function_definition(callee) == nullptr) {
                        continue;
                    }
                    result.emplace_back(
                        static_cast<const xir::CallableFunction *>(callee));
                }
            });
        return result;
    };
    luisa::unordered_set<const xir::Function *> on_stack;
    luisa::unordered_set<const xir::Function *> visited;
    luisa::vector<Frame> stack;
    visited.emplace(kernel);
    on_stack.emplace(kernel);
    stack.emplace_back(Frame{kernel, gather(kernel), 0u});
    while (!stack.empty()) {
        auto &frame = stack.back();
        if (frame.next < frame.callees.size()) {
            auto *callee = frame.callees[frame.next++];
            if (on_stack.count(callee) != 0u) {
                normalize_add_diagnostic(result, DxilDiagnosticSeverity::Error, "normalize",
                               "the reachable call graph is recursive: a callable is "
                               "reachable from itself, and DXIL has no recursive "
                               "function call ABI");
                return false;
            }
            if (visited.emplace(callee).second) {
                on_stack.emplace(callee);
                stack.emplace_back(Frame{callee, gather(callee), 0u});
            }
            continue;
        }
        on_stack.erase(frame.definition);
        stack.pop_back();
    }
    return true;
}

// Every reachable block of the kernel and of every reachable callable must be
// terminated before any successor/terminator scan runs (plan 02 §2.1 step 10).
[[nodiscard]] bool verify_all_blocks_terminated(DxilNormalizeResult &result,
                                                xir::Module *module) noexcept {
    luisa::unordered_set<const xir::Function *> visited;
    luisa::vector<const xir::FunctionDefinition *> definitions;
    for (auto *function : module->function_list()) {
        if (function->derived_function_tag() == xir::DerivedFunctionTag::KERNEL ||
            function->derived_function_tag() == xir::DerivedFunctionTag::RASTER_STAGE) {
            collect_reachable_functions(function->definition(),
                                        visited, definitions);
            break;
        }
    }
    for (auto *definition : definitions) {
        auto unterminated = false;
        definition->traverse_basic_blocks(
            xir::BasicBlockTraversalOrder::REVERSE_POST_ORDER,
            [&unterminated](const xir::BasicBlock *block) noexcept {
                if (!block->is_terminated()) { unterminated = true; }
            });
        if (unterminated) {
            normalize_add_diagnostic(result, DxilDiagnosticSeverity::Error, "normalize",
                           "a reachable basic block is not terminated in the "
                           "normalized module");
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Native autodiff lowering (plan 02 §2.2, milestone M4b)
// ---------------------------------------------------------------------------

// Lowers every `AUTODIFF_SCOPE` of the module in XIR. This replaces the
// historical `lower_autodiff_to_ast -> create_shader -> HLSL` recursion: the
// scope is expanded into the same module, which then enters the ordinary DXIL
// schedule unchanged. The exact-XIR entry never calls this helper, so an
// unlowered autodiff module handed to `compile_dxil_xir` stays rejected.
[[nodiscard]] bool lower_autodiff_in_xir(DxilNormalizeResult &result,
                                         xir::Module *module,
                                         bool optimize,
                                         const xir::OptimizationPipelineOptions &pipeline_options,
                                         lc::cost::TargetArchProfile cost_profile,
                                         const xir::CallableFunction *discard_helper) noexcept {
    // 1. Autodiff needs one whole-program body and inlining cannot remove a
    //    cycle, so recursion is rejected before the first mutation.
    if (!reject_recursive_calls(result, module)) { return false; }

    // 2. Structured control flow -> raw CFG. Multi-block callees may only be
    //    cloned into a destructured caller, and a leaked owned block means the
    //    region ownership the transform relies on is unknown.
    auto destructure = xir::destructure_cfg_pass_run_on_module(module);
    if (!destructure.succeeded()) {
        normalize_add_diagnostic(
            result, DxilDiagnosticSeverity::Error, "normalize",
            luisa::format("autodiff pre-legalization failed: {} error(s) and {} "
                          "leaked block(s) while lowering structured control flow "
                          "to raw CFG",
                          destructure.error_count,
                          destructure.leaked_block_count));
        return false;
    }

    // 3. Inline every callable into the kernel. A call that survives hides its
    //    differentiated code from the scope, which is a silently wrong gradient
    //    rather than a smaller shader, so every skipped-call counter is fatal.
    auto options = xir::InlineOptions{.allow_autodiff_scope_in_caller = true,
                                      .consume_call_site_diagnostic_metadata = true,
                                      .override_noinline = true};
    auto inline_info = [&] {
        if (!discard_helper) { return xir::inline_all_pass_run_on_module(module, options); }
        // A generated discard has no differentiated body. Its call boundary
        // lets the demoted lane rejoin the quad at the source merge.
        for (;;) {
            luisa::vector<xir::CallInst *> sites;
            for (auto f : module->function_list()) {
                if (!f->definition()) { continue; }
                f->definition()->traverse_instructions([&](xir::Instruction *inst) {
                    if (inst->isa<xir::CallInst>()) {
                        auto call = static_cast<xir::CallInst *>(inst);
                        if (call->callee() != discard_helper) { sites.emplace_back(call); }
                    }
                });
            }
            if (sites.empty()) { return xir::InlineInfo{}; }
            auto info = xir::inline_call_sites_pass_run_on_module(module, luisa::span{sites}, options);
            if (!info.inlined_call_count) { return info; }
        }
    }();
    auto skipped_call_count =
        inline_info.rejected_malformed_call_count +
        inline_info.skipped_recursive_callable_count +
        inline_info.skipped_declaration_call_count +
        inline_info.skipped_structured_call_count +
        inline_info.skipped_constrained_call_count +
        inline_info.skipped_metadata_call_count +
        inline_info.skipped_noinline_call_count;
    if (skipped_call_count != 0u) {
        normalize_add_diagnostic(
            result, DxilDiagnosticSeverity::Error, "normalize",
            luisa::format(
                "autodiff lowering needs a single whole-program body, but {} call "
                "site(s) could not be inlined (malformed={}, recursive={}, "
                "declaration={}, structured={}, constrained={}, metadata={}, "
                "noinline={}); a surviving call would hide its differentiated "
                "code from the autodiff scope",
                skipped_call_count,
                inline_info.rejected_malformed_call_count,
                inline_info.skipped_recursive_callable_count,
                inline_info.skipped_declaration_call_count,
                inline_info.skipped_structured_call_count,
                inline_info.skipped_constrained_call_count,
                inline_info.skipped_metadata_call_count,
                inline_info.skipped_noinline_call_count));
        return false;
    }

    // 4. The documented one-shot post-inline cleanup (never at O0, exactly like
    //    the ordinary schedule below). Do not run `simplify_cfg` before
    //    `restructure_cfg`: merging a single-block loop body into its update
    //    block collapses `body -> update` into `loop_body_succ == canonical_latch`,
    //    which makes `restructure_cfg` emit `SimpleLoopInst` instead of `LoopInst`
    //    and causes XIR autodiff to reject fixed-trip `$for` loops. `simplify_cfg`
    //    runs in step 8 after autodiff finishes.
      if (optimize) {
          auto cleanup = xir::create_post_inline_cleanup_pipeline(pipeline_options);
          xir::PassPipeline::Observer cleanup_observer;
          bool collect_cleanup_stats = !result.xir_stages.empty();
          if (collect_cleanup_stats) {
              cleanup_observer = lc::cost::make_xir_pass_observer(
                  result.pass_trace, cost_profile,
                  pipeline_options.enable_fast_math);
          }
          auto cleanup_stats = cleanup.run(module, collect_cleanup_stats ? &cleanup_observer : nullptr);
          if (!cleanup_stats.succeeded()) {
            normalize_add_diagnostic(result, DxilDiagnosticSeverity::Error, "normalize",
                           "the autodiff post-inline XIR cleanup pipeline did not "
                           "converge");
            return false;
        }
        (void)xir::dead_arg_elim_pass_run_on_module(module);
    }

    // 5. Autodiff consumes *Phi-free structured* XIR, so the register values are
    //    spilled to typed allocas before the restructurer rebuilds the
    //    If/Loop/Switch constructs over that memory form.
    (void)xir::reg2mem_pass_run_on_module(module);

    // 6. Rebuild the structured constructs the transform understands. The
    //    module is exclusively owned here, so the in-place mutation mode is the
    //    honest choice: the whole module is discarded on failure.
    auto restructure = xir::restructure_cfg_pass_run_on_module(
        module, nullptr,
        xir::RestructureCFGOptions{
            .mutation_mode = xir::RestructureCFGMutationMode::IN_PLACE_DISCARDABLE});
    if (!restructure.succeeded()) {
        normalize_add_diagnostic(
            result, DxilDiagnosticSeverity::Error, "normalize",
            luisa::format("autodiff pre-legalization could not rebuild structured "
                          "control flow (irreducible={}, unstructured={}, "
                          "invalid={}, iteration_limit={})",
                          restructure.irreducible_region_count,
                          restructure.unstructured_branch_count,
                          restructure.invalid_construct_count,
                          restructure.iteration_limit_count));
        return false;
    }

    // 7. Restructuring creates merge blocks with several predecessors, so the
    //    value form must be Phi-free again at this boundary.
    (void)xir::reg2mem_pass_run_on_module(module);

    // 8. Autodiff requires every value to have one physical owner.
    auto self_referential = xir::fix_self_referential_pass_run_on_module(module);
    if (!self_referential.succeeded()) {
        normalize_add_diagnostic(result, DxilDiagnosticSeverity::Error, "normalize",
                       luisa::format("{} self-referential value(s) could not be "
                                     "repaired before the autodiff transform",
                                     self_referential.unresolved_count));
        return false;
    }

    // 9. The exact structured/Phi-free contract the transform consumes. This is
    //    exactly the output boundary `restructure_cfg` guarantees and the one the
    //    SPIR-V pre-autodiff schedule verifies: a raw `CONDITIONAL_BRANCH`/
    //    `INDEXED_BRANCH` must *not* be rejected here, because a canonical
    //    structured `LoopInst` keeps a `ConditionalBranchInst` in its prepare
    //    block (`count_canonical_conditional_loop_prepare` and
    //    `analyze_simple_counted_loop` both depend on that form), so
    //    `require_no_unstructured_control_flow` would reject every legal
    //    autodiff loop.
    if (!verify_and_report_with_options(
            result, module, "pre-autodiff XIR",
            {.require_terminated_blocks = true,
             .require_no_phi = true,
             .require_unique_merge_blocks = true,
             .require_canonical_break_continue_targets = true})) {
        return false;
    }
    if (is_source_dump_enabled()) {
        normalize_add_diagnostic(result, DxilDiagnosticSeverity::Info, "normalize",
                       luisa::string{"pre-autodiff XIR module:\n"} +
                           xir::xir_to_text_translate(module, true));
    }

    // 10. The transform itself.
    auto autodiff = xir::autodiff_pass_run_on_module(module);
    normalize_add_diagnostic(result, DxilDiagnosticSeverity::Info, "normalize",
                   luisa::format("autodiff lowered {} scope(s) and removed {} "
                                 "instruction(s) in XIR",
                                 autodiff.transformed_scope_count,
                                 autodiff.removed_instruction_count));

    // 11. The documented scalarization/SROA/reg2mem cleanup. The output stays
    //     Phi-free on purpose: the final mem2reg of the ordinary schedule
    //     recovers the native PHIs of the raw-CFG handoff.
    (void)xir::scalarizer_pass_run_on_module(module);
    (void)xir::sroa_pass_run_on_module(module, xir::SROAOptions{.decompose_vectors = true});
    (void)xir::reg2mem_pass_run_on_module(module);

    // 12. The handoff contract: no autodiff construct may survive.
    if (module_has_autodiff_construct(module)) {
        normalize_add_diagnostic(result, DxilDiagnosticSeverity::Error, "normalize",
                       "autodiff lowering left an AUTODIFF_SCOPE or an "
                       "AUTODIFF_INTRINSIC instruction in the module; the native "
                       "DXIL handoff rejects unlowered autodiff constructs");
        return false;
    }
    if (!verify_and_report(result, module, "post-autodiff XIR")) { return false; }
    if (is_source_dump_enabled()) {
        normalize_add_diagnostic(result, DxilDiagnosticSeverity::Info, "normalize",
                       luisa::string{"post-autodiff XIR module:\n"} +
                           xir::xir_to_text_translate(module, true));
    }
    return true;
}

}// namespace

DxilNormalizeResult normalize_ast_to_dxil_xir(luisa::compute::Function kernel,
                                             const luisa::compute::ShaderOption &option,
                                             const DxilTarget &target,
                                             luisa::optional<xir::RasterStage> stage) noexcept {
    DxilNormalizeResult result;
    if (!kernel) {
        normalize_add_diagnostic(result, DxilDiagnosticSeverity::Error, "normalize",
                       "AST -> XIR normalization requires a non-empty AST kernel");
        return result;
    }
    auto target_reason = target.validate_reason();
    if (!target_reason.empty()) {
        normalize_add_diagnostic(result, DxilDiagnosticSeverity::Error, "normalize",
                       luisa::format("AST -> XIR normalization received an invalid "
                                     "DxilTarget: {}",
                                     target_reason));
        return result;
    }
    // The optional XIR optimization schedule follows the same policy as the
    // low-level builder: `LUISA_XIR_DISABLE_OPTIMIZATION=1` or an O0 DXIL build
    // keeps the module unoptimized, while every *required* legalization step
    // below still runs.
    auto opt_level = resolve_dxil_opt_level(option.enable_driver_optimization);
    auto optimize = opt_level != luisa::dxil::OptLevel::O0 &&
                    !is_xir_optimization_disabled();
    xir::OptimizationPipelineOptions pipeline_options{
        .enable_fast_math = option.enable_fast_math};
    pipeline_options.enable_wave_atomic_optimizer = !stage.has_value() && target.enable_wave_ops;
    pipeline_options.wave_atomic_options.enable_fast_math =
        option.enable_fast_math;
    pipeline_options.wave_atomic_options.allow_float_atomic_add =
        option.enable_fast_math;
    pipeline_options.wave_atomic_options.allow_int64_atomics =
        target.enable_int64_atomics ||
        target.enable_int64_group_shared_atomics;
    const bool collect_stats = !option.stats_file_path.empty();
    const auto cost_profile = target.profile;

    // -----------------------------------------------------------------------
    // 1. AST -> XIR
    // -----------------------------------------------------------------------
    xir::AST2XIRConfig config{.raster_stage = stage};
    auto module = xir::ast_to_xir_translate(kernel, config);
    if (!module) {
        normalize_add_diagnostic(result, DxilDiagnosticSeverity::Error, "normalize",
                       "the AST -> XIR translator produced no module");
        return result;
    }
    if (!verify_and_report(result, module.get(), "initial XIR")) { return result; }
    if (collect_stats) {
        result.xir_stages.emplace_back(lc::cost::make_xir_stage_report(
            "xir_initial", module.get(), cost_profile, option.enable_fast_math));
    }
    if (is_source_dump_enabled()) {
        normalize_add_diagnostic(result, DxilDiagnosticSeverity::Info, "normalize",
                       luisa::string{"initial XIR module:\n"} +
                           xir::xir_to_text_translate(module.get(), option.enable_debug_info));
    }

    // -----------------------------------------------------------------------
    // 2. Reject constructs that must be lowered by a later milestone
    // -----------------------------------------------------------------------
    if (!reject_unlowered_constructs(result, module.get())) { return result; }
    auto quads = stage == xir::RasterStage::FRAGMENT ?
                     raster::prepare_fragment_quads(*module) :
                     raster::FragmentQuads{};
    if (quads.invalid_discard) {
        normalize_add_diagnostic(result, DxilDiagnosticSeverity::Error, "normalize",
                                 "Fragment discard has no continuation in a non-void callable requiring quad operations.");
        return result;
    }
    auto discard_helper = quads.discard;
    if (quads.protect) {
        pipeline_options.preserve_convergence = true;
        pipeline_options.enable_speculative_execution = false;
        pipeline_options.enable_if_conversion = false;
        pipeline_options.enable_jump_threading = false;
        pipeline_options.enable_loop_unswitch = false;
        pipeline_options.enable_loop_sink = false;
        pipeline_options.enable_loop_predication = false;
        pipeline_options.enable_gvn_hoist = false;
    }
    if (stage) {
        for (auto f : module->function_list()) {
            if (f->isa<xir::RasterStageFunction>()) { lc::xir_codegen::promote_read_only_arguments(*f->definition()); }
        }
    }

    // -----------------------------------------------------------------------
    // 2b. Ray-query loop lowering (M4c)
    // -----------------------------------------------------------------------
    // Must run *before* the structured optimization pipeline: the AST -> XIR
    // form is structured and Phi-free, so the lowering never meets a
    // PHI-carrying handler, and the resulting plain loop is then optimized (and
    // autodiff-lowered) like any other loop.
    if (!lower_ray_query_loops_in_xir(result, module.get())) { return result; }
    if (!verify_and_report(result, module.get(), "post-ray-query XIR")) {
        return result;
    }

    // -----------------------------------------------------------------------
    // 3. Optional structured optimization (never at O0)
    // -----------------------------------------------------------------------
    if (optimize) {
        auto pipeline = xir::create_basic_optimization_pipeline(pipeline_options);
        xir::PassPipeline::Observer observer;
        if (collect_stats) {
            observer = lc::cost::make_xir_pass_observer(
                result.pass_trace, cost_profile, option.enable_fast_math);
        }
        auto stats = pipeline.run(module.get(), collect_stats ? &observer : nullptr);
        if (!stats.succeeded()) {
            normalize_add_diagnostic(result, DxilDiagnosticSeverity::Error, "normalize",
                           "the structured XIR optimization pipeline did not converge");
            return result;
        }
    } else {
        normalize_add_diagnostic(result, DxilDiagnosticSeverity::Info, "normalize",
                       "optional XIR optimization is disabled (O0 or "
                       "LUISA_XIR_DISABLE_OPTIMIZATION=1): only the mandatory "
                       "legalization passes run");
    }
    if (!verify_and_report(result, module.get(), "post-optimization XIR")) {
        return result;
    }

    // -----------------------------------------------------------------------
    // 3b. Native autodiff lowering (M4b, plan 02 §2.2)
    // -----------------------------------------------------------------------
    // An autodiff kernel is lowered *in XIR*; it never re-enters the AST/HLSL
    // path. The helper returns a structured, verified, Phi-free module that
    // holds no autodiff construct, so the ordinary schedule below (reference
    // argument promotion, destructuring, callable legalization, mem2reg)
    // continues unchanged.
    if (module_has_autodiff_construct(module.get())) {
        if (!lower_autodiff_in_xir(result, module.get(), optimize, pipeline_options, cost_profile, discard_helper)) {
            return result;
        }
    }

    // -----------------------------------------------------------------------
    // 4. Legalization: read-only reference argument promotion
    // -----------------------------------------------------------------------
    auto promote_info = xir::promote_ref_arg_pass_run_on_module(module.get());
    if (promote_info.promoted_ref_arg_count != 0u) {
        normalize_add_diagnostic(result, DxilDiagnosticSeverity::Info, "normalize",
                       luisa::format("promoted {} read-only reference argument(s) to "
                                     "value arguments",
                                     promote_info.promoted_ref_arg_count));
    }

    // -----------------------------------------------------------------------
    // 5. Structured control flow -> raw CFG
    // -----------------------------------------------------------------------
    auto destructure = xir::destructure_cfg_pass_run_on_module(module.get());
    if (!destructure.succeeded()) {
        normalize_add_diagnostic(
            result, DxilDiagnosticSeverity::Error, "normalize",
            luisa::format("structuring failed: {} error(s) and {} leaked block(s) while "
                          "lowering structured control flow to raw CFG",
                          destructure.error_count, destructure.leaked_block_count));
        return result;
    }
    if (!verify_and_report(result, module.get(), "post-destructure XIR")) { return result; }

    // -----------------------------------------------------------------------
    // 6. DXIL callable legalization on the raw CFG (bounded fixed point)
    // -----------------------------------------------------------------------
    if (!reject_recursive_calls(result, module.get())) { return result; }
    // Raw CFG is emitted as-is, so DXIL does not need the SPIR-V restructurer's
    // invocation-convergence guard here; enabling it would keep calls that the
    // pointer/resource ABI cannot represent.
    xir::InlineOptions inline_options{
        .consume_call_site_diagnostic_metadata = true,
        .override_noinline = true};
    auto converged = false;
    auto total_inlined_sites = size_t{0u};
    for (auto round = size_t{0u}; round < k_max_legalization_rounds; ++round) {
        luisa::vector<xir::CallInst *> required_sites;
        if (!collect_required_inline_sites(result, module.get(), required_sites,
                                           option.enable_debug_info, discard_helper)) {
            return result;
        }
        if (required_sites.empty()) {
            converged = true;
            break;
        }
        auto info = xir::inline_call_sites_pass_run_on_module(
            module.get(),
            luisa::span<xir::CallInst *const>{required_sites.data(),
                                              required_sites.size()},
            inline_options);
        if (info.rejected_malformed_call_count > 0u) {
            normalize_add_diagnostic(
                result, DxilDiagnosticSeverity::Error, "normalize",
                luisa::format("DXIL callable legalization rejected {} malformed call "
                              "site(s); the shader is not legal XIR",
                              info.rejected_malformed_call_count));
            return result;
        }
        total_inlined_sites += required_sites.size();
        if (info.inlined_call_count == 0u) {
            normalize_add_diagnostic(
                result, DxilDiagnosticSeverity::Error, "normalize",
                luisa::format("DXIL callable legalization could not inline {} required "
                              "call site(s); a resource, shared-memory or opaque "
                              "callable ABI has no DXIL function-parameter form",
                              required_sites.size()));
            return result;
        }
        if (!verify_and_report(result, module.get(), "post-legalization XIR")) {
            return result;
        }
    }
    if (!converged) {
        normalize_add_diagnostic(
            result, DxilDiagnosticSeverity::Error, "normalize",
            luisa::format("DXIL callable legalization did not converge after {} rounds",
                          k_max_legalization_rounds));
        return result;
    }
    if (total_inlined_sites != 0u) {
        normalize_add_diagnostic(result, DxilDiagnosticSeverity::Info, "normalize",
                       luisa::format("DXIL callable legalization specialized {} call "
                                     "site(s) whose callee ABI has no DXIL "
                                     "function-parameter form",
                                     total_inlined_sites));
    }

    // -----------------------------------------------------------------------
    // 7. Memory -> SSA (mem2reg) and dead callable removal
    // -----------------------------------------------------------------------
    auto mem2reg_info = xir::mem2reg_pass_run_on_module(module.get());
    if (mem2reg_info.promoted_alloca_count != 0u) {
        normalize_add_diagnostic(result, DxilDiagnosticSeverity::Info, "normalize",
                       luisa::format("mem2reg promoted {} alloca(s), removed {} store(s) "
                                     "and {} load(s), inserted {} PHI node(s)",
                                     mem2reg_info.promoted_alloca_count,
                                     mem2reg_info.removed_store_count,
                                     mem2reg_info.removed_load_count,
                                     mem2reg_info.inserted_phi_count));
    }
    auto removal_info = xir::unused_callable_removal_pass_run_on_module(module.get());
    if (removal_info.removed_callable_count != 0u) {
        normalize_add_diagnostic(result, DxilDiagnosticSeverity::Info, "normalize",
                       luisa::format("removed {} callable definition(s) that became "
                                     "unreachable during legalization",
                                     removal_info.removed_callable_count));
    }
    // Typed reg2mem spill provenance is preserved through every clone and
    // interchange above, and this final mem2reg is where it disappears. A
    // non-promotable aggregate spill is still a legal private object, so a
    // benign remainder is only reported; an invalid spill marker is a defect in
    // the spill contract itself and fails closed (plan 02 §2.2).
    auto spill_audit = xir::audit_reg2mem_spills_on_module(module.get());
    if (spill_audit.remaining_invalid_spill_count != 0u) {
        normalize_add_diagnostic(
            result, DxilDiagnosticSeverity::Error, "normalize",
            luisa::format("{} reg2mem spill marker(s) are attached to an invalid "
                          "owner or carry an unknown kind after the final SSA recovery",
                          spill_audit.remaining_invalid_spill_count));
        return result;
    }
    if (spill_audit.remaining_spill_count() != 0u) {
        normalize_add_diagnostic(
            result, DxilDiagnosticSeverity::Info, "normalize",
            luisa::format("{} typed reg2mem spill(s) survived the final mem2reg as "
                          "private objects ({} PHI spill(s), {} cross-block spill(s)); "
                          "they are legal local storage but were not promoted to SSA",
                          spill_audit.remaining_spill_count(),
                          spill_audit.remaining_phi_spill_count,
                          spill_audit.remaining_cross_block_spill_count));
    }

    // -----------------------------------------------------------------------
    // 8. Optional post-inline cleanup, SSA optimization and CFG simplification
    //    (never at O0 or when LUISA_XIR_DISABLE_OPTIMIZATION=1)
    // -----------------------------------------------------------------------
    if (optimize) {
        xir::PassPipeline::Observer observer;
        const xir::PassPipeline::Observer *observer_ptr = nullptr;
        if (collect_stats) {
            observer = lc::cost::make_xir_pass_observer(
                result.pass_trace, cost_profile, option.enable_fast_math);
            observer_ptr = &observer;
        }
        // 8a. Post-inline cleanup on the raw CFG:  cleans up residual
        // non-promoted allocas and fuses byte-buffer reads.
        {
            auto cleanup = xir::create_post_inline_cleanup_pipeline(pipeline_options);
            auto stats = cleanup.run(module.get(), observer_ptr);
            if (!stats.succeeded()) {
                normalize_add_diagnostic(result, DxilDiagnosticSeverity::Error, "normalize",
                               "the post-inline XIR cleanup pipeline did not converge");
                return result;
            }
        }
        // 8b. SROA / aggregate load deferral in 8a can expose new promotable
        // scalar allocas; promote them before SSA optimization.
        auto post_cleanup_mem2reg = xir::mem2reg_pass_run_on_module(module.get());
        if (post_cleanup_mem2reg.promoted_alloca_count != 0u) {
            normalize_add_diagnostic(result, DxilDiagnosticSeverity::Info, "normalize",
                           luisa::format("secondary mem2reg promoted {} alloca(s), "
                                         "removed {} store(s) and {} load(s), inserted "
                                         "{} PHI node(s)",
                                         post_cleanup_mem2reg.promoted_alloca_count,
                                         post_cleanup_mem2reg.removed_store_count,
                                         post_cleanup_mem2reg.removed_load_count,
                                         post_cleanup_mem2reg.inserted_phi_count));
        }
        // 8c. Plain-CFG SSA optimization: the module is raw-CFG after
        // mem2reg, so LICM, CSE, GVN, SCCP, CVP, reassociation, div/rem
        // pairing, if-conversion and loop rotation all apply at the XIR level
        // before the scalarized DXIL handoff. Downstream DXIL LLVM 3.7 cannot
        // recover these high-level XIR semantics.
        {
            auto ssa = xir::create_ssa_optimization_pipeline(pipeline_options);
            auto stats = ssa.run(module.get(), observer_ptr);
            if (!stats.succeeded()) {
                normalize_add_diagnostic(result, DxilDiagnosticSeverity::Error, "normalize",
                               "the SSA XIR optimization pipeline did not converge");
                return result;
            }
        }
        if (!verify_and_report(result, module.get(), "post-ssa-opt XIR")) {
            return result;
        }
        // 8d. Drop dead callable arguments / callables exposed by the SSA
        // passes, then canonicalize the raw CFG for the DXIL handoff.
        auto dead_arg = xir::dead_arg_elim_pass_run_on_module(module.get());
        if (dead_arg.removed_arg_count != 0u) {
            normalize_add_diagnostic(result, DxilDiagnosticSeverity::Info, "normalize",
                           luisa::format("removed {} unused callable argument(s) after "
                                         "SSA optimization",
                                         dead_arg.removed_arg_count));
        }
        auto unused_after_ssa = xir::unused_callable_removal_pass_run_on_module(module.get());
        if (unused_after_ssa.removed_callable_count != 0u) {
            normalize_add_diagnostic(result, DxilDiagnosticSeverity::Info, "normalize",
                           luisa::format("removed {} callable definition(s) that became "
                                         "unreachable after SSA optimization",
                                         unused_after_ssa.removed_callable_count));
        }
        // `simplify_cfg` runs on the plain raw CFG domain by contract; it folds
        // constant branches/switch selectors and drops unreachable blocks.
        auto simplify = xir::simplify_cfg_pass_run_on_module(module.get());
        if (simplify.changed()) {
            normalize_add_diagnostic(result, DxilDiagnosticSeverity::Info, "normalize",
                           luisa::format("simplify_cfg folded {} branch(es), {} "
                                         "switch(es), threaded {} empty block(s), "
                                         "merged {} straight-line block(s) and removed "
                                         "{} unreachable block(s)",
                                         simplify.folded_constant_cond_br_count,
                                         simplify.folded_switch_count,
                                         simplify.threaded_empty_block_count,
                                         simplify.merged_straight_line_count,
                                         simplify.removed_unreachable_block_count));
        }
    }
    if (!verify_and_report(result, module.get(), "post-cleanup XIR")) { return result; }

    // -----------------------------------------------------------------------
    // 9. Self-referential repair
    // -----------------------------------------------------------------------
    auto self_referential = xir::fix_self_referential_pass_run_on_module(module.get());
    if (!self_referential.succeeded()) {
        normalize_add_diagnostic(result, DxilDiagnosticSeverity::Error, "normalize",
                       luisa::format("{} self-referential value(s) could not be repaired "
                                     "before the native DXIL handoff",
                                     self_referential.unresolved_count));
        return result;
    }

    // -----------------------------------------------------------------------
    // 10. Final verification of the handoff contract
    // -----------------------------------------------------------------------
    if (!verify_and_report(result, module.get(), "normalized XIR")) { return result; }
    if (!verify_all_blocks_terminated(result, module.get())) { return result; }

    if (is_source_dump_enabled()) {
        normalize_add_diagnostic(result, DxilDiagnosticSeverity::Info, "normalize",
                       luisa::string{"normalized XIR module:\n"} +
                           xir::xir_to_text_translate(module.get(), option.enable_debug_info));
    }
    if (collect_stats) {
        result.xir_stages.emplace_back(lc::cost::make_xir_stage_report(
            "xir_post_opt", module.get(), cost_profile, option.enable_fast_math));
    }
    result.module = std::move(module);
    return result;
}

}// namespace lc::dxil
