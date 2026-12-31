#include "utils.h"
#include "../../xir/read_only_projection.h"
#include "../../xir/raster_stage.h"
#include "dialect.h"
#include "pointer_legalization.h"
#include "structural_closure.h"
#include "target_features.h"

#include "../../backend_print_code.h"
#include "../../shader_cost/shader_cost_types.h"
#include "../../shader_cost/xir_cost_bridge.h"
#include <cstdlib>
#include <fstream>
#include <luisa/core/clock.h>
#include <luisa/core/logging.h>
#include <luisa/core/platform.h>
#include <luisa/core/stl/format.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/core/stl/vector.h>
#include <luisa/xir/builder.h>
#include <luisa/xir/instructions/branch.h>
#include <luisa/xir/instructions/break.h>
#include <luisa/xir/instructions/continue.h>
#include <luisa/xir/instructions/loop.h>
#include <luisa/xir/instructions/phi.h>
#include <luisa/xir/instructions/unreachable.h>
#include <luisa/xir/passes/algebraic_simplify.h>
#include <luisa/xir/passes/autodiff.h>
#include <luisa/xir/passes/const_fold.h>
#include <luisa/xir/passes/cvp.h>
#include <luisa/xir/passes/dce.h>
#include <luisa/xir/passes/dead_arg_elim.h>
#include <luisa/xir/passes/dead_store_elimination.h>
#include <luisa/xir/passes/defer_local_aggregate_load.h>
#include <luisa/xir/passes/destructure_cfg.h>
#include <luisa/xir/passes/div_rem_pairs.h>
#include <luisa/xir/passes/early_cse.h>
#include <luisa/xir/passes/early_return_elimination.h>
#include <luisa/xir/passes/fix_self_referential.h>
#include <luisa/xir/passes/gvn.h>
#include <luisa/xir/passes/hoist_constant_array.h>
#include <luisa/xir/passes/if_conversion.h>
#include <luisa/xir/passes/indvar_simplify.h>
#include <luisa/xir/passes/inline.h>
#include <luisa/xir/passes/licm.h>
#include <luisa/xir/passes/local_load_elimination.h>
#include <luisa/xir/passes/local_store_forward.h>
#include <luisa/xir/passes/loop_deletion.h>
#include <luisa/xir/passes/loop_rotation.h>
#include <luisa/xir/passes/lower_ray_query_to_loop.h>
#include <luisa/xir/passes/mem2reg.h>
#include <luisa/xir/passes/pass_pipeline.h>
#include <luisa/xir/passes/reconstruct_ray_query_loop.h>
#include <luisa/xir/passes/phi_cleanup.h>
#include <luisa/xir/passes/promote_ref_arg.h>
#include <luisa/xir/passes/reassociate.h>
#include <luisa/xir/passes/reg2mem.h>
#include <luisa/xir/passes/restructure_cfg.h>
#include <luisa/xir/passes/scalarizer.h>
#include <luisa/xir/passes/sccp.h>
#include <luisa/xir/passes/select_factor.h>
#include <luisa/xir/passes/simplify_cfg.h>
#include <luisa/xir/passes/simplify_libcalls.h>
#include <luisa/xir/passes/sroa.h>
#include <luisa/xir/passes/trace_gep.h>
#include <luisa/xir/passes/unused_callable_removal.h>
#include <luisa/xir/translators/ast2xir.h>
#include <luisa/xir/translators/xir2text.h>
#include <luisa/xir/verifier.h>

namespace luisa::compute::spirv {
namespace {

struct TranslationDiagnostic {
    luisa::string *message{};

    [[nodiscard]] bool failed() const noexcept { return message && !message->empty(); }
    void reject(luisa::string reason) const noexcept {
        if (!message) { LUISA_ERROR_WITH_LOCATION("{}", reason); }
        if (message->empty()) { *message = std::move(reason); }
    }
};

SpirvOneShotLoopCanonicalizationInfo
canonicalize_spirv_codegen_one_shot_loops(
    xir::Module *module, TranslationDiagnostic diagnostic) noexcept {
    LUISA_ASSERT(module != nullptr,
                 "SPIR-V one-shot loop canonicalization requires a module.");
    SpirvOneShotLoopCanonicalizationInfo info;

    struct Candidate {
        xir::BasicBlock *owner{nullptr};
        xir::Instruction *loop{nullptr};
        xir::BasicBlock *header{nullptr};
        xir::BasicBlock *body{nullptr};
        xir::BasicBlock *continue_target{nullptr};
        xir::BasicBlock *merge{nullptr};
        luisa::unordered_set<xir::BasicBlock *> region;
        bool simple{false};
    };
    luisa::vector<Candidate> candidates;

    for (auto *function : module->function_list()) {
        auto *definition = function->definition();
        if (definition == nullptr ||
            definition->body_block() == nullptr) {
            continue;
        }
        luisa::unordered_set<xir::BasicBlock *> owned;
        for (auto *block : definition->basic_blocks()) {
            owned.emplace(block);
        }

        // Reachability is the least fixed point of encoded terminator edges.
        // Structured body/update identities that have no executable incoming
        // edge are deliberately absent; that distinction is exactly what the
        // physical SPIR-V boundary validator observes.
        luisa::unordered_set<xir::BasicBlock *> reachable;
        luisa::vector<xir::BasicBlock *> reachable_work;
        reachable.emplace(definition->body_block());
        reachable_work.emplace_back(definition->body_block());
        while (!reachable_work.empty()) {
            auto *block = reachable_work.back();
            reachable_work.pop_back();
            LUISA_ASSERT(block->is_terminated(),
                         "SPIR-V one-shot analysis found an unterminated "
                         "reachable block.");
            block->traverse_successors(
                false, [&](xir::BasicBlock *successor) noexcept {
                    LUISA_ASSERT(
                        owned.contains(successor),
                        "SPIR-V one-shot analysis escaped its function.");
                    if (reachable.emplace(successor).second) {
                        reachable_work.emplace_back(successor);
                    }
                });
        }

        for (auto *owner : definition->basic_blocks()) {
            if (!reachable.contains(owner) ||
                !owner->is_terminated()) {
                continue;
            }
            auto *terminator = owner->terminator();
            Candidate candidate;
            candidate.owner = owner;
            candidate.loop = terminator;
            if (terminator->isa<xir::LoopInst>()) {
                auto *loop = static_cast<xir::LoopInst *>(terminator);
                candidate.header = loop->prepare_block();
                candidate.body = loop->body_block();
                candidate.continue_target = loop->update_block();
                candidate.merge = loop->merge_block();
            } else if (terminator->isa<xir::SimpleLoopInst>()) {
                auto *loop =
                    static_cast<xir::SimpleLoopInst *>(terminator);
                candidate.header = loop->body_block();
                candidate.body = candidate.header;
                candidate.continue_target = candidate.header;
                candidate.merge = loop->merge_block();
                candidate.simple = true;
            } else {
                continue;
            }
            if (!owned.contains(candidate.header) ||
                !owned.contains(candidate.continue_target) ||
                !owned.contains(candidate.merge) ||
                candidate.header == candidate.merge) {
                continue;
            }

            // Let G=(V,E) be the executable all-edge CFG reachable from the
            // loop header before crossing its merge. A second iteration exists
            // iff E contains an edge from V back to the header. This is an
            // exact finite graph property: the visited set proves termination,
            // and no condition folding or path guess enters the decision.
            auto has_backedge = false;
            auto malformed = false;
            luisa::vector<xir::BasicBlock *> work;
            candidate.region.emplace(candidate.header);
            work.emplace_back(candidate.header);
            while (!work.empty() && !has_backedge && !malformed) {
                auto *block = work.back();
                work.pop_back();
                if (!block->is_terminated()) {
                    malformed = true;
                    break;
                }
                block->traverse_successors(
                    false, [&](xir::BasicBlock *successor) noexcept {
                        if (has_backedge || malformed ||
                            successor == candidate.merge) {
                            return;
                        }
                        if (!owned.contains(successor)) {
                            malformed = true;
                            return;
                        }
                        if (successor == candidate.header) {
                            has_backedge = true;
                            return;
                        }
                        if (candidate.region.emplace(successor).second) {
                            work.emplace_back(successor);
                        }
                    });
            }
            if (has_backedge || malformed) { continue; }

            // Every executable entry into the region must be either the loop
            // owner's edge to the header or an edge whose source is already in
            // the region. This is the exact single-entry predicate for the
            // subgraph being rewritten. Checking only the header is
            // insufficient: an external edge into an interior Break/Continue
            // block would make removing loop ownership observable on that
            // second path.
            auto has_external_entry = false;
            for (auto *region_block : candidate.region) {
                region_block->traverse_predecessors(
                    false, [&](xir::BasicBlock *predecessor) noexcept {
                        if (has_external_entry ||
                            !reachable.contains(predecessor)) {
                            return;
                        }
                        auto owner_entry =
                            region_block == candidate.header &&
                            predecessor == candidate.owner;
                        if (!owner_entry &&
                            !candidate.region.contains(predecessor)) {
                            has_external_entry = true;
                        }
                    });
                if (has_external_entry) { break; }
            }
            if (has_external_entry) { continue; }
            candidates.emplace_back(std::move(candidate));
        }
    }

    if (candidates.empty()) { return info; }

    if (auto trace = luisa::get_environment_variable("LUISA_XIR_TRACE_PASSES");
        trace && luisa::string_view{*trace} == "1") {
        for (auto &&candidate : candidates) {
            auto *definition = candidate.owner->parent_function();
            auto ordinal = [&](xir::BasicBlock *candidate_block) noexcept {
                auto index = size_t{0u};
                for (auto *owned : definition->basic_blocks()) {
                    if (owned == candidate_block) { return index; }
                    ++index;
                }
                return SIZE_MAX;
            };
            auto function_index = size_t{0u};
            for (auto *function : module->function_list()) {
                if (function->definition() == definition) { break; }
                ++function_index;
            }
            LUISA_VERBOSE_WITH_LOCATION(
                "[spirv-one-shot-loop] function={}, kind={}, owner={}, "
                "header={}, body={}, continue={}, merge={}, region_blocks={}.",
                function_index, candidate.simple ? "simple" : "loop",
                ordinal(candidate.owner), ordinal(candidate.header),
                ordinal(candidate.body),
                ordinal(candidate.continue_target), ordinal(candidate.merge),
                candidate.region.size());
            for (auto *block : candidate.region) {
                LUISA_VERBOSE_WITH_LOCATION(
                    "[spirv-one-shot-loop] region block={}, term={}.",
                    ordinal(block),
                    xir::to_string(
                        block->terminator()->derived_instruction_tag()));
                block->traverse_successors(
                    false, [&](xir::BasicBlock *successor) noexcept {
                        LUISA_VERBOSE_WITH_LOCATION(
                            "[spirv-one-shot-loop] edge {} -> {}.",
                            ordinal(block), ordinal(successor));
                    });
            }
        }
    }

    auto replace_with_branch = [](
                                   xir::BasicBlock *block,
                                   xir::BasicBlock *target) noexcept {
        auto removed = block->terminator()->remove_self();
        xir::XIRBuilder builder;
        builder.set_insertion_point(block);
        auto *replacement = builder.br(target);
        for (auto *metadata : removed->metadata_list()) {
            replacement->metadata_list().push_front(
                metadata->clone());
        }
    };
    for (auto &candidate : candidates) {
        for (auto *block : candidate.region) {
            if (!block->is_terminated()) { continue; }
            auto *terminator = block->terminator();
            if (terminator->isa<xir::BreakInst>() &&
                static_cast<xir::BreakInst *>(terminator)
                        ->target_block() == candidate.merge) {
                replace_with_branch(block, candidate.merge);
                ++info.rewritten_break_count;
                continue;
            }
            if (terminator->isa<xir::ContinueInst>()) {
                auto *target =
                    static_cast<xir::ContinueInst *>(terminator)
                        ->target_block();
                if (target == candidate.continue_target ||
                    target == candidate.header) {
                    replace_with_branch(block, target);
                    ++info.rewritten_continue_count;
                }
            }
        }
        LUISA_ASSERT(candidate.owner->terminator() == candidate.loop,
                     "Overlapping one-shot loop rewrites changed an owner "
                     "before its canonicalization.");
        replace_with_branch(candidate.owner, candidate.header);
        if (candidate.simple) {
            ++info.lowered_simple_loop_count;
        } else {
            ++info.lowered_loop_count;
        }
    }

    // Removing Loop ownership exposes any prepare conditional as ordinary
    // CFG. Restructure exactly once for the whole changed module. The pass is
    // atomic and verifies only its complete input/output boundaries by
    // default; a failed proof never reaches SPIR-V emission.
    auto restructure =
        xir::restructure_cfg_pass_run_on_module(module);
    if (!restructure.succeeded()) {
        diagnostic.reject(luisa::format(
            "SPIR-V one-shot loop canonicalization could not restore "
            "structured control flow ({} raw branch(es), {} invalid "
            "construct(s), {} irreducible region(s)).",
            restructure.unstructured_branch_count,
            restructure.invalid_construct_count,
            restructure.irreducible_region_count));
    }
    return info;
}

}// namespace

SpirvOneShotLoopCanonicalizationInfo
canonicalize_spirv_codegen_one_shot_loops(xir::Module *module) noexcept {
    return canonicalize_spirv_codegen_one_shot_loops(module, {});
}

SpirvInactivePayloadCleanupInfo
clear_spirv_codegen_inactive_block_payloads(xir::Module *module) noexcept {
    LUISA_ASSERT(module != nullptr,
                 "SPIR-V inactive-payload cleanup requires a module.");
    SpirvInactivePayloadCleanupInfo info;
    for (auto *function : module->function_list()) {
        auto *definition = function->definition();
        if (definition == nullptr || definition->body_block() == nullptr) {
            continue;
        }

        // Use the same structural closure as exact dialect validation and
        // physical planning. Membership distinguishes a true orphan (outside
        // exact emission) from a disconnected raw role block (identity emitted
        // at opt0, but payload proven dead at this post-restructure boundary).
        luisa::unordered_set<xir::BasicBlock *> structural_closure;
        for (auto *block :
             lc::spirv::collect_spirv_codegen_structural_closure(definition)) {
            structural_closure.emplace(
                const_cast<xir::BasicBlock *>(block));
        }

        // Ordinary reachability follows every encoded CFG edge without folding
        // constants. A raw structured merge/role may belong to the closure yet
        // have no ordinary executable predecessor. Restructure has already
        // made every executable transfer explicit, so its identity must
        // survive but its payload is dead and must not pin reg2mem spill slots.
        luisa::unordered_set<xir::BasicBlock *> ordinary_reachable;
        luisa::vector<xir::BasicBlock *> ordinary_worklist;
        auto enqueue_ordinary = [&](xir::BasicBlock *block) noexcept {
            if (block == nullptr) { return; }
            LUISA_ASSERT(structural_closure.contains(block),
                         "SPIR-V ordinary CFG escaped the structural closure.");
            if (ordinary_reachable.emplace(block).second) {
                ordinary_worklist.emplace_back(block);
            }
        };
        enqueue_ordinary(definition->body_block());
        while (!ordinary_worklist.empty()) {
            auto *block = ordinary_worklist.back();
            ordinary_worklist.pop_back();
            LUISA_ASSERT(block->is_terminated(),
                         "SPIR-V ordinary CFG contains an unterminated block.");
            for (auto *operand_use : block->terminator()->operand_uses()) {
                if (auto *value = operand_use->value();
                    value != nullptr && value->isa<xir::BasicBlock>()) {
                    enqueue_ordinary(static_cast<xir::BasicBlock *>(value));
                }
            }
        }

        luisa::unordered_set<xir::BasicBlock *> inactive;
        for (auto *block : definition->basic_blocks()) {
            if (!ordinary_reachable.contains(block)) {
                inactive.emplace(block);
            }
        }
        if (inactive.empty()) { continue; }

        // Phi predecessor identity is stored outside the ordinary operand list.
        // Detach inactive incoming edges before destroying their instructions.
        for (auto *block : ordinary_reachable) {
            block->traverse_instructions([&](xir::Instruction *instruction) noexcept {
                if (!instruction->isa<xir::PhiInst>()) { return; }
                auto *phi = static_cast<xir::PhiInst *>(instruction);
                for (size_t i = phi->incoming_count(); i-- > 0u;) {
                    if (inactive.contains(phi->incoming(i).block)) {
                        phi->remove_incoming(i);
                        info.removed_phi_incoming_count++;
                    }
                }
            });
        }

        // Keep removed instructions alive until every inactive block has been
        // detached; such blocks may refer to values in one another. Any use in
        // the ordinary-live CFG is malformed cross-boundary SSA.
        luisa::vector<ManagedPtr<xir::Instruction>> removed;
        for (auto *block : inactive) {
            block->traverse_instructions([&](xir::Instruction *instruction) noexcept {
                for (auto *use : instruction->use_list()) {
                    auto *user = use->user();
                    if (user != nullptr && user->isa<xir::Instruction>()) {
                        auto *user_block =
                            static_cast<xir::Instruction *>(user)->parent_block();
                        LUISA_ASSERT(user_block != nullptr &&
                                         inactive.contains(user_block),
                                     "SPIR-V inactive value is used by the live structural closure.");
                    }
                }
            });
        }
        for (auto *block : inactive) {
            auto already_empty_unreachable =
                block->instructions().count_size() == 1u &&
                block->instructions().front()->isa<xir::UnreachableInst>();
            if (already_empty_unreachable) { continue; }
            while (!block->instructions().empty()) {
                removed.emplace_back(
                    block->instructions().back()->remove_self());
                info.removed_instruction_count++;
            }
            xir::XIRBuilder builder;
            builder.set_insertion_point(block);
            builder.unreachable_(
                "SPIR-V legalization cleared an inactive block payload");
            info.cleared_block_count++;
            if (structural_closure.contains(block)) {
                info.cleared_disconnected_role_block_count++;
            } else {
                info.cleared_true_orphan_block_count++;
            }
        }
    }
    return info;
}

namespace {

xir::PassPipeline
make_post_restructure_pipeline(TranslationDiagnostic diagnostic) noexcept {
    xir::PassPipeline pipeline;
    pipeline.add("canonicalize-spirv-one-shot-loops", [diagnostic](xir::Module *m, xir::PassReport &r) {
        auto i = canonicalize_spirv_codegen_one_shot_loops(m, diagnostic);
        r.set("lowered_loop", i.lowered_loop_count);
        r.set("lowered_simple_loop", i.lowered_simple_loop_count);
        r.set("rewritten_break", i.rewritten_break_count);
        r.set("rewritten_continue", i.rewritten_continue_count);
        return i.changed();
    });
    pipeline.add("clear-spirv-inactive-payloads", [diagnostic](xir::Module *m, xir::PassReport &r) {
        if (diagnostic.failed()) { return false; }
        auto i = clear_spirv_codegen_inactive_block_payloads(m);
        r.set("cleared_inactive_block", i.cleared_block_count);
        r.set("cleared_true_orphan_block",
              i.cleared_true_orphan_block_count);
        r.set("cleared_disconnected_role_block",
              i.cleared_disconnected_role_block_count);
        r.set("removed_instruction", i.removed_instruction_count);
        r.set("removed_phi_incoming", i.removed_phi_incoming_count);
        return i.cleared_block_count > 0u ||
               i.removed_phi_incoming_count > 0u;
    });
    // Wave 3b (A09): clearing an inactive payload can delete the only use of a
    // callable argument, and interprocedural SCCP can fold a forwarded argument
    // to a constant at every call site.
    pipeline.add("dead-arg-elim-post-restructure", [diagnostic](xir::Module *m,
                                                                xir::PassReport &r) {
        if (diagnostic.failed()) { return false; }
        auto i = xir::dead_arg_elim_pass_run_on_module(m, &r);
        return i.removed_arg_count > 0u;
    });
    pipeline.add("mem2reg-post-restructure", [diagnostic](xir::Module *m, xir::PassReport &r) {
        if (diagnostic.failed()) { return false; }
        auto i = xir::mem2reg_pass_run_on_module(m, &r);
        return i.changed();
    });
    pipeline.add("recover-aggregate-spills", [diagnostic](xir::Module *m, xir::PassReport &r) {
        if (diagnostic.failed()) { return false; }
        // Earlier optimizations may turn a reload and extract into a GEP and
        // a field load. SROA splits one aggregate layer per run, so a GEP
        // into a vector member can need another split before promotion.
        xir::PassReport iteration;
        auto changed = false;
        while (!xir::audit_reg2mem_spills_on_module(m).succeeded()) {
            if (!xir::sroa_pass_run_on_module(m, {.decompose_vectors = true}).changed()) { break; }
            changed = true;
            static_cast<void>(xir::mem2reg_pass_run_on_module(m, &iteration));
            r.merge_sum(iteration);
            iteration.clear();
        }
        return changed;
    });
    pipeline.add("audit-reg2mem-spills", [diagnostic](xir::Module *m, xir::PassReport &r) {
        if (diagnostic.failed()) { return false; }
        auto i = xir::audit_reg2mem_spills_on_module(m, &r);
        if (!i.succeeded()) {
            diagnostic.reject(luisa::format(
                "SPIR-V post-restructure SSA recovery left {} reg2mem spill "
                "marker(s): {} PHI alloca(s), {} cross-block alloca(s), and "
                "{} invalid placement(s) or kind(s).",
                i.remaining_spill_count(),
                i.remaining_phi_spill_count,
                i.remaining_cross_block_spill_count,
                i.remaining_invalid_spill_count));
        }
        return false;
    });
    // Wave 2a (A08): after the restructure above has re-established structured
    // control flow, the register-allocated aggregates that mem2reg left behind
    // can still contain a store that the very next store in the same block
    // overwrites. The XIR pass runs the same block-local (plus straight-line)
    // dead store elimination as the SPIR-V `dead-store-elim` pass, so a spill
    // array that is initialized and then immediately overwritten loses the dead
    // initialization before SPIR-V emission.
    pipeline.add("dead-store-elimination", [](xir::Module *m,
                                              xir::PassReport &r) {
        auto i = xir::dead_store_elimination_pass_run_on_module(m, &r);
        return i.eliminated_store_count > 0u;
    });
    return pipeline;
}

[[nodiscard]] bool optional_optimization_enabled() noexcept {
    if (auto env = luisa::get_environment_variable("LUISA_XIR_DISABLE_OPTIMIZATION")) {
        return luisa::string_view{*env} != "1";
    }
    return true;
}

// The scalarizer is an optional optimization, not a legalization step.
// Keeping vector operations intact is the default because it preserves
// vector-level CSE and produces smaller SPIR-V for representative workloads.
// An explicit environment setting has process-wide precedence over the
// per-shader option, including an explicit "0" that disables it.
[[nodiscard]] bool scalarizer_enabled(
    const ShaderOption &option) noexcept {
    if (auto env =
            luisa::get_environment_variable("LUISA_XIR_ENABLE_SCALARIZER")) {
        return luisa::string_view{*env} == "1";
    }
    return option.enable_scalarizer;
}

[[nodiscard]] bool has_autodiff_scope(const xir::Module *module) noexcept {
    auto found = false;
    for (auto f : module->function_list()) {
        if (auto def = f->definition()) {
            def->traverse_instructions([&](const xir::Instruction *inst) noexcept {
                found |= inst->derived_instruction_tag() ==
                         xir::DerivedInstructionTag::AUTODIFF_SCOPE;
            });
        }
    }
    return found;
}

void dump_xir_module(const xir::Module *module,
                     luisa::string_view filename) noexcept {
    std::ofstream f{luisa::string{filename}.c_str()};
    f << xir::xir_to_text_translate(module, true);
    auto flat_filename = luisa::format("{}.flat", filename);
    std::ofstream flat{flat_filename.c_str()};
    flat << xir::xir_to_flat_text_translate(module, true);
}

void dump_xir_stage(const xir::Module *module, uint64_t kernel_hash,
                    luisa::string_view stage) noexcept {
    if (luisa::compute::backend_print_code_enabled()) {
        auto filename = stage.empty() ?
                            luisa::format("kernel.{:016x}.xir", kernel_hash) :
                            luisa::format("kernel.{:016x}.{}.xir", kernel_hash, stage);
        dump_xir_module(module, filename);
    }
}

[[nodiscard]] bool verify_xir(
    const xir::Module *module, luisa::string_view stage, TranslationDiagnostic diagnostic,
    const xir::XIRVerificationOptions &options = {}) noexcept {
    auto verification = xir::xir_verify_module(module, options);
    if (!verification.succeeded()) {
        diagnostic.reject(luisa::format(
            "Invalid XIR at SPIR-V {}: {} ({} error(s) total).",
            stage, verification.errors.front().message,
            verification.errors.size()));
        return false;
    }
    return true;
}

[[nodiscard]] xir::PassPipeline make_structured_optimization_pipeline(
    const ShaderOption &option) noexcept {
    auto algebraic_options = xir::AlgebraicSimplifyOptions{
        .enable_fast_math = option.enable_fast_math};
    xir::PassPipeline pipeline;
    // This phase still owns structured Loop/If/Switch roles. Generic DCE is
    // intentionally deferred to the final explicitly destructured interval;
    // otherwise a constant Loop.prepare condition can be rewritten before its
    // owner is lowered.
    if (scalarizer_enabled(option)) {
        pipeline.add(
            "scalarizer",
            [](xir::Module *m,
               xir::PassReport &r) {
                auto i =
                    xir::scalarizer_pass_run_on_module(
                        m, &r);
                return i.scalarized_inst_count > 0u;
            });
    }
    pipeline.add("trace-gep", [](xir::Module *m, xir::PassReport &r) {
        auto i = xir::trace_gep_pass_run_on_module(m);
        r.set("traced_gep", i.traced_gep_count);
        r.set("removed_noop_gep", i.removed_noop_gep_count);
        return i.changed();
    });
    pipeline.add("defer-local-aggregate-load", [](xir::Module *m, xir::PassReport &r) {
        auto i = xir::defer_local_aggregate_load_pass_run_on_module(m, &r);
        return i.changed();
    });
    pipeline.add("local-store-forward", [](xir::Module *m, xir::PassReport &r) {
        auto i = xir::local_store_forward_pass_run_on_module(m, &r);
        return i.removed_load_count > 0u;
    });
    pipeline.add("local-load-elimination", [](xir::Module *m, xir::PassReport &r) {
        auto i = xir::local_load_elimination_pass_run_on_module(m, &r);
        return i.removed_load_count > 0u;
    });
    pipeline.add("algebraic-simplify", [algebraic_options](
                                           xir::Module *m,
                                           xir::PassReport &r) {
        auto i = xir::algebraic_simplify_pass_run_on_module(
            m, algebraic_options, &r);
        return i.simplified_inst_count > 0u;
    });
    pipeline.add("simplify-libcalls", [](xir::Module *m, xir::PassReport &r) {
        auto i = xir::simplify_libcalls_pass_run_on_module(m, &r);
        return i.simplified_count > 0u;
    });
    pipeline.add("select-factor", [](xir::Module *m, xir::PassReport &r) {
        auto i = xir::select_factor_pass_run_on_module(m, &r);
        return i.factored_select_count > 0u;
    });
    pipeline.add("reassociate", [](xir::Module *m, xir::PassReport &r) {
        auto i = xir::reassociate_pass_run_on_module(m, &r);
        return i.reassociated_inst_count > 0u;
    });
    pipeline.add("const-fold", [](xir::Module *m, xir::PassReport &r) {
        auto i = xir::const_fold_pass_run_on_module(m, &r);
        return i.folded_inst_count > 0u;
    });
    pipeline.add("hoist-constant-array", [](xir::Module *m, xir::PassReport &r) {
        auto i = xir::hoist_constant_array_pass_run_on_module(m, &r);
        return i.changed();
    });
    pipeline.add("cvp", [](xir::Module *m, xir::PassReport &r) {
        auto i = xir::cvp_pass_run_on_module(m, &r);
        return i.replaced_inst_count > 0u;
    });
    pipeline.add("indvar-simplify", [](xir::Module *m, xir::PassReport &r) {
        auto i = xir::indvar_simplify_pass_run_on_module(m, &r);
        return i.changed();
    });
    pipeline.add("loop-deletion", [](xir::Module *m, xir::PassReport &r) {
        auto i = xir::loop_deletion_pass_run_on_module(m, &r);
        return i.changed();
    });
    pipeline.add("div-rem-pairs", [](xir::Module *m, xir::PassReport &r) {
        auto i = xir::div_rem_pairs_pass_run_on_module(m, &r);
        return i.merged_pair_count > 0u;
    });
    pipeline.add("promote-ref-arg", [](xir::Module *m, xir::PassReport &r) {
        auto i = xir::promote_ref_arg_pass_run_on_module(m, &r);
        return i.promoted_ref_arg_count > 0u;
    });
    pipeline.add("sroa", [](xir::Module *m, xir::PassReport &r) {
        auto options = xir::SROAOptions{
            .decompose_vectors = true,
            .decompose_matrices = false,
            .aggressive = false};
        auto i = xir::sroa_pass_run_on_module(m, options, &r);
        return i.changed();
    });
    pipeline.add("gvn", [](xir::Module *m, xir::PassReport &r) {
        auto i = xir::gvn_pass_run_on_module(m, &r);
        return i.changed();
    });
    pipeline.add("dead-store-elimination", [](xir::Module *m,
                                              xir::PassReport &r) {
        auto i = xir::dead_store_elimination_pass_run_on_module(m, &r);
        return i.eliminated_store_count > 0u;
    });
    return pipeline;
}

void run_pipeline(xir::Module *module, const xir::PassPipeline &pipeline,
                  luisa::string_view name,
                  const xir::PassPipeline::Observer *observer = nullptr) noexcept {
    auto stats = pipeline.run(module, observer);
    LUISA_VERBOSE("{} done in {} ms.", name, stats.total_ms);
    stats.log(name);
}

// PassPipeline's callback result reports mutation, not success. Only the
// recoverable path needs to stop between dependent groups. In particular,
// a failed in-place CFG transformation must never reach the next pass.
struct Legalization {
    xir::Module *module;
    luisa::string_view name;
    TranslationDiagnostic diagnostic;
    const xir::PassPipeline::Observer *observer{nullptr};

    [[nodiscard]] bool checkpoint(xir::PassPipeline &passes) const noexcept {
        if (!diagnostic.message) { return true; }
        run_pipeline(module, passes, name, observer);
        passes = {};
        return !diagnostic.failed();
    }
    [[nodiscard]] bool finish(const xir::PassPipeline &passes) const noexcept {
        run_pipeline(module, passes, name, observer);
        return !diagnostic.failed();
    }
};

void add_lower_ray_query_to_loop(xir::PassPipeline &pipeline, TranslationDiagnostic diagnostic) noexcept {
    pipeline.add("reconstruct-ray-query-loop", [diagnostic](xir::Module *m, xir::PassReport &r) {
        auto i = xir::reconstruct_ray_query_loop_pass_run_on_module(m, &r);
        if (!i.succeeded()) {
            diagnostic.reject(luisa::format(
                "SPIR-V XIR legalization rejected {} malformed explicit "
                "ray-query loop(s).",
                i.error_count));
        }
        return i.changed();
    });
    pipeline.add("lower-ray-query-to-loop", [diagnostic](xir::Module *m, xir::PassReport &r) {
        if (diagnostic.failed()) { return false; }
        auto i = xir::lower_ray_query_to_loop_pass_run_on_module(m, &r);
        if (!i.succeeded()) {
            diagnostic.reject(luisa::format(
                "SPIR-V XIR legalization rejected {} ray-query loop(s).",
                i.error_count));
        }
        return i.lowered_ray_query_loop_count > 0u;
    });
}

void add_destructure_cfg(xir::PassPipeline &pipeline, TranslationDiagnostic diagnostic) noexcept {
    pipeline.add("destructure-cfg", [diagnostic](xir::Module *m, xir::PassReport &r) {
        auto i = xir::destructure_cfg_pass_run_on_module(m, &r);
        if (!i.succeeded()) {
            diagnostic.reject(luisa::format(
                "SPIR-V XIR destructuring failed (errors={}, leaked_blocks={}).",
                i.error_count, i.leaked_block_count));
        }
        return i.changed();
    });
}

void add_promote_readonly_ref_args(xir::PassPipeline &pipeline) noexcept {
    pipeline.add("promote-readonly-ref-args",
                 [](xir::Module *m, xir::PassReport &r) {
                     auto i = xir::promote_ref_arg_pass_run_on_module(m, &r);
                     return i.promoted_ref_arg_count > 0u;
                 });
}

  void add_inline_spirv_pointer_args(xir::PassPipeline &pipeline,
                                     TranslationDiagnostic diagnostic) noexcept {
      pipeline.add("inline-spirv-pointer-args",
                   [diagnostic](xir::Module *m, xir::PassReport &r) {
                       // The call site of a multi-block early-exit pointer
                       // callee is a reconvergence point: inlining it into a
                       // caller containing subgroup collectives, barriers or
                       // quad derivatives would break invocation convergence.
                       // This holds for compute and raster stages alike, so the
                       // pointer legalization retry always preserves
                       // convergence (and fails closed with a diagnostic when
                       // it cannot inline).
                       auto i = lc::spirv::legalize_spirv_pointer_arguments(m, true);
                     r.set("planned_pointer_call",
                           i.planned_pointer_call_count);
                     r.set("specialized_binding", i.specialized_binding_count);
                     r.set("blocking_function",
                           i.blocking_function_count);
                     r.set("destructured_blocking_function",
                           i.destructured_blocking_function_count);
                     r.set("destructured_blocking_switch",
                           i.destructured_switch_count);
                     r.set("pruned_unreachable_callable",
                           i.pruned_unreachable_callable_count);
                     r.set("inlined_call",
                           i.inline_info.inlined_call_count);
                     r.set(
                         "consumed_call_site_diagnostic_metadata",
                         i.inline_info
                             .consumed_call_site_diagnostic_metadata_count);
                     r.set("skipped_structured_call",
                           i.inline_info.skipped_structured_call_count);
                     r.set("skipped_convergence_call",
                           i.inline_info.skipped_convergence_call_count);
                     r.set("skipped_constrained_call",
                           i.inline_info.skipped_constrained_call_count);
                     r.set("skipped_noinline_call",
                           i.inline_info.skipped_noinline_call_count);
                     r.set("skipped_metadata_call",
                           i.inline_info.skipped_metadata_call_count);
                     r.set("skipped_declaration_call",
                           i.inline_info.skipped_declaration_call_count);
                     r.set("rejected_malformed_call",
                           i.inline_info.rejected_malformed_call_count);
                     r.set("skipped_recursive_callable",
                           i.inline_info
                               .skipped_recursive_callable_count);
                     r.set("remaining_pointer_call",
                           i.remaining_pointer_call_count);
                     r.set("argument_usage_analysis",
                           i.argument_usage_analysis_count);
                     r.set("indexed_call_site",
                           i.indexed_call_site_count);
                     r.set("argument_usage_structural_closure",
                           i.argument_usage_structural_closure_count);
                     r.set("argument_usage_instruction_scan",
                           i.argument_usage_instruction_scan_count);
                     r.set("argument_usage_call_dependency",
                           i.argument_usage_call_dependency_count);
                     r.set("argument_usage_worklist_pop",
                           i.argument_usage_worklist_pop_count);
                     r.set("argument_usage_dependency_visit",
                           i.argument_usage_dependency_visit_count);
                     r.set("inline_summary_function",
                           i.inline_info.call_site_summary_function_count);
                     r.set(
                         "inline_summary_instruction_scan",
                         i.inline_info
                             .call_site_summary_instruction_scan_count);
                     r.set("inline_cached_apply",
                           i.inline_info.call_site_cached_apply_count);
                     r.set(
                         "inline_revalidated_apply",
                         i.inline_info
                             .call_site_revalidated_apply_count);
                     r.set(
                         "inline_clone_layout_function",
                         i.inline_info
                             .call_site_clone_layout_function_count);
                     r.set(
                         "inline_clone_layout_value",
                         i.inline_info
                             .call_site_clone_layout_value_count);
                     r.set(
                         "inline_dense_resolver_apply",
                         i.inline_info
                             .call_site_dense_resolver_apply_count);
                     r.set(
                         "inline_dense_resolver_fallback",
                         i.inline_info
                             .call_site_dense_resolver_fallback_count);
                     r.set(
                         "ordinary_inline_summary_function",
                         i.inline_info
                             .inline_pass_summary_function_count);
                     r.set(
                         "ordinary_inline_summary_instruction_scan",
                         i.inline_info
                             .inline_pass_summary_instruction_scan_count);
                     r.set(
                         "ordinary_inline_clone_layout_function",
                         i.inline_info
                             .inline_pass_clone_layout_function_count);
                     r.set(
                         "ordinary_inline_clone_layout_value",
                         i.inline_info
                             .inline_pass_clone_layout_value_count);
                     r.set(
                         "ordinary_inline_dense_resolver_apply",
                         i.inline_info
                             .inline_pass_dense_resolver_apply_count);
                     r.set(
                         "ordinary_inline_dense_resolver_fallback",
                         i.inline_info
                             .inline_pass_dense_resolver_fallback_count);
                     r.set(
                         "ordinary_inline_caller_barrier_function",
                         i.inline_info
                             .inline_pass_caller_barrier_function_count);
                     r.set(
                         "ordinary_inline_caller_barrier_instruction_scan",
                         i.inline_info
                             .inline_pass_caller_barrier_instruction_scan_count);
                     r.set(
                         "ordinary_inline_caller_barrier_cache_hit",
                         i.inline_info
                             .inline_pass_caller_barrier_cache_hit_count);
                     r.set(
                         "inline_recursion_function",
                         i.inline_info
                             .recursion_analysis_function_count);
                     r.set(
                         "inline_recursion_call_use_visit",
                         i.inline_info
                             .recursion_analysis_call_use_visit_count);
                     r.set("inline_recursion_edge",
                           i.inline_info
                               .recursion_analysis_edge_count);
                     r.set(
                         "inline_recursion_vertex_visit",
                         i.inline_info
                             .recursion_analysis_vertex_visit_count);
                     r.set(
                         "inline_recursion_edge_visit",
                         i.inline_info
                             .recursion_analysis_edge_visit_count);
                     if (!i.succeeded()) {
                         diagnostic.reject(luisa::format(
                             "SPIR-V reference-argument legalization failed: {}",
                             i.diagnostic));
                     }
                     return i.inline_info.changed() ||
                            i.destructured_switch_count > 0u;
                 });
}

void add_reg2mem(xir::PassPipeline &pipeline, luisa::string name) noexcept {
    pipeline.add(std::move(name), [](xir::Module *m, xir::PassReport &r) {
        auto i = xir::reg2mem_pass_run_on_module(m, &r);
        return i.changed();
    });
}

void add_restructure_cfg(xir::PassPipeline &pipeline, TranslationDiagnostic diagnostic) noexcept {
    pipeline.add("restructure-cfg", [diagnostic](xir::Module *m, xir::PassReport &r) {
        // AST-to-XIR produces a fresh, exclusively owned legalization module.
        // A failed pass terminates code generation below, so the module is
        // discarded and does not need transactional shadow/replay. Successful
        // inputs still receive the same complete pre/post boundary checks.
        auto i = xir::restructure_cfg_pass_run_on_module(
            m, &r,
            {.mutation_mode =
                 xir::RestructureCFGMutationMode::
                     IN_PLACE_DISCARDABLE});
        if (!i.succeeded()) {
            diagnostic.reject(luisa::format(
                "SPIR-V XIR restructuring failed (irreducible={}, "
                "unstructured={}, invalid={}, iteration_limit={}).",
                i.irreducible_region_count, i.unstructured_branch_count,
                i.invalid_construct_count, i.iteration_limit_count));
        }
        return i.changed();
    });
}

void add_fix_self_referential(xir::PassPipeline &pipeline, TranslationDiagnostic diagnostic) noexcept {
    pipeline.add("fix-self-referential", [diagnostic](xir::Module *m, xir::PassReport &r) {
        auto i = xir::fix_self_referential_pass_run_on_module(m, &r);
        if (!i.succeeded()) {
            diagnostic.reject(luisa::format(
                "SPIR-V XIR legalization left {} unresolved self-reference(s).",
                i.unresolved_count));
        }
        return i.fixed_count > 0u;
    });
}

[[nodiscard]] bool run_pre_autodiff_legalization(
    Legalization context, bool optimize, const ShaderOption &option) noexcept {
    auto optimization_options = xir::OptimizationPipelineOptions{
        .enable_fast_math = option.enable_fast_math};
    xir::PassPipeline pipeline;
    add_lower_ray_query_to_loop(pipeline, context.diagnostic);
    if (!context.checkpoint(pipeline)) { return false; }
    add_destructure_cfg(pipeline, context.diagnostic);
    if (!context.checkpoint(pipeline)) { return false; }

    // Autodiff requires a whole-program body. Multi-block callables are only
    // safe to inline after structured control flow has been destructured.
    pipeline.add("inline-all", [](xir::Module *m, xir::PassReport &r) {
        auto i = xir::inline_all_pass_run_on_module(
            m, {.allow_autodiff_scope_in_caller = true}, &r);
        return i.changed();
    });
    if (optimize) {
        pipeline.add_sequence(
            "post-inline-cleanup",
            xir::create_post_inline_cleanup_pipeline(optimization_options));
        pipeline.add("dead-arg-elim", [](xir::Module *m, xir::PassReport &r) {
            auto i = xir::dead_arg_elim_pass_run_on_module(m, &r);
            return i.removed_arg_count > 0u;
        });
        pipeline.add("simplify-cfg", [](xir::Module *m, xir::PassReport &r) {
            auto i = xir::simplify_cfg_pass_run_on_module(m, &r);
            return i.changed();
        });
    }
    add_reg2mem(pipeline, "reg2mem-pre-restructure");
    add_restructure_cfg(pipeline, context.diagnostic);
    if (!context.checkpoint(pipeline)) { return false; }
    // Autodiff consumes Phi-free structured XIR, so this boundary deliberately
    // stays in typed spill-memory form instead of immediately running mem2reg.
    // The markers must survive autodiff and SROA until final legalization.
    add_reg2mem(pipeline, "reg2mem-post-restructure");
    add_fix_self_referential(pipeline, context.diagnostic);
    return context.finish(pipeline);
}

[[nodiscard]] xir::PassPipeline make_autodiff_lowering_pipeline() noexcept {
    xir::PassPipeline pipeline;
    pipeline.add("autodiff", [](xir::Module *m, xir::PassReport &r) {
        auto i = xir::autodiff_pass_run_on_module(m);
        r.set("transformed_scope_count", i.transformed_scope_count);
        r.set("removed_instruction_count", i.removed_instruction_count);
        return i.changed();
    });
    pipeline.add("scalarizer", [](xir::Module *m, xir::PassReport &r) {
        auto i = xir::scalarizer_pass_run_on_module(m, &r);
        return i.scalarized_inst_count > 0u;
    });
    pipeline.add("sroa", [](xir::Module *m, xir::PassReport &r) {
        auto options = xir::SROAOptions{.decompose_vectors = true};
        auto i = xir::sroa_pass_run_on_module(m, options, &r);
        return i.changed();
    });
    // Pre-autodiff legalization reconstructed structured roles. Do not run
    // generic DCE or mem2reg on them here. Autodiff output deliberately stays
    // Phi-free through the upcoming final destructure/restructure interval;
    // immediate mem2reg would only synthesize Phis that final reg2mem must
    // lower again. SROA preserves typed spill provenance, and this reg2mem
    // tags any new Phi spills for the final legalization boundary to recover
    // and audit.
    add_reg2mem(pipeline, "reg2mem");
    return pipeline;
}

[[nodiscard]] bool run_spirv_legalization(
    Legalization context, bool optimize, const ShaderOption &option,
    bool raster, bool protect_quad_operations, const xir::Function *discard_helper,
    const lc::spirv::SpirvTargetFeatures *target_features) noexcept {
      auto optimization_options = xir::OptimizationPipelineOptions{
          .enable_fast_math = option.enable_fast_math,
          .preserve_convergence = true};
      // SPIR-V can lower runtime-dependent AssumeInst hints to OpAssumeTrueKHR
      // when VK_KHR_shader_expect_assume is enabled; keep them for handoff.
      optimization_options.retain_assume_inst =
          target_features != nullptr &&
          target_features->shader_expect_assume;
    if (!raster && target_features != nullptr &&
        target_features->subgroup_basic &&
        target_features->subgroup_arithmetic &&
        target_features->subgroup_ballot) {
        optimization_options.enable_wave_atomic_optimizer = true;
        optimization_options.wave_atomic_options.allow_float_atomic_add =
            option.enable_fast_math;
        optimization_options.wave_atomic_options.allow_int64_atomics =
            target_features->subgroup_extended_types;
    }
    if (protect_quad_operations) {
        optimization_options.enable_speculative_execution = false;
        optimization_options.enable_if_conversion = false;
        optimization_options.enable_jump_threading = false;
        optimization_options.enable_loop_unswitch = false;
        optimization_options.enable_loop_sink = false;
        optimization_options.enable_loop_predication = false;
        optimization_options.enable_gvn_hoist = false;
    }
    xir::PassPipeline pipeline;

    // Everything outside the `optimize` blocks is part of the SPIR-V input
    // language contract and therefore cannot be disabled for debugging.
    add_lower_ray_query_to_loop(pipeline, context.diagnostic);
    if (!context.checkpoint(pipeline)) { return false; }
    add_promote_readonly_ref_args(pipeline);
    if (optimize && !protect_quad_operations) {
        pipeline.add("licm", [](xir::Module *m, xir::PassReport &r) {
            auto i = xir::licm_pass_run_on_module(m, &r);
            return i.hoisted_count > 0u;
        });
    }
    pipeline.add(
        "eliminate-pointer-callable-early-returns",
        [](xir::Module *m, xir::PassReport &r) {
            auto removed_return_count = size_t{0u};
            for (auto *f : m->function_list()) {
                if (f->derived_function_tag() !=
                    xir::DerivedFunctionTag::CALLABLE) {
                    continue;
                }
                auto *callable = static_cast<xir::CallableFunction *>(f);
                auto *definition = callable->definition();
                if (definition == nullptr ||
                    definition->body_block() == nullptr) {
                    continue;
                }
                auto has_pointer_parameter = false;
                for (auto *argument : callable->arguments()) {
                    if (argument == nullptr) { continue; }
                    auto *argument_type = argument->type();
                    if (argument->is_resource() || argument->is_reference() ||
                        (argument_type != nullptr &&
                         argument_type->is_custom() &&
                         argument_type->description() ==
                             luisa::string_view{
                                 "LC_IndirectDispatchBuffer"})) {
                        has_pointer_parameter = true;
                        break;
                    }
                }
                if (!has_pointer_parameter) { continue; }
                auto i = xir::early_return_elimination_pass_run_on_function(
                    callable);
                removed_return_count += i.removed_return_count;
            }
            r.set("removed_return", removed_return_count);
            return removed_return_count > 0u;
        });
    add_destructure_cfg(pipeline, context.diagnostic);
    if (!context.checkpoint(pipeline)) { return false; }
    if (raster) {
        // A user discard terminates the invocation, even across a call.
        // Clone those call sites after destructuring, propagating the effect
        // up the call graph. Only the generated reconvergence helper returns.
        pipeline.add("inline-raster-discard", [discard_helper, diagnostic = context.diagnostic](xir::Module *module, xir::PassReport &) {
            auto changed = false;
            for (;;) {
                luisa::vector<xir::CallInst *> sites;
                for (auto f : module->function_list()) {
                    if (f == discard_helper || !f->isa<xir::CallableFunction>() || !f->definition()) { continue; }
                    bool discards = false;
                    f->definition()->traverse_instructions([&](xir::Instruction *inst) noexcept {
                        discards |= inst->derived_instruction_tag() == xir::DerivedInstructionTag::RASTER_DISCARD;
                    });
                    if (!discards) { continue; }
                    for (auto use : f->use_list()) {
                        if (auto user = use->user(); user && user->isa<xir::CallInst>()) { sites.emplace_back(static_cast<xir::CallInst *>(user)); }
                    }
                }
                if (sites.empty()) { break; }
                luisa::unordered_set<xir::Function *> blockers;
                for (auto site : sites) {
                    for (auto f : {site->parent_function(), site->callee()}) {
                        f->definition()->traverse_instructions([&](xir::Instruction *inst) noexcept {
                            if (inst->isa<xir::SwitchInst>()) { blockers.emplace(f); }
                        });
                    }
                }
                for (auto f : blockers) {
                    if (!xir::destructure_cfg_pass_preflight_function(f).succeeded()) {
                        diagnostic.reject("Invalid switch before raster discard inlining.");
                        return changed;
                    }
                }
                for (auto f : blockers) {
                    if (!xir::destructure_cfg_pass_run_on_function(f).succeeded()) {
                        diagnostic.reject("Cannot destructure switch before raster discard inlining.");
                        return changed;
                    }
                }
                auto info = xir::inline_call_sites_pass_run_on_module(module, luisa::span{sites}, {.consume_call_site_diagnostic_metadata = true, .override_noinline = true});
                if (!info.inlined_call_count) {
                    diagnostic.reject("Cannot inline a raster callable containing discard.");
                    break;
                }
                changed = true;
            }
            return changed;
        });
        if (!context.checkpoint(pipeline)) { return false; }
    }
          add_inline_spirv_pointer_args(pipeline, context.diagnostic);
    if (!context.checkpoint(pipeline)) { return false; }

    if (optimize) {
        pipeline.add("inline", [](xir::Module *m, xir::PassReport &r) {
            auto options = xir::InlineOptions{};
            options.preserve_invocation_convergence = true;
            auto i = xir::inline_pass_run_on_module(m, options, &r);
            return i.changed();
        });
        pipeline.add_sequence(
            "post-inline-cleanup",
            xir::create_post_inline_cleanup_pipeline(optimization_options));
        pipeline.add("dead-arg-elim", [](xir::Module *m, xir::PassReport &r) {
            auto i = xir::dead_arg_elim_pass_run_on_module(m, &r);
            return i.removed_arg_count > 0u;
        });
        pipeline.add("mem2reg", [](xir::Module *m, xir::PassReport &r) {
            auto i = xir::mem2reg_pass_run_on_module(m, &r);
            return i.changed();
        });
        pipeline.add("hoist-constant-array", [](xir::Module *m, xir::PassReport &r) {
            auto i = xir::hoist_constant_array_pass_run_on_module(m, &r);
            return i.changed();
        });
        pipeline.add_sequence(
            "ssa-optimization",
            xir::create_ssa_optimization_pipeline(optimization_options));
        pipeline.add("unused-callable-removal", [](xir::Module *m,
                                                   xir::PassReport &r) {
            auto i = xir::unused_callable_removal_pass_run_on_module(m, &r);
            return i.removed_callable_count > 0u;
        });
        pipeline.add("simplify-cfg", [](xir::Module *m, xir::PassReport &r) {
            auto i = xir::simplify_cfg_pass_run_on_module(m, &r);
            return i.changed();
        });
    }

    // restructure_cfg currently accepts phi-free CFG. This reg2mem is a
    // temporary boundary adapter, not the codegen representation.
    add_reg2mem(pipeline, "reg2mem-pre-restructure");
    add_restructure_cfg(pipeline, context.diagnostic);
    if (!context.checkpoint(pipeline)) { return false; }

    pipeline.add_sequence(
        "post-restructure-boundary",
        make_post_restructure_pipeline(context.diagnostic));
    if (!context.checkpoint(pipeline)) { return false; }

    add_fix_self_referential(pipeline, context.diagnostic);
    return context.finish(pipeline);
}

}// namespace

xir::PassPipeline create_spirv_codegen_post_restructure_pipeline() noexcept {
    return make_post_restructure_pipeline({});
}

[[nodiscard]] auto luisa_spirv_backend_translate_ast_to_xir(
    Function kernel, const ShaderOption &option,
    bool validate_handoff,
    lc::cost::KernelStatsReport *stats_out,
    lc::cost::TargetArchProfile profile,
    const lc::spirv::SpirvTargetFeatures *target_features,
    luisa::optional<xir::RasterStage> stage,
    luisa::string *error) noexcept
    -> luisa::unique_ptr<xir::Module> {
    if (error) { error->clear(); }
    TranslationDiagnostic diagnostic{error};
    Clock translate_clock;
    auto xir_module = xir::ast_to_xir_translate(kernel, {.raster_stage = stage});
    if (!xir_module) {
        diagnostic.reject("SPIR-V AST translation produced no XIR module.");
        return nullptr;
    }
    xir_module->set_name(luisa::format("kernel_{:016x}", kernel.hash()));
    if (!option.name.empty()) { xir_module->set_location(option.name); }
    if (!verify_xir(xir_module.get(), "AST translation", diagnostic)) { return nullptr; }
    dump_xir_stage(xir_module.get(), kernel.hash(), {});
    // StageInfo is computed after legalization. During legalization protect
    // every fragment module containing derivatives, including in callables.
    auto quads = stage == xir::RasterStage::FRAGMENT ? lc::raster::prepare_fragment_quads(*xir_module) : lc::raster::FragmentQuads{};
    if (quads.invalid_discard) {
        diagnostic.reject("Fragment discard has no continuation in a non-void callable requiring quad operations.");
        return nullptr;
    }
    if (stage) {
        for (auto f : xir_module->function_list()) {
            if (f->isa<xir::RasterStageFunction>()) { lc::xir_codegen::promote_read_only_arguments(*f->definition()); }
        }
        if (!verify_xir(xir_module.get(), "raster argument projection", diagnostic)) { return nullptr; }
    }
    LUISA_VERBOSE("XIR translation done in {} ms.", translate_clock.toc());

    const auto cost_profile = profile;
    const bool collect_stats = stats_out != nullptr;
    xir::PassPipeline::Observer pass_observer;
    const xir::PassPipeline::Observer *observer = nullptr;
    if (collect_stats) {
        stats_out->profile = cost_profile;
        stats_out->enable_fast_math = option.enable_fast_math;
        stats_out->enable_debug_info = option.enable_debug_info;
        stats_out->stages.emplace_back(lc::cost::make_xir_stage_report(
            "xir_initial", xir_module.get(), cost_profile,
            option.enable_fast_math));
        pass_observer = lc::cost::make_xir_pass_observer(
            stats_out->pass_trace, cost_profile, option.enable_fast_math);
        observer = &pass_observer;
    }

    auto optimize = optional_optimization_enabled();
    if (optimize) {
        auto pipeline = make_structured_optimization_pipeline(option);
        run_pipeline(xir_module.get(), pipeline,
                     "SPIR-V structured optimization", observer);
        if (!verify_xir(xir_module.get(), "structured optimization", diagnostic)) { return nullptr; }
        dump_xir_stage(xir_module.get(), kernel.hash(), "structured_opt");
    }

    if (has_autodiff_scope(xir_module.get())) {
        Legalization pre_autodiff{xir_module.get(), "SPIR-V pre-autodiff legalization", diagnostic, observer};
        if (!run_pre_autodiff_legalization(pre_autodiff, optimize, option) ||
            !verify_xir(xir_module.get(), "pre-autodiff legalization", diagnostic,
                        {.require_unique_merge_blocks = true,
                         .require_canonical_break_continue_targets = true})) {
            return nullptr;
        }
        dump_xir_stage(xir_module.get(), kernel.hash(), "pre_ad");

        auto autodiff = make_autodiff_lowering_pipeline();
        run_pipeline(xir_module.get(), autodiff,
                     "SPIR-V autodiff lowering", observer);
        if (!verify_xir(xir_module.get(), "autodiff lowering", diagnostic)) { return nullptr; }
        dump_xir_stage(xir_module.get(), kernel.hash(), "ad");
    }

    Legalization legalization{xir_module.get(), "SPIR-V XIR legalization", diagnostic, observer};
    if (!run_spirv_legalization(legalization, optimize, option, stage.has_value(), quads.protect, quads.discard, target_features)) {
        return nullptr;
    }
    // Preserve the exact handoff IR when source dumping is enabled, including
    // invalid modules. This makes a fail-closed dialect diagnostic actionable
    // without changing the validation or emission boundary.
    dump_xir_stage(xir_module.get(), kernel.hash(), "norm");
    if (validate_handoff) {
        lc::raster::StageInfo info{};
        if (stage) {
            info.stage = *stage == xir::RasterStage::VERTEX ? lc::raster::Stage::vertex : lc::raster::Stage::fragment;
            for (auto f : xir_module->function_list()) {
                if (!f->isa<xir::RasterStageFunction>()) { continue; }
                auto entry = static_cast<const xir::RasterStageFunction *>(f);
                if (info.entry || entry->stage() != *stage) {
                    diagnostic.reject("Invalid SPIR-V raster stage identity.");
                    return nullptr;
                }
                info.entry = entry;
            }
            if (!info.entry) { diagnostic.reject("Missing SPIR-V raster entry."); return nullptr; }
        }
        auto dialect = lc::spirv::validate_spirv_xir_codegen_dialect(
            xir_module.get(),
            {.release_assertions_are_no_op = !option.enable_debug_info,
             .raster_stage = stage ? &info : nullptr});
        if (!dialect.succeeded()) {
            for (auto &&diagnostic : dialect.diagnostics) {
                auto function_index = size_t{0u};
                auto block_index = size_t{0u};
                auto found_function = false;
                auto found_block = false;
                for (auto *function : xir_module->function_list()) {
                    if (function == diagnostic.function) {
                        found_function = true;
                        if (auto *definition = function->definition()) {
                            for (auto *block : definition->basic_blocks()) {
                                if (block == diagnostic.block) {
                                    found_block = true;
                                    break;
                                }
                                ++block_index;
                            }
                        }
                        break;
                    }
                    ++function_index;
                }
                LUISA_WARNING_WITH_LOCATION(
                    "[native-spirv-dialect] function={}@{}, block={}@{}: {}",
                    found_function ? luisa::format("{}", function_index) :
                                     luisa::string{"<module>"},
                    static_cast<const void *>(diagnostic.function),
                    found_block ? luisa::format("{}", block_index) :
                                  luisa::string{"<none>"},
                    static_cast<const void *>(diagnostic.block),
                    diagnostic.message);
            }
            diagnostic.reject(luisa::format(
                "Invalid XIR at SPIR-V codegen handoff: {} "
                "({} diagnostic(s) total).",
                dialect.diagnostics.front().message,
                dialect.diagnostics.size()));
            return nullptr;
        }
    }
    if (collect_stats) {
        stats_out->stages.emplace_back(lc::cost::make_xir_stage_report(
            "xir_post_opt", xir_module.get(), cost_profile,
            option.enable_fast_math));
    }
    return xir_module;
}

}// namespace luisa::compute::spirv
