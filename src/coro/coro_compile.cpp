#include <algorithm>

#include "coro_compile_cache.h"

#include <luisa/core/clock.h>
#include <luisa/core/logging.h>

#include <luisa/ast/function.h>
#include <luisa/ast/function_builder.h>
#include <luisa/ast/type.h>
#include <luisa/core/stl/unordered_map.h>
#include <luisa/core/stl/vector.h>
#include <luisa/dsl/coro_func.h>
#include <luisa/dsl/coro_frame.h>
#include <luisa/xir/argument.h>
#include <luisa/xir/function.h>
#include <luisa/xir/instructions/alloca.h>
#include <luisa/xir/passes/algebraic_simplify.h>
#include <luisa/xir/passes/const_fold.h>
#include <luisa/xir/instructions/coro.h>
#include <luisa/xir/module.h>
#include <luisa/xir/passes/coro_alloca_scope.h>
#include <luisa/xir/passes/coro_cfg_distill.h>
#include <luisa/xir/passes/coro_call.h>
#include <luisa/xir/passes/coro_materialize.h>
#include <luisa/xir/passes/coro_rematerialize.h>
#include <luisa/xir/passes/coro_reg2mem.h>
#include <luisa/xir/passes/coro_split.h>
#include <luisa/xir/passes/dce.h>
#include <luisa/xir/passes/defer_local_aggregate_load.h>
#include <luisa/xir/passes/destructure_cfg.h>
#include <luisa/xir/passes/gvn.h>
#include <luisa/xir/passes/local_load_elimination.h>
#include <luisa/xir/passes/local_store_forward.h>
#include <luisa/xir/passes/lower_irreducible_cfg.h>
#include <luisa/xir/passes/lower_ray_query_to_pipeline.h>
#include <luisa/xir/passes/reconstruct_ray_query_loop.h>
#include <luisa/xir/passes/pass_pipeline.h>
#include <luisa/xir/passes/promote_ref_arg.h>
#include <luisa/xir/passes/reg2mem.h>
#include <luisa/xir/passes/restructure_cfg.h>
#include <luisa/xir/passes/sccp.h>
#include <luisa/xir/passes/simplify_cfg.h>
#include <luisa/xir/passes/sroa.h>
#include <luisa/xir/passes/trace_gep.h>
#include <luisa/xir/translators/ast2xir.h>
#include <luisa/xir/translators/coro_xir2ast.h>
#include <luisa/xir/verifier.h>

#include <cstdlib>

namespace luisa::compute::detail {

namespace {

struct OrdinaryCallableSnapshot {
    xir::Function *function;
    xir::BasicBlock *body_block;
    luisa::vector<const xir::BasicBlock *> blocks;
    luisa::vector<const xir::Instruction *> instructions;
};

[[nodiscard]] bool environment_flag_enabled(const char *name) noexcept {
    if (auto value = std::getenv(name)) {
        return luisa::string_view{value} == "1";
    }
    return false;
}

[[nodiscard]] bool verify_coro_pass_domain_enabled() noexcept {
    return environment_flag_enabled("LUISA_CORO_VERIFY_PASS_DOMAIN");
}

[[nodiscard]] bool verify_intermediate_xir_enabled() noexcept {
    return environment_flag_enabled("LUISA_XIR_VERIFY_INTERMEDIATE");
}

class CoroutineCompilePhaseProfiler {

private:
    bool _enabled;
    luisa::Clock _total_clock;
    luisa::Clock _phase_clock;

public:
    CoroutineCompilePhaseProfiler() noexcept
        : _enabled{environment_flag_enabled(
              "LUISA_CORO_PROFILE_COMPILATION")} {}

    void checkpoint(luisa::string_view phase) noexcept {
        if (_enabled) {
            LUISA_INFO("Coroutine compilation phase '{}': {:.3f} ms",
                       phase, _phase_clock.toc());
            _phase_clock.tic();
        }
    }

    void checkpoint_split(luisa::string_view first_phase,
                          double first_milliseconds,
                          luisa::string_view second_phase) noexcept {
        if (_enabled) {
            auto total_milliseconds = _phase_clock.toc();
            auto bounded_first = std::clamp(
                first_milliseconds, 0.0, total_milliseconds);
            LUISA_INFO("Coroutine compilation phase '{}': {:.3f} ms",
                       first_phase, bounded_first);
            LUISA_INFO("Coroutine compilation phase '{}': {:.3f} ms",
                       second_phase,
                       total_milliseconds - bounded_first);
            _phase_clock.tic();
        }
    }

    void finish() noexcept {
        if (_enabled) {
            LUISA_INFO("Coroutine compilation total: {:.3f} ms",
                       _total_clock.toc());
        }
    }
};

struct CoroutineArgumentProjectionInfo {
    size_t continuation_count{0u};
    size_t source_argument_count{0u};
    size_t retained_argument_count{0u};
    size_t removed_argument_count{0u};
};

// Let A be the ordered source-coroutine argument domain and U_c(a) mean that
// continuation c contains an XIR use of a. A split continuation denotes a
// function of [frame, A], but its body is observationally independent of every
// unannotated a for which !U_c(a). Projecting its signature to
// [frame, {a in A | U_c(a)}] therefore preserves the function denotation.
//
// The frame is a scheduler ABI argument and is never projected. Annotated
// arguments are retained because metadata may impose an ABI contract not
// represented by an ordinary XIR use. Continuations have no XIR call sites at
// this boundary; the DSL wrapper is constructed later from the returned
// source-index projection, so there is no call graph to rewrite here.
[[nodiscard]] CoroutineArgumentProjectionInfo
project_coroutine_continuation_arguments(
    xir::CoroSplitInfo &split,
    size_t source_argument_count) noexcept {
    struct ProjectionPlan {
        xir::CoroSplitInfo::Subroutine *subroutine;
        luisa::vector<xir::Argument *> removed_arguments;
        luisa::vector<size_t> retained_source_indices;
    };
    luisa::vector<ProjectionPlan> plans;
    plans.reserve(split.subroutines.size());

    // Validate the complete domain before mutating any signature. This makes
    // malformed split metadata an atomic compiler failure rather than a
    // partially projected module.
    for (auto &subroutine : split.subroutines) {
        auto *callable = subroutine.callable;
        LUISA_ASSERT(
            callable != nullptr && callable->definition() != nullptr,
            "Coroutine argument projection requires defined continuations.");
        LUISA_ASSERT(
            callable->use_list().empty(),
            "Coroutine argument projection requires continuation {} to have "
            "no XIR call site (observed {} use(s)).",
            subroutine.scope_index,
            callable->use_list().count_size());
        luisa::vector<xir::Argument *> arguments;
        arguments.reserve(callable->arguments().count_size());
        for (auto *argument : callable->arguments()) {
            arguments.emplace_back(argument);
        }
        LUISA_ASSERT(
            !arguments.empty() &&
                arguments.front() == subroutine.frame_argument,
            "Coroutine continuation {} lost its leading frame argument.",
            subroutine.scope_index);
        LUISA_ASSERT(
            arguments.size() ==
                1u + subroutine.source_argument_indices.size(),
            "Coroutine continuation {} has {} source argument(s) but {} "
            "projected signature argument(s).",
            subroutine.scope_index,
            subroutine.source_argument_indices.size(),
            arguments.size() - 1u);

        ProjectionPlan plan{.subroutine = &subroutine};
        plan.removed_arguments.reserve(
            subroutine.source_argument_indices.size());
        plan.retained_source_indices.reserve(
            subroutine.source_argument_indices.size());
        size_t previous_source_index = 0u;
        bool first_source_index = true;
        for (size_t projected_index = 0u;
             projected_index <
             subroutine.source_argument_indices.size();
             ++projected_index) {
            auto source_index =
                subroutine.source_argument_indices[projected_index];
            LUISA_ASSERT(
                source_index < source_argument_count &&
                    (first_source_index ||
                     source_index > previous_source_index),
                "Coroutine continuation {} has an invalid source argument "
                "projection at position {} (source index {}, source count {}).",
                subroutine.scope_index, projected_index, source_index,
                source_argument_count);
            first_source_index = false;
            previous_source_index = source_index;
            auto *argument = arguments[projected_index + 1u];
            if (argument->use_list().empty() &&
                argument->metadata_list().empty()) {
                plan.removed_arguments.emplace_back(argument);
            } else {
                plan.retained_source_indices.emplace_back(source_index);
            }
        }
        plans.emplace_back(std::move(plan));
    }

    CoroutineArgumentProjectionInfo info{
        .continuation_count = plans.size(),
        .source_argument_count = source_argument_count};
    for (auto &plan : plans) {
        // Intrusive-list removal is independent of parameter position. The
        // retained map already preserves source order, so removing the
        // collected dead nodes cannot renumber its semantic indices.
        for (auto *argument : plan.removed_arguments) {
            argument->remove_self();
            ++info.removed_argument_count;
        }
        info.retained_argument_count +=
            plan.retained_source_indices.size();
        plan.subroutine->source_argument_indices =
            std::move(plan.retained_source_indices);
    }
    return info;
}

[[nodiscard]] luisa::vector<OrdinaryCallableSnapshot>
snapshot_ordinary_callables(xir::Module *module,
                            const xir::Function *coroutine) noexcept {
    luisa::vector<OrdinaryCallableSnapshot> snapshots;
    for (auto *function : module->function_list()) {
        if (function == coroutine || function->definition() == nullptr) {
            continue;
        }
        auto *definition = function->definition();
        OrdinaryCallableSnapshot snapshot{
            .function = function,
            .body_block = definition->body_block()};
        for (auto *block : definition->basic_blocks()) {
            snapshot.blocks.emplace_back(block);
            for (auto *instruction : block->instructions()) {
                snapshot.instructions.emplace_back(instruction);
            }
        }
        snapshots.emplace_back(std::move(snapshot));
    }
    return snapshots;
}

void verify_ordinary_callables_unchanged(
    luisa::span<const OrdinaryCallableSnapshot> snapshots,
    luisa::string_view stage) noexcept {
    for (auto &&snapshot : snapshots) {
        LUISA_ASSERT(
            snapshot.function->parent_module() != nullptr &&
                snapshot.function->definition() != nullptr,
            "Coroutine lowering removed an ordinary callable dependency.");
        auto *definition = snapshot.function->definition();
        luisa::vector<const xir::BasicBlock *> blocks;
        luisa::vector<const xir::Instruction *> instructions;
        for (auto *block : definition->basic_blocks()) {
            blocks.emplace_back(block);
            for (auto *instruction : block->instructions()) {
                instructions.emplace_back(instruction);
            }
        }
        LUISA_ASSERT(
            definition->body_block() == snapshot.body_block &&
                blocks == snapshot.blocks &&
                instructions == snapshot.instructions,
            "Coroutine CFG passes mutated ordinary callable '{}'. Only the "
            "source coroutine and materialized continuations belong to the "
            "coroutine pass domain (first observed after {}).",
            snapshot.function->name().value_or("<unnamed>"), stage);
    }
}

void verify_coro_xir_or_error(
    const xir::Module *module, luisa::string_view stage,
    const xir::XIRVerificationOptions &options = {}) noexcept {
    auto verification = xir::xir_verify_module(module, options);
    if (!verification.succeeded()) {
        LUISA_ERROR_WITH_LOCATION(
            "Invalid XIR at coroutine {}: {} ({} error(s) total).",
            stage, verification.errors.front().message, verification.errors.size());
    }
}

[[nodiscard]] xir::PassPipeline create_coro_pre_distill_pipeline(
    xir::Function *coroutine) noexcept {
    LUISA_ASSERT(coroutine != nullptr && coroutine->definition() != nullptr,
                 "Coroutine pre-distill optimization requires a definition.");
    xir::PassPipeline p;
    p.add("algebraic-simplify", [coroutine](xir::Module *, xir::PassReport &r) {
        auto i = xir::algebraic_simplify_pass_run_on_function(coroutine);
        r.set("simplified_inst", i.simplified_inst_count);
        return i.simplified_inst_count > 0u;
    });
    p.add("const-fold", [coroutine](xir::Module *, xir::PassReport &r) {
        auto i = xir::const_fold_pass_run_on_function(coroutine);
        r.set("folded_inst", i.folded_inst_count);
        return i.folded_inst_count > 0u;
    });
    // SCCP belongs after local algebraic/constant folding has exposed branch
    // constants, but before CFG cleanup consumes executable-edge information.
    // Its coroutine-aware graph includes the token-matched suspend->resume
    // edges, so a dead suspend arm makes the matching continuation dead too.
    p.add("sccp", [coroutine](xir::Module *, xir::PassReport &r) {
        luisa::Clock clock;
        auto i = xir::sccp_pass_run_on_function(coroutine);
        auto elapsed_ms = clock.toc();
        r.set("folded_inst", i.folded_inst_count);
        r.set("removed_branch", i.removed_branch_count);
        if (environment_flag_enabled(
                "LUISA_CORO_PROFILE_COMPILATION")) {
            LUISA_INFO(
                "Coroutine SCCP: folded={} branches={} time={:.3f} ms.",
                i.folded_inst_count, i.removed_branch_count,
                elapsed_ms);
        }
        return i.changed();
    });
    // Coro scope/token metadata must describe the executable CFG, not the
    // front-end statement list. In particular, an AST suspend may live in a
    // constant-dead arm while a later live suspend keeps its (now sparse)
    // token. Fold the branch and erase the unreachable suspend/resume pair
    // before distilling scopes so every distilled token has a lowered callable.
    p.add("simplify-cfg", [coroutine](xir::Module *, xir::PassReport &r) {
        auto i = xir::simplify_cfg_pass_run_on_function(coroutine);
        r.set("folded_constant_cond_br", i.folded_constant_cond_br_count);
        r.set("folded_switch", i.folded_switch_count);
        r.set("threaded_empty_block", i.threaded_empty_block_count);
        r.set("merged_straight_line", i.merged_straight_line_count);
        r.set("removed_unreachable_block", i.removed_unreachable_block_count);
        r.set("straight_line_scan", i.straight_line_scan_count);
        r.set("straight_line_block_visit", i.straight_line_block_visit_count);
        return i.changed();
    });
    p.add("dce", [coroutine](xir::Module *, xir::PassReport &r) {
        auto i = xir::dce_pass_run_on_function(coroutine);
        r.set("removed_inst", i.removed_inst_count);
        r.set("removed_block", i.removed_block_count);
        r.set("inserted_terminator", i.inserted_terminator_count);
        r.set("dead_code_instruction_scan", i.dead_code_instruction_scan_count);
        r.set("dead_code_worklist_pop", i.dead_code_worklist_pop_count);
        return i.changed();
    });
    p.add("trace-gep", [coroutine](xir::Module *, xir::PassReport &r) {
        auto i = xir::trace_gep_pass_run_on_function(coroutine);
        r.set("traced_gep", i.traced_gep_count);
        r.set("removed_noop_gep", i.removed_noop_gep_count);
        return i.changed();
    });
    // Preserve the aggregate load's memory snapshot while exposing only the
    // statically projected fields before local-state promotion. This ordering
    // is semantic: forwarding a non-replayable aggregate into SSA first would
    // hide its narrow access paths and force the complete aggregate into the
    // coroutine frame. The one-level SROA pass below can then expose the same
    // projected storage without recursively scalarizing the whole source IR.
    p.add("defer-local-aggregate-load",
          [coroutine](xir::Module *, xir::PassReport &r) {
              auto i = xir::defer_local_aggregate_load_pass_run_on_function(
                  coroutine);
              r.set("aggregate_load", i.aggregate_load_count);
              r.set("candidate_extract", i.candidate_extract_count);
              r.set("rewritten_extract", i.rewritten_extract_count);
              r.set("inserted_gep", i.inserted_gep_count);
              r.set("inserted_load", i.inserted_load_count);
              r.set("reused_projection", i.reused_projection_count);
              r.set("removed_aggregate_load",
                    i.removed_aggregate_load_count);
              return i.changed();
          });
    p.add("coro-rematerialize-local-state",
          [coroutine](xir::Module *, xir::PassReport &r) {
              xir::CoroRematerializeOptions options;
              options.verify_dense_reaching_values =
                  environment_flag_enabled(
                      "LUISA_CORO_VERIFY_DENSE_REACHING_VALUES");
              auto i = xir::
                  coro_rematerialize_local_state_pass_run_on_function(
                      coroutine, options);
              r.set("semantic_block", i.semantic_block_count);
              r.set("semantic_edge", i.semantic_edge_count);
              r.set("scanned_alloca", i.scanned_alloca_count);
              r.set("replayable_single_store",
                    i.replayable_single_store_count);
              r.set("replayable_multi_store",
                    i.replayable_multi_store_count);
              r.set("nonreplayable_candidate",
                    i.nonreplayable_candidate_count);
              r.set("reaching_dataflow_alloca",
                    i.reaching_dataflow_alloca_count);
              r.set("reaching_dataflow_active_block",
                    i.reaching_dataflow_active_block_count);
              r.set("reaching_dataflow_block_evaluation",
                    i.reaching_dataflow_block_evaluation_count);
              r.set("promoted_multi_store_alloca",
                    i.promoted_multi_store_alloca_count);
              r.set("unresolved_load",
                    i.unresolved_load_count);
              r.set("rejected_projected_replay_cost",
                    i.rejected_projected_replay_cost_count);
              r.set("rejected_nonreplayable_projection",
                    i.rejected_nonreplayable_projection_count);
              r.set("rejected_nonreplayable_scope_local",
                    i.rejected_nonreplayable_scope_local_count);
              r.set("rejected_forwarding_cycle",
                    i.rejected_forwarding_cycle_count);
              r.set("promoted_alloca", i.promoted_alloca_count);
              r.set("promoted_nonreplayable_alloca",
                    i.promoted_nonreplayable_alloca_count);
              r.set("replaced_load", i.replaced_load_count);
              r.set("inserted_extract", i.inserted_extract_count);
              r.set("initializer_replay_instruction_cost",
                    i.initializer_replay_instruction_cost);
              r.set("promoted_state_bytes", i.promoted_state_bytes);
              r.set("invalid_semantic_cfg",
                    i.invalid_semantic_cfg_count);
              if (environment_flag_enabled(
                      "LUISA_CORO_PROFILE_COMPILATION")) {
                  LUISA_INFO(
                      "Coroutine local-state rematerialization: "
                      "allocas={} single_store={} multi_store={} "
                      "nonreplayable_candidates={} "
                      "dataflow_allocas={} active_blocks={} "
                      "block_evaluations={} "
                      "unresolved_loads={} rejected_nonreplayable_projection={} "
                      "rejected_nonreplayable_scope_local={} "
                      "rejected_forwarding_cycles={} promoted_allocas={} "
                      "promoted_multi_store={} "
                      "promoted_nonreplayable={} replaced_loads={} "
                      "promoted_bytes={}.",
                      i.scanned_alloca_count,
                      i.replayable_single_store_count,
                      i.replayable_multi_store_count,
                      i.nonreplayable_candidate_count,
                      i.reaching_dataflow_alloca_count,
                      i.reaching_dataflow_active_block_count,
                      i.reaching_dataflow_block_evaluation_count,
                      i.unresolved_load_count,
                      i.rejected_nonreplayable_projection_count,
                      i.rejected_nonreplayable_scope_local_count,
                      i.rejected_forwarding_cycle_count,
                      i.promoted_alloca_count,
                      i.promoted_multi_store_alloca_count,
                      i.promoted_nonreplayable_alloca_count,
                      i.replaced_load_count,
                      i.promoted_state_bytes);
              }
              return i.changed();
          });
    p.add("post-rematerialize-dce",
          [coroutine](xir::Module *, xir::PassReport &r) {
              auto i = xir::dce_pass_run_on_function(coroutine);
              r.set("removed_inst", i.removed_inst_count);
              r.set("removed_block", i.removed_block_count);
              r.set("inserted_terminator", i.inserted_terminator_count);
              r.set("dead_code_instruction_scan",
                    i.dead_code_instruction_scan_count);
              r.set("dead_code_worklist_pop",
                    i.dead_code_worklist_pop_count);
              return i.changed();
          });
    p.add("sroa", [coroutine](xir::Module *, xir::PassReport &r) {
        auto i = xir::sroa_pass_run_on_function(
            coroutine, {.decompose_vectors = true});
        r.set("decomposed_alloca", i.decomposed_alloca_count);
        r.set("inserted_alloca", i.inserted_alloca_count);
        return i.changed();
    });
    // One-level SROA deliberately does not recurse, but it reconstructs a
    // parent aggregate from loads of its new child allocas. Fold projections
    // of that reconstruction once, then apply the same snapshot-preserving
    // load projection to the now-visible child aggregate. This is bounded to
    // one cleanup round; it does not recursively scalarize the source IR.
    p.add("post-sroa-algebraic-simplify",
          [coroutine](xir::Module *, xir::PassReport &r) {
              auto i = xir::algebraic_simplify_pass_run_on_function(
                  coroutine);
              r.set("simplified_inst", i.simplified_inst_count);
              return i.simplified_inst_count > 0u;
          });
    p.add("post-sroa-defer-local-aggregate-load",
          [coroutine](xir::Module *, xir::PassReport &r) {
              auto i = xir::defer_local_aggregate_load_pass_run_on_function(
                  coroutine);
              r.set("aggregate_load", i.aggregate_load_count);
              r.set("candidate_extract", i.candidate_extract_count);
              r.set("rewritten_extract", i.rewritten_extract_count);
              r.set("inserted_gep", i.inserted_gep_count);
              r.set("inserted_load", i.inserted_load_count);
              r.set("reused_projection", i.reused_projection_count);
              r.set("removed_aggregate_load",
                    i.removed_aggregate_load_count);
              return i.changed();
          });
    p.add("post-sroa-dce",
          [coroutine](xir::Module *, xir::PassReport &r) {
              auto i = xir::dce_pass_run_on_function(coroutine);
              r.set("removed_inst", i.removed_inst_count);
              r.set("removed_block", i.removed_block_count);
              r.set("inserted_terminator", i.inserted_terminator_count);
              r.set("dead_code_instruction_scan",
                    i.dead_code_instruction_scan_count);
              r.set("dead_code_worklist_pop",
                    i.dead_code_worklist_pop_count);
              return i.changed();
          });
    // SROA and aggregate-load projection expose the final scalar expression
    // graph. Run GVN here, rather than before rematerialization: the earlier
    // placement did not reduce rematerialization's dataflow work and left 215
    // more atoms for distillation on the Psycles production coroutine. The
    // augmented-CFG pass refuses cross-suspend replacements, and the following
    // DCE removes newly dead dependency chains before alloca placement consumes
    // the final use/def set.
    p.add("post-sroa-gvn",
          [coroutine](xir::Module *, xir::PassReport &r) {
              luisa::Clock clock;
              auto i = xir::gvn_pass_run_on_function(coroutine);
              auto elapsed_ms = clock.toc();
              r.set("replaced_inst", i.replaced_inst_count);
              r.set("removed_inst", i.removed_inst_count);
              r.set("rejected_cross_suspend",
                    i.rejected_cross_suspend_count);
              if (environment_flag_enabled(
                      "LUISA_CORO_PROFILE_COMPILATION")) {
                  LUISA_INFO(
                      "Coroutine scope-local GVN: replaced={} removed={} "
                      "cross_suspend_rejected={} time={:.3f} ms.",
                      i.replaced_inst_count, i.removed_inst_count,
                      i.rejected_cross_suspend_count, elapsed_ms);
              }
              return i.changed();
          });
    p.add("post-gvn-dce",
          [coroutine](xir::Module *, xir::PassReport &r) {
              auto i = xir::dce_pass_run_on_function(coroutine);
              r.set("removed_inst", i.removed_inst_count);
              r.set("removed_block", i.removed_block_count);
              r.set("inserted_terminator", i.inserted_terminator_count);
              r.set("dead_code_instruction_scan",
                    i.dead_code_instruction_scan_count);
              r.set("dead_code_worklist_pop",
                    i.dead_code_worklist_pop_count);
              return i.changed();
          });
    // Common-tail sinking and load PRE can reintroduce phis, e.g. when
    // no suspend survives specialization. Distillation requires phi-free
    // input. Materialize only those merges before computing local lifetimes.
    p.add("lower-merge-phis",
          [coroutine](xir::Module *, xir::PassReport &r) {
              auto i = xir::reg2mem_pass_lower_phi_nodes_on_function(coroutine);
              r.set("lowered_phi", i.lowered_phi_count);
              return i.changed();
          });
    // Keep this last: SROA and its cleanup create the final local-allocation
    // set consumed by coroutine liveness. After proving definite
    // initialization, moving a lifetime start to the nearest augmented-CFG
    // dominator lets a continuation loop begin with undefined scratch storage
    // instead of preserving bytes from the previous iteration.
    p.add("coro-alloca-scope",
          [coroutine](xir::Module *, xir::PassReport &r) {
              xir::CoroAllocaScopeOptions options;
              options.verify_instruction_order =
                  environment_flag_enabled(
                      "LUISA_CORO_VERIFY_ALLOCA_ORDER");
              auto i = xir::coro_alloca_scope_pass_run_on_function(
                  coroutine, options);
              r.set("semantic_block", i.semantic_block_count);
              r.set("semantic_edge", i.semantic_edge_count);
              r.set("scanned_local_alloca",
                    i.scanned_local_alloca_count);
              r.set("contracted_alloca", i.contracted_alloca_count);
              r.set("cross_block_contraction",
                    i.cross_block_contraction_count);
              r.set("intra_block_contraction",
                    i.intra_block_contraction_count);
              r.set("delayed_first_definition",
                    i.delayed_first_definition_count);
              r.set("removed_undefined_lifetime_seed",
                    i.removed_undefined_lifetime_seed_count);
              r.set("cross_block_first_definition_delay",
                    i.cross_block_first_definition_delay_count);
              r.set("intra_block_first_definition_delay",
                    i.intra_block_first_definition_delay_count);
              r.set("rejected_phi_use", i.rejected_phi_use_count);
              r.set("rejected_unreachable_use",
                    i.rejected_unreachable_use_count);
              r.set("rejected_non_dominating_alloca",
                    i.rejected_non_dominating_alloca_count);
              r.set("definite_initialization_proof",
                    i.definite_initialization_proof_count);
              r.set("guarded_initialization_proof",
                    i.guarded_initialization_proof_count);
              r.set("initialized_prefix_proof",
                    i.initialized_prefix_proof_count);
              r.set("discriminated_prefix_proof",
                    i.discriminated_prefix_proof_count);
              r.set("rejected_prior_lifetime_observation",
                    i.rejected_prior_lifetime_observation_count);
              r.set("definite_initialization_block_evaluation",
                    i.definite_initialization_block_evaluation_count);
              r.set("guarded_initialization_state_evaluation",
                    i.guarded_initialization_state_evaluation_count);
              r.set("guarded_initialization_budget_exhausted",
                    i.guarded_initialization_budget_exhausted_count);
              r.set("initialized_prefix_block_evaluation",
                    i.initialized_prefix_block_evaluation_count);
              r.set("discriminated_prefix_candidate",
                    i.discriminated_prefix_candidate_count);
              r.set("discriminated_prefix_rejected_missing_publication",
                    i.discriminated_prefix_rejected_missing_publication_count);
              r.set("discriminated_prefix_block_evaluation",
                    i.discriminated_prefix_block_evaluation_count);
              r.set("predicate_widening",
                    i.predicate_widening_count);
              r.set("instruction_order_query",
                    i.instruction_order_query_count);
              r.set("placement_user_inspection",
                    i.placement_user_inspection_count);
              r.set("invalid_semantic_cfg",
                    i.invalid_semantic_cfg_count);
              if (environment_flag_enabled(
                      "LUISA_CORO_PROFILE_COMPILATION")) {
                  LUISA_INFO(
                      "Coroutine alloca lifetime contraction: "
                      "allocas={} contracted={} cross_block={} "
                      "intra_block={} delayed_first_defs={} "
                      "definite_proofs={} "
                      "guarded_proofs={} "
                      "prefix_proofs={} "
                      "rejected_prior_lifetime={} "
                      "proof_block_evaluations={} "
                      "guarded_state_evaluations={} "
                      "guarded_budget_exhausted={} "
                      "prefix_block_evaluations={} "
                      "discriminated_candidates={} "
                      "discriminated_missing_publication={} "
                      "discriminated_block_evaluations={} widenings={}.",
                      i.scanned_local_alloca_count,
                      i.contracted_alloca_count,
                      i.cross_block_contraction_count,
                      i.intra_block_contraction_count,
                      i.delayed_first_definition_count,
                      i.definite_initialization_proof_count,
                      i.guarded_initialization_proof_count,
                      i.initialized_prefix_proof_count,
                      i.rejected_prior_lifetime_observation_count,
                      i.definite_initialization_block_evaluation_count,
                      i.guarded_initialization_state_evaluation_count,
                      i.guarded_initialization_budget_exhausted_count,
                      i.initialized_prefix_block_evaluation_count,
                      i.discriminated_prefix_candidate_count,
                      i.discriminated_prefix_rejected_missing_publication_count,
                      i.discriminated_prefix_block_evaluation_count,
                      i.predicate_widening_count);
              }
              return i.changed();
          });
    return p;
}

}// namespace

CoroutineCompileResult compile_coroutine_pipeline(
    const luisa::shared_ptr<const FunctionBuilder> &builder) {

    CoroutineCompileResult result{};
    CoroutineCompilePhaseProfiler profiler;

    auto cache_lookup = coro_compile_cache_try_load(*builder, result);
    if (cache_lookup.hit) {
        profiler.checkpoint("disk cache load");
        profiler.finish();
        return result;
    }

    auto ast_func = Function{builder.get()};
    xir::AST2XIRConfig config{};
    auto *translation = xir::ast_to_xir_translate_begin(config);
    auto *coro_func = xir::ast_to_xir_translate_add_function(
        translation, ast_func);
    auto module = xir::ast_to_xir_translate_finalize(translation);
    LUISA_ASSERT(module != nullptr,
                 "Coroutine compilation failed: AST->XIR translation returned null module");
    LUISA_ASSERT(
        coro_func != nullptr && coro_func->definition() != nullptr &&
            coro_func->parent_module() == module.get(),
        "Coroutine compilation failed: AST->XIR translation lost root-function provenance.");
    profiler.checkpoint("AST-to-XIR translation");
    auto verification_transaction =
        xir::begin_xir_pass_verification_transaction(
            module.get());
    ++result.boundary_verifier_count;
    profiler.checkpoint("input verification");
    profiler.checkpoint("coroutine root provenance");
    const auto verify_intermediate_xir =
        verify_intermediate_xir_enabled();
    auto *nested_pass_verification_transaction =
        verify_intermediate_xir ? nullptr :
                                  &verification_transaction;
    size_t nested_pass_boundary_verifier_count = 0u;

    // Coro cfg distill/split/materialize intentionally accept only raw CFG.
    // A ray-query candidate loop is not coroutine scheduling control flow: no
    // suspension is permitted inside its synchronous candidate callbacks.
    // Outline those callbacks and replace the loop by one atomic pipeline
    // instruction before destructuring the surrounding CFG:
    //
    //   RayQueryLoopInst -> RayQueryPipelineInst -> raw coroutine CFG.
    //
    // Keeping this boundary high-level is backend-neutral. After coroutine
    // materialization, XIR-to-AST reconstructs RayQueryStmt and each backend
    // remains free to choose callback pipelines (HIP/fallback) or an inline
    // query loop (native SPIR-V). The transform is module-transactional, so a
    // rejected handler shape cannot leave a partially outlined module.
    auto inline_ray_query_info =
        xir::reconstruct_ray_query_loop_pass_run_on_module(
            module.get());
    if (!inline_ray_query_info.succeeded()) {
        LUISA_ERROR_WITH_LOCATION(
            "Coroutine ray-query normalization rejected {} malformed "
            "explicit ray-query loop(s).",
            inline_ray_query_info.error_count);
    }
    xir::PassReport ray_query_report;
    xir::LowerRayQueryToPipelineOptions ray_query_options;
    ray_query_options.verify_handler_scratch_graph =
        environment_flag_enabled(
            "LUISA_CORO_VERIFY_HANDLER_SCRATCH_GRAPH");
    auto ray_query_info =
        xir::lower_ray_query_to_pipeline_pass_run_on_module(
            module.get(), &ray_query_report, ray_query_options);
    if (!ray_query_info.succeeded()) {
        LUISA_ERROR_WITH_LOCATION(
            "Coroutine ray-query normalization rejected {} unsupported "
            "ray-query loop(s).",
            ray_query_info.error_count);
    }
    if (environment_flag_enabled("LUISA_CORO_PROFILE_COMPILATION")) {
        auto report_value = [&](luisa::string_view key) noexcept {
            for (auto &&entry : ray_query_report.entries()) {
                if (entry.key == key) { return entry.value; }
            }
            return uint64_t{0u};
        };
        LUISA_INFO(
            "Coroutine ray-query handler scratch: analyses={} "
            "indexed_instructions={} relevant_instructions={} "
            "avoided_linear_scans={} block_evaluations={}.",
            report_value("handler_localization_analysis"),
            report_value("handler_localization_indexed_instruction"),
            report_value("handler_localization_relevant_instruction"),
            report_value("handler_localization_avoided_instruction_scan"),
            report_value("handler_localization_block_evaluation"));
    }
    profiler.checkpoint("ray-query normalization");
    // Ordinary outlined callables may capture both read-only and writable
    // coroutine locals. Snapshot alias-safe read-only captures before the
    // pass-domain boundary so they remain SSA values instead of address-
    // escaping locals that coroutine rematerialization must spill.
    auto promoted_ref_args =
        xir::promote_ref_arg_pass_run_on_module(module.get());
    if (environment_flag_enabled("LUISA_CORO_PROFILE_COMPILATION")) {
        LUISA_INFO("Coroutine ordinary callable reference promotion: "
                   "promoted_ref_args={}.",
                   promoted_ref_args.promoted_ref_arg_count);
    }
    profiler.checkpoint("ordinary callable reference promotion");
    auto call_info = xir::coro_call_pass_run_on_function(coro_func);
    profiler.checkpoint("shared callable lowering");
    auto ordinary_callable_snapshots =
        verify_coro_pass_domain_enabled() ?
            snapshot_ordinary_callables(module.get(), coro_func) :
            luisa::vector<OrdinaryCallableSnapshot>{};
    profiler.checkpoint("pass-domain snapshot");
    // Destructure then converts the remaining structured constructs to the raw
    // CFG expected by coroutine distillation.
    auto destructure_info =
        xir::destructure_cfg_pass_run_on_function(
            coro_func,
            {.verification_transaction =
                 nested_pass_verification_transaction});
    nested_pass_boundary_verifier_count +=
        destructure_info.boundary_verifier_count;
    if (!destructure_info.succeeded()) {
        LUISA_ERROR_WITH_LOCATION(
            "Coroutine destructuring failed (errors={}, leaked_blocks={}).",
            destructure_info.error_count, destructure_info.leaked_block_count);
    }
    if (!ordinary_callable_snapshots.empty()) {
        verify_ordinary_callables_unchanged(
            ordinary_callable_snapshots, "source destructuring");
    }
    profiler.checkpoint("source destructuring");
    auto pre_distill_pipeline =
        create_coro_pre_distill_pipeline(coro_func);
    auto pre_distill_stats = pre_distill_pipeline.run(module.get());
    if (!ordinary_callable_snapshots.empty()) {
        verify_ordinary_callables_unchanged(
            ordinary_callable_snapshots, "pre-distill optimization");
    }
    if (call_info.callable_count != 0u) {
        // A shared callee can be re-entered after a resume in the same scope.
        // Give cross-block values explicit storage so a live-in reload does
        // not replace the next invocation's recomputation of that definition.
        xir::coro_call_demote_cross_block_values(coro_func);
    }
    pre_distill_stats.log("Coroutine pre-distill optimization");
    profiler.checkpoint("pre-distill optimization");
    if (verify_intermediate_xir) {
        verify_coro_xir_or_error(module.get(), "pre-distill optimization");
        profiler.checkpoint("intermediate verification");
    }

    // Keep the coroutine owner's identity across optimization. Its surviving
    // token set is allowed to be a strict subset of the front-end token set,
    // including the empty set. Re-discovering the owner by searching for a
    // remaining CoroSuspendInst would reject that valid degenerate case.
    LUISA_ASSERT(
        coro_func->definition() != nullptr &&
            coro_func->parent_module() == module.get(),
        "Coroutine source definition was lost during pre-distill optimization.");

    xir::CoroCfgDistillStats call_stats;
    auto cfg = xir::coro_cfg_distill_pass_run_on_function(
        coro_func,
        {.verification_transaction =
             nested_pass_verification_transaction,
         .stats = &call_stats});
    call_info.graph.analysis_state_count = call_stats.call_context_state_count;
    nested_pass_boundary_verifier_count +=
        cfg.boundary_verifier_count;
    if (!ordinary_callable_snapshots.empty()) {
        verify_ordinary_callables_unchanged(
            ordinary_callable_snapshots, "CFG distillation");
    }
    LUISA_ASSERT(
        cfg.succeeded(),
        "coro-cfg-distill rejected its input (structured={}, invalid_input={}, invalid_cfg={})",
        cfg.structured_cfg_error_count, cfg.invalid_input_error_count,
        cfg.invalid_cfg_error_count);
    LUISA_ASSERT(!cfg.scopes.empty(), "coro-cfg-distill found no scopes");
    profiler.checkpoint("CFG distillation");
    luisa::vector<const Type *> frame_fields;
    auto frame_alignment = Type::of<uint>()->alignment();
    for (auto i = 0u; i < CoroFrameDesc::reserved_field_count; i++) {
        frame_fields.push_back(Type::of<uint>());
    }
    for (auto &slot : cfg.frame_slots) {
        frame_fields.push_back(slot.type);
        frame_alignment = std::max(frame_alignment, slot.type->alignment());
    }
    auto *frame_type = Type::structure(frame_alignment, frame_fields);
    profiler.checkpoint("frame layout");

    auto split_info = xir::coro_split_pass_run_on_module_with_cfg_and_frame_info(module.get(), cfg, frame_type);
    if (!ordinary_callable_snapshots.empty()) {
        verify_ordinary_callables_unchanged(
            ordinary_callable_snapshots, "coroutine splitting");
    }
    if (!split_info.succeeded()) {
        LUISA_ERROR_WITH_LOCATION(
            "Coroutine split rejected its input (structured={}, invalid_cfg={}).",
            split_info.structured_cfg_error_count, split_info.invalid_cfg_error_count);
    }
    LUISA_ASSERT(!split_info.subroutines.empty(), "coro-split produced no callables");
    profiler.checkpoint("coroutine splitting");

    auto materialize_info = xir::coro_materialize_pass_run_on_module_with_cfg(module.get(), cfg, split_info);
    if (!ordinary_callable_snapshots.empty()) {
        verify_ordinary_callables_unchanged(
            ordinary_callable_snapshots, "continuation materialization");
    }
    if (!materialize_info.succeeded()) {
        LUISA_ERROR_WITH_LOCATION(
            "Coroutine materialization rejected its input (structured={}, invalid_input={}).",
            materialize_info.structured_cfg_error_count,
            materialize_info.invalid_input_error_count);
    }
    LUISA_ASSERT(materialize_info.callable_count != 0u, "coro-materialize found no callables");
    profiler.checkpoint("continuation materialization");

    result.frame_desc.from_materialize_info(materialize_info);
    profiler.checkpoint("frame metadata");

    // Split callables are now the complete code-generation domain. The source
    // coroutine is an analysis artifact whose ordinary CFG ends at each
    // CoroSuspendInst; blocks owned beyond those semantic edges are therefore
    // deliberately disconnected in the ordinary CFG. Passing that source
    // definition to whole-module simplify/restructure would ask non-coroutine
    // passes to normalize blocks outside their executable domain.
    //
    // Detach it from the module transaction, but retain ownership until every
    // cfg/split metadata consumer below has finished. This also realizes the
    // ownership contract documented by generic XIR-to-AST normalization: that
    // generic path preserves source coroutines, whereas this compile path
    // replaces one source coroutine by its generated callables.
    LUISA_ASSERT(
        coro_func->use_list().empty(),
        "Coroutine source function still has {} IR user(s) after materialization.",
        coro_func->use_list().count_size());
    auto source_coroutine_owner = coro_func->remove_self();
    LUISA_ASSERT(
        source_coroutine_owner != nullptr,
        "Coroutine source function was not linked in its module.");
    profiler.checkpoint("source detachment");

    (void)xir::coro_reg2mem_pass_run_on_split(split_info);
    if (!ordinary_callable_snapshots.empty()) {
        verify_ordinary_callables_unchanged(
            ordinary_callable_snapshots, "coroutine reg2mem");
    }
    profiler.checkpoint("coroutine frame spilling");
    // Ordinary callable dependencies are not part of the coroutine state
    // machine. Keep their original structured AST-to-XIR form intact and
    // normalize only the generated continuations. Besides avoiding a
    // destructive CFG round trip, this preserves one canonical helper body
    // for XIR-to-AST instead of repeatedly normalizing shader-graph code that
    // is independent of coroutine scheduling.
    for (auto &subroutine : split_info.subroutines) {
        destructure_info = xir::destructure_cfg_pass_run_on_function(
            subroutine.callable,
            {.verification_transaction =
                 nested_pass_verification_transaction});
        nested_pass_boundary_verifier_count +=
            destructure_info.boundary_verifier_count;
        if (!destructure_info.succeeded()) {
            LUISA_ERROR_WITH_LOCATION(
                "Coroutine continuation {} post-materialization "
                "destructuring failed (errors={}, leaked_blocks={}).",
                subroutine.scope_index,
                destructure_info.error_count,
                destructure_info.leaked_block_count);
        }
        (void)xir::simplify_cfg_pass_run_on_function(
            subroutine.callable);
        (void)xir::reg2mem_pass_run_on_function(
            subroutine.callable);
    }
    profiler.checkpoint("continuation destructuring");
    if (call_info.callable_count != 0u) {
        for (auto &subroutine : split_info.subroutines) {
            xir::coro_call_structure_continuation(subroutine.callable);
            (void)xir::dce_pass_run_on_function(subroutine.callable);
        }
        verify_coro_xir_or_error(module.get(), "shared continuation dispatch");
    }

    // Splitting at a suspend boundary can cut paths inside an otherwise
    // reducible source loop. A continuation scope may consequently contain a
    // residual cyclic SCC with several entry nodes even though the original
    // structured coroutine was reducible. Normalize exactly the generated
    // continuations before generic restructuring. The lowering routes every
    // entry edge through a selector and one dispatcher; it never clones the
    // shader body and therefore has linear CFG/code-size cost.
    for (auto &subroutine : split_info.subroutines) {
        if (call_info.callable_count != 0u) { continue; }
        auto irreducible_info =
            xir::lower_irreducible_cfg_pass_run_on_function(
                subroutine.callable,
                {.verification_transaction =
                     nested_pass_verification_transaction});
        nested_pass_boundary_verifier_count +=
            irreducible_info.boundary_verifier_count;
        if (!irreducible_info.succeeded()) {
            LUISA_ERROR_WITH_LOCATION(
                "Coroutine irreducible-CFG lowering failed "
                "(remaining={}, errors={}).",
                irreducible_info.remaining_irreducible_region_count,
                irreducible_info.error_count);
        }
    }
    profiler.checkpoint("irreducible-CFG lowering");
    xir::RestructureCFGInfo continuation_restructure_work;
    const auto verify_remaining_divergent_index =
        environment_flag_enabled(
            "LUISA_XIR_VERIFY_REMAINING_DIVERGENT_INDEX");
    for (auto &subroutine : split_info.subroutines) {
        if (call_info.callable_count != 0u) { continue; }
        auto restructure_info =
            xir::restructure_cfg_pass_run_on_function(
                subroutine.callable,
                {.mutation_mode =
                     xir::RestructureCFGMutationMode::
                         IN_PLACE_DISCARDABLE,
                 .verification_transaction =
                     nested_pass_verification_transaction,
                 .verify_remaining_divergent_index =
                     verify_remaining_divergent_index});
        continuation_restructure_work.postdom_analysis_count +=
            restructure_info.postdom_analysis_count;
        continuation_restructure_work.postdom_common_ancestor_query_count +=
            restructure_info.postdom_common_ancestor_query_count;
        continuation_restructure_work.postdom_common_ancestor_step_count +=
            restructure_info.postdom_common_ancestor_step_count;
        continuation_restructure_work.remaining_divergent_analysis_count +=
            restructure_info.remaining_divergent_analysis_count;
        continuation_restructure_work.remaining_divergent_indexed_block_count +=
            restructure_info.remaining_divergent_indexed_block_count;
        continuation_restructure_work.remaining_divergent_candidate_count +=
            restructure_info.remaining_divergent_candidate_count;
        continuation_restructure_work.remaining_divergent_candidate_query_count +=
            restructure_info.remaining_divergent_candidate_query_count;
        continuation_restructure_work.remaining_divergent_region_block_visit_count +=
            restructure_info.remaining_divergent_region_block_visit_count;
        continuation_restructure_work.remaining_divergent_region_edge_visit_count +=
            restructure_info.remaining_divergent_region_edge_visit_count;
        continuation_restructure_work.remaining_divergent_rewrite_count +=
            restructure_info.remaining_divergent_rewrite_count;
        continuation_restructure_work.remaining_divergent_dominance_rebuild_count +=
            restructure_info.remaining_divergent_dominance_rebuild_count;
        continuation_restructure_work.remaining_divergent_postdom_incremental_update_count +=
            restructure_info.remaining_divergent_postdom_incremental_update_count;
        continuation_restructure_work.remaining_divergent_postdom_update_candidate_block_count +=
            restructure_info.remaining_divergent_postdom_update_candidate_block_count;
        continuation_restructure_work.remaining_divergent_postdom_update_block_evaluation_count +=
            restructure_info.remaining_divergent_postdom_update_block_evaluation_count;
        continuation_restructure_work.remaining_divergent_postdom_update_edge_visit_count +=
            restructure_info.remaining_divergent_postdom_update_edge_visit_count;
        continuation_restructure_work.remaining_divergent_postdom_update_covered_block_count +=
            restructure_info.remaining_divergent_postdom_update_covered_block_count;
        continuation_restructure_work.remaining_divergent_postdom_update_reparented_root_count +=
            restructure_info.remaining_divergent_postdom_update_reparented_root_count;
        continuation_restructure_work.remaining_divergent_postdom_rebuild_count +=
            restructure_info.remaining_divergent_postdom_rebuild_count;
        continuation_restructure_work.selection_exit_boundary_analysis_count +=
            restructure_info.selection_exit_boundary_analysis_count;
        continuation_restructure_work.selection_exit_boundary_dataflow_count +=
            restructure_info.selection_exit_boundary_dataflow_count;
        continuation_restructure_work.selection_exit_boundary_block_visit_count +=
            restructure_info.selection_exit_boundary_block_visit_count;
        continuation_restructure_work.selection_exit_boundary_edge_visit_count +=
            restructure_info.selection_exit_boundary_edge_visit_count;
        continuation_restructure_work.selection_exit_boundary_classification_count +=
            restructure_info.selection_exit_boundary_classification_count;
        continuation_restructure_work.selection_exit_site_query_count +=
            restructure_info.selection_exit_site_query_count;
        continuation_restructure_work.selection_exit_region_block_visit_count +=
            restructure_info.selection_exit_region_block_visit_count;
        continuation_restructure_work.selection_exit_region_edge_visit_count +=
            restructure_info.selection_exit_region_edge_visit_count;
        continuation_restructure_work.selection_exit_merge_canonicalization_count +=
            restructure_info.selection_exit_merge_canonicalization_count;
        continuation_restructure_work.selection_exit_cfg_invalidation_count +=
            restructure_info.selection_exit_cfg_invalidation_count;
        continuation_restructure_work.selection_exit_local_invalidation_count +=
            restructure_info.selection_exit_local_invalidation_count;
        continuation_restructure_work.selection_exit_global_invalidation_count +=
            restructure_info.selection_exit_global_invalidation_count;
        continuation_restructure_work.selection_exit_relation_incremental_update_count +=
            restructure_info.selection_exit_relation_incremental_update_count;
        continuation_restructure_work.selection_exit_dependency_requery_count +=
            restructure_info.selection_exit_dependency_requery_count;
        continuation_restructure_work.selection_exit_postdom_refresh_count +=
            restructure_info.selection_exit_postdom_refresh_count;
        nested_pass_boundary_verifier_count +=
            restructure_info.boundary_verifier_count;
        if (!restructure_info.succeeded()) {
            LUISA_ERROR_WITH_LOCATION(
                "Coroutine continuation {} restructuring failed "
                "(irreducible={}, unstructured={}, invalid={}, "
                "iteration_limit={}).",
                subroutine.scope_index,
                restructure_info.irreducible_region_count,
                restructure_info.unstructured_branch_count,
                restructure_info.invalid_construct_count,
                restructure_info.iteration_limit_count);
        }
        (void)xir::dce_pass_run_on_function(
            subroutine.callable);
        (void)xir::reg2mem_pass_run_on_function(
            subroutine.callable);
    }
    if (environment_flag_enabled("LUISA_CORO_PROFILE_COMPILATION")) {
        LUISA_INFO(
            "Coroutine continuation restructuring work: "
            "continuations={} postdom_analyses={} common_ancestor_queries={} "
            "common_ancestor_steps={} remaining_analyses={} indexed_blocks={} "
            "candidates={} candidate_queries={} region_blocks={} "
            "region_edges={} rewrites={} dominance_rebuilds={} "
            "postdom_updates={} update_candidates={} update_evaluations={} "
            "update_edges={} update_covered={} update_reparented_roots={} "
            "postdom_rebuilds={}.",
            split_info.subroutines.size(),
            continuation_restructure_work.postdom_analysis_count,
            continuation_restructure_work.postdom_common_ancestor_query_count,
            continuation_restructure_work.postdom_common_ancestor_step_count,
            continuation_restructure_work.remaining_divergent_analysis_count,
            continuation_restructure_work.remaining_divergent_indexed_block_count,
            continuation_restructure_work.remaining_divergent_candidate_count,
            continuation_restructure_work.remaining_divergent_candidate_query_count,
            continuation_restructure_work.remaining_divergent_region_block_visit_count,
            continuation_restructure_work.remaining_divergent_region_edge_visit_count,
            continuation_restructure_work.remaining_divergent_rewrite_count,
            continuation_restructure_work.remaining_divergent_dominance_rebuild_count,
            continuation_restructure_work.remaining_divergent_postdom_incremental_update_count,
            continuation_restructure_work.remaining_divergent_postdom_update_candidate_block_count,
            continuation_restructure_work.remaining_divergent_postdom_update_block_evaluation_count,
            continuation_restructure_work.remaining_divergent_postdom_update_edge_visit_count,
            continuation_restructure_work.remaining_divergent_postdom_update_covered_block_count,
            continuation_restructure_work.remaining_divergent_postdom_update_reparented_root_count,
            continuation_restructure_work.remaining_divergent_postdom_rebuild_count);
        LUISA_INFO(
            "Coroutine selection-exit restructuring work: "
            "relation_builds={} loop_dataflows={} boundary_blocks={} "
            "boundary_edges={} classifications={} site_queries={} "
            "region_blocks={} region_edges={} merge_only={} "
            "cfg_invalidations={} local_invalidations={} "
            "global_invalidations={} relation_updates={} dependency_requeries={} "
            "postdom_refreshes={}.",
            continuation_restructure_work.selection_exit_boundary_analysis_count,
            continuation_restructure_work.selection_exit_boundary_dataflow_count,
            continuation_restructure_work.selection_exit_boundary_block_visit_count,
            continuation_restructure_work.selection_exit_boundary_edge_visit_count,
            continuation_restructure_work.selection_exit_boundary_classification_count,
            continuation_restructure_work.selection_exit_site_query_count,
            continuation_restructure_work.selection_exit_region_block_visit_count,
            continuation_restructure_work.selection_exit_region_edge_visit_count,
            continuation_restructure_work.selection_exit_merge_canonicalization_count,
            continuation_restructure_work.selection_exit_cfg_invalidation_count,
            continuation_restructure_work.selection_exit_local_invalidation_count,
            continuation_restructure_work.selection_exit_global_invalidation_count,
            continuation_restructure_work.selection_exit_relation_incremental_update_count,
            continuation_restructure_work.selection_exit_dependency_requery_count,
            continuation_restructure_work.selection_exit_postdom_refresh_count);
    }
    profiler.checkpoint("continuation restructuring");
    auto argument_projection_info =
        project_coroutine_continuation_arguments(
            split_info, ast_func.arguments().size());
    if (environment_flag_enabled("LUISA_CORO_PROFILE_COMPILATION")) {
        LUISA_INFO(
            "Coroutine continuation argument projection: "
            "continuations={} source_arguments={} retained={} removed={}.",
            argument_projection_info.continuation_count,
            argument_projection_info.source_argument_count,
            argument_projection_info.retained_argument_count,
            argument_projection_info.removed_argument_count);
    }
    profiler.checkpoint("continuation argument projection");
    if (!ordinary_callable_snapshots.empty()) {
        verify_ordinary_callables_unchanged(
            ordinary_callable_snapshots, "continuation normalization");
        profiler.checkpoint("pass-domain verification");
    }
    // Construct scheduler transport metadata only after continuation
    // normalization. CoroGraph's field-sensitive frame-reference analysis then
    // observes the code that is actually translated, so dead builtin uses do
    // not become permanent frame traffic merely because they existed before
    // DCE/SROA/restructuring.
    result.graph = coro::CoroGraph::from_module(
        *module, materialize_info, cfg, split_info);
    result.graph.set_call_graph(std::move(call_info.graph));
    profiler.checkpoint("graph transport metadata");
    // Keep continuation code and its routing token as one atomic relation.
    // Silently skipping a failed XIR->AST translation and then independently
    // rebuilding tokens from cfg.scopes would shift every later token onto the
    // wrong callable. Materialization guarantees exactly one split callable per
    // distilled scope; enforce that contract and project both vectors together
    // in scope order.
    LUISA_ASSERT(
        split_info.subroutines.size() == cfg.scopes.size(),
        "Coroutine lowering produced {} split callable(s) for {} distilled scope(s).",
        split_info.subroutines.size(), cfg.scopes.size());
    luisa::vector<const xir::CoroSplitInfo::Subroutine *> subroutines_by_scope(
        cfg.scopes.size(), nullptr);
    for (auto &subroutine : split_info.subroutines) {
        LUISA_ASSERT(
            subroutine.scope_index < subroutines_by_scope.size(),
            "Coroutine lowering produced out-of-range scope index {} (scope count {}).",
            subroutine.scope_index, subroutines_by_scope.size());
        LUISA_ASSERT(
            subroutines_by_scope[subroutine.scope_index] == nullptr,
            "Coroutine lowering produced duplicate callable metadata for scope {}.",
            subroutine.scope_index);
        LUISA_ASSERT(
            subroutine.callable != nullptr &&
                subroutine.callable->definition() != nullptr &&
                subroutine.trigger_token ==
                    cfg.scopes[subroutine.scope_index].trigger_token,
            "Coroutine lowering produced incomplete or inconsistent callable metadata for scope {}.",
            subroutine.scope_index);
        subroutines_by_scope[subroutine.scope_index] = &subroutine;
    }

    result.subroutines.reserve(subroutines_by_scope.size());
    result.trigger_tokens.reserve(subroutines_by_scope.size());
    result.subroutine_source_argument_indices.reserve(
        subroutines_by_scope.size());
    luisa::vector<const xir::FunctionDefinition *> continuation_definitions;
    continuation_definitions.reserve(subroutines_by_scope.size());
    for (size_t scope_index = 0u;
         scope_index < subroutines_by_scope.size(); ++scope_index) {
        auto *subroutine = subroutines_by_scope[scope_index];
        LUISA_ASSERT(
            subroutine != nullptr,
            "Coroutine lowering did not materialize distilled scope {}.",
            scope_index);
        LUISA_ASSERT(
            result.graph.node(scope_index).token ==
                subroutine->trigger_token,
            "Coroutine graph/callable token mismatch at scope {}.",
            scope_index);
        continuation_definitions.emplace_back(subroutine->callable);
        result.trigger_tokens.emplace_back(subroutine->trigger_token);
        result.subroutine_source_argument_indices.emplace_back(
            subroutine->source_argument_indices);
    }
    const bool retain_xir = coro_compile_cache_should_retain_xir(
        cache_lookup.store_allowed, module.get());
    xir::XIR2ASTTranslationStatistics xir_to_ast_statistics;
    auto continuation_asts =
        xir::xir_to_ast_translate_continuations(
            luisa::span{continuation_definitions},
            {.statistics = &xir_to_ast_statistics,
             .verify_value_map_checkpoints =
                 environment_flag_enabled(
                     "LUISA_XIR2AST_VERIFY_VALUE_MAP_CHECKPOINTS"),
             .verification_transaction =
                 &verification_transaction,
             .cache_transformed_functions = retain_xir});
    LUISA_ASSERT(
        verification_transaction.output_boundary_checked(),
        "Coroutine XIR-to-AST translation did not close the enclosing pass "
        "transaction with a complete output verifier boundary.");
    LUISA_ASSERT(
        verify_intermediate_xir ||
            nested_pass_boundary_verifier_count == 0u,
        "Coroutine lowering inside its enclosing verification transaction "
        "performed {} redundant nested pass-boundary verification(s).",
        nested_pass_boundary_verifier_count);
    LUISA_ASSERT(
        xir_to_ast_statistics.whole_module_verification_count == 1u &&
            xir_to_ast_statistics.function_verification_count == 0u,
        "Coroutine XIR-to-AST handoff must verify exactly one immutable "
        "whole-module boundary and perform no redundant per-function "
        "verification.");
    result.boundary_verifier_count +=
        xir_to_ast_statistics.whole_module_verification_count;
    result.nested_pass_boundary_verifier_count =
        nested_pass_boundary_verifier_count;
    LUISA_ASSERT(
        result.boundary_verifier_count == 2u,
        "Coroutine lowering must own exactly one complete input and one "
        "complete output verifier boundary (observed {}).",
        result.boundary_verifier_count);
    LUISA_ASSERT(
        continuation_asts.size() == subroutines_by_scope.size(),
        "Coroutine XIR->AST batch translation returned {} AST(s) for {} scope(s).",
        continuation_asts.size(), subroutines_by_scope.size());
    for (size_t scope_index = 0u;
         scope_index < continuation_asts.size(); ++scope_index) {
        LUISA_ASSERT(
            continuation_asts[scope_index] != nullptr,
            "Coroutine XIR->AST translation failed for scope {} (trigger token {}).",
            scope_index, result.trigger_tokens[scope_index]);
        result.subroutines.emplace_back(
            std::move(continuation_asts[scope_index]));
    }
    LUISA_ASSERT(
        !result.trigger_tokens.empty() &&
            result.trigger_tokens.front() == 0u &&
            result.subroutines.size() == result.trigger_tokens.size(),
        "Coroutine lowering lost the entry continuation or callable/token pairing.");
    profiler.checkpoint_split(
        "output verification",
        xir_to_ast_statistics.verification_milliseconds,
        "XIR-to-AST continuation translation");
    if (environment_flag_enabled("LUISA_CORO_PROFILE_COMPILATION")) {
        LUISA_INFO(
            "Coroutine XIR-to-AST work: functions={} cache_hits={} "
            "module_verifications={} function_verifications={} "
            "verification_ms={:.3f} "
            "nested_pass_boundary_verifications={} "
            "value_bindings={} checkpoints={} rollback_work={} "
            "peak_value_map_size={}.",
            xir_to_ast_statistics.function_translations,
            xir_to_ast_statistics.function_cache_hits,
            xir_to_ast_statistics.whole_module_verification_count,
            xir_to_ast_statistics.function_verification_count,
            xir_to_ast_statistics.verification_milliseconds,
            nested_pass_boundary_verifier_count,
            xir_to_ast_statistics.value_binding_insertions,
            xir_to_ast_statistics.value_map_checkpoint_count,
            xir_to_ast_statistics.value_map_rollback_work,
            xir_to_ast_statistics.peak_value_map_size);
    }
    if (cache_lookup.store_allowed) {
        coro_compile_cache_store(
            cache_lookup.key_hi, cache_lookup.key_lo,
            result, module.get(),
            luisa::span{continuation_definitions});
        profiler.checkpoint("disk cache store");
    }
    profiler.finish();

    return result;
}

}// namespace luisa::compute::detail
