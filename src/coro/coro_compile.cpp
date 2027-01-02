#include <algorithm>

#include "coro_compile_cache.h"
#include "coro_spawn_lower.h"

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
#include <luisa/xir/passes/task_regions.h>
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

#include <luisa/core/platform.h>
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
    auto value = luisa::get_environment_variable(name);
    return value.has_value() && *value == "1";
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
    xir::Function *coroutine, bool preserve_tasks = false) noexcept {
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
    auto propagate_constants = [coroutine](xir::Module *, xir::PassReport &r) {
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
    };
    p.add("sccp", propagate_constants);
    // Coro scope/token metadata must describe the executable CFG, not the
    // front-end statement list. In particular, an AST suspend may live in a
    // constant-dead arm while a later live suspend keeps its (now sparse)
    // token. Fold the branch and erase the unreachable suspend/resume pair
    // before distilling scopes so every distilled token has a lowered callable.
    auto simplify_branches = [coroutine](xir::Module *, xir::PassReport &r) {
        auto i = xir::simplify_cfg_pass_run_on_function(coroutine);
        r.set("folded_constant_cond_br", i.folded_constant_cond_br_count);
        r.set("folded_switch", i.folded_switch_count);
        r.set("threaded_empty_block", i.threaded_empty_block_count);
        r.set("merged_straight_line", i.merged_straight_line_count);
        r.set("removed_unreachable_block", i.removed_unreachable_block_count);
        r.set("straight_line_scan", i.straight_line_scan_count);
        r.set("straight_line_block_visit", i.straight_line_block_visit_count);
        return i.changed();
    };
    p.add("simplify-cfg", simplify_branches);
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
    // A round eliminates a load or resolves live-in state at a resume.
    // Never infer branch exclusivity across a multi-arrival task join.
    auto replay_invariants = [coroutine, preserve_tasks](xir::Module *, xir::PassReport &r) {
        xir::CoroRematerializeOptions options;
        options.preserve_task_storage = preserve_tasks;
        options.replay_invariants_only = true;
        size_t initializers = 0u;
        size_t rounds = 0u;
        size_t replaced = 0u;
        size_t projected = 0u;
        for (;;) {
            auto i = xir::coro_rematerialize_local_state_pass_run_on_function(
                coroutine, options);
            if (!i.changed()) { break; }
            ++rounds;
            replaced += i.replaced_load_count;
            projected += i.inserted_extract_count;
            initializers += i.replayed_initializer_count;
        }
        r.set("rounds", rounds);
        r.set("replaced_load", replaced);
        r.set("inserted_extract", projected);
        r.set("replayed_initializer", initializers);
        return replaced != 0u || initializers != 0u;
    };
    if (preserve_tasks) {
        // Preserve every alias within the modified member. Disjoint members
        // initialized from the dispatch arguments can then use the ordinary
        // replay analysis before child inputs are materialized.
        p.add("coro-split-argument-copies",
              [coroutine](xir::Module *, xir::PassReport &r) {
                  auto i = xir::sroa_pass_run_on_partial_argument_copies(coroutine);
                  r.set("decomposed_alloca", i.decomposed_alloca_count);
                  r.set("inserted_alloca", i.inserted_alloca_count);
                  return i.changed();
              });
        p.add("coro-replay-task-inputs", replay_invariants);
    } else {
        p.add("coro-rematerialize-local-state",
              [coroutine](xir::Module *, xir::PassReport &r) {
                  xir::CoroRematerializeOptions options;
                  options.verify_dense_reaching_values =
                      environment_flag_enabled(
                          "LUISA_CORO_VERIFY_DENSE_REACHING_VALUES");
                  auto i = xir::
                      coro_rematerialize_local_state_pass_run_on_function(
                          coroutine, options);
                  r.set("replayed_initializer", i.replayed_initializer_count);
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
    }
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
    // Storage scalarization and memory-value optimizations operate on
    // one execution domain. A multi-arrival join is not a branch merge.
    if (preserve_tasks) { return p; }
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
    // A mixed argument can include both mutable and replayable data.
    // After scalar replacement, invariant members can be reconstructed at
    // each use without keeping neighboring mutable values in the same slot.
    p.add("post-sroa-replay-invariants", replay_invariants);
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
    // An initially opaque branch may depend on a field of a restored
    // aggregate. Fold the projected scalar before recording its targets.
    p.add("post-gvn-sccp", propagate_constants);
    p.add("post-gvn-simplify-cfg", simplify_branches);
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

[[nodiscard]] CompiledCoroDomainData compile_single_domain_coro_xir(
    size_t domain_id,
    size_t depth,
    size_t parent_domain_id,
    luisa::unique_ptr<xir::Module> module,
    xir::Function *coro_func,
    LoweredJobPlan *owner_job_plan,
    luisa::span<const TopRootArgumentSpec> top_root_arguments,
    xir::CoroTokenAllocator &token_allocator,
    const xir::XIRPassVerificationTransaction *nested_pass_verification_transaction,
    bool verify_intermediate_xir,
    bool fuse_tasks, size_t &next_site_global_id,
    size_t &nested_pass_boundary_verifier_count,
    CoroutineCompilePhaseProfiler &profiler) {

    CompiledCoroDomainData domain{};
    domain.domain_id = domain_id;
    domain.depth = depth;
    domain.parent_domain_id = parent_domain_id;
    domain.root_function = coro_func;

    if (domain_id == 0u) {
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
    }

    auto promoted_ref_args =
        xir::promote_ref_arg_pass_run_on_module(module.get());
    if (domain_id == 0u && environment_flag_enabled("LUISA_CORO_PROFILE_COMPILATION")) {
        LUISA_INFO("Coroutine ordinary callable reference promotion: "
                   "promoted_ref_args={}.",
                   promoted_ref_args.promoted_ref_arg_count);
    }
    if (domain_id == 0u) {
        profiler.checkpoint("ordinary callable reference promotion");
    }
    auto call_info = xir::coro_call_pass_run_on_function(coro_func, token_allocator);
    if (domain_id == 0u) {
        profiler.checkpoint("shared callable lowering");
    }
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

    // Lowering a suspending call binds the caller's real storage to the
    // remaining ordinary calls. Only now can some read-only references be
    // proven disjoint from all writable arguments. Expose the loads before
    // replay and capture analysis choose per-lane storage.
    if (call_info.callable_count != 0u) {
        auto extra = xir::promote_ref_arg_pass_run_on_module(module.get());
        if (domain_id == 0u && environment_flag_enabled("LUISA_CORO_PROFILE_COMPILATION")) {
            LUISA_INFO("Coroutine post-lowering reference promotion: promoted_ref_args={}.",
                       extra.promoted_ref_arg_count);
        }
    }

    // Keep task bodies in their parent CFG for expression simplification,
    // dead-use removal, projection and replay. Form capture slots only from
    // the surviving accesses. The per-domain pipeline below cleans up the
    // generated unpack/pack code before layout and splitting.
    auto has_tasks = [&]() noexcept {
        for (auto *bb : coro_func->definition()->basic_blocks()) {
            if (bb->is_terminated() && bb->terminator()->isa<xir::SpawnInst>()) { return true; }
        }
        return false;
    };
    // Snapshot names after coroutine calls have been lowered, not at the
    // DSL recording site. A nested task has no domain here until extraction.
    luisa::unordered_map<uint32_t, luisa::string> source_cuts;
    auto remember_cuts = [&](bool before_extraction) noexcept {
        luisa::unordered_set<const xir::BasicBlock *> children;
        if (before_extraction) {
            auto regions = xir::collect_task_regions(coro_func->definition());
            LUISA_ASSERT(regions.succeeded(), "Invalid coroutine task group: {}", regions.error);
            for (auto &&region : regions.groups) {
                for (auto &&task : region.tasks) {
                    for (auto *block : task) { children.emplace(block); }
                }
            }
        }
        for (auto *bb : coro_func->definition()->basic_blocks()) {
            if (!bb->is_terminated() || !bb->terminator()->isa<xir::CoroSuspendInst>() ||
                children.contains(bb)) { continue; }
            auto *cut = static_cast<xir::CoroSuspendInst *>(bb->terminator());
            if (!cut->name().empty()) { source_cuts.try_emplace(cut->token(), cut->name()); }
        }
    };
    if (has_tasks()) {
        remember_cuts(true);
        auto prepare = create_coro_pre_distill_pipeline(coro_func, true);
        auto stats = prepare.run(module.get());
        if (domain_id == 0u) {
            stats.log("Coroutine task preparation");
            profiler.checkpoint("task input replay");
        }
        if (verify_intermediate_xir) {
            verify_coro_xir_or_error(module.get(), "task input replay");
        }
    }
    auto spawn_lowering = coro_spawn_lower_domain_sites(
        module.get(), coro_func, top_root_arguments,
        token_allocator, nested_pass_verification_transaction,
        verify_intermediate_xir, fuse_tasks, next_site_global_id);
    nested_pass_boundary_verifier_count +=
        spawn_lowering.nested_pass_boundary_verifier_count;
    call_info.callable_count += spawn_lowering.extra_coro_call_count;
    // Inline tasks now belong to this domain. Separate children will
    // collect their own cuts when compiling their extracted regions.
    remember_cuts(false);

    auto ordinary_callable_snapshots =
        verify_coro_pass_domain_enabled() ?
            snapshot_ordinary_callables(module.get(), coro_func) :
            luisa::vector<OrdinaryCallableSnapshot>{};
    if (domain_id == 0u) {
        profiler.checkpoint("pass-domain snapshot");
        profiler.checkpoint("source destructuring");
    }
    auto pre_distill_pipeline =
        create_coro_pre_distill_pipeline(coro_func);
    auto pre_distill_stats = pre_distill_pipeline.run(module.get());
    if (!ordinary_callable_snapshots.empty()) {
        verify_ordinary_callables_unchanged(
            ordinary_callable_snapshots, "pre-distill optimization");
    }
    if (call_info.callable_count != 0u) {
        xir::coro_call_demote_cross_block_values(coro_func);
    }
    coro_spawn_rematerialize_cross_block_shared_reads(coro_func);
    if (domain_id == 0u) {
        pre_distill_stats.log("Coroutine pre-distill optimization");
        profiler.checkpoint("pre-distill optimization");
    }
    if (verify_intermediate_xir) {
        verify_coro_xir_or_error(module.get(), "pre-distill optimization");
        if (domain_id == 0u) {
            profiler.checkpoint("intermediate verification");
        }
    }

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
    // Replay can remove an admission entirely. Predicate analysis can
    // also prove a still-present admission infeasible across a suspension.
    // Use the same certificate as the split pass and keep resolution of
    // every remaining site strict, including the parent's own join.
    auto &sites = spawn_lowering.sites;
    luisa::vector<coro::CoroGraph::EliminatedSuspend> eliminated;
    if (!sites.empty() || !source_cuts.empty()) {
        luisa::unordered_set<uint32_t> suspend_tokens;
        for (auto *bb : coro_func->definition()->basic_blocks()) {
            if (bb->is_terminated() && bb->terminator()->isa<xir::CoroSuspendInst>()) {
                suspend_tokens.emplace(static_cast<xir::CoroSuspendInst *>(bb->terminator())->token());
            }
        }
        for (auto token : cfg.unreachable_resume_tokens) { suspend_tokens.erase(token); }
        // Only record a cut removed from XIR or proven unreachable by
        // distillation. A missing node for a surviving token is never excused.
        for (auto &&[token, name] : source_cuts) {
            if (!suspend_tokens.contains(token)) {
                eliminated.emplace_back(coro::CoroGraph::EliminatedSuspend{0u, name});
            }
        }
        std::sort(eliminated.begin(), eliminated.end(), [](auto &&a, auto &&b) noexcept {
            return a.name < b.name;
        });
        eliminated.erase(std::unique(eliminated.begin(), eliminated.end(), [](auto &&a, auto &&b) noexcept {
                             return a.name == b.name;
                         }),
                         eliminated.end());
        auto removed = [&](const auto &site) noexcept {
            if (suspend_tokens.contains(site.spawn_token)) { return false; }
            LUISA_ASSERT(!site.has_stolen_job || !suspend_tokens.contains(site.join_token),
                         "Coroutine join for site {} survived its admission.", site.site_index);
            return true;
        };
        sites.erase(std::remove_if(sites.begin(), sites.end(), removed), sites.end());
    }
    coro_spawn_resolve_domain_slots(spawn_lowering, owner_job_plan, cfg);
    if (domain_id == 0u) { profiler.checkpoint("CFG distillation"); }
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
    if (domain_id == 0u) { profiler.checkpoint("frame layout"); }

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
    if (domain_id == 0u) { profiler.checkpoint("coroutine splitting"); }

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
    if (domain_id == 0u) { profiler.checkpoint("continuation materialization"); }

    domain.frame_desc.from_materialize_info(materialize_info);
    if (domain_id == 0u) { profiler.checkpoint("frame metadata"); }

    LUISA_ASSERT(
        coro_func->use_list().empty(),
        "Coroutine source function still has {} IR user(s) after materialization.",
        coro_func->use_list().count_size());
    auto source_coroutine_owner = coro_func->remove_self();
    LUISA_ASSERT(
        source_coroutine_owner != nullptr,
        "Coroutine source function was not linked in its module.");
    if (domain_id == 0u) { profiler.checkpoint("source detachment"); }

    (void)xir::coro_reg2mem_pass_run_on_split(split_info);
    if (!ordinary_callable_snapshots.empty()) {
        verify_ordinary_callables_unchanged(
            ordinary_callable_snapshots, "coroutine reg2mem");
    }
    if (domain_id == 0u) { profiler.checkpoint("coroutine frame spilling"); }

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
    if (domain_id == 0u) { profiler.checkpoint("continuation destructuring"); }
    if (call_info.callable_count != 0u) {
        for (auto &subroutine : split_info.subroutines) {
            xir::coro_call_structure_continuation(subroutine.callable);
            (void)xir::dce_pass_run_on_function(subroutine.callable);
        }
        verify_coro_xir_or_error(module.get(), "shared continuation dispatch");
    }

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
    if (domain_id == 0u) { profiler.checkpoint("irreducible-CFG lowering"); }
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
    if (domain_id == 0u) {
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
    }
    auto argument_projection_info =
        project_coroutine_continuation_arguments(
            split_info, top_root_arguments.size());
    if (domain_id == 0u) {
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
    }
    if (!ordinary_callable_snapshots.empty()) {
        verify_ordinary_callables_unchanged(
            ordinary_callable_snapshots, "continuation normalization");
        if (domain_id == 0u) { profiler.checkpoint("pass-domain verification"); }
    }

    domain.graph = coro::CoroGraph::from_module(
        *module, materialize_info, cfg, split_info, std::move(eliminated));
    domain.graph.set_call_graph(std::move(call_info.graph));
    if (domain_id == 0u) { profiler.checkpoint("graph transport metadata"); }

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

    domain.continuation_definitions.reserve(subroutines_by_scope.size());
    domain.trigger_tokens.reserve(subroutines_by_scope.size());
    domain.subroutine_source_argument_indices.reserve(subroutines_by_scope.size());
    for (size_t scope_index = 0u;
         scope_index < subroutines_by_scope.size(); ++scope_index) {
        auto *subroutine = subroutines_by_scope[scope_index];
        LUISA_ASSERT(
            subroutine != nullptr,
            "Coroutine lowering did not materialize distilled scope {}.",
            scope_index);
        LUISA_ASSERT(
            domain.graph.node(scope_index).token ==
                subroutine->trigger_token,
            "Coroutine graph/callable token mismatch at scope {}.",
            scope_index);
        domain.continuation_definitions.emplace_back(subroutine->callable);
        domain.trigger_tokens.emplace_back(subroutine->trigger_token);
        domain.subroutine_source_argument_indices.emplace_back(
            subroutine->source_argument_indices);
    }
    domain.call_info = std::move(call_info);
    domain.split_info = std::move(split_info);
    domain.spawn_lowering = std::move(spawn_lowering);
    domain.module = std::move(module);
    return domain;
}

}// namespace

const char *coro_workgroup_violation(Function root) noexcept {
    // Inspect the recorded functions once, including calls inside async
    // bodies. Scheduler implementation kernels have their own physical
    // workgroup contract and never enter this check.
    luisa::unordered_set<const FunctionBuilder *> seen;
    auto visit = [&](auto &&self, Function fn) noexcept -> const char * {
        if (!fn.shared_variables().empty()) { return "workgroup shared storage"; }
        auto ops = fn.direct_builtin_callables();
        if (ops.test(CallOp::SYNCHRONIZE_SUBGROUP)) { return "sync_subgroup"; }
        if (ops.test(CallOp::QUAD_READ_LANE_AT) ||
            ops.test(CallOp::QUAD_SWAP_X) ||
            ops.test(CallOp::QUAD_SWAP_Y) ||
            ops.test(CallOp::QUAD_SWAP_DIAGONAL) ||
            ops.test(CallOp::QUAD_ALL) ||
            ops.test(CallOp::QUAD_ANY) ||
            ops.test(CallOp::DDX) ||
            ops.test(CallOp::DDY)) { return "quad operation"; }
        if (ops.uses_cluster_launch_control()) { return "cluster synchronization"; }
        if (ops.test(CallOp::SYNCHRONIZE_BLOCK)) { return "sync_block"; }
        if (ops.test(CallOp::SPLIT_BARRIER_ARRIVE)) { return "split_barrier_arrive"; }
        if (ops.test(CallOp::SPLIT_BARRIER_WAIT)) { return "split_barrier_wait"; }
        if (ops.test(CallOp::CUDA_SET_MAX_NREG)) { return "set_max_nreg"; }
        for (const auto &callee : fn.custom_callables()) {
            if (seen.emplace(callee.get()).second) {
                if (auto *error = self(self, callee->function())) { return error; }
            }
        }
        return nullptr;
    };
    return visit(visit, root);
}

CoroutineCompileResult compile_coroutine_pipeline(
    const luisa::shared_ptr<const FunctionBuilder> &builder) {

    CoroutineCompileResult result{};
    CoroutineCompilePhaseProfiler profiler;

    auto ast_func = Function{builder.get()};
    if (auto *error = coro_workgroup_violation(ast_func)) {
        LUISA_ERROR_WITH_LOCATION(
            "Coroutine cannot use {}. A continuation has no fixed workgroup.", error);
    }
    // Keep the diagnostic policy and the disk cache key identical for all
    // domains even if a subsequent compilation changes its configuration.
    const bool fuse_tasks = !environment_flag_enabled("LUISA_CORO_DISABLE_TASK_FUSION");
    auto cache_lookup = coro_compile_cache_try_load(*builder, result, fuse_tasks);
    if (cache_lookup.hit) {
        profiler.checkpoint("disk cache load");
        profiler.finish();
        return result;
    }

    xir::AST2XIRConfig config{};
    auto *translation = xir::ast_to_xir_translate_begin(config);
    auto *coro_func = xir::ast_to_xir_translate_add_function(
        translation, ast_func);
    auto root_module = xir::ast_to_xir_translate_finalize(translation);
    LUISA_ASSERT(root_module != nullptr,
                 "Coroutine compilation failed: AST->XIR translation returned null module");
    LUISA_ASSERT(
        coro_func != nullptr && coro_func->definition() != nullptr &&
            coro_func->parent_module() == root_module.get(),
        "Coroutine compilation failed: AST->XIR translation lost root-function provenance.");
    profiler.checkpoint("AST-to-XIR translation");
    auto verification_transaction =
        xir::begin_xir_pass_verification_transaction(
            root_module.get());
    ++result.boundary_verifier_count;
    profiler.checkpoint("input verification");
    profiler.checkpoint("coroutine root provenance");
    const auto verify_intermediate_xir =
        verify_intermediate_xir_enabled();
    auto *nested_pass_verification_transaction =
        verify_intermediate_xir ? nullptr :
                                  &verification_transaction;
    size_t nested_pass_boundary_verifier_count = 0u;

    luisa::vector<TopRootArgumentSpec> top_root_arguments;
    top_root_arguments.reserve(coro_func->arguments().count_size());
    for (auto *arg : coro_func->arguments()) {
        top_root_arguments.emplace_back(TopRootArgumentSpec{
            .type = arg->type(),
            .is_reference = arg->is_reference(),
            .name = arg->name().has_value() ? luisa::string{*arg->name()} : luisa::string{}});
    }

    xir::CoroTokenAllocator token_allocator;
    size_t next_site_global_id = 0u;

    luisa::vector<CompiledCoroDomainData> domains;
    domains.emplace_back(compile_single_domain_coro_xir(
        0u, 0u, 0u,
        std::move(root_module), coro_func,
        nullptr,
        top_root_arguments,
        token_allocator,
        nested_pass_verification_transaction,
        verify_intermediate_xir,
        fuse_tasks, next_site_global_id,
        nested_pass_boundary_verifier_count,
        profiler));

    // Recursively compile child $async domains in BFS order.
    for (size_t di = 0u; di < domains.size(); ++di) {
        const size_t parent_depth = domains[di].depth;
        const size_t num_sites = domains[di].spawn_lowering.sites.size();
        for (size_t si = 0u; si < num_sites; ++si) {
            const size_t num_jobs = domains[di].spawn_lowering.sites[si].jobs.size();
            for (size_t ji = 0u; ji < num_jobs; ++ji) {
                const size_t child_domain_id = domains.size();
                auto &jp = domains[di].spawn_lowering.sites[si].jobs[ji];
                jp.child_domain_id = child_domain_id;
                auto child_mod = std::move(jp.child_module);
                auto *child_root = jp.child_root;
                auto child_tx = xir::begin_xir_pass_verification_transaction(child_mod.get());
                size_t child_nested_verifiers = 0u;
                auto child_domain = compile_single_domain_coro_xir(
                    child_domain_id, parent_depth + 1u, di,
                    std::move(child_mod), child_root,
                    &jp,
                    top_root_arguments,
                    token_allocator,
                    verify_intermediate_xir ? nullptr : &child_tx,
                    verify_intermediate_xir,
                    fuse_tasks, next_site_global_id,
                    child_nested_verifiers,
                    profiler);
                auto child_v = child_tx.verify_output({
                    .require_no_phi = true,
                    .require_canonical_break_continue_targets = true});
                LUISA_ASSERT(
                    child_v.errors.empty(),
                    "Child domain {} XIR verification failed ({} errors): {}",
                    child_domain_id, child_v.errors.size(),
                    child_v.errors.front().message);
                nested_pass_boundary_verifier_count += child_nested_verifiers;
                domains.emplace_back(std::move(child_domain));
            }
        }
    }

    luisa::unique_ptr<xir::Module> module;
    luisa::vector<const xir::FunctionDefinition *> continuation_definitions;
    if (domains.size() == 1u) {
        module = std::move(domains[0].module);
        result.graph = std::move(domains[0].graph);
        result.frame_desc = std::move(domains[0].frame_desc);
        continuation_definitions = std::move(domains[0].continuation_definitions);
        result.trigger_tokens = std::move(domains[0].trigger_tokens);
        result.subroutine_source_argument_indices =
            std::move(domains[0].subroutine_source_argument_indices);
    } else {
        auto merged = coro_spawn_finalize_and_merge(domains, token_allocator);
        module = std::move(domains[0].module);
        result.graph = std::move(merged.graph);
        result.frame_desc = std::move(domains[0].frame_desc);
        result.trigger_tokens = std::move(merged.trigger_tokens);
        result.subroutine_source_argument_indices =
            std::move(merged.subroutine_source_argument_indices);
        continuation_definitions = std::move(domains[0].continuation_definitions);
        for (size_t d = 1u; d < domains.size(); ++d) {
            coro_spawn_clone_domain_continuations_into_root_module(
                module.get(), domains[d], continuation_definitions);
        }
        LUISA_ASSERT(
            continuation_definitions.size() == result.graph.node_count() &&
                result.trigger_tokens.size() == result.graph.node_count() &&
                result.subroutine_source_argument_indices.size() == result.graph.node_count(),
            "Merged multi-domain CoroGraph node count mismatch ({} defs vs {} nodes).",
            continuation_definitions.size(), result.graph.node_count());
    }

    result.subroutines.reserve(result.graph.node_count());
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
        continuation_asts.size() == result.graph.node_count(),
        "Coroutine XIR->AST batch translation returned {} AST(s) for {} scope(s).",
        continuation_asts.size(), result.graph.node_count());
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
        coro_compile_cache_store(cache_lookup.key_hi, cache_lookup.key_lo, result);
        profiler.checkpoint("disk cache store");
    }
    profiler.finish();

    return result;
}

}// namespace luisa::compute::detail
