#include <luisa/core/clock.h>
#include <luisa/core/logging.h>
#include <luisa/xir/passes/pass_pipeline.h>
#include <luisa/xir/passes/early_cse.h>
#include <luisa/xir/passes/dce.h>
#include <luisa/xir/passes/local_store_forward.h>
#include <luisa/xir/passes/local_load_elimination.h>
#include <luisa/xir/passes/algebraic_simplify.h>
#include <luisa/xir/passes/inst_combine.h>
#include <luisa/xir/passes/fast_math_simplify.h>
#include <luisa/xir/passes/const_fold.h>
#include <luisa/xir/passes/promote_ref_arg.h>
#include <luisa/xir/passes/arg_promotion.h>
#include <luisa/xir/passes/ipsccp.h>
#include <luisa/xir/passes/func_specialization.h>
#include <luisa/xir/passes/sroa.h>
#include <luisa/xir/passes/dead_store_elimination.h>
#include <luisa/xir/passes/sccp.h>
#include <luisa/xir/passes/gvn.h>
#include <luisa/xir/passes/phi_cleanup.h>
#include <luisa/xir/passes/fuse_consecutive_buffer_reads.h>
#include <luisa/xir/passes/load_store_vectorizer.h>
#include <luisa/xir/passes/if_conversion.h>
#include <luisa/xir/passes/licm.h>
#include <luisa/xir/passes/indvar_simplify.h>
#include <luisa/xir/passes/loop_deletion.h>
#include <luisa/xir/passes/hoist_constant_array.h>
#include <luisa/xir/passes/loop_fusion.h>
#include <luisa/xir/passes/loop_vectorization.h>
#include <luisa/xir/passes/slp_vectorization.h>
#include <luisa/xir/passes/vector_combine.h>
#include <luisa/xir/passes/trace_gep.h>
#include <luisa/xir/passes/defer_local_aggregate_load.h>
#include <luisa/xir/passes/simplify_libcalls.h>
#include <luisa/xir/passes/select_factor.h>
#include <luisa/xir/passes/reassociate.h>
#include <luisa/xir/passes/nary_reassociate.h>
#include <luisa/xir/passes/separate_const_offset_from_gep.h>
#include <luisa/xir/passes/slsr.h>
#include <luisa/xir/passes/cvp.h>
#include <luisa/xir/passes/assume_simplify.h>
#include <luisa/xir/passes/constraint_elimination.h>
#include <luisa/xir/passes/bdce.h>
#include <luisa/xir/passes/div_rem_pairs.h>
#include <luisa/xir/passes/loop_rotation.h>
#include <luisa/xir/passes/loop_unswitch.h>
#include <luisa/xir/passes/loop_sink.h>
#include <luisa/xir/passes/loop_predication.h>
#include <luisa/xir/passes/loop_idiom.h>
#include <luisa/xir/passes/loop_versioning_licm.h>
#include <luisa/xir/passes/loop_nest_opts.h>
#include <luisa/xir/passes/loop_simplify.h>
#include <luisa/xir/passes/lcssa.h>
#include <luisa/xir/passes/loop_unroll.h>
#include <luisa/xir/passes/loop_strength_reduce.h>
#include <luisa/xir/passes/mem2reg.h>
#include <luisa/xir/passes/simplify_cfg.h>
#include <luisa/xir/passes/memcpy_opt.h>
#include <luisa/xir/passes/merged_load_store_motion.h>
#include <luisa/xir/passes/gvn_hoist_sink.h>
#include <luisa/xir/passes/adce.h>
#include <luisa/xir/passes/jump_threading.h>
#include <luisa/xir/passes/speculative_execution.h>

#include <cstdlib>

namespace luisa::compute::xir {

namespace {

[[nodiscard]] bool trace_passes_enabled() noexcept {
    static const auto enabled = []() noexcept {
        if (auto value = std::getenv("LUISA_XIR_TRACE_PASSES")) {
            return luisa::string_view{value} == "1";
        }
        return false;
    }();
    return enabled;
}

}// namespace

void PassReport::set(luisa::string_view key, uint64_t value) noexcept {
    for (auto &e : _entries) {
        if (e.key == key) {
            e.value = value;
            return;
        }
    }
    _entries.emplace_back(Entry{.key = luisa::string{key}, .value = value});
}

void PassReport::merge_max(const PassReport &other) noexcept {
    for (auto &o : other._entries) {
        bool found = false;
        for (auto &e : _entries) {
            if (e.key == o.key) {
                e.value = std::max(e.value, o.value);
                found = true;
                break;
            }
        }
        if (!found) { _entries.emplace_back(o); }
    }
}

void PassReport::merge_sum(const PassReport &other) noexcept {
    for (auto &o : other._entries) {
        bool found = false;
        for (auto &e : _entries) {
            if (e.key == o.key) {
                e.value += o.value;
                found = true;
                break;
            }
        }
        if (!found) { _entries.emplace_back(o); }
    }
}

PassPipeline &PassPipeline::add(luisa::string name,
                                luisa::move_only_function<bool(Module *, PassReport &)> pass) noexcept {
    _entries.emplace_back(Entry{
        .name = std::move(name),
        .run = std::move(pass),
        .max_iterations = 1u,
        .is_group = false,
        .requires_convergence = false,
        .children = {},
    });
    return *this;
}

PassPipeline &PassPipeline::add_fixed_point(luisa::string name,
                                            PassPipeline sub,
                                            uint32_t max_iterations) noexcept {
    _entries.emplace_back(Entry{
        .name = std::move(name),
        .run = {},
        .max_iterations = max_iterations,
        .is_group = true,
        .requires_convergence = true,
        .children = std::move(sub._entries),
    });
    return *this;
}

PassPipeline &PassPipeline::add_sequence(
    luisa::string name, PassPipeline sub) noexcept {
    _entries.emplace_back(Entry{
        .name = std::move(name),
        .run = {},
        .max_iterations = 1u,
        .is_group = true,
        .requires_convergence = false,
        .children = std::move(sub._entries),
    });
    return *this;
}

void PassPipeline::_merge_record(Stats::Record &record,
                                 const Stats::Record &other) noexcept {
    LUISA_ASSERT(record.name == other.name &&
                     record.children.size() == other.children.size(),
                 "Pass pipeline group shape changed while running.");
    record.invocations += other.invocations;
    record.elapsed_ms += other.elapsed_ms;
    record.changed |= other.changed;
    record.converged &= other.converged;
    record.iteration_limit_reached |=
        other.iteration_limit_reached;
    record.report.merge_sum(other.report);
    for (size_t i = 0u; i < other.children.size(); ++i) {
        _merge_record(record.children[i], other.children[i]);
    }
}

PassPipeline::Stats::Record PassPipeline::_run_entry(const Entry &entry,
                                                      Module *module,
                                                      const Observer *observer) noexcept {
    if (trace_passes_enabled()) {
        LUISA_VERBOSE("Starting XIR pass '{}'.", entry.name);
    }
    if (!entry.is_group) {
        if (observer != nullptr && observer->before_pass) {
            observer->before_pass(entry.name, module);
        }
        luisa::Clock clock;
        PassReport report;
        auto changed = entry.run(module, report);
        auto elapsed_ms = clock.toc();
        if (observer != nullptr && observer->after_pass) {
            observer->after_pass(entry.name, module, elapsed_ms, changed);
        }
        auto record = Stats::Record{
            .name = entry.name,
            .invocations = 1u,
            .elapsed_ms = elapsed_ms,
            .changed = changed,
            .converged = true,
            .iteration_limit_reached = false,
            .report = std::move(report),
            .children = {},
        };
        if (trace_passes_enabled()) {
            LUISA_VERBOSE(
                "Completed XIR pass '{}' in {:.2f} ms{}.",
                entry.name,
                record.elapsed_ms,
                record.changed ? " (changed)" : "");
        }
        return record;
    }
    Stats::Record record{
        .name = entry.name,
        .invocations = 0u,
        .elapsed_ms = 0.0,
        .changed = false,
        .converged = false,
        .iteration_limit_reached = false,
        .report = {},
        .children = {},
    };
    record.children.reserve(entry.children.size());
    luisa::Clock clock;
    for (uint32_t iteration = 0u; iteration < entry.max_iterations; ++iteration) {
        auto any_changed = false;
        for (size_t i = 0u; i < entry.children.size(); ++i) {
            auto child = _run_entry(entry.children[i], module, observer);
            any_changed |= child.changed;
            if (iteration == 0u) {
                record.children.emplace_back(std::move(child));
            } else {
                _merge_record(record.children[i], child);
            }
        }
        record.invocations++;
        // A group represents the union of the changes made by its children,
        // irrespective of whether it is a one-shot sequence or a fixed point.
        record.changed |= any_changed;
        if (!entry.requires_convergence) {
            record.converged = true;
            break;
        }
        if (!any_changed) {
            record.converged = true;
            break;
        }
    }
    record.iteration_limit_reached =
        entry.requires_convergence && !record.converged;
    record.elapsed_ms = clock.toc();
    if (trace_passes_enabled()) {
        LUISA_VERBOSE(
            "Completed XIR pass group '{}' in {:.2f} ms "
            "after {} iteration(s){}.",
            entry.name,
            record.elapsed_ms,
            record.invocations,
            record.iteration_limit_reached ?
                " (iteration limit reached)" :
                "");
    }
    return record;
}

void PassPipeline::_run_entries(luisa::span<const Entry> entries,
                                Module *module, Stats &stats,
                                const Observer *observer) noexcept {
    for (auto &entry : entries) {
        stats.records.emplace_back(_run_entry(entry, module, observer));
    }
}

PassPipeline::Stats PassPipeline::run(Module *module, const Observer *observer) const noexcept {
    Stats stats;
    stats.records.reserve(_entries.size());
    luisa::Clock total_clock;
    _run_entries(_entries, module, stats, observer);
    stats.total_ms = total_clock.toc();
    return stats;
}

namespace detail {

static void log_records(luisa::span<const PassPipeline::Stats::Record> records,
                        uint32_t depth) noexcept {
    for (auto &rec : records) {
        luisa::string indent(depth * 2u, ' ');
        if (rec.children.empty()) {
            LUISA_VERBOSE("{}[{:6.2f} ms] {} {}",
                          indent, rec.elapsed_ms, rec.name,
                          rec.changed ? "(changed)" : "");
        } else {
            LUISA_VERBOSE("{}[{:6.2f} ms] {} (x{}) {}",
                          indent, rec.elapsed_ms, rec.name,
                          rec.invocations,
                          rec.iteration_limit_reached ?
                              "(iteration limit reached)" :
                              "(converged)");
        }
        for (auto &e : rec.report.entries()) {
            if (e.value > 0u) {
                LUISA_VERBOSE("{}  {}: {}", indent, e.key, e.value);
            }
        }
        if (!rec.children.empty()) {
            log_records(rec.children, depth + 1u);
        }
    }
}

}// namespace detail

void PassPipeline::Stats::log(luisa::string_view pipeline_name) const noexcept {
    if (pipeline_name.empty()) {
        LUISA_VERBOSE("PassPipeline stats ({:.2f} ms total):", total_ms);
    } else {
        LUISA_VERBOSE("PassPipeline '{}' ({:.2f} ms total):", pipeline_name, total_ms);
    }
    detail::log_records(records, 1u);
}

namespace {

void add_trace_gep(PassPipeline &p) noexcept {
    p.add("trace-gep", [](Module *m, PassReport &r) {
        auto i = trace_gep_pass_run_on_module(m);
        r.set("traced_gep", i.traced_gep_count);
        r.set("removed_noop_gep", i.removed_noop_gep_count);
        return i.changed();
    });
}

void add_defer_local_aggregate_load(PassPipeline &p) noexcept {
    p.add("defer-local-aggregate-load", [](Module *m, PassReport &r) {
        auto i = defer_local_aggregate_load_pass_run_on_module(m, &r);
        return i.changed();
    });
}

void add_licm(PassPipeline &p, LICMOptions options = {}) noexcept {
    p.add("licm", [options](Module *m, PassReport &r) {
        auto i = licm_pass_run_on_module(m, options, &r);
        return i.changed();
    });
}

void add_early_cse(PassPipeline &p) noexcept {
    p.add("early-cse", [](Module *m, PassReport &r) {
        auto i = early_cse_pass_run_on_module(m, &r);
        return i.eliminated_inst_count > 0u;
    });
}

void add_local_store_forward(PassPipeline &p) noexcept {
    p.add("local-store-forward", [](Module *m, PassReport &r) {
        auto i = local_store_forward_pass_run_on_module(m, &r);
        return i.removed_load_count > 0u;
    });
}

void add_local_load_elimination(PassPipeline &p) noexcept {
    p.add("local-load-elimination", [](Module *m, PassReport &r) {
        auto i = local_load_elimination_pass_run_on_module(m, &r);
        return i.removed_load_count > 0u;
    });
}

void add_algebraic_simplify(PassPipeline &p,
                            AlgebraicSimplifyOptions options) noexcept {
    p.add("algebraic-simplify", [options](Module *m, PassReport &r) {
        auto i = algebraic_simplify_pass_run_on_module(m, options, &r);
        return i.simplified_inst_count > 0u;
    });
}

void add_inst_combine(PassPipeline &p, InstCombineOptions options,
                      const char *name = "inst-combine") noexcept {
    p.add(name, [options](Module *m, PassReport &r) {
        auto i = inst_combine_pass_run_on_module(m, options, &r);
        return i.changed();
    });
}

void add_simplify_libcalls(PassPipeline &p) noexcept {
    p.add("simplify-libcalls", [](Module *m, PassReport &r) {
        auto i = simplify_libcalls_pass_run_on_module(m, &r);
        return i.simplified_count > 0u;
    });
}

void add_const_fold(PassPipeline &p) noexcept {
    p.add("const-fold", [](Module *m, PassReport &r) {
        auto i = const_fold_pass_run_on_module(m, &r);
        return i.folded_inst_count > 0u;
    });
}

void add_fast_math_simplify(PassPipeline &p,
                            FastMathSimplifyOptions options) noexcept {
    p.add("fast-math-simplify", [options](Module *m, PassReport &r) {
        auto i = fast_math_simplify_pass_run_on_module(m, options, &r);
        return i.changed();
    });
}

void add_select_factor(PassPipeline &p) noexcept {
    p.add("select-factor", [](Module *m, PassReport &r) {
        auto i = select_factor_pass_run_on_module(m, &r);
        return i.factored_select_count > 0u;
    });
}

void add_hoist_constant_array(PassPipeline &p) noexcept {
    p.add("hoist-constant-array", [](Module *m, PassReport &r) {
        auto i = hoist_constant_array_pass_run_on_module(m, &r);
        return i.changed();
    });
}

void add_loop_deletion(PassPipeline &p) noexcept {
    p.add("loop-deletion", [](Module *m, PassReport &r) {
        auto i = loop_deletion_pass_run_on_module(m, &r);
        return i.changed();
    });
}

void add_promote_ref_arg(PassPipeline &p) noexcept {
    p.add("promote-ref-arg", [](Module *m, PassReport &r) {
        auto i = promote_ref_arg_pass_run_on_module(m, &r);
        return i.promoted_ref_arg_count > 0u;
    });
}

void add_arg_promotion(PassPipeline &p) noexcept {
    p.add("arg-promotion", [](Module *m, PassReport &r) {
        auto i = arg_promotion_pass_run_on_module(m, {}, &r);
        return i.changed();
    });
}

void add_ipsccp(PassPipeline &p) noexcept {
    p.add("ipsccp", [](Module *m, PassReport &r) {
        auto i = ipsccp_pass_run_on_module(m, &r);
        return i.changed();
    });
}

void add_func_specialization(PassPipeline &p) noexcept {
    p.add("func-specialization", [](Module *m, PassReport &r) {
        auto i = func_specialization_pass_run_on_module(m, {}, &r);
        return i.changed();
    });
}

void add_sroa(PassPipeline &p) noexcept {
    p.add("sroa", [](Module *m, PassReport &r) {
        auto i = sroa_pass_run_on_module(m, {}, &r);
        return i.changed();
    });
}

void add_dead_store_elimination(PassPipeline &p) noexcept {
    p.add("dead-store-elimination", [](Module *m, PassReport &r) {
        auto i = dead_store_elimination_pass_run_on_module(m, &r);
        return i.eliminated_store_count > 0u;
    });
}

void add_dce(PassPipeline &p) noexcept {
    p.add("dce", [](Module *m, PassReport &r) {
        auto i = dce_pass_run_on_module(m, &r);
        return i.changed();
    });
}

void add_sccp(PassPipeline &p) noexcept {
    p.add("sccp", [](Module *m, PassReport &r) {
        auto i = sccp_pass_run_on_module(m, &r);
        return i.changed();
    });
}

void add_bdce(PassPipeline &p) noexcept {
    p.add("bdce", [](Module *m, PassReport &r) {
        auto i = bdce_pass_run_on_module(m, &r);
        return i.changed();
    });
}

void add_cvp(PassPipeline &p) noexcept {
    p.add("cvp", [](Module *m, PassReport &r) {
        auto i = cvp_pass_run_on_module(m, &r);
        return i.replaced_inst_count > 0u;
    });
}

void add_assume_simplify(
    PassPipeline &p, AssumeSimplifyOptions options = {},
    const char *name = "assume-simplify") noexcept {
    p.add(name, [options](Module *m, PassReport &r) {
        auto i = assume_simplify_pass_run_on_module(m, options, &r);
        return i.changed();
    });
}

void add_constraint_elimination(
    PassPipeline &p,
    ConstraintEliminationOptions options = {}) noexcept {
    p.add("constraint-elimination",
          [options](Module *m, PassReport &r) {
              auto i = constraint_elimination_pass_run_on_module(
                  m, options, &r);
              return i.changed();
          });
}

void add_div_rem_pairs(PassPipeline &p) noexcept {
    p.add("div-rem-pairs", [](Module *m, PassReport &r) {
        auto i = div_rem_pairs_pass_run_on_module(m, &r);
        return i.merged_pair_count > 0u;
    });
}

void add_reassociate(PassPipeline &p,
                     ReassociateOptions options = {}) noexcept {
    p.add("reassociate", [options](Module *m, PassReport &r) {
        auto i = reassociate_pass_run_on_module(m, options, &r);
        return i.reassociated_inst_count > 0u;
    });
}

void add_separate_const_offset_from_gep(PassPipeline &p) noexcept {
    p.add("separate-const-offset-from-gep", [](Module *m, PassReport &r) {
        auto i = separate_const_offset_from_gep_pass_run_on_module(m, &r);
        return i.changed();
    });
}

void add_slsr(PassPipeline &p,
              SLSROptions options = {}) noexcept {
    p.add("slsr", [options](Module *m, PassReport &r) {
        auto i = slsr_pass_run_on_module(m, options, &r);
        return i.changed();
    });
}

void add_nary_reassociate(PassPipeline &p,
                          NaryReassociateOptions options = {}) noexcept {
    p.add("nary-reassociate", [options](Module *m, PassReport &r) {
        auto i = nary_reassociate_pass_run_on_module(m, options, &r);
        return i.changed();
    });
}

void add_indvar_simplify(PassPipeline &p,
                         IndVarSimplifyOptions options = {}) noexcept {
    p.add("indvar-simplify", [options](Module *m, PassReport &r) {
        auto i = indvar_simplify_pass_run_on_module(m, options, &r);
        return i.changed();
    });
}

void add_loop_rotation(PassPipeline &p) noexcept {
    p.add("loop-rotation", [](Module *m, PassReport &r) {
        auto i = loop_rotation_pass_run_on_module(m, &r);
        return i.rotated_loop_count > 0u;
    });
}

void add_loop_simplify(PassPipeline &p) noexcept {
    p.add("loop-simplify", [](Module *m, PassReport &r) {
        auto i = loop_simplify_pass_run_on_module(m, &r);
        return i.changed();
    });
}

void add_lcssa(PassPipeline &p) noexcept {
    p.add("lcssa", [](Module *m, PassReport &r) {
        auto i = lcssa_pass_run_on_module(m, &r);
        return i.changed();
    });
}

void add_loop_unroll(PassPipeline &p, LoopUnrollOptions options = {}) noexcept {
    p.add("loop-unroll", [options](Module *m, PassReport &r) {
        auto i = loop_unroll_pass_run_on_module(m, options, &r);
        return i.changed();
    });
}

void add_loop_strength_reduce(PassPipeline &p) noexcept {
    p.add("loop-strength-reduce", [](Module *m, PassReport &r) {
        auto i = loop_strength_reduce_pass_run_on_module(m, {}, &r);
        return i.changed();
    });
}

void add_mem2reg(PassPipeline &p) noexcept {
    p.add("mem2reg", [](Module *m, PassReport &r) {
        auto i = mem2reg_pass_run_on_module(m, &r);
        return i.changed();
    });
}

void add_gvn(PassPipeline &p) noexcept {
    p.add("gvn", [](Module *m, PassReport &r) {
        auto i = gvn_pass_run_on_module(m, &r);
        return i.changed();
    });
}

void add_merged_load_store_motion(PassPipeline &p) noexcept {
    p.add("merged-load-store-motion", [](Module *m, PassReport &r) {
        auto i = merged_load_store_motion_pass_run_on_module(m, &r);
        return i.changed();
    });
}

void add_memcpy_opt(PassPipeline &p) noexcept {
    p.add("memcpy-opt", [](Module *m, PassReport &r) {
        auto i = memcpy_opt_pass_run_on_module(m, &r);
        return i.changed();
    });
}

void add_gvn_hoist(PassPipeline &p) noexcept {
    p.add("gvn-hoist", [](Module *m, PassReport &r) {
        auto i = gvn_hoist_pass_run_on_module(m, &r);
        return i.changed();
    });
}

void add_gvn_sink(PassPipeline &p) noexcept {
    p.add("gvn-sink", [](Module *m, PassReport &r) {
        auto i = gvn_sink_pass_run_on_module(m, &r);
        return i.changed();
    });
}

void add_adce(PassPipeline &p) noexcept {
    p.add("adce", [](Module *m, PassReport &r) {
        auto i = adce_pass_run_on_module(m, &r);
        return i.changed();
    });
}

void add_jump_threading(PassPipeline &p) noexcept {
    p.add("jump-threading", [](Module *m, PassReport &r) {
        auto i = jump_threading_pass_run_on_module(m, &r);
        return i.changed();
    });
}

void add_sink(PassPipeline &p) noexcept {
    p.add("sink", [](Module *m, PassReport &r) {
        auto i = sink_pass_run_on_module(m, &r);
        return i.changed();
    });
}

void add_if_conversion(PassPipeline &p,
                       IfConversionOptions options = {}) noexcept {
    p.add("if-conversion", [options](Module *m, PassReport &r) {
        auto i = if_conversion_pass_run_on_module(m, options, &r);
        return i.changed();
    });
}

void add_speculative_execution(
    PassPipeline &p,
    SpeculativeExecutionOptions options = {}) noexcept {
    p.add("speculative-execution", [options](Module *m, PassReport &r) {
        auto i = speculative_execution_pass_run_on_module(m, options, &r);
        return i.changed();
    });
}

void add_phi_cleanup(PassPipeline &p) noexcept {
    p.add("phi-cleanup", [](Module *m, PassReport &r) {
        auto i = phi_cleanup_pass_run_on_module(m, &r);
        return i.removed_phi_count > 0u;
    });
}

void add_simplify_cfg(PassPipeline &p) noexcept {
    p.add("simplify-cfg", [](Module *m, PassReport &r) {
        auto i = simplify_cfg_pass_run_on_module(m, &r);
        return i.changed();
    });
}

void add_slp_vectorization(PassPipeline &p,
                           SLPVectorizationOptions options = {}) noexcept {
    p.add("slp-vectorization", [options](Module *m, PassReport &r) {
        auto i = slp_vectorization_pass_run_on_module(m, options, &r);
        return i.changed();
    });
}

void add_vector_combine(PassPipeline &p,
                        VectorCombineOptions options = {}) noexcept {
    p.add("vector-combine", [options](Module *m, PassReport &r) {
        auto i = vector_combine_pass_run_on_module(m, options, &r);
        return i.changed();
    });
}

void add_loop_vectorization(PassPipeline &p,
                            LoopVectorizationOptions options) noexcept {
    p.add("loop-vectorization", [options](Module *m, PassReport &r) {
        auto i = loop_vectorization_pass_run_on_module(m, options, &r);
        return i.changed();
    });
}

void add_fuse_consecutive_buffer_reads(PassPipeline &p) noexcept {
    p.add("fuse-consecutive-buffer-reads", [](Module *m, PassReport &r) {
        auto i = fuse_consecutive_buffer_reads_pass_run_on_module(m, &r);
        return i.changed();
    });
}

void add_load_store_vectorizer(PassPipeline &p) noexcept {
    p.add("load-store-vectorizer", [](Module *m, PassReport &r) {
        auto i = load_store_vectorizer_pass_run_on_module(m, {}, &r);
        return i.changed();
    });
}

void add_wave_atomic_optimizer(
    PassPipeline &p, OptimizationPipelineOptions options) noexcept {
    auto wave_options = options.wave_atomic_options;
    wave_options.enable_fast_math = options.enable_fast_math;
    p.add("wave-atomic-optimizer", [wave_options](Module *m, PassReport &r) {
        auto i = wave_atomic_optimizer_pass_run_on_module(
            m, wave_options, &r);
        return i.changed();
    });
}

void add_loop_idiom(PassPipeline &p, LoopIdiomOptions options = {}) noexcept {
    p.add("loop-idiom", [options](Module *m, PassReport &r) {
        auto i = loop_idiom_pass_run_on_module(m, options, &r);
        return i.changed();
    });
}

void add_loop_predication(PassPipeline &p,
                          LoopPredicationOptions options = {}) noexcept {
    p.add("loop-predication", [options](Module *m, PassReport &r) {
        auto i = loop_predication_pass_run_on_module(m, options, &r);
        return i.changed();
    });
}

void add_loop_unswitch(PassPipeline &p,
                       LoopUnswitchOptions options = {}) noexcept {
    p.add("loop-unswitch", [options](Module *m, PassReport &r) {
        auto i = loop_unswitch_pass_run_on_module(m, options, &r);
        return i.changed();
    });
}

void add_loop_nest_opts(PassPipeline &p,
                        LoopNestOptsOptions options = {}) noexcept {
    p.add("loop-nest-opts", [options](Module *m, PassReport &r) {
        auto i = loop_nest_opts_pass_run_on_module(m, options, &r);
        return i.changed();
    });
}

void add_loop_versioning_licm(
    PassPipeline &p,
    LoopVersioningLICMOptions options = {}) noexcept {
    p.add("loop-versioning-licm", [options](Module *m, PassReport &r) {
        auto i = loop_versioning_licm_pass_run_on_module(m, options, &r);
        return i.changed();
    });
}

void add_loop_sink(PassPipeline &p, LoopSinkOptions options = {}) noexcept {
    p.add("loop-sink", [options](Module *m, PassReport &r) {
        auto i = loop_sink_pass_run_on_module(m, options, &r);
        return i.changed();
    });
}

}// namespace

PassPipeline create_basic_optimization_pipeline(OptimizationPipelineOptions options) noexcept {
    auto alg_opts = AlgebraicSimplifyOptions{.enable_fast_math = options.enable_fast_math};
    auto fast_math_opts = FastMathSimplifyOptions{
        .enable_fast_math = options.enable_fast_math};
    auto inst_combine_opts = InstCombineOptions{
        .enable_fast_math = options.enable_fast_math,
        .contract_fma = options.contract_fma,
        .aggressive_narrowing = false};
    PassPipeline p;
    // Structured-CFG-safe passes only: this pipeline runs before
    // destructure_cfg, so plain-CFG-only transforms (if-conversion,
    // loop-rotation, indvar-simplify) must stay out of it. Loop transforms that
    // require structured ownership remain explicit opt-in passes.
    add_trace_gep(p);
    // Splits static aggregate projections before SROA/mem2reg can forward them.
    add_defer_local_aggregate_load(p);
    add_licm(p);
    add_early_cse(p);
    add_local_store_forward(p);
    add_local_load_elimination(p);
    add_algebraic_simplify(p, alg_opts);
    add_simplify_libcalls(p);
    add_const_fold(p);
    add_inst_combine(p, inst_combine_opts);
    add_fast_math_simplify(p, fast_math_opts);
    add_select_factor(p);
    add_hoist_constant_array(p);
    add_loop_deletion(p);
    add_promote_ref_arg(p);
    add_arg_promotion(p);
    add_sroa(p);
    add_dead_store_elimination(p);
    add_bdce(p);
    add_dce(p);
    return p;
}

PassPipeline create_post_inline_cleanup_pipeline(OptimizationPipelineOptions options) noexcept {
    auto alg_opts = AlgebraicSimplifyOptions{.enable_fast_math = options.enable_fast_math};
    auto fast_math_opts = FastMathSimplifyOptions{
        .enable_fast_math = options.enable_fast_math};
    auto inst_combine_opts = InstCombineOptions{
        .enable_fast_math = options.enable_fast_math,
        .contract_fma = options.contract_fma,
        .aggressive_narrowing = false};
    PassPipeline p;
    add_trace_gep(p);
    add_early_cse(p);
    add_select_factor(p);
    add_simplify_libcalls(p);
    // Must run before SROA: it splits aggregate snapshots into scalar loads
    // that SROA/forwarding can promote.
    add_defer_local_aggregate_load(p);
    // Inlining exposes new adjacent-store chains; vectorize them before the
    // scalarizer (running later) decomposes vector ops again.
    if (options.enable_vector_fusion) {
        add_slp_vectorization(p, SLPVectorizationOptions{
                                    .target_policy = options.target_policy,
                                    .enable_fast_math = options.enable_fast_math});
        add_load_store_vectorizer(p);
        add_fuse_consecutive_buffer_reads(p);
        add_vector_combine(p, VectorCombineOptions{
                                  .target_policy = options.target_policy,
                                  .enable_fast_math = options.enable_fast_math});
    }
    add_dce(p);
    add_local_store_forward(p);
    add_local_load_elimination(p);
    add_dce(p);
    add_algebraic_simplify(p, alg_opts);
    add_const_fold(p);
    add_inst_combine(p, inst_combine_opts);
    add_vector_combine(p, VectorCombineOptions{
                              .target_policy = options.target_policy,
                              .enable_fast_math = options.enable_fast_math});
    add_fast_math_simplify(p, fast_math_opts);
    add_bdce(p);
    add_dce(p);
    add_sroa(p);
    add_dead_store_elimination(p);
    add_dce(p);
    return p;
}

PassPipeline create_ssa_optimization_pipeline(OptimizationPipelineOptions options) noexcept {
    auto alg_opts = AlgebraicSimplifyOptions{.enable_fast_math = options.enable_fast_math};
    auto fast_math_opts = FastMathSimplifyOptions{
        .enable_fast_math = options.enable_fast_math};
    auto inst_combine_opts = InstCombineOptions{
        .enable_fast_math = options.enable_fast_math,
        .contract_fma = options.contract_fma,
        .aggressive_narrowing = false};
    auto inst_combine_narrow_opts = inst_combine_opts;
    inst_combine_narrow_opts.aggressive_narrowing = true;
    PassPipeline p;

    // Bounded fixed point over the monotone simplification core. Every pass in
    // this group only folds, removes, value-numbers, or moves an invariant
    // instruction out of a loop, so one full unchanged round is reached quickly.
    PassPipeline core;
    add_trace_gep(core);
    add_early_cse(core);
    // Run LICM before inst-combine so loop-invariant multiplies are hoisted
    // before same-block FMA contraction can fold them into loop-variant adds.
    add_licm(core);
    add_algebraic_simplify(core, alg_opts);
    add_simplify_libcalls(core);
    add_const_fold(core);
    add_inst_combine(core, inst_combine_opts);
    add_vector_combine(core, VectorCombineOptions{
                                 .target_policy = options.target_policy,
                                 .enable_fast_math = options.enable_fast_math});
    add_fast_math_simplify(core, fast_math_opts);
    add_select_factor(core);
    add_sccp(core);
    add_cvp(core);
    if (options.enable_constraint_elimination) {
        add_constraint_elimination(core);
    }
    add_bdce(core);
    add_div_rem_pairs(core);
    add_phi_cleanup(core);
    add_local_store_forward(core);
    add_local_load_elimination(core);
    add_dead_store_elimination(core);
    add_dce(core);
    if (!options.target_has_downstream_llvm_opt) {
        // Canonicalize loop preheaders and dedicated exits before LICM so
        // loop-invariant code motion sees canonical plain-CFG loops.
        add_loop_simplify(p);
    }
    // Interprocedural propagation and specialization run right before the SSA
    // simplification fixed point so folded constants and specialized callee
    // clones are immediately simplified. Neither pass removes standalone
    // callables; backend pipelines own `dead_arg_elim` and
    // `unused_callable_removal` after this pipeline.
    if (options.enable_ipsccp) {
        add_ipsccp(p);
    }
    if (options.enable_func_specialization) {
        add_func_specialization(p);
    }
    if (options.enable_assume_simplify) {
        add_assume_simplify(p);
    }
    p.add_fixed_point("ssa-simplify", std::move(core), 8u);

    // Canonical one-shot tail: non-monotone or structural rewrites (reassociate,
    // loop-rotation, SLP vectorization, CFG simplification) run exactly once
    // after the fixed point so they cannot oscillate with the simplification
    // passes. The core already established canonical simplification; this tail
    // preserves the documented order: reassociate -> loop passes -> GVN ->
    // if-conversion -> PHI/CFG cleanup -> vector fusion -> memory cleanup.
    PassPipeline tail;
    add_reassociate(tail, ReassociateOptions{
                              .enable_sub_to_add_neg = false,
                              .require_simplification_opportunity = true});
    if (!options.target_has_downstream_llvm_opt) {
        // LLVM's own loop passes (CUDA/HIP LLVM 22, Metal4 AIR) handle induction
        // simplification and loop rotation better than XIR-level rewrites;
        // skipping them avoids redundant high-cost work there.
        // Invariant: this first tail canonicalization is required because the
        // core fixed-point and reassociate may have changed CFG/LCSSA form.
        add_loop_simplify(tail);
        add_lcssa(tail);
        add_indvar_simplify(tail, IndVarSimplifyOptions{
                                      .enable_iv_strength_reduction = false});
        if (options.enable_loop_idiom) {
            add_loop_idiom(tail, LoopIdiomOptions{
                                      .enable_fast_math =
                                          options.enable_fast_math});
        }
        add_loop_deletion(tail);
        if (options.enable_loop_predication) {
            add_loop_predication(tail, LoopPredicationOptions{
                                            .enable_guard_widening = true,
                                            .enable_break_guard_folding = true,
                                            .enable_irce = false});
        }
        if (options.enable_loop_unswitch) {
            add_loop_unswitch(tail, LoopUnswitchOptions{
                                        .max_loop_instruction_count = 64u,
                                        .max_unswitched_loop_count = 4u,
                                        .require_uniform_condition = true,
                                        .allow_trivial_unswitch = true,
                                        .allow_side_effects_in_loop = true,
                                        .allow_writes_in_loop = true,
                                        .allow_symbolic_trip_count = true});
        }
        if (options.enable_loop_flatten || options.enable_loop_interchange ||
            options.enable_loop_unroll_and_jam || options.enable_loop_distribute) {
            add_loop_nest_opts(tail, LoopNestOptsOptions{
                                          .enable_flatten = options.enable_loop_flatten,
                                          .enable_interchange = options.enable_loop_interchange,
                                          .enable_unroll_and_jam = options.enable_loop_unroll_and_jam,
                                          .enable_distribute = options.enable_loop_distribute});
        }
        if (options.enable_loop_versioning_licm) {
            add_loop_versioning_licm(tail);
        }
        if (options.enable_loop_rotation) {
            add_loop_rotation(tail);
            add_licm(tail);
            add_const_fold(tail);
        }
        // Intermediate loop passes above may have broken loop-simplify or
        // LCSSA form; unrolling, loop vectorization, and LSR all require both.
        if (options.enable_loop_unroll ||
            options.enable_loop_vectorization ||
            options.enable_loop_strength_reduce) {
            add_loop_simplify(tail);
            add_lcssa(tail);
        }
        if (options.enable_loop_unroll) {
            add_loop_unroll(tail, options.loop_unroll_options);
        }
        // Loop rewrites may leave allocas and stale SSA/constant chains behind;
        // this cleanup runs unconditionally on the plain-CFG GPU path.
        add_sroa(tail);
        add_mem2reg(tail);
        add_const_fold(tail);
        add_inst_combine(tail, inst_combine_opts);
        add_sccp(tail);
        add_dce(tail);
        if (options.enable_loop_vectorization) {
            // Loop unrolling (or earlier CFG-changing loop passes) can leave
            // loops without canonical preheaders/LCSSA exits.
            add_loop_simplify(tail);
            add_lcssa(tail);
            add_loop_vectorization(
                tail, LoopVectorizationOptions{
                          .target_policy = options.target_policy,
                          .packed_fp16_only =
                              !options.target_policy.prefer_vector_fp32_alu,
                          .enable_symbolic_trip_count = true,
                          .enable_fast_math = options.enable_fast_math,
                          .max_vector_factor = 4u});
        }
        if (options.enable_loop_strength_reduce) {
            // The loop_simplify above already canonicalized loops unless
            // vectorization ran afterwards and peeled/rewrote the CFG.
            if (options.enable_loop_vectorization) {
                add_loop_simplify(tail);
            }
            add_loop_strength_reduce(tail);
        }
        if (options.enable_loop_sink) {
            add_loop_sink(tail, LoopSinkOptions{
                                    .reg_pressure_threshold_32b = 48u,
                                    .enable_pressure_sinking = true,
                                    .enable_cold_path_sinking = false,
                                    .pressure_sink_single_use_only = true});
        }
    } else {
        add_loop_deletion(tail);
    }
    // Plan 09: straight-line address arithmetic strength reduction. The
    // canonical base + const split feeds EarlyCSE; SLSR and nary-reassociate
    // then reduce repeated multiplies and expose common subexpressions before
    // GVN and load-store-vectorizer (which runs later in the tail).
    add_separate_const_offset_from_gep(tail);
    add_early_cse(tail);
    add_slsr(tail, SLSROptions{.allow_shift_rewrite = false,
                               .require_single_use_term = true});
    add_nary_reassociate(tail, NaryReassociateOptions{
                                   .enable_fast_math = options.enable_fast_math});
    if (options.enable_gvn_hoist) {
        add_gvn_hoist(tail);
    }
    if (options.enable_jump_threading) {
        add_jump_threading(tail);
    }
    // Diamond load hoisting and store sinking run before GVN and
    // if-conversion so both see merged memory operations and pure diamonds.
    add_merged_load_store_motion(tail);
    add_gvn(tail);
    add_memcpy_opt(tail);
    if (options.enable_speculative_execution) {
        add_speculative_execution(
            tail, SpeculativeExecutionOptions{
                      .only_divergent_branches = true,
                      .max_not_hoisted = 5u,
                      .max_hoist_cost = 2u,
                      .max_hoist_count = 2u,
                      .allow_float_div = false,
                      .require_empty_arm = true});
    }
    if (options.enable_if_conversion) {
        add_if_conversion(
            tail, IfConversionOptions{
                      .max_arm_instruction_count = 4u,
                      .max_total_instruction_count = 6u,
                      .max_live_out_register_units = 4u,
                      .max_speculation_cost = 6u,
                      .enable_uniformity_filter = true,
                      .max_uniform_total_instruction_count = 0u});
    }
    add_phi_cleanup(tail);
    // Plan 04 order: dead-store-elimination feeds gvn-sink / sink right before
    // simplify-cfg + inst-combine-narrow + dce, shrinking live ranges for GPU
    // register pressure.
    add_dead_store_elimination(tail);
    add_gvn_sink(tail);
    add_sink(tail);
    add_adce(tail);
    add_simplify_cfg(tail);
    // TruncInstCombine-style i64 -> i32 narrowing runs once after the core
    // and CFG cleanup; narrower target widths require explicit target opt-in.
    add_inst_combine(tail, inst_combine_narrow_opts, "inst-combine-narrow");
    if (options.enable_vector_fusion) {
        add_load_store_vectorizer(tail);
        add_fuse_consecutive_buffer_reads(tail);
        add_slp_vectorization(tail, SLPVectorizationOptions{
                                        .target_policy = options.target_policy,
                                        .enable_fast_math = options.enable_fast_math});
        add_vector_combine(tail, VectorCombineOptions{
                                      .target_policy = options.target_policy,
                                      .enable_fast_math = options.enable_fast_math});
    }
    add_local_store_forward(tail);
    add_local_load_elimination(tail);
    add_dead_store_elimination(tail);
    if (options.enable_wave_atomic_optimizer) {
        add_wave_atomic_optimizer(tail, options);
    }
    if (options.enable_assume_simplify &&
        !options.target_has_downstream_llvm_opt) {
        // DXIL and SPIR-V treat AssumeInst as a semantic no-op; strip the
        // consumed hints and newly dead ephemeral chains before handoff.
        // Targets with a downstream LLVM optimizer lower AssumeInst to
        // `llvm.assume` and keep them.
        add_assume_simplify(
            tail,
              AssumeSimplifyOptions{
                  .decompose_conjunctions = false,
                  .remove_redundant = false,
                  .fold_assume_false_to_unreachable = false,
                  .strip_assumes = true,
                  .retain_unconsumed_assumes = options.retain_assume_inst},
            "assume-simplify-strip");
    }
    add_dce(tail);
    p.add_sequence("ssa-finalize", std::move(tail));
    return p;
}

PassPipeline create_post_restructure_cleanup_pipeline(OptimizationPipelineOptions options) noexcept {
    auto alg_opts = AlgebraicSimplifyOptions{.enable_fast_math = options.enable_fast_math};
    auto fast_math_opts = FastMathSimplifyOptions{
        .enable_fast_math = options.enable_fast_math};
    auto inst_combine_opts = InstCombineOptions{
        .enable_fast_math = options.enable_fast_math,
        .contract_fma = options.contract_fma,
        .aggressive_narrowing = false};
    PassPipeline p;
    add_const_fold(p);
    add_algebraic_simplify(p, alg_opts);
    add_inst_combine(p, inst_combine_opts);
    add_fast_math_simplify(p, fast_math_opts);
    add_dce(p);
    add_early_cse(p);
    add_local_store_forward(p);
    add_local_load_elimination(p);
    add_dead_store_elimination(p);
    add_gvn(p);
    add_dce(p);
    return p;
}

}// namespace luisa::compute::xir
