#include <luisa/core/clock.h>
#include <luisa/core/logging.h>
#include <luisa/xir/passes/pass_pipeline.h>
#include <luisa/xir/passes/early_cse.h>
#include <luisa/xir/passes/dce.h>
#include <luisa/xir/passes/local_store_forward.h>
#include <luisa/xir/passes/local_load_elimination.h>
#include <luisa/xir/passes/algebraic_simplify.h>
#include <luisa/xir/passes/fast_math_simplify.h>
#include <luisa/xir/passes/const_fold.h>
#include <luisa/xir/passes/promote_ref_arg.h>
#include <luisa/xir/passes/sroa.h>
#include <luisa/xir/passes/dead_store_elimination.h>
#include <luisa/xir/passes/sccp.h>
#include <luisa/xir/passes/gvn.h>
#include <luisa/xir/passes/phi_cleanup.h>
#include <luisa/xir/passes/fuse_consecutive_buffer_reads.h>
#include <luisa/xir/passes/if_conversion.h>
#include <luisa/xir/passes/licm.h>
#include <luisa/xir/passes/indvar_simplify.h>
#include <luisa/xir/passes/loop_deletion.h>
#include <luisa/xir/passes/hoist_constant_array.h>
#include <luisa/xir/passes/loop_fusion.h>
#include <luisa/xir/passes/loop_vectorization.h>
#include <luisa/xir/passes/slp_vectorization.h>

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

PassPipeline create_basic_optimization_pipeline(OptimizationPipelineOptions options) noexcept {
    auto alg_opts = AlgebraicSimplifyOptions{.enable_fast_math = options.enable_fast_math};
    auto fast_math_opts = FastMathSimplifyOptions{
        .enable_fast_math = options.enable_fast_math};
    PassPipeline p;
    // Structured loop transforms remain available as explicit passes, but are
    // excluded from default pipelines until they preserve structured ownership,
    // loop-carried PHIs, and break/continue semantics.
    p.add("licm", [](Module *m, PassReport &r) {
        auto i = licm_pass_run_on_module(m, &r);
        return i.hoisted_count > 0u;
    });
    p.add("dce", [](Module *m, PassReport &r) {
        auto i = dce_pass_run_on_module(m, &r);
        return i.changed();
    });
    p.add("local-store-forward", [](Module *m, PassReport &r) {
        auto i = local_store_forward_pass_run_on_module(m, &r);
        return i.removed_load_count > 0u;
    });
    p.add("local-load-elimination", [](Module *m, PassReport &r) {
        auto i = local_load_elimination_pass_run_on_module(m, &r);
        return i.removed_load_count > 0u;
    });
    p.add("dce", [](Module *m, PassReport &r) {
        auto i = dce_pass_run_on_module(m, &r);
        return i.changed();
    });
    p.add("algebraic-simplify", [alg_opts](Module *m, PassReport &r) {
        auto i = algebraic_simplify_pass_run_on_module(m, alg_opts, &r);
        return i.simplified_inst_count > 0u;
    });
    p.add("const-fold", [](Module *m, PassReport &r) {
        auto i = const_fold_pass_run_on_module(m, &r);
        return i.folded_inst_count > 0u;
    });
    p.add("hoist-constant-array", [](Module *m, PassReport &r) {
        auto i = hoist_constant_array_pass_run_on_module(m, &r);
        return i.changed();
    });
    p.add("loop-deletion", [](Module *m, PassReport &r) {
        auto i = loop_deletion_pass_run_on_module(m, &r);
        return i.changed();
    });
    p.add("fast-math-simplify", [fast_math_opts](Module *m, PassReport &r) {
        auto i = fast_math_simplify_pass_run_on_module(
            m, fast_math_opts, &r);
        return i.changed();
    });
    p.add("dce", [](Module *m, PassReport &r) {
        auto i = dce_pass_run_on_module(m, &r);
        return i.changed();
    });
    p.add("promote-ref-arg", [](Module *m, PassReport &r) {
        auto i = promote_ref_arg_pass_run_on_module(m, &r);
        return i.promoted_ref_arg_count > 0u;
    });
    p.add("sroa", [](Module *m, PassReport &r) {
        auto i = sroa_pass_run_on_module(m, {}, &r);
        return i.changed();
    });
    p.add("dead-store-elimination", [](Module *m, PassReport &r) {
        auto i = dead_store_elimination_pass_run_on_module(m, &r);
        return i.eliminated_store_count > 0u;
    });
    p.add("dce", [](Module *m, PassReport &r) {
        auto i = dce_pass_run_on_module(m, &r);
        return i.changed();
    });
    return p;
}

PassPipeline create_post_inline_cleanup_pipeline(OptimizationPipelineOptions options) noexcept {
    auto alg_opts = AlgebraicSimplifyOptions{.enable_fast_math = options.enable_fast_math};
    auto fast_math_opts = FastMathSimplifyOptions{
        .enable_fast_math = options.enable_fast_math};
    PassPipeline p;
    // Inlining exposes new adjacent-store chains; vectorize them before the
    // scalarizer (running later) decomposes vector ops again.
    p.add("slp-vectorization", [](Module *m, PassReport &r) {
        auto i = slp_vectorization_pass_run_on_module(m, &r);
        return i.changed();
    });
    p.add("fuse-consecutive-buffer-reads", [](Module *m, PassReport &r) {
        auto i = fuse_consecutive_buffer_reads_pass_run_on_module(m, &r);
        return i.changed();
    });
    p.add("dce", [](Module *m, PassReport &r) {
        auto i = dce_pass_run_on_module(m, &r);
        return i.changed();
    });
    p.add("local-store-forward", [](Module *m, PassReport &r) {
        auto i = local_store_forward_pass_run_on_module(m, &r);
        return i.removed_load_count > 0u;
    });
    p.add("local-load-elimination", [](Module *m, PassReport &r) {
        auto i = local_load_elimination_pass_run_on_module(m, &r);
        return i.removed_load_count > 0u;
    });
    p.add("dce", [](Module *m, PassReport &r) {
        auto i = dce_pass_run_on_module(m, &r);
        return i.changed();
    });
    p.add("algebraic-simplify", [alg_opts](Module *m, PassReport &r) {
        auto i = algebraic_simplify_pass_run_on_module(m, alg_opts, &r);
        return i.simplified_inst_count > 0u;
    });
    p.add("const-fold", [](Module *m, PassReport &r) {
        auto i = const_fold_pass_run_on_module(m, &r);
        return i.folded_inst_count > 0u;
    });
    p.add("fast-math-simplify", [fast_math_opts](Module *m, PassReport &r) {
        auto i = fast_math_simplify_pass_run_on_module(
            m, fast_math_opts, &r);
        return i.changed();
    });
    p.add("dce", [](Module *m, PassReport &r) {
        auto i = dce_pass_run_on_module(m, &r);
        return i.changed();
    });
    p.add("sroa", [](Module *m, PassReport &r) {
        auto i = sroa_pass_run_on_module(m, {}, &r);
        return i.changed();
    });
    p.add("dead-store-elimination", [](Module *m, PassReport &r) {
        auto i = dead_store_elimination_pass_run_on_module(m, &r);
        return i.eliminated_store_count > 0u;
    });
    p.add("dce", [](Module *m, PassReport &r) {
        auto i = dce_pass_run_on_module(m, &r);
        return i.changed();
    });
    return p;
}

PassPipeline create_ssa_optimization_pipeline(OptimizationPipelineOptions options) noexcept {
    auto alg_opts = AlgebraicSimplifyOptions{.enable_fast_math = options.enable_fast_math};
    auto fast_math_opts = FastMathSimplifyOptions{
        .enable_fast_math = options.enable_fast_math};
    PassPipeline p;
    // See create_basic_optimization_pipeline: unsafe structured loop transforms
    // are intentionally opt-in for now.
    p.add("licm", [](Module *m, PassReport &r) {
        auto i = licm_pass_run_on_module(m, &r);
        return i.hoisted_count > 0u;
    });
    p.add("algebraic-simplify", [alg_opts](Module *m, PassReport &r) {
        auto i = algebraic_simplify_pass_run_on_module(m, alg_opts, &r);
        return i.simplified_inst_count > 0u;
    });
    p.add("const-fold", [](Module *m, PassReport &r) {
        auto i = const_fold_pass_run_on_module(m, &r);
        return i.folded_inst_count > 0u;
    });
    p.add("sccp", [](Module *m, PassReport &r) {
        auto i = sccp_pass_run_on_module(m, &r);
        return i.changed();
    });
    p.add("fast-math-simplify", [fast_math_opts](Module *m, PassReport &r) {
        auto i = fast_math_simplify_pass_run_on_module(
            m, fast_math_opts, &r);
        return i.changed();
    });
    p.add("slp-vectorization", [](Module *m, PassReport &r) {
        auto i = slp_vectorization_pass_run_on_module(m, &r);
        return i.changed();
    });
    p.add("gvn", [](Module *m, PassReport &r) {
        auto i = gvn_pass_run_on_module(m, &r);
        return i.changed();
    });
    p.add("if-conversion", [](Module *m, PassReport &r) {
        auto i = if_conversion_pass_run_on_module(m, &r);
        return i.changed();
    });
    p.add("phi-cleanup", [](Module *m, PassReport &r) {
        auto i = phi_cleanup_pass_run_on_module(m, &r);
        return i.removed_phi_count > 0u;
    });
    p.add("dce", [](Module *m, PassReport &r) {
        auto i = dce_pass_run_on_module(m, &r);
        return i.changed();
    });
    p.add("local-store-forward", [](Module *m, PassReport &r) {
        auto i = local_store_forward_pass_run_on_module(m, &r);
        return i.removed_load_count > 0u;
    });
    p.add("local-load-elimination", [](Module *m, PassReport &r) {
        auto i = local_load_elimination_pass_run_on_module(m, &r);
        return i.removed_load_count > 0u;
    });
    p.add("dead-store-elimination", [](Module *m, PassReport &r) {
        auto i = dead_store_elimination_pass_run_on_module(m, &r);
        return i.eliminated_store_count > 0u;
    });
    p.add("dce", [](Module *m, PassReport &r) {
        auto i = dce_pass_run_on_module(m, &r);
        return i.changed();
    });
    return p;
}

PassPipeline create_post_restructure_cleanup_pipeline(OptimizationPipelineOptions options) noexcept {
    auto alg_opts = AlgebraicSimplifyOptions{.enable_fast_math = options.enable_fast_math};
    auto fast_math_opts = FastMathSimplifyOptions{
        .enable_fast_math = options.enable_fast_math};
    PassPipeline p;
    p.add("const-fold", [](Module *m, PassReport &r) {
        auto i = const_fold_pass_run_on_module(m, &r);
        return i.folded_inst_count > 0u;
    });
    p.add("algebraic-simplify", [alg_opts](Module *m, PassReport &r) {
        auto i = algebraic_simplify_pass_run_on_module(m, alg_opts, &r);
        return i.simplified_inst_count > 0u;
    });
    p.add("fast-math-simplify", [fast_math_opts](Module *m, PassReport &r) {
        auto i = fast_math_simplify_pass_run_on_module(
            m, fast_math_opts, &r);
        return i.changed();
    });
    p.add("dce", [](Module *m, PassReport &r) {
        auto i = dce_pass_run_on_module(m, &r);
        return i.changed();
    });
    p.add("early-cse", [](Module *m, PassReport &r) {
        auto i = early_cse_pass_run_on_module(m, &r);
        return i.eliminated_inst_count > 0u;
    });
    p.add("local-store-forward", [](Module *m, PassReport &r) {
        auto i = local_store_forward_pass_run_on_module(m, &r);
        return i.removed_load_count > 0u;
    });
    p.add("local-load-elimination", [](Module *m, PassReport &r) {
        auto i = local_load_elimination_pass_run_on_module(m, &r);
        return i.removed_load_count > 0u;
    });
    p.add("dead-store-elimination", [](Module *m, PassReport &r) {
        auto i = dead_store_elimination_pass_run_on_module(m, &r);
        return i.eliminated_store_count > 0u;
    });
    p.add("gvn", [](Module *m, PassReport &r) {
        auto i = gvn_pass_run_on_module(m, &r);
        return i.changed();
    });
    p.add("dce", [](Module *m, PassReport &r) {
        auto i = dce_pass_run_on_module(m, &r);
        return i.changed();
    });
    return p;
}

}// namespace luisa::compute::xir
