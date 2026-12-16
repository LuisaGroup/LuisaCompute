#include "xir_cost_bridge.h"

#include <luisa/core/stl/memory.h>
#include <luisa/xir/passes/cost_model.h>

#include "opcode_cost_table.h"

namespace lc::cost {

namespace {

using namespace luisa::compute::xir;

static void accumulate_xir_ops(AluCostBreakdown &alu,
                               const XirModuleCostMetrics &m,
                               const CostTableWeights &weights) noexcept {
    static_assert(kXirOpClassCount == kAluOpClassCount);
    for (uint32_t i = 0u; i < kXirOpClassCount; ++i) {
        record_alu_op_counts(alu, weights,
                             static_cast<AluOpClass>(i),
                             m.op_static[i],
                             m.op_dynamic[i],
                             m.op_uniform[i],
                             m.op_divergent[i]);
    }
}

static void fill_common_stage_fields(StageCostReport &stage,
                                     const XirModuleCostMetrics &m,
                                     const CostTableWeights &weights) noexcept {
    stage.total_instructions = m.total_instructions;
    stage.total_basic_blocks = m.total_basic_blocks;
    stage.mem_ctrl.global_loads = m.global_loads;
    stage.mem_ctrl.global_stores = m.global_stores;
    stage.mem_ctrl.shared_loads = m.shared_loads;
    stage.mem_ctrl.shared_stores = m.shared_stores;
    stage.mem_ctrl.local_alloca_loads = m.local_alloca_loads;
    stage.mem_ctrl.local_alloca_stores = m.local_alloca_stores;
    stage.mem_ctrl.texture_ops = m.texture_ops;
    stage.mem_ctrl.atomic_ops = m.atomic_ops;
    stage.mem_ctrl.ray_query_ops = m.ray_query_ops;
    stage.mem_ctrl.barriers = m.barriers;
    stage.mem_ctrl.wave_ops = m.wave_ops;
    stage.mem_ctrl.conditional_branches = m.conditional_branches;
    stage.mem_ctrl.non_inlined_calls = m.non_inlined_calls;
    stage.mem_ctrl.aligned_16_mem_ops = m.aligned_16_mem_ops;
    stage.mem_ctrl.dynamic_global_loads = m.dynamic_global_loads;
    stage.mem_ctrl.dynamic_global_stores = m.dynamic_global_stores;
    stage.mem_ctrl.dynamic_shared_loads = m.dynamic_shared_loads;
    stage.mem_ctrl.dynamic_shared_stores = m.dynamic_shared_stores;
    stage.mem_ctrl.dynamic_local_alloca_loads = m.dynamic_local_alloca_loads;
    stage.mem_ctrl.dynamic_local_alloca_stores = m.dynamic_local_alloca_stores;
    stage.mem_ctrl.dynamic_texture_ops = m.dynamic_texture_ops;
    stage.mem_ctrl.dynamic_atomic_ops = m.dynamic_atomic_ops;
    stage.mem_ctrl.dynamic_ray_query_ops = m.dynamic_ray_query_ops;
    stage.mem_ctrl.dynamic_barriers = m.dynamic_barriers;
    stage.mem_ctrl.dynamic_wave_ops = m.dynamic_wave_ops;
    stage.mem_ctrl.dynamic_conditional_branches = m.dynamic_conditional_branches;
    stage.mem_ctrl.global_load_bytes = m.global_load_bytes;
    stage.mem_ctrl.global_store_bytes = m.global_store_bytes;
    stage.mem_ctrl.shared_load_bytes = m.shared_load_bytes;
    stage.mem_ctrl.shared_store_bytes = m.shared_store_bytes;
    stage.mem_ctrl.local_alloca_load_bytes = m.local_alloca_load_bytes;
    stage.mem_ctrl.local_alloca_store_bytes = m.local_alloca_store_bytes;
    stage.mem_ctrl.dynamic_global_load_bytes = m.dynamic_global_load_bytes;
    stage.mem_ctrl.dynamic_global_store_bytes = m.dynamic_global_store_bytes;
    stage.mem_ctrl.dynamic_shared_load_bytes = m.dynamic_shared_load_bytes;
    stage.mem_ctrl.dynamic_shared_store_bytes = m.dynamic_shared_store_bytes;
    stage.mem_ctrl.dynamic_local_alloca_load_bytes = m.dynamic_local_alloca_load_bytes;
    stage.mem_ctrl.dynamic_local_alloca_store_bytes = m.dynamic_local_alloca_store_bytes;
    stage.pressure.peak_live_regs_32b = m.peak_live_regs_32b;
    stage.pressure.peak_loop_live_regs_32b = m.peak_loop_live_regs_32b;
    stage.pressure.max_loop_carried_phis_32b = m.max_loop_carried_phis_32b;
    stage.pressure.local_alloca_bytes = m.local_alloca_bytes;
    stage.pressure.dynamic_local_array_accesses = m.dynamic_local_array_accesses;
    stage.defects.uncontracted_fma_candidates = m.uncontracted_fma_candidates;
    stage.defects.redundant_cast_roundtrips = m.redundant_cast_roundtrips;
    stage.defects.unfolded_bitfield_decodes = m.unfolded_bitfield_decodes;
    stage.defects.constant_foldable_ops = m.constant_foldable_ops;
    stage.defects.dead_pure_instructions = m.dead_pure_instructions;
    stage.defects.same_block_cse_duplicates = m.same_block_cse_duplicates;
    stage.defects.fp_div_by_constant = m.fp_div_by_constant;
    stage.defects.int_div_mod_by_constant = m.int_div_mod_by_constant;
    stage.defects.loop_invariant_pure_ops = m.loop_invariant_pure_ops;
    stage.defects.unpromoted_scalar_allocas = m.unpromoted_scalar_allocas;
    stage.defects.unintended_libdevice_calls = m.unintended_libdevice_calls;
    stage.hot_loops.reserve(m.hot_loops.size());
    for (const auto &l : m.hot_loops) {
        LoopCostSummary s;
        s.loop_id = l.loop_id;
        s.depth = l.depth;
        s.static_trip_count = l.static_trip_count;
        s.assumed_weight = l.assumed_weight;
        double weighted_body = 0.0;
        for (uint32_t c = 0u; c < kXirOpClassCount; ++c) {
            weighted_body += op_class_weight(weights, static_cast<AluOpClass>(c)) * l.body_op_static[c];
        }
        s.body_alu_cycles = weighted_body > 0.0 ? weighted_body : l.body_alu_cycles;
        s.peak_live_regs_32b = l.peak_live_regs_32b;
        s.invariant_op_count = l.invariant_op_count;
        stage.hot_loops.emplace_back(s);
    }
}

struct XirSnapshot {
    double static_cycles{0.0};
    double dynamic_cycles{0.0};
    uint32_t peak_live{0u};
    uint64_t local_alloca_ops{0u};
};

struct XirObserverState {
    XirSnapshot before;
    bool has_before{false};
};

static XirSnapshot take_snapshot(const XirModuleCostMetrics &m, const CostTableWeights &weights) noexcept {
    XirSnapshot s;
    for (uint32_t i = 0u; i < kXirOpClassCount; ++i) {
        auto w = op_class_weight(weights, static_cast<AluOpClass>(i));
        s.static_cycles += w * m.op_static[i];
        s.dynamic_cycles += w * m.op_dynamic[i];
    }
    s.peak_live = m.peak_live_regs_32b;
    s.local_alloca_ops = m.local_alloca_loads + m.local_alloca_stores;
    return s;
}

}// namespace

StageCostReport make_xir_stage_report(luisa::string_view stage_name,
                                      const luisa::compute::xir::Module *module,
                                      TargetArchProfile profile,
                                      bool enable_fast_math) noexcept {
    auto metrics = analyze_xir_module_cost(module, XirCostOptions{.enable_fast_math = enable_fast_math});
    auto weights = cost_table_for_profile(profile);
    StageCostReport stage;
    stage.stage = luisa::string{stage_name};
    accumulate_xir_ops(stage.alu, metrics, weights);
    stage.alu.critical_path_cycles = metrics.critical_path_static_ops * weights.fp32_simple;
    fill_common_stage_fields(stage, metrics, weights);
    finalize_stage_cost_model(stage, weights);
    return stage;
}

PassPipeline::Observer make_xir_pass_observer(luisa::vector<PassDeltaEntry> &pass_trace,
                                              TargetArchProfile profile,
                                              bool enable_fast_math) noexcept {
    auto weights = cost_table_for_profile(profile);
    auto state = luisa::make_shared<XirObserverState>();
    XirCostOptions opts{};
    opts.enable_fast_math = enable_fast_math;

    PassPipeline::Observer observer;
    observer.before_pass = [state, weights, opts](luisa::string_view, const luisa::compute::xir::Module *module) noexcept {
        auto metrics = luisa::compute::xir::analyze_xir_module_cost(module, opts);
        state->before = take_snapshot(metrics, weights);
        state->has_before = true;
    };
    observer.after_pass = [state, weights, opts, &pass_trace](luisa::string_view pass_name,
                                                              const luisa::compute::xir::Module *module,
                                                              double elapsed_ms, bool changed) noexcept {
        XirSnapshot after;
        if (changed) {
            auto metrics = analyze_xir_module_cost(module, opts);
            after = take_snapshot(metrics, weights);
        } else {
            after = state->has_before ? state->before : XirSnapshot{};
        }
        auto before = state->has_before ? state->before : XirSnapshot{};
        PassDeltaEntry entry;
        entry.pass_name = luisa::string{pass_name};
        entry.elapsed_ms = elapsed_ms;
        entry.delta_static_alu_cycles = after.static_cycles - before.static_cycles;
        entry.delta_dynamic_alu_cycles = after.dynamic_cycles - before.dynamic_cycles;
        entry.delta_peak_live_regs_32b = static_cast<int32_t>(after.peak_live) - static_cast<int32_t>(before.peak_live);
        entry.delta_local_alloca_ops = static_cast<int64_t>(after.local_alloca_ops) - static_cast<int64_t>(before.local_alloca_ops);
        pass_trace.emplace_back(std::move(entry));
        state->before = after;
        state->has_before = true;
    };
    return observer;
}

}// namespace lc::cost
