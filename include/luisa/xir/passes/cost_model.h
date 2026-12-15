#pragma once

#include <cstdint>

#include <luisa/core/dll_export.h>
#include <luisa/core/stl/vector.h>
#include <luisa/xir/module.h>

namespace luisa::compute::xir {

enum class XirOpClass : uint8_t {
    Fp32Simple,
    Fp32Fma,
    Fp32DivFast,
    Fp32DivStrict,
    Fp16Simple,
    Fp16Fma,
    Fp16Div,
    Fp16Sfu,
    Fp64Simple,
    Fp64Fma,
    Fp64Div,
    Fp64Sfu,
    Int16Simple,
    Int16Mul,
    Int16DivRem,
    Int32Simple,
    Int32Mul,
    Int32DivRem,
    Int64Simple,
    Int64Mul,
    Int64DivRem,
    SfuFp32,
    CompoundMathFp16,
    CompoundMathFp32,
    CompoundMathFp64,
    PackedDot,
    ConvFp16,
    ConvFp32,
    ConvFp64,
    ConvInt32,
    ConvInt64,
    BitcastNoop,
    ShuffleExtractConst,
};

static constexpr uint32_t kXirOpClassCount = 33u;

struct XirCostOptions {
    bool enable_fast_math{true};
    double unknown_loop_trip_count{8.0};
    double max_loop_trip_count{1024.0};
    double uniform_branch_arm_factor{0.5};
    double divergent_branch_arm_factor{0.75};
};

struct XirLoopCostSummary {
    uint32_t loop_id{0};
    uint32_t depth{0};
    uint64_t static_trip_count{0};
    double assumed_weight{1.0};
    double body_alu_cycles{0.0};
    double body_op_static[kXirOpClassCount]{};
    uint32_t peak_live_regs_32b{0};
    uint32_t invariant_op_count{0};
};

struct XirModuleCostMetrics {
    double op_static[kXirOpClassCount]{};
    double op_dynamic[kXirOpClassCount]{};
    double op_uniform[kXirOpClassCount]{};
    double op_divergent[kXirOpClassCount]{};

    uint64_t total_instructions{0};
    uint64_t total_basic_blocks{0};

    uint64_t global_loads{0};
    uint64_t global_stores{0};
    uint64_t shared_loads{0};
    uint64_t shared_stores{0};
    uint64_t local_alloca_loads{0};
    uint64_t local_alloca_stores{0};
    uint64_t texture_ops{0};
    uint64_t atomic_ops{0};
    uint64_t ray_query_ops{0};
    uint64_t barriers{0};
    uint64_t wave_ops{0};
    uint64_t conditional_branches{0};
    uint64_t non_inlined_calls{0};
    uint64_t aligned_16_mem_ops{0};

    double dynamic_global_loads{0.0};
    double dynamic_global_stores{0.0};
    double dynamic_shared_loads{0.0};
    double dynamic_shared_stores{0.0};
    double dynamic_local_alloca_loads{0.0};
    double dynamic_local_alloca_stores{0.0};
    double dynamic_texture_ops{0.0};
    double dynamic_atomic_ops{0.0};
    double dynamic_ray_query_ops{0.0};
    double dynamic_barriers{0.0};
    double dynamic_wave_ops{0.0};
    double dynamic_conditional_branches{0.0};

    uint64_t global_load_bytes{0};
    uint64_t global_store_bytes{0};
    uint64_t shared_load_bytes{0};
    uint64_t shared_store_bytes{0};
    uint64_t local_alloca_load_bytes{0};
    uint64_t local_alloca_store_bytes{0};
    double dynamic_global_load_bytes{0.0};
    double dynamic_global_store_bytes{0.0};
    double dynamic_shared_load_bytes{0.0};
    double dynamic_shared_store_bytes{0.0};
    double dynamic_local_alloca_load_bytes{0.0};
    double dynamic_local_alloca_store_bytes{0.0};

    uint32_t peak_live_regs_32b{0};
    uint32_t peak_loop_live_regs_32b{0};
    uint32_t max_loop_carried_phis_32b{0};
    uint64_t local_alloca_bytes{0};
    uint32_t dynamic_local_array_accesses{0};

    uint32_t uncontracted_fma_candidates{0};
    uint32_t redundant_cast_roundtrips{0};
    uint32_t unfolded_bitfield_decodes{0};
    uint32_t constant_foldable_ops{0};
    uint32_t dead_pure_instructions{0};
    uint32_t same_block_cse_duplicates{0};
    uint32_t fp_div_by_constant{0};
    uint32_t int_div_mod_by_constant{0};
    uint32_t loop_invariant_pure_ops{0};
    uint32_t unpromoted_scalar_allocas{0};
    uint32_t unintended_libdevice_calls{0};

    double critical_path_static_ops{0.0};
    luisa::vector<XirLoopCostSummary> hot_loops;
};

[[nodiscard]] LUISA_XIR_API XirModuleCostMetrics
analyze_xir_module_cost(const Module *module,
                        const XirCostOptions &options = {}) noexcept;

}// namespace luisa::compute::xir
