#pragma once

#include <cstdint>

#include "shader_cost_types.h"

namespace lc::cost {

enum class AluOpClass : uint8_t {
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

static constexpr uint32_t kAluOpClassCount = 33u;

struct CostTableWeights {
    double fp32_simple{1.0};
    double fp32_fma{1.0};
    double fp32_div_fast{4.0};
    double fp32_div_strict{10.0};
    double fp16_simple{0.5};
    double fp16_fma{0.5};
    double fp16_div{2.0};
    double fp16_sfu{2.0};
    double fp64_simple{16.0};
    double fp64_fma{16.0};
    double fp64_div{32.0};
    double fp64_sfu{32.0};
    double int16_simple{0.5};
    double int16_mul{1.0};
    double int16_div_rem{8.0};
    double int32_simple{1.0};
    double int32_mul{1.5};
    double int32_div_rem{14.0};
    double int64_simple{2.0};
    double int64_mul{4.0};
    double int64_div_rem{32.0};
    double sfu_fp32{4.0};
    double compound_math_fp16{6.0};
    double compound_math_fp32{12.0};
    double compound_math_fp64{64.0};
    double packed_dot{1.0};
    double conv_fp16{0.5};
    double conv_fp32{1.0};
    double conv_fp64{4.0};
    double conv_int32{0.5};
    double conv_int64{1.0};
    double shuffle_extract_const{0.125};
    double uniform_discount{1.0};

    // Memory / synchronization cycle weights used by finalize_stage_cost_model().
    // Calibrated on the RTX 4060 (Ada sm_89) Gallery corpus (323 saturated
    // kernels across cuda/dx/vk) via robust centered log-residual fit; see
    // docs/source/internals/xir_cost_model_review.md.
    double mem_global_load{80.34};
    double mem_global_store{80.34};
    double mem_shared_load{0.74};
    double mem_shared_store{1.19};
    double mem_local_load{1.27};
    double mem_local_store{1.11};
    double mem_texture{13.32};
    double mem_atomic{321.37};
    double mem_ray_query{11.59};
    double mem_barrier{11.59};
    double mem_wave{0.98};
    double mem_branch{0.41};
    double mem_byte{1.41};
    // Uniform/constant/metadata loads (push constants, input builtins,
    // descriptor tables) hit the uniform/constant path and are deliberately
    // not charged as global memory traffic (matching PTX ld.param and DXIL
    // cbuffer classification). Kept as a field so a profile can price them
    // differently without touching global traffic counters.
    double mem_uniform_load{0.0};
};

[[nodiscard]] CostTableWeights cost_table_for_profile(TargetArchProfile profile) noexcept;
// Derives an architecture cost profile from PCI vendor/device ids and an
// adapter/device name (Vulkan VkPhysicalDeviceProperties or DXGI_ADAPTER_DESC).
[[nodiscard]] TargetArchProfile profile_from_pci_vendor_device(
    uint32_t vendor_id, uint32_t device_id, luisa::string_view adapter_name) noexcept;
[[nodiscard]] double op_class_weight(const CostTableWeights &weights, AluOpClass op_class) noexcept;

// Accumulates `lanes` operations of `op_class` into `alu`, returning the single-op
// static cycle cost (already multiplied by `lanes`). Also updates `dynamic_alu_cycles`,
// `uniform_alu_cycles`, and `divergent_alu_cycles` using `block_weight` and `is_uniform`.
double record_alu_op(AluCostBreakdown &alu,
                     const CostTableWeights &weights,
                     AluOpClass op_class,
                     double lanes,
                     double block_weight,
                     bool is_uniform) noexcept;

// ---------------------------------------------------------------------------
// Shared cross-backend classification notes (PTX / SPIR-V / DXIL / XIR):
//
//   * Special/builtin register reads (PTX `mov` from %tid/%ctaid, SPIR-V
//     Input-builtin loads, DXIL dx.op.threadId / GroupId) are free: they map
//     to BitcastNoop / the uniform-load bucket and never to ALU or global
//     memory traffic.
//   * Vector extract/insert/shuffle operations map to
//     AluOpClass::ShuffleExtractConst (0.125) in every backend analyzer.
//   * Address arithmetic is charged as ordinary integer arithmetic: 32-bit
//     index math is Int32Simple/Int32Mul, and PTX 64-bit address math is
//     Int64Simple/Int64Mul.
//   * Predicate/boolean operations currently map to Int32Simple (1.0) in PTX
//     (pred-typed setp/or.pred) and SPIR-V (OpLogical*/integer compares), and
//     to Int16Simple (0.5) for DXIL i1 compare/logical ops because LLVM i1 is
//     a 1-bit integer. The weights are kept as calibrated; unifying i1 to
//     Int32Simple is a recalibration follow-up (scripts/calibrate_cost_model.py)
//     and must not be changed silently.
//   * `cost_table_for_profile()` uses explicit per-profile returns so a
//     profile can never fall through into another profile's overrides.
// ---------------------------------------------------------------------------

// Returns the op class used for vector extract/insert/shuffle in all analyzers.
[[nodiscard]] constexpr AluOpClass vector_extract_op_class() noexcept {
    return AluOpClass::ShuffleExtractConst;
}

// Total number of ALU op classes (mirrors the XIR/DXIL op-class arrays).
static_assert(kAluOpClassCount == 33u, "AluOpClass table out of sync");

// Accumulates pre-weighted lane counts (used by the XIR bridge, whose
// per-op-class arrays already carry weights and uniform/divergent splits).
void record_alu_op_counts(AluCostBreakdown &alu,
                          const CostTableWeights &weights,
                          AluOpClass op_class,
                          double static_lanes,
                          double dynamic_lanes,
                          double uniform_weighted_lanes,
                          double divergent_weighted_lanes) noexcept;

// Computes additive dynamic memory/sync cycle estimates and the blended
// `estimated_total_cycles` roofline metric from the dynamic mem_ctrl fields
// already populated by a backend analyzer. Idempotent.
void finalize_stage_cost_model(StageCostReport &stage,
                               const CostTableWeights &weights) noexcept;

struct DynamicWeightConfig {
    double unknown_loop_trip_count{8.0};
    double max_loop_trip_count{1024.0};
    double uniform_branch_arm_factor{0.5};
    double divergent_branch_arm_factor{0.75};
};

[[nodiscard]] constexpr double clamp_trip_count(uint64_t trip_count,
                                                const DynamicWeightConfig &cfg = {}) noexcept {
    if (trip_count == 0u) { return cfg.unknown_loop_trip_count; }
    auto v = static_cast<double>(trip_count);
    return v < 1.0 ? 1.0 : (v > cfg.max_loop_trip_count ? cfg.max_loop_trip_count : v);
}

}// namespace lc::cost
