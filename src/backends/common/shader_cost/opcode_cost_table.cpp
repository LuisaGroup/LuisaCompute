#include "opcode_cost_table.h"

namespace lc::cost {

luisa::string_view to_string(TargetArchProfile profile) noexcept {
    switch (profile) {
        case TargetArchProfile::GenericGPU: return "generic_gpu";
        case TargetArchProfile::NvidiaAda: return "nvidia_ada";
        case TargetArchProfile::NvidiaBlackwell: return "nvidia_blackwell";
        case TargetArchProfile::NvidiaRubin: return "nvidia_rubin";
        case TargetArchProfile::AmdRdna3: return "amd_rdna3";
        case TargetArchProfile::IntelXe: return "intel_xe";
    }
    return "generic_gpu";
}

TargetArchProfile profile_from_cuda_arch(uint32_t sm) noexcept {
    // CUDA 13.5 SM families: sm_107 is Rubin; sm_100/103/110/120/121 are
    // Blackwell. Check 107 before the >= 100 range because 107 < 120.
    if (sm == 107u) { return TargetArchProfile::NvidiaRubin; }
    if (sm >= 100u) { return TargetArchProfile::NvidiaBlackwell; }
    if (sm >= 89u) { return TargetArchProfile::NvidiaAda; }
    return TargetArchProfile::GenericGPU;
}

TargetArchProfile profile_from_pci_vendor_device(
    uint32_t vendor_id, uint32_t device_id, luisa::string_view adapter_name) noexcept {
    static_cast<void>(device_id);
    auto name = adapter_name;
    char lowered[256];
    auto n = name.size() < sizeof(lowered) - 1u ? name.size() : sizeof(lowered) - 1u;
    for (size_t i = 0u; i < n; ++i) {
        auto c = name[i];
        if (c >= 'A' && c <= 'Z') { c = static_cast<char>(c - 'A' + 'a'); }
        lowered[i] = c;
    }
    auto view = luisa::string_view{lowered, n};
    auto has = [view](luisa::string_view token) noexcept {
        return view.find(token) != luisa::string_view::npos;
    };
    switch (vendor_id) {
        case 0x10deu:// NVIDIA
            if (has("rtx 50") || has("blackwell") || has("b100") || has("b200") || has("gb2")) {
                return TargetArchProfile::NvidiaBlackwell;
            }
            if (has("rtx 40") || has("ada") || has("l40") || has("l4 ") || has("rtx 4090") || has("rtx 4080") || has("rtx 4070") || has("rtx 4060")) {
                return TargetArchProfile::NvidiaAda;
            }
            break;
        case 0x1002u:// AMD
            if (has("rx 7") || has("rdna 3") || has("rdna3") || has("7900") || has("7800") || has("7700") || has("7600")) {
                return TargetArchProfile::AmdRdna3;
            }
            break;
        case 0x8086u:// Intel
            if (has("arc") || has("xe")) {
                return TargetArchProfile::IntelXe;
            }
            break;
        default: break;
    }
    return TargetArchProfile::GenericGPU;
}

CostTableWeights cost_table_for_profile(TargetArchProfile profile) noexcept {
    // Every profile starts from the calibrated GenericGPU baseline and
    // returns explicitly: no case can fall through into another profile's
    // overrides.
    CostTableWeights w{};
    switch (profile) {
        case TargetArchProfile::GenericGPU:
            return w;
        case TargetArchProfile::NvidiaAda:
            w.fp64_simple = 32.0;
            w.fp64_fma = 32.0;
            w.int32_mul = 1.0;
            w.sfu_fp32 = 4.0;
            w.packed_dot = 1.0;
            w.uniform_discount = 0.75;
            return w;
        case TargetArchProfile::NvidiaBlackwell:
            w.fp16_simple = 0.5;
            w.fp16_fma = 0.25;
            w.packed_dot = 0.5;
            w.int32_mul = 1.0;
            w.uniform_discount = 0.75;
            return w;
        case TargetArchProfile::NvidiaRubin:
            // sm_107 (Rubin): Blackwell-class FP16/packed throughput, no
            // distinct measured coefficients yet; starts from the Blackwell
            // profile until calibrated on hardware.
            w.fp16_simple = 0.5;
            w.fp16_fma = 0.25;
            w.packed_dot = 0.5;
            w.int32_mul = 1.0;
            w.uniform_discount = 0.75;
            return w;
        case TargetArchProfile::AmdRdna3:
            w.int32_mul = 4.0;
            w.sfu_fp32 = 4.0;
            w.fp16_simple = 0.5;
            w.fp16_fma = 0.5;
            w.uniform_discount = 0.5;
            return w;
        case TargetArchProfile::IntelXe:
            w.int32_mul = 2.0;
            w.sfu_fp32 = 4.0;
            w.packed_dot = 1.0;
            w.uniform_discount = 0.85;
            return w;
    }
    return w;
}

double op_class_weight(const CostTableWeights &w, AluOpClass c) noexcept {
    switch (c) {
        case AluOpClass::Fp32Simple: return w.fp32_simple;
        case AluOpClass::Fp32Fma: return w.fp32_fma;
        case AluOpClass::Fp32DivFast: return w.fp32_div_fast;
        case AluOpClass::Fp32DivStrict: return w.fp32_div_strict;
        case AluOpClass::Fp16Simple: return w.fp16_simple;
        case AluOpClass::Fp16Fma: return w.fp16_fma;
        case AluOpClass::Fp16Div: return w.fp16_div;
        case AluOpClass::Fp16Sfu: return w.fp16_sfu;
        case AluOpClass::Fp64Simple: return w.fp64_simple;
        case AluOpClass::Fp64Fma: return w.fp64_fma;
        case AluOpClass::Fp64Div: return w.fp64_div;
        case AluOpClass::Fp64Sfu: return w.fp64_sfu;
        case AluOpClass::Int16Simple: return w.int16_simple;
        case AluOpClass::Int16Mul: return w.int16_mul;
        case AluOpClass::Int16DivRem: return w.int16_div_rem;
        case AluOpClass::Int32Simple: return w.int32_simple;
        case AluOpClass::Int32Mul: return w.int32_mul;
        case AluOpClass::Int32DivRem: return w.int32_div_rem;
        case AluOpClass::Int64Simple: return w.int64_simple;
        case AluOpClass::Int64Mul: return w.int64_mul;
        case AluOpClass::Int64DivRem: return w.int64_div_rem;
        case AluOpClass::SfuFp32: return w.sfu_fp32;
        case AluOpClass::CompoundMathFp16: return w.compound_math_fp16;
        case AluOpClass::CompoundMathFp32: return w.compound_math_fp32;
        case AluOpClass::CompoundMathFp64: return w.compound_math_fp64;
        case AluOpClass::PackedDot: return w.packed_dot;
        case AluOpClass::ConvFp16: return w.conv_fp16;
        case AluOpClass::ConvFp32: return w.conv_fp32;
        case AluOpClass::ConvFp64: return w.conv_fp64;
        case AluOpClass::ConvInt32: return w.conv_int32;
        case AluOpClass::ConvInt64: return w.conv_int64;
        case AluOpClass::BitcastNoop: return 0.0;
        case AluOpClass::ShuffleExtractConst: return w.shuffle_extract_const;
    }
    return 0.0;
}

namespace {

void add_op_count(AluCostBreakdown &alu, AluOpClass c, double lanes) noexcept {
    switch (c) {
        case AluOpClass::Fp32Simple: alu.fp32_simple_ops += lanes; break;
        case AluOpClass::Fp32Fma: alu.fp32_fma_ops += lanes; break;
        case AluOpClass::Fp32DivFast:
        case AluOpClass::Fp32DivStrict: alu.fp32_div_ops += lanes; break;
        case AluOpClass::Fp16Simple:
        case AluOpClass::Fp16Fma:
        case AluOpClass::Fp16Div:
        case AluOpClass::Fp16Sfu: alu.fp16_ops += lanes; break;
        case AluOpClass::Fp64Simple:
        case AluOpClass::Fp64Fma:
        case AluOpClass::Fp64Div:
        case AluOpClass::Fp64Sfu: alu.fp64_ops += lanes; break;
        case AluOpClass::Int16Simple:
        case AluOpClass::Int32Simple: alu.int32_simple_ops += lanes; break;
        case AluOpClass::Int16Mul:
        case AluOpClass::Int32Mul: alu.int32_mul_ops += lanes; break;
        case AluOpClass::Int16DivRem:
        case AluOpClass::Int32DivRem: alu.int32_div_rem_ops += lanes; break;
        case AluOpClass::Int64Simple:
        case AluOpClass::Int64Mul:
        case AluOpClass::Int64DivRem: alu.int64_ops += lanes; break;
        case AluOpClass::SfuFp32: alu.sfu_ops += lanes; break;
        case AluOpClass::CompoundMathFp16:
        case AluOpClass::CompoundMathFp32:
        case AluOpClass::CompoundMathFp64: alu.compound_math_ops += lanes; break;
        case AluOpClass::PackedDot: alu.packed_dot_ops += lanes; break;
        case AluOpClass::ConvFp16:
        case AluOpClass::ConvFp32:
        case AluOpClass::ConvFp64:
        case AluOpClass::ConvInt32:
        case AluOpClass::ConvInt64: alu.conv_ops += lanes; break;
        case AluOpClass::ShuffleExtractConst: alu.shuffle_extract_ops += lanes; break;
        case AluOpClass::BitcastNoop: break;
    }
}

}// namespace

double record_alu_op(AluCostBreakdown &alu,
                     const CostTableWeights &weights,
                     AluOpClass op_class,
                     double lanes,
                     double block_weight,
                     bool is_uniform) noexcept {
    if (!(lanes > 0.0)) { return 0.0; }
    auto static_cost = op_class_weight(weights, op_class) * lanes;
    auto dynamic_cost = static_cost * block_weight;
    add_op_count(alu, op_class, lanes);
    alu.static_alu_cycles += static_cost;
    alu.dynamic_alu_cycles += dynamic_cost;
    if (is_uniform) {
        alu.uniform_alu_cycles += dynamic_cost * weights.uniform_discount;
    } else {
        alu.divergent_alu_cycles += dynamic_cost;
    }
    return static_cost;
}

void record_alu_op_counts(AluCostBreakdown &alu,
                          const CostTableWeights &weights,
                          AluOpClass op_class,
                          double static_lanes,
                          double dynamic_lanes,
                          double uniform_weighted_lanes,
                          double divergent_weighted_lanes) noexcept {
    if (!(static_lanes > 0.0)) { return; }
    auto w = op_class_weight(weights, op_class);
    add_op_count(alu, op_class, static_lanes);
    alu.static_alu_cycles += w * static_lanes;
    alu.dynamic_alu_cycles += w * dynamic_lanes;
    alu.uniform_alu_cycles += w * uniform_weighted_lanes * weights.uniform_discount;
    alu.divergent_alu_cycles += w * divergent_weighted_lanes;
}

void finalize_stage_cost_model(StageCostReport &stage,
                              const CostTableWeights &weights) noexcept {
    const auto &m = stage.mem_ctrl;
    auto mem = m.dynamic_global_loads * weights.mem_global_load +
               m.dynamic_global_stores * weights.mem_global_store +
               m.dynamic_shared_loads * weights.mem_shared_load +
               m.dynamic_shared_stores * weights.mem_shared_store +
               m.dynamic_local_alloca_loads * weights.mem_local_load +
               m.dynamic_local_alloca_stores * weights.mem_local_store +
               m.dynamic_uniform_loads * weights.mem_uniform_load +
               m.dynamic_texture_ops * weights.mem_texture +
               m.dynamic_atomic_ops * weights.mem_atomic +
               m.dynamic_ray_query_ops * weights.mem_ray_query;
    auto bytes = m.dynamic_global_load_bytes + m.dynamic_global_store_bytes +
                 m.dynamic_shared_load_bytes + m.dynamic_shared_store_bytes +
                 m.dynamic_local_alloca_load_bytes + m.dynamic_local_alloca_store_bytes;
    mem += bytes * weights.mem_byte;
    auto sync = m.dynamic_barriers * weights.mem_barrier +
                m.dynamic_wave_ops * weights.mem_wave +
                m.dynamic_conditional_branches * weights.mem_branch;
    stage.alu.dynamic_mem_cycles = mem;
    stage.alu.dynamic_sync_cycles = sync;
    // One execution of the kernel cannot cost less than its static
    // instruction stream; branch-frequency weighting can undercount a
    // single predicated arm on NVRTC PTX, so keep the invariant explicit.
    if (stage.alu.dynamic_alu_cycles < stage.alu.static_alu_cycles) {
        stage.alu.dynamic_alu_cycles = stage.alu.static_alu_cycles;
    }
    auto alu = stage.alu.dynamic_alu_cycles;
    auto total = alu + mem + sync;
    stage.alu.estimated_total_cycles = total;
    if (!(total > 0.0)) {
        stage.bound_regime = "unknown";
    } else {
        auto mem_sync = mem + sync;
        if (alu >= 0.75 * total) {
            stage.bound_regime = "alu";
        } else if (mem_sync >= 0.75 * total) {
            stage.bound_regime = (sync > mem) ? "sync" : "memory";
        } else {
            stage.bound_regime = "mixed";
        }
    }
}

}// namespace lc::cost
