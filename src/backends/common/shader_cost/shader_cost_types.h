#pragma once

#include <cstdint>

#include <luisa/core/basic_types.h>
#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>

namespace lc::cost {

enum class TargetArchProfile : uint8_t {
    GenericGPU,
    NvidiaAda,
    NvidiaBlackwell,
    /// NVIDIA Rubin (sm_107, CUDA 13.5 toolchain family).
    NvidiaRubin,
    AmdRdna3,
    IntelXe,
};

[[nodiscard]] luisa::string_view to_string(TargetArchProfile profile) noexcept;
[[nodiscard]] TargetArchProfile profile_from_cuda_arch(uint32_t sm) noexcept;

struct AluCostBreakdown {
    // Lane-normalized (scalarized) static instruction counts.
    double fp32_simple_ops{0.0};
    double fp32_fma_ops{0.0};
    double fp32_div_ops{0.0};
    double fp16_ops{0.0};
    double fp64_ops{0.0};
    double int32_simple_ops{0.0};
    double int32_mul_ops{0.0};
    double int32_div_rem_ops{0.0};
    double int64_ops{0.0};
    double sfu_ops{0.0};
    double compound_math_ops{0.0};
    double packed_dot_ops{0.0};
    double conv_ops{0.0};
    double shuffle_extract_ops{0.0};

    // Aggregated weighted ALU cycle estimates.
    double static_alu_cycles{0.0};
    double dynamic_alu_cycles{0.0};
    double uniform_alu_cycles{0.0};
    double divergent_alu_cycles{0.0};
    double critical_path_cycles{0.0};

    // Additive dynamic memory / synchronization / blended roofline estimates.
    double dynamic_mem_cycles{0.0};
    double dynamic_sync_cycles{0.0};
    double estimated_total_cycles{0.0};
};

struct MemoryAndControlBreakdown {
    uint64_t global_loads{0};
    uint64_t global_stores{0};
    uint64_t shared_loads{0};
    uint64_t shared_stores{0};
    uint64_t local_alloca_loads{0};
    uint64_t local_alloca_stores{0};
    // Cheap uniform/constant/descriptor-side loads (PushConstant, Input,
    // Uniform, UniformConstant, backend-owned metadata buffers). They are
    // intentionally excluded from the global-memory traffic bucket so
    // push-constant/input/bias loads are not priced as global loads.
    uint64_t uniform_loads{0};
    uint64_t texture_ops{0};
    uint64_t atomic_ops{0};
    uint64_t ray_query_ops{0};
    uint64_t barriers{0};
    uint64_t wave_ops{0};
    uint64_t conditional_branches{0};
    uint64_t non_inlined_calls{0};
    uint64_t aligned_16_mem_ops{0};

    // Loop/branch weighted dynamic memory and synchronization counts.
    double dynamic_global_loads{0.0};
    double dynamic_global_stores{0.0};
    double dynamic_shared_loads{0.0};
    double dynamic_shared_stores{0.0};
    double dynamic_local_alloca_loads{0.0};
    double dynamic_local_alloca_stores{0.0};
    double dynamic_uniform_loads{0.0};
    double dynamic_texture_ops{0.0};
    double dynamic_atomic_ops{0.0};
    double dynamic_ray_query_ops{0.0};
    double dynamic_barriers{0.0};
    double dynamic_wave_ops{0.0};
    double dynamic_conditional_branches{0.0};

    // Static byte counts and loop/branch weighted dynamic bytes moved.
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
};

struct RegisterPressureStats {
    uint32_t peak_live_regs_32b{0};
    uint32_t peak_loop_live_regs_32b{0};
    uint32_t max_loop_carried_phis_32b{0};
    uint64_t local_alloca_bytes{0};
    uint32_t dynamic_local_array_accesses{0};
};

struct HardwareIsaStats {
    bool available{false};
    luisa::string source;
    uint32_t physical_vgprs{0};
    uint32_t physical_sgprs{0};
    uint32_t stack_frame_bytes{0};
    uint32_t spill_store_bytes{0};
    uint32_t spill_load_bytes{0};
    uint32_t static_shared_bytes{0};
    double theoretical_occupancy{0.0};
    uint64_t isa_total_insts{0};
    uint64_t isa_fp32_fma_insts{0};
    uint64_t isa_fp16_insts{0};
    uint64_t isa_fp64_insts{0};
    uint64_t isa_int_insts{0};
    uint64_t isa_sfu_insts{0};
    uint64_t isa_uniform_insts{0};
    uint64_t isa_mem_global_insts{0};
    uint64_t isa_mem_local_insts{0};
};

struct DefectSignals {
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
};

struct LoopCostSummary {
    uint32_t loop_id{0};
    uint32_t depth{0};
    uint64_t static_trip_count{0};
    double assumed_weight{1.0};
    double body_alu_cycles{0.0};
    uint32_t peak_live_regs_32b{0};
    uint32_t invariant_op_count{0};
};

struct PassDeltaEntry {
    luisa::string pass_name;
    double elapsed_ms{0.0};
    double delta_static_alu_cycles{0.0};
    double delta_dynamic_alu_cycles{0.0};
    int32_t delta_peak_live_regs_32b{0};
    int64_t delta_local_alloca_ops{0};
};

struct StageCostReport {
    luisa::string stage;
    uint64_t total_instructions{0};
    uint64_t total_basic_blocks{0};
    uint64_t binary_bytes{0};
    AluCostBreakdown alu;
    MemoryAndControlBreakdown mem_ctrl;
    RegisterPressureStats pressure;
    DefectSignals defects;
    luisa::vector<LoopCostSummary> hot_loops;
    luisa::string bound_regime;
    // Observational backend ABI prologue estimate (dispatch/bounds-check/
    // metadata/index-setup prefix before the first user operation).
    uint64_t abi_prologue_instructions{0};
    double abi_prologue_cycles{0.0};
    // Number of loads classified as backend metadata / push-constant / input
    // loads (a subset of uniform_loads, plus recognized metadata buffers).
    uint64_t metadata_load_count{0};
};

struct KernelStatsReport {
    uint32_t schema_version{2u};
    luisa::string kernel_name;
    uint64_t kernel_hash{0u};
    luisa::uint3 block_size{0u, 0u, 0u};
    luisa::string backend;
    // Compilation pipeline route, e.g. cuda_nvrtc_ast, cuda_llvm_xir,
    // vk_spirv_xir, dx_dxil_xir. Lets tools distinguish unlike pipelines.
    luisa::string route;
    luisa::string target_desc;
    bool enable_fast_math{true};
    bool enable_debug_info{false};
    TargetArchProfile profile{TargetArchProfile::GenericGPU};
    luisa::vector<StageCostReport> stages;
    luisa::vector<PassDeltaEntry> pass_trace;
    HardwareIsaStats hw_isa;
};

}// namespace lc::cost
