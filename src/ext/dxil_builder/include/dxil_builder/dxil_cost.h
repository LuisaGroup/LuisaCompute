#pragma once

#include <cstddef>
#include <cstdint>

#include <luisa/core/stl/string.h>
#include <luisa/core/stl/vector.h>

#include <dxil_builder/dxil_config.h>

namespace luisa::dxil {

// Severity of a recorded diagnostic message.
enum class DiagnosticSeverity : uint8_t {
    Info = 0u,
    Warning = 1u,
    Error = 2u,
};

struct DiagnosticMessage {
    DiagnosticSeverity severity{DiagnosticSeverity::Error};
    luisa::string message;
};

// Diagnostics collected while building, validating or disassembling a shader.
struct LUISA_DXIL_BUILDER_API Diagnostics {
    luisa::vector<DiagnosticMessage> messages;

    [[nodiscard]] bool has_errors() const noexcept;
    [[nodiscard]] luisa::string format_all() const noexcept;
};

struct DxilCostOptions {
    bool enable_fast_math{true};
    double unknown_loop_trip_count{8.0};
    double max_loop_trip_count{1024.0};
    double uniform_branch_arm_factor{0.5};
    double divergent_branch_arm_factor{0.75};
};

struct DxilLoopCostSummary {
    uint32_t loop_id{0};
    uint32_t depth{0};
    uint64_t static_trip_count{0};
    double assumed_weight{1.0};
    double body_alu_cycles{0.0};
    uint32_t peak_live_regs_32b{0};
    uint32_t invariant_op_count{0};
};

struct DxilOpCounts {
    double static_ops{0.0};
    double dynamic_ops{0.0};
    double uniform_ops{0.0};
    double divergent_ops{0.0};
};

static constexpr uint32_t kDxilOpClassCount = 33u;

struct DxilCostMetrics {
    bool valid{false};
    uint64_t total_instructions{0u};
    uint64_t total_basic_blocks{0u};
    uint64_t binary_bytes{0u};
    // Indexed by the shared AluOpClass order (kept in sync by the codegen bridge).
    DxilOpCounts alu_ops[kDxilOpClassCount]{};
    double critical_path_static_ops{0.0};

    uint64_t global_loads{0u};
    uint64_t global_stores{0u};
    uint64_t shared_loads{0u};
    uint64_t shared_stores{0u};
    uint64_t local_alloca_loads{0u};
    uint64_t local_alloca_stores{0u};
    uint64_t uniform_loads{0u};
    uint64_t metadata_load_count{0u};
    uint64_t texture_ops{0u};
    uint64_t atomic_ops{0u};
    uint64_t ray_query_ops{0u};
    uint64_t barriers{0u};
    uint64_t wave_ops{0u};
    uint64_t conditional_branches{0u};
    uint64_t non_inlined_calls{0u};
    uint64_t aligned_16_mem_ops{0u};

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

    uint64_t global_load_bytes{0u};
    uint64_t global_store_bytes{0u};
    uint64_t shared_load_bytes{0u};
    uint64_t shared_store_bytes{0u};
    uint64_t local_alloca_load_bytes{0u};
    uint64_t local_alloca_store_bytes{0u};
    double dynamic_global_load_bytes{0.0};
    double dynamic_global_store_bytes{0.0};
    double dynamic_shared_load_bytes{0.0};
    double dynamic_shared_store_bytes{0.0};
    double dynamic_local_alloca_load_bytes{0.0};
    double dynamic_local_alloca_store_bytes{0.0};

    uint32_t peak_live_regs_32b{0u};
    uint32_t peak_loop_live_regs_32b{0u};
    uint32_t max_loop_carried_phis_32b{0u};
    uint64_t local_alloca_bytes{0u};
    uint32_t dynamic_local_array_accesses{0u};

    // Observational ABI prologue estimate (entry-block createHandle /
    // cbufferLoad / threadId / bounds-check prefix before the first user
    // memory operation).
    uint64_t abi_prologue_instructions{0u};
    double abi_prologue_cycles{0.0};

    uint32_t uncontracted_fma_candidates{0u};
    uint32_t redundant_cast_roundtrips{0u};
    uint32_t unfolded_bitfield_decodes{0u};
    uint32_t constant_foldable_ops{0u};
    uint32_t dead_pure_instructions{0u};
    uint32_t same_block_cse_duplicates{0u};
    uint32_t fp_div_by_constant{0u};
    uint32_t int_div_mod_by_constant{0u};
    uint32_t loop_invariant_pure_ops{0u};
    uint32_t unpromoted_scalar_allocas{0u};
    uint32_t unintended_libdevice_calls{0u};

    luisa::vector<DxilLoopCostSummary> hot_loops;
};

struct LUISA_DXIL_BUILDER_API DxilCostResult {
    DxilCostMetrics metrics;
    Diagnostics diagnostics;
    bool succeeded{false};

    [[nodiscard]] bool ok() const noexcept { return succeeded; }
    [[nodiscard]] explicit operator bool() const noexcept { return ok(); }
};

}// namespace luisa::dxil
